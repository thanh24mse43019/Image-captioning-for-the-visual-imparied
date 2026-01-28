from ultralytics import YOLO
from transformers import pipeline, AutoImageProcessor, AutoModelForDepthEstimation
import torch
import cv2
import numpy as np
from PIL import Image

import importlib
config = importlib.import_module("01_config")


class AIModels:
    def __init__(self, camera_index=0):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA NOT DETECTED. RTX 3050 IS REQUIRED. CHECK PYTORCH INSTALLATION.")

        self.device = torch.device("cuda:0")

        # YOLO model for object detection
        print("Loading YOLO model...")
        self.yolo_model = YOLO(config.MODEL_YOLO_PATH)
        self.yolo_model.to(self.device)

        # Caption model
        print("Loading caption model...")
        self.caption_pipeline = pipeline(
            task="image-to-text",
            model=config.MODEL_CAPTION_NAME,
            device=0
        )
        
        # Depth Anything V2 - Using SMALL model for real-time performance
        print("Loading Depth Anything V2 (Small) model...")
        model_name = "depth-anything/Depth-Anything-V2-Small-hf"
        
        self.depth_processor = AutoImageProcessor.from_pretrained(model_name)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.depth_model.to(self.device)
        self.depth_model.eval()
        
        # Enable inference optimizations
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            # Use half precision for faster inference on RTX 3050
            self.depth_model = self.depth_model.half()
            self.use_fp16 = True
        else:
            self.use_fp16 = False
        
        # Calibration parameters for depth-to-distance conversion
        self.depth_calibration = {
            'scale_factor': 5.0,   # Initial estimate: converts normalized depth to meters
            'offset': 0.0,         # Depth offset correction
            'min_depth': 0.1,      # Minimum measurable distance (meters)
            'max_depth': 10.0,     # Maximum measurable distance (meters)
            'is_calibrated': False # Track if user has calibrated
        }
        
        # Get camera resolution
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            self.camera_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.camera_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
        else:
            self.camera_width = 640
            self.camera_height = 480
            print("⚠️ Warning: Could not access camera, using default resolution")
        
        # Processing resolution (lower = faster, but less accurate)
        # For RTX 3050, 518 is a good balance
        self.process_height = 518
        
        # Cache for depth map to avoid recomputation
        self.last_depth_map = None
        self.depth_map_cache_frame = None
        
        print(f"✅ Depth Anything V2 (Small) initialized")
        print(f"   Camera Resolution: {self.camera_width}x{self.camera_height}")
        print(f"   Processing Resolution: {self.process_height}px (height)")
        print(f"   Precision: {'FP16' if self.use_fp16 else 'FP32'}")
        print(f"   Depth Range: {self.depth_calibration['min_depth']}-{self.depth_calibration['max_depth']}m")
        print(f"   ⚠️ IMPORTANT: Please calibrate for accurate distance measurement!")

    def calibrate_depth(self, known_distance, bbox=None, frame=None):
        """
        Calibrate depth estimation using a known distance.
        
        Args:
            known_distance: Actual distance to object in meters (e.g., 2.0)
            bbox: Optional bounding box [x1, y1, x2, y2] of calibration object
            frame: Optional frame to measure from (uses last depth map if None)
        
        Example:
            # Method 1: Auto-calibrate using detected object
            detections = ai_models.detect_with_distance(frame)
            # Find the object you know the distance to (e.g., person at 2 meters)
            bbox = detections[0]['bbox']
            ai_models.calibrate_depth(known_distance=2.0, bbox=bbox, frame=frame)
            
            # Method 2: Calibrate using center of frame
            ai_models.calibrate_depth(known_distance=2.0)
        """
        if frame is not None:
            # Generate new depth map
            depth_map = self._get_depth_map(frame)
        elif self.last_depth_map is not None:
            # Use cached depth map
            depth_map = self.last_depth_map
        else:
            print("⚠️ No depth map available. Please provide a frame.")
            return
        
        # If no bbox provided, use center region of image
        if bbox is None:
            h, w = depth_map.shape[:2]
            # Use center 20% of image
            x1 = int(w * 0.4)
            x2 = int(w * 0.6)
            y1 = int(h * 0.4)
            y2 = int(h * 0.6)
            bbox = [x1, y1, x2, y2]
            print(f"📍 Using center region for calibration: {bbox}")
        
        # Extract median depth from bbox
        x1, y1, x2, y2 = map(int, bbox)
        h, w = depth_map.shape[:2]
        
        x1 = max(0, min(x1, w-1))
        x2 = max(0, min(x2, w-1))
        y1 = max(0, min(y1, h-1))
        y2 = max(0, min(y2, h-1))
        
        roi_depth = depth_map[y1:y2, x1:x2]
        
        if roi_depth.size == 0:
            print("⚠️ Invalid bounding box for calibration")
            return
        
        measured_depth_value = np.median(roi_depth)
        
        if measured_depth_value > 0:
            old_scale = self.depth_calibration['scale_factor']
            self.depth_calibration['scale_factor'] = known_distance / measured_depth_value
            self.depth_calibration['is_calibrated'] = True
            
            print(f"✅ Depth calibrated successfully!")
            print(f"   Known distance: {known_distance:.2f}m")
            print(f"   Measured depth value: {measured_depth_value:.4f}")
            print(f"   Old scale factor: {old_scale:.3f}")
            print(f"   New scale factor: {self.depth_calibration['scale_factor']:.3f}")
            print(f"   📊 Distance measurements are now accurate!")
        else:
            print("⚠️ Invalid depth value for calibration")
    
    def _get_depth_map(self, image):
        """
        Generate depth map from image using Depth Anything V2.
        Optimized for speed.
        
        Args:
            image: Input frame (BGR format from OpenCV)
        
        Returns:
            Normalized depth map (numpy array)
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # Process image
        inputs = self.depth_processor(images=pil_image, return_tensors="pt")
        
        # Move to GPU and convert to FP16 if available
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if self.use_fp16:
            inputs['pixel_values'] = inputs['pixel_values'].half()
        
        # Inference with no gradient computation (faster)
        with torch.no_grad():
            outputs = self.depth_model(**inputs)
            predicted_depth = outputs.predicted_depth
        
        # Interpolate to original size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(image.shape[0], image.shape[1]),
            mode="bicubic",
            align_corners=False,
        )
        
        # Convert to numpy
        depth_map = prediction.squeeze().cpu().numpy()
        
        # Normalize to 0-1 range
        if depth_map.max() > depth_map.min():
            depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
        
        return depth_map
    
    def estimate_distance_from_depth(self, depth_map, bbox):
        """
        Extract distance from depth map for a specific bounding box.
        
        Args:
            depth_map: Depth map from Depth Anything (numpy array, normalized 0-1)
            bbox: Bounding box [x1, y1, x2, y2]
        
        Returns:
            Estimated distance in meters
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure bbox is within image bounds
        h, w = depth_map.shape[:2]
        x1 = max(0, min(x1, w-1))
        x2 = max(0, min(x2, w-1))
        y1 = max(0, min(y1, h-1))
        y2 = max(0, min(y2, h-1))
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Extract region of interest from depth map
        roi_depth = depth_map[y1:y2, x1:x2]
        
        if roi_depth.size == 0:
            return None
        
        # Use median depth of center 60% of bbox (more robust)
        roi_h, roi_w = roi_depth.shape
        center_h = max(1, int(roi_h * 0.2))
        center_w = max(1, int(roi_w * 0.2))
        
        if roi_h > 2 * center_h and roi_w > 2 * center_w:
            center_roi = roi_depth[center_h:-center_h, center_w:-center_w]
            if center_roi.size > 0:
                median_depth = np.median(center_roi)
            else:
                median_depth = np.median(roi_depth)
        else:
            median_depth = np.median(roi_depth)
        
        # Convert normalized depth to distance in meters
        # Lower depth value = closer to camera (inverted)
        # We invert it so that closer objects have higher values
        inverted_depth = 1.0 - median_depth
        
        # Apply calibration
        distance = inverted_depth * self.depth_calibration['scale_factor'] + self.depth_calibration['offset']
        
        # Clamp to valid range
        distance = max(self.depth_calibration['min_depth'], 
                      min(distance, self.depth_calibration['max_depth']))
        
        return round(distance, 2)
    
    def detect_objects(self, image):
        """Basic object detection."""
        return self.yolo_model(image, device=0)

    def generate_caption(self, image):
        """Generate image caption."""
        result = self.caption_pipeline(image)
        return result[0]["generated_text"]
    
    def detect_with_distance(self, image):
        """
        Detect objects and estimate their distances using Depth Anything V2.
        Optimized for real-time camera processing.
        
        Args:
            image: Input frame (BGR format from OpenCV)
        
        Returns:
            List of detections with distance estimates
        """
        # Generate depth map
        depth_map = self._get_depth_map(image)
        
        # Cache for potential calibration
        self.last_depth_map = depth_map
        
        # Run YOLO detection
        results = self.yolo_model(image, device=0)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Extract box information
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bbox_width = x2 - x1
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Estimate distance using depth map
                distance = self.estimate_distance_from_depth(depth_map, [x1, y1, x2, y2])
                
                detections.append({
                    'class_id': class_id,
                    'confidence': round(confidence, 2),
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'bbox_width': float(bbox_width),
                    'distance_m': distance
                })
        
        return detections
    
    def get_depth_map_visualization(self, image):
        """
        Get a visualized depth map for debugging/calibration.
        
        Args:
            image: Input frame (BGR format)
        
        Returns:
            Colorized depth map image
        """
        depth_map = self._get_depth_map(image)
        
        # Normalize to 0-255
        depth_normalized = (depth_map * 255).astype(np.uint8)
        
        # Apply colormap (closer = red/yellow, farther = blue/purple)
        depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_MAGMA)
        
        return depth_colored
    
    def get_camera_info(self):
        """Get camera and depth calibration information."""
        return {
            'resolution': f"{self.camera_width}x{self.camera_height}",
            'processing_height': f"{self.process_height}px",
            'depth_model': 'Depth Anything V2 Small',
            'precision': 'FP16' if self.use_fp16 else 'FP32',
            'scale_factor': f"{self.depth_calibration['scale_factor']:.3f}",
            'depth_range': f"{self.depth_calibration['min_depth']}-{self.depth_calibration['max_depth']}m",
            'calibrated': '✅ Yes' if self.depth_calibration['is_calibrated'] else '⚠️ No - Please calibrate!'
        }