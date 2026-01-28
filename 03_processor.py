import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import threading
import time
import io
import pygame
from gtts import gTTS
from deep_translator import GoogleTranslator
from collections import defaultdict

import importlib
config = importlib.import_module("01_config")


class VideoProcessor:
    def __init__(self, ai_models):
        self.ai_models = ai_models
        self.translator = GoogleTranslator(source='auto', target='vi')
        self.font = ImageFont.truetype(config.FONT_PATH, 20)
        pygame.mixer.init()
        self.frame_counter = 0
        self.current_caption = ""
        self.last_danger_time = 0.0
        self.last_warning_time = 0.0
        self.last_caption_time = 0.0
        self.prev_time = time.time()
        
        # Object tracking for direction prediction
        self.tracked_objects = {}  # {object_id: {history, class_id, name}}
        self.next_object_id = 0
        self.max_tracking_distance = 100  # pixels - max distance to match objects between frames
        self.history_length = 10  # frames to keep in history
        
        # Groups for direction tracking (humans and vehicles)
        self.trackable_classes = {
            0,   # Người
            1,   # Xe đạp
            2,   # Ô tô
            3,   # Xe máy
            5,   # Xe buýt
            6,   # Tàu hỏa
            7,   # Xe tải
            8,   # Thuyền
        }

    def put_text_vietnamese(self, image, text, position, color):
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        draw.text(position, text, font=self.font, fill=color)
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    def speak_thread(self, text):
        def speak():
            try:
                if pygame.mixer.music.get_busy():
                    return
                print(f"Triggering Audio: {text}")
                tts = gTTS(text=text, lang='vi')
                fp = io.BytesIO()
                tts.write_to_fp(fp)
                fp.seek(0)
                pygame.mixer.music.load(fp)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
            except Exception as e:
                print(f"Audio Error: {e}")
        thread = threading.Thread(target=speak, daemon=True)
        thread.start()

    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union for box matching"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Calculate union
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0

    def match_objects(self, current_detections):
        """Match current detections with tracked objects"""
        matched_objects = {}
        unmatched_detections = []
        
        # Try to match each detection with existing tracked objects
        for det in current_detections:
            best_match_id = None
            best_iou = 0.3  # Minimum IoU threshold
            
            bbox = det['bbox']
            class_id = det['class_id']
            
            # Only track humans and vehicles
            if class_id not in self.trackable_classes:
                continue
            
            # Find best matching tracked object
            for obj_id, obj_data in self.tracked_objects.items():
                if obj_data['class_id'] != class_id:
                    continue
                
                last_bbox = obj_data['history'][-1]['bbox']
                iou = self.calculate_iou(bbox, last_bbox)
                
                if iou > best_iou:
                    best_iou = iou
                    best_match_id = obj_id
            
            if best_match_id is not None:
                matched_objects[best_match_id] = det
            else:
                unmatched_detections.append(det)
        
        return matched_objects, unmatched_detections

    def update_tracking(self, detections, current_time):
        """Update object tracking with new detections"""
        matched_objects, unmatched_detections = self.match_objects(detections)
        
        # Update matched objects
        for obj_id, det in matched_objects.items():
            self.tracked_objects[obj_id]['history'].append({
                'bbox': det['bbox'],
                'distance': det['distance_m'],
                'time': current_time
            })
            
            # Keep only recent history
            if len(self.tracked_objects[obj_id]['history']) > self.history_length:
                self.tracked_objects[obj_id]['history'].pop(0)
        
        # Create new tracked objects for unmatched detections
        for det in unmatched_detections:
            if det['class_id'] in self.trackable_classes:
                self.tracked_objects[self.next_object_id] = {
                    'class_id': det['class_id'],
                    'name': config.COCO_CLASSES.get(det['class_id'], f"ID:{det['class_id']}"),
                    'history': [{
                        'bbox': det['bbox'],
                        'distance': det['distance_m'],
                        'time': current_time
                    }]
                }
                self.next_object_id += 1
        
        # Remove old objects (not seen in last 30 frames)
        objects_to_remove = []
        for obj_id, obj_data in self.tracked_objects.items():
            if current_time - obj_data['history'][-1]['time'] > 1.0:  # 1 second timeout
                objects_to_remove.append(obj_id)
        
        for obj_id in objects_to_remove:
            del self.tracked_objects[obj_id]

    def predict_direction(self, obj_id):
        """
        Predict object movement direction
        Returns: direction string and movement speed
        """
        if obj_id not in self.tracked_objects:
            return None, None
        
        history = self.tracked_objects[obj_id]['history']
        
        if len(history) < 3:  # Need at least 3 frames for reliable prediction
            return None, None
        
        # Get first and last positions
        first_frame = history[0]
        last_frame = history[-1]
        
        # Calculate center positions
        def get_center(bbox):
            x1, y1, x2, y2 = bbox
            return ((x1 + x2) / 2, (y1 + y2) / 2)
        
        first_center = get_center(first_frame['bbox'])
        last_center = get_center(last_frame['bbox'])
        
        # Calculate movement vector
        dx = last_center[0] - first_center[0]
        dy = last_center[1] - first_center[1]
        
        # Calculate movement magnitude (pixels)
        movement = np.sqrt(dx**2 + dy**2)
        
        # Calculate time difference
        time_diff = last_frame['time'] - first_frame['time']
        if time_diff == 0:
            return None, None
        
        # Movement speed (pixels per second)
        speed = movement / time_diff
        
        # Threshold for "stationary"
        if speed < 10:  # pixels/second
            return "đứng yên", 0
        
        # Determine direction based on dominant movement
        angle = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle)
        
        # Normalize angle to 0-360
        if angle_deg < 0:
            angle_deg += 360
        
        # Determine direction (8 directions)
        if 337.5 <= angle_deg or angle_deg < 22.5:
            direction = "đi sang phải"
        elif 22.5 <= angle_deg < 67.5:
            direction = "đi phải lùi"
        elif 67.5 <= angle_deg < 112.5:
            direction = "đi lùi"
        elif 112.5 <= angle_deg < 157.5:
            direction = "đi trái lùi"
        elif 157.5 <= angle_deg < 202.5:
            direction = "đi sang trái"
        elif 202.5 <= angle_deg < 247.5:
            direction = "đi chéo trái đến"
        elif 247.5 <= angle_deg < 292.5:
            direction = "lên đến"
        else:  # 292.5 <= angle_deg < 337.5
            direction = "đi chéo phải đến"
        
        # Check distance change (approaching or moving away)
        if first_frame['distance'] and last_frame['distance']:
            distance_change = last_frame['distance'] - first_frame['distance']
            
            if distance_change < -0.3:  # Approaching by more than 30cm
                direction += "  tiến lại gần"
            elif distance_change > 0.3:  # Moving away by more than 30cm
                direction += " và đang ra xa"
        
        return direction, speed

    def get_tracked_object_id(self, det, current_detections):
        """Find the object ID for a given detection"""
        for obj_id, obj_data in self.tracked_objects.items():
            last_bbox = obj_data['history'][-1]['bbox']
            if self.calculate_iou(det['bbox'], last_bbox) > 0.5:
                return obj_id
        return None

    def process_frame(self, frame):
        current_time = time.time()
        fps = 1 / (current_time - self.prev_time) if (current_time - self.prev_time) > 0 else 0
        self.prev_time = current_time

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        
        # Use the new detect_with_distance method
        detections = self.ai_models.detect_with_distance(frame)
        
        # Update object tracking
        self.update_tracking(detections, current_time)

        has_immediate_danger = False
        has_far_danger = False
        danger_count = 0
        far_danger_count = 0
        closest_danger_distance = float('inf')
        closest_danger_name = ""
        closest_danger_direction = None
        closest_danger_obj_id = None
        closest_far_danger_distance = float('inf')
        closest_far_danger_name = ""
        closest_far_danger_direction = None
        closest_far_danger_obj_id = None

        for det in detections:
            conf = det['confidence']
            
            if conf < config.CONF_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, det['bbox'])
            class_id = det['class_id']
            distance = det['distance_m']
            
            # Get Vietnamese name directly using class_id
            viet_name = config.COCO_CLASSES.get(class_id, f"ID:{class_id}")
            
            # Get object ID for tracking
            obj_id = self.get_tracked_object_id(det, detections)
            
            # Get direction if object is tracked
            direction, speed = None, None
            if obj_id is not None:
                direction, speed = self.predict_direction(obj_id)
            
            # Check if this is a dangerous object
            is_dangerous_class = class_id in config.DANGEROUS_IDS
            is_within_danger_distance = distance is not None and distance <= config.DANGER_DISTANCE
            is_beyond_danger_distance = distance is not None and distance > config.DANGER_DISTANCE
            
            # Immediate danger (within 1 meter)
            if is_dangerous_class and is_within_danger_distance:
                has_immediate_danger = True
                danger_count += 1

                # Track closest immediate danger
                if distance < closest_danger_distance:
                    closest_danger_distance = distance
                    closest_danger_name = viet_name
                    closest_danger_direction = direction
                    closest_danger_obj_id = obj_id

                # Draw red rectangle for immediate danger
                cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_DANGER, 2)
                
                # Add direction to label if available
                if direction:
                    label = f"{viet_name}: {conf:.2f} - {distance:.2f}m ({direction})"
                else:
                    label = f"{viet_name}: {conf:.2f} - {distance:.2f}m"
                
                frame = self.put_text_vietnamese(frame, label, (x1, y1 - 25), (255, 0, 0))
                
            # Far danger (beyond 1 meter) - ALL dangerous objects beyond 1m
            elif is_dangerous_class and is_beyond_danger_distance:
                has_far_danger = True
                far_danger_count += 1
                
                # Track closest far danger
                if distance < closest_far_danger_distance:
                    closest_far_danger_distance = distance
                    closest_far_danger_name = viet_name
                    closest_far_danger_direction = direction
                    closest_far_danger_obj_id = obj_id
                
                # Draw orange rectangle for warning
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                
                # Add direction to label if available
                if direction:
                    label = f"{viet_name}: {conf:.2f} - {distance:.2f}m ({direction})"
                else:
                    label = f"{viet_name}: {conf:.2f} - {distance:.2f}m"
                
                frame = self.put_text_vietnamese(frame, label, (x1, y1 - 25), (0, 165, 255))
                
            # Dangerous object but no distance info
            elif is_dangerous_class:
                # Draw orange for dangerous objects without distance
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                label = f"{viet_name}: {conf:.2f}"
                frame = self.put_text_vietnamese(frame, label, (x1, y1 - 25), (0, 165, 255))
                
            else:
                # Safe object - draw green
                cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_SAFE, 2)
                if distance:
                    label = f"{viet_name}: {conf:.2f} - {distance:.2f}m"
                else:
                    label = f"{viet_name}: {conf:.2f}"
                frame = self.put_text_vietnamese(frame, label, (x1, y1 - 25), (0, 255, 0))

        # Priority 1: Immediate danger alarm (within 1 meter)
        if has_immediate_danger:
            if current_time - self.last_danger_time > config.DANGER_AUDIO_INTERVAL:
                # Build warning with direction
                warning_text = f"CẢNH BÁO! Có {closest_danger_name} rất gần, cách {closest_danger_distance:.1f} mét"
                
                # Add direction info if available (but skip "moving away")
                if closest_danger_direction and "ra xa" not in closest_danger_direction:
                    warning_text += f", {closest_danger_direction}"
                
                warning_text += "."
                
                self.speak_thread(warning_text)
                self.last_danger_time = current_time
        
        # Priority 2: Far danger warning (beyond 1 meter) - only if no immediate danger
        elif has_far_danger:
            if current_time - self.last_warning_time > config.AUDIO_INTERVAL:
                # Build warning with direction
                warning_text = f"Chú ý! Có {closest_far_danger_name} phía trước, cách {closest_far_danger_distance:.1f} mét"
                
                # Add direction info if available (but skip "moving away")
                if closest_far_danger_direction and "ra xa" not in closest_far_danger_direction:
                    warning_text += f", {closest_far_danger_direction}"
                
                warning_text += "."
                
                self.speak_thread(warning_text)
                self.last_warning_time = current_time
        
        # Priority 3: Caption system - only if no dangers
        else:
            self.frame_counter += 1
            if self.frame_counter % config.CAPTION_INTERVAL == 0:
                pil_image = Image.fromarray(frame_rgb)
                english_caption = self.ai_models.generate_caption(pil_image)
                self.current_caption = self.translator.translate(english_caption)

            if self.current_caption and current_time - self.last_caption_time > config.AUDIO_INTERVAL:
                self.speak_thread(self.current_caption)
                self.last_caption_time = current_time

        # Display current caption
        if self.current_caption:
            frame = self.put_text_vietnamese(frame, self.current_caption, (10, 30), (255, 255, 255))

        # Display metrics
        frame = self.put_text_vietnamese(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 90), (255, 255, 0))
        frame = self.put_text_vietnamese(frame, f"Nguy hiểm gần: {danger_count}", (10, frame.shape[0] - 60), (255, 0, 0))
        frame = self.put_text_vietnamese(frame, f"Cảnh báo xa: {far_danger_count}", (10, frame.shape[0] - 30), (0, 165, 255))
        
        # Display closest immediate danger distance with direction
        if has_immediate_danger and closest_danger_distance != float('inf'):
            danger_text = f"Nguy hiểm: {closest_danger_distance:.2f}m"
            if closest_danger_direction:
                danger_text += f" ({closest_danger_direction})"
            frame = self.put_text_vietnamese(
                frame, 
                danger_text, 
                (10, frame.shape[0] - 120), 
                (255, 0, 0)
            )
        # Display closest far danger distance with direction
        elif has_far_danger and closest_far_danger_distance != float('inf'):
            warning_text = f"Cảnh báo: {closest_far_danger_distance:.2f}m"
            if closest_far_danger_direction:
                warning_text += f" ({closest_far_danger_direction})"
            frame = self.put_text_vietnamese(
                frame, 
                warning_text, 
                (10, frame.shape[0] - 120), 
                (0, 165, 255)
            )

        metrics = {
            "fps": fps,
            "danger_count": danger_count,
            "far_danger_count": far_danger_count,
            "caption": self.current_caption,
            "detections": detections,
            "closest_danger_distance": closest_danger_distance if closest_danger_distance != float('inf') else None,
            "closest_far_danger_distance": closest_far_danger_distance if closest_far_danger_distance != float('inf') else None,
            "closest_danger_direction": closest_danger_direction,
            "closest_far_danger_direction": closest_far_danger_direction,
            "tracked_objects_count": len(self.tracked_objects)
        }

        return frame, metrics