import streamlit as st
import cv2
import importlib

# Module imports
models_module = importlib.import_module("02_models")
processor_module = importlib.import_module("03_processor")

# 1. Page Configuration
st.set_page_config(
    page_title="AI Visual Assistant",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a "Dark Mode" Dashboard look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #4a4a4a;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_models():
    return models_module.AIModels()

def detect_available_cameras(max_test=10):
    """Detect available camera devices"""
    available_cameras = []
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_cameras.append(i)
            cap.release()
    return available_cameras

def get_camera_name(index):
    """Get user camera names"""
    camera_names = {
        0: "📷 Camera 0 (Built-in/Default)",
        1: "📹 Camera 1 (External USB)",
        2: "🎥 Camera 2",
        3: "📸 Camera 3",
    }
    return camera_names.get(index, f"📷 Camera {index}")

def main():
    # --- SIDEBAR GUI ---
    with st.sidebar:
        st.title("⚙️ Điều khiển")
        st.info("Hệ thống Hỗ trợ Thị giác & Cảnh báo An toàn")
        
        # Camera Selection
        st.subheader("🎥 Chọn Camera")
        
        # Detect cameras button
        if st.button("🔍 Quét Camera", use_container_width=True):
            with st.spinner("Đang quét camera..."):
                st.session_state['available_cameras'] = detect_available_cameras()
        
        # Initialize available cameras in session state
        if 'available_cameras' not in st.session_state:
            st.session_state['available_cameras'] = detect_available_cameras()
        
        available_cameras = st.session_state['available_cameras']
        
        if available_cameras:
            st.success(f"Tìm thấy {len(available_cameras)} camera")
            
            # Create camera options with friendly names
            camera_options = {get_camera_name(idx): idx for idx in available_cameras}
            
            selected_camera_name = st.selectbox(
                "Chọn thiết bị:",
                options=list(camera_options.keys()),
                index=0
            )
            
            selected_camera = camera_options[selected_camera_name]
            
            # Store in session state
            if 'selected_camera' not in st.session_state:
                st.session_state['selected_camera'] = selected_camera
            else:
                # If user changed camera while running, stop video first
                if st.session_state['selected_camera'] != selected_camera:
                    if st.session_state.get('run_video', False):
                        st.warning("⚠️ Đang dừng camera để chuyển đổi...")
                        st.session_state['run_video'] = False
                    st.session_state['selected_camera'] = selected_camera
        else:
            st.error(" Không tìm thấy camera nào!")
            st.info("Vui lòng kiểm tra:\n- Camera đã kết nối\n- Quyền truy cập camera\n- Camera không bị ứng dụng khác sử dụng")
            selected_camera = 0
        
        st.divider()
        
        # Start/Stop Buttons
        st.subheader("🎬 Điều khiển Video")
        col_start, col_stop = st.columns(2)
        with col_start:
            start_btn = st.button("▶️ Start", use_container_width=True, type="primary")
        with col_stop:
            stop_btn = st.button("⏹️ Stop", use_container_width=True)
            
        st.divider()
        
        # Configuration
        st.subheader("⚙️ Thông số cấu hình")
        conf_threshold = st.slider("Độ nhạy (Confidence)", 0.0, 1.0, 0.5, 0.05)
        
        # Camera settings
        with st.expander("📐 Cài đặt Camera"):
            camera_width = st.number_input("Độ rộng", min_value=320, max_value=1920, value=640, step=160)
            camera_height = st.number_input("Độ cao", min_value=240, max_value=1080, value=480, step=120)
            camera_fps = st.number_input("FPS", min_value=15, max_value=60, value=30, step=5)
        
        st.divider()
        st.caption("Phiên bản: 1.0.3")
        st.caption(f"Camera hiện tại: {st.session_state.get('selected_camera', 0)}")

    # --- MAIN DASHBOARD GUI ---
    st.title("AI Visual Assistant")
    
    # Session State management
    if 'run_video' not in st.session_state:
        st.session_state['run_video'] = False
    if start_btn:
        st.session_state['run_video'] = True
    if stop_btn:
        st.session_state['run_video'] = False

    # Layout for Video and Metrics
    col_video, col_metrics = st.columns([2.5, 1])

    with col_video:
        # Using a container to keep the video area stable
        video_container = st.container(border=True)
        video_placeholder = video_container.empty()

    with col_metrics:
        st.subheader("📊 Dữ liệu Thời gian thực")
        caption_box = st.empty()
        
        # Metric cards
        st.subheader("📈 Thông số")
        fps_placeholder = st.empty()
        danger_placeholder = st.empty()
        warning_placeholder = st.empty()
        distance_placeholder = st.empty()

    # --- LOGIC ---
    if st.session_state['run_video']:
        try:
            ai_models = load_models()
            processor = processor_module.VideoProcessor(ai_models)
            
            # Use selected camera
            camera_index = st.session_state.get('selected_camera', 0)
            cap = cv2.VideoCapture(camera_index)
            
            if not cap.isOpened():
                st.error(f" Không thể mở camera {camera_index}")
                st.session_state['run_video'] = False
                return
            
            # Set camera properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
            cap.set(cv2.CAP_PROP_FPS, camera_fps)
            
            # Update confidence threshold in processor if needed
            # processor.conf_threshold = conf_threshold  # Add this if you want dynamic threshold

            while st.session_state['run_video']:
                ret, frame = cap.read()
                if not ret:
                    st.error(" Không thể đọc khung hình từ camera")
                    break

                # Process frame
                processed_frame, metrics = processor.process_frame(frame)
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

                # Update GUI elements
                video_placeholder.image(frame_rgb, use_container_width=True)
                
                # Caption box
                if metrics['caption']:
                    caption_box.info(f"** Mô tả cảnh:**\n\n{metrics['caption']}")
                else:
                    caption_box.info("** Mô tả cảnh:**\n\nĐang phân tích...")
                
                # Metrics
                fps_placeholder.metric(
                    label=" Tốc độ (FPS)", 
                    value=f"{metrics['fps']:.1f}",
                    delta=None
                )
                
                danger_placeholder.metric(
                    label=" Nguy hiểm gần (<1m)", 
                    value=metrics["danger_count"],
                    delta=f"{metrics['danger_count']} vật thể" if metrics['danger_count'] > 0 else None,
                    delta_color="inverse"
                )
                
                warning_placeholder.metric(
                    label=" Cảnh báo xa (>1m)", 
                    value=metrics.get("far_danger_count", 0),
                    delta=f"{metrics.get('far_danger_count', 0)} vật thể" if metrics.get('far_danger_count', 0) > 0 else None,
                    delta_color="off"
                )
                
                # Distance info
                if metrics.get('closest_danger_distance'):
                    distance_placeholder.error(
                        f" **Khoảng cách gần nhất:** {metrics['closest_danger_distance']:.2f}m"
                    )
                elif metrics.get('closest_far_danger_distance'):
                    distance_placeholder.warning(
                        f" **Khoảng cách cảnh báo:** {metrics['closest_far_danger_distance']:.2f}m"
                    )
                else:
                    distance_placeholder.success("✅ An toàn")

            cap.release()
            
        except Exception as e:
            st.error(f" Lỗi: {str(e)}")
            st.session_state['run_video'] = False
            
    else:
        video_placeholder.warning("⚠️ Camera đang tắt. Nhấn '▶️ Start' ở thanh bên trái để bắt đầu.")
        caption_box.info("** Mô tả cảnh:**\n\nChưa có dữ liệu phân tích")
        fps_placeholder.metric(" Tốc độ (FPS)", "0.0")
        danger_placeholder.metric(" Nguy hiểm gần (<1m)", "0")
        warning_placeholder.metric(" Cảnh báo xa (>1m)", "0")
        distance_placeholder.info(" **Khoảng cách:** Chưa có dữ liệu")

if __name__ == "__main__":
    main()