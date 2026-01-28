# Kiến trúc Hệ thống

## Mục lục

1. [Tổng quan kiến trúc](#1-tổng-quan-kiến-trúc)
2. [Luồng dữ liệu (Data Flow)](#2-luồng-dữ-liệu-data-flow)
3. [Các thành phần chính](#3-các-thành-phần-chính)
4. [Logic xử lý ưu tiên](#4-logic-xử-lý-ưu-tiên)
5. [Cơ chế xử lý âm thanh](#5-cơ-chế-xử-lý-âm-thanh)
6. [Sơ đồ lớp (Class Diagram)](#6-sơ-đồ-lớp-class-diagram)

---

## 1. Tổng quan kiến trúc

Hệ thống được thiết kế theo mô hình **Pipeline Processing** với các module độc lập:

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Webcam    │────▶│   YOLO11s   │────▶│  Processor  │────▶│  Streamlit  │
│   Input     │     │  Detection  │     │   + Audio   │     │     UI      │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  ViT-GPT2   │
                    │  Captioning │
                    └─────────────┘
```

### Đặc điểm thiết kế:

| Đặc điểm | Mô tả |
|----------|-------|
| **Modular** | Mỗi file Python đảm nhiệm một chức năng riêng biệt |
| **GPU-First** | Tất cả inference chạy trên CUDA GPU |
| **Non-Blocking Audio** | Âm thanh phát trong thread riêng, không ảnh hưởng FPS |
| **Memory-Efficient** | Audio stream qua RAM, không ghi file |

---

## 2. Luồng dữ liệu (Data Flow)

### 2.1. Luồng xử lý mỗi frame

```
Frame từ Webcam (BGR)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│                     YOLO11s Detection                          │
│  Input: Frame BGR (640x480)                                    │
│  Output: List[BoundingBox(x1,y1,x2,y2, class_id, confidence)] │
│  Device: CUDA:0                                                │
│  Time: ~15-20ms                                                │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│                    Danger Classification                       │
│  IF class_id IN DANGEROUS_IDS:                                 │
│      → Draw RED box                                            │
│      → Set has_danger = True                                   │
│      → Prepare warning text                                    │
│  ELSE:                                                         │
│      → Ignore (không vẽ box cho vật an toàn)                   │
└───────────────────────────────────────────────────────────────┘
        │
        ├─────────────────────────────────────────┐
        ▼                                         ▼
┌─────────────────────┐               ┌─────────────────────────┐
│  IF has_danger:     │               │  IF NOT has_danger:     │
│  → Audio Warning    │               │  → Every 30 frames:     │
│  (Repeat every 5s)  │               │    → ViT-GPT2 Caption   │
└─────────────────────┘               │    → Translate to VI    │
                                      │    → Audio Caption      │
                                      │    (Repeat every 5s)    │
                                      └─────────────────────────┘
        │                                         │
        └────────────────────┬────────────────────┘
                             ▼
                    ┌─────────────────┐
                    │  Render UI:     │
                    │  - Bounding Box │
                    │  - Caption Text │
                    │  - FPS Counter  │
                    │  - Danger Count │
                    └─────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  Streamlit      │
                    │  Display        │
                    └─────────────────┘
```

### 2.2. Chi tiết từng bước

| Bước | Module | Input | Output | Thời gian |
|------|--------|-------|--------|-----------|
| 1 | `cv2.VideoCapture` | Webcam stream | BGR Frame (numpy) | ~33ms (30 FPS) |
| 2 | `YOLO.predict()` | BGR Frame | Detection Results | ~15-20ms |
| 3 | `Danger Check` | Detection Results | has_danger flag | <1ms |
| 4 | `ViT-GPT2` (mỗi 30 frames) | RGB PIL Image | English Caption | ~100-150ms |
| 5 | `GoogleTranslator` | English Text | Vietnamese Text | ~50-100ms |
| 6 | `gTTS + pygame` | Vietnamese Text | Audio Stream | Async (thread) |
| 7 | `PIL ImageDraw` | Frame + Text | Annotated Frame | ~5ms |
| 8 | `Streamlit` | RGB Frame | Web Display | ~10ms |

---

## 3. Các thành phần chính

### 3.1. Module `01_config.py` - Cấu hình hệ thống

```python
# Model paths
MODEL_YOLO_PATH = "yolo11s.pt"
MODEL_CAPTION_NAME = "nlpconnect/vit-gpt2-image-captioning"

# 80 COCO Classes với tên tiếng Việt
COCO_CLASSES = {
    0: "Người",
    1: "Xe đạp",
    2: "Ô tô",
    # ... 80 classes
}

# Danh sách ID nguy hiểm
DANGEROUS_IDS = [0, 1, 2, 3, 5, 6, 7, 8, 43, 76]
# 0: Người, 1: Xe đạp, 2: Ô tô, 3: Xe máy, 5: Xe buýt,
# 6: Tàu hỏa, 7: Xe tải, 8: Thuyền, 43: Dao, 76: Kéo

# Thresholds
CONF_THRESHOLD = 0.5      # Ngưỡng confidence cho detection
CAPTION_INTERVAL = 30     # Chạy captioning mỗi 30 frames
AUDIO_INTERVAL = 5.0      # Khoảng cách tối thiểu giữa các audio (giây)

# UI
COLOR_DANGER = (0, 0, 255)  # Đỏ (BGR)
COLOR_SAFE = (0, 255, 0)    # Xanh lá (BGR)
FONT_PATH = "font.ttf"
```

### 3.2. Module `02_models.py` - AI Models

```python
class AIModels:
    def __init__(self):
        # Kiểm tra CUDA bắt buộc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA NOT DETECTED...")
        
        # Load YOLO lên GPU
        self.yolo_model = YOLO("yolo11s.pt")
        self.yolo_model.to(torch.device("cuda:0"))
        
        # Load ViT-GPT2 lên GPU
        self.caption_pipeline = pipeline(
            task="image-to-text",
            model="nlpconnect/vit-gpt2-image-captioning",
            device=0  # CUDA:0
        )
    
    def detect_objects(self, image):
        return self.yolo_model(image, device=0)
    
    def generate_caption(self, pil_image):
        result = self.caption_pipeline(pil_image)
        return result[0]["generated_text"]
```

### 3.3. Module `03_processor.py` - Video & Audio Processing

```python
class VideoProcessor:
    def __init__(self, ai_models):
        self.ai_models = ai_models
        self.translator = GoogleTranslator(source='auto', target='vi')
        self.font = ImageFont.truetype("font.ttf", 20)
        pygame.mixer.init()
        
        # Timers
        self.last_danger_time = 0.0
        self.last_caption_time = 0.0
        self.frame_counter = 0
    
    def speak_thread(self, text):
        # Non-blocking TTS với memory stream
        ...
    
    def put_text_vietnamese(self, image, text, position, color):
        # Render Unicode text với PIL
        ...
    
    def process_frame(self, frame):
        # Main processing pipeline
        ...
        return processed_frame, metrics
```

### 3.4. Module `04_main.py` - Streamlit UI

```python
@st.cache_resource
def load_models():
    return AIModels()  # Cached, chỉ load 1 lần

def main():
    st.title("Hệ thống Trợ lý Thị giác...")
    
    ai_models = load_models()
    processor = VideoProcessor(ai_models)
    
    # Layout 2 cột
    col1, col2 = st.columns([1, 1.5])
    
    # Video loop
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        processed_frame, metrics = processor.process_frame(frame)
        
        # Update UI
        video_placeholder.image(processed_frame)
        fps_placeholder.metric("FPS", metrics["fps"])
        ...
```

---

## 4. Logic xử lý ưu tiên

### 4.1. Hệ thống ưu tiên 2 nhánh

Hệ thống sử dụng **Priority-based Branching**:

```
                    ┌─────────────────────────────────────┐
                    │         Frame Processing            │
                    └─────────────────────────────────────┘
                                    │
                                    ▼
                    ┌─────────────────────────────────────┐
                    │      YOLO Detection Results         │
                    └─────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
        ┌───────────────────────┐       ┌───────────────────────┐
        │   NHÁNH AN TOÀN       │       │   NHÁNH NGUY HIỂM     │
        │   (Safety Branch)     │       │   (Danger Branch)     │
        │   Priority: LOW       │       │   Priority: HIGH      │
        └───────────────────────┘       └───────────────────────┘
                    │                               │
                    ▼                               ▼
        ┌───────────────────────┐       ┌───────────────────────┐
        │ • Chạy Caption mỗi   │       │ • Vẽ box ĐỎ          │
        │   30 frames          │       │ • Phát cảnh báo ngay │
        │ • Dịch sang tiếng    │       │ • Repeat mỗi 5 giây  │
        │   Việt               │       │                       │
        │ • Đọc mô tả cảnh     │       │ "CẢNH BÁO! Có [X]    │
        │   (nếu im > 5s)      │       │  phía trước."        │
        └───────────────────────┘       └───────────────────────┘
```

### 4.2. Quy tắc ưu tiên

| Điều kiện | Hành động | Ưu tiên |
|-----------|-----------|---------|
| Phát hiện vật nguy hiểm | Phát cảnh báo tức thì | **CAO** |
| Đang phát audio | Không phát audio mới | - |
| Chưa đủ 5 giây từ lần phát trước | Bỏ qua | - |
| Không có nguy hiểm + Frame % 30 == 0 | Chạy captioning | THẤP |
| Caption sẵn sàng + Im lặng > 5s | Đọc caption | THẤP |

### 4.3. Danh sách vật thể nguy hiểm

```python
DANGEROUS_IDS = [
    0,   # Người - cần cảnh báo va chạm
    1,   # Xe đạp
    2,   # Ô tô
    3,   # Xe máy
    5,   # Xe buýt
    6,   # Tàu hỏa
    7,   # Xe tải
    8,   # Thuyền
    43,  # Dao - vật sắc nhọn
    76,  # Kéo - vật sắc nhọn
]
```

---

## 5. Cơ chế xử lý âm thanh

### 5.1. Vấn đề File Locking trên Windows

**Vấn đề ban đầu:**
```python
# Code gây lỗi
tts.save("alert.mp3")           # Ghi file
pygame.mixer.music.load("alert.mp3")  # pygame lock file
pygame.mixer.music.play()

# Lần tiếp theo:
tts.save("alert.mp3")  # FAIL! File đang bị lock bởi pygame
```

**Hậu quả:**
- Lần cảnh báo đầu tiên thành công
- Các lần sau thất bại (im lặng)
- Không có exception rõ ràng

### 5.2. Giải pháp: Memory Stream (RAM Buffer)

```python
import io
from gtts import gTTS
import pygame

def speak_thread(self, text):
    def speak():
        try:
            if pygame.mixer.music.get_busy():
                return  # Không overlap audio
            
            # Tạo TTS
            tts = gTTS(text=text, lang='vi')
            
            # Ghi vào RAM thay vì file
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)  # Reset con trỏ về đầu
            
            # Load từ RAM
            pygame.mixer.music.load(fp)
            pygame.mixer.music.play()
            
            # Chờ phát xong
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
                
        except Exception as e:
            print(f"Audio Error: {e}")
    
    # Chạy trong daemon thread
    thread = threading.Thread(target=speak, daemon=True)
    thread.start()
```

### 5.3. Lợi ích của Memory Stream

| Khía cạnh | File-based | Memory Stream |
|-----------|------------|---------------|
| File Locking | ❌ Có vấn đề | ✅ Không có |
| Tốc độ | Chậm (I/O disk) | Nhanh (RAM) |
| Cleanup | Cần xóa file | Tự động GC |
| Thread Safety | Phức tạp | Đơn giản |

### 5.4. Cơ chế chống overlap

```python
if pygame.mixer.music.get_busy():
    return  # Đang phát → bỏ qua request mới
```

Kết hợp với `AUDIO_INTERVAL = 5.0` giây, đảm bảo:
- Không phát chồng audio
- Không spam cảnh báo liên tục
- Người dùng có thời gian phản ứng

---

## 6. Sơ đồ lớp (Class Diagram)

```
┌─────────────────────────────────────────────────────────────────┐
│                           01_config                              │
├─────────────────────────────────────────────────────────────────┤
│ + MODEL_YOLO_PATH: str                                          │
│ + MODEL_CAPTION_NAME: str                                       │
│ + COCO_CLASSES: Dict[int, str]                                  │
│ + DANGEROUS_IDS: List[int]                                      │
│ + CONF_THRESHOLD: float                                         │
│ + CAPTION_INTERVAL: int                                         │
│ + AUDIO_INTERVAL: float                                         │
│ + COLOR_DANGER: Tuple[int, int, int]                            │
│ + COLOR_SAFE: Tuple[int, int, int]                              │
│ + FONT_PATH: str                                                │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                           AIModels                               │
├─────────────────────────────────────────────────────────────────┤
│ - device: torch.device                                          │
│ - yolo_model: YOLO                                              │
│ - caption_pipeline: Pipeline                                    │
├─────────────────────────────────────────────────────────────────┤
│ + __init__()                                                    │
│ + detect_objects(image: np.ndarray) -> Results                  │
│ + generate_caption(image: PIL.Image) -> str                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ uses
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        VideoProcessor                            │
├─────────────────────────────────────────────────────────────────┤
│ - ai_models: AIModels                                           │
│ - translator: GoogleTranslator                                  │
│ - font: ImageFont                                               │
│ - frame_counter: int                                            │
│ - current_caption: str                                          │
│ - last_danger_time: float                                       │
│ - last_caption_time: float                                      │
│ - prev_time: float                                              │
├─────────────────────────────────────────────────────────────────┤
│ + __init__(ai_models: AIModels)                                 │
│ + put_text_vietnamese(image, text, position, color) -> np.array │
│ + speak_thread(text: str) -> None                               │
│ + process_frame(frame: np.ndarray) -> Tuple[np.ndarray, dict]   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ uses
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Streamlit App                            │
├─────────────────────────────────────────────────────────────────┤
│ + load_models() -> AIModels  [@st.cache_resource]               │
│ + main() -> None                                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Tóm tắt

Kiến trúc hệ thống được thiết kế với các nguyên tắc:

1. **Separation of Concerns**: Mỗi module một trách nhiệm
2. **GPU-First**: Tận dụng CUDA cho inference
3. **Priority-based Processing**: Ưu tiên cảnh báo nguy hiểm
4. **Non-blocking I/O**: Audio chạy async trong thread riêng
5. **Memory-Efficient**: Sử dụng RAM buffer thay vì file I/O

---

*Tài liệu được cập nhật: Tháng 1, 2026*

