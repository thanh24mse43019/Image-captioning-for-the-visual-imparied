# Công nghệ Sử dụng (Technology Stack)

## Mục lục

1. [Tổng quan công nghệ](#1-tổng-quan-công-nghệ)
2. [YOLO11s - Object Detection](#2-yolo11s---object-detection)
3. [ViT-GPT2 - Image Captioning](#3-vit-gpt2---image-captioning)
4. [Google Text-to-Speech (gTTS)](#4-google-text-to-speech-gtts)
5. [Deep Translator](#5-deep-translator)
6. [Streamlit](#6-streamlit)
7. [Các thư viện hỗ trợ](#7-các-thư-viện-hỗ-trợ)

---

## 1. Tổng quan công nghệ

### Technology Stack Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        PRESENTATION LAYER                        │
│                                                                  │
│    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    │
│    │  Streamlit   │    │    PIL       │    │   OpenCV     │    │
│    │  (Web UI)    │    │  (Font/Text) │    │  (Video I/O) │    │
│    └──────────────┘    └──────────────┘    └──────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        PROCESSING LAYER                          │
│                                                                  │
│    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    │
│    │   YOLO11s    │    │   ViT-GPT2   │    │    gTTS      │    │
│    │ (Detection)  │    │ (Captioning) │    │   (Voice)    │    │
│    └──────────────┘    └──────────────┘    └──────────────┘    │
│                                                                  │
│    ┌──────────────┐    ┌──────────────┐                         │
│    │Deep Translator│   │   pygame     │                         │
│    │ (Translation) │   │   (Audio)    │                         │
│    └──────────────┘    └──────────────┘                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                        INFRASTRUCTURE LAYER                      │
│                                                                  │
│    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    │
│    │   PyTorch    │    │    CUDA      │    │    NumPy     │    │
│    │  (ML Engine) │    │   (GPU)      │    │   (Arrays)   │    │
│    └──────────────┘    └──────────────┘    └──────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

### Bảng tổng hợp công nghệ

| Thành phần | Công nghệ | Phiên bản | Mục đích |
|------------|-----------|-----------|----------|
| Object Detection | YOLO11s | 8.3.x | Nhận diện 80 lớp vật thể |
| Image Captioning | ViT-GPT2 | - | Mô tả cảnh bằng ngôn ngữ |
| ML Framework | PyTorch | ≥2.6 | Deep Learning engine |
| GPU Acceleration | CUDA | 12.4 | Tăng tốc inference |
| Text-to-Speech | gTTS | 2.5.x | Chuyển văn bản thành giọng nói |
| Translation | Deep Translator | 1.11.x | Dịch Anh → Việt |
| Audio Playback | pygame | 2.5.x | Phát audio |
| Web Framework | Streamlit | 1.52.x | Giao diện người dùng |
| Image Processing | OpenCV | 4.11.x | Xử lý video/ảnh |
| Font Rendering | PIL/Pillow | 12.x | Hiển thị tiếng Việt |

---

## 2. YOLO11s - Object Detection

### 2.1. Giới thiệu YOLO

**YOLO (You Only Look Once)** là kiến trúc neural network cho bài toán Object Detection, nổi tiếng với tốc độ inference cực nhanh do xử lý toàn bộ ảnh trong một lần forward pass.

### 2.2. Tại sao chọn YOLO11s?

| Tiêu chí | YOLO11n | **YOLO11s** | YOLO11m | YOLO11l |
|----------|---------|-------------|---------|---------|
| Tham số | 2.6M | **9.4M** | 20.1M | 25.3M |
| FLOPs | 6.5B | **21.5B** | 68.0B | 86.9B |
| mAP@50-95 | 39.5% | **47.0%** | 51.5% | 53.4% |
| Speed (T4) | 1.5ms | **2.5ms** | 4.7ms | 5.8ms |

**Lý do chọn YOLO11s:**
- **Cân bằng tốc độ/độ chính xác**: 47% mAP với chỉ 2.5ms inference
- **Phù hợp RTX 3050**: VRAM 6GB đủ chạy mượt
- **Real-time**: Đạt 30+ FPS trên webcam

### 2.3. COCO Dataset

YOLO11s được pretrain trên **COCO (Common Objects in Context)** với 80 lớp vật thể:

```
Người & Phương tiện: person, bicycle, car, motorcycle, bus, train, truck, boat
Động vật: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
Đồ vật: backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard...
Nội thất: chair, couch, potted plant, bed, dining table, toilet...
Điện tử: tv, laptop, mouse, remote, keyboard, cell phone...
Đồ ăn: banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza...
Dụng cụ: bottle, wine glass, cup, fork, knife, spoon, bowl...
```

### 2.4. Kiến trúc YOLO11

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT (640x640x3)                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         BACKBONE                                 │
│                                                                  │
│    ┌──────────┐    ┌──────────┐    ┌──────────┐                │
│    │  Conv    │───▶│  C3k2    │───▶│  SPPF    │                │
│    │  Layers  │    │  Blocks  │    │  Module  │                │
│    └──────────┘    └──────────┘    └──────────┘                │
│                                                                  │
│    Feature Extraction: Extract multi-scale features             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                           NECK                                   │
│                                                                  │
│    ┌──────────┐    ┌──────────┐    ┌──────────┐                │
│    │   FPN    │◀──▶│   PAN    │◀──▶│  C2PSA   │                │
│    │  (Top-   │    │ (Bottom- │    │  Blocks  │                │
│    │   Down)  │    │    Up)   │    │          │                │
│    └──────────┘    └──────────┘    └──────────┘                │
│                                                                  │
│    Feature Pyramid: Multi-scale feature fusion                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                           HEAD                                   │
│                                                                  │
│    ┌──────────────────────────────────────────────┐             │
│    │            Decoupled Head                     │             │
│    │                                               │             │
│    │  ┌─────────────┐    ┌─────────────────────┐  │             │
│    │  │ Classification│   │ Bounding Box Reg.  │  │             │
│    │  │   Branch     │   │     Branch          │  │             │
│    │  └─────────────┘    └─────────────────────┘  │             │
│    └──────────────────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                          OUTPUT                                  │
│    [x1, y1, x2, y2, class_id, confidence] × N detections        │
└─────────────────────────────────────────────────────────────────┘
```

### 2.5. Sử dụng trong dự án

```python
from ultralytics import YOLO

# Load model
model = YOLO("yolo11s.pt")
model.to("cuda:0")

# Inference
results = model(frame, device=0)

# Parse results
for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = result.names[class_id]
```

---

## 3. ViT-GPT2 - Image Captioning

### 3.1. Giới thiệu

**ViT-GPT2** là mô hình **Encoder-Decoder** cho bài toán Image Captioning:
- **Encoder**: Vision Transformer (ViT) - Trích xuất features từ ảnh
- **Decoder**: GPT-2 - Sinh caption từ features

### 3.2. Kiến trúc Encoder-Decoder

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT IMAGE                              │
│                        (224 x 224 x 3)                          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    VISION TRANSFORMER (ViT)                      │
│                        [ENCODER]                                 │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │                    Patch Embedding                          │ │
│  │   Image → 16x16 patches → Linear Projection → Tokens       │ │
│  │   (224/16 = 14) → 14×14 = 196 tokens + 1 [CLS] = 197       │ │
│  └────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│                              ▼                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │              Transformer Encoder Blocks (×12)               │ │
│  │                                                             │ │
│  │    ┌─────────────────────────────────────────────────┐     │ │
│  │    │  Multi-Head Self-Attention                      │     │ │
│  │    │  ↓                                              │     │ │
│  │    │  Layer Norm + Residual                          │     │ │
│  │    │  ↓                                              │     │ │
│  │    │  Feed Forward Network (MLP)                     │     │ │
│  │    │  ↓                                              │     │ │
│  │    │  Layer Norm + Residual                          │     │ │
│  │    └─────────────────────────────────────────────────┘     │ │
│  └────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│                              ▼                                   │
│              Image Features: [197 × 768]                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ Cross-Attention
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                          GPT-2                                   │
│                        [DECODER]                                 │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │              Transformer Decoder Blocks (×12)               │ │
│  │                                                             │ │
│  │    ┌─────────────────────────────────────────────────┐     │ │
│  │    │  Masked Self-Attention (Causal)                 │     │ │
│  │    │  ↓                                              │     │ │
│  │    │  Cross-Attention (to ViT features)              │     │ │
│  │    │  ↓                                              │     │ │
│  │    │  Feed Forward Network                           │     │ │
│  │    └─────────────────────────────────────────────────┘     │ │
│  └────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│                              ▼                                   │
│                    Token Probabilities                           │
│                              │                                   │
│                              ▼                                   │
│                   Autoregressive Decoding                        │
│          "a" → "a man" → "a man riding" → "a man riding a"...   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       OUTPUT CAPTION                             │
│            "a man riding a bicycle on a street"                  │
└─────────────────────────────────────────────────────────────────┘
```

### 3.3. Vision Transformer (ViT) - Chi tiết

**Ý tưởng cốt lõi**: Áp dụng Transformer (vốn dành cho NLP) cho Computer Vision.

```
Image (224×224×3)
        │
        ▼ Split into patches
┌───┬───┬───┬───┐
│ P1│ P2│ P3│...│  (16×16 pixels each)
├───┼───┼───┼───┤
│ P5│ P6│ P7│...│  14×14 = 196 patches
├───┼───┼───┼───┤
│...│...│...│...│
└───┴───┴───┴───┘
        │
        ▼ Flatten + Linear Projection
[P1_emb, P2_emb, ..., P196_emb]  (196 × 768)
        │
        ▼ Add [CLS] token + Position Embeddings
[CLS, P1, P2, ..., P196] + [Pos0, Pos1, ..., Pos196]
        │
        ▼ Transformer Encoder
        │
        ▼
[CLS_out, P1_out, P2_out, ...] → Use CLS_out as image representation
```

### 3.4. GPT-2 Decoder - Chi tiết

**Autoregressive Generation**: Sinh từng token một, mỗi token phụ thuộc vào các token trước đó.

```python
# Quá trình sinh caption
tokens = ["<start>"]
while tokens[-1] != "<end>":
    # Encode tokens đã có
    hidden = gpt2_encode(tokens)
    
    # Cross-attention với image features
    context = cross_attention(hidden, vit_features)
    
    # Dự đoán token tiếp theo
    next_token = argmax(softmax(linear(context)))
    tokens.append(next_token)

caption = " ".join(tokens[1:-1])  # Bỏ <start> và <end>
```

### 3.5. Sử dụng trong dự án

```python
from transformers import pipeline

# Load pipeline
captioner = pipeline(
    task="image-to-text",
    model="nlpconnect/vit-gpt2-image-captioning",
    device=0  # CUDA
)

# Inference
result = captioner(pil_image)
caption = result[0]["generated_text"]
# Output: "a man sitting in front of a laptop computer"
```

### 3.6. Tại sao chọn nlpconnect/vit-gpt2?

| Tiêu chí | Giá trị |
|----------|---------|
| Kích thước | ~500MB |
| Độ chính xác | BLEU-4: 32.2 trên COCO |
| Tốc độ | ~100-150ms/image (GPU) |
| Ngôn ngữ | Tiếng Anh (cần dịch) |
| License | Apache 2.0 |
| HuggingFace Downloads | 1M+ |

---

## 4. Google Text-to-Speech (gTTS)

### 4.1. Giới thiệu

**gTTS (Google Text-to-Speech)** là thư viện Python sử dụng Google Translate's TTS API để chuyển văn bản thành giọng nói.

### 4.2. Ưu điểm

| Ưu điểm | Mô tả |
|---------|-------|
| **Hỗ trợ tiếng Việt** | Giọng đọc tiếng Việt tự nhiên |
| **Không cần API key** | Miễn phí, không giới hạn |
| **Đơn giản** | API dễ sử dụng |
| **Chất lượng cao** | Sử dụng engine của Google |

### 4.3. Nhược điểm và giải pháp

| Nhược điểm | Giải pháp trong dự án |
|------------|----------------------|
| Cần Internet | Chấp nhận (hệ thống cần mạng cho Google Translate) |
| Ghi file MP3 | Sử dụng Memory Stream (`io.BytesIO`) |
| Blocking I/O | Chạy trong thread riêng |

### 4.4. Sử dụng trong dự án

```python
from gtts import gTTS
import io
import pygame

def speak(text):
    # Tạo TTS object
    tts = gTTS(text=text, lang='vi')
    
    # Ghi vào RAM (không ghi file)
    fp = io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    
    # Phát audio
    pygame.mixer.music.load(fp)
    pygame.mixer.music.play()
```

---

## 5. Deep Translator

### 5.1. Giới thiệu

**Deep Translator** là thư viện Python hỗ trợ nhiều dịch vụ dịch thuật (Google, DeepL, Bing...).

### 5.2. Tại sao cần dịch?

```
ViT-GPT2 Output (English):
"a person riding a bicycle on the street"
        │
        ▼ GoogleTranslator(source='en', target='vi')
        │
        ▼
Tiếng Việt:
"một người đang đi xe đạp trên đường phố"
```

### 5.3. Sử dụng trong dự án

```python
from deep_translator import GoogleTranslator

translator = GoogleTranslator(source='auto', target='vi')

english_text = "a man holding a knife"
vietnamese_text = translator.translate(english_text)
# Output: "một người đàn ông cầm dao"
```

### 5.4. Ưu điểm

| Ưu điểm | Mô tả |
|---------|-------|
| **Tự động nhận diện ngôn ngữ** | `source='auto'` |
| **Không cần API key** | Sử dụng Google Translate web |
| **Hỗ trợ Unicode** | Tiếng Việt có dấu |
| **Fallback** | Có thể chuyển sang dịch vụ khác nếu cần |

---

## 6. Streamlit

### 6.1. Giới thiệu

**Streamlit** là framework Python để xây dựng web apps cho Data Science và Machine Learning.

### 6.2. Tại sao chọn Streamlit?

| Tiêu chí | Streamlit | Flask/Django | Gradio |
|----------|-----------|--------------|--------|
| Learning Curve | ⭐ Rất dễ | ⭐⭐⭐ Trung bình | ⭐⭐ Dễ |
| Code Lines | Ít nhất | Nhiều nhất | Ít |
| Real-time Update | ✅ Tự động | ❌ Cần AJAX | ✅ |
| ML Integration | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| Deployment | Streamlit Cloud | Heroku/AWS | HuggingFace Spaces |

### 6.3. Các tính năng sử dụng

```python
import streamlit as st

# Page config
st.set_page_config(layout="wide")

# Caching (load model 1 lần)
@st.cache_resource
def load_models():
    return AIModels()

# Layout
col1, col2 = st.columns([1, 1.5])

# Widgets
st.title("Title")
st.button("Stop")
st.metric("FPS", 30.5)
st.image(frame, channels="RGB")
st.markdown("**Bold text**")

# Placeholder (update động)
placeholder = st.empty()
placeholder.image(new_frame)
```

### 6.4. UI Layout trong dự án

```
┌─────────────────────────────────────────────────────────────────┐
│  Hệ thống Trợ lý Thị giác & Cảnh báo An toàn (Visual Assistant) │
├────────────────────────────────┬────────────────────────────────┤
│                                │                                │
│                                │  Mô tả cảnh:                   │
│                                │  "Một người đang ngồi..."      │
│        VIDEO FEED              │                                │
│        (Webcam)                │  ┌────────────────────────┐   │
│                                │  │ FPS          │  25.3   │   │
│     ┌──────────────────┐      │  └────────────────────────┘   │
│     │ [Người: 0.92]    │      │                                │
│     │  ┌────────┐      │      │  ┌────────────────────────┐   │
│     │  │        │      │      │  │ Số vật nguy hiểm │  1  │   │
│     │  └────────┘      │      │  └────────────────────────┘   │
│     └──────────────────┘      │                                │
│                                │  [Stop]                        │
│  FPS: 25.3                     │                                │
│  Nguy hiểm: 1                  │                                │
└────────────────────────────────┴────────────────────────────────┘
```

---

## 7. Các thư viện hỗ trợ

### 7.1. PyTorch

```python
import torch

# Check CUDA
torch.cuda.is_available()  # True
torch.cuda.get_device_name(0)  # "NVIDIA GeForce RTX 3050..."

# Tensor operations
tensor = torch.rand(1000, 1000).to('cuda')
result = tensor @ tensor  # Matrix multiplication trên GPU
```

### 7.2. OpenCV

```python
import cv2

# Video capture
cap = cv2.VideoCapture(0)
ret, frame = cap.read()  # BGR format

# Image processing
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

# Drawing
cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

# Release
cap.release()
```

### 7.3. PIL/Pillow

```python
from PIL import Image, ImageDraw, ImageFont

# Load font
font = ImageFont.truetype("font.ttf", 20)

# Convert cv2 → PIL
pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

# Draw text (Unicode support)
draw = ImageDraw.Draw(pil_img)
draw.text((10, 10), "Tiếng Việt có dấu", font=font, fill=(255,255,255))

# Convert PIL → cv2
frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
```

### 7.4. pygame

```python
import pygame

# Initialize
pygame.mixer.init()

# Play audio from memory
pygame.mixer.music.load(fp)  # fp = io.BytesIO()
pygame.mixer.music.play()

# Check if playing
pygame.mixer.music.get_busy()  # True/False
```

### 7.5. NumPy

```python
import numpy as np

# Array operations
frame = np.array(pil_image)  # PIL → NumPy
shape = frame.shape  # (height, width, channels)

# Type conversion
frame = frame.astype(np.uint8)
```

---

## Tóm tắt

| Layer | Công nghệ | Vai trò |
|-------|-----------|---------|
| **Detection** | YOLO11s + Ultralytics | Nhận diện vật thể thời gian thực |
| **Captioning** | ViT-GPT2 + Transformers | Mô tả cảnh bằng ngôn ngữ |
| **Translation** | Deep Translator | Dịch Anh → Việt |
| **Voice** | gTTS + pygame | Phát cảnh báo giọng nói |
| **UI** | Streamlit | Giao diện web |
| **Infrastructure** | PyTorch + CUDA | GPU acceleration |
| **Image I/O** | OpenCV + PIL | Xử lý video và font |

---

*Tài liệu được cập nhật: Tháng 1, 2026*

