# Hệ thống Trợ lý Thị giác & Cảnh báo An toàn cho Người khiếm thị

## Tổng quan

Hệ thống ứng dụng trí tuệ nhân tạo để hỗ trợ người khiếm thị nhận biết môi trường xung quanh thông qua:

- **Nhận diện vật thể thời gian thực** sử dụng YOLO11s (80 lớp đối tượng COCO)
- **Mô tả cảnh bằng ngôn ngữ tự nhiên** sử dụng ViT-GPT2 Image Captioning
- **Cảnh báo giọng nói tiếng Việt** với Google Text-to-Speech (gTTS)
- **Giao diện web trực quan** xây dựng trên Streamlit

### Tính năng chính

| Tính năng | Mô tả |
|-----------|-------|
| 🚨 Cảnh báo nguy hiểm | Phát hiện dao, kéo, xe cộ... và cảnh báo tức thì |
| 🎙️ Mô tả cảnh | Dịch và đọc mô tả môi trường bằng tiếng Việt |
| ⚡ Thời gian thực | Xử lý video webcam với FPS cao nhờ GPU CUDA |
| 🌐 Giao diện web | Dễ sử dụng, hiển thị video và thông số trực tiếp |

---

## Bắt đầu nhanh (Quick Start)

### Yêu cầu hệ thống

| Thành phần | Yêu cầu tối thiểu |
|------------|-------------------|
| GPU | NVIDIA RTX 3050 hoặc cao hơn (hỗ trợ CUDA) |
| Python | 3.11 |
| Package Manager | `uv` |
| RAM | 8GB+ |
| OS | Windows 10/11 |

### Cài đặt (Thứ tự bắt buộc)

> ⚠️ **QUAN TRỌNG:** Phải cài đặt đúng thứ tự để tránh xung đột thư viện.

```bash
# Bước 1: Cài đặt NumPy < 2.0 trước (tránh xung đột DLL với PyTorch)
uv pip install "numpy<2.0"

# Bước 2: Cài đặt các thư viện AI và tiện ích
uv pip install ultralytics streamlit opencv-python-headless pillow gtts pygame deep-translator transformers

# Bước 3: Cài đặt PyTorch với CUDA 12.4 (Bắt buộc cho GPU)
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

### Chạy ứng dụng

```bash
# 1. Kiểm tra GPU CUDA
uv run python 00_gpu_check.py

# 2. Tải font tiếng Việt
uv run python 00_download_font.py

# 3. Khởi chạy ứng dụng
uv run streamlit run 04_main.py
```

### Kết quả mong đợi

Sau khi chạy `00_gpu_check.py`, bạn sẽ thấy:

```
PyTorch Version: 2.6.0+cu124
CUDA Available: True
GPU Name: NVIDIA GeForce RTX 3050 6GB Laptop GPU
Tensor Test on GPU: Passed
```

---

## Cấu trúc dự án

```
visually_impaired/
├── 00_gpu_check.py        # Script kiểm tra GPU CUDA
├── 00_download_font.py    # Script tải font tiếng Việt
├── 01_config.py           # Cấu hình hệ thống (classes, thresholds)
├── 02_models.py           # Khởi tạo YOLO và ViT-GPT2
├── 03_processor.py        # Xử lý video và audio
├── 04_main.py             # Giao diện Streamlit
├── font.ttf               # Font Roboto cho tiếng Việt
├── requirements.txt       # Danh sách thư viện
├── README.md              # Tài liệu này
└── Docs/                  # Tài liệu chi tiết
    ├── 01_Installation_Troubleshooting.md
    ├── 02_System_Architecture.md
    ├── 03_Technology_Stack.md
    └── 04_References_and_Research.md
```

---

## Tài liệu chi tiết

Xem thêm trong thư mục [Docs/](./Docs/):

- [Hướng dẫn cài đặt & Xử lý lỗi](./Docs/01_Installation_Troubleshooting.md)
- [Kiến trúc hệ thống](./Docs/02_System_Architecture.md)
- [Công nghệ sử dụng](./Docs/03_Technology_Stack.md)
- [Tài liệu tham khảo](./Docs/04_References_and_Research.md)

---

## Tác giả

Dự án được phát triển trong khuôn khổ nghiên cứu ứng dụng AI hỗ trợ người khiếm thị.

## Giấy phép

MIT License

