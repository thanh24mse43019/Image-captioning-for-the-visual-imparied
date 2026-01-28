# Hướng dẫn Cài đặt & Xử lý Lỗi

## Mục lục

1. [Tại sao phải cài đặt theo thứ tự cụ thể?](#1-tại-sao-phải-cài-đặt-theo-thứ-tự-cụ-thể)
2. [Quy trình cài đặt chi tiết](#2-quy-trình-cài-đặt-chi-tiết)
3. [Các lỗi thường gặp và cách khắc phục](#3-các-lỗi-thường-gặp-và-cách-khắc-phục)
4. [Phương án khắc phục toàn diện (Nuclear Option)](#4-phương-án-khắc-phục-toàn-diện-nuclear-option)

---

## 1. Tại sao phải cài đặt theo thứ tự cụ thể?

### Vấn đề xung đột Binary giữa NumPy 2.x và PyTorch

PyTorch wheels được biên dịch với NumPy 1.x ABI (Application Binary Interface). Khi NumPy 2.0+ được cài đặt trước hoặc được tự động cài đặt như dependency, sẽ xảy ra **xung đột DLL** trên Windows.

#### Nguyên nhân kỹ thuật:

```
NumPy 2.0 thay đổi ABI → PyTorch compiled với NumPy 1.x → DLL mismatch → Crash
```

#### Triệu chứng:

- `ImportError: DLL load failed`
- `WinError 127: The specified procedure could not be found`
- `numpy.core._multiarray_umath` errors

### Giải pháp: Cài đặt NumPy < 2.0 trước

Bằng cách cài đặt NumPy phiên bản 1.x trước, ta "khóa" phiên bản này và ngăn các thư viện khác tự động cài đặt NumPy 2.x.

---

## 2. Quy trình cài đặt chi tiết

### Bước 1: Tạo môi trường ảo (khuyến nghị)

```bash
# Tạo thư mục dự án
mkdir visually_impaired
cd visually_impaired

# Khởi tạo dự án với uv
uv init
```

### Bước 2: Cài đặt NumPy (Bắt buộc đầu tiên)

```bash
uv pip install "numpy<2.0"
```

**Kiểm tra:**
```bash
python -c "import numpy; print(numpy.__version__)"
# Output mong đợi: 1.26.x
```

### Bước 3: Cài đặt các thư viện AI và tiện ích

```bash
uv pip install ultralytics streamlit opencv-python-headless pillow gtts pygame deep-translator transformers
```

**Giải thích từng thư viện:**

| Thư viện | Mục đích |
|----------|----------|
| `ultralytics` | YOLO11 Object Detection |
| `streamlit` | Giao diện web |
| `opencv-python-headless` | Xử lý ảnh (không GUI) |
| `pillow` | Xử lý ảnh và font |
| `gtts` | Google Text-to-Speech |
| `pygame` | Phát audio |
| `deep-translator` | Dịch Anh → Việt |
| `transformers` | ViT-GPT2 Image Captioning |

### Bước 4: Cài đặt PyTorch với CUDA

```bash
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

**Lưu ý quan trọng:**

- `--index-url https://download.pytorch.org/whl/cu124` chỉ định tải wheel có CUDA 12.4
- Nếu bỏ qua `--index-url`, pip sẽ tải phiên bản CPU-only
- RTX 3050 tương thích với CUDA 12.x

### Bước 5: Xác minh cài đặt

```bash
uv run python 00_gpu_check.py
```

**Output thành công:**
```
PyTorch Version: 2.6.0+cu124
CUDA Available: True
GPU Name: NVIDIA GeForce RTX 3050 6GB Laptop GPU
Tensor Test on GPU: Passed
Ultralytics 8.3.x  Python-3.11.x torch-2.6.0+cu124 CUDA:0 (...)
```

---

## 3. Các lỗi thường gặp và cách khắc phục

### Lỗi 1: `CUDA NOT DETECTED`

**Triệu chứng:**
```
RuntimeError: CUDA NOT DETECTED. RTX 3050 IS REQUIRED. CHECK PYTORCH INSTALLATION.
```

**Nguyên nhân:**
- PyTorch được cài đặt là phiên bản CPU-only
- Thiếu NVIDIA CUDA Toolkit
- Driver GPU lỗi thời

**Giải pháp:**

```bash
# Gỡ cài đặt PyTorch hiện tại
uv pip uninstall torch torchvision torchaudio

# Cài đặt lại với CUDA
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

**Kiểm tra CUDA Toolkit:**
```bash
nvidia-smi
```
Nếu lệnh này không hoạt động, cần cài đặt NVIDIA Driver mới nhất.

---

### Lỗi 2: `WinError 127` hoặc `DLL load failed`

**Triệu chứng:**
```
ImportError: DLL load failed while importing _multiarray_umath
OSError: [WinError 127] The specified procedure could not be found
```

**Nguyên nhân:**
- Xung đột phiên bản NumPy
- Cài đặt sai thứ tự

**Giải pháp:**

```bash
# Gỡ NumPy hiện tại
uv pip uninstall numpy

# Cài đặt lại NumPy < 2.0
uv pip install "numpy<2.0"

# Cài đặt lại PyTorch
uv pip uninstall torch torchvision torchaudio
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

---

### Lỗi 3: `CVE-2025-32434` Security Warning

**Triệu chứng:**
```
ValueError: require users to upgrade torch to at least v2.6 in order to use the function
```

**Nguyên nhân:**
- `transformers` library yêu cầu PyTorch >= 2.6 để vá lỗ hổng bảo mật

**Giải pháp:**

```bash
# Upgrade PyTorch lên 2.6+
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

---

### Lỗi 4: Audio im lặng sau lần cảnh báo đầu tiên

**Triệu chứng:**
- Lần cảnh báo đầu tiên phát thành công
- Các lần sau không có âm thanh
- Không có thông báo lỗi

**Nguyên nhân:**
- **File Locking trên Windows**: `pygame` giữ lock trên file `alert.mp3`, ngăn `gTTS` ghi đè

**Giải pháp:**
Sử dụng **Memory Stream** thay vì lưu file:

```python
# Thay vì:
tts.save("alert.mp3")
pygame.mixer.music.load("alert.mp3")

# Sử dụng:
import io
fp = io.BytesIO()
tts.write_to_fp(fp)
fp.seek(0)
pygame.mixer.music.load(fp)
```

*Đã được implement trong `03_processor.py`*

---

### Lỗi 5: Font tiếng Việt hiển thị ô vuông

**Triệu chứng:**
- Text tiếng Việt hiển thị là `□□□□`
- Các ký tự có dấu không render được

**Nguyên nhân:**
- Thiếu font hỗ trợ Unicode tiếng Việt
- OpenCV `cv2.putText()` không hỗ trợ Unicode

**Giải pháp:**

1. Tải font:
```bash
uv run python 00_download_font.py
```

2. Sử dụng PIL để render text (đã implement trong `03_processor.py`):
```python
from PIL import Image, ImageDraw, ImageFont

font = ImageFont.truetype("font.ttf", 20)
pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
draw = ImageDraw.Draw(pil_image)
draw.text((x, y), "Tiếng Việt", font=font, fill=(255,255,255))
frame = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
```

---

## 4. Phương án khắc phục toàn diện (Nuclear Option)

Khi các giải pháp trên không hiệu quả, hãy xóa hoàn toàn môi trường ảo và cài đặt lại từ đầu.

### Bước 1: Xóa môi trường ảo

```bash
# Windows CMD
rmdir /s /q .venv

# Windows PowerShell
Remove-Item -Recurse -Force .venv
```

### Bước 2: Tạo lại môi trường

```bash
uv venv
```

### Bước 3: Cài đặt lại (đúng thứ tự)

```bash
# 1. NumPy trước
uv pip install "numpy<2.0"

# 2. Các thư viện khác
uv pip install ultralytics streamlit opencv-python-headless pillow gtts pygame deep-translator transformers

# 3. PyTorch với CUDA
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

### Bước 4: Xác minh

```bash
uv run python 00_gpu_check.py
```

---

## Checklist trước khi chạy ứng dụng

- [ ] `00_gpu_check.py` hiển thị "CUDA Available: True"
- [ ] PyTorch version là `2.6.0+cu124` (hoặc cao hơn)
- [ ] File `font.ttf` tồn tại trong thư mục dự án
- [ ] Webcam hoạt động và có quyền truy cập

---

*Tài liệu được cập nhật: Tháng 1, 2026*

