import torch
from ultralytics import checks

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")

try:
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
except Exception:
    print("GPU Name: No GPU detected")

if torch.cuda.is_available():
    tensor = torch.rand(1000, 1000).to('cuda')
    result = tensor @ tensor
    print("Tensor Test on GPU: Passed")

    checks()
else:
    print("=" * 60)
    print("CRITICAL: CUDA NOT FOUND. INSTALL PYTORCH WITH CUDA SUPPORT.")
    print("=" * 60)

