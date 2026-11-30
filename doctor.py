"""Read-only environment diagnostics. Run python doctor.py."""
import importlib.metadata as metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path

def main():
    print("OS:", platform.platform())
    print("Python:", sys.version.split()[0])
    print("Free disk GiB:", round(shutil.disk_usage(Path(__file__).resolve().parent).free / 2**30, 1))
    for name in ("torch", "torchvision", "diffusers", "transformers", "gradio", "numpy"):
        try:
            print(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            print(f"{name}: missing")
    try:
        import psutil
        print("RAM GiB:", round(psutil.virtual_memory().total / 2**30, 1))
    except ImportError:
        print("RAM: unavailable")
    try:
        import torch
        print("CUDA build:", torch.version.cuda)
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                gpu = torch.cuda.get_device_properties(index)
                gib = gpu.total_memory / 2**30
                print(f"GPU {index}: {gpu.name}, {gib:.1f} GiB VRAM")
                print("Original documented requirements: shape 10 GB; texture 21 GB; combined 29 GB.")
        else:
            print("CUDA unavailable; original texture pipeline requires CUDA.")
    except Exception as exc:
        print("GPU diagnostic failed:", exc)
    checkpoint = Path(__file__).resolve().parent / "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
    print("RealESRGAN checkpoint present:", checkpoint.is_file())
    return subprocess.call([sys.executable, "-m", "pip", "check"])

if __name__ == "__main__":
    raise SystemExit(main())
