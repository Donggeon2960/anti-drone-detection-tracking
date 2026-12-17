"""Day 1: Environment verification for drone detection project."""
import sys


def check(label: str, ok: bool, detail: str = "") -> bool:
    status = "OK  " if ok else "FAIL"
    print(f"  [{status}] {label}" + (f" -{detail}" if detail else ""))
    return ok


def main() -> None:
    print("=" * 55)
    print("  Drone Detection Project - Environment Check")
    print("=" * 55)
    all_ok = True

    # Python version
    v = sys.version_info
    ok = v.major == 3 and v.minor == 12
    all_ok &= check("Python", ok, f"{v.major}.{v.minor}.{v.micro}")

    # PyTorch + CUDA
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        all_ok &= check("torch import", True, f"v{torch.__version__}")
        all_ok &= check("CUDA available", cuda_ok)
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // (1024 ** 3)
            all_ok &= check("GPU", True, f"{gpu_name} ({vram}GB)")
        else:
            all_ok &= check("GPU", False, "CUDA not available -check driver/PyTorch build")
    except ImportError as e:
        all_ok &= check("torch import", False, str(e))

    # timm (오디오 모델 등에서 활용)
    try:
        import timm
        model_count = len(timm.list_models())
        all_ok &= check("timm", True, f"v{timm.__version__}, {model_count} models")
    except Exception as e:
        all_ok &= check("timm", False, str(e))

    # ultralytics (RT-DETR)
    try:
        import ultralytics
        from ultralytics import RTDETR  # noqa: F401
        all_ok &= check("ultralytics (RT-DETR)", True, f"v{ultralytics.__version__}")
    except Exception as e:
        all_ok &= check("ultralytics (RT-DETR)", False, str(e))

    # OpenCV
    try:
        import cv2
        all_ok &= check("opencv-python", True, f"v{cv2.__version__}")
    except ImportError as e:
        all_ok &= check("opencv-python", False, str(e))

    # librosa
    try:
        import librosa
        all_ok &= check("librosa", True, f"v{librosa.__version__}")
    except ImportError as e:
        all_ok &= check("librosa", False, str(e))

    # PyAudio
    try:
        import pyaudio
        all_ok &= check("pyaudio", True, f"v{pyaudio.__version__}")
    except ImportError as e:
        all_ok &= check("pyaudio", False, str(e))

    # pyserial
    try:
        import serial
        all_ok &= check("pyserial", True, f"v{serial.__version__}")
    except ImportError as e:
        all_ok &= check("pyserial", False, str(e))

    # Grad-CAM
    try:
        import pytorch_grad_cam  # noqa: F401
        all_ok &= check("grad-cam", True)
    except ImportError as e:
        all_ok &= check("grad-cam", False, str(e))

    print("=" * 55)
    if all_ok:
        print("  ALL CHECKS PASSED - ready for Day 3 (RT-DETR training)")
    else:
        print("  SOME CHECKS FAILED - see above")
    print("=" * 55)


if __name__ == "__main__":
    main()
