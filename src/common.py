from pathlib import Path

import torch
from robustbench.data import load_cifar10c
from robustbench.utils import load_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]


def get_model():
    model = load_model("Standard", model_dir=str(CKPT), dataset="cifar10", threat_model="corruptions")
    return model.to(DEVICE)


def get_corruption(name: str, n: int = 10000, severity: int = 5):
    x, y = load_cifar10c(n_examples=n, severity=severity, data_dir=str(DATA),
                         shuffle=False, corruptions=[name])
    return x, y


def batches(x, y, batch_size):
    for i in range(0, len(x), batch_size):
        yield x[i:i + batch_size].to(DEVICE), y[i:i + batch_size].to(DEVICE)
