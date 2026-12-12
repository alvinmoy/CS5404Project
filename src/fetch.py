from pathlib import Path

from robustbench.data import load_cifar10c
from robustbench.utils import load_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"

if __name__ == "__main__":
    model = load_model("Standard", model_dir=str(CKPT), dataset="cifar10", threat_model="corruptions")
    print("model ok:", sum(p.numel() for p in model.parameters()), "params")
    x, y = load_cifar10c(n_examples=100, severity=5, data_dir=str(DATA), corruptions=["gaussian_noise"])
    print("CIFAR-10-C ok:", tuple(x.shape))
