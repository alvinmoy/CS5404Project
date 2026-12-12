import argparse
import json
import time

import torch

import tent
from common import CORRUPTIONS, OUT, batches, get_corruption, get_model


def evaluate(method: str, name: str, batch_size: int, n: int) -> float:
    model = get_model()
    if method == "source":
        model.eval()
        forward = model
    elif method == "bn_adapt":
        forward = tent.setup_bn_adapt(model)
    else:
        forward = tent.setup_tent(model, lr=1e-3 * batch_size / 200)

    x, y = get_corruption(name, n=n)
    wrong = 0
    for xb, yb in batches(x, y, batch_size):
        if method == "tent":
            logits = forward(xb)
        else:
            with torch.no_grad():
                logits = forward(xb)
        wrong += (logits.argmax(1) != yb).sum().item()
    return 100.0 * wrong / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--n", type=int, default=2000, help="images per corruption (10000 = full set)")
    args = ap.parse_args()

    results = {}
    for method in ("source", "bn_adapt", "tent"):
        t0 = time.time()
        errs = {c: evaluate(method, c, args.batch_size, args.n) for c in CORRUPTIONS}
        errs["mean"] = sum(errs.values()) / len(CORRUPTIONS)
        results[method] = errs
        print(f"{method:9s} mean error {errs['mean']:.2f}%  ({time.time() - t0:.0f}s)", flush=True)

    out = OUT / "standard.json"
    out.write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
