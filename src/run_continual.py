import argparse
import json
import time

import torch

import tent
from common import CORRUPTIONS, OUT, get_corruption, get_model, DEVICE


def build_stream(n: int):
    return [(c, *get_corruption(c, n=n)) for c in CORRUPTIONS]


def run(method, stream, rounds, batch_size, period, threshold):
    model = get_model()
    lr = 1e-3 * batch_size / 200
    if method == "bn_adapt":
        forward = tent.setup_bn_adapt(model)
    else:
        policy = {"tent": "none", "periodic": "periodic", "entropy": "entropy"}[method]
        forward = tent.setup_tent(model, lr=lr, reset_policy=policy,
                                  period=period, threshold=threshold)

    log = {"err": [], "ent": [], "domain": [], "round": [], "resets": []}
    per_domain = {}
    step = 0
    for r in range(rounds):
        for name, x, y in stream:
            wrong = 0
            for i in range(0, len(x), batch_size):
                xb = x[i:i + batch_size].to(DEVICE)
                yb = y[i:i + batch_size].to(DEVICE)
                resets_before = getattr(forward, "num_resets", 0)
                if method == "bn_adapt":
                    with torch.no_grad():
                        logits = forward(xb)
                else:
                    logits = forward(xb)
                if getattr(forward, "num_resets", 0) > resets_before:
                    log["resets"].append(step)
                w = (logits.argmax(1) != yb).sum().item()
                wrong += w
                log["err"].append(100.0 * w / len(xb))
                log["ent"].append(tent.entropy(logits).mean().item())
                log["domain"].append(name)
                log["round"].append(r)
                step += 1
            per_domain[f"r{r}/{name}"] = 100.0 * wrong / len(x)
        round_mean = sum(per_domain[f"r{r}/{c}"] for c in CORRUPTIONS) / len(CORRUPTIONS)
        print(f"  {method:9s} round {r + 1}: mean error {round_mean:.2f}%", flush=True)
    return log, per_domain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n", type=int, default=2000, help="images per corruption (10000 = full set)")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--period", type=int, default=100, help="batches between periodic resets")
    ap.add_argument("--threshold", type=float, default=1.5, help="entropy jump that triggers a reset")
    ap.add_argument("--methods", default="bn_adapt,tent,periodic,entropy")
    args = ap.parse_args()

    stream = build_stream(args.n)
    for method in args.methods.split(","):
        t0 = time.time()
        log, per_domain = run(method, stream, args.rounds, args.batch_size, args.period, args.threshold)
        out = OUT / f"continual_{method}.json"
        out.write_text(json.dumps({"args": vars(args), "per_domain": per_domain, "log": log}))
        print(f"{method}: {len(log['resets'])} resets, {time.time() - t0:.0f}s, saved {out}", flush=True)


if __name__ == "__main__":
    main()
