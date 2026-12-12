import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CORRUPTIONS, OUT

SHORT = ["gauss", "shot", "impul", "defoc", "glass", "motn", "zoom",
         "snow", "frost", "fog", "brit", "contr", "elast", "pixel", "jpeg"]
LABELS = {"source": "Source", "bn_adapt": "BN adapt", "tent": "TENT",
          "periodic": "TENT + periodic reset (RDumb-style)", "entropy": "TENT + entropy-triggered reset (ours)"}
COLORS = {"bn_adapt": "#8c8c8c", "tent": "#d62728", "periodic": "#1f77b4", "entropy": "#2ca02c"}


def table(rows, header, name):
    md = ["| Method | " + " | ".join(header) + " |", "|---" * (len(header) + 1) + "|"]
    tex = [r"\begin{tabular}{l" + "c" * len(header) + "}", r"\toprule",
           "Method & " + " & ".join(header) + r" \\", r"\midrule"]
    for label, vals in rows:
        md.append(f"| {label} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
        tex.append(f"{label} & " + " & ".join(f"{v:.1f}" for v in vals) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md), "\n")


def standard():
    path = OUT / "standard.json"
    if not path.exists():
        return
    res = json.loads(path.read_text())["results"]
    rows = [(LABELS[m], [res[m][c] for c in CORRUPTIONS] + [res[m]["mean"]]) for m in res]
    table(rows, SHORT + ["mean"], "table_standard")

    fig, ax = plt.subplots(figsize=(11, 3.6))
    w = 0.27
    xs = np.arange(len(CORRUPTIONS))
    for i, m in enumerate(res):
        ax.bar(xs + (i - 1) * w, [res[m][c] for c in CORRUPTIONS], w, label=LABELS[m],
               color={"source": "#555555", **COLORS}[m])
    ax.set_xticks(xs, SHORT)
    ax.set_ylabel("error (%)")
    ax.set_title("CIFAR-10-C, severity 5, WideResNet-28-10")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_standard.png", dpi=200)


def continual():
    methods = [m for m in ("bn_adapt", "tent", "periodic", "entropy") if (OUT / f"continual_{m}.json").exists()]
    if not methods:
        return
    data = {m: json.loads((OUT / f"continual_{m}.json").read_text()) for m in methods}
    rounds = data[methods[0]]["args"]["rounds"]

    rows = []
    for m in methods:
        pd = data[m]["per_domain"]
        per_round = [np.mean([pd[f"r{r}/{c}"] for c in CORRUPTIONS]) for r in range(rounds)]
        rows.append((LABELS[m] + f" [{len(data[m]['log']['resets'])} resets]", per_round + [np.mean(per_round)]))
    table(rows, [f"round {r + 1}" for r in range(rounds)] + ["mean"], "table_continual")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    k = 25
    for m in methods:
        err = np.array(data[m]["log"]["err"])
        smooth = np.convolve(err, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(smooth)) + k // 2, smooth, label=LABELS[m], color=COLORS[m], lw=1.3)
    log = data[methods[0]]["log"]
    n_batches = len(log["err"])
    per_round = n_batches // rounds
    for r in range(1, rounds):
        ax.axvline(r * per_round, color="k", ls="--", lw=0.8)
    ax.set_xlabel("test batch (15 corruptions x %d rounds, no domain labels)" % rounds)
    ax.set_ylabel("error (%%, moving avg of %d)" % k)
    ax.set_title("Continual adaptation on CIFAR-10-C")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_continual.png", dpi=200)

    if "entropy" in data:
        log = data["entropy"]["log"]
        fig, ax = plt.subplots(figsize=(11, 3.2))
        first_round = [i for i, r in enumerate(log["round"]) if r == 0]
        ax.plot(first_round, [log["ent"][i] for i in first_round], color="#2ca02c", lw=1)
        changes = [i for i in first_round[1:] if log["domain"][i] != log["domain"][i - 1]]
        for i in changes:
            ax.axvline(i, color="k", ls=":", lw=0.8)
        for s in log["resets"]:
            if s <= first_round[-1]:
                ax.axvline(s, color="#2ca02c", lw=1.5, alpha=0.6)
        ax.set_xlabel("test batch (round 1). dotted = true corruption change, green = our reset")
        ax.set_ylabel("mean entropy")
        ax.set_title("Entropy-triggered resets vs. true domain changes")
        fig.tight_layout()
        fig.savefig(OUT / "fig_resets.png", dpi=200)

        all_changes = [i for i in range(1, len(log["domain"])) if log["domain"][i] != log["domain"][i - 1]]
        hits = sum(any(0 <= s - c <= 3 for s in log["resets"]) for c in all_changes)
        aligned = sum(any(0 <= s - c <= 3 for c in all_changes) for s in log["resets"])
        print(f"domain changes detected: {hits}/{len(all_changes)}; "
              f"resets near a real change: {aligned}/{len(log['resets'])}")


if __name__ == "__main__":
    standard()
    continual()
    print("figures and tables written to", OUT)
