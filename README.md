# CS5404 Project: When Should Test-Time Adaptation Reset?

Base paper: **TENT: Fully Test-Time Adaptation by Entropy Minimization** (Wang et al., ICLR 2021).
Closest related work: **RDumb** (Press et al., NeurIPS 2023), which resets TENT-style models on a fixed schedule.

**Question.** TENT adapts a model to new test conditions without labels, but on long streams where
conditions keep changing it can accumulate errors. RDumb shows that resetting on a fixed timer
helps. We ask: can the model decide *when* to reset by itself, by watching its own uncertainty?

**Our method (entropy-triggered reset).** Track a running average of the model's prediction entropy.
When a batch's entropy jumps well above that average (default: 1.5x), the model has suddenly become
unsure, which usually means the test conditions just changed. Reset the adapted BatchNorm parameters
to the source model and keep adapting from there. No labels and no domain information are used.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install git+https://github.com/RobustBench/robustbench.git
```

Tested with PyTorch 2.14.1+cu126 on a GTX 1060 6GB. The cu126 build is used because it still
supports GTX 10-series GPUs.

## Run everything

```powershell
.\run_all.ps1
```

This downloads CIFAR-10-C (~3 GB) and the pre-trained WideResNet-28-10, runs both experiments, and
writes tables and figures to `outputs/`. About 1.5 hours on a GTX 1060.

| Script | What it does |
|---|---|
| `src/fetch.py` | downloads CIFAR-10-C and the RobustBench "Standard" WRN-28-10 |
| `src/tent.py` | TENT, BN-adapt, and the reset policies (none / periodic / entropy) |
| `src/run_standard.py` | Exp. 1: reproduce TENT, each corruption separately (source, BN adapt, TENT) |
| `src/run_continual.py` | Exp. 2: all 15 corruptions back-to-back for 3 rounds, no domain labels |
| `src/make_figures.py` | tables (`.md` + LaTeX `.tex`) and figures (`.png`) |

## Setup details

- Model: WideResNet-28-10 trained on clean CIFAR-10 (RobustBench `Standard`).
- Data: CIFAR-10-C, severity 5, 15 corruptions.
- TENT: Adam, lr 1e-3 at batch 200, scaled linearly (5e-4 at batch 100); one step per batch.
- Hardware constraint: the GTX 1060 (6 GB) cannot fit batch 200 for WRN-28-10 backprop without
  spilling into system memory, so we use batch 100 and the first 2,000 images per corruption
  (30,000 test images per pass). Pass `--n 10000` to use the full set if you have a bigger GPU.
- Periodic reset: every 100 batches. Entropy reset: threshold 1.5x, EMA momentum 0.9, 5-batch warmup.

## Results

All numbers are error (%) on CIFAR-10-C severity 5, 2,000 images per corruption, batch 100.

### Exp. 1: reproducing TENT (each corruption separately)

| Method | Ours | Official TENT code, same model (full set, batch 200) |
|---|---|---|
| Source | 43.1 | 43.5 |
| BN adapt | 20.4 | 20.4 |
| TENT | 20.0 | 18.6 |

Reference numbers are from the official TENT repository (github.com/DequanWang/tent) for the same
RobustBench WRN-28-10. Source and BN adapt match. TENT's
gain over BN adapt is smaller here, most likely because it gets only 20 adaptation steps per
corruption (vs. 50 with the full set). Full table: `outputs/table_standard.md`,
figure: `outputs/fig_standard.png`.

### Exp. 2: continual stream (15 corruptions x 3 rounds, no domain labels)

| Method | Round 1 | Round 2 | Round 3 | Mean | Resets |
|---|---|---|---|---|---|
| BN adapt | 20.4 | 20.4 | 20.4 | 20.4 | 0 |
| TENT (never reset) | 18.9 | 17.7 | 17.6 | **18.1** | 0 |
| TENT + periodic reset (RDumb-style) | 19.3 | 19.3 | 19.3 | 19.3 | 8 |
| TENT + entropy-triggered reset (ours) | 19.8 | 19.7 | 19.7 | 19.7 | 21 |

Reset detector: 15 of 21 resets (71%) happened within 3 batches of a real corruption change, but
it caught only 15 of the 44 changes (34%). See `outputs/fig_resets.png`.

### What we learned

1. **Our hypothesis was wrong for this setting.** Plain TENT did not drift or collapse; it got
   *better* every round (18.9 -> 17.6). Adaptation learned on one corruption transfers to others
   (e.g. the three noise types), so resetting throws away useful knowledge. Both reset methods hurt.
2. **Entropy is a precise but incomplete shift detector.** Most resets did land on real domain
   changes, but entropy only jumps when the new corruption is *harder*. Changes to easier
   corruptions lower entropy and are never detected (`fig_resets.png`).
3. **When resets should help.** RDumb's benefit appears on much longer streams and with stronger
   adaptation, where TENT eventually collapses. Our stream (90k images, lr 5e-4) is too short
   for that. Testing longer streams or a higher learning rate is the natural next step.

**Future work:** longer streams / higher learning rate to induce collapse; *partial* resets that
blend the adapted parameters toward the source instead of fully discarding them; a two-sided
detector that also reacts to entropy drops.
