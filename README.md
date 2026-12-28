![Rook Metal — PyTorch training tools](docs/rook-metal.svg)

# Rook Metal

Train a PyTorch model with your own data and loss. The standalone package includes a training loop, checkpoint recovery, variable-length batching and an optional fused CUDA SwiGLU operator. It works without chess data, weights or Rook Desk.

[Metal 13 results](#metal-13--why-we-gave-up-11-of-replay-speed) · [Training guide](docs/training.md) · [Runnable example](examples/train.py) · [Tests](tests/test_api.py) · [Rook chess model](https://github.com/ihavegoodnameiscool/Rook)

## First run

Use Python 3.10+ in a fresh environment. The example learns a binary classifier from generated data on CPU or CUDA.

```bash
git clone https://github.com/ihavegoodnameiscool/Rook-Metal.git
cd Rook-Metal
python -m pip install .
python examples/train.py --save demo.pt
python examples/train.py --resume demo.pt --steps 20
```

For your own model, pass a module and a function that returns a scalar loss. The [complete example](docs/training.md) shows how to plug in a DataLoader, choose an optimizer and validate.

```python
from rook_metal import Trainer

trainer = Trainer(model, loss_fn, device="auto", clip_norm=1.0)
for batch in loader:
    loss = trainer.train_step(batch)
trainer.save("model.pt")
```

## Metal 13 · Why we gave up 11% of replay speed

The average loss looked close even when the gradients disagreed. On the worst Metal 12 batch, the relative gradient error reached **10.31%**. Every batch stayed below our absolute loss tolerance of 0.005, yet **43 of 120** exceeded our gradient limit. Checking loss alone would have missed all 43.

We replayed 60,000 positions on an RTX 5060 Ti with the same frozen checkpoint. Stock PyTorch was the numerical reference.

| Chess backend | Positions/s | Peak relative gradient error | Failed batches | Changed top moves vs stock |
|:--|--:|--:|--:|--:|
| Stock PyTorch | 3,339 | Reference | — | — |
| Metal 12 | 7,187 | 10.311% | 43 / 120 | 149 / 15,000 |
| **Metal 13** | **6,377** | **1.816%** | **0 / 120** | **14 / 15,000** |

**The tradeoff** was 11.3% lower throughput than Metal 12 and 74 MiB more peak allocation. Metal 13 still ran at **1.91× stock**. All 14 changed choices were close calls, with a gap of at most 0.1 between the top two stock logits.

### What changed

- [Keep the board network in its original batch order](src/tuned.py). Only the move readout groups positions by legal move count.
- [Use PyTorch attention on the forward pass](src/edge64.py). Keep the fused edge bias and custom backward pass. Restoring attention alone reduced the peak error on an early ten-batch probe from 7.65% to 4.17%, still above the 3% limit.
- [Preserve forward rounding](src/stable13.py) for normalization and gating. [CUDA kernels](src/fast.cu) recompute local derivatives during backpropagation. Exchange calculations use reference arithmetic.

The replay excludes optimizer steps, disk reads and checkpoint writes. It measures numerical agreement and speed. Whether the change improves playing strength requires a separate training comparison. The chess backend in [src](src/) has fixed shapes and a dedicated [trainer](src/trainer.py). The general-purpose Python package above uses its own training loop.

[Full protocol and measurements](benchmarks/metal13/REPORT.md) · [Raw timing run](benchmarks/metal13/g.json) · [Precision baseline](benchmarks/metal13/d.json)

Recompute the table from the repository root with Python 3.10+ on any CPU.

```bash
python benchmarks/metal13/verify.py
```

## Rook 1.0 results

**28 December 2026 · Training complete.** Rook 1.0 scored **53.31% against Pawn** and **53.89% against Hinge** over 8,192 held-out searchless games per opponent. Each draw counts for half a point. Rook solved **7,952 of 10,000 DeepMind puzzles**, 248 short of the 82% goal.

One pass over 180M positions took 13h 16m on an 8 GB RTX 5060 Ti with Metal 13. The trainer averaged 3,769 positions/s across 360,000 updates, including optimizer steps and periodic saves. [Match records, confidence intervals and puzzle breakdown](https://github.com/ihavegoodnameiscool/Rook/blob/main/docs/results.md).

## Metal 12 research archive

Rook scores legal moves from a single chess position without a search tree. **Metal** is its experimental CUDA backend for PyTorch. It packs boards by move count and uses custom forward and backward kernels to reduce the work spent on padding, masks and intermediate tensors.

[Benchmark report](benchmarks/REPORT.md) · [GPU profile](benchmarks/PROFILE.md) · [Methods](benchmarks/METHODS.md) · [Metal 12 source](https://github.com/ihavegoodnameiscool/Rook-Metal/tree/44c89ea7033419bae31afb45850236dc97b75d63/src)

### Earlier frozen replay performance

This older benchmark used a different replay protocol. Use the matched comparison above to compare versions.

**4,438 positions per second** on an 8 GB RTX 5060 Ti, measured with a frozen 939,451-parameter model. Each pass replayed the same 60,000 positions in batches of 500.

| Backend | Positions/s ↑ | Relative speed | Peak allocation ↓ |
|:--|--:|--:|--:|
| Stock PyTorch | 1,929 | 1.000× | 1,854 MiB |
| Metal 10 | 4,337 | 2.248× | 2,845 MiB |
| **Metal 12** | **4,438** | **2.301×** | **2,743 MiB** |

Metal 12 beat Metal 10 in **11 of 12** matched timing windows and used **102 MiB less** peak GPU memory. Stock PyTorch used the least memory. The first sample included three unusually wide batches that triggered a slower stock execution path. See the [sample breakdown](benchmarks/REPORT.md) for the effect on throughput.

> The timer covers input staging, forward and backward passes, and safety checks. It excludes optimizer updates, archive reads and checkpoint writes. These results measure replay speed. Playing strength and full training time remain open questions.

### Inside the move predictor

A chess position might have one legal reply or more than a hundred. Rook groups a batch into widths of 40, 56 and 128 moves, then restores the original position order before evaluating the loss. [The dispatcher](src/metal_backend.py) falls back to ordinary execution when a batch exceeds capacity.

| Kernel | What it does |
|:--|:--|
| [Square scoring](kernels/readout.cu) | Scores 64 squares and an extra “absent” class together. The backward pass combines gradients from scores and probabilities. |
| [Move voting](kernels/move12.py) | Computes a weighted center across legal moves so the model can compare each move with its alternatives. |
| [Move affinity](kernels/affinity.cu) | Compares moves by origin, destination and shared tactical features. Masked pairs contribute zero weight gradient. |
| [Bitboard projection](kernels/ledger12.cu) | Feeds packed chess features directly into Tensor Core instructions, avoiding a 67 MiB expanded mask per batch. |

The [integrated readout](src/fast_readout.py) shows where these kernels enter the model. The standalone files above isolate the Metal 12 changes for review.

### Did the preferred move change?

On 8,000 separate verification positions, Metal 12 and Metal 10 picked different moves **twice** in the first comparison and **five times** in the repeat. Metal 12 differed from stock on 66 positions. In each comparison, every disagreement occurred when the reference model’s top two moves were within 0.1 logit. [See all comparisons](benchmarks/REPORT.md#legal-move-agreement).

### Explore the results locally

Open [dashboard.html](benchmarks/dashboard.html) from a downloaded copy to explore timing windows, GPU intervals and move agreement. The dashboard runs offline.

To verify the archived measurements, use Python 3.12 and NumPy. No GPU is required.

```bash
git clone https://github.com/ihavegoodnameiscool/Rook-Metal.git
cd Rook-Metal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
cd benchmarks
python validate.py
```

The validator checks worker hashes, recorded checkpoint identity, profile consistency and the [selection decision](benchmarks/decision.json). It does not rerun the GPU benchmark.

## Release scope

This repository contains the model and backend source, benchmark workers and archived measurements. The original workers depend on a Windows CUDA environment, training data, weights and machine-specific plans that are outside this release. Use the standalone package above for new training projects. The archived workers remain research artifacts.
