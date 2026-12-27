![Rook Metal — PyTorch training tools](docs/rook-metal.svg)

# Rook Metal

Train a PyTorch model with your own data and loss. The standalone package includes a training loop, checkpoint recovery, variable-length batching and an optional fused CUDA SwiGLU operator. It works without chess data, weights or Rook Desk.

[Training guide](docs/training.md) · [Runnable example](examples/train.py) · [Tests](tests/test_api.py) · [Rook chess model](https://github.com/ihavegoodnameiscool/Rook)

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

## Rook 1.0 progress

**27 December 2026 · Training in progress.** The separate chess-specific Metal 13 backend passed a frozen 600,000-position rehearsal. The live 180M-position run passed 30M positions at roughly 3,785 positions/s on an 8 GB RTX 5060 Ti, including optimizer updates and checkpointing. This is an interim observation. Final throughput and chess scores are pending.

The public package is an independent interface. The archived Metal 12 measurements below apply only to Rook's specialized chess workload. They do not predict speedups for arbitrary networks.

## Metal 12 research archive

Rook scores legal moves from a single chess position without a search tree. **Metal** is its experimental CUDA backend for PyTorch. It packs boards by move count and uses custom forward and backward kernels to reduce the work spent on padding, masks and intermediate tensors.

[Benchmark report](benchmarks/REPORT.md) · [GPU profile](benchmarks/PROFILE.md) · [Methods](benchmarks/METHODS.md) · [Model source](src/) · [CUDA kernels](src/fast.cu)

## Frozen replay performance

**4,438 positions per second** on an 8 GB RTX 5060 Ti, measured with a frozen 939,451-parameter model. Each pass replayed the same 60,000 positions in batches of 500.

| Backend | Positions/s ↑ | Relative speed | Peak allocation ↓ |
|:--|--:|--:|--:|
| Stock PyTorch | 1,929 | 1.000× | 1,854 MiB |
| Metal 10 | 4,337 | 2.248× | 2,845 MiB |
| **Metal 12** | **4,438** | **2.301×** | **2,743 MiB** |

Metal 12 beat Metal 10 in **11 of 12** matched timing windows and used **102 MiB less** peak GPU memory. Stock PyTorch used the least memory. The first sample included three unusually wide batches that triggered a slower stock execution path. See the [sample breakdown](benchmarks/REPORT.md) for the effect on throughput.

> The timer covers input staging, forward and backward passes, and safety checks. It excludes optimizer updates, archive reads and checkpoint writes. These results measure replay speed. Playing strength and full training time remain open questions.

## Inside the move predictor

A chess position might have one legal reply or more than a hundred. Rook groups a batch into widths of 40, 56 and 128 moves, then restores the original position order before evaluating the loss. [The dispatcher](src/metal_backend.py) falls back to ordinary execution when a batch exceeds capacity.

| Kernel | What it does |
|:--|:--|
| [Square scoring](kernels/readout.cu) | Scores 64 squares and an extra “absent” class together. The backward pass combines gradients from scores and probabilities. |
| [Move voting](kernels/move12.py) | Computes a weighted center across legal moves so the model can compare each move with its alternatives. |
| [Move affinity](kernels/affinity.cu) | Compares moves by origin, destination and shared tactical features. Masked pairs contribute zero weight gradient. |
| [Bitboard projection](kernels/ledger12.cu) | Feeds packed chess features directly into Tensor Core instructions, avoiding a 67 MiB expanded mask per batch. |

The [integrated readout](src/fast_readout.py) shows where these kernels enter the model. The standalone files above isolate the Metal 12 changes for review.

## Did the preferred move change?

On 8,000 separate verification positions, Metal 12 and Metal 10 picked different moves **twice** in the first comparison and **five times** in the repeat. Metal 12 differed from stock on 66 positions. In each comparison, every disagreement occurred when the reference model’s top two moves were within 0.1 logit. [See all comparisons](benchmarks/REPORT.md#legal-move-agreement).

## Explore the results locally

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
