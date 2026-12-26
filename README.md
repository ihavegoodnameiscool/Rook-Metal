![Rook Metal 12 — Searchless chess on NVIDIA GPUs](docs/rook-metal.svg)

Rook scores legal moves from a single chess position without a search tree. **Metal** is its experimental CUDA backend for PyTorch. It packs boards by move count and uses custom forward and backward kernels to reduce the work spent on padding, masks and intermediate tensors.

[Benchmark report](benchmarks/REPORT.md) · [GPU profile](benchmarks/PROFILE.md) · [Methods](benchmarks/METHODS.md) · [Model source](src/) · [CUDA kernels](src/fast.cu)

## How fast is it?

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

This repository contains the model and backend source, benchmark workers and archived measurements. The original workers depend on a Windows CUDA environment, training data, weights and machine-specific plans that are outside this release. The repository alone cannot launch training or play a game.
