# Rook Metal 13 · Frozen CUDA qualification

This record covers the frozen qualification that preceded the Rook 1.0 run. It held the model and loss fixed. The current [trainer](../../src/trainer.py) includes subsequent data and recovery changes.

Run `python benchmarks/metal13/verify.py` from the repository root to check the archived JSON files and recompute the headline numbers. In the records, `original` means Metal 12. All timings come from [G](g.json). The Metal 12 errors and moves come from [D](d.json), since G only timed that path. Each error row contains batch index, absolute loss difference, relative gradient error, gradient cosine similarity and a packed-path flag. Each move row contains sample size, changed choices, changed choices with a clear lead and summed total variation.

## Why the original drifted

On the initial ten batches, the original peak relative gradient error was 7.65%. Restoring PyTorch attention alone reduced it to 4.17%. Restoring only Q/K normalization left 7.90%. Delaying attention normalization still gave 4.07%. The interaction between rounding, exchange math and batch grouping mattered. These ablations do not establish a single root cause.

Metal 13 keeps the recurrent trunk in the original 500-row order and groups only the move readout by legal width. It uses the reference exchange and PyTorch attention forward, with fused edge bias and a custom attention backward. CUDA recomputes local derivatives for normalization with pooling, residual normalization and Q/K normalization with QKV packing. The gate keeps PyTorch forward rounding and the fused SwiGLU backward. PyTorch reports a mixed-dtype RMSNorm fallback in the reference route. That cost is included.

## Protocol

- RTX 5060 Ti, PyTorch 2.9.1+cu128, frozen 939,451-parameter Hinge checkpoint in evaluation mode. SHA-256 of all parameter bytes checked before and after. No optimizer, averaging, checkpoint writes or model fitting.
- 60,000 distinct source lines in 120 batches of 500. The first 40,000 came from 16 shards and an additional 20,000 from eight other shards. These cover a sample of the first 80M, with 1,063 provisional ranking matches. They are not a sealed 180M dataset or an independent strength evaluation.
- Relative gradient error is the L2 norm of the concatenated gradient difference divided by the stock gradient norm. A batch fails at 3% or above, or at absolute loss difference of 0.005 or above. The extra 20k rows were reused during development.
- A separate forward comparison checks the highest-scored legal move on every fourth batch. A clear lead means the stock top two legal logits differ by more than 0.1. The sampled decisions measure numerical stability only.
- Run D recorded the original precision baseline. Run E tested the new kernels. Run F screened more aggressive alternatives. Run G used the packaged trainer dispatch and backward code, with a frozen test launcher replacing parallel.py. The other 84 source and plan files match the test manifest.
- G warmed all observed width groups before timing the same 60k rows in each path. Total includes in-memory batch preparation, transfers, forward, loss, backward and finite checks. The median rate uses twelve synchronized blocks of 5,000. Order was stock, Metal 13, original. Concurrent dataset activity, clock changes and run order can affect timing. No disk streaming, optimizer or validation time is included.

## Results

| Backend | Total positions/s | Median block positions/s | Peak allocated MiB | Peak gradient error | Max absolute loss difference | Failed batches | Legal top move changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 3,339 | 3,638 | 1,798 | reference | reference | — | — |
| Metal 12 | 7,187 | 7,296 | 2,953 | 10.311% | 0.001993 | 43/120 | 149/15,000 |
| Metal 13 | 6,377 | 6,455 | 3,027 | 1.816% | 0.000613 | 0/120 | 14/15,000 |

Metal 13 achieved 1.91× stock throughput and 88.7% of the original Metal rate. Median block speedup over stock was 1.77×. All 120 comparison batches used the packed GPU path.

Mean relative gradient error was 0.758%, with a 95th percentile of 1.366%. The additional 20k rows peaked at 1.816%. Mean legal policy total variation fell from 0.005349 to 0.000404. Of the changed decisions, 0 had a clear stock lead.

## Scope

All ten local checks at batch sizes 8 and 500 passed. Forward discrepancies were zero in these tests. The largest local derivative error was 0.52%. Full-model gradients still differ. This test cannot establish equal convergence, puzzle accuracy, game performance or end-to-end training speed.

The [backend source](../../src/) omits binaries, weights, data, signing material and private plans. Recomputing the summary checks recorded measurements. A fresh GPU replay would also require those original model and data fixtures.
