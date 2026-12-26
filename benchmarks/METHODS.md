# Metal 12 move prediction

The benchmark starts from the verified Metal 10 package. Each experiment uses the original 939,451-parameter checkpoint. The [patch](../kernels/changes.py) generates NVRTC entry points for move widths 40, 56 and 128. Each specialization runs only on the existing packed route. Wide batches keep the original fallback. The stock and previous paths do not activate the new kernels.

## Kernels and their derivatives

* **square12** combines attention score scaling, the learned incident or trace prior, board-dependent eligibility, the null class and move padding. A warp covers two groups of 32 squares. The derivative accepts gradients through both the logits and probabilities. It writes the prior gradient directly into the layout consumed by the bitboard projection. It preserves intermediate BF16 rounding on the score and gradient paths. [Source](../kernels/readout.cu) and [checks](../kernels/move12.py).
* **vote12** computes a separate distribution over moves for each feature. Eight warps per block reduce move stripes, then write the pair of features consumed by the projection. In reverse, the center gradient is the negative sum of the second half of the incoming gradient. Each raw vote gets that gradient times its probability and its deviation from the center. The feature gradient includes both direct halves and the center path. FP32 accumulation and BF16 output can change the rounding relative to PyTorch.
* **affinity12** builds both normalized defense and objective vectors from seven bit planes. Batched products still use PyTorch. A CUDA projection folds in shared origins, destinations and masking. The reverse warp reduces 16 weight derivatives. Masked features are stored as zero to suppress their gradient. The other inputs are fixed data. [Source](../kernels/affinity.cu) and [checks](../kernels/affinity.py).
* **ledger12** uses inline BF16 Tensor Core matrix multiply instructions with FP32 accumulation. It expands bitboards directly into registers. Each move projects 24 planes into 12 channels, plus second moments for planes 0 and 4. Backward reads bits in transposed order and writes disjoint gradients for 16-square tiles. PyTorch applies the square derivative. Removing the expanded BF16 mask avoids materializing 67.2 MiB across three groups per batch. This is a logical tensor size. Peak allocation and memory traffic can differ. [Source](../kernels/ledger12.cu) and [checks](../kernels/ledger12.py).

## Move agreement

After timing each variant, a separate evaluation runs on the same 16 verification batches, 8,000 positions in all. We compare the highest legal move and total variation of the legal softmax from the same weights. The stock comparison uses 100-row chunks and Metal uses packed 500-row batches. These are training-path policy logits under evaluation mode. No search, benchmark games or puzzle scoring is involved. We require fewer than 1% changed moves, no changes where the Metal 10 lead exceeds 0.1 logit, and mean total variation below 0.002 against Metal 10 in both passes. These engineering checks do not measure strength.
## Measurement

Each screen times 30,000 positions per variant. The previous and reference rows bracket the experimental variants with the new flags disabled. Screen errors are relative to the first row and cover one sample. Both samples contribute to the final comparison.
The final replay uses 60,000 distinct timed historical positions per pass. It alternates previous Metal, candidate, stock, candidate, previous Metal, reversing sample order for each Metal backend on its second pass. Throughput is positions divided by total elapsed seconds. The two Metal repetitions share inputs. Stock runs once. For each pass, the 120 timed and 16 additional batch losses and the 16 additional complete flattened gradient vectors are compared with stock. Limits are 0.005 absolute loss and 3% relative gradient difference. The final receipt also records direct gradient comparisons with the previous Metal path. Each pack uses the same checkpoint, batches of 500 and the same 136 input alignment checks. The challenge with a 144-column move tensor and the nonfinite-loss test occur after timing and memory measurements.

Timers include host feature preparation from memory, transfer, graph replay, backward, finite checks and scalar readback. They exclude loading archives, compilation, capture, updates, averaging, evaluation and checkpoint I/O. Peak MiB is CUDA tensor allocation during warmup and timing, excluding optimizer state. The desktop and dataset workers remained active. No fixed clocks or hardware bandwidth counters. These tests cannot establish long-run training speed, convergence, playing strength or generalization.

All jobs use frozen weights and no optimizer. The Rook Desk transport requires its standard launch flag even for data-free diagnostics. No flagship training plan is issued. The unsigned staging hook is optional.

## Interpreting the speedup

The first sample has three timed batches wider than 96 moves, with a maximum width of 121. The second has none, with a maximum of 92. These widths matter because the stock path can fall back to eager execution. The 128-column packed path must report all 60 timed batches packed per sample. Stock PyTorch emitted a mixed BF16 and FP32 RMS normalization warning. Its ordinary behavior is preserved. Comparisons with the previous Metal path are more informative for the incremental speedup.

## Selection

Each time window contains 5,000 consecutive positions. [Decision analysis](decision.py) pairs the same 12 windows across backends. It averages elapsed seconds across repetitions before calculating ratios. The descriptive 95% range resamples six windows within each sample with replacement 20,000 times, retaining all paired runs together. It measures sensitivity to batch composition and timing noise within this replay. It cannot capture different GPU clocks on another day or correlated drift. We keep Metal 10 unless both orders improve, the lower endpoint clears parity and all numerical limits pass. The throughput rule is inherited from Metal 11. The policy guard was specified before the final replay.

## Interrupted screen

The isolated BF16 moment test passed before the first full readout invocation stopped on its dtype assertion. The original matrix multiplication runs under autocast. The corrected wrapper casts each operand to BF16 where the original matrix multiplication would, keeping the square operation and its derivative in PyTorch. The interrupted log remains private. No timing from that incomplete screen contributes to selection.
