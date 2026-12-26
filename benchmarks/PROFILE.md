# Rook Metal GPU profile

Median CUDA event times across 59 warmed batches of 500. The safety check includes a scalar readback.

| Stage | Metal 10 ms | Candidate ms | Change |
|---|---:|---:|---:|
| Padding | 0.658 | 0.691 | +5.12% |
| Copy | 0.590 | 0.592 | +0.24% |
| Forward and backward | 110.179 | 107.266 | -2.64% |
| Safety | 0.600 | 0.615 | +2.45% |

## Intervals by starting landmark

Each graph was replayed five times for each of two batches. Intervals include event overhead and can include work from adjacent operations. These estimates are for attribution only.

| Group | Metal 10 ms | Candidate ms | Difference ms |
|---|---:|---:|---:|

## Approximate move readout intervals

Forward runs from the origin and destination projection to the first signature projection in each of three move groups. Backward runs from the first signature gradient to the origin and destination gradient. This excludes some readout work and can include other branches. The backward interval starting at from_to includes the board encoder, so it is excluded here.

| Input | Direction | Metal 10 ms | Metal 12 ms | Difference ms |
|---|---|---:|---:|---:|
| 0 | Forward | 16.529 | 10.460 | -6.069 |
| 0 | Backward | 25.109 | 25.483 | +0.374 |
| 50 | Forward | 14.498 | 9.745 | -4.752 |
| 50 | Backward | 25.074 | 25.264 | +0.190 |
