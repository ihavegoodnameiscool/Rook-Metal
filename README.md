# Rook Metal 12

Private source snapshot of the Rook chess model and CUDA backend. The integrated Python and CUDA sources are in src. The top-level files document the Metal 12 changes and frozen RTX 5060 Ti benchmarks.

[Benchmark results](REPORT.md) · [GPU profile](PROFILE.md) · [Methods](METHODS.md)

Open dashboard.html locally for interactive results. Run python validate.py with NumPy installed to check the archived benchmark records. The test scripts are worker entry points for the original environment.

This snapshot excludes training data, checkpoints, deployment tooling, private logs and machine-specific plans. It cannot launch training by itself. Benchmark throughput excludes optimizer updates. No playing strength result is implied.
