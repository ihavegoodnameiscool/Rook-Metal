"""Train a small non-chess classifier. Run after installing rook-metal."""
import argparse
from pathlib import Path
import torch
from torch import nn
from rook_metal import Trainer, SwiGLU


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--save", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--fused", action="store_true", help="Requires NVIDIA CUDA and CuPy")
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    torch.manual_seed(7)
    x = torch.randn(1152, 8)
    y = (x[:, 0] + 0.5 * x[:, 1] > x[:, 2]).long()
    model = nn.Sequential(nn.Linear(8, 64), SwiGLU(fused=args.fused), nn.Linear(32, 2))

    def objective(net, batch):
        features, labels = batch
        return nn.functional.cross_entropy(net(features), labels)

    trainer = Trainer(model, objective, device=args.device, clip_norm=1.,
                      precision="bf16" if args.fused else "fp32",
                      optimizer=lambda params: torch.optim.AdamW(params, lr=0.01))
    if args.resume:
        trainer.load(args.resume)
    validation = (x[1024:], y[1024:])
    before = trainer.evaluate(validation)
    for _ in range(args.steps):
        start = (trainer.steps % 16) * 64
        trainer.train_step((x[start:start+64], y[start:start+64]))
    after = trainer.evaluate(validation)
    print(f"{trainer.device} | step {trainer.steps} | validation loss {before:.4f} -> {after:.4f}")
    if args.save:
        trainer.save(args.save)


if __name__ == "__main__":
    main()
