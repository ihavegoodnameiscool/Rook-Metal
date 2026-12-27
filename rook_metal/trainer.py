"""Train ordinary PyTorch modules with user-defined objectives."""
import math
import os
from pathlib import Path
import tempfile

import torch
from torch import nn


def _move(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: _move(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        items = [_move(v, device) for v in x]
        if hasattr(x, "_fields"):
            return type(x)(*items)
        return type(x)(items)
    return x


class Trainer:
    """Objective signature is loss_fn(model, batch) -> scalar mean loss.

    Supply a factory so the optimizer sees the final device parameters.
    One train_step is one optimizer update. The caller owns sampling.
    """

    def __init__(self, model, loss_fn, *, optimizer=None, device="auto",
                 precision="fp32", clip_norm=None, compile_model=False):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose cpu or cuda")
        if precision not in ("fp32", "bf16"):
            raise ValueError("Choose fp32 or bf16")
        if precision == "bf16":
            if self.device.type != "cuda":
                raise ValueError("BF16 mode requires CUDA")
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise ValueError("This device lacks native BF16")
        if clip_norm is not None and (not math.isfinite(clip_norm) or clip_norm <= 0):
            raise ValueError("clip_norm must be positive and finite")
        self.precision = precision
        self.clip_norm = clip_norm
        self.model = model.to(self.device)
        factory = optimizer if optimizer is not None else torch.optim.AdamW
        self.optimizer = factory(self.model.parameters())
        self.forward = torch.compile(self.model) if compile_model else self.model
        self.loss_fn = loss_fn
        self.steps = 0

    def _loss(self, batch):
        with torch.autocast(self.device.type, dtype=torch.bfloat16,
                            enabled=self.precision == "bf16"):
            loss = self.loss_fn(self.forward, _move(batch, self.device))
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("loss_fn must return a scalar tensor")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite loss")
        return loss

    def train_step(self, batch):
        self.forward.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self._loss(batch)
        loss.backward()
        params = [p for group in self.optimizer.param_groups
                  for p in group["params"] if p.grad is not None]
        if not params:
            raise RuntimeError("The loss did not reach any optimized parameter")
        nn.utils.clip_grad_norm_(params, self.clip_norm or math.inf,
                                error_if_nonfinite=True)
        self.optimizer.step()
        self.steps += 1
        return loss.detach().item()

    @torch.no_grad()
    def evaluate(self, batch):
        was_training = self.forward.training
        try:
            self.forward.eval()
            return self._loss(batch).item()
        finally:
            self.forward.train(was_training)

    def _kind(self):
        cls = type(self.optimizer)
        return cls.__module__ + "." + cls.__qualname__

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(dict(version=1, model=self.model.state_dict(),
                            optimizer=self.optimizer.state_dict(), kind=self._kind(),
                            steps=self.steps, precision=self.precision,
                            clip_norm=self.clip_norm), tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["version"], state["kind"], state["precision"], state["clip_norm"]) != (
                1, self._kind(), self.precision, self.clip_norm):
            raise ValueError("Checkpoint format or training settings differ")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
