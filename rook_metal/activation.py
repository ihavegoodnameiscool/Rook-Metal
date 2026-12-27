"""Opt-in CUDA kernels on PyTorch's active stream, without a host copy."""
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


@lru_cache(None)
def _module(device):
    import cupy as cp
    with cp.cuda.Device(device):
        return cp.RawModule(code=Path(__file__).with_name("swiglu.cu").read_text())


def _launch(name, n, width, *tensors):
    import cupy as cp
    import numpy as np
    device = tensors[0].get_device()
    with torch.cuda.device(device), cp.cuda.Device(device):
        stream = torch.cuda.current_stream()
        with cp.cuda.ExternalStream(stream.cuda_stream):
            fn = _module(device).get_function(name)
            # Raw pointers are passed as pointer-sized arguments. Torch owns
            # all allocations, including the output, on this same stream.
            args = (np.int32(n), np.int32(width), *(np.uint64(t.data_ptr()) for t in tensors))
            fn(((n + 255) // 256,), (256,), args)


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        y = x.new_empty((*x.shape[:-1], x.size(-1) // 2))
        _launch("swiglu", y.numel(), y.size(-1), x, y)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _launch("reverse_swiglu", dy.numel(), dy.size(-1), x, dy.contiguous(), dx)
        return dx


class SwiGLU(nn.Module):
    """Halve the final dimension. Use fused=True for CUDA BF16 with CuPy."""

    def __init__(self, *, fused=False):
        super().__init__()
        self.fused = fused

    def forward(self, x):
        if not x.ndim or not x.size(-1) or x.size(-1) % 2:
            raise ValueError("Expected a positive even final dimension")
        if self.fused:
            if not x.is_cuda or x.dtype != torch.bfloat16 or torch.version.hip:
                raise ValueError("Fused SwiGLU requires NVIDIA CUDA and BF16 input")
            if torch.cuda.get_device_capability(x.device)[0] < 8:
                raise ValueError("Fused SwiGLU needs SM80 or newer")
            if x.numel() >= 2**31:
                raise ValueError("Input exceeds the kernel indexing limit")
            if x.numel():
                return _Fused.apply(x.contiguous())
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
