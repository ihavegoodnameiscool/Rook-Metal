# Train your own model

Install with `python -m pip install .` from the repository root. Use Python 3.10+ and PyTorch 2.6+. To keep a CUDA-enabled PyTorch build, install it first. For NVIDIA CUDA 12 with compatible drivers and NVRTC, the optional `python -m pip install ".[cuda12]"` extra adds CuPy. The Python package does not import the research trainer.

## A complete regression loop

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from rook_metal import Trainer

torch.manual_seed(7)
x = torch.randn(512, 6)
y = x[:, :1] - x[:, 3:4]
batches = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
model = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 1))

def objective(net, batch):
    features, targets = batch
    return nn.functional.mse_loss(net(features), targets)

trainer = Trainer(model, objective, clip_norm=1.0,
                  optimizer=lambda params: torch.optim.AdamW(params, lr=0.003))
for epoch in range(4):
    for batch in batches:
        loss = trainer.train_step(batch)
    print(epoch, trainer.steps, loss)
trainer.save("regression.pt")
```

Replace the model, data loader and objective independently. The callback takes the model and one batch and returns a scalar tensor. Tensors nested in lists, tuples and dictionaries are moved to the chosen device. A step clears gradients, computes the loss, checks for nonfinite values, backpropagates, checks or clips the gradient norm and updates once. Use dense gradients. Reporting the scalar loss synchronizes the GPU. For validation use `trainer.evaluate(batch)`.

- `device="auto"` chooses CUDA when available and CPU otherwise. Set `device="cpu"` or `device="cuda:0"` explicitly to override.
- FP32 is the default. Set `precision="bf16"` on CUDA devices with native support. Keep model parameters in FP32.
- `compile_model=True` opts into torch.compile on compatible setups. Try eager first. Do not combine compilation with the custom CuPy path.
- Restore with `trainer.load("regression.pt")` after constructing an equivalent trainer. Use your own trusted checkpoints. The file contains model and optimizer states, precision, clipping settings and completed steps. Manage sampler position, scheduler, randomness and distributed execution yourself. Export just the weights with `torch.save(trainer.model.state_dict(), "weights.pt")`.

## Use the pieces independently

`SwiGLU()` takes a tensor with even final width, splits it into gate and value halves and returns SiLU(gate) times value. `SwiGLU(fused=True)` opts into the [variable-width kernel](../rook_metal/swiglu.cu) derived from Rook's original width-192 implementation. It needs NVIDIA SM80+, CUDA BF16 input and compatible CuPy. It supports first derivatives. Check numerical agreement on your GPU before use.

```bash
python -m unittest discover -s tests -v
python examples/train.py --device cuda --fused
```

The CUDA parity test skips on unsupported hosts. The new variable-width path has not been benchmarked on the flagship GPU. Measure validation loss and examples per second on the same data before adopting it.

For batches of independent variable-length sequences, group nearby lengths and crop padding before encoding. Lengths stay on CPU. The callback receives a boolean mask with True for real tokens. Pass the inverse to a PyTorch transformer padding mask.

```python
import torch
from rook_metal import bucketed_mean

x = torch.randn(4, 140, 32)
layer = torch.nn.TransformerEncoderLayer(32, 4, batch_first=True, dropout=0)
out = bucketed_mean(x, [140, 12, 23, 60],
                    lambda v, valid: layer(v, src_key_padding_mask=~valid))
assert out.shape == (4, 32)
```

Rows longer than the final bucket retain the full input width. Results return in original order. Use right padding. Cropping can change batch-dependent layers such as BatchNorm, and many small groups may run slower. This example uses one encoder and explicit pooling, independent of the optional trainer.
