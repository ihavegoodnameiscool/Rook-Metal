import importlib.util
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from rook_metal import Trainer, SwiGLU, bucketed_mean


class TestAPI(unittest.TestCase):
    def test_resume_and_eval(self):
        torch.manual_seed(41)
        def make():
            return Trainer(nn.Linear(2, 1),
                           lambda m, b: (m(b["x"][0])-b["y"]).square().mean(),
                           device="cpu", clip_norm=1.)
        batch = {"x": [torch.randn(6, 2)], "y": torch.randn(6, 1)}
        a, b = make(), make()
        a.train_step(batch)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.pt"
            a.save(path)
            b.load(path)
        self.assertEqual(a.evaluate(batch), b.evaluate(batch))
        self.assertTrue(a.model.training)
        a.train_step(batch)
        b.train_step(batch)
        self.assertEqual(b.steps, 2)
        for x, y in zip(a.model.parameters(), b.model.parameters()):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_bad_loss(self):
        net = nn.Linear(2, 1)
        t = Trainer(net, lambda m, x: m(x).sum() * float("nan"), device="cpu")
        with self.assertRaises(FloatingPointError):
            t.train_step(torch.ones(2, 2))
        self.assertEqual(t.steps, 0)

    def test_bucket_order_padding_and_overflow(self):
        x = torch.randn(5, 19, 3, requires_grad=True)
        lengths = [11, 1, 4, 19, 2]
        result = bucketed_mean(x, lengths, lambda a, mask: a.square(), widths=(2, 8))
        ref = torch.stack([a[:n].square().mean(0) for a, n in zip(x, lengths)])
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0],
                                   torch.autograd.grad(ref.sum(), x)[0])
        with self.assertRaises(ValueError):
            bucketed_mean(x, [0]*5, lambda a, m: a)

    def test_activation(self):
        self.assertTrue(torch.autograd.gradcheck(SwiGLU(), torch.randn(
            2, 14, dtype=torch.double, requires_grad=True)))
        with self.assertRaises(ValueError):
            SwiGLU()(torch.ones(5))

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda
                         and torch.cuda.get_device_capability()[0] >= 8
                         and importlib.util.find_spec("cupy"), "Needs CUDA SM80+ and CuPy")
    def test_cuda(self):
        for width in (1, 33, 192, 257):
            x = torch.randn(5, 3, 2*width, device="cuda", dtype=torch.bfloat16,
                            requires_grad=True).transpose(0, 1)
            a, b = SwiGLU()(x), SwiGLU(fused=True)(x)
            grad = torch.randn_like(a)
            torch.testing.assert_close(a, b, atol=.02, rtol=.02)
            torch.testing.assert_close(torch.autograd.grad(a, x, grad)[0],
                                       torch.autograd.grad(b, x, grad)[0], atol=.03, rtol=.03)
