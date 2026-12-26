"""Read-only CUDA graph for the stock infinite-threshold L2 gradient check."""
import torch
class NormGuard:
    def __init__(self,model):
        self.model=model
        self.buffers={}
    def __call__(self,width):
        grads=tuple(p.grad for p in self.model.parameters() if p.grad is not None)
        if width>128:return torch.nn.utils.clip_grad_norm_(self.model.parameters(),float('inf'),error_if_nonfinite=True)
        bucket=64 if width<=64 else 96
        if bucket not in self.buffers:
            def norm():return torch.stack(torch._foreach_norm(grads,2.)).norm()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                norm()
                capture=torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture,stream=stream):value=norm()
            torch.cuda.current_stream().wait_stream(stream)
            self.buffers[bucket]=grads,capture,value
        cached,capture,value=self.buffers[bucket]
        if len(cached)!=len(grads) or any(a is not b for a,b in zip(grads,cached)):
            raise RuntimeError('Captured gradient references changed')
        capture.replay()
        if not torch.isfinite(value).item():raise FloatingPointError('Nonfinite gradient norm')
        return value
