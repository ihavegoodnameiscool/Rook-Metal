"""Diagnostic long-tail average. Never selects or replaces the official policy."""
import torch
import schedule
from safetensors.torch import save_file
from control_data import digest
from recipe import replace_file

RATE = .003
NAME = 'diagnostic-ema003.safetensors'

class Secondary:
    def __init__(self, step=0, state=None, model=None):
        if not 0 <= step <= schedule.STEPS:
            raise ValueError('Bad secondary average step')
        self.step = step
        self.values = {}
        if state is not None:
            if (state['rate'], state['first'], state['step']) != (RATE, schedule.FIRST, step):
                raise ValueError('Secondary average contract changed')
            self.values = schedule.recover(state['values'], model, step)
        elif step >= schedule.FIRST:
            raise ValueError('Missing secondary average')

    def state(self):
        return dict(step=self.step, first=schedule.FIRST, rate=RATE, values=self.values)

    @torch.no_grad()
    def observe(self, model, step):
        if step != self.step + 1 or step > schedule.STEPS:
            raise ValueError('Skipped or repeated secondary average update')
        if step == schedule.FIRST:
            self.values = {k:p.detach().clone() for k,p in model.named_parameters()}
        elif step > schedule.FIRST:
            torch._foreach_lerp_([self.values[k] for k,p in model.named_parameters()],
                                 list(model.parameters()), RATE)
        self.step = step

    def publish(self, model, out):
        if self.step != schedule.STEPS:
            raise ValueError('Incomplete secondary average')
        if not torch.stack([torch.isfinite(p).all() for p in self.values.values()]).all().item():
            raise FloatingPointError('Nonfinite secondary average')
        path = out / NAME
        tmp = path.with_suffix('.tmp')
        save_file(schedule.published(model,self.values),str(tmp))
        replace_file(tmp,path)
        return dict(file=NAME, sha256=digest(path), rate=RATE, first=schedule.FIRST, step=self.step)
