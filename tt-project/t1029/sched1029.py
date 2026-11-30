"""Split 1a: the sigma schedule the device run uses (snapshot's scheduler) beside the official diffusers scheduler
and ComfyUI's `simple` schedule for the card's 8 steps. CPU only."""
import importlib.util, sys, torch

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

snap = load(sys.argv[1] + "/models/tt_dit/pipelines/minimax_h3/scheduler.py", "snap_sched")
for name, shift in (("video", 12.0), ("audio", 3.0)):
    s = snap.MiniMaxH3Scheduler(shift=shift); s.set_timesteps(5)
    print("device", name, "shift", shift, "sigmas", [round(float(x), 5) for x in s.sigmas],
          "timesteps", [round(float(x), 5) for x in s.timesteps],
          "step coeff", [round(float(s.step_coefficient(i)), 5) for i in range(len(s.timesteps))])
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler as Ref
for name, shift in (("video", 12.0), ("audio", 3.0)):
    r = Ref(shift=shift); r.set_timesteps(5)
    print("diffusers", name, "sigmas", [round(float(x), 5) for x in r.sigmas], "timesteps", [round(float(x), 5) for x in r.timesteps])
def simple(steps, shift):
    t = torch.arange(1, 1001) / 1000; sig = shift * t / (1 + (shift - 1) * t); ss = len(sig) / steps
    return [round(float(sig[-(1 + int(x * ss))]), 5) for x in range(steps)] + [0.0]
for steps in (4, 8, 12):
    print("comfy simple", steps, "steps video", simple(steps, 12.0), "audio", simple(steps, 3.0))
