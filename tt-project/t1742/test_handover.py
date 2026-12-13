"""CPU-only check of the t1742 hand-over window (no device): the video window the full-size forwards run after the
hand-over, against the grid, and the endpoints it gives. Usage: PYTHONPATH=<tree> python test_handover.py"""
import os, torch
from models.tt_dit.pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS

g = torch.tensor(FLASH_SIGMA_GRIDS[6], dtype=torch.float64)
s = MiniMaxH3Scheduler(shift=12.0); s.set_timesteps(sigmas=g)
total, steps = s.num_inference_steps, 2
assert total == 6, total
for handover, want in ((2, [0.471725, 0.147401, 0.049626, 0.015517, 0.0]), (1, [0.825217, 0.471725, 0.147401, 0.049626, 0.0])):
    w = s.window(handover, total - steps + handover, to_clean=handover != steps) if handover != steps else s.window(steps, total)
    assert w.num_inference_steps == total - steps == 4, (handover, w.num_inference_steps)
    got = [round(float(x), 6) for x in w.sigmas]
    assert got == want, (handover, got)
    print("handover", handover, "sigmas", got, "timesteps", [round(float(t), 6) for t in w.timesteps])
a = s.window(steps, total)
assert a.num_inference_steps == 4  # the audio window keeps its own grid: the same count as the video window
print("OK")
