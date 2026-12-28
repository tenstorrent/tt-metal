"""Generate the single-draw sampler's random words on the two vocabulary shards."""
import torch
import ttnn

from sample4 import kernel
from single_draw import SingleDraw, TRAIN


class DeviceDraw(SingleDraw):
    def __init__(self, mesh, temperature=TRAIN):
        super().__init__(mesh, temperature)
        state = torch.zeros(2, 640, dtype=torch.int64)
        state[:, 625] = torch.arange(2)
        self.state = self.upload(state.to(torch.uint32), split=True)
        self.next_draws = self.upload(torch.zeros(24, 32, dtype=torch.uint32), split=True)
        self.seeded = False

    def manual_seed(self, seed):
        if type(seed) is not int or not 0 <= seed <= 0xffffffff:
            raise ValueError("Expected an unsigned 32-bit rollout seed")
        self.finish(self.local, 0, seed)
        self.seeded = True
        return self

    def prepare(self, rows, generator):
        if generator is not self or not self.seeded:
            raise ValueError("Seed the device stream before sampling")

    def finish(self, summaries, rows, seed=0):
        tensors = [summaries, self.draws, self.result, self.state, self.next_draws]
        desc = kernel(self.mesh, 'finish_rng.cpp', tensors, 32 * 1024, (rows, seed))
        ttnn.generic_op(tensors, desc)
        self.draws, self.next_draws = self.next_draws, self.draws
