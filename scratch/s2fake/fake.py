"""No-device check of drive1891's T1891_FWD hooks and of cmp1891.py, with torch stand-ins."""
import importlib.util
import os
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch

setup, out = sys.argv[1], Path(sys.argv[2])
os.environ.update(
    T1891_ROOT=str(out),
    T1891_IN=str(out.parent / "in"),
    T1891_LORA="x",
    T1891_ARM="off",
    T1891_DEADLINE="9e9",
    T1891_FWD="1",
    T1891_LOAD="dit,traces" if setup == "first" else "dit",
)
spec = importlib.util.spec_from_file_location("drive1891", sys.argv[3])
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
assert d.SETUP == setup, d.SETUP
Carry = namedtuple("Carry", "stack_args stack_kwargs")


class Part:
    def __init__(self, k):
        self.k = k

    def forward(self, x):
        return x * self.k

    def __call__(self, x):
        return self.forward(x)


class Block(Part):
    def __init__(self, i, bad):
        self.norm1, self.attn, self.norm2, self.ff = Part(1.0), Part(1.01 + (1e-3 if bad else 0)), Part(1.0), Part(0.99)

    def forward(self, x):
        return self.ff.forward(self.norm2(self.attn(self.norm1(x))))


class Tr:
    def __init__(self, bad):
        self.transformer_blocks = [Block(i, bad and i == 2) for i in range(4)]
        self._adaln_tables = [{"a": torch.ones(3)}]

    def prologue(self, *, traced=False, **inputs):
        return inputs["video_1BVC"].to(torch.bfloat16), Carry((7, torch.ones(2), None), {"onehot": torch.ones(2)})

    def epilogue(self, hidden, carry):
        return hidden.float(), hidden.float()[:3]

    def forward(self, *, traced=False, **inputs):
        hidden, carry = self.prologue(traced=traced, **inputs)
        for b in self.transformer_blocks:
            hidden = b(hidden)
        return self.epilogue(hidden, carry)


class Dev:
    n = 5

    def num_program_cache_entries(self):
        Dev.n += 1
        return Dev.n


class Pipe:
    mesh_device = Dev()


tr = Tr(setup == "first")
d._Fwd(Pipe(), tr)
g = torch.Generator().manual_seed(1)
x = torch.randn(1, 1, 64, 32, generator=g)
for step in range(2):
    v, a = tr.forward(traced=False, video_1BVC=x, timestep=torch.tensor([step]), pad_to=64)
    x = x + 0.1 * v
np.save(out / f"clip-{setup}-frames.npy", (x.numpy().reshape(8, 16, 16) * 40 + 128).clip(0, 255).astype(np.uint8))
np.save(out / f"clip-{setup}-sound.npy", x.numpy().reshape(-1)[:500])
print("FAKE", setup, "ok")
