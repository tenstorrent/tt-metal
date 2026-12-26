"""Prefill as the backend uses it: chunks of a prompt into decode's state (paged latents and keys, rings, partial groups).

    p = Prefill(mesh, ck, weights, tables, decode, arena)
    p.capture()                                  # compiles, then one trace per chunk size; the mesh needs a trace region
    p.chunk(slot, tokens, start, n)              # tokens: ids of positions start - 2 .. start + n - 1 (120002 in front of position 0)

A chunk starts at a multiple of 256 and has any length up to max(p.sizes); a prompt's last token is left to decode, which gives the
first new token. Nothing is waited for: the state is there for whatever is submitted next on the same command queue."""
import numpy as np, ttnn

from . import frame as F
from .chain import Chain, Fixed
from .device import dram
from . import dsa as sparse, swa as sliding

BLOCK = 256


class Prefill:
    def __init__(self, mesh, ck, weights, tables, decode, arena, sizes=(128, 512), layers=range(42)):
        """weights: tt/weights/device.py Weights, loaded; tables: engram Tables; decode: tt/decode/program.py Decode (its ring, rings,
        pool, pool_stride); arena: tt/decode/arena.py Arena"""
        self.m, self.tables, self.arena, self.sizes = mesh, tables, arena, sorted(sizes)
        layers = list(layers)
        fixed = Fixed(mesh, ck, weights, layers, stop=41)
        self.page = dram(mesh, np.zeros((4, F.PAGE), np.uint8), F.PAGE)
        swa, dsa = [l for l in layers if l not in F.L.DSA], [l for l in layers if l in F.L.DSA]
        # weights, shared by all sizes
        wfix = sliding.Fixed(mesh, ck, swa) if swa else None
        dfix = sparse.Fixed(mesh, ck, dsa) if dsa else None
        self.chains = {}
        for T in self.sizes:
            att = {}
            if swa:
                att["swa"] = sliding.Swa(mesh, ck, T, arena.l1, F.IMG, swa, (decode.ring, decode.rings, decode.swa), self.page, fixed=wfix)
                att["swa"].defs.setdefault("ROUND_V", 1)  # until the class sets it
            if dsa:
                att["dsa"] = sparse.Dsa(mesh, ck, T, arena.l1, F.IMG, dsa, decode, self.page, fixed=dfix)
            self.chains[T] = Chain(mesh, fixed, weights, T, arena.l1, arena.size, att, self.page)
        # counters start from zero whenever another program has used the block
        arena.put("prefill", np.zeros((4, 110, F.PAGE // 4), np.uint32), F.PAGE)

    def capture(self):
        """two passes: the first compiles; no state is touched but that of slot 0, positions 0 .. 127"""
        pad = np.full(2 + 128, 120002, np.int32)
        for T, c in self.chains.items():
            c.inputs(pad, 0, 128, 0, self.tables)
            self.arena.load("prefill")
            c.run()
            ttnn.synchronize_device(self.m)
        for T, c in self.chains.items():
            c.trace()

    def chunk(self, slot, tokens, start, n):
        assert start % BLOCK == 0 and 0 < n <= self.sizes[-1] and len(tokens) == n + 2
        c = self.chains[next(T for T in self.sizes if n <= T)]
        c.inputs(np.asarray(tokens, np.int32), start, start + n, slot, self.tables)
        self.arena.load("prefill")
        c.go()
