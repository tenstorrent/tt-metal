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
REACH = 1 << 20  # positions the tables and maps cover; a chunk's whole size has to lie below it, however full it is (Dsa.inputs)
MS = {128: 62, 512: 100, 2048: 256}  # a chunk's time in the whole model (6ccbcdf5d03, PREFILL.md)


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
            if dsa:
                att["dsa"] = sparse.Dsa(mesh, ck, T, arena.l1, F.IMG, dsa, decode, self.page, fixed=dfix)
            self.chains[T] = Chain(mesh, fixed, weights, T, arena.l1, arena.size, att, self.page)
        # counters start from zero whenever another program has used the block
        arena.put("prefill", np.zeros((4, 110, F.PAGE // 4), np.uint32), F.PAGE)

    def capture(self, say=None):
        """two passes: the first compiles; no state is touched but that of slot 0, positions 0 .. 127. say: called with a line in
        front of every program, each ended before the next (tests: the last line names a program that hangs)"""
        pad = np.full(2 + 128, 120002, np.int32)
        for T, c in self.chains.items():
            c.inputs(pad, 0, 128, 0, self.tables)
            self._load()
            c.run(say and (lambda l, name: None), say and (lambda l, name, T=T: say(f"{T} tokens, layer {l}: {name}")))
            ttnn.synchronize_device(self.m)
        for T, c in self.chains.items():
            if say:
                say(f"{T} tokens: trace")
            c.trace()

    def _load(self):
        """prefill's counters into L1 if another program has been there. All chips have to be through with it before one of them starts:
        the first shuffle counts on the other chips, where the count would be lost, or fall into what decode is still using"""
        if self.arena.load("prefill"):
            ttnn.synchronize_device(self.m)

    def take(self, left, start=0):
        """how many of a prompt's `left` tokens the next chunk should take, so that all of them take the least time (not simply as many
        as fit: 641 tokens are 256 ms in one 2048 chunk, 162 as 512 + 128). The same while others decode: a call's chunks run back to
        back, so small ones would only make the pause longer (4 x 100 ms); the server's decode steps between calls bound it. start: where
        the chunk begins; sizes that would end past REACH are left out (128 always fits, a start is a multiple of 256)"""
        sizes = [T for T in self.sizes if start + T <= REACH]
        cost = lambda n: next(MS[T] for T in sizes if n <= T)  # a chunk costs what its size costs, however full it is

        def best(n):  # -> (ms, first chunk) of the last n tokens; chunks before the last one are whole and end on a block's edge
            whole = [(MS[T] + best(n - T)[0], T) for T in sizes if T < n and T % BLOCK == 0]
            ways = whole + ([(cost(n), n)] if n <= sizes[-1] else [])
            return min(ways, key=lambda w: (w[0], -w[1])) if ways else (0, sizes[-1])  # 128 alone: decode goes on to the next edge

        far = 2 * sizes[-1]  # a long prompt's chunks are the largest until its end is near
        return sizes[-1] if left > far and sizes[-1] % BLOCK == 0 else best(left)[1]

    def chunk(self, slot, tokens, start, n):
        assert start % BLOCK == 0 and 0 < n <= self.sizes[-1] and len(tokens) == n + 2
        c = self.chains[next(T for T in self.sizes if n <= T)]
        c.inputs(np.asarray(tokens, np.int32), start, start + n, slot, self.tables, late=True)
        self._load()
        c.go()
