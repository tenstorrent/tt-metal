"""Host side of the 2D matmuls of prefill: which weight tiles of a layer's DRAM image go to which core, step by step.

Tokens are split over the 11 grid columns, outputs over the 10 grid rows. Step s multiplies the input tiles [s * kb, s * kb + kb).
A chunk is a run of tiles that is contiguous in the image: `kn` input tiles x `ct` output tiles, row by row. Every step has the
same chunks with the same places in the weight buffer; only their DRAM addresses change. The table is the same for all chips."""
from dataclasses import dataclass

import numpy as np

from ..weights import layout as L

COLS, ROWS = 11, 10


@dataclass
class Chunk:
    seg: str
    fmt: str
    ct: int  # output tiles multiplied here
    kn: int
    kofs: int  # first input tile inside the step
    group: int  # output group of the grid row
    col: int  # first output column on the core
    ofs: int  # bytes into the step's weight buffer
    first: bool  # the first chunk of its group in a step
    stride: int  # output tiles per input tile in the image; ct of them, from cofs on, are used
    cofs: int
    addr: list = None  # per step (bank, byte offset in the bank)

    @property
    def bytes(self):
        return self.stride * self.kn * L.TILE[self.fmt, 32]


def plan(layer, names, kb, offs, in_of=None, only=None):
    """names: segments whose outputs are laid side by side; only: the range of HF outputs wanted. in_of(chip 0 input index) -> index among the matmul's inputs.
    -> per grid row: chunks, output tile ids [(segment, first HF output of the tile)] in column order; steps; buffer bytes"""
    groups = {}  # (segment, outputs) -> {input tile: (bank, offset, fmt, ct)}
    for b in range(L.BANKS):
        for r in range(L.READERS):
            at = offs["streams"][r][0]
            for s in L.static(layer, 0, b, r):
                if s.name in names:
                    assert s.th == 32
                    size, (nr, nc) = L.TILE[s.fmt, 32], s.shape
                    ins = s.ins if in_of is None else np.array([in_of(s.name, i) for i in s.ins])
                    assert (ins[::32] % 32 == 0).all()
                    for c0 in range(0, nc, s.ct):
                        cc = min(s.ct, nc - c0)
                        g = groups.setdefault((s.name, tuple(int(s.outs[(c0 + c) * 32]) for c in range(cc))), {})
                        for i in range(nr):
                            g[int(ins[i * 32]) // 32] = (b, at + (nr * c0 + i * cc) * size, s.fmt, cc)
                at += s.bytes
    kin = {max(g) + 1 for g in groups.values()}
    assert len(kin) == 1, kin
    kin = kin.pop()
    steps = -(-kin // kb)
    assert kin % kb == 0
    # widest groups first, each onto the emptiest grid row; what does not fit under the even share is split (both rows then
    # read the whole group)
    lo, hi = only or (0, 1 << 30)
    part = {k: [c for c, o in enumerate(k[1]) if lo <= o < hi] for k in groups}  # a run of columns of the group
    groups = {k: g for k, g in groups.items() if part[k]}
    share = -(-sum(len(part[k]) for k in groups) // ROWS)
    rows = [[] for _ in range(ROWS)]
    width = lambda r: sum(n for _, _, n in r)
    for key in sorted(groups, key=lambda k: (-len(part[k]), names.index(k[0]), k[1])):
        c, left = part[key][0], len(part[key])
        while left:
            r = min(rows, key=width)
            n = min(left, max(1, share - width(r)))
            r.append((key, c, n))
            c, left = c + n, left - n
    out = []
    for row in rows:
        chunks, cols, col, ofs = [], [], 0, 0
        for gi, (key, cofs, ct) in enumerate(row):
            g, shape = groups[key], None
            for s in range(steps):
                runs = []
                for k in range(s * kb, s * kb + kb):
                    b, a, fmt, cc = g[k]
                    if runs and runs[-1][1] == b and runs[-1][2] + (k - runs[-1][0]) * cc * L.TILE[fmt, 32] == a:
                        runs[-1][3] += 1
                    else:
                        runs.append([k, b, a, 1])
                if shape is None:
                    shape = [(k - s * kb, n) for k, _, _, n in runs]
                    mine = []
                    for i, (kofs, n) in enumerate(shape):
                        mine.append(Chunk(key[0], fmt, ct, n, kofs, gi, col, ofs, i == 0, cc, cofs, []))
                        ofs += mine[-1].bytes
                assert shape == [(k - s * kb, n) for k, _, _, n in runs], (key, s)
                for c, r in zip(mine, runs):
                    c.addr.append((r[1], r[2]))
            chunks += mine
            cols += [(key[0], o) for o in key[1][cofs : cofs + ct]]
            col += ct
        out.append((chunks, cols, ofs))
    return out, steps
