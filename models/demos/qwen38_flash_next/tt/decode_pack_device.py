# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A decode step's position pack built on device (Qwen38FlashNextModel.decode_pack / decode_fields, bit for bit).

The pack of a decode input set (KV row, RoPE row, the row's flags, the QSA indexer's keep / hold / store / query
scalars and its dense / tail / mask / inv index rows, the RoPE rows of the query and the completing block) depends only
on each chip's user position p and whether it takes the step. The host builds it per input set (decode_fields +
DecodePack.host + the mesh host tensor: ~2.4 ms per set at 32 users, ~4.5 ms per chained MTP depth with its write,
2026-11-26 [M]); a verify step has k + 1 sets and a k-draft chain k - 1 depths. Here the same values come from a small
state row per chip (pos, takes, the row's takes) in one trace-capturable op sequence: fp32 arithmetic on integers below
2^24 (exact: add, multiply by 0.25, floor, compare), integers through an fp32 -> int32 typecast (-1 for SKIP /
SENTINEL: the same 32 bits as the host's), floats bitcast, each field at its pack offset, zero between fields.

build_pack(ops, state, layout) runs on a backend: ttnn ops (TtnnOps, on device) or TorchOps (the host emulation the
tests compare with DecodePack.host(decode_fields)). State row per chip, fp32 [STATE_WIDTH]: [pos, takes, 0 .., the
row's takes at FLAGS_AT ..] (state_rows builds it on the host)."""

from dataclasses import dataclass

import torch

STATE_WIDTH = 64
POS, TAKES, FLAGS_AT = 0, 1, 32
FLOAT_FIELDS = ("flags", "qsa.keep", "qsa.hold", "qsa.query")  # fp32 bit patterns; every other field is an integer


@dataclass(frozen=True)
class PackLayout:
    """What the pack's values depend on besides the state: the pack's fields {name: (offset, width)} and total width,
    the users per mesh row, and the QSA indexer's constants (None without one)."""

    fields: tuple  # ((name, offset, width), ...) in pack order
    width: int
    cols: int
    ratio: int = 0
    dense_rows: int = 0
    block_topk: int = 0
    rope_offset: int = 0

    @classmethod
    def of(cls, model):
        pack = model.decode_pack()
        fields = tuple((name, off, w) for name, (off, w) in pack.fields.items())
        indexer = model._indexer()
        if indexer is None:
            return cls(fields, pack.width, model.cols)
        c = indexer.cfg
        return cls(
            fields,
            pack.width,
            model.cols,
            ratio=c.compress_ratio,
            dense_rows=c.dense_rows,
            block_topk=c.block_topk,
            rope_offset=indexer._rope_offset,
        )

    def aligned(self, width):
        return -(-width // 32) * 32


def state_rows(positions, active):
    """Host: positions int [rows, cols] (any value where not active), active bool [rows, cols] -> fp32 [rows, cols,
    STATE_WIDTH], chip (r, c)'s state row."""
    positions = torch.as_tensor(positions, dtype=torch.long)
    active = torch.as_tensor(active, dtype=torch.bool)
    rows, cols = active.shape
    assert cols <= STATE_WIDTH - FLAGS_AT, f"{cols} users per row"
    state = torch.zeros(rows, cols, STATE_WIDTH)
    state[..., POS] = torch.where(active, positions, 0).float()
    state[..., TAKES] = active.float()
    state[..., FLAGS_AT : FLAGS_AT + cols] = active.float()[:, None, :].expand(rows, cols, cols)
    assert int(state[..., POS].max()) < 1 << 24, "positions past fp32's exact integers"
    return state


def build_pack(ops, state, layout):
    """state: one chip's state row [1, 1, 1, STATE_WIDTH] fp32 (ops' tensor) -> the pack row [1, 1, 1, layout.width]
    as 32-bit values (ops.bits_int / ops.bits_float). Every op here is exact on fp32 integers below 2^24."""
    pos = ops.cols(state, POS, POS + 1)
    a = ops.cols(state, TAKES, TAKES + 1)
    p = ops.mul(pos, a)  # 0 where the chip takes no input
    r = float(layout.ratio)
    parts = []
    for name, _, width in layout.fields:
        wa = layout.aligned(width)
        j = ops.arange(wa)  # [1, 1, 1, wa]: the column inside the field
        valid = ops.lt_s(j, float(width))  # 0 on the pad columns up to the next field
        if name == "rows":  # the KV row: p where the chip takes the input, else SKIP (-1)
            v = ops.sub_s(ops.mul(ops.add_s(pos, 1.0), a), 1.0)
        elif name == "rope_pos":
            v = p
        elif name == "flags":  # the row's users that take the step, fp32 0 / 1
            v = ops.cols(state, FLAGS_AT, FLAGS_AT + wa)
        elif name == "qsa.keep":  # 0 at a block start of a taken input, else 1
            v = ops.rsub_s(ops.mul(a, ops.eq_s(_mod(ops, p, r), 0.0)), 1.0)
        elif name == "qsa.hold":
            v = a
        elif name == "qsa.store_index":  # the block a taken input completes, else -1
            completes = ops.mul(a, ops.eq_s(_mod(ops, ops.add_s(p, 1.0), r), 0.0))
            v = ops.sub_s(ops.mul(ops.add_s(_floor_div(ops, p, r), 1.0), completes), 1.0)
        elif name == "qsa.query":
            v = p
        elif name == "qsa.dense":  # j where j <= own (own = p below dense_rows, else 0), else SENTINEL (-1)
            own = ops.mul(p, ops.lt_s(p, float(layout.dense_rows)))
            v = ops.sub_s(ops.mul(ops.add_s(j, 1.0), ops.le(j, own)), 1.0)
        elif name == "qsa.tail":  # the partial block's tokens (p + 1) // r * r + j up to p, else SENTINEL
            tok = ops.add(j, ops.mul_s(_floor_div(ops, ops.add_s(p, 1.0), r), r))
            v = ops.sub_s(ops.mul(ops.add_s(tok, 1.0), ops.le(tok, p)), 1.0)
        elif name in ("qsa.mask", "qsa.inv"):  # sparse rows where a taken input sees more than block_topk blocks
            sparse = ops.mul(a, ops.gt_s(_floor_div(ops, ops.add_s(p, 1.0), r), float(layout.block_topk)))
            v = ops.neg(sparse) if name == "qsa.mask" else ops.sub_s(sparse, 1.0)  # -1 = SENTINEL bits
        elif name == "qsa.q_pos":
            v = ops.add_s(p, float(layout.rope_offset))
        elif name == "qsa.store_pos":
            v = ops.add_s(ops.relu(ops.add_s(p, 1.0 - r)), float(layout.rope_offset))
        else:
            raise KeyError(f"no device formula for pack field {name}")
        if v is not j and ops.width(v) == 1:  # a scalar field: over its columns
            v = ops.add(v, ops.mul_s(j, 0.0))
        v = ops.mul(v, valid)  # 0 on the pad columns
        parts.append(ops.bits_float(v) if name in FLOAT_FIELDS else ops.bits_int(v))
    return ops.concat(parts)


def _floor_div(ops, x, r):
    return ops.floor(ops.mul_s(x, 1.0 / r))  # r a power of two: x / r exact


def _mod(ops, x, r):
    return ops.sub(x, ops.mul_s(_floor_div(ops, x, r), r))


class TorchOps:
    """build_pack's ops on torch fp32 [1, 1, 1, w] tensors (the host emulation: the device's results, op for op)."""

    @staticmethod
    def cols(t, a, b):
        return t[..., a:b].clone()

    @staticmethod
    def arange(w):
        return torch.arange(w, dtype=torch.float32)[None, None, None]

    @staticmethod
    def width(t):
        return t.shape[-1]

    add = staticmethod(lambda a, b: a + b)
    sub = staticmethod(lambda a, b: a - b)
    mul = staticmethod(lambda a, b: a * b)
    add_s = staticmethod(lambda a, s: a + s)
    sub_s = staticmethod(lambda a, s: a - s)
    rsub_s = staticmethod(lambda a, s: s - a)
    mul_s = staticmethod(lambda a, s: a * s)
    neg = staticmethod(lambda a: -a)
    floor = staticmethod(torch.floor)
    relu = staticmethod(torch.relu)
    le = staticmethod(lambda a, b: (a <= b).float())
    lt_s = staticmethod(lambda a, s: (a < s).float())
    gt_s = staticmethod(lambda a, s: (a > s).float())
    eq_s = staticmethod(lambda a, s: (a == s).float())

    @staticmethod
    def bits_int(v):
        assert torch.equal(v, v.round()), "a non-integer in an integer field"
        return v.to(torch.int64).to(torch.int32)

    @staticmethod
    def bits_float(v):
        return v.contiguous().view(torch.int32)

    @staticmethod
    def concat(parts):
        return torch.cat(parts, dim=-1)


def emulate(state, layout):
    """Host: state fp32 [rows, cols, STATE_WIDTH] -> int32 [rows, cols, 1, layout.width], the rows the device builds
    (compare with DecodePack.host(decode_fields(...)))."""
    rows, cols = state.shape[:2]
    out = torch.zeros(rows, cols, 1, layout.width, dtype=torch.int32)
    for r_ in range(rows):
        for c_ in range(cols):
            out[r_, c_, 0] = build_pack(TorchOps, state[r_, c_][None, None, None], layout)[0, 0, 0]
    return out


class TtnnOps:
    """build_pack's ops on device (fp32 TILE [1, 1, 1, w] per chip; the result uint32 ROW_MAJOR). Every tensor made
    goes into owned (free_owned after the result is copied out); the column constants are made once (arange) and
    kept. Device ops only after the constants exist: a trace captures build_pack."""

    def __init__(self, mesh):
        import ttnn

        self.ttnn, self.mesh = ttnn, mesh
        self.owned = []
        self._arange = {}

    def _own(self, t):
        self.owned.append(t)
        return t

    def free_owned(self):
        for t in self.owned:
            self.ttnn.deallocate(t)
        self.owned = []

    def free(self):
        self.free_owned()
        for t in self._arange.values():
            self.ttnn.deallocate(t)
        self._arange = {}

    def prepare(self, layout):
        """The column constants of every field width, before any capture."""
        for _, _, width in layout.fields:
            self.arange(layout.aligned(width))

    def arange(self, w):
        ttnn = self.ttnn
        if w not in self._arange:
            self._arange[w] = ttnn.from_torch(
                torch.arange(w, dtype=torch.float32)[None, None, None],
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return self._arange[w]

    def cols(self, t, a, b):
        return self._own(self.ttnn.slice(t, (0, 0, 0, a), (1, 1, 1, b)))

    @staticmethod
    def width(t):
        return t.shape[-1]

    def add(self, a, b):
        return self._own(self.ttnn.add(a, b))

    def sub(self, a, b):
        return self._own(self.ttnn.subtract(a, b))

    def mul(self, a, b):
        return self._own(self.ttnn.multiply(a, b))

    def add_s(self, a, s):
        return self._own(self.ttnn.add(a, s))

    def sub_s(self, a, s):
        return self._own(self.ttnn.subtract(a, s))

    def rsub_s(self, a, s):
        return self.add_s(self.neg(a), s)

    def mul_s(self, a, s):
        return self._own(self.ttnn.multiply(a, s))

    def neg(self, a):
        return self._own(self.ttnn.neg(a))

    def floor(self, a):
        return self._own(self.ttnn.floor(a))

    def relu(self, a):
        return self._own(self.ttnn.relu(a))

    def le(self, a, b):
        return self._own(self.ttnn.le(a, b))

    def lt_s(self, a, s):
        return self._own(self.ttnn.lt(a, s))

    def gt_s(self, a, s):
        return self._own(self.ttnn.gt(a, s))

    def eq_s(self, a, s):
        return self._own(self.ttnn.eq(a, s))

    def bits_int(self, v):
        ttnn = self.ttnn
        i32 = self._own(ttnn.typecast(v, ttnn.int32))  # exact: integers below 2^24, -1 for SKIP / SENTINEL
        return self._row_major(self._own(ttnn.bitcast(i32, ttnn.uint32)))

    def bits_float(self, v):
        return self._row_major(self._own(self.ttnn.bitcast(v, self.ttnn.uint32)))

    def _row_major(self, t):
        return self._own(self.ttnn.to_layout(t, self.ttnn.ROW_MAJOR_LAYOUT))

    def concat(self, parts):
        return self._own(self.ttnn.concat(parts, dim=-1))


def build_pack_device(ops, state_rm, layout, packed):
    """Device: one chip-row state (fp32 ROW_MAJOR [1, 1, 1, STATE_WIDTH] per chip) -> its pack, copied into packed
    (the step's persistent uint32 ROW_MAJOR [1, 1, 1, layout.width] tensor, which its unpack reads). Intermediates
    freed. A trace captures it."""
    ttnn = ops.ttnn
    try:
        state = ops._own(ttnn.to_layout(state_rm, ttnn.TILE_LAYOUT))
        ttnn.copy(build_pack(ops, state, layout), packed)
    finally:
        ops.free_owned()


def build_pack_from_bits(ops, state_bits, layout):
    """Device: a state row stored as 32-bit patterns in a uint32 ROW_MAJOR row ([1, 1, 1, STATE_WIDTH] per chip, a
    verify step's packed row: state_rows' fp32 values bitcast) -> a new pack row (uint32 ROW_MAJOR [1, 1, 1,
    layout.width], the caller owns it). Intermediates freed. A trace captures it."""
    ttnn = ops.ttnn
    try:
        tiled = ops._own(ttnn.to_layout(state_bits, ttnn.TILE_LAYOUT))
        state = ops._own(ttnn.bitcast(tiled, ttnn.float32))
        out = build_pack(ops, state, layout)
        ops.owned = [t for t in ops.owned if t is not out]  # by identity (== is an on-device eq)
        return out
    finally:
        ops.free_owned()
