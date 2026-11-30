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

import functools
from dataclasses import dataclass

import torch

STATE_WIDTH = 64
POS, TAKES, FLAGS_AT = 0, 1, 32
# fp32 bit patterns; every other field is an integer. Only 0 / 1 values: the device reads a float field back with a
# uint32 -> float32 bitcast, which keeps the top 19 bits of each pattern (2026-11-27, test_galaxy_tilize_bits); the QSA
# query position is an integer field (typecast on the device, exact below 2^24), it was a float one until then.
FLOAT_FIELDS = ("flags", "qsa.keep", "qsa.hold")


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

    @functools.lru_cache(maxsize=None)  # noqa: B019 - a frozen layout: one pair per layout
    def column_masks(self):
        """fp32 [1, 1, 1, width] each: 1 on the integer fields' columns / on the float fields' columns, 0 elsewhere
        (the other kind and the pad columns up to each field's aligned end)."""
        ints, floats = torch.zeros(self.width), torch.zeros(self.width)
        for name, off, w in self.fields:
            (floats if name in FLOAT_FIELDS else ints)[off : off + w] = 1.0
        return ints[None, None, None], floats[None, None, None]

    @functools.lru_cache(maxsize=None)  # noqa: B019 - a frozen layout: one row per layout
    def bits_scale(self):
        """fp32 [1, 1, 1, width]: what build_pack_lean multiplies the pack's values by before the int32 typecast: 1 on
        the integer fields' columns, FLOAT_ONE_BITS on the float fields' (their 0 / 1 become the bit patterns of 0.0 /
        1.0), 0 on the pad columns."""
        ints, floats = self.column_masks()
        return ints + floats * float(FLOAT_ONE_BITS)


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


def state_row_ints(state):
    """Host: state rows fp32 [..., STATE_WIDTH] (state_rows, accept_state: every column a non-negative integer) -> the
    int32 values the device gets them as (state_rows_values typecasts them back, exact below 2^24)."""
    ints = state.round()
    assert torch.equal(ints, state), "a non-integer in a state row"
    assert int(ints.min()) >= 0 and int(ints.max()) < 1 << 24, "state values outside 0 .. 2^24"
    return ints.to(torch.int32)


def build_pack(ops, state, layout):
    """state: R state rows [1, 1, R, STATE_WIDTH] fp32 (ops' tensor; R input sets of one chip) -> their pack rows
    [1, 1, R, layout.width] as 32-bit values: build_pack_lean, or build_pack_reference when ops.lean is False."""
    lean = getattr(ops, "lean", True)
    return (build_pack_lean if lean else build_pack_reference)(ops, state, layout)


# fp32 1.0's bit pattern, 0x3F800000 = 127 * 2^23: an integer that fp32 holds exactly (8 significant bits), so a float
# field's 0 / 1 times it is exact and an fp32 -> int32 typecast of it gives the bit pattern of the field's value.
FLOAT_ONE_BITS = 0x3F800000


def build_pack_lean(ops, state, layout):
    """The same pack rows as build_pack_reference (bit for bit) in fewer device ops (TEN-152: 46 instead of 64 for the
    Qwen3.8-Flash-Next pack; every op on a few tiles costs about the same, ~6-7 us, so the count is the cost):
    - a field's last add / subtract of a constant takes a constant row of the field's width instead of a scalar
      (ttnn broadcasts [R, 1] against [1, w]), so it broadcasts the field for free: no multiply by a ones row (2 of
      the 10 scalar fields still need one: rope_pos / qsa.query share it, and qsa.hold);
    - shared intermediates: n * r (store_index, tail), and tail's (j + n r) + 1 = arange(1) + n r compared with p + 1;
    - store_index = n * completes - 1 (a taken input that completes a block has q + 1 = n);
    - one conversion: v * scale (1 on the integer columns, FLOAT_ONE_BITS on the float columns, whose values are 0 / 1,
      0 on the pad columns), an exact int32 typecast and a bitcast (4 ops instead of 9; an fp32 -> int32 typecast is
      exact for every integer below 2^31 that fp32 holds, and -0.0 gives 0: no relu, no OR).
    Every op is exact on fp32 integers below 2^24 (and on FLOAT_ONE_BITS)."""
    r = float(layout.ratio)
    pos = ops.cols(state, POS, POS + 1)
    a = ops.cols(state, TAKES, TAKES + 1)
    p = ops.mul(pos, a)  # 0 where the chip takes no input
    memo = {}

    def once(key, make):
        if key not in memo:
            memo[key] = make()
        return memo[key]

    p1 = lambda: once("p1", lambda: ops.add_s(p, 1.0))  # noqa: E731
    q = lambda: once("q", lambda: ops.floor(ops.mul_s(p, 1.0 / r)))  # noqa: E731  p // r (r a power of two)
    n = lambda: once("n", lambda: ops.floor(ops.mul_s(p1(), 1.0 / r)))  # noqa: E731  complete blocks seen
    nr = lambda: once("nr", lambda: ops.mul_s(n(), r))  # noqa: E731
    sparse = lambda: once("sparse", lambda: ops.mul(a, ops.gt_s(n(), float(layout.block_topk))))  # noqa: E731

    def p_wide(wa):  # p over wa columns (rope_pos and qsa.query: one tensor for both)
        return once(("p", wa), lambda: ops.mul(p, ops.ones(wa)))

    def value(name, wa):
        if name == "rows":  # the KV row: p where the chip takes the input, else SKIP (-1)
            return ops.sub(ops.mul(p1(), a), ops.ones(wa))
        if name in ("rope_pos", "qsa.query"):
            return p_wide(wa)
        if name == "flags":  # the row's users that take the step, fp32 0 / 1
            return ops.cols(state, FLAGS_AT, FLAGS_AT + wa)
        if name == "qsa.keep":  # 0 at a block start of a taken input, else 1
            at_start = ops.eq_s(ops.sub(p, ops.mul_s(q(), r)), 0.0)
            return ops.sub(ops.ones(wa), ops.mul(a, at_start))
        if name == "qsa.hold":
            return ops.mul(a, ops.ones(wa))
        if name == "qsa.store_index":  # the block a taken input completes (q + 1 = n there), else -1
            completes = ops.mul(a, ops.eq_s(ops.sub(p1(), nr()), 0.0))
            return ops.sub(ops.mul(n(), completes), ops.ones(wa))
        if name == "qsa.dense":  # j where j <= own (own = p below dense_rows, else 0), else SENTINEL (-1)
            own = ops.mul(p, ops.lt_s(p, float(layout.dense_rows)))
            return ops.sub_s(ops.mul(ops.arange(wa, 1.0), ops.le(ops.arange(wa), own)), 1.0)
        if name == "qsa.tail":  # the partial block's tokens t = (p + 1) // r * r + j up to p, else SENTINEL
            tok1 = ops.add(ops.arange(wa, 1.0), nr())  # t + 1
            return ops.sub_s(ops.mul(tok1, ops.le(tok1, p1())), 1.0)  # t <= p as t + 1 <= p + 1
        if name == "qsa.mask":  # sparse rows where a taken input sees more than block_topk blocks: -1 = SENTINEL
            return ops.sub(ops.row(0.0, wa), sparse())
        if name == "qsa.inv":
            return ops.sub(sparse(), ops.ones(wa))
        if name == "qsa.q_pos":
            return ops.add(p, ops.row(float(layout.rope_offset), wa))
        if name == "qsa.store_pos":
            return ops.add(ops.relu(ops.add_s(p, 1.0 - r)), ops.row(float(layout.rope_offset), wa))
        raise KeyError(f"no device formula for pack field {name}")

    parts = []
    for name, _, width in layout.fields:
        wa = layout.aligned(width)
        v = value(name, wa)
        assert ops.width(v) == wa, f"pack field {name}: {ops.width(v)} columns, {wa} expected"
        parts.append(v)
    return ops.scaled_bits(ops.concat(parts), ops.const(layout.bits_scale()))


def build_pack_reference(ops, state, layout):
    """build_pack before TEN-152 (QWEN38_PACK_BUILD_LEAN=0), kept as the reference the lean build is tested against:
    each field's formula on its own scalars, broadcast over the field's columns by a multiply with a ones row, and the
    float columns bitcast and OR-ed with the integer columns' int32 typecast (9 ops). 64 device ops for the
    Qwen3.8-Flash-Next pack (tests/test_decode_pack_device.py counts them)."""
    r = float(layout.ratio)
    pos = ops.cols(state, POS, POS + 1)
    a = ops.cols(state, TAKES, TAKES + 1)
    p = ops.mul(pos, a)  # 0 where the chip takes no input
    memo = {}

    def once(key, make):
        if key not in memo:
            memo[key] = make()
        return memo[key]

    p1 = lambda: once("p1", lambda: ops.add_s(p, 1.0))  # noqa: E731
    q = lambda: once("q", lambda: ops.floor(ops.mul_s(p, 1.0 / r)))  # noqa: E731  p // r (r a power of two)
    n = lambda: once("n", lambda: ops.floor(ops.mul_s(p1(), 1.0 / r)))  # noqa: E731  complete blocks seen
    sparse = lambda: once("sparse", lambda: ops.mul(a, ops.gt_s(n(), float(layout.block_topk))))  # noqa: E731

    def value(name, wa):
        if name == "rows":  # the KV row: p where the chip takes the input, else SKIP (-1)
            return ops.sub_s(ops.mul(p1(), a), 1.0)
        if name in ("rope_pos", "qsa.query"):
            return p
        if name == "flags":  # the row's users that take the step, fp32 0 / 1
            return ops.cols(state, FLAGS_AT, FLAGS_AT + wa)
        if name == "qsa.keep":  # 0 at a block start of a taken input, else 1
            at_start = ops.eq_s(ops.sub(p, ops.mul_s(q(), r)), 0.0)
            return ops.rsub_s(ops.mul(a, at_start), 1.0)
        if name == "qsa.hold":
            return a
        if name == "qsa.store_index":  # the block a taken input completes, else -1
            completes = ops.mul(a, ops.eq_s(ops.sub(p1(), ops.mul_s(n(), r)), 0.0))
            return ops.sub_s(ops.mul(ops.add_s(q(), 1.0), completes), 1.0)
        if name == "qsa.dense":  # j where j <= own (own = p below dense_rows, else 0), else SENTINEL (-1)
            own = ops.mul(p, ops.lt_s(p, float(layout.dense_rows)))
            j = ops.arange(wa)
            return ops.sub_s(ops.mul(ops.arange(wa, 1.0), ops.le(j, own)), 1.0)
        if name == "qsa.tail":  # the partial block's tokens (p + 1) // r * r + j up to p, else SENTINEL
            tok = ops.add(ops.arange(wa), ops.mul_s(n(), r))
            return ops.sub_s(ops.mul(ops.add_s(tok, 1.0), ops.le(tok, p)), 1.0)
        if name == "qsa.mask":  # sparse rows where a taken input sees more than block_topk blocks: -1 = SENTINEL
            return ops.rsub_s(sparse(), 0.0)  # 0 - sparse: +0, not neg's -0.0 (its sign bit would reach the OR)
        if name == "qsa.inv":
            return ops.sub_s(sparse(), 1.0)
        if name == "qsa.q_pos":
            return ops.add_s(p, float(layout.rope_offset))
        if name == "qsa.store_pos":
            return ops.add_s(ops.relu(ops.add_s(p, 1.0 - r)), float(layout.rope_offset))
        raise KeyError(f"no device formula for pack field {name}")

    parts = []
    for name, _, width in layout.fields:
        wa = layout.aligned(width)
        v = value(name, wa)
        parts.append(v if ops.width(v) == wa else ops.mul(v, ops.ones(wa)))  # a scalar over its columns
    int_cols, float_cols = layout.column_masks()
    return ops.bits(ops.concat(parts), ops.const(int_cols), ops.const(float_cols))


class TorchOps:
    """build_pack's ops on torch fp32 [1, 1, R, w] tensors (the host emulation: the device's results, op for op).
    lean: build_pack runs build_pack_lean (else build_pack_reference)."""

    lean = True

    @staticmethod
    def cols(t, a, b):
        return t[..., a:b].clone()

    @staticmethod
    def arange(w, start=0.0):
        return (torch.arange(w, dtype=torch.float32) + start)[None, None, None]

    @staticmethod
    def ones(w):
        return torch.ones(1, 1, 1, w)

    @staticmethod
    def row(value, w):
        return torch.full((1, 1, 1, w), float(value))

    @staticmethod
    def const(t):
        return t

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
    def concat(parts):
        return torch.cat(parts, dim=-1)

    @staticmethod
    def bits(v, int_cols, float_cols):
        """The integer columns' int32 values OR the float columns' bit patterns. The float fields are >= 0, so relu
        first: a masked -1 would be -0.0, whose sign bit would land in the integer columns."""
        i = v * int_cols
        assert torch.equal(i, i.round()), "a non-integer in an integer field"
        f = torch.relu(v) * float_cols + 0.0  # + 0.0: -0.0 -> +0.0 (IEEE), no sign bit on the other columns
        return i.to(torch.int64).to(torch.int32) | f.contiguous().view(torch.int32)

    @staticmethod
    def scaled_bits(v, scale):
        """build_pack_lean's conversion: v * scale (layout.bits_scale), then the int32 typecast (exact: integers below
        2^31 that fp32 holds; -0.0 -> 0). The float columns must hold 0 / 1 only."""
        floats = scale == float(FLOAT_ONE_BITS)
        assert bool(((v == 0) | (v == 1))[floats.expand_as(v)].all()), "a float pack field outside 0 / 1"
        i = v * scale
        assert torch.equal(i, i.round()), "a non-integer in an integer field"
        return i.to(torch.int64).to(torch.int32)


def emulate(state, layout):
    """Host: state fp32 [rows, cols, STATE_WIDTH] -> int32 [rows, cols, 1, layout.width], the rows the device builds
    (compare with DecodePack.host(decode_fields(...))). Each mesh row's chips as R rows of one call."""
    rows, cols = state.shape[:2]
    out = build_pack(TorchOps, state.reshape(1, 1, rows * cols, STATE_WIDTH), layout)
    return out.reshape(rows, cols, 1, layout.width)


class TtnnOps:
    """build_pack's ops on device (fp32 TILE [1, 1, R, w] per chip; the result uint32 ROW_MAJOR). Every tensor made
    goes into owned (free_owned after the result is copied out); the constants (column indices, ones, column masks)
    are made once by prepare and kept. Device ops only after prepare: a trace captures build_pack."""

    def __init__(self, mesh, lean=True):
        import ttnn

        self.ttnn, self.mesh = ttnn, mesh
        self.lean = lean  # build_pack_lean (QWEN38_PACK_BUILD_LEAN), else build_pack_reference
        self.owned = []
        self._consts = {}

    def _own(self, t):
        self.owned.append(t)
        return t

    def free_owned(self):
        for t in self.owned:
            self.ttnn.deallocate(t)
        self.owned = []

    def free(self):
        self.free_owned()
        for t in self._consts.values():
            self.ttnn.deallocate(t)
        self._consts = {}

    def prepare(self, layout):
        """Every constant build_pack uses, before any capture (it then makes none)."""
        for name, _, width in layout.fields:
            wa = layout.aligned(width)
            self.ones(wa)
            if name in ("qsa.dense", "qsa.tail"):
                self.arange(wa)
                self.arange(wa, 1.0)
            if name == "qsa.mask":
                self.row(0.0, wa)
            if name in ("qsa.q_pos", "qsa.store_pos"):
                self.row(float(layout.rope_offset), wa)
        for mask in layout.column_masks():
            self.const(mask)
        self.const(layout.bits_scale())

    def _put(self, key, host):
        ttnn = self.ttnn
        if key not in self._consts:
            self._consts[key] = ttnn.from_torch(
                host,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return self._consts[key]

    def arange(self, w, start=0.0):
        return self._put(("arange", w, start), TorchOps.arange(w, start))

    def ones(self, w):
        return self._put(("ones", w), TorchOps.ones(w))

    def row(self, value, w):
        return self._put(("row", w, float(value)), TorchOps.row(value, w))

    def const(self, host):
        return self._put(("const", tuple(host.shape), hash(host.numpy().tobytes())), host)

    def cols(self, t, a, b):
        shape = tuple(t.shape)
        return self._own(self.ttnn.slice(t, (0, 0, 0, a), (shape[0], shape[1], shape[2], b)))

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
        return self.add_s(self._own(self.ttnn.neg(a)), s)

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

    def concat(self, parts):
        return self._own(self.ttnn.concat(parts, dim=-1))

    def bits(self, v, int_cols, float_cols):
        """As TorchOps.bits, on device: int32 typecast (exact) / fp32 bit patterns, bitwise OR, ROW_MAJOR."""
        ttnn = self.ttnn
        i = self._own(ttnn.typecast(self.mul(v, int_cols), ttnn.int32))
        f = self.add_s(self.mul(self.relu(v), float_cols), 0.0)
        joined = self._own(
            ttnn.bitwise_or(self._own(ttnn.bitcast(i, ttnn.uint32)), self._own(ttnn.bitcast(f, ttnn.uint32)))
        )
        return self._own(ttnn.to_layout(joined, ttnn.ROW_MAJOR_LAYOUT))

    def scaled_bits(self, v, scale):
        """As TorchOps.scaled_bits, on device: multiply, int32 typecast (exact), uint32 bitcast, ROW_MAJOR."""
        ttnn = self.ttnn
        i = self._own(ttnn.typecast(self.mul(v, scale), ttnn.int32))
        return self._own(ttnn.to_layout(self._own(ttnn.bitcast(i, ttnn.uint32)), ttnn.ROW_MAJOR_LAYOUT))


def build_pack_device(ops, state_rm, layout, packed):
    """Device: state rows (integers, state_row_ints: uint32 ROW_MAJOR [1, 1, R, STATE_WIDTH] per chip, the MTP chain
    state) -> their packs, copied into packed (the step's persistent uint32 ROW_MAJOR [1, 1, R, layout.width] tensor
    its unpack reads). Intermediates freed. A trace captures it."""
    ttnn = ops.ttnn
    try:
        state = state_rows_values(ops, state_rm)
        ttnn.copy(build_pack(ops, state, layout), packed)
    finally:
        ops.free_owned()


def state_rows_values(ops, state_ints):
    """State rows as integers (state_row_ints; uint32 ROW_MAJOR [1, 1, R, STATE_WIDTH] per chip) -> their fp32 values,
    TILE: tilize (exact for every 32-bit pattern) and typecast (exact below 2^24). Not their fp32 bit patterns
    bitcast: a uint32 -> float32 bitcast on the device keeps only the top 19 bits of each pattern, so a position past
    2^11 lost its low bits (538235 -> 538112, the device accept's chain state on the Galaxy, 2026-11-27,
    test_galaxy_tilize_bits). Both tensors go into ops.owned."""
    ttnn = ops.ttnn
    tiled = ops._own(ttnn.to_layout(state_ints, ttnn.TILE_LAYOUT))
    return ops._own(ttnn.typecast(tiled, ttnn.float32))


def build_pack_from_bits(ops, state_ints, layout):
    """Device: state rows as integers in a uint32 ROW_MAJOR tensor ([1, 1, R, STATE_WIDTH] per chip: a verify step's
    input sets' states, state_row_ints) -> a new tensor of their pack rows (uint32 ROW_MAJOR [1, 1, R, layout.width];
    the caller owns it). Intermediates freed. A trace captures it."""
    ttnn = ops.ttnn
    try:
        state = state_rows_values(ops, state_ints)
        out = build_pack(ops, state, layout)
        ops.owned = [t for t in ops.owned if t is not out]  # by identity (== is an on-device eq)
        return out
    finally:
        ops.free_owned()
