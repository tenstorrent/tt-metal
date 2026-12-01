# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN body of a speculative verify pass as ONE program: from the fused [qkv | z | a | b] projection rows to the
gated rows the out projection takes (QWEN38_VERIFY_GDN_ROWS_SCAN, tt/run_config.py). Host checks in
tests/test_gdn_rows_scan.py; Galaxy checks in tests/test_galaxy_gdn_rows_scan.py (one layer against the chain at
k = 0..3: PCC >= 0.99995, held users bit for bit, 2026-12-01).

A port of upstream Flash-Next's gdn_rows_scan (models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_rows_scan/,
Apache-2.0; its lanes form: one (value head, lane) item per core, the whole head per core) to this model's verify pass.
Per item (user b, value head j), on one core:

  conv     the causal conv of the user's n = k + 1 inputs over its start window (the window at its slot sel[b]:
           conv_start_window, outside the program), the 4 tap products summed in fp32, bf16 once, SiLU, bf16;
  gates    beta = bf16(sigmoid(b)), g = bf16(neg_exp_A * softplus(a + dt_bias)) (the chain's roundings: sigmoid's and
           the g multiply's bf16 outputs) over the whole packed a / b tile in one SFPU pass;
  scan     tt/fused/gdn_verify.py's grouped recurrence (gdn_decode's T=1 step: raw q / k, the l2 norms on scalars, fp32
           state), input after input, from the state at slot sel[b]; the state after input t goes to prefix slot t
           (slot 0: the live state; slots 1..k: the ahead blocks), as gdn_verify writes them;
  gated    the gated RMSNorm of the head's o rows (fp32, the weight without + 1) times sigmoid(z) (silu(z) with
           gate="silu"), bf16 rows written straight into the out projection's activation.

Held users (keep.gate = 0, slots.DecodeKeep) get beta = g = 0 on every input, as verify_rows_inputs gives them: the
identity step, so every slot they write holds their start state bit for bit (gdn_verify's held-user property).

What is NOT in the program (tt/gdn.py conv_window_commit, ttnn ops, bitwise data moves): the start window (one one-hot
select matmul), the conv window after input 0 into the live taps (held users keep theirs) and inputs 1..k into the
ahead conv slots. The conv state is DRAM: rows of it written from many cores would be 32-byte DRAM writes.

Divergences from upstream (phase notes in the module's design note, summarised):
- the scan body is ours (gdn_verify grouped: Galaxy-bitwise gdn_decode), not upstream's one-hot row form with bf16 l2
  norms: the same q / k / v / beta / g give the same o and states as the chain's gdn_verify;
- a and b share one tile of the projection (ours: [qkv | z | a b pad], upstream gives each its own tile);
- prefix slots are ours: the start slot per user (sel) and the state after input t in slot t (upstream: a separate
  prefix tensor and a pick program at commit);
- the conv history is the start window of each user's slot (upstream: a ring of history rows);
- token-major rows (row t * users + b; upstream's lanes are lane-major);
- held users (upstream steps every lane);
- the g gate rounds to bf16 as the chain's multiply does (upstream keeps it fp32).

Rounding class: COMPONENT against the chain (conv sum: one bf16 rounding instead of one per tap; the gated norm's
summation order and its bf16 output against rms_norm's fp32), so the switch is off until the Galaxy accuracy and
acceptance checks pass.
"""

import struct
from dataclasses import dataclass

import ttnn
from models.demos.qwen38_flash_next.tt.fused import gdn_verify as gv
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "gdn_rows_scan"
KERNELS = {k: fp.kernel_source(NAME, f"{k}.cpp") for k in ("reader", "compute", "writer")}

TILE = fp.TILE
CONV_TAPS = 4  # the kernels' conv: three history slots and the current input (checkpoint de4b8e4: 4)
HISTORY = CONV_TAPS - 1
DOUBLE = gv.DOUBLE
# Output gates (Qwen38GatedDeltaNet.out_gate, qwen36 _gate_mul): the kernel's gate_silu named arg.
GATES = ("sigmoid", "silu")
# softplus(x) = log(1 + exp(beta * x)) / beta, linear above threshold: the chain's SOFTPLUS activation (qwen36
# _softplus_add / gdn.softplus_add_fp32: UnaryWithParam(SOFTPLUS, 1.0, 20.0)).
SOFTPLUS_BETA, SOFTPLUS_THRESHOLD = 1.0, 20.0


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


@dataclass(frozen=True)
class Geometry:
    """One chip's GDN verify pass: users of the mesh row, value / key heads, head dims, inputs per user, prefix slots.
    The column tiles of the fused projection [q | k | v | z | a b] follow qwen36's fold (load_gdn_weights_tp:
    prepare_gdn_qkv per chip, then z, a, b; a and b in one tile)."""

    users: int
    heads: int  # value heads per chip (Nv)
    key_heads: int  # key heads per chip (Nk)
    dk: int
    dv: int
    tokens: int  # k + 1 inputs per user
    slots: int  # 1 (live) + ahead blocks

    @property
    def rows(self):
        return self.tokens * self.users

    @property
    def kt(self):
        return self.dk // TILE

    @property
    def vt(self):
        return self.dv // TILE

    @property
    def repeat(self):
        """Value heads per key head (GQA: value head j reads key head j // repeat, as repeat_interleave)."""
        return self.heads // self.key_heads

    @property
    def qkv_dim(self):
        return 2 * self.key_heads * self.dk + self.heads * self.dv

    @property
    def conv_tiles(self):
        """Column tiles of the conv per item: the key head's q and k tiles, the value head's v tiles."""
        return 2 * self.kt + self.vt

    @property
    def q_tile0(self):
        return 0

    @property
    def k_tile0(self):
        return self.key_heads * self.kt

    @property
    def v_tile0(self):
        return 2 * self.key_heads * self.kt

    @property
    def z_tile0(self):
        return self.qkv_dim // TILE

    @property
    def ab_tile(self):
        """The packed a / b tile: a of head j in column j, b in column heads + j."""
        return (self.qkv_dim + self.heads * self.dv) // TILE

    def a_col(self, head):
        return head

    def b_col(self, head):
        return self.heads + head

    @property
    def width(self):
        """The fused projection's logical width (the DRAM-sharded weight pads more columns after b)."""
        return self.qkv_dim + self.heads * self.dv + 2 * self.heads

    def item_conv_columns(self, head):
        """The projection (= conv state) column tiles of item (b, head)'s conv, in the program's order: q, k of key head
        head // repeat, then v of head."""
        kh = head // self.repeat
        return (
            [self.q_tile0 + kh * self.kt + c for c in range(self.kt)]
            + [self.k_tile0 + kh * self.kt + c for c in range(self.kt)]
            + [self.v_tile0 + head * self.vt + c for c in range(self.vt)]
        )

    def items(self):
        """Work items (user b, value head j), user-major: item u = b * heads + j."""
        return [(b, j) for b in range(self.users) for j in range(self.heads)]

    def check(self):
        if not 1 <= self.users <= gv.SEL_WIDTH:
            raise ValueError(f"{self.users} users per chip (1 .. {gv.SEL_WIDTH}: the sel page)")
        if not 1 <= self.tokens <= self.slots:
            raise ValueError(f"{self.tokens} inputs need {self.tokens} prefix slots, the state has {self.slots}")
        if self.rows > TILE:
            raise ValueError(f"{self.rows} verify rows: the program takes one tile row (<= {TILE})")
        if self.dk % TILE or self.dv % TILE or self.heads % self.key_heads:
            raise ValueError(f"heads {self.heads} / {self.key_heads}, dk {self.dk}, dv {self.dv}: whole tiles, GQA")
        if (self.qkv_dim + self.heads * self.dv) % TILE or 2 * self.heads > TILE:
            raise ValueError("a and b must share one tile right after z (the fused projection's fold)")
        return self


# ------------------------------------------------------------------------------------------------ the CB plan
# name -> (CB index, dtype, pages as a function of the geometry). gdn_verify's plan for the scan (its indices, the
# grouped depths with the whole head as one group: G = vt units), and the conv / gates / gated norm CBs at the free
# indices 12-15, 18-20 and 32+ (Blackhole has 64 CBs; the model is Blackhole-only).
F32, BF16 = ttnn.float32, ttnn.bfloat16


def _scan_pages(g):
    pages = gv.cb_pages(g.kt, group=g.vt)
    pages["h"] = g.vt * g.kt  # the state is read once per item (gdn_verify double-buffers it across groups)
    return pages


def cb_plan(g):
    """{name: (indices, dtype, pages)}: one L1 buffer each (two indices: a matmul view and an fp32 unpack-to-dest
    view of the same tiles, as gdn_verify's state CBs)."""
    scan_pages = _scan_pages(g)
    plan = {name: (indices, F32, scan_pages[name]) for name, (indices, _) in gv.CB_PLAN.items()}
    nt, vt = g.conv_tiles, g.vt
    plan.update(
        {
            # conv (reader -> compute, one column tile at a time, double-buffered)
            "p": ((12,), BF16, DOUBLE),  # the current inputs (tap 3's operand), the user's rows compacted to 0..n-1
            "s": ((13,), BF16, HISTORY * DOUBLE),  # taps 0..2's operands: the window shifted by 3, 2, 1 inputs
            "t": ((14,), BF16, CONV_TAPS * DOUBLE),  # the four taps' tiles of the column (row 0 broadcast)
            "raw": ((15,), BF16, (1 + HISTORY) * DOUBLE),  # reader scratch: the projection tile, start taps 1..3
            "convsum": ((18,), BF16, 2),  # the conv sum in bf16, before SiLU
            "conv": ((19,), BF16, nt),  # silu(conv) of the item's tiles (compute -> reader: q / k / v rows)
            "ab": ((20,), BF16, 1),  # the packed a / b projection tile
            # gates
            "dtna": ((32,), F32, 2),  # dt_bias, neg_exp_A: full fp32 tiles (gate_constants)
            "round": ((33,), BF16, 2),  # compute's bf16 rounding of a tile (pack bf16, unpack again)
            "gall": ((34,), F32, 2),  # g, beta of every (row, head) (compute -> reader)
            "keep": ((35,), F32, 1),  # reader scratch: the user's keep.gate tile
            # gated norm
            "z": ((36,), BF16, vt),
            "w": ((37,), BF16, vt),  # the norm weight (row 0)
            "scaler": ((38,), BF16, 1),  # the reduce scaler (1.0)
            "orows": ((39,), F32, vt),  # the head's o rows at their token-major rows (writer -> compute)
            "sq": ((40,), F32, vt),
            "r": ((42,), F32, 1),  # 1 / rms per row
            "nrm": ((43,), F32, vt),
            "sig": ((44,), BF16, vt),  # bf16(gate(z))
            "outg": ((45,), BF16, vt),  # the gated rows (compute -> writer)
            "zero": ((46,), BF16, 1),  # writer scratch: zeros for the pad rows
        }
    )
    return plan


# CBs compute copies or broadcasts into DST as exact fp32 (gdn_verify's list, the gate constants, the gall rounding
# is bf16): never the matmul / FPU operands.
UNPACK_TO_DEST_FP32 = gv.UNPACK_TO_DEST_FP32 + ("dtna",)


def cb_indices(plan):
    """{kernel CB name: index}: every index of the plan, a second view under gdn_verify's second name."""
    out = {}
    for name, (indices, _, _) in plan.items():
        out[name] = indices[0]
        if len(indices) > 1:
            out[gv.SECOND_VIEW[name]] = indices[1]
    return out


def cb_bytes(plan):
    return sum(pages * fp.TILE_BYTES[dtype] for _, dtype, pages in plan.values())


# L1 the CBs may take per core: the activations of a verify pass sit in L1 too (interleaved over every core).
CB_L1_BUDGET = 768 * 1024


def named_args(g, plan, scale, eps, rms_eps, gate, has_keep):
    """The named compile-time args every kernel gets: the geometry, the projection's column tiles, the CB indices,
    scale / eps / rms_eps / softplus params (fp32 bits), the output gate and whether keep is given."""
    if gate not in GATES:
        raise ValueError(f"output gate {gate!r}: one of {GATES}")
    return {
        **{f"cb_{name}": index for name, index in cb_indices(plan).items()},
        "users": g.users,
        "tokens": g.tokens,
        "slots": g.slots,
        "H": g.heads,
        "Ht": -(-g.heads // TILE),
        "Kt": g.kt,
        "Vt": g.vt,
        "group": g.vt,  # gdn_verify's grouped compute: the whole head is one group
        "repeat": g.repeat,
        "conv_tiles": g.conv_tiles,
        "Ct": g.qkv_dim // TILE,
        "q_tile0": g.q_tile0,
        "k_tile0": g.k_tile0,
        "v_tile0": g.v_tile0,
        "z_tile0": g.z_tile0,
        "ab_tile": g.ab_tile,
        "buffers": DOUBLE,
        "scale": f32_bits(scale),
        "eps": f32_bits(eps),
        "rms_eps": f32_bits(rms_eps),
        "inv_dv": f32_bits(1.0 / g.dv),
        "softplus_beta": f32_bits(SOFTPLUS_BETA),
        "softplus_beta_recip": f32_bits(1.0 / SOFTPLUS_BETA),
        "softplus_threshold": f32_bits(SOFTPLUS_THRESHOLD),
        "gate_silu": int(gate == "silu"),
        "has_keep": int(bool(has_keep)),
    }


def runtime_args(work, addresses, g):
    """Per core (reader, writer, compute) runtime args: the addresses, then the core's first item and count."""
    a = addresses
    reader = [a[n] for n in ("projected", "start", "tap0", "tap1", "tap2", "tap3", "constants", "norm", "keep")]
    reader += [a[n] for n in ("sel", "live", "ahead")]
    writer = [a[n] for n in ("out", "live", "ahead")]
    return (
        [(w.core, reader + [w.start, w.count]) for w in work],
        [(w.core, writer + [w.start, w.count]) for w in work],
        [(w.core, [w.start, w.count]) for w in work],
    )


# ------------------------------------------------------------------------------------------------ operands
def gate_constants(ops, dt_bias, neg_exp_A):
    """The gates' constant tiles [2, 32, Nv] fp32 (page 0: dt_bias, page 1: neg_exp_A, each value of head j in column
    j of every row): full fp32 tiles the compute adds / multiplies element by element with the packed a / b tile (a
    broadcast through the source registers would truncate them to 19 bits). dt_bias fp32 [1, 1, Nv] (the layer keeps
    it fp32), neg_exp_A bf16 [1, 1, Nv] (cast exactly). Built once per layer (enable_prefix_slots), outside any trace.
    """
    nv = dt_bias.shape[-1]
    parts = []
    for x in (dt_bias, neg_exp_A):
        x32 = x if x.dtype == ttnn.float32 else ops.typecast(x, ttnn.float32)
        row = ops.reshape(x32, (1, 1, nv))
        parts.append(ops.repeat(row, (1, TILE, 1)))
        if x32 is not x:
            ops.deallocate(x32)
    out = ops.concat(parts, dim=0)
    for p in parts:
        ops.deallocate(p)
    return out


def _tile_interleaved(name, t, dtype):
    if t.dtype != dtype or t.layout != ttnn.TILE_LAYOUT or t.is_sharded():
        raise ValueError(f"{NAME}: {name} must be {dtype} TILE interleaved")


def check_operands(g, projected, start, taps, constants, norm, keep_gate, sel, live, ahead):
    """Shapes (tuples) and formats of the operands -> ValueError otherwise."""
    g.check()
    shape = lambda t: tuple(t.shape)  # ttnn.Shape takes no slice
    if shape(projected)[:-1] != (1, g.rows) or shape(projected)[-1] < g.width:
        raise ValueError(f"projection {shape(projected)}: expected [1, {g.rows}, >= {g.width}]")
    if shape(start) != (CONV_TAPS, g.users, g.qkv_dim):
        raise ValueError(f"start window {shape(start)}: expected [{CONV_TAPS}, {g.users}, {g.qkv_dim}]")
    if len(taps) != CONV_TAPS or any(shape(t) != (1, 1, g.qkv_dim) for t in taps):
        raise ValueError(f"conv taps {[shape(t) for t in taps]}: expected {CONV_TAPS} x [1, 1, {g.qkv_dim}]")
    if shape(constants) != (2, TILE, g.heads):
        raise ValueError(f"gate constants {shape(constants)}: expected [2, {TILE}, {g.heads}] (gate_constants)")
    if shape(norm)[-1] != g.dv or any(d != 1 for d in shape(norm)[:-1]):
        raise ValueError(f"norm weight {shape(norm)}: expected [1, 1, {g.dv}]")
    if keep_gate is not None and shape(keep_gate) != (g.users, 1, 1):
        raise ValueError(f"keep gate {shape(keep_gate)}: expected [{g.users}, 1, 1] (DecodeKeep.gate)")
    if shape(sel) != (1, 1, 1, gv.SEL_WIDTH):
        raise ValueError(f"sel {shape(sel)}: expected [1, 1, 1, {gv.SEL_WIDTH}]")
    live_shape = (g.users, g.heads, g.dk, g.dv)
    if shape(live) != live_shape:
        raise ValueError(f"live state {shape(live)}: expected {live_shape}")
    if gv.slot_count(live_shape, None if ahead is None else shape(ahead)) != g.slots:
        raise ValueError(f"{g.slots} slots, the state has {gv.slot_count(live_shape, shape(ahead))}")
    for name, t in dict(projected=projected, start=start, norm=norm).items():
        _tile_interleaved(name, t, ttnn.bfloat16)
    for j, t in enumerate(taps):
        _tile_interleaved(f"tap {j}", t, ttnn.bfloat16)
    for name, t in dict(constants=constants, live=live).items():
        _tile_interleaved(name, t, ttnn.float32)
    if ahead is not None:
        _tile_interleaved("ahead", ahead, ttnn.float32)
    if keep_gate is not None:
        _tile_interleaved("keep gate", keep_gate, ttnn.float32)
    if sel.dtype != ttnn.uint32 or sel.layout != ttnn.ROW_MAJOR_LAYOUT or sel.is_sharded():
        raise ValueError(f"{NAME}: sel must be uint32 ROW_MAJOR interleaved")


def gdn_rows_scan(
    projected,
    start,
    taps,
    constants,
    norm,
    keep_gate,
    sel,
    live,
    ahead,
    geometry,
    scale,
    eps,
    rms_eps=1e-6,
    gate="sigmoid",
    memory_config=None,
):
    """One GDN verify pass (module docstring): projected [1, rows, W] bf16 (qkvzab, token-major rows t * users + b),
    start [4, users, C] bf16 (conv_start_window), taps 4 x [1, 1, C] bf16, constants [2, 32, Nv] fp32 (gate_constants),
    norm [1, 1, Dv] bf16, keep_gate fp32 [users, 1, 1] or None (every user takes the pass), sel uint32 ROW_MAJOR
    [1, 1, 1, 32], live [users, Nv, Dk, Dv] fp32 and ahead [(slots - 1) * users, Nv, Dk, Dv] fp32 (None: one slot),
    both written in place -> gated [1, rows, Nv * Dv] bf16 in memory_config (L1 interleaved: the writer writes rows of
    tiles from many cores, 32-byte pieces, which L1 takes and DRAM does not guarantee)."""
    g = geometry
    check_operands(g, projected, start, taps, constants, norm, keep_gate, sel, live, ahead)
    memory_config = memory_config or ttnn.L1_MEMORY_CONFIG
    if memory_config.buffer_type != ttnn.BufferType.L1 or memory_config.is_sharded():
        raise ValueError(f"{NAME}: the gated rows go to L1 interleaved (row pieces from many cores)")
    plan = cb_plan(g)
    mesh = projected.device()
    grid = mesh.compute_with_storage_grid_size()
    work = fp.split_work(g.users * g.heads, grid)
    cores = fp.core_ranges(work, grid)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, g.rows, g.heads * g.dv]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config
    )
    # Stand-ins for absent operands: the kernels never address them (has_keep = 0; one slot: t < 1, sel < 1).
    ahead_or_live = live if ahead is None else ahead
    keep_or_constants = constants if keep_gate is None else keep_gate
    tensors = dict(
        projected=projected,
        start=start,
        tap0=taps[0],
        tap1=taps[1],
        tap2=taps[2],
        tap3=taps[3],
        constants=constants,
        norm=norm,
        keep=keep_or_constants,
        sel=sel,
        live=live,
        ahead=ahead_or_live,
        out=out,
    )
    addresses = {name: t.buffer_address() for name, t in tensors.items()}
    reader_args, writer_args, compute_args = runtime_args(work, addresses, g)
    named = named_args(g, plan, scale, eps, rms_eps, gate, keep_gate is not None)
    reader_tensors = [tensors[n] for n in ("projected", "start", "tap0", "tap1", "tap2", "tap3")]
    reader_tensors += [tensors[n] for n in ("constants", "norm", "keep", "sel", "live", "ahead")]
    indices = cb_indices(plan)
    kernels = [
        fp.reader_kernel(
            KERNELS["reader"], cores, sum((fp.accessor_args(t) for t in reader_tensors), []), reader_args, named=named
        ),
        fp.writer_kernel(
            KERNELS["writer"],
            cores,
            sum((fp.accessor_args(tensors[n]) for n in ("out", "live", "ahead")), []),
            writer_args,
            named=named,
        ),
        fp.compute_kernel(
            KERNELS["compute"],
            cores,
            compute_args,
            named=named,
            fp32_dest=True,
            unpack_to_dest_fp32=[indices[name] for name in UNPACK_TO_DEST_FP32],
        ),
    ]
    cbs = [fp.shared_cb_descriptor(idx, dtype, pages, cores) for idx, dtype, pages in plan.values()]
    io = [projected, start, *taps, constants, norm]
    io += ([] if keep_gate is None else [keep_gate]) + [sel, live] + ([] if ahead is None else [ahead]) + [out]
    fp.run(io, kernels, cbs)
    out.update_tensor_topology(projected.tensor_topology())  # generic_op leaves the allocation's default placement
    return out
