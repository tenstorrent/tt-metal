# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A (D-722): the host plan of the CHUNKED GDN round inside the wide model (``mtp_wide.WideMixers.gdn``), behind ``QWEN4_WIDE_GDN=chunk``, default OFF (``serial`` = today's W serial ``gdn_step`` calls).  Pure python +
numpy, NO ttnn import: the flag and its refusals, the kernel's environment contract, the buffer shapes of one GDN layer, the row maps between the trunk's carrier rows and the kernel's tile rows, and the static L1 check
are shared by the device classes (``layer.GdnShard.enable_chunk`` / ``mixer_chunk``, ``mtp_wide``) and the host tests.

What ``chunk`` is today: the G-A0c census stub (``QWEN4_GDN_ROWS_CHUNKED_STUB``, ``QWEN4_GDN_CHUNK_OPT`` = 127, Neumann solve) driven through ``gdn_step.chunk_round(W)`` on the layer's projection, with K-B1's ``GdnCommitWide`` in
PENDING mode (V2: the commit moves no state, only the conv ring roles) launched once per round after the last layer from the host's accepted counts.  The stub is a REAL chunk on real data for ONE replayed record and the
old per-row conv histories (ttsim PASS against the serial chain), but it is not the final round: ``gdn_step.KERNEL_REAL`` is False and ``chunk`` then needs ``QWEN4_WIDE_TIMING_ONLY=1`` (the tokens are not the serial
path's).  KA_DESIGN.md section 13 lists exactly what is missing (the G-A1 list).

Shapes per GDN layer and chip (B users, W rows per user, 8 value heads per chip):

* ``ring_stack``  bf16 TILE ``[1, 1, 32 (W + 3), 2048]``: page r = the conv input rows of role r (A, B, C = history t-3 .. t-1, W1 .. W_W = the conv row of round row j - 1), lane = tile row (K-B1's table: role stride 64 pages).
* ``rec``         fp32 ROW_MAJOR ``[B 8 MAX_W, 1, 1, 272]``: the pending records (k fp32[128] | u fp32[128] | g segment 64 B = 1,088 B) of item (lane, head) at pages ``(lane 8 + head) MAX_W + j``; the stride is MAX_W
                  whatever the round's width (``QWEN4_GDN_REC_STRIDE``) so a round of another width replays its predecessor.
* ``state``       the layer's head-major sharded fp32 state ``[8, B, 128, 128]`` (``gdn_p3``), in place; holds S_0 of the NEXT round after each round (V2).
* no snapshot slab: PENDING mode has none (the V1 slab ``snaps`` is the serial path's, W - 1 state-sized tensors per layer).
"""

from __future__ import annotations

import os

import numpy as np

from . import iface as I

ENV_GDN = "QWEN4_WIDE_GDN"
ENV_COMMIT_WIDE = "QWEN4_GDN_COMMIT_WIDE"  # K-B1 (gdn_commit/wide.py ENV)
ENV_TIMING_ONLY = "QWEN4_WIDE_TIMING_ONLY"  # mtp_wide.ENV_TIMING_ONLY
ENV_ABLATE = "QWEN4_WIDE_ABLATE"  # mtp_wide.ENV_ABLATE
MODES = ("serial", "chunk")

TILE_ROWS = I.TILE_ROWS
HEADS = I.GDN_HEADS_PER_CHIP
REC_STRIDE = I.MAX_W  # page stride of one item's pending records (gdn_step.MAX_W)
REC_PAGE_BYTES = 1088  # k 512 | u 512 | g 64 (gdn_step.REC_PAGE_BYTES)
REC_PAGE_ELEMS = REC_PAGE_BYTES // 4
QKV_WIDTH = 2048
BF16_TILE = 2048
L1_BUDGET = (
    882688 - 112576
)  # gdn_step2.MODEL_L1_BUDGET: the L1 the 40-layer model leaves the static CBs of a GDN program (a test pins the equality; gdn_step2 imports ttnn)
L1_BUDGET_MEASURED = (
    872192 - 112576
)  # D-795 (boot14, B = 16 items 2, l1_small 6144): the lowest persistent L1 buffer sat at 872,192 B, the static CBs started at 112,576: 759,616 B, 10,496 B under L1_BUDGET.  The half-tile (K7) build is checked against THIS

# The kernel's environment contract.  REQUIRED: the value the chunked stub needs (gdn_step.check_rows_stub: one item per core, one-deep state CBs; the 786 KB of the plain taps do not fit the model's L1, the packed taps do);
# an explicit other value is refused, an unset one is set by ``apply_env``.  DEFAULTS: setdefault only (a measured configuration, G-A0c: OPT 127 = the cut of the fixed chunk overhead, F1 = the reader fill unroll, OUTLINE >= 1
# because the TRISC text of the chunked build does not fit the kernel config buffer otherwise).
REQUIRED = {"QWEN4_GDN_DEPTH_OUT": "1", "QWEN4_GDN_DEPTH_IN_ITEMS": "1", "QWEN4_GDN_TAPS_PACKED": "1"}
DEFAULTS = {"QWEN4_GDN_CHUNK_OPT": "127", "QWEN4_GDN_FILL_UNROLL": "1", "QWEN4_GDN_OUTLINE": "1"}
OWNED = (
    "QWEN4_GDN_ROWS_STUB",
    "QWEN4_GDN_ROWS_CHUNKED_STUB",
    "QWEN4_GDN_ROWS_FULL",
    "QWEN4_GDN_ROWS_REPLAY",
    "QWEN4_GDN_REC_STRIDE",
    "QWEN4_GDN_CHUNK_REAL",
)  # set per launch by ``gdn_step.chunk_round``: a process-wide value would turn every other gdn_step program into a stub


# ---- the flag -----------------------------------------------------------------------------------------------------------------------------------------------
def mode(env=None) -> str:
    """``serial`` (default: unset / empty / ``serial``) or ``chunk``; anything else is a typo and raises."""
    env = os.environ if env is None else env
    raw = str(env.get(ENV_GDN, "")).strip().lower()
    if raw in ("", "serial"):
        return "serial"
    if raw == "chunk":
        return "chunk"
    raise ValueError(f"{ENV_GDN}={raw!r}: one of {MODES} (unset = serial)")


def active(env=None) -> bool:
    return mode(env) == "chunk"


def apply_env(env=None) -> dict:
    """The chunked round's environment (``model.apply_lever_defaults``; {} and no change unless ``QWEN4_WIDE_GDN=chunk`` AND the width flag): ``REQUIRED`` unset -> set (an explicit conflicting value raises), ``DEFAULTS`` setdefault.
    Must run before ``gdn_step`` is imported (DEPTH_OUT / TAPS_PACKED are read at import).  Returns what was set."""
    from . import wide_plan

    env = os.environ if env is None else env
    if not active(env) or not wide_plan.active(
        env
    ):  # the flag is the wide model's: the production k = 1 path never changes
        return {}
    out = {}
    for name, value in REQUIRED.items():
        if name in env and env[name] != value:
            raise ValueError(f"{ENV_GDN}=chunk needs {name}={value} (the chunked kernel's contract), got {env[name]!r}")
        if env.get(name) != value:
            env[name] = value
            out[name] = value
    for name, value in DEFAULTS.items():
        if name not in env:
            env[name] = value
            out[name] = value
    return out


def check_flags(env=None, kernel_real: bool = False) -> None:
    """Build-time refusals of ``QWEN4_WIDE_GDN=chunk`` (before the multi-minute build): the pending-mode commit, the timing acknowledgement while the kernel is the census stub, the kernel's environment contract,
    no GDN ablation, no process-wide row-stub flags.  A no-op for ``serial``."""
    env = os.environ if env is None else env
    if not active(env):
        return
    if env.get(ENV_COMMIT_WIDE, "0") != "1":
        raise ValueError(
            f"{ENV_GDN}=chunk needs {ENV_COMMIT_WIDE}=1: the V2 round leaves its state to the next round's replay and moves only the conv ring, which is K-B1's GdnCommitWide in PENDING mode"
        )
    if not kernel_real and env.get(ENV_TIMING_ONLY) != "1":
        raise ValueError(
            f"{ENV_GDN}=chunk runs the G-A0c census stub (conv histories of the old tap path, one replayed record): its tokens are not the serial path's.  Set {ENV_TIMING_ONLY}=1 to acknowledge a timing-only run (KA_DESIGN.md section 13)"
        )
    if "gdn" in {t.strip() for t in str(env.get(ENV_ABLATE, "")).split(",")}:
        raise ValueError(f"{ENV_ABLATE}=gdn runs the serial 1-row kernel: not combinable with {ENV_GDN}=chunk")
    for name, value in REQUIRED.items():
        if env.get(name) != value:
            raise ValueError(
                f"{ENV_GDN}=chunk needs {name}={value}, got {env.get(name)!r} (model.apply_lever_defaults sets it; it is read when gdn_step is imported)"
            )
    ol = env.get("QWEN4_GDN_OUTLINE", "0")
    if not ol.isdigit() or int(ol) < 1:
        raise ValueError(
            f"{ENV_GDN}=chunk needs QWEN4_GDN_OUTLINE >= 1 (the TRISC text of the chunked build does not fit at 0), got {ol!r}"
        )
    opt = env.get("QWEN4_GDN_CHUNK_OPT", "0")
    if not opt.isdigit() or not 0 <= int(opt) <= 127:
        raise ValueError(f"QWEN4_GDN_CHUNK_OPT is the bitmask 0..127, got {opt!r}")
    if (
        kernel_real and int(opt) & 3 != 3
    ):  # the real round's writer builds the replay inputs (bit 1) and the chunk masks (bit 2)
        raise ValueError(
            f"the real chunked round (gdn_step.KERNEL_REAL) needs QWEN4_GDN_CHUNK_OPT & 3 == 3 (127 is the model's), got {opt}"
        )
    for name in OWNED:
        if name in env:
            raise ValueError(f"{name} is set per launch by gdn_step.chunk_round: unset it under {ENV_GDN}=chunk")


ENV_ITEMS = "QWEN4_GDN_CHUNK_ITEMS"  # gdn_step.CHUNK_ITEMS_ENV (D-760): items per core, 1 (default) or 2 (B = 16)
GRID_CORES = 110  # the compute grid of the product chip (11 x 10)


def items_max(env=None) -> int:
    n = int((os.environ if env is None else env).get(ENV_ITEMS, "1"))
    if n not in (1, 2):
        raise ValueError(f"{ENV_ITEMS} must be 1 or 2, got {n}")
    return n


ENV_TILE_LANES = "QWEN4_GDN_TILE_LANES"  # gdn_step.TILE_LANES_ENV (D-796): the K7 half-tile layout, default 0 = off


def tile_lanes(env=None) -> int:
    """K7 (D-796): lanes per 32-row tile of the half-tile layout (0 = off: the one-tile layout, B W <= 32).  A divisor of 16 (a lane's history rows stay in one tile face)."""
    n = int((os.environ if env is None else env).get(ENV_TILE_LANES, "0"))
    if n and (n < 1 or n > 16 or 16 % n):
        raise ValueError(f"{ENV_TILE_LANES} must be 0 (off) or a divisor of 16, got {n}")
    return n


def check_shape(B: int, W: int, env=None) -> None:
    """The chunked kernel's shape: one item per core (B 8 <= 110 cores; B = 16 needs ``QWEN4_GDN_CHUNK_ITEMS=2``: 128 items, 2 on some cores) and the B W rows of the round in one projection tile (the stub's lane x row blocks;
    B W > 32 is a different kernel layout, see KA_B8_B16_GDN.md).  ``QWEN4_GDN_TILE_LANES=TL`` (K7, D-796) is that layout: B / TL tiles of TL lanes (B = 8 W = 8 = 64 rows = 2 tiles of 4 lanes on 64 cores), ONE item per core.
    """
    I.check_w(W)
    tl = tile_lanes(env)
    if tl:
        if W < 2 or B < 1 or B % tl or tl * W > TILE_ROWS or B * HEADS > GRID_CORES or items_max(env) != 1:
            raise ValueError(
                f"the half-tile chunked GDN round ({ENV_TILE_LANES} = {tl}) needs 2 <= W <= {I.MAX_W}, B a multiple of {tl}, {tl} W <= {TILE_ROWS} and B 8 <= {GRID_CORES} items on ONE item per core "
                f"({ENV_ITEMS} = {items_max(env)}), got B = {B}, W = {W}"
            )
        return
    cap = GRID_CORES * items_max(env)
    if W < 2 or B < 1 or B * W > TILE_ROWS or B * HEADS > cap:
        raise ValueError(
            f"the chunked GDN round needs 2 <= W <= {I.MAX_W}, B W <= {TILE_ROWS} and B 8 <= {cap} items ({ENV_ITEMS} = {items_max(env)}), got B = {B}, W = {W}"
        )


# ---- buffers --------------------------------------------------------------------------------------------------------------------------------------------------
def ring_stack_shape(W: int) -> tuple:
    return (1, 1, TILE_ROWS * (I.check_w(W) + 3), QKV_WIDTH)


def rec_shape(B: int) -> tuple:
    return (B * HEADS * REC_STRIDE, 1, 1, REC_PAGE_ELEMS)


def buffer_bytes(B: int, W: int, layers: int = I.GDN_LAYERS) -> dict:
    """DRAM bytes of the persistent chunked-round buffers per chip: per layer and over ``layers`` (the serial path's snapshot slab would add ``(W - 1) B 8 64 KB`` per layer)."""
    ring = int(np.prod(ring_stack_shape(W))) * 2
    rec = B * HEADS * REC_STRIDE * REC_PAGE_BYTES
    return {"ring_stack": ring, "rec": rec, "layer": ring + rec, "total": layers * (ring + rec)}


# ---- row maps: the trunk's carrier rows <-> the kernel's tile rows ---------------------------------------------------------------------------------------------
def chunk_row(lane: int, j: int, R: int) -> int:
    """The kernel's tile row of (lane, round row j): the R rows of a lane are contiguous (the G-A0b / G-A0c layout ``lane R + j``)."""
    return lane * R + j


def compact_row(B: int, u: int, j: int) -> int:
    """The carrier row of (user u, round row j) in the trunk (``iface.compact_row``, I1): ``j B + u``."""
    return j * B + u


def row_perm(B: int, W: int) -> np.ndarray:
    """int64 [32]: the carrier row each KERNEL tile row takes (``-1`` = an unused tile row ``>= B W``).  ``P @ carrier`` = the kernel's projection; the output goes back through ``P^T``."""
    check_shape(B, W)
    perm = np.full(TILE_ROWS, -1, np.int64)
    for u in range(B):
        for j in range(W):
            perm[chunk_row(u, j, W)] = compact_row(B, u, j)
    return perm


def perm_matrix(B: int, W: int) -> np.ndarray:
    """float32 [32, 32] 0/1 with ``P[kernel row, carrier row] = 1``; rows >= B W are zero (``P^T`` zeroes the carrier rows >= B W: the padded rows of the carrier come back as zeros, like the serial GDN's dead rows)."""
    perm = row_perm(B, W)
    P = np.zeros((TILE_ROWS, TILE_ROWS), np.float32)
    for r, c in enumerate(perm):
        if c >= 0:
            P[r, c] = 1.0
    return P


# ---- the REAL kernel's index arithmetic, transcribed (G-A1: kernels/reader.cpp ``read_conv_history`` + the ring writes, kernels/writer.cpp replay prep; tests/test_dfl_chunk_plan_no_device.py runs them against the definitions) ----
def conv_gather_runs(B: int, k: int) -> list[tuple[str, int, int, int]]:
    """The reader's row copies (source, dest row, source row, rows) that build the conv-input tile X(-k) (k = 1 .. 3 rows back; cb_s page ``3 t + 3 - k``) of the carrier layout from ONE tile column: ``("x", d, s, n)`` = rows
    s .. s + n - 1 of the projection page -> rows d .. d + n - 1 (the in-round shift, d >= k B: s = d - k B), ``("h", d, s, n)`` = the history role ``3 - k + j`` (A, B, C = 0, 1, 2) rows 0 .. B - 1 -> rows j B ..
    (round row j < k).  Every run stays inside one face row of the tile (16 rows) at both ends: one NoC read per half row of 32 B x n.
    """
    if not (1 <= k <= 3 and 1 <= B <= 16 and 16 % B == 0):
        raise ValueError(f"conv_gather_runs: 1 <= k <= 3 and B a divisor of 16, got k = {k}, B = {B}")
    runs, d = [], k * B
    while d < TILE_ROWS:
        s = d - k * B
        n = min(TILE_ROWS - d, 16 - (d & 15), 16 - (s & 15))
        runs.append(("x", d, s, n))
        d += n
    runs += [
        ("h", j * B, 0, B) for j in range(min(k, TILE_ROWS // B))
    ]  # history rows past the 32-row tile do not exist
    return runs


def conv_history_role(k: int, j: int) -> int:
    """The ring role (A, B, C = 0, 1, 2) that round row j < k of the tile X(-k) takes its history from."""
    return 3 - k + j


def replay_scales(g, n: int) -> tuple[np.float32, list]:
    """The writer's decays of the replay of the first ``n`` pending records of an item (``g``: their g_j words): the state is ``G S_stored + K^T diag(gamma) U`` with G = g_0 ... g_(n-1) (the decay tile, fp32 products as the
    RISC does) and gamma_j = g_(j+1) ... g_(n-1) (row j of the gamma tile; gamma_(n-1) = 1).  n = 0: G = 1 and no rows.
    """
    prod, gamma = np.float32(1.0), [np.float32(0.0)] * n
    for j in range(n - 1, -1, -1):
        gamma[j] = prod
        prod = np.float32(prod * np.float32(g[j]))
    return prod, gamma


def ring_write_roles(n_cores: int, rank: int, W: int) -> int:
    """``write_flags`` bits 8 ..: the round rows m (roles W_(m+1) = page 3 + m of the stacked ring) the core of rank ``rank`` among the ``n_cores`` cores of one head writes: m = rank (mod n_cores) -- every row once."""
    return sum(1 << m for m in range(W) if m % n_cores == rank)


# ---- the K7 half-tile layout (B W > 32): row maps -------------------------------------------------------------------------------------------------------------------
def half_row(B: int, W: int, u: int, j: int, tl: int) -> int:
    """The tile row of (user u, round row j) in the half-tile layout (kernels: ``carrier_row`` + the page shift ``u // TL`` tiles): row ``j TL + u % TL`` of tile ``u // TL`` = ``32 (u // TL) + j TL + u % TL``."""
    return (u // tl) * TILE_ROWS + j * tl + u % tl


def half_row_perm(B: int, W: int, tl: int) -> np.ndarray:
    """int64 [32 B / TL]: the carrier row ``j B + u`` each half-tile row takes (``-1`` = an unused row of a half tile).  ``P @ carrier`` = the kernel's projection, ``P^T`` brings the out rows back."""
    check_shape(B, W, {ENV_TILE_LANES: str(tl)})
    perm = np.full(TILE_ROWS * (B // tl), -1, np.int64)
    for u in range(B):
        for j in range(W):
            perm[half_row(B, W, u, j, tl)] = compact_row(B, u, j)
    return perm


def half_perm_matrix(B: int, W: int, tl: int) -> np.ndarray:
    """float32 [32 B / TL, 32 ceil(B W / 32)] 0/1, ``P[half row, carrier row] = 1`` (B = 8 W = 8: [64, 64]: the M = 64 projection's rows in, the gated rows out through ``P^T``)."""
    perm = half_row_perm(B, W, tl)
    P = np.zeros((perm.size, -(-B * W // TILE_ROWS) * TILE_ROWS), np.float32)
    for r, c in enumerate(perm):
        if c >= 0:
            P[r, c] = 1.0
    return P


# ---- the build check -------------------------------------------------------------------------------------------------------------------------------------------
def check_build(gs, B: int, W: int, env=None) -> dict:
    """Facts + refusals of the chunked build against the ``gdn_step`` module ``gs``: its import-time constants must be the contract's (``apply_env`` ran before the import), the static CBs of one core must fit the model's L1
    (``L1_BUDGET``).  Returns {cb_bytes, budget, margin, kernel_real} for the phase log."""
    check_shape(B, W, env)
    if gs.DEPTH_OUT != 1:
        raise ValueError(
            f"{ENV_GDN}=chunk needs gdn_step.DEPTH_OUT == 1 (QWEN4_GDN_DEPTH_OUT is read at import: set it before gdn_step is imported), got {gs.DEPTH_OUT}"
        )
    if not gs.taps_packed_enabled():
        raise ValueError(
            f"{ENV_GDN}=chunk needs the packed taps (QWEN4_GDN_TAPS_PACKED=1 and the p3 preset): the plain taps' CBs ({gs.chunk_l1_bytes(1, False)} B) exceed the model's L1 budget {L1_BUDGET} B"
        )
    need = gs.chunk_l1_bytes(
        -(-B * HEADS // GRID_CORES), True
    )  # state CBs are one deep per item a core carries: 1 item at B <= 13, 2 at B = 16 (QWEN4_GDN_CHUNK_ITEMS=2)
    if need > L1_BUDGET:
        raise ValueError(
            f"the chunked round's static CBs need {need} B per core, over the model's L1 budget {L1_BUDGET} B by {need - L1_BUDGET} B"
        )
    CB_NEED[0] = need
    out = {"cb_bytes": need, "budget": L1_BUDGET, "margin": L1_BUDGET - need, "kernel_real": bool(gs.KERNEL_REAL)}
    tl = tile_lanes(env)
    if (
        tl
    ):  # K7: ONE item per core, the CB set of the B = 4 W = 8 build that boots; refused against the MEASURED budget (D-795), not the model count that missed it by 8,448 B
        if need > L1_BUDGET_MEASURED:
            raise ValueError(
                f"the half-tile chunked round's static CBs need {need} B per core, over the measured L1 budget {L1_BUDGET_MEASURED} B (D-795) by {need - L1_BUDGET_MEASURED} B"
            )
        out |= {"tile_lanes": tl, "budget_measured": L1_BUDGET_MEASURED, "margin_measured": L1_BUDGET_MEASURED - need}
    return out


L1_PERSISTENT_MARGIN = (
    8192  # B per bank the free block under the persistent buffers must keep above the static CB region
)
CB_NEED = [
    0
]  # the static CB bytes of the last ``check_build`` (allocator coordinates: the CB region is [0, need) of the L1 allocator, whose base is 112,576 B into the core's L1)


def check_persistent_l1(l1: dict, need: int | None = None, margin: int = L1_PERSISTENT_MARGIN) -> dict:
    """The class of clash boot16_b8_1217_1054Z died of (D-110 / D-111 / D-795): the static CBs of a program occupy [0, ``need``) of every core's L1 allocator, so the LARGEST free block per bank
    (``boot_facts.views(...)["L1"]``: ``largest_free``; the free block under the lowest persistent buffer) must be >= need + margin right after the model is built, before any warmup program is launched.
    Measured: the 64-row build with the 4 x 512 B routing shards per layer unshared 775,168 B allocated, largest free 555,072 < 702,528 (CBs of the half-tile GDN kernel); never raise l1_small to fit.
    """
    need = CB_NEED[0] if need is None else need
    if not need:
        return {}
    free = int(l1["largest_free"])
    out = {"cb_bytes": need, "largest_free": free, "margin_l1": free - need, "allocated": int(l1["allocated"])}
    if free < need + margin:
        raise ValueError(
            f"persistent L1 clash before boot: the lowest persistent buffer leaves {free} B under it per bank, the static CBs need {need} B (+ {margin} B margin): "
            f"{need + margin - free} B of persistent L1 ({int(l1['allocated'])} B/bank allocated) sit in the CB region"
        )
    return out
