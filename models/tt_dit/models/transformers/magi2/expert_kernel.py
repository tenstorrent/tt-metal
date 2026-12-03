# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 routed experts, expert-parallel, as one `ttnn.generic_op` (kernels mhc_kernels/*_experts.cpp).

Drop-in for `unified_routed_expert_moe` (precise mode, row-major x gathered by x_row_index, row-major output) in
CoreMultiHeadMoE._fused_experts: every core runs whole (expert, row-tile range) units on its own, instead of all
cores working on one expert at a time. The reader deals the row tiles of all local experts over the cores from the
device-side counts (experts_plan.hpp: whole experts per core where the balance allows), so nothing is read on the
host. Per unit, the weights stream through in hidden blocks of NB tiles (gate / up interleaved per hidden tile, one
matmul for both), SwiGLU-OAI in the fp32 dest on the pack thread, hidden bf16, the down matmul into fp32 L1 partials
(packer accumulation over the blocks), the result rounded to bf16 once. Same numerics as the op's precise mode (bf16
x / hidden, fp32 accumulation, HiFi4); the gate / up results feed the activation in fp32 straight from dest.

    y[g * n + r] = expert_g(x[x_row_index[g * n + r]])   for r < counts[g]; other rows are not written.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE

CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_PLAN, CB_CNT, CB_IDX, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 16
BF16_TILE, F32_TILE, BF8_TILE = TILE * TILE * 2, TILE * TILE * 4, TILE * TILE + 64
BF4_TILE = TILE * TILE // 2 + 64  # bfloat4_b (low-precision option MAGI2_LP_EXPK_BF4)
# nb: hidden tiles per weight block; mt: row tiles per unit (L1 bound); xrows: x tile-rows the reader may stage ahead
CFG = {
    "nb": int(os.environ.get("MAGI2_EXPK_NB", "4")),
    "mt": int(os.environ.get("MAGI2_EXPK_MT", "12")),
    "xrows": int(os.environ.get("MAGI2_EXPK_XROWS", "2")),
    "wcost": int(os.environ.get("MAGI2_EXPK_WCOST", "3")),  # deal cost of an expert piece (weight read), row tiles
    # 1: gate / up of block j + 1 interleaved with the down of j; 2: the same per dest acquire (a35 IL2); 3: blocks
    # in pairs, one down pass over both (a35 PAIR: half the fp32 L1-accumulation packs; another fp32 sum order)
    "il": int(os.environ.get("MAGI2_EXPK_IL", "0")),
    # SwiGLU SFPU routine: 0 the op's (swiglu_sfpu.h); 1 the same math in fewer instructions; 2 with the exp_21f exp
    "act": int(os.environ.get("MAGI2_EXPK_ACT", "0")),
    "rowmop": int(os.environ.get("MAGI2_EXPK_ROWMOP", "0")),
    "rot": int(os.environ.get("MAGI2_EXPK_ROT", "0")),  # 1: per-core rotated tile read order in a block (same data)
    "jrot": int(os.environ.get("MAGI2_EXPK_JROT", "0")),  # 1: per-core rotated hidden block order (fp32 sum order)
    "scatter": int(os.environ.get("MAGI2_EXPK_SCATTER", "0")),
    "dnw": int(os.environ.get("MAGI2_EXPK_DNW", "0")),  # 1: the writer reads the down weights (both NoCs read)
    "actmath": int(os.environ.get("MAGI2_EXPK_ACTMATH", "0")),  # 1: SwiGLU on the math thread (not the pack thread)
    # k > 0: the deal picks weight cost 0 or wcost per call by k * (most row tiles on a core) + units (experts_plan)
    "wauto": int(os.environ.get("MAGI2_EXPK_WAUTO", "0")),
    "gallop": int(os.environ.get("MAGI2_EXPK_GALLOP", "0")),  # 1: the deal's budget search gallops up from its bound
    # a39 DUO (needs dnw): the deal over core pairs; the two cores of a pair split each unit's row tiles and share its
    # weight reads (each reads half of every block from DRAM and sends it to the other): the rows balance like a
    # zero weight cost deal at the DRAM traffic of whole experts. Same rows (bit-identical)
    "duo": int(os.environ.get("MAGI2_EXPK_DUO", "0")),
    "cpipe": int(os.environ.get("MAGI2_EXPK_CPIPE", "0")),  # 1: combine_idx with the pipelined reader (same values)
    "cdense": int(os.environ.get("MAGI2_EXPK_CDENSE", "0")),  # 1: combine_idx as W @ (densely packed routed rows)
    # 1 (default): invalidate the Blackhole RISC L1 cache before reading NoC-written counts / ids (a35's NaN fix);
    # 0 only to reproduce the old behaviour in the cache test
    "inval": int(os.environ.get("MAGI2_EXPK_INVAL", "1")),
    # 1 (default): fence RISC stores before the NoC writes / CB pushes that hand them on; 0: the old kernels
    "fence": int(os.environ.get("MAGI2_EXPK_FENCE", "1")),
    # 1 (default): the combine re-zeroes its zero row for every token tile; 0: once per kernel (old)
    "czero": int(os.environ.get("MAGI2_EXPK_CZERO", "1")),
    # 1 (default): the compute kernels clear dest at start (dest_zero.hpp: dest is not cleared between kernels, and
    # matmul / the combine's multiply accumulate into it from the first acquire); 0: the old kernels
    "dzero": int(os.environ.get("MAGI2_EXPK_DZERO", "1")),
    "iscan": int(os.environ.get("MAGI2_EXPK_ISCAN", "0")),  # 1: routing index scan / gather with less work
    "cmask": int(os.environ.get("MAGI2_EXPK_CMASK", "0")),  # 1 (with cdense): combine reads the index scan's masks
    "cdiag": 0,  # diagnostics of the dense combine only (wrong results): bit 1 no scan, 2 no math, 4 no writes  # 1: the deal's neighbour cores spread over the grid
    "wbuf": int(os.environ.get("MAGI2_EXPK_WBUF", "2")),  # weight blocks buffered (reader prefetch depth)  # 1: matmuls as one math MOP per reuse row (bit-identical)
    # a40: 1: the pack thread's SwiGLU waits for the dest section (MATH_PACK semaphore), not for an idle FPU, so it
    # overlaps the next acquire's matmul (same values; needs act 1 / 2)
    "sfpsem": int(os.environ.get("MAGI2_EXPK_SFPSEM", "0")),
    # a40 GRP = G > 1: the cores running pieces of one expert (up to G per group) read each weight block once per
    # group and all-gather it over the NoC (experts_grp.hpp; needs dnw 1); same data, bit-identical rows
    "grp": int(os.environ.get("MAGI2_EXPK_GRP", "0")),
    "actunroll": int(os.environ.get("MAGI2_EXPK_ACTUNROLL", "0")),  # a40: SwiGLU row loop unrolled (same values)
    "noact": 0,  # diagnostic only: 1 skips the activation (wrong results), to time the SFPU's share
    # diagnostics only (wrong results): bit 1 no weight reads, 2 no matmuls / activation, 4 plan only (no units)
    "diag": int(os.environ.get("MAGI2_EXPK_DIAG", "0")),
    # a40 MAGI2_EXPK_STAMPLOG=k: stamps on, and the first k calls log per-device load / timing stats (diagnostic)
    "stamp": int(os.environ.get("MAGI2_EXPK_STAMPLOG", "0") != "0"),  # 1: per-core wall-clock stamps into LAST_STAMP [ncores, 16] uint32 (timing tests)
}

# a35: the faster kernel configuration as one switch (pass A/B name "expkfast"), default on (MAGI2_EXPK_FAST=0 off): its values override CFG
# (a35, timing test at 160 W, traced device time of the whole routed part (index, rows, combine): 2.27-2.31 ->
# 1.61-1.79 ms at Zipf 1.2 / 0.6 / uniform): SwiGLU in fewer SFPU instructions (same values), down weights read by
# the writer (both NoCs), the deal choosing its weight cost per call, the cheaper budget search (rows bit-identical);
# routing index scan skipping zero face rows + no padding writes (same routed entries); combine as one matmul over
# the densely packed routed rows from the scan's bit masks (fp32 sums in another order: max |diff| 0.03, PCC 0.999998).
FAST = {"on": os.environ.get("MAGI2_EXPK_FAST", "1") == "1",  # on by default (a39, 252837: 0.444 -> 0.4355 s, PCC >= 0.9965)
        "cfg": {"act": 1, "dnw": 1, "wcost": 6, "wauto": 20, "gallop": 1, "iscan": 1, "cdense": 1, "cmask": 1}}  # fmt: skip


# a39: DUO on top of FAST (pass A/B name "expkduo": FAST vs FAST + DUO_CFG)
DUO_CFG = {"duo": 1, "wcost": 0, "wauto": 0}


def cfg() -> dict:
    """The kernel configuration in effect: CFG, with FAST["cfg"] on top when FAST is on."""
    return {**CFG, **FAST["cfg"]} if FAST["on"] else CFG


_PROGRAMS: dict[tuple, tuple] = {}
LAST_STAMP: list = []  # [stamp tensor] of the last routed_experts call with CFG["stamp"]
CB_STAMP = 9
STAMP_WORDS = 16


def _layouts(tensors) -> str:
    return repr([str(t.memory_config()) for t in tensors])


def prepare_weights(w_gate: ttnn.Tensor, w_up: ttnn.Tensor, w_down_t: ttnn.Tensor, groups: int, d: int, inter: int,
                    nb: int | None = None, dtype=ttnn.bfloat16) -> tuple[ttnn.Tensor, ttnn.Tensor]:  # fmt: skip
    """Row-major [.., groups * d, inter] gate / up / down-transposed weights (per device) -> the kernel's layout:
    gu TILE [groups * J * d, 2 * nb * 32]: row tile (g * J + j) * (d / 32) + k, column tiles gate, up of hidden tile
    j * nb + 0, then of j * nb + 1, ...; dn TILE [groups * inter, d] (down, hidden rows). `dtype`: bfloat16, or
    bfloat8_b (low-precision configuration: half the weight bytes)."""
    nb = nb or cfg()["nb"]
    ht = inter // TILE
    assert ht % nb == 0 and nb % 2 == 0, (inter, nb)
    j = ht // nb
    g3 = ttnn.reshape(w_gate, [groups * d, ht, TILE])
    u3 = ttnn.reshape(w_up, [groups * d, ht, TILE])
    gu = ttnn.concat([g3, u3], dim=-1)  # [G * d, ht, 64]: gate then up columns per hidden tile
    gu = ttnn.reshape(gu, [groups, d, j, nb * 2 * TILE])
    gu = ttnn.permute(gu, (0, 2, 1, 3))  # [G, J, d, 2 nb 32]
    gu = ttnn.to_layout(ttnn.reshape(gu, [groups * j * d, nb * 2 * TILE]), ttnn.TILE_LAYOUT)
    dn = ttnn.to_layout(ttnn.reshape(w_down_t, [groups, d, inter]), ttnn.TILE_LAYOUT)
    dn = ttnn.reshape(ttnn.transpose(dn, -2, -1), [groups * inter, d])
    if dtype != ttnn.bfloat16:
        gu8, dn8 = ttnn.typecast(gu, dtype), ttnn.typecast(dn, dtype)
        ttnn.deallocate(gu)
        ttnn.deallocate(dn)
        gu, dn = gu8, dn8
    return gu, dn


def routed_experts(x_rm: ttnn.Tensor, x_row_index: ttnn.Tensor, counts: ttnn.Tensor, gu: ttnn.Tensor,
                   dn: ttnn.Tensor, n: int, groups: int, fidelity=None, act=None) -> ttnn.Tensor:  # fmt: skip
    """x_rm [rows, d] bf16 row-major, x_row_index [1, groups * n] uint32 row-major, counts [1, groups] uint32
    row-major, gu / dn from prepare_weights (bf16, or bfloat8_b in the low-precision configuration) -> y
    [groups * n, d] bf16 row-major in DRAM (region g at g * n). `fidelity`: the matmuls' math fidelity (default
    HiFi4, lossless; lower only in the low-precision configuration). `act`: the SwiGLU activation variant (CFG
    "act"; None = the configured one; 2 = approximate exp, low-precision configuration only)."""
    d = x_rm.shape[-1]
    inter = dn.shape[0] // groups
    c = cfg() if act is None else {**cfg(), "act": act}
    if gu.dtype != ttnn.bfloat16 and os.environ.get("MAGI2_LP_EXPK_GRP", "0") != "1":
        c = {**c, "grp": 0}  # a40 GRP: measured on the lossless path only; low precision keeps its own reads
    nb, mt_max, xrows, wcost, il = gu.shape[-1] // (2 * TILE), c["mt"], c["xrows"], c["wcost"], c["il"]
    fidelity = ttnn.MathFidelity.HiFi4 if fidelity is None else fidelity
    assert x_rm.dtype == ttnn.bfloat16 and x_rm.layout == ttnn.ROW_MAJOR_LAYOUT, (x_rm.dtype, x_rm.layout)
    assert gu.dtype == dn.dtype and gu.dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b), (gu.dtype, dn.dtype)
    assert d % TILE == 0 and inter % (TILE * nb) == 0
    assert il != 3 or (c["wbuf"] == 2 and (inter // (TILE * nb)) % 2 == 0), "il 3 (PAIR): wbuf 2, even block count"
    device = x_rm.device()
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([groups * n, d]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    stamp = None
    if c["stamp"]:
        grid = device.compute_with_storage_grid_size()
        stamp = ttnn.allocate_tensor_on_device(ttnn.Shape([grid.x * grid.y, STAMP_WORDS]), ttnn.uint32,
                                               ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        LAST_STAMP[:] = [stamp]
    io = [x_rm, x_row_index, counts, gu, dn] + ([stamp] if stamp is not None else []) + [y]
    # The accessors' compile-time args depend on each tensor's memory config: part of the key and the program hash.
    # Weight dtype and fidelity are appended only when not the lossless ones.
    lp = () if (gu.dtype, fidelity) == (ttnn.bfloat16, ttnn.MathFidelity.HiFi4) else (str(gu.dtype), str(fidelity))
    key = (id(device), groups, n, d, inter, nb, mt_max, x_rm.shape[0], xrows, wcost, il, c["noact"], c["diag"],
           c["stamp"], c["act"], c["rowmop"], c["wbuf"], c["rot"], c["jrot"], c["scatter"], c["dnw"], c["actmath"], c["wauto"], c["gallop"], c["inval"], c["fence"], c["dzero"], _layouts(io))  # fmt: skip
    key += lp + (("duo",) if c["duo"] else ()) + (("sfpsem",) if c["sfpsem"] else ()) + (("grp", c["grp"]) if c["grp"] > 1 else ()) + (("actunroll",) if c["actunroll"] else ())  # fmt: skip
    kernels, cbs, phash, sems = _PROGRAMS.get(key) or _build(key, io, groups, n, d, inter, nb, mt_max, xrows, wcost,
                                                              il, c, fidelity)  # fmt: skip
    xy = _xy_table(x_rm.device()) if c["grp"] > 1 else []
    kernels[0].common_runtime_args = [t.buffer_address() for t in io[:5]] + xy
    kernels[1].common_runtime_args = [y.buffer_address(), stamp.buffer_address() if stamp is not None else 0,
                                      dn.buffer_address()] + xy  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    program.custom_program_hash = phash
    out = ttnn.generic_op(io, program)
    if stamp is not None and _STAMPLOG["left"] > 0:
        _STAMPLOG["left"] -= 1
        _log_stamps(stamp, gu.dtype)
    return out


_XY: dict[int, list] = {}


def _xy_table(device) -> list:
    """a40 GRP: NoC x | y << 16 of each deal core (logical x * grid.y + y)."""
    if id(device) not in _XY:
        grid = device.compute_with_storage_grid_size()
        t = []
        for me in range(grid.x * grid.y):
            p = device.worker_core_from_logical_core(ttnn.CoreCoord(me // grid.y, me % grid.y))
            t.append(p.x | (p.y << 16))
        _XY[id(device)] = t
    return _XY[id(device)]


_STAMPLOG = {"left": int(os.environ.get("MAGI2_EXPK_STAMPLOG", "0") or 0)}


def _log_stamps(stamp: ttnn.Tensor, wdt) -> None:
    """a40 diagnostic: per device, from the per-core stamps: row tiles (sum / max per core), units (weight reads),
    plan ticks, end ticks (max / mean over busy cores), throttle samples; logged over the devices."""
    import torch
    from loguru import logger

    rows = []
    for t in ttnn.get_device_tensors(stamp):
        s = (ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF).reshape(-1, STAMP_WORDS)
        t0 = s[:, 3].min()
        end = ((s[:, 7] - t0) & 0xFFFFFFFF).double()
        plan = ((s[:, 4] - s[:, 3]) & 0xFFFFFFFF).double()
        tiles, units = s[:, 2].double(), s[:, 1].double()
        busy = tiles > 0
        fit = None
        if busy.sum() >= 4:
            a = torch.stack([tiles[busy], units[busy], torch.ones(int(busy.sum()), dtype=torch.float64)], 1)
            fit = [round(v) for v in torch.linalg.lstsq(a, end[busy].unsqueeze(1)).solution.flatten().tolist()]
        rows.append({"tiles": int(tiles.sum()), "tmax": int(tiles.max()), "units": int(units.sum()),
                     "umax": int(units.max()), "plan": int(plan.max()), "end": int(end.max()),
                     "end_mean": int(end[busy].mean()) if busy.any() else 0,
                     "thr": round(s[:, 9].sum().item() / max(s[:, 8].sum().item(), 1), 3), "fit": fit})  # fmt: skip
    w = max(rows, key=lambda r: r["end"])
    logger.info(f"EXPK STAMPS ({wdt}): devices {len(rows)}, end ticks min / mean / max "
                f"{min(r['end'] for r in rows)} / {sum(r['end'] for r in rows) // len(rows)} / {w['end']}; "
                f"tiles per device min / max {min(r['tiles'] for r in rows)} / {max(r['tiles'] for r in rows)}; "
                f"units per device max {max(r['units'] for r in rows)}; slowest device {w}; all {rows}")  # fmt: skip


CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT = 0, 1, 2, 3, 4, 16


def combine(y: ttnn.Tensor, row_index: ttnn.Tensor, weights: ttnn.Tensor, skip_row: int, slots: int) -> ttnn.Tensor:
    """sum_e weights[t, e] * y[row_index[t, e]] over the e with row_index != skip_row (at most `slots` per token),
    fp32 accumulation (exact bf16 x tf32 products), as one generic_op (mhc_kernels/*_combine.cpp).
    y [rows, d] bf16 row-major; row_index [.., T, E] uint32 and weights [.., T, E] fp32 row-major -> [1, 1, T, d]
    bf16 TILE in DRAM. Replaces post_combine_reduce (which moves a tile per (token, expert), routed or not)."""
    from .mhc_mix import _plan, _work_defines

    d = y.shape[-1]
    t_rows, e = row_index.shape[-2], row_index.shape[-1]
    assert t_rows % TILE == 0 and d % TILE == 0, (t_rows, d)
    assert row_index.dtype == ttnn.uint32 and weights.dtype == ttnn.float32 and y.dtype == ttnn.bfloat16
    device = y.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, t_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, row_index, weights, out]
    key = ("combine", id(device), y.shape[0], d, t_rows, e, skip_row, slots, cfg()["dzero"], _layouts(io))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total, dt = t_rows // TILE, d // TILE
        _, cores = _plan(total, grid)
        defines = _work_defines(total, grid) + [("EX_SLOTS", str(slots)), ("EX_DZERO", str(cfg()["dzero"]))]

        def cb(index, pages, dtype, page):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
            )

        idx_stride = (e * 4 + 63) // 64 * 64
        cbs = [
            cb(CC_XRM, slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_W, 2 * slots, ttnn.float32, F32_TILE),
            cb(CC_META, 2, ttnn.uint32, 64),
            cb(CC_SCR, 1, ttnn.uint32, 2 * TILE * idx_stride + d * 2),
            cb(CC_X, slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        ]
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
        reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, e, dt, skip_row, y.shape[0]] + acc(y) + acc(row_index) + acc(weights)
        writer_ct = [CC_OUT, dt, 1] + acc(out)
        compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_combine.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 3, config=ttnn.ReaderConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_combine.cpp"), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=defines),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686323 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [y.buffer_address(), row_index.buffer_address(), weights.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


# ---- routing index as kernels (MAGI2_EXPIDX): replaces CoreMultiHeadMoE._fused_inputs' index ops (sum, cumsum,
# where, transpose, typecast, scatter, slice) and the combine row index (where, add, typecast, to_layout) with two
# small generic_ops on the routing weights wl [1, hl, n, 32] fp32 TILE (routed = wl > 0, as ttnn.gtz):
#   scan (mhc_kernels/reader_expidx_scan.cpp): per (head, token chunk) core the chunk's counts, per-tile prefixes
#     and per-expert token lists; gather (reader_expidx_gather.cpp): per expert the concatenated lists = x_row_index,
#     and the counts. The same x_row_index / counts as the ops (rows in token order per expert).
# combine_idx (reader_combine_idx.cpp + the combine's compute / writer) derives each routed token's y row from wl and
# the scan's tables instead of a row index tensor: the same rows and fp32 weights as combine(), so bit-identical.

IX_EC = 32  # local experts per head (one fp32 tile column of wl)


def index_supported(wl: ttnn.Tensor) -> bool:
    """wl [1, hl, n, 32] fp32 TILE interleaved, n a multiple of 32, enough cores for one per expert + 1."""
    if wl.layout != ttnn.TILE_LAYOUT or wl.dtype != ttnn.float32 or wl.memory_config().is_sharded():
        return False
    if wl.shape[-1] != IX_EC or wl.shape[-2] % TILE or len(wl.shape) != 4:
        return False
    grid = wl.device().compute_with_storage_grid_size()
    return grid.x * grid.y > wl.shape[1] * IX_EC


def _index_geometry(device, hl: int, n: int) -> tuple[int, int, int]:
    """(tiles per head T, chunks per head P, list page words LMAX)."""
    grid = device.compute_with_storage_grid_size()
    t = n // TILE
    p = max(1, min(t, (grid.x * grid.y) // hl))
    base, rem = divmod(t, p)
    return t, p, (base + (1 if rem else 0)) * TILE


def _all_cores(grid):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])


def _u32(device, shape) -> ttnn.Tensor:
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device,
                                          ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip


def routing_index(wl: ttnn.Tensor):
    """wl [1, hl, n, 32] fp32 TILE -> (x_row_index [1, hl * 32 * n], counts [1, hl * 32], tables), uint32 row-major:
    the same values as CoreMultiHeadMoE._fused_inputs; tables = (cnt, ltab, P) for combine_idx."""
    device = wl.device()
    hl, n = wl.shape[1], wl.shape[2]
    g = hl * IX_EC
    t, p, lmax = _index_geometry(device, hl, n)
    grid = device.compute_with_storage_grid_size()
    cores = _all_cores(grid)
    cnt = _u32(device, [hl * p, IX_EC])
    ltab = _u32(device, [hl * t, IX_EC])
    lists = _u32(device, [hl * p * IX_EC, lmax])
    counts = _u32(device, [1, g])
    xri = _u32(device, [1, g * n])
    defines = [("IX_HL", str(hl)), ("IX_N", str(n)), ("IX_T", str(t)), ("IX_P", str(p)), ("IX_LMAX", str(lmax)),
               ("IX_GRID_Y", str(grid.y))]  # fmt: skip
    iscan = cfg()["iscan"]  # a35: scan skips all-zero face rows; gather writes the routed entries only (default off)
    mask = int(bool(cfg()["cmask"] and cfg()["cdense"]))  # a35: per-tile routed-expert bit masks for the combine
    ntmax = t // p + (1 if t % p else 0)
    defines += [("IX_FASTSCAN", str(iscan)), ("IX_NOPAD", str(iscan)), ("IX_MASK", str(mask)),
                ("IX_NTMAX", str(ntmax)), ("EX_FENCE", str(cfg()["fence"]))]  # fmt: skip
    mtab = _u32(device, [hl * t, IX_EC]) if mask else None
    acc = lambda x: ttnn.TensorAccessorArgs(x).get_compile_time_args()  # noqa: E731

    def cb(index, nbytes):
        nbytes = (nbytes + 63) // 64 * 64
        return ttnn.CBDescriptor(total_size=nbytes, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=nbytes)])  # fmt: skip

    key = ("expidx", id(device), hl, n, t, p, lmax, grid.x, grid.y, iscan, mask, cfg()["fence"], _layouts([wl]))
    hit = _PROGRAMS.get(key)
    if hit is None:
        scan = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_expidx_scan.cpp"), core_ranges=cores,
            compile_time_args=[0, 1, 2] + acc(wl) + acc(cnt) + acc(ltab) + acc(lists), runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=defines)  # fmt: skip
        scan_cbs = [cb(0, 2 * F32_TILE), cb(1, IX_EC * lmax * 4), cb(2, (1 + (2 if mask else 1) * ntmax) * IX_EC * 4)]
        gather = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_expidx_gather.cpp"), core_ranges=cores,
            compile_time_args=[0, 1, 2] + acc(cnt) + acc(lists) + acc(counts) + acc(xri),
            runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0] * 4, config=ttnn.ReaderConfigDescriptor(),
            defines=defines)  # fmt: skip
        gather_cbs = [cb(0, hl * p * IX_EC * 4), cb(1, p * lmax * 4), cb(2, max(n, g) * 4)]
        base = zlib.crc32(repr(key[:1] + key[2:]).encode())
        hit = _PROGRAMS[key] = (scan, scan_cbs, base | (0x6D686324 << 32), gather, gather_cbs,
                                base | (0x6D686325 << 32))  # fmt: skip
    scan, scan_cbs, scan_hash, gather, gather_cbs, gather_hash = hit
    scan.common_runtime_args = [wl.buffer_address(), cnt.buffer_address(), ltab.buffer_address(),
                                lists.buffer_address(), mtab.buffer_address() if mask else 0]  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=[scan], semaphores=[], cbs=scan_cbs)
    program.custom_program_hash = scan_hash
    ttnn.generic_op([wl, lists, ltab, cnt] + ([mtab] if mask else []), program)
    gather.common_runtime_args = [cnt.buffer_address(), lists.buffer_address(), counts.buffer_address(),
                                  xri.buffer_address()]  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=[gather], semaphores=[], cbs=gather_cbs)
    program.custom_program_hash = gather_hash
    ttnn.generic_op([cnt, lists, counts, xri], program)
    ttnn.deallocate(lists)
    return xri, counts, (cnt, ltab, p) + ((mtab,) if mask else ())


def combine_idx(y: ttnn.Tensor, wl: ttnn.Tensor, tables, slots: int) -> ttnn.Tensor:
    """combine() with the row index derived in the reader from wl [1, hl, n, 32] fp32 TILE and routing_index's
    tables (no row index / row-major weight tensors): the same rows and weights, bit-identical. -> [1, 1, hl * n, d]
    bf16 TILE in DRAM."""
    from .mhc_mix import _plan, _work_defines

    cnt, ltab, p = tables[:3]
    mtab = tables[3] if len(tables) > 3 else None
    d = y.shape[-1]
    hl, n = wl.shape[1], wl.shape[2]
    t_rows = hl * n
    assert y.dtype == ttnn.bfloat16 and d % TILE == 0 and n % TILE == 0
    device = y.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, t_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, wl, cnt, ltab] + ([mtab] if mtab is not None else []) + [out]
    pipe = cfg()["cpipe"]
    dense = cfg()["cdense"] or mtab is not None  # the mask rows: dense reader only
    pipe = pipe or dense
    cdiag = cfg()["cdiag"] if dense else 0
    fz = (cfg()["fence"], cfg()["czero"], cfg()["dzero"])
    key = ("combine_idx", id(device), y.shape[0], d, hl, n, p, slots, pipe, dense, cdiag, fz, _layouts(io))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        total, dt = t_rows // TILE, d // TILE
        _, cores = _plan(total, grid)
        defines = _work_defines(total, grid) + [("EX_SLOTS", str(slots)), ("IX_T", str(n // TILE)),
                                                ("IX_P", str(p)), ("IX_N", str(n))]  # fmt: skip
        defines += [("EX_FENCE", str(fz[0])), ("CZERO_REFRESH", str(fz[1])), ("EX_DZERO", str(fz[2]))]
        reader_src = "reader_combine_idx2.cpp" if pipe else "reader_combine_idx.cpp"
        compute_src = "compute_combine.cpp"
        if dense:  # routed rows packed densely, out = W @ Y (reader_combine_dense.cpp)
            reader_src, compute_src = "reader_combine_dense.cpp", "compute_combine_dense.cpp"
            defines += [("CDIAG", str(cdiag))]  # diagnostics only (wrong results): 1 no scan, 2 no math, 4 no writes
            defines += [("CMASK", "1" if mtab is not None else "0")]  # routed experts from the scan's mask rows
        xrm_pages = (2 if pipe else 1) * slots * dt  # pipelined: the reader runs a token tile ahead

        def cb(index, pages, dtype, page):
            return ttnn.CBDescriptor(
                total_size=pages * page,
                core_ranges=cores,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
            )

        scr = F32_TILE + 2 * 128 + d * 2 + 2 * 32 * slots * 4 + p * 128 + 128
        if pipe:
            scr = 2 * (F32_TILE + 128) + 32 * d * 2 + 2 * 32 * slots * 4 + p * 128 + 128
        if dense:
            scr = 2 * (F32_TILE + 256) + max(d * 2, F32_TILE) + 3 * 32 * slots * 4 + p * 128 + 128
        cbs = [
            cb(CC_XRM, xrm_pages, ttnn.bfloat16, BF16_TILE),
            cb(CC_W, 2 * slots, ttnn.float32, F32_TILE),
            cb(CC_META, 2, ttnn.uint32, 64),
            cb(CC_SCR, 1, ttnn.uint32, (scr + 63) // 64 * 64),
            cb(CC_X, slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        ]
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
        reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, dt, y.shape[0]] + acc(y) + acc(wl) + acc(cnt) + acc(ltab)
        writer_ct = [CC_OUT, dt, 1] + acc(out)
        compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, reader_src), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, compute_src), core_ranges=cores,
                                  compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                                  defines=defines),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686326 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [y.buffer_address(), wl.buffer_address(), cnt.buffer_address(),
                                      ltab.buffer_address(), mtab.buffer_address() if mtab is not None else 0]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def _build(key, io, groups, n, d, inter, nb, mt_max, xrows, wcost, il, c, fidelity):
    x_rm, x_row_index, counts, gu, dn = io[:5]
    y = io[-1]
    stamp = io[5] if len(io) == 7 else None
    wdt = gu.dtype
    w_tile = {ttnn.bfloat8_b: BF8_TILE, ttnn.bfloat4_b: BF4_TILE}.get(wdt, BF16_TILE)
    device = x_rm.device()
    grid = device.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    dt, ht = d // TILE, inter // TILE
    plan_cap = groups + 64
    defines = [
        ("EX_G", str(groups)), ("EX_N", str(n)), ("EX_DT", str(dt)), ("EX_NB", str(nb)), ("EX_J", str(ht // nb)),
        ("EX_MTMAX", str(mt_max)), ("EX_NCORES", str(ncores)), ("EX_GRID_Y", str(grid.y)),
        ("EX_PLAN_CAP", str(plan_cap)), ("EX_IDX_BYTES", str(groups * n * 4)), ("EX_WCOST", str(wcost)), ("EX_IL", str(il)), ("EX_NOACT", str(c["noact"])),
        ("EX_XN", str(x_rm.shape[0])), ("EX_WTILE", str(w_tile)), ("EX_DIAG", str(c["diag"])), ("EX_ACTFN", str(c["act"])), ("EX_ROWMOP", str(c["rowmop"])), ("EX_STAMP", "1" if stamp is not None else "0"),
        ("EX_ROT", str(c["rot"])), ("EX_JROT", str(c["jrot"])), ("EX_DNW", str(c["dnw"])),
        ("EX_ACTMATH", str(c["actmath"])), ("EX_WAUTO", str(c["wauto"])), ("EX_GALLOP", str(c["gallop"])), ("EX_INVAL", str(c["inval"])), ("EX_FENCE", str(c["fence"])),
        ("EX_DZERO", str(c["dzero"])), ("EX_DUO", str(int(bool(c["duo"])))), ("EX_SFPSEM", str(c["sfpsem"])),
        ("EX_GRP", str(c["grp"] if c["grp"] > 1 else 0)), ("EX_ACTUNROLL", str(c["actunroll"])),
    ]  # fmt: skip
    sems, reader_rt, writer_rt = [], ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    grp = c["grp"] if c["grp"] > 1 else 0
    if grp:
        assert c["dnw"] and not c["duo"] and not c["jrot"] and not c["diag"], "grp: dnw 1, duo / jrot / diag 0"
        assert (ht // nb) % c["wbuf"] == 0, "grp: blocks per unit a multiple of wbuf (same CB slots on all cores)"
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(8)]
    if c["duo"]:
        # a39 DUO: core me = x * grid.y + y pairs with me ^ 1 (the same column when grid.y is even); 0 / 1 gate / up,
        # 2 / 3 down: the partner's slot free / its half landed. Both cores of a pair run the same units in the same
        # block order (no jrot / scatter; the writer reads the down weights)
        assert c["dnw"] and not c["jrot"] and not c["scatter"] and not c["diag"], "duo: dnw 1, jrot / scatter / diag 0"
        assert (nb * dt) % 2 == 0
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)]
        for me in range(ncores):
            cx, cy = divmod(me, grid.y)
            pm = me ^ 1
            if pm >= ncores:  # odd core count: the last core has no partner (and no units)
                pm = me
            p = device.worker_core_from_logical_core(ttnn.CoreCoord(pm // grid.y, pm % grid.y))
            reader_rt[cx][cy] = [p.x, p.y]
            writer_rt[cx][cy] = [p.x, p.y]
    if c["scatter"]:
        import math

        s = next(m for m in range(int(ncores * 0.381), ncores) if math.gcd(m, ncores) == 1)
        defines += [("EX_SCATTER", str(s)), ("EX_SCATTER_INV", str(pow(s, -1, ncores)))]
    else:
        defines += [("EX_SCATTER", "0")]

    def cb(index, pages, dtype, page):
        return ttnn.CBDescriptor(
            total_size=pages * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
        )

    def rounded(nbytes):
        return (nbytes + 63) // 64 * 64

    gu_tiles, dn_tiles = dt * 2 * nb, nb * dt
    cbs = [
        cb(CB_XRM, xrows * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_GU, c["wbuf"] * gu_tiles, wdt, w_tile),
        cb(CB_DN, c["wbuf"] * dn_tiles, wdt, w_tile),
        cb(CB_X, mt_max * dt, ttnn.bfloat16, BF16_TILE),
        cb(CB_H, (2 if il else 1) * mt_max * nb, ttnn.bfloat16, BF16_TILE),
        cb(CB_PART, mt_max * dt, ttnn.float32, F32_TILE),
        cb(CB_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        # + 2 words: the reader's stamps; GRP: + per unit (2 + grp) group words + the deal's pieces (scratch)
        cb(CB_PLAN, 1, ttnn.uint32, rounded(4 * (1 + 4 * plan_cap + 2 + (plan_cap * (2 + grp) + groups + ncores + 8
                                                                           if grp else 0)))),  # fmt: skip
        cb(CB_CNT, 1, ttnn.uint32, rounded(4 * groups)),
        cb(CB_IDX, 1, ttnn.uint32, rounded(4 * mt_max * TILE + 128)),
    ]
    if stamp is not None:
        cbs.append(cb(CB_STAMP, 1, ttnn.uint32, 4 * STAMP_WORDS))
    acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
    reader_ct = [CB_XRM, CB_GU, CB_DN, CB_PLAN, CB_CNT, CB_IDX] + acc(x_rm) + acc(x_row_index) + acc(counts)
    reader_ct += acc(gu) + acc(dn)
    writer_ct = [CB_OUT, CB_PLAN, CB_STAMP, CB_DN] + acc(dn) + acc(y) + (acc(stamp) if stamp is not None else [])
    compute_ct = [CB_XRM, CB_GU, CB_DN, CB_X, CB_H, CB_PART, CB_OUT, CB_PLAN]
    compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CB_PART] = ttnn.UnpackToDestMode.UnpackToDestFp32  # fp32 partials straight to dest (no tf32 srcA)
    compute_cfg.unpack_to_dest_mode = modes
    kernels = [
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_experts.cpp"), core_ranges=cores,
                              compile_time_args=reader_ct, runtime_args=reader_rt,
                              common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=defines),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_experts.cpp"), core_ranges=cores,
                              compile_time_args=writer_ct, runtime_args=writer_rt,
                              common_runtime_args=[0] * 3,
                              config=ttnn.WriterConfigDescriptor(), defines=defines),
        ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_experts.cpp"), core_ranges=cores,
                              compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(), config=compute_cfg,
                              defines=defines),
    ]  # fmt: skip
    phash = zlib.crc32(repr(("magi2_experts",) + key[1:]).encode()) | (0x6D686322 << 32)
    _PROGRAMS[key] = (kernels, cbs, phash, sems)
    return _PROGRAMS[key]


_POISON_L1 = {}  # device id -> CB bytes that fit


def poison_dest(device, dest: bool = True, l1: bool = False) -> None:
    """Test only (a35): every core's dest register file left full of NaN (mhc_kernels/compute_dest_poison.cpp), as
    after a kernel that does not clear it, and / or (l1) the core's L1 from the CB base up (as far as a CB fits) filled
    with NaN bits (reader_l1_poison.cpp), as unwritten L1 after earlier kernels may be; the next kernel on each core
    starts with that dest / L1."""
    grid = device.compute_with_storage_grid_size()
    cores = _all_cores(grid)
    t, t2 = _u32(device, [32, 32]), _u32(device, [32, 32])  # generic_op wants an input and an output
    sizes = [_POISON_L1[id(device)]] if id(device) in _POISON_L1 else [s * 1024 for s in (1400, 1300, 1200, 1100,
                                                                                            1000, 900, 800, 600)]
    for size in sizes if l1 else [F32_TILE]:
        cbs = [ttnn.CBDescriptor(total_size=size, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=size)])]  # fmt: skip
        kernels = []
        if dest:
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=os.path.join(KERNEL_DIR, "compute_dest_poison.cpp"), core_ranges=cores,
                compile_time_args=[0], runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)))  # fmt: skip
        if l1:
            kernels.append(ttnn.KernelDescriptor(
                kernel_source=os.path.join(KERNEL_DIR, "reader_l1_poison.cpp"), core_ranges=cores,
                compile_time_args=[0, size // 4], runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.ReaderConfigDescriptor()))  # fmt: skip
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        program.custom_program_hash = (0x6D686399 << 32) | (size << 2) | (int(dest) << 1) | int(l1)
        try:
            ttnn.generic_op([t, t2], program)
        except Exception:  # noqa: BLE001  CB too large for this device's free L1: try a smaller one
            if size == sizes[-1]:
                raise
            continue
        if l1:
            _POISON_L1[id(device)] = size
        break
    ttnn.deallocate(t)
    ttnn.deallocate(t2)
