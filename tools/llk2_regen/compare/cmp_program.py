# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Op-level program builder: one compute kernel + the harness's generic tile streamers, run through
ttnn.generic_op on identical device inputs.

Usage: imported by compare.py and timing.py (needs ttnn).

Compute kernel contract (what a 1.0 or 2.0 op kernel under test sees):
- inputs in CBs c_0..c_3 (in spec order), output in c_16, interleaved DRAM tensors in TILE layout;
- per-core runtime args and the same values as named compile-time args (every core gets the same amount of work,
  so the named args are uniform), per pattern:
    eltwise:    rt [num_blocks, block]          named {num_blocks, block, num_tiles}
                inputs stream `block` tiles per step (8, 4, 2 or 1; or the first streamed input's "block", e.g. a
                tilize test's tile-row width); an input with "role": "tile" (one 32x32 tile, e.g. a scaler)
                is preloaded once on every core and never popped by the reader.
    matmul:     rt [Mt, Kt, Nt]                 named {Mt, Kt, Nt}
                in0 = A [.., M, K] streams one row of Kt tiles per step (Mt steps); in1 = B [.., K, N] is preloaded
                as the whole Kt x Nt block (row-major, tile (k, n) at index k*Nt + n); out row-major Mt x Nt.
    reduce_row: rt [Ht, Wt]                     named {Ht, Wt}   in0 [.., H, W] streams one row of Wt tiles per
                step; out [.., H, 32] (column 0 valid); in1 = scaler tile (role "tile"); an input with role "row"
                ([.., H, 32], e.g. a running max to start from) streams one tile per step.
    matmul_block: rt [Knb, Mb, Kb, Nb, sub_h, sub_w]   named the same   (pattern_args {Mb, Nb, Kb, sub_h, sub_w};
                in0 = A [M, K], in1 = B [K, N], 2-D) minimal_matmul's blocking: a core owns one Mb x Nb output
                block; per step (Knb = Kt / Kb steps) in0 gets its Mb x Kb block and in1 its Kb x Nb block, both
                row-major; the out CB holds the whole Mb x Nb block (pushed once, row-major).
    reduce_col: rt [Wt, Ht]                     named {Wt, Ht}   in0 streams one column of Ht tiles per step;
                out [.., 32, W] (row 0 valid); in1 = scaler tile (role "tile").
    untilize:   rt [num_blocks, block]          named {num_blocks, block, num_tiles}
                in0 [.., H, W] streams one tile row (block = W/32 tiles) per step, num_blocks tile rows per core;
                the kernel writes each tile row as 32 row-major rows (block pages) to c_16; the host reads the
                output pages back as rows (rows_from_pages), so the result compares with in0 directly.
    row_stats:  rt [Ht, Wt]                     named {Ht, Wt, out_tiles}
                (pattern_args {out_tiles} default 2, {valid_rows} default 32)
                in0 [.., H, W] streams one row of Wt tiles per step; out [.., H, 32 * out_tiles], out_tiles tiles per
                tile row (e.g. Welford's mean and variance tiles), rows 0 .. valid_rows - 1 of each tile valid (the
                rest is whatever Dest held); every other input is preloaded whole (all its tiles, the same on every
                core, never popped): tables, initial states.
- the caller adds its own compile_args, named_compile_args and defines; the compute config comes from the side; a side
  "compute_rt" list replaces the compute runtime args (ints or plan named-arg names; a real op kernel's own layout).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import ttnn

from cmp_inputs import TILE_BYTES, canon_dtype

HERE = Path(__file__).resolve().parent
READER = str(HERE / "kernels" / "dataflow" / "tile_reader.cpp")
WRITER = str(HERE / "kernels" / "dataflow" / "tile_writer.cpp")
L1_BUDGET = 1_300_000  # bytes of CBs per core we allow (Blackhole L1 is 1.5 MB, minus firmware and kernels)
MAX_IN = 4
OUT_CB = 16

TT_DTYPES = {
    "bfloat16": "bfloat16",
    "bfloat8_b": "bfloat8_b",
    "bfloat4_b": "bfloat4_b",
    "float32": "float32",
    "uint32": "uint32",
    "int32": "int32",
    "uint16": "uint16",
    "uint8": "uint8",
}


def tt_dtype(name: str):
    return getattr(ttnn, TT_DTYPES[canon_dtype(name)])


@dataclass
class Window:
    start: int
    nrows: int
    ncols: int
    row_stride: int
    nbatch: int = 1
    batch_stride: int = 0
    col_major: int = 0
    per_step: int = 0  # 0 = preload

    def total(self) -> int:
        return self.nrows * self.ncols * self.nbatch

    def words(self) -> list[int]:
        return [
            self.start,
            self.nrows,
            self.ncols,
            self.row_stride,
            self.nbatch,
            self.batch_stride,
            self.col_major,
            self.per_step,
        ]


@dataclass
class Plan:
    pattern: str
    out_shape: list[int]
    out_valid: tuple  # slices into the output
    n_cores: int
    steps: int
    in_windows: list[list[Window]]  # [core][input]
    out_windows: list[Window]  # [core]
    compute_rt: list[int]  # same on every core
    named: dict
    in_cb_tiles: list[int]
    out_cb_tiles: int
    info: dict = field(default_factory=dict)


def _tiles(shape) -> tuple[int, int, int]:
    *lead, h, w = shape
    if h % 32 or w % 32:
        raise ValueError(f"shape {shape}: H and W must be multiples of 32 (the harness compares unpadded tiles)")
    return int(math.prod(lead)) if lead else 1, h // 32, w // 32


def _split(units: int, max_cores: int) -> int:
    """Largest core count <= max_cores that divides the work evenly."""
    for n in range(min(units, max_cores), 0, -1):
        if units % n == 0:
            return n
    return 1


def _block(count: int, limit: int) -> int:
    for b in (8, 4, 2, 1):
        if b <= limit and count % b == 0:
            return b
    return 1


def plan_eltwise(in_specs: list[dict], max_cores: int, dest_tiles: int) -> Plan:
    streamed = [i for i, s in enumerate(in_specs) if s.get("role") != "tile"]
    if not streamed:
        raise ValueError("eltwise: need at least one streamed input")
    shape = list(in_specs[streamed[0]]["shape"])
    for i in streamed:
        if list(in_specs[i]["shape"]) != shape:
            raise ValueError(f"eltwise: input {i} shape {in_specs[i]['shape']} != {shape} (no broadcast)")
    b, ht, wt = _tiles(shape)
    total = b * ht * wt
    n = _split(total, max_cores)
    per = total // n
    blk = _block(per, dest_tiles)
    forced = in_specs[streamed[0]].get("block")  # a block of whole tile rows (tilize: one row-major tile row)
    if forced:
        if per % forced:
            raise ValueError(f"eltwise: block {forced} does not divide {per} tiles per core")
        blk = int(forced)
    wins, outs = [], []
    for c in range(n):
        row = []
        for i, s in enumerate(in_specs):
            if s.get("role") == "tile":
                row.append(Window(0, 1, 1, 1, per_step=0))
            else:
                row.append(Window(c * per, 1, per, per, per_step=blk))
        wins.append(row)
        outs.append(Window(c * per, 1, per, per))
    cb = [1 if s.get("role") == "tile" else 2 * blk for s in in_specs]
    return Plan(
        "eltwise",
        shape,
        (Ellipsis,),
        n,
        per // blk,
        wins,
        outs,
        [per // blk, blk],
        {"num_blocks": per // blk, "block": blk, "num_tiles": per},
        cb,
        2 * blk,
        {"tiles_per_core": per, "block": blk},
    )


def plan_matmul(in_specs: list[dict], max_cores: int, in_bytes: list[int]) -> Plan:
    if len(in_specs) != 2:
        raise ValueError("matmul: exactly two inputs (A, B)")
    sa, sb = list(in_specs[0]["shape"]), list(in_specs[1]["shape"])
    ba, mt, kt = _tiles(sa)
    bb, kt2, nt = _tiles(sb)
    if kt != kt2:
        raise ValueError(f"matmul: K mismatch {sa} x {sb}")
    if bb not in (1, ba):
        raise ValueError(f"matmul: B batch {bb} must be 1 or equal A batch {ba}")
    # N block: largest divisor of Nt whose preloaded B block fits in about 60% of the budget
    nb = nt
    while nb > 1 and (kt * nb * in_bytes[1] > 0.6 * L1_BUDGET or nt % nb):
        nb -= 1
    if kt * nb * in_bytes[1] > 0.6 * L1_BUDGET:
        raise ValueError(f"matmul: K={sa[-1]} too large for a preloaded B column block")
    # M block: smallest divisor of Mt such that the block count fits the cores
    n_blocks_n = nt // nb
    mb = mt
    for cand in range(1, mt + 1):
        if mt % cand == 0 and ba * (mt // cand) * n_blocks_n <= max_cores:
            mb = cand
            break
    n = ba * (mt // mb) * n_blocks_n
    if n > max_cores:
        raise ValueError(f"matmul: {n} blocks > {max_cores} cores; use a smaller shape")
    wins, outs = [], []
    for b in range(ba):
        for mi in range(mt // mb):
            for ni in range(n_blocks_n):
                m0, n0 = mi * mb, ni * nb
                a_win = Window(b * mt * kt + m0 * kt, mb, kt, kt, per_step=kt)
                b_base = (b if bb > 1 else 0) * kt * nt
                b_win = Window(b_base + n0, kt, nb, nt, per_step=0)
                wins.append([a_win, b_win])
                outs.append(Window(b * mt * nt + m0 * nt + n0, mb, nb, nt))
    out_shape = sa[:-1] + [sb[-1]]
    return Plan(
        "matmul",
        out_shape,
        (Ellipsis,),
        n,
        mb,
        wins,
        outs,
        [mb, kt, nb],
        {"Mt": mb, "Kt": kt, "Nt": nb},
        [2 * kt, kt * nb],
        2,
        {"block_Mt": mb, "block_Nt": nb, "Kt": kt, "batch": ba},
    )


def plan_matmul_block(in_specs: list[dict], max_cores: int, args: dict) -> Plan:
    if len(in_specs) != 2:
        raise ValueError("matmul_block: exactly two inputs (A, B)")
    sa, sb = list(in_specs[0]["shape"]), list(in_specs[1]["shape"])
    if len(sa) != 2 or len(sb) != 2:
        raise ValueError("matmul_block: 2-D inputs")
    _, mt, kt = _tiles(sa)
    _, kt2, nt = _tiles(sb)
    mb, nb, kb, sh, sw = (int(args[k]) for k in ("Mb", "Nb", "Kb", "sub_h", "sub_w"))
    if kt != kt2 or mt % mb or nt % nb or kt % kb or mb % sh or nb % sw:
        raise ValueError(f"matmul_block: {sa} x {sb} does not split into blocks {args}")
    knb = kt // kb
    n = (mt // mb) * (nt // nb)
    if n > max_cores:
        raise ValueError(f"matmul_block: {n} blocks > {max_cores} cores")
    wins, outs = [], []
    for mi in range(mt // mb):
        for ni in range(nt // nb):
            m0, n0 = mi * mb, ni * nb
            a_win = Window(m0 * kt, mb, kb, kt, nbatch=knb, batch_stride=kb, per_step=mb * kb)
            b_win = Window(n0, kb, nb, nt, nbatch=knb, batch_stride=kb * nt, per_step=kb * nb)
            wins.append([a_win, b_win])
            outs.append(Window(m0 * nt + n0, mb, nb, nt))
    rt = [knb, mb, kb, nb, sh, sw]
    return Plan(
        "matmul_block",
        [sa[0], sb[1]],
        (Ellipsis,),
        n,
        knb,
        wins,
        outs,
        rt,
        dict(zip(("Knb", "Mb", "Kb", "Nb", "sub_h", "sub_w"), rt)),
        [2 * mb * kb, 2 * kb * nb],
        mb * nb,
        {"Knb": knb, "blocks": n},
    )


def plan_reduce(in_specs: list[dict], max_cores: int, dim: str) -> Plan:
    shape = list(in_specs[0]["shape"])
    b, ht, wt = _tiles(shape)
    extra = in_specs[1:]
    if any(s.get("role") not in ("tile", "row") or (s.get("role") == "row" and dim != "row") for s in extra):
        raise ValueError("reduce: inputs after the first must have role 'tile' (scaler) or, for reduce_row, 'row'")
    wins, outs = [], []
    if dim == "row":
        units = b * ht
        n = _split(units, max_cores)
        per = units // n
        for c in range(n):
            wins.append(
                [Window(c * per * wt, per, wt, wt, per_step=wt)]
                + [
                    Window(c * per, 1, per, per, per_step=1) if s.get("role") == "row" else Window(0, 1, 1, 1)
                    for s in extra
                ]
            )
            outs.append(Window(c * per, 1, per, per))
        out_shape = shape[:-1] + [32]
        return Plan(
            "reduce_row",
            out_shape,
            (Ellipsis, slice(None), slice(0, 1)),
            n,
            per,
            wins,
            outs,
            [per, wt],
            {"Ht": per, "Wt": wt},
            [2 * wt] + [4 if s.get("role") == "row" else 1 for s in extra],
            2,
            {"rows_per_core": per},
        )
    # col: units are (batch, column); a core takes `per` consecutive columns of one batch
    n = _split(b * wt, max_cores)
    per = (b * wt) // n
    if wt % per:
        raise ValueError("reduce_col: split crosses batches; pick a shape whose W tiles divide evenly")
    for c in range(n):
        u0 = c * per
        bi, w0 = divmod(u0, wt)
        wins.append(
            [Window(bi * ht * wt + w0, ht, per, wt, col_major=1, per_step=ht)] + [Window(0, 1, 1, 1) for _ in extra]
        )
        outs.append(Window(bi * wt + w0, 1, per, wt))
    out_shape = shape[:-2] + [32, shape[-1]]
    return Plan(
        "reduce_col",
        out_shape,
        (Ellipsis, slice(0, 1), slice(None)),
        n,
        per,
        wins,
        outs,
        [per, ht],
        {"Wt": per, "Ht": ht},
        [2 * ht] + [1] * len(extra),
        2,
        {"cols_per_core": per},
    )


def plan_untilize(in_specs: list[dict], max_cores: int) -> Plan:
    if len(in_specs) != 1:
        raise ValueError("untilize: one input")
    shape = list(in_specs[0]["shape"])
    b, ht, wt = _tiles(shape)
    n = _split(b * ht, max_cores)
    per = (b * ht) // n
    wins = [[Window(c * per * wt, per, wt, wt, per_step=wt)] for c in range(n)]
    outs = [Window(c * per * wt, per, wt, wt) for c in range(n)]
    return Plan(
        "untilize",
        shape,
        (Ellipsis,),
        n,
        per,
        wins,
        outs,
        [per, wt],
        {"num_blocks": per, "block": wt, "num_tiles": per * wt},
        [2 * wt],
        2 * wt,
        {"rows_per_core": per, "block": wt},
    )


def rows_from_pages(t: torch.Tensor) -> torch.Tensor:
    """An untilize output read back as a TILE tensor: each tile row's pages hold 32 row-major rows. Undo the tile
    view (faces of 16x16, row-major inside) to get those rows."""
    *lead, h, w = t.shape
    ht, wt = h // 32, w // 32
    x = t.reshape(-1, ht, 2, 16, wt, 2, 16).permute(0, 1, 4, 2, 5, 3, 6)  # [., tile row, tile, fy, fx, r, c]
    return x.reshape(*lead, h, w)


def plan_row_stats(in_specs: list[dict], max_cores: int, args: dict) -> Plan:
    shape = list(in_specs[0]["shape"])
    b, ht, wt = _tiles(shape)
    k = int(args.get("out_tiles", 2))
    vr = int(args.get("valid_rows", 32))
    extra = [_tiles(list(s["shape"])) for s in in_specs[1:]]
    units = b * ht
    n = _split(units, max_cores)
    per = units // n
    wins, outs = [], []
    for c in range(n):
        pre = [Window(0, 1, eb * eh * ew, eb * eh * ew) for eb, eh, ew in extra]
        wins.append([Window(c * per * wt, per, wt, wt, per_step=wt)] + pre)
        outs.append(Window(c * per * k, 1, per * k, per * k))
    return Plan(
        "row_stats",
        shape[:-1] + [32 * k],
        (Ellipsis,) if vr == 32 else (Ellipsis, [h for h in range(shape[-2]) if h % 32 < vr], slice(None)),
        n,
        per,
        wins,
        outs,
        [per, wt],
        {"Ht": per, "Wt": wt, "out_tiles": k},
        [2 * wt] + [eb * eh * ew for eb, eh, ew in extra],
        2 * k,
        {"rows_per_core": per},
    )


def make_plan(
    pattern: str, in_specs: list[dict], out_dtype: str, max_cores: int, fp32_dest: bool, args: dict | None = None
) -> Plan:
    if len(in_specs) > MAX_IN:
        raise ValueError(f"at most {MAX_IN} inputs")
    in_bytes = [TILE_BYTES[canon_dtype(s.get("dtype", "bfloat16"))] for s in in_specs]
    dest_tiles = 4 if fp32_dest else 8
    if pattern == "eltwise":
        plan = plan_eltwise(in_specs, max_cores, dest_tiles)
    elif pattern == "matmul":
        plan = plan_matmul(in_specs, max_cores, in_bytes)
    elif pattern == "matmul_block":
        plan = plan_matmul_block(in_specs, max_cores, args or {})
    elif pattern in ("reduce_row", "reduce_col"):
        plan = plan_reduce(in_specs, max_cores, pattern.split("_")[1])
    elif pattern == "untilize":
        plan = plan_untilize(in_specs, max_cores)
    elif pattern == "row_stats":
        plan = plan_row_stats(in_specs, max_cores, args or {})
    else:
        raise ValueError(
            f"unknown pattern {pattern!r}: eltwise, matmul, matmul_block, reduce_row, reduce_col, untilize, row_stats"
        )
    l1 = sum(t * b for t, b in zip(plan.in_cb_tiles, in_bytes)) + plan.out_cb_tiles * TILE_BYTES[canon_dtype(out_dtype)]
    if l1 > L1_BUDGET:
        raise ValueError(f"{pattern}: CBs need {l1} B per core > {L1_BUDGET}; use a smaller shape or more cores")
    plan.info["l1_cb_bytes"] = l1
    return plan


def core_list(device, n: int) -> list[tuple[int, int]]:
    g = device.compute_with_storage_grid_size()
    cores = [(x, y) for y in range(g.y) for x in range(g.x)]
    return cores[:n]


def max_cores(device) -> int:
    g = device.compute_with_storage_grid_size()
    return g.x * g.y


def core_range_set(cores: list[tuple[int, int]]):
    ranges, by_row = [], {}
    for x, y in cores:
        by_row.setdefault(y, []).append(x)
    for y, xs in sorted(by_row.items()):
        xs.sort()
        s = p = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == p + 1:
                p = x
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(s, y), ttnn.CoreCoord(p, y)))
            if x is not None:
                s = p = x
    return ttnn.CoreRangeSet(ranges)


def to_device(host: torch.Tensor, dtype: str, device):
    return ttnn.from_torch(
        host, dtype=tt_dtype(dtype), layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def compute_config(side: dict):
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = getattr(ttnn.MathFidelity, side.get("math_fidelity", "HiFi4"))
    cfg.fp32_dest_acc_en = bool(side.get("fp32_dest_acc_en", False))
    cfg.math_approx_mode = bool(side.get("math_approx_mode", False))
    cfg.dst_full_sync_en = bool(side.get("dst_full_sync_en", False))
    cfg.bfp8_pack_precise = bool(side.get("bfp8_pack_precise", False))
    utd = side.get("unpack_to_dest_mode", "Default")
    if utd not in (None, "Default"):
        enum = (
            ttnn.UnpackToDestMode
            if hasattr(ttnn, "UnpackToDestMode")
            else ttnn._ttnn.program_descriptor.UnpackToDestMode
        )
        modes = list(cfg.unpack_to_dest_mode) or [enum.Default] * 64
        items = utd.items() if isinstance(utd, dict) else enumerate(utd)
        for cb, mode in items:
            modes[int(cb)] = getattr(enum, mode)
        cfg.unpack_to_dest_mode = type(cfg.unpack_to_dest_mode)(modes)
    return cfg


def resolve_kernel(path: str, tt_root: str | None) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    # cwd, then the tt-metal tree this harness lives in, then TT_METAL_HOME
    for base in [Path.cwd(), HERE.parents[2]] + ([Path(tt_root)] if tt_root else []):
        if (base / p).exists():
            return str((base / p).resolve())
    return path  # let tt-metal resolve it (TT_METAL_KERNEL_PATH / root dir)


def compute_rt_args(plan: Plan, side: dict) -> list[int]:
    """The compute kernel's per-core runtime args: the pattern's, or the side's "compute_rt" list when given (for a
    real op kernel with its own runtime-arg layout). Its entries are integers or names of the plan's named args
    (num_blocks, block, num_tiles, ...), e.g. line_reduction's [1, 0, "num_tiles", 0, 1]."""
    rt = side.get("compute_rt")
    if rt is None:
        return list(plan.compute_rt)
    return [int(plan.named[v]) if isinstance(v, str) else int(v) for v in rt]


def build_program(plan: Plan, ins: list, out, side: dict, tt_root: str | None):
    cores = core_list(out.device(), plan.n_cores)
    crs = core_range_set(cores)
    cbs = []
    for i, (t, ntiles) in enumerate(zip(ins, plan.in_cb_tiles)):
        page = TILE_BYTES[canon_dtype(side["_in_dtypes"][i])]
        fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=t.dtype, page_size=page)
        cbs.append(ttnn.CBDescriptor(total_size=ntiles * page, core_ranges=crs, format_descriptors=[fmt]))
    opage = TILE_BYTES[canon_dtype(side["_out_dtype"])]
    ofmt = ttnn.CBFormatDescriptor(buffer_index=OUT_CB, data_format=out.dtype, page_size=opage)
    cbs.append(ttnn.CBDescriptor(total_size=plan.out_cb_tiles * opage, core_ranges=crs, format_descriptors=[ofmt]))

    reader_ct = [len(ins)]
    for i in range(MAX_IN):
        reader_ct.extend(ttnn.TensorAccessorArgs(ins[i] if i < len(ins) else ins[0]).get_compile_time_args())
    writer_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (x, y), wins, ow in zip(cores, plan.in_windows, plan.out_windows):
        args = [plan.steps]
        for t, w in zip(ins, wins):
            args += [t.buffer_address()] + w.words()
        rd[x][y] = args
        wr[x][y] = [out.buffer_address()] + ow.words()[:7]
        cp[x][y] = compute_rt_args(plan, side)

    reader = ttnn.KernelDescriptor(
        kernel_source=READER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=reader_ct,
        runtime_args=rd,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=WRITER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=writer_ct,
        runtime_args=wr,
        config=ttnn.WriterConfigDescriptor(),
    )
    named = {**plan.named, **{k: int(v) for k, v in (side.get("named_compile_args") or {}).items()}}
    defines = [(str(k), str(v)) for k, v in (side.get("defines") or {}).items() if v is not None]
    compute = ttnn.KernelDescriptor(
        kernel_source=resolve_kernel(side["kernel"], tt_root),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[int(v) for v in side.get("compile_args") or []],
        named_compile_time_args=list(named.items()),
        defines=defines,
        runtime_args=cp,
        config=compute_config(side),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def allocate_output(plan: Plan, out_dtype: str, device):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(plan.out_shape), tt_dtype(out_dtype), ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )


def launch(plan: Plan, ins: list, side: dict, out_dtype: str, device, tt_root: str | None):
    """Enqueue the side's program on fresh output memory; returns the output device tensor."""
    out = allocate_output(plan, out_dtype, device)
    prog = build_program(plan, ins, out, side, tt_root)
    return ttnn.generic_op(list(ins) + [out], prog)


def run_side(plan: Plan, ins: list, side: dict, out_dtype: str, device, tt_root: str | None) -> torch.Tensor:
    res = launch(plan, ins, side, out_dtype, device, tt_root)
    out = ttnn.to_torch(res)
    return rows_from_pages(out) if plan.pattern == "untilize" else out
