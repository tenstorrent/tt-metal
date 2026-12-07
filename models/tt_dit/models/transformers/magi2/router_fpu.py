# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a60: MAGI-2 router logits x . g (x bf16 [1, H, R, d], gate fp32 [H, d, E]) on the matrix unit at fp32 accuracy.

Why plain split-bf16 matmuls are not fp32 (test_moe_router_matmul_precision, error ~1.5e-4 of sum |x g|): the matrix
unit sums each lane of 8 consecutive k (MVMUL lanes k 0-7, 8-15) after aligning every product to the lane's largest
exponent sum and keeps only 10 fractional bits of it (Wormhole ISA doc, MatrixUnitArithmetic); only the lane sums'
adds into the fp32 dest round at 23 bits. LoFi multiplies 5 bits of SrcA (in1) by 7 bits of SrcB (in0).

Block fixed point makes every lane exact: x is split into bf16 pieces on per-row grids of `wx` bits (|piece| <=
2^(wx-1) grid steps), the gate into pieces on per-(k group, expert) grids of `wg` bits, wx + wg <= 12, wx <= 7, wg <= 5.
A product of pieces is then a multiple of Gx * Gg and the lane's largest exponent sum is at most log2(Gx Gg) + wx + wg
- 2 <= log2(Gx Gg) + 10, so no product loses a bit in its lane. The logits are the sum over piece pairs (i, j) with
wx i + wg j <= depth (smaller pairs are below fp32's resolution), all in one LoFi matmul over the pairs' K blocks with
fp32 dest accumulation: only the fp32 summation order differs from the reference.

x pieces on device: P = 2^floor(log2 max_k |x|) per row (exponent bits of the row max), K_0 = 1.5 * 2^23 * G_0 with
G_0 = P * 2^(2 - wx); piece_i = (r_i + K_i) - K_i rounds r_i to the grid G_i = G_0 * 2^(-wx i) (fp32 adds), r_{i+1} =
r_i - piece_i exactly. Gate pieces once on the host (float64, exact)."""

from __future__ import annotations

import os

import torch
from loguru import logger

import ttnn

# Default on (a60, lossless: only the fp32 summation order differs). 160 W full-size CFG step 2.1765 -> 2.0632 s
# same job (255189, alternated x3); real activations (pipeline, 393k head-token rows) max error vs fp64 7.0e-8 - 1.0e-7
# of sum |x g| vs the SFPU kernel's 1.1e-7 - 1.45e-7, top-6 vs fp64 changed 0 / 0; pipeline CLIP 33.20, frames clean.
# MAGI2_ROUTER_FPU=0: the exact SFPU kernel (router_kernel.py).
FPU = {
    "on": os.environ.get("MAGI2_ROUTER_FPU", "1") == "1",
    "wx": int(os.environ.get("MAGI2_ROUTER_FPU_WX", "7")),
    "wg": int(os.environ.get("MAGI2_ROUTER_FPU_WG", "5")),
    # 30 (19 pairs): error vs fp64 max 6.7e-8 / mean 4.7e-9 of sum |x g| (SFPU kernel 3.4e-7 / 1.0e-8), job 255173;
    # 26 (15 pairs): 5.0e-7 / 1.6e-8 (x truncation)
    "depth": int(os.environ.get("MAGI2_ROUTER_FPU_DEPTH", "30")),
    "group": int(os.environ.get("MAGI2_ROUTER_FPU_GROUP", "8")),
}

_GATE: dict = {}  # (id(gate), wx, wg, depth, group) -> (gate, pieces-concat tensor)


def pairs(wx: int, wg: int, depth: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(depth // wx + 1) for j in range(depth // wg + 1) if wx * i + wg * j <= depth]


def split_gate_host(g: torch.Tensor, wg: int, n: int, group: int) -> list[torch.Tensor]:
    """g [H, d, E] -> n float64 pieces (each exactly bf16) on per-(head, k group, expert) grids of wg bits."""
    h, d, e = g.shape
    r = g.double().reshape(h, d // group, group, e)
    m = r.abs().amax(2, keepdim=True)
    _, ex = torch.frexp(m)  # m = f * 2^ex, f in [0.5, 1): P = 2^(ex - 1)
    p = torch.where(m > 0, torch.ldexp(torch.ones_like(m), ex - 1), torch.zeros_like(m))
    pieces = []
    for j in range(n):
        gj = p * 2.0 ** (2 - wg - wg * j)
        safe = torch.where(gj > 0, gj, torch.ones_like(gj))
        q = torch.where(gj > 0, torch.round(r / safe) * safe, torch.zeros_like(r))
        pieces.append(q.reshape(h, d, e))
        r = r - q
    return pieces


def gate_cat(gate: ttnn.Tensor, wx: int, wg: int, depth: int, group: int) -> ttnn.Tensor:
    """The gate pieces stacked along K in pair order: [1, H, P * d, E] bf16 (per device; made once per gate tensor)."""
    key = (id(gate), wx, wg, depth, group)
    hit = _GATE.get(key)
    if hit is not None and hit[0] is gate:
        return hit[1]
    mesh = gate.device()
    prs = order(pairs(wx, wg, depth), wx, wg)
    n = max(j for _, j in prs) + 1
    parts = []
    for t in ttnn.get_device_tensors(gate):
        g = ttnn.to_torch(t).float()
        g = g.reshape(-1, g.shape[-2], g.shape[-1])
        pc = split_gate_host(g, wg, n, group)
        for q in pc:
            assert torch.equal(q.bfloat16().double(), q), "gate piece not exact in bf16"
        parts.append(torch.cat([pc[j] for _, j in prs], dim=1).unsqueeze(0).bfloat16())  # [1, H, P d, E]
    full = torch.cat(parts, dim=0)
    gc = ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
    _GATE[key] = (gate, gc)
    return gc


def split_x(x_heads: ttnn.Tensor, wx: int, n: int, fp32: bool = False) -> list[ttnn.Tensor]:
    """x [1, H, R, d] bf16 -> n bf16 pieces on per-row grids of wx bits (fp32=True: fp32 pieces, for checks)."""
    xf = ttnn.typecast(x_heads, ttnn.float32)
    m = ttnn.max(ttnn.abs(xf), dim=-1, keepdim=True)  # [1, H, R, 1]
    bits = ttnn.bitwise_and(ttnn.bitcast(m, ttnn.int32), 0x7F800000)
    p = ttnn.bitcast(bits, ttnn.float32)  # 2^floor(log2 m) (0 for zero rows)
    k = ttnn.multiply(p, 1.5 * 2.0 ** (25 - wx))
    r, out = xf, []
    for i in range(n):
        if i:
            k = ttnn.multiply(k, 2.0 ** (-wx))
        q = ttnn.subtract(ttnn.add(r, k), k)
        if i + 1 < n:
            r = ttnn.subtract(r, q)
        out.append(q if fp32 else ttnn.typecast(q, ttnn.bfloat16))
    return out


# MAGI2_ROUTER_CMP=<n>: on n router calls (every MAGI2_ROUTER_CMP_STRIDE-th, default 97) compare the SFPU kernel's and
# the FPU route's logits with fp64 on the host for every 4th device (real activations); logged as "ROUTER CMP".
RCMP = {"n": int(os.environ.get("MAGI2_ROUTER_CMP", "0")), "stride": int(os.environ.get("MAGI2_ROUTER_CMP_STRIDE", "97")),
        "calls": 0, "done": 0, "acc": []}  # fmt: skip


def maybe_compare(moe, x_heads: ttnn.Tensor) -> None:
    if not RCMP["n"]:
        return
    RCMP["calls"] += 1
    if (RCMP["calls"] - 1) % RCMP["stride"] or RCMP["done"] >= RCMP["n"]:
        return
    RCMP["done"] += 1
    on = FPU["on"]
    FPU["on"] = False
    try:
        kern = moe.router_logits(x_heads)
    finally:
        FPU["on"] = on
    fpu = router_logits_fpu(x_heads, moe.gate.data)
    xs, ks, fs = (ttnn.get_device_tensors(t) for t in (x_heads, kern, fpu))
    gs, bs = ttnn.get_device_tensors(moe.gate.data), ttnn.get_device_tensors(moe.expert_bias.data)
    tot = {"rows": 0, "kernel_changed": 0, "fpu_changed": 0, "fpu_vs_kernel_changed": 0, "kernel_max_rel": 0.0,
           "fpu_max_rel": 0.0, "kernel_max_ulp": 0.0, "fpu_max_ulp": 0.0, "kernel_sum_rel": 0.0, "fpu_sum_rel": 0.0,
           "n": 0}  # fmt: skip
    for dv in range(0, len(xs), 4):
        x = ttnn.to_torch(xs[dv]).double()[0]  # [h, R, d]
        g = ttnn.to_torch(gs[dv]).double().reshape(x.shape[0], x.shape[-1], -1)
        b = ttnn.to_torch(bs[dv]).double().reshape(x.shape[0], 1, -1)
        live = x.abs().amax(-1) > 0  # [h, R] (padding rows are zero)
        ref = torch.einsum("hsd,hde->hse", x, g)
        scale = torch.einsum("hsd,hde->hse", x.abs(), g.abs()).clamp(min=1e-30)
        ulp = torch.ldexp(torch.ones_like(ref), torch.frexp(ref.float())[1].to(torch.int32) - 24).double()
        ridx = torch.topk(torch.sigmoid(ref) + b, k=6, dim=-1).indices.sort(-1).values
        idx = {}
        for name, t in (("kernel", ks[dv]), ("fpu", fs[dv])):
            got = ttnn.to_torch(t).double()[0][:, : x.shape[1]]
            err = (got - ref).abs()
            rel, eu = err / scale, err / ulp
            tot[f"{name}_max_rel"] = max(tot[f"{name}_max_rel"], rel[live].max().item())
            tot[f"{name}_max_ulp"] = max(tot[f"{name}_max_ulp"], eu[live].max().item())
            tot[f"{name}_sum_rel"] += rel[live].mean(-1).sum().item()
            idx[name] = torch.topk(torch.sigmoid(got) + b, k=6, dim=-1).indices.sort(-1).values
            tot[f"{name}_changed"] += int(((idx[name] != ridx).any(-1) & live).sum())
        tot["fpu_vs_kernel_changed"] += int(((idx["fpu"] != idx["kernel"]).any(-1) & live).sum())
        tot["rows"] += int(live.sum())
    RCMP["acc"].append(tot)
    a = {k: sum(t[k] for t in RCMP["acc"]) for k in ("rows", "kernel_changed", "fpu_changed", "fpu_vs_kernel_changed")}
    logger.info(f"ROUTER CMP call {RCMP['calls']}: {tot}; cumulative {a}, kernel mean_rel "
                f"{tot['kernel_sum_rel'] / max(tot['rows'], 1):.3g}, fpu mean_rel {tot['fpu_sum_rel'] / max(tot['rows'], 1):.3g}")  # fmt: skip


_CFG: dict = {}


def _lofi(device):
    key = id(device)
    if key not in _CFG:
        _CFG[key] = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=True)  # fmt: skip
    return _CFG[key]


FPU["kernel"] = os.environ.get("MAGI2_ROUTER_FPU_KERNEL", "1") == "1"  # the fused generic_op (else ttnn ops)
FPU["eg"] = int(os.environ.get("MAGI2_ROUTER_FPU_EG", "4"))  # expert tiles per unit (gate pieces resident per core)
FPU["epi"] = os.environ.get("MAGI2_ROUTER_FPU_EPI", "1") == "1"  # sigmoid + bias in the kernel (route())
FPU["gr"] = int(os.environ.get("MAGI2_ROUTER_FPU_GR", "1"))  # row tiles per unit (gr * eg <= 8, with bias <= 4)
# K_0 (the rows' grids) in the kernel: |x| max on the SFPU, row max by an FPU reduce, exponent bits on the SFPU (0: by
# row_k's ttnn ops, 0.95 ms at 14592 rows per device, job 255197)
FPU["kin"] = os.environ.get("MAGI2_ROUTER_FPU_KIN", "1") == "1"


def order(prs: list[tuple[int, int]], wx: int, wg: int) -> list[tuple[int, int]]:
    """Accumulation order: smallest pairs first (their sums round at their own magnitude)."""
    return sorted(prs, key=lambda p: (-(wx * p[0] + wg * p[1]), p))


_GK: dict = {}


def gate_kernel_tensor(gate: ttnn.Tensor, wg: int, ng: int, group: int) -> ttnn.Tensor:
    """The gate's ng pieces for the kernel: [H * ng * d, E] bf16 per device (row (h * ng + j) * d + k)."""
    key = (id(gate), wg, ng, group)
    hit = _GK.get(key)
    if hit is not None and hit[0] is gate:
        return hit[1]
    mesh = gate.device()
    parts = []
    for t in ttnn.get_device_tensors(gate):
        g = ttnn.to_torch(t).float()
        g = g.reshape(-1, g.shape[-2], g.shape[-1])
        pc = split_gate_host(g, wg, ng, group)
        st = torch.stack(pc, 1)  # [H, ng, d, E]
        assert torch.equal(st.bfloat16().double(), st), "gate piece not exact in bf16"
        parts.append(st.reshape(-1, g.shape[-1]).bfloat16())
    gk = ttnn.from_torch(torch.cat(parts, 0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
    _GK[key] = (gate, gk)
    return gk


def row_k(x_heads: ttnn.Tensor, wx: int) -> ttnn.Tensor:
    """K_0 per row: 1.5 * 2^23 * G_0, G_0 = P * 2^(2 - wx), P = 2^floor(log2 max |x_row|): [1, H, R, 1] fp32."""
    m = ttnn.typecast(ttnn.max(ttnn.abs(x_heads), dim=-1, keepdim=True), ttnn.float32)
    p = ttnn.bitcast(ttnn.bitwise_and(ttnn.bitcast(m, ttnn.int32), 0x7F800000), ttnn.float32)
    return ttnn.multiply(p, 1.5 * 2.0 ** (25 - wx))


_KPROG: dict = {}
X_CB, K_CB, G_CB, XP_CB, B_CB, O_CB, O2_CB = 0, 1, 2, 3, 4, 16, 17


def router_logits_fk(x_heads: ttnn.Tensor, gate: ttnn.Tensor, bias: ttnn.Tensor | None = None,
                     wx: int | None = None, wg: int | None = None, depth: int | None = None,
                     group: int | None = None, eg: int | None = None, gr: int | None = None,
                     kt: ttnn.Tensor | None = None):  # fmt: skip
    """The fused kernel (mhc_kernels/*_router_fpu.cpp): x_heads [1, H, R, d] bf16, gate [H, d, E] fp32 -> logits
    [1, H, R, E] fp32; with bias [1, H, 1, E] fp32 (TILE): (sigmoid(logits), sigmoid(logits) + bias). eg expert tiles
    and gr row tiles per unit (gr * eg <= 8; with bias <= 4); kt: row_k(x_heads, wx) if already made (timing)."""
    from .mhc_mix import KERNEL_DIR, TILE, _plan

    wx, wg = wx or FPU["wx"], wg or FPU["wg"]
    depth, group = depth or FPU["depth"], group or FPU["group"]
    eg, gr = eg or FPU["eg"], gr or FPU["gr"]
    assert wx + wg <= 12 and wx <= 7 and wg <= 5, (wx, wg)
    prs = order(pairs(wx, wg, depth), wx, wg)
    nx, ng = max(i for i, _ in prs) + 1, max(j for _, j in prs) + 1
    _, h, r, d = x_heads.shape
    e = gate.shape[-1]
    rp = x_heads.padded_shape[2]
    dt, et, rt = d // TILE, e // TILE, rp // TILE
    if rt % gr or gr * eg > (4 if bias is not None else 8):
        gr = 1
    assert et % eg == 0 and (bias is None or eg <= 4), (et, eg)
    neg = et // eg
    gk = gate_kernel_tensor(gate, wg, ng, group)
    kin = kt is None and FPU["kin"]  # K_0 in the kernel (no row_k ops)
    if kt is None and not kin:
        kt = row_k(x_heads, wx)
    if kin:
        kt = x_heads  # (an accessor placeholder: not read)
    device = x_heads.device()
    mk = lambda: ttnn.allocate_tensor_on_device(ttnn.Shape([1, h, r, e]), ttnn.float32, ttnn.TILE_LAYOUT, device,  # noqa: E731
                                                ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    out = mk()
    out2 = mk() if bias is not None else None
    io = (
        [x_heads]
        + ([] if kin else [kt])
        + [gk]
        + ([bias] if bias is not None else [])
        + [out]
        + ([out2] if bias is not None else [])
    )
    key = (id(device), h, rp, d, e, wx, wg, depth, group, eg, gr, bias is not None, kin)
    hit = _KPROG.get(key)
    if hit is None:
        total = h * neg * (rt // gr)
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        ncores = min(total, grid.x * grid.y)
        epi = bias is not None
        reader_ct = [X_CB, K_CB, G_CB] + ttnn.TensorAccessorArgs(x_heads).get_compile_time_args()
        k_cta = len(reader_ct)
        reader_ct += ttnn.TensorAccessorArgs(kt).get_compile_time_args()
        g_cta = len(reader_ct)
        reader_ct += ttnn.TensorAccessorArgs(gk).get_compile_time_args()
        b_cta = len(reader_ct)
        if epi:
            reader_ct += ttnn.TensorAccessorArgs(bias).get_compile_time_args()
        writer_ct = [O_CB] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        o2_cta = len(writer_ct)
        if epi:
            writer_ct += ttnn.TensorAccessorArgs(out2).get_compile_time_args()
        wd = [("RF_TOTAL", str(total)), ("RF_NCORES", str(ncores)), ("RF_GRID_Y", str(grid.y)), ("RF_DT", str(dt)),
              ("RF_ET", str(et)), ("RF_RT", str(rt)), ("RF_EG", str(eg)), ("RF_GR", str(gr)), ("RF_NEG", str(neg)), ("RF_NG", str(ng)),
              ("RF_NX", str(nx)), ("RF_WX", str(wx)), ("RF_EPI", "1" if epi else "0"),
              ("RF_PAIRS", ",".join(str((i << 8) | j) for i, j in prs)), ("RF_K_CTA", str(k_cta)),
              ("RF_G_CTA", str(g_cta)), ("RF_B_CTA", str(b_cta)), ("RF_O2_CTA", str(o2_cta))]  # fmt: skip

        def cb(index, tiles, dtype, page):
            return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

        f32, b16 = TILE * TILE * 4, TILE * TILE * 2
        cbs = [cb(X_CB, 2 * gr * dt, ttnn.bfloat16, b16), cb(K_CB, 2 * gr, ttnn.float32, f32),
               cb(G_CB, ng * dt * eg, ttnn.bfloat16, b16), cb(XP_CB, gr * nx * dt, ttnn.bfloat16, b16),
               cb(O_CB, 2 * gr * eg, ttnn.float32, f32)]  # fmt: skip
        if epi:
            cbs += [cb(B_CB, eg, ttnn.float32, f32), cb(O2_CB, 2 * gr * eg, ttnn.float32, f32)]
        if kin:
            cbs += [cb(5, 2, ttnn.bfloat16, b16), cb(6, 1, ttnn.bfloat16, b16)]  # |x| maxima, reduce scaler
            wd.append(("RF_KIN", "1"))
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True)
        cfg.dst_full_sync_en = True  # 8 fp32 dest tiles
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[K_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if epi:
            modes[B_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        import zlib

        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_router_fpu.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (4 if epi else 3), config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_router_fpu.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (2 if epi else 1), config=ttnn.WriterConfigDescriptor(),
                                  defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_router_fpu.cpp"), core_ranges=cores,
                                  compile_time_args=[], runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(("magi2_router_fpu",) + key[1:]).encode()) | (0x6D686360 << 32)
        hit = _KPROG[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x_heads.buffer_address(), kt.buffer_address(), gk.buffer_address()] + (
        [bias.buffer_address()] if bias is not None else []
    )
    kernels[1].common_runtime_args = [out.buffer_address()] + ([out2.buffer_address()] if bias is not None else [])
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return (out, out2) if bias is not None else out


def router_logits_fpu(x_heads: ttnn.Tensor, gate: ttnn.Tensor, wx: int | None = None, wg: int | None = None,
                      depth: int | None = None, group: int | None = None, kernel: bool | None = None) -> ttnn.Tensor:  # fmt: skip
    """x_heads [1, H, R, d] bf16, gate [H, d, E] fp32 -> logits [1, H, R, E] fp32 (see the module docstring)."""
    if FPU["kernel"] if kernel is None else kernel:
        return router_logits_fk(x_heads, gate, None, wx, wg, depth, group)
    wx, wg = wx or FPU["wx"], wg or FPU["wg"]
    depth, group = depth or FPU["depth"], group or FPU["group"]
    assert wx + wg <= 12 and max(wx, wg) <= 7, (wx, wg)  # (wx, wg) = (7, 5) if in0 is SrcB as documented
    prs = order(pairs(wx, wg, depth), wx, wg)
    gc = gate_cat(gate, wx, wg, depth, group)
    xp = split_x(x_heads, wx, max(i for i, _ in prs) + 1)
    xs = ttnn.concat([xp[i] for i, _ in prs], dim=-1)
    out = ttnn.matmul(xs, gc, dtype=ttnn.float32, compute_kernel_config=_lofi(x_heads.device()))
    return out
