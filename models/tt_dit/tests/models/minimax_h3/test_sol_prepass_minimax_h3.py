# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn pre-pass (sol_prepass.SolPrepass: pool program, two gathers, route program) vs its fp32 torch mirror
(torch_reference below), and a timing breakdown.

Run (Galaxy):
  pytest models/tt_dit/tests/models/minimax_h3/test_sol_prepass_minimax_h3.py -k 4x8 -s --tb=short
Env: SOL_FUSED_REPS (bench reps, default 5), SOL_FUSED_RESULTS (jsonl path for the bench rows), SOL_FUSED_DUMP
(directory: save device vs reference routing for offline analysis).
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.sol_prepass import (
    KERNEL_DIR,
    LOG2E,
    NEG,
    VAR_EPS,
    SolGeometry,
    SolPrepass,
    _f32_bits,
    build_constants,
)
from ....parallel.manager import CCLManager
from ....utils.tensor import from_torch
from .common import GALAXY_RING

H = 14
D = 128


# ----------------------------------------------------------------------------- torch reference


def torch_reference(q, k, v, geo: SolGeometry, consts: dict, *, tau: float, scale: float):
    """Host fp32 mirror of the device pre-pass (diag threshold). q/k/v: [S, H, rows, D] (one shard per leading index).

    Returns block_mask [S, H, nb_pad(local Q blocks), n_blocks_pad], pooled k/v [H, nbg, D], bias [S, H, nb_pad, nbg]
    (one row per Q block), q_bar and the per-Q-block threshold.
    """
    S, H, R, D = q.shape
    log2_scale = scale * LOG2E
    pool_t = consts["pool_t"]  # [S,1,R,nbp]
    q_bar = torch.stack([q[s].float().transpose(1, 2) @ pool_t[s, 0] for s in range(S)])  # [S,H,D,nbp]
    q_bar = q_bar.transpose(2, 3)  # [S,H,nbp,D]
    kc = torch.cat(
        [(k[s].float().transpose(1, 2) @ pool_t[s, 0]).transpose(1, 2) for s in range(S)], dim=1
    )  # [H,nbg,D]
    vc = torch.cat([(v[s].float().transpose(1, 2) @ pool_t[s, 0]).transpose(1, 2) for s in range(S)], dim=1)
    nv = consts["n_valid_blocks"]
    mean = kc.sum(dim=1, keepdim=True) / nv  # [H,1,D]
    var = ((kc * kc).sum(dim=1, keepdim=True) / nv - mean * mean).clamp(min=0)
    q_raw_mean = (q_bar * mean[None]).sum(-1, keepdim=True)  # [S,H,nbp,1]
    q_var = (q_bar * q_bar * var[None]).sum(-1, keepdim=True)
    thr = q_raw_mean * log2_scale + tau * torch.sqrt(q_var * log2_scale * log2_scale + VAR_EPS)
    scores = (q_bar @ kc[None].transpose(2, 3)) * log2_scale  # [S,H,nbp,nbg]
    exact = (scores > thr).float() + consts["band"] + consts["sink_row"] + consts["force_row"]
    # Full K blocks only; padding Q rows are zero.
    block_mask = (exact > 0.5).float() * consts["full_row"] * consts["q_row"]
    bias = consts["len_bias_row"] + block_mask * NEG
    return {"block_mask": block_mask, "pooled_k": kc, "pooled_v": vc, "bias": bias, "q_bar": q_bar, "threshold": thr}


def _structured_qkv(S: int, rows: int, seed: int = 1):
    """Q/K that share a few 'topics' so the routing is non-trivial; bf16-representable fp32."""
    torch.manual_seed(seed)
    topics = torch.randn(8, D)
    tid = torch.randint(0, 8, (S * rows,))
    q = (topics[tid] + 0.7 * torch.randn(S * rows, D)).view(S, 1, rows, D).expand(S, H, rows, D).clone()
    q += 0.3 * torch.randn(S, H, rows, D)
    k = (topics[tid] + 0.7 * torch.randn(S * rows, D)).view(S, 1, rows, D).expand(S, H, rows, D).clone()
    k += 0.3 * torch.randn(S, H, rows, D)
    v = torch.randn(S, H, rows, D)
    return tuple(x.bfloat16().float() for x in (q, k, v))


def _upload(mesh_device, sp_axis, x, dtype=ttnn.bfloat16):  # [S,H,rows,D] -> per device [1,H,rows,D] on SP shards
    return from_torch(
        x, device=mesh_device, dtype=dtype, mesh_axes=[sp_axis, None, None, None], layout=ttnn.TILE_LAYOUT
    )


def _quantize(x, dtype):
    """x as the device holds it in `dtype` (host round trip), so the fp32 mirror sees the device's inputs."""
    if dtype == ttnn.bfloat16:
        return x.bfloat16().float()
    return ttnn.to_torch(ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


def _to_host(mesh_device, sp_axis, tp_axis, t):
    dims = [None, None]
    dims[sp_axis] = 0
    dims[tp_axis] = 1
    return ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape))
    )


def _check(
    mesh_device,
    sp_axis,
    tp_axis,
    ccl_manager,
    *,
    geo,
    tau,
    sink_tokens,
    q,
    k,
    v,
    route_unit="auto",
    q_dtype=ttnn.bfloat16,
    kv_dtype=ttnn.bfloat16,
    pre=None,
):
    """`pre`: a pre-pass to reuse (a fresh one per call otherwise). Returns the mask agreement with the mirror and the
    programs the prepare and the full pre-pass call added to the program cache."""
    S = geo.shards
    q, k, v = _quantize(q, q_dtype), _quantize(k, kv_dtype), _quantize(v, kv_dtype)
    scale = D**-0.5
    consts = build_constants(geo, band=1, sink_tokens=sink_tokens, force_first_block=True, scale=scale)
    ref = torch_reference(q, k, v, geo, consts, tau=tau, scale=scale)
    ref_mask = ref["block_mask"]
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(S)])

    tq = _upload(mesh_device, sp_axis, q, q_dtype)
    tk, tv = (_upload(mesh_device, sp_axis, x, kv_dtype) for x in (k, v))
    if pre is None:
        pre = SolPrepass(
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            sp_axis=sp_axis,
            tau=tau,
            route_unit=route_unit,
        )
    ttnn.synchronize_device(mesh_device)
    programs_before = mesh_device.num_program_cache_entries()
    pre.prepare(geo, sink_tokens, scale)

    # ---- full pre-pass (both programs are built and launched before any check, so a compile problem shows first)
    out = pre(tq, tk, tv, scale=scale, report_density=True)
    ttnn.synchronize_device(mesh_device)
    programs_added = mesh_device.num_program_cache_entries() - programs_before
    # ---- the pool program alone (fresh outputs): block means of the local shards
    pooled = dict(zip(("q_bar", "kc_local", "vc_local"), pre._run_pool(tq, tk, tv, persistent=False)))
    ttnn.synchronize_device(mesh_device)
    qb = _to_host(mesh_device, sp_axis, tp_axis, pooled["q_bar"])[:, :H].float()  # [S,H,nbp,D]
    torch.testing.assert_close(qb, ref["q_bar"].bfloat16().float(), atol=3e-2, rtol=3e-2)
    kcl = _to_host(mesh_device, sp_axis, tp_axis, pooled["kc_local"])[:, :H].float()
    kc_ref = ref["pooled_k"].view(H, S, geo.nb_pad, D).permute(1, 0, 2, 3)
    torch.testing.assert_close(kcl, kc_ref.bfloat16().float(), atol=3e-2, rtol=3e-2)
    # Blocks past the request's (tile padding, and on the dynamic-length path everything up to the capacity) must pool
    # to exactly zero: the route moments sum every block.
    assert not qb[:, :, geo.nb :].any() and not kcl[:, :, geo.nb :].any()
    for t in pooled.values():
        ttnn.deallocate(t)
    logger.info("pool OK")

    # The returned pooled K/V are in K's dtype (block float: one exponent per 16 values, so a looser bound).
    assert out["pooled_k"].dtype == kv_dtype and out["pooled_v"].dtype == kv_dtype
    tol = 3e-2 if kv_dtype == ttnn.bfloat16 else 6e-2
    pk = _to_host(mesh_device, sp_axis, tp_axis, out["pooled_k"])[0, :H].float()
    torch.testing.assert_close(pk, ref["pooled_k"].bfloat16().float(), atol=tol, rtol=tol)
    pv = _to_host(mesh_device, sp_axis, tp_axis, out["pooled_v"])[0, :H].float()
    torch.testing.assert_close(pv, ref["pooled_v"].bfloat16().float(), atol=tol, rtol=tol)

    dev_mask = _to_host(mesh_device, sp_axis, tp_axis, out["block_mask"])[:, :H].float()  # [S,H,nb_pad,n_blocks_pad]
    assert dev_mask.shape == ref_mask.shape, (dev_mask.shape, ref_mask.shape)
    agree_all = (dev_mask == ref_mask).float().mean().item()
    agree_real = (dev_mask[:, :, : geo.nb][..., cols] == ref_mask[:, :, : geo.nb][..., cols]).float().mean().item()
    dens_dev = dev_mask[:, :, : geo.nb][..., cols].mean().item()
    dens_ref = ref_mask[:, :, : geo.nb][..., cols].mean().item()
    logger.info(
        f"mask vs mirror ({pre.route_units[0]} route units, units_per_shard {pre.route_units[1]}): agreement all "
        f"{agree_all:.5f} real {agree_real:.5f}; density dev {dens_dev:.4f} ref {dens_ref:.4f} (reported {pre.last_density:.4f})"
    )
    dump = os.environ.get("SOL_FUSED_DUMP")
    if dump:  # offline analysis: device vs reference routing
        os.makedirs(dump, exist_ok=True)
        torch.save(
            {
                "route_unit": route_unit,
                "tau": tau,
                "geo": geo.__dict__,
                "dev_mask": dev_mask,
                "ref_mask": ref_mask,
                "q_bar": ref["q_bar"],
                "pooled_k": ref["pooled_k"],
                "threshold": ref["threshold"],
                "cols": cols,
            },
            os.path.join(dump, f"prepass_{route_unit}_{geo.rows}_{geo.logical_n}_tau{tau}.pt"),
        )
    assert set(dev_mask.unique().tolist()) <= {0.0, 1.0}

    for t in out.values():
        if t is not None:
            ttnn.deallocate(t)
    return {"agree_all": agree_all, "agree_real": agree_real, "programs_added": programs_added}


@GALAXY_RING
@pytest.mark.parametrize(
    ("rows", "logical_n"),
    [(1184, 9000), (1184, 9472), (1184, 7000)],
    ids=["mid_shard_cut", "no_cut", "two_padding_shards"],
)
@pytest.mark.parametrize("route_unit", ["head_shard", "head_q_tile"])
def test_sol_prepass(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, rows, logical_n, route_unit, reset_seeds
):
    S = tuple(mesh_device.shape)[sp_axis]
    if route_unit == "head_shard" and S > 8:
        pytest.skip("(head, shard) route units need at most 8 shards")
    grid = mesh_device.compute_with_storage_grid_size()
    if route_unit == "head_shard" and H * S > grid.x * grid.y:
        pytest.skip(f"(head, shard) route units need {H * S} cores, the grid has {grid.x * grid.y}")
    geo = SolGeometry(shards=S, rows=rows, logical_n=logical_n)
    q, k, v = _structured_qkv(S, rows)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    r = _check(
        mesh_device,
        sp_axis,
        tp_axis,
        ccl_manager,
        geo=geo,
        tau=1.0,
        sink_tokens=300,
        q=q,
        k=k,
        v=v,
        route_unit=route_unit,
    )
    # bf16 scores flip blocks near the threshold: the bar is 98.5 % agreement with the fp32 mirror on the real cells.
    assert r["agree_real"] >= 0.985, r


@GALAXY_RING
@pytest.mark.parametrize(
    ("rows", "capacity_rows", "logical_n"),
    [(1184, 4736, 9000), (4736, 15040, 37800)],
    ids=["1184_at_4736", "4736_at_15040"],
)
@pytest.mark.parametrize("route_unit", ["head_shard", "head_q_tile"])
def test_sol_prepass_capacity(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, rows, capacity_rows, logical_n, route_unit, reset_seeds
):
    """The dynamic-length geometry: programs, pooled outputs and mask sized at `capacity_rows`, the request's rows at
    run time. The mirror follows SolGeometry, so it pads to the capacity too."""
    S = tuple(mesh_device.shape)[sp_axis]
    grid = mesh_device.compute_with_storage_grid_size()
    if route_unit == "head_shard" and (S > 8 or H * S > grid.x * grid.y):
        pytest.skip("(head, shard) route units need at most 8 shards and a core per (head, shard)")
    geo = SolGeometry(shards=S, rows=rows, logical_n=logical_n, capacity_rows=capacity_rows)
    q, k, v = _structured_qkv(S, rows)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    r = _check(
        mesh_device,
        sp_axis,
        tp_axis,
        ccl_manager,
        geo=geo,
        tau=1.0,
        sink_tokens=300,
        q=q,
        k=k,
        v=v,
        route_unit=route_unit,
    )
    assert r["agree_real"] >= 0.985, r


@GALAXY_RING
def test_sol_prepass_capacity_two_requests(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, reset_seeds):
    """One pre-pass at a capacity serves two requests of different rows and packed lengths: the second prepare and
    call add no programs, and both match the mirror."""
    S = tuple(mesh_device.shape)[sp_axis]
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    pre = SolPrepass(mesh_device=mesh_device, ccl_manager=ccl_manager, sp_axis=sp_axis, tau=1.0)
    added = []
    for rows, logical_n in ((2368, 17000), (1184, 9000)):
        geo = SolGeometry(shards=S, rows=rows, logical_n=logical_n, capacity_rows=4736)
        q, k, v = _structured_qkv(S, rows)
        r = _check(
            mesh_device,
            sp_axis,
            tp_axis,
            ccl_manager,
            geo=geo,
            tau=1.0,
            sink_tokens=300,
            q=q,
            k=k,
            v=v,
            pre=pre,
        )
        assert r["agree_real"] >= 0.985, (rows, r)
        added.append(r["programs_added"])
    logger.info(f"programs added per request: {added}")
    assert added[1] == 0, added


@GALAXY_RING
@pytest.mark.parametrize(
    ("q_dtype", "kv_dtype"),
    [(ttnn.bfloat8_b, ttnn.bfloat8_b), (ttnn.bfloat16, ttnn.bfloat8_b)],
    ids=["bf8", "bf16q_bf8kv"],
)
def test_sol_prepass_dtypes(
    mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, q_dtype, kv_dtype, reset_seeds
):
    """bf8 inputs (all bf8, or bf16 Q with bf8 K/V): pool, route and the pooled outputs in K's dtype vs the mirror."""
    S = tuple(mesh_device.shape)[sp_axis]
    geo = SolGeometry(shards=S, rows=1184, logical_n=9000)
    q, k, v = _structured_qkv(S, 1184)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    r = _check(
        mesh_device,
        sp_axis,
        tp_axis,
        ccl_manager,
        geo=geo,
        tau=1.0,
        sink_tokens=300,
        q=q,
        k=k,
        v=v,
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
    )
    assert r["agree_real"] >= 0.985, r


@GALAXY_RING
@pytest.mark.parametrize("tau", [-50.0, 50.0], ids=["all_dense", "constants_only"])
def test_sol_prepass_extremes(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, tau, reset_seeds):
    """tau -> -inf keeps every full block (dense); tau -> +inf keeps only band/sink/prefix/forced blocks."""
    S = tuple(mesh_device.shape)[sp_axis]
    geo = SolGeometry(shards=S, rows=1184, logical_n=9000)
    q, k, v = _structured_qkv(S, 1184, seed=3)
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    r = _check(mesh_device, sp_axis, tp_axis, ccl_manager, geo=geo, tau=tau, sink_tokens=300, q=q, k=k, v=v)
    assert r["agree_all"] == 1.0, r


def _rows_for_shards(rows_8: int, shards: int) -> int:
    """Local rows for this shard count. `rows_8` is the 8-shard working point; a 32-shard mesh splits that same
    global length, padded up to a tile so the pool program's row count stays aligned."""
    if shards <= 8:
        return rows_8
    local = -(-(rows_8 * 8) // shards)
    return -(-local // 32) * 32


@GALAXY_RING
@pytest.mark.parametrize(
    ("rows", "logical_n"),
    # t2va working points, then the two longest ref2va rungs, as the 8-shard local length; the long rungs exercise
    # Wormhole's 72 cores, where (head, Q-block tile) units stream the pooled K one shard at a time.
    [(4736, 37800), (9184, 73425), (13664, 109101), (30080, 236000), (40832, 322000)],
    ids=["5s", "10s", "15s", "ref2va_240640", "ref2va_326656"],
)
def test_sol_prepass_bench(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, rows, logical_n, reset_seeds):
    """Production geometries, random data: correctness vs mirror, then wall time of the pre-pass and its parts."""
    S = tuple(mesh_device.shape)[sp_axis]
    local_rows = _rows_for_shards(rows, S)
    geo = SolGeometry(shards=S, rows=local_rows, logical_n=logical_n)
    scale = D**-0.5
    # Real t2va prefix lengths (text + audio) per working point; the ref2va rungs carry a few thousand reference rows.
    sink_tokens = {13664: 1245, 9184: 849, 4736: 453, 30080: 6000, 40832: 6000}[rows]
    torch.manual_seed(0)
    q, k, v = (torch.randn(S, H, local_rows, D).bfloat16().float() for _ in range(3))
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    r = _check(
        mesh_device,
        sp_axis,
        tp_axis,
        ccl_manager,
        geo=geo,
        tau=1.0,
        sink_tokens=sink_tokens,
        q=q,
        k=k,
        v=v,
    )
    assert r["agree_real"] >= 0.985, r

    tq, tk, tv = (_upload(mesh_device, sp_axis, x) for x in (q, k, v))
    reps = int(os.environ.get("SOL_FUSED_REPS", "5"))
    pre = SolPrepass(mesh_device=mesh_device, ccl_manager=ccl_manager, sp_axis=sp_axis, tau=1.0)
    pre.prepare(geo, sink_tokens, scale)
    times = []
    for i in range(reps + 1):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        out = pre(tq, tk, tv, scale=scale)
        t_enq = (time.perf_counter() - t0) * 1e3
        ttnn.synchronize_device(mesh_device)
        t_all = (time.perf_counter() - t0) * 1e3
        for t in out.values():
            if t is not None:
                ttnn.deallocate(t)
        if i > 0:
            times.append((t_enq, t_all))
    enq = sorted(t[0] for t in times)[len(times) // 2]
    tot = sorted(t[1] for t in times)[len(times) // 2]
    logger.info(
        f"pre-pass rows {local_rows} (working point {rows}): median wall {tot:.2f} ms (host enqueue {enq:.2f} ms) over {reps} reps"
    )
    rows_out = [
        {
            "rows": local_rows,
            "logical_n": logical_n,
            "route_units": pre.route_units,
            "wall_ms": tot,
            "enqueue_ms": enq,
            "reps": reps,
            "load": "uncontended (device handshake)",
        }
    ]
    # Breakdown: pool program, the two all-gathers, route program (host enqueue / wall, median).
    parts = {"pool": [], "gather_k": [], "gather_v": [], "route": []}
    for _ in range(reps):
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        outs = pre._run_pool(tq, tk, tv)
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        parts["pool"].append(((t1 - t0) * 1e3, (t2 - t0) * 1e3))
        t0 = time.perf_counter()
        kc = pre._gather(outs[1])
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        parts["gather_k"].append(((t1 - t0) * 1e3, (t2 - t0) * 1e3))
        t0 = time.perf_counter()
        vc = pre._gather(outs[2])
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        parts["gather_v"].append(((t1 - t0) * 1e3, (t2 - t0) * 1e3))
        t0 = time.perf_counter()
        mask = pre._run_route(outs[0], kc)
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh_device)
        t2 = time.perf_counter()
        parts["route"].append(((t1 - t0) * 1e3, (t2 - t0) * 1e3))
        for x in (kc, vc, mask):  # the pool outputs are persistent
            ttnn.deallocate(x)
    med = lambda xs, i: sorted(x[i] for x in xs)[len(xs) // 2]
    breakdown = {k: {"enqueue_ms": med(v, 0), "wall_ms": med(v, 1)} for k, v in parts.items()}
    logger.info(
        f"breakdown rows {local_rows}: "
        + ", ".join(f"{k} enq {d['enqueue_ms']:.2f} / wall {d['wall_ms']:.2f} ms" for k, d in breakdown.items())
    )
    rows_out.append(
        {
            "prepass": "breakdown",
            "rows": local_rows,
            "logical_n": logical_n,
            "route_units": pre.route_units,
            "reps": reps,
            "breakdown": breakdown,
        }
    )
    path = os.environ.get("SOL_FUSED_RESULTS")
    if path:
        with open(path, "a") as f:
            for row in rows_out:
                f.write(json.dumps(row) + "\n")


# ----------------------------------------------------------------------------- primitive checks (one tile, one core)


def _prim_run(mesh_device, op, a, b, s1=1.0, s2=0.0):
    """Runs sol_prim_compute.cpp with OP=op on tiles a, b (torch [32,32]) on every device; returns device 0's tile."""
    core = ttnn.CoreCoord(0, 0)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    up = lambda t: ttnn.from_torch(
        t.view(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    ta, tb = up(a), up(b)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    fmt = lambda i: ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)
    cbs = [ttnn.CBDescriptor(total_size=4096, core_ranges=grid, format_descriptors=[fmt(i)]) for i in (0, 1, 16)]
    rd_ct = [2]
    for t in (ta, tb, ta, ta):  # reader_inputs.cpp declares four accessors; pad with ta
        rd_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source="ttnn/cpp/ttnn/kernel_lib/tests/eltwise/chain/reconfig/reader_inputs.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=rd_ct,
        runtime_args=[(core, [ta.buffer_address(), tb.buffer_address(), 1, 0])],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source="ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=[16] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        runtime_args=[(core, [out.buffer_address(), 1, 0])],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KERNEL_DIR, "sol_prim_compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=[op, _f32_bits(s1), _f32_bits(s2)],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True
        ),
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    ttnn.generic_op([ta, tb, out], prog)
    ttnn.synchronize_device(mesh_device)
    return ttnn.to_torch(
        out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=[0, 1], mesh_shape=tuple(mesh_device.shape))
    )[0, 0].float()


@GALAXY_RING
def test_sol_primitives(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, reset_seeds):
    """The compute primitives the route kernel is built from, one tile each, vs torch."""
    torch.manual_seed(0)
    a = (torch.randn(32, 32)).bfloat16().float()
    b = (torch.randn(32, 32)).bfloat16().float()
    ones_row = torch.zeros(32, 32)
    ones_row[0] = 1.0
    results = {}
    results["A@B"] = (_prim_run(mesh_device, 0, a, b), a @ b)
    results["A@T(B)"] = (_prim_run(mesh_device, 1, a, b), a @ b.T)
    results["ones_row@B"] = (_prim_run(mesh_device, 0, ones_row, b), ones_row @ b)
    results["A@T(ones_row)"] = (_prim_run(mesh_device, 1, a, ones_row), a @ ones_row.T)
    results["gtz(A-B)"] = (_prim_run(mesh_device, 2, a, b), (a - b > 0).float())
    results["A*s1+sqrt(B*s1+s2)"] = (
        _prim_run(mesh_device, 3, a, b.abs(), 0.5, 2.0),
        a * 0.5 + (b.abs() * 0.5 + 2.0).sqrt(),
    )
    results["A+B in dst6/7"] = (_prim_run(mesh_device, 4, a, b), a + b)
    results["relu(A*A-B)"] = (_prim_run(mesh_device, 5, a, b), (a * a - b).clamp(min=0))
    results["A*s1 in dst1"] = (_prim_run(mesh_device, 7, a, b, 0.25), a * 0.25)
    results["A*s1 in dst5 (unary, high)"] = (_prim_run(mesh_device, 6, a, b, 0.25), a * 0.25)
    bad = []
    for name, (dev, ref) in results.items():
        err = (dev - ref).abs().max().item()
        ok = torch.allclose(dev, ref.bfloat16().float(), atol=0.1 + 0.02 * ref.abs().max().item(), rtol=0.02)
        logger.info(
            f"primitive {name:22s}: max abs err {err:.4f} {'OK' if ok else 'MISMATCH'}; dev[0,:4]={dev[0,:4].tolist()} ref[0,:4]={ref[0,:4].tolist()}"
        )
        if not ok:
            bad.append(name)
    # 'A*s1 in dst5' documents the fp32-DST limitation the route kernel works around; it is reported, not asserted.
    assert not [n for n in bad if "high" not in n], bad


@GALAXY_RING
def test_sol_prepass_tau_scan(mesh_device, sp_axis, tp_axis, num_links, topology, is_fsdp, reset_seeds):
    """Diagnostic: device vs reference selection density across tau; tau=0 isolates the mean term."""
    S = tuple(mesh_device.shape)[sp_axis]
    geo = SolGeometry(shards=S, rows=1184, logical_n=9000)
    q, k, v = _structured_qkv(S, 1184)
    scale = D**-0.5
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    consts = build_constants(geo, band=1, sink_tokens=300, force_first_block=True, scale=scale)
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(S)])
    tq, tk, tv = (_upload(mesh_device, sp_axis, x) for x in (q, k, v))
    ref_dens = {
        t: torch_reference(q, k, v, geo, consts, tau=t, scale=scale)["block_mask"][:, :, : geo.nb][..., cols]
        .mean()
        .item()
        for t in [-2, -1, -0.5, 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6]
    }
    logger.info("reference density vs tau: " + ", ".join(f"{t}:{d:.3f}" for t, d in ref_dens.items()))
    for tau in [0.0, 0.5, 1.0, 2.0, 4.0]:
        pre = SolPrepass(mesh_device=mesh_device, ccl_manager=ccl_manager, sp_axis=sp_axis, tau=tau)
        pre.prepare(geo, 300, scale)
        out = pre(tq, tk, tv, scale=scale, report_density=False)
        ttnn.synchronize_device(mesh_device)
        dev = _to_host(mesh_device, sp_axis, tp_axis, out["block_mask"])[:, :H].float()[:, :, : geo.nb][..., cols]
        ref = torch_reference(q, k, v, geo, consts, tau=tau, scale=scale)["block_mask"][:, :, : geo.nb][..., cols]
        # per-row (Q block) density difference pattern: by Q shard and by column shard
        d_dev, d_ref = dev.mean().item(), ref.mean().item()
        by_col = [
            round(
                dev[..., s * geo.nb : (s + 1) * geo.nb].mean().item()
                - ref[..., s * geo.nb : (s + 1) * geo.nb].mean().item(),
                3,
            )
            for s in range(S)
        ]
        logger.info(
            f"tau {tau}: density dev {d_dev:.3f} ref {d_ref:.3f} agreement {(dev == ref).float().mean():.3f}; dev-ref by col shard {by_col}"
        )
        for t in out.values():
            if t is not None:
                ttnn.deallocate(t)
