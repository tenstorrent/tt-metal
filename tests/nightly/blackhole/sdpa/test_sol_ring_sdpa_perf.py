# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Op-level 160 W traced performance benchmark & Tracy profiler harness for unified Sol-Attn
(`ttnn.transformer.sol_ring_sdpa` on 4x8 Blackhole Galaxy and `ttnn.transformer.sol_sdpa` on single chip).

Measures:
- 4x8 Blackhole Galaxy (SP=8, TP=4, H_local=14, D=128, 11x10 SDPA grid) at 5s / 10s / 15s working points
  across lossless (`bf16/HiFi2`) and low-precision (`bf16 Q, bf8 K/V / LoFi`) over calibrated densities
  (~0.20, ~0.15, ~0.10, ~0.07, ~0.05), plus `dense_tail` & `balance_heavy_rows` stress distributions,
  alongside dense ring SDPA (`call_sdpa`) and K/V ring all-gather floor (`ring_attention_all_gather_async`).
- Single-chip (`SP=1`, 120 cores, H=14, D=128) at sequence lengths [2048, 8192, 16384, 32768] to isolate
  pure compute efficiency without ring fabric.
- Signpost-gated Tracy device profiler targets (`test_sol_ring_sdpa_tracy_profile`,
  `test_sol_single_chip_tracy_profile`) for per-op breakdown, AICLK, and op-to-op gap measurement.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from tests.nightly.blackhole.sdpa.sol_attn_reference import _pad32, make_coherent_qkv
from tests.nightly.blackhole.sdpa.test_ring_joint_sdpa import (
    MESH_CONFIG,
    RingJointSDPARuntime,
    call_sdpa,
    close_ring_joint_sdpa_runtime,
    create_global_semaphores,
    fence_persistent_buffers,
    open_ring_joint_sdpa_runtime,
)

pytestmark = pytest.mark.skipif(os.environ.get("CI") == "true", reason="Performance benchmark - skip on CI")

BLOCK_SIZE = 64
D = 128
H_LOCAL = 14
REPS = int(os.environ.get("SOL_PERF_REPS", "6"))
TRACE_REGION_SIZE = 200_000_000

# Working points from spec.yaml (4x8 Galaxy, SP=8, TP=4, H_local=14, D=128).
RING_WORKING_POINTS = {
    "5s": (4736, 37800, 453, (320, 384)),
    "10s": (9184, 73425, 849, (256, 512)),
    "15s": (13664, 109101, 1245, (256, 512)),
}
# Calibrated tau sweep yielding realistic densities (~0.20, ~0.15, ~0.10, ~0.07, ~0.05) on coherent video tokens.
TAU_SWEEP = [0.85, 1.0, 1.35, 1.65, 2.0]
SINGLE_CHIP_SEQS = [2048, 8192, 16384, 32768]


def _free(t):
    if t is not None:
        ttnn.deallocate(t)


def traced_ms(mesh_device, fn, reps: int = REPS) -> list[float]:
    """Warmup compile call, single trace capture, `reps` timed replays through synchronize_device."""
    _free(fn())
    ttnn.synchronize_device(mesh_device)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) * 1e3)
    ttnn.release_trace(mesh_device, trace_id)
    _free(out)
    return times


def _raw_fpu_floor_ms(
    rows: int,
    total_seq: int,
    rho: float,
    *,
    heads: int = H_LOCAL,
    head_dim: int = D,
    cores: int = 110,
    aiclk_ghz: float = 1.32,
    lofi: bool = False,
) -> float:
    macs = 2.0 * heads * rows * total_seq * head_dim * (rho + 1.0 / BLOCK_SIZE)
    macs_per_cyc = 2048.0 if lofi else 1024.0
    rate = cores * macs_per_cyc * (aiclk_ghz * 1e9)
    return (macs / rate) * 1e3


def _make_coherent_fast(h: int, seq: int, d: int, seed: int, *, heavy_rows: bool = False) -> tuple[torch.Tensor, ...]:
    """Fast deterministic coherent video-like Q/K/V generator (avoids slow huge-tensor Python loops at 109k)."""
    g = torch.Generator().manual_seed(seed)
    n_blocks = seq // BLOCK_SIZE
    # Low-frequency temporal clusters (8 clusters per head) + local block correlation so Sol-Attn routes ~10-20%
    # at tau=1.0..1.5 just like real video latents.
    n_clusters = max(4, min(32, n_blocks // 4))
    centroids_k = torch.randn((1, h, n_clusters, d), generator=g) * 0.85
    centroids_q = centroids_k + torch.randn((1, h, n_clusters, d), generator=g) * 0.25
    assign = (torch.arange(n_blocks) * n_clusters // max(1, n_blocks)) % n_clusters
    # Tile-wise periodic affinity across frames so routing is non-trivial across all shards.
    blk_k = centroids_k[:, :, assign, :] + torch.randn((1, h, n_blocks, d), generator=g) * 0.55
    blk_q = centroids_q[:, :, assign, :] + torch.randn((1, h, n_blocks, d), generator=g) * 0.55
    q = (blk_q.repeat_interleave(BLOCK_SIZE, dim=2) + torch.randn((1, h, seq, d), generator=g) * 0.25).to(torch.bfloat16)
    k = (blk_k.repeat_interleave(BLOCK_SIZE, dim=2) + torch.randn((1, h, seq, d), generator=g) * 0.25).to(torch.bfloat16)
    v = (torch.randn((1, h, seq, d), generator=g) * 0.5).to(torch.bfloat16)
    if heavy_rows:
        # Concentrate query similarity on first 10% of blocks to stress load balance across cores.
        heavy = max(1, seq // 10)
        q[:, :, :heavy, :] = (centroids_k[:, :, :1, :].expand(1, h, heavy, d) * 2.0).to(torch.bfloat16)
    return q, k, v


def _results_sink(default_name: str) -> Path:
    out = os.environ.get("SOL_PERF_JSONL")
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return Path("/tmp") / default_name


def _append_record(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _sol_compute_config(arch, *, lofi: bool):
    # Allow env-flag A/B overrides without rebuilding tests.
    fp32_env = os.environ.get("SOL_PERF_FP32_ACC")
    if fp32_env is not None:
        fp32_acc = fp32_env == "1"
    else:
        fp32_acc = not lofi
    approx_env = os.environ.get("SOL_PERF_EXP_APPROX")
    exp_approx = (approx_env == "1") if approx_env is not None else lofi
    ckc = ttnn.init_device_compute_kernel_config(
        arch,
        math_fidelity=ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2,
        math_approx_mode=exp_approx,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=False,
    )
    return ckc, exp_approx, fp32_acc


def open_sol_ring_runtime(*, fabric_8k: bool = False):
    """Open 4x8 Blackhole Galaxy ring runtime with either default 4K or production 8K fabric router payload."""
    if not fabric_8k:
        rt = open_ring_joint_sdpa_runtime(MESH_CONFIG, trace_region_size=TRACE_REGION_SIZE)
    else:
        router_cfg = ttnn.FabricRouterConfig()
        router_cfg.max_packet_payload_size_bytes = 8192
        ttnn.set_fabric_config(
            ttnn.FabricConfig.FABRIC_1D_RING,
            ttnn.FabricReliabilityMode.STRICT_INIT,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
            router_cfg,
        )
        mesh_shape = ttnn.MeshShape(MESH_CONFIG.tp_size, MESH_CONFIG.sp_size)
        mesh_device = ttnn.open_mesh_device(mesh_shape=mesh_shape, trace_region_size=TRACE_REGION_SIZE)
        full_grid = mesh_device.compute_with_storage_grid_size()
        ccl_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(full_grid.x - 1, full_grid.y - 1))})
        worker_sd = ttnn.SubDevice([ccl_crs])
        sd_id = ttnn.SubDeviceId(0)
        sd_mgr = mesh_device.create_sub_device_manager([worker_sd], 0)
        mesh_device.load_sub_device_manager(sd_mgr)
        mesh_device.set_sub_device_stall_group([sd_id])
        rt = RingJointSDPARuntime(
            mesh_device=mesh_device,
            topology=ttnn.Topology.Ring,
            sp_axis=1,
            tp_axis=0,
            num_links=2,
            sdpa_compute_grid=(MESH_CONFIG.sdpa_cols, MESH_CONFIG.grid_rows),
            ccl_column=MESH_CONFIG.ccl_column,
            worker_sub_device_id=sd_id,
            sub_device_manager_id=sd_mgr,
            ccl_semaphore_handles=create_global_semaphores(mesh_device, ccl_crs, 0, count=3),
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                mesh_device.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False,
                fp32_dest_acc_en=False,
                packer_l1_acc=False,
            ),
        )
    grid = rt.mesh_device.compute_with_storage_grid_size()
    full_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    rt.pooled_ag_semaphores = [ttnn.create_global_semaphore(rt.mesh_device, full_crs, 0) for _ in range(6)]
    rt.fabric_label = "8k" if fabric_8k else "4k"
    ttnn.synchronize_device(rt.mesh_device)
    return rt


@pytest.fixture(scope="module")
def ring_runtime():
    fabric_8k = os.environ.get("SOL_PERF_FABRIC_8K", "0") == "1"
    rt = open_sol_ring_runtime(fabric_8k=fabric_8k)
    yield rt
    close_ring_joint_sdpa_runtime(rt)


def _build_ring_inputs(rt, rows: int, logical_n: int, *, lofi: bool, heavy_rows: bool = False):
    dev = rt.mesh_device
    shape = tuple(dev.shape)
    S = MESH_CONFIG.sp_size
    TP = MESH_CONFIG.tp_size
    H = H_LOCAL * TP
    total_seq = S * rows
    kv_dtype = ttnn.bfloat8_b if lofi else ttnn.bfloat16

    def dims(sp, tp):
        d = [None, None]
        d[rt.sp_axis] = sp
        d[rt.tp_axis] = tp if TP > 1 else None
        return d

    seq_mapper = ttnn.ShardTensor2dMesh(dev, mesh_shape=shape, dims=dims(2, 1))
    buf_mapper = ttnn.ShardTensor2dMesh(dev, mesh_shape=shape, dims=dims(None, 1))

    # Generate H_LOCAL heads and replicate across TP (each TP shard computes identical head distribution).
    q_loc, k_loc, v_loc = _make_coherent_fast(H_LOCAL, total_seq, D, seed=rows + (7 if heavy_rows else 0), heavy_rows=heavy_rows)
    q_full = q_loc.repeat(1, TP, 1, 1)
    k_full = k_loc.repeat(1, TP, 1, 1)
    v_full = v_loc.repeat(1, TP, 1, 1)

    q_tt = ttnn.from_torch(q_full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=seq_mapper)
    k_tt = ttnn.from_torch(k_full, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=seq_mapper)
    v_tt = ttnn.from_torch(v_full, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=seq_mapper)
    buf_k = ttnn.from_torch(torch.zeros((1, H, total_seq, D)), dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=buf_mapper)
    buf_v = ttnn.from_torch(torch.zeros((1, H, total_seq, D)), dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=dev, mesh_mapper=buf_mapper)
    ln_tt = ttnn.from_torch(
        torch.tensor([logical_n], dtype=torch.int64).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
    )
    num_cores = rt.sdpa_compute_grid[0] * rt.sdpa_compute_grid[1]
    density_tt = ttnn.from_torch(
        torch.zeros((1, 1, num_cores, 2), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        mesh_mapper=ttnn.ReplicateTensorToMesh(dev),
    )
    fence_persistent_buffers(dev)
    return q_tt, k_tt, v_tt, buf_k, buf_v, ln_tt, density_tt


def _measure_density(rt, density_tt) -> float:
    host = ttnn.to_torch(ttnn.get_device_tensors(density_tt)[0]).to(torch.int64)
    kept = int(host[..., 0].sum().item())
    total = int(host[..., 1].sum().item())
    return (kept / total) if total > 0 else 0.0


def _call_sol_ring(rt, q, k, v, buf_k, buf_v, logical_n, ln_tt, *, tau, sink_tokens, dense_prefix, lofi, density_stats=None):
    ckc, exp_approx, _ = _sol_compute_config(rt.mesh_device.arch(), lofi=lofi)
    pcfg = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=rt.sdpa_compute_grid,
        q_chunk_size=BLOCK_SIZE,
        k_chunk_size=256,
        exp_approx_mode=exp_approx,
        matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
    )
    return ttnn.transformer.sol_ring_sdpa(
        q,
        k,
        v,
        persistent_output_buffer_k=buf_k,
        persistent_output_buffer_v=buf_v,
        logical_n=logical_n,
        program_config=pcfg,
        scale=D**-0.5,
        compute_kernel_config=ckc,
        dim=2,
        multi_device_global_semaphore=rt.ccl_semaphore_handles,
        num_links=rt.num_links,
        cluster_axis=rt.sp_axis,
        mesh_device=rt.mesh_device,
        topology=rt.topology,
        subdevice_id=rt.worker_sub_device_id,
        ccl_core_grid_offset=(rt.ccl_column, 0),
        use_column_major_ccl=True,
        tau=tau,
        thresh_type="diag",
        band=1,
        sink_tokens=sink_tokens,
        dense_prefix_queries=dense_prefix,
        logical_n_tensor=ln_tt,
        block_size=BLOCK_SIZE,
        pooled_ag_semaphores=rt.pooled_ag_semaphores,
        density_stats=density_stats,
    )


@pytest.mark.parametrize("wp_name", ["5s", "10s", "15s"])
@pytest.mark.parametrize("lofi", [False, True], ids=["bf16_hifi2", "bf8_lofi"])
def test_sol_ring_sdpa_perf(ring_runtime, wp_name, lofi):
    """Op-level traced 160 W benchmark: sol_ring_sdpa vs dense ring SDPA & K/V gather floor."""
    rt = ring_runtime
    rows, logical_n, sink_tokens, (dense_q, dense_k) = RING_WORKING_POINTS[wp_name]
    total_seq = rows * MESH_CONFIG.sp_size
    out_jsonl = _results_sink("sol_ring_sdpa_perf.jsonl")
    q, k, v, buf_k, buf_v, ln_tt, density_tt = _build_ring_inputs(rt, rows, logical_n, lofi=lofi)

    try:
        # 1. K/V ring gather floor
        def gather_fn():
            ttnn.experimental.ring_attention_all_gather_async(
                [k, v],
                persistent_output_buffer=[buf_k, buf_v],
                dim=2,
                multi_device_global_semaphore=rt.ccl_semaphore_handles,
                num_links=rt.num_links,
                cluster_axis=rt.sp_axis,
                mesh_device=rt.mesh_device,
                topology=rt.topology,
                subdevice_id=rt.worker_sub_device_id,
            )

        gather_times = traced_ms(rt.mesh_device, gather_fn)
        gather_med = statistics.median(gather_times)

        # 2. Dense ring SDPA baseline (bf16/HiFi2 & bf8/LoFi)
        dense_ckc = ttnn.init_device_compute_kernel_config(
            rt.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
        )
        dense_cfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=rt.sdpa_compute_grid,
            q_chunk_size=dense_q,
            k_chunk_size=dense_k,
            exp_approx_mode=False,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
        )
        dense_times = traced_ms(
            rt.mesh_device,
            lambda: call_sdpa(
                q, k, v, logical_n, False, False, buf_k, buf_v, dense_cfg, dense_ckc,
                rt.ccl_semaphore_handles, rt.num_links, rt.sp_axis, rt.mesh_device,
                rt.topology, rt.worker_sub_device_id, rt.ccl_column,
            ),
        )
        dense_med = statistics.median(dense_times)

        prec_label = "bf8_lofi" if lofi else "bf16_hifi2"
        _, exp_approx, fp32_acc = _sol_compute_config(rt.mesh_device.arch(), lofi=lofi)
        logger.info(
            f"[SOL_PERF] {wp_name} {prec_label} (fp32_acc={fp32_acc}, exp_approx={exp_approx}): "
            f"gather={gather_med:.3f} ms, dense={dense_med:.3f} ms"
        )
        _append_record(out_jsonl, {
            "kind": "ring_baseline", "fabric": getattr(rt, "fabric_label", "4k"),
            "wp": wp_name, "prec": prec_label,
            "rows": rows, "logical_n": logical_n,
            "gather_ms": round(gather_med, 4), "dense_ms": round(dense_med, 4),
        })

        # 3. Sol-Attn tau sweep (densities ~0.20 down to ~0.05)
        for tau in TAU_SWEEP:
            # First probe exact kept density eagerly (outside trace)
            probe = _call_sol_ring(
                rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                tau=tau, sink_tokens=sink_tokens, dense_prefix=False, lofi=lofi, density_stats=density_tt,
            )
            ttnn.synchronize_device(rt.mesh_device)
            rho = _measure_density(rt, density_tt)
            _free(probe)

            sol_times = traced_ms(
                rt.mesh_device,
                lambda _t=tau: _call_sol_ring(
                    rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                    tau=_t, sink_tokens=sink_tokens, dense_prefix=False, lofi=lofi, density_stats=None,
                ),
            )
            sol_med = statistics.median(sol_times)
            fpu_floor = _raw_fpu_floor_ms(rows, total_seq, rho, cores=110, lofi=lofi)
            roof_frac = fpu_floor / sol_med if sol_med > 0 else 0.0
            sp_dense = dense_med / sol_med if sol_med > 0 else 0.0
            logger.info(
                f"[SOL_PERF] ({getattr(rt, 'fabric_label', '4k')}) {wp_name} {prec_label} tau={tau:.2f} rho={rho:.4f}: "
                f"sol={sol_med:.3f} ms (min={min(sol_times):.3f}) | "
                f"raw_FPU={fpu_floor:.3f} ms (eff={roof_frac*100:.1f}%, 50%_tgt={2*fpu_floor:.3f} ms) | "
                f"vs_dense={sp_dense:.2f}x | vs_gather={sol_med/gather_med:.2f}x"
            )
            _append_record(out_jsonl, {
                "kind": "ring_sol", "fabric": getattr(rt, "fabric_label", "4k"),
                "wp": wp_name, "prec": prec_label,
                "fp32_acc": fp32_acc, "exp_approx": exp_approx,
                "rows": rows, "logical_n": logical_n, "tau": tau, "rho": round(rho, 5),
                "sol_ms": round(sol_med, 4), "sol_min_ms": round(min(sol_times), 4),
                "raw_fpu_ms": round(fpu_floor, 4), "roofline_frac": round(roof_frac, 4),
                "dense_ms": round(dense_med, 4), "gather_ms": round(gather_med, 4),
                "speedup_vs_dense": round(sp_dense, 4),
            })
    finally:
        for t in (q, k, v, buf_k, buf_v, ln_tt, density_tt):
            _free(t)


def _make_prepass_ccl_shim(rt):
    from types import SimpleNamespace

    grid = rt.mesh_device.compute_with_storage_grid_size()
    full_crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    return SimpleNamespace(ccl_cores=full_crs, num_links=rt.num_links, topology=rt.topology)


@pytest.mark.parametrize("wp_name", ["5s", "10s", "15s"])
@pytest.mark.parametrize("lofi", [False, True], ids=["bf16_hifi2", "bf8_lofi"])
def test_main_sol_prepass_baseline(ring_runtime, wp_name, lofi):
    """Compare `main`'s `SolPrepass + sparse_ring_sdpa` total time vs unified `sol_ring_sdpa` on identical inputs."""
    from models.tt_dit.models.transformers.minimax_h3.sol_prepass import SolGeometry, SolPrepass

    rt = ring_runtime
    dev = rt.mesh_device
    rows, logical_n, sink_tokens, _ = RING_WORKING_POINTS[wp_name]
    S = MESH_CONFIG.sp_size
    out_jsonl = _results_sink("main_sol_baseline.jsonl")
    prec_label = "bf8_lofi" if lofi else "bf16_hifi2"
    fabric_label = getattr(rt, "fabric_label", "4k")
    q, k, v, buf_k, buf_v, ln_tt, density_tt = _build_ring_inputs(rt, rows, logical_n, lofi=lofi)
    ccl_shim = _make_prepass_ccl_shim(rt)

    try:
        sparse_ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi if lofi else ttnn.MathFidelity.HiFi2,
            math_approx_mode=lofi,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        sparse_pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=rt.sdpa_compute_grid,
            q_chunk_size=BLOCK_SIZE,
            k_chunk_size=256,
            exp_approx_mode=False,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
        )

        for tau in (0.85, 1.0):
            # 1. Unified sol_ring_sdpa (traced + warm eager)
            probe = _call_sol_ring(
                rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                tau=tau, sink_tokens=sink_tokens, dense_prefix=False, lofi=lofi, density_stats=density_tt,
            )
            ttnn.synchronize_device(dev)
            rho_sol = _measure_density(rt, density_tt)
            _free(probe)

            sol_traced_times = traced_ms(
                dev,
                lambda _t=tau: _call_sol_ring(
                    rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                    tau=_t, sink_tokens=sink_tokens, dense_prefix=False, lofi=lofi, density_stats=None,
                ),
            )
            sol_traced_med = statistics.median(sol_traced_times)

            # 2. main's SolPrepass + sparse_ring_sdpa
            prepass = SolPrepass(
                mesh_device=dev,
                ccl_manager=ccl_shim,
                sp_axis=rt.sp_axis,
                tau=tau,
                band=1,
                dense_prefix_queries=False,
            )
            geo = SolGeometry(shards=S, rows=rows, logical_n=logical_n)
            prepass.prepare(geo, sink_tokens, D**-0.5)
            try:
                # Warmup + density probe (also initializes prepass semaphores & compiles programs)
                routed_w = prepass(q, k, v, scale=D**-0.5, report_density=True)
                rho_main = float(prepass.last_density) if prepass.last_density is not None else 0.0
                out_w = ttnn.transformer.sparse_ring_sdpa(
                    q, k, v, routed_w["block_mask"], routed_w["pooled_k"], routed_w["pooled_v"],
                    persistent_output_buffer_k=buf_k,
                    persistent_output_buffer_v=buf_v,
                    logical_n=logical_n,
                    program_config=sparse_pcfg,
                    scale=D**-0.5,
                    compute_kernel_config=sparse_ckc,
                    dim=2,
                    multi_device_global_semaphore=rt.ccl_semaphore_handles,
                    num_links=rt.num_links,
                    cluster_axis=rt.sp_axis,
                    mesh_device=dev,
                    topology=rt.topology,
                    subdevice_id=rt.worker_sub_device_id,
                    ccl_core_grid_offset=(rt.ccl_column, 0),
                    use_column_major_ccl=True,
                    block_size=BLOCK_SIZE,
                )
                ttnn.synchronize_device(dev)
                _free(out_w)

                # Isolated traced sparse_ring_sdpa on routed_w
                sparse_traced_times = traced_ms(
                    dev,
                    lambda: ttnn.transformer.sparse_ring_sdpa(
                        q, k, v, routed_w["block_mask"], routed_w["pooled_k"], routed_w["pooled_v"],
                        persistent_output_buffer_k=buf_k,
                        persistent_output_buffer_v=buf_v,
                        logical_n=logical_n,
                        program_config=sparse_pcfg,
                        scale=D**-0.5,
                        compute_kernel_config=sparse_ckc,
                        dim=2,
                        multi_device_global_semaphore=rt.ccl_semaphore_handles,
                        num_links=rt.num_links,
                        cluster_axis=rt.sp_axis,
                        mesh_device=dev,
                        topology=rt.topology,
                        subdevice_id=rt.worker_sub_device_id,
                        ccl_core_grid_offset=(rt.ccl_column, 0),
                        use_column_major_ccl=True,
                        block_size=BLOCK_SIZE,
                    ),
                )
                sparse_traced_med = statistics.median(sparse_traced_times)
                for t in routed_w.values():
                    _free(t)

                # Isolated warm eager SolPrepass
                prepass_times = []
                for _ in range(REPS):
                    t0 = time.perf_counter()
                    r_tmp = prepass(q, k, v, scale=D**-0.5, report_density=False)
                    ttnn.synchronize_device(dev)
                    prepass_times.append((time.perf_counter() - t0) * 1e3)
                    for t in r_tmp.values():
                        _free(t)
                prepass_med = statistics.median(prepass_times)

                # End-to-end warm eager SolPrepass + sparse_ring_sdpa (as main runs it — SolPrepass is eager-only)
                total_eager_times = []
                for _ in range(REPS):
                    t0 = time.perf_counter()
                    r_tmp = prepass(q, k, v, scale=D**-0.5, report_density=False)
                    o_tmp = ttnn.transformer.sparse_ring_sdpa(
                        q, k, v, r_tmp["block_mask"], r_tmp["pooled_k"], r_tmp["pooled_v"],
                        persistent_output_buffer_k=buf_k,
                        persistent_output_buffer_v=buf_v,
                        logical_n=logical_n,
                        program_config=sparse_pcfg,
                        scale=D**-0.5,
                        compute_kernel_config=sparse_ckc,
                        dim=2,
                        multi_device_global_semaphore=rt.ccl_semaphore_handles,
                        num_links=rt.num_links,
                        cluster_axis=rt.sp_axis,
                        mesh_device=dev,
                        topology=rt.topology,
                        subdevice_id=rt.worker_sub_device_id,
                        ccl_core_grid_offset=(rt.ccl_column, 0),
                        use_column_major_ccl=True,
                        block_size=BLOCK_SIZE,
                    )
                    ttnn.synchronize_device(dev)
                    total_eager_times.append((time.perf_counter() - t0) * 1e3)
                    _free(o_tmp)
                    for t in r_tmp.values():
                        _free(t)
                total_eager_med = statistics.median(total_eager_times)
                main_sum_med = prepass_med + sparse_traced_med
                spd_vs_eager = total_eager_med / sol_traced_med
                spd_vs_sum = main_sum_med / sol_traced_med

                logger.info(
                    f"[MAIN_SOL_BASE] ({fabric_label}) {wp_name} {prec_label} tau={tau:.2f} "
                    f"rho(main/sol)={rho_main:.4f}/{rho_sol:.4f} | "
                    f"main_total_eager={total_eager_med:.3f} ms (prepass={prepass_med:.3f} + sparse_traced={sparse_traced_med:.3f} = {main_sum_med:.3f}) | "
                    f"sol_ring_traced={sol_traced_med:.3f} ms | "
                    f"speedup_vs_main_sol={spd_vs_eager:.2f}x (vs sum={spd_vs_sum:.2f}x)"
                )
                _append_record(out_jsonl, {
                    "kind": "main_sol_baseline",
                    "fabric": fabric_label,
                    "wp": wp_name,
                    "prec": prec_label,
                    "tau": tau,
                    "rho_main": round(rho_main, 5),
                    "rho_sol": round(rho_sol, 5),
                    "main_prepass_ms": round(prepass_med, 4),
                    "main_sparse_traced_ms": round(sparse_traced_med, 4),
                    "main_sum_ms": round(main_sum_med, 4),
                    "main_total_eager_ms": round(total_eager_med, 4),
                    "sol_ring_traced_ms": round(sol_traced_med, 4),
                    "speedup_vs_main_sol": round(spd_vs_eager, 4),
                    "speedup_vs_main_sum": round(spd_vs_sum, 4),
                })
            finally:
                prepass._release_state()
    finally:
        for t in (q, k, v, buf_k, buf_v, ln_tt, density_tt):
            _free(t)


@pytest.mark.parametrize("stress_kind", ["dense_prefix", "heavy_rows"])
def test_sol_ring_sdpa_stress_perf(ring_runtime, stress_kind):
    """Load-balance stress benchmarks at 10s (dense prefix queries & skewed heavy rows)."""
    rt = ring_runtime
    rows, logical_n, sink_tokens, _ = RING_WORKING_POINTS["10s"]
    total_seq = rows * MESH_CONFIG.sp_size
    out_jsonl = _results_sink("sol_ring_sdpa_perf.jsonl")
    heavy = stress_kind == "heavy_rows"
    dense_prefix = stress_kind == "dense_prefix"
    q, k, v, buf_k, buf_v, ln_tt, density_tt = _build_ring_inputs(rt, rows, logical_n, lofi=False, heavy_rows=heavy)
    try:
        probe = _call_sol_ring(
            rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
            tau=1.0, sink_tokens=sink_tokens, dense_prefix=dense_prefix, lofi=False, density_stats=density_tt,
        )
        ttnn.synchronize_device(rt.mesh_device)
        rho = _measure_density(rt, density_tt)
        _free(probe)
        times = traced_ms(
            rt.mesh_device,
            lambda: _call_sol_ring(
                rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                tau=1.0, sink_tokens=sink_tokens, dense_prefix=dense_prefix, lofi=False, density_stats=None,
            ),
        )
        med = statistics.median(times)
        fpu_floor = _raw_fpu_floor_ms(rows, total_seq, rho, cores=110, lofi=False)
        logger.info(
            f"[SOL_STRESS] 10s {stress_kind} rho={rho:.4f}: sol={med:.3f} ms | "
            f"raw_FPU={fpu_floor:.3f} ms (eff={fpu_floor/med*100:.1f}%)"
        )
        _append_record(out_jsonl, {
            "kind": "ring_stress", "stress": stress_kind, "wp": "10s",
            "rho": round(rho, 5), "sol_ms": round(med, 4),
            "raw_fpu_ms": round(fpu_floor, 4), "roofline_frac": round(fpu_floor / med, 4),
        })
    finally:
        for t in (q, k, v, buf_k, buf_v, ln_tt, density_tt):
            _free(t)


def test_sol_ring_sdpa_tracy_profile(ring_runtime):
    """Signpost-gated Tracy capture of one warm sol_ring_sdpa call (5s & 15s, bf16/HiFi2 & bf8/LoFi)."""
    from tracy import signpost

    rt = ring_runtime
    dev = rt.mesh_device
    for wp_name in ("5s", "15s"):
        rows, logical_n, sink_tokens, _ = RING_WORKING_POINTS[wp_name]
        for lofi in (False, True):
            prec = "bf8_lofi" if lofi else "bf16_hifi2"
            q, k, v, buf_k, buf_v, ln_tt, _ = _build_ring_inputs(rt, rows, logical_n, lofi=lofi)
            try:
                # Warmup (outside signpost)
                out_w = _call_sol_ring(
                    rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                    tau=1.0, sink_tokens=sink_tokens, dense_prefix=False, lofi=lofi,
                )
                ttnn.synchronize_device(dev)
                _free(out_w)
                ttnn.ReadDeviceProfiler(dev)

                tag = f"sol_ring_{wp_name}_{prec}"
                signpost(f"{tag}_start")
                out = _call_sol_ring(
                    rt, q, k, v, buf_k, buf_v, logical_n, ln_tt,
                    tau=1.0, sink_tokens=sink_tokens, dense_prefix=False, lofi=lofi,
                )
                ttnn.synchronize_device(dev)
                signpost(f"{tag}_stop")
                ttnn.ReadDeviceProfiler(dev)
                _free(out)
            finally:
                for t in (q, k, v, buf_k, buf_v, ln_tt):
                    _free(t)


@pytest.fixture(scope="module")
def sc_device():
    dev = ttnn.open_device(device_id=0, trace_region_size=TRACE_REGION_SIZE)
    yield dev
    ttnn.close_device(dev)


@pytest.mark.parametrize("seq_len", SINGLE_CHIP_SEQS)
@pytest.mark.parametrize("lofi", [False, True], ids=["bf16_hifi2", "bf8_lofi"])
def test_sol_single_chip_perf(sc_device, seq_len, lofi):
    """Single-chip compute-only traced perf (`sol_sdpa`, SP=1, 120 cores) isolating pure compute efficiency."""
    dev = sc_device
    out_jsonl = _results_sink("sol_ring_sdpa_perf.jsonl")
    grid = dev.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    kv_dtype = ttnn.bfloat8_b if lofi else ttnn.bfloat16
    q_h, k_h, v_h = _make_coherent_fast(H_LOCAL, seq_len, D, seed=seq_len)
    q_tt = ttnn.from_torch(q_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    k_tt = ttnn.from_torch(k_h, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    v_tt = ttnn.from_torch(v_h, dtype=kv_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    density_tt = ttnn.from_torch(
        torch.zeros((1, 1, num_cores, 2), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
    )
    try:
        ckc, exp_approx, fp32_acc = _sol_compute_config(dev.arch(), lofi=lofi)
        pcfg = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=grid,
            q_chunk_size=BLOCK_SIZE,
            k_chunk_size=256,
            exp_approx_mode=exp_approx,
            matmul_math_fidelity=ttnn.MathFidelity.LoFi if lofi else None,
        )
        # Probe density
        out_p = ttnn.transformer.sol_sdpa(
            q_tt, k_tt, v_tt, tau=1.0, thresh_type="diag", scale=D**-0.5,
            logical_n=seq_len, band=1, sink_tokens=0, block_size=BLOCK_SIZE,
            program_config=pcfg, compute_kernel_config=ckc, density_stats=density_tt,
        )
        ttnn.synchronize_device(dev)
        host = ttnn.to_torch(density_tt).to(torch.int64)
        rho = int(host[..., 0].sum().item()) / max(1, int(host[..., 1].sum().item()))
        _free(out_p)

        times = traced_ms(
            dev,
            lambda: ttnn.transformer.sol_sdpa(
                q_tt, k_tt, v_tt, tau=1.0, thresh_type="diag", scale=D**-0.5,
                logical_n=seq_len, band=1, sink_tokens=0, block_size=BLOCK_SIZE,
                program_config=pcfg, compute_kernel_config=ckc,
            ),
        )
        med = statistics.median(times)
        fpu_floor = _raw_fpu_floor_ms(seq_len, seq_len, rho, cores=num_cores, lofi=lofi)
        prec = "bf8_lofi" if lofi else "bf16_hifi2"
        logger.info(
            f"[SOL_SC_PERF] sc_{seq_len} {prec} (cores={num_cores}, rho={rho:.4f}): "
            f"sol={med:.3f} ms | raw_FPU={fpu_floor:.3f} ms (eff={fpu_floor/med*100:.1f}%, 50%_tgt={2*fpu_floor:.3f} ms)"
        )
        _append_record(out_jsonl, {
            "kind": "single_chip_sol", "seq_len": seq_len, "prec": prec,
            "cores": num_cores, "fp32_acc": fp32_acc, "exp_approx": exp_approx,
            "rho": round(rho, 5), "sol_ms": round(med, 4),
            "raw_fpu_ms": round(fpu_floor, 4), "roofline_frac": round(fpu_floor / med, 4),
        })
    finally:
        for t in (q_tt, k_tt, v_tt, density_tt):
            _free(t)
