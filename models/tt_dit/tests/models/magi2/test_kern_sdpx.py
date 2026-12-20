# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Temporary (stage 9 kern-sdpx, not for the PR): the preview's ring SDPA op alone at the full-size shape in the
model's configurations (PreviewAttention._sdpa_config: score_bound, interleave_pv, stream_scores; LP also LoFi, bf8
K / V, one Q chunk per core, matmul_row_sums), swept over SDPAProgramConfig.math_exp_tiles.

One CFG sequence (SDPX_TOKENS, default 57,612 tokens), 24 heads x 128, SP 8 x TP 4, q / k RMS-normed with gain 1.7,
the checkpoint's sinks. SDPX_PRECS "lossless,lp"; SDPX_TILES the math_exp_tiles values per precision (default
"0,1,2,3,4,8"; the first is the reference). Per value: traced ms per call (SDPX_TRACE_N calls per trace, min of 3
replays) and whether the output is byte-identical to the first value's. SDPX_SOAK > 0: that many traced back-to-back
calls of each value (replayed SDPX_SOAK_REPLAYS times), every output compared with the reference. SDPX_ENVS: "name:VAR=VAL,VAR=VAL;name2:..."
variants of the op's build-time environment (DEV ablations), each over SDPX_TILES."""

import json
import math
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.tests.models.magi2.common import FULL_SIZE
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH

pytestmark = FULL_SIZE


@MESH
@pytest.mark.timeout(3600)
def test_ring_sdpa_math_exp(mesh_device):
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as ops
    from models.tt_dit.models.transformers.magi2.layers_magi2 import (
        sdpa_auto_chunks_extra,
        sdpa_setup,
        sdpa_single_chunk,
    )
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import SDPA_K_CHUNK, sdpa_rounded_bound
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.magi2.test_ops_magi2 import CHECKPOINT_SINKS, NUM_LINKS, SP_AXIS, TP_AXIS
    from models.tt_dit.utils import tensor

    tokens, heads, d, tile = int(os.environ.get("SDPX_TOKENS", "57612")), 24, 128, 32
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (tile * sp)) * tile * sp
    rows_local, hl = padded // sp, heads // tp
    scale = d**-0.5
    trace_n = int(os.environ.get("SDPX_TRACE_N", "10"))
    soak = int(os.environ.get("SDPX_SOAK", "0"))
    soak_replays = int(os.environ.get("SDPX_SOAK_REPLAYS", "5"))
    tiles_list = [int(t) for t in os.environ.get("SDPX_TILES", "0,1,2,3,4,8").split(",") if t]
    # SDPX_ENVS: ";"-separated variants of environment assignments the op reads at program build ("" = as is), each
    # run over SDPX_TILES with the program cache cleared, e.g. "base;TT_SDPA_DEV_COMMIT_MATH_ONLY=1"
    envs = []
    for item in os.environ.get("SDPX_ENVS", "base").split(";"):
        name, _, assigns = item.partition(":")
        envs.append((name, dict(a.split("=", 1) for a in assigns.split(",") if a)))
    axes = [None, TP_AXIS, SP_AXIS, None]
    g = mesh_device.compute_with_storage_grid_size()
    ccl = CCLManager(mesh_device=mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Ring)

    gen = torch.Generator().manual_seed(7)
    host = [torch.randn(1, heads, padded, d, generator=gen) for _ in range(3)]
    for t in host[:2]:
        t.mul_(1.7 / t.pow(2).mean(-1, keepdim=True).sqrt())
    host = [t.bfloat16() for t in host]
    for t in host:
        t[:, :, tokens:] = 0
    qn = host[0][0, :, :tokens].float().norm(dim=-1).max().item()
    kn = host[1][0, :, :tokens].float().norm(dim=-1).max().item()
    bound = sdpa_rounded_bound(qn * kn * scale)
    q, k16, v16 = (tensor.from_torch(t, device=mesh_device, mesh_axes=axes) for t in host)
    k8, v8 = ttnn.typecast(k16, ttnn.bfloat8_b), ttnn.typecast(v16, ttnn.bfloat8_b)
    sink = ops.sink_tensor(CHECKPOINT_SINKS, scale, mesh_device, TP_AXIS)

    def config(prec: str, tiles: int):
        ccl_cores = 2 * NUM_LINKS
        extra = max(g.x - ccl_cores, 0)
        q_chunk, width, use_extra = sdpa_auto_chunks_extra(rows_local, hl, g.x, g.y - 1, extra)
        k_chunk = int(os.environ.get("SDPX_K", SDPA_K_CHUNK))
        if use_extra:  # the score bound: one Q chunk per core where it does not add busiest-core work
            cores = g.x * (g.y - 1) + extra
            per_core = math.ceil(hl * math.ceil(rows_local / tile / (q_chunk // tile)) / cores)
            qt = sdpa_single_chunk(rows_local, hl, cores, per_core * (q_chunk // tile))
            if qt:
                q_chunk = qt * tile
        pc, compute, offset = sdpa_setup(mesh_device, q_chunk=q_chunk, k_chunk=k_chunk, reserve="row",
                                         worker=(width, g.y - 1) if width else None, extra=use_extra,
                                         ccl_cores=ccl_cores)  # fmt: skip
        pc.score_bound = bound
        pc.interleave_pv = True
        pc.stream_scores = True
        if prec == "lp":
            compute = ttnn.init_device_compute_kernel_config(
                mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                fp32_dest_acc_en=False, packer_l1_acc=False)  # fmt: skip
            pc.matmul_row_sums = True
        pc.math_exp_tiles = tiles
        pc.accumulate_in_place = os.environ.get("SDPX_INPLACE", "0") == "1"
        return pc, compute, offset, f"{prec} q{q_chunk} k{k_chunk} w{width} extra{use_extra} bound{bound}"

    # Under the device profiler (TT_METAL_PROFILER_MID_RUN_DUMP=1): SDPX_REPS untraced calls per variant, no trace /
    # soak, the op order in sdpx_ops.json for ksdpa_prof.py (its first call per variant is the compile, dropped).
    profiling = os.environ.get("TT_METAL_PROFILER_MID_RUN_DUMP") == "1"
    reps = int(os.environ.get("SDPX_REPS", "3"))
    res, op_order = {}, []
    for prec in [p for p in os.environ.get("SDPX_PRECS", "lossless,lp").split(",") if p]:
        kk, vv = (k8, v8) if prec == "lp" else (k16, v16)
        ref = None
        for (env_name, env), tiles in [(e, t) for e in envs for t in tiles_list]:
            old_env = {key: os.environ.get(key) for key in env}
            os.environ.update(env)
            mesh_device.clear_program_cache()
            pc, compute, offset, desc = config(prec, tiles)

            def call():
                return ops.ring_attention_with_sink(q, kk, vv, sink, ccl_manager=ccl, sp_axis=SP_AXIS,
                                                    logical_n=tokens, scale=scale, program_config=pc,
                                                    compute_kernel_config=compute,
                                                    ccl_core_grid_offset=offset)  # fmt: skip

            key = f"{prec}/{env_name}/k{tiles}"
            entry = {"config": desc}
            try:
                y = call()  # compile
                ttnn.synchronize_device(mesh_device)
                out = tensor.to_torch(y, mesh_axes=axes)[:, :heads, :tokens]
                ttnn.deallocate(y)
                if ref is None:
                    ref = out
                entry["bit_identical"] = bool(torch.equal(out, ref))
                if not entry["bit_identical"]:
                    x, y = ref.flatten().double(), out.flatten().double()
                    entry["pcc_ref"] = round(torch.corrcoef(torch.stack([x, y]))[0, 1].item(), 7)
                    entry["max_abs_diff"] = round((x - y).abs().max().item(), 5)
                if profiling:
                    for _ in range(reps):
                        ttnn.deallocate(call())
                    ttnn.synchronize_device(mesh_device)
                    op_order.append([key, 1 + reps])
                    ttnn.ReadDeviceProfiler(mesh_device)
                    res[key] = entry
                    logger.info(f"SDPX {key}: {entry}")
                    for k_, v_ in old_env.items():
                        if v_ is None:
                            os.environ.pop(k_, None)
                        else:
                            os.environ[k_] = v_
                    continue
                tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                ys = [call() for _ in range(trace_n)]
                ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                tt = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                    tt.append((time.perf_counter() - t0) * 1000 / trace_n)
                entry["traced_ms"] = round(min(tt), 3)
                entry["trace_identical"] = all(
                    torch.equal(tensor.to_torch(t, mesh_axes=axes)[:, :heads, :tokens], ref) for t in ys[-2:]
                )
                ttnn.release_trace(mesh_device, tid)
                for t in ys:
                    ttnn.deallocate(t)
                if soak:
                    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                    ys = []
                    for _ in range(soak):
                        y = call()
                        ys.append(y)
                        if len(ys) > 2:  # keep the last two; the trace reuses the freed buffers
                            ttnn.deallocate(ys.pop(0))
                    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                    bad = 0
                    t0 = time.perf_counter()
                    for _ in range(soak_replays):
                        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                        bad += sum(not torch.equal(tensor.to_torch(t, mesh_axes=axes)[:, :heads, :tokens], ref)
                                   for t in ys)  # fmt: skip
                    entry["soak_calls"] = soak * soak_replays
                    entry["soak_s"] = round(time.perf_counter() - t0, 1)
                    entry["soak_mismatches"] = bad
                    ttnn.release_trace(mesh_device, tid)
                    for t in ys:
                        ttnn.deallocate(t)
            except Exception as e:  # noqa: BLE001 - recorded
                entry["err"] = f"{type(e).__name__}: {str(e)[:300]}"
            res[key] = entry
            logger.info(f"SDPX {key}: {entry}")
            for k_, v_ in old_env.items():
                if v_ is None:
                    os.environ.pop(k_, None)
                else:
                    os.environ[k_] = v_
        mesh_device.clear_program_cache()
    logger.info(f"SDPX SUMMARY {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "sdpx.json"), "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.join(out_dir, "sdpx_ops.json"), "w") as f:
            json.dump(op_order, f)
    # SDPX_WRONG_OK: variant names (comma-separated) whose outputs may differ (DEV timing ablations)
    wrong_ok = set(os.environ.get("SDPX_WRONG_OK", "").split(","))
    bad = [k for k, e in res.items() if "err" in e or (k.split("/")[1] not in wrong_ok and (
           not e.get("bit_identical") or not e.get("trace_identical", profiling) or e.get("soak_mismatches", 0)))]  # fmt: skip
    assert not bad, f"variants failed: {bad}"
