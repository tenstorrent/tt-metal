# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""DEV ONLY (stage 9 kern-rsum, not for the PR): the preview's ring SDPA op alone at the full-size shape, in the
model's lossless and low-precision configurations, timed per variant.

One CFG sequence (KSDPA_TOKENS, default 57,612 tokens: 7,232 rows per device), 24 heads x 128, SP 8 x TP 4, q / k
RMS-normed with gain 1.7 (|q| = |k| = 1.7 sqrt(d), as after the model's norms), score_bound from the inputs, the
checkpoint's sinks. Configs as PreviewAttention._sdpa_config: lossless HiFi2 bf16 K / V; LP LoFi bf8 K / V and one
Q chunk per core.

KSDPA_PRECS: "lossless,lp". KSDPA_VARIANTS: comma (or "+") separated "name" or "name:VAR=VAL;VAR=VAL" (environment
variables the op reads when it builds its program, e.g. TT_SDPA_FX_ABLATE=2), each run in every precision with the
program cache cleared. Per variant: host-timed calls (KSDPA_REPS, min / mean ms) and, with KSDPA_TRACE=1, a traced
loop (ms per call); PCC and RMSE/std vs the precision's first variant and vs fp32 torch on sampled rows. Under the
device profiler (prof step) KSDPA_REPS is the profiled call count; the op order is written to ksdpa_ops.json."""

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


def _metrics(out: torch.Tensor, expected: torch.Tensor) -> list[float]:
    a, b = expected.flatten().double(), out.flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    return [round(pcc, 7), round((torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item(), 6)]


def _variants() -> list[tuple[str, dict]]:
    out = []
    for item in [s for s in os.environ.get("KSDPA_VARIANTS", "base").replace("+", ",").split(",") if s]:
        name, _, assigns = item.partition(":")
        out.append((name, dict(a.split("=", 1) for a in assigns.split(";") if a)))
    return out


@MESH
@pytest.mark.timeout(1800)
def test_ring_sdpa_kern(mesh_device):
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

    tokens, heads, d, tile = int(os.environ.get("KSDPA_TOKENS", "57612")), 24, 128, 32
    sp, tp = tuple(mesh_device.shape)[SP_AXIS], tuple(mesh_device.shape)[TP_AXIS]
    padded = -(-tokens // (tile * sp)) * tile * sp
    rows_local, hl = padded // sp, heads // tp
    scale = d**-0.5
    reps = int(os.environ.get("KSDPA_REPS", "10"))
    traced = os.environ.get("KSDPA_TRACE", "1") == "1"
    profiling = os.environ.get("TT_METAL_PROFILER_MID_RUN_DUMP") == "1"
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
    rows = torch.randperm(tokens, generator=gen)[:1024].sort().values

    def expected_for(kv8: bool) -> torch.Tensor:
        kk, vv = host[1], host[2]
        if kv8:
            kk, vv = (tensor.to_torch(ttnn.typecast(t, ttnn.bfloat16), mesh_axes=axes) for t in (k8, v8))
        outs = []
        for h in range(heads):
            qh, kh, vh = host[0][0, h, :tokens].float(), kk[0, h, :tokens].float(), vv[0, h, :tokens].float()
            s = torch.cat([(qh[rows] @ kh.T) * scale, CHECKPOINT_SINKS[h].expand(len(rows), 1)], dim=-1)
            outs.append(torch.softmax(s, dim=-1)[:, :tokens] @ vh)
        return torch.stack(outs).unsqueeze(0)

    def config(prec: str):
        """PreviewAttention._sdpa_config for this row count (lossless; LP: single_k_chunk = SDPA_K_CHUNK)."""
        ccl_cores = 2 * NUM_LINKS
        extra = max(g.x - ccl_cores, 0)
        q_chunk, width, use_extra = sdpa_auto_chunks_extra(rows_local, hl, g.x, g.y - 1, extra)
        k_chunk = int(os.environ.get("KSDPA_K", SDPA_K_CHUNK))
        if prec == "lp" and use_extra:
            cores = g.x * (g.y - 1) + extra
            per_core = math.ceil(hl * math.ceil(rows_local / tile / (q_chunk // tile)) / cores)
            qt = sdpa_single_chunk(rows_local, hl, cores, per_core * (q_chunk // tile))
            if qt:
                q_chunk = qt * tile
        q_chunk = int(os.environ.get(f"KSDPA_Q_{prec.upper()}", q_chunk))
        pc, compute, offset = sdpa_setup(mesh_device, q_chunk=q_chunk, k_chunk=k_chunk, reserve="row",
                                         worker=(width, g.y - 1) if width else None, extra=use_extra,
                                         ccl_cores=ccl_cores)  # fmt: skip
        pc.score_bound = bound
        pc.interleave_pv = os.environ.get("KSDPA_IL", "0") == "1"
        pc.stream_scores = os.environ.get("KSDPA_STREAM", "0") == "1"
        pc.matmul_row_sums = os.environ.get("KSDPA_MMS", "0") == "1"
        if prec == "lp":
            compute = ttnn.init_device_compute_kernel_config(
                mesh_device.arch(), math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False,
                fp32_dest_acc_en=False, packer_l1_acc=False)  # fmt: skip
        desc = f"{prec} q{q_chunk} k{k_chunk} w{width} extra{use_extra} bound{bound} il{pc.interleave_pv} st{pc.stream_scores} mms{pc.matmul_row_sums}"
        return pc, compute, offset, desc

    def traced_ms(call, n: int = 10) -> float:
        """ms per call of a traced loop of n calls (min of 3 replays)."""
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        ys = [call() for _ in range(n)]
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
        tt = []
        for _ in range(3):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            tt.append((time.perf_counter() - t0) * 1000 / n)
        ttnn.release_trace(mesh_device, tid)
        for t in ys:
            ttnn.deallocate(t)
        return round(min(tt), 3)

    res, op_order = {}, []
    for prec in [p for p in os.environ.get("KSDPA_PRECS", "lossless,lp").split(",") if p]:
        kv8 = prec == "lp"
        kk, vv = (k8, v8) if kv8 else (k16, v16)
        expected = expected_for(kv8) if os.environ.get("KSDPA_REF", "1") == "1" else None
        first = None
        for name, env in _variants():
            old = {key: os.environ.get(key) for key in env}
            os.environ.update(env)
            mesh_device.clear_program_cache()
            pc, compute, offset, desc = config(prec)

            def call():
                return ops.ring_attention_with_sink(q, kk, vv, sink, ccl_manager=ccl, sp_axis=SP_AXIS,
                                                    logical_n=tokens, scale=scale, program_config=pc,
                                                    compute_kernel_config=compute,
                                                    ccl_core_grid_offset=offset)  # fmt: skip

            key = f"{prec}/{name}"
            try:
                y = call()  # compile
                ttnn.synchronize_device(mesh_device)
                times = []
                for _ in range(reps):
                    ttnn.deallocate(y)
                    t0 = time.perf_counter()
                    y = call()
                    ttnn.synchronize_device(mesh_device)
                    times.append((time.perf_counter() - t0) * 1000)
                op_order.append([key, 1 + reps])
                entry = {"config": desc, "env": env, "ms_min": round(min(times), 3),
                         "ms_mean": round(sum(times) / len(times), 3)}  # fmt: skip
                out = tensor.to_torch(y, mesh_axes=axes).float()[:, :heads, rows]
                ttnn.deallocate(y)
                if profiling and os.environ.get("KSDPA_TRACE_PROF", "0") == "1":
                    # one replay of a traced loop of 10 calls: back-to-back gaps in the device profile
                    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                    ys = [call() for _ in range(10)]
                    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
                    ttnn.release_trace(mesh_device, tid)
                    for t in ys:
                        ttnn.deallocate(t)
                    op_order.append([key + "/trace", 10])
                if traced and not profiling:
                    try:
                        entry["traced_ms"] = traced_ms(call)
                    except Exception as e:  # noqa: BLE001 - recorded
                        entry["traced_ms"] = f"err {type(e).__name__}: {str(e)[:200]}"
                if first is None:
                    first = out
                else:
                    entry["vs_first"] = _metrics(out, first)
                    entry["bit_identical_first"] = bool(torch.equal(out, first))
                if expected is not None:
                    entry["vs_torch"] = _metrics(out, expected)
                res[key] = entry
            except Exception as e:  # noqa: BLE001 - recorded
                res[key] = f"err {type(e).__name__}: {str(e)[:300]}"
            for name_, value in old.items():
                if value is None:
                    os.environ.pop(name_, None)
                else:
                    os.environ[name_] = value
            if profiling:
                ttnn.ReadDeviceProfiler(mesh_device)  # one dump per variant keeps the buffer from filling
            logger.info(f"KSDPA VARIANT {key}: {res[key]}")
    mesh_device.clear_program_cache()
    logger.info(f"KSDPA SUMMARY {json.dumps(res)}")
    out_dir = os.environ.get("MAGI2_OUTPUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "ksdpa.json"), "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.join(out_dir, "ksdpa_ops.json"), "w") as f:
            json.dump(op_order, f)
    bad = [n for n, r in res.items() if isinstance(r, str)]
    assert not bad, f"variants failed: {bad}"
