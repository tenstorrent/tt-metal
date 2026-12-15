# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Profile a complete MoE block, including streaming combine.

Use the same gate, input batch and weights on all builds. Use separate
processes per weight-reader mode, since the device caches the expert plan.
"""

import gc
import json
import os
import hashlib
import socket
import subprocess
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MESHES, MODELS
from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import (
    BlockCase,
    _mesh_dims,
    _Run,
    _spread,
    _traced_times,
)
from tt_py_test_utils_common.moe_block_op_checks import BLOCK_OPS, PERF_RUNS, median_us

P2 = ((0, 0, 2560), (1, 2560, 5120))
P4 = ((0, 0, 2560), (1, 2560, 5120), (2, 5120, 7680), (3, 7680, 10240))
STAGE_CHUNKS = {
    "8x4": [(2560, None), (5120, None), (10240, None)],
    "2x4": [(1280, None), (2560, None), (5120, None)],
    "xy4": [(2560, None), (5120, P2), (10240, P4)],
}
SWEEP = [("dsv41_flash", "8x4", [(2048, None), (2560, None), (5120, None), (8192, None)])] + [
    (m, s, STAGE_CHUNKS[s]) for m in ("glm53", "kimi_k3", "kimi_k3_1", "mistral_large_4", "minimax_m4") for s in ("8x4", "xy4")
] + [(m, "2x4", STAGE_CHUNKS["2x4"]) for m in ("glm53","mistral_large_4","minimax_m3")]
ONLY = os.environ.get("E2E_ONLY")  # (comma-separated model-stage ids)
if ONLY:
    SWEEP = [s for s in SWEEP if f"{s[0]}-{s[1]}" in ONLY.split(",")]
BURST_S = float(os.environ.get("E2E_BURST_S", "4"))


def extra_l1(params):
    return dict(params, l1_small_size=params["l1_small_size"]+1024)

def _params():
    out = []
    for model, mesh, chunks in SWEEP:
        shape, make_params, topology = MESHES[mesh]
        out.append(
            pytest.param(
                model,
                mesh,
                chunks,
                shape,
                make_params(**extra_l1(MODELS[model].mesh_params())),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
                id=f"{model}-{mesh}",
            )
        )
    return out


def _plan_counts(block):
    """Read the last split of the untimed warmup. Layout from common/kernels/combine_plan_words.hpp."""
    try:
        parts = ttnn.get_device_tensors(block.last_head.plan)
        chips = len(parts)
        a = int(block.accumulators)
        words = torch.stack([ttnn.to_torch(t).flatten().long() for t in parts])
        demand = words[:, 64:1088].reshape(chips, 32, 32)[:, :a, :chips].clone()
        local = int(words[:, 16:16+a].sum())
        remote = int(words[:, 8:16].sum())
        if int(demand.sum()) != remote:
            demand[torch.arange(chips), :, torch.arange(chips)] = 0
        assert remote == int(demand.sum()) == int(words[:, :8].sum()), (remote, int(demand.sum()))
        hist = torch.bincount(demand.reshape(-1)).tolist()
        hist[0] -= chips * a
        return dict(chips=chips, accumulators=a, splits=int(block.splits), local=local, remote=remote, hist=hist)
    except Exception as exc:
        return {"error": str(exc)[:240]}


def _smi():
    """tt-smi snapshot -> per chip {aiclk, power, tdp, ddr} (None on any failure)."""
    try:
        r = subprocess.run(["tt-smi", "-s", "--snapshot_no_tty"], capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout)
    except Exception as e:
        return {"error": str(e)[:200]}
    out = []

    def h(v):
        try:
            return int(v, 16) if isinstance(v, str) else v
        except Exception:
            return v

    for dev in d.get("device_info", []):
        t = dev.get("telemetry", {})
        s = dev.get("smbus_telem", {})
        out.append(
            dict(
                aiclk=t.get("aiclk"),
                power=t.get("power"),
                asic_temp=t.get("asic_temperature"),
                ddr=h(s.get("DDR_SPEED") or s.get("SMBUS_TX_DDR_SPEED")),
                tdp_max=h(s.get("TDP_LIMIT_MAX") or s.get("SMBUS_TX_TDP_LIMIT_MAX")),
            )
        )
    return out


class _BgSmi:
    def __init__(self):
        try:
            self.p = subprocess.Popen(
                ["tt-smi", "-s", "--snapshot_no_tty"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
        except OSError:
            self.p = None

    def result(self):
        if self.p is None:
            return {"error": "tt-smi unavailable"}
        try:
            outp, _ = self.p.communicate(timeout=90)
            d = json.loads(outp)
        except Exception as e:
            self.p.kill()
            return {"error": str(e)[:200]}
        return [
            dict(aiclk=dev.get("telemetry", {}).get("aiclk"), power=dev.get("telemetry", {}).get("power"))
            for dev in d.get("device_info", [])
        ]


def _burst(run, mesh_device, verify, key):
    """Wall us per replay of the block captured alone (no barrier), replays queued back to back; and a tt-smi snapshot
    taken while they run."""
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    y = run()
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)  # (warm)
    # a short probe sizes the burst
    t0 = time.perf_counter()
    for _ in range(10):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    per = (time.perf_counter() - t0) / 10
    n = max(20, int(BURST_S / max(per, 1e-5)))
    smi = _BgSmi()
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    wall = time.perf_counter() - t0
    tel = smi.result()
    if ("kimi_k3_1-xy4" in key or "kimi_k3-xy4" in key or "glm53-xy4-default-10240" in key):
        from models.demos.deepseek_v3_d_p.tests.moe_block.clock_probe import probe
        probe(mesh_device, tid, key)
    ttnn.release_trace(mesh_device, tid)
    verify(y)
    ttnn.deallocate(y)
    return wall / n * 1e6, n, tel


@pytest.mark.parametrize("model, mesh, chunks, mesh_device, device_params", _params(), indirect=["mesh_device", "device_params"])
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(5400)
def test_moe_block_e2e_sweep(model, mesh, chunks, mesh_device, device_params):
    m = MODELS[model]
    R, C = tuple(mesh_device.shape)

    # Repeated routed experts, as in the Kimi and M4 cases. Gate generation
    # precedes the experts in each of these three seeded models.
    import models.demos.deepseek_v3_d_p.tests.moe_block.block_cases as cases
    full = cases._bf16_experts

    def short(n, hidden, inter, g):
        pool = full(min(n, 16), hidden, inter, g)
        return [pool[i % len(pool)] for i in range(n)]

    try:
        if model in ("dsv41_flash", "glm53", "mistral_large_4"):
            cases._bf16_experts = short
        sd = m.state_dict(R * C).copy()
        sd["gate_weights"] = sd["gate_weights"].copy()
    finally:
        cases._bf16_experts = full
    payload = ttnn.get_tt_fabric_max_payload_size_bytes()
    assert payload == m.mesh_params()["fabric_payload_size"], payload
    if model == "glm53":
        assert payload == 6208
    for route in (os.environ.get("GATES","default").split(",") if model == "glm53" else ["default"]):
        _run_case(model, mesh, chunks, mesh_device, sd, route, info=_smi(), payload=payload)


def _run_case(model, mesh, chunks, mesh_device, state, route, info, payload):
    from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
    m = MODELS[model]
    R,C = tuple(mesh_device.shape)
    H = m.cfg.EMB_SIZE
    sd = dict(state, gate_weights=state["gate_weights"].copy())
    if route != "default":
        assert model in ("glm53","dsv41_flash") and route in ("uniform", "hot")
        bias = torch.zeros_like(sd["gate_weights"]["e_score_correction_bias"])
        if route == "hot":
            # One boosted expert per group of local experts.
            bias[::bias.numel() // (R*C)] = 0.12 if model == "glm53" else 0.30
        sd["gate_weights"]["e_score_correction_bias"] = bias
    print("BUILD",os.environ["LEG"],model,mesh,route,payload,flush=True)
    ffn = mbf.TtMoEBlockFfn(mesh_device, m.cfg, layer_idx=m.layer, state_dict=sd)
    if os.getenv("PRIME_K3_HEAD") == "1" and model == "kimi_k3" and mesh == "xy4":
        # Reproduce the switch without timing large chunks. Keep the adapter's packed
        # weights alive and release temporary block resources as in the full sweep.
        large_block = ffn._block(10240, 4)
        ffn._weights(large_block)
        print("PRIMED", list(ffn._heads), flush=True)
        mbf.release_blocks(mesh_device)
    errors = []
    for chunk, packed in reversed(chunks):
        if route != "default" and chunk < (10240 if mesh=="xy4" else 5120):
            continue
        if os.getenv("SIZES") and str(chunk) not in os.environ["SIZES"].split(","):
            continue
        variant = os.environ["LEG"]
        ttnn.synchronize_device(mesh_device)
        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
        logger.info(f"PROFILE_BEGIN {variant} {model} {chunk} {route}")
        case = BlockCase(model, mesh, chunk, chunks=packed)
        tag = f"{variant} {case.id}"
        x_tt = run = None
        t1 = time.time()
        try:
            x = (torch.randn(chunk, H, generator=torch.Generator().manual_seed(7)) * m.x_scale).to(torch.bfloat16)
            x_tt = ttnn.from_torch(
                x.reshape(1, 1, chunk, H),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=_mesh_dims(case)),
            )
            run = _Run(ffn, x_tt, None, 0.0)
            if packed:
                run.F = len(packed)
                block = ffn._block(chunk, run.F)
                run.meta = block._meta_tensor(forward_words(list(packed), run.F))
            y = run()
            counts = _plan_counts(ffn._block(chunk, run.F))
            from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import _to_host

            yt = _to_host(y, mesh_device, chunk, H, case)
            sample = yt[::max(1, chunk // 32)].float().contiguous()
            assert torch.isfinite(yt).all()
            def hash_full(x):
                return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()
            full_hash=hash_full(yt)
            def verify(y):
                assert hash_full(_to_host(y, mesh_device, chunk, H, case)) == full_hash, "post-burst mismatch"
            key=f"{variant}-{model}-{mesh}-{route}-{chunk}"
            sample.numpy().tofile(os.path.join(os.environ["PROFILE_DIR"],key+".f32"))
            head=ffn._block(chunk, run.F).last_head
            top_k = m.cfg.NUM_EXPERTS_PER_TOKEN
            routes = torch.cat([
                ttnn.to_torch(t).reshape(-1, 2 * top_k).long() for t in ttnn.get_device_tensors(head.routing_rows)
            ])
            ids = routes[:, :top_k] & 0xffff
            pairs = ((ids << 16) | (routes[:, top_k:] & 0xffff)).sort(1).values
            pairs[ids[:, 0] >= m.cfg.NUM_ROUTED_EXPERTS] = -1
            # Undo the head's chip and row-block order before discarding padding.
            # test_moe_block_padding._owner_rows uses the same layout.
            loops = max(1, ffn._block(chunk, run.F).row_blocks)
            physical = hash_full(pairs)
            logical = pairs.reshape(R, C, loops, -1, top_k).transpose(1, 2).reshape(R, -1, top_k)
            live = logical[:, :chunk // R]
            route_hash = hash_full(live)
            active_experts = int((live[live >= 0] >> 16).unique().numel())
            del yt
            digest = hashlib.sha256(sample.numpy().tobytes()).hexdigest()
            ttnn.deallocate(y)
            ttnn.synchronize_device(mesh_device)
            setup_s = time.time() - t1
            t = _traced_times(run, mesh_device)
            logger.info(f"E2E {tag} traced: " + _spread(t))
            # With limited landing capacity the planner can split the block.
            # The profiler appends one replay at a time. Sum its programs before taking medians.
            calls = {}
            for op in BLOCK_OPS:
                if not t.get(op):
                    continue
                k, rem = divmod(len(t[op]), PERF_RUNS)
                assert k and not rem, (op, len(t[op]))
                calls[op] = k
                t[op] = [sum(t[op][i:i+k]) for i in range(0, len(t[op]), k)]
            assert "routed_experts_combine" in calls, calls
            wall_us, n, tel = _burst(run, mesh_device, verify, key)
            res = dict(
                tree=variant, key=key, payload=payload, full_hash=full_hash, route_hash=route_hash,
                physical_hash=physical, active_experts=active_experts, top_k=top_k,
                replays=PERF_RUNS, svc_env=os.getenv("MOE_FLAT_SVC_GU"),
                sample_hash=digest,
                host=socket.gethostname(),
                hardware=info[0] if isinstance(info, list) and info else info,
                speeds=sorted({d["ddr"] or 0 for d in info}) if isinstance(info, list) else [],
                limits=sorted({d["tdp_max"] or 0 for d in info}) if isinstance(info, list) else [],
                route=route,
                id=case.id,
                model=model,
                stage=mesh,
                chunk=chunk,
                packed=len(packed) if packed else 1,
                plan_counts=counts,
                plan_note=str(ffn._block(chunk, run.F).plan.note), feeders=int(os.environ["MOE_AB_FEEDERS"]),
                calls_per_replay=calls,
                ops_us={op: round(median_us(t[op]), 1) for op in BLOCK_OPS if t.get(op)},
                minmax={op: [round(min(t[op]) / 1e3, 1), round(max(t[op]) / 1e3, 1)] for op in BLOCK_OPS if t.get(op)},
                other_us=round(sum(t.get("other", [])) / 1e3 / PERF_RUNS, 1),
                wall_us=round(wall_us, 1),
                burst_n=n,
                telemetry=tel,
                setup_s=round(setup_s, 1),
                drisc_env=os.environ.get("MOE_FLAT_DRISC_GU"),
                mpfe_env=os.environ.get("MOE_DRISC_MPFE"),
            )
            print("E2E_RESULT " + json.dumps(res), flush=True)
            if os.getenv("PROFILE_DIR"):
                with open(os.path.join(os.environ["PROFILE_DIR"], "timings.jsonl"), "a") as out:
                    print(json.dumps(res), file=out)
        except Exception as e:
            errors.append((tag, str(e)[:300]))
            logger.exception(f"E2E_ERROR {tag}")
        finally:
            del run
            if x_tt is not None:
                ttnn.deallocate(x_tt)
            gc.collect()
            mbf.release_blocks(mesh_device)
    del ffn
    gc.collect()
    mbf.release_blocks(mesh_device)
    assert not errors, errors
