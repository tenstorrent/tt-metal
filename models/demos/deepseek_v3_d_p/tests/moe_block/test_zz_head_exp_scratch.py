# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch (not committed): moe_head alone on the 4x4 [RING, RING] carve, one mesh bring-up, variants A/B in-process.

The head only (shared expert + router weights, no routed experts), traced device time of moe_head. Variants are
MOE_HEAD_EXP bitmasks (host -> the kernels' named arg `local_exp`); a program-cache clear rebuilds the head per variant.
Perf only. Env: HEAD_EXP_VARIANTS="0,1" (the bitmasks), HEAD_EXP_ROUNDS=2 (A/B rounds), HEAD_EXP_REPLAYS=5,
HEAD_EXP_TOKENS=5120.
"""
import os
import sys
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_words_slab

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tests/ttnn/unit_tests/operations/experimental/moe_block"))
from block_cases import MESHES  # noqa: E402
from block_cases import MODELS as BLOCK_MODELS  # noqa: E402
from head_tail_lb_cases import MODELS as HEAD_MODELS  # noqa: E402
from head_tail_lb_cases import Weights  # noqa: E402
from op_checks import BLOCK_OPS, median_us, traced_op_device_times  # noqa: E402

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block
MESH = "xy4-sp1"
SP_AXIS = 1
TOKENS = int(os.environ.get("HEAD_EXP_TOKENS", "5120"))
VARIANTS = [int(v) for v in os.environ.get("HEAD_EXP_VARIANTS", "0,1").split(",")]
ROUNDS = int(os.environ.get("HEAD_EXP_ROUNDS", "2"))
REPLAYS = int(os.environ.get("HEAD_EXP_REPLAYS", "5"))
HEAD_OPS = {"moe_head": BLOCK_OPS["moe_head"]}
PAIRS = {"glm53": "glm53", "kimi_k3": "k3"}  # block_cases model -> head_tail_lb_cases model


PAYLOADS = [int(p) for p in os.environ["HEAD_EXP_PAYLOADS"].split(",")] if os.environ.get("HEAD_EXP_PAYLOADS") else [0]


def _mesh_params(m, payload):
    mp = dict(BLOCK_MODELS[m].mesh_params())
    if payload:
        mp["fabric_payload_size"] = payload
    return mp


def _params():
    shape, make_params, topology = MESHES[MESH]
    return [
        pytest.param(
            m,
            shape,
            make_params(**_mesh_params(m, p)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
            id=f"{m}-p{p}" if p else m,
        )
        for m in PAIRS
        for p in PAYLOADS
    ]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("model, mesh_device, device_params", _params(), indirect=["mesh_device", "device_params"])
def test_head_exp_scratch(model, mesh_device, device_params):
    bm, hm = BLOCK_MODELS[model], HEAD_MODELS[PAIRS[model]]
    R, C = tuple(mesh_device.shape)
    dtypes = moe_block_utils.MoEDtypes()
    if os.environ.get("HEAD_EXP_SHARED_DTYPE"):  # (a probe: the shared expert's weight format)
        dtypes.shared_weights = getattr(ttnn, os.environ["HEAD_EXP_SHARED_DTYPE"])
    if os.environ.get("HEAD_EXP_FIDELITY"):  # (a probe: the shared expert's math fidelity)
        dtypes.shared_fidelity = getattr(ttnn.MathFidelity, os.environ["HEAD_EXP_FIDELITY"])
    cfg = moe_block_utils.MoEBlockConfig(chunk_tokens=TOKENS, num_links=2, persist_l1_small=True)
    cfg.sp_axis = SP_AXIS
    cfg.words_slab_bytes = moe_block_words_slab(bm.cfg)
    res = moe_block_utils.MoEBlockResources(mesh_device, hm.dims(), cfg, dtypes)
    try:
        plan = moe_block_utils.moe_block_plan(
            res,
            dtypes=dtypes,
            accumulators=None,
            max_tokens_per_expert=max(TOKENS, 256),
            layout=moe_block_utils.FlatLayoutOptions(),
            combine=moe_block_utils.CombineConfig(),
        )
        A = plan.accumulators
    except Exception as e:  # noqa: BLE001
        logger.info(f"no block plan ({str(e).splitlines()[0][:120]}): accumulators 11")
        A = 11
    fit = moe_block_utils.plan_moe_head(res, dtypes, A, None)
    assert fit.ok, fit.reason
    lay = fit.planned[0].layout
    logger.info(f"HEADEXP payload {ttnn.get_tt_fabric_max_payload_size_bytes()} B")
    logger.info(
        f"HEADEXP {model} {TOKENS}: plan {lay}, A {A}, predicted {fit.planned[0].predicted_us:.0f} us {fit.note}"
    )
    w = Weights(hm, 3)
    f32 = lambda t: None if t is None else ttnn.from_torch(t, dtype=ttnn.float32)  # noqa: E731
    tw = ttnn.experimental.moe_block.prepare_moe_head_weights(
        f32(w.gate),
        f32(w.up),
        f32(w.down),
        f32(w.latent_down),
        f32(w.router),
        f32(w.bias),
        resources=res,
        dtypes=dtypes,
        accumulators=A,
    )
    x = torch.randn(TOKENS, hm.H, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x.reshape(1, 1, TOKENS, hm.H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=(3, 2)),
    )
    head = lambda: ttnn.experimental.moe_block.moe_head(
        x_tt, tw, resources=res, dtypes=dtypes, accumulators=A
    )  # noqa: E731
    if os.environ.get("HEAD_EXP_PROFILE"):  # (device profiler on: each variant once, untraced, then the profile)
        for v in VARIANTS:
            os.environ["MOE_HEAD_EXP"] = str(v)
            mesh_device.clear_program_cache()
            for _ in range(2):
                head()
                ttnn.synchronize_device(mesh_device)
            ttnn.ReadDeviceProfiler(mesh_device)
        res.release()
        return
    results = {v: [] for v in VARIANTS}
    for rnd in range(ROUNDS):
        for v in VARIANTS:
            os.environ["MOE_HEAD_EXP"] = str(v)
            mesh_device.clear_program_cache()
            head()  # (compile + warm)
            ttnn.synchronize_device(mesh_device)
            tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            head()
            ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
            t = traced_op_device_times(mesh_device, tid, REPLAYS, HEAD_OPS)["moe_head"]
            ttnn.release_trace(mesh_device, tid)
            results[v].append(median_us(t))
            logger.info(f"HEADEXP {model} {TOKENS} round {rnd} exp {v}: moe_head {results[v][-1]:.1f} us")
    base = sorted(results[VARIANTS[0]])[len(results[VARIANTS[0]]) // 2]
    for v in VARIANTS:
        med = sorted(results[v])[len(results[v]) // 2]
        logger.info(
            f"HEADEXP {model} {TOKENS} exp {v}: "
            + " ".join(f"{u:.1f}" for u in results[v])
            + f" us -> {med - base:+.1f}"
        )
    os.environ.pop("MOE_HEAD_EXP", None)
    res.release()
