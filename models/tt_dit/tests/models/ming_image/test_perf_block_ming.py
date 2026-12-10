# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Stage 4 helper: one Ming DiT main block (layers.1, real weights) at 2048x2048 (16768 padded unified tokens) on
the 4x8 mesh (SP 4 axis 0, TP 8 axis 1), timed warm for several implementation variants in one process.

MING_BLOCK_VARIANTS="base;name:ENV=VAL,ENV2=VAL2;..." — each variant sets those environment variables while its
block is built and run (the block reads its experiment flags from the environment), so A/B runs share one device
session. Per variant: PERF|block_<name>|<s> (median of MING_BLOCK_REPEATS warm calls), PCC / RMSE vs the CPU
reference output (bf16 bars) and vs the first variant's output. With MING_PROFILE=1 under Tracy, one signposted
window `block_<name>_start/_stop` per variant. The mesh opens on the 1D ring fabric with a Ring-topology CCL manager,
as the pipeline (MING_FABRIC=line: line fabric, Linear). MING_NUM_LINKS sets the CCL links (default 2).
"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.ming_image.transformer_ming_image import (
    MingImageTransformer,
    MingImageTransformerBlock,
    MingPrecision,
)
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor as tensor_utils
from models.tt_dit.utils.substate import substate
from models.tt_dit.utils.test import line_params_req_exact_devices, ring_params_req_exact_devices

from models.tt_dit.tests.models.ming_image.test_transformer import MING_REF, MING_REF_DIT, _load, _metrics, _parallel, _state

RING = os.environ.get("MING_FABRIC", "ring") == "ring"
FABRIC = ring_params_req_exact_devices if RING else line_params_req_exact_devices
DEVICE_PARAMS = [{**FABRIC, "l1_small_size": 32768}]
# MING_SP_AXIS=1: SP 8 on axis 1, TP 4 on axis 0 (the Wan layout) instead of SP 4 x TP 8
MESH = (
    [pytest.param((4, 8), 1, 0, id="4x8sp8tp4")]
    if os.environ.get("MING_SP_AXIS", "0") == "1"
    else [pytest.param((4, 8), 0, 1, id="4x8sp4tp8")]
)
REPEATS = int(os.environ.get("MING_BLOCK_REPEATS", "5"))
PROFILE = os.environ.get("MING_PROFILE", "0") == "1"


def _variants() -> list[tuple[str, dict[str, str]]]:
    out = []
    for item in os.environ.get("MING_BLOCK_VARIANTS", "base").split(";"):
        item = item.strip()
        if not item:
            continue
        name, _, flags = item.partition(":")
        env = dict(kv.split("=", 1) for kv in flags.split(",") if kv)
        out.append((name, env))
    return out


class _Env:
    def __init__(self, env: dict[str, str]) -> None:
        self.env, self.old = env, {}

    def __enter__(self):
        for k, v in self.env.items():
            self.old[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.parametrize(("mesh_device", "sp_axis", "tp_axis"), MESH, indirect=["mesh_device"])
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
def test_perf_block(mesh_device, sp_axis, tp_axis) -> None:
    if not (MING_REF_DIT / "manifest.json").exists():
        pytest.skip(f"no 2048 DiT reference in {MING_REF_DIT}")
    logger.info(f"TT_METAL_TDP_LIMIT_WATTS={os.environ.get('TT_METAL_TDP_LIMIT_WATTS')} ring={RING}")
    parallel = _parallel(mesh_device, sp_axis, tp_axis)
    ccl = CCLManager(
        mesh_device=mesh_device,
        num_links=int(os.environ.get("MING_NUM_LINKS", "2")),
        topology=ttnn.Topology.Ring if RING else ttnn.Topology.Linear,
    )
    config, state = _state()
    model = MingImageTransformer.from_config(
        config, mesh_device=mesh_device, ccl_manager=ccl, parallel_config=parallel, precision=MingPrecision()
    )  # host helpers only (no weights)
    text_len = _load(MING_REF, "p0_directvlm_out").shape[1]
    geo = model.prepare_geometry(latent_h=256, latent_w=256, text_len=text_len)
    image_len, cap_len, uni = geo["image_len"], geo["caption_len"], geo["unified_padded"]
    valid = image_len + cap_len
    seq = [None, sp_axis, tp_axis]

    x_ref = _load(MING_REF_DIT, "p0_s0_layer00_out").float()
    y_ref = _load(MING_REF_DIT, "p0_s0_layer01_out").float()
    xp = torch.nn.functional.pad(x_ref, (0, 0, 0, uni - x_ref.shape[1]))[:, :uni]
    x = tensor_utils.from_torch(xp, device=mesh_device, mesh_axes=seq, dtype=ttnn.float32)
    adaln = tensor_utils.from_torch(_load(MING_REF_DIT, "p0_s0_t_emb").float().reshape(1, 1, -1), device=mesh_device)
    cos, sin = geo["unified_rope"]
    block_state = substate(state, "layers.1")
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    first = None
    failed = []
    for name, env in _variants():
        with _Env(env):
            blk = MingImageTransformerBlock(
                dim=config["dim"],
                num_heads=config["n_heads"],
                ffn_dim=int(config["dim"] / 3 * 8),
                norm_eps=config["norm_eps"],
                modulation=True,
                ring=True,
                mesh_device=mesh_device,
                ccl_manager=ccl,
                parallel_config=parallel,
                padding_config=model.layers[0].padding_config,
                precision=MingPrecision.parse(os.environ.get("MING_PRECISION")),  # a variant may set MING_PRECISION
            )
            blk.load_torch_state_dict(dict(block_state))
            call = lambda: blk(x, cos=cos, sin=sin, adaln_input=adaln, logical_n=valid)  # noqa: E731
            t = time.time()
            try:
                out = call()
                sync()
            except RuntimeError as e:  # e.g. circular buffers beyond L1 for a chunk size: report, try the next one
                logger.info(f"RESULT|block|{name}|env={env}|ERROR|{str(e).splitlines()[0][:300]}")
                blk.deallocate_weights()
                failed.append(name)
                continue
            t_first = time.time() - t
            times = []
            for _ in range(REPEATS):
                t = time.time()
                out = call()
                sync()
                times.append(time.time() - t)
            med = float(np.median(times)) if times else t_first
            logger.info(f"PERF|block_{name}|{med:.5f}")
            logger.info(f"RESULT|block|{name}|env={env}|times_ms={[round(s * 1000, 2) for s in times]}|first_s={t_first:.1f}")
            if PROFILE:
                from tracy import signpost

                ttnn.ReadDeviceProfiler(mesh_device)
                signpost(f"block_{name}_start")
                out = call()
                sync()
                signpost(f"block_{name}_stop")
                ttnn.ReadDeviceProfiler(mesh_device)
            y = tensor_utils.to_torch(out, mesh_axes=seq).float()[:, :valid]
            p, r = _metrics(y_ref[:, :valid], y)
            ok = p >= 0.9999 and r <= 0.01
            logger.info(f"RESULT|block|{name}|vs_cpu_ref|pcc={p:.6f}|rrmse={r * 100:.3f}%|{'PASS' if ok else 'FAIL'}")
            if not ok:
                failed.append(name)
            if first is None:
                first = y
            else:
                p0, r0 = _metrics(first, y)
                logger.info(f"RESULT|block|{name}|vs_first_variant|pcc={p0:.7f}|rrmse={r0 * 100:.4f}%|INFO")
            blk.deallocate_weights()
            del out
    assert not failed, f"variants below the bars vs the CPU reference: {failed}"
