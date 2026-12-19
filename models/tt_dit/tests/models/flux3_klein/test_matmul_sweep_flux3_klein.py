# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sweep FLUX 3 Klein DiT matmul blockings on a Wormhole Galaxy inside the model, timing whole warm forwards with
random weights. One op family per run:
  mmrs - proj_out, fused matmul + reduce-scatter (fused_mmrs_configs on the device grid)
  qkv  - to_qkv, all-gather + matmul (N=2304 per device)
  mlp  - proj_mlp, all-gather + matmul + SwiGLU (N=4608 per device)
Each candidate replaces the table entries of the size's single-stage and early image M; candidates whose programs do
not fit are reported and skipped."""

import itertools
import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.flux3_klein.transformer_flux3_klein import (
    IN_CHANNELS,
    Flux3KleinSequenceLayout,
    Flux3KleinTransformer,
    timestep_inputs,
)
from ....parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.flux3_klein.packing import image_ids, latent_shape, reference_ids, text_ids
from ....utils import matmul, tensor
from ....utils.test import ring_params_4k
from .test_transformer_random_flux3_klein import TEXT_ROWS, TEXT_VALID, fill_random, upload_rows

# KLEIN_COND_ROWS adds a square reference of that many tokens (4096 = 1 MP, 16384 = 4 MP), to sweep reference lengths.
COND_ROWS = int(os.environ.get("KLEIN_COND_ROWS", "0"))
K, HIDDEN_N = 3072, 3072
AGMM_N = {"qkv": 2304, "mlp": 4608}
LIMIT = int(os.environ.get("KLEIN_SWEEP_LIMIT", "0"))


def subblock(m_blk: int, n_blk: int) -> tuple[int, int]:
    """Largest output subblock (<= 4 tiles, fp32 dest) dividing the block, preferring width."""
    best = (1, 1)
    for h, w in itertools.product((1, 2, 4), (1, 2, 4)):
        if h * w <= 4 and m_blk % h == 0 and n_blk % w == 0 and (h * w, w) > (best[0] * best[1], best[1]):
            best = (h, w)
    return best


def candidates(op: str):
    if op == "mmrs":
        for grid_y, m, k, n in itertools.product((7, 6), (2, 4, 8), (4, 8), (4, 8, 12)):
            yield (grid_y, m, k, n, *subblock(m, n))
    else:
        n_blocks = (3, 6, 9, 12) if op == "qkv" else (6, 8, 9, 12, 16, 18)
        for m, k, n in itertools.product((2, 4, 6, 8), (4, 8), n_blocks):
            yield (None, m, k, n, *subblock(m, n))


def stage_ms(size: int) -> tuple[int, int]:
    h, w = latent_shape(size, size)
    return (h * w + COND_ROWS + TEXT_ROWS) // 8, (h * w) // 8


@pytest.mark.timeout(14400)
@pytest.mark.parametrize("device_params", [{**ring_params_4k, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("size", [1024, 2048, 4096])
@pytest.mark.parametrize("op", ["mmrs", "qkv", "mlp"])
def test_matmul_sweep(*, mesh_device: ttnn.MeshDevice, size: int, op: str) -> None:
    tp_axis, sp_axis = 0, 1
    mesh_shape = tuple(mesh_device.shape)
    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    parallel = DiTGParallelConfigNoCFG(
        tensor_parallel=ParallelFactor(factor=mesh_shape[tp_axis], mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=mesh_shape[sp_axis], mesh_axis=sp_axis),
    )
    transformer = Flux3KleinTransformer(flow_map=True, device=mesh_device, ccl_manager=ccl, parallel_config=parallel)
    fill_random(transformer)

    sp = transformer.sp_factor
    h, w = latent_shape(size, size)
    layout = Flux3KleinSequenceLayout(sp, {"image": h * w, "image_cond": COND_ROWS, "text": TEXT_ROWS}, TEXT_VALID)
    ids = {"image": image_ids(h, w), "text": text_ids(TEXT_ROWS)}
    cond_embedded = None
    if COND_ROWS:
        side = int(COND_ROWS**0.5)
        ids["image_cond"] = reference_ids(side, side, 0)
        cond_embedded = transformer.embed_image_cond(
            upload_rows(torch.randn(COND_ROWS, IN_CHANNELS["image_cond"]), mesh_device, sp, sp_axis)
        )
    plan = transformer.prepare_plan(layout, ids)
    text_embedded = transformer.embed_text(
        upload_rows(torch.randn(TEXT_ROWS, IN_CHANNELS["text"]), mesh_device, sp, sp_axis)
    )
    image = upload_rows(torch.randn(h * w, IN_CHANNELS["image"]), mesh_device, sp, sp_axis)
    t_embed, t_ref_embed = timestep_inputs(0.9, 0.85)
    t_tt = tensor.from_torch(t_embed, device=mesh_device, dtype=ttnn.float32, mesh_axes=[None, None])
    t_ref_tt = tensor.from_torch(t_ref_embed, device=mesh_device, dtype=ttnn.float32, mesh_axes=[None, None])

    def forward() -> float:
        t0 = time.time()
        out = transformer(
            image_tokens=image,
            text_embedded=text_embedded,
            image_cond_embedded=cond_embedded,
            t_embed=t_tt,
            t_ref_embed=t_ref_tt,
            plan=plan,
        )
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)
        return time.time() - t0

    device_grid = mesh_device.compute_with_storage_grid_size()
    # KLEIN_SWEEP_SINGLE_ONLY leaves the early image M, which every text bucket shares, at its table entry.
    ms = stage_ms(size)[:1] if os.environ.get("KLEIN_SWEEP_SINGLE_ONLY") else stage_ms(size)

    def apply(candidate) -> None:
        grid_y, m, k, n, sh, sw = candidate
        if op == "mmrs":
            table = matmul.fused_mmrs_configs.setdefault(device_grid, {})
            config = matmul.FusedMMRSConfig(ttnn.CoreCoord(device_grid.x, grid_y), m, k, n, sh, sw, None, 1)
            for M in ms:
                table[(M, K, HIDDEN_N)] = config
        else:
            for M in ms:
                grid = (device_grid.x, device_grid.y - (2 if M <= 1152 else 1))
                matmul._grid_config_lookup.setdefault(grid, {})[(M, K, AGMM_N[op])] = (m, k, n, (sh, sw))

    baseline = forward()
    forward()
    baseline = min(forward() for _ in range(2))
    logger.info(f"SWEEP {size} {op} baseline: {baseline * 1000:.1f} ms")

    results = []
    for i, candidate in enumerate(candidates(op)):
        if LIMIT and i >= LIMIT:
            break
        apply(candidate)
        try:
            forward()
            step = min(forward() for _ in range(2))
        except Exception as err:
            logger.warning(f"SWEEP {size} {op} {candidate}: failed: {str(err).splitlines()[0][:120]}")
            continue
        results.append((step, candidate))
        logger.info(f"SWEEP {size} {op} {candidate}: {step * 1000:.1f} ms")

    logger.info(f"RANKED {size} {op} baseline: {baseline * 1000:.1f} ms")
    for step, candidate in sorted(results)[:8]:
        logger.info(f"RANKED {size} {op} {candidate}: {step * 1000:.1f} ms")
    plan.deallocate()
    transformer.deallocate_weights()
