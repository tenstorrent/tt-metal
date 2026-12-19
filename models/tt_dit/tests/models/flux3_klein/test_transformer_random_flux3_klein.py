# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device bring-up of the FLUX 3 Klein DiT with random weights: builds the transformer on the mesh, runs full
denoising-step forwards at the served sizes and reports their time. Needs no checkpoint."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.flux3_klein.transformer_flux3_klein import (
    IN_CHANNELS,
    TILE,
    Flux3KleinSequenceLayout,
    Flux3KleinTransformer,
    timestep_inputs,
)
from ....parallel.config import DiTGParallelConfigNoCFG, ParallelFactor
from ....parallel.manager import CCLManager
from ....pipelines.flux3_klein.packing import image_ids, latent_shape, pad_rows, text_ids
from ....utils import tensor
from ....utils.test import ring_params_4k, ring_params_8k

# KLEIN_FABRIC_8K=1 runs at Blackhole's 8 KB fabric packets, to profile the same test there.
RING_PARAMS = ring_params_8k if os.environ.get("KLEIN_FABRIC_8K") else ring_params_4k

# The pipeline pads a prompt to its text bucket (512 for a short prompt, which attends ~80 rows).
TEXT_ROWS = int(os.environ.get("KLEIN_TEXT_ROWS", "512"))
TEXT_VALID = 80
FORWARDS = int(os.environ.get("KLEIN_FORWARDS", "4"))


def fill_random(module, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)
    for parameter in module._all_parameters():
        parameter.load_torch_tensor(torch.randn(parameter.total_shape, generator=generator) * 0.02)
    module._mark_loaded()


def upload_rows(rows: torch.Tensor, device, sp: int, sp_axis: int, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    rows = pad_rows(rows, ttnn.core.roundup(rows.shape[0], sp * TILE))
    return tensor.from_torch(rows[None], device=device, dtype=dtype, mesh_axes=[None, sp_axis, None])


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [{**RING_PARAMS, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("size", [1024, 2048, 4096])
@pytest.mark.parametrize("num_links", [1, 2])
def test_transformer_random(*, mesh_device: ttnn.MeshDevice, size: int, num_links: int) -> None:
    tp_axis, sp_axis = 0, 1
    mesh_shape = tuple(mesh_device.shape)
    ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=ttnn.Topology.Ring)
    parallel = DiTGParallelConfigNoCFG(
        tensor_parallel=ParallelFactor(factor=mesh_shape[tp_axis], mesh_axis=tp_axis),
        sequence_parallel=ParallelFactor(factor=mesh_shape[sp_axis], mesh_axis=sp_axis),
    )
    transformer = Flux3KleinTransformer(flow_map=True, device=mesh_device, ccl_manager=ccl, parallel_config=parallel)
    t0 = time.time()
    fill_random(transformer)
    logger.info(f"random weights loaded in {time.time() - t0:.1f} s")

    sp = transformer.sp_factor
    h, w = latent_shape(size, size)
    layout = Flux3KleinSequenceLayout(sp, {"image": h * w, "image_cond": 0, "text": TEXT_ROWS}, TEXT_VALID)
    plan = transformer.prepare_plan(layout, {"image": image_ids(h, w), "text": text_ids(TEXT_ROWS)})

    text = upload_rows(torch.randn(TEXT_ROWS, IN_CHANNELS["text"]), mesh_device, sp, sp_axis)
    text_embedded = transformer.embed_text(text)
    image = upload_rows(torch.randn(h * w, IN_CHANNELS["image"]), mesh_device, sp, sp_axis)
    t_embed, t_ref_embed = timestep_inputs(0.9, 0.85)

    def scalar(value: torch.Tensor) -> ttnn.Tensor:
        return tensor.from_torch(value, device=mesh_device, dtype=ttnn.float32, mesh_axes=[None, None])

    t_tt, t_ref_tt = scalar(t_embed), scalar(t_ref_embed)
    times = []
    for i in range(FORWARDS):
        t0 = time.time()
        out = transformer(
            image_tokens=image,
            text_embedded=text_embedded,
            image_cond_embedded=None,
            t_embed=t_tt,
            t_ref_embed=t_ref_tt,
            plan=plan,
        )
        ttnn.synchronize_device(mesh_device)
        times.append(time.time() - t0)
        logger.info(f"{size}x{size} links={num_links} forward {i}: {times[-1] * 1000:.1f} ms")
        if i == 0:
            result = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
            logger.info(f"output shape {tuple(result.shape)} std {result.std():.4f}")
            assert torch.isfinite(result).all(), "non-finite output"
        ttnn.deallocate(out)

    warm = sorted(times[1:])[len(times[1:]) // 2]
    logger.info(f"RESULT {size}x{size} links={num_links}: warm step {warm * 1000:.1f} ms, 16 steps ~{16 * warm:.2f} s")
    plan.deallocate()
    transformer.deallocate_weights()
