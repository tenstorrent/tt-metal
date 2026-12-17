# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sweep ring SDPA (q_chunk, k_chunk) for the FLUX 3 Klein DiT on a mesh, timing whole warm forwards with random
weights. Each candidate is applied to every block's attention in one process; candidates whose programs do not fit
are reported and skipped."""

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
from ....pipelines.flux3_klein.packing import image_ids, latent_shape, text_ids
from ....utils import tensor
from ....utils.test import ring_params_4k
from .test_transformer_random_flux3_klein import TEXT_ROWS, TEXT_VALID, fill_random, upload_rows

Q_CHUNKS = tuple(int(v) for v in os.environ.get("KLEIN_Q", "64,128,256").split(","))
K_CHUNKS = tuple(int(v) for v in os.environ.get("KLEIN_K", "128,256,512").split(","))
# Compute kernel variants as fidelity_dest, e.g. "hifi2_fp32,lofi_bf16"; the model default is hifi2_fp32.
KERNELS = tuple(os.environ.get("KLEIN_SDPA_KERNELS", "hifi2_fp32").split(","))
MM_KERNELS = tuple(os.environ.get("KLEIN_MM_KERNELS", "hifi2_fp32").split(","))
FIDELITIES = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}


def attentions(transformer):
    blocks = [*transformer.single_blocks]
    for mode in ("image", "image_cond", "text"):
        blocks += [*getattr(transformer.early, mode)]
    return [b.attn for b in blocks]


@pytest.mark.timeout(14400)
@pytest.mark.parametrize("device_params", [{**ring_params_4k, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("size", [1024, 2048, 4096])
def test_ring_sdpa_sweep(*, mesh_device: ttnn.MeshDevice, size: int) -> None:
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
    layout = Flux3KleinSequenceLayout(sp, {"image": h * w, "image_cond": 0, "text": TEXT_ROWS}, TEXT_VALID)
    plan = transformer.prepare_plan(layout, {"image": image_ids(h, w), "text": text_ids(TEXT_ROWS)})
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
            image_cond_embedded=None,
            t_embed=t_tt,
            t_ref_embed=t_ref_tt,
            plan=plan,
        )
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(out)
        return time.time() - t0

    def kernel_config(kernel: str, **kwargs) -> ttnn.WormholeComputeKernelConfig:
        fidelity, dest = kernel.split("_")
        return ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=FIDELITIES[fidelity], fp32_dest_acc_en=dest == "fp32", **kwargs
        )

    attns = attentions(transformer)
    linears = [m for m in transformer._all_modules() if hasattr(m, "compute_config")]
    results = []
    for kernel, mm_kernel in itertools.product(KERNELS, MM_KERNELS):
        sdpa_config = kernel_config(kernel, math_approx_mode=False)
        mm_config = kernel_config(mm_kernel, math_approx_mode=False, packer_l1_acc=True)
        for linear in linears:
            linear.compute_config = mm_config
        for q in Q_CHUNKS:
            for k in K_CHUNKS:
                for attn in attns:
                    attn.ring_sdpa_chunk_size_map = {(False, sp, mesh_shape[tp_axis]): {-1: (q, k)}}
                    attn.ring_sdpa_q_chunk_max = None
                    attn.ring_sdpa_k_chunk_max = None
                    attn.ring_sdpa_program_config = {}
                    attn.sdpa_compute_kernel_config = sdpa_config
                    attn.mm_compute_kernel_config = mm_config
                name = f"{size} sdpa={kernel} mm={mm_kernel} q={q} k={k}"
                try:
                    forward()
                    step = min(forward() for _ in range(2))
                except Exception as err:
                    logger.warning(f"SWEEP {name}: failed: {str(err).splitlines()[0][:160]}")
                    continue
                results.append((step, name))
                logger.info(f"SWEEP {name}: {step * 1000:.1f} ms")

    for step, name in sorted(results):
        logger.info(f"RANKED {name}: {step * 1000:.1f} ms")
    plan.deallocate()
    transformer.deallocate_weights()
