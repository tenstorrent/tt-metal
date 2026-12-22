# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test data for the sparse KV plan and dispatch tests: a seeded KVPE cache, packed on device by the same ops the
model's cache writer uses, and the staged GLM-5.3 top-k of the 1M request."""

from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn

# The GLM-5.3 golden trace's last 5120-token chunk of the 1M request; its first row is at prompt position GLM_1M_START.
GLM_1M_TRACE = Path("/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120")
GLM_1M_START = 1_039_360


def glm_1m_topk(layer, *, required=False) -> np.ndarray:
    """Load the staged 1M top-k, skipping missing data only for optional runs."""
    from safetensors.numpy import load_file

    f = GLM_1M_TRACE / "dsa" / f"dsa_topk_indices_layer_{layer}" / "rows_00000000_00005120.safetensors"
    if not f.exists():
        reason = f"1M GLM-5.3 top-k not staged: {f}"
        if required:
            pytest.fail(reason)
        pytest.skip(reason)
    return next(iter(load_file(str(f)).values())).astype(np.int64)


KVPE_DIM, LATENT_DIM = 576, 512
# kv format -> (cache row width in elements, cache dtype); scaled FP8 rows are 512 fp8 latents, 4 fp32 block scales and
# 64 bf16 rope values (656 B)
KVPE_FORMATS = {"bf16": (KVPE_DIM, ttnn.bfloat16), "fp8": (656, ttnn.fp8_e4m3)}


def seeded_kvpe_cache(mesh_device, batch, rows, kv_fmt, mesh_mapper, seed):
    """[batch, 1, rows, width] of random rows in kv_fmt ("bf16" or "fp8"), in DRAM, mapped by mesh_mapper."""
    gen = torch.Generator().manual_seed(seed)
    common = dict(
        layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mesh_mapper
    )
    if kv_fmt == "bf16":
        host = torch.randn(batch, 1, rows, KVPE_DIM, generator=gen).to(torch.bfloat16)
        return ttnn.from_torch(host, dtype=ttnn.bfloat16, **common)
    latent = torch.randn(batch, 1, rows, LATENT_DIM, generator=gen).to(torch.bfloat16)
    rope = torch.randn(batch, 1, rows, KVPE_DIM - LATENT_DIM, generator=gen).to(torch.bfloat16)
    fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
        ttnn.from_torch(latent, dtype=ttnn.bfloat16, **common), round_scale_to_power_of_two=True
    )
    return ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(
        fp8, scales, ttnn.from_torch(rope, dtype=ttnn.bfloat16, **common)
    )
