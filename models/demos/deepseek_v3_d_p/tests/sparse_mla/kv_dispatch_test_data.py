# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test data for the sparse KV plan and dispatch tests: a seeded KVPE cache, packed on device by the same ops the
model's cache writer uses, and the staged GLM-5.3 top-k of the 1M request."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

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


@contextmanager
def selected_rows(attention, *, expected=1):
    """Keep the eager global IDs until the overlap manager has joined. No hooks during timing."""
    outputs = []
    if attention is None:
        yield outputs
        return
    finalize = attention.indexer.finalize_distribution

    def observe(*args, **kwargs):
        ids = finalize(*args, **kwargs)
        outputs.append(ids)
        return ids

    with patch.object(attention.indexer, "finalize_distribution", observe):
        yield outputs
    assert len(outputs) == expected


def dsa_row_counts(indices, prior_kv, *, chips=16, chunk=2560, k=2048, depth=1 << 20):
    """Count the distinct rows requested by each destination before KV dispatch.

    Use the eager layer's global top-k, before compact renumbering. Owner i
    holds every nth stripe on n chips, starting with stripe i. The matrix counts
    compact rows per (destination, owner). Multicast shares links, so its
    column sums describe demand, not bytes read from DRAM or sent on wire.
    """
    if type(prior_kv) is not int or prior_kv < 0 or prior_kv % chunk or prior_kv + chunk > depth:
        raise ValueError("Expected a complete aligned chunk within the context")
    if not 0 < chips <= 64 or chunk % chips:
        raise ValueError("Expected up to 64 equal stripes")
    stripe = chunk // chips
    ids = np.asarray(indices)
    if ids.shape != (chips, stripe, k) or ids.dtype != np.int32:
        raise ValueError("Expected signed int32 top-k per chip with -1 for padding")
    requests = np.zeros(prior_kv + chunk, dtype=np.min_scalar_type((1 << chips) - 1))
    history, current, demand = [], [], []
    for dest, group in enumerate(ids):
        end = prior_kv + dest * stripe + np.arange(1, stripe + 1)
        if (group < -1).any() or (group >= end[:, None]).any():
            raise ValueError(f"Invalid or noncausal top-k on chip {dest}")
        if not np.array_equal((group >= 0).sum(axis=1), np.minimum(k, end)):
            raise ValueError(f"Incomplete top-k on chip {dest}")
        ordered = np.sort(group, axis=1)
        if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
            raise ValueError(f"Repeated top-k row within one query on chip {dest}")
        unique = np.unique(group[group >= 0])
        requests[unique] |= 1 << dest
        historical = int((unique < prior_kv).sum())
        history.append(historical)
        current.append(len(unique) - historical)
        demand.append(np.bincount((unique // stripe) % chips, minlength=chips))
    result = dict(
        historical=history,
        current=current,
        owner_rows=np.stack(demand).tolist(),
        global_distinct=int(np.count_nonzero(requests)),
    )
    return result


def global_ids(mesh, indices):
    rows, cols = tuple(mesh.shape)
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(rows, cols), dims=(0, 1))
    return ttnn.to_torch(indices, mesh_composer=composer).reshape(rows * cols, -1, indices.shape[-1]).int().contiguous()
