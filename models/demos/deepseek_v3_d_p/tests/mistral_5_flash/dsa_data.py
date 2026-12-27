# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash inputs for shared sparse MLA checks and InfiniteBench code_debug layer selection."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import (
    dsa_row_counts,
    global_ids,
    selected_rows,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import FlashInputs
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH, SPARSE_DISPATCH_FROM

DEPTHS = (
    61440,
    102400,
    128000,
    140800,
    153600,
    158720,
    161280,
    163840,
    168960,
    179200,
    192000,
    204800,
    225280,
    256000,
    320000,
    384000,
    460800,
    512000,
    514560,
)


def representatives(counts):
    """Rank by mean distinct historical rows per destination. Break ties by layer ID."""
    if set(counts) != set(FlashConfig.DSA_LAYERS) or any(len(rows) != 16 for rows in counts.values()):
        raise ValueError("Expected all 12 DSA layers and 16 chip counts per layer")
    order = sorted(counts, key=lambda i: (sum(counts[i]), i))
    return {"median": order[len(order) // 2], "max": order[-1]}


def check_dispatch_boundaries(att, cache, expect_error):
    """Reuse the trace test's live 1M prefix to probe a rotated gather and the final partial page."""
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device

    mesh = att.mesh
    join = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    x = torch.randn(1, 1, CHUNK, 5632, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(999))
    dev = chunk_to_device(mesh, x, (2, 3))
    # Last rotated gather. Fix the IDs so dispatch cannot break top-k ties differently.
    start = SPARSE_DISPATCH_FROM - CHUNK_START_ALIGN
    end = start + CHUNK
    assert not att._full_layer_dispatches(start, None)
    with selected_rows(att) as rows:
        gathered = att(dev, cache, slot=0, start=start, end=end)
    with patch.object(att.indexer, "finalize_distribution", lambda *_: rows[0]):
        dispatched = att._forward(dev, cache, 0, start, end, None, compact=True)
    for a, b in zip(ttnn.get_device_tensors(gathered), ttnn.get_device_tensors(dispatched), strict=True):
        torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), atol=0, rtol=0)
    ttnn.deallocate(gathered)
    ttnn.deallocate(dispatched)
    # Leave slot 1's prefix intact. Serving reserves 64 tokens, a direct request can use the full slot.
    tail = DEPTH - DEPTH % CHUNK
    for end in (DEPTH + 1, tail + CHUNK):
        with expect_error(ValueError, "Invalid DSA prefix"):
            att(dev, cache, slot=1, start=tail, end=end)
    ttnn.deallocate(dev)
    expected = None
    for end in (DEPTH, DEPTH - 64, DEPTH):
        count = end - tail
        padded = x.clone()
        padded[:, :, count:] = 17 if expected is None else -23
        dev = chunk_to_device(mesh, padded, (2, 3))
        with selected_rows(att) as picked:
            result = att(dev, cache, slot=1, start=tail, end=end)
        actual = ttnn.to_torch(result, mesh_composer=join).reshape(CHUNK, -1)[:count].clone()
        ids = global_ids(mesh, picked.pop()).reshape(CHUNK, -1)[:count]
        ttnn.deallocate(result)
        ttnn.deallocate(dev)
        assert (ids >= 0).all() and (ids <= torch.arange(tail, end)[:, None]).all()
        assert (ids.sort(1).values.diff(dim=1) > 0).all() and ids.min() < tail - CHUNK
        assert torch.isfinite(actual).all() and actual.abs().max() > 0
        if expected is None:
            expected, expected_ids = actual, ids
        torch.testing.assert_close(ids, expected_ids[:count], atol=0, rtol=0)
        torch.testing.assert_close(actual, expected[:count], atol=0, rtol=0)


def distributions(root):
    """Dump original absolute IDs as per-chip counts, before KV dispatch renumbers the indices."""
    inputs = {i: FlashInputs(root, i) for i in FlashConfig.DSA_LAYERS}
    for start in DEPTHS:
        counts = {}
        for i, source in inputs.items():
            ids = source.selection(start).numpy()
            row = dsa_row_counts(ids, start)
            counts[i] = row["historical"]
            print(json.dumps(dict(layer=i, start=start, ids=hashlib.sha256(ids).hexdigest(), **row)))
        print(json.dumps(dict(start=start, **representatives(counts))))


if __name__ == "__main__":
    import sys

    distributions(Path(sys.argv[1]))
