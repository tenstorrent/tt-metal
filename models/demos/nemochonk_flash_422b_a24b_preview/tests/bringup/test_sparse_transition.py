# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real layer-3 projections across the dense-to-sparse boundary, in both CPU storage profiles."""
import os

import pytest
import torch

from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference


@pytest.mark.parametrize("rounded", [False, True])
def test_sparse_transition(rounded):
    spec = {
        "paths.hf": os.environ["M5_CHECKPOINT"],
        "reference.weight_dtype": "bfloat16",
        "reference.fp8_diagnostic": rounded,
    }
    ref = NemoChonkReference(spec, layers=[3])
    x = torch.randn(2050, ref.H, generator=torch.Generator().manual_seed(456)).bfloat16().float()

    def run(ends):
        state = ref.new_state(len(x))
        start = 0
        ids, outputs = [], []
        for end in ends:
            ctx = ref.chunk_context(3, start, end - start, state)
            keys = ref.component(3, "indexer")(ctx, x[start:end])
            ids.append(keys)
            outputs.append(ref.component(3, "attention")(ctx, x[start:end], keys))
            start = end
        return torch.cat(ids), torch.cat(outputs), ref.state_tensors(state, 3, len(x))

    ids, y, cache = run([2050])
    other, z, resumed = run([2047, 2048, 2049, 2050])
    assert torch.equal(ids, other)
    assert (ids[2046:] >= 0).sum(1).tolist() == [2047, 2048, 2048, 2048]
    assert torch.equal(ids[2047], torch.arange(2048, dtype=torch.int32))
    assert (ids <= torch.arange(len(x))[:, None]).all()
    for actual, expected in [(z, y), *((resumed[name], tensor) for name, tensor in cache.items())]:
        # Single-query and batched CPU GEMMs round in different orders.
        rel = (actual[-4:] - expected[-4:]).norm() / expected[-4:].norm()
        print("Sparse transition", rounded, rel.item())
        assert rel < 1e-4
    ref.ckpt.close()
