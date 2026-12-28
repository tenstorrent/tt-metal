# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""sparse_sdpa on a block-cyclic BF16 KV cache of a mesh column (its own file: test_sparse_sdpa.py holds one device open)."""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import run_for_wormhole_b0
from tests.ttnn.unit_tests.operations.sdpa.sparse_sdpa_test_utils import make_inputs, run_counting_cbs, to_dev

K_DIM, V_DIM = 576, 512


@run_for_wormhole_b0()
@pytest.mark.parametrize("mesh_device", [(8, 1)], indirect=True)
@pytest.mark.parametrize("chunk", [2048, 5120])
def test_sparse_sdpa_staged_bf16_block_cyclic_exact(mesh_device, chunk):
    """A cache striped over 8 TP ranks in chunk / 8 rows (staged one row a read: 12 banks do not divide a stripe) gives
    the output of the same rows in logical order, bit for bit."""
    H, S, TOPK, TP = 64, chunk // 8, 2048, 8
    T = 4 * chunk
    q, kv, indices = make_inputs(H, S, T, TOPK, K_DIM, lambda s: TOPK, seed=131)
    # Logical chunk c, stripe r is row block c of rank r's 1/TP of the cache.
    striped = kv.reshape(1, 1, T // chunk, TP, chunk // TP, K_DIM).transpose(2, 3).reshape(1, 1, T, K_DIM)
    tt_q, tt_idx = to_dev(q.to(torch.bfloat16), mesh_device, ttnn.bfloat16), to_dev(indices, mesh_device, ttnn.uint32)

    def run(rows, **layout):
        def op():
            return ttnn.transformer.sparse_sdpa(
                tt_q,
                to_dev(rows.to(torch.bfloat16), mesh_device, ttnn.bfloat16),
                tt_idx,
                v_dim=V_DIM,
                kv_format=ttnn.transformer.SparseKVFormat.BF16,
                scale=K_DIM**-0.5,
                k_chunk_size=256,
                **layout,
            )

        out, cbs = run_counting_cbs(op)
        return ttnn.to_torch(ttnn.get_device_tensors(out)[0]), cbs

    mesh_device.clear_program_cache()
    expected, natural_cbs = run(kv)
    out, cbs = run(striped, block_cyclic_sp_axis=1, block_cyclic_chunk_local=chunk, block_cyclic_cache_tp_sharded=True)
    assert cbs == natural_cbs, "both layouts must be staged"
    assert torch.equal(out, expected)
