# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The perf-only leg's output check (tt/runners/output_check.py) on a real cache, on device: a TP-deduped scaled-FP8
KVPE cache (SP on mesh axis 0, TP on axis 1, as a GLM stage's) written by ``update_padded_kv_cache`` over two slots,
a partial chunk included. All finite: the check reads every stored row of the served extents (rounded up to whole
chunks; unwritten rows are the zero fill) and passes, printing its ok verdict. Fault control: NaN written into some
rows of one layer makes the count exactly those rows, and ``check_output_finite`` prints FAIL and raises; NaN in a
layer the check does not read leaves it passing (it reads one layer, the last).
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tt.runners.output_check import VERDICT, check_output_finite, count_nonfinite_rows
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_mla_kv_cache

NUM_USERS, NUM_LAYERS = 2, 3
SEQ_LEN = 8192  # a multiple of the chunk and of 8192 (bank-aligned slots)


def _scalar(mesh_device, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((8, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"), id="8x4")],
    indirect=True,
)
@pytest.mark.timeout(600)
def test_output_check_counts_non_finite_rows(mesh_device, capsys, expect_error):
    if not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    sp, tp = tuple(mesh_device.shape)
    chunk = 4 * ttnn.TILE_SIZE * sp * tp
    kv = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        mesh_device=mesh_device,
        seq_len=SEQ_LEN,
        mesh_shape=[sp, tp],
        sp_axis=0,
        num_kvpe_cache_layers=NUM_LAYERS,
        num_users=NUM_USERS,
        tp_axis=1,
        bank_aligned=True,
    )
    width = int(kv.storage.shape[-1])
    rows_mapper = ttnn.create_mesh_mapper(
        mesh_device, ttnn.MeshMapperConfig(placements=[ttnn.PlacementShard(2), ttnn.PlacementReplicate()])
    )

    def write(slot: int, start: int, end: int, layer: int, nan_rows=()):
        """Rows of 1.0 (every byte 0x38 once FP8: finite latent, scales and RoPE), NaN at chunk rows ``nan_rows``."""
        rows = torch.ones(1, 1, chunk, width, dtype=torch.bfloat16)
        rows[0, 0, list(nan_rows)] = float("nan")
        bf16 = ttnn.from_torch(
            rows, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rows_mapper
        )
        fp8 = ttnn.typecast(bf16, ttnn.fp8_e4m3)
        meta = [_scalar(mesh_device, v) for v in (slot, start, end)]
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            kv.storage,
            fp8,
            meta[0],
            meta[1],
            layer_idx=layer,
            num_layers=NUM_LAYERS,
            cluster_axis=0,
            valid_global=meta[2],
            tp_axis=1,
        )
        for t in (bf16, fp8, *meta):
            ttnn.deallocate(t)

    schedule = [(0, 0, chunk), (1, 0, chunk), (0, chunk, chunk + 1000)]  # slot 0 ends inside its second chunk
    for slot, start, end in schedule:
        for layer in range(NUM_LAYERS):
            write(slot, start, end, layer)
    extents = {0: chunk + 1000, 1: chunk}
    args = dict(slot_extents=extents, chunk_size=chunk, sp_axis=0, tp_axis=1, num_layers=NUM_LAYERS)
    stored_rows = 3 * chunk  # slot 0's two chunks (the second rounded up) and slot 1's one, each row stored once

    assert count_nonfinite_rows(kv, mesh_device, layer=NUM_LAYERS - 1, **args) == (0, stored_rows)
    check_output_finite(0, kv, mesh_device, layer=NUM_LAYERS - 1, **args)
    assert f"{VERDICT} ok nonfinite_rows=0 rows={stored_rows}" in capsys.readouterr().out

    # Fault control: NaN rows in the read layer are counted one for one; in another layer they are not read.
    nan_rows = (0, 17, chunk - 1)
    write(1, 0, chunk, NUM_LAYERS - 1, nan_rows)
    write(0, chunk, chunk + 1000, 0, (3,))
    assert count_nonfinite_rows(kv, mesh_device, layer=NUM_LAYERS - 1, **args) == (len(nan_rows), stored_rows)
    assert count_nonfinite_rows(kv, mesh_device, layer=0, **args) == (1, stored_rows)
    with expect_error(RuntimeError, "3 of"):
        check_output_finite(0, kv, mesh_device, layer=NUM_LAYERS - 1, **args)
    assert f"{VERDICT} FAIL nonfinite_rows=3" in capsys.readouterr().out


# The GLM-5.4 SC4 leg's request: 204 chunks of 5120 tokens into a slot of PREFILL_MAX_SEQ_LEN rows (glm54.json). The
# check runs on the last rank after the request, inside run_multirank_pcc.sh's 120 s wait for the runner to shut down;
# half of it is the budget, the rest is for the runner's own teardown.
SC4_CHUNK, SC4_EXTENT, SC4_SLOT_ROWS = 5120, 204 * 5120, 1064960
OUTPUT_CHECK_BUDGET_S = 60


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((8, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"), id="8x4")],
    indirect=True,
)
@pytest.mark.timeout(600)
def test_output_check_time_at_the_sc4_request(mesh_device, capsys):
    """The check over the SC4 request's extent (204 chunks, one layer, one slot of an 8x4 stage's scaled-FP8 cache)
    reads every stored row once and finishes within OUTPUT_CHECK_BUDGET_S; its verdict line prints the time."""
    if not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    sp, tp = tuple(mesh_device.shape)
    kv = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        mesh_device=mesh_device,
        seq_len=SC4_SLOT_ROWS,
        mesh_shape=[sp, tp],
        sp_axis=0,
        num_kvpe_cache_layers=1,
        num_users=1,
        tp_axis=1,
        bank_aligned=True,
    )
    args = dict(slot_extents={0: SC4_EXTENT}, chunk_size=SC4_CHUNK, sp_axis=0, tp_axis=1, num_layers=1, layer=0)
    check_output_finite(0, kv, mesh_device, **args)  # zero-filled: finite
    line = next(l for l in capsys.readouterr().out.splitlines() if VERDICT in l)
    elapsed = float(line.rsplit("elapsed_s=", 1)[1])
    assert f"rows={SC4_EXTENT}" in line, line
    assert elapsed <= OUTPUT_CHECK_BUDGET_S, f"the output check took {elapsed:.1f} s over the SC4 request: {line}"
