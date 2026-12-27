# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The QSA decode step's top-512 block selection (topk_large_indices over the masked [1, 1, 1, blocks] score row)
over the whole row against the same call bounded on device by the complete-block count (valid_length_tensor): the
first min(C, 512) ids, the only ones the selection row keeps, must match bit for bit for every C, with heavily tied
and with continuous scores; and each form's traced per-call time at a short and a 16K position.

Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

BLOCKS = 8192
TOPK = qsa.BLOCK_TOPK
COMPLETE = (1, 2, 25, 31, 33, 100, 300, 511, 512, 513, 700, 1000, 2047, 2049, 4100, 4500, 6000, 8000, 8191, 8192)
SHORT, LONG, REPS = 10, 60, 5


def _upload(mesh, host, dtype):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _row(complete: int, form: str, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    if form == "ties":
        scores = torch.randint(-24, 24, (BLOCKS,), generator=generator).to(torch.float32) / 4
    else:
        scores = torch.randn((BLOCKS,), generator=generator) * 3
    scores[complete:] = qsa.INDEXER_MASK_VALUE
    return scores.to(torch.bfloat16).reshape(1, 1, 1, BLOCKS)


def _ids(mesh, tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(t).reshape(-1).to(torch.int64) & 0xFFFFFFFF for t in ttnn.get_device_tensors(tensor)]


def _per_call_us(mesh, op) -> float:
    def replay_ms(n):
        op()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(n):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(REPS):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e3)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times)

    return (replay_ms(LONG) - replay_ms(SHORT)) / (LONG - SHORT) * 1e3


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_topk_valid_length_keeps_selected_ids(mesh_device):
    mesh = mesh_device
    mismatches = []
    tails = 0
    for complete in COMPLETE:
        bound = _upload(mesh, torch.tensor([[[[max(complete, 1)]]]], dtype=torch.int64).to(torch.uint32), ttnn.uint32)
        for form in ("ties", "randn"):
            for seed in range(3):
                row = _upload(mesh, _row(complete, form, 7000 + 31 * complete + seed), ttnn.bfloat16)
                full = ttnn.experimental.topk_large_indices(row, k=TOPK)
                bounded = ttnn.experimental.topk_large_indices(row, k=TOPK, valid_length_tensor=bound)
                kept = min(complete, TOPK)
                for device, (a, b) in enumerate(zip(_ids(mesh, full), _ids(mesh, bounded))):
                    if not torch.equal(a[:kept], b[:kept]):
                        first = int((a[:kept] != b[:kept]).nonzero()[0])
                        mismatches.append((complete, form, seed, device, first))
                    tails += int(not torch.equal(a, b))
                ttnn.deallocate(full)
                ttnn.deallocate(bounded)
                ttnn.deallocate(row)
        ttnn.deallocate(bound)
    print(
        f"RESULT topk valid_length: {len(mismatches)} kept-prefix mismatches, {tails} rows differ past the kept prefix"
    )
    for complete, form, seed, device, first in mismatches[:20]:
        print(f"RESULT mismatch C={complete} form={form} seed={seed} dev{device} first slot {first}")

    for complete in (64, 100, 400, 1024, 4100, 4200, 8192):
        bound = _upload(mesh, torch.tensor([[[[complete]]]], dtype=torch.int64).to(torch.uint32), ttnn.uint32)
        row = _upload(mesh, _row(complete, "randn", 9000 + complete), ttnn.bfloat16)
        timings = {}
        for name, kwargs in (("full", {}), ("bounded", {"valid_length_tensor": bound})):
            timings[name] = _per_call_us(
                mesh, lambda kwargs=kwargs: ttnn.deallocate(ttnn.experimental.topk_large_indices(row, k=TOPK, **kwargs))
            )
        print(f"RESULT topk per call C={complete}: full {timings['full']:.2f} us, bounded {timings['bounded']:.2f} us")
        ttnn.deallocate(row)
        ttnn.deallocate(bound)
    assert not mismatches, f"{len(mismatches)} kept-prefix mismatches (first: {mismatches[0]})"


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_position_derive_selection_bound(mesh_device):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

    mesh = mesh_device
    context = 4 * BLOCKS
    table = _upload(mesh, torch.randn(1, 1, context, pd.ROPE_DIM).to(torch.bfloat16), ttnn.bfloat16)
    shift = _upload(mesh, torch.zeros(1, 1, 1, 1, dtype=torch.int64).to(torch.uint32), ttnn.uint32)
    for position in (0, 1, 2, 3, 4, 7, 99, 2046, 2047, 16383, 16500, context - 1):
        scalar = _upload(mesh, torch.tensor([[[[position]]]], dtype=torch.int64).to(torch.uint32), ttnn.uint32)
        outs = pd.position_derive(scalar, table, table, blocks=BLOCKS, rope_shift=shift)
        expected = max((position + 1) >> 2, 1)
        for device, t in enumerate(ttnn.get_device_tensors(outs["selection_bound"])):
            got = int(ttnn.to_torch(t).reshape(-1)[0].to(torch.int64)) & 0xFFFFFFFF
            assert got == expected, f"P={position} dev{device}: selection bound {got}, expected {expected}"
        for t in outs.values():
            ttnn.deallocate(t)
        ttnn.deallocate(scalar)
    print("RESULT position_derive selection_bound = max((P + 1) >> 2, 1) at 12 positions on every device")


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_index_score_valid_end_keeps_scored_prefix(mesh_device):
    """indexer_score_dsa as the decode step calls it (one index head per device, the [blocks + 32, 128] cache) with
    and without the on-device valid end: the first ceil32(C) columns bit for bit, and each form's per call."""

    mesh = mesh_device
    tile = ttnn.TILE_SIZE
    generator = torch.Generator().manual_seed(4242)

    def upload_tile(host):
        return ttnn.from_torch(
            host.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    query = upload_tile(torch.randn((1, 1, tile, qsa.INDEX_HEAD_DIM), generator=generator))
    cache = upload_tile(torch.randn((1, 1, BLOCKS + tile, qsa.INDEX_HEAD_DIM), generator=generator))
    gate = upload_tile(torch.full((1, 1, tile, 1), qsa.INDEX_HEAD_DIM**-0.5))
    config = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    def score(bound=None):
        return ttnn.experimental.indexer_score_dsa(
            query,
            cache,
            gate,
            chunk_start_idx=BLOCKS,
            compute_kernel_config=config,
            seq_shard_axes=[0],
            valid_end_tensor=bound,
        )

    def rows(tensor):
        return [ttnn.to_torch(t).reshape(-1, BLOCKS + tile)[0] for t in ttnn.get_device_tensors(tensor)]

    full = rows(score())
    mismatches = []
    for complete in (1, 25, 100, 511, 512, 1000, 4100, 8191, 8192):
        bound = _upload(mesh, torch.tensor([[[[max(complete, 1)]]]], dtype=torch.int64).to(torch.uint32), ttnn.uint32)
        scored = -(-max(complete, 1) // tile) * tile
        bounded = score(bound)
        for device, (a, b) in enumerate(zip(full, rows(bounded))):
            if not torch.equal(a[:scored].view(torch.int16), b[:scored].view(torch.int16)):
                mismatches.append((complete, device))
        ttnn.deallocate(bounded)
        ttnn.deallocate(bound)
    print(f"RESULT index score valid_end: {len(mismatches)} scored-prefix mismatches {mismatches[:8]}")

    for complete in (100, 1024, 4100, 8192):
        bound = _upload(mesh, torch.tensor([[[[complete]]]], dtype=torch.int64).to(torch.uint32), ttnn.uint32)
        timings = {
            name: _per_call_us(mesh, lambda b=b: ttnn.deallocate(score(b)))
            for name, b in (("full", None), ("bounded", bound))
        }
        print(
            f"RESULT index score per call C={complete}: full {timings['full']:.2f} us, bounded {timings['bounded']:.2f} us"
        )
        ttnn.deallocate(bound)
    assert not mismatches, f"index score: {len(mismatches)} scored-prefix mismatches (first: {mismatches[0]})"
