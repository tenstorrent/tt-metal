# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A probe, not a piece: ``ttnn.embedding`` as a row gather whose indices are a device tensor the host rewrites
between two replays of one trace (the primitive a prefill pass would need to work on the REAL rows of a chunk only:
compact the gathered [4096, w] activations to the rows that hold tokens, expand a result back; goal50/ttft/NOTES.md).

    TT_METAL_OPERATION_TIMEOUT_SECONDS=30 pytest <this file> -x          (board; on the mock the programs compile)

Per case (table rows x width, layout of the table, rows gathered): each chip gathers rows of ITS table by ITS index
tensor (the 32 chips differ); checked against the host; the gather as a trace of its own, 20 replays back to back,
3 rounds; then the index tensor rewritten in place (ttnn.copy of a fresh upload) and one more replay checked.
Lines start with HY4_RG.
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.tt import prefill_bridge as pb

CASES = [
    # (table rows, width, table layout, rows gathered): compact x, compact a q row, expand to the chunk's rows
    (4096, 1536, "tile", 1024),
    (4096, 1536, "tile", 2048),
    (4096, 1536, "row", 1024),
    (4096, 2048, "tile", 1024),
    (1056, 1536, "tile", 4096),
    (1056, 576, "row", 512),
]

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=64 << 20), TD.MESH)],
    indirect=True,
    ids=["8x4"],
)


def per_chip(mesh, host, dtype, layout):
    """host [32, ...]: one slice a chip (row-major mesh order)."""
    return ttnn.from_torch(
        host,
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )


def chips(t):
    return [ttnn.to_torch(c) for c in ttnn.get_device_tensors(t)]


@galaxy
@pytest.mark.timeout(0)
def test_row_gather_probe(mesh_device):
    mesh = mesh_device
    n = mesh.get_num_devices()
    gen = torch.Generator().manual_seed(5)
    for rows, width, layout, k in CASES:
        name = f"table [{rows}, {width}] bf16 {layout}, {k} rows gathered"
        table_h = torch.randn((n, 1, rows, width), generator=gen).to(torch.bfloat16)
        table = per_chip(mesh, table_h, ttnn.bfloat16, ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT)
        idx_h = [torch.randint(0, rows, (n, k), generator=gen) for _ in range(2)]
        idx = per_chip(mesh, idx_h[0].to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        run = lambda: ttnn.embedding(idx, table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        try:
            out = run()
            ttnn.synchronize_device(mesh)
        except Exception as error:  # (a probe: what the op refuses is a finding)
            logger.info(f"HY4_RG {name}: REFUSED: {str(error)[:300]}")
            continue
        if is_mock():
            logger.info(f"HY4_RG {name}: compiled, output {tuple(out.shape)} {out.dtype} {out.layout}")
            continue

        def equal(result, which):
            got = chips(result)
            return all(
                torch.equal(got[c].reshape(k, width).float(), table_h[c, 0][idx_h[which][c]].float()) for c in range(n)
            )

        ok0 = equal(out, 0)
        ttnn.deallocate(out)
        trace_id, out = tracing.capture(mesh, run)
        ttnn.synchronize_device(mesh)
        rounds = [tracing.replay_ms(mesh, trace_id, 20) for _ in range(3)]
        # the host rewrites the indices in place; the same trace gathers other rows
        fresh = per_chip(mesh, idx_h[1].to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        t0 = time.perf_counter()
        ttnn.copy(fresh, idx)
        ttnn.synchronize_device(mesh)
        t_copy = time.perf_counter() - t0
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        ok1 = equal(out, 1)
        ttnn.release_trace(mesh, trace_id)
        logger.info(
            f"HY4_RG {name}: output {tuple(out.shape)} {out.dtype}; rows equal to the table's on 32 chips: {ok0}; traced "
            f"{min(rounds):.3f} ms a gather (rounds {[round(r, 3) for r in rounds]}); after the indices were rewritten in "
            f"place ({1e3 * t_copy:.2f} ms eager) the replay gathers the new rows: {ok1}"
        )
        for t in (fresh, idx, table):
            ttnn.deallocate(t)
        assert ok0 and ok1, name
