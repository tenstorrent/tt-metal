# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused QSA index and main tails against their op chains on the four-chip line (both BITWISE: outputs, the KV
staging, the KV cache, the raw-key ring and the compressed index cache equal bit for bit), at a mid-block position and
at a block-closing one; then a trace of back-to-back tail programs (the started handshake of BRIEF "Cross-program peer
writes": the rope / staging cores raise "started" before their writers hand tiles into their buffers), replayed and
compared bitwise to the single run."""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

CACHE = 4096
BLOCKS = CACHE // qsa.COMPRESS_RATIO
FIRST = qsa.PROJECTION_FIRST_TILE  # index_q 0, index_k 4, qg 8, k 104, v 112


def _equal(a, b, label):
    for device, (x, y) in enumerate(zip(download_shards(a), download_shards(b))):
        assert torch.equal(x, y), f"{label}: device {device} differs"


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
@pytest.mark.parametrize("position", [6, 35])
@pytest.mark.parametrize("one_program", [False, True], ids=["two_programs", "one_program"])
def test_qsa_tails_against_chain_and_back_to_back(mesh_device, position, one_program):
    contract = Qwen38MeshContract(tuple(int(d) for d in mesh_device.get_device_ids()))
    rng = torch.Generator().manual_seed(position)
    owned = []

    def up(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        t = upload(mesh_device, host, dtype, layout=layout)
        owned.append(t)
        return t

    def u32(values, layout=ttnn.ROW_MAJOR_LAYOUT):
        t = qsa._upload_uint32(mesh_device, contract, values, layout=layout)
        owned.append(t)
        return t

    try:
        constants = qsa.Qwen38TTNNQSAPositionConstants.build(mesh_device, contract, BLOCKS)
        pos = qsa.derive_qsa_position_inputs(u32(torch.tensor([position]).reshape(1, 1, 1, 1)), constants)
        chain_pos = SimpleNamespace(
            **{k: getattr(pos, k) for k in pos.__dataclass_fields__}, slot_zero=u32(torch.zeros(1, 1, 1, 1))
        )

        merged_host = torch.randn(1, 1, 1, qsa.PROJECTIONS_WIDTH, generator=rng)
        merged = up(merged_host)
        cols = lambda name, width: merged_host[..., FIRST[name] * 32 : FIRST[name] * 32 + width]
        angle = torch.rand(1, 1, 1, qsa.ROPE_DIM, generator=rng) * 6.0
        cos, sin = up(torch.cos(angle)), up(torch.sin(angle))
        block_angle = torch.rand(1, 1, 1, qsa.ROPE_DIM, generator=rng) * 6.0
        bcos, bsin = up(torch.cos(block_angle)), up(torch.sin(block_angle))
        norm = lambda width: up(1.0 + 0.1 * torch.randn(1, 1, 1, width, generator=rng))
        q_norm, k_norm = norm(qsa.HEAD_DIM), norm(qsa.HEAD_DIM)
        iq_norm, ik_norm = norm(qsa.INDEX_HEAD_DIM), norm(qsa.INDEX_HEAD_DIM)
        ring_host = torch.randn(1, 1, 32, qsa.INDEX_HEAD_DIM, generator=rng)
        cache_host = torch.randn(1, 1, BLOCKS + 32, qsa.INDEX_HEAD_DIM, generator=rng)
        staging_host = torch.randn(1, 1, 32, 2 * qsa.HEAD_DIM, generator=rng)
        kv_host = torch.randn(1, 1, CACHE, 2 * qsa.HEAD_DIM, generator=rng)
        state = lambda: (
            up(ring_host),
            up(cache_host),
            up(staging_host),
            up(kv_host, layout=ttnn.ROW_MAJOR_LAYOUT),
        )
        f_ring, f_cache, f_staging, f_kv = state()
        c_ring, c_cache, c_staging, c_kv = state()

        def fused_step():
            if one_program:  # qb.tails: both tails in one program, the index tail on its own column
                return qb.tails(
                    (merged, merged, pos, iq_norm, ik_norm, cos, sin, bcos, bsin, f_ring, f_cache),
                    {"index_q_first": FIRST["index_q"], "index_k_first": FIRST["index_k"]},
                    (merged, merged, merged, pos, q_norm, k_norm, cos, sin, f_staging, f_kv),
                    {"qg_first": FIRST["qg"], "k_first": FIRST["k"], "v_first": FIRST["v"]},
                )
            index_query = qb.index_tail(
                merged,
                merged,
                pos,
                iq_norm,
                ik_norm,
                cos,
                sin,
                bcos,
                bsin,
                f_ring,
                f_cache,
                index_q_first=FIRST["index_q"],
                index_k_first=FIRST["index_k"],
            )
            sparse_query = qb.main_tail(
                merged,
                merged,
                merged,
                pos,
                q_norm,
                k_norm,
                cos,
                sin,
                f_staging,
                f_kv,
                qg_first=FIRST["qg"],
                k_first=FIRST["k"],
                v_first=FIRST["v"],
            )
            return index_query, sparse_query

        f_index, f_query = fused_step()
        owned += [f_index, f_query]
        c_index = qb.index_tail_composed(
            up(cols("index_q", qsa.INDEX_HEAD_DIM)),
            up(cols("index_k", qsa.INDEX_HEAD_DIM)),
            chain_pos,
            iq_norm,
            ik_norm,
            cos,
            sin,
            bcos,
            bsin,
            c_ring,
            c_cache,
        )
        c_query, c_gate = qb.main_tail_composed(
            up(cols("qg", 2 * qsa.LOCAL_QUERY_WIDTH)),
            up(cols("k", qsa.HEAD_DIM)),
            up(cols("v", qsa.HEAD_DIM)),
            chain_pos,
            q_norm,
            k_norm,
            cos,
            sin,
            c_staging,
            c_kv,
        )
        owned += [c_index, c_query, c_gate]
        for a, b, label in (
            (f_index, c_index, "index query"),
            (f_ring, c_ring, "raw-key ring"),
            (f_cache, c_cache, "compressed index cache"),
            (f_query, c_query, "sparse query"),
            (f_staging, c_staging, "KV staging"),
            (f_kv, c_kv, "KV cache"),
        ):
            _equal(a, b, f"position {position}, {label}")
        print(f"RESULT tails position {position}: fused == chain bit for bit (outputs and five state tensors)")

        # back to back: 16 fused (index tail, main tail) pairs in one trace; the state updates repeat the same position
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        outs = [fused_step() for _ in range(16)]
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        try:
            for _ in range(3):
                ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
                for index_query, sparse_query in outs:
                    _equal(index_query, f_index, f"position {position}, back-to-back index query")
                    _equal(sparse_query, f_query, f"position {position}, back-to-back sparse query")
                _equal(f_kv, c_kv, f"position {position}, back-to-back KV cache")
                _equal(f_cache, c_cache, f"position {position}, back-to-back compressed cache")
        finally:
            ttnn.release_trace(mesh_device, trace)
        owned += [t for pair in outs for t in pair]
        print(f"RESULT tails position {position}: 16 back-to-back pairs x 3 replays bit for bit")
        constants.deallocate()
        pos.deallocate()
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
