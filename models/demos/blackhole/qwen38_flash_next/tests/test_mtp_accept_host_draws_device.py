# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``fused/mtp_accept`` against its host mirror ``accept_reference`` on k = 3 passes (4 candidate rows), with the
uniforms in the host sampler's order: the accepted count, the emitted token, the alignment lanes, the accept index and
the statistics row's decision lanes, over rejections at every row and full acceptances. Run it under the watcher.

Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_MAH_PASSES (default 64).
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica, upload
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_accept as ma
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DRAFTS = 3
ROWS = DRAFTS + 1
PASSES = int(os.environ.get("QWEN38_MAH_PASSES", "64"))
SHARDS = 4
POLICY = ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
PEAKED_EVERY = 2  # every 2nd pass draws peaked rows aimed at one outcome, 0..3 in turn
PEAKED_SCALE = 40.0


def _candidate_rows(rng, peaked: bool) -> torch.Tensor:
    """Random candidate rows; ``peaked`` rows (logit scale 40) keep their top token alone."""

    host = torch.empty(1, 1, ROWS, ma.ROW_LANES)
    shard_vocab = st.VOCAB_SIZE // SHARDS
    for row in range(ROWS):
        scale = PEAKED_SCALE if peaked else float(torch.rand((), generator=rng)) * 4 + 1
        values = (torch.randn(SHARDS, ma.SHARD_LANES, generator=rng) * scale).to(torch.bfloat16).float()
        ids = [
            torch.randperm(shard_vocab, generator=rng)[: ma.SHARD_LANES] + shard * shard_vocab
            for shard in range(SHARDS)
        ]
        host[0, 0, row] = torch.cat([torch.cat([values[shard], ids[shard].float()]) for shard in range(SHARDS)])
    return host


def _drafts(rows: torch.Tensor, table, rng, aim: int | None) -> list[int]:
    """Per row a kept token (mostly a likely one), sometimes a token no row keeps (a certain rejection). With ``aim``
    (peaked rows): the top token before row ``aim``, the certain rejection at it."""

    drafts = []
    for j in range(DRAFTS):
        kept = ma.row_kept_set(*ds.candidate_row_lanes(rows[0, 0, j]), POLICY, table)
        if aim is None:
            pick = int(torch.randint(0, 6, (), generator=rng))
        else:
            pick = 0 if j < aim else 5
        drafts.append(7 if pick == 5 else kept.ids[min(pick, kept.kept - 1)])
    return drafts


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_mtp_accept_host_draws(mesh_device):
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh.get_device_ids()))
    constants = st.Qwen38TTNNSamplerTailConstants.build(mesh, contract, rows=ROWS, history=False)
    constants.write_policy(POLICY)
    table = ds.weight_table(POLICY.temperature)
    rng = torch.Generator().manual_seed(1125)

    def zeros(shape, dtype, layout):
        return upload(mesh, torch.zeros(shape), dtype, layout=layout)

    accept_tile = zeros((1, 1, 1, 1), ttnn.float32, ttnn.TILE_LAYOUT)
    accept_index = zeros((1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    next_token = zeros((1, 1, 1, 1), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    alignment = zeros(ma.TOKEN_ROW_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    statistics = ma.allocate_statistics(mesh)
    owned = [accept_tile, accept_index, next_token, alignment, statistics]
    failures, outcomes = [], [0] * (DRAFTS + 1)
    try:
        for index in range(PASSES):
            peaked = index % PEAKED_EVERY == PEAKED_EVERY - 1
            rows = _candidate_rows(rng, peaked)
            drafts = _drafts(rows, table, rng, (index // PEAKED_EVERY) % ROWS if peaked else None)
            uniforms = [int(n) * 2.0**-ma.UNIFORM_BITS for n in torch.randint(0, 1 << 24, (ROWS,), generator=rng)]
            reference = ma.accept_reference(
                rows[0, 0], drafts, POLICY, uniforms, table=table, sentinel=ZERO_EMBEDDING_TOKEN
            )
            outcomes[reference.accepted] += 1
            draft_host = torch.full(ma.TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN))
            draft_host[..., :DRAFTS] = torch.tensor(drafts, dtype=torch.float32)
            candidate = upload(mesh, rows, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            draft_lanes = upload(mesh, draft_host, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            constants.write_uniforms(uniforms)
            ma.mtp_accept(
                candidate,
                draft_lanes,
                constants,
                accept_tile=accept_tile,
                accept_index=accept_index,
                next_token=next_token,
                alignment_tokens=alignment,
                statistics=statistics,
            )
            got = {
                "accepted": int(download_replica(accept_index).reshape(-1)[0]),
                "tile": float(download_replica(accept_tile).reshape(-1)[0]),
                "token": int(download_replica(next_token).reshape(-1)[0]),
                "alignment": [int(v) for v in download_replica(alignment).reshape(-1).tolist()],
                "statistics": download_replica(statistics).reshape(-1),
            }
            evaluated = len(reference.weights)
            stats = got["statistics"]
            ok = (
                got["accepted"] == reference.accepted
                and got["tile"] == float(reference.accepted)
                and got["token"] == reference.token
                and got["alignment"] == list(reference.alignment)
                and int(stats[ma.STAT_ACCEPTED]) == reference.accepted
                and int(stats[ma.STAT_TOKEN]) == reference.token
                and stats[ma.STAT_WEIGHT : ma.STAT_WEIGHT + evaluated].tolist() == [float(w) for w in reference.weights]
                and stats[ma.STAT_TOTAL : ma.STAT_TOTAL + evaluated].tolist() == [float(t) for t in reference.totals]
            )
            if not ok:
                failures.append((index, reference.accepted, reference.token, got["accepted"], got["token"]))
            ttnn.deallocate(candidate)
            ttnn.deallocate(draft_lanes)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        constants.release()
    print(f"RESULT mtp_accept host draws: passes={PASSES} accepted histogram={outcomes} failures={failures[:8]}")
    assert not failures, failures[:8]
    assert all(outcomes), f"every outcome 0..{DRAFTS} should occur, got {outcomes}"
