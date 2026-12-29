# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The multi-rank coordinator without MPI or devices: the owner election over the ranks' parts, the merge of the ranks'
results into one index, the phase protocol over an in-process transport (a failing rank stops every rank with its
number; a failing collective is fatal and ends the exchanges), and one load over four in-process ranks, its device
faked."""

import dataclasses
import gc
import json
import os
import re
import threading
import warnings
import zlib
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
import ttnn
from dcp_oracle import (
    FakeCheckpoint,
    Loader,
    arange,
    assert_shards_equal,
    expected_shards,
    fake_context,
    info,
    tp_split_of,
    world,
)
from thread_ranks import FakeTransport as _Fake, run_ranks as _run_ranks

import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing._boxes import Box
from ttml.distributed_checkpointing import _canonical, _coordinator, _load, _save, _state_dict
from ttml.distributed_checkpointing._coordinator import (
    Election,
    Group,
    LoopbackTransport,
    PlanPart,
    RankRecord,
    ResultPart,
    checked_payload,
    merge_plan_parts,
    merge_results,
    partial_meshes,
)
from ttml.distributed_checkpointing._errors import (
    CheckpointError,
    CheckpointFatalError,
    DtypeMismatchError,
    IncompleteCheckpointError,
    MissingKeyError,
    UnexpectedKeyError,
)
from ttml.distributed_checkpointing._index import (
    ChunkRecord,
    Entry,
    FileRecord,
    data_file_name,
    read_header_json,
    read_index,
    write_header,
    write_index,
)
from ttml.distributed_checkpointing._layouts import FusedSegments, Identity, Pad
from ttml.distributed_checkpointing._planner import TensorInfo, create_save_plan
from ttml.distributed_checkpointing._state_dict import (
    LiveTensor,
    check_param_groups,
    is_structural_scalar,
    restore_scalars,
)
from ttml.distributed_checkpointing._topology import Label, Placement, dist_coords
from ttml.distributed_checkpointing._ranks import this_world_rank


def _label(placements, shape):
    return Label(tuple(placements), tuple(shape), tuple(dist_coords(shape)))


def _info(key, placements, mesh_shape, local_shape, role="param"):
    label = _label(placements, mesh_shape)
    return TensorInfo(
        key, role, "BF16", "TILE", label, tuple(local_shape), Identity(), tp_split=tp_split_of(label, len(local_shape))
    )


def _record(rank, local_coords, mesh_id=0, shape=(1, 4)):
    return RankRecord(rank, rank, mesh_id, list(shape), ["dp", "tp"], [tuple(c) for c in local_coords])


def _own_mesh_record(rank, world_rank):
    return RankRecord(rank, world_rank, rank, [1, 1], ["r", "c"], [(0, 0)]).to_json()


R, S = Placement.replicate(), Placement.shard


def _big_mesh_parts():
    """Two ranks co-owning a [1, 4] mesh: a column-sharded weight, a replicated bias, both on every rank."""
    infos = [_info("model/w", [R, S(3)], (1, 4), (1, 1, 32, 16)), _info("model/b", [R, R], (1, 4), (1, 1, 1, 64))]
    return [
        PlanPart(_record(0, [(0, 0), (0, 1)]), infos),
        PlanPart(_record(1, [(0, 2), (0, 3)]), infos),
    ]


def test_local_coords_of_an_l_shaped_host(monkeypatch):
    """get_local_mesh_coord_range is the bounding box of this host's devices. An L-shaped set of them spans another
    host's device too, which a save would otherwise be elected to write and a load would hand to
    from_local_host_shards."""
    mine = {(0, 0), (0, 1), (1, 0)}

    class View:
        def get_local_mesh_coord_range(self):
            return [(r, c) for r in range(2) for c in range(2)]  # the box, with (1, 1) on another host

        def is_local(self, coord):
            return tuple(coord) in mine

    class Device:
        def get_view(self):
            return View()

    monkeypatch.setattr(_state_dict, "mesh_device", lambda: Device())
    assert _state_dict.local_coords() == [(0, 0), (0, 1), (1, 0)]


def test_the_election_gives_every_box_one_owner_that_holds_it():
    election = merge_plan_parts(_big_mesh_parts())
    assert set(election.owners) == {"model/w", "model/b"} and election.keys == 2
    w = election.owners["model/w"]
    assert len(w) == 4, "a column-sharded weight has four unique boxes"
    for group, (rank, coord) in w.items():
        assert coord == (0, group[0]) and rank == (0 if coord[1] < 2 else 1), "each box is written where it lives"
    (bias_owner,) = election.owners["model/b"].values()
    assert bias_owner in {(0, (0, 0)), (0, (0, 1)), (1, (0, 2)), (1, (0, 3))}
    # The election every rank decodes from rank 0's broadcast is the one rank 0 made.
    assert Election.from_bytes(election.to_bytes()) == election


def test_the_election_evens_out_the_bytes_each_rank_and_device_writes():
    """A few large replicated keys decide where most bytes land. The boxes one holder has are charged first, then the
    others, largest first, go to the holder on the least-loaded rank, its device's bytes breaking a tie, so two ranks
    end up writing equal shares and their devices similar ones."""
    coords = {0: [(0, 0), (0, 1)], 1: [(0, 2), (0, 3)]}
    sharded = _info("model/w", [R, S(3)], (1, 4), (1, 1, 32, 16))  # one box per device: forced
    rows = [512, 384, 256, 256, 128, 128, 64, 64, 32, 32, 16, 16]  # replicated keys of very different sizes
    replicated = [_info(f"model/r{i}", [R, R], (1, 4), (1, 1, n, 64)) for i, n in enumerate(rows)]
    parts = [PlanPart(_record(r, coords[r]), [sharded, *replicated]) for r in (0, 1)]
    election = merge_plan_parts(parts)
    assert election == merge_plan_parts(list(reversed(parts))), "the same parts always elect the same owners"
    rank_bytes, device_bytes = {0: 0, 1: 0}, {}
    for info in [sharded, *replicated]:
        for rank, coord in election.owners[info.key].values():
            nbytes = 2 * info.local_shape[2] * info.local_shape[3]
            rank_bytes[rank] += nbytes
            device_bytes[coord] = device_bytes.get(coord, 0) + nbytes
    assert rank_bytes[0] == rank_bytes[1], rank_bytes
    assert len(device_bytes) == 4 and max(device_bytes.values()) <= 1.25 * min(device_bytes.values()), device_bytes
    # A key one rank holds alone is that rank's, whatever it already writes.
    alone = _info("model/alone", [R, R], (1, 4), (1, 1, 512, 64))
    election = merge_plan_parts([PlanPart(_record(0, coords[0]), [alone]), PlanPart(_record(1, coords[1]), [])])
    assert {r for r, _ in election.owners["model/alone"].values()} == {0}


def test_equal_boxes_rotate_over_the_devices_of_tied_ranks():
    """Equal boxes, a TP key's columns, leave the ranks tied after every round. Were the lower rank always to take
    the tie, each rank would write the same columns of every key, all on the few devices holding them, and most of
    its writer threads would idle: the devices' bytes break the tie instead, so every device writes one box."""
    coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
    keys = [_info(f"model/w{i}", [R, S(3)], (2, 2), (1, 1, 32, 64)) for i in range(4)]  # columns on the second axis
    parts = [PlanPart(_record(r, coords, mesh_id=r, shape=(2, 2)), keys) for r in (0, 1)]
    election = merge_plan_parts(parts)
    written = {}
    for key in keys:
        for owner in election.owners[key.key].values():
            written[owner] = written.get(owner, 0) + 1
    assert sorted(written) == [(r, c) for r in (0, 1) for c in coords], written
    assert set(written.values()) == {1}, written


def test_each_rank_plans_only_its_owned_chunks_and_files():
    parts = _big_mesh_parts()
    election = merge_plan_parts(parts)
    plans = {}
    for part in parts:
        rank = part.record.rank
        plans[rank] = create_save_plan(
            part.infos, file_for_coord=lambda c, r=rank: data_file_name(r, 0, c), owner_of=election.owner_of(rank)
        )
    for rank, plan in plans.items():
        assert all(
            it.chunk.mesh_coord in set(parts[rank].record.local_coords) for its in plan.items.values() for it in its
        )
        assert [f.coord for f in plan.files] == sorted(
            {it.chunk.mesh_coord for its in plan.items.values() for it in its}
        )
        assert all(f.path.startswith(f"data/w{rank:03d}_") for f in plan.files)
    assert len(plans[0].items["model/w"]) == 2 and len(plans[1].items["model/w"]) == 2
    assert len(plans[0].items["model/b"]) + len(plans[1].items["model/b"]) == 1
    # A key another rank writes entirely has no entry in this rank's part.
    bias_writer = election.owners["model/b"][()][0]
    other = 1 - bias_writer

    def entries(plan):
        return plan.entries({(it.key, it.file): 0 for its in plan.items.values() for it in its})

    assert "model/b" not in entries(plans[other]) and "model/b" in entries(plans[bias_writer])


def test_ranks_must_cover_the_label(expect_error):
    """The ranks must hold every coordinate of a label between them."""
    infos = [_info("model/w", [R, S(3)], (1, 4), (1, 1, 32, 16))]
    with expect_error(CheckpointError, "no rank holds"):
        merge_plan_parts([PlanPart(_record(0, [(0, 0), (0, 1)]), infos), PlanPart(_record(1, [(0, 2)]), infos)])


# One change per field _same_description compares; each is made alone, the other fields left as rank 0 has them.
DESCRIPTION_CHANGES = {
    "role": {"role": "buffer"},
    "dtype": {"dtype": "F32"},
    "label": {"label": _label([R, S(2)], (1, 4))},
    "local_shape": {"local_shape": (1, 1, 32, 32)},
    "transform": {"transform": Pad(2, logical=30, padded=32)},
    "param_ref": {"param_ref": "model/v"},
    "state_path": {"state_path": ("exp_avg",)},
    "tp_split": {"tp_split": (1, 1, 1, 1)},
    "fused": {"fused": FusedSegments(3, ("k", "v"), (32, 32))},
}


@pytest.mark.parametrize("field", sorted(DESCRIPTION_CHANGES))
def test_ranks_must_describe_a_shared_key_alike(field, expect_error):
    """Ranks holding one key must describe it alike: a difference in any one field of the description is refused."""
    mine = _info("model/w", [R, S(3)], (1, 4), (1, 1, 32, 16))
    theirs = dataclasses.replace(mine, **DESCRIPTION_CHANGES[field])
    with expect_error(CheckpointError, r"^model/w: rank 1 describes it differently from rank 0 "):
        merge_plan_parts(
            [PlanPart(_record(0, [(0, 0), (0, 1)]), [mine]), PlanPart(_record(1, [(0, 2), (0, 3)]), [theirs])]
        )


def test_many_replicated_keys_spread_over_every_device_and_are_written_where_elected():
    """Many equal replicated keys: every (rank, device) pair writes the same number of them, and each rank's plan
    writes exactly the boxes it was elected for, each from the elected device's chunk."""
    coords = {0: [(0, 0), (0, 1)], 1: [(0, 2), (0, 3)]}
    infos = [_info(f"model/r{i:02d}", [R, R], (1, 4), (1, 1, 32, 64)) for i in range(64)]
    parts = [PlanPart(_record(r, coords[r]), infos) for r in (0, 1)]
    election = merge_plan_parts(parts)
    writers = {}
    for groups in election.owners.values():
        for owner in groups.values():
            writers[owner] = writers.get(owner, 0) + 1
    assert writers == {(r, c): 16 for r in coords for c in coords[r]}, writers
    for part in parts:
        rank = part.record.rank
        plan = create_save_plan(
            part.infos, file_for_coord=lambda c, r=rank: data_file_name(r, 0, c), owner_of=election.owner_of(rank)
        )
        planned = {(key, it.chunk.mesh_coord) for key, its in plan.items.items() for it in its}
        elected = {(key, c) for key, groups in election.owners.items() for r, c in groups.values() if r == rank}
        assert planned == elected, rank


def test_a_plan_part_stores_each_label_once():
    """Keys of one layout share a label: a plan part stores each label once, in a table its tensors point into, and
    decodes back to the part it was made of: its rank record (the coordinates the rank holds among them), its
    hashes and every field of its tensors as sent (a TP split and fused segments, which the index records and load
    compares, among them), with the cyclic garbage collector back on afterwards."""
    infos = [_info(f"model/w{i}", [R, S(3)], (1, 4), (1, 1, 32, 16)) for i in range(50)]
    infos.append(_info("model/b", [R, R], (1, 4), (1, 1, 1, 64)))
    split = _info("model/qkv_linear/w", [R, S(2)], (1, 4), (1, 1, 32, 64))
    infos.append(
        dataclasses.replace(split, tp_split=(1, 1, 4, 1), fused=FusedSegments(2, ("q", "k", "v"), (64, 32, 32)))
    )
    part = PlanPart(_record(0, [(0, 0), (0, 1)]), infos, scheduler_hash=11, dataloader_hash=13)
    data = part.to_bytes()
    assert len(json.loads(data)["labels"]) == 3
    assert PlanPart.from_bytes(data) == part and gc.isenabled()


def test_multi_mesh_ranks_with_their_own_keys_and_one_shared_key():
    """Two ranks, one [1, 2] mesh each (the same coordinates): disjoint keys, plus a replicated key both hold."""
    stage0 = _info("model/stage0/w", [R, S(3)], (1, 2), (1, 1, 32, 32))
    stage1 = _info("model/stage1/w", [R, S(3)], (1, 2), (1, 1, 32, 32))
    shared = _info("model/norm", [R, R], (1, 2), (1, 1, 1, 64))
    parts = [
        PlanPart(_record(0, [(0, 0), (0, 1)], mesh_id=0, shape=(1, 2)), [stage0, shared]),
        PlanPart(_record(1, [(0, 0), (0, 1)], mesh_id=1, shape=(1, 2)), [stage1, shared]),
    ]
    election = merge_plan_parts(parts)
    assert {r for r, _ in election.owners["model/stage0/w"].values()} == {0}
    assert {r for r, _ in election.owners["model/stage1/w"].values()} == {1}
    assert len(election.owners["model/norm"]) == 1, "one box, held by four (rank, coordinate) pairs"


def test_every_ranks_live_names_reach_the_index(expect_error):
    """A layer both ranks hold, tied to another name on one rank only: the index maps that name too, though the other
    rank writes the layer, so the rank holding it under the extra name loads it through that name."""
    stage0 = _info("model/stage0/w", [R, S(3)], (1, 2), (1, 1, 32, 32))
    stage1 = _info("model/stage1/w", [R, S(3)], (1, 2), (1, 1, 32, 32))
    norm = _info("model/norm", [R, R], (1, 2), (1, 1, 1, 64))

    def parts(norm_of):
        return [
            PlanPart(_record(r, [(0, 0), (0, 1)], mesh_id=r, shape=(1, 2)), [stage, norm_of(r)])
            for r, stage in ((0, stage0), (1, stage1))
        ]

    writer = merge_plan_parts(parts(lambda r: norm)).owners["model/norm"][()][0]  # names do not move the owner
    tied = dataclasses.replace(norm, live_keys=("model/head/norm", "model/norm"))
    election = merge_plan_parts(parts(lambda r: tied if r != writer else norm))
    assert election.owners["model/norm"][()][0] == writer
    assert election.live_keys["model/norm"] == ("model/head/norm", "model/norm")
    assert Election.from_bytes(election.to_bytes()) == election

    def result(rank, own_key):
        files = [FileRecord(f"data/w{rank:03d}_m{rank}_d0-{c}.safetensors", 5120, rank, rank, (0, c)) for c in (0, 1)]
        entries = {own_key: _entry(own_key, [_chunk(0, 0), _chunk(1, 1)])}
        if rank == writer:
            bias = ChunkRecord(Box((0, 0, 0, 0), (1, 1, 1, 64)), 0, 8192, 128, 9)
            entries["model/norm"] = _entry("model/norm", [bias], (1, 1, 1, 64))
        return _result(rank, files, entries, f"gen{rank}")

    index, _ = merge_results([result(0, "model/stage0/w"), result(1, "model/stage1/w")], election, "step_0000001")
    assert index.entries["model/norm"].live_keys == ("model/head/norm", "model/norm")
    assert index.live_key_map()["model/head/norm"] == "model/norm"

    # A name one rank uses for a key another rank holds under that very name cannot map to both.
    clash = dataclasses.replace(norm, live_keys=("model/norm", "model/stage0/w"))
    with expect_error(CheckpointError, r"model/stage0/w names model/norm on rank 1 but model/stage0/w on rank 0"):
        merge_plan_parts(parts(lambda r: clash if r == 1 else norm))


def _result(rank, files, entries, rng_text):
    return ResultPart(
        _record(rank, [(0, 2 * rank), (0, 2 * rank + 1)]),
        files,
        entries,
        {"format": 1, "ranks": {str(rank): {"ttml": rng_text}}},
        scalars={"optimizer/steps": 3} if rank == 0 else {},
        header={"step": 3} if rank == 0 else {},
        train_state={"scheduler": {"m_last_step": 3}} if rank == 0 else {},
    )


def _entry(key, chunks, global_shape=(1, 1, 32, 64)):
    label = _label([R, S(3)], (1, 4))
    return Entry(
        key=key,
        role="param",
        dtype="BF16",
        layout="TILE",
        global_shape=global_shape,
        canonical_shape=global_shape,
        transform=Identity(),
        label=label,
        live_keys=(key,),
        chunks=chunks,
        tp_split=tp_split_of(label, len(global_shape)),
    )


def _chunk(col, file):
    """Column ``col`` of ``model/w`` (a [1, 1, 32, 16] box) as written by device (0, ``col``) into its rank's file
    ``file``."""
    return ChunkRecord(Box((0, 0, 0, 16 * col), (1, 1, 32, 16)), file, 4096, 1024, 7)


def _big_mesh_save():
    """The election over ``_big_mesh_parts`` and the two result parts a save on it reports: each rank wrote the two
    columns of ``model/w`` its devices hold, one file per device, and rank 1 also wrote the replicated bias, so the
    parts hold exactly one chunk per elected box."""
    election = merge_plan_parts(_big_mesh_parts())
    r0 = _result(
        0,
        [
            FileRecord("data/w000_m0_d0-0.safetensors", 5120, 0, 0, (0, 0)),
            FileRecord("data/w000_m0_d0-1.safetensors", 5120, 0, 0, (0, 1)),
        ],
        {"model/w": _entry("model/w", [_chunk(0, 0), _chunk(1, 1)])},
        "gen0",
    )
    bias = ChunkRecord(Box((0, 0, 0, 0), (1, 1, 1, 64)), 1, 8192, 128, 9)
    r1 = _result(
        1,
        [
            FileRecord("data/w001_m0_d0-2.safetensors", 5120, 1, 0, (0, 2)),
            FileRecord("data/w001_m0_d0-3.safetensors", 5248, 1, 0, (0, 3)),
        ],
        {
            "model/w": _entry("model/w", [_chunk(2, 0), _chunk(3, 1)]),
            "model/b": _entry("model/b", [bias], (1, 1, 1, 64)),
        },
        "gen1",
    )
    return election, r0, r1


def test_merge_results_builds_one_index(expect_error):
    """merge_results builds one index, with each rank's file indexes shifted, and keeps every rank's generators."""
    election, r0, r1 = _big_mesh_save()
    index, header = merge_results([r1, r0], election, "step_0000003")
    assert [f.path for f in index.files] == [
        "data/w000_m0_d0-0.safetensors",
        "data/w000_m0_d0-1.safetensors",
        "data/w001_m0_d0-2.safetensors",
        "data/w001_m0_d0-3.safetensors",
    ]
    assert [c.file for c in index.entries["model/w"].chunks] == [0, 1, 2, 3], "rank 1's file indexes are shifted"
    assert index.entries["model/b"].chunks[0].file == 3
    assert index.world["group_size"] == 2 and [r["rank"] for r in index.world["ranks"]] == [0, 1]
    assert index.scalars == {"optimizer/steps": 3}
    assert header["user"] == {"step": 3} and header["train_state"]["scheduler"] == {"m_last_step": 3}
    assert header["train_state"]["rng"]["ranks"] == {"0": {"ttml": "gen0"}, "1": {"ttml": "gen1"}}
    assert [len(p.entries["model/w"].chunks) for p in (r0, r1)] == [2, 2], "the parts are left as they were"
    assert [c.file for c in r1.entries["model/w"].chunks] == [0, 1], "rank 1's records are renumbered as copies"
    assert gc.isenabled(), "the cyclic GC, paused for the merge, is back on"
    # Parts travel as bytes without loss.
    assert ResultPart.from_bytes(r1.to_bytes()).to_bytes() == r1.to_bytes()


def _differently(entry, **changes):
    return dataclasses.replace(entry, chunks=list(entry.chunks), **changes)


MERGE_REFUSALS = {
    # rank 1 reports one of its two columns of model/w
    "too_few_chunks": (
        lambda r1: {"model/w": _entry("model/w", [_chunk(2, 0)]), "model/b": r1.entries["model/b"]},
        r"model/w: 3 chunk\(s\) reported by the ranks, 4 elected",
    ),
    # rank 1 reports a column twice
    "too_many_chunks": (
        lambda r1: {
            "model/w": _entry("model/w", [_chunk(2, 0), _chunk(3, 1), _chunk(3, 1)]),
            "model/b": r1.entries["model/b"],
        },
        r"model/w: 5 chunk\(s\) reported by the ranks, 4 elected",
    ),
    # rank 1 was elected for the bias but reports no entry for it
    "unreported_key": (
        lambda r1: {"model/w": r1.entries["model/w"]},
        r"model/b: 0 chunk\(s\) reported by the ranks, 1 elected",
    ),
    **{
        f"different_{name}": (
            lambda r1, change=change: {
                "model/w": _differently(r1.entries["model/w"], **change),
                "model/b": r1.entries["model/b"],
            },
            r"model/w: rank 1 reports a different entry than earlier ranks",
        )
        for name, change in (
            ("role", {"role": "buffer"}),
            ("dtype", {"dtype": "F32"}),
            ("global_shape", {"global_shape": (1, 1, 32, 128)}),
            ("label", {"label": _label([R, S(2)], (1, 4))}),
            ("tp_split", {"tp_split": (1, 1, 1, 1)}),
            ("fused", {"fused": FusedSegments(3, ("k", "v"), (64, 64))}),
        )
    },
}


@pytest.mark.parametrize("case", sorted(MERGE_REFUSALS))
def test_merge_results_refuses_parts_that_do_not_match_the_election(case, expect_error):
    """The index must hold exactly one chunk per elected box, and the ranks must report a key alike. Each case starts
    from a fresh save, so no case sees entries another merge extended."""
    entries_of, message = MERGE_REFUSALS[case]
    election, r0, r1 = _big_mesh_save()
    with expect_error(CheckpointError, f"^{message}$"):
        merge_results([r0, dataclasses.replace(r1, entries=entries_of(r1))], election, "x")


def test_phases_gather_and_broadcast_over_three_ranks():
    def body(group, fake):
        assert group.agree("x", 7) == [7, 7, 7]
        parts = group.gather(json.dumps({"rank": group.rank}).encode())
        merged = group.phase(
            "merge",
            lambda: json.dumps([json.loads(p)["rank"] for p in parts]).encode() if group.is_coordinator else None,
        )
        return json.loads(group.broadcast(merged))

    results, errors = _run_ranks(3, body)
    assert errors == {} and results == {0: [0, 1, 2], 1: [0, 1, 2], 2: [0, 1, 2]}


@pytest.mark.parametrize(
    "failures",
    [
        {0: ValueError("disk full")},
        {1: IncompleteCheckpointError("no index")},
        {2: ValueError("disk full")},
        {0: MissingKeyError("no entry"), 2: IncompleteCheckpointError("no index")},
        {1: IncompleteCheckpointError("no index"), 2: MissingKeyError("no entry")},
    ],
    ids=["rank_0", "rank_1", "rank_2", "two_classes_from_rank_0", "two_classes_from_rank_1"],
)
def test_a_failing_rank_stops_every_rank_and_names_itself(failures):
    """Whichever ranks fail, the coordinator among them, every rank raises the class the first failing rank reported
    (its own CheckpointError subclass, or CheckpointError for an error from outside the package) and names every
    failing rank with its message."""

    def body(group, fake):
        def work():
            if group.rank in failures:
                raise failures[group.rank]

        group.phase("writing", work)

    results, errors = _run_ranks(3, body)
    first = failures[min(failures)]
    expected = type(first) if isinstance(first, CheckpointError) else CheckpointError
    assert set(errors) == {0, 1, 2}
    for rank, err in errors.items():
        assert type(err) is expected, (rank, repr(err))
        assert f"writing failed on rank(s) {sorted(failures)} of 3" in str(err), (rank, str(err))
        for failing, cause in failures.items():
            assert f"rank {failing}: {type(cause).__name__}: {cause}" in str(err), "every rank sees every cause"


def test_the_ranks_that_succeeded_add_their_notes_to_another_ranks_failure():
    """A rank whose step succeeded can say how far it got (a load's placed tensors, so a failing rank of a shared mesh
    learns that the job must restart): every rank's error carries the failing ranks' messages, then the others' notes.
    A note is built only on that path, and one that raises is replaced by its error."""
    built = []

    def note_of(rank):
        def note():
            built.append(rank)
            if rank == 2:
                raise ValueError("no count")
            return f"rank {rank} had placed 3 of 3 tensors"

        return note

    def body(group, fake):
        def work():
            if group.rank == 1:
                raise ValueError("disk full")

        group.phase("placing", lambda: None, note=note_of(group.rank))  # no rank fails: no note is built
        group.phase("placing", work, note=note_of(group.rank))

    _, errors = _run_ranks(3, body)
    assert set(errors) == {0, 1, 2} and sorted(built) == [0, 2]
    for rank, err in errors.items():
        assert str(err) == (
            "placing failed on rank(s) [1] of 3: rank 1: ValueError: disk full\n"
            "rank 0 had placed 3 of 3 tensors\n"
            "(a note that could not be built: ValueError: no count)"
        ), (rank, str(err))


def test_a_message_that_cannot_be_encoded_or_rendered_still_reaches_every_rank():
    """A failing rank's message is built after the status exchange, while the others wait in the gather that follows,
    so building it must not raise: a lone surrogate (a non-UTF-8 file name, as os.fsdecode returns it) is escaped, and
    an exception whose message cannot be rendered is named by its class."""

    class Unprintable(Exception):
        def __str__(self):
            raise ValueError("no message")

    def body(group, fake):
        def work():
            if group.rank == 1:
                raise OSError("cannot open " + os.fsdecode(b"ckpt_\xff"))  # the name in its own text, not a repr
            if group.rank == 2:
                raise Unprintable()

        group.phase("reading", work)

    results, errors = _run_ranks(3, body)
    assert set(errors) == {0, 1, 2}, "every rank raises; none waits in the gather"
    for err in errors.values():
        assert type(err) is CheckpointError and "rank(s) [1, 2] of 3" in str(err), err
        assert "rank 1: OSError: cannot open ckpt_\\udcff" in str(err), err
        assert "rank 2: Unprintable (its message could not be rendered)" in str(err), err


def _dies_sending(group, fake):
    """Make this rank's next send fail as a dying process's would, and its peers' receives with it."""

    def broken(data, dest):
        with fake.cv:
            fake.die.add(group.rank)
            fake.cv.notify_all()
        raise RuntimeError("MPI_ERR_PROC_FAILED")

    group.transport.send_bytes = broken


def test_a_failing_point_to_point_transfer_is_fatal_on_both_ends(monkeypatch):
    def gather_body(group, fake):
        if group.rank == 1:
            _dies_sending(group, fake)
        group.gather(b"this rank's part")

    def broadcast_body(group, fake):
        if group.rank == 0:
            _dies_sending(group, fake)
        group.broadcast(b"the election" if group.is_coordinator else None)

    for body in (gather_body, broadcast_body):
        monkeypatch.setattr(_coordinator, "_FATAL", None)  # the threads share one process's record
        _, errors = _run_ranks(2, body)
        assert set(errors) == {0, 1}, body.__name__
        assert all(type(e) is CheckpointFatalError for e in errors.values()), (body.__name__, errors)
        assert all("point-to-point transfer failed" in str(e) for e in errors.values()), (body.__name__, errors)
        # The failure is recorded, so no later save or load of the process attempts an exchange.
        assert "point-to-point transfer failed" in _coordinator._FATAL, body.__name__


def test_no_exchange_after_a_fatal_failure(expect_error):
    """A rank whose collective fails (a peer died, under ULFM) raises CheckpointFatalError, and a retry must not reach
    the other ranks: MPI pairs collectives by order, so an exchange on a communicator that failed could hang, or be
    paired with an unrelated one on a rank that moved on. The process records the failure, so a group built later
    raises before exchanging anything."""
    fake = _Fake(2)
    fake.die.add(1)
    transport = fake.transport(1)
    with expect_error(CheckpointFatalError, "collective failed .*; a peer may have died"):
        Group(transport).allgather(1)
    calls = []
    transport.allgather_int = lambda value: calls.append(value) or [value, value]  # would succeed if reached
    with expect_error(CheckpointFatalError, "already failed in this process .*; no further exchange is attempted"):
        Group(transport).allgather(2)
    with expect_error(CheckpointFatalError, "already failed in this process"):
        Group(transport).phase("a later save", lambda: None)
    assert calls == [], "the retry reached the transport"


class _FakeContext:
    """A group's communicator as the coordinator sees it before any exchange: this rank's position and the size."""

    def __init__(self, members, rank):
        self.members, self.position = list(members), list(members).index(rank)

    def rank(self):
        return self.position

    def size(self):
        return len(self.members)


def _current_context(monkeypatch, rank, size, world_rank=None, tagged=True):
    """Make this process rank ``rank`` of a current context of ``size`` ranks, whose launch supports tagged
    sub-contexts when ``tagged``; returns what the communicators were made from: "duplicate", or a sub-context's
    ``(ranks, tag)``."""
    monkeypatch.setattr(_coordinator, "_TRANSPORTS", {})
    fake_context(monkeypatch, rank, size, world_rank)
    made = []

    class World:
        def create_sub_context(self, members, tag=None):
            made.append((list(members), tag))
            return _FakeContext(members, rank)

        def duplicate(self):
            made.append("duplicate")
            return _FakeContext(range(size), rank)

        def supports_tagged_sub_context(self):
            return tagged

    monkeypatch.setattr(_coordinator, "current_world", World)
    return made


def test_a_group_makes_its_own_communicator_once(monkeypatch):
    """Each group of this process makes a communicator of its own from the current context on its first save or load
    and keeps it: a duplicate of the context for every rank of it (ranks=None or the full list), a sub-context of the
    listed ranks, made under DCP's tag, otherwise. A rank's position in its group is its rank there; its world rank is
    kept for its file names. A group of some ranks of the context is a subset, which ranks=None and the full list are
    not, alike on every member."""
    made = _current_context(monkeypatch, rank=1, size=3, world_rank=5)
    whole = _coordinator.current_group().transport
    assert whole is _coordinator.current_group().transport is _coordinator.current_group([0, 1, 2]).transport
    assert (whole.rank, whole.size, whole.world_rank) == (1, 3, 5)
    pair = _coordinator.current_group([1, 2]).transport
    assert (pair.rank, pair.size, pair.world_rank) == (0, 2, 5)
    pair_made = ([1, 2], "ttml.dcp")
    assert made == ["duplicate", pair_made], "one communicator per group, made once"
    group = _coordinator.current_group([1])
    assert isinstance(group.transport, LoopbackTransport) and (group.rank, group.size, group.world_rank) == (0, 1, 5)
    assert made == ["duplicate", pair_made], "a group of one needs none"
    assert group.subset and _coordinator.current_group([1, 2]).subset
    assert not _coordinator.current_group().subset and not _coordinator.current_group([0, 1, 2]).subset
    # Another group of two has a communicator of its own, and neither is made again.
    other = _coordinator.current_group([0, 1]).transport
    assert other is not pair and (other.rank, other.size) == (1, 2)
    assert (
        _coordinator.current_group([0, 1]).transport is other and _coordinator.current_group([1, 2]).transport is pair
    )
    assert made == ["duplicate", pair_made, ([0, 1], "ttml.dcp")], "each group's communicator made once"


def test_a_failed_exchange_stops_every_later_save_and_load_of_the_process(monkeypatch, expect_error):
    """A collective that fails is fatal for the process, not just for its group: a later save or load of any rank
    list raises at once, without making a communicator or reaching the transport, since a peer may still wait in
    the collective this rank left."""
    made = _current_context(monkeypatch, rank=1, size=3)
    group = _coordinator.current_group([1, 2])

    def failing(value):
        raise RuntimeError("MPI_ERR_PROC_FAILED")

    group.transport.allgather_int = failing
    with expect_error(CheckpointFatalError, r"^rank 0 \(ranks numbered by position in ranks=\[1, 2\]\): collective"):
        group.allgather(1)
    for ranks in (None, [1, 2], [1]):
        with expect_error(
            CheckpointFatalError, r"^an exchange between the ranks already failed in this process \(rank 0 \(ranks"
        ):
            _coordinator.current_group(ranks)
    assert made == [([1, 2], "ttml.dcp")], "no communicator was made after the failure"


def test_a_communicator_that_cannot_be_made_is_fatal(monkeypatch, expect_error):
    _current_context(monkeypatch, rank=0, size=2)

    calls = []

    class World:
        def duplicate(self):
            calls.append("duplicate")
            raise RuntimeError("MPI_ERR_PROC_FAILED")

    monkeypatch.setattr(_coordinator, "current_world", World)
    failure = r"rank 0 of the context: making the communicator of ranks \[0, 1\] failed \(MPI_ERR_PROC_FAILED\)"
    with expect_error(CheckpointFatalError, rf"^{failure}; a peer may have died$"):
        _coordinator.current_group()
    # A member whose creation succeeded went on to the new communicator's first collective: trying again would hang.
    with expect_error(
        CheckpointFatalError, rf"^an exchange between the ranks already failed in this process \({failure}"
    ):
        _coordinator.current_group()
    assert _coordinator._TRANSPORTS == {} and calls == ["duplicate"], "the communicator was tried once, not again"


@pytest.mark.parametrize(
    "ranks, cause, message",
    [
        ([], ValueError, r"ranks is empty; it lists the ranks that take part, this one among them"),
        ([1, 0], ValueError, r"ranks must be sorted and without duplicates, got \[1, 0\]"),
        ([0, 1, 1], ValueError, r"ranks must be sorted and without duplicates, got \[0, 1, 1\]"),
        ([1, 3], ValueError, r"ranks \[1, 3\] are not all ranks of the current context, 0 to 2"),
        ([-1, 1], ValueError, r"ranks \[-1, 1\] are not all ranks of the current context, 0 to 2"),
        ([0, 2], ValueError, r"rank 1 is not in ranks \[0, 2\]: only the listed ranks call it"),
        ("12", TypeError, r"ranks must be a list of ranks, not str"),
        (bytearray(b"\x01"), TypeError, r"ranks must be a list of ranks, not bytearray"),
        (memoryview(b"\x01"), TypeError, r"ranks must be a list of ranks, not memoryview"),
        ({1: "a"}, TypeError, r"ranks must be a list of ranks, not dict"),
        ({1}, TypeError, r"ranks must be a list of ranks, not set"),
        ([True], TypeError, r"ranks must be a list of int ranks, got \[True\]"),
        ([np.bool_(True)], TypeError, r"ranks must be a list of int ranks, got .*"),
        ([0, 1.0], TypeError, r"ranks must be a list of int ranks, got \[0, 1.0\]"),
        (["1"], TypeError, r"ranks must be a list of int ranks, got \['1'\]"),
        (1, TypeError, r"ranks must be a list of int ranks, got 1"),
        (np.array([1]), TypeError, r"ranks must be a list of int ranks, got .*"),
        ((r for r in [1]), TypeError, r"ranks must be a list of int ranks, got .*"),
    ],
    ids=[
        "empty",
        "unsorted",
        "duplicate",
        "past_the_end",
        "negative",
        "not_listed",
        "str",
        "bytearray",
        "memoryview",
        "dict",
        "set",
        "bool",
        "np_bool",
        "float",
        "str_element",
        "int",
        "ndarray",
        "generator",
    ],
)
def test_ranks_are_checked_before_any_message(monkeypatch, expect_error, ranks, cause, message):
    """A ranks list that is not valid is refused before any communicator is made or any message sent, as a
    CheckpointError naming the check, with the TypeError or ValueError as its cause."""
    made = _current_context(monkeypatch, rank=1, size=3)
    with expect_error(CheckpointError, rf"^checking the arguments failed: {cause.__name__}: {message}$") as raised:
        _coordinator.current_group(ranks)
    assert type(raised.value) is CheckpointError and type(raised.value.__cause__) is cause and made == []


def test_a_group_of_some_ranks_needs_tagged_sub_contexts(monkeypatch, expect_error):
    """Where the launch cannot make tagged sub-contexts (srun --mpi=pmix), a group of some ranks is refused before any
    communicator is made, alike on every member, since the launch is the same for all; a single rank and every rank
    still form their groups."""
    made = _current_context(monkeypatch, rank=1, size=3, tagged=False)
    with expect_error(
        CheckpointError,
        r"^checking the arguments failed: ValueError: ranks \[1, 2\] lists 2 of the 3 ranks of the current context, a "
        r"group whose communicator needs tagged sub-contexts, which this launch or MPI does not support",
    ) as raised:
        _coordinator.current_group([1, 2])
    assert type(raised.value.__cause__) is ValueError and made == []
    assert isinstance(_coordinator.current_group([1]).transport, LoopbackTransport)
    assert _coordinator.current_group().size == 3 and made == ["duplicate"]


def test_ranks_on_a_single_process(monkeypatch, expect_error):
    """Without a distributed context the process is rank 0 of a context of one: ranks=[0] is the group of one."""
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False, raising=False)
    assert isinstance(_coordinator.current_group([0]).transport, LoopbackTransport)
    with expect_error(CheckpointError, r"ValueError: ranks \[1\] are not all ranks of the current context, 0 to 0$"):
        _coordinator.current_group([1])


def test_a_subset_names_its_numbering_in_its_errors():
    """In a group of some ranks of the context, the ranks a failure names are positions in ranks=, as the message says;
    a group of every rank says nothing more."""

    def fail_on_1(group, fake):
        def step():
            if group.rank == 1:
                raise ValueError("no")

        group.phase("a step", step)

    _, errors = _run_ranks(2, lambda group, fake: fail_on_1(Group(group.transport, (1, 3), 4), fake))
    assert set(errors) == {0, 1}
    for err in errors.values():
        assert str(err).startswith("a step failed on rank(s) [1] of 2 (ranks numbered by position in ranks=[1, 3]):")
    _, errors = _run_ranks(2, fail_on_1)
    assert all(str(err).startswith("a step failed on rank(s) [1] of 2: rank 1:") for err in errors.values())


def test_partial_meshes():
    """(mesh id, its devices, devices one rank holds) per rank: the meshes the ranks do not hold whole."""
    assert partial_meshes([(0, 4, 2), (0, 4, 2), (1, 8, 8)]) == {}
    assert partial_meshes([(0, 4, 2), (1, 8, 8)]) == {0: (2, 4)}
    assert partial_meshes([(0, 4, 1), (1, 8, 4), (0, 4, 2)]) == {0: (3, 4), 1: (4, 8)}


def test_a_group_holding_part_of_a_mesh_is_refused_on_every_rank():
    """Ranks 0 and 1 hold three of mesh 0's four devices (the fourth is an unlisted rank's), rank 2 holds mesh 1 whole:
    every rank refuses alike. Ranks that hold their meshes whole pass."""
    holdings = {0: (0, 4, 1), 1: (0, 4, 2), 2: (1, 2, 2)}
    subset = lambda group: Group(group.transport, (0, 1, 2), 4)  # three ranks of a context of four
    _, errors = _run_ranks(3, lambda group, fake: subset(group).require_whole_meshes(holdings[group.rank]))
    assert sorted(errors) == [0, 1, 2]
    for err in errors.values():
        assert type(err) is CheckpointError
        assert re.search(
            r"^the listed ranks hold only part of their meshes \(mesh 0: 3 of its 4 devices\): every rank that shares "
            r"a mesh with a listed rank must be listed too",
            str(err),
        ), str(err)
    results, errors = _run_ranks(2, lambda group, fake: subset(group).require_whole_meshes((group.rank, 2, 2)))
    assert errors == {} and results == {0: None, 1: None}


def test_scalar_restore_keeps_own_group_members():
    """On a multi-mesh world the index carries rank 0's optimizer scalars; another rank's optimizer holds other
    parameters, and the membership list must stay its own while steps and learning rates are restored."""

    class _Opt:
        def __init__(self):
            self.state = {
                "steps": 0,
                "num_param_groups": 1,
                "param_groups.0.params": "shared/w\nstage1/w",
                "param_groups.0.lr": 1e-3,
            }

        def get_state_dict(self):
            return dict(self.state)

        def set_state_dict(self, state):
            assert state["param_groups.0.params"] == "shared/w\nstage1/w", "membership must be this optimizer's own"
            self.state = dict(state)

    opt = _Opt()
    saved = {
        "optimizer/steps": 7,
        "optimizer/num_param_groups": 1,
        "optimizer/param_groups.0.params": "shared/w\nstage0/w",
        "optimizer/param_groups.0.lr": 5e-4,
    }
    assert is_structural_scalar("optimizer/param_groups.0.params") and not is_structural_scalar("optimizer/steps")
    applied = restore_scalars(opt, saved)
    assert set(applied) == {"optimizer/steps", "optimizer/num_param_groups", "optimizer/param_groups.0.lr"}
    assert opt.state["steps"] == 7 and opt.state["param_groups.0.lr"] == 5e-4
    assert opt.state["param_groups.0.params"] == "shared/w\nstage1/w"


def test_disagreeing_ranks_are_refused():
    def body(group, fake):
        group.agree("the checkpoint directory", group.rank)

    _, errors = _run_ranks(2, body)
    assert set(errors) == {0, 1}
    assert all(
        f"disagree on the checkpoint directory: rank {r} has {r} (all ranks: [0, 1])" in str(e)
        for r, e in errors.items()
    )


def test_interrupt_is_exchanged_before_it_propagates():
    """An interrupt on one rank is exchanged with the others before it propagates."""

    def body(group, fake):
        def work():
            if group.rank == 1:
                raise KeyboardInterrupt

        group.phase("writing the shards", work)  # rank 0 would wait here for good if rank 1 never reported

    _, errors = _run_ranks(2, body)
    assert type(errors[1]) is KeyboardInterrupt, "re-raised as it was on the interrupted rank"
    assert type(errors[0]) is CheckpointError and "writing the shards failed on rank(s) [1] of 2" in str(errors[0])


def test_every_exported_error_class_crosses_the_ranks():
    exported = {name for name in dcp.__all__ if name.endswith("Error")} - {"CheckpointFatalError"}
    assert {cls.__name__ for cls in _coordinator.ERROR_CLASSES} == exported
    assert _coordinator.ERROR_CLASSES[0] is CheckpointError, "status 1, the class of anything else"


def test_an_oversized_payload_fails_every_rank_inside_its_phase(monkeypatch):
    monkeypatch.setattr(_coordinator, "MAX_PAYLOAD", 64)

    def body(group, fake):
        payload = b"x" * (100 if group.rank == 1 else 10)
        payload = group.phase("serializing", lambda: checked_payload(payload, "this rank's part"))
        return group.gather(payload)

    _, errors = _run_ranks(2, body)
    assert set(errors) == {0, 1} and all("serializing failed on rank(s) [1]" in str(e) for e in errors.values())
    assert all("more than a transfer can carry" in str(e) for e in errors.values()), "every rank names the cause"


def test_ranks_must_agree_on_the_scheduler_and_differing_loaders_are_stored_per_rank(expect_error):
    """The checkpoint stores one scheduler state, which every rank restores, so the ranks' must agree. Their dataloader
    states are stored once when they agree, and per rank when they differ."""
    parts = _big_mesh_parts()
    parts[0].scheduler_hash, parts[1].scheduler_hash = 11, 12
    with expect_error(CheckpointError, r"^the scheduler state of rank\(s\) \[1\] differs from rank 0's"):
        merge_plan_parts(parts)
    parts[1].scheduler_hash = 11
    assert not merge_plan_parts(parts).dataloader_per_rank
    parts[1].dataloader_hash = 13
    election = merge_plan_parts(parts)
    assert election.dataloader_per_rank and Election.from_bytes(election.to_bytes()) == election
    back = PlanPart.from_bytes(parts[1].to_bytes())
    assert (back.scheduler_hash, back.dataloader_hash) == (11, 13)


def test_differing_dataloader_states_are_stored_per_rank():
    """With per-rank dataloader states, every rank's result part carries its own, keyed by its position in the group,
    and the header stores them all beside rank 0's one copy of the scheduler state."""
    election, r0, r1 = _big_mesh_save()
    election.dataloader_per_rank = True
    r0.dataloader, r1.dataloader = {"0": {"position": 4}}, {"1": {"position": 5}}
    assert ResultPart.from_bytes(r1.to_bytes()).dataloader == {"1": {"position": 5}}
    _, header = merge_results([r0, r1], election, "step_0000003")
    assert header["train_state"]["dataloader_ranks"] == {"0": {"position": 4}, "1": {"position": 5}}
    assert "dataloader" not in header["train_state"] and header["train_state"]["scheduler"] == {"m_last_step": 3}


def test_param_group_members_merge_across_ranks(expect_error):
    """Param group members are merged across the ranks, and a rank's optimizer is checked to hold a subset of the
    union."""
    # Each rank's optimizer holds the shared layer and its own stage; the index records the union of the lists.
    election, r0, r1 = _big_mesh_save()
    r0.scalars = {"optimizer/num_param_groups": 1, "optimizer/param_groups.0.params": "shared/w\nstage0/w"}
    r1.scalars = {"optimizer/num_param_groups": 1, "optimizer/param_groups.0.params": "shared/w\nstage1/w"}
    index, _ = merge_results([r0, r1], election, "step_0000001")
    assert index.scalars["optimizer/param_groups.0.params"] == "shared/w\nstage0/w\nstage1/w"

    class _Opt:
        def __init__(self, members):
            self.state = {"num_param_groups": 1, "param_groups.0.params": "\n".join(members)}

        def get_state_dict(self):
            return self.state

    check_param_groups(_Opt(["shared/w", "stage1/w"]), index.scalars, strict=True)  # each rank holds part of the union
    with expect_error(CheckpointError, "holds params the checkpoint's group 0 does not"):
        check_param_groups(_Opt(["shared/w", "stage2/w"]), index.scalars, strict=True)


def test_one_rank_sub_context_keeps_its_world_rank(monkeypatch):
    """A split launch can leave a process alone in its sub context: still the group of one, at position 0, which keys
    its state, but under its MPI world rank, which names its data files."""
    fake_context(monkeypatch, 0, 1, world_rank=3)
    group = _coordinator.current_group()
    assert isinstance(group.transport, LoopbackTransport)
    assert (group.rank, group.size, group.world_rank) == (0, 1, 3) and this_world_rank() == 3
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False, raising=False)
    assert _coordinator.current_group().world_rank == 0 == this_world_rank()


def test_per_rank_state_goes_by_position_whatever_the_world_ranks(tmp_path, monkeypatch):
    """Per-rank state is keyed by position in the group, not by world rank: two ranks at world ranks 3 and 4, as in a
    split launch, save their own dataloader states and generators under positions 0 and 1, and two ranks at world
    ranks 6 and 7 load them back, each the state of its position. In the other multi-rank tests every rank's world
    rank is its position, where state keyed by world rank would pass too."""
    this = threading.local()
    for module in (_save, _load):
        monkeypatch.setattr(module, "current_group", lambda ranks=None: this.group)
        monkeypatch.setattr(module, "reshard_fsdp_modules", lambda model: [])
        monkeypatch.setattr(module, "collect_model", lambda model: [])
    monkeypatch.setattr(
        _save,
        "rank_record",
        lambda rank, world_rank: {
            "rank": rank,
            "world_rank": world_rank,
            "mesh_id": rank,
            "shape": [1, 1],
            "axis_names": ["_0", "_1"],
            "local_coords": [[0, 0]],
        },
    )
    monkeypatch.setattr(_load, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(_load, "local_coords", lambda: [(0, 0)])
    path = str(tmp_path / "step_0000001")

    def at_world_ranks(first, run):
        def body(group, fake):
            group.transport.world_rank = first + group.rank
            this.group = Group(group.transport)
            return run(this.group)

        return body

    def save(group):
        loader = Loader()
        loader.position = 10 + group.rank
        return _save.save(path, model=object(), dataloader=loader, header={"step": 1})

    _, errors = _run_ranks(2, at_world_ranks(3, save))
    assert errors == {}, errors
    index, state = dcp.read_index(path), dcp.read_train_state(path)
    assert [r["world_rank"] for r in index.world["ranks"]] == [3, 4]
    assert sorted(state["rng"]["ranks"]) == ["0", "1"], "the generators are keyed by position"
    assert state["dataloader_ranks"] == {"0": {"position": 10}, "1": {"position": 11}}

    def load(group):
        loader = Loader()
        result = _load.load(path, model=object(), dataloader=loader)
        return loader.position, result.restored

    results, errors = _run_ranks(2, at_world_ranks(6, load))
    assert errors == {}, errors
    for rank, (position, restored) in results.items():
        assert position == 10 + rank, (rank, position)
        assert "rng.ttml" in restored, (rank, restored)  # a lookup by world rank finds no entry and restores none


def test_group_of_one_runs_phases_directly(expect_error):
    """The group of one runs its phases directly. A CheckpointError keeps its class, any other error is raised as a
    CheckpointError naming the phase with the error as its cause, as on many ranks, and an interrupt passes as is."""
    group = Group(LoopbackTransport())
    assert group.phase("x", lambda: 5) == 5 and group.gather(b"p") == [b"p"] and group.broadcast(b"q") == b"q"
    assert group.agree("x", 3) == [3] and group.allgather(4) == [4] and group.is_coordinator

    def raising(err):
        return lambda: (_ for _ in ()).throw(err)

    with expect_error(CheckpointError, r"^reading failed: ValueError: raw$") as raised:
        group.phase("reading", raising(ValueError("raw")))
    assert type(raised.value) is CheckpointError and type(raised.value.__cause__) is ValueError
    with expect_error(IncompleteCheckpointError, r"^no index$") as raised:
        group.phase("reading", raising(IncompleteCheckpointError("no index")))
    assert raised.value.__cause__ is None, "a CheckpointError propagates as raised"
    with expect_error(KeyboardInterrupt, None):
        group.phase("reading", raising(KeyboardInterrupt()))


def _four_rank_load(tmp_path, monkeypatch):
    """A device-free world of four in-process ranks loading one weight, saved as two column halves, as four row
    quarters, one per rank of a mesh they share: every rank reads both chunks in part. Returns the checkpoint, its
    directory, the saved array, the loading label, each rank's placed shards and the body that loads on a rank (with
    any further arguments of ``load``)."""
    shape = (1, 1, 8, 16)
    saved, loaded = world([R, S(3)], (1, 2)), world([S(2), R], (4, 1))
    src = arange(shape)
    ckpt = FakeCheckpoint()
    ckpt.save({"w": (src, saved, Identity())})
    path = str(tmp_path / "step_0000001")
    ckpt.write(path)

    this = threading.local()
    shards = {}
    monkeypatch.setattr(_load, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_load, "local_coords", lambda: [(this.group.rank, 0)])
    monkeypatch.setattr(_load, "mesh_device", lambda: SimpleNamespace(shape=(4, 1)))
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(
        _load, "collect_model", lambda model: [LiveTensor("w", None, info("w", loaded, shape, Identity()))]
    )
    monkeypatch.setattr(
        _load, "_place", lambda live, arrays, device, local: shards.__setitem__(this.group.rank, arrays)
    )
    monkeypatch.setattr(_load, "check_label_unchanged", lambda live, when: None)

    def body(group, fake, **kwargs):
        this.group = group
        return _load.load(path, model=object(), **kwargs)

    return ckpt, path, src, loaded, shards, body


def test_a_load_over_four_ranks_has_one_reader_check_each_chunk_they_all_read_in_part(tmp_path, monkeypatch):
    """Four ranks each load a row quarter of a weight saved as two column halves, so every rank reads both chunks in
    part, which the chunks' CRC32s cannot cover: the load elects one reader of each chunk to read it whole and check it.
    The device is faked (each rank's shards land in a dict). The shards come back exact, and a flipped byte in a chunk
    stops the load on every rank, naming the rank that checked it."""
    ckpt, path, src, loaded, shards, body = _four_rank_load(tmp_path, monkeypatch)
    _, errors = _run_ranks(4, body)
    assert errors == {}, errors
    expected = expected_shards(src, loaded)
    for rank in range(4):
        assert_shards_equal(shards[rank], {group: expected[group] for group in shards[rank]})
        assert len(shards[rank]) == 1, "each rank places its own quarter"

    record = ckpt.index.entries["w"].chunks[0]
    with open(os.path.join(path, ckpt.index.files[record.file].path), "r+b") as f:
        f.seek(len(ckpt.headers[record.file]) + record.data_offset + record.nbytes - 1)
        last = f.read(1)
        f.seek(-1, os.SEEK_CUR)
        f.write(bytes([last[0] ^ 0xFF]))
    _, errors = _run_ranks(4, body)
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError, (rank, repr(err))
        assert re.search(
            r"^reading and placing the shards failed on rank\(s\) \[(\d)\] of 4: rank \1: CheckpointError: .*chunk 0 .*"
            r"fails its CRC32 check",
            str(err),
        ), (rank, str(err))


def test_rank_0_alone_warns_of_another_group_size(tmp_path, monkeypatch):
    """Four ranks load a checkpoint one rank saved, rank 2 alone passing a dataloader: the warning that the group sizes
    differ is given once, by rank 0, not by every rank, and covers the generators and the per-rank dataloader state
    because some rank passes a dataloader, though rank 0 does not."""
    body = _four_rank_load(tmp_path, monkeypatch)[-1]
    calls = []
    monkeypatch.setattr(
        _load, "warn_other_group_size", lambda state, saved, size, **kw: calls.append((saved, size, kw))
    )
    _, errors = _run_ranks(
        4, lambda group, fake: body(group, fake, dataloader=Loader() if group.rank == 2 else None, strict=False)
    )
    assert errors == {} and calls == [(1, 4, {"rng": True, "dataloader": True})], (errors, calls)


def test_a_group_of_the_saving_size_skips_the_size_check_and_its_exchange(tmp_path, monkeypatch):
    """Four ranks load a checkpoint four ranks saved: with nothing to warn of, no rank runs the size check, so the load
    makes no exchange for it."""
    ckpt, path, _, _, _, body = _four_rank_load(tmp_path, monkeypatch)
    write_index(path, dataclasses.replace(ckpt.index, world={"group_size": 4}))
    phases = []
    phase = Group.phase
    monkeypatch.setattr(
        Group, "phase", lambda self, name, *args, **kw: phases.append(name) or phase(self, name, *args, **kw)
    )
    _, errors = _run_ranks(4, body)
    assert errors == {} and "reading the index and the train state" in phases, (errors, phases)
    assert "checking the size of the saving group" not in phases


def test_the_group_size_warning_raised_as_an_error_stops_every_rank(tmp_path, monkeypatch):
    """Under a filter that raises the warning that the group sizes differ (python -W error, say), rank 0's warning
    stops every rank, as any failure of one rank does, instead of leaving the others waiting for rank 0."""
    _, path, _, _, _, body = _four_rank_load(tmp_path, monkeypatch)
    header = read_header_json(path)
    header["train_state"] = {"dataloader_ranks": {"0": {"position": 7}}}
    write_header(path, header)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the checkpoint was saved by 1 rank", category=UserWarning)
        _, errors = _run_ranks(4, lambda group, fake: body(group, fake, dataloader=Loader(), strict=False, rng=False))
    assert sorted(errors) == [0, 1, 2, 3], errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError, (rank, repr(err))
        assert str(err).startswith("checking the size of the saving group failed on rank(s) [0] of 4"), (rank, str(err))


def test_a_failure_while_placing_the_first_tensor_on_a_shared_mesh_says_to_restart(tmp_path, monkeypatch):
    """Ranks sharing a mesh that each fail while placing their first tensor have placed nothing, but a rank cannot see
    where the others stopped, and one that failed after its device allocated part of the tensor may hold buffers the
    others do not: every rank's error says to end the job and restart it."""
    _, _, _, _, _, body = _four_rank_load(tmp_path, monkeypatch)

    def fail(live, arrays, device, local):
        raise RuntimeError("simulated device out of memory")

    monkeypatch.setattr(_load, "_place", fail)
    _, errors = _run_ranks(4, body)
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert "end the job and restart it instead of loading again" in str(err), (rank, str(err))
        assert "partly restored" not in str(err), "no rank replaced a tensor"


def test_a_strict_load_refuses_ranks_that_disagree_on_passing_a_scheduler(tmp_path, monkeypatch):
    """Rank 0 alone passing a scheduler stops every rank before anything is read: the checkpoint's one scheduler state
    is every rank's to restore. A group of some ranks says the ranks named are its positions."""
    _, _, _, _, shards, body = _four_rank_load(tmp_path, monkeypatch)
    monkeypatch.setattr(_load, "mesh_holding", lambda: (0, 4, 1))  # the listed ranks hold their mesh whole
    for members, numbering in ((None, ""), ((1, 2, 3, 4), " (ranks numbered by position in ranks=[1, 2, 3, 4])")):

        def run(group, fake):
            group = Group(group.transport, members, 5 if members else 4)
            return body(group, fake, scheduler=object() if group.rank == 0 else None)

        _, errors = _run_ranks(4, run)
        assert set(errors) == {0, 1, 2, 3}, errors
        refused = f"rank(s) [1, 2, 3] of 4{numbering} pass no scheduler while rank(s) [0] pass one"
        for rank, err in errors.items():
            assert type(err) is CheckpointError and refused in str(err), (rank, str(err))
    assert shards == {}, "no rank read or placed anything"


def test_a_tensor_counts_as_placed_once_installed(tmp_path, monkeypatch):
    """A tensor whose label check fails after it was installed is counted: every rank's error says one tensor was
    placed and the model is partly restored."""
    _, _, _, _, _, body = _four_rank_load(tmp_path, monkeypatch)

    def fail(live, when):
        raise RuntimeError("simulated label change")

    monkeypatch.setattr(_load, "check_label_unchanged", fail)
    _, errors = _run_ranks(4, body)
    assert set(errors) == {0, 1, 2, 3}, errors
    counted = "after 1 of 1 tensors were placed (the first: w); the model and optimizer are partly restored"
    for rank, err in errors.items():
        assert counted in str(err), (rank, str(err))


def test_a_check_that_fails_on_one_rank_stops_every_rank_before_any_device_work(tmp_path, monkeypatch):
    """Save and load reshard the FSDP modules, which is device work (a module left gathered frees its full weights),
    only once every rank has passed the checks a rank can fail alone: a header that has no JSON form on one rank, or
    a dataloader one rank asks for that the checkpoint holds no state for, stops every rank before any rank reshards,
    so the ranks never go on with different modules gathered and different device allocations."""
    load_body = _four_rank_load(tmp_path, monkeypatch)[-1]
    resharded = []
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda model: resharded.append("load") or [])
    _, errors = _run_ranks(
        4, lambda group, fake: load_body(group, fake, dataloader=Loader() if group.rank == 1 else None, rng=False)
    )
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert re.search(r"failed on rank\(s\) \[1\] of 4: rank 1: .*train_state/dataloader", str(err)), (rank, err)
    assert resharded == [], "a rank resharded its FSDP modules in a load although another rank's check had failed"

    this = threading.local()
    monkeypatch.setattr(_save, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_save, "reshard_fsdp_modules", lambda model: resharded.append("save") or [])
    monkeypatch.setattr(_save, "collect_model", lambda model: [])
    target = str(tmp_path / "step_0000002")

    def save_body(group, fake):
        this.group = group
        return _save.save(target, model=object(), header={"step": float("nan") if group.rank == 1 else 1}, rng=False)

    _, errors = _run_ranks(4, save_body)
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert re.search(r"failed on rank\(s\) \[1\] of 4: rank 1: .*header at /step", str(err)), (rank, err)
    assert resharded == [], "a rank resharded its FSDP modules in a save although another rank's check had failed"
    assert not os.path.exists(target)


def test_validate_header_fails_collectively_before_any_device_work(tmp_path, monkeypatch):
    """Collective pre-load/pre-save validation: ``validate_header`` failure or non-callable hook, bad/empty/reserved
    ``ckpt_dir`` paths, unsafe ``overwrite=True`` targets, and bad or disagreeing ``trainer.step`` in
    ``DcpCheckpointing.save`` all fail every rank with ``CheckpointError`` before FSDP resharding or staging.
    Passing a header validator that mutates top-level or nested fields does not mutate ``LoadResult.header``."""
    _, path, _, _, shards, load_body = _four_rank_load(tmp_path, monkeypatch)
    header_path = os.path.join(path, "header.json")
    raw_header = json.loads(open(header_path, encoding="utf-8").read())
    raw_header["user"] = {"step": 5, "nested": {"k": 1}}
    with open(header_path, "w", encoding="utf-8") as f:
        json.dump(raw_header, f)

    resharded: list[int] = []
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda model: (resharded.append(1), [])[1])

    def fail_on_rank_2(rank: int):
        def _check(header):
            if rank == 2:
                raise ValueError("bad step in header")

        return _check

    _, errors = _run_ranks(4, lambda group, fake: load_body(group, fake, validate_header=fail_on_rank_2(group.rank)))
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert (
            "reading the index and the train state failed on rank(s) [2] of 4: rank 2: ValueError: bad step in header"
            in str(err)
        ), (rank, str(err))
    assert isinstance(errors[2].__cause__, ValueError)
    assert resharded == [], "no rank resharded FSDP modules when validate_header failed on one rank"
    assert shards == {}, "no rank placed tensors when validate_header failed on one rank"

    _, errors = _run_ranks(
        4, lambda group, fake: load_body(group, fake, validate_header="not-callable" if group.rank == 1 else None)
    )
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "checking the arguments failed on rank(s) [1] of 4" in str(err), (rank, str(err))
        assert "validate_header must be callable or None" in str(err), (rank, str(err))
    assert resharded == [] and shards == {}

    # A bytes path on one rank also fails collectively inside checking the arguments instead of crashing crc31
    # (in both load() and save()).
    this = threading.local()
    monkeypatch.setattr(_load, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_save, "current_group", lambda ranks=None: this.group)

    def _load_bytes_on_rank_1(group, _fake):
        this.group = group
        return _load.load(path.encode() if group.rank == 1 else path, model=object())

    _, errors = _run_ranks(4, _load_bytes_on_rank_1)
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "checking the arguments failed on rank(s) [1] of 4" in str(err), (rank, str(err))
        assert "ckpt_dir must be str or os.PathLike[str]" in str(err), (rank, str(err))

    save_resharded: list[int] = []
    monkeypatch.setattr(_save, "reshard_fsdp_modules", lambda _m: save_resharded.append(1) or [])
    save_path = str(tmp_path / "save_bytes_check")

    def _save_bytes_on_rank_2(group, _fake):
        this.group = group
        return _save.save(save_path.encode() if group.rank == 2 else save_path, model=object())

    _, save_errors = _run_ranks(4, _save_bytes_on_rank_2)
    assert set(save_errors) == {0, 1, 2, 3}, save_errors
    for rank, err in save_errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "checking the arguments failed on rank(s) [2] of 4" in str(err), (rank, str(err))
        assert "ckpt_dir must be str or os.PathLike[str]" in str(err), (rank, str(err))
    assert save_resharded == []

    # Reserved staging/replaced markers and unsafe target paths ("" / "." / ".." / multi-level "..") fail collectively.
    for bad_target, expected_msg in (
        (str(tmp_path / "run.partial-1"), "reserved markers"),
        (str(tmp_path / "run.replaced-1"), "reserved markers"),
        ("", "must name a checkpoint directory"),
        (".", "must name a checkpoint directory"),
        ("..", "must name a checkpoint directory"),
        ("../..", "must name a checkpoint directory"),
        (str(tmp_path / "sub" / ".."), "must name a checkpoint directory"),
        ("/", "filesystem root"),
    ):

        def _save_bad_on_rank_1(group, _fake, bad=bad_target):
            this.group = group
            return _save.save(bad if group.rank == 1 else save_path, model=object())

        _, bad_errors = _run_ranks(4, _save_bad_on_rank_1)
        assert set(bad_errors) == {0, 1, 2, 3}, (bad_target, bad_errors)
        for rank, err in bad_errors.items():
            assert type(err) is CheckpointError, (bad_target, rank, type(err))
            assert "checking the arguments failed on rank(s) [1] of 4" in str(err), (bad_target, rank, str(err))
            assert expected_msg in str(err), (bad_target, rank, str(err))
    assert save_resharded == []

    # Empty ckpt_dir also fails collectively on load instead of silently resolving to CWD.
    def _load_empty_on_rank_2(group, _fake):
        this.group = group
        return _load.load("" if group.rank == 2 else path, model=object())

    _, empty_load_errors = _run_ranks(4, _load_empty_on_rank_2)
    assert set(empty_load_errors) == {0, 1, 2, 3}, empty_load_errors
    for rank, err in empty_load_errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "checking the arguments failed on rank(s) [2] of 4" in str(err), (rank, str(err))
        assert "ckpt_dir must not be empty" in str(err), (rank, str(err))

    # overwrite=True refuses a non-empty non-checkpoint directory collectively on all ranks before staging.
    non_ckpt_dir = tmp_path / "user_logs"
    non_ckpt_dir.mkdir()
    (non_ckpt_dir / "keep.txt").write_text("important", encoding="utf-8")
    monkeypatch.setattr(_save, "collect_model", lambda _m: [])
    monkeypatch.setattr(_save, "rank_record", _own_mesh_record)

    def _save_overwrite_non_ckpt(group, _fake):
        this.group = group
        return _save.save(str(non_ckpt_dir), model=object(), overwrite=True, rng=False)

    _, ow_errors = _run_ranks(4, _save_overwrite_non_ckpt)
    assert set(ow_errors) == {0, 1, 2, 3}, ow_errors
    for rank, err in ow_errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "non-empty directory that is not a complete checkpoint" in str(err), (rank, str(err))
    assert (non_ckpt_dir / "keep.txt").read_text(encoding="utf-8") == "important"
    assert not [p for p in tmp_path.iterdir() if ".partial-" in p.name]

    # DcpCheckpointing.save() validates trainer.step and checks cross-rank agreement before calling dcp.save().
    from ttml.trainers import DcpCheckpointing

    monkeypatch.setattr(_coordinator, "current_group", lambda ranks=None: this.group)
    dcp_save_called: list[int] = []
    monkeypatch.setattr(dcp, "save", lambda *a, **kw: dcp_save_called.append(this.group.rank))
    io = DcpCheckpointing()

    def _dcp_save_bad_step_on_rank_3(group, _fake):
        this.group = group
        tr = SimpleNamespace(
            model=object(),
            optimizer=None,
            train_dataloader=None,
            step=-1 if group.rank == 3 else 2,
        )
        return io.save(tr, save_path)

    _, step_errors = _run_ranks(4, _dcp_save_bad_step_on_rank_3)
    assert set(step_errors) == {0, 1, 2, 3}, step_errors
    for rank, err in step_errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "preparing the checkpoint failed on rank(s) [3] of 4" in str(err), (rank, str(err))
        assert "trainer.step must be non-negative" in str(err), (rank, str(err))

    def _dcp_save_disagreeing_step(group, _fake):
        this.group = group
        tr = SimpleNamespace(
            model=object(),
            optimizer=None,
            train_dataloader=None,
            step=3 if group.rank == 1 else 2,
        )
        return io.save(tr, save_path)

    _, disagree_errors = _run_ranks(4, _dcp_save_disagreeing_step)
    assert set(disagree_errors) == {0, 1, 2, 3}, disagree_errors
    for rank, err in disagree_errors.items():
        assert type(err) is CheckpointError, (rank, type(err))
        assert "disagree on trainer.step" in str(err), (rank, str(err))
    assert dcp_save_called == []

    # Re-bind load_body's current_group for the deep-copy isolation check.
    _, path2, _, _, _, load_body2 = _four_rank_load(tmp_path / "copy_check", monkeypatch)
    header_path2 = os.path.join(path2, "header.json")
    raw_header2 = json.loads(open(header_path2, encoding="utf-8").read())
    raw_header2["user"] = {"step": 5, "nested": {"k": 1}}
    with open(header_path2, "w", encoding="utf-8") as f:
        json.dump(raw_header2, f)

    def mutate_header(header):
        assert header == {"step": 5, "nested": {"k": 1}}
        header["step"] = 999
        header["mutated"] = True
        header["nested"]["k"] = 999

    results, errors = _run_ranks(4, lambda group, fake: load_body2(group, fake, validate_header=mutate_header))
    assert errors == {}, errors
    for rank, res in results.items():
        assert res.header == {"step": 5, "nested": {"k": 1}}, (rank, res.header)


def test_listed_ranks_holding_part_of_a_mesh_are_refused_before_any_device_work(tmp_path, monkeypatch):
    """With ranks=, save, load, assign_canonical, and assign_canonical_stream check that the listed ranks hold their
    meshes whole before any device work: four listed ranks of a context of five, each holding one device of an
    eight-device mesh, are refused on every rank by all four, before any rank reshards its FSDP modules or writes
    anything. All four make their group from the ranks= passed."""
    this = threading.local()
    resharded, asked = [], []
    for module in (_save, _load, _canonical):
        monkeypatch.setattr(module, "current_group", lambda ranks=None: asked.append(ranks) or this.group)
        monkeypatch.setattr(module, "reshard_fsdp_modules", lambda model, m=module: resharded.append(m.__name__) or [])
        monkeypatch.setattr(module, "mesh_holding", lambda: (0, 8, 1))
    target = str(tmp_path / "step_0000001")
    arr = np.zeros((1, 1, 4, 2), dtype=np.float32)
    prepare_called = []

    def body(group, fake):
        this.group = Group(group.transport, (1, 2, 3, 4), 5)
        refused = []
        calls = (
            lambda: _save.save(target, model=object(), ranks=[1, 2, 3, 4]),
            lambda: _load.load(target, model=object(), ranks=[1, 2, 3, 4]),
            lambda: _canonical.assign_canonical(object(), {"w": arr}, ranks=[1, 2, 3, 4]),
            lambda: _canonical.assign_canonical_stream(
                object(),
                lambda _s: (
                    prepare_called.append(group.rank),
                    dcp.CanonicalAssignPlan(target_names=("w",), stream=lambda: [("w", arr)]),
                )[1],
                ranks=[1, 2, 3, 4],
            ),
        )
        for call in calls:
            try:
                call()
            except CheckpointError as err:
                refused.append(str(err))
        return refused

    results, errors = _run_ranks(4, body)
    assert errors == {} and prepare_called == []
    for rank, refused in results.items():
        assert len(refused) == 4, (rank, refused)
        for message in refused:
            assert message.startswith("the listed ranks hold only part of their meshes (mesh 0: 4 of its 8 devices)")
    assert resharded == [] and not os.path.exists(target)
    assert asked == [[1, 2, 3, 4]] * 16, "all four entry points pass ranks= on to current_group, on every rank"


def test_save_and_load_refuse_ranks_that_disagree_on_trainable_only(tmp_path, monkeypatch):
    """Ranks that disagree on ``trainable_only`` fail together on both ``save`` and ``load`` before any work."""
    _, _, _, _, shards, load_body = _four_rank_load(tmp_path, monkeypatch)
    resharded: list[int] = []
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda model: (resharded.append(1), [])[1])
    _, errors = _run_ranks(4, lambda group, fake: load_body(group, fake, trainable_only=group.rank == 0))
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError and "disagree on trainable_only" in str(err), (rank, str(err))
    assert shards == {}, "no rank read or placed anything"
    assert resharded == [], "no rank resharded FSDP modules on load"

    this = threading.local()
    monkeypatch.setattr(_save, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_save, "reshard_fsdp_modules", lambda model: (resharded.append(this.group.rank), [])[1])
    monkeypatch.setattr(_save, "collect_model", lambda model: [])
    monkeypatch.setattr(_save, "rank_record", _own_mesh_record)
    target = str(tmp_path / "step_0000003")

    def save_body(group, fake):
        this.group = group
        return _save.save(target, model=object(), trainable_only=group.rank == 0, rng=False)

    _, errors = _run_ranks(4, save_body)
    assert set(errors) == {0, 1, 2, 3}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError and "disagree on trainable_only" in str(err), (rank, str(err))
    assert resharded == [], "no rank resharded FSDP modules on save"
    assert not os.path.exists(target)


def test_trainable_only_succeeds_when_one_rank_has_only_frozen_params(tmp_path, monkeypatch):
    """When one rank holds only frozen parameters (e.g. a frozen pipeline stage) and another rank trains, the
    merged-plan check passes on both ``save`` and ``load``."""
    shape = (1, 1, 8, 16)
    single = world([R, R], (1, 1))
    src = arange(shape)

    this = threading.local()
    monkeypatch.setattr(_save, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_save, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(_save, "rank_record", _own_mesh_record)

    def _live_for_rank(rank: int):
        if rank == 0:
            return [
                LiveTensor(
                    "w_train",
                    SimpleNamespace(get_requires_grad=lambda: True),
                    info("w_train", single, shape, Identity()),
                )
            ]
        return [
            LiveTensor(
                "w_frozen",
                SimpleNamespace(get_requires_grad=lambda: False),
                info("w_frozen", single, shape, Identity()),
            )
        ]

    monkeypatch.setattr(_save, "collect_model", lambda model: _live_for_rank(this.group.rank))

    def fake_write_plan(staging, plan, by_key, threads, max_inflight, stats):
        if plan.files:
            assert [(i.key, i.data_offset, i.nbytes) for f in plan.files for i in f.items] == [
                ("w_train", 0, src.nbytes)
            ]
        crcs = {}
        for f in plan.files:
            full = os.path.join(staging, f.path)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            raw = src.tobytes()
            with open(full, "wb") as out:
                out.write(f.header)
                out.write(raw)
            for item in f.items:
                crcs[(item.key, f.index)] = zlib.crc32(raw)
        return crcs

    monkeypatch.setattr(_save, "_write_plan", fake_write_plan)
    ckpt = str(tmp_path / "step_0000004")

    def save_body(group, fake):
        this.group = group
        return _save.save(ckpt, model=object(), trainable_only=True, rng=False)

    _, errors = _run_ranks(2, save_body)
    assert errors == {}, errors
    assert read_index(ckpt).trainable_only is True
    assert set(read_index(ckpt).entries) == {"w_train"}

    shards = {}
    monkeypatch.setattr(_load, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_load, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(_load, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(_load, "collect_model", lambda model: _live_for_rank(this.group.rank))
    monkeypatch.setattr(
        _load, "_place", lambda live, arrays, device, local: shards.__setitem__(this.group.rank, arrays)
    )
    monkeypatch.setattr(_load, "check_label_unchanged", lambda live, when: None)

    def load_body(group, fake):
        this.group = group
        return _load.load(ckpt, model=object(), trainable_only=True, rng=False)

    _, errors = _run_ranks(2, load_body)
    assert errors == {}, errors
    assert 0 in shards and 1 not in shards
    assert_shards_equal(shards[0], expected_shards(src, single))


def test_assign_canonical_refuses_ranks_that_disagree_on_arrays(monkeypatch):
    """Ranks passing different (name, shape, dtype, value) arrays to ``assign_canonical`` fail together before any
    write."""
    this = threading.local()
    resharded = []
    monkeypatch.setattr(_canonical, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_canonical, "reshard_fsdp_modules", lambda model: (resharded.append(this.group.rank), [])[1])

    def shape_mismatch(group, fake):
        this.group = group
        arr = (
            np.zeros((1, 1, 8, 16), dtype=np.float32) if group.rank == 0 else np.zeros((1, 1, 8, 32), dtype=np.float32)
        )
        _canonical.assign_canonical(object(), {"w": arr})

    _, errors = _run_ranks(2, shape_mismatch)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError and "the arrays to assign" in str(err), (rank, str(err))
    assert resharded == [], "no rank resharded or placed anything"

    def value_mismatch(group, fake):
        this.group = group
        arr = np.zeros((1, 1, 8, 16), dtype=np.float32) if group.rank == 0 else np.ones((1, 1, 8, 16), dtype=np.float32)
        _canonical.assign_canonical(object(), {"w": arr})

    _, errors = _run_ranks(2, value_mismatch)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError and "the arrays to assign" in str(err), (rank, str(err))
    assert resharded == [], "no rank resharded or placed anything"

    def dtype_mismatch(group, fake):
        this.group = group
        arr = (
            np.zeros((1, 1, 8, 16), dtype=np.float32)
            if group.rank == 0
            else np.zeros((1, 1, 8, 16), dtype=ml_dtypes.bfloat16)
        )
        _canonical.assign_canonical(object(), {"w": arr})

    _, errors = _run_ranks(2, dtype_mismatch)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError and "the arrays to assign" in str(err), (rank, str(err))
    assert resharded == [], "no rank resharded or placed anything"

    def order_mismatch(group, fake):
        this.group = group
        a = np.zeros((1, 1, 8, 16), dtype=np.float32)
        b = np.ones((1, 1, 8, 16), dtype=np.float32)
        _canonical.assign_canonical(object(), {"a": a, "b": b} if group.rank == 0 else {"b": b, "a": a})

    _, errors = _run_ranks(2, order_mismatch)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        assert type(err) is CheckpointError and "the arrays to assign" in str(err), (rank, str(err))
    assert resharded == [], "no rank resharded or placed anything"

    # Non-contiguous bfloat16 arrays go through the multi-rank CRC32 path cleanly, and object / structured-object
    # arrays skip .view(np.uint8) and fail cleanly with DtypeMismatchError rather than crashing in check_arrays.
    single = world([R, R], (1, 1))
    shape = (1, 1, 8, 16)
    bf16_placed: dict[int, np.ndarray] = {}
    monkeypatch.setattr(
        _canonical,
        "collect_model",
        lambda model: [
            LiveTensor("model/w", SimpleNamespace(), info("model/w", single, shape, Identity(), dtype="BF16"))
        ],
    )
    monkeypatch.setattr(_canonical, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(_canonical, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(_canonical, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(
        _canonical, "_place", lambda lt, shards, device, local: bf16_placed.__setitem__(this.group.rank, shards[()])
    )
    bf16_non_contig = np.arange(8 * 16, dtype=np.float32).astype(ml_dtypes.bfloat16).reshape(1, 1, 16, 8).swapaxes(2, 3)
    assert not bf16_non_contig.flags.c_contiguous

    def bf16_ok(group, fake):
        this.group = group
        _canonical.assign_canonical(object(), {"w": bf16_non_contig})

    _, errors = _run_ranks(2, bf16_ok)
    assert errors == {}, errors
    for r in (0, 1):
        np.testing.assert_array_equal(bf16_placed[r].view(ml_dtypes.bfloat16), bf16_non_contig)

    for bad_arr in (
        np.empty(shape, dtype=object),
        np.empty(shape, dtype=np.dtype([("x", object)])),
    ):

        def obj_body(group, fake, bad=bad_arr):
            this.group = group
            _canonical.assign_canonical(object(), {"w": bad})

        _, errors = _run_ranks(2, obj_body)
        assert set(errors) == {0, 1}, errors
        for rank, err in errors.items():
            assert type(err) is DtypeMismatchError and "cannot convert" in str(err), (rank, str(err))


def test_assign_canonical_judges_unknown_names_over_union_of_ranks(monkeypatch):
    """On a multi-mesh or pipeline world where ranks hold different parameters, ``assign_canonical`` judges unknown
    names over the union of ranks and each rank places only the parameters it holds."""
    shape = (1, 1, 8, 16)
    single = world([R, R], (1, 1))
    a0 = arange(shape)
    a1 = arange(shape) + 1
    this = threading.local()
    placed: dict[int, dict[str, dict]] = {0: {}, 1: {}}

    monkeypatch.setattr(_canonical, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_canonical, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(_canonical, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(_canonical, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(_canonical, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(
        _canonical,
        "_place",
        lambda lt, shards, device, local: placed[this.group.rank].__setitem__(lt.key, dict(shards)),
    )

    def _live_for_rank(rank: int):
        key = f"model/stage{rank}/w"
        return [LiveTensor(key, SimpleNamespace(), info(key, single, shape, Identity()))]

    monkeypatch.setattr(_canonical, "collect_model", lambda model: _live_for_rank(this.group.rank))

    def ok_body(group, fake):
        this.group = group
        _canonical.assign_canonical(object(), {"stage0/w": a0, "stage1/w": a1})

    _, errors = _run_ranks(2, ok_body)
    assert errors == {}, errors
    assert {r: list(v) for r, v in placed.items()} == {0: ["model/stage0/w"], 1: ["model/stage1/w"]}
    assert_shards_equal(placed[0]["model/stage0/w"], expected_shards(a0, single))
    assert_shards_equal(placed[1]["model/stage1/w"], expected_shards(a1, single))

    placed[0].clear()
    placed[1].clear()

    def bad_body(group, fake):
        this.group = group
        _canonical.assign_canonical(object(), {"stage0/w": a0, "stage1/w": a1, "nope": a0})

    _, errors = _run_ranks(2, bad_body)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        assert type(err) is UnexpectedKeyError and "nope" in str(err), (rank, str(err))
    assert placed == {0: {}, 1: {}}, "no rank placed anything when an unknown name was present"

    # Batched assign where one rank holds none of the batch's parameters still enters the placing collective.
    placed[0].clear()
    placed[1].clear()

    def one_sided_batch_body(group, fake):
        this.group = group
        _canonical.assign_canonical(object(), {"stage0/w": a0})

    _, errors = _run_ranks(2, one_sided_batch_body)
    assert errors == {}, errors
    assert {r: list(v) for r, v in placed.items()} == {0: ["model/stage0/w"], 1: []}
    assert_shards_equal(placed[0]["model/stage0/w"], expected_shards(a0, single))


def test_assign_canonical_multi_rank_partial_update_reports_shared_mesh_restart(monkeypatch):
    """When one rank of a shared mesh fails mid-placement in ``assign_canonical``, every rank's error reports the
    partial update and advises restarting the job, including notes from ranks that already updated parameters."""
    shape = (1, 1, 8, 16)
    shared = world([R, S(2)], (1, 2))
    a0 = arange(shape)
    a1 = arange(shape) + 1
    this = threading.local()
    placed_shards: dict[int, dict[str, dict]] = {0: {}, 1: {}}

    monkeypatch.setattr(_canonical, "current_group", lambda ranks=None: this.group)
    monkeypatch.setattr(_canonical, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(_canonical, "local_coords", lambda: [(0, this.group.rank)])
    monkeypatch.setattr(_canonical, "mesh_device", lambda: SimpleNamespace(shape=(1, 2)))
    monkeypatch.setattr(_canonical, "check_label_unchanged", lambda lt, when: None)
    monkeypatch.setattr(
        _canonical,
        "collect_model",
        lambda model: [
            LiveTensor("model/w0", SimpleNamespace(), info("model/w0", shared, shape, Identity())),
            LiveTensor("model/w1", SimpleNamespace(), info("model/w1", shared, shape, Identity())),
        ],
    )

    def fail_rank1_on_w1(lt, shards, device, local):
        if this.group.rank == 1 and lt.key == "model/w1":
            raise RuntimeError("simulated device fault")
        placed_shards[this.group.rank][lt.key] = dict(shards)

    monkeypatch.setattr(_canonical, "_place", fail_rank1_on_w1)

    def body(group, fake):
        this.group = group
        _canonical.assign_canonical(object(), {"w0": a0, "w1": a1})

    _, errors = _run_ranks(2, body)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        msg = str(err)
        assert type(err) is CheckpointError, (rank, msg)
        assert "the model is partly updated" in msg, (rank, msg)
        assert "end the job and restart it" in msg, (rank, msg)
        assert "rank 0 had updated 2 of 2 parameters" in msg, (rank, msg)
    # Each rank placed only the shard belonging to its own mesh coordinate.
    all_w0 = expected_shards(a0, shared)
    all_w1 = expected_shards(a1, shared)
    assert_shards_equal(placed_shards[0]["model/w0"], {(0,): all_w0[(0,)]})
    assert_shards_equal(placed_shards[0]["model/w1"], {(0,): all_w1[(0,)]})
    assert_shards_equal(placed_shards[1]["model/w0"], {(1,): all_w0[(1,)]})
    assert "model/w1" not in placed_shards[1]

    # Failing during placement of the first parameter on a shared mesh advises restarting without claiming a partial
    # update when no rank completed a placement.
    def fail_on_first(lt, shards, device, local):
        if lt.key == "model/w0":
            raise RuntimeError("first-tensor device fault")

    monkeypatch.setattr(_canonical, "_place", fail_on_first)
    _, errors = _run_ranks(2, body)
    assert set(errors) == {0, 1}, errors
    for rank, err in errors.items():
        msg = str(err)
        assert "after 0 of 2 parameters were updated" in msg, (rank, msg)
        assert "end the job and restart it instead of assigning again" in msg, (rank, msg)
        assert "the model is partly updated" not in msg, (rank, msg)


def test_trainable_only_optimizer_param_groups_save_and_load_across_optimizer_setups(
    tmp_path, monkeypatch, expect_error
):
    """``save(..., trainable_only=True)`` strips frozen params from ``optimizer/param_groups.<g>.params``, so
    resuming with a trainable-only optimizer or a built-before-freezing optimizer both work, and loading a full
    checkpoint with ``trainable_only=True, strict=True`` still surfaces ``UnexpectedKeyError``."""
    shape = (1, 1, 8, 16)
    single = world([R, R], (1, 1))
    w_train = arange(shape)
    w_frozen = arange(shape) + 1
    opt_train = arange(shape) + 2
    opt_frozen = arange(shape) + 3

    def _make_model_live():
        return [
            LiveTensor(
                "model/train_w",
                SimpleNamespace(get_requires_grad=lambda: True),
                info("model/train_w", single, shape, Identity()),
            ),
            LiveTensor(
                "model/frozen_w",
                SimpleNamespace(get_requires_grad=lambda: False),
                info("model/frozen_w", single, shape, Identity()),
            ),
        ]

    def _make_opt_live(include_frozen: bool):
        items = [
            LiveTensor(
                "optimizer/exp_avg/train_w",
                SimpleNamespace(),
                dataclasses.replace(
                    info("optimizer/exp_avg/train_w", single, shape, Identity(), role="optimizer_state"),
                    param_ref="model/train_w",
                ),
            )
        ]
        members = "train_w\nfrozen_w" if include_frozen else "train_w"
        if include_frozen:
            items.append(
                LiveTensor(
                    "optimizer/exp_avg/frozen_w",
                    SimpleNamespace(),
                    dataclasses.replace(
                        info("optimizer/exp_avg/frozen_w", single, shape, Identity(), role="optimizer_state"),
                        param_ref="model/frozen_w",
                    ),
                )
            )
        scalars = {
            "optimizer/num_param_groups": 1,
            "optimizer/param_groups.0.params": members,
            "optimizer/steps": 3,
        }
        return items, scalars

    class _FakeOpt:
        def __init__(self, include_frozen: bool):
            self.include_frozen = include_frozen
            self.state = {
                "num_param_groups": 1,
                "param_groups.0.params": "train_w\nfrozen_w" if include_frozen else "train_w",
                "steps": 0,
            }

        def get_state_dict(self):
            return dict(self.state)

        def set_state_dict(self, state):
            self.state = dict(state)

    data_by_key = {
        "model/train_w": w_train,
        "model/frozen_w": w_frozen,
        "optimizer/exp_avg/train_w": opt_train,
        "optimizer/exp_avg/frozen_w": opt_frozen,
    }

    def fake_write_plan(staging, plan, by_key, threads, max_inflight, stats):
        crcs = {}
        for f in plan.files:
            path = os.path.join(staging, f.path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fp:
                fp.write(f.header)
                for it in f.items:
                    raw = data_by_key[it.key].tobytes()
                    fp.write(raw)
                    crcs[(it.key, f.index)] = zlib.crc32(raw)
        return crcs

    monkeypatch.setattr(_save, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(_save, "collect_model", lambda model: _make_model_live())
    monkeypatch.setattr(_save, "collect_optimizer", lambda opt, live_model: _make_opt_live(opt.include_frozen))
    monkeypatch.setattr(_save, "rank_record", _own_mesh_record)
    monkeypatch.setattr(_save, "_write_plan", fake_write_plan)

    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda model: [])
    monkeypatch.setattr(_load, "collect_model", lambda model: _make_model_live())
    monkeypatch.setattr(_load, "collect_optimizer", lambda opt, live_model: _make_opt_live(opt.include_frozen))
    monkeypatch.setattr(_load, "local_coords", lambda: [(0, 0)])
    monkeypatch.setattr(_load, "mesh_device", lambda: SimpleNamespace(shape=(1, 1)))
    monkeypatch.setattr(_load, "_place", lambda live, arrays, device, local: None)
    monkeypatch.setattr(_load, "check_label_unchanged", lambda live, when: None)

    # Save with built-before-freezing optimizer (trainable_only=True); index strips frozen_w from param_groups.
    ckpt_a = str(tmp_path / "ckpt_a")
    _save.save(ckpt_a, model=object(), optimizer=_FakeOpt(include_frozen=True), trainable_only=True, rng=False)
    assert read_index(ckpt_a).scalars["optimizer/param_groups.0.params"] == "train_w"

    # Scenario A: resume into a trainable-only optimizer (strict=True).
    opt_trainable = _FakeOpt(include_frozen=False)
    _load.load(ckpt_a, model=object(), optimizer=opt_trainable, trainable_only=True, rng=False)
    assert opt_trainable.state["steps"] == 3

    # Scenario B: save with trainable-only optimizer, load into a built-before-freezing optimizer (strict & non-strict).
    ckpt_b = str(tmp_path / "ckpt_b")
    _save.save(ckpt_b, model=object(), optimizer=_FakeOpt(include_frozen=False), trainable_only=True, rng=False)
    for strict in (True, False):
        opt_full = _FakeOpt(include_frozen=True)
        _load.load(ckpt_b, model=object(), optimizer=opt_full, trainable_only=True, strict=strict, rng=False)
        assert opt_full.state["steps"] == 3

    # Full checkpoint loaded with trainable_only=True, strict=True and a trainable-only optimizer raises
    # UnexpectedKeyError with the trainable_only hint (not shadowed by check_member_union).
    full_ckpt = str(tmp_path / "full_ckpt")
    _save.save(full_ckpt, model=object(), optimizer=_FakeOpt(include_frozen=True), trainable_only=False, rng=False)
    with expect_error(UnexpectedKeyError, "full checkpoint saved with trainable_only=False"):
        _load.load(full_ckpt, model=object(), optimizer=_FakeOpt(include_frozen=False), trainable_only=True, rng=False)
