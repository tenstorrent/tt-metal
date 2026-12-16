# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Saving and loading on some ranks of a world only: ``ranks=`` of ``ttml.distributed_checkpointing``.

Three ranks on one Blackhole host (``bh_three_ranks_two_meshes.textproto``): rank 0 alone on a ``[1, 2]`` mesh, ranks
1 and 2 sharing a ``[1, 4]`` mesh, two devices each. The listed ranks save and load among themselves while the others
do something else, as the rollout ranks of an asynchronous GRPO run do; their per-rank state is keyed by position in
the list, so a group on other world ranks, and of another size, restores it. The last test trains, saves and trains on,
for ``test_dcp_training_ranks_restore`` to resume in other worlds. Launch on one Blackhole host:

    tt-run --mesh-graph-descriptor \\
        tt-train/tests/python/distributed_checkpointing/bh_three_ranks_two_meshes.textproto \\
        --hosts "$(hostname)" --bare pytest tt-train/tests/python/distributed_checkpointing/test_dcp_training_ranks.py

``--bare`` keeps the ranks on shared memory, as ``dcp_harness.tt_run_command`` explains.

Every rank must see the same checkpoint directory: ``DCP_SHARED_TMP`` names it, the system temporary directory
otherwise. Without ``tt-run`` the module skips; ``test_dcp_cross_world`` runs it whole under tt-run, which is how CI
runs it.
"""

import os
import traceback

import pytest
import torch
import ttnn

# ranks_in_lockstep is an autouse fixture: importing it applies it to this module's tests.
from dcp_harness import rank_world, ranks_in_lockstep
from dcp_oracle import Loader, generator_states, perturb_generators
from dcp_resume import RESUME_DIR, save_and_train_on
from dcp_shards import assert_same_shards, assert_some_differ, model_shards
from tp_block import fresh_tp

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.common.utils import set_seed
from ttml.distributed_checkpointing._state_dict import local_coords, mesh_id

pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(1800)]

MESHES = {0: (1, 2), 1: (1, 4), 2: (1, 4)}  # each rank's view of its mesh
PAIR = [1, 2]  # the two ranks of mesh 1, which hold it whole
DIM = 64
NOTES = {0: b"rank 0 is left out", 2: b"rank 2 is listed"}  # sent to rank 1 on the world communicator, tag 0


@pytest.fixture(scope="module")
def three_ranks():
    what = "three ranks, one alone on a [1, 2] mesh and two sharing a [1, 4] mesh"
    with rank_world(3, MESHES.__getitem__, "ranks", what) as (rank, root):
        meshes = [int(v) for v in ttnn.distributed_context_allgather_int(mesh_id())]
        assert meshes == [0, 1, 1], f"the descriptor placed the ranks on meshes {meshes}"
        yield rank, root


def _seeded_pair_model(rank: int):
    """The model, optimizer and dataloader world rank ``rank`` of the pair saves, built from seeds alone, so another
    rank can build them again: the generators seeded from the rank (torch's too, which ``set_seed`` leaves alone, since
    checkpoints store it), the weights from seed 11 on both ranks of mesh 1, as one model's. (model, params, opt,
    loader)"""
    set_seed(100 + rank)
    torch.manual_seed(100 + rank)
    ttml.init.manual_seed(11)
    model, params, opt = fresh_tp(DIM)
    loader = Loader()
    loader.position = 10 * rank
    return model, params, opt, loader


@pytest.fixture(scope="module")
def pair_checkpoint(three_ranks):
    """A checkpoint ranks 1 and 2 save among themselves, for a test that loads it elsewhere: its path, and the save's
    failure as text or None. The save runs when the fixture is set up, before the test's step check, so every load
    comes after it. A failed save is raised by the test once past that check: raised here, it would leave rank 0
    waiting in the check alone."""
    rank, root = three_ranks
    path = os.path.join(root, "pair", dcp.step_dir_name(1))
    failure = None
    if rank in PAIR:
        try:
            model, _, opt, loader = _seeded_pair_model(rank)
            dcp.save(path, model=model, optimizer=opt, dataloader=loader, header={"step": 1}, ranks=PAIR)
        except Exception:  # noqa: BLE001  (raised by the test, after the step check)
            failure = traceback.format_exc()
    return path, failure


def test_a_rank_whose_mesh_an_unlisted_rank_shares_is_refused_before_any_device_work(three_ranks, expect_error):
    """Rank 1 holds half of mesh 1, whose other half is rank 2's: a save or load listing rank 1 without rank 2 is
    refused on every listed rank before any device work (the models are placeholders, which nothing touches) and before
    anything is written. Rank 2 takes no part."""
    rank, root = three_ranks
    path = os.path.join(root, "refused")
    refusal = r"^the listed ranks hold only part of their meshes \(mesh 1: 2 of its 4 devices\): every rank that shares"
    if rank in (0, 1):
        with expect_error(dcp.CheckpointError, refusal):
            dcp.save(path, model=object(), ranks=[0, 1])
        with expect_error(dcp.CheckpointError, refusal):
            dcp.load(path, model=object(), ranks=[0, 1])
    if rank == 1:  # after the pair's collectives, so a failure here leaves no other rank waiting in one
        with expect_error(dcp.CheckpointError, refusal):
            dcp.save(path, model=object(), ranks=[1])
    assert not os.path.exists(path) and not [n for n in os.listdir(root) if n.startswith("refused")]


def test_the_listed_ranks_save_and_load_while_the_others_send_their_own_messages(three_ranks):
    """Ranks 1 and 2 save and load among themselves. Meanwhile two messages to rank 1 are outstanding on the world
    communicator, tag 0, from before the save until after the load: one from rank 0, which is left out, and one from
    rank 2, a member, in the direction of the group's own gather. Neither is matched by the group's exchanges, which run
    on its own communicator, nor by the pair's first save making that communicator: it is made under DCP's tag, where a
    tag-0 MPI_Comm_create_group would take rank 2's message. The files are named by world rank (1, 2), the per-rank
    state keyed by position (0, 1): each rank gets back its own shards, dataloader position and generators. Nothing
    trains: the models differ by their seeds."""
    rank, root = three_ranks
    path = os.path.join(root, dcp.step_dir_name(1))
    if rank != 1:
        # Small enough to go out eagerly: the send returns before rank 1 receives it, after the load.
        ttnn.distributed_context_send_bytes(NOTES[rank], 1, 0)
    if rank == 0:
        return
    received = NOTES
    try:
        local = local_coords()
        model, params, opt, loader = _seeded_pair_model(rank)
        before, expected = model_shards(params, local), generator_states()
        dcp.save(path, model=model, optimizer=opt, dataloader=loader, header={"step": 1}, ranks=PAIR)
        index, state = dcp.read_index(path), dcp.read_train_state(path)
        perturb_generators()
        ttml.init.manual_seed(12)
        model2, params2, opt2 = fresh_tp(DIM)
        loader2 = Loader()
        fresh = model_shards(params2, local)

        loaded = dcp.load(path, model=model2, optimizer=opt2, dataloader=loader2, ranks=PAIR)

        # Checked once both members are past the load: a member failing a check alone before it would leave the
        # other waiting in the load's first exchange.
        assert index.world["group_size"] == 2 and [r["world_rank"] for r in index.world["ranks"]] == PAIR
        assert {f.world_rank for f in index.files} == set(PAIR), "files are named by world rank"
        assert sorted(state["rng"]["ranks"]) == ["0", "1"], "per-rank state is keyed by position in the group"
        assert state["dataloader_ranks"] == {"0": {"position": 10}, "1": {"position": 20}}
        assert_some_differ(fresh, before)
        assert loaded.missing == [] and loaded.unexpected == []
        assert_same_shards(model_shards(params2, local), before, "parameters")
        assert loader2.position == 10 * rank, "this rank's own dataloader came back"
        assert generator_states() == expected, "this rank's own generators came back"
    finally:
        if rank == 1:  # whatever happened above, so no message is left behind
            received = {
                source: ttnn.distributed_context_recv_bytes(len(note), source, 0) for source, note in NOTES.items()
            }
    assert received == NOTES


def test_a_group_of_one_restores_the_state_at_its_position_on_another_mesh(three_ranks, pair_checkpoint):
    """Rank 0 alone loads a checkpoint ranks 1 and 2 saved, onto its own [1, 2] mesh (TP 2, saved at TP 4). Its
    reference is rebuilt, not read back: weights are drawn at their global shape, so the model rank 1 built from seed 11
    built again at TP 2 holds what the load must place, and the generators seeded as rank 1 seeded them, then drawn as
    rank 1 drew them, hold what position 0, world rank 1, saved. The state of position 1 is not restored, which a
    warning says. Rank 0 then saves alone, as the trainer of an asynchronous GRPO run does while its rollout ranks
    serve: a group of one, its files named by its world rank, its per-rank state stored for position 0. Ranks 1 and 2
    take no part."""
    rank, root = three_ranks
    path, failure = pair_checkpoint
    if failure is not None:
        pytest.fail(f"the pair's save failed:\n{failure}")
    if rank != 0:
        return
    local = local_coords()
    _, reference, _, _ = _seeded_pair_model(1)  # what world rank 1 built and saved, at this rank's TP 2
    expected_shards, expected_states = model_shards(reference, local), generator_states()
    perturb_generators()
    ttml.init.manual_seed(12)
    model, params, opt = fresh_tp(DIM)
    loader = Loader()
    assert_some_differ(model_shards(params, local), expected_shards)

    warning = r"saved by 2 rank\(s\) and is loaded by 1: each rank restores the generators and dataloader state .*"
    with pytest.warns(UserWarning, match=warning + r"position\(s\) \[1\] is not"):
        loaded = dcp.load(path, model=model, optimizer=opt, dataloader=loader, ranks=[0])

    assert loaded.missing == [] and loaded.unexpected == []
    assert_same_shards(model_shards(params, local), expected_shards, "parameters")
    assert loader.position == 10, "position 0's dataloader, which world rank 1 saved"
    assert generator_states() == expected_states, "position 0's generators, which world rank 1 saved"

    solo = os.path.join(root, "solo", dcp.step_dir_name(1))
    dcp.save(solo, model=model, optimizer=opt, dataloader=loader, header={"step": 1}, ranks=[0])
    index, state = dcp.read_index(solo), dcp.read_train_state(solo)
    assert index.world["group_size"] == 1 and [r["world_rank"] for r in index.world["ranks"]] == [0]
    assert {f.world_rank for f in index.files} == {0}, "files are named by world rank"
    assert sorted(state["rng"]["ranks"]) == ["0"], "the generators are stored for position 0"


def test_the_pair_trains_saves_and_trains_on(three_ranks):
    """Ranks 1 and 2 train, save among themselves and train on: the run that never stopped, whose checkpoint
    ``test_dcp_training_ranks_restore`` resumes in other worlds. Each writes its record (``dcp_resume``) into
    ``DCP_RESUME_DIR``, or into this module's directory when the module runs alone. Rank 0 takes no part."""
    rank, root = three_ranks
    if rank in PAIR:
        save_and_train_on(rank, PAIR, os.environ.get(RESUME_DIR) or os.path.join(root, "resume"))
