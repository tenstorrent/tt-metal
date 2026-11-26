# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Saving and loading on some ranks of a world only: ``ranks=`` of ``ttml.distributed_checkpointing``.

Three ranks on one Blackhole host (``bh_three_ranks_two_meshes.textproto``): rank 0 alone on a ``[1, 2]`` mesh, ranks
1 and 2 sharing a ``[1, 4]`` mesh, two devices each. The listed ranks save and load among themselves while the others
do something else, as the rollout ranks of an asynchronous GRPO run do; their per-rank state is keyed by position in
the list, so a group on other world ranks, and of another size, restores it. Launch on one Blackhole host:

    tt-run --mesh-graph-descriptor \\
        tt-train/tests/python/distributed_checkpointing/bh_three_ranks_two_meshes.textproto \\
        --hosts "$(hostname)" --bare pytest tt-train/tests/python/distributed_checkpointing/test_dcp_training_ranks.py

``--bare`` keeps the ranks on shared memory, as ``dcp_harness.tt_run_command`` explains.

Every rank must see the same checkpoint directory: ``DCP_SHARED_TMP`` names it, the system temporary directory
otherwise. Without ``tt-run`` the module skips; ``test_dcp_cross_world`` runs it whole under tt-run, which is how CI
runs it.
"""

import gc
import os
import random

import numpy as np
import pytest
import ttnn
from dcp_harness import rank_world, ranks_in_step
from dcp_oracle import Loader, advance_generators
from dcp_shards import assert_same_shards, assert_some_differ, model_shards
from tp_block import fresh_tp

import ttml
import ttml.distributed_checkpointing as dcp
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


@pytest.fixture(autouse=True)
def _ranks_in_step(request, three_ranks):
    ranks_in_step(request.node.nodeid)


@pytest.fixture(autouse=True)
def ranks_in_lockstep():
    """Ranks that share a mesh must make the same device allocations and frees in the same order, so every test ends
    with a collection on each rank. This barrier is also the only one a test ends with: a rank that fails an assertion
    skips the rest of its test, and a barrier of the test's own would leave it one collective behind."""
    yield
    gc.collect()
    ttnn.distributed_context_barrier()


def _seed(seed: int) -> None:
    """Seed the generators a checkpoint stores besides ``ttml.init``'s, which the models are drawn from."""
    ttml.autograd.AutoContext.get_instance().set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def _states() -> tuple:
    """The ttml, python, numpy and ttml.init generators' states, through each generator's own API, not through the
    checkpoint code under test."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return (
        ttml.autograd.AutoContext.get_instance().get_generator_state(),
        random.getstate(),
        (name, keys.tobytes(), pos, has_gauss, cached),
        ttml.init.get_rng_state(),
    )


def _perturb() -> None:
    """Move every generator off the state a test expects back."""
    ttml.autograd.AutoContext.get_instance().set_seed(7)
    advance_generators()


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
    communicator, tag 0: one from rank 0, which is left out, from before the save, and one from rank 2 during the load,
    the direction of the group's own gather; neither is matched by the group's exchanges, which run on its own
    communicator. (Rank 2's waits until the pair's first save has made that communicator: tt-metal makes it under tag 0,
    which Open MPI matches against such a message between the members.) The files are named by world rank (1, 2), the
    per-rank state keyed by position (0, 1): each rank gets back its own shards, dataloader position and generators.
    Nothing trains: the models differ by their seeds."""
    rank, root = three_ranks
    path = os.path.join(root, dcp.step_dir_name(1))
    if rank == 0:
        # Small enough to go out eagerly: the send returns before rank 1 receives it, after the load.
        ttnn.distributed_context_send_bytes(NOTES[0], 1, 0)
        return
    received = NOTES
    try:
        local = local_coords()
        _seed(100 + rank)
        ttml.init.manual_seed(11)  # the same weights on both ranks of mesh 1, as one model's
        model, params, opt = fresh_tp(DIM)
        loader = Loader()
        loader.position = 10 * rank
        before, expected = model_shards(params, local), _states()
        dcp.save(path, model=model, optimizer=opt, dataloader=loader, header={"step": 1}, ranks=PAIR)
        if rank == 2:
            ttnn.distributed_context_send_bytes(NOTES[2], 1, 0)

        index, state = dcp.read_index(path), dcp.read_train_state(path)
        assert index.world["group_size"] == 2 and [r["world_rank"] for r in index.world["ranks"]] == PAIR
        assert {f.world_rank for f in index.files} == set(PAIR), "files are named by world rank"
        assert sorted(state["rng"]["ranks"]) == ["0", "1"], "per-rank state is keyed by position in the group"
        assert state["dataloader_ranks"] == {"0": {"position": 10}, "1": {"position": 20}}
        _perturb()
        ttml.init.manual_seed(12)
        model2, params2, opt2 = fresh_tp(DIM)
        loader2 = Loader()
        assert_some_differ(model_shards(params2, local), before)

        loaded = dcp.load(path, model=model2, optimizer=opt2, dataloader=loader2, ranks=PAIR)

        assert loaded.missing == [] and loaded.unexpected == []
        assert_same_shards(model_shards(params2, local), before, "parameters")
        assert loader2.position == 10 * rank, "this rank's own dataloader came back"
        assert _states() == expected, "this rank's own generators came back"
    finally:
        if rank == 1:  # whatever happened above, so no message is left behind
            received = {
                source: ttnn.distributed_context_recv_bytes(len(note), source, 0) for source, note in NOTES.items()
            }
    assert received == NOTES


def test_a_group_of_one_restores_the_state_at_its_position_on_another_mesh(three_ranks):
    """Rank 0 alone loads the checkpoint ranks 1 and 2 saved, onto its own [1, 2] mesh (TP 2, saved at TP 4). Its
    reference is rebuilt, not read back: weights are drawn at their global shape, so the model rank 1 built from seed 11
    built again at TP 2 holds what the load must place, and the generators seeded as rank 1 seeded them, then drawn as
    rank 1 drew them, hold what position 0, world rank 1, saved. The state of position 1 is not restored, which a
    warning says. Ranks 1 and 2 take no part."""
    rank, root = three_ranks
    if rank != 0:
        return
    path = os.path.join(root, dcp.step_dir_name(1))  # the previous test's checkpoint
    local = local_coords()
    _seed(101)
    ttml.init.manual_seed(11)
    _, reference, _ = fresh_tp(DIM)
    expected_shards, expected_states = model_shards(reference, local), _states()
    _perturb()
    ttml.init.manual_seed(12)
    model, params, opt = fresh_tp(DIM)
    loader = Loader()
    assert_some_differ(model_shards(params, local), expected_shards)

    with pytest.warns(UserWarning, match=r"saved by 2 rank\(s\) and is loaded by 1: .*position\(s\) \[1\] is not"):
        loaded = dcp.load(path, model=model, optimizer=opt, dataloader=loader, ranks=[0])

    assert loaded.missing == [] and loaded.unexpected == []
    assert_same_shards(model_shards(params, local), expected_shards, "parameters")
    assert loader.position == 10, "position 0's dataloader, which world rank 1 saved"
    assert _states() == expected_states, "position 0's generators, which world rank 1 saved"
