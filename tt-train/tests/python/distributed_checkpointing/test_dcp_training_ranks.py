# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Saving and loading on some ranks of a world only: ``ranks=`` of ``ttml.distributed_checkpointing``.

Three ranks on one Blackhole host (``bh_three_ranks_two_meshes.textproto``): rank 0 alone on a ``[1, 2]`` mesh, ranks
1 and 2 sharing a ``[1, 4]`` mesh, two devices each. The listed ranks save and load among themselves while the others
do something else, as the rollout ranks of an asynchronous GRPO run do; their per-rank state is keyed by position in
the list, so a group on other world ranks, and of another size, restores it. Launch on one Blackhole host:

    tt-run --mesh-graph-descriptor tt-train/tests/python/distributed_checkpointing/bh_three_ranks_two_meshes.textproto \\
        --hosts "$(hostname)" --bare pytest tt-train/tests/python/distributed_checkpointing/test_dcp_training_ranks.py

``--bare`` keeps the ranks on shared memory, as ``dcp_harness.tt_run_command`` explains.

Every rank must see the same checkpoint directory: ``DCP_SHARED_TMP`` names it, the system temporary directory
otherwise. Without ``tt-run`` the module skips; ``test_dcp_cross_world`` runs it whole under tt-run, which is how CI
runs it.
"""

import os
import random
import shutil
import tempfile

import pytest
import ttnn
from dcp_harness import ranks_in_step
from dcp_shards import assert_same_shards, model_shards
from tp_block import fresh_tp

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing._state_dict import local_coords, mesh_id

pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(1800)]

MESHES = {0: (1, 2), 1: (1, 4), 2: (1, 4)}  # each rank's view of its mesh
PAIR = [1, 2]  # the two ranks of mesh 1, which hold it whole
DIM = 64
# What a load restores of the generators every rank has; torch's only when torch was imported at the save.
GENERATORS = ("ttml", "python", "numpy", "ttml_init")


@pytest.fixture(scope="module")
def three_ranks():
    if not ttnn.using_distributed_env():
        pytest.skip("needs three ranks, one alone on a [1, 2] mesh and two sharing a [1, 4] mesh; launch with tt-run")
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    size, rank = int(ttnn.distributed_context_get_size()), int(ttnn.distributed_context_get_rank())
    if size != 3:
        pytest.skip(f"needs exactly three ranks, launched with {size}")
    ttml.open_device_mesh(ttml.Mesh(MESHES[rank], ("dp", "tp")))
    try:
        ctx = ttml.autograd.AutoContext.get_instance()
        ctx.initialize_parallelism_context(ttml.autograd.DistributedConfig(enable_ddp=False, enable_tp=True))
        meshes = [int(v) for v in ttnn.distributed_context_allgather_int(mesh_id())]
        assert meshes == [0, 1, 1], f"the descriptor placed the ranks on meshes {meshes}"
        root = os.path.join(os.environ.get("DCP_SHARED_TMP", tempfile.gettempdir()), f"dcp-ranks-{os.getuid()}")
        if rank == 0:
            shutil.rmtree(root, ignore_errors=True)
            os.makedirs(root, exist_ok=True)
        ttnn.distributed_context_barrier()
        yield rank, root
        ttnn.distributed_context_barrier()
        if rank == 0:
            shutil.rmtree(root, ignore_errors=True)
    finally:
        ttml.close_device_mesh()


@pytest.fixture(autouse=True)
def _ranks_in_step(request, three_ranks):
    ranks_in_step(request.node.nodeid)


def _generators(state: dict) -> dict:
    return {name: state[name] for name in GENERATORS}


def test_a_rank_whose_mesh_an_unlisted_rank_shares_is_refused(three_ranks, expect_error):
    """Rank 1 holds half of mesh 1, whose other half is rank 2's: a save or load without rank 2 is refused on every
    listed rank before any device work, and nothing is written. Rank 2 takes no part."""
    rank, root = three_ranks
    path = os.path.join(root, "refused")
    refusal = r"^the listed ranks hold only part of their meshes \(mesh 1: 2 of its 4 devices\): every rank that shares"
    if rank == 1:
        model, _, opt = fresh_tp(DIM)
        with expect_error(dcp.CheckpointError, refusal):
            dcp.save(path, model=model, optimizer=opt, ranks=[1])
    if rank in (0, 1):
        model, _, opt = fresh_tp(DIM)
        with expect_error(dcp.CheckpointError, refusal):
            dcp.save(path, model=model, optimizer=opt, ranks=[0, 1])
        with expect_error(dcp.CheckpointError, refusal):
            dcp.load(path, model=model, optimizer=opt, ranks=[0, 1])
    ttnn.distributed_context_barrier()
    assert os.listdir(root) == [], "nothing was written"


def test_the_listed_ranks_save_and_load_while_another_rank_sends_its_own_messages(three_ranks):
    """Ranks 1 and 2 save and load among themselves while rank 0, left out, has a message outstanding to rank 1 on the
    world communicator: the ranks' own communicator never mixes with it. The checkpoint's files are named by world
    rank (1 and 2), its per-rank state keyed by position (0 and 1). The load restores every shard and generator.

    Nothing trains: an op on mesh 1, which two processes share, may synchronize over the whole world, which rank 0
    does not join; the weights differ between the two models by their seeds instead."""
    rank, root = three_ranks
    path = os.path.join(root, dcp.step_dir_name(1))
    note = b"rank 0 is still here"
    if rank != 0:
        position = PAIR.index(rank)
        local = local_coords()
        ttml.init.manual_seed(11)  # the same weights on both ranks of mesh 1, as one model's
        model, params, opt = fresh_tp(DIM)
        before = model_shards(params, local)
        random.seed(100 + rank)  # each rank's own python generator, so a swapped entry would show
    ttnn.distributed_context_barrier()  # the message goes out only once the models are built
    if rank == 0:
        ttnn.distributed_context_send_bytes(note, 1, 0)
        assert ttnn.distributed_context_recv_bytes(2, 1, 0) == b"ok"
    else:
        dcp.save(path, model=model, optimizer=opt, header={"step": 1}, ranks=PAIR)

        index = dcp.read_index(path)
        assert index.world["group_size"] == 2 and [r["world_rank"] for r in index.world["ranks"]] == PAIR
        assert {f.world_rank for f in index.files} == set(PAIR), "files are named by world rank"
        stored = dcp.read_train_state(path)["rng"]["ranks"]
        assert sorted(stored) == ["0", "1"], "per-rank state is keyed by position in the group"
        random.seed(0)
        ttml.init.manual_seed(12)
        model2, params2, opt2 = fresh_tp(DIM)

        loaded = dcp.load(path, model=model2, optimizer=opt2, rng=True, ranks=PAIR)

        assert loaded.missing == [] and loaded.unexpected == []
        assert_same_shards(model_shards(params2, local), before, "parameters")
        now = dcp.capture_rng(rank=position)["ranks"][str(position)]
        assert _generators(now) == _generators(stored[str(position)]), "this rank's own generators came back"
        if rank == 1:
            assert ttnn.distributed_context_recv_bytes(len(note), 0, 0) == note
            ttnn.distributed_context_send_bytes(b"ok", 0, 0)
    ttnn.distributed_context_barrier()


def test_a_group_of_one_restores_the_state_at_its_position_on_another_mesh(three_ranks):
    """Rank 0 alone loads the checkpoint ranks 1 and 2 saved, onto its own [1, 2] mesh (TP 2, saved at TP 4): it
    restores the generators stored at position 0, which world rank 1 saved, and is warned that the state of position 1
    is not restored. Ranks 1 and 2 take no part."""
    rank, root = three_ranks
    path = os.path.join(root, dcp.step_dir_name(1))  # the previous test's checkpoint
    if rank == 0:
        random.seed(0)
        model, _, opt = fresh_tp(DIM)
        with pytest.warns(UserWarning, match=r"saved by 2 rank\(s\) and is loaded by 1: .*position\(s\) \[1\] is not"):
            loaded = dcp.load(path, model=model, optimizer=opt, rng=True, ranks=[0])
        assert loaded.missing == [] and loaded.unexpected == [] and "rng.python" in loaded.restored
        stored = dcp.read_train_state(path)["rng"]["ranks"]["0"]
        assert _generators(dcp.capture_rng(rank=0)["ranks"]["0"]) == _generators(stored)
    ttnn.distributed_context_barrier()
