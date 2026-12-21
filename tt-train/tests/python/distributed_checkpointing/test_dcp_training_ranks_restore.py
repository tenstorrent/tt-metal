# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Restoring in a new world, on other ranks, a checkpoint some ranks saved, and resuming training from it.

``test_dcp_training_ranks`` has ranks 1 and 2 of its world (rank 0 alone on a ``[1, 2]`` mesh, ranks 1 and 2 sharing a
``[1, 4]`` mesh) train a TP block, save with ``ranks=[1, 2]`` and train on: the run that never stopped. This module
restores that checkpoint in a new world whose shared mesh comes first (``bh_three_ranks_shared_first.textproto``), so
ranks 0 and 1 share the ``[1, 4]`` mesh and restore with ``ranks=[0, 1]``: world rank 0 takes position 0, which world
rank 1 saved, and world rank 1 position 1, which world rank 2 saved. They train the same steps (``dcp_resume``) and
write their records, which ``test_dcp_cross_world`` compares with the run that never stopped. Rank 2 takes no part.

After the save, launch on one Blackhole host:

    DCP_RESUME_DIR=<the save's directory> tt-run --mesh-graph-descriptor \\
        tt-train/tests/python/distributed_checkpointing/bh_three_ranks_shared_first.textproto --hosts "$(hostname)" \\
        --bare pytest tt-train/tests/python/distributed_checkpointing/test_dcp_training_ranks_restore.py

Without tt-run or ``DCP_RESUME_DIR`` the module skips; ``test_dcp_cross_world`` runs the save and the restore, which is
how CI runs them.
"""

import os

import pytest
import ttnn

# ranks_in_lockstep is an autouse fixture: importing it applies it to this module's tests.
from dcp_harness import rank_world, ranks_in_lockstep  # noqa: F401
from dcp_resume import RESUME_DIR, restore_and_resume

from ttml.distributed_checkpointing._state_dict import mesh_id

pytestmark = [pytest.mark.requires_device, pytest.mark.timeout(1800)]

MESHES = [0, 0, 1]  # each world rank's mesh id
PAIR = [0, 1]  # the two ranks of the [1, 4] mesh, which restore what world ranks 1 and 2 saved


@pytest.fixture(scope="module")
def restore_world():
    root = os.environ.get(RESUME_DIR)
    if not root:
        pytest.skip(f"restores a checkpoint test_dcp_training_ranks saved: set {RESUME_DIR}")
    what = "three ranks, ranks 0 and 1 sharing a [1, 4] mesh"
    with rank_world(3, lambda rank: (1, 4) if rank in PAIR else (1, 2), "restore", what) as (rank, _):
        placed = [int(v) for v in ttnn.distributed_context_allgather_int(mesh_id())]
        assert placed == MESHES, f"the descriptor placed the ranks on meshes {placed}, not {MESHES}"
        yield rank, root


def test_the_pair_restores_the_checkpoint_and_resumes(restore_world):
    """Ranks 0 and 1 load the checkpoint with ranks=[0, 1] and train on, writing their records. The comparison with
    the run that never stopped runs after the world, in test_dcp_cross_world, so a mismatch fails there instead of
    stopping one rank of the pair while the other trains on."""
    rank, root = restore_world
    if rank in PAIR:
        restore_and_resume(rank, PAIR, root)
