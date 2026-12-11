# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.core.distributed.DistributedContext from Python: the current world, its all-gather, and its sub-contexts.
In a single process, as CI runs this file, the world is one rank; under tt-run every rank checks the same things:

    tt-run --mesh-graph-descriptor \\
        tt-train/tests/python/distributed_checkpointing/bh_two_1x2_meshes_one_host.textproto \\
        --hosts "$(hostname)" --bare pytest tt-train/tests/python/test_distributed_context.py
"""

import os
import subprocess
import sys

import pytest
import ttml
import ttnn

DistributedContext = ttml.core.distributed.DistributedContext


@pytest.fixture
def world():
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    return DistributedContext.get_current_world()


def test_current_world_is_ttnns(world):
    assert world.rank() == int(ttnn.distributed_context_get_rank())
    assert world.size() == int(ttnn.distributed_context_get_size())


def test_autocontext_returns_the_current_world(world):
    """AutoContext reaches the world however it was initialized; the fixture initializes it through ttnn."""
    ctx = ttml.autograd.AutoContext.get_instance().get_distributed_context()
    assert (ctx.rank(), ctx.size()) == (world.rank(), world.size())
    assert ctx.all_gather_int(5) == [5] * world.size()


def test_all_gather_int_returns_every_ranks_value_in_rank_order(world, expect_error):
    assert world.all_gather_int(world.rank() + 7) == [rank + 7 for rank in range(world.size())]
    for value in (-(2**63), 2**63 - 1):
        assert world.all_gather_int(value) == [value] * world.size()
    # Refused on the calling rank before the gather; here every rank passes it, so none is left waiting.
    with expect_error(TypeError, r"all_gather_int\(\): incompatible function arguments"):
        world.all_gather_int(2**63)


def test_sub_context_of_this_rank_alone(world):
    sub = world.create_sub_context([world.rank()])
    assert (sub.rank(), sub.size()) == (0, 1)
    assert sub.all_gather_int(-3) == [-3]
    sub.barrier()


def test_sub_context_numbers_its_ranks_in_list_order(world):
    ranks = list(reversed(range(world.size())))
    sub = world.create_sub_context(ranks)
    assert (sub.rank(), sub.size()) == (ranks.index(world.rank()), world.size())
    assert sub.all_gather_int(world.rank()) == ranks
    sub.barrier()


def test_sub_context_refuses_a_bad_list_before_any_message(world, expect_error):
    """Raised on the calling rank alone, before MPI sees the list: a repeated rank would otherwise wait for its own
    second copy forever."""
    me, size = world.rank(), world.size()
    with expect_error(ValueError, rf"^create_sub_context: the list \[{me}, {me}\] repeats rank {me}$"):
        world.create_sub_context([me, me])
    with expect_error(ValueError, rf"holds rank {size}, outside this context of {size} ranks$"):
        world.create_sub_context([me, size])
    with expect_error(ValueError, rf"^create_sub_context: the list \[\] leaves out this rank \({me}\)"):
        world.create_sub_context([])


def test_current_world_refuses_before_initialization(release_metal_env):
    # A fresh interpreter outside any MPI launch: this test process may already have initialized the context. The
    # child imports ttml, which waits for any device this process still holds: release them first.
    release_metal_env()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PRTE_", "TT_RUN_"))}
    code = (
        "import ttml, ttnn\n"
        "assert not ttnn.distributed_context_is_initialized()\n"
        "try:\n"
        "    ttml.core.distributed.DistributedContext.get_current_world()\n"
        "except RuntimeError as err:\n"
        "    print('refused:', err)\n"
        "print('initialized after:', ttnn.distributed_context_is_initialized())\n"
    )
    # Well inside pytest's own 300 s limit, so a hung child reports its output here.
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "refused: the distributed context is not initialized" in proc.stdout, proc.stdout + proc.stderr
    assert "initialized after: False" in proc.stdout, proc.stdout + proc.stderr
