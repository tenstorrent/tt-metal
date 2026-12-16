# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.core.distributed.DistributedContext from Python: the current world, its all-gather, and its sub-contexts, with
and without a tag. In a single process, as CI runs this file, the world is one rank; under tt-run (one host) every rank
checks the same things:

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
    """AutoContext reaches the world itself however it was initialized; the fixture initializes it through ttnn."""
    ctx = ttml.autograd.AutoContext.get_instance().get_distributed_context()
    assert ctx is world
    assert ctx.all_gather_int(5) == [5] * world.size()


def test_all_gather_int_carries_64_bit_values(world, expect_error):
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


def test_sub_context_refuses_a_bad_list_before_any_message(world, expect_error):
    """Raised on the calling rank alone, before MPI sees the list, with or without a tag: a repeated rank would
    otherwise wait for its own second copy forever."""
    me, size = world.rank(), world.size()
    for tag in (None, "ttml.test.refused"):
        with expect_error(ValueError, rf"^create_sub_context: the list \[{me}, {me}\] repeats rank {me}$"):
            world.create_sub_context([me, me], tag=tag)
        with expect_error(ValueError, rf"holds rank {size}, outside this context of {size} ranks$"):
            world.create_sub_context([me, size], tag=tag)
        with expect_error(ValueError, rf"^create_sub_context: the list \[\] leaves out this rank \({me}\)"):
            world.create_sub_context([], tag=tag)


def test_tagged_sub_context_of_this_rank_alone(world):
    """A list of this rank alone needs nothing from the launcher, so it works in any launch."""
    sub = world.create_sub_context([world.rank()], tag="ttml.test.alone")
    assert (sub.rank(), sub.size()) == (0, 1)
    assert sub.all_gather_int(7) == [7]


def test_tagged_sub_context_refuses_a_bad_tag_before_any_message(world, expect_error):
    """MPI reads a tag up to its first NUL, so "a\\0b" would be the tag "a"; empty and over-long tags are refused too."""
    for tag in ("", "a\0b", "x" * 256):
        with expect_error(ValueError, r"^create_sub_context: the string tag must be 1 to 255 characters without a NUL"):
            world.create_sub_context([world.rank()], tag=tag)


def test_tagged_sub_contexts_are_supported_where_these_tests_run(world):
    """Without an MPI launch the context is single-host; mpirun, prterun and tt-run set PRTE_LAUNCHED, whose
    runtime the tagged creation goes through. So the two-rank test below cannot skip unseen under tt-run. Any other
    MPI launch tt-metal recognises (srun --mpi=pmix sets PMIX_RANK only, TT_METAL_MPI_INIT=always starts MPI alone)
    does not support it."""
    mpi = any(name in os.environ for name in ("OMPI_COMM_WORLD_SIZE", "PMIX_RANK"))
    if (mpi or os.environ.get("TT_METAL_MPI_INIT") == "always") and "PRTE_LAUNCHED" not in os.environ:
        pytest.skip("an MPI launch that is not mpirun, prterun or tt-run")
    assert world.supports_tagged_sub_context() is True


def test_tagged_sub_context_leaves_a_pending_message_alone(world):
    """Rank 1 has a tag-0 message to rank 0 outstanding while ranks 0 and 1 make a tagged sub-context; rank 0 then
    receives it as sent. Made without a tag, the creation can take that message in place of one of its own."""
    if world.size() < 2 or not world.supports_tagged_sub_context():
        pytest.skip("needs two ranks or more, and tagged sub-contexts")
    note = b"rank 1's own message"
    me = world.rank()
    if me == 1:
        world.send(note, 0, 0)  # small enough to go out eagerly on one host: it returns before rank 0 receives it
    shape = gathered = received = None
    if me < 2:
        sub = world.create_sub_context([0, 1], tag="ttml.test.pending")
        shape, gathered = (sub.rank(), sub.size()), sub.all_gather_int(10 + me)
        received = world.recv(len(note), 1, 0) if me == 0 else note
    world.barrier()  # before any assert: a rank failing one alone would leave the others in the barrier
    if me < 2:
        assert shape == (me, 2)
        assert gathered == [10, 11]
        assert received == note


def test_current_world_refuses_before_initialization(release_metal_env):
    # A fresh interpreter outside any MPI launch: this test process may already have initialized the context. The
    # child imports ttml, which waits for any device this process still holds: release them first. AutoContext's getter
    # refuses alike.
    release_metal_env()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PRTE_", "TT_RUN_"))}
    code = (
        "import ttml, ttnn\n"
        "assert not ttnn.distributed_context_is_initialized()\n"
        "try:\n"
        "    ttml.core.distributed.DistributedContext.get_current_world()\n"
        "except RuntimeError as err:\n"
        "    print('refused:', err)\n"
        "try:\n"
        "    ttml.autograd.AutoContext.get_instance().get_distributed_context()\n"
        "except RuntimeError as err:\n"
        "    print('autocontext refused:', err)\n"
        "print('initialized after:', ttnn.distributed_context_is_initialized())\n"
    )
    # Well inside pytest's own 300 s limit, so a hung child reports its output here.
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    except subprocess.TimeoutExpired as err:
        # run() killed the child; what it wrote comes back as bytes even with text=True.
        output = "".join(
            s.decode(errors="replace") if isinstance(s, bytes) else s or "" for s in (err.stdout, err.stderr)
        )
        pytest.fail(f"the child hung for {err.timeout} s; its output:\n{output}")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "\nrefused: the distributed context is not initialized" in "\n" + proc.stdout, proc.stdout + proc.stderr
    assert "autocontext refused: the distributed context is not initialized" in proc.stdout, proc.stdout + proc.stderr
    assert "initialized after: False" in proc.stdout, proc.stdout + proc.stderr
