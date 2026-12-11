# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Quasar-native binary_ng: proof that the native factory ran, and that it computed the predicted answer.

On Quasar the native factory is the only factory of the default path: the Metal 2.0 factory is fenced, so a program
that the native gate refuses raises. So an op that returns ran native, and the native tests check its output, not its
route: they compare bits with the bf16 oracles. The Metal 2.0 factory runs only with TTNN_QSR_NATIVE=0;
test_fallback_factory_is_engaged checks that, from the kernel sources in the inspector's kernels.yaml.

The native factory is the default on Quasar, and TTNN_QSR_NATIVE=0 turns it off. The tests read that state
from the environment rather than parametrize it: the program cache resolves the factory from a cached index, so
flipping the knob in-process would silently re-run the previous program. So the native tests run by default, and
test_fallback_factory_is_engaged runs in a process with TTNN_QSR_NATIVE=0. Off Quasar the native tests skip.

Every TTNN_QSR_* tuning knob left unset takes the rule's value (resolve_native_config in
binary_ng_utils.cpp): 4 compute threads; where the operands move over the NoC, a reader thread per compute
thread and the writer threads that the 6 DM cores leave, and one of each where they are borrowed. The batch size is
the max batch size, the tiles that a DST section holds: 8 on the FPU kernel, 4 on the SFPU kernel (2 in fp32) and 2 on
its where branch. The DM kernels move one batch per barrier, in rings of two batches per thread, and the compute runs
batches of that size where each compute thread owns one tile counter of each ring. Every compute batch is exact. The
tests in this process use DRAM tensors unless a case names L1. Each test predicts its output from its
configuration: the tests in this process from the invocation's knobs, the arms from their own. A test that predicts
wrong output is a strict expected failure, and it passes only on exactly the predicted wrong tiles.
"""

import hashlib
import json
import math
import os
import re
import subprocess
import sys

import pytest
import torch

import ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar import binary_ng_mx_test_utils as mx
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar import mx_reference_codec as ref
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    _ULP,
    _add_goldens,
    _fpu_add_bf16,
    _fpu_aligned_sum,
    _matches_none,
    _run,
    _sfpu_square_bf16,
    bound_kernel_sources,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from tt_py_test_utils_common.utility_functions import is_quasar

# The benchmark shape: 32x40 tiles = 1280 tiles, ~40/core on the Quasar simulator's 8x4 worker grid.
# Matches _INTERLEAVED_SHAPE in test_binary_ng_no_bcast.py so cycle counts are comparable.
_INTERLEAVED_SHAPE = (32 * 32, 40 * 32)


def _native_enabled():
    # On Quasar unless TTNN_QSR_NATIVE=0, matching native_tuning() in binary_ng_utils.cpp, which refuses any value but
    # 0 and 1. Off Quasar the gate refuses every op, so the native tests skip there.
    return is_quasar() and os.environ.get("TTNN_QSR_NATIVE", "") != "0"


# The rule's value of every knob left unset. Mirrors resolve_native_config in binary_ng_utils.cpp: a test whose
# prediction disagrees with the device is how a change on either side shows up. The DM batch is the max batch size (8
# on the FPU kernel, 4 and 2 on the SFPU kernel), in rings of twice that; no prediction reads it, and the log test
# checks it.
_RULE_COMPUTE_THREADS = 4
# The FPU kernel's rule batch is 8, the tiles that a 16-bit DST section holds, at every ring stride.
_RULE_TILES_PER_CYCLE = 8
# The SFPU kernel's rule batch is 4: it holds a tile in two DST slots, so 4 tiles fill a 16-bit DST section. In fp32
# the rule runs it at 2; no prediction reads that batch, as SFPU batches are exact, and the log test checks it.
_RULE_SFPU_TILES_PER_CYCLE = 4
_USER_DM_CORES = 6

# The worker clusters of the simulator's 8x4 grid, which every test here assumes.
_CLUSTERS = 32


# What a program moves, as (an input moves over the NoC, the output moves over the NoC): all of them over the NoC,
# or all of them borrowed in place. _path gives the others.
_NOC = (True, True)
_BORROWED = (False, False)


def _resolve(knobs, path, sfpu=False):
    """(R, C, W, compute batch) of a program run with `knobs`, a mapping of TTNN_QSR_* names to values.

    `path` is _NOC, _BORROWED or one from _path. A borrowed pair of inputs or a borrowed output runs one reader or
    writer thread whatever is set. `sfpu` is True for an op on the SFPU kernel, whose rule batch is smaller. An empty
    value counts as unset, as in native_tuning().
    """
    inputs_move, output_moves = path

    def knob(name, rule):
        value = knobs.get(name, "")
        return int(value) if value else rule

    c = knob("TTNN_QSR_COMPUTE_THREADS", _RULE_COMPUTE_THREADS)
    r = knob("TTNN_QSR_READER_THREADS", c) if inputs_move else 1
    w = knob("TTNN_QSR_WRITER_THREADS", min(c, max(1, _USER_DM_CORES - r))) if output_moves else 1
    rule_batch = _RULE_SFPU_TILES_PER_CYCLE if sfpu else _RULE_TILES_PER_CYCLE
    batch = knob("TTNN_QSR_TILES_PER_CYCLE", rule_batch if r <= c and w <= c else 1)
    return r, c, w, batch


def _path(borrowed):
    """The path of a program that borrows `borrowed`, a string of the operands "a", "b" and "c" it holds in place."""
    return ("a" not in borrowed or "b" not in borrowed, "c" not in borrowed)


def _route(case, knobs):
    """(DM cores, clusters) that run the program of `case` under `knobs`: R + W, and the clusters of its split."""
    _, path, split = case
    r, _, w, _ = _resolve(knobs, path)
    return r + w, len(split)


# No tile is wrong: the binary unpack steps a batch by the ring stride (#61774). Kept so a new defect can be modeled.
def _batched_wrong_tiles(tiles_per_cluster, knobs, path, sfpu=False):
    return 0


def _noc_split(tiles, clusters=_CLUSTERS):
    """Each cluster's tile count on the NoC path, which split_work_to_cores spreads over the worker clusters."""
    per_cluster, extra = divmod(tiles, clusters)
    return [per_cluster + 1] * extra + [per_cluster] * (clusters - extra)


def _wrong_tiles(got, goldens):
    """The 32x32 tiles of a 2D output in which any element matches none of the oracles."""
    differ = _matches_none(got, goldens)
    height, width = differ.shape[-2:]
    return int(differ.reshape(-1, height // 32, 32, width // 32, 32).any(dim=4).any(dim=2).sum())


def _threads(r, c, w):
    return {"TTNN_QSR_READER_THREADS": str(r), "TTNN_QSR_COMPUTE_THREADS": str(c), "TTNN_QSR_WRITER_THREADS": str(w)}


# Compute batching off. Every other knob keeps the rule's value.
_COMPUTE_BATCH_1 = {"TTNN_QSR_TILES_PER_CYCLE": "1"}

# Batch 1 in every role: on ttsim the host profiler aborts on some batched programs. A test that sets
# TT_METAL_DEVICE_PROFILER takes these two knobs, not _COMPUTE_BATCH_1 alone, and _run_shard_arm asserts it.
_PROFILED_BATCH_1 = {**_COMPUTE_BATCH_1, "TTNN_QSR_DM_BATCH": "1"}

# One tile per DM transfer and per compute batch, in rings of two entries per thread, so that a thread's ring
# wraps every two tiles.
_PER_TILE = {"TTNN_QSR_DM_BATCH": "1", "TTNN_QSR_ENTRIES_PER_THREAD": "2", "TTNN_QSR_TILES_PER_CYCLE": "1"}

# The invocation's knobs, which every test in this process runs with.
_PARENT_KNOBS = {k: v for k, v in os.environ.items() if k.startswith("TTNN_QSR_")}


class _WrongOutput(Exception):
    """An op ran to completion on the expected factory, and its output differs from the bf16 oracles."""


# A test whose prediction has wrong tiles is a strict expected failure; _batched_wrong_tiles predicts none today.
# strict=True: when the batched output changes, the counts move, and the run fails until the predictions follow.
_BATCHED_REASON = "compute batching: a modeled defect leaves these tiles wrong"
_BATCHED_XFAIL = pytest.mark.xfail(raises=_WrongOutput, strict=True, reason=_BATCHED_REASON)


def _expectation_marks(expected_wrong):
    """A test that predicts wrong output is a strict expected failure."""
    return [_BATCHED_XFAIL] if expected_wrong > 0 else []


def _matches_prediction(got, goldens, expected_wrong, what):
    """Assert that exactly the predicted number of output tiles differ from the oracles; 0 means exact.

    Returns True when the output is wrong as predicted.
    """
    wrong = _wrong_tiles(got, goldens)
    total = got.numel() // (32 * 32)
    assert wrong == expected_wrong, f"{what}: {wrong} of {total} tiles differ, the prediction is {expected_wrong}."
    return wrong > 0


def _run_benchmark_add(device):
    # The shared helper, so the fallback test inherits the same golden, PCC floor and constant-output guard
    # as the rest of the suite rather than rolling its own weaker check.
    return _run(device, "add", ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16, _INTERLEAVED_SHAPE)


def _add_returning_operands(device, h_tiles=32, w_tiles=40, seed=0):
    # _run returns only the output, and the bit-exact oracle needs the operands AS THE DEVICE SAW THEM
    # (bf16-rounded), so build them here rather than re-deriving from the fp32 originals.
    torch.manual_seed(seed)
    shape = (h_tiles * 32, w_tiles * 32)
    cfg = {
        "dtype": ttnn.bfloat16,
        "device": device,
        "layout": ttnn.TILE_LAYOUT,
        "memory_config": ttnn.DRAM_MEMORY_CONFIG,
    }
    ta = ttnn.from_torch(torch.randn(shape, dtype=torch.float32), **cfg)
    tb = ttnn.from_torch(torch.randn(shape, dtype=torch.float32), **cfg)
    out = ttnn.experimental.quasar.add(ta, tb, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
    return out, ta, tb


# The benchmark shape under the invocation's knobs: 40 tiles per cluster on the NoC path.
_BENCHMARK_WRONG = _batched_wrong_tiles(_noc_split(32 * 40), _PARENT_KNOBS, _NOC)


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.xfail(_BENCHMARK_WRONG > 0, raises=_WrongOutput, strict=True, reason=_BATCHED_REASON)
def test_native_output_matches_the_prediction(device):
    """bf16 add on this slice is exact: the output equals the two-rounding model (_FPU_ADD_ROUNDINGS) bit for bit,
    except the tiles that a set batch leaves wrong."""
    out, ta, tb = _add_returning_operands(device)
    if _matches_prediction(ttnn.to_torch(out), _add_goldens(ta, tb), _BENCHMARK_WRONG, "32x40 tiles"):
        raise _WrongOutput("32x40 tiles: wrong as predicted")


@pytest.mark.skipif(_native_enabled(), reason="negative control runs with TTNN_QSR_NATIVE=0")
def test_fallback_factory_is_engaged(device):
    """With TTNN_QSR_NATIVE=0 the Metal 2.0 factory runs the benchmark add: it binds the three kernels_dfb sources."""
    assert is_quasar() == (device.arch() == ttnn.device.Arch.QUASAR), "ttnn.get_arch_name() disagrees with the device"
    _run_benchmark_add(device)
    sources = bound_kernel_sources()
    assert [s for s in sources if "kernels_qsr/" in s] == [], "fallback run bound native kernels"
    assert len([s for s in sources if "kernels_dfb/" in s]) == 3, f"expected 3 kernels_dfb sources, got {sources}"


# --- Uneven tile counts ---------------------------------------------------------------------------
#
# The native path once required total_tiles % (num_cores * lcm(R,C,W)) == 0. That gate is gone: each
# kernel derives its own share from thread_id and num_threads, so a remainder gives the low thread ids
# one extra tile and a thread may legitimately draw ZERO tiles.
#
# Shapes are (h_tiles, w_tiles) products chosen to hit the distinct behaviours, with Tc = the
# per-CLUSTER tile count on the simulator's 8x4 (32-cluster) grid -- a metal CoreCoord addresses a whole
# Quasar cluster, so split_work_to_cores distributes over clusters. Under the per-tile settings ring depth
# is 2 * max(R,C), i.e. 2 at 1,1,1 and 8 at R=C=4, so which Tc first makes the tile stream WRAP depends on
# the arm:
#
#   Tc=1  empty threads on every axis      Tc=5  tail on every axis, no empties
#   Tc=2  empties on R/C while W is even   Tc=6  tail on R/C while W is even
#   Tc=3  a single empty thread            Tc=9  wraps the ring on every arm
#   Tc=4  even everywhere (the control)    Tc=41 tail at depth, wraps repeatedly
#
# The "empty thread" readings hold only on a multi-thread arm -- at 1,1,1 every count is even by
# definition. _NATIVE_ARMS is what makes them real; see test_native_uneven_tile_counts_multithread.
#
# 31/33/129 instead exercise the CORE-level split: fewer cores than the grid, and two core groups whose
# counts differ by one.
_RAGGED_TILE_COUNTS = [
    32,  # Tc=1  -- at 4,4,2: 3 of 4 readers, 3 of 4 Neos and 1 of 2 writers get NO work
    64,  # Tc=2
    96,  # Tc=3
    128,  # Tc=4  -- control, even everywhere
    160,  # Tc=5  -- at 2,4,2 the C and W axes disagree about who owns the tail
    192,  # Tc=6
    288,  # Tc=9
    1312,  # Tc=41 -- tail at depth
    31,  # fewer cores than the grid; no core gets zero, the grid is under-filled
    33,  # two core groups AND empty threads
    129,  # two core groups, tails, no empties
]

# (R, C, W) arms run as subprocesses. Each DFB requires max(p,c) % min(p,c) == 0, which the gate checks, so
# most tuples are NOT usable. A tuple the gate refuses falls back to the single-threaded factory and then passes
# while testing nothing -- which is why every arm asserts routing, not just values.
#
# 4,4,2 alone is NOT sufficient: its input DFBs are entirely num_tcs_to_rr = 1, so it never reaches the
# handle_final_credits tail branch. 1,4,4 and 4,4,1 are what drive num_tcs_to_rr = 4, with one thread
# owning every counter, on the producer and consumer side respectively.
#   1,1,1  degenerate control -- every N = 1, and no thread can draw zero tiles
#   4,4,2  the measured operating point; maximal empty-thread pressure at low Tc
#   1,4,4  num_tcs_to_rr = 4 on the PRODUCER side
#   4,4,1  num_tcs_to_rr = 4 on the CONSUMER side
#   2,4,2  N = 2 on both sides at once
#   2,1,2  num_tcs_to_rr = 2 on the compute side: the compute thread owns two tile counters of each ring
_NATIVE_ARMS = [(1, 1, 1), (4, 4, 2), (1, 4, 4), (4, 4, 1), (2, 4, 2), (2, 1, 2)]

# Run in a fresh process per arm: native_tuning() reads the knobs ONCE per process into a static, and
# the program cache resolves the factory from a cached index, so setting the env vars mid-process
# changes nothing. Same constraint that makes this module gate on TTNN_QSR_NATIVE rather than
# parametrize it. Routing is read after close_device() so the inspector has certainly flushed.
#
# The child is a fixed script. Its parameters arrive as data in the environment (ARM_TILE_COUNTS, JSON),
# never spliced into the source.
_ARM_SRC = """
import hashlib, json, os, sys
import torch, ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    _add_goldens, _matches_none)

TILE_COUNTS = json.loads(os.environ["ARM_TILE_COUNTS"])

mismatches = []
device = ttnn.open_device(device_id=0)
try:
    for tiles in TILE_COUNTS:
        torch.manual_seed(tiles)
        cfg = dict(dtype=ttnn.bfloat16, device=device, layout=ttnn.TILE_LAYOUT,
                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ta = ttnn.from_torch(torch.randn((32, tiles * 32), dtype=torch.float32), **cfg)
        tb = ttnn.from_torch(torch.randn((32, tiles * 32), dtype=torch.float32), **cfg)
        out = ttnn.experimental.quasar.add(ta, tb, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                           dtype=ttnn.bfloat16)
        got = ttnn.to_torch(out)
        # Output bits, to compare two arms.
        bits = got.contiguous().view(torch.int16).numpy().tobytes()
        print("digest {}: {}".format(tiles, hashlib.sha256(bits).hexdigest()))
        differ = _matches_none(got, _add_goldens(ta, tb))
        if differ.any():
            h, w = differ.shape[-2:]
            wrong = int(differ.reshape(-1, h // 32, 32, w // 32, 32).any(dim=4).any(dim=2).sum())
            mismatches.append("{} tiles: {} of {} tiles differ".format(tiles, wrong, differ.numel() // 1024))
finally:
    ttnn.close_device(device)

if mismatches:
    print("FAIL")
    for m in mismatches:
        print("  " + m)
    # 2 means only the output is wrong: every op ran. A crash or a refusal exits 1.
    sys.exit(2)
print("OK over {} shapes".format(len(TILE_COUNTS)))
"""


def _run_arm(tile_counts, knobs, timeout):
    """Run one configuration of _ARM_SRC in its own process.

    Every inherited TTNN_QSR_* variable is stripped first, so an arm runs exactly `knobs`, and the rule's
    value of every knob that `knobs` leaves unset, whatever the calling shell has set.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("TTNN_QSR_")}
    env.update({"TTNN_QSR_NATIVE": "1", "ARM_TILE_COUNTS": json.dumps(list(tile_counts)), **knobs})
    return subprocess.run([sys.executable, "-c", _ARM_SRC], env=env, capture_output=True, text=True, timeout=timeout)


def _check_arm(p, what, expect_wrong=None):
    """Pass on exit 0, raise _WrongOutput on the predicted wrong output, and fail the test on anything else.

    The arm scripts exit 2 only when every op completed, every check of its program passed and the output is
    wrong. An expected-failure marker restricted to _WrongOutput therefore cannot hide a crash, a hang or a
    refusal. expect_wrong maps the label of each shape the prediction gets wrong to the
    number of output tiles a modeled defect leaves wrong. Only exactly those counts raise
    _WrongOutput, so a new defect, or a shape that is wrong where the prediction is 0, fails the test.
    """
    expect_wrong = expect_wrong or {}
    if p.returncode == 2:
        measured = {
            m.group(1): int(m.group(2))
            for m in re.finditer(r"^\s+(.+): (\d+) of \d+ tiles differ$", p.stdout, re.MULTILINE)
        }
        assert measured == expect_wrong, (
            f"{what}: the wrong tiles are not the predicted ones (label: count), "
            f"measured {measured}, predicted {expect_wrong}\n{p.stdout}"
        )
        raise _WrongOutput(f"{what}: output differs from the bf16 oracles as predicted\n{p.stdout}")
    assert p.returncode == 0, f"{what} failed:\n{p.stdout}\n{p.stderr[-2000:]}"


def _add_one_row(device, tiles, seed):
    """One (1 x tiles) add. Returns (output, bf16 oracles).

    A 1-tile-tall shape is a legitimate one-dimensional sweep here because the native reader walks
    page = start_tile_id + k -- a pure linear index -- so behaviour depends on the tile COUNT alone and
    not on how it factors into height x width.

    The goldens are rounded to bf16, not left in fp32: the device packs bf16, and the sum of two bf16
    values needs 9 mantissa bits where bf16 has 8, so an fp32 comparison reports ~54% mismatch on
    random data purely from rounding.
    """
    out, ta, tb = _add_returning_operands(device, h_tiles=1, w_tiles=tiles, seed=seed)
    return ttnn.to_torch(out), _add_goldens(ta, tb)


def _parent_prediction(tiles):
    return _batched_wrong_tiles(_noc_split(tiles), _PARENT_KNOBS, _NOC)


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize(
    "tiles", [pytest.param(t, marks=_expectation_marks(_parent_prediction(t))) for t in _RAGGED_TILE_COUNTS], ids=str
)
def test_native_uneven_tile_counts_match_the_prediction(device, tiles):
    got, goldens = _add_one_row(device, tiles, seed=tiles)
    if _matches_prediction(got, goldens, _parent_prediction(tiles), f"{tiles} tiles"):
        raise _WrongOutput(f"{tiles} tiles: wrong as predicted")


# Even, ragged across clusters, and ragged across threads. Under the rule the output is exact, so a wrong tile
# can only come from the program cache.
_CACHE_SEQUENCE = (128, 33, 128, 32, 128)
_CACHE_WRONG = max(_parent_prediction(t) for t in _CACHE_SEQUENCE)


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.xfail(_CACHE_WRONG > 0, raises=_WrongOutput, strict=True, reason=_BATCHED_REASON)
def test_native_even_and_uneven_share_a_process(device):
    """Even and ragged shapes must not poison each other through the program cache.

    The op has no compute_program_hash override, so the framework hashes the tensor specs -- different
    shapes therefore take different cache entries. This asserts that empirically rather than trusting
    it, and in the order most likely to break: warm the cache on an even shape, run a ragged one, then
    return to the even shape and re-check it. Each visit must give that shape's predicted output.
    """
    wrong = [
        _matches_prediction(
            *_add_one_row(device, tiles, seed=1), _parent_prediction(tiles), f"{tiles} tiles, visit {i}"
        )
        for i, tiles in enumerate(_CACHE_SEQUENCE)
    ]
    if any(wrong):
        raise _WrongOutput("wrong as predicted")


# How the DM kernels and the compute move tiles in an arm. per-tile runs one tile per transfer and per batch
# in two-entry rings, so the rings wrap at the low tile counts. batched sets the rule's DM batch of 8, in the
# 16-entry rings that the rule derives for it, with the compute batch at 1 so that only the DM batch changes.
_DM_BATCH_8 = {"TTNN_QSR_DM_BATCH": "8"}
_BATCHING = {"per-tile": _PER_TILE, "batched": {**_DM_BATCH_8, **_COMPUTE_BATCH_1}}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("batching", list(_BATCHING))
@pytest.mark.parametrize("rcw", _NATIVE_ARMS, ids=lambda t: "R{}C{}W{}".format(*t))
def test_native_uneven_tile_counts_multithread(rcw, batching):
    """Uneven tile counts only matter above one thread, so run the ragged sweep on real arms.

    The tests above run at whatever knobs the invocation carries. This one sets the thread counts
    explicitly, so an empty thread and a ragged tail are reached at every arm, with and without DM
    batching.

    Requests no `device` fixture on purpose: each arm opens its own device inside its own process.
    """
    p = _run_arm(_RAGGED_TILE_COUNTS, knobs={**_threads(*rcw), **_BATCHING[batching]}, timeout=3600)
    _check_arm(p, f"arm R={rcw[0]} C={rcw[1]} W={rcw[2]} {batching}")


# --- Dataflow batching above one tile counter per role ---------------------------------------------
#
# A DM role that owns several tile counters batches WITHIN each counter and rotates BETWEEN them. Counter
# c holds the tiles from thread_id + c*num_threads spaced num_tcs*num_threads apart, so a batch drawn
# from one counter strides by that product. That mapping is the DFB's producer/consumer pairing as
# implemented today, not a documented contract. If the pairing changes upstream, nothing else in the
# tree notices: the output silently permutes, or a counter is asked for tiles it is never credited and
# the writer blocks forever. This test is what would notice.
#
# Per-cluster tile counts on the 32-cluster grid are tiles/32, then split over a role's counters. At 1
# and 3 some counters draw nothing (zero-work threads); at 9 every counter gets one short batch and
# none a full one; at 41 counter 0 gets one full batch of 8 plus a tail; at 65 counter 0 gets two full
# batches, the ring wraps at slot 16, and a tail of one follows.
_DM_BATCH_TILE_COUNTS = [32, 96, 288, 1312, 2080]

# Reader owns C/R counters and the writer C/W. 4,4,2 is the shipping thread split with the writer on
# two counters; 1,4,1 puts both roles on four. Together they cover every counter count the walk has
# to rotate through.
_DM_BATCH_ARMS = [(4, 4, 2), (1, 4, 1)]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("rcw", _DM_BATCH_ARMS, ids=lambda t: "R{}C{}W{}".format(*t))
def test_native_dm_batch_above_one_counter_is_bit_exact(rcw):
    """A DM batch of 8 on a role that owns more than one tile counter must stay bit-exact.

    The batch is set, so the arm runs it whatever the rule picks. The rule's depth for it, 16, is the
    smallest legal one: a batch occupies n consecutive slots and the ring wraps only afterwards, so the
    factory demands entries_per_thread >= 2n and entries_per_thread % n == 0. The compute batch is 1, so only
    the DM batch is under test.

    One process per arm, as above. The timeout is the failure detector for a broken pairing: a counter
    asked for more tiles than it receives hangs rather than corrupts.
    """
    p = _run_arm(_DM_BATCH_TILE_COUNTS, knobs={**_threads(*rcw), **_DM_BATCH_8, **_COMPUTE_BATCH_1}, timeout=600)
    _check_arm(p, f"dm_batch=8 arm R={rcw[0]} C={rcw[1]} W={rcw[2]}")


# --- Compute batching --------------------------------------------------------------------------------
#
# An FPU-kernel compute batch of 8 runs eight tiles per tile_regs_acquire. The output is exact at any ring stride:
# the binary unpack and the pack both step a batch by the stride. Per-cluster tile counts on the 32-cluster grid:
# 1 runs a single short batch and no full one; 9 runs one full batch of 8 then a tail of 1; 64 runs eight full
# batches, wrapping the 16-deep ring three times, and no tail; 65 adds a tail of 1 that starts exactly on a wrap
# boundary.
_TILES_PER_CYCLE_TILE_COUNTS = [32, 288, 2048, 2080]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("dm_batch", [1, 8], ids=["compute-batch-only", "both-batches"])
def test_native_tiles_per_cycle_is_bit_exact(dm_batch):
    """A compute batch of 8 at 1,1,1 must stay bit-exact, alone and together with a DM batch of 8.

    The compute kernel splits a thread's share into full chunks of num_tiles_per_cycle and one remainder
    chunk; a truncating divide there once dropped the tail and hung. The tile counts above reach every
    branch of that split. Both batches are set, so the arms run them whatever the rule picks.
    both-batches measured 1.81x the throughput of no batching at 1,1,1 on craq-sim (marginal cycles per
    tile), which models no DRAM time.
    """
    knobs = {**_threads(1, 1, 1), "TTNN_QSR_TILES_PER_CYCLE": "8", "TTNN_QSR_DM_BATCH": str(dm_batch)}
    p = _run_arm(_TILES_PER_CYCLE_TILE_COUNTS, knobs=knobs, timeout=600)
    _check_arm(p, f"tiles_per_cycle=8 dm_batch={dm_batch}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_tiles_per_cycle_above_stride_one():
    """With the compute batch set to 8 and every other knob unset, the NoC path runs the rule's 4,4,2 and both
    batches of 8 in L1, and its output is exact: the binary unpack steps a batch by the ring stride (#61774).

    L1-interleaved tensors of 288 and 2080 tiles hold 9 and 65 tiles per bank, which 4 does not divide, so they
    take the NoC path. The ring stride is 4 on every DFB. 288 tiles give each compute thread two or three
    tiles, one short batch; 2080 give it sixteen or seventeen, two full batches of 8 and a tail.
    """
    knobs = {"TTNN_QSR_TILES_PER_CYCLE": "8"}
    cases = [_anchored((f"l1_{t}", "l1", None, None, (32, t * 32)), None, "") for t in (288, 2080)]
    p = _run_shard_arm([case[0] for case in cases], timeout=900, knobs=knobs)
    _check_arm(p, "a compute batch of 8 on the L1 NoC path", expect_wrong=_expect_wrong(cases, knobs))


# Batching on and off beside DRAM must give exact output and the same output bits. On, both batches are the rule's 8
# at every tile count, so the rule split runs the batched rule beside DRAM; off, the two batch knobs set both to 1.
# 2080 tiles give each compute thread of the rule 16 or 17 tiles: two full batches of 8 and a tail.
_DRAM_BATCH_SPLITS = [
    ("rule", {}),
    ("R4C4W1", _threads(4, 4, 1)),
    ("R1C1W1", _threads(1, 1, 1)),
]
_DRAM_BATCH_TILE_COUNTS = _RAGGED_TILE_COUNTS + [2080]
_BATCHING_OFF = {"TTNN_QSR_DM_BATCH": "1", "TTNN_QSR_TILES_PER_CYCLE": "1"}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("split", _DRAM_BATCH_SPLITS, ids=[s[0] for s in _DRAM_BATCH_SPLITS])
def test_native_dram_batch_is_bit_exact(split):
    label, knobs = split
    digests = {}
    for state, switch, batches in (
        ("ON", {}, "dm_batch=8 (rule) tiles_per_cycle=8 (rule)"),
        ("OFF", _BATCHING_OFF, "dm_batch=1 (TTNN_QSR_DM_BATCH) tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE)"),
    ):
        p = _run_arm(_DRAM_BATCH_TILE_COUNTS, knobs={**knobs, **switch, "TT_LOGGER_LEVEL": "info"}, timeout=1200)
        _check_arm(p, f"batching beside DRAM {state}, {label}")
        # The batches do not follow the tile count, so the settings line gives every program's.
        line = next((ln for ln in (p.stdout + p.stderr).splitlines() if "Quasar-native ENABLED" in ln), "")
        noc = next((part for part in line.split("Where ")[1:] if part.startswith(_NOC_SHAPE)), "")
        assert batches in noc, f"{label}: with batching {state}, the NoC programs run {noc!r}"
        digests[state] = dict(re.findall(r"^digest (\d+): (\w+)$", p.stdout, re.MULTILINE))
    assert len(digests["ON"]) == len(_DRAM_BATCH_TILE_COUNTS), f"{label}: missing digests {digests['ON']}"
    differ = sorted(int(t) for t in digests["ON"] if digests["ON"][t] != digests["OFF"].get(t))
    assert not differ, f"{label}: batching changes the output at {differ} tiles"


# Each guard, the knob values that trip it, the text its TT_FATAL carries, and optionally the _SHARD_ARM_SRC
# entries to run it on instead of a DRAM add. A batch needs a ring at least twice as deep (double buffering)
# and a depth that is a multiple of the batch (a batch occupies consecutive slots and the ring wraps only after
# it). A compute batch also needs each compute thread to own one tile
# counter of each ring, so R <= C and W <= C. The reader and writer threads must fit the 6 user DM cores.
# Each value is named with its source, the knob or the rule. The compute batch is checked first, so the
# DM-batch arms set it to 1. Compute batching above ring stride 1 is not refused;
# test_native_tiles_per_cycle_above_stride_one checks what it produces.
_GUARD_ARMS = [
    (
        "tiles_per_cycle-depth",
        {**_threads(1, 1, 1), "TTNN_QSR_TILES_PER_CYCLE": "8", "TTNN_QSR_ENTRIES_PER_THREAD": "8"},
        "tiles_per_cycle=8 (TTNN_QSR_TILES_PER_CYCLE) needs entries_per_thread >= 16 for double buffering, "
        "got entries_per_thread=8 (TTNN_QSR_ENTRIES_PER_THREAD)",
    ),
    (
        "tiles_per_cycle-divides",
        {**_threads(1, 1, 1), "TTNN_QSR_TILES_PER_CYCLE": "8", "TTNN_QSR_ENTRIES_PER_THREAD": "20"},
        "tiles_per_cycle=8 (TTNN_QSR_TILES_PER_CYCLE) must divide entries_per_thread=20 (TTNN_QSR_ENTRIES_PER_THREAD)",
    ),
    (
        "dm_batch-depth",
        {**_threads(1, 1, 1), "TTNN_QSR_DM_BATCH": "8", "TTNN_QSR_ENTRIES_PER_THREAD": "8", **_COMPUTE_BATCH_1},
        "dm_batch=8 (TTNN_QSR_DM_BATCH) needs entries_per_thread >= 16 for double buffering, "
        "got entries_per_thread=8 (TTNN_QSR_ENTRIES_PER_THREAD)",
    ),
    (
        "dm_batch-divides",
        {**_threads(1, 1, 1), "TTNN_QSR_DM_BATCH": "8", "TTNN_QSR_ENTRIES_PER_THREAD": "20", **_COMPUTE_BATCH_1},
        "dm_batch=8 (TTNN_QSR_DM_BATCH) must divide entries_per_thread=20 (TTNN_QSR_ENTRIES_PER_THREAD)",
    ),
    (
        # The rule's batches on the FPU kernel are 8, which need 16 entries per thread; the compute batch is checked
        # first.
        "rule-batch-depth",
        {"TTNN_QSR_ENTRIES_PER_THREAD": "8"},
        "tiles_per_cycle=8 (rule) needs entries_per_thread >= 16 for double buffering, "
        "got entries_per_thread=8 (TTNN_QSR_ENTRIES_PER_THREAD)",
    ),
    (
        "batch-beside-more-readers",
        {"TTNN_QSR_READER_THREADS": "2", "TTNN_QSR_COMPUTE_THREADS": "1", "TTNN_QSR_TILES_PER_CYCLE": "8"},
        "tiles_per_cycle=8 (TTNN_QSR_TILES_PER_CYCLE) needs R <= C and W <= C, so that each compute thread owns "
        "one tile counter of each ring, got R=2 (TTNN_QSR_READER_THREADS) C=1 (TTNN_QSR_COMPUTE_THREADS) W=1 (rule)",
    ),
    (
        "dm-cores",
        {"TTNN_QSR_WRITER_THREADS": "4"},
        "R + W must be <= 6 (Quasar has 6 user DM cores), got R=4 (rule) + W=4 (TTNN_QSR_WRITER_THREADS)",
    ),
    (
        # A reader count that leaves no DM core still gets one writer thread, so this check refuses it. A
        # writer count of 0 would pass the check and make the gate divide by zero.
        "readers-fill-the-dm-cores",
        {"TTNN_QSR_READER_THREADS": "6"},
        "R + W must be <= 6 (Quasar has 6 user DM cores), got R=6 (TTNN_QSR_READER_THREADS) + W=1 (rule)",
    ),
    (
        # A batch must fit one DST section: the SFPU kernel runs at most 4 tiles in a 16-bit DST, so a set batch of 8
        # is refused for multiply.
        "sfpu-batch",
        {"TTNN_QSR_TILES_PER_CYCLE": "8"},
        "tiles_per_cycle=8 (TTNN_QSR_TILES_PER_CYCLE) exceeds 4, the most the SFPU kernel runs in a 16-bit DST",
        [("dram_128/multiply", "dram", None, None, (4 * 32, 32 * 32), {"op": "multiply"})],
    ),
    (
        # In a 32-bit DST the SFPU kernel runs at most 2 tiles, so a set batch of 4 is refused for fp32 add.
        "sfpu-batch-fp32",
        {"TTNN_QSR_TILES_PER_CYCLE": "4"},
        "tiles_per_cycle=4 (TTNN_QSR_TILES_PER_CYCLE) exceeds 2, the most the SFPU kernel runs in a 32-bit DST",
        [("dram_128/fp32", "dram", None, None, (4 * 32, 32 * 32), {"dtype": "float32"})],
    ),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("arm", _GUARD_ARMS, ids=[a[0] for a in _GUARD_ARMS])
def test_native_knob_guards_refuse(arm):
    """A knob setting the factory cannot run must fail with its own message, not run and hang.

    The message is asserted, not only a non-zero exit: an arm that died for another reason -- no
    simulator, a build break -- would otherwise pass as a refusal.
    """
    _, knobs, message, *cases = arm
    if cases:
        p = _run_shard_arm(cases[0], timeout=300, knobs=knobs)
    else:
        p = _run_arm([32], knobs=knobs, timeout=300)
    assert p.returncode != 0, f"{arm[0]}: the factory ran instead of refusing:\n{p.stdout}"
    assert message in p.stdout + p.stderr, f"{arm[0]}: refused for another reason:\n{p.stdout}\n{p.stderr[-2000:]}"


# --- Borrowed L1 shards ------------------------------------------------------------------------------
#
# With all three operands L1-sharded with one memory config the factory borrows the resident shards: each
# DFB is the shard itself, the reader publishes credits, the writer has nothing to do, and no byte moves
# over the NoC. A shard below is (name, strategy, shard shape in elements, inclusive core range (x0, y0, x1,
# y1), tensor shape[, options]). Every grid fits the simulator's 8x4 worker grid.
#
# Per-core tile counts: 16 divides by the ring stride of every arm below (1,4,1 and 4,4,2 both have
# stride 4 on each DFB); 12 leaves a remainder of 4 after one full compute chunk of 8 at 1,1,1.
# height16_again repeats height16's spec while height16's tensors are still alive, so it hits the
# program cache and passes only if the cached program rebinds the borrowed shards to the new buffers.
# height16_in_place adds b into a with add_, so the output DFB and the a DFB borrow one shard.
# height256 puts 256 tiles on each core, past the 255-entry limit of the derived NoC rings, which a
# borrowed ring does not have; its cores hold none of the other shards.
_BORROWED_SHARDS = [
    ("height16", "height", [4 * 32, 4 * 32], (0, 0, 0, 3), (4 * 4 * 32, 4 * 32)),
    ("block16", "block", [4 * 32, 4 * 32], (0, 0, 1, 1), (2 * 4 * 32, 2 * 4 * 32)),
    ("width16", "width", [4 * 32, 4 * 32], (0, 0, 3, 0), (4 * 32, 4 * 4 * 32)),
    ("block12", "block", [3 * 32, 4 * 32], (0, 0, 1, 1), (2 * 3 * 32, 2 * 4 * 32)),
    ("height16_again", "height", [4 * 32, 4 * 32], (0, 0, 0, 3), (4 * 4 * 32, 4 * 32)),
    ("height16_in_place", "height", [4 * 32, 4 * 32], (0, 0, 0, 3), (4 * 4 * 32, 4 * 32), {"in_place": True}),
    ("height256", "height", [256 * 32, 32], (4, 0, 4, 1), (2 * 256 * 32, 32)),
]

# Tensors that do not divide into whole shards, so the last clusters hold fewer real tiles than the
# others. Every cluster still processes its full shard: the buffer allocates it on every cluster, and
# the pad tiles of the output are never read back. The shard tile count, 4 or 16, divides by the ring
# stride of every borrowed arm.
_UNEVEN_SHARDS = [
    ("height_last_1_of_4", "height", [4 * 32, 32], (0, 0, 0, 1), (5 * 32, 32)),
    ("width_last_1_of_4", "width", [32, 4 * 32], (0, 0, 1, 0), (32, 5 * 32)),
    ("block_corner_1_of_4", "block", [2 * 32, 2 * 32], (0, 0, 1, 1), (3 * 32, 3 * 32)),
    ("block_corner_1_of_16", "block", [4 * 32, 4 * 32], (0, 0, 2, 2), (9 * 32, 9 * 32)),
]

# Shards whose tile count does not divide by 4. Every shard runs on all four Neos: the borrowed part keeps
# the largest multiple of 4, and the 1-3 tiles past it go through small owned rings, one entry per compute
# thread. A shard of 1-3 tiles has no borrowed part, so all of it goes through the rings.
# height1 is one tile per core. uneven2 is a column three tiles tall over shards of two, so the boundary
# core holds a partial shard and processes its full rounded-up count anyway. idle_clusters spreads the
# same column over a grid of four clusters, two of which hold no shard, and the program does not run there.
# width_10_uneven leaves the second cluster 5 real tiles of 10. 5, 6, 7, 9, 10 and 67 tiles leave 1, 2, 3,
# 1, 2 and 3 tiles for the rings. block_6_in_place adds into a, so a's shard receives the copied-out
# tail; block_6_again repeats block_6's spec while its tensors are alive, a cache hit that must rebind.
_SMALL_SHARDS = [
    ("height1", "height", [32, 32], (0, 0, 0, 3), (4 * 32, 32)),
    ("uneven2", "height", [2 * 32, 32], (0, 0, 0, 1), (3 * 32, 32)),
    ("idle_clusters", "height", [2 * 32, 32], (0, 0, 0, 3), (3 * 32, 32)),
    ("block_6", "block", [2 * 32, 3 * 32], (0, 0, 1, 1), (2 * 2 * 32, 2 * 3 * 32)),
    ("height_9", "height", [9 * 32, 32], (0, 0, 0, 1), (2 * 9 * 32, 32)),
    ("width_10_uneven", "width", [32, 10 * 32], (0, 0, 1, 0), (32, 15 * 32)),
    ("height_3", "height", [3 * 32, 32], (0, 0, 0, 1), (2 * 3 * 32, 32)),
    ("height_5", "height", [5 * 32, 32], (0, 0, 0, 1), (2 * 5 * 32, 32)),
    ("height_7", "height", [7 * 32, 32], (0, 0, 0, 1), (2 * 7 * 32, 32)),
    ("height_67", "height", [67 * 32, 32], (5, 0, 5, 1), (2 * 67 * 32, 32)),
    ("block_6_in_place", "block", [2 * 32, 3 * 32], (0, 0, 1, 1), (2 * 2 * 32, 2 * 3 * 32), {"in_place": True}),
    ("block_6_again", "block", [2 * 32, 3 * 32], (0, 0, 1, 1), (2 * 2 * 32, 2 * 3 * 32)),
]

# One shard per child: the profiler CSV has no dispatch key, so two ops in one process would blend per core.
_FOUR_NEO_SHARDS = [
    s for s in _SMALL_SHARDS if s[0] in ("height1", "uneven2", "height_3", "block_6", "height_7", "height_67")
]

# Inputs and output sharded on the same grid but with different shard specs: the height shards of core
# i and the width shard of core i cover different tiles, so borrowing in place would add the wrong
# rows into every column. The "out" option is the output's own (strategy, shard shape, core range).
_MISMATCHED_SHARDS = [
    (
        "height_in_width_out",
        "height",
        [32, 4 * 32],
        (0, 0, 0, 3),
        (4 * 32, 4 * 32),
        {"out": ("width", [4 * 32, 32], (0, 0, 0, 3))},
    ),
]

# The bit-exact configurations of the borrowed path. The rule runs 1,4,1, with a compute batch of 8 on the FPU kernel
# and 4 on the SFPU kernel (2 in fp32); rule-n1 is the same program at batch 1. R and W stay at or below C. The 2,1,2
# arm of _NATIVE_ARMS covers a DM side that outnumbers the Tensix side.
_BORROWED_CONFIGS = {
    "R1C1W1": _threads(1, 1, 1),
    "rule-n1": _COMPUTE_BATCH_1,
    "R4C4W2-n1": {**_threads(4, 4, 2), **_COMPUTE_BATCH_1},
    "rule": {},
}
# Two compute threads, on two-entry tail rings.
_BORROWED_CONFIGS_C2 = {**_BORROWED_CONFIGS, "R1C2W1-n1": {**_threads(1, 2, 1), **_COMPUTE_BATCH_1}}


def _shard_tiles(entry):
    """Tiles in one shard of a _SHARD_ARM_SRC entry."""
    height, width = entry[2]
    return (height // 32) * (width // 32)


def _tensor_tiles(entry):
    """Tiles in the tensor of a _SHARD_ARM_SRC entry, of any rank. A partial tile counts as a whole one."""
    *outer, height, width = entry[4]
    return math.prod(outer) * math.ceil(height / 32) * math.ceil(width / 32)


def _shard_cores(entry):
    """Cores in the inclusive core range of a _SHARD_ARM_SRC entry."""
    x0, y0, x1, y1 = entry[3]
    return (x1 - x0 + 1) * (y1 - y0 + 1)


def _runs_sfpu(entry):
    """True when the op of a _SHARD_ARM_SRC entry runs the SFPU kernel: multiply out of its fast mode, divide, maximum,
    minimum, or any op on fp32 operands."""
    opts = entry[5] if len(entry) > 5 else {}
    return opts.get("op") in ("multiply", "divide", "maximum", "minimum") or opts.get("dtype") == "float32"


def _expect_wrong(cases, knobs):
    """The prediction of each case that `knobs` leaves wrong: {name: wrong output tiles}.

    A case is (entry, path, tiles per cluster), with path as in _resolve. The tile counts must cover the whole
    output; a case with pad slots must predict no wrong tile in any configuration.
    test_native_prediction_tables_cover_their_cases checks both.
    """
    predicted = {entry[0]: _batched_wrong_tiles(split, knobs, path, _runs_sfpu(entry)) for entry, path, split in cases}
    return {name: wrong for name, wrong in predicted.items() if wrong > 0}


def _config_params(configs, cases):
    """One pytest param per configuration, a strict expected failure where the prediction is wrong output."""
    return [
        pytest.param(name, knobs, marks=_expectation_marks(sum(_expect_wrong(cases, knobs).values())), id=name)
        for name, knobs in configs.items()
    ]


# The option "walk" of a broadcast entry is {"a", "b", "out", "pads"}, each 0 or 1: the operands that the program
# borrows from L1, and whether its reader skips pad slots. The child checks it on an entry's first run, as it checks
# "modes", from the JIT files of the one binary_ng reader and writer. No JIT file records the shard width or the stride.

# Same shape as _ARM_SRC: a fixed child script, parameters as JSON in the environment. The strategy "l1" or "dram"
# places a tensor interleaved, and then the shard shape and range are None. The strategies "dram_height", "dram_width"
# and "dram_block" shard it over all DRAM banks, and then the range is None. A shard entry may carry a sixth element, a
# dict of options: "out" gives the output its own placement (otherwise it takes the inputs'), "b" does the same for b,
# "output_tensor" supplies a preallocated output with its own placement, "in_place" adds b into a with add_, "grid" (x0,
# y0, x1, y1) runs the op on that sub-core grid, "op" runs "subtract", "multiply", "divide", "maximum", "minimum" or
# "multiply_fast" (multiply in fast and approximate mode) instead of add, "dtype": "float32" runs it on fp32 operands
# and output (with "op" add, subtract, multiply, divide, maximum or minimum, and "act" None, "lhs", "rhs" or "relu"),
# and "act" chains SQUARE on a ("lhs"), on b ("rhs"), on both ("both") or on the result ("post"), a lone RELU on the
# result ("relu"), RELU on a ("relu_lhs"), or SQUARE on a and RELU on the result ("relu_chain"). "out" may also be None,
# so that the op derives the output's memory config, or "height_specless", an L1 height-sharded config without a shard
# spec, which the op completes; then "resolved_out" names the placement the output must take. A placement in an option
# may add a fourth element, "col", for column-major shard order. For a broadcast, "a_shape" and "b_shape" give a or b
# its own shape, and the entry's shape is the output's; "modes" lists the [A_MODE, B_MODE, A_OUTER_BCAST, B_OUTER_BCAST]
# that the op's compute kernel must be built with, all 0 for a dense program, read from the kernel's JIT defines.
# "scalar" runs tensor-scalar: b is that Python float, which reaches the kernel in the operands' format. It takes no
# "maximum" or "minimum": the op sends a scalar to those through the unary clamp, never to binary_ng. "where" runs
# ttnn.experimental.quasar.where with a as the condition c and b as the tensor value t: "tst" runs where(c, s, t) and
# "tts" runs where(c, t, s), with the scalar s of "s" (2.5 when unset). c is 0 in about half of its elements. It takes no
# "op", "act", "scalar" or "in_place", and it passes no dtype: the output takes t's. An entry's tensors
# stay alive until the last later entry that repeats its spec has run, so the repeat lands at new addresses and must hit
# the program cache; the other entries' tensors are freed, so that many cases fit in L1 one after another. With
# ARM_EXPECT_NEOS or ARM_EXPECT_DMS (and the device profiler on), every cluster must show that many Neos running the
# compute, or DM cores running a reader or writer thread; ARM_EXPECT_CORES names how many clusters must report.
_SHARD_ARM_SRC = """
import collections, csv, json, os, pathlib, sys
import torch, ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import (
    _FPU_ADD_ROUNDINGS, _ULP, _matches_none, _truncate_to_bf16)

SHARDS = json.loads(os.environ["ARM_SHARDS"])
EXPECT_NEOS = int(os.environ.get("ARM_EXPECT_NEOS", "0"))
EXPECT_DMS = int(os.environ.get("ARM_EXPECT_DMS", "0"))
EXPECT_CORES = int(os.environ.get("ARM_EXPECT_CORES", "0"))
STRATEGY = {"height": ttnn.ShardStrategy.HEIGHT, "block": ttnn.ShardStrategy.BLOCK,
            "width": ttnn.ShardStrategy.WIDTH}
LAYOUT = {"height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
          "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED}
INTERLEAVED = {"l1": ttnn.L1_MEMORY_CONFIG, "dram": ttnn.DRAM_MEMORY_CONFIG}
DRAM_SHARDED = {"dram_height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                "dram_width": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                "dram_block": ttnn.TensorMemoryLayout.BLOCK_SHARDED}
root = pathlib.Path(os.environ.get("TT_METAL_LOGS_PATH") or os.environ.get("TT_METAL_HOME") or os.getcwd())


def round_to_bf16(x):
    return x.to(torch.bfloat16)


# op -> (the op, its extra arguments, the kernel's bf16 results from the operands; an element is right when it matches
# one). The FPU kernel adds and subtracts as _FPU_ADD_ROUNDINGS says, and multiplies with rounding to nearest even. The
# SFPU kernel runs multiply out of fast mode, which truncates, and divide, which rounds to nearest even. It runs maximum
# and minimum too. They select an operand, so each result is one of the operands, exactly.
OPS = {"add": (ttnn.experimental.quasar.add, {}, _FPU_ADD_ROUNDINGS),
       "subtract": (ttnn.experimental.quasar.subtract, {},
                    tuple(lambda a, b, rounding=rounding: rounding(a, -b) for rounding in _FPU_ADD_ROUNDINGS)),
       "multiply": (ttnn.experimental.quasar.multiply, {}, (lambda a, b: _truncate_to_bf16(torch.multiply(a, b)),)),
       "multiply_fast": (ttnn.experimental.quasar.multiply, {"fast_and_approximate_mode": True},
                         (lambda a, b: round_to_bf16(torch.multiply(a, b)),)),
       "divide": (ttnn.experimental.quasar.divide, {}, (lambda a, b: round_to_bf16(torch.divide(a, b)),)),
       "maximum": (ttnn.experimental.quasar.maximum, {}, (lambda a, b: round_to_bf16(torch.maximum(a, b)),)),
       "minimum": (ttnn.experimental.quasar.minimum, {}, (lambda a, b: round_to_bf16(torch.minimum(a, b)),))}


def square(x):
    # SQUARE runs on the SFPU on both kernels, and truncates as the SFPU multiply does.
    return _truncate_to_bf16(x * x).float()


# act ->(the op's activation arguments, the output from the operands and one of the op's results). SQUARE
# chains on a, on b, on both or on the result; a lone RELU on the result runs in the packer, on the rounded result.
# RELU on a, and RELU on the result beside a chain, run on the SFPU.
SQUARE, RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE), ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
ACTS = {None: ({}, lambda a, b, op: op(a, b)),
        "lhs": ({"input_tensor_a_activations": [SQUARE]}, lambda a, b, op: op(square(a), b)),
        "rhs": ({"input_tensor_b_activations": [SQUARE]}, lambda a, b, op: op(a, square(b))),
        "both": ({"input_tensor_a_activations": [SQUARE], "input_tensor_b_activations": [SQUARE]},
                 lambda a, b, op: op(square(a), square(b))),
        "post": ({"activations": [SQUARE]}, lambda a, b, op: square(op(a, b).float()).to(torch.bfloat16)),
        "relu": ({"activations": [RELU]}, lambda a, b, op: torch.relu(op(a, b))),
        "relu_lhs": ({"input_tensor_a_activations": [RELU]}, lambda a, b, op: op(torch.relu(a), b)),
        "relu_chain": ({"input_tensor_a_activations": [SQUARE], "activations": [RELU]},
                       lambda a, b, op: torch.relu(op(square(a), b)))}


# On fp32 operands every op runs on the SFPU kernel and keeps the fp32 result: within _ULP of torch's, the bound the
# suites check too.
OPS_FP32 = {"add": (ttnn.experimental.quasar.add, {}, (torch.add,)),
            "subtract": (ttnn.experimental.quasar.subtract, {}, (torch.subtract,)),
            "multiply": (ttnn.experimental.quasar.multiply, {}, (torch.multiply,)),
            "divide": (ttnn.experimental.quasar.divide, {}, (torch.divide,)),
            "maximum": (ttnn.experimental.quasar.maximum, {}, (torch.maximum,)),
            "minimum": (ttnn.experimental.quasar.minimum, {}, (torch.minimum,))}
ACTS_FP32 = {None: ACTS[None],
             "lhs": ({"input_tensor_a_activations": [SQUARE]}, lambda a, b, op: op(a * a, b)),
             "rhs": ({"input_tensor_b_activations": [SQUARE]}, lambda a, b, op: op(a, b * b)),
             "relu": ({"activations": [RELU]}, lambda a, b, op: torch.relu(op(a, b)))}
DTYPES = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32}
profile_csv = root / "generated" / "profiler" / ".logs" / "profile_log_device.csv"
if (EXPECT_NEOS or EXPECT_DMS) and profile_csv.exists():
    profile_csv.unlink()


def kernels_logged():
    # (JIT directory, source) of each kernel this process has compiled, in order. The inspector flushes after each one.
    lines = [ln.strip() for ln in (root / "generated" / "inspector" / "kernels.yaml").read_text().splitlines()]
    paths = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("path:")]
    sources = [ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("source:")]
    return list(zip(paths, sources))


def compute_modes(kernels):
    # [A_MODE, B_MODE, A_OUTER_BCAST, B_OUTER_BCAST] of the one binary_ng compute kernel among `kernels`, from its JIT
    # defines. A dense program defines none of them, which reads as all 0.
    computes = [path for path, source in kernels if "/binary_ng/device/kernels" in source and "/compute/" in source]
    if len(computes) != 1:
        return "{} binary_ng compute kernels".format(len(computes))
    defines = {}
    for line in (pathlib.Path(computes[0]) / "defines_generated.h").read_text().splitlines():
        words = line.split(None, 2)
        if len(words) == 3 and words[0] == "#define":
            defines[words[1]] = words[2]
    return [int(defines.get(k, "0")) for k in ("A_MODE", "B_MODE", "A_OUTER_BCAST", "B_OUTER_BCAST")]


def dataflow_walk(kernels):
    # Which operands the one binary_ng reader and writer among `kernels` borrow from L1, and whether the reader skips
    # pad slots. A DM kernel's defines are on its compile command only, so this reads what the factory ties to them: a
    # borrowed operand binds no tensor (no tail ring runs beside a moving one), and pad slots add the arg valid_rows.
    binary_ng = [(path, source) for path, source in kernels if "/binary_ng/device/kernels" in source]
    readers = [path for path, source in binary_ng if "/dataflow/reader" in source]
    writers = [path for path, source in binary_ng if "/dataflow/writer" in source]
    if len(readers) != 1 or len(writers) != 1:
        return "{} binary_ng readers and {} writers".format(len(readers), len(writers))

    def bound_tensors(path):
        names = set()
        for line in (pathlib.Path(path) / "kernel_bindings_generated.h").read_text().splitlines():
            words = line.split()
            if len(words) > 3 and words[0] == "using" and words[3].startswith("::tensor_accessor::TensorBindingToken"):
                names.add(words[1][: -len("_t")])
        return names

    reader_tensors, writer_tensors = bound_tensors(readers[0]), bound_tensors(writers[0])
    reader_args = (pathlib.Path(readers[0]) / "kernel_args_generated.h").read_text()
    return {
        "a": int("in0" not in reader_tensors),
        "b": int("in1" not in reader_tensors),
        "out": int("out" not in writer_tensors),
        "pads": int("RtaArg<uint32_t> valid_rows{" in reader_args),
    }


def memory_config(strategy, shard_shape, rng, orientation="row"):
    if strategy in INTERLEAVED:
        return INTERLEAVED[strategy]
    if strategy in DRAM_SHARDED:
        # The shard grid of a DRAM tensor is in DRAM-bank coordinates, not Tensix cores.
        g = device.dram_grid_size()
        banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        spec = ttnn.ShardSpec(banks, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(DRAM_SHARDED[strategy], ttnn.BufferType.DRAM, spec)
    x0, y0, x1, y1 = rng
    grid = ttnn.CoreRangeSet({ttnn.CoreRange((x0, y0), (x1, y1))})
    if orientation == "col":
        # From a ShardSpec: create_sharded_memory_config transposes the shard shape for column-major.
        spec = ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.COL_MAJOR)
        return ttnn.MemoryConfig(LAYOUT[strategy], ttnn.BufferType.L1, spec)
    return ttnn.create_sharded_memory_config(
        shard_shape, core_grid=grid, strategy=STRATEGY[strategy], use_height_and_width_as_shard_shape=True
    )


mismatches, failures = [], []
keep, seen = {}, set()
specs = [json.dumps(entry[1:]) for entry in SHARDS]
device = ttnn.open_device(device_id=0)
try:
    for i, entry in enumerate(SHARDS):
        name, strategy, shard_shape, rng, shape = entry[:5]
        opts = entry[5] if len(entry) > 5 else {}
        torch.manual_seed(i)
        mem = memory_config(strategy, shard_shape, rng)
        if "out" in opts and opts["out"] is None:
            out_mem = None
        elif opts.get("out") == "height_specless":
            out_mem = ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG
        else:
            out_mem = memory_config(*opts["out"]) if "out" in opts else mem
        b_mem = memory_config(*opts["b"]) if "b" in opts else mem
        fp32 = opts.get("dtype") == "float32"
        dtype = DTYPES[opts.get("dtype", "bfloat16")]
        cfg = dict(dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)
        # a and b take the output's shape unless a broadcast option gives them their own. A scalar b has no tensor; the
        # host packs it to the operands' format, rounding to nearest even.
        scalar = opts.get("scalar")
        where = opts.get("where")
        a_src = torch.randn(opts.get("a_shape", shape), dtype=torch.float32)
        if where:
            a_src = torch.where(torch.rand(a_src.shape) > 0.5, a_src, torch.zeros(a_src.shape))
        ta = ttnn.from_torch(a_src, memory_config=mem, **cfg)
        tb = None
        if scalar is None:
            tb = ttnn.from_torch(
                torch.randn(opts.get("b_shape", shape), dtype=torch.float32), memory_config=b_mem, **cfg
            )
            b = ttnn.to_torch(tb).float()
        else:
            b = torch.tensor(scalar, dtype=torch.float32).to(torch.float32 if fp32 else torch.bfloat16).float()
        op_fn, op_extra, results = (OPS_FP32 if fp32 else OPS)[opts.get("op", "add")]
        act_kwargs, model = (ACTS_FP32 if fp32 else ACTS)[opts.get("act")]
        a = ttnn.to_torch(ta).float()
        if where:
            # where selects, so its golden is exact: s as DST holds it, unrounded beside an fp32 t, else rounded to bf16
            # to nearest even.
            s = opts.get("s", 2.5)
            s_held = torch.tensor(s, dtype=torch.float32)
            s_held = s_held if fp32 else s_held.to(torch.bfloat16).float()
            golden = torch.where(a != 0, s_held, b) if where == "tst" else torch.where(a != 0, b, s_held)
            goldens = [golden.to(torch.float32 if fp32 else torch.bfloat16)]
        else:
            goldens = [model(a, b, op) for op in results]
        cached = device.num_program_cache_entries()
        logged = len(kernels_logged())
        op_kwargs = {}
        if "grid" in opts:
            x0, y0, x1, y1 = opts["grid"]
            op_kwargs["sub_core_grids"] = ttnn.CoreRangeSet({ttnn.CoreRange((x0, y0), (x1, y1))})
        if opts.get("in_place"):
            if opts.get("op", "add") != "add" or act_kwargs:
                failures.append("{}: in place runs add only, with no activation".format(name))
            out = ttnn.experimental.quasar.add_(ta, tb)
        else:
            if "output_tensor" in opts:
                op_kwargs["output_tensor"] = ttnn.from_torch(
                    torch.zeros(shape), memory_config=memory_config(*opts["output_tensor"]), **cfg)
            if out_mem is not None:
                op_kwargs["memory_config"] = out_mem
            if where:
                out = ttnn.experimental.quasar.where(*((ta, s, tb) if where == "tst" else (ta, tb, s)), **op_kwargs)
            else:
                out = op_fn(ta, tb if scalar is None else scalar, dtype=dtype, **op_extra, **act_kwargs, **op_kwargs)
        if "resolved_out" in opts and out.memory_config() != memory_config(*opts["resolved_out"]):
            failures.append("{}: the output took {}".format(name, out.memory_config()))
        spec = json.dumps(entry[1:])
        if spec in seen and device.num_program_cache_entries() != cached:
            failures.append("{}: repeats an earlier spec but missed the program cache".format(name))
        # A repeat hits the program cache and compiles nothing, so only a first run shows its modes and its walk.
        if "modes" in opts and spec not in seen:
            modes = compute_modes(kernels_logged()[logged:])
            if modes != opts["modes"]:
                failures.append("{}: the compute ran with {}, the case expects {}".format(name, modes, opts["modes"]))
        if "walk" in opts and spec not in seen:
            walk = dataflow_walk(kernels_logged()[logged:])
            if walk != opts["walk"]:
                failures.append("{}: the reader walked {}, the case expects {}".format(name, walk, opts["walk"]))
        seen.add(spec)
        if spec in specs[i + 1:]:
            keep.setdefault(spec, []).extend([ta, tb, out])
        else:
            keep.pop(spec, None)
        got = ttnn.to_torch(out)
        # Integer ULP distance per element, as production measures it: the sign of a zero does not count. A bf16
        # golden is the kernel's exact rounding; fp32 allows the op's measured bound.
        bound = _ULP[ttnn.float32][opts.get("op", "add")] if fp32 and not where else 0
        differ = _matches_none(got, goldens, bound)
        if differ.any():
            # Pad a partial last tile row or column with matches, so that the mask holds whole tiles.
            differ = torch.nn.functional.pad(differ, (0, -differ.shape[-1] % 32, 0, -differ.shape[-2] % 32))
            h, w = differ.shape[-2:]
            wrong = int(differ.reshape(-1, h // 32, 32, w // 32, 32).any(dim=4).any(dim=2).sum())
            mismatches.append("{}: {} of {} tiles differ".format(name, wrong, differ.numel() // 1024))
        # Free this entry's tensors before the next entry allocates its own; `keep` holds the ones a repeat needs.
        del ta, tb, out, op_kwargs
finally:
    ttnn.close_device(device)

if EXPECT_NEOS or EXPECT_DMS:
    # A Neo ran the compute on a core when one of its TRISCs recorded a kernel zone there, and a DM core
    # ran a reader or writer thread when it recorded one.
    lines = profile_csv.read_text().splitlines() if profile_csv.exists() else []
    neos, dms = collections.defaultdict(set), collections.defaultdict(set)
    for row in csv.DictReader(lines[1:], skipinitialspace=True):
        risc = row["RISC processor type"].strip()
        if "KERNEL" not in row["zone name"]:
            continue
        core = (row["core_x"].strip(), row["core_y"].strip())
        if risc.startswith("QUASAR_NEO"):
            neos[core].add(risc.split("_")[1])
        elif risc.startswith("QUASAR_DM"):
            dms[core].add(risc)
    for expected, found, what in ((EXPECT_NEOS, neos, "Neos"), (EXPECT_DMS, dms, "DM cores")):
        counts = sorted({len(v) for v in found.values()})
        if expected and counts != [expected]:
            failures.append("expected {} {} on every core, the profiler shows {}".format(expected, what, counts))
        if expected and EXPECT_CORES and len(found) != EXPECT_CORES:
            failures.append("expected {} cores to run {}, the profiler shows {}".format(EXPECT_CORES, what, len(found)))

if failures or mismatches:
    print("FAIL")
    for f in failures + mismatches:
        print("  " + f)
    # 2 means only the output is wrong: every op ran, and every check of its program passed.
    sys.exit(1 if failures else 2)
print("OK over {} shards".format(len(SHARDS)))
"""


def _with_walk(entry, c):
    """`entry`, with its "walks" option, a walk per compute-thread count, replaced by the walk for `c`."""
    if len(entry) < 6 or "walks" not in entry[5]:
        return entry
    opts = {key: value for key, value in entry[5].items() if key != "walks"}
    return (*entry[:5], {**opts, "walk": entry[5]["walks"][c]})


def _run_shard_arm(shards, timeout, knobs=None):
    """Run one configuration of _SHARD_ARM_SRC in its own process.

    Inherited TTNN_QSR_* variables are stripped, as in _run_arm, so the arm runs exactly `knobs` and the
    rule's value of every knob that `knobs` leaves unset. With the device profiler on, inherited DPRINT and
    streaming-profiler variables are stripped too, because the runtime refuses to start with either of
    them next to it. A profiling run must pin batch 1 in every role (_PROFILED_BATCH_1). A build without Tracy
    skips the test.
    """
    profiling = (knobs or {}).get("TT_METAL_DEVICE_PROFILER") == "1"
    if profiling:
        assert _PROFILED_BATCH_1.items() <= knobs.items(), "a profiler run must pin batch 1 in every role"
    stripped = ("TTNN_QSR_", "TT_METAL_DPRINT_", "TT_METAL_STREAMING_PROFILER") if profiling else ("TTNN_QSR_",)
    env = {k: v for k, v in os.environ.items() if not k.startswith(stripped)}
    # A case with a walk per compute-thread count gets the walk of this configuration's count.
    c = _resolve(knobs or {}, _NOC)[1]
    shards = [_with_walk(entry, c) for entry in shards]
    env.update(
        {
            "TTNN_QSR_NATIVE": "1",
            "ARM_SHARDS": json.dumps(list(shards)),
            **(knobs or {}),
        }
    )
    p = subprocess.run([sys.executable, "-c", _SHARD_ARM_SRC], env=env, capture_output=True, text=True, timeout=timeout)
    if profiling and "requires a Tracy-enabled build" in p.stdout + p.stderr:
        pytest.skip("the device profiler needs a Tracy-enabled build of tt-metal")
    return p


# Every borrowed shard above is even: each core computes one whole shard, and 4 divides it. So the rule's own
# configuration runs them too, at the FPU kernel's compute batch of 8, which is exact.
_BORROWED_SHARD_CASES = [(entry, _BORROWED, [_shard_tiles(entry)] * _shard_cores(entry)) for entry in _BORROWED_SHARDS]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_BORROWED_CONFIGS, _BORROWED_SHARD_CASES))
def test_native_borrowed_shards_match_the_prediction(name, knobs):
    """Height, block and width shards must run native and give the predicted output in every configuration.

    A wrong credit count hangs into the timeout, credits on the wrong counter fail the bit comparison,
    and a cached program that keeps the first call's shard addresses fails the repeat.
    """
    p = _run_shard_arm(_BORROWED_SHARDS, timeout=900, knobs=knobs)
    _check_arm(p, f"borrowed shards, {name}", expect_wrong=_expect_wrong(_BORROWED_SHARD_CASES, knobs))


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BORROWED_CONFIGS.items()), ids=list(_BORROWED_CONFIGS))
def test_native_borrowed_uneven_shards_are_bit_exact(name, knobs):
    """Shards whose last clusters hold fewer real tiles must run native and bit-exact in every configuration.

    Every role processes the full shard's tile count. Roles that disagree on a boundary cluster's count
    hang into the timeout.
    """
    p = _run_shard_arm(_UNEVEN_SHARDS, timeout=900, knobs=knobs)
    _check_arm(p, f"uneven shards, {name}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BORROWED_CONFIGS_C2.items()), ids=list(_BORROWED_CONFIGS_C2))
def test_native_borrowed_indivisible_shards_stay_native(name, knobs):
    """A shard whose tile count does not divide by the compute count must stay native and bit-exact.

    A borrowed ring sized to the whole shard dies on the DFB host assertion, and a tail copied from the
    wrong address or packed into the wrong ring fails the bit comparison. R1C2W1-n1 runs two-entry tail
    rings. At 1,1,1 every shard divides, and 9 and 10 tiles leave a remainder after one compute batch of 8. At
    the rule, height_67 runs two full batches of 8 in each compute thread before its tail block.
    """
    p = _run_shard_arm(_SMALL_SHARDS, timeout=900, knobs=knobs)
    _check_arm(p, f"indivisible shards, {name}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("shard", _FOUR_NEO_SHARDS, ids=[s[0] for s in _FOUR_NEO_SHARDS])
def test_native_borrowed_indivisible_shards_use_every_compute_thread(shard):
    """With no thread knob set, a borrowed shard must run on all four Neos, however few tiles it has.

    The rule's compute count is 4. The borrowed part keeps the largest multiple of 4, which is none below 4
    tiles, and the leftover tiles go through owned rings of one entry per compute thread. A factory that
    drops to fewer compute threads instead fails the Neo count, which the child reads from the device
    profiler; wrong output fails as usual.
    """
    p = _run_shard_arm(
        [shard],
        timeout=900,
        knobs={**_PROFILED_BATCH_1, "TT_METAL_DEVICE_PROFILER": "1", "ARM_EXPECT_NEOS": "4"},
    )
    _check_arm(p, f"{shard[0]} on four Neos")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_borrowed_mismatched_output_borrows_only_the_inputs():
    """An output on the inputs' grid with another shard spec must not be borrowed, and must be right.

    A predicate that compares grids alone borrows the output in place and fails the bit comparison. The
    inputs' anchor borrows them, and the output moves over the NoC in their order: one reader thread and the
    rule's 4 writer threads on each of the 4 clusters, which the device profiler shows. An op that borrowed
    the output too would run 1 and 1.
    """
    p = _run_shard_arm(
        _MISMATCHED_SHARDS,
        timeout=900,
        knobs={
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": "5",
            "ARM_EXPECT_NEOS": "4",
            "ARM_EXPECT_CORES": "4",
        },
    )
    _check_arm(p, "an output shard spec unlike the inputs'")


# 64 tiles per core: at 1,4,1 and a set batch of 8, each compute thread takes 16, two full batches at ring stride 4.
_BATCHED_BORROWED_SHARDS = [
    ("block64", "block", [8 * 32, 8 * 32], (0, 0, 1, 1), (2 * 8 * 32, 2 * 8 * 32)),
]
_BATCHED_BORROWED_CASES = [
    (entry, _BORROWED, [_shard_tiles(entry)] * _shard_cores(entry)) for entry in _BATCHED_BORROWED_SHARDS
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_borrowed_tiles_per_cycle_above_stride_one():
    """With the compute batch set to 8 and every other knob unset, a borrowed shard runs the rule's 1,4,1 at a
    compute batch of 8, and its output is exact: the binary unpack steps a batch by the ring stride (#61774).
    """
    knobs = {"TTNN_QSR_TILES_PER_CYCLE": "8"}
    p = _run_shard_arm(_BATCHED_BORROWED_SHARDS, timeout=900, knobs=knobs)
    _check_arm(
        p, "a compute batch of 8 on a borrowed shard", expect_wrong=_expect_wrong(_BATCHED_BORROWED_CASES, knobs)
    )


# L1-interleaved operands. Bank k of an L1-interleaved tensor holds its pages k, k+32, k+64, ... back to
# back, one bank per cluster, so a cluster's slices of a, b and c hold the same pages and it can compute
# them in place. Every bank reserves ceil(P/32) pages: 100 and 250 tiles leave the high banks a pad slot
# that no page reads. l1_128_again repeats l1_128 at new addresses, a cache hit that must rebind.
_L1_INTERLEAVED = [
    ("l1_128", "l1", None, None, (4 * 32, 32 * 32)),
    ("l1_256", "l1", None, None, (8 * 32, 32 * 32)),
    ("l1_100_pad", "l1", None, None, (10 * 32, 10 * 32)),
    ("l1_250_pad", "l1", None, None, (10 * 32, 25 * 32)),
    ("l1_128_again", "l1", None, None, (4 * 32, 32 * 32)),
    ("l1_128_in_place", "l1", None, None, (4 * 32, 32 * 32), {"in_place": True}),
]

# Cases that keep the NoC path at C = 4: 160, 64 and 8 tiles leave 5, 2 and 1 per bank, which 4 does not
# divide; l1_128_sub_grid runs on 16 of the 32 bank cores. At C = 1 the first three borrow, and l1_8_idle
# leaves 24 clusters with a pad slot only.
_L1_INTERLEAVED_NOC = [
    ("l1_160", "l1", None, None, (5 * 32, 32 * 32)),
    ("l1_64", "l1", None, None, (2 * 32, 32 * 32)),
    ("l1_8_idle", "l1", None, None, (2 * 32, 4 * 32)),
    ("l1_128_sub_grid", "l1", None, None, (4 * 32, 32 * 32), {"grid": (0, 0, 3, 3)}),
]

# Slices beside a DRAM operand: each cluster borrows its banks' slices, and the DRAM operand moves in bank
# order. l1_b_in_dram reads b, l1_out_in_dram writes the output and dram_a reads a.
_L1_INTERLEAVED_PARTIAL = [
    ("l1_b_in_dram", "l1", None, None, (4 * 32, 32 * 32), {"b": ("dram", None, None)}),
    ("l1_out_in_dram", "l1", None, None, (4 * 32, 32 * 32), {"out": ("dram", None, None)}),
    ("dram_a", "dram", None, None, (4 * 32, 32 * 32), {"b": ("l1", None, None), "out": ("l1", None, None)}),
]
_L1_INTERLEAVED_PARTIAL_BORROWED = {"l1_b_in_dram": "ac", "l1_out_in_dram": "ab", "dram_a": "bc"}

# One case per child: the profiler CSV has no dispatch key, so two ops in one process would blend per core.
# Each case carries the number of cores that must run it. height16 is a borrowed F3 shard on 4 cores: a
# known-borrowed control for the DM count that does not pass through the L1-interleaved gate.
_L1_INTERLEAVED_DM_BORROWED = [(_BORROWED_SHARDS[0], 4)] + [
    (s, 32) for s in _L1_INTERLEAVED if s[0] in ("l1_128", "l1_250_pad", "l1_128_in_place")
]
_L1_INTERLEAVED_DM_NOC = [(s, {"l1_8_idle": 8, "l1_128_sub_grid": 16}.get(s[0], 32)) for s in _L1_INTERLEAVED_NOC]

# Where the rule runs each L1-interleaved case, and its tile count per cluster. At C = 4 a slice is borrowed
# when 4 divides its tiles per bank, else every operand moves over the NoC. The pad cases are left out: a
# pad slot takes a batch position but is not in the output.
_L1_INTERLEAVED_RULE_SPLITS = {
    "l1_128": (_BORROWED, [4] * 32),
    "l1_256": (_BORROWED, [8] * 32),
    "l1_128_again": (_BORROWED, [4] * 32),
    "l1_128_in_place": (_BORROWED, [4] * 32),
    "l1_160": (_NOC, _noc_split(160)),
    "l1_64": (_NOC, _noc_split(64)),
    "l1_8_idle": (_NOC, _noc_split(8)),
    "l1_128_sub_grid": (_NOC, _noc_split(128, clusters=16)),
    **{name: (_path(borrowed), [4] * 32) for name, borrowed in _L1_INTERLEAVED_PARTIAL_BORROWED.items()},
}
_L1_INTERLEAVED_RULE_CASES = [
    (entry, *_L1_INTERLEAVED_RULE_SPLITS[entry[0]])
    for entry in _L1_INTERLEAVED + _L1_INTERLEAVED_NOC + _L1_INTERLEAVED_PARTIAL
    if entry[0] in _L1_INTERLEAVED_RULE_SPLITS
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BORROWED_CONFIGS_C2.items()), ids=list(_BORROWED_CONFIGS_C2))
def test_native_l1_interleaved_is_bit_exact(name, knobs):
    """L1-interleaved operands must run native and bit-exact in every configuration, borrowed or not.

    Credits on the wrong counter or a slice read at the wrong offset fail the bit comparison, and a cached
    program that keeps the first call's slice addresses fails the repeat.
    """
    p = _run_shard_arm(_L1_INTERLEAVED + _L1_INTERLEAVED_NOC + _L1_INTERLEAVED_PARTIAL, timeout=900, knobs=knobs)
    _check_arm(p, f"L1-interleaved, {name}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params({"rule": {}}, _L1_INTERLEAVED_RULE_CASES))
def test_native_l1_interleaved_matches_the_rule_prediction(name, knobs):
    """With every knob unset, L1-interleaved operands must give the rule's predicted output.

    The rule runs the FPU kernel at a compute batch of 8 at ring stride 4, which is exact. The NoC cases
    split their tiles over the worker clusters as usual.
    """
    p = _run_shard_arm([case[0] for case in _L1_INTERLEAVED_RULE_CASES], timeout=900, knobs=knobs)
    _check_arm(p, f"L1-interleaved, {name}", expect_wrong=_expect_wrong(_L1_INTERLEAVED_RULE_CASES, knobs))


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("threads", ["rule", "R4C4W2"])
@pytest.mark.parametrize("case, cores", _L1_INTERLEAVED_DM_BORROWED, ids=[c[0][0] for c in _L1_INTERLEAVED_DM_BORROWED])
def test_native_l1_interleaved_borrows_in_place(case, cores, threads):
    """L1-interleaved operands whose tile count per cluster divides by 4 must be borrowed, and run 1,4,1, with
    no thread knob set or with 4,4,2 set.

    The borrowed and the NoC path bind the same kernel sources, so the sources cannot tell them apart. The
    thread counts can: a borrowed program runs one reader and one writer thread whatever is set, and the NoC
    path runs four and two. The child reads the DM cores and the Neos from the device profiler.
    """
    p = _run_shard_arm(
        [case],
        timeout=900,
        knobs={
            **(_threads(4, 4, 2) if threads == "R4C4W2" else {}),
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": "2",
            "ARM_EXPECT_NEOS": "4",
            "ARM_EXPECT_CORES": str(cores),
        },
    )
    _check_arm(p, f"{case[0]} borrowed at 1,4,1, threads {threads}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case, cores", _L1_INTERLEAVED_DM_NOC, ids=[c[0][0] for c in _L1_INTERLEAVED_DM_NOC])
def test_native_l1_interleaved_keeps_the_noc_path(case, cores):
    """An indivisible tile count per cluster or a partial grid must keep the NoC path, and run the rule's 4,4,2
    there.

    A borrowed ring must divide by the compute count, and the L1-interleaved path has no tail rings, so a
    borrowed ring of 5, 2 or 1 tiles at C = 4 dies on the DFB host assertion. On a grid that is not the
    bank cores, the pages of the banks outside it would never be computed.
    """
    p = _run_shard_arm(
        [case],
        timeout=900,
        knobs={
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": "6",
            "ARM_EXPECT_NEOS": "4",
            "ARM_EXPECT_CORES": str(cores),
        },
    )
    _check_arm(p, f"{case[0]} on the NoC path at the rule's 4,4,2")


_L1_INTERLEAVED_PARTIAL_ROUTES = [
    (entry, *_route((entry, _path(_L1_INTERLEAVED_PARTIAL_BORROWED[entry[0]]), [4] * 32), _COMPUTE_BATCH_1))
    for entry in _L1_INTERLEAVED_PARTIAL
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize(
    "case, dms, cores", _L1_INTERLEAVED_PARTIAL_ROUTES, ids=[r[0][0] for r in _L1_INTERLEAVED_PARTIAL_ROUTES]
)
def test_native_l1_interleaved_borrows_beside_dram(case, dms, cores):
    """Slices beside a DRAM operand must be borrowed, and the DRAM operand must move in bank order.

    A program that borrows them runs one reader thread where both inputs are borrowed, and one writer thread
    where the output is; the NoC path runs four and two. The child reads them from the device profiler.
    """
    p = _run_shard_arm(
        [case],
        timeout=900,
        knobs={
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": str(dms),
            "ARM_EXPECT_NEOS": "4",
            "ARM_EXPECT_CORES": str(cores),
        },
    )
    _check_arm(p, f"{case[0]} with its slices borrowed")


# DRAM-sharded operands, alone and beside interleaved ones. The shapes need at least two DRAM banks; the
# simulator has two, so each case makes two shards, and the uneven ones leave the second shard partial. A
# wrong page-to-bank map that a, b and the output share would still give c = a + b, so every layout also
# appears beside an operand with another placement. dram_width_1024 holds 32 tiles per cluster, enough for
# full DM batches of 8 at the batched arms. dram_width_again repeats dram_width while its tensors are alive, a
# cache hit that must rebind.
_DRAM_SHARDED = [
    ("dram_width", "dram_width", [4 * 32, 8 * 32], None, (4 * 32, 16 * 32)),
    ("dram_height", "dram_height", [32 * 32, 2 * 32], None, (64 * 32, 2 * 32)),
    ("dram_block", "dram_block", [4 * 32, 4 * 32], None, (4 * 32, 8 * 32)),
    ("dram_height_uneven", "dram_height", [4 * 32, 32], None, (7 * 32, 32)),
    ("dram_width_uneven", "dram_width", [32, 3 * 32], None, (32, 5 * 32)),
    ("dram_a_dram_b", "dram_width", [4 * 32, 8 * 32], None, (4 * 32, 16 * 32), {"b": ("dram", None, None)}),
    (
        "dram_a_l1_b_dram_out",
        "dram_height",
        [32 * 32, 2 * 32],
        None,
        (64 * 32, 2 * 32),
        {"b": ("l1", None, None), "out": ("dram", None, None)},
    ),
    ("dram_block_dram_out", "dram_block", [4 * 32, 4 * 32], None, (4 * 32, 8 * 32), {"out": ("dram", None, None)}),
    ("dram_height_uneven_dram_b", "dram_height", [4 * 32, 32], None, (7 * 32, 32), {"b": ("dram", None, None)}),
    ("dram_width_uneven_l1_b", "dram_width", [32, 3 * 32], None, (32, 5 * 32), {"b": ("l1", None, None)}),
    (
        "dram_height_dram_width_out",
        "dram_height",
        [2 * 32, 16 * 32],
        None,
        (4 * 32, 16 * 32),
        {"out": ("dram_width", [4 * 32, 8 * 32], None)},
    ),
    (
        "dram_in_dram_sharded_out",
        "dram",
        None,
        None,
        (64 * 32, 2 * 32),
        {"out": ("dram_height", [32 * 32, 2 * 32], None)},
    ),
    (
        "l1_in_dram_sharded_out",
        "l1",
        None,
        None,
        (4 * 32, 16 * 32),
        {"out": ("dram_width", [4 * 32, 8 * 32], None)},
    ),
    ("dram_width_1024", "dram_width", [32 * 32, 16 * 32], None, (32 * 32, 32 * 32), {"b": ("dram", None, None)}),
    ("dram_width_again", "dram_width", [4 * 32, 8 * 32], None, (4 * 32, 16 * 32)),
    ("dram_width_in_place", "dram_width", [4 * 32, 8 * 32], None, (4 * 32, 16 * 32), {"in_place": True}),
]
# A DRAM-sharded operand always moves over the NoC. dram_a_l1_b_dram_out borrows b's slices on the 32 bank
# clusters; every other case here splits its tiles over the 32 worker clusters, with 4 tiles each. The per-tile
# arms run one page per transfer, a compute batch of 1 and rings of 2 entries per thread, at two thread counts. The
# batched arms and the rule run DM batches of 8 over the DRAM-sharded accessors.
_DRAM_SHARDED_CONFIGS = {
    **{f"R{r}C{c}W{w}-per-tile": {**_threads(r, c, w), **_PER_TILE} for r, c, w in [(1, 1, 1), (1, 4, 1)]},
    "R1C1W1-batched": {**_threads(1, 1, 1), **_DM_BATCH_8, "TTNN_QSR_TILES_PER_CYCLE": "8"},
    "R1C4W1-dm8-n1": {**_threads(1, 4, 1), **_DM_BATCH_8, **_COMPUTE_BATCH_1},
    "rule": {},
}
_DRAM_SHARDED_CASES = [(entry, _NOC, _noc_split(_tensor_tiles(entry))) for entry in _DRAM_SHARDED]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_DRAM_SHARDED_CONFIGS, _DRAM_SHARDED_CASES))
def test_native_dram_sharded_matches_the_prediction(name, knobs):
    """DRAM-sharded operands must run native and give the predicted output, alone or beside interleaved
    operands.

    The Metal 2.0 gate refuses a DRAM shard too, so a refusing native gate raises an error and fails the test.
    A page read from the wrong bank or offset fails the bit comparison, and a cached program that keeps the
    first call's addresses fails the repeat.
    """
    p = _run_shard_arm(_DRAM_SHARDED, timeout=900, knobs=knobs)
    _check_arm(p, f"DRAM-sharded, {name}", expect_wrong=_expect_wrong(_DRAM_SHARDED_CASES, knobs))


# One case per child, as above. Each case has at least 32 tiles, one per worker cluster. dram_width_in_place
# supplies the output tensor, which takes another path to the worker grid.
_DRAM_SHARDED_PLACEMENT = [
    s for s in _DRAM_SHARDED if s[0] in ("dram_width", "dram_in_dram_sharded_out", "dram_width_in_place")
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case", _DRAM_SHARDED_PLACEMENT, ids=[c[0] for c in _DRAM_SHARDED_PLACEMENT])
def test_native_dram_sharded_spreads_over_the_worker_grid(case):
    """A DRAM-sharded op must run the rule's threads on every worker cluster, not on its shard grid.

    The shard grid of a DRAM tensor is in DRAM-bank coordinates. The NoC path splits the output tiles over
    the worker grid, so at the rule's 4,4,2 all 32 clusters run 6 DM cores and 4 Neos. A placement taken
    from the DRAM shard grid would run on one cluster per DRAM bank.
    """
    p = _run_shard_arm(
        [case],
        timeout=900,
        knobs={
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": "6",
            "ARM_EXPECT_NEOS": "4",
            "ARM_EXPECT_CORES": "32",
        },
    )
    _check_arm(p, f"{case[0]} on the worker grid at the rule's 4,4,2")


# --- Mixed layouts ---------------------------------------------------------------------------------------
#
# Each operand may be interleaved (L1 or DRAM), L1-sharded or DRAM-sharded, on its own. The factory picks an anchor, a
# placement in which some operands already sit, and borrows them in place. A shard anchor is the memory config of an
# L1-sharded operand: it borrows every operand with exactly that memory config, and cluster i computes shard i. The
# slice anchor is the L1 banks: it borrows every L1-interleaved operand, and cluster i computes the pages of bank i. An
# anchor must run on at least as many clusters as the legacy binary_ng uses for the op: the clusters that hold the
# output's shards where the legacy binary_ng borrows the output, else its split of the output tiles over the 32
# clusters. Among those, the factory takes the anchor that borrows the most operands; on a tie, the one that borrows the
# output, then the one on more clusters, then a's before b's. Under the rule a borrowed ring must divide by 4, and a
# shard anchor's clusters must lie in the worker grid. Every operand that is not borrowed moves over the NoC in the
# anchor's tile order, and skips the anchor's pad slots. A placement is (strategy, shard shape, core range[, "col"]), as
# in _SHARD_ARM_SRC.
# The legacy binary_ng is the op in eltwise/binary_ng, not the descriptor or the fallback factory of this op.
_IL1 = ("l1", None, None)
_IDRAM = ("dram", None, None)
_H16 = ("height", [4 * 32, 16 * 32], (0, 0, 0, 3))  # on 16x16 tiles: 64 tiles per core down column 0
_B16 = ("block", [4 * 32, 4 * 32], (0, 0, 3, 3))  # 16 tiles per core on a 4x4 grid
_W16 = ("width", [16 * 32, 4 * 32], (0, 0, 3, 0))  # 64 tiles per core across row 0
_B16_COL = ("block", [4 * 32, 4 * 32], (0, 0, 3, 1), "col")  # on 16x8 tiles: column-major core order
_B16_SLABS = ("block", [4 * 32, 4 * 32], (0, 0, 3, 1))  # on (2, 2, 64, 512): each shard spans two (N, C) slabs
_H16_IDLE = ("height", [4 * 32, 16 * 32], (0, 0, 1, 3))  # 4 shards on 8 cores
_B10_UNEVEN = ("block", [4 * 32, 4 * 32], (0, 0, 2, 2))  # on 10x10 tiles: 3x3 shards, the last row and column short
_H32 = ("height", [32, 40 * 32], (0, 0, 7, 3))  # on 32x40 tiles: one tile row per cluster, on all 32 clusters
_B32 = ("block", [4 * 32, 4 * 32], (0, 0, 7, 3))  # on 16x32 tiles: 16 tiles per cluster, on all 32 clusters
_W32 = ("width", [4 * 32, 2 * 32], (0, 0, 7, 3))  # on 4x64 tiles: 8 tiles per cluster, on all 32 clusters
_B12 = ("block", [4 * 32, 4 * 32], (0, 0, 3, 2))  # on 12x16 tiles: 16 tiles per core on a 4x3 grid
_B32_COL = ("block", [4 * 32, 4 * 32], (0, 0, 7, 3), "col")  # on 32x16 tiles: column-major order on all 32 clusters
_SQUARE16 = (16 * 32, 16 * 32)
_PARTIAL16 = (16 * 32 - 7, 16 * 32 - 13)  # 16x16 tiles, the last tile row and column partial


def _mixed(name, a, b, out, shape=_SQUARE16, **opts):
    """A _SHARD_ARM_SRC entry for c = a + b with one placement per operand, and any further options."""
    return (name, *a, shape, {"b": b, "out": out, **opts})


def _placement(entry, operand):
    """The placement of operand "a", "b" or "c" of a _SHARD_ARM_SRC entry. A supplied output tensor's decides,
    and an in-place add writes into a, whatever "out" says. Where the op resolves the output, "resolved_out"
    names the result."""
    opts = entry[5] if len(entry) > 5 else {}
    if operand == "b":
        return opts.get("b", entry[1:4])
    if operand == "c" and not opts.get("in_place"):
        return opts.get("resolved_out", opts.get("output_tensor", opts.get("out", entry[1:4])))
    return entry[1:4]


def _anchor_split(entry, anchor):
    """Tiles per cluster under `anchor`, pad slots included: "a", "b" or "c" puts one shard of that operand's
    placement on each core that holds one, "slice" puts each L1 bank's reservation on its cluster, and None
    splits the tiles over the worker clusters as the NoC path does."""
    tiles = _tensor_tiles(entry)
    if anchor is None:
        x0, y0, x1, y1 = entry[5].get("grid", (0, 0, 7, 3)) if len(entry) > 5 else (0, 0, 7, 3)
        return _noc_split(tiles, clusters=(x1 - x0 + 1) * (y1 - y0 + 1))
    if anchor == "slice":
        return [math.ceil(tiles / _CLUSTERS)] * _CLUSTERS
    _, (height, width), *_ = _placement(entry, anchor)
    *outer, rows, cols = entry[4]
    shard_rows, shard_cols = height // 32, width // 32
    # Each (N, C) slab rounds its rows up to whole tiles on its own.
    height_tiles = math.prod(outer) * math.ceil(rows / 32)
    shards = math.ceil(height_tiles / shard_rows) * math.ceil(math.ceil(cols / 32) / shard_cols)
    return [shard_rows * shard_cols] * shards


def _anchored(entry, anchor, borrowed):
    """(entry, path, tiles per cluster) of a case whose anchor borrows the operands named in `borrowed`."""
    return (entry, _path(borrowed), _anchor_split(entry, anchor))


# (entry, anchor, the operands it borrows), as the rule picks them at its compute count of 4; a set count can
# pick another anchor. The anchor is "a", "b" or "c" (that operand's shard placement), "slice" (the L1 banks) or
# None (the NoC path).
_MIXED = [
    # Two L1-interleaved inputs beside an L1-sharded output. The legacy binary_ng borrows the output on its shard grid.
    # The slices borrow two operands on all 32 clusters, which is not fewer, so they win, and the output moves in bank
    # order. IL1.IL1.B_again repeats IL1.IL1.B while its tensors are alive, a cache hit that must rebind.
    # IL1.IL1.Bsupplied asks for an L1-interleaved output but supplies a block-sharded tensor, whose own placement
    # decides. In IL1.IL1.B12 a bank holds 6 pages, which 4 does not divide, so the output's anchor borrows it on its 12
    # clusters, as the legacy binary_ng does, and the inputs move in its block order.
    (_mixed("IL1.IL1.H", _IL1, _IL1, _H16), "slice", "ab"),
    (_mixed("IL1.IL1.B", _IL1, _IL1, _B16), "slice", "ab"),
    (_mixed("IL1.IL1.W", _IL1, _IL1, _W16), "slice", "ab"),
    (_mixed("IL1.IL1.B_again", _IL1, _IL1, _B16), "slice", "ab"),
    (_mixed("IL1.IL1.Bcol", _IL1, _IL1, _B16_COL, shape=(16 * 32, 8 * 32)), "slice", "ab"),
    (_mixed("IL1.IL1.Hidle", _IL1, _IL1, _H16_IDLE), "slice", "ab"),
    (_mixed("IL1.IL1.Bsupplied", _IL1, _IL1, _IL1, output_tensor=_B16), "slice", "ab"),
    (_mixed("IL1.IL1.B12", _IL1, _IL1, _B12, shape=(12 * 32, 16 * 32)), "c", "c"),
    # An output shard beside DRAM inputs. The legacy binary_ng borrows nothing, so it uses all 32 clusters, and an
    # anchor on the output's fewer cores is not taken: every operand moves over the NoC, the output through its
    # sharding-aware accessor. I.I.B4dx crosses (N, C) slabs; I.I.Hidle's grid holds 4 shards on 8 cores. An output
    # shard on all 32 clusters stays the anchor, and the inputs move in its order: a width walk, a block walk across
    # (N, C) slabs, a block walk in column-major core order, and a block walk that skips pad slots.
    (_mixed("I.I.H", _IDRAM, _IDRAM, _H16), None, ""),
    (_mixed("I.I.B", _IDRAM, _IDRAM, _B16), None, ""),
    (_mixed("I.I.W", _IDRAM, _IDRAM, _W16), None, ""),
    (_mixed("I.I.Bcol", _IDRAM, _IDRAM, _B16_COL, shape=(16 * 32, 8 * 32)), None, ""),
    (_mixed("I.I.B4d", _IDRAM, _IDRAM, _B16, shape=(2, 2, 4 * 32, 16 * 32)), None, ""),
    (_mixed("I.I.B4dx", _IDRAM, _IDRAM, _B16_SLABS, shape=(2, 2, 2 * 32, 16 * 32)), None, ""),
    (_mixed("I.I.Hidle", _IDRAM, _IDRAM, _H16_IDLE), None, ""),
    (_mixed("I.I.W32", _IDRAM, _IDRAM, _W32, shape=(4 * 32, 64 * 32)), "c", "c"),
    (_mixed("I.I.B32x4d", _IDRAM, _IDRAM, _B32, shape=(2, 4, 2 * 32, 32 * 32)), "c", "c"),
    (_mixed("I.I.B32col", _IDRAM, _IDRAM, _B32_COL, shape=(32 * 32, 16 * 32)), "c", "c"),
    (_mixed("I.I.B32u", _IDRAM, _IDRAM, _B32, shape=(14 * 32, 30 * 32)), "c", "c"),
    # One input shares the output's shard config. The legacy binary_ng borrows nothing, as a and b differ, so the
    # program keeps all 32 clusters: an L1-interleaved input's slices are borrowed, and every other operand moves over
    # the NoC. H.I.H is an L1-sharded a beside a DRAM b, whose default output takes a's memory config. Halt.H.H holds
    # a's shards on another column; Dw.H.H reads a DRAM shard; I.H.H_again repeats I.H.H; H.I.H_in_place adds into a. On
    # all 32 clusters the shared config stays the anchor: H32.I.H32 borrows a and the output.
    (_mixed("I.H.H", _IDRAM, _H16, _H16), None, ""),
    (_mixed("H.I.H", _H16, _IDRAM, _H16), None, ""),
    (_mixed("IL1.H.H", _IL1, _H16, _H16), "slice", "a"),
    (_mixed("IL1.B.B", _IL1, _B16, _B16), "slice", "a"),
    (_mixed("Halt.H.H", ("height", [4 * 32, 16 * 32], (1, 0, 1, 3)), _H16, _H16), None, ""),
    (_mixed("I.W.W", _IDRAM, _W16, _W16), None, ""),
    (_mixed("Dw.H.H", ("dram_width", [16 * 32, 8 * 32], None), _H16, _H16), None, ""),
    (_mixed("I.H.H_again", _IDRAM, _H16, _H16), None, ""),
    (_mixed("H.I.H_in_place", _H16, _IDRAM, _H16, in_place=True), None, ""),
    (_mixed("H32.I.H32", _H32, _IDRAM, _H32, shape=(32 * 32, 40 * 32)), "c", "ac"),
    # The inputs share a shard config. Where the output is sharded on their grid, the legacy binary_ng runs there, and
    # the inputs' anchor borrows them while the output moves in their order. In H.H.B@same-spec one ShardSpec places the
    # height inputs and the block output on other cores. Elsewhere the legacy binary_ng uses all 32 clusters: W.W.I
    # moves all three, and H.H.IL1 borrows the output's slices. On all 32 clusters the inputs stay the anchor, and the
    # output moves in their order: a block walk, and a block walk that skips pad slots.
    (_mixed("H.H.W@same-grid", _H16, _H16, ("width", [16 * 32, 4 * 32], (0, 0, 0, 3))), "a", "ab"),
    (
        _mixed(
            "H.H.B@same-spec",
            ("height", [8 * 32, 16 * 32], (0, 0, 1, 1)),
            ("height", [8 * 32, 16 * 32], (0, 0, 1, 1)),
            ("block", [8 * 32, 16 * 32], (0, 0, 1, 1)),
        ),
        "a",
        "ab",
    ),
    (_mixed("W.W.I", _W16, _W16, _IDRAM), None, ""),
    (_mixed("H.H.IL1", _H16, _H16, _IL1), "slice", "c"),
    (_mixed("B32.B32.I", _B32, _B32, _IDRAM, shape=(16 * 32, 32 * 32)), "a", "ab"),
    (_mixed("B32u.B32u.I", _B32, _B32, _IDRAM, shape=(14 * 32, 30 * 32)), "a", "ab"),
    # Three placements: the legacy binary_ng borrows nothing, so all three move over the NoC on 32 clusters.
    (_mixed("H.W.B", _H16, _W16, _B16), None, ""),
    (_mixed("W.B.H", _W16, _B16, _H16), None, ""),
    (_mixed("B.H.W", _B16, _H16, _W16), None, ""),
    (
        _mixed(
            "H@g0.W@g1.B@g2",
            _H16,
            ("width", [16 * 32, 4 * 32], (0, 1, 3, 1)),
            ("block", [8 * 32, 8 * 32], (2, 2, 3, 3)),
        ),
        None,
        "",
    ),
    # An L1-interleaved output beside inputs that are not slices: the output's slices are borrowed on all 32
    # clusters, and both inputs move in bank order.
    (_mixed("I.I.IL1", _IDRAM, _IDRAM, _IL1), "slice", "c"),
    # A sharded input beside an interleaved output. The legacy binary_ng borrows nothing, so a shard on fewer than 32
    # clusters is not an anchor, and all three move over the NoC: H.I.I, W.I.I, and H.H'.I, whose inputs hold their
    # shards on two columns. In H.I.I@sub-grid a's shards lie outside the requested grid, so the op takes the NoC path
    # on that grid.
    (_mixed("H.I.I", ("height", [8 * 32, 40 * 32], (0, 0, 0, 3)), _IDRAM, _IDRAM, shape=(32 * 32, 40 * 32)), None, ""),
    (_mixed("W.I.I", ("width", [32 * 32, 10 * 32], (0, 0, 3, 0)), _IDRAM, _IDRAM, shape=(32 * 32, 40 * 32)), None, ""),
    (
        _mixed(
            "H.H'.I",
            ("height", [8 * 32, 32 * 32], (0, 0, 0, 3)),
            ("height", [8 * 32, 32 * 32], (1, 0, 1, 3)),
            _IDRAM,
            shape=(32 * 32, 32 * 32),
        ),
        None,
        "",
    ),
    (
        _mixed(
            "H.I.I@sub-grid",
            ("height", [8 * 32, 40 * 32], (4, 0, 4, 3)),
            _IDRAM,
            _IDRAM,
            shape=(32 * 32, 40 * 32),
            grid=(0, 0, 3, 3),
        ),
        None,
        "",
    ),
    # No memory_config: the op derives the output's, as the legacy binary_ng does. It takes a's config (adjusted to the
    # output shape), or b's where a is in DRAM and b is sharded, or where b's shard grid has more cores. A
    # height-sharded config without a shard spec takes a's shard spec, or, beside interleaved inputs, a generated one.
    # The anchor rule then applies as with an explicit config.
    (_mixed("H.I.derived", _H16, _IDRAM, None, resolved_out=_H16), None, ""),
    (_mixed("I.H.derived", _IDRAM, _H16, None, resolved_out=_H16), None, ""),
    (_mixed("IL1.H.derived", _IL1, _H16, None, resolved_out=_IL1), "slice", "ac"),
    (_mixed("H.B.derived", _H16, _B16, None, resolved_out=_B16), None, ""),
    (_mixed("IL1.IL1.derived", _IL1, _IL1, None, resolved_out=_IL1), "slice", "abc"),
    (
        _mixed("I.I.specless", _IDRAM, _IDRAM, "height_specless", resolved_out=("height", [32, 16 * 32], (0, 0, 7, 1))),
        None,
        "",
    ),
    (_mixed("H.I.specless", _H16, _IDRAM, "height_specless", resolved_out=_H16), None, ""),
    # IL1.IL1.B9: the legacy binary_ng borrows the output on its 9 clusters, but 4 divides neither its 9 tiles per
    # cluster nor the 3 per bank. The DFB cannot borrow such a ring beside operands that move, so all three move over
    # the NoC, on 32 clusters.
    (_mixed("IL1.IL1.B9", _IL1, _IL1, ("block", [3 * 32, 3 * 32], (0, 0, 2, 2)), shape=(9 * 32, 9 * 32)), None, ""),
    # Pad slots beside operands that move, which the walks must skip. A pad row maps to a page past the tensor,
    # and a pad column of a block or width shard to a REAL page of the next row, so a write there would replace
    # a right tile. B32u.B32u.I and I.I.B32u, above, skip the pad rows and pad columns of a block shard on all 32
    # clusters, in the writer and in the reader. IL1.IL1.Bu leaves 28 of its banks one page short, beside a block
    # output with short corner shards. In the _short cases 28 banks hold 3 pages of 4, beside a DRAM operand that
    # moves. Hu.I.I, Bu.I.I, I.I.Bu and Wu.I.I hold their uneven shards on fewer than 32 clusters, so all three
    # operands move over the NoC.
    (_mixed("IL1.IL1.Bu", _IL1, _IL1, _B10_UNEVEN, shape=(10 * 32, 10 * 32)), "slice", "ab"),
    (_mixed("Hu.I.I", _H16, _IDRAM, _IDRAM, shape=(14 * 32, 16 * 32)), None, ""),
    (_mixed("Bu.I.I", _B10_UNEVEN, _IDRAM, _IDRAM, shape=(10 * 32, 10 * 32)), None, ""),
    (_mixed("I.I.Bu", _IDRAM, _IDRAM, _B10_UNEVEN, shape=(10 * 32, 10 * 32)), None, ""),
    (_mixed("Wu.I.I", ("width", [4 * 32, 4 * 32], (0, 0, 2, 0)), _IDRAM, _IDRAM, shape=(4 * 32, 10 * 32)), None, ""),
    (_mixed("IL1.I.IL1_short", _IL1, _IDRAM, _IL1, shape=(10 * 32, 10 * 32)), "slice", "ac"),
    (_mixed("IL1.IL1.I_short", _IL1, _IL1, _IDRAM, shape=(10 * 32, 10 * 32)), "slice", "ab"),
    (_mixed("I.I.IL1_short", _IDRAM, _IDRAM, _IL1, shape=(10 * 32, 10 * 32)), "slice", "c"),
    # Shapes that are not a multiple of 32, so the last tile row or tile column is partial. The op counts, places
    # and walks the tiles of the padded shape, and derives the output config from it, so each case takes the
    # anchor of its padded shape. The cases cover each anchor kind and each walk, in the reader and in the writer.
    # In I.I.B4d_partial every (N, C) slab ends in a partial tile row, inside the tensor. B32u.B32u.I_partial also
    # has pad slots.
    (_mixed("I.I.I_partial", _IDRAM, _IDRAM, _IDRAM, shape=_PARTIAL16), None, ""),
    (_mixed("IL1.IL1.IL1_partial", _IL1, _IL1, _IL1, shape=(16 * 32 - 1, 16 * 32 - 1)), "slice", "abc"),
    (_mixed("IL1.IL1.I_partial", _IL1, _IL1, _IDRAM, shape=_PARTIAL16), "slice", "ab"),
    (_mixed("I.I.IL1_partial", _IDRAM, _IDRAM, _IL1, shape=_PARTIAL16), "slice", "c"),
    (_mixed("B.B.B_partial", _B16, _B16, _B16, shape=_PARTIAL16), "c", "abc"),
    (_mixed("B32.B32.I_partial", _B32, _B32, _IDRAM, shape=(16 * 32, 32 * 32 - 31)), "a", "ab"),
    (_mixed("I.I.W32_partial", _IDRAM, _IDRAM, _W32, shape=(4 * 32 - 31, 64 * 32)), "c", "c"),
    (_mixed("I.I.B4d_partial", _IDRAM, _IDRAM, _B16, shape=(2, 2, 4 * 32 - 5, 16 * 32 - 9)), None, ""),
    (_mixed("B32u.B32u.I_partial", _B32, _B32, _IDRAM, shape=(14 * 32 - 5, 30 * 32 - 9)), "a", "ab"),
    (_mixed("H.I.derived_partial", _H16, _IDRAM, None, shape=_PARTIAL16, resolved_out=_H16), None, ""),
    (
        _mixed(
            "I.I.specless_partial",
            _IDRAM,
            _IDRAM,
            "height_specless",
            shape=_PARTIAL16,
            resolved_out=("height", [32, 16 * 32], (0, 0, 7, 1)),
        ),
        None,
        "",
    ),
]
_MIXED_CASES = [_anchored(entry, anchor, borrowed) for entry, anchor, borrowed in _MIXED]

# The mixed cases with pad slots: an uneven shard or a short bank in the anchor. The split of every other case must
# hold exactly its output tiles.
_MIXED_PAD_SLOTS = {
    "I.I.B32u",
    "B32u.B32u.I",
    "IL1.IL1.Bu",
    "IL1.I.IL1_short",
    "IL1.IL1.I_short",
    "I.I.IL1_short",
    "B32u.B32u.I_partial",
}

# R1C4W1-n1 puts one reader thread on four tile counters, so the shard walk takes the counter-major steps.
_MIXED_CONFIGS = {
    "rule-n1": _COMPUTE_BATCH_1,
    "R1C1W1": _threads(1, 1, 1),
    "R1C4W1-n1": {**_threads(1, 4, 1), **_COMPUTE_BATCH_1},
    "R4C4W2-per-tile": {**_threads(4, 4, 2), **_PER_TILE},
    "rule": {},
}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_MIXED_CONFIGS, _MIXED_CASES))
def test_native_mixed_layouts_match_the_prediction(name, knobs):
    """Every mix of placements must run native and give the predicted output.

    A refusing gate makes the op raise, which fails the arm. A tile read or written in
    the wrong order, or a borrowed ring paired with a NoC ring of another size in the wrong order, fails the
    comparison, which is exact. A cached program that keeps the first call's addresses fails the repeat.
    """
    p = _run_shard_arm([case[0] for case in _MIXED_CASES], timeout=1800, knobs=knobs)
    _check_arm(p, f"mixed layouts, {name}", expect_wrong=_expect_wrong(_MIXED_CASES, knobs))


# The ops other than add. subtract, and multiply in fast mode, run the FPU kernel, as add does; multiply and divide
# run the SFPU kernel. Each op runs one mix of each kind: the output's shard walked by the reader, the inputs' shard
# walked by the writer, the bank walk in the reader and in the writer, pad slots in the reader and in the writer, all
# three borrowed as slices with partial tiles, all three borrowed as shards with 4 tiles per compute thread, and the
# NoC path beside DRAM. Under the rule, the shards hold 4 tiles per compute thread, so the SFPU kernel runs one full
# batch per thread. Every output is exact.
# maximum and minimum run the SFPU kernel too, in bf16 and in fp32, on two of those mixes: the NoC path with partial
# tiles, and borrowed inputs beside an output that moves. A and b are two normal draws, so they differ in sign and size
# at almost every element, and a swap of maximum and minimum fails every case.
_OTHER_OPS = ("subtract", "multiply", "multiply_fast", "divide")
_MINMAX_OPS = ("maximum", "minimum")
_MINMAX_MIXES = ("I.I.I_partial", "B32.B32.I")
_OP_MIXES = (
    "I.I.W32",
    "B32.B32.I",
    "I.I.IL1",
    "IL1.IL1.H",
    "I.I.B32u",
    "B32u.B32u.I",
    "IL1.IL1.IL1_partial",
    "B.B.B_partial",
    "I.I.I_partial",
)


def _with_op(entry, op):
    """A _SHARD_ARM_SRC entry that runs `op`, named after it."""
    opts = entry[5] if len(entry) > 5 else {}
    return (f"{entry[0]}/{op}", *entry[1:5], {**opts, "op": op})


_OP_CASES = [
    (_with_op(entry, op), path, split)
    for ops, mixes in ((_OTHER_OPS, _OP_MIXES), (_MINMAX_OPS, _MINMAX_MIXES))
    for op in ops
    for entry, path, split in _MIXED_CASES
    if entry[0] in mixes
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_MIXED_CONFIGS, _OP_CASES))
def test_native_other_ops_match_the_prediction(name, knobs):
    """subtract, multiply and divide must run native in every kind of mix, and maximum and minimum in two of them, and
    give the predicted output, exactly as each kernel rounds (OPS in _SHARD_ARM_SRC), so a wrong op define or DST slot
    fails."""
    p = _run_shard_arm([case[0] for case in _OP_CASES], timeout=1800, knobs=knobs)
    _check_arm(
        p, f"subtract, multiply, divide, maximum and minimum, {name}", expect_wrong=_expect_wrong(_OP_CASES, knobs)
    )


# Borrowed shards that 4 does not divide, so that their last tiles go through the tail rings: block_6 has a borrowed
# part and a tail, height1 only a tail. At 1,1,1 height_5 runs a full SFPU batch and a short one; at the rule height_67
# runs full batches before its tail block (test_native_prediction_tables_cover_their_cases checks it).
_OP_TAIL_SHARDS = [
    _with_op(entry, op)
    for op in _OTHER_OPS
    for entry in _SMALL_SHARDS
    if entry[0] in ("block_6", "height1", "height_5", "height_67")
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BORROWED_CONFIGS_C2.items()), ids=list(_BORROWED_CONFIGS_C2))
def test_native_other_ops_on_the_tail_rings_are_bit_exact(name, knobs):
    """subtract, multiply and divide must stay native and exact where a shard's last tiles go through the tail
    rings."""
    p = _run_shard_arm(_OP_TAIL_SHARDS, timeout=900, knobs=knobs)
    _check_arm(p, f"subtract, multiply and divide on the tail rings, {name}")


# Activations: SQUARE on a, on b or on the result; a lone RELU on the result, which the packer applies; and RELU on a,
# or on the result beside a chain, which runs on the SFPU. Each runs on the FPU kernel (add) and on the SFPU kernel
# (multiply), in one mix of each kind of borrowing: nothing borrowed, beside DRAM with partial tiles; all three
# borrowed; the inputs borrowed beside an output that moves; the output borrowed beside inputs that move. SQUARE on both
# inputs runs two self-loop rings on each Neo. block_6's shards hold 6 tiles, which 4 does not divide. The tail rings
# carry no activation, so at the rule's compute count block_6 takes the NoC path. Multiply in fast mode runs ELWMUL on
# the FPU kernel, the op with several fidelity phases, after each activation's init.
# SQUARE and RELU have exact models; GELU and TANH do not. GELU also shifts the SFPU results of the later programs on
# the same device, on both factories.
_ACTIVATIONS = ("lhs", "rhs", "post", "relu", "relu_lhs", "relu_chain")
_ACT_MIXES = ("I.I.I_partial", "B.B.B_partial", "B32.B32.I", "I.I.W32")
_BLOCK_6 = next(entry for entry in _SMALL_SHARDS if entry[0] == "block_6")


def _with_act(entry, act):
    """A _SHARD_ARM_SRC entry that chains the activation `act`, named after it."""
    opts = entry[5] if len(entry) > 5 else {}
    return (f"{entry[0]}/{act}", *entry[1:5], {**opts, "act": act})


_ACT_CASES = (
    [
        (_with_act(_with_op(entry, op), act), path, split)
        for op in ("add", "multiply", "multiply_fast")
        for act in _ACTIVATIONS
        for entry, path, split in _MIXED_CASES
        if entry[0] in _ACT_MIXES
    ]
    + [
        (_with_act(_with_op(entry, op), "both"), path, split)
        for op in ("add", "multiply", "multiply_fast")
        for entry, path, split in _MIXED_CASES
        if entry[0] == "B.B.B_partial"
    ]
    + [
        (_with_act(_with_op(_BLOCK_6, op), act), _NOC, _noc_split(_tensor_tiles(_BLOCK_6)))
        for op in ("add", "multiply", "multiply_fast")
        for act in ("lhs", "relu")
    ]
)

# The activations change only the compute side: one compute thread at the rule's batch, four at batch 1, and the
# rule, which batches the SFPU kernel at 4 and the FPU kernel at 8, both exact.
_ACT_CONFIGS = {name: _MIXED_CONFIGS[name] for name in ("R1C1W1", "rule-n1", "rule")}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_ACT_CONFIGS, _ACT_CASES))
def test_native_activations_match_the_prediction(name, knobs):
    """Activations on a, on b and on the result must run native and give the predicted output.

    The oracle applies each activation as the kernels do: SQUARE truncates its fp32 result to bf16, and RELU clips
    the rounded result. A self-loop ring too small for its compute threads fails the program, and a tail ring
    beside an activation fails to compile.
    """
    p = _run_shard_arm([case[0] for case in _ACT_CASES], timeout=1800, knobs=knobs)
    _check_arm(p, f"activations, {name}", expect_wrong=_expect_wrong(_ACT_CASES, knobs))


# fp32: add, subtract, multiply and divide all run the SFPU kernel, in a 32-bit DST, where the rule's compute batch is 2.
# They run the op mixes, the shards whose last tiles go through the tail rings, and three activations: SQUARE on a and
# SQUARE on b, which run the Float32 activation rings of a and of b, and a lone RELU on the result, in the packer.
# maximum and minimum run the SFPU kernel too, on their two mixes (_MINMAX_MIXES), and nowhere else in this section.
_FP32_OPS = ("add", "subtract", "multiply", "divide")


def _with_fp32(entry):
    """A _SHARD_ARM_SRC entry on fp32 operands and output, named after it."""
    opts = entry[5] if len(entry) > 5 else {}
    return (f"{entry[0]}/fp32", *entry[1:5], {**opts, "dtype": "float32"})


_FP32_CASES = [
    (_with_fp32(_with_op(entry, op)), path, split)
    for ops, mixes in ((_FP32_OPS, _OP_MIXES), (_MINMAX_OPS, _MINMAX_MIXES))
    for op in ops
    for entry, path, split in _MIXED_CASES
    if entry[0] in mixes
]
_FP32_TAIL_SHARDS = [
    _with_fp32(_with_op(entry, op))
    for op in _FP32_OPS
    for entry in _SMALL_SHARDS
    if entry[0] in ("block_6", "height1", "height_5", "height_67")
]
_FP32_ACT_CASES = [
    (_with_act(_with_fp32(_with_op(entry, op)), act), path, split)
    for op in ("add", "multiply")
    for act in ("lhs", "rhs", "relu")
    for entry, path, split in _MIXED_CASES
    if entry[0] in _ACT_MIXES
]
_FP32_CONFIGS = {name: _MIXED_CONFIGS[name] for name in ("R1C1W1", "rule-n1", "rule")}
# The configurations that have tail rings: at C = 1 every shard divides, and R4C4W2-n1 builds rule-n1's program. At the
# rule, height_67 runs eight full batches of 2 in each compute thread before its tail block.
_FP32_TAIL_CONFIGS = {name: _BORROWED_CONFIGS_C2[name] for name in ("rule-n1", "R1C2W1-n1", "rule")}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_FP32_CONFIGS, _FP32_CASES))
def test_native_fp32_ops_match_the_prediction(name, knobs):
    """fp32 add, subtract, multiply and divide must run native in every kind of mix, and maximum and minimum in two of
    them, and give the predicted output.

    The oracle is torch's fp32 result, within _ULP. A batch larger than a
    32-bit DST section holds overwrites the section the packer reads.
    """
    p = _run_shard_arm([case[0] for case in _FP32_CASES], timeout=1800, knobs=knobs)
    _check_arm(p, f"fp32 ops, {name}", expect_wrong=_expect_wrong(_FP32_CASES, knobs))


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_FP32_TAIL_CONFIGS.items()), ids=list(_FP32_TAIL_CONFIGS))
def test_native_fp32_on_the_tail_rings_match_the_oracle(name, knobs):
    """fp32 ops must stay native and match the fp32 oracle where a shard's last tiles go through the tail rings."""
    p = _run_shard_arm(_FP32_TAIL_SHARDS, timeout=900, knobs=knobs)
    _check_arm(p, f"fp32 ops on the tail rings, {name}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", _config_params(_ACT_CONFIGS, _FP32_ACT_CASES))
def test_native_fp32_activations_match_the_prediction(name, knobs):
    """Activations on fp32 operands must run native and give the predicted output."""
    p = _run_shard_arm([case[0] for case in _FP32_ACT_CASES], timeout=1800, knobs=knobs)
    _check_arm(p, f"fp32 activations, {name}", expect_wrong=_expect_wrong(_FP32_ACT_CASES, knobs))


# Broadcast on the native path. Each operand has a mode, FULL, ROW, COL, SCALAR or VALUE (the values of A_MODE and
# B_MODE, kernels_qsr/common/operand_walk.hpp), and an outer-dim broadcast flag. Every case names the modes that its
# compute kernel must be built with. It names its walk too: one walk, or one per compute-thread count. Its output
# must equal the oracle exactly. The rule batches the FPU kernel at 8 above ring stride 1 too, and every compute batch
# is exact, because llk_unpack_AB steps a batch by the ring stride, so no case predicts wrong tiles. Beside a broadcast
# operand the rule runs R = C = 4; R1C4W1 sets one reader thread on four tile counters, which a held page's change and
# a VALUE ring's entries must survive.
_MODE = {"FULL": 0, "ROW": 1, "COL": 2, "SCALAR": 3, "VALUE": 4}
_BCAST_CONFIGS = {"rule": {}, "rule-n1": _COMPUTE_BATCH_1, "R1C1W1": _threads(1, 1, 1), "R1C4W1": _threads(1, 4, 1)}
# The held, mixed and filled tests also run R2C4W2: each of two reader threads owns two tile counters of the input
# rings. At R = C and at R = 1, which the four configurations above hold, every pairing of a counter agrees.
_PAIRING_CONFIGS = {**_BCAST_CONFIGS, "R2C4W2": _threads(2, 4, 2)}
# The held test also runs R1C4W1 at DM batch 1: the reader's dm_batch == 1 loop over four tile counters, with rings of
# two entries. No other configuration of a broadcast test runs that loop.
_HELD_CONFIGS = {**_PAIRING_CONFIGS, "R1C4W1-per-tile": {**_threads(1, 4, 1), **_PER_TILE}}


def _modes(a="FULL", b="FULL", a_outer=False, b_outer=False):
    """The [A_MODE, B_MODE, A_OUTER_BCAST, B_OUTER_BCAST] that the compute kernel of a case is built with."""
    return [_MODE[a], _MODE[b], int(a_outer), int(b_outer)]


def _walk(a=0, b=0, out=0, pads=0):
    """The walk of a case, as dataflow_walk in _SHARD_ARM_SRC reads it: 1 for each operand that its program borrows
    from L1, and 1 where its reader skips pad slots."""
    return {"a": a, "b": b, "out": out, "pads": pads}


# A broadcast operand is never borrowed. So b is 0 in the walks below, except _B_ANCHORED_WALK, where a is the
# broadcast operand and an anchor borrows b and the output.
_NOC_WALK = _walk()  # every operand moves over the NoC
_ANCHORED_WALK = _walk(a=1, out=1)  # an anchor borrows a and the output; b moves in the anchor's tile order
_PADDED_WALK = _walk(a=1, out=1, pads=1)  # the anchor has pad slots, which the reader skips
_B_ANCHORED_WALK = _walk(b=1, out=1)  # an anchor borrows b and the output; a moves in the anchor's tile order
# A tensor-scalar program binds no b tensor, which dataflow_walk reads as a borrowed b.
_SCALAR_NOC_WALK = _walk(b=1)
_SCALAR_ANCHORED_WALK = _walk(a=1, b=1, out=1)
_SCALAR_PADDED_WALK = _walk(a=1, b=1, out=1, pads=1)
# In L1 the bank walk gives a cluster 2 tiles of _OUTER_SHAPE, which 4 compute threads do not divide: these cases take
# the NoC path at C = 4 and the slice anchor at C = 1, so they name a walk per compute-thread count ("walks"), and
# _run_shard_arm passes the arm the walk of its configuration. The anchor's walk has pad slots: 60 tiles on 32 banks
# leave 4 banks a page short. The VALUE and tensor-scalar L1 cases do the same. The held L1 cases do not: a held operand
# refuses an anchor with pad slots, so they take the NoC path in every configuration.
_L1_WALKS = {4: _NOC_WALK, 1: _PADDED_WALK}
_L1_SCALAR_WALKS = {4: _SCALAR_NOC_WALK, 1: _SCALAR_PADDED_WALK}


def _bcast(name, a_shape, b_shape, modes, a=_IDRAM, b=_IDRAM, out=_IDRAM, **opts):
    """A _SHARD_ARM_SRC entry for a broadcast: a, b and the output each in their own placement, the output in the
    shape of a and b broadcast."""
    shape = list(torch.broadcast_shapes(tuple(a_shape), tuple(b_shape)))
    return (
        name,
        *a,
        shape,
        {"a_shape": list(a_shape), "b_shape": list(b_shape), "b": b, "out": out, "modes": modes, **opts},
    )


# Outer-dim broadcast: FULL operands with a unit outer dim. Wt = 5 is not a multiple of 4 and Ht = 2; a unit outer dim
# on a, on b, and on both. On the NoC path in DRAM; in L1, on the NoC path at C = 4 and with the slice anchor at C = 1;
# beside a borrowed a and output in the shard walk (w = 4 < Wt = 32) and in the bank walk; with SQUARE on the broadcast
# operand. In outer_b_same_config, b has the anchor's memory config but a broadcast shape, so its shards hold other
# tiles: the anchor borrows a and the output, and b moves. outer_b_rank7 broadcasts dim -6 of a rank-7 output whose
# dim -7 is 2: the walk's digit for dim -6.
# outer_b_wide_shard puts a and the output in block shards 3 tiles wider than the tensor, on the 4 clusters of a
# sub-grid. The cursor's step across a shard row's edge needs w <= Wt, so no anchor may take this program. outer_b_rank2
# has a b of lower rank. outer_rank6 has rank 6, D = 2 and dim -6 = 3: a broadcasts dim -6, and b broadcasts D and C.
# outer_b_uneven_shard borrows a and the output in shards over 14 x 60 tiles that leave pad rows and columns, beside a b
# that moves. Together, outer_b_uneven_shard and row_b_uneven_shard prove that the mapped pad path compiles and runs
# and skips no valid tile. Beside a broadcast b, a read of a pad slot stays in range, so a missing skip would not show.
_OUTER_SHAPE = [2, 3, 64, 160]
# H = 50 and W = 70 are not multiples of 32: the last tile row and tile column of each (N, C) slab are partial. A ROW
# operand reads row 0 of its tile and a COL operand column 0, and the output keeps the rows and columns in the tensor.
_PARTIAL_SHAPE = [2, 3, 50, 70]
_B32_WALK = ("block", [4 * 32, 4 * 32], (0, 0, 7, 3))  # on [2, 1, 256, 1024]: 32 shards of 4x4 tiles
_H32_4 = ("height", [4 * 32, 32], (0, 0, 7, 3))  # on [2, 1, 2048, 32]: 32 shards of 4 tiles; b's 16 shards
_BLOCK_WIDE = ("block", [3 * 32, 4 * 32], (0, 0, 0, 3))  # on [2, 3, 64, 32]: 4 shards of 3x4 tiles, 1 tile wide
_B32_W8 = ("block", [4 * 32, 8 * 32], (0, 0, 7, 3))  # on [2, 1, 224, 1920]: 32 shards, pad rows and columns
_OUTER = [
    _bcast("outer_b", _OUTER_SHAPE, [1, 3, 64, 160], _modes(b_outer=True), walk=_NOC_WALK),
    _bcast("outer_b_partial", _PARTIAL_SHAPE, [1, 3, 50, 70], _modes(b_outer=True), walk=_NOC_WALK),
    _bcast("outer_a", [1, 3, 64, 160], _OUTER_SHAPE, _modes(a_outer=True), op="subtract", walk=_NOC_WALK),
    _bcast(
        "outer_both",
        [2, 1, 64, 160],
        [1, 3, 64, 160],
        _modes(a_outer=True, b_outer=True),
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast(
        "outer_b_L1",
        _OUTER_SHAPE,
        [1, 3, 64, 160],
        _modes(b_outer=True),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="divide",
        walks=_L1_WALKS,
    ),
    _bcast(
        "outer_b_shard_walk",
        [2, 1, 256, 1024],
        [1, 1, 256, 1024],
        _modes(b_outer=True),
        a=_B32_WALK,
        out=_B32_WALK,
        walk=_ANCHORED_WALK,
    ),
    _bcast(
        "outer_b_bank_walk",
        [2, 1, 64, 1024],
        [1, 1, 64, 1024],
        _modes(b_outer=True),
        a=_IL1,
        out=_IL1,
        walk=_ANCHORED_WALK,
    ),
    _bcast("outer_b_act", _OUTER_SHAPE, [1, 3, 64, 160], _modes(b_outer=True), act="rhs", walk=_NOC_WALK),
    _bcast(
        "outer_b_same_config",
        [2, 1, 2048, 32],
        [1, 1, 2048, 32],
        _modes(b_outer=True),
        a=_H32_4,
        b=_H32_4,
        out=_H32_4,
        walk=_ANCHORED_WALK,
    ),
    _bcast("outer_b_rank7", [2, 3, 1, 1, 2, 64, 64], [2, 1, 1, 1, 2, 64, 64], _modes(b_outer=True), walk=_NOC_WALK),
    _bcast(
        "outer_b_wide_shard",
        [2, 3, 64, 32],
        [2, 1, 64, 32],
        _modes(b_outer=True),
        a=_BLOCK_WIDE,
        out=_BLOCK_WIDE,
        grid=(0, 0, 0, 3),
        walk=_NOC_WALK,
    ),
    _bcast("outer_b_rank2", _OUTER_SHAPE, [64, 160], _modes(b_outer=True), walk=_NOC_WALK),
    _bcast(
        "outer_rank6", [1, 2, 1, 2, 64, 64], [3, 1, 1, 1, 64, 64], _modes(a_outer=True, b_outer=True), walk=_NOC_WALK
    ),
    _bcast(
        "outer_b_uneven_shard/multiply",
        [2, 1, 7 * 32, 60 * 32],
        [1, 1, 7 * 32, 60 * 32],
        _modes(b_outer=True),
        a=_B32_W8,
        out=_B32_W8,
        op="multiply",
        walk=_PADDED_WALK,
    ),  # w = 8: at C = 4 the step crosses a shard-row edge every 2 steps
    # The mirror of outer_b_shard_walk: an outer-dim a beside a borrowed b, so the anchor takes b's shards and the
    # output's.
    _bcast(
        "outer_a_shard_walk",
        [1, 1, 256, 1024],
        [2, 1, 256, 1024],
        _modes(a_outer=True),
        b=_B32_WALK,
        out=_B32_WALK,
        op="subtract",
        walk=_B_ANCHORED_WALK,
    ),
    # Partial tiles in L1: 36 tiles on 32 banks, so the slice anchor at C = 1 has pad slots beside partial tiles.
    _bcast(
        "outer_b_partial_L1",
        _PARTIAL_SHAPE,
        [1, 3, 50, 70],
        _modes(b_outer=True),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        walks=_L1_WALKS,
    ),
    # 64 tiles per bank: at the rule each tile counter of the bank walk runs 2 DM batches of 8.
    _bcast(
        "outer_b_L1_big",
        [2, 1, 1024, 1024],
        [1, 1, 1024, 1024],
        _modes(b_outer=True),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        walk=_ANCHORED_WALK,
    ),
    # A b that moves from a block shard in L1, and from a DRAM width or block shard.
    _bcast(
        "outer_b_block_shard",
        [2, 1, 128, 256],
        [1, 1, 128, 256],
        _modes(b_outer=True),
        b=("block", [2 * 32, 2 * 32], (0, 0, 3, 1)),
        walk=_NOC_WALK,
    ),
    _bcast(
        "outer_b_dram_width",
        [2, 1, 128, 512],
        [1, 1, 128, 512],
        _modes(b_outer=True),
        b=("dram_width", [4 * 32, 8 * 32], None),
        walk=_NOC_WALK,
    ),
    _bcast(
        "outer_b_dram_block",
        [2, 1, 128, 256],
        [1, 1, 128, 256],
        _modes(b_outer=True),
        b=("dram_block", [4 * 32, 4 * 32], None),
        walk=_NOC_WALK,
    ),
    # With this case, add, subtract, multiply, fast multiply and divide each run beside an outer-dim operand.
    _bcast(
        "outer_b/multiply_fast", _OUTER_SHAPE, [1, 3, 64, 160], _modes(b_outer=True), op="multiply_fast", walk=_NOC_WALK
    ),
]
# fp32: all four ops run the SFPU kernel, in L1, at the rule's batch of 2.
_OUTER_FP32 = [
    _bcast(
        f"outer_b/fp32/{op}",
        _OUTER_SHAPE,
        [1, 3, 64, 160],
        _modes(b_outer=True),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op=op,
        dtype="float32",
        walks=_L1_WALKS,
    )
    for op in _FP32_OPS
] + [
    _bcast(
        "outer_both/fp32",
        [2, 1, 64, 160],
        [1, 3, 64, 160],
        _modes(a_outer=True, b_outer=True),
        dtype="float32",
        walk=_NOC_WALK,
    )
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BCAST_CONFIGS.items()), ids=list(_BCAST_CONFIGS))
def test_native_outer_broadcast_matches_the_oracle(name, knobs):
    """An operand with a unit outer dim must run native, read through its Map in every walk, and give the oracle's bits.

    A wrong stride or a cursor that drifts reads another tile and fails the exact comparison. A broadcast operand that
    the anchor borrowed for its memory config would read its own shards in place of the output's tiles.
    """
    p = _run_shard_arm(_OUTER + _OUTER_FP32, timeout=1800, knobs=knobs)
    _check_arm(p, f"outer-dim broadcast, {name}")


# A full-width height shard on 2 clusters. Beside a COL or SCALAR b, production borrows a and the output, and so does
# the native anchor: each cluster walks its 16 rows in order, and a Neo meets 3 or 4 tiles of each row.
_H2_14 = ("height", [16 * 32, 14 * 32], (0, 0, 1, 0))  # on [1, 1, 1024, 448]: 2 shards of 16 x 14 tiles

# ROW: a or b of one logical row. Its Map has no tile-row stride, so every tile of a column reads the same page, and
# each kernel expands it: the FPU kernel into a staging ring per compute batch, the SFPU kernel straight into the
# operand's DST slot. These cases run in bf16; the fp32 twins are in _FILLED. Add and subtract run the FPU kernel,
# multiply, divide, maximum and minimum the SFPU kernel. In L1 the bank walk gives a cluster at most 2 tiles of
# _OUTER_SHAPE.
# Production borrows no shard beside a ROW operand, so row_b_full_batches runs on 32 clusters, 14 tiles each: FPU
# add batches 8 at R1C1W1, and the SFPU kernel 4. SQUARE runs on the row tiles before the broadcast; a lone RELU
# on the result runs in the SFPU post chain, as the factory keeps PACK_RELU off beside a broadcast.
# row_b_uneven_shard has the pad rows and columns of 14 x 30 tiles in 4 x 4 shards. Multiply in fast mode runs
# ELWMUL, the one FPU op with several fidelity phases, beside a ROW operand and, in
# row_b_full_batches/multiply_fast, in batches of 8 at R1C1W1 through the staging ring.
# row_b/maximum runs maximum beside a ROW b. A and b differ in sign and size, so a swap with minimum fails it.
_ROW = [
    _bcast("row_b", _OUTER_SHAPE, [1, 3, 1, 160], _modes(b="ROW", b_outer=True), walk=_NOC_WALK),
    _bcast("row_b_partial", _PARTIAL_SHAPE, [1, 3, 1, 70], _modes(b="ROW", b_outer=True), walk=_NOC_WALK),
    _bcast("row_a", [1, 3, 1, 160], _OUTER_SHAPE, _modes(a="ROW", a_outer=True), op="subtract", walk=_NOC_WALK),
    _bcast(
        "row_a_act",
        [1, 3, 1, 160],
        _OUTER_SHAPE,
        _modes(a="ROW", a_outer=True),
        act="lhs",
        op="subtract",
        walk=_NOC_WALK,
    ),
    _bcast("row_b/multiply", _OUTER_SHAPE, [2, 3, 1, 160], _modes(b="ROW"), op="multiply", walk=_NOC_WALK),
    _bcast("row_a/divide", [2, 3, 1, 160], _OUTER_SHAPE, _modes(a="ROW"), op="divide", walk=_NOC_WALK),
    _bcast(
        "row_b_L1",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        walks=_L1_WALKS,
    ),
    _bcast(
        "row_b_L1/multiply",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="multiply",
        walks=_L1_WALKS,
    ),
    _bcast(
        "row_b_shard_walk",
        [2, 1, 256, 1024],
        [1, 1, 1, 1024],
        _modes(b="ROW", b_outer=True),
        a=_B32_WALK,
        out=_B32_WALK,
        walk=_ANCHORED_WALK,
    ),
    # Repeats row_b_shard_walk's spec while its tensors are alive: a cache hit that must rebind the borrowed shards.
    _bcast(
        "row_b_shard_walk_again",
        [2, 1, 256, 1024],
        [1, 1, 1, 1024],
        _modes(b="ROW", b_outer=True),
        a=_B32_WALK,
        out=_B32_WALK,
        walk=_ANCHORED_WALK,
    ),
    _bcast(
        "row_b_bank_walk",
        [2, 1, 64, 1024],
        [1, 1, 1, 1024],
        _modes(b="ROW", b_outer=True),
        a=_IL1,
        out=_IL1,
        op="multiply",
        walk=_ANCHORED_WALK,
    ),
    _bcast("row_b_act", _OUTER_SHAPE, [1, 3, 1, 160], _modes(b="ROW", b_outer=True), act="rhs", walk=_NOC_WALK),
    _bcast(
        "row_b_act/multiply",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        act="rhs",
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast("row_b/relu", _OUTER_SHAPE, [1, 3, 1, 160], _modes(b="ROW", b_outer=True), act="relu", walk=_NOC_WALK),
    _bcast(
        "row_b/relu/multiply",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        act="relu",
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_b_full_batches",
        [1, 1, 1024, 448],
        [1, 1, 1, 448],
        _modes(b="ROW"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_b_full_batches/multiply",
        [1, 1, 1024, 448],
        [1, 1, 1, 448],
        _modes(b="ROW"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_b_uneven_shard",
        [1, 1, 14 * 32, 30 * 32],
        [1, 1, 1, 30 * 32],
        _modes(b="ROW"),
        a=_B32,
        out=_B32,
        walk=_PADDED_WALK,
    ),
    _bcast(
        "row_b/multiply_fast",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        op="multiply_fast",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_b_full_batches/multiply_fast",
        [1, 1, 1024, 448],
        [1, 1, 1, 448],
        _modes(b="ROW"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        op="multiply_fast",
        walk=_NOC_WALK,
    ),
    _bcast("row_b/maximum", _OUTER_SHAPE, [2, 3, 1, 160], _modes(b="ROW"), op="maximum", walk=_NOC_WALK),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BCAST_CONFIGS.items()), ids=list(_BCAST_CONFIGS))
def test_native_row_broadcast_matches_the_oracle(name, knobs):
    """A ROW operand, on a or on b, must run native on both kernels and give the oracle's bits.

    An expansion that missed a tile, a staging ring read at the wrong index, or an init left over from the expansion
    gives the binary op another row, and fails the exact comparison.
    """
    p = _run_shard_arm(_ROW, timeout=1800, knobs=knobs)
    _check_arm(p, f"row broadcast, {name}")


# COL and SCALAR: a held operand. The reader reads its page only where the page changed, and every other entry of its
# ring is a credit only; the compute expands the page once into its held ring and reads held entry 0 until the next
# change. COL changes on each tile row, SCALAR with outer dims above 1 on each (N, C) slab. A compute batch ends at the
# next multiple of the batch size, as in the same-shape loop, or earlier at a change. The L1 cases of _OUTER_SHAPE take
# the NoC path in every configuration: 60 pages leave short banks, and a held operand refuses an anchor with pad slots.
# A cluster gets at most 2 tiles there. The col_b_split cases hold a and the output in _H2_14 shards, where a Neo meets
# 3 or 4 tiles of each row: the SFPU kernel's batches of 4, and the FPU kernel's of 8 at R1C1W1, end early at row
# changes, and a batch that crossed a multiple of the batch size would cross the end of a ring. col_b_rows/multiply
# gives the same early ends on the NoC path, with 4 rows of 14 tiles on each cluster. col_b_split_act chains SQUARE on
# a, whose post ring holds one batch per Neo. SQUARE on the held operand runs once per change, in the expansion. Beside
# a height-sharded a and output, production borrows a and the output, and so does the native anchor. An uneven shard
# beside a held operand takes no anchor: everything moves over the NoC. With one output tile per cluster, three Neos
# per cluster hold nothing. These cases run in bf16; the fp32 twins are in _FILLED. col_b/minimum runs minimum on the
# SFPU kernel beside a held COL b.
_H8 = ("height", [4 * 32, 4 * 32], (0, 0, 7, 0))  # on [2, 1, 512, 128]: 8 shards of 4x4 tiles, Wt = 4
_DH_COL = ("dram_height", [3 * 64, 32], None)  # on [2, 3, 64, 1]: 2 shards of 6 tiles, one per DRAM bank
_HELD = [
    _bcast("col_b", _OUTER_SHAPE, [1, 3, 64, 1], _modes(b="COL", b_outer=True), walk=_NOC_WALK),
    _bcast("col_b_partial", _PARTIAL_SHAPE, [1, 3, 50, 1], _modes(b="COL", b_outer=True), walk=_NOC_WALK),
    # b is a DRAM height shard beside an interleaved a: the held operand's pages come through the sharded accessor.
    _bcast("col_b_dram_height", _OUTER_SHAPE, [2, 3, 64, 1], _modes(b="COL"), b=_DH_COL, walk=_NOC_WALK),
    _bcast("col_a", [1, 3, 64, 1], _OUTER_SHAPE, _modes(a="COL", a_outer=True), op="subtract", walk=_NOC_WALK),
    _bcast("col_b_L1", _OUTER_SHAPE, [2, 3, 64, 1], _modes(b="COL"), a=_IL1, b=_IL1, out=_IL1, walk=_NOC_WALK),
    _bcast(
        "col_b_L1/multiply",
        _OUTER_SHAPE,
        [2, 3, 64, 1],
        _modes(b="COL"),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast("scalar_b", _OUTER_SHAPE, [2, 3, 1, 1], _modes(b="SCALAR"), walk=_NOC_WALK),
    _bcast(
        "scalar_a/divide", [2, 1, 1, 1], _OUTER_SHAPE, _modes(a="SCALAR", a_outer=True), op="divide", walk=_NOC_WALK
    ),
    _bcast(
        "scalar_b_L1/multiply",
        _OUTER_SHAPE,
        [2, 3, 1, 1],
        _modes(b="SCALAR"),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast(
        "col_b_shard_walk",
        [2, 1, 256, 1024],
        [1, 1, 256, 1],
        _modes(b="COL", b_outer=True),
        a=_B32_WALK,
        out=_B32_WALK,
        walk=_ANCHORED_WALK,
    ),
    _bcast(
        "col_b_bank_walk",
        [2, 1, 64, 1024],
        [2, 1, 64, 1],
        _modes(b="COL"),
        a=_IL1,
        out=_IL1,
        op="multiply",
        walk=_ANCHORED_WALK,
    ),
    _bcast("col_b_act", _OUTER_SHAPE, [1, 3, 64, 1], _modes(b="COL", b_outer=True), act="rhs", walk=_NOC_WALK),
    _bcast(
        "col_b_act/multiply",
        _OUTER_SHAPE,
        [1, 3, 64, 1],
        _modes(b="COL", b_outer=True),
        act="rhs",
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast(
        "col_b_height_borrowed", [2, 1, 512, 128], [2, 1, 512, 1], _modes(b="COL"), a=_H8, out=_H8, walk=_ANCHORED_WALK
    ),
    _bcast(
        "col_b_uneven_shard",
        [1, 1, 14 * 32, 30 * 32],
        [1, 1, 14 * 32, 1],
        _modes(b="COL"),
        a=_B32,
        out=_B32,
        walk=_NOC_WALK,
    ),
    _bcast("col_b_idle_neos", [1, 1, 32, 64], [1, 1, 32, 1], _modes(b="COL"), walk=_NOC_WALK),
    _bcast(
        "col_b_split",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        walk=_ANCHORED_WALK,
    ),
    # Repeats col_b_split's spec while its tensors are alive: a cache hit that must rebind the shards and b.
    _bcast(
        "col_b_split_again",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        walk=_ANCHORED_WALK,
    ),
    _bcast(
        "col_b_split/multiply",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        op="multiply",
        walk=_ANCHORED_WALK,
    ),
    _bcast(
        "col_b_split_act/multiply",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        op="multiply",
        act="lhs",
        walk=_ANCHORED_WALK,
    ),
    _bcast("col_b_rows/multiply", [1, 1, 4096, 448], [1, 1, 4096, 1], _modes(b="COL"), op="multiply", walk=_NOC_WALK),
    _bcast(
        "col_b_split/multiply_fast",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        op="multiply_fast",
        walk=_ANCHORED_WALK,
    ),
    _bcast(
        "scalar_a_act",
        [2, 1, 1, 1],
        _OUTER_SHAPE,
        _modes(a="SCALAR", a_outer=True),
        op="subtract",
        act="lhs",
        walk=_NOC_WALK,
    ),
    _bcast(
        "scalar_a_act/multiply",
        [2, 1, 1, 1],
        _OUTER_SHAPE,
        _modes(a="SCALAR", a_outer=True),
        op="multiply",
        act="lhs",
        walk=_NOC_WALK,
    ),
    _bcast("col_b/relu", _OUTER_SHAPE, [1, 3, 64, 1], _modes(b="COL", b_outer=True), act="relu", walk=_NOC_WALK),
    _bcast(
        "col_b/relu/multiply",
        _OUTER_SHAPE,
        [1, 3, 64, 1],
        _modes(b="COL", b_outer=True),
        act="relu",
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast("col_b/minimum", _OUTER_SHAPE, [2, 3, 64, 1], _modes(b="COL"), op="minimum", walk=_NOC_WALK),
    # The mirror of col_b_shard_walk: a held COL a beside a borrowed b.
    _bcast(
        "col_a_shard_walk",
        [1, 1, 256, 1],
        [2, 1, 256, 1024],
        _modes(a="COL", a_outer=True),
        b=_B32_WALK,
        out=_B32_WALK,
        op="subtract",
        walk=_B_ANCHORED_WALK,
    ),
    # Partial tiles beside a held SCALAR b.
    _bcast("scalar_b_partial", _PARTIAL_SHAPE, [2, 3, 1, 1], _modes(b="SCALAR"), walk=_NOC_WALK),
    # With these two cases, add, subtract, multiply, fast multiply and divide each run beside COL and SCALAR.
    _bcast("col_b/divide", _OUTER_SHAPE, [2, 3, 64, 1], _modes(b="COL"), op="divide", walk=_NOC_WALK),
    _bcast(
        "scalar_b/multiply_fast", _OUTER_SHAPE, [2, 3, 1, 1], _modes(b="SCALAR"), op="multiply_fast", walk=_NOC_WALK
    ),
]

# VALUE: a tensor whose every dim is 1 is one value for the whole op. The reader reads its page 0 once per tile counter
# and fills the entry from the first element; each compute thread waits for its entry once and reads it for every
# tile. No unary_bcast, so bf16 and fp32. A rank-2 [1, 1] counts too. Beside a borrowed a, no operand is read per tile.
# With one output tile per cluster, three Neos per cluster still take their entry.
_VALUE = [
    _bcast("value_b", _OUTER_SHAPE, [1, 1, 1, 1], _modes(b="VALUE"), walk=_NOC_WALK),
    _bcast("value_a", [1, 1, 1, 1], _OUTER_SHAPE, _modes(a="VALUE"), op="subtract", walk=_NOC_WALK),
    _bcast("value_b_rank2/multiply", _OUTER_SHAPE, [1, 1], _modes(b="VALUE"), op="multiply", walk=_NOC_WALK),
    _bcast(
        "value_b_L1/divide",
        _OUTER_SHAPE,
        [1, 1, 1, 1],
        _modes(b="VALUE"),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="divide",
        walks=_L1_WALKS,
    ),
    _bcast("value_b_act", _OUTER_SHAPE, [1, 1, 1, 1], _modes(b="VALUE"), act="rhs", walk=_NOC_WALK),
    _bcast(
        "value_b_borrowed_a",
        [2, 1, 2048, 32],
        [1, 1, 1, 1],
        _modes(b="VALUE"),
        a=_H32_4,
        out=_H32_4,
        walk=_ANCHORED_WALK,
    ),
    # Repeats value_b_borrowed_a's spec while its tensors are alive: a cache hit that must rebind the shards and page 0.
    _bcast(
        "value_b_borrowed_a_again",
        [2, 1, 2048, 32],
        [1, 1, 1, 1],
        _modes(b="VALUE"),
        a=_H32_4,
        out=_H32_4,
        walk=_ANCHORED_WALK,
    ),
    _bcast("value_b_one_tile", [1, 1, 32, 32], [1, 1, 1, 1], _modes(b="VALUE"), walk=_NOC_WALK),
    _bcast("value_b/multiply_fast", _OUTER_SHAPE, [1, 1, 1, 1], _modes(b="VALUE"), op="multiply_fast", walk=_NOC_WALK),
    # Partial tiles beside a VALUE b, and a RELU on the result beside it, on both kernels.
    _bcast("value_b_partial", _PARTIAL_SHAPE, [1, 1, 1, 1], _modes(b="VALUE"), walk=_NOC_WALK),
    _bcast("value_b/relu", _OUTER_SHAPE, [1, 1, 1, 1], _modes(b="VALUE"), act="relu", walk=_NOC_WALK),
    _bcast(
        "value_b/relu/multiply",
        _OUTER_SHAPE,
        [1, 1, 1, 1],
        _modes(b="VALUE"),
        act="relu",
        op="multiply",
        walk=_NOC_WALK,
    ),
]
_VALUE_FP32 = [
    _bcast(
        f"value_b/fp32/{op}",
        _OUTER_SHAPE,
        [1, 1, 1, 1],
        _modes(b="VALUE"),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op=op,
        dtype="float32",
        walks=_L1_WALKS,
    )
    for op in _FP32_OPS
] + [
    _bcast(
        "value_a/fp32", [1, 1, 1, 1], _OUTER_SHAPE, _modes(a="VALUE"), op="subtract", dtype="float32", walk=_NOC_WALK
    )
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_HELD_CONFIGS.items()), ids=list(_HELD_CONFIGS))
def test_native_held_broadcast_matches_the_oracle(name, knobs):
    """A COL or SCALAR operand must run native on both kernels and give the oracle's bits.

    A read skipped where the page changed, a held entry kept across a change, or a batch that crosses a change gives
    the binary op another row or slab, and fails the exact comparison. A pad slot beside a held operand would hide a
    change; the uneven shard must take the NoC path and stay exact.
    """
    p = _run_shard_arm(_HELD, timeout=1800, knobs=knobs)
    _check_arm(p, f"held broadcast, {name}")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BCAST_CONFIGS.items()), ids=list(_BCAST_CONFIGS))
def test_native_value_broadcast_matches_the_oracle(name, knobs):
    """A tensor whose every dim is 1 must run native as one value, in bf16 and fp32, and give the oracle's bits.

    A fill that the compute cannot see, an entry popped early, or a Neo with no tiles that skips its entry gives
    stale data or hangs.
    """
    p = _run_shard_arm(_VALUE + _VALUE_FP32, timeout=1800, knobs=knobs)
    _check_arm(p, f"value broadcast, {name}")


# Mixed broadcast: one operand has one row and the other has one column. In ROW_A_COL_B the last two dims are [1, W] on
# a and [H, 1] on b; ROW_B_COL_A swaps them. The op combines each row value with each column value, which is an outer
# sum only for add. The ROW operand runs as ROW does and the COL operand is held, so a mix needs no code of its own.
# These cases run in bf16; the fp32 twins are in _FILLED. Add, subtract and fast multiply run the FPU kernel, and
# multiply, divide, maximum and minimum run the SFPU kernel. Only ROW_A_COL_B runs in L1 and beside a sharded output;
# ROW_B_COL_A runs in DRAM only. Three DRAM cases, row_a_col_b, row_b_col_a/subtract and row_a_col_b_partial,
# broadcast outer dims on both sides, and the others do not. In row_a_col_b_split the output is sharded on 2 clusters.
# Production does not borrow it beside a ROW operand, so the native path takes no anchor and walks 15 tiles per
# cluster, 2.5 rows, over 32 clusters.
# The case has two twins: row_a_col_b_split/multiply_fast runs ELWMUL, the one FPU op with several fidelity phases, and
# row_a_col_b_split/multiply runs the SFPU kernel. Across the three cases, the FPU kernel's batches of 8 at R1C1W1 and
# the SFPU kernel's batches of 4 end early at COL changes. On the FPU kernel, a batch that crossed a multiple of 8 would
# cross the end of the staging ring. row_a_col_b/maximum runs maximum beside a ROW a and a COL b.
_H2_6 = ("height", [40 * 32, 6 * 32], (0, 0, 1, 0))  # on [1, 1, 2560, 192]: 2 shards of 40 x 6 tiles
_MIXED_BCAST = [
    _bcast(
        "row_a_col_b",
        [2, 1, 1, 160],
        [1, 3, 64, 1],
        _modes(a="ROW", b="COL", a_outer=True, b_outer=True),
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_b_col_a/subtract",
        [1, 3, 64, 1],
        [2, 1, 1, 160],
        _modes(a="COL", b="ROW", a_outer=True, b_outer=True),
        op="subtract",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_a_col_b_L1/multiply",
        [2, 3, 1, 160],
        [2, 3, 64, 1],
        _modes(a="ROW", b="COL"),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast("row_b_col_a/divide", [2, 3, 64, 1], [2, 3, 1, 160], _modes(a="COL", b="ROW"), op="divide", walk=_NOC_WALK),
    _bcast("row_a_col_b_act", [2, 3, 1, 160], [2, 3, 64, 1], _modes(a="ROW", b="COL"), act="both", walk=_NOC_WALK),
    _bcast(
        "row_a_col_b_split",
        [1, 1, 1, 192],
        [1, 1, 2560, 1],
        _modes(a="ROW", b="COL"),
        a=_IL1,
        b=_IL1,
        out=_H2_6,
        walk=_NOC_WALK,
    ),
    # Repeats row_a_col_b_split's spec while its tensors are alive: a cache hit that must rebind the sharded output.
    _bcast(
        "row_a_col_b_split_again",
        [1, 1, 1, 192],
        [1, 1, 2560, 1],
        _modes(a="ROW", b="COL"),
        a=_IL1,
        b=_IL1,
        out=_H2_6,
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_a_col_b_split/multiply_fast",
        [1, 1, 1, 192],
        [1, 1, 2560, 1],
        _modes(a="ROW", b="COL"),
        a=_IL1,
        b=_IL1,
        out=_H2_6,
        op="multiply_fast",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_a_col_b_split/multiply",
        [1, 1, 1, 192],
        [1, 1, 2560, 1],
        _modes(a="ROW", b="COL"),
        a=_IL1,
        b=_IL1,
        out=_H2_6,
        op="multiply",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_a_col_b/maximum", [2, 3, 1, 160], [2, 3, 64, 1], _modes(a="ROW", b="COL"), op="maximum", walk=_NOC_WALK
    ),
    # Partial tiles beside a ROW a and a COL b.
    _bcast(
        "row_a_col_b_partial",
        [2, 1, 1, 70],
        [1, 3, 50, 1],
        _modes(a="ROW", b="COL", a_outer=True, b_outer=True),
        walk=_NOC_WALK,
    ),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_PAIRING_CONFIGS.items()), ids=list(_PAIRING_CONFIGS))
def test_native_mixed_broadcast_matches_the_oracle(name, knobs):
    """Both mixes must run native on both kernels, with a ROW operand beside a held one, and give the oracle's bits."""
    p = _run_shard_arm(_MIXED_BCAST, timeout=1800, knobs=knobs)
    _check_arm(p, f"mixed broadcast, {name}")


def _scalar(name, shape, scalar, a=_IDRAM, out=_IDRAM, **opts):
    """A _SHARD_ARM_SRC entry for tensor-scalar: a and the output in their placements, b the Python float `scalar`."""
    return (name, *a, list(shape), {"scalar": scalar, "out": out, "modes": _modes(b="VALUE"), **opts})


# Tensor-scalar: the scalar is VALUE, which the reader fills from the packed scalar, once per tile counter. bf16 and
# fp32; 0.1 is not exact in bf16, so its golden takes the host's rounding. Beside a borrowed a no operand is read per
# tile; with one output tile per cluster three Neos take only their entry; SQUARE on a runs per tile.
# scalar_borrowed_a_2_shards takes its 2-shard anchor only because production, with no b, borrows those shards too.
_SCALAR_OP = (
    [
        _scalar("scalar/add", _OUTER_SHAPE, 3.0, walk=_SCALAR_NOC_WALK),
        _scalar("scalar/subtract", _OUTER_SHAPE, 0.1, op="subtract", walk=_SCALAR_NOC_WALK),
        _scalar("scalar/multiply", _OUTER_SHAPE, -1.5, op="multiply", walk=_SCALAR_NOC_WALK),
        _scalar("scalar/divide", _OUTER_SHAPE, -0.75, op="divide", walk=_SCALAR_NOC_WALK),
        _scalar("scalar_L1/multiply", _OUTER_SHAPE, 2.5, a=_IL1, out=_IL1, op="multiply", walks=_L1_SCALAR_WALKS),
        _scalar("scalar_borrowed_a", [2, 1, 2048, 32], 2.5, a=_H32_4, out=_H32_4, walk=_SCALAR_ANCHORED_WALK),
        _scalar("scalar_one_tile", [1, 1, 32, 32], 3.5, walk=_SCALAR_NOC_WALK),
        _scalar("scalar_lhs_act", _OUTER_SHAPE, 3.0, act="lhs", walk=_SCALAR_NOC_WALK),
        # Partial tiles, and a RELU or a SQUARE on the result.
        _scalar("scalar_partial", _PARTIAL_SHAPE, 3.0, walk=_SCALAR_NOC_WALK),
        _scalar("scalar/relu", _OUTER_SHAPE, -1.5, act="relu", walk=_SCALAR_NOC_WALK),
        _scalar("scalar/post", _OUTER_SHAPE, 0.5, act="post", walk=_SCALAR_NOC_WALK),
        # Special scalars: zero, minus zero, inf, minus inf, NaN and a value whose products overflow, and an fp32 scalar
        # that bf16 cannot hold. A NaN result matches a NaN, and an inf matches an inf of the same sign.
        _scalar("scalar_zero/divide", _OUTER_SHAPE, 0.0, op="divide", walk=_SCALAR_NOC_WALK),
        _scalar("scalar_neg_zero/divide", _OUTER_SHAPE, -0.0, op="divide", walk=_SCALAR_NOC_WALK),
        _scalar("scalar_inf/add", _OUTER_SHAPE, math.inf, walk=_SCALAR_NOC_WALK),
        _scalar("scalar_neg_inf/multiply", _OUTER_SHAPE, -math.inf, op="multiply", walk=_SCALAR_NOC_WALK),
        _scalar("scalar_nan/subtract", _OUTER_SHAPE, math.nan, op="subtract", walk=_SCALAR_NOC_WALK),
        _scalar("scalar_huge/multiply", _OUTER_SHAPE, 3.0e38, op="multiply", walk=_SCALAR_NOC_WALK),
        _scalar(
            "scalar_inexact/fp32/multiply", _OUTER_SHAPE, 0.1, op="multiply", dtype="float32", walk=_SCALAR_NOC_WALK
        ),
        _scalar(
            "scalar_inf/fp32/subtract", _OUTER_SHAPE, math.inf, op="subtract", dtype="float32", walk=_SCALAR_NOC_WALK
        ),
        _scalar("scalar_nan/fp32/divide", _OUTER_SHAPE, math.nan, op="divide", dtype="float32", walk=_SCALAR_NOC_WALK),
    ]
    + [
        _scalar(
            f"scalar/fp32/{op}", _OUTER_SHAPE, -2.5, a=_IL1, out=_IL1, op=op, dtype="float32", walks=_L1_SCALAR_WALKS
        )
        for op in _FP32_OPS
    ]
    + [
        _scalar("scalar/multiply_fast", _OUTER_SHAPE, -1.5, op="multiply_fast", walk=_SCALAR_NOC_WALK),
        _scalar("scalar_borrowed_a_2_shards", [1, 1, 1024, 448], 2.5, a=_H2_14, out=_H2_14, walk=_SCALAR_ANCHORED_WALK),
        # Repeats scalar_borrowed_a_2_shards' spec while its tensors are alive: a cache hit that must rebind the shards.
        _scalar(
            "scalar_borrowed_a_2_shards_again",
            [1, 1, 1024, 448],
            2.5,
            a=_H2_14,
            out=_H2_14,
            walk=_SCALAR_ANCHORED_WALK,
        ),
    ]
)


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_BCAST_CONFIGS.items()), ids=list(_BCAST_CONFIGS))
def test_native_tensor_scalar_matches_the_oracle(name, knobs):
    """Tensor-scalar must run native, in bf16 and fp32, with the reader's fill, and give the oracle's bits."""
    p = _run_shard_arm(_SCALAR_OP, timeout=1800, knobs=knobs)
    _check_arm(p, f"tensor-scalar, {name}")


# fp32 ROW, COL, SCALAR and mixed: unary_bcast takes no 32-bit operand on Quasar, so the reader expands the tile in
# software and the SFPU kernel, at a batch of 2, copies it. col_b_split and the _full_batches and _slabs cases have a
# fill at entry 1 of a batch, so a fill must step one ring stride per entry: more than one entry where C >= 2.
_FILLED = [
    _bcast(
        f"row_b/fp32/{op}",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        op=op,
        dtype="float32",
        walk=_NOC_WALK,
    )
    for op in _FP32_OPS
] + [
    _bcast("row_a/fp32", [2, 3, 1, 160], _OUTER_SHAPE, _modes(a="ROW"), op="subtract", dtype="float32", walk=_NOC_WALK),
    _bcast("col_b/fp32", _OUTER_SHAPE, [2, 3, 64, 1], _modes(b="COL"), op="multiply", dtype="float32", walk=_NOC_WALK),
    _bcast(
        "col_a_L1/fp32",
        [2, 3, 64, 1],
        _OUTER_SHAPE,
        _modes(a="COL"),
        a=_IL1,
        b=_IL1,
        out=_IL1,
        op="divide",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    _bcast("scalar_b/fp32", _OUTER_SHAPE, [2, 3, 1, 1], _modes(b="SCALAR"), dtype="float32", walk=_NOC_WALK),
    _bcast(
        "col_b_act/fp32",
        _OUTER_SHAPE,
        [1, 3, 64, 1],
        _modes(b="COL", b_outer=True),
        act="rhs",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # Its batches end early at row changes.
    _bcast(
        "col_b_split/fp32",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        dtype="float32",
        walk=_ANCHORED_WALK,
    ),
    # Repeats col_b_split/fp32's spec while its tensors are alive: a cache hit that must rebind the shards and b.
    _bcast(
        "col_b_split/fp32_again",
        [1, 1, 1024, 448],
        [1, 1, 1024, 1],
        _modes(b="COL"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        dtype="float32",
        walk=_ANCHORED_WALK,
    ),
    # Both operands are filled: a ROW a on every tile and a COL b once per row, so a batch can take two locks.
    _bcast(
        "row_a_col_b/fp32",
        [2, 1, 1, 160],
        [1, 3, 64, 1],
        _modes(a="ROW", b="COL", a_outer=True, b_outer=True),
        op="multiply",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # Both operands are filled: a COL a once per row and a ROW b on every tile, so a batch can take two locks.
    _bcast(
        "row_b_col_a/fp32",
        [2, 3, 64, 1],
        [2, 3, 1, 160],
        _modes(a="COL", b="ROW"),
        op="divide",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    _bcast(
        "row_b_full_batches/fp32",
        [1, 1, 1024, 448],
        [1, 1, 1, 448],
        _modes(b="ROW"),
        a=_H2_14,
        b=_IL1,
        out=_H2_14,
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # The a side of row_b_full_batches, with every operand in DRAM.
    _bcast(
        "row_a_full_batches/fp32",
        [1, 1, 1, 448],
        [1, 1, 1024, 448],
        _modes(a="ROW"),
        op="subtract",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    _bcast(
        "scalar_b_slabs/fp32",
        [1, 64, 64, 64],
        [1, 64, 1, 1],
        _modes(b="SCALAR"),
        op="multiply",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # The a side of scalar_b_slabs.
    _bcast(
        "scalar_a_slabs/fp32",
        [1, 64, 1, 1],
        [1, 64, 64, 64],
        _modes(a="SCALAR"),
        op="subtract",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # maximum and minimum beside a filled ROW b, COL a and SCALAR b.
    _bcast(
        "row_b/fp32/minimum",
        _OUTER_SHAPE,
        [1, 3, 1, 160],
        _modes(b="ROW", b_outer=True),
        op="minimum",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    _bcast(
        "col_a/fp32/maximum",
        [2, 3, 64, 1],
        _OUTER_SHAPE,
        _modes(a="COL"),
        op="maximum",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    _bcast(
        "scalar_b/fp32/minimum",
        _OUTER_SHAPE,
        [2, 3, 1, 1],
        _modes(b="SCALAR"),
        op="minimum",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # Partial tiles beside a filled ROW b.
    _bcast(
        "row_b_partial/fp32",
        _PARTIAL_SHAPE,
        [1, 3, 1, 70],
        _modes(b="ROW", b_outer=True),
        dtype="float32",
        walk=_NOC_WALK,
    ),
    # With these four cases, add, subtract, multiply and divide each run beside every filled mode.
    _bcast(
        "col_b/fp32/subtract",
        _OUTER_SHAPE,
        [2, 3, 64, 1],
        _modes(b="COL"),
        op="subtract",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    _bcast(
        "scalar_b/fp32/divide",
        _OUTER_SHAPE,
        [2, 3, 1, 1],
        _modes(b="SCALAR"),
        op="divide",
        dtype="float32",
        walk=_NOC_WALK,
    ),
    *(
        _bcast(
            f"row_a_col_b/fp32/{op}",
            [2, 1, 1, 160],
            [1, 3, 64, 1],
            _modes(a="ROW", b="COL", a_outer=True, b_outer=True),
            op=op,
            dtype="float32",
            walk=_NOC_WALK,
        )
        for op in ("add", "subtract")
    ),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_PAIRING_CONFIGS.items()), ids=list(_PAIRING_CONFIGS))
def test_native_filled_broadcast_matches_the_oracle(name, knobs):
    """An fp32 ROW, COL or SCALAR operand must run native, expanded by the reader, and give the oracle's bits.

    A missed fill leaves one row, column or element of the tile, and a fill that the compute cannot see leaves the
    bytes that the NoC wrote: either fails the exact comparison.
    """
    p = _run_shard_arm(_FILLED, timeout=1800, knobs=knobs)
    _check_arm(p, f"filled broadcast, {name}")


# One case per child, as above, and one case of each kind of anchor and walk. The thread counts tell the
# programs apart where the clusters do not, as both bind the same kernel sources.
_MIXED_ROUTED = (
    "IL1.IL1.H",
    "IL1.IL1.Hidle",
    "I.I.H",
    "I.I.B",
    "I.I.Hidle",
    "I.H.H",
    "H.I.H",
    "IL1.B.B",
    "H.H.W@same-grid",
    "H.H.B@same-spec",
    "W.W.I",
    "H.W.B",
    "H.I.I",
    "W.I.I",
    "H.H'.I",
    "IL1.IL1.B9",
    "IL1.IL1.Bu",
    "Hu.I.I",
    "Bu.I.I",
    "I.I.Bu",
    "IL1.IL1.I_short",
    "I.I.IL1",
    "H.I.I@sub-grid",
    "H.I.derived",
    "I.H.derived",
    "IL1.H.derived",
    "H.B.derived",
    "IL1.IL1.derived",
    "I.I.specless",
    "H.I.specless",
    "I.I.I_partial",
    "IL1.IL1.IL1_partial",
    "IL1.IL1.I_partial",
    "I.I.IL1_partial",
    "B.B.B_partial",
    "B32.B32.I_partial",
    "I.I.W32_partial",
    "I.I.B4d_partial",
    "B32u.B32u.I_partial",
    "H.I.derived_partial",
    "I.I.specless_partial",
    "IL1.IL1.B12",
    "I.I.W32",
    "I.I.B32x4d",
    "I.I.B32col",
    "I.I.B32u",
    "H32.I.H32",
    "B32.B32.I",
    "B32u.B32u.I",
    "IL1.H.H",
    "H.H.IL1",
)
_MIXED_ROUTES = [(case[0], *_route(case, _COMPUTE_BATCH_1)) for case in _MIXED_CASES if case[0][0] in _MIXED_ROUTED]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case, dms, cores", _MIXED_ROUTES, ids=[r[0][0] for r in _MIXED_ROUTES])
def test_native_mixed_layouts_route_by_the_anchor(case, dms, cores):
    """Each mix must run where its anchor puts it, with the threads of what it moves.

    A program on other clusters than the anchor's fails, and so does one that borrows fewer operands than the
    anchor allows where that adds reader or writer threads. A borrowed input beside one that moves adds none, so
    there only the clusters show. The child reads the DM cores and the Neos per cluster, and the number of
    clusters, from the device profiler.
    """
    p = _run_shard_arm(
        [case],
        timeout=900,
        knobs={
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": str(dms),
            "ARM_EXPECT_NEOS": "4",
            "ARM_EXPECT_CORES": str(cores),
        },
    )
    _check_arm(p, f"{case[0]} with {dms} DM cores on {cores} clusters")


# --- The rule and its overrides ----------------------------------------------------------------------------

_DRAM_128 = ("dram_128", "dram", None, None, (4 * 32, 32 * 32))


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_rule_follows_a_set_compute_count():
    """With only the compute count set, the rule must give the reader and writer counts that match it.

    Where the operands move over the NoC, the rule runs a reader thread and a writer thread per compute
    thread, within the 6 DM cores. So C = 2 runs 2 reader and 2 writer threads: 4 DM cores and 2 Neos on
    every cluster.
    """
    p = _run_shard_arm(
        [_DRAM_128],
        timeout=900,
        knobs={
            "TTNN_QSR_COMPUTE_THREADS": "2",
            **_PROFILED_BATCH_1,
            "TT_METAL_DEVICE_PROFILER": "1",
            "ARM_EXPECT_DMS": "4",
            "ARM_EXPECT_NEOS": "2",
            "ARM_EXPECT_CORES": "32",
        },
    )
    _check_arm(p, "C = 2 on the NoC path")


# Each case: the knobs, and the values each part of the settings line must name with their sources. Every case's
# output must be exact. The line has six parts: every operand over the NoC, the output borrowed beside an input
# that moves, the inputs borrowed beside an output that moves, all of them borrowed, the SFPU kernel over the NoC,
# and its where branch over the NoC. Each case checks all six. With no knob set, the rule runs the FPU kernel at 8,
# the SFPU kernel at 4 and 2, and its where branch at 2 and 1 (3 DST slots per tile: 8 / 3 and 4 / 3), at every ring
# stride. The SFPU part and the where part each name the 16-bit DST and the 32-bit DST.
# C = 1 alone gives 1,1,1 by the rule. R = 2 beside C = 1 makes each compute thread own two tile counters of the
# input rings, so the rule's compute batch drops to 1 where the inputs move.
_NOC_SHAPE = "the operands move over the NoC"
_OUTPUT_SHAPE = "the output is borrowed and an input moves"
_INPUTS_SHAPE = "the inputs are borrowed and the output moves"
_ALL_SHAPE = "all of them are borrowed"
_SFPU_SHAPE = "the SFPU kernel runs over the NoC"
_WHERE_BRANCH_SHAPE = "the where branch of the SFPU kernel runs over the NoC"
_LOG_CASES = {
    "W1-n1": (
        {"TTNN_QSR_WRITER_THREADS": "1", **_COMPUTE_BATCH_1},
        {
            _NOC_SHAPE: [
                "R=4 (rule)",
                "C=4 (rule)",
                "W=1 (TTNN_QSR_WRITER_THREADS)",
                "entries_per_thread=16 (rule)",
                "dm_batch=8 (rule)",
                "tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE)",
            ],
            _OUTPUT_SHAPE: ["R=4 (rule) W=1 tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE)"],
            _INPUTS_SHAPE: ["R=1 W=1 (TTNN_QSR_WRITER_THREADS) tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE)"],
            _ALL_SHAPE: ["R=1 W=1 tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE)"],
            _SFPU_SHAPE: [
                "tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE) in a 16-bit DST",
                "tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE) in a 32-bit DST",
            ],
            _WHERE_BRANCH_SHAPE: [
                "tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE) in a 16-bit DST",
                "tiles_per_cycle=1 (TTNN_QSR_TILES_PER_CYCLE) in a 32-bit DST",
            ],
        },
    ),
    "rule": (
        {},
        {
            _NOC_SHAPE: [
                "R=4 (rule)",
                "C=4 (rule)",
                "W=2 (rule)",
                "entries_per_thread=16 (rule)",
                "dm_batch=8 (rule)",
                "tiles_per_cycle=8 (rule)",
            ],
            _OUTPUT_SHAPE: ["R=4 (rule) W=1 tiles_per_cycle=8 (rule)"],
            _INPUTS_SHAPE: ["R=1 W=4 (rule) tiles_per_cycle=8 (rule)"],
            _ALL_SHAPE: ["R=1 W=1 tiles_per_cycle=8 (rule)"],
            _SFPU_SHAPE: [
                "entries_per_thread=8 (rule) dm_batch=4 (rule) tiles_per_cycle=4 (rule) in a 16-bit DST",
                "entries_per_thread=4 (rule) dm_batch=2 (rule) tiles_per_cycle=2 (rule) in a 32-bit DST",
            ],
            _WHERE_BRANCH_SHAPE: [
                "entries_per_thread=4 (rule) dm_batch=2 (rule) tiles_per_cycle=2 (rule) in a 16-bit DST",
                "entries_per_thread=2 (rule) dm_batch=1 (rule) tiles_per_cycle=1 (rule) in a 32-bit DST",
            ],
        },
    ),
    "C1": (
        {"TTNN_QSR_COMPUTE_THREADS": "1"},
        {
            _NOC_SHAPE: ["R=1 (rule)", "C=1 (TTNN_QSR_COMPUTE_THREADS)", "W=1 (rule)", "tiles_per_cycle=8 (rule)"],
            _OUTPUT_SHAPE: ["R=1 (rule) W=1 tiles_per_cycle=8 (rule)"],
            _INPUTS_SHAPE: ["R=1 W=1 (rule) tiles_per_cycle=8 (rule)"],
            _ALL_SHAPE: ["R=1 W=1 tiles_per_cycle=8 (rule)"],
            _SFPU_SHAPE: ["tiles_per_cycle=4 (rule) in a 16-bit DST", "tiles_per_cycle=2 (rule) in a 32-bit DST"],
            _WHERE_BRANCH_SHAPE: [
                "tiles_per_cycle=2 (rule) in a 16-bit DST",
                "tiles_per_cycle=1 (rule) in a 32-bit DST",
            ],
        },
    ),
    "R2C1": (
        {"TTNN_QSR_READER_THREADS": "2", "TTNN_QSR_COMPUTE_THREADS": "1"},
        {
            _NOC_SHAPE: [
                "R=2 (TTNN_QSR_READER_THREADS)",
                "C=1 (TTNN_QSR_COMPUTE_THREADS)",
                "W=1 (rule)",
                "tiles_per_cycle=1 (rule)",
            ],
            _OUTPUT_SHAPE: ["R=2 (TTNN_QSR_READER_THREADS) W=1 tiles_per_cycle=1 (rule)"],
            _INPUTS_SHAPE: ["R=1 W=1 (rule) tiles_per_cycle=8 (rule)"],
            _ALL_SHAPE: ["R=1 W=1 tiles_per_cycle=8 (rule)"],
            _SFPU_SHAPE: ["tiles_per_cycle=1 (rule) in a 16-bit DST", "tiles_per_cycle=1 (rule) in a 32-bit DST"],
            _WHERE_BRANCH_SHAPE: [
                "tiles_per_cycle=1 (rule) in a 16-bit DST",
                "tiles_per_cycle=1 (rule) in a 32-bit DST",
            ],
        },
    ),
}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name", list(_LOG_CASES))
def test_native_tuning_log_names_each_source(name):
    """The line that reports the native settings must name the source of each value, the knob or the rule.

    An A/B log is then self-describing: a value the rule chose cannot be read as a value someone set. Each
    program shape's values are checked in its own part of the line, so one shape cannot satisfy another's.
    The line is an info message, so the arm sets the logger to info.
    """
    knobs, expected = _LOG_CASES[name]
    p = _run_arm([32], knobs={**knobs, "TT_LOGGER_LEVEL": "info"}, timeout=300)
    _check_arm(p, f"the logged configuration, {name}")
    log = p.stdout + p.stderr
    line = next((ln for ln in log.splitlines() if "Quasar-native ENABLED" in ln), "")
    parts = {part.split(":", 1)[0]: part for part in line.split("Where ")[1:]}
    missing = [
        (shape, token) for shape, tokens in expected.items() for token in tokens if token not in parts.get(shape, "")
    ]
    assert not missing, f"the native settings line lacks {missing}:\n{line}"


def _check_refused(p, what):
    """The arm raised the "not supported" error: the native gate refused its op, and no other factory took it."""
    assert p.returncode not in (0, 2), f"{what}: the op ran, the gate should refuse it\n{p.stdout}"
    assert re.search(
        _NOT_SUPPORTED, p.stdout + p.stderr
    ), f"{what} failed for another reason:\n{p.stdout}\n{p.stderr[-2000:]}"


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_illegal_thread_knobs_raise():
    """Set thread counts that break a ring's STRIDED ratio make the native gate refuse the op, and the op raises.

    R = 3 beside C = 4 gives the input rings max(R, C) % min(R, C) = 1, which the DFB host refuses. The gate
    checks the ratio on the NoC path's counts. On Quasar no other factory takes the op.
    """
    p = _run_shard_arm([_DRAM_128], timeout=900, knobs=_threads(3, 4, 2))
    _check_refused(p, "R=3 beside C=4")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_col_operand_with_more_readers_than_computes_raises():
    """A COL operand beside more reader than compute threads makes the native gate refuse the op, and the op raises.

    A held operand needs each compute thread to own one tile counter of its input ring, so R = 4 beside C = 2 fails the
    gate's R <= C check. The same shape with a full b stays native at those knobs, so only the COL operand's program
    is refused.
    """
    col_b = next(entry for entry in _HELD if entry[0] == "col_b")
    col = (*col_b[:5], {key: value for key, value in col_b[5].items() if key not in ("modes", "walk")})
    dense = ("col_b_dense", *col_b[1:5])
    knobs = _threads(4, 2, 2)
    p = _run_shard_arm([col], timeout=900, knobs=knobs)
    _check_refused(p, "a COL operand at R=4 beside C=2")
    p = _run_shard_arm([dense], timeout=900, knobs=knobs)
    _check_arm(p, "a full b at R=4 beside C=2")


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_value_and_scalar_with_more_readers_than_computes_raise():
    """A VALUE b or a scalar beside more reader than compute threads makes the native gate refuse the op, and the op
    raises.

    A VALUE operand needs each compute thread to own one tile counter of its input ring, as a held operand does, and a
    scalar runs as VALUE. So R = 4 beside C = 2 fails the gate's R <= C check. Each entry runs in its own arm, because
    the first refusal ends an arm.
    """
    picked = [
        next(entry for entry in _VALUE if entry[0] == "value_b"),
        next(entry for entry in _SCALAR_OP if entry[0] == "scalar/add"),
    ]
    for entry in picked:
        trimmed = (*entry[:5], {k: v for k, v in entry[5].items() if k not in ("modes", "walk")})
        p = _run_shard_arm([trimmed], timeout=900, knobs=_threads(4, 2, 2))
        _check_refused(p, f"{entry[0]} at R=4 beside C=2")


# Every broadcast table, for the no-device checks below.
_BCAST_TABLES = {
    "outer": _OUTER + _OUTER_FP32,
    "row": _ROW,
    "held": _HELD,
    "value": _VALUE + _VALUE_FP32,
    "mixed": _MIXED_BCAST,
    "scalar": _SCALAR_OP,
    "filled": _FILLED,
}


def test_native_broadcast_tables_name_their_modes_and_walks():
    """No device. Each broadcast case must name its modes and its walk, and no case name may repeat.

    The broadcast oracle tests pass no expectation, so they catch any wrong tile, and this test makes no prediction.
    A case declares one walk, or a walk for each compute-thread count that the broadcast configurations run ("walks"),
    never both, and a walk has exactly the keys of _NOC_WALK. A case named X_again comes after X and repeats its spec,
    so that the arm sees a program-cache hit.
    """
    counts = {_resolve(knobs, _NOC)[1] for knobs in _HELD_CONFIGS.values()}
    for table, entries in _BCAST_TABLES.items():
        names = [entry[0] for entry in entries]
        assert len(names) == len(set(names)), f"{table}: a case name repeats"
        for entry in entries:
            assert "modes" in entry[5], f"{table}/{entry[0]}: no modes to check"
            assert ("walk" in entry[5]) != ("walks" in entry[5]), f"{table}/{entry[0]}: needs one of walk and walks"
            walks = entry[5].get("walks", {})
            assert (
                not walks or walks.keys() == counts
            ), f"{table}/{entry[0]}: walks for the counts {sorted(walks)}, the configurations run {sorted(counts)}"
            for walk in [entry[5].get("walk", _NOC_WALK), *walks.values()]:
                assert (
                    walk.keys() == _NOC_WALK.keys()
                ), f"{table}/{entry[0]}: the walk has the keys {sorted(walk)}, a walk has exactly {sorted(_NOC_WALK)}"
            if entry[0].endswith("_again"):
                first = entry[0].removesuffix("_again")
                assert first in names[: names.index(entry[0])], f"{table}/{entry[0]}: a repeat must come after {first}"
                # The arm keys a spec by json.dumps, so a repeat must match that string, key order included.
                first_spec = json.dumps(entries[names.index(first)][1:])
                assert first_spec == json.dumps(entry[1:]), f"{table}/{entry[0]}: the spec differs from {first}'s"


def test_native_prediction_tables_cover_their_cases():
    """Each prediction must describe its whole case, and every case must have one. No device.

    A split that misses tiles or counts a pad slot, a borrowed shard that 4 does not divide, or an
    L1-interleaved case that is neither in the rule table nor a pad case would make a prediction wrong, or
    silently leave a case out of the rule column. At the rule, height_67 must give each compute thread whole batches
    of 8 before its tail block, and it must sit in both tail tables.
    """
    cases = _BORROWED_SHARD_CASES + _BATCHED_BORROWED_CASES + _L1_INTERLEAVED_RULE_CASES + _DRAM_SHARDED_CASES
    # A pad slot takes a batch position but is not in the output, so a mixed case with pad slots must be exact in
    # every configuration, as every compute batch is.
    padded = [case for case in _MIXED_CASES if case[0][0] in _MIXED_PAD_SLOTS]
    unknown = _MIXED_PAD_SLOTS - {case[0][0] for case in _MIXED_CASES}
    assert not unknown, f"these cases with pad slots are not in the mixed table: {unknown}"
    no_pads = [case[0][0] for case in padded if sum(case[2]) == _tensor_tiles(case[0])]
    assert not no_pads, f"these cases are listed with pad slots, but their split has none: {no_pads}"
    cases += [case for case in _MIXED_CASES if case not in padded]
    inexact = [case[0][0] for case in padded for knobs in _MIXED_CONFIGS.values() if _expect_wrong([case], knobs)]
    assert not inexact, f"these cases with pad slots have a wrong-tile prediction: {inexact}"
    # The op table reuses mixed placements, with the SFPU kernel's own batch, so the same rules hold for it.
    op_padded = [case for case in _OP_CASES if case[0][0].split("/")[0] in _MIXED_PAD_SLOTS]
    op_inexact = [case[0][0] for case in op_padded for knobs in _MIXED_CONFIGS.values() if _expect_wrong([case], knobs)]
    assert not op_inexact, f"these op cases with pad slots have a wrong-tile prediction: {op_inexact}"
    missing_ops = set(_OP_MIXES) - {case[0][0].split("/")[0] for case in _OP_CASES}
    assert not missing_ops, f"these op mixes are not in the mixed table: {missing_ops}"
    cases += [case for case in _OP_CASES if case not in op_padded]
    # The activation table reuses mixed placements without pad slots, and block_6 on the NoC path.
    missing_acts = set(_ACT_MIXES) - {case[0][0].split("/")[0] for case in _ACT_CASES}
    assert not missing_acts, f"these activation mixes are not in the mixed table: {missing_acts}"
    padded_acts = set(_ACT_MIXES) & _MIXED_PAD_SLOTS
    assert not padded_acts, f"these activation mixes have pad slots: {padded_acts}"
    cases += _ACT_CASES
    # The fp32 tables reuse the op and activation placements; the ones with pad slots stay out of the split check.
    cases += [case for case in _FP32_CASES if case[0][0].split("/")[0] not in _MIXED_PAD_SLOTS] + _FP32_ACT_CASES
    # In place, a wrong-tile prediction is not verified above a batch of 1: a batch may read other threads'
    # slots, which in place hold their results, not their inputs.
    in_place = [case for case in _MIXED_CASES if len(case[0]) > 5 and case[0][5].get("in_place")]
    racy = [case[0][0] for case in in_place for knobs in _MIXED_CONFIGS.values() if _expect_wrong([case], knobs)]
    assert not racy, f"these in-place cases have a wrong-tile prediction: {racy}"
    uncovered = [entry[0] for entry, _, split in cases if sum(split) != _tensor_tiles(entry)]
    assert not uncovered, f"these splits do not cover their output: {uncovered}"
    indivisible = [entry[0] for entry in _BORROWED_SHARDS if _shard_tiles(entry) % _RULE_COMPUTE_THREADS] + [
        entry[0]
        for (entry, anchor, _), (_, _, split) in zip(_MIXED, _MIXED_CASES)
        if anchor and split[0] % _RULE_COMPUTE_THREADS
    ]
    assert not indivisible, f"these borrowed shards leave tail tiles under the rule: {indivisible}"
    # A shard anchor borrows the operands placed exactly as it is, and the slice anchor the L1-interleaved ones.
    unlike = [
        entry[0]
        for entry, anchor, borrowed in _MIXED
        if anchor is not None
        and any(
            _placement(entry, operand) != (_IL1 if anchor == "slice" else _placement(entry, anchor))
            for operand in borrowed
        )
    ]
    assert not unlike, f"these cases borrow an operand that their anchor does not hold: {unlike}"
    left_out = {entry[0] for entry in _L1_INTERLEAVED + _L1_INTERLEAVED_NOC + _L1_INTERLEAVED_PARTIAL} - set(
        _L1_INTERLEAVED_RULE_SPLITS
    )
    assert left_out == {"l1_100_pad", "l1_250_pad"}, f"L1-interleaved cases in no prediction table: {left_out}"
    # At the rule, height_67 gives each compute thread whole FPU batches before its tail block, and it is in both tail
    # tables.
    height_67 = next(entry for entry in _SMALL_SHARDS if entry[0] == "height_67")
    tiles = _shard_tiles(height_67)
    per_thread = (tiles - tiles % _RULE_COMPUTE_THREADS) // _RULE_COMPUTE_THREADS
    assert (
        per_thread % _RULE_TILES_PER_CYCLE == 0 and per_thread >= 2 * _RULE_TILES_PER_CYCLE
    ), f"height_67 gives each compute thread {per_thread} tiles, not 2 or more batches of {_RULE_TILES_PER_CYCLE}"
    for table_name, table in (("_OP_TAIL_SHARDS", _OP_TAIL_SHARDS), ("_FP32_TAIL_SHARDS", _FP32_TAIL_SHARDS)):
        assert any(entry[0].startswith("height_67/") for entry in table), f"height_67 is not in {table_name}"


# --- Ops with an activation chain, and pow ----------------------------------------------------------------------------
#
# OpConfig lowers each of these ops to the FPU or the SFPU kernel with an activation chain on a, on b or on the result.
# In bf16 rsub, the logical ops, ldexp, logaddexp, logaddexp2, squared_difference, bias_gelu and hypot run the FPU
# kernel, and so does divide in fast and approximate mode. In fp32 rsub, the logical ops, ldexp, logaddexp, logaddexp2
# and squared_difference run the SFPU kernel. pow, atan2 and the compares run the SFPU kernel with no chain, in both
# formats. Each case clears the program cache, so that it builds its own program, and compares the output with a model
# of the chain on the operands as the device holds them.
#
# The model of each step: the FPU adds and subtracts as _fpu_add_bf16 says, and multiplies with rounding to nearest
# even. In bf16 the SFPU square drops the low 16 bits of its fp32 product. NEG, NEZ and EXP2 of an integer are exact,
# so the logical ops and ldexp are exact. In fp32 the SFPU adds, subtracts and multiplies with rounding to nearest
# even. A step that approximates (SQRT, EXP, LOG, EXP2, LOG2, GELU, RECIP) takes the device's own unary op on the
# model's input to that step: the unary op runs the same SFPU function in its own program, so the model holds the
# binary op's chain to it bit for bit. A compare writes 1 or 0, so it is exact. pow and atan2 are each one SFPU function
# with no unary twin: each is held to its measured bound against torch on the device operands.

_CHAIN_SHAPE = (12 * 32, 24 * 32)  # 288 tiles, 9 per cluster: one full FPU batch and a short one, two SFPU batches
_CHAIN_B_SHAPE = {"tt": _CHAIN_SHAPE, "row": (1, 24 * 32), "col": (12 * 32, 1), "scalar": (1, 1)}
# "ragged": a shape that is not a multiple of 32, so the last tile row and column hold padding.
_RAGGED_SHAPE = (100, 200)


def _chain_memory_config(form):
    """The memory config of a, b and the output. "l1_height": L1 height shards of 72 tiles on 4 clusters, which the
    native factory borrows (72 divides by its 4 compute threads, so no tail ring runs). Else DRAM interleaved."""
    if form != "l1_height":
        return ttnn.DRAM_MEMORY_CONFIG
    return ttnn.create_sharded_memory_config(
        (3 * 32, 24 * 32),
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )


_CHAIN_SCALAR = {"signed": 0.75, "logical": 1.0, "ldexp": 2.0, "div": 1.25, "cmp": 0.5}
# pow's bound: the largest ULP distance from torch.pow on the device operands, on Quasar (ttsim v1.16.0).
_POW_ULP = {"bfloat16": 1, "float32": 3}
# atan2's bound: the largest ULP distance from torch.atan2 on the device operands, on Quasar (ttsim v1.17.0).
_ATAN2_ULP = {"bfloat16": 2, "float32": 3}
_COMPARES = {"eq": torch.eq, "ne": torch.ne, "lt": torch.lt, "le": torch.le, "gt": torch.gt, "ge": torch.ge}


def _chain_operands(domain, a_shape, b_shape):
    """a and b of a domain, from a fixed seed."""
    gen = torch.Generator().manual_seed(7)
    uniform = lambda shape, lo, hi: torch.rand(shape, generator=gen) * (hi - lo) + lo
    a, b = uniform(a_shape, -4, 4), uniform(b_shape, -4, 4)
    if domain == "logical":
        # About half of each operand is zero, so every truth-table row occurs.
        a = torch.where(torch.rand(a_shape, generator=gen) < 0.5, 0.0, a)
        b = torch.where(torch.rand(b_shape, generator=gen) < 0.5, 0.0, b)
    elif domain == "ldexp":
        b = torch.randint(-4, 5, b_shape, generator=gen).float()
    elif domain == "div":
        b = torch.where(torch.rand(b_shape, generator=gen) < 0.5, -1.0, 1.0) * uniform(b_shape, 0.5, 4)
    elif domain == "pow":
        a, b = uniform(a_shape, 0.25, 4), uniform(b_shape, 0.25, 2)
    elif domain == "cmp":
        # Halves in [-2, 2], each moved by -2^-20, 0 or 2^-20: in fp32 about one pair in 27 is equal, and the pairs that
        # differ only below bit 16 fail a compare of truncated operands. bf16 rounds most of them back to the halves.
        # The scalar 0.5 is one of the values.
        a = torch.randint(-4, 5, a_shape, generator=gen).float() / 2
        b = torch.randint(-4, 5, b_shape, generator=gen).float() / 2
        a = a + torch.randint(-1, 2, a_shape, generator=gen).float() * 2**-20
        b = b + torch.randint(-1, 2, b_shape, generator=gen).float() * 2**-20
    return a, b


def _device_unary(device, op, x, dtype):
    """The device's unary op on x, which the format holds exactly."""
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.to_torch(op(t)).float()


def _gelu(t):
    return ttnn.gelu(t, fast_and_approximate_mode=False)


def _chain_model(device, op, dtype, a, b):
    """The output of `op` as its chain computes it, from the device operands a and b (float32 tensors that the format
    holds exactly), as a tensor in the output's torch format."""
    fp32 = dtype == ttnn.float32
    tdt = torch.float32 if fp32 else torch.bfloat16
    unary = lambda fn, x: _device_unary(device, fn, x.to(tdt).float(), dtype)
    if op in ("logical_and", "logical_or", "logical_xor"):
        x, y = a != 0, b != 0
        return {"logical_and": x & y, "logical_or": x | y, "logical_xor": x ^ y}[op].to(tdt)
    if op == "ldexp":
        return (a.double() * torch.exp2(b.double())).to(tdt)
    if op in _COMPARES:
        return _COMPARES[op](a, b).to(tdt)
    if fp32:
        if op == "rsub":
            return b - a
        if op == "squared_difference":
            d = a - b
            return d * d
        exp, log = (ttnn.exp2, ttnn.log2) if op == "logaddexp2" else (ttnn.exp, ttnn.log)
        return unary(log, unary(exp, a) + unary(exp, b)).to(tdt)
    if op == "rsub":
        return _fpu_add_bf16(-a, b)
    if op == "squared_difference":
        return _sfpu_square_bf16(_fpu_add_bf16(a, -b).float()).to(tdt)
    if op == "hypot":
        return unary(ttnn.sqrt, _fpu_add_bf16(_sfpu_square_bf16(a), _sfpu_square_bf16(b)).float()).to(tdt)
    if op in ("logaddexp", "logaddexp2"):
        exp, log = (ttnn.exp2, ttnn.log2) if op == "logaddexp2" else (ttnn.exp, ttnn.log)
        return unary(log, _fpu_add_bf16(unary(exp, a), unary(exp, b)).float()).to(tdt)
    if op == "bias_gelu":
        return unary(_gelu, _fpu_add_bf16(a, b).float()).to(tdt)
    if op == "divide_fast":
        return (a * unary(ttnn.reciprocal, b)).to(tdt)
    raise ValueError(op)


# op -> (the ttnn.experimental.quasar function, its extra arguments, the operand domain)
_CHAIN_OPS = {
    "rsub": ("rsub", {}, "signed"),
    "logical_and": ("logical_and", {}, "logical"),
    "logical_or": ("logical_or", {}, "logical"),
    "logical_xor": ("logical_xor", {}, "logical"),
    "ldexp": ("ldexp", {}, "ldexp"),
    "logaddexp": ("logaddexp", {}, "signed"),
    "logaddexp2": ("logaddexp2", {}, "signed"),
    "squared_difference": ("squared_difference", {}, "signed"),
    "bias_gelu": ("bias_gelu", {}, "signed"),
    "hypot": ("hypot", {}, "signed"),
    "divide_fast": ("divide", {"fast_and_approximate_mode": True}, "div"),
    "pow": ("pow", {}, "pow"),
    "atan2": ("atan2", {}, "signed"),
    **{op: (op, {}, "cmp") for op in _COMPARES},
}
# The model takes exp, log, sqrt, gelu and the reciprocal from the device's own unary ops, so it cannot see a wrong one.
# torch checks these ops' results: by PCC, and by a bound that also sees a constant scale or offset. Measured on ttsim
# v1.17.0, bf16 needs atol 0.011 at rtol 2^-6, and fp32 no atol at rtol 1e-5.
_TORCH_CHAIN_TOL = {"bfloat16": (2**-6, 0.03), "float32": (1e-4, 1e-5)}
_TORCH_CHAINS = {
    "logaddexp": torch.logaddexp,
    "logaddexp2": torch.logaddexp2,
    "hypot": torch.hypot,
    "bias_gelu": lambda a, b: torch.nn.functional.gelu(a + b),
    "divide_fast": lambda a, b: a / b,
}
_ALL_FORMS = ("tt", "ts", "row", "col", "scalar")
_NO_SCALAR = ("tt", "row", "col", "scalar")
# (op, dtype, forms). A form is "tt" (b has a's shape), "ts" (b is a Python scalar), the subtile broadcast of b ("row",
# "col" or "scalar"), "inplace" (tt through the op's in-place form, which writes the result into a), "l1_height" (tt
# on borrowed L1 shards) or "ragged" (tt on _RAGGED_SHAPE). The two placement forms run on ops with a chain on a, on b
# and on the result (logaddexp, hypot, logical_xor) and on squared_difference in fp32. Each compare takes its own
# predicate, operand order or inversion in the SFPU compare, so each runs tt in both formats. lt also runs every form of
# b, eq also runs with a Python scalar b, and ge also runs in place in bf16.
_CHAIN_TABLE = [
    ("rsub", "bfloat16", _ALL_FORMS),
    ("logical_and", "bfloat16", _ALL_FORMS),
    ("logical_or", "bfloat16", _ALL_FORMS + ("inplace",)),
    ("logical_xor", "bfloat16", _ALL_FORMS),
    ("ldexp", "bfloat16", _ALL_FORMS),
    ("logaddexp", "bfloat16", _ALL_FORMS + ("l1_height", "ragged")),
    ("logaddexp2", "bfloat16", _ALL_FORMS),
    ("squared_difference", "bfloat16", _ALL_FORMS),
    ("bias_gelu", "bfloat16", _NO_SCALAR),
    ("hypot", "bfloat16", _NO_SCALAR + ("l1_height", "ragged")),
    ("divide_fast", "bfloat16", _ALL_FORMS),
    ("pow", "bfloat16", _NO_SCALAR),
    ("atan2", "bfloat16", _NO_SCALAR),
    ("lt", "bfloat16", _ALL_FORMS),
    ("eq", "bfloat16", ("tt", "ts")),
    ("ne", "bfloat16", ("tt",)),
    ("le", "bfloat16", ("tt",)),
    ("gt", "bfloat16", ("tt",)),
    ("ge", "bfloat16", ("tt", "inplace")),
    ("rsub", "float32", _ALL_FORMS),
    ("logical_and", "float32", _ALL_FORMS),
    ("logical_or", "float32", _ALL_FORMS),
    ("logical_xor", "float32", _ALL_FORMS + ("l1_height", "ragged")),
    ("ldexp", "float32", _ALL_FORMS),
    ("logaddexp", "float32", _ALL_FORMS),
    ("logaddexp2", "float32", _ALL_FORMS),
    ("squared_difference", "float32", _ALL_FORMS + ("inplace", "l1_height", "ragged")),
    ("pow", "float32", _NO_SCALAR),
    ("atan2", "float32", _NO_SCALAR),
    ("lt", "float32", _ALL_FORMS),
    ("eq", "float32", ("tt", "ts")),
    ("ne", "float32", ("tt",)),
    ("le", "float32", ("tt",)),
    ("gt", "float32", ("tt",)),
    ("ge", "float32", ("tt",)),
]
_CHAIN_CASES = [(op, dtype, form) for op, dtype, forms in _CHAIN_TABLE for form in forms]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("op, dtype, form", _CHAIN_CASES, ids=["-".join(case) for case in _CHAIN_CASES])
def test_native_op_chains_match_the_model(device, op, dtype, form):
    """The op runs native, and its output equals the model of its chain (pow and atan2: within a measured bound)."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    fn_name, extra, domain = _CHAIN_OPS[op]
    dtype_tt = getattr(ttnn, dtype)
    memory_config = _chain_memory_config(form)
    cfg = dict(dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    if form == "ragged":
        a, b = _chain_operands(domain, _RAGGED_SHAPE, _RAGGED_SHAPE)
    else:
        a, b = _chain_operands(domain, _CHAIN_SHAPE, _CHAIN_B_SHAPE.get(form, _CHAIN_SHAPE))
    ta = ttnn.from_torch(a, **cfg)
    a_held = ttnn.to_torch(ta).float()
    if form == "ts":
        tb = _CHAIN_SCALAR[domain]
        b_held = torch.full((1, 1), tb).to(torch.float32 if dtype == "float32" else torch.bfloat16).float()
    else:
        tb = ttnn.from_torch(b, **cfg)
        b_held = ttnn.to_torch(tb).float()
    if form == "inplace":
        getattr(ttnn.experimental.quasar, fn_name + "_")(ta, tb, **extra)
        out = ta
    else:
        out = getattr(ttnn.experimental.quasar, fn_name)(ta, tb, memory_config=memory_config, **extra)
    got = ttnn.to_torch(out)
    a_full, b_full = torch.broadcast_tensors(a_held, b_held)
    if op in ("pow", "atan2"):
        fn, ulp = (torch.pow, _POW_ULP) if op == "pow" else (torch.atan2, _ATAN2_ULP)
        golden = fn(a_full.double(), b_full.double()).to(got.dtype)
        differ = _matches_none(got, [golden], ulp[dtype])
    else:
        differ = _matches_none(got, [_chain_model(device, op, dtype_tt, a_full, b_full)])
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from the model"
    if op in _TORCH_CHAINS:
        ref = _TORCH_CHAINS[op](a_full.double(), b_full.double()).float()
        assert_with_pcc(ref, got.float(), 0.999)
        rtol, atol = _TORCH_CHAIN_TOL[dtype]
        assert torch.allclose(
            got.float(), ref, rtol=rtol, atol=atol
        ), f"max |got - torch| {(got.float() - ref).abs().max()}"


# remainder with a Python scalar reaches binary_ng only with an activation or a dtype; else it runs the unary remainder.
# It runs the SFPU kernel's remainder_binary_tile, which is exact on these operands (as the Metal 2.0 factory's was in
# the census), so the model is torch.remainder on the device operands, rounded to the dtype. The divisor is negative, so
# every result is at most 0: a RELU on the result leaves zeros, and a dropped RELU leaves negative values.
_REMAINDER_SCALAR = -1.25
_REMAINDER_ACTS = {
    "relu_post": ({"activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]}, lambda a: a, torch.relu),
    "relu_a": ({"input_tensor_a_activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]}, torch.relu, lambda r: r),
}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("act", list(_REMAINDER_ACTS))
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_native_remainder_scalar_matches_torch(device, dtype, act):
    """remainder with a scalar and an activation runs native, and equals torch.remainder on the device operands."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    kwargs, pre, post = _REMAINDER_ACTS[act]
    dtype_tt = getattr(ttnn, dtype)
    a, _ = _chain_operands("signed", _CHAIN_SHAPE, _CHAIN_SHAPE)
    ta = ttnn.from_torch(
        a, dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a_held = ttnn.to_torch(ta).double()
    out = ttnn.experimental.quasar.remainder(ta, _REMAINDER_SCALAR, **kwargs)
    got = ttnn.to_torch(out)
    golden = post(torch.remainder(pre(a_held), _REMAINDER_SCALAR)).to(got.dtype)
    differ = _matches_none(got, [golden])
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from torch.remainder"


# --- A program that the native gate refuses raises --------------------------------------------------------------------
#
# On Quasar the native factory is the only factory of the default path. A program that the native gate refuses raises
# the "not supported" error, also where the Metal 2.0 factory would take it. Each case is a class that the Metal 2.0
# factory admits but computes wrong or cannot build on Quasar, and that the native gate refuses.

# The message of the factory selection when no factory takes an op (a regular expression).
_NOT_SUPPORTED = r"binary op \w+ is not supported for a DataType::"
# name -> (the op, the input dtype, the output dtype or None for the input's, b a "tensor" or a Python "scalar", a's
# shape; b's is (64, 64))
_REFUSED_CASES = {
    # The Metal 2.0 factory computes these wrong: hypot in every element (up to 24,875 ULP), bias_gelu near a zero
    # result, and the widening logaddexp, logaddexp2 and bias_gelu by up to 1.9e9 ULP.
    "hypot-float32": ("hypot", "float32", None, "tensor", (64, 64)),
    "bias_gelu-float32": ("bias_gelu", "float32", None, "tensor", (64, 64)),
    "logaddexp-bfloat16-to-float32": ("logaddexp", "bfloat16", "float32", "tensor", (64, 64)),
    "logaddexp2-bfloat16-to-float32": ("logaddexp2", "bfloat16", "float32", "tensor", (64, 64)),
    "bias_gelu-bfloat16-to-float32": ("bias_gelu", "bfloat16", "float32", "tensor", (64, 64)),
    # The Metal 2.0 factory cannot build this on Quasar: remainder beside a tensor b.
    "remainder-bfloat16": ("remainder", "bfloat16", None, "tensor", (64, 64)),
    # In fp32 the reader fills a broadcast a, and only the six base ops are validated on a filled a. The Metal 2.0
    # factory refuses this class on Quasar too.
    "rsub-float32-row_a": ("rsub", "float32", None, "tensor", (1, 64)),
}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name", list(_REFUSED_CASES))
def test_native_refused_op_raises(device, expect_error, name):
    """An op that the native gate refuses raises the "not supported" error."""
    op, dtype, out_dtype, b_form, a_shape = _REFUSED_CASES[name]
    cfg = dict(
        dtype=getattr(ttnn, dtype), layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ta = ttnn.from_torch(torch.rand(a_shape) + 0.5, **cfg)
    tb = ttnn.from_torch(torch.rand((64, 64)) + 0.5, **cfg) if b_form == "tensor" else 1.5
    kwargs = {"dtype": getattr(ttnn, out_dtype)} if out_dtype else {}
    with expect_error(RuntimeError, _NOT_SUPPORTED):
        getattr(ttnn.experimental.quasar, op)(ta, tb, **kwargs)


# An operand that has only an ND shard spec, with no 2D shard_spec: c and t (or a and b) in an L1 ND spec of shard
# [2, 32, 32] on 8 cores, which no 2D spec describes. The binary_ng invoke and get_worker_grid read shard_spec() of a
# sharded operand, which is empty here, so the op must check it and let the gate refuse the op with the "not supported"
# error. Without the check the op dereferences an empty optional: the result is undefined (std::bad_alloc, a garbage
# shard shape, or a dead process). So each case runs in a child process, and the parent asserts one fixed message. The
# child is a fixed script; ARM_ND_CASE names the op: where(c, s, t), where(c, t, s) or add(a, b).
_ND_SHARD_ARM_SRC = """
import os
import torch, ttnn

case = os.environ["ARM_ND_CASE"]
device = ttnn.open_device(device_id=0)
try:
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))})
    spec = ttnn.NdShardSpec(ttnn.Shape([2, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR)
    cfg = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
               memory_config=ttnn.MemoryConfig(ttnn.BufferType.L1, spec))
    a = ttnn.from_torch(torch.rand((4, 64, 64)), **cfg)
    b = ttnn.from_torch(torch.rand((4, 64, 64)), **cfg)
    if case == "where-tst":
        ttnn.experimental.quasar.where(a, 1.5, b)
    elif case == "where-tts":
        ttnn.experimental.quasar.where(a, b, 1.5)
    else:
        ttnn.experimental.quasar.add(a, b)
finally:
    ttnn.close_device(device)
print("ND_CASE_RAN")
"""
# The parent's one message when the child did not raise the "not supported" error: it ran, crashed, timed out or
# raised another error.
_ND_SHARD_NOT_REFUSED = "the op did not refuse its ND-sharded operands with the not-supported error"


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case", ["where-tst", "where-tts", "add"])
def test_native_nd_sharded_operands_are_refused(case):
    """where(c, s, t), where(c, t, s) and add(a, b) with both operands in an ND shard spec raise the "not supported"
    error, and nothing else. The child must exit nonzero, print no "ND_CASE_RAN", and show the error."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TTNN_QSR_")}
    env.update({"TTNN_QSR_NATIVE": "1", "ARM_ND_CASE": case})
    try:
        p = subprocess.run(
            [sys.executable, "-c", _ND_SHARD_ARM_SRC], env=env, capture_output=True, text=True, timeout=240
        )
        rc, log = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        rc, log = None, "the child ran for more than 240 s"
    refused = rc not in (0, None) and "ND_CASE_RAN" not in log and re.search(_NOT_SUPPORTED, log) is not None
    assert refused, f"{_ND_SHARD_NOT_REFUSED}: exit {rc}\n{log[-3000:]}"


# A tensor-scalar op with an ND-sharded operand a and a sharded memory_config with no shard spec. The output spec then
# takes a's 2D shard spec, so compute_output_specs must skip an a that has none. The child is a fixed script.
_ND_SPECLESS_OUT_ARM_SRC = """
import torch, ttnn

device = ttnn.open_device(device_id=0)
try:
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))})
    spec = ttnn.NdShardSpec(ttnn.Shape([2, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR)
    a = ttnn.from_torch(torch.rand((4, 64, 64)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.MemoryConfig(ttnn.BufferType.L1, spec))
    ttnn.experimental.quasar.add(a, 1.5, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
finally:
    ttnn.close_device(device)
print("ND_CASE_RAN")
"""


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_nd_sharded_operand_beside_a_specless_sharded_output_is_refused():
    """add(a, 1.5) with a in an ND shard spec and a specless L1 height-sharded memory_config raises the "not supported"
    error, and nothing else. The child must exit nonzero, print no "ND_CASE_RAN", and show the error."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TTNN_QSR_")}
    env["TTNN_QSR_NATIVE"] = "1"
    try:
        p = subprocess.run(
            [sys.executable, "-c", _ND_SPECLESS_OUT_ARM_SRC], env=env, capture_output=True, text=True, timeout=240
        )
        rc, log = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        rc, log = None, "the child ran for more than 240 s"
    refused = rc not in (0, None) and "ND_CASE_RAN" not in log and re.search(_NOT_SUPPORTED, log) is not None
    assert refused, f"{_ND_SHARD_NOT_REFUSED}: exit {rc}\n{log[-3000:]}"


# --- bf16 and fp32 output formats -------------------------------------------------------------------------------------
#
# The native factory writes fp32 operands' result as bf16, and bf16 operands' result as fp32, where the chain allows it.
# A narrowing output (fp32 in, bf16 out) runs the fp32 program, then a TYPECAST post activation on the SFPU, which
# rounds to nearest even. A widening output (bf16 in, fp32 out) runs the whole program with a 32-bit DST: the FPU then
# keeps its aligned sum unrounded, and the SFPU keeps its fp32 result. A widening output is admitted only where the
# chain has no approximate SFPU step, so not for logaddexp, logaddexp2, bias_gelu, hypot or pow;
# test_native_refused_op_raises checks the refusal for logaddexp, logaddexp2 and bias_gelu. Each case compares its
# output with the model of its chain. The operands and the output
# have different tile sizes (4,096 B and 2,048 B), so add (FPU) and multiply (SFPU) also run at the placements that
# borrow an operand or move it in its own pages.

# divide's bound in each output format, from _ULP: production's 1 ULP in bf16; in fp32 the Quasar SFPU divide is 2 ULP
# from torch, wider than production's bound.
_FORMAT_DIVIDE_ULP = {"bfloat16": _ULP[ttnn.bfloat16]["divide"], "float32": _ULP[ttnn.float32]["divide"]}


def _format_model(device, op, a, b, out_dtype):
    """The output of `op` from the device operands a and b (float32 tensors that the input format holds exactly), in
    the output's torch format. fp32 in: the fp32 chain, then rounded to bf16. bf16 in: the chain with a 32-bit DST."""
    widening = out_dtype == "float32"
    if op in ("logical_and", "logical_or", "logical_xor"):
        x, y = a != 0, b != 0
        result = {"logical_and": x & y, "logical_or": x | y, "logical_xor": x ^ y}[op].float()
    elif op == "ldexp":
        result = (a.double() * torch.exp2(b.double())).float()
    elif op in ("add", "subtract", "rsub"):
        x, y = {"add": (a, b), "subtract": (a, -b), "rsub": (-a, b)}[op]
        result = _fpu_aligned_sum(x, y) if widening else x + y
    elif op == "multiply":
        result = a * b
    elif op == "divide":
        result = a / b  # held to _FORMAT_DIVIDE_ULP, not exact
    elif op == "remainder":
        result = torch.remainder(a.double(), b.double()).float()
    elif op == "squared_difference":
        d = _fpu_aligned_sum(a, -b) if widening else a - b
        result = d * d
    elif op in _COMPARES:
        result = _COMPARES[op](a, b).float()
    elif op in ("logaddexp", "logaddexp2"):
        exp, log = (ttnn.exp2, ttnn.log2) if op == "logaddexp2" else (ttnn.exp, ttnn.log)
        result = _device_unary(
            device,
            log,
            _device_unary(device, exp, a, ttnn.float32) + _device_unary(device, exp, b, ttnn.float32),
            ttnn.float32,
        )
    else:
        raise ValueError(op)
    return result.to(torch.float32 if widening else torch.bfloat16)


def _dram_width_shards(device, shard_shape):
    """Width shards over every DRAM bank. The shard grid of a DRAM tensor is in DRAM-bank coordinates."""
    g = device.dram_grid_size()
    banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    spec = ttnn.ShardSpec(banks, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


# placement -> (shape, the memory configs of a, b and the output, built on the device).
# l1: the native factory borrows each operand's slice of its L1 bank, a and the output with different page sizes.
# l1_height_33: shards of 33 tiles on two clusters: 32 borrowed and 1 through the tail rings; the second shard holds 32
#   real tiles.
# dram_width: DRAM shards over the NoC.
# mixed: a and the output borrow their L1 slices, and b moves over the NoC from its DRAM pages.
_FORMAT_PLACEMENTS = {
    "l1": (_CHAIN_SHAPE, lambda d: (ttnn.L1_MEMORY_CONFIG,) * 3),
    "l1_height_33": (
        (65 * 32, 32),
        lambda d: (
            ttnn.create_sharded_memory_config(
                (33 * 32, 32),
                core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
                strategy=ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            ),
        )
        * 3,
    ),
    "dram_width": (_CHAIN_SHAPE, lambda d: (_dram_width_shards(d, [12 * 32, 12 * 32]),) * 3),
    "mixed": (_CHAIN_SHAPE, lambda d: (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)),
}

_RELU = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
# (op, input dtype, output dtype, form, activation). A form is one of _CHAIN_TABLE's (tt, ts, row, col, scalar) or a
# placement of _FORMAT_PLACEMENTS. The activation is a RELU on "a", "b", "ab" or the result ("post"), or none ("").
_FORMAT_CASES = (
    [(op, "float32", "bfloat16", "tt", "") for op in ("add", "subtract", "multiply", "divide", "logical_and")]
    + [
        (op, "float32", "bfloat16", "tt", "")
        for op in ("logical_or", "logical_xor", "ldexp", "logaddexp", "logaddexp2")
    ]
    + [(op, "float32", "bfloat16", "tt", "") for op in ("squared_difference", "rsub", "lt", "eq")]
    + [(op, "float32", "bfloat16", "tt", pre) for op in ("add", "multiply") for pre in ("a", "b", "ab")]
    + [("add", "float32", "bfloat16", "tt", "post")]
    + [(op, "float32", "bfloat16", "ts", pre) for op in ("add", "subtract", "multiply") for pre in ("", "a")]
    + [(op, "float32", "bfloat16", "ts", "") for op in ("divide", "remainder")]
    + [(op, "float32", "bfloat16", form, "") for op in ("add", "multiply") for form in ("row", "col", "scalar")]
    + [(op, "bfloat16", "float32", "tt", "") for op in ("add", "subtract", "rsub", "multiply", "divide")]
    + [(op, "bfloat16", "float32", "tt", "") for op in ("logical_and", "logical_or", "logical_xor", "ldexp")]
    + [(op, "bfloat16", "float32", "tt", "") for op in ("squared_difference", "lt", "eq")]
    + [(op, "bfloat16", "float32", form, "") for op in ("add", "multiply") for form in ("ts", "row", "col", "scalar")]
    + [(op, "bfloat16", "float32", "ts", "") for op in ("divide", "remainder")]
    + [("logical_and", "bfloat16", "float32", "row", "")]
    + [
        (op, i, o, placement, "")
        for op in ("add", "multiply")
        for i, o in (("float32", "bfloat16"), ("bfloat16", "float32"))
        for placement in _FORMAT_PLACEMENTS
    ]
)
_FORMAT_DOMAIN = {
    "logical_and": "logical",
    "logical_or": "logical",
    "logical_xor": "logical",
    "ldexp": "ldexp",
    "divide": "div",
    "remainder": "div",
    "lt": "cmp",
    "eq": "cmp",
}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize(
    "op, in_dtype, out_dtype, form, pre",
    _FORMAT_CASES,
    ids=["-".join([op, i, "to", o, f] + ([f"relu_{p}"] if p else [])) for op, i, o, f, p in _FORMAT_CASES],
)
def test_native_output_formats_match_the_model(device, op, in_dtype, out_dtype, form, pre):
    """The op runs native with the other output format, and its output equals the model of its chain (divide: within
    its bound)."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    domain = _FORMAT_DOMAIN.get(op, "signed")
    if form in _FORMAT_PLACEMENTS:
        shape, memory = _FORMAT_PLACEMENTS[form]
        a_mem, b_mem, out_mem = memory(device)
        a, b = _chain_operands(domain, shape, shape)
    else:
        a_mem = b_mem = out_mem = ttnn.DRAM_MEMORY_CONFIG
        a, b = _chain_operands(domain, _CHAIN_SHAPE, _CHAIN_B_SHAPE["tt" if form == "ts" else form])
    cfg = dict(dtype=getattr(ttnn, in_dtype), layout=ttnn.TILE_LAYOUT, device=device)
    ta = ttnn.from_torch(a, memory_config=a_mem, **cfg)
    a_held = ttnn.to_torch(ta).float()
    if form == "ts":
        tb = _CHAIN_SCALAR[domain]
        b_held = torch.full((1, 1), tb).to(torch.float32 if in_dtype == "float32" else torch.bfloat16).float()
    else:
        tb = ttnn.from_torch(b, memory_config=b_mem, **cfg)
        b_held = ttnn.to_torch(tb).float()
    kwargs = {"dtype": getattr(ttnn, out_dtype), "memory_config": out_mem}
    if "a" in pre:
        kwargs["input_tensor_a_activations"] = _RELU
        a_held = torch.relu(a_held)
    if "b" in pre:
        kwargs["input_tensor_b_activations"] = _RELU
        b_held = torch.relu(b_held)
    if pre == "post":
        kwargs["activations"] = _RELU
    out = getattr(ttnn.experimental.quasar, op)(ta, tb, **kwargs)
    got = ttnn.to_torch(out)
    assert got.dtype == (torch.float32 if out_dtype == "float32" else torch.bfloat16), f"the output is {got.dtype}"
    a_full, b_full = torch.broadcast_tensors(a_held, b_held)
    golden = _format_model(device, op, a_full, b_full, out_dtype)
    if pre == "post":
        golden = torch.relu(golden)
    differ = _matches_none(got, [golden], _FORMAT_DIVIDE_ULP[out_dtype] if op == "divide" else 0)
    assert int(differ.sum()) == 0, f"{int(differ.sum())} of {differ.numel()} elements differ from the model"


# Special values through each conversion, written as raw bits where a float cannot be typed. Narrowing: add(a, 0) with
# fp32 a, so the TYPECAST rounds a itself: Inf, NaN, the largest fp32 value (it rounds up to the bf16 Inf), exact bf16
# ties to even down and up, values just above and below a tie, fp32 subnormals and the zeros. Widening: bf16 a and b
# with Inf, NaN and zeros beside finite values, through the FPU's aligned sum in a 32-bit DST.
_F32_BITS = [
    0x7F800000,  # +Inf
    0xFF800000,  # -Inf
    0x7FC00000,  # NaN
    0x7F7FFFFF,  # the largest fp32 value
    0x3F808000,  # 1 + 2^-8: a tie, rounds down to the even 1.0
    0x3F818000,  # 1 + 3 * 2^-8: a tie, rounds up to the even 1 + 2^-6
    0x3F808001,  # just above a tie
    0x3F807FFF,  # just below a tie
    0x00000001,  # the smallest fp32 subnormal
    0x80400000,  # a negative fp32 subnormal
    0x00000000,  # +0
    0x80000000,  # -0
    0x3FC00000,  # 1.5
    0xC0000000,  # -2
]
_BF16_SPECIAL = [math.inf, -math.inf, math.nan, 0.0, -0.0, 1.5, -2.0, 3.0e38, -1.0e-38, 7.0]


def _special_tile(values, dtype):
    """One 32x32 tile: `values`, repeated to fill it."""
    n = 32 * 32
    reps = -(-n // len(values))
    return torch.tensor((values * reps)[:n], dtype=dtype).reshape(32, 32)


# Quasar flushes the fp32 subnormal that bf16 can hold (0x80400000) to zero on the narrowing path, where torch keeps
# it: the indices of the tile that hold it, as measured on ttsim v1.16.0. The other subnormal rounds to zero in both.
_NARROWING_SPECIAL_WRONG = [i for i in range(32 * 32) if _F32_BITS[i % len(_F32_BITS)] == 0x80400000]
_SUBNORMAL_FLUSH = pytest.mark.xfail(
    raises=_WrongOutput,
    strict=True,
    reason="Quasar flushes an fp32 subnormal to zero on the narrowing path; torch keeps it in bf16",
)


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("direction", [pytest.param("narrowing", marks=_SUBNORMAL_FLUSH), "widening"])
def test_native_output_formats_special_values(device, direction):
    """Special values through the output conversion run native, and equal the model; NaN matches NaN, zero signs are
    ignored. The narrowing case differs on exactly the predicted elements (_NARROWING_SPECIAL_WRONG)."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    if direction == "narrowing":
        a = _special_tile([v - (1 << 32) if v >= 1 << 31 else v for v in _F32_BITS], torch.int32).view(torch.float32)
        b = torch.zeros_like(a)
        in_dtype, out_dtype = ttnn.float32, ttnn.bfloat16
    else:
        a = _special_tile(_BF16_SPECIAL, torch.float32)
        b = torch.roll(a, 1, dims=1)
        in_dtype, out_dtype = ttnn.bfloat16, ttnn.float32
    cfg = dict(dtype=in_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ta, tb = ttnn.from_torch(a, **cfg), ttnn.from_torch(b, **cfg)
    a_held, b_held = ttnn.to_torch(ta).float(), ttnn.to_torch(tb).float()
    out = ttnn.experimental.quasar.add(ta, tb, dtype=out_dtype)
    got = ttnn.to_torch(out)
    golden = (a_held + b_held).to(torch.bfloat16) if direction == "narrowing" else _fpu_aligned_sum(a_held, b_held)
    wrong = torch.nonzero(_matches_none(got, [golden]).flatten()).flatten().tolist()
    predicted = _NARROWING_SPECIAL_WRONG if direction == "narrowing" else []
    assert wrong == predicted, f"{len(wrong)} elements differ from the model, the prediction is {len(predicted)}"
    if wrong:
        raise _WrongOutput(f"{len(wrong)} elements differ, as predicted")


# --- where with two tensors and one scalar ----------------------------------------------------------------------------
#
# ttnn.experimental.quasar.where runs where(c, s, t) (WHERE_TST) and where(c, t, s) (WHERE_TTS), two tensors (the
# condition c and the value t) and one scalar s, on the native factory: the SFPU kernel copies c and t into DST, fills s
# into a third DST slot, and selects. The native gate admits where with c, t and the output all bf16, all fp32, or in
# the MX classes (an MX c or t beside the same MX format or bf16, and an MX output from an MX t or a preallocated MX
# output beside a bf16 t); c and t with the outer-dim broadcast and the ROW, COL, SCALAR and VALUE broadcasts of c or of
# t and the two mixes; each operand interleaved, an L1 shard (borrowed, with the tail rings) or a DRAM shard. It refuses
# a bf16 and fp32 mix, two MX formats, MX beside fp32, int32, bfloat8_b and row-major. s reaches DST as the datum of t:
# unrounded beside an fp32 t, rounded to bf16 to nearest even beside a bf16 or MX t (torch's result for a Python
# scalar). where selects a value and computes none, so the model is torch.where on the device operands, exact. The form
# of three tensors (TTT) and the form of one tensor and two scalars (TSS) run the mainline ttnn.where; the OFT
# test_where runs them through this entry.
#
# Each test compares outside the assert: _where_expect compares the count and a sha256 of the differing indices with
# the prediction and calls pytest.fail with a short message, so a large mismatch fails in seconds. A case that the
# known defect D1 makes wrong is a strict expected failure that predicts the count and the sha256 of its differing
# indices (_WHERE_D1, _WHERE_BCAST_SPECIAL, _WHERE_MX_SPECIAL).

_WHERE_DTYPES = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}

# 1312 tiles: 41 per cluster on the NoC path, so the four compute threads take 11, 10, 10 and 10 tiles, in batches of 2
# (bf16) and 1 (fp32), and in bf16 a last batch of 1.
_WHERE_SHAPE = (32 * 32, 41 * 32)
# placement -> (the memory config of c, of t, and the memory_config argument; None passes none)
_WHERE_PLACEMENTS = {
    "l1": (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    "dram": (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    # With no memory_config the output takes t's memory config, as the mainline ttnn.where does.
    "mixed": (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, None),
}
# The bit patterns of the special-value case, per dtype. bf16: +0, -0, +inf, -inf, NaN, 1.5, -2, the largest finite
# value, the smallest subnormals of both signs, the largest subnormal, the smallest normal and 1.0. fp32: +0, -0, +inf,
# -inf, NaN, 1.5, -2, the largest finite value, the smallest subnormals of both signs, the largest subnormal, a
# subnormal that bf16 holds and its negative, the smallest normal, 1.0, 1/3 (low mantissa bits), 1 + 2^-23 (the last
# mantissa bit) and 1 + 2^-8 (a bf16 tie). c takes them in order, and t takes them one element later, so each value is a
# condition, a selected value and a value not selected.
_WHERE_SPECIAL_BITS = {
    "bf16": [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x3FC0, 0xC000, 0x7F7F, 0x0001, 0x8001, 0x007F, 0x0080, 0x3F80],
    "fp32": [
        0x00000000,
        0x80000000,
        0x7F800000,
        0xFF800000,
        0x7FC00000,
        0x3FC00000,
        0xC0000000,
        0x7F7FFFFF,
        0x00000001,
        0x80000001,
        0x007FFFFF,
        0x00400000,
        0x80400000,
        0x00800000,
        0x3F800000,
        0x3EAAAAAB,
        0x3F800001,
        0x3F808000,
    ],
}
# The scalars of each kind. random: 2.5, which bf16 holds. rounding, bf16: 1/3 rounds up to 0x3EAB; 1 + 2^-8 is a tie
# that rounds down to the even 1.0, and 1 + 3 * 2^-8 a tie that rounds up to the even 1 + 2^-6 (truncation gives
# 0x3EAA, 1.0 and 1 + 2^-7). rounding, fp32: 1/3 (0x3EAAAAAB), 1 + 2^-20 (0x3F800008) and 1 + 2^-8 (0x3F808000) must
# reach DST unrounded; a bf16 rounding gives 0x3EAB0000, 1.0 and 1.0.
_WHERE_SCALARS = {
    ("bf16", "random"): (2.5,),
    ("fp32", "random"): (2.5,),
    ("bf16", "rounding"): (1 / 3, 1 + 2**-8, 1 + 3 * 2**-8),
    ("fp32", "rounding"): (1 / 3, 1 + 2**-20, 1 + 2**-8),
}
# The known defect D1, by the model of _where_d1_wrong. Quasar's where reads a condition by its bits: in bf16 as true
# where its sign bit is set or its exponent is not 0, so -0 and a negative subnormal read as true and a positive
# subnormal as false; in fp32 as true where any bit is set, so -0 reads as true. torch reads -0 as false and every
# subnormal as true. A subnormal value or scalar that the where selects comes out as the zero of its sign, which torch
# keeps. Measured on ttsim v1.17.0: the bf16 model on the native where (goal 1); the fp32 condition, value and scalar on
# the where_tss kernel and the native SFPU kernel (the memo's probes P1, P2 and P5); every broadcast path reads and
# keeps the bits as the copy does (probes B1 and B2, debug/where-goal2/probes). The special case runs s = -inf, and in
# fp32 also the smallest subnormals +-2^-149, which flush.
# (dtype, form) -> ((s, (count, the first 16 hex digits of the sha256 of the differing indices)), ...). The bf16
# entries are measured; the fp32 entries come from the model.
_WHERE_D1 = {
    ("bf16", "tst"): ((-math.inf, (945, "b0bdd0a7492de0e0")),),
    ("bf16", "tts"): ((-math.inf, (1575, "4d1b2375d1e185f6")),),
    ("fp32", "tst"): (
        (-math.inf, (236, "e3d0cf88b6e93237")),
        (2.0**-149, (3648, "114358e0d8d44ab4")),
        (-(2.0**-149), (3648, "114358e0d8d44ab4")),
    ),
    ("fp32", "tts"): (
        (-math.inf, (1357, "2d8b94c9a8676abe")),
        (2.0**-149, (1585, "c95bc5b5484e5fc0")),
        (-(2.0**-149), (1585, "c95bc5b5484e5fc0")),
    ),
}
# (dtype, form, placement, kind). Every placement runs random operands. The special values and the rounded scalars run
# in DRAM: the placement changes only where the operands sit, not the copy, the fill, the select or the pack.
_WHERE_CASES = [
    (dtype, form, placement, "random")
    for dtype in _WHERE_DTYPES
    for form in ("tst", "tts")
    for placement in _WHERE_PLACEMENTS
] + [
    (dtype, form, "dram", kind)
    for dtype in _WHERE_DTYPES
    for kind in ("special", "rounding")
    for form in ("tst", "tts")
]
_WHERE_SPECIAL_XFAIL = pytest.mark.xfail(
    raises=_WrongOutput,
    strict=True,
    reason="D1, tt-metal#56522: Quasar where reads a -0 condition (in bf16 also a negative subnormal one) as true and a "
    "positive bf16 subnormal one as false, and flushes a selected subnormal value or scalar",
)


def _where_digest(indices):
    """(count, the first 16 hex digits of the sha256) of flat indices, sorted, as little-endian int64 bytes."""
    ordered = torch.as_tensor(indices, dtype=torch.int64).flatten().sort().values.contiguous()
    return int(ordered.numel()), hashlib.sha256(ordered.numpy().astype("<i8").tobytes()).hexdigest()[:16]


_WHERE_EXACT = _where_digest([])


def _where_wrong(got, golden):
    """The flat indices where got differs from golden at 0 ULP: NaN matches NaN, and zero signs are ignored."""
    return torch.nonzero(_matches_none(got, [golden.to(got.dtype)]).flatten()).flatten()


def _where_expect(wrong, predicted, what, model=None):
    """The count of `wrong`, the differing flat indices, when their (count, digest) is the prediction; else the test
    fails with a short message: the count, the digest, the first indices, and against the D1 `model` (indices) the first
    unexpected and the first missing ones. The compare runs outside the assert, so a large mismatch fails in seconds."""
    wrong = torch.as_tensor(wrong, dtype=torch.int64).flatten()
    found = _where_digest(wrong)
    if found == tuple(predicted):
        return found[0]
    message = (
        f"{what}: {found[0]} elements differ (sha256 {found[1]}), the prediction is {predicted[0]} (sha256 "
        f"{predicted[1]}); the first: {wrong[:8].tolist()}"
    )
    if model is not None:
        model = torch.as_tensor(model, dtype=torch.int64).flatten()
        unexpected = wrong[~torch.isin(wrong, model)][:8].tolist()
        missing = model[~torch.isin(model, wrong)][:8].tolist()
        message += f"; against the D1 model, unexpected {unexpected} and missing {missing}"
    pytest.fail(message, pytrace=False)


def _where_scalar(s, dtype):
    """s as DST holds it, as float32: the C++ float of s, unrounded beside an fp32 t, else rounded to bf16 to nearest
    even. An int converts to float to nearest even first, as torch does."""
    held = torch.tensor(s, dtype=torch.float32)
    return held if dtype == "fp32" else held.to(torch.bfloat16).float()


def _where_golden(c, t, s, form):
    """torch.where(c != 0, s, t) for where(c, s, t), and torch.where(c != 0, t, s) for where(c, t, s), in float32."""
    c, t = c.float(), t.float()
    return torch.where(c != 0, s, t) if form == "tst" else torch.where(c != 0, t, s)


def _where_d1_wrong(c, t, s, form):
    """The sorted flat indices where Quasar's where differs from torch's on these operands, by the D1 model above. c and
    t hold the operands as the device holds them (bf16 or fp32, broadcast to the output's shape), and s is the scalar as
    DST holds it. NaN matches NaN, and zero signs are ignored, as in _where_wrong."""
    if c.dtype == torch.bfloat16:
        view, mask, sign, exp = torch.int16, 0xFFFF, 0x8000, 0x7F80
    else:
        view, mask, sign, exp = torch.int32, 0xFFFFFFFF, 0x80000000, 0x7F800000
    c, t = torch.broadcast_tensors(c, t)

    def raw(x):
        return x.to(c.dtype).contiguous().view(view).to(torch.int64) & mask

    c_bits, t_bits = raw(c), raw(t)
    s_bits = torch.full_like(c_bits, int(raw(torch.as_tensor(s).reshape(1))[0]))
    magnitude = mask ^ sign
    torch_true = (c_bits & magnitude) != 0
    quasar_true = (((c_bits & sign) != 0) | ((c_bits & exp) != 0)) if view == torch.int16 else c_bits != 0
    flushed = lambda b: torch.where((b & exp) == 0, b & sign, b)
    true_value, false_value = (s_bits, t_bits) if form == "tst" else (t_bits, s_bits)
    want = torch.where(torch_true, true_value, false_value)
    got = torch.where(quasar_true, flushed(true_value), flushed(false_value))
    nan = lambda b: ((b & exp) == exp) & ((b & magnitude & ~exp) != 0)
    zero = lambda b: (b & magnitude) == 0
    same = (want == got) | (nan(want) & nan(got)) | (zero(want) & zero(got))
    return torch.nonzero(~same.flatten()).flatten()


def _where_bits(bits, shape, dtype):
    """A float32 tensor of `shape` whose elements take the `dtype` bit patterns `bits` in order, cyclically."""
    n = math.prod(shape)
    width = 16 if dtype == "bf16" else 32
    signed = [v - (1 << width) if v >= 1 << (width - 1) else v for v in (bits[i % len(bits)] for i in range(n))]
    if dtype == "bf16":
        return torch.tensor(signed, dtype=torch.int16).view(torch.bfloat16).float().reshape(shape)
    return torch.tensor(signed, dtype=torch.int32).view(torch.float32).reshape(shape)


def _where_operands(kind, seed=0, dtype="bf16"):
    """c and t as float32 tensors that the dtype holds exactly. The random c is 0 in about half of its elements and a
    random normal value of either sign elsewhere; in fp32 every random value uses the low mantissa bits."""
    if kind == "special":
        c = _where_bits(_WHERE_SPECIAL_BITS[dtype], (64, 64), dtype)
        return c, torch.roll(c, 1, dims=-1)
    shape = _WHERE_SHAPE if kind == "random" else (64, 64)
    g = torch.Generator().manual_seed(seed)
    c = torch.where(torch.rand(shape, generator=g) > 0.5, torch.randn(shape, generator=g), torch.zeros(shape))
    t = torch.randn(shape, generator=g)
    if dtype == "fp32":
        return c, t
    return c.to(torch.bfloat16).float(), t.to(torch.bfloat16).float()


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize(
    "dtype, form, placement, kind",
    [pytest.param(*case, marks=_WHERE_SPECIAL_XFAIL if case[3] == "special" else ()) for case in _WHERE_CASES],
    ids=["-".join(case) for case in _WHERE_CASES],
)
def test_native_where_with_a_scalar_is_exact(device, dtype, form, placement, kind):
    """where with two tensors and one scalar runs native, and equals torch.where on the device operands, with the scalar
    as DST holds it (_where_scalar), exactly. NaN matches NaN, and zero signs are ignored. The output takes the
    memory_config argument, else t's memory config. The rounding and special cases run their scalars one after another.
    The special case differs on exactly the predicted elements (_WHERE_D1)."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    c_mem, t_mem, out_mem = _WHERE_PLACEMENTS[placement]
    c, t = _where_operands(kind, dtype=dtype)
    cfg = dict(dtype=_WHERE_DTYPES[dtype], layout=ttnn.TILE_LAYOUT, device=device)
    tc = ttnn.from_torch(c, memory_config=c_mem, **cfg)
    tt_ = ttnn.from_torch(t, memory_config=t_mem, **cfg)
    c_held, t_held = ttnn.to_torch(tc), ttnn.to_torch(tt_)
    kwargs = {} if out_mem is None else {"memory_config": out_mem}
    runs = _WHERE_D1[(dtype, form)] if kind == "special" else [(s, _WHERE_EXACT) for s in _WHERE_SCALARS[(dtype, kind)]]
    differ = 0
    for s, predicted in runs:
        out = ttnn.experimental.quasar.where(*((tc, s, tt_) if form == "tst" else (tc, tt_, s)), **kwargs)
        assert out.memory_config() == (out_mem or t_mem), f"the output took {out.memory_config()}"
        s_held = _where_scalar(s, dtype)
        model = _where_d1_wrong(c_held, t_held, s_held, form) if kind == "special" else None
        wrong = _where_wrong(ttnn.to_torch(out), _where_golden(c_held, t_held, s_held, form))
        differ += _where_expect(wrong, predicted, f"scalar {s}", model)
    if differ:
        raise _WrongOutput(f"{differ} elements differ, as predicted")


# name -> (the dtype of c, the dtype of t, c's shape, t's shape, the placement, the dtype of a preallocated output or
# None). Each is a class of where with a scalar that the native gate refuses, in both forms. The placement is "dram"
# (c and t DRAM interleaved), "row_major" (c and t DRAM interleaved in row-major layout) or "nd_sharded" (c DRAM
# interleaved, t in an L1 ND shard spec that no 2D spec describes, and a DRAM output config, so that only the gate reads
# t's spec). Beside an MX t the output is t's MX format: a preallocated output in bf16, in fp32 or in another MX
# format is refused. MX beside int32 raises the validation's own error (_WHERE_REFUSED_ERRORS).
_WHERE_REFUSED_CASES = {
    "bfloat8_b": ("bfloat8_b", "bfloat8_b", (64, 64), (64, 64), "dram", None),
    "c-float32-t-bfloat16": ("float32", "bfloat16", (64, 64), (64, 64), "dram", None),
    "c-bfloat16-t-float32": ("bfloat16", "float32", (64, 64), (64, 64), "dram", None),
    "float32-out-beside-bfloat16": ("bfloat16", "bfloat16", (64, 64), (64, 64), "dram", "float32"),
    "bfloat16-out-beside-float32": ("float32", "float32", (64, 64), (64, 64), "dram", "bfloat16"),
    "int32": ("int32", "int32", (64, 64), (64, 64), "dram", None),
    "row-major": ("bfloat16", "bfloat16", (64, 64), (64, 64), "row_major", None),
    "nd-sharded": ("bfloat16", "bfloat16", (4, 64, 64), (4, 64, 64), "nd_sharded", None),
    "two-mx-formats": ("mxint8", "mxfp4", (64, 64), (64, 64), "dram", None),
    "c-mxint8-t-float32": ("mxint8", "float32", (64, 64), (64, 64), "dram", None),
    "c-float32-t-mxint8": ("float32", "mxint8", (64, 64), (64, 64), "dram", None),
    "mxint8-out-beside-float32": ("float32", "float32", (64, 64), (64, 64), "dram", "mxint8"),
    "bfloat16-out-beside-mxint8": ("mxint8", "mxint8", (64, 64), (64, 64), "dram", "bfloat16"),
    "float32-out-beside-mxint8": ("mxint8", "mxint8", (64, 64), (64, 64), "dram", "float32"),
    "mxfp4-out-beside-mxint8": ("mxint8", "mxint8", (64, 64), (64, 64), "dram", "mxfp4"),
    "c-mxint8-t-int32": ("mxint8", "int32", (64, 64), (64, 64), "dram", None),
}
# name -> the error of a class that the validation refuses before the gate; every other class raises _NOT_SUPPORTED.
_WHERE_REFUSED_ERRORS = {"c-mxint8-t-int32": "MX/integer conversions are not supported yet"}


def _where_refused_tensor(device, dtype, shape, placement):
    """A tensor of a refused class: int32 holds 0, 1 and 2; every other dtype random values in [0, 1)."""
    x = torch.randint(0, 3, shape, dtype=torch.int32) if dtype == "int32" else torch.rand(shape)
    layout = ttnn.ROW_MAJOR_LAYOUT if placement == "row_major" else ttnn.TILE_LAYOUT
    if placement == "nd_sharded":
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))})
        spec = ttnn.NdShardSpec(ttnn.Shape([2, 32, 32]), grid, ttnn.ShardOrientation.ROW_MAJOR)
        mem = ttnn.MemoryConfig(ttnn.BufferType.L1, spec)
    else:
        mem = ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(x, dtype=getattr(ttnn, dtype), layout=layout, device=device, memory_config=mem)


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("form", ["tst", "tts"])
@pytest.mark.parametrize("name", list(_WHERE_REFUSED_CASES))
def test_native_where_refused_raises(device, expect_error, name, form):
    """where with a scalar outside the gate's slice raises the "not supported" error (MX beside int32: the validation's
    own error)."""
    c_dtype, t_dtype, c_shape, t_shape, placement, out_dtype = _WHERE_REFUSED_CASES[name]
    tc = _where_refused_tensor(device, c_dtype, c_shape, "dram" if placement == "nd_sharded" else placement)
    tt_ = _where_refused_tensor(device, t_dtype, t_shape, placement)
    kwargs = {"memory_config": ttnn.DRAM_MEMORY_CONFIG} if placement == "nd_sharded" else {}
    if out_dtype is not None:
        kwargs["output_tensor"] = ttnn.from_torch(
            torch.zeros(t_shape),
            dtype=getattr(ttnn, out_dtype),
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    args = (tc, 1.5, tt_) if form == "tst" else (tc, tt_, 1.5)
    with expect_error(RuntimeError, _WHERE_REFUSED_ERRORS.get(name, _NOT_SUPPORTED)):
        ttnn.experimental.quasar.where(*args, **kwargs)


# The compute batch of where: each tile takes three DST slots, so a 16-bit DST section of 8 slots holds 2 tiles, and a
# 32-bit section of 4 slots holds 1. A set batch above that is refused with its message; a set batch of that size runs
# on _WHERE_SHAPE, where each compute thread runs full batches, and is exact. The child is a fixed script, as
# _ARM_SRC: native_tuning() reads the knobs once per process. ARM_WHERE_DTYPE names the dtype of c, t and the output.
_WHERE_ARM_SRC = """
import os
import torch, ttnn
from tests.ttnn.nightly.unit_tests.operations.experimental.quasar.binary_ng_quasar_test_utils import _matches_none

dtype = getattr(ttnn, os.environ.get("ARM_WHERE_DTYPE", "bfloat16"))
device = ttnn.open_device(device_id=0)
try:
    cfg = dict(dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    g = torch.Generator().manual_seed(0)
    c = (torch.rand((32 * 32, 41 * 32), generator=g) > 0.5).float()
    t = torch.randn((32 * 32, 41 * 32), generator=g)
    tc, tt_ = ttnn.from_torch(c, **cfg), ttnn.from_torch(t, **cfg)
    c_held, t_held = ttnn.to_torch(tc).float(), ttnn.to_torch(tt_).float()
    got = ttnn.to_torch(ttnn.experimental.quasar.where(tc, 2.5, tt_))
    golden = torch.where(c_held != 0, torch.tensor(2.5), t_held).to(got.dtype)
    differ = int(_matches_none(got, [golden]).sum())
finally:
    ttnn.close_device(device)
print("RAN, {} elements differ".format(differ))
"""
# (id, TTNN_QSR_TILES_PER_CYCLE, the dtype, the refusal message or None)
_WHERE_BATCH_ARMS = [
    (
        "batch-4",
        "4",
        "bfloat16",
        "tiles_per_cycle=4 (TTNN_QSR_TILES_PER_CYCLE) exceeds 2, the most the SFPU where kernel runs in a ",
    ),
    ("batch-2", "2", "bfloat16", None),
    (
        "fp32-batch-2",
        "2",
        "float32",
        "tiles_per_cycle=2 (TTNN_QSR_TILES_PER_CYCLE) exceeds 1, the most the SFPU where kernel runs in a 32-bit DST",
    ),
    ("fp32-batch-1", "1", "float32", None),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("arm", _WHERE_BATCH_ARMS, ids=[a[0] for a in _WHERE_BATCH_ARMS])
def test_native_where_batch_fits_the_dst(arm):
    """A where batch above the tiles that a DST section holds (2 in a 16-bit DST, 1 in a 32-bit DST) is refused with its
    message; a batch of that size runs and is exact."""
    _, batch, dtype, message = arm
    env = {k: v for k, v in os.environ.items() if not k.startswith("TTNN_QSR_")}
    env.update({"TTNN_QSR_NATIVE": "1", "TTNN_QSR_TILES_PER_CYCLE": batch, "ARM_WHERE_DTYPE": dtype})
    p = subprocess.run([sys.executable, "-c", _WHERE_ARM_SRC], env=env, capture_output=True, text=True, timeout=300)
    if message is None:
        assert p.returncode == 0 and "RAN, 0 elements differ" in p.stdout, f"{p.stdout}\n{p.stderr[-2000:]}"
    else:
        assert p.returncode != 0, f"the factory ran instead of refusing:\n{p.stdout}"
        assert message in p.stdout + p.stderr, f"refused for another reason:\n{p.stdout}\n{p.stderr[-2000:]}"


# The program cache of where. The scalar is in the program hash and is a runtime arg of the compute kernel, and a cache
# hit sets only the tensor bindings again. So a new scalar must build a new program, and the same scalar again, beside
# new tensors, must reuse its program and stay exact. The cache key compares the scalar's bytes, so -0.0 and +0.0 build
# two programs; the output compare ignores zero signs, as everywhere. In fp32 two scalars that bf16 rounds to one value
# build two programs, and each output keeps its own scalar.
# leg -> (dtype, ((s, the seed of the operands, the programs that the call must build), ...))
_WHERE_CACHE_LEGS = {
    "bf16-scalars": ("bf16", ((2.5, 0, 1), (-1.5, 0, 1), (2.5, 1, 0))),
    "bf16-signed-zeros": ("bf16", ((-0.0, 0, 1), (0.0, 0, 1), (-0.0, 1, 0))),
    "fp32-below-bf16": ("fp32", ((1 / 3, 0, 1), (1 / 3 + 2**-24, 0, 1), (1 / 3, 1, 0))),
}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("legs", list(_WHERE_CACHE_LEGS))
def test_native_where_program_cache_keys_on_the_scalar(device, legs):
    """where(c, s, t) with the three scalars of a leg, the third on new tensors: each call builds the programs that the
    leg names, and each output equals torch.where on its device operands."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    dtype, calls = _WHERE_CACHE_LEGS[legs]
    cfg = dict(
        dtype=_WHERE_DTYPES[dtype], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    # Every call's tensors stay alive to the end, so the third call's new tensors cannot take the first call's addresses.
    alive = []
    for s, seed, new_programs in calls:
        c, t = _where_operands("rounding", seed=seed, dtype=dtype)
        tc, tt_ = ttnn.from_torch(c, **cfg), ttnn.from_torch(t, **cfg)
        c_held, t_held = ttnn.to_torch(tc), ttnn.to_torch(tt_)
        entries = device.num_program_cache_entries()
        out = ttnn.experimental.quasar.where(tc, s, tt_)
        alive += [tc, tt_, out]
        built = device.num_program_cache_entries() - entries
        assert built == new_programs, f"scalar {s}: built {built} programs, expected {new_programs}"
        golden = _where_golden(c_held, t_held, _where_scalar(s, dtype), "tst")
        _where_expect(_where_wrong(ttnn.to_torch(out), golden), _WHERE_EXACT, f"scalar {s}")


# dtype -> the int scalar: -3, which bf16 holds; 16,777,219, which fp32 rounds to nearest even, to 16,777,220.
# Truncation gives 16,777,218 and a bf16 rounding 16,777,216.
_WHERE_INT_SCALARS = {"bf16": -3, "fp32": 16777219}


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("form", ["tst", "tts"])
@pytest.mark.parametrize("dtype", list(_WHERE_INT_SCALARS))
def test_native_where_takes_an_int_scalar(device, dtype, form):
    """A Python int scalar is the float of the same value, rounded to nearest even: where(c, s, t) and where(c, t, s)
    equal torch.where on the device operands with that float, exactly. NaN matches NaN, and zero signs are ignored."""
    cfg = dict(
        dtype=_WHERE_DTYPES[dtype], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    c, t = _where_operands("rounding", dtype=dtype)
    tc, tt_ = ttnn.from_torch(c, **cfg), ttnn.from_torch(t, **cfg)
    c_held, t_held = ttnn.to_torch(tc), ttnn.to_torch(tt_)
    s = _WHERE_INT_SCALARS[dtype]
    out = ttnn.experimental.quasar.where(*((tc, s, tt_) if form == "tst" else (tc, tt_, s)))
    golden = _where_golden(c_held, t_held, _where_scalar(s, dtype), form)
    _where_expect(_where_wrong(ttnn.to_torch(out), golden), _WHERE_EXACT, f"int scalar {s}")


# where on L1 operands whose slices the native factory borrows. Bank k of an L1-interleaved tensor holds its pages
# k, k + 32, k + 64, ..., so 512 tiles leave 16 in each of the 32 banks, which the four compute threads divide: each
# cluster computes its slices in place, 4 tiles per compute thread, in batches of 2 (bf16) or 1 (fp32). The 1312-tile
# cases above leave 41 tiles per bank, which 4 does not divide, so they move every operand over the NoC.
_WHERE_BORROWED_SHAPE = (16 * 32, 32 * 32)
# placement -> (the memory config of c, of t, and of a preallocated output; None passes none). "l1" borrows c, t and
# the output; "mixed" reads c from DRAM and borrows t and the output; "l1-preallocated" borrows an output_tensor too.
_WHERE_BORROWED_PLACEMENTS = {
    "l1": (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, None),
    "mixed": (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, None),
    "l1-preallocated": (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
}
_WHERE_BORROWED_CASES = [
    (dtype, form, placement)
    for dtype in _WHERE_DTYPES
    for form in ("tst", "tts")
    for placement in _WHERE_BORROWED_PLACEMENTS
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize(
    "dtype, form, placement", _WHERE_BORROWED_CASES, ids=["-".join(case) for case in _WHERE_BORROWED_CASES]
)
def test_native_where_on_borrowed_l1_slices_is_exact(device, dtype, form, placement):
    """where with two tensors and one scalar, on L1 operands whose slices the factory borrows, equals torch.where on the
    device operands, with the scalar as DST holds it, exactly. NaN matches NaN, and zero signs are ignored. The output
    takes t's memory config, and a preallocated output is the tensor that where writes."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    c_mem, t_mem, out_mem = _WHERE_BORROWED_PLACEMENTS[placement]
    shape = _WHERE_BORROWED_SHAPE
    g = torch.Generator().manual_seed(2)
    c = torch.where(torch.rand(shape, generator=g) > 0.5, torch.randn(shape, generator=g), torch.zeros(shape))
    t = torch.randn(shape, generator=g)
    cfg = dict(dtype=_WHERE_DTYPES[dtype], layout=ttnn.TILE_LAYOUT, device=device)
    tc = ttnn.from_torch(c, memory_config=c_mem, **cfg)
    tt_ = ttnn.from_torch(t, memory_config=t_mem, **cfg)
    c_held, t_held = ttnn.to_torch(tc), ttnn.to_torch(tt_)
    s = 2.5
    kwargs = {}
    if out_mem is not None:
        kwargs["output_tensor"] = ttnn.from_torch(torch.zeros(shape), memory_config=out_mem, **cfg)
    out = ttnn.experimental.quasar.where(*((tc, s, tt_) if form == "tst" else (tc, tt_, s)), **kwargs)
    if out_mem is not None:
        assert out.buffer_address() == kwargs["output_tensor"].buffer_address(), "where did not write output_tensor"
    assert out.memory_config() == t_mem, f"the output took {out.memory_config()}"
    golden = _where_golden(c_held, t_held, _where_scalar(s, dtype), form)
    _where_expect(_where_wrong(ttnn.to_torch(out), golden), _WHERE_EXACT, f"{dtype} {placement}")


# --- where: broadcasts, in the shard arm ------------------------------------------------------------------------------
#
# Each case is a _SHARD_ARM_SRC entry with the option "where" (the form) and, for fp32, "dtype". a is c and b is t. The
# child checks the modes, the walk and the output against torch.where on the device operands, exactly, in each
# configuration of _WHERE_BCAST_CONFIGS. The rule runs R = C = 4 and the where batch of 2 (bf16) or 1 (fp32); R1C1W1
# puts every tile of a cluster on one compute thread, so its batches of 2 hold two tiles of one held run or cross a
# change; R1C4W1 and R2C4W2 are the counter pairings that the other held tests run. A ROW c or t goes into its DST slot
# with unary_bcast<ROW> in bf16, and the reader fills it in fp32. A COL or SCALAR operand is held: expanded once per
# page change, and copied from entry 0 for every tile. A VALUE operand is one ring entry. The form decides the DST slot
# of t and of s, not of c, so a broadcast of c runs one form per dtype, and a broadcast of t runs both.
_WHERE_BCAST_CONFIGS = {
    "rule": {},
    "R1C1W1": _threads(1, 1, 1),
    "R1C4W1": _threads(1, 4, 1),
    "R2C4W2": _threads(2, 4, 2),
}


def _where_bcast(name, c_shape, t_shape, modes, form, dtype="bf16", **opts):
    """A _SHARD_ARM_SRC entry for where(c, s, t) ("tst") or where(c, t, s) ("tts") with c of c_shape and t of t_shape,
    named name/dtype/form."""
    if dtype == "fp32":
        opts["dtype"] = "float32"
    return _bcast(f"{name}/{dtype}/{form}", c_shape, t_shape, modes, where=form, **opts)


# The outer-dim broadcast: c or t, or both, is 1 in a dim above the last two. The reader reads the operand through its
# Map, so the compute runs FULL tiles. On the NoC path in DRAM, with a rank-7 output (c broadcasts dim -6 and t dim -5;
# rank 7 takes no broadcast of dim -7) and partial tiles; in L1, where the bank anchor borrows only the operands of the
# output's shape (128 tiles, 4 in each bank).
_WHERE_OUTER = [
    _where_bcast("outer_t", _OUTER_SHAPE, [1, 3, 64, 160], _modes(b_outer=True), "tst", walk=_NOC_WALK),
    _where_bcast("outer_t", _OUTER_SHAPE, [2, 1, 64, 160], _modes(b_outer=True), "tts", walk=_NOC_WALK),
    _where_bcast("outer_t", _OUTER_SHAPE, [1, 1, 64, 160], _modes(b_outer=True), "tst", "fp32", walk=_NOC_WALK),
    _where_bcast(
        "outer_t_L1",
        [2, 1, 64, 1024],
        [1, 1, 64, 1024],
        _modes(b_outer=True),
        "tts",
        "fp32",
        a=_IL1,
        b=_IL1,
        out=_IL1,
        walk=_ANCHORED_WALK,
    ),
    _where_bcast("outer_c", [1, 3, 64, 160], _OUTER_SHAPE, _modes(a_outer=True), "tts", walk=_NOC_WALK),
    _where_bcast("outer_c", [2, 1, 64, 160], _OUTER_SHAPE, _modes(a_outer=True), "tst", "fp32", walk=_NOC_WALK),
    _where_bcast("outer_c", [1, 1, 64, 160], _OUTER_SHAPE, _modes(a_outer=True), "tts", "fp32", walk=_NOC_WALK),
    _where_bcast(
        "outer_c_L1",
        [1, 1, 64, 1024],
        [2, 1, 64, 1024],
        _modes(a_outer=True),
        "tst",
        a=_IL1,
        b=_IL1,
        out=_IL1,
        walk=_B_ANCHORED_WALK,
    ),
    _where_bcast(
        "outer_both", [2, 1, 64, 160], [1, 3, 64, 160], _modes(a_outer=True, b_outer=True), "tst", walk=_NOC_WALK
    ),
    _where_bcast(
        "outer_both",
        [2, 1, 64, 160],
        [1, 3, 64, 160],
        _modes(a_outer=True, b_outer=True),
        "tts",
        "fp32",
        walk=_NOC_WALK,
    ),
    _where_bcast(
        "outer_both_rank7",
        [2, 1, 2, 1, 2, 64, 64],
        [2, 3, 1, 1, 2, 64, 64],
        _modes(a_outer=True, b_outer=True),
        "tts",
        walk=_NOC_WALK,
    ),
    _where_bcast(
        "outer_both_partial",
        [2, 1, 50, 70],
        [1, 3, 50, 70],
        _modes(a_outer=True, b_outer=True),
        "tst",
        "fp32",
        walk=_NOC_WALK,
    ),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_WHERE_BCAST_CONFIGS.items()), ids=list(_WHERE_BCAST_CONFIGS))
def test_native_where_outer_broadcast_matches_the_oracle(name, knobs):
    """where with c, t or both broadcast in an outer dim runs native, in bf16 and fp32 and both forms, and equals
    torch.where on the device operands, exactly. A Map that reads the wrong slab gives another row of c or t."""
    p = _run_shard_arm(_WHERE_OUTER, timeout=1800, knobs=knobs)
    _check_arm(p, f"where outer broadcast, {name}")


# The subtile broadcasts on _OUTER_SHAPE, 60 tiles over the NoC: ROW, COL, SCALAR and VALUE of c (one form per dtype)
# and of t (both forms), and the two mixes, a ROW and a COL operand (both forms). The SCALAR and COL operands change their
# held page at each (N, C) slab and each tile row. col_t_split puts c and the output in two height shards of 40 x 6
# tiles, which the anchor borrows, beside a COL t that moves: each compute thread walks 60 tiles in rows of 6, so its
# batches of 2 end early where a held change falls inside them.
_WHERE_SUBTILE = [
    _where_bcast(name, c_shape, t_shape, modes, form, dtype, walk=_NOC_WALK)
    for name, c_shape, t_shape, modes, forms in (
        ("row_c", [2, 3, 1, 160], _OUTER_SHAPE, _modes(a="ROW"), {"bf16": ("tst",), "fp32": ("tts",)}),
        ("col_c", [2, 3, 64, 1], _OUTER_SHAPE, _modes(a="COL"), {"bf16": ("tts",), "fp32": ("tst",)}),
        ("scalar_c", [2, 3, 1, 1], _OUTER_SHAPE, _modes(a="SCALAR"), {"bf16": ("tst",), "fp32": ("tts",)}),
        ("value_c", [1, 1], _OUTER_SHAPE, _modes(a="VALUE"), {"bf16": ("tts",), "fp32": ("tst",)}),
        ("row_t", _OUTER_SHAPE, [2, 3, 1, 160], _modes(b="ROW"), {"bf16": ("tst", "tts"), "fp32": ("tst", "tts")}),
        ("col_t", _OUTER_SHAPE, [2, 3, 64, 1], _modes(b="COL"), {"bf16": ("tst", "tts"), "fp32": ("tst", "tts")}),
        ("scalar_t", _OUTER_SHAPE, [2, 3, 1, 1], _modes(b="SCALAR"), {"bf16": ("tst", "tts"), "fp32": ("tst", "tts")}),
        ("value_t", _OUTER_SHAPE, [1, 1, 1, 1], _modes(b="VALUE"), {"bf16": ("tst", "tts"), "fp32": ("tst", "tts")}),
        (
            "row_c_col_t",
            [2, 3, 1, 160],
            [2, 3, 64, 1],
            _modes(a="ROW", b="COL"),
            {"bf16": ("tst", "tts"), "fp32": ("tst", "tts")},
        ),
        (
            "row_t_col_c",
            [2, 3, 64, 1],
            [2, 3, 1, 160],
            _modes(a="COL", b="ROW"),
            {"bf16": ("tst", "tts"), "fp32": ("tst", "tts")},
        ),
    )
    for dtype, dtype_forms in forms.items()
    for form in dtype_forms
] + [
    _where_bcast(
        "col_t_split",
        [1, 1, 2560, 192],
        [1, 1, 2560, 1],
        _modes(b="COL"),
        form,
        a=_H2_6,
        b=_IL1,
        out=_H2_6,
        walk=_ANCHORED_WALK,
    )
    for form in ("tst", "tts")
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_WHERE_BCAST_CONFIGS.items()), ids=list(_WHERE_BCAST_CONFIGS))
def test_native_where_subtile_broadcast_matches_the_oracle(name, knobs):
    """where with a ROW, COL, SCALAR or VALUE c or t, or a ROW and a COL operand, runs native in bf16 and fp32, and
    equals torch.where on the device operands, exactly. A broadcast operand in the wrong DST slot, a held operand read
    at entry i instead of 0, or a batch that crosses a held change gives other values of c or t."""
    p = _run_shard_arm(_WHERE_SUBTILE, timeout=2400, knobs=knobs)
    _check_arm(p, f"where subtile broadcast, {name}")


_BCAST_TABLES.update({"where_outer": _WHERE_OUTER, "where_subtile": _WHERE_SUBTILE})


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_where_held_operand_with_more_readers_than_computes_raises():
    """A COL t or a VALUE c beside more reader than compute threads makes the native gate refuse where, and the op
    raises. A held or VALUE operand needs each compute thread to own one tile counter of its input ring, so R = 4 beside
    C = 2 fails the gate's R <= C check. The same shape with a full t stays native at those knobs."""
    picked = [
        next(entry for entry in _WHERE_SUBTILE if entry[0] == "col_t/bf16/tst"),
        next(entry for entry in _WHERE_SUBTILE if entry[0] == "value_c/bf16/tts"),
    ]
    for entry in picked:
        trimmed = (*entry[:5], {k: v for k, v in entry[5].items() if k not in ("modes", "walk")})
        p = _run_shard_arm([trimmed], timeout=900, knobs=_threads(4, 2, 2))
        _check_refused(p, f"{entry[0]} at R=4 beside C=2")
    full = ("full/bf16/tst", "dram", None, None, tuple(_OUTER_SHAPE), {"where": "tst"})
    p = _run_shard_arm([full], timeout=900, knobs=_threads(4, 2, 2))
    _check_arm(p, "a full t at R=4 beside C=2")


# The known defect D1 on the broadcast paths: the special values of _WHERE_SPECIAL_BITS along the broadcast operand
# (64 values, cyclically), beside a random operand (c 0 in about half of its elements), with s = -inf. Probes B1 and B2
# (debug/where-goal2/probes) measured that every broadcast path, in bf16 and fp32, keeps the bits and reads the zeros
# as the copy does, so the model of _where_d1_wrong applies to the expanded operands.
# case -> (dtype, the special operand "c" or "t", c's shape, t's shape, form, (count, sha256 prefix))
_WHERE_BCAST_SPECIAL = {
    "bf16-row-c-tst": ("bf16", "c", (1, 64), (64, 64), "tst", (960, "75cc567f8b2ccacf")),
    "bf16-col-t-tts": ("bf16", "t", (64, 64), (64, 1), "tts", (480, "98b8432c495aaad5")),
    "fp32-col-c-tts": ("fp32", "c", (64, 1), (64, 64), "tts", (256, "dc625bbe67ca4b7c")),
    "fp32-row-t-tst": ("fp32", "t", (64, 64), (1, 64), "tst", (540, "1ac23609f5449fd9")),
}


def _where_bcast_special_operands(case):
    """c and t of a _WHERE_BCAST_SPECIAL case, as float32 tensors that the dtype holds exactly."""
    dtype, special, c_shape, t_shape, _, _ = _WHERE_BCAST_SPECIAL[case]
    g = torch.Generator().manual_seed(3)
    if special == "c":
        c = _where_bits(_WHERE_SPECIAL_BITS[dtype], c_shape, dtype)
        t = torch.randn(t_shape, generator=g)
    else:
        c = torch.where(torch.rand(c_shape, generator=g) > 0.5, torch.randn(c_shape, generator=g), torch.zeros(c_shape))
        t = _where_bits(_WHERE_SPECIAL_BITS[dtype], t_shape, dtype)
    if dtype == "bf16":
        return c.to(torch.bfloat16).float(), t.to(torch.bfloat16).float()
    return c, t


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case", [pytest.param(c, marks=_WHERE_SPECIAL_XFAIL) for c in _WHERE_BCAST_SPECIAL])
def test_native_where_broadcast_special_values(device, case):
    """The special values along a ROW or COL c or t: the output differs from torch.where on exactly the predicted
    elements (D1, _where_d1_wrong), and equals it everywhere else."""
    dtype, _, _, _, form, predicted = _WHERE_BCAST_SPECIAL[case]
    c, t = _where_bcast_special_operands(case)
    cfg = dict(
        dtype=_WHERE_DTYPES[dtype], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tc, tt_ = ttnn.from_torch(c, **cfg), ttnn.from_torch(t, **cfg)
    c_held, t_held = ttnn.to_torch(tc), ttnn.to_torch(tt_)
    s = -math.inf
    out = ttnn.experimental.quasar.where(*((tc, s, tt_) if form == "tst" else (tc, tt_, s)))
    s_held = _where_scalar(s, dtype)
    c_full, t_full = torch.broadcast_tensors(c_held, t_held)
    model = _where_d1_wrong(c_full, t_full, s_held, form)
    wrong = _where_wrong(ttnn.to_torch(out), _where_golden(c_full, t_full, s_held, form))
    if _where_expect(wrong, predicted, case, model):
        raise _WrongOutput(f"{case}: wrong as predicted")


# --- where: shards ----------------------------------------------------------------------------------------------------
#
# L1 shards with c, t and the output borrowed: height, block and width shards of 16 and 12 tiles, and uneven shards.
# Shards whose tile count the compute threads do not divide: 1, 2, 3, 6 and 9 tiles; the tiles past the largest
# multiple of C go through the tail rings, where the where batch runs n = 1. An output shard spec unlike the inputs'
# (it moves). One ShardSpec in two layouts, which are two memory configs: the anchor borrows by memory-config equality,
# not by shard-spec equality, so it borrows none of the three (measured with maximum on the shared anchor). A
# preallocated sharded output; DRAM height, width and block shards; an L1-sharded c beside a DRAM t and an interleaved
# output; a COL t beside a height-sharded c (production's borrow case); a sharded t beside a ROW c; an outer-broadcast t
# in a height shard, with no memory_config, whose output shard spec must cover the output's shape (the entry adjusts
# t's spec, as compute_mem_config_actual does); and a sub-core grid, on the NoC path and with an L1 shard on its cores.
# A case names its walk where the borrow decides the program; a tail-ring case names none (its reader binds the tensors
# for the tail copies).
_WHERE_SHARD_CONFIGS = {"rule": {}, "R1C2W1-n1": {**_threads(1, 2, 1), **_COMPUTE_BATCH_1}}
_WHERE_ALL_BORROWED = _walk(a=1, b=1, out=1)
_WHERE_SHARDS = [
    ("height16/bf16/tst", "height", [4 * 32, 4 * 32], (0, 0, 0, 3), (16 * 32, 4 * 32), {"where": "tst"}),
    (
        "block12/fp32/tts",
        "block",
        [3 * 32, 4 * 32],
        (0, 0, 1, 1),
        (6 * 32, 8 * 32),
        {"where": "tts", "dtype": "float32", "walk": _WHERE_ALL_BORROWED},
    ),
    ("width16/bf16/tts", "width", [4 * 32, 4 * 32], (0, 0, 3, 0), (4 * 32, 16 * 32), {"where": "tts"}),
    (
        "block_corner_uneven/fp32/tst",
        "block",
        [2 * 32, 2 * 32],
        (0, 0, 1, 1),
        (3 * 32, 3 * 32),
        {"where": "tst", "dtype": "float32"},
    ),
    # The tail rings: 1, 2, 3, 6 (4 + 2) and 9 (8 + 1) tiles per shard at C = 4, in each dtype and form.
    ("height1/bf16/tst", "height", [32, 32], (0, 0, 0, 3), (4 * 32, 32), {"where": "tst"}),
    ("uneven2/fp32/tts", "height", [2 * 32, 32], (0, 0, 0, 1), (3 * 32, 32), {"where": "tts", "dtype": "float32"}),
    ("height_3/bf16/tts", "height", [3 * 32, 32], (0, 0, 0, 1), (6 * 32, 32), {"where": "tts"}),
    (
        "block_6/fp32/tst",
        "block",
        [2 * 32, 3 * 32],
        (0, 0, 1, 1),
        (4 * 32, 6 * 32),
        {"where": "tst", "dtype": "float32"},
    ),
    ("height_9/bf16/tst", "height", [9 * 32, 32], (0, 0, 0, 1), (18 * 32, 32), {"where": "tst"}),
    ("height_9/fp32/tts", "height", [9 * 32, 32], (0, 0, 0, 1), (18 * 32, 32), {"where": "tts", "dtype": "float32"}),
    (
        "height_in_width_out/bf16/tst",
        "height",
        [32, 4 * 32],
        (0, 0, 0, 3),
        (4 * 32, 4 * 32),
        {"where": "tst", "out": ("width", [4 * 32, 32], (0, 0, 0, 3))},
    ),
    (
        "one_spec_two_layouts/fp32/tts",
        "height",
        [4 * 32, 4 * 32],
        (0, 0, 0, 3),
        (16 * 32, 4 * 32),
        {
            "where": "tts",
            "dtype": "float32",
            "b": ("block", [4 * 32, 4 * 32], (0, 0, 0, 3)),
            "out": ("block", [4 * 32, 4 * 32], (0, 0, 0, 3)),
            "walk": _NOC_WALK,
        },
    ),
    (
        "height16_preallocated/fp32/tst",
        "height",
        [4 * 32, 4 * 32],
        (0, 0, 0, 3),
        (16 * 32, 4 * 32),
        {"where": "tst", "dtype": "float32", "output_tensor": ("height", [4 * 32, 4 * 32], (0, 0, 0, 3))},
    ),
    ("dram_height/bf16/tst", "dram_height", [32 * 32, 2 * 32], None, (64 * 32, 2 * 32), {"where": "tst"}),
    (
        "dram_width/fp32/tts",
        "dram_width",
        [4 * 32, 8 * 32],
        None,
        (4 * 32, 16 * 32),
        {"where": "tts", "dtype": "float32"},
    ),
    ("dram_block/bf16/tts", "dram_block", [4 * 32, 4 * 32], None, (4 * 32, 8 * 32), {"where": "tts"}),
    (
        "dram_block/fp32/tst",
        "dram_block",
        [4 * 32, 4 * 32],
        None,
        (4 * 32, 8 * 32),
        {"where": "tst", "dtype": "float32"},
    ),
    (
        "height_c_dram_t_l1_out/fp32/tst",
        "height",
        [4 * 32, 4 * 32],
        (0, 0, 0, 3),
        (16 * 32, 4 * 32),
        {"where": "tst", "dtype": "float32", "b": ("dram", None, None), "out": ("l1", None, None)},
    ),
    _where_bcast(
        "col_t_height_c",
        [16 * 32, 4 * 32],
        [16 * 32, 1],
        _modes(b="COL"),
        "tts",
        a=("height", [4 * 32, 4 * 32], (0, 0, 0, 3)),
        out=("height", [4 * 32, 4 * 32], (0, 0, 0, 3)),
        walk=_ANCHORED_WALK,
    ),
    _where_bcast(
        "height_t_row_c",
        [1, 4 * 32],
        [16 * 32, 4 * 32],
        _modes(a="ROW"),
        "tst",
        "fp32",
        b=("height", [4 * 32, 4 * 32], (0, 0, 0, 3)),
        out=None,
        resolved_out=("height", [4 * 32, 4 * 32], (0, 0, 0, 3)),
    ),
    _where_bcast(
        "outer_t_height",
        [2, 1, 4 * 32, 4 * 32],
        [1, 1, 4 * 32, 4 * 32],
        _modes(b_outer=True),
        "tts",
        b=("height", [32, 4 * 32], (0, 0, 0, 3)),
        out=None,
        resolved_out=("height", [2 * 32, 4 * 32], (0, 0, 0, 3)),
    ),
    ("sub_grid_noc/bf16/tst", "dram", None, None, (4 * 32, 32 * 32), {"where": "tst", "grid": (0, 0, 1, 1)}),
    (
        "sub_grid_shard/fp32/tts",
        "height",
        [4 * 32, 4 * 32],
        (0, 0, 0, 1),
        (8 * 32, 4 * 32),
        {"where": "tts", "dtype": "float32", "grid": (0, 0, 1, 1), "walk": _WHERE_ALL_BORROWED},
    ),
]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("name, knobs", list(_WHERE_SHARD_CONFIGS.items()), ids=list(_WHERE_SHARD_CONFIGS))
def test_native_where_shards_match_the_oracle(name, knobs):
    """where on L1 and DRAM shards, borrowed, moved and mixed, runs native in bf16 and fp32, and equals torch.where on
    the device operands, exactly. A tail ring that the where batch skips, or an output spec that does not cover the
    output, gives wrong tiles or an error."""
    p = _run_shard_arm(_WHERE_SHARDS, timeout=2400, knobs=knobs)
    _check_arm(p, f"where shards, {name}")


# --- where: MX ----------------------------------------------------------------------------------------------------------
#
# The unpacker decodes an MX c or t to Float16_b, where takes s rounded to bf16, and the packer encodes an MX output.
# The oracle starts from the bytes that the device holds: the reference decoder of mx_reference_codec.py (tt-regen-spec
# 4.2) gives the operands, torch.where selects with s rounded to bf16, and for an MX output the reference encoder packs
# the result; the reference decoder then reads the expected bytes and the device's bytes (binary_ng_mx_test_utils.py).
# No golden goes through the ttnn MX codec. A separate check asserts that ttnn.to_torch reads each MX input as the
# reference decoder does, so a host codec defect fails the test without moving the golden.
_WHERE_MX_SHAPE = (2 * 32, 4 * 32)
# placement -> its memory config, built on the device. "l1_height_33": shards of 33 tiles on two clusters, 32 borrowed
# and 1 through the tail rings (an mxint8 page is 1,056 B); "l1": 128 tiles, 4 in each bank, borrowed.
_WHERE_MX_MEMORY = {
    "dram": lambda: ttnn.DRAM_MEMORY_CONFIG,
    "l1": lambda: ttnn.L1_MEMORY_CONFIG,
    "l1_height_33": lambda: ttnn.create_sharded_memory_config(
        [33 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    ),
}
# case -> (the dtype of c, of t, c's shape, t's shape, form, placement, the dtype of a preallocated output or None).
# Each MX format as c and t, the forms in turn; an MX c beside a bf16 t (bf16 output); a bf16 c beside an MX t (MX
# output); an MX output from bf16 operands through a preallocated output; ROW, COL and SCALAR of an MX t and of an MX
# c (a one-element MX operand is SCALAR, not VALUE); MX L1 shards with a tail ring; borrowed MX L1 slices.
_WHERE_MX_CASES = {
    **{
        f"{mx.MX_FORMAT[d]}-{form}": (d, d, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, form, "dram", None)
        for d, form in zip(ttnn.MX_DTYPES, ("tst", "tts") * 4)
    },
    "mxint8-c-bf16-t-tst": (ttnn.mxint8, ttnn.bfloat16, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, "tst", "dram", None),
    "mxint8-c-bf16-t-tts": (ttnn.mxint8, ttnn.bfloat16, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, "tts", "dram", None),
    "bf16-c-mxint8-t-tst": (ttnn.bfloat16, ttnn.mxint8, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, "tst", "dram", None),
    "bf16-c-mxint8-t-tts": (ttnn.bfloat16, ttnn.mxint8, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, "tts", "dram", None),
    "bf16-mxint8-out-tst": (ttnn.bfloat16, ttnn.bfloat16, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, "tst", "dram", ttnn.mxint8),
    "bf16-mxfp4-out-tts": (ttnn.bfloat16, ttnn.bfloat16, _WHERE_MX_SHAPE, _WHERE_MX_SHAPE, "tts", "dram", ttnn.mxfp4),
    "row-t-mxint8-tst": (ttnn.mxint8, ttnn.mxint8, _WHERE_MX_SHAPE, (1, 4 * 32), "tst", "dram", None),
    "col-t-mxfp4-tts": (ttnn.mxfp4, ttnn.mxfp4, _WHERE_MX_SHAPE, (2 * 32, 1), "tts", "dram", None),
    "scalar-t-mxint8-tst": (ttnn.mxint8, ttnn.mxint8, _WHERE_MX_SHAPE, (1, 1), "tst", "dram", None),
    "row-c-mxint8-tts": (ttnn.mxint8, ttnn.mxint8, (1, 4 * 32), _WHERE_MX_SHAPE, "tts", "dram", None),
    "col-c-mxint8-bf16-t-tst": (ttnn.mxint8, ttnn.bfloat16, (2 * 32, 1), _WHERE_MX_SHAPE, "tst", "dram", None),
    "scalar-c-mxfp8_e4m3-tts": (ttnn.mxfp8_e4m3, ttnn.mxfp8_e4m3, (1, 1), _WHERE_MX_SHAPE, "tts", "dram", None),
    "l1-height-33-mxint8-tst": (ttnn.mxint8, ttnn.mxint8, (65 * 32, 32), (65 * 32, 32), "tst", "l1_height_33", None),
    "l1-mxint2-tts": (ttnn.mxint2, ttnn.mxint2, (16 * 32, 8 * 32), (16 * 32, 8 * 32), "tts", "l1", None),
}


def _where_mx_operand(device, x, dtype, memory_config):
    """(device tensor, bfloat16 values as the unpacker gives them) of a c or t of `dtype`. An MX operand's values are the
    reference decoding of its bytes; ttnn.to_torch must read the device tensor as the reference does (not the golden).
    """
    if dtype == ttnn.bfloat16:
        t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
        return t, ttnn.to_torch(t)
    t, values = mx.mx_operand(device, ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT), memory_config)
    read = mx.wrong_elements(ttnn.to_torch(t).float(), values.float())
    assert not read, f"ttnn.to_torch reads {len(read)} {dtype} values unlike the reference decoder, first at {read[:8]}"
    return t, values


def _where_mx_output_wrong(out, golden):
    """The flat indices where the device output differs from the bf16 golden: for an MX output, packed by the reference
    encoder and read by the reference decoder; for a bf16 output, as it is."""
    if out.dtype in ttnn.MX_DTYPES:
        return mx.mx_output_wrong(out, golden)
    return mx.bf16_output_wrong(out, golden)


def _where_mx_condition(shape, nonzero=0.5):
    """A condition that is 0 in about 1 - `nonzero` of its elements, and elsewhere of magnitude in [1, 2) with a random
    sign: no MX format rounds such a value to a zero, so no -0 reaches the where (D1)."""
    sign = torch.where(torch.rand(shape) > 0.5, 1.0, -1.0)
    return torch.where(torch.rand(shape) < nonzero, sign * (1 + torch.rand(shape)), torch.zeros(shape))


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case", list(_WHERE_MX_CASES))
def test_native_where_mx_is_exact(device, case):
    """where with an MX c, an MX t or an MX output runs native, and its output equals torch.where on the decoded
    operands with s rounded to bf16, packed by 4.2 for an MX output, exactly."""
    c_dtype, t_dtype, c_shape, t_shape, form, placement, out_dtype = _WHERE_MX_CASES[case]
    mem = _WHERE_MX_MEMORY[placement]()
    torch.manual_seed(0)
    # A one-element c is not 0, so the output follows t: a c read as 0 gives s.
    tc, c = _where_mx_operand(
        device, _where_mx_condition(c_shape, 1.0 if math.prod(c_shape) == 1 else 0.5), c_dtype, mem
    )
    tt_, t = _where_mx_operand(device, torch.randn(t_shape), t_dtype, mem)
    s = 2.5
    kwargs = {}
    if out_dtype is not None:
        out_shape = torch.broadcast_shapes(c_shape, t_shape)
        kwargs["output_tensor"] = ttnn.from_torch(
            torch.zeros(out_shape), dtype=out_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem
        )
    out = ttnn.experimental.quasar.where(*((tc, s, tt_) if form == "tst" else (tc, tt_, s)), **kwargs)
    expected_dtype = out_dtype or t_dtype
    assert out.dtype == expected_dtype, f"the output is {out.dtype}, not {expected_dtype}"
    c_full, t_full = torch.broadcast_tensors(c, t)
    s_held = _where_scalar(s, "bf16")
    assert not len(
        _where_d1_wrong(c_full, t_full, s_held, form)
    ), "the operands reach an element of the known defect D1"
    golden = _where_golden(c_full, t_full, s_held, form).to(torch.bfloat16)
    _where_expect(_where_mx_output_wrong(out, golden), _WHERE_EXACT, case)


# The scalar beside an MX t rounds to bf16 to nearest even. The packer then quantizes each 2x16 block, which can hide a
# rounding: so t is small (below 1/16 in magnitude) and c is not 0 in most elements, so that s = 1/3 sets the scale of
# its blocks. bf16 rounds 1/3 up to 0x3EAB (mxint8 code 86 at the scale of 1/4); truncation gives 0x3EAA (code 85). The
# test first checks on the host, with the reference codec, that the two give other bytes.
@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
def test_native_where_mx_scalar_rounds_to_bf16(device):
    """where(c, 1/3, t) with an mxint8 t equals torch.where with s rounded to bf16 to nearest even, packed by 4.2."""
    torch.manual_seed(0)
    tc, c = _where_mx_operand(device, _where_mx_condition(_WHERE_MX_SHAPE, 0.9), ttnn.mxint8, ttnn.DRAM_MEMORY_CONFIG)
    tt_, t = _where_mx_operand(device, torch.randn(_WHERE_MX_SHAPE) / 32, ttnn.mxint8, ttnn.DRAM_MEMORY_CONFIG)
    s = 1 / 3
    rounded = _where_golden(c, t, _where_scalar(s, "bf16"), "tst").to(torch.bfloat16)
    truncated_s = (torch.tensor(s, dtype=torch.float32).view(torch.int32) & -65536).view(torch.float32)
    truncated = _where_golden(c, t, truncated_s, "tst").to(torch.bfloat16)
    assert not torch.equal(
        mx.encode(rounded.float(), ttnn.mxint8), mx.encode(truncated.float(), ttnn.mxint8)
    ), "the case cannot tell a rounded scalar from a truncated one"
    out = ttnn.experimental.quasar.where(tc, s, tt_)
    _where_expect(mx.mx_output_wrong(out, rounded), _WHERE_EXACT, "s = 1/3 beside an mxint8 t")


# The MX special codes, written as raw bits. "c": an mxint8 c that holds every element code at the scales 127 and 126,
# beside a bf16 t, with s = -inf; the codes decode to +0 or to normal values (the code -2^w is replaced, see the test).
# "t": a t that holds every element code at the scales 255 (every datum NaN), 254
# (the overflow to Inf of an MX float, the largest values of MXINT) and 127, beside a bf16 c that is 0 in about half of
# its elements; the output is MX, so the NaN, Inf and saturated values pass through the packer.
# case -> (the special operand, its dtype, the scales of its tiles, form, (count, sha256 prefix))
_WHERE_MX_SPECIAL = {
    "c-mxint8": ("c", ttnn.mxint8, (127, 126), "tst", _WHERE_EXACT),
    "t-mxint8": ("t", ttnn.mxint8, (255, 254, 127), "tts", _WHERE_EXACT),
    "t-mxfp8_e4m3": ("t", ttnn.mxfp8_e4m3, (255, 254, 127), "tst", _WHERE_EXACT),
}


def _where_mx_special_marks(case):
    if _WHERE_MX_SPECIAL[case][4] == _WHERE_EXACT:
        return []
    return [_WHERE_SPECIAL_XFAIL]


@pytest.mark.skipif(not _native_enabled(), reason="native factory off: TTNN_QSR_NATIVE=0, or not Quasar")
@pytest.mark.parametrize("case", [pytest.param(c, marks=_where_mx_special_marks(c)) for c in _WHERE_MX_SPECIAL])
def test_native_where_mx_special_codes(device, case):
    """The MX special codes as c or as t: the output equals the oracle exactly, except the elements that D1 predicts."""
    special, dtype, scales, form, predicted = _WHERE_MX_SPECIAL[case]
    fmt = mx.MX_FORMAT[dtype]
    codes = (torch.arange(32 * 32) % (1 << mx.element_bits(dtype))).reshape(32, 32)
    if special == "c":
        # 4.2 decodes the MXINT code -2^w to -0, but ttsim gives +0 on the SFPU kernel's way into DST. The condition takes
        # the code of +0 there, so that it does not rest on that decode.
        codes = torch.where(codes == 1 << (mx.element_bits(dtype) - 1), torch.zeros_like(codes), codes)
    raw = torch.cat([ref.pack_tile(torch.full((32,), scale), codes, fmt) for scale in scales])
    shape = (32, 32 * len(scales))
    torch.manual_seed(1)
    special_tensor, special_values = mx.mx_operand(
        device, mx.mx_host_tensor(raw, dtype, shape), ttnn.DRAM_MEMORY_CONFIG
    )
    if special == "c":
        tc, c = special_tensor, special_values
        tt_, t = _where_mx_operand(device, torch.randn(shape), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    else:
        tc, c = _where_mx_operand(device, _where_mx_condition(shape), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
        tt_, t = special_tensor, special_values
    s = -math.inf
    out = ttnn.experimental.quasar.where(*((tc, s, tt_) if form == "tst" else (tc, tt_, s)))
    s_held = _where_scalar(s, "bf16")
    golden = _where_golden(c, t, s_held, form).to(torch.bfloat16)
    model = _where_d1_wrong(c, t, s_held, form)
    if _where_expect(_where_mx_output_wrong(out, golden), predicted, case, model):
        raise _WrongOutput(f"{case}: wrong as predicted")
