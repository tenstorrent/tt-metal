# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exact in-place KV transfers between the workspace and a sliding window ring, independent of the GLM layer wrapper."""

from itertools import count

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests import _reuse
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import (
    ROWS,
    STRIPE,
    active_kv_rows,
    allocate_kv,
    cache_bytes,
    reset_rows,
    seed_cache,
    seeded_rows,
    transfer_inputs,
    transfer_metadata,
    upload_rows,
    window_mesh_params,
)
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS
from tt_py_test_utils_common.measure.accuracy import assert_equal
from tt_py_test_utils_common.measure.determinism import check_determinism
from tt_py_test_utils_common.measure.trace import TracedStep

pytestmark = [
    pytest.mark.parametrize(
        "mesh_device, device_params",
        window_mesh_params(rows=(8, 4)),
        indirect=["mesh_device"],
        # The optional reuse registry can close a failed test's mesh between items.
        scope="function" if _reuse.reuse_enabled() else "module",
    ),
    pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh"),
    pytest.mark.timeout(300),
]

Mode = ttnn.experimental.WindowTransfer
transfer = ttnn.experimental.transfer_sliding_window_kv_cache


def _entry(saved, slot, layer):
    """Each slot reserves 32 entries striped across 16 or 32 chips."""
    local, chip = divmod(slot * 32 + layer, len(saved))
    return saved[chip, local * ROWS : (local + 1) * ROWS]


def _save(entry, active, start, end):
    tail = torch.arange(max(start, end - ROWS), end)
    entry[tail % ROWS] = active[active_kv_rows(start, tail, len(active) * STRIPE)]


def _restore(entry, active, start):
    if start == 0:
        entry.zero_()
    else:
        prefix = torch.arange(max(0, start - 127), start)
        active[active_kv_rows(start, prefix, len(active) * STRIPE)] = entry[prefix % ROWS]


def _check(inputs, saved, active, case):
    assert_equal(saved, cache_bytes(inputs["history"]), name=f"{case} saved KV")
    assert_equal(active, cache_bytes(inputs["workspace"]), name=f"{case} active KV")


def test_transfer_sliding_window_kv_cache_saves_and_restores(mesh_device):
    """One ordered sweep. Compare all physical rows including untouched slots and padding."""
    mesh = mesh_device
    inputs = transfer_inputs(mesh)
    chunk = STRIPE * mesh.get_num_devices()
    saved = cache_bytes(inputs["history"])
    assert not saved.any()
    seeds = count(542)
    offset = chunk - 1024 - 32
    for slot, layer, start, end in [
        (0, 0, 0, 96),
        (1, 0, 0, chunk),
        (32, 27, 0, chunk),
        (0, 0, 96, chunk + 96),
        (1, 0, chunk, chunk + 64),
        (32, 27, chunk, chunk + 127),
        (0, 0, chunk + 96, chunk + 225),
        (0, 0, 0, 1),  # Reuse after wrap and clear all stale rows.
        (0, 0, 0, offset),
        (0, 0, offset, offset + chunk),
        (0, 0, offset + chunk, 2 * chunk - 32),
        (0, 0, 2 * chunk - 32, 3 * chunk - 32),
        (0, 0, 3 * chunk - 32, 3 * chunk - 1),
        (1, 27, chunk + 64, chunk + 224),  # two remote senders to the last layer
        (1, 0, chunk + 224, chunk + 352),
        (1, 0, chunk + 224, 2 * chunk),  # rewind by the largest tile-aligned distance the ring allows
    ]:
        args = inputs | transfer_metadata(mesh, slot, start, end)
        entry = _entry(saved, slot, layer)
        active = seed_cache(inputs["workspace"], next(seeds))
        case = f"slot {slot} layer {layer} [{start}, {end})"
        transfer(**args, layer=layer, mode=Mode.RESTORE)
        _restore(entry, active, start)
        assert_equal(active, cache_bytes(inputs["workspace"]), name=f"restore {case}")
        transfer(**args, layer=layer, mode=Mode.SAVE)
        _save(entry, active, start, end)
        _check(inputs, saved, active, f"save {case}")

    _check_invalid_metadata(mesh, inputs, saved, active, chunk)
    _check_queued_transfers(mesh, inputs, saved, chunk)
    _check_replay(mesh, inputs, saved, chunk, seeds)


def _check_queued_transfers(mesh, inputs, saved, chunk):
    """Both senders must finish before the next restore. No host reads inside the sequence."""
    start, end = chunk, chunk + 224
    save = transfer_metadata(mesh, 1, start, end)
    restore = transfer_metadata(mesh, 1, end, end + 32)
    storage = inputs["workspace"]
    patterns = [seeded_rows(storage, 100 + i) for i in range(9)]
    uploads = [upload_rows(storage, pattern) for pattern in patterns]
    for layer in range(8):
        reset_rows(storage, uploads[layer])
        transfer(**inputs, **save, layer=layer, mode=Mode.SAVE)
        reset_rows(storage, uploads[-1])
        transfer(**inputs, **restore, layer=layer, mode=Mode.RESTORE)
        _save(_entry(saved, 1, layer), patterns[layer], start, end)
    _restore(_entry(saved, 1, layer), patterns[-1], end)
    _check(inputs, saved, patterns[-1], "queued saves and restores")


def _check_replay(mesh, inputs, saved, chunk, seeds):
    for layer in (0, 15, 26):  # On 4x4, layer 15 restores layer 16 from chip 0.
        meta = transfer_metadata(mesh, 0, 0, 0)
        _entry(saved, 0, layer + 1).zero_()

        def paired():
            # The op returns a borrowed allocation. TracedStep only owns fresh outputs.
            transfer(**inputs, **meta, layer=layer, mode=Mode.SAVE_RESTORE)

        with TracedStep(mesh, paired) as traced:
            traced.capture()
            for slot, start, end in [
                (1, chunk, chunk + 224),
                (32, chunk + 96, 2 * chunk + 96),
                (0, 96, 97),
                (1, 0, 32),
                (32, 2 * chunk - 32, 2 * chunk + 97),
            ]:
                successor = _entry(saved, slot, layer + 1)
                if start:
                    seed = seed_cache(inputs["workspace"], next(seeds))
                    first = max(0, start - 128)
                    transfer(**inputs, **transfer_metadata(mesh, slot, first, start), layer=layer + 1, mode=Mode.SAVE)
                    _save(successor, seed, first, start)
                active = seed_cache(inputs["workspace"], next(seeds))
                for key, value in transfer_metadata(mesh, slot, start, end).items():
                    ttnn.copy(value, meta[key])
                traced.replay()
                _save(_entry(saved, slot, layer), active, start, end)
                _restore(successor, active, start)
                _check(inputs, saved, active, f"paired replay slot {slot} layer {layer} [{start}, {end})")


def _check_invalid_metadata(mesh, inputs, saved, active, chunk):
    for invalid in [(33, 0, 32), (0, 32, 0), (0, 0, chunk + 1)]:
        meta = transfer_metadata(mesh, *invalid)
        for mode in (Mode.RESTORE, Mode.SAVE, Mode.SAVE_RESTORE):
            transfer(**inputs, **meta, layer=0, mode=mode)
            _check(inputs, saved, active, f"{mode} invalid metadata {invalid}")


@pytest.mark.parametrize("fmt", list(WINDOW_FORMATS))
def test_transfer_sliding_window_kv_cache_rebinds_runtime_arguments(mesh_device, fmt):
    """Check both KV buffers after a cache hit with fresh inputs and a different layer."""
    mesh = mesh_device
    mesh.enable_program_cache()
    chunk = STRIPE * mesh.get_num_devices()
    cases = []
    for layer, start in [(0, chunk + 224), (1, chunk + 96)]:
        end = start + 224
        inputs = transfer_inputs(mesh, fmt, slots=2)
        saved = seed_cache(inputs["history"], 41 + 2 * layer)
        active = seed_cache(inputs["workspace"], 42 + 2 * layer)
        _save(_entry(saved, layer, layer), active, start, end)
        _restore(_entry(saved, layer, layer + 1), active, start)
        args = inputs | transfer_metadata(mesh, layer, start, end)
        cases.append((dict(**args, layer=layer, mode=Mode.SAVE_RESTORE), saved, active))

    (first, _, _), (second, _, _) = cases
    for name in ("workspace", "history", "slot", "start", "end"):
        assert first[name].buffer_address() != second[name].buffer_address(), name
    assert ttnn.get_global_semaphore_address(first["semaphore"]) != ttnn.get_global_semaphore_address(
        second["semaphore"]
    )
    transfer(**first)
    entries = mesh.num_program_cache_entries()
    transfer(**second)
    assert mesh.num_program_cache_entries() == entries
    for args, saved, active in cases:
        _check(args, saved, active, f"{fmt} paired transfer layer {args['layer']}")


def test_transfer_sliding_window_kv_cache_rejects_invalid_inputs(mesh_device, expect_error):
    mesh = mesh_device
    args = transfer_inputs(mesh, slots=1) | transfer_metadata(mesh, 0, 32, 160)
    args.update(mode=Mode.SAVE_RESTORE, layer=0)
    transfer(**args)
    core = ttnn.CoreCoord(1, 0)
    other = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    sharded = ttnn.from_torch(
        torch.zeros((1, 1, mesh.get_num_devices(), 1), dtype=torch.int32),
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    vector = ttnn.from_torch(
        torch.zeros(2, dtype=torch.int32), dtype=ttnn.uint32, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
    )
    active = args["workspace"]

    def invalid_active_kv(dtype):
        return ttnn.allocate_tensor_on_device(active.shape, dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, active.memory_config())

    replicated = invalid_active_kv(active.dtype)
    bad_format = invalid_active_kv(ttnn.bfloat16)
    bad_format.update_tensor_topology(active.tensor_topology())
    chips = mesh.get_num_devices()
    for message, change in [
        ("Invalid history layer", dict(layer=32)),
        ("Missing successor history", dict(layer=31)),
        ("persistent history semaphore", dict(semaphore=ttnn.create_global_semaphore(mesh, other, 0))),
        ("row-major DRAM", dict(start=ttnn.to_memory_config(args["start"], ttnn.L1_MEMORY_CONFIG))),
        ("Overlapping history buffers", dict(history=active)),
        ("full-width 32-row DRAM shards", dict(history=args["end"])),
        ("full-mesh", dict(workspace=replicated)),
        ("Expected GLM scaled FP8 or BF16 rows", dict(workspace=bad_format)),
        ("metadata replicated", dict(end=sharded)),
        ("uint32 scalar", dict(start=vector)),
        ("sp_axis 0 or 1", dict(sp_axis=2)),
        ("Invalid packed history", dict(slots=0)),
        ("Invalid packed history", dict(slots=2)),
        ("Invalid packed history", dict(slots=2**31)),
        ("Expected history_rows", dict(history_rows=96)),
        ("Expected history_rows", dict(history_rows=ROWS + 16)),
        ("Invalid packed history", dict(history_rows=ROWS // 2)),
        ("Invalid packed history", dict(workspace=allocate_kv(mesh, chips * 192))),  # Less than two windows
        ("Invalid packed history", dict(workspace=allocate_kv(mesh, chips * 288))),  # Half is not 32-row aligned
        ("matching history and workspace rows", dict(history=allocate_kv(mesh, 32 * ROWS, "bf16"))),
    ]:
        with expect_error(RuntimeError, message):
            transfer(**(args | change))


@pytest.mark.parametrize("fmt", list(WINDOW_FORMATS))
def test_transfer_sliding_window_kv_cache_is_deterministic(mesh_device, fmt):
    mesh = mesh_device
    args = transfer_inputs(mesh, fmt, slots=1)
    chunk = STRIPE * mesh.get_num_devices()
    args.update(transfer_metadata(mesh, 0, chunk + 224, chunk + 448))
    saved, active = args["history"], args["workspace"]
    saved_rows = upload_rows(saved, seeded_rows(saved, 41))
    active_rows = upload_rows(active, seeded_rows(active, 42))
    zero = args["slot"]

    def snapshot(cache):
        # The collector frees its outputs, so return owned copies of both mutated buffers.
        rows = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
            cache,
            zero,
            zero,
            first_layer=0,
            num_read_layers=1,
            num_layers=1,
            chunk_size_global=mesh.get_num_devices() * cache.shape[2],
            cluster_axis=0,
            tp_axis=1,
        )
        if fmt == "bf16":
            return ttnn.bitcast(rows, ttnn.uint16)
        return ttnn.typecast(rows, ttnn.bfloat16)  # Every encoded uint8 value is exact in BF16.

    def step():
        reset_rows(saved, saved_rows)
        reset_rows(active, active_rows)
        transfer(**args, layer=0, mode=Mode.SAVE_RESTORE)
        return snapshot(saved), snapshot(active)

    failure = check_determinism(mesh, step, lambda: TracedStep(mesh, step))
    assert failure is None, failure
