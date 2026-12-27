# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: in a packed forward each attention step pre-sends the sparse KV dispatch's prefix for the step that runs
after it (packed_presend_targets, TtPrefillBlock._packed_next_step). Simulates a pipeline stage's step order over
GLM-5.3 layer kinds and checks every pre-send: it targets the next step, carries that step's indices, slot and start,
and every prefix row it reads was written before it runs."""

import itertools
from unittest.mock import Mock

import pytest

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import (
    PresendStep,
    SparseKvDispatchPlanner,
    packed_presend_targets,
)
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock

C = 64  # chunk size, tokens
E = PrefillChunk(0, 0, 0)


def test_plan_cache_distinguishes_scalar_and_tensor_chunk_start(monkeypatch):
    planner = SparseKvDispatchPlanner(mesh_device=None, links=1)
    build = Mock(side_effect=[object(), object()])
    monkeypatch.setattr(planner, "build", build)
    indices = Mock()
    indices.buffer_address.return_value = 8192
    start_tensor = Mock()
    start_tensor.buffer_address.return_value = 4096
    geometry = dict(stripe_chunk=256, max_rows=8192)

    scalar_plan = planner.plan(indices, chunk_start=4096, **geometry)
    tensor_plan = planner.plan(indices, chunk_start_tensor=start_tensor, **geometry)
    assert scalar_plan is not tensor_plan
    assert planner.plan(indices, chunk_start=4096, **geometry) is scalar_plan
    assert planner.plan(indices, chunk_start_tensor=start_tensor, **geometry) is tensor_plan
    assert build.call_count == 2


@pytest.mark.parametrize("routing_slot", [None, ("layer", 2)])
def test_dispatch_records_routes_only_for_a_reusable_plan(monkeypatch, routing_slot):
    mesh = Mock()
    mesh.get_num_devices.return_value = 16
    planner = SparseKvDispatchPlanner(mesh, links=2)
    indices = Mock()
    indices.buffer_address.return_value = 8192
    geometry = dict(stripe_chunk=160, max_rows=1064960, routing_slot=routing_slot)
    record = Mock()
    send = Mock()
    monkeypatch.setattr(planner, "_replay_buffer", record)
    monkeypatch.setattr(planner, "grids", Mock(return_value=(Mock(), Mock())))
    monkeypatch.setattr(planner, "dispatch_semaphores", Mock(return_value=[Mock() for _ in range(4)]))
    monkeypatch.setattr(ttnn.experimental, "sparse_kv_dispatch", send)
    monkeypatch.setattr(ttnn.experimental, "sparse_kv_plan", Mock(return_value=(Mock(), Mock(), Mock())))
    monkeypatch.setattr(ttnn.experimental, "sparse_kv_dispatch_inbox_slot_bytes", Mock(return_value=128))
    monkeypatch.setattr("models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch._replicated", Mock())

    def dispatch(plan):
        planner.dispatch(Mock(), Mock(), plan, ttnn.experimental.SparseKvDispatchPart.ALL, query_rows=160, sp_axis=0)
        return send.call_args.kwargs

    independent = planner.plan(indices, record_routes=False, **geometry)
    call = dispatch(independent)
    assert call["replay"] == call["replay_generation"] == 0
    assert call["replay_buffer"] is None and not call["skip_exchange"]
    record.assert_not_called()

    # The same addresses may serve a different layer which reuses its top-k.
    shared = planner.plan(indices, **geometry)
    assert shared is not independent and planner.plan(indices, **geometry) is shared
    assert planner.plan(indices, record_routes=False, **geometry) is independent
    first, second = dispatch(shared), dispatch(shared)
    slot = 1 if routing_slot is None else routing_slot
    record.assert_called_once_with(slot, geometry["max_rows"], geometry["stripe_chunk"])
    assert first["replay"] == 1 and not first["skip_exchange"]
    assert second["replay"] == 2 and second["skip_exchange"]
    assert first["replay_buffer"] is second["replay_buffer"] is record.return_value
    assert first["replay_generation"] == second["replay_generation"] == shared.generation


@pytest.mark.parametrize(
    "nonempty, expected",
    [
        ([True] * 4, {0: (0, 1), 1: (0, 2), 2: (0, 3), 3: (1, 0)}),
        ([True, True, True, False], {0: (0, 1), 1: (0, 2), 2: (1, 0)}),
        ([True, False, False, False], {0: (1, 0)}),
        ([False, True, False, True], {1: (0, 3), 3: (1, 1)}),
        ([False] * 4, {}),
        ([True], {0: (1, 0)}),
    ],
    ids=["all", "empty_tail", "one", "gaps", "none", "unpacked"],
)
def test_packed_presend_targets(nonempty, expected):
    assert packed_presend_targets(nonempty) == expected


# Forwards of the GLM multi-user test's packed schedule, plus gaps and one slot filling a whole forward.
FORWARDS = [
    [PrefillChunk(0, 0, C), PrefillChunk(2, 0, 14), PrefillChunk(1, 0, C), E],
    [PrefillChunk(0, C, 2 * C), PrefillChunk(1, C, C + 11), PrefillChunk(3, 0, C), PrefillChunk(3, C, 2 * C)],
    [PrefillChunk(0, 2 * C, 3 * C), E, E, E],
    [E, PrefillChunk(4, 0, C), E, PrefillChunk(5, 0, 7)],
    [PrefillChunk(6, k * C, (k + 1) * C) for k in range(4)],
]
# Pipeline stages over GLM-5.3 layer kinds: starting on a full or a shared layer, consecutive shared layers.
STAGES = [
    ["full", "full", "full", "shared"],
    ["shared", "full", "shared", "shared"],
    ["full", "shared", "shared", "shared", "full", "shared"],
]


def _simulate(kinds, chunks, traced):
    """Runs one packed forward's attention steps in the block's order and checks each pre-send. Returns
    (pre-sends, sent steps, step order); every dispatched (shared) step but the stage's first must receive one."""
    n = len(chunks)
    running = [traced or not c.is_empty for c in chunks]
    targets = packed_presend_targets(running)
    order = [(layer, k) for layer in range(len(kinds)) for k in range(n) if running[k]]
    position = {step: i for i, step in enumerate(order)}
    # Traced runs every position; its empty ones in a scratch slot. Metadata stands in for slot and start on device.
    metadata = [("meta", k) for k in range(n)] if traced else None
    slot = lambda k: ("scratch" if chunks[k].is_empty else chunks[k].slot_id) if traced else chunks[k].slot_id
    written = {}  # (layer, slot) -> rows written so far in this forward, as (start, end) ranges with the step index
    injected = [("seed", k) for k in range(n)] if kinds[0] == "shared" else None  # an upstream stage's indices
    presends, received = [], set()
    for layer, kind in enumerate(kinds):
        indexer_indices = injected if kind == "shared" else None
        chunk_indices = []
        for k in range(n):
            if not running[k]:
                chunk_indices.append(None)
                continue
            step = (layer, k)
            # The step writes its chunk's KV before its attention (and before its pre-send is enqueued).
            if not chunks[k].is_empty:
                written.setdefault((layer, slot(k)), []).append(
                    (chunks[k].actual_start, chunks[k].actual_end, position[step])
                )
            own_indices = indexer_indices[k] if indexer_indices is not None else ("full", layer, k)
            nxt = TtPrefillBlock._packed_next_step(
                targets[k],
                chunks=chunks,
                metadata=metadata,
                indexer_indices=indexer_indices,
                own=k,
                chunk_indices=chunk_indices,
            )
            chunk_indices.append(own_indices)
            if nxt is None:
                # Only a full layer's next chunk is skipped: it computes its own top-k.
                assert kind == "full" and targets[k][0] == 0, step
                continue
            assert isinstance(nxt, PresendStep)
            target = (layer + nxt.layer_offset, targets[k][1])
            # ttMLA pre-sends only for a dispatched (shared) step in this stage.
            if target[0] >= len(kinds) or kinds[target[0]] != "shared":
                continue
            assert position[target] == position[step] + 1, f"{step} pre-sends for {target}, not the next step"
            j = target[1]
            # The target step's own indices: injected ones, or (next layer) the full layer's for chunk j.
            expected = injected[j] if kind == "shared" else ("full", layer, j)
            got = own_indices if nxt.indices is None else nxt.indices
            assert got == expected, f"{step} -> {target}: indices {got}, expected {expected}"
            if traced:
                assert nxt.metadata == metadata[j]
            else:
                assert (nxt.cache_user_id, nxt.kv_actual_isl) == (chunks[j].slot_id, chunks[j].actual_start)
            # PREFIX reads rows below the target chunk's start; any of them this forward writes is written already.
            for start, end, at in written.get((target[0], slot(j)), []):
                if start < chunks[j].actual_start:
                    assert at <= position[step], f"{step} pre-sends rows [{start}, {end}) written at step {at}"
            for later in order[position[step] + 1 :]:
                lk = later[1]
                if later[0] == target[0] and slot(lk) == slot(j) and not chunks[lk].is_empty:
                    assert (
                        chunks[lk].actual_start >= chunks[j].actual_start
                    ), f"{step} pre-sends {target}'s prefix before {later} writes part of it"
            presends.append((step, target))
            received.add(target)
        if kind == "full":
            injected = chunk_indices
    sent = [step for step in order if kinds[step[0]] == "shared"]
    missing = [step for step in sent if step not in received and position[step] > 0]
    assert not missing, f"sent steps without a pre-send: {missing}"
    return presends, sent, order


@pytest.mark.parametrize("traced", [False, True], ids=["eager", "traced"])
@pytest.mark.parametrize("kinds", STAGES, ids=lambda kinds: "-".join(k[0] for k in kinds))
@pytest.mark.parametrize("f", range(len(FORWARDS)))
def test_packed_presend_targets_next_step(kinds, f, traced):
    chunks = FORWARDS[f]
    presends, sent, order = _simulate(kinds, chunks, traced)
    # Every sent step but the stage's first got its prefix ahead of time, from exactly one pre-send.
    assert len(presends) == len([s for s in sent if s != order[0]])


def test_packed_presend_exhaustive_small():
    """Every forward of up to three chunks over two users at up to three chunks each, on a stage of every kind."""
    slots = [(u, k) for u in range(2) for k in range(3)] + [None]
    for forward in itertools.product(slots, repeat=3):
        # A slot's chunks run in order within a forward (validate_chunks), and only once each.
        real = [c for c in forward if c is not None]
        if len(set(real)) != len(real):
            continue
        if any(a[0] == b[0] and a[1] > b[1] for i, a in enumerate(real) for b in real[i + 1 :]):
            continue
        chunks = [E if c is None else PrefillChunk(c[0], c[1] * C, (c[1] + 1) * C) for c in forward]
        for kinds in STAGES:
            for traced in (False, True):
                _simulate(kinds, chunks, traced)
