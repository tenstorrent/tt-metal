# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The serving runtime's packed forward on the host, no device: which chunks of a forward run grouped, what each
forward writes and publishes around the model, and the adapter's opt-in.

``ErgoPrefillRuntime.prefill_forward`` splits the runner's forward into each slot's run of chunks and the run by
``group_chunks``; a group goes through ``prefill_forward_group`` and every other chunk through the one-chunk path. The
model, metadata writes and ring copies are stand-ins that record their calls; with the drafter, its slabs and rings are
one more window the forward loads, passes to the model and exports before acking its layers. The ttnn stand-in aliases
as ttnn does: a slice over a tensor's whole extent and a concat of one tensor return that tensor, so freeing the input
or the parts frees the result, and any use of a freed tensor raises as a deallocated device tensor would.
"""

from types import SimpleNamespace

import pytest

from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.prefill_chunk import PrefillChunk, packed_forward_refusals
from models.demos.ergo_d_p.tt import tt_prefill_runtime
from models.demos.ergo_d_p.tt.runners.adapters.ergo import ErgoKvCaches, ErgoPrefillAdapter
from models.demos.ergo_d_p.tt.tt_prefill_runtime import ErgoPrefillRuntime

SP = 4
CHUNK = 5120
ROWS = CHUNK // SP
SLIDING = [True, True, False]
WINDOW = 512
DRAFTER_WINDOW, DRAFTER_LAYERS = 32768, 5


class Tensor:
    """A device-tensor stand-in naming where it came from; ``deallocate`` frees it and ``use`` refuses a freed one."""

    def __init__(self, name, rows=ROWS):
        self.name, self.shape, self.freed = name, [1, 1, rows], False

    def deallocate(self, force=True):
        self.freed = True

    def use(self):
        if self.freed:
            raise RuntimeError(f"Tensor {self.name} is not allocated")
        return self


def fake_slice(t, begin, end, memory_config):
    """``ttnn.slice``: the input itself over its whole extent, else a new tensor."""
    t.use()
    if not any(begin) and list(end) == t.shape:
        return t
    return Tensor(f"{t.name}[{begin[2] // ROWS}]", rows=end[2] - begin[2])


def fake_concat(ts, dim, memory_config):
    """``ttnn.concat``: a lone input itself, else a new tensor."""
    if len(ts) == 1:
        return ts[0].use()
    return Tensor("+".join(t.use().name for t in ts), rows=sum(t.shape[dim] for t in ts))


class Model:
    """Records every forward with its chunks' slot starts and every layer it reports."""

    def __init__(self, calls, drafter=None):
        self.calls, self.ccl, self.drafter = calls, None, drafter

    def prefill_forward(self, x, rope, kv, metadata, slot_start, skip_lm_head, on_layer_complete, drafter_slabs):
        assert (drafter_slabs is None) == (self.drafter is None)
        self.calls.append(("forward", [x.use().name], [slot_start]))
        for i in range(len(SLIDING)):
            if on_layer_complete is not None:
                on_layer_complete(i)
        return Tensor("logits" if not skip_lm_head else "out")

    def prefill_forward_group(self, xs, rope, kv, metadatas, slot_starts, on_layer_complete, drafter_slabs):
        assert len(metadatas) == len(xs) and (drafter_slabs is None) == (self.drafter is None)
        self.calls.append(("group", [x.use().name for x in xs], slot_starts))
        for i in range(len(SLIDING)):
            if on_layer_complete is not None:
                on_layer_complete(i)
        return [Tensor("out") for _ in xs]

    def write_group_padding(self, chunks):
        self.calls.append(("padding", [(c.actual_start, c.actual_end) for c in chunks]))


def make_runtime(
    monkeypatch, moe_chunks=2, sink=True, swaps=True, is_first_rank=True, is_last_rank=True, drafter=False
):
    """A runtime over stand-ins, recording calls in order, with a window-only cache of two slots; ``drafter`` adds
    the drafter's slabs and rings."""
    calls = []
    fake_ttnn = SimpleNamespace(
        DRAM_MEMORY_CONFIG=None,
        slice=fake_slice,
        concat=fake_concat,
        zeros_like=lambda t: Tensor("zeros", rows=t.use().shape[2]),
        deallocate=lambda t: t.deallocate(),
        synchronize_device=lambda mesh_device: None,
    )
    monkeypatch.setattr(tt_prefill_runtime, "ttnn", fake_ttnn)
    monkeypatch.setattr(
        tt_prefill_runtime,
        "write_chunk_metadata",
        lambda metadata, chunk, **kwargs: calls.append(("metadata", metadata, chunk)),
    )
    monkeypatch.setattr(
        tt_prefill_runtime,
        "import_window_rings",
        lambda mesh, slabs, rings, ccl, *, slot, end, **kwargs: calls.append(("load", rings, slot, end)),
    )
    monkeypatch.setattr(
        tt_prefill_runtime,
        "export_window_rings",
        lambda mesh, slabs, rings, ccl, *, slot, end, **kwargs: calls.append(("export", rings, slot, end)),
    )
    monkeypatch.setattr(tt_prefill_runtime, "rings_hold_slabs", lambda *args, **kwargs: False)
    runtime = ErgoPrefillRuntime.__new__(ErgoPrefillRuntime)
    runtime.moe_chunks, runtime.max_chunk_size = moe_chunks, CHUNK
    runtime.config = SimpleNamespace(
        sp_factor=SP,
        sp_axis=0,
        default_chunk_size=CHUNK,
        max_seq_len=64 * CHUNK,
        first_layer_idx=0,
        num_layers=len(SLIDING),
        is_first_rank=is_first_rank,
        is_last_rank=is_last_rank,
    )
    dspark = SimpleNamespace(sliding_window=DRAFTER_WINDOW, num_hidden_layers=DRAFTER_LAYERS) if drafter else None
    runtime.hf_config = SimpleNamespace(sliding_window=WINDOW, drafter=dspark)
    runtime.mesh_device, runtime.rope_indexed = None, {CHUNK: None}
    runtime.model = Model(calls, drafter="drafter" if drafter else None)
    runtime.metadata = "one"
    runtime.group_metadata = [f"group {k}" for k in range(moe_chunks)]
    runtime.ring_end = {}
    runtime._embed_tokens = lambda t: Tensor(f"embed {t.use().name}")
    runtime._layer_completion_sink = (
        SimpleNamespace(layers_completed=lambda a, b, slot, start, end: calls.append(("done", a, slot, start, end)))
        if sink
        else None
    )
    runtime.expert_swaps = (
        SimpleNamespace(
            before_chunk=lambda: calls.append(("before",)),
            after_chunk=lambda chunks=1: calls.append(("after", chunks)),
        )
        if swaps
        else None
    )
    kv = SimpleNamespace(
        num_users=2,
        bounded_sliding=True,
        layer_map=[(sliding, 0, 1) for sliding in SLIDING],
        sliding_capacity=2 * CHUNK,
    )
    caches = ErgoKvCaches([kv], rings="rings")
    if drafter:
        caches.drafter_slabs, caches.drafter_rings = SimpleNamespace(sliding_capacity=8 * CHUNK), "drafter rings"
    return runtime, caches, calls


def forwards(calls):
    return [call for call in calls if call[0] in ("forward", "group")]


def chunk(slot, k, end=None):
    return PrefillChunk(slot, k * CHUNK, (k + 1) * CHUNK if end is None else end)


@pytest.mark.parametrize(
    "chunks, expected",
    [
        ([chunk(0, 2), chunk(0, 3)], [("group", ["embed in[0]", "embed in[1]"], [(0, 2 * CHUNK), (0, 3 * CHUNK)])]),
        (
            [chunk(0, 3), chunk(0, 4)],
            [("forward", ["embed in[0]"], [(0, 3 * CHUNK)]), ("forward", ["embed in[1]"], [(0, 4 * CHUNK)])],
        ),
        (
            [chunk(1, 0), chunk(0, 4)],
            [("forward", ["embed in[0]"], [(1, 0)]), ("forward", ["embed in[1]"], [(0, 4 * CHUNK)])],
        ),
        ([chunk(0, 6), PrefillChunk(0, 0, 0)], [("forward", ["embed in[0]"], [(0, 6 * CHUNK)])]),
        (
            [chunk(0, 4), chunk(0, 5, 5 * CHUNK + 7)],
            [("group", ["embed in[0]", "embed in[1]"], [(0, 4 * CHUNK), (0, 5 * CHUNK)])],
        ),
        (
            [PrefillChunk(0, 4 * CHUNK + 64, 5 * CHUNK + 64), PrefillChunk(0, 5 * CHUNK + 64, 6 * CHUNK + 64)],
            [("forward", ["embed in[0]"], [(0, 4 * CHUNK + 64)]), ("forward", ["embed in[1]"], [(0, 5 * CHUNK + 64)])],
        ),
    ],
    ids=["even-pair", "odd-pair-alone", "two-slots", "one-chunk-and-empty", "partial-tail", "off-grid"],
)
def test_packed_forward_groups_on_the_absolute_grid(monkeypatch, chunks, expected):
    runtime, kv, calls = make_runtime(monkeypatch)
    inp = Tensor("in", rows=2 * ROWS)
    assert runtime.prefill_forward(inp, kv, chunks) is None
    assert forwards(calls) == expected
    assert inp.freed


def group(slot, ks, inputs):
    return ("group", [f"embed in[{i}]" for i in inputs], [(slot, k * CHUNK) for k in ks])


def alone(slot, k, i):
    return ("forward", [f"embed in[{i}]"], [(slot, k * CHUNK)])


@pytest.mark.parametrize(
    "chunks, expected",
    [
        ([chunk(0, k) for k in range(4)], [group(0, [0, 1], [0, 1]), group(0, [2, 3], [2, 3])]),
        ([chunk(0, k) for k in range(4, 8)], [group(0, [4, 5, 6, 7], [0, 1, 2, 3])]),
        ([chunk(0, 20), chunk(0, 21, 21 * CHUNK + 5)] + [PrefillChunk(0, 0, 0)] * 2, [group(0, [20, 21], [0, 1])]),
        ([chunk(0, k) for k in range(5, 9)], [alone(0, 5, 0), group(0, [6, 7], [1, 2]), alone(0, 8, 3)]),
        ([chunk(1, 2), chunk(1, 3), chunk(0, 8), chunk(0, 9)], [group(1, [2, 3], [0, 1]), group(0, [8, 9], [2, 3])]),
    ],
    ids=["warm-pairs", "quad", "tail-pair", "off-grid", "two-slots"],
)
def test_packed_forward_of_four_follows_the_schedule(monkeypatch, chunks, expected):
    runtime, kv, calls = make_runtime(monkeypatch, moe_chunks=4)
    runtime.prefill_forward(Tensor("in", rows=4 * ROWS), kv, chunks)
    assert forwards(calls) == expected
    sizes = [len(call[1]) for call in forwards(calls)]
    assert [call[1] for call in calls if call[0] == "after"] == sizes, "one move boundary per forward"
    group_metadata = [call[1] for call in calls if call[0] == "metadata" and call[1] != "one"]
    assert group_metadata == [f"group {k}" for size in sizes if size > 1 for k in range(size)]


def test_grouped_forward_loads_once_publishes_every_chunk_and_exports_at_its_end(monkeypatch):
    runtime, kv, calls = make_runtime(monkeypatch)
    runtime.prefill_forward(Tensor("in", rows=2 * ROWS), kv, [chunk(1, 2), chunk(1, 3, 3 * CHUNK + 9)])
    first, second = (1, 2 * CHUNK, 3 * CHUNK), (1, 3 * CHUNK, 3 * CHUNK + 9)
    done = [("done", layer, *chunk) for layer in (2, 0, 1) for chunk in (first, second)]
    assert calls == [
        ("load", "rings", 1, 2 * CHUNK),
        ("metadata", "group 0", first),
        ("metadata", "group 1", second),
        ("padding", [first[1:], second[1:]]),
        ("before",),
        ("group", ["embed in[0]", "embed in[1]"], [(1, 2 * CHUNK), (1, 3 * CHUNK)]),
        done[0],
        done[1],
        ("after", 2),
        ("export", "rings", 1, 3 * CHUNK + 9),
        *done[2:],
    ]
    assert runtime.ring_end == {1: 3 * CHUNK + 9}


def test_drafter_window_loads_exports_and_acks_after_the_target_layers(monkeypatch):
    runtime, kv, calls = make_runtime(monkeypatch, drafter=True)
    runtime.prefill_forward(Tensor("in", rows=2 * ROWS), kv, [chunk(1, 2), chunk(1, 3, 3 * CHUNK + 9)])
    first, second = (1, 2 * CHUNK, 3 * CHUNK), (1, 3 * CHUNK, 3 * CHUNK + 9)
    drafter_layers = range(len(SLIDING), len(SLIDING) + DRAFTER_LAYERS)
    done = [("done", layer, *chunk) for layer in (2, 0, 1, *drafter_layers) for chunk in (first, second)]
    assert calls == [
        ("load", "rings", 1, 2 * CHUNK),
        ("load", "drafter rings", 1, 2 * CHUNK),
        ("metadata", "group 0", first),
        ("metadata", "group 1", second),
        ("padding", [first[1:], second[1:]]),
        ("before",),
        ("group", ["embed in[0]", "embed in[1]"], [(1, 2 * CHUNK), (1, 3 * CHUNK)]),
        done[0],
        done[1],
        ("after", 2),
        ("export", "rings", 1, 3 * CHUNK + 9),
        ("export", "drafter rings", 1, 3 * CHUNK + 9),
        *done[2:],
    ]


def test_drafter_caches_need_the_drafter(monkeypatch):
    runtime, kv, _ = make_runtime(monkeypatch, drafter=True)
    runtime.model.drafter = None
    with pytest.raises(AssertionError, match="drafter caches without a drafter"):
        runtime.prefill_forward(Tensor("in", rows=2 * ROWS), kv, [chunk(0, 0), chunk(0, 1)])


def test_one_chunk_forward_keeps_the_prefill_chunk_order(monkeypatch):
    runtime, kv, calls = make_runtime(monkeypatch, moe_chunks=1, sink=False, swaps=False)
    logits = runtime.prefill_chunk(
        Tensor("in"), kv, slot_id=0, actual_start=CHUNK, actual_end=2 * CHUNK, skip_lm_head=False
    )
    assert logits.name == "logits"
    assert calls == [
        ("load", "rings", 0, CHUNK),
        ("metadata", "one", (0, CHUNK, 2 * CHUNK)),
        ("forward", ["embed in"], [(0, CHUNK)]),
        ("export", "rings", 0, 2 * CHUNK),
    ]


def test_one_chunk_packed_forward_embeds_its_input_unsliced(monkeypatch):
    runtime, kv, calls = make_runtime(monkeypatch, moe_chunks=1)
    inp = Tensor("in")
    logits = runtime.prefill_forward(inp, kv, [chunk(0, 1)], skip_lm_head=False)
    assert logits.name == "logits" and not logits.freed
    assert forwards(calls) == [("forward", ["embed in"], [(0, CHUNK)])]
    assert inp.freed


@pytest.mark.parametrize("is_first_rank", [True, False], ids=["first-rank", "middle-rank"])
@pytest.mark.parametrize(
    "chunks, expected",
    [
        ([chunk(0, 1)], [("forward", ["in"], [(0, CHUNK)])]),
        ([chunk(0, 1), PrefillChunk(0, 0, 0)], [("forward", ["in[0]"], [(0, CHUNK)])]),
    ],
    ids=["one-chunk", "one-chunk-and-empty"],
)
def test_later_rank_packed_forward_returns_a_live_activation(monkeypatch, is_first_rank, chunks, expected):
    runtime, kv, calls = make_runtime(
        monkeypatch, moe_chunks=len(chunks), is_first_rank=is_first_rank, is_last_rank=False
    )
    out = runtime.prefill_forward(Tensor("in", rows=len(chunks) * ROWS), kv, chunks)
    assert not out.freed and out.shape == [1, 1, len(chunks) * ROWS]
    prefix = "embed " if is_first_rank else ""
    assert forwards(calls) == [(op, [prefix + name for name in names], starts) for op, names, starts in expected]


def test_packed_forward_refuses_a_headed_group(monkeypatch):
    runtime, kv, _ = make_runtime(monkeypatch)
    with pytest.raises(AssertionError):
        runtime.prefill_forward(Tensor("in", rows=2 * ROWS), kv, [chunk(0, 0), chunk(0, 1)], skip_lm_head=False)


@pytest.mark.parametrize("forward_chunks", [1, 2, 4])
def test_adapter_builds_the_runtime_at_the_forward_width(monkeypatch, forward_chunks):
    built = {}
    monkeypatch.setattr(tt_prefill_runtime.ErgoPrefillRuntime, "__init__", lambda self, **kwargs: built.update(kwargs))
    params = PrefillRunParams(
        mesh_shape=(SP, 8),
        num_layers=4,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=8 * CHUNK,
        chunk_size=CHUNK,
        num_users=2,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=True,
        weight_cache_path=None,
        forward_chunks=forward_chunks,
    )
    ErgoPrefillAdapter().build_runtime(mesh_device=None, hf_config=None, params=params)
    assert built["moe_chunks"] == forward_chunks
    assert ErgoPrefillAdapter.supports_packed_forward
    assert packed_forward_refusals(2, supports_packed_forward=ErgoPrefillAdapter.supports_packed_forward) == []
