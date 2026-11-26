# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
import torch

from models.demos.qwen38_flash_next.tt.slot_prefill_trace import signature


def test_signature_distinguishes_valid_lengths_and_ending_slots():
    valid = torch.tensor([[128, 64], [0, 128]])
    ends = torch.tensor([[False, True], [False, False]])
    a = signature(0, 128, valid, ends)
    assert a == signature(0, 128, valid.clone(), ends.clone())
    changed = valid.clone()
    changed[0, 1] = 65
    assert a != signature(0, 128, changed, ends)
    changed_ends = ends.clone()
    changed_ends[1, 1] = True
    assert a != signature(0, 128, valid, changed_ends)
    assert a != signature(128, 128, valid, ends)


def test_signature_rejects_invalid_metadata(expect_error):
    with expect_error(ValueError, ".*"):
        signature(0, 128, torch.tensor([[0]]), torch.tensor([[True]]))
    with expect_error(ValueError, ".*"):
        signature(0, 128, torch.tensor([[129]]), torch.tensor([[False]]))
    with expect_error(ValueError, ".*"):
        signature(0, 128, torch.tensor([[1]]), torch.tensor([[False, False]]))


from unittest.mock import patch

from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTrace


def test_trace_capture_and_replay():
    mesh = object()
    controller = SlotPrefillTrace(mesh)
    sig = signature(0, 128, torch.tensor([[128]]), torch.tensor([[False]]))

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.return_value = 42

        assert controller.capture(sig, lambda: "output") == "output"
        assert controller.replay(sig) == "output"

        mock.execute_trace.assert_called_once_with(mesh, 42, cq_id=0, blocking=True)

        controller.release()
        mock.release_trace.assert_called_once_with(mesh, 42)


def test_trace_rejects_different_signature(expect_error):
    controller = SlotPrefillTrace(object())
    a = signature(0, 128, torch.tensor([[128]]), torch.tensor([[False]]))
    b = signature(128, 128, torch.tensor([[128]]), torch.tensor([[False]]))

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.return_value = 42
        controller.capture(a, lambda: None)

        with expect_error(ValueError, ".*"):
            controller.replay(b)

        mock.execute_trace.assert_not_called()
        controller.release()


def test_trace_rejects_repeated_capture(expect_error):
    controller = SlotPrefillTrace(object())
    sig = signature(0, 128, torch.tensor([[128]]), torch.tensor([[False]]))

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.return_value = 42
        controller.capture(sig, lambda: None)

        with expect_error(RuntimeError, ".*"):
            controller.capture(sig, lambda: None)

        controller.release()


def test_trace_capture_failure_releases_resources(expect_error):
    controller = SlotPrefillTrace(object())
    sig = signature(0, 128, torch.tensor([[128]]), torch.tensor([[False]]))

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.return_value = 42

        def fail():
            raise RuntimeError("capture failed")

        with expect_error(RuntimeError, "capture failed"):
            controller.capture(sig, fail)

        assert controller.trace_id is None
        mock.release_trace.assert_called_once()


def test_trace_replay_before_capture_fails(expect_error):
    controller = SlotPrefillTrace(object())
    sig = signature(0, 128, torch.tensor([[128]]), torch.tensor([[False]]))

    with expect_error(RuntimeError, "No captured"):
        controller.replay(sig)


def test_slot_prefill_cache_lifecycle():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    entry = cache.create("signature-A")

    assert cache.entry is entry
    assert cache.get("signature-A") is None
    assert cache.get("signature-B") is None

    cache.invalidate()
    assert cache.entry is None


def test_slot_prefill_cache_retains_multiple_entries():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    mesh = object()
    lengths = (128, 256, 512, 1024, 2048)
    cache = SlotPrefillTraceCache(mesh, max_entries=len(lengths))
    entries = {}
    released = []

    class Buffer:
        def __init__(self, length):
            self.length = length

        def free(self):
            released.append(self.length)

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.side_effect = list(range(1, len(lengths) + 1))

        for length in lengths:
            sig = signature(
                0,
                length,
                torch.tensor([[length]]),
                torch.tensor([[True]]),
            )
            entry = cache.create(sig)
            entry.buffers.register({length: Buffer(length)}, {}, {}, {})
            entry.controller.capture(sig, lambda: object())
            entry.ready = True
            entries[length] = entry

        assert len(cache.entries) == len(lengths)
        assert len({id(e.buffers) for e in entries.values()}) == len(lengths)
        assert len({e.controller.trace.trace_id for e in entries.values()}) == len(lengths)

        for length in (*lengths, 128):
            entry = entries[length]
            assert cache.get(entry.signature) is entry
            assert entry.controller.replay(entry.signature) is entry.controller.trace.output

        assert mock.execute_trace.call_count == len(lengths) + 1

        cache.release()

        assert mock.release_trace.call_count == len(lengths)
        assert sorted(released) == list(lengths)
        assert cache.entries == {}
        assert cache.entry is None


def test_slot_prefill_cache_capacity(expect_error):
    pass

    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None, max_entries=2)

    first = cache.create("A")
    second = cache.create("B")

    with expect_error(RuntimeError, "cache is full"):
        cache.create("C")

    assert cache.entries == {"A": first, "B": second}

    cache.release()


def test_slot_prefill_cache_duplicate_signature(expect_error):
    pass

    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    first = cache.create("A")

    with expect_error(RuntimeError, "already exists"):
        cache.create("A")

    assert cache.entries["A"] is first

    cache.release()


def test_slot_prefill_cache_release_idempotent():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    cache.create("signature-A")

    cache.release()
    cache.release()

    assert cache.entry is None


def test_slot_prefill_trace_release_order(monkeypatch):
    from models.demos.qwen38_flash_next.tt import slot_prefill_trace as mod

    events = []
    mesh = object()
    cache = mod.SlotPrefillTraceCache(mesh)
    entry = cache.create("signature-A")

    class FakeBuffer:
        def free(self):
            events.append("buffer_free")

    entry.buffers.inputs["test"] = FakeBuffer()
    entry.controller.trace.trace_id = 123

    monkeypatch.setattr(
        mod.ttnn,
        "synchronize_device",
        lambda device: events.append("sync"),
    )
    monkeypatch.setattr(
        mod.ttnn,
        "release_trace",
        lambda device, trace_id: events.append("trace_release"),
    )

    cache.invalidate()

    assert events == [
        "sync",
        "trace_release",
        "buffer_free",
    ]
    assert cache.entry is None


def test_slot_prefill_trace_release_failure_preserves_buffers(monkeypatch, expect_error):
    from models.demos.qwen38_flash_next.tt import slot_prefill_trace as mod

    events = []
    cache = mod.SlotPrefillTraceCache(object())
    entry = cache.create("signature-A")

    class FakeBuffer:
        def free(self):
            events.append("buffer_free")

    entry.buffers.inputs["test"] = FakeBuffer()
    entry.controller.trace.trace_id = 123

    monkeypatch.setattr(
        mod.ttnn,
        "synchronize_device",
        lambda device: events.append("sync"),
    )

    def fail_release(device, trace_id):
        events.append("trace_release")
        raise RuntimeError("release failed")

    monkeypatch.setattr(mod.ttnn, "release_trace", fail_release)

    with expect_error(RuntimeError, "release failed"):
        cache.invalidate()

    assert events == ["sync", "trace_release"]
    assert cache.entry is entry
    assert entry.buffers.inputs


def test_slot_prefill_buffer_owner_copies_mapping():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import PersistentSlotPrefillBuffers

    events = []

    class FakeBuffer:
        def free(self):
            events.append("freed")

    original = {128: FakeBuffer()}
    owner = PersistentSlotPrefillBuffers()
    owner.register(original, {}, {}, {})
    original.clear()
    assert 128 in owner.inputs
    owner.release()
    owner.release()
    assert events == ["freed"]


def test_slot_prefill_buffer_owner_rejects_reregistration(expect_error):
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import PersistentSlotPrefillBuffers

    owner = PersistentSlotPrefillBuffers()
    owner.register({128: object()}, {}, {}, {})
    with expect_error(RuntimeError, "already registered"):
        owner.register({}, {}, {}, {})
    assert 128 in owner.inputs


def test_slot_prefill_buffer_owner_rejects_register_after_release(expect_error):
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import PersistentSlotPrefillBuffers

    owner = PersistentSlotPrefillBuffers()
    owner.release()
    with expect_error(RuntimeError, "already released"):
        owner.register({}, {}, {}, {})


def test_slot_prefill_buffer_release_retry_after_failure(expect_error):
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import PersistentSlotPrefillBuffers

    events = []

    class Buffer:
        def __init__(self, name):
            self.name = name
            self.fail_once = name == "second"

        def free(self):
            events.append(self.name)
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("temporary free failure")

    owner = PersistentSlotPrefillBuffers()
    owner.register({"first": Buffer("first"), "second": Buffer("second")}, {}, {}, {})
    with expect_error(RuntimeError, "temporary free failure"):
        owner.release()
    assert "first" not in owner.inputs
    assert "second" in owner.inputs
    owner.release()
    owner.release()
    assert events == ["first", "second", "second"]


def test_slot_prefill_cache_invalidation_failure_keeps_old_entry(monkeypatch, expect_error):
    from models.demos.qwen38_flash_next.tt import slot_prefill_trace as mod

    mesh = object()
    cache = mod.SlotPrefillTraceCache(mesh)

    original = cache.create("A")
    second = cache.create("B")

    original.controller.trace.trace_id = 123

    monkeypatch.setattr(mod.ttnn, "synchronize_device", lambda device: None)

    def fail_release(device, trace_id):
        raise RuntimeError("release failed")

    monkeypatch.setattr(mod.ttnn, "release_trace", fail_release)

    with expect_error(RuntimeError, "release failed"):
        cache.invalidate("A")

    # Failed invalidation must not remove the entry from the cache.
    assert cache.entries["A"] is original
    assert cache.entries["B"] is second
    assert original.controller.trace.trace_id == 123

    # Restore release behavior and retry cleanup.
    monkeypatch.setattr(mod.ttnn, "release_trace", lambda device, trace_id: None)

    cache.invalidate("A")

    assert "A" not in cache.entries
    assert cache.entries["B"] is second

    cache.release()


def test_slot_prefill_shared_rope_reference_count(monkeypatch):
    from models.demos.qwen38_flash_next.tt import slot_attention as mod

    # Exercise the ownership implementation without allocating device tensors.
    indexer_cls = next(
        cls for cls in vars(mod).values() if isinstance(cls, type) and "prepare_trace_block_rope" in cls.__dict__
    )

    indexer = object.__new__(indexer_cls)

    key = (0, 128, 4)
    cos = object()
    sin = object()

    indexer._prepared_trace_rope = {key: (cos, sin)}
    indexer._prepared_trace_rope_refs = {key: 2}

    released = []
    monkeypatch.setattr(
        mod.ttnn,
        "deallocate",
        lambda tensor: released.append(tensor),
    )

    indexer.release_trace_block_rope(key)

    assert released == []
    assert indexer._prepared_trace_rope_refs[key] == 1
    assert key in indexer._prepared_trace_rope

    indexer.release_trace_block_rope(key)

    assert released == [cos, sin]
    assert key not in indexer._prepared_trace_rope
    assert key not in indexer._prepared_trace_rope_refs


def test_supported_slot_prefill_trace_shapes():
    from models.demos.qwen38_flash_next.tt.model import (
        SLOT_PREFILL_CHUNK_TOKENS,
        SLOT_PREFILL_TRACE_LENGTHS,
        prefill_passes,
        slot_prefill_trace_shape,
    )

    assert SLOT_PREFILL_TRACE_LENGTHS == (128, 256, 512, 1024, 2048)

    for length in SLOT_PREFILL_TRACE_LENGTHS:
        passes = prefill_passes(length, SLOT_PREFILL_CHUNK_TOKENS)
        assert passes == [(0, length)]
        assert slot_prefill_trace_shape(passes) == length


def test_unsupported_slot_prefill_trace_shapes():
    from models.demos.qwen38_flash_next.tt.model import prefill_passes, slot_prefill_trace_shape

    for length in (384, 640, 768, 896):
        assert slot_prefill_trace_shape(prefill_passes(length, 1024)) is None

    assert slot_prefill_trace_shape(prefill_passes(1152, 1024)) is None
    assert slot_prefill_trace_shape([(128, 128)]) is None
    assert slot_prefill_trace_shape([]) is None


def test_sparse_qsa_trace_constants(monkeypatch):
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt import slot_attention as mod

    indexer = object.__new__(mod.SlotQSAIndexer)
    indexer.mesh = object()
    indexer._rope_offset = 0

    uploaded = []
    released = []

    def upload(*args):
        tensor = object()
        uploaded.append(tensor)
        return tensor

    indexer.cfg = SimpleNamespace(
        compress_ratio=4,
        block_topk=64,
        dense_rows=256,
        budget=256,
        index_width=260,
        n_heads=4,
        rope=SimpleNamespace(rows=lambda *args: (upload(), upload())),
    )

    indexer._put_float = upload
    indexer._put_indices = upload

    monkeypatch.setattr(mod.ttnn, "deallocate", released.append)

    keys = {}

    for length in (256, 512, 1024):
        keys[length] = indexer.prepare_trace_block_rope(0, length)

    sparse = indexer._prepared_trace_sparse

    assert sparse[keys[256]] == ({}, {})

    for length in (512, 1024):
        queries, tails = sparse[keys[length]]

        assert queries
        assert (256, length) in tails

        before = len(uploaded)

        for lo, hi in queries:
            tensor, borrowed = indexer._prefill_query_positions(lo, hi, start=0, end=length)
            assert borrowed
            assert tensor is queries[(lo, hi)]

        assert indexer._prefill_tails(256, length) is tails[(256, length)]

        assert len(uploaded) == before

    before = len(uploaded)

    assert indexer.prepare_trace_block_rope(0, 512) == keys[512]

    assert len(uploaded) == before

    indexer.release_trace_block_rope(keys[512])
    assert not released
    assert keys[512] in sparse

    indexer.release_trace_block_rope(keys[512])
    assert keys[512] not in sparse
    assert keys[1024] in sparse

    indexer.release_trace_block_rope(keys[256])
    indexer.release_trace_block_rope(keys[1024])

    assert not sparse
    assert not indexer._prepared_trace_rope
    assert not indexer._prepared_trace_rope_refs

    assert len(released) == len(uploaded)
    assert set(released) == set(uploaded)


def test_sparse_qsa_eager_query_positions():
    from models.demos.qwen38_flash_next.tt import slot_attention as mod

    indexer = object.__new__(mod.SlotQSAIndexer)

    expected = object()
    indexer._put_float = lambda *args: expected

    tensor, borrowed = indexer._prefill_query_positions(256, 512)

    assert tensor is expected
    assert not borrowed


def test_persistent_prefill_output_address(monkeypatch):
    from models.demos.qwen38_flash_next.tt import slot_prefill_trace as mod

    events = []
    output = object()
    temporary = object()

    monkeypatch.setattr(
        mod.ttnn,
        "copy",
        lambda src, dst: events.append(("copy", src, dst)),
    )
    monkeypatch.setattr(
        mod.ttnn,
        "deallocate",
        lambda tensor: events.append(("free", tensor)),
    )

    buffers = mod.PersistentSlotPrefillBuffers()
    buffers.register({}, {}, {}, {})
    buffers.register_output(output)

    for _ in range(3):
        result = buffers.run_into_output(lambda: temporary)
        assert result is output
        assert buffers.output is output

    assert (
        events
        == [
            ("copy", temporary, output),
            ("free", temporary),
        ]
        * 3
    )

    buffers.release()
    assert events[-1] == ("free", output)
    assert buffers.output is None

    buffers.release()
    assert events.count(("free", output)) == 1


def test_persistent_prefill_output_release_order(monkeypatch):
    from models.demos.qwen38_flash_next.tt import slot_prefill_trace as mod

    events = []
    mesh = object()
    output = object()

    monkeypatch.setattr(
        mod.ttnn,
        "begin_trace_capture",
        lambda *args, **kwargs: 17,
    )
    monkeypatch.setattr(
        mod.ttnn,
        "end_trace_capture",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        mod.ttnn,
        "synchronize_device",
        lambda *args, **kwargs: events.append("sync"),
    )
    monkeypatch.setattr(
        mod.ttnn,
        "release_trace",
        lambda *args, **kwargs: events.append("release_trace"),
    )
    monkeypatch.setattr(
        mod.ttnn,
        "deallocate",
        lambda tensor: events.append(("free", tensor)),
    )

    buffers = mod.PersistentSlotPrefillBuffers()
    buffers.register({}, {}, {}, {})
    buffers.register_output(output)

    controller = mod.PersistentSlotPrefillTraceController(mesh)
    controller.capture("signature", lambda: buffers.output)
    controller.release_with_buffers(buffers)

    assert events == [
        "sync",
        "release_trace",
        ("free", output),
    ]


def test_signature_accepts_padded_completed_prompts():
    ends = torch.tensor([[True, False], [False, False]])

    for length in (128, 256, 512, 1024):
        captured = signature(
            0,
            length,
            torch.tensor([[length, 0], [0, 0]]),
            ends,
        )

        for actual in range(length - 127, length + 1):
            requested = signature(
                0,
                length,
                torch.tensor([[actual, 0], [0, 0]]),
                ends,
            )

            assert requested == captured
            assert hash(requested) == hash(captured)


def test_padded_signature_preserves_slot_topology():
    a = signature(
        0,
        128,
        torch.tensor([[128, 0], [0, 0]]),
        torch.tensor([[True, False], [False, False]]),
    )

    for valid in (
        [[0, 100], [0, 0]],
        [[0, 0], [100, 0]],
        [[100, 0], [100, 0]],
        [[100, 100], [0, 0]],
    ):
        valid = torch.tensor(valid)
        assert a != signature(0, 128, valid, valid > 0)


def test_padded_signature_preserves_continuation_lengths():
    a = signature(
        128,
        128,
        torch.tensor([[128]]),
        torch.tensor([[True]]),
    )
    b = signature(
        128,
        128,
        torch.tensor([[100]]),
        torch.tensor([[True]]),
    )
    assert a != b


def test_padded_prefill_trace_shapes():
    from models.demos.qwen38_flash_next.tt.model import prefill_passes, slot_prefill_trace_shape

    for actual, expected in (
        (1, 128),
        (100, 128),
        (127, 128),
        (129, 256),
        (180, 256),
        (255, 256),
        (500, 512),
        (1000, 1024),
        (1024, 1024),
        (257, None),
        (384, None),
        (768, None),
        (896, None),
        (1025, None),
    ):
        assert slot_prefill_trace_shape(prefill_passes(actual, 1024)) == expected


def test_trace_replays_padded_completed_prompt():
    mesh = object()
    controller = SlotPrefillTrace(mesh)

    captured = signature(
        0,
        128,
        torch.tensor([[128]]),
        torch.tensor([[True]]),
    )
    requested = signature(
        0,
        128,
        torch.tensor([[127]]),
        torch.tensor([[True]]),
    )

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.return_value = 42

        controller.capture(captured, lambda: "output")
        assert controller.replay(requested) == "output"

        mock.begin_trace_capture.assert_called_once()
        mock.execute_trace.assert_called_once_with(mesh, 42, cq_id=0, blocking=True)
        controller.release()


def test_signature_accepts_padded_completed_prompts():
    ends = torch.tensor([[True, False], [False, False]])

    for length in (128, 256, 512, 1024):
        captured = signature(
            0,
            length,
            torch.tensor([[length, 0], [0, 0]]),
            ends,
        )

        for actual in range(length - 127, length + 1):
            requested = signature(
                0,
                length,
                torch.tensor([[actual, 0], [0, 0]]),
                ends,
            )

            assert requested == captured
            assert hash(requested) == hash(captured)


def test_padded_signature_preserves_slot_topology():
    a = signature(
        0,
        128,
        torch.tensor([[128, 0], [0, 0]]),
        torch.tensor([[True, False], [False, False]]),
    )

    for valid in (
        [[0, 100], [0, 0]],
        [[0, 0], [100, 0]],
        [[100, 0], [100, 0]],
        [[100, 100], [0, 0]],
    ):
        valid = torch.tensor(valid)
        assert a != signature(0, 128, valid, valid > 0)


def test_padded_signature_preserves_continuation_lengths():
    a = signature(
        128,
        128,
        torch.tensor([[128]]),
        torch.tensor([[True]]),
    )
    b = signature(
        128,
        128,
        torch.tensor([[100]]),
        torch.tensor([[True]]),
    )
    assert a != b


def test_padded_prefill_trace_shapes():
    from models.demos.qwen38_flash_next.tt.model import prefill_passes, slot_prefill_trace_shape

    for actual, expected in (
        (1, 128),
        (100, 128),
        (127, 128),
        (129, 256),
        (180, 256),
        (255, 256),
        (500, 512),
        (1000, 1024),
        (1024, 1024),
        (257, None),
        (384, None),
        (768, None),
        (896, None),
        (1025, None),
    ):
        assert slot_prefill_trace_shape(prefill_passes(actual, 1024)) == expected


def test_trace_replays_padded_completed_prompt():
    mesh = object()
    controller = SlotPrefillTrace(mesh)

    captured = signature(
        0,
        128,
        torch.tensor([[128]]),
        torch.tensor([[True]]),
    )
    requested = signature(
        0,
        128,
        torch.tensor([[127]]),
        torch.tensor([[True]]),
    )

    with patch("models.demos.qwen38_flash_next.tt.slot_prefill_trace.ttnn") as mock:
        mock.begin_trace_capture.return_value = 42

        controller.capture(captured, lambda: "output")
        assert controller.replay(requested) == "output"

        mock.begin_trace_capture.assert_called_once()
        mock.execute_trace.assert_called_once_with(mesh, 42, cq_id=0, blocking=True)
        controller.release()
