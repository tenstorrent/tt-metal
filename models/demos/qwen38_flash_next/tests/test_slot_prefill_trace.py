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


def test_ten64_cache_lifecycle():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    entry = cache.create("signature-A")

    assert cache.entry is entry
    assert cache.get("signature-A") is None
    assert cache.get("signature-B") is None

    cache.invalidate()
    assert cache.entry is None


def test_ten64_cache_retains_multiple_entries():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    first = cache.create("signature-A")
    second = cache.create("signature-B")

    assert second is not first
    assert cache.entries["signature-A"] is first
    assert cache.entries["signature-B"] is second
    assert len(cache.entries) == 2

    cache.release()

    assert cache.entries == {}
    assert cache.entry is None


def test_ten64_cache_capacity(expect_error):
    pass

    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None, max_entries=2)

    first = cache.create("A")
    second = cache.create("B")

    with expect_error(RuntimeError, "cache is full"):
        cache.create("C")

    assert cache.entries == {"A": first, "B": second}

    cache.release()


def test_ten64_cache_duplicate_signature(expect_error):
    pass

    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    first = cache.create("A")

    with expect_error(RuntimeError, "already exists"):
        cache.create("A")

    assert cache.entries["A"] is first

    cache.release()


def test_ten64_cache_release_idempotent():
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import SlotPrefillTraceCache

    cache = SlotPrefillTraceCache(mesh=None)
    cache.create("signature-A")

    cache.release()
    cache.release()

    assert cache.entry is None


def test_ten64_trace_release_order(monkeypatch):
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


def test_ten64_trace_release_failure_preserves_buffers(monkeypatch, expect_error):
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


def test_ten64_buffer_owner_copies_mapping():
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


def test_ten64_buffer_owner_rejects_reregistration(expect_error):
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import PersistentSlotPrefillBuffers

    owner = PersistentSlotPrefillBuffers()
    owner.register({128: object()}, {}, {}, {})
    with expect_error(RuntimeError, "already registered"):
        owner.register({}, {}, {}, {})
    assert 128 in owner.inputs


def test_ten64_buffer_owner_rejects_register_after_release(expect_error):
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import PersistentSlotPrefillBuffers

    owner = PersistentSlotPrefillBuffers()
    owner.release()
    with expect_error(RuntimeError, "already released"):
        owner.register({}, {}, {}, {})


def test_ten64_buffer_release_retry_after_failure(expect_error):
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


def test_ten64_cache_invalidation_failure_keeps_old_entry(monkeypatch, expect_error):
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


def test_ten64_shared_rope_reference_count(monkeypatch):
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
