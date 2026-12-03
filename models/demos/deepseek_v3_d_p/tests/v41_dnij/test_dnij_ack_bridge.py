# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (dnij_t0_common installs the CPU stub before the code under test is imported)
"""dnij port option A (DS41F-0183): tt/v41/dnij/ack_bridge.py -- THEIR runner's layer-completion ring -> the layer-ack
COUNTER our deployed tt-d-gen reads. CPU only, stub ttnn, no device.

Every shm object here has a unique test-only name (/dnij_ackbridge_test_<pid>_<random>_<tag>, never /tt_prefill_*) and is
unlinked by the test that made it. ``DgenModel`` is the reader side written from tt-d-gen e3364b9df's code, not from the
bridge: the connector of tt-metal-v41-main's InterProcessCounterChannel (inter_process_counter_channel.cpp:107-167,
206-223) and PrefillReader::step (engine/src/runtime/prefill_reader.cpp:126-232: the k-th ack after a chunk's first is
the head chunk's layer k; layers_per_chunk acks retire it, in push order). It fails on any ack of a layer the "device"
has not completed yet ("ack ahead"), and on an ack with no pushed chunk (tt-d-gen's ENGINE_FATAL).

The ``cpp`` tests compile, unchanged, THEIR LayerCompletionQueue (this tree) and OUR InterProcessCounterChannel
(tt-metal-v41-main, DNIJ_OUR_METAL_SRC) into two stdin-driven tools (ack_bridge_cpp/) and run the bridge between them; they
skip when g++, that tree or fmt headers are missing.

Run (no conftest: the tree's root conftest imports the real ttnn):
    cd models/demos/deepseek_v3_d_p/tests/v41_dnij
    python -m pytest -p no:cacheprovider -p no:benchmark --noconftest -c /dev/null --rootdir . test_dnij_ack_bridge.py -q
"""

from __future__ import annotations

import mmap
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dnij_t0_common import plain, stub  # noqa: E402,F401  (installs the stub first; `plain` is a fixture)

import pytest  # noqa: E402

from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionRingWriter  # noqa: E402
from models.demos.common.prefill import prefix_reuse  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.dnij import ack_bridge as ab  # noqa: E402

L = 40  # tt-d-gen layers_per_chunk = their completions_per_chunk = the contract's layers
HERE = Path(__file__).resolve().parent
ROOT = stub.ROOT  # this tree
OUR_METAL = Path(os.environ.get("DNIJ_OUR_METAL_SRC", "/home/ttuser/sdawle/tt-metal-v41-main"))


# ---- unique test-only shm names ----------------------------------------------------------------------------------------------
@pytest.fixture
def names():
    made = []

    def make(tag: str) -> str:
        n = f"/dnij_ackbridge_test_{os.getpid()}_{uuid.uuid4().hex[:12]}_{tag}"
        assert not n.startswith("/tt_prefill") and len(n) < 250
        made.append(n)
        return n

    yield make
    for n in made:  # only names this test made
        p = "/dev/shm" + n
        if os.path.exists(p):
            os.unlink(p)


# ---- the reader model --------------------------------------------------------------------------------------------------------
class DgenModel:
    """tt-d-gen's prefill side (module docstring). ``consume``: a callable returning try_consume_all() (the C++ tool), else
    a Python connector of the counter ``name`` (waits for it, as attach_when_published does)."""

    def __init__(self, name=None, layers=L, *, consume=None, timeout_s=5.0):
        self.mm = None
        self.clean = None
        if consume is None:
            path, deadline = "/dev/shm" + name, time.monotonic() + timeout_s
            while not os.path.exists(path):
                assert time.monotonic() < deadline, f"counter {name} never published"
                time.sleep(0.005)
            fd = os.open(path, os.O_RDWR)
            self.mm = mmap.mmap(fd, 128)
            os.close(fd)
            self.clean = struct.unpack_from("<I", self.mm, 68)[0] != 0  # read + clear (channel .cpp:156-157)
            struct.pack_into("<I", self.mm, 68, 0)
            consume = self._consume
        self.consume = consume
        self.layers = layers
        self.stale = self.consume()  # PrefillPipeline drops what a prior connector left (prefill_pipeline.cpp:80-83)
        self.fifo, self.done = [], set()
        self.head = self.acks_for_head = self.acked = 0

    def _consume(self) -> int:
        produced, cursor = struct.unpack_from("<I", self.mm, 0)[0], struct.unpack_from("<I", self.mm, 64)[0]
        delta = (produced - cursor) & 0xFFFFFFFF
        if delta:
            struct.pack_into("<I", self.mm, 64, produced)
        return delta

    def submit(self, slot, start, end) -> int:
        """tt-d-gen records the chunk before it pushes it (prefill_reader.cpp:132)."""
        self.fifo.append((slot, start, end))
        return len(self.fifo) - 1

    def completed(self, idx, l0, l1) -> None:
        self.done.update((idx, layer) for layer in range(l0, l1))

    def open_index(self, key) -> int:
        """The oldest pushed, not fully completed chunk with this key (who a record of the key belongs to)."""
        for i in range(self.head, len(self.fifo)):
            if self.fifo[i] == key and any((i, layer) not in self.done for layer in range(self.layers)):
                return i
        raise AssertionError(f"no open chunk {key}")

    def poll(self) -> int:
        n = self.consume()
        for _ in range(n):
            assert self.head < len(self.fifo), "layer-ack with no recorded chunk (prefill_reader.cpp:136 ENGINE_FATAL)"
            assert (self.head, self.acks_for_head) in self.done, (
                f"ack ahead: chunk #{self.head} {self.fifo[self.head]} layer {self.acks_for_head} acked before the device "
                "completed it"
            )
            self.acks_for_head += 1
            self.acked += 1
            if self.acks_for_head == self.layers:
                self.head += 1
                self.acks_for_head = 0
        return n

    def close(self) -> None:
        if self.mm is not None:
            self.mm.close()


class Rig:
    """Their master router's scheduler ring (the test is its producer), the bridge (pumped by hand), the reader model."""

    def __init__(self, names, layers=L, **bridge_kw):
        self.ring = ab.LcqrRing.create(names("ring"), layers)
        self.ctr = names("ctr")
        self.bridge = ab.AckBridge(
            ab.LcqrRing.connect(self.ring.name), ab.AckCounter.create(self.ctr), layers, **bridge_kw
        )
        self.dgen = DgenModel(self.ctr, layers)

    def emit(self, idx, l0, l1) -> None:
        """The device completed layers [l0, l1) of chunk #idx; its record goes into the ring."""
        self.dgen.completed(idx, l0, l1)
        assert self.ring.try_push(*self.dgen.fifo[idx], l0, l1)

    def step(self) -> int:
        self.bridge.pump()
        self.dgen.poll()
        return self.dgen.acked

    def close(self) -> None:
        self.bridge.stop()
        self.dgen.close()
        self.ring.shutdown()


# ---- 1. the wire formats -----------------------------------------------------------------------------------------------------
def test_wire_layouts_match_their_headers():
    """Their static_asserts (layer_completion_ring_layout.hpp / layer_completion_message.hpp) == ack_bridge's constants."""
    lay = (ROOT / "tt_metal/distributed/layer_completion/layer_completion_ring_layout.hpp").read_text()
    msg = (ROOT / "tt_metal/api/internal/disaggregation/layer_completion_message.hpp").read_text()
    assert "kLayerCompletionRingMagic = 0x4C435152u" in lay and ab.LCQR_MAGIC == 0x4C435152
    assert re.search(r"kLayerCompletionRingCapacity = 1024;", msg) and ab.LCQR_CAPACITY == 1024
    assert "offsetof(LayerCompletionRingHeader, enqueue_pos) == 0" in lay and ab.HDR_ENQUEUE == 0
    assert "offsetof(LayerCompletionRingHeader, dequeue_pos) == kLayerCompletionCacheLine)" in lay
    assert "offsetof(LayerCompletionRingHeader, capacity) == kLayerCompletionCacheLine + 8" in lay
    assert "offsetof(LayerCompletionRingHeader, completions_per_chunk) == kLayerCompletionCacheLine + 16" in lay
    assert (ab.HDR_DEQUEUE, ab.HDR_CAPACITY, ab.HDR_CPC) == (64, 72, 80)
    assert re.search(r"uint32_t capacity;\s+uint32_t magic;", lay) and ab.HDR_MAGIC == 76  # magic follows capacity
    assert "kLayerCompletionCellsOffset == 128" in lay and ab.CELLS_OFFSET == 128
    assert "sizeof(LayerCompletionCell) == kLayerCompletionCacheLine" in lay and ab.CELL_BYTES == 64
    assert "offsetof(LayerCompletionCell, msg) == 8" in lay and ab.CELL_MSG == 8
    assert "kLayerCompletionRingBytes == 65664" in lay and ab.RING_BYTES == 65664
    fields = re.findall(r"offsetof\(LayerCompletionMessage, (\w+)\) == (\d+)", msg)
    assert fields == [
        ("slot_id", "0"),
        ("pos_start", "4"),
        ("pos_end", "8"),
        ("layer_start", "12"),
        ("layer_end", "16"),
        ("flags", "20"),
        ("host_timestamp_ns", "24"),
    ]
    assert ab.MSG.size == 32 and ab.MSG.format == "<6IQ"


# ---- 2. ordering -------------------------------------------------------------------------------------------------------------
def test_serving_order_one_rank(names):
    """The shim's emission (one rank): each chunk's 40 [l, l + 1) records in order, chunks in push order, two slots
    interleaved, a declined burst's EMPTY chunk; after EVERY record the reader has exactly the records so far."""
    rig = Rig(names)
    try:
        chunks = [(0, 0, 5120), (1, 0, 5120), (0, 5120, 10240), (1, 5120, 7680), (1, 7680, 7680), (0, 10240, 12800)]
        for c in chunks:
            idx = rig.dgen.submit(*c)
            for layer in range(L):
                rig.emit(idx, layer, layer + 1)
                assert rig.step() == idx * L + layer + 1
        assert rig.dgen.head == len(chunks) and rig.bridge.seq.open_chunks == 0
        assert rig.bridge.stats()["acks"] == len(chunks) * L == rig.bridge.counter.producer_counter
    finally:
        rig.close()


def test_spans_out_of_order_within_a_chunk(names):
    """Spans of one chunk in any order / width: only the contiguous prefix 0..k is acked."""
    rig = Rig(names)
    rng = random.Random(7)
    try:
        for trial in range(6):
            idx = rig.dgen.submit(0, trial * 5120, (trial + 1) * 5120)
            cuts = sorted(rng.sample(range(1, L), rng.randint(0, 12)))
            spans = list(zip([0] + cuts, cuts + [L]))
            rng.shuffle(spans)
            covered = set()
            for l0, l1 in spans:
                rig.emit(idx, l0, l1)
                covered.update(range(l0, l1))
                prefix = next((k for k in range(L) if k not in covered), L)
                assert rig.step() == idx * L + prefix, (trial, spans)
        assert rig.dgen.head == 6
    finally:
        rig.close()


def test_later_chunk_waits_for_the_head(names):
    """A later chunk's records (a pipeline's rank 0 running ahead) wait until the head chunk is whole."""
    rig = Rig(names)
    try:
        a, b = rig.dgen.submit(0, 0, 5120), rig.dgen.submit(0, 5120, 10240)
        want = []
        for idx, l0, l1 in [(a, 0, 20), (b, 0, 20), (a, 20, 40), (b, 20, 40)]:
            rig.emit(idx, l0, l1)
            want.append(rig.step())
        assert want == [20, 20, 60, 80]
    finally:
        rig.close()


def test_key_comes_round_again(names):
    """(slot, start, end) recurs: a slot's next request; even in flight, a record goes to the oldest instance it fits."""
    rig = Rig(names)
    try:
        for _ in range(2):  # sequential reuse
            idx = rig.dgen.submit(0, 0, 5120)
            rig.emit(idx, 0, L)
            rig.step()
        assert rig.dgen.acked == 2 * L
        i1, i2 = rig.dgen.submit(0, 0, 5120), rig.dgen.submit(0, 0, 5120)  # in flight together
        got = []
        for idx, l0, l1 in [(i1, 0, 20), (i2, 0, 20), (i1, 20, 40), (i2, 20, 40)]:
            rig.emit(idx, l0, l1)
            got.append(rig.step() - 2 * L)
        assert got == [20, 20, 60, 80] and rig.dgen.head == 4
    finally:
        rig.close()


# ---- 3. failures -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case",
    ["partial_overlap", "span_past_layers", "empty_span", "too_many_open"],
)
def test_protocol_errors_stop_the_acks(names, case):
    """A record the counter cannot represent truthfully: AckProtocolError, check() re-raises, only true acks were given."""
    rig = Rig(names, max_open_chunks=3)
    try:
        a = rig.dgen.submit(0, 0, 5120)
        rig.emit(a, 0, 10)
        assert rig.step() == 10
        if case == "partial_overlap":
            rig.ring.try_push(0, 0, 5120, 5, 15)
        elif case == "span_past_layers":
            rig.ring.try_push(0, 0, 5120, 39, 41)
        elif case == "empty_span":
            rig.ring.try_push(0, 0, 5120, 12, 12)
        else:  # the head never gets layer 10: chunks pile up behind it
            for k in range(1, 4):
                rig.emit(rig.dgen.submit(0, k * 5120, (k + 1) * 5120), 0, L)
        with pytest.raises(ab.AckProtocolError):  # allow-pytest.raises: --noconftest
            rig.bridge.pump()
        with pytest.raises(RuntimeError, match="ack bridge failed"):  # allow-pytest.raises: --noconftest
            rig.bridge.check()
        rig.emit(a, 10, L)  # even a true record is no longer acked
        with pytest.raises(ab.AckProtocolError):  # allow-pytest.raises: --noconftest
            rig.bridge.pump()
        rig.dgen.poll()
        assert rig.dgen.acked == 10 and rig.bridge.counter.producer_counter == 10
    finally:
        rig.close()


def test_second_consumer_is_detected(names):
    rig = Rig(names)
    rogue = ab.LcqrRing.connect(rig.ring.name)
    try:
        a = rig.dgen.submit(0, 0, 5120)
        rig.emit(a, 0, 1)
        assert rig.step() == 1
        rig.emit(a, 1, 2)
        assert rogue.try_pop()[:5] == (0, 0, 5120, 1, 2)  # e.g. a prefill_producer drain left running
        rig.emit(a, 2, 3)
        with pytest.raises(ab.AckProtocolError, match="second consumer"):  # allow-pytest.raises: --noconftest
            rig.bridge.pump()
    finally:
        rogue.shutdown()
        rig.close()


def test_the_model_catches_a_lying_counter(names):
    """Deliberate break: a bridge that counts records as they arrive (no sequencing) on the pipeline stream of
    test_later_chunk_waits_for_the_head acks chunk #0's layers 20..39 before they exist -- the reader model must fail.
    """
    ring = ab.LcqrRing.create(names("ring"), L)
    ctr = ab.AckCounter.create(names("ctr"))
    dgen = DgenModel(ctr.name)
    try:
        a, b = dgen.submit(0, 0, 5120), dgen.submit(0, 5120, 10240)
        with pytest.raises(AssertionError, match="ack ahead"):  # allow-pytest.raises: --noconftest
            for idx, l0, l1 in [(a, 0, 20), (b, 0, 20), (a, 20, 40), (b, 20, 40)]:
                dgen.completed(idx, l0, l1)
                ring.try_push(*dgen.fifo[idx], l0, l1)
                rec = ring.try_pop()
                ctr.inject(rec[4] - rec[3])  # naive: one ack per layer in each record, arrival order
                dgen.poll()
    finally:
        dgen.close()
        ctr.shutdown()
        ring.shutdown()


# ---- 4. capacity, threads, lifecycle ------------------------------------------------------------------------------------------
def test_ring_is_bounded(names):
    ring = ab.LcqrRing.create(names("ring"), L)
    cons = ab.LcqrRing.connect(ring.name)
    try:
        assert all(ring.try_push(0, 0, 5120, k % L, k % L + 1) for k in range(ab.LCQR_CAPACITY))
        assert not ring.try_push(0, 0, 5120, 0, 1)  # full: their writer spins, nothing is dropped
        assert cons.try_pop()[3:5] == (0, 1)
        assert ring.try_push(0, 0, 5120, 0, 1)  # the cell came back (sequence = pos + capacity)
        assert ring.positions() == (ab.LCQR_CAPACITY + 1, 1)
    finally:
        cons.shutdown()
        ring.shutdown()


class CountingProducer:
    """THEIR LayerCompletionRingWriter's producer, counting full rings."""

    def __init__(self, ring):
        self.ring, self.full = ring, 0

    def try_push(self, **kw) -> bool:
        ok = self.ring.try_push(**kw)
        self.full += not ok
        return ok


def test_no_loss_when_the_bridge_falls_behind(names):
    """150 chunks through THEIR writer (spin on a full ring) while a throttled bridge thread lags: the producer is
    backpressured, every ack arrives, none early."""
    ring = ab.LcqrRing.create(names("ring"), L)
    bridge = ab.AckBridge(ab.LcqrRing.connect(ring.name), ab.AckCounter.create(names("ctr")), L, poll_s=0.002)
    real_pump = bridge.pump
    bridge.pump = lambda max_records=ab.LCQR_CAPACITY: real_pump(7)  # 7 records per 2 ms: ~3.5k records / s
    dgen = DgenModel(bridge.counter.name)
    prod = CountingProducer(ab.LcqrRing.connect(ring.name))
    writer = LayerCompletionRingWriter(prod)
    n_chunks = 150
    # Repeat the same declined key on a saturated queue; a coordinate is not a request identity.
    keys = [(1, 0, 0) if k % 5 in (1, 2) else (k % 3, (k // 3) * 5120, (k // 3 + 1) * 5120) for k in range(n_chunks)]
    for k in keys:
        dgen.submit(*k)
    lock = threading.Lock()

    def device():
        for idx, (slot, s, e) in enumerate(keys):
            for layer in range(L):
                with lock:
                    dgen.completed(idx, layer, layer + 1)
                writer.layers_completed(layer, layer + 1, slot, s, e)

    bridge.start()
    t = threading.Thread(target=device)
    t.start()
    try:
        deadline = time.monotonic() + 60
        while dgen.acked < n_chunks * L:
            assert time.monotonic() < deadline, f"stuck at {dgen.acked} acks, bridge {bridge.stats()}"
            with lock:
                dgen.poll()
            time.sleep(0.001)
        t.join(10)
        assert prod.full > 0, "the bridge never fell behind: the test did not exercise backpressure"
        assert dgen.head == n_chunks and bridge.stats()["records"] == n_chunks * L
        bridge.check()
    finally:
        t.join(10)
        bridge.stop()
        dgen.close()
        prod.ring.shutdown()
        ring.shutdown()


def test_threaded_bridge_and_teardown(names):
    """start(): the thread acks as records come; stop() drains a late flush (the router's teardown), then unlinks the
    counter; a connected reader keeps its mapping (as tt-d-gen does)."""
    ring = ab.LcqrRing.create(names("ring"), L)
    bridge = ab.AckBridge(ab.LcqrRing.connect(ring.name), ab.AckCounter.create(names("ctr")), L).start()
    dgen = DgenModel(bridge.counter.name)
    try:
        a = dgen.submit(2, 0, 5120)
        dgen.completed(a, 0, L)
        for layer in range(L):
            ring.try_push(2, 0, 5120, layer, layer + 1)
        deadline = time.monotonic() + 5
        while dgen.acked < L:
            assert time.monotonic() < deadline
            dgen.poll()
            time.sleep(0.001)
        bridge._stop.set()  # the thread stops polling; records still in the ring must not be lost
        bridge._thread.join(5)
        b = dgen.submit(2, 5120, 10240)
        dgen.completed(b, 0, L)
        for layer in range(L):
            ring.try_push(2, 5120, 10240, layer, layer + 1)
        st = bridge.stop()
        assert st["acks"] == 2 * L and st["open_chunks"] == 0 and st["chunks_retired"] == 2
        assert not os.path.exists("/dev/shm" + bridge.counter.name)  # unlinked; the reader still maps it
        dgen.poll()
        assert dgen.acked == 2 * L and dgen.head == 2
        assert bridge.stop() == st  # idempotent
    finally:
        bridge.stop()
        dgen.close()
        ring.shutdown()


def test_flush_drains_on_the_callers_thread(names):
    """flush(): no thread at all (the serving wedge: the runner's main thread holds the GIL), the caller pumps until every
    record its sink wrote is acked; a flush with nothing pending returns at once."""
    rig = Rig(names)
    try:
        assert rig.bridge.flush(0) < 0.05
        a = rig.dgen.submit(0, 0, 0)  # an EMPTY chunk, then the same key again (T5's two back-to-back EMPTY chunks)
        for layer in range(L):
            rig.emit(a, layer, layer + 1)
        rig.bridge.flush(L)
        rig.dgen.poll()
        assert rig.dgen.acked == L and rig.bridge.seq.open_chunks == 0
        b = rig.dgen.submit(0, 0, 0)
        for layer in range(L):
            rig.emit(b, layer, layer + 1)
        rig.bridge.flush(2 * L)
        rig.dgen.poll()
        assert rig.dgen.acked == 2 * L and rig.dgen.head == 2
    finally:
        rig.close()


def test_flush_times_out_instead_of_hanging(names):
    """Missing records cannot retire a call successfully. Genuine late records remain drainable."""
    rig = Rig(names)
    try:
        a = rig.dgen.submit(3, 0, 5120)
        t = time.monotonic()
        with pytest.raises(TimeoutError, match="0 of 40"):  # allow-pytest.raises: --noconftest
            rig.bridge.flush(L, timeout_s=0.05)
        assert 0.05 <= time.monotonic() - t < 2 and rig.bridge.counter.injected == 0
        for layer in range(L):
            rig.emit(a, layer, layer + 1)
        rig.bridge.flush(L, timeout_s=0.05)
        rig.dgen.poll()
        assert rig.dgen.acked == L
    finally:
        rig.close()


def test_stale_counter_is_replaced(names):
    """A counter left by a prior run (junk values) is unlinked; the fresh one reads clean with nothing pending."""
    name = names("ctr")
    with open("/dev/shm" + name, "wb") as f:
        f.write(b"\xff" * 128)
    ctr = ab.AckCounter.create(name)
    dgen = DgenModel(name)
    try:
        assert dgen.clean is True and dgen.stale == 0 and ctr.producer_counter == 0
    finally:
        dgen.close()
        ctr.shutdown()


def test_start_from_env_waits_for_the_ring_and_checks_it(names, monkeypatch):
    """The serving entry point: the bridge waits for their router's ring, creates the counter only after it checked the
    ring's completions_per_chunk against tt-d-gen's layers_per_chunk; the reader attaches whenever it starts."""
    ring_name, ctr_name = names("ring"), names("ctr")
    monkeypatch.setenv(ab.ENV_RING, ring_name)
    monkeypatch.setenv(ab.ENV_COUNTER, ctr_name)
    monkeypatch.setenv(ab.ENV_CONNECT_S, "5")
    monkeypatch.delenv("PREFILL_MASTER_RANK", raising=False)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("b", ab.start_from_env(L)))
    t.start()
    time.sleep(0.2)
    assert not os.path.exists("/dev/shm" + ctr_name)  # no counter before the ring
    ring = ab.LcqrRing.create(ring_name, L)  # the router comes up later
    t.join(10)
    bridge = out["b"]
    dgen = DgenModel(ctr_name)
    try:
        a = dgen.submit(0, 0, 5120)
        dgen.completed(a, 0, L)
        ring.try_push(0, 0, 5120, 0, L)
        deadline = time.monotonic() + 5
        while dgen.acked < L:
            assert time.monotonic() < deadline
            dgen.poll()
            time.sleep(0.001)
    finally:
        bridge.stop()
        dgen.close()
        ring.shutdown()
    ring = ab.LcqrRing.create(ring_name, L - 1)  # a ring of 39 completions a chunk
    try:
        with pytest.raises(ValueError, match="completions a chunk"):  # allow-pytest.raises: --noconftest
            ab.start_from_env(L)
        assert not os.path.exists("/dev/shm" + ctr_name)
        monkeypatch.setenv("PREFILL_MASTER_RANK", "1")
        with pytest.raises(ValueError, match="single rank"):  # allow-pytest.raises: --noconftest
            ab.start_from_env(L - 1)
    finally:
        ring.shutdown()


def test_default_names_are_the_serving_names():
    """No env override: their runner's ring name (prefill_runner.py:1502) and tt-d-gen's counter name (disagg_node.cpp:252,
    prefill.json ack_shm_name). Names only -- nothing is opened."""
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name

    assert scheduler_shm_name("dsv41_prefill") == "/tt_prefill_layer_completions_dsv41_prefill"
    assert ab.counter_name("dsv41_prefill") == "/tt_prefill_layer_acks_dsv41_prefill"
    with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest
        ab.shm_path("/a/b")


# ---- 5. the shim wiring in THEIR runner's topology ------------------------------------------------------------------------------
class Router:
    """THEIR LayerCompletionRouter for one rank (layer_completion_router.cpp:84-188): owns the rank ring and the
    scheduler ring, forwards as-arrived."""

    def __init__(self, rank_ring: str, sched_ring: str, cpc: int):
        self.ring, self.sched = ab.LcqrRing.create(rank_ring, cpc), ab.LcqrRing.create(sched_ring, cpc)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while True:
            rec = self.ring.try_pop()
            if rec is None:
                if self._stop.is_set():
                    return
                time.sleep(0.0002)
                continue
            while not self.sched.try_push(*rec[:5]):
                time.sleep(0.0002)

    def stop(self):
        self._stop.set()
        self._t.join(10)
        self.ring.shutdown()
        self.sched.shutdown()


class RecordingWriter(LayerCompletionRingWriter):
    """THEIR writer; the moment the shim declares a layer done is the reader model's ground truth."""

    def __init__(self, producer, dgen):
        super().__init__(producer)
        self.dgen = dgen

    def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
        self.dgen.completed(self.dgen.open_index((slot_id, pos_start, pos_end)), layer_start, layer_end)
        super().layers_completed(layer_start, layer_end, slot_id, pos_start, pos_end)


class TheirTopology:
    """THEIR runner's ack path around a shim, under DNIJ_ACK_BRIDGE=1 (test names): LayerCompletionRingWriter -> rank ring
    -> router -> scheduler ring -> the bridge the shim starts in set_layer_completion_sink -> the counter -> DgenModel.
    """

    def __init__(self, shim, names, monkeypatch):
        self.shim = shim
        self.router = Router(names("rank0"), names("sched"), L)
        monkeypatch.setenv(ab.ENV_ENABLE, "1")
        monkeypatch.setenv("PREFILL_H2D_SERVICE_ID", f"t{uuid.uuid4().hex[:8]}")
        monkeypatch.setenv(ab.ENV_RING, self.router.sched.name)
        monkeypatch.setenv(ab.ENV_COUNTER, names("ctr"))
        monkeypatch.delenv("PREFILL_MASTER_RANK", raising=False)
        self.producer = ab.LcqrRing.connect(self.router.ring.name)
        self.dgen = None
        writer = RecordingWriter(self.producer, None)
        shim.set_layer_completion_sink(writer)
        assert shim.ack_bridge is not None and shim.ack_bridge.counter.name == os.environ[ab.ENV_COUNTER]
        self.dgen = writer.dgen = DgenModel(os.environ[ab.ENV_COUNTER])

    def chunk(self, kv, j, w, s, e):
        from test_dnij_port_t0 import torch

        self.dgen.submit(w & 0xFFFF, s, e)
        md = stub.FakeTensor(torch.zeros(1, 1, 1, 3, dtype=torch.bfloat16))
        inp = self.shim.make_chunk_input([0] * (e - s), s) if e > s else None
        self.shim.prefill_chunk(inp, kv, slot_id=w, actual_start=s, actual_end=e, request_id=j, metadata_msg=md)

    def wait_acks(self, n):
        deadline = time.monotonic() + 5
        while self.dgen.acked < n:
            assert time.monotonic() < deadline, f"{self.dgen.acked} acks, bridge {self.shim.ack_bridge.stats()}"
            self.dgen.poll()
            time.sleep(0.001)

    def close(self):
        self.shim.stop_ack_bridge()
        if self.dgen is not None:
            self.dgen.close()
        self.producer.shutdown()
        self.router.stop()


def test_shim_wiring_in_their_runner_topology(plain, names, monkeypatch):
    """DnijPortRuntime under DNIJ_ACK_BRIDGE=1 in their runner's ack path: a marked burst at chunk 5,120 (tt-d-gen's words)
    + a declined EMPTY chunk; the reader gets every chunk's 40 acks; stop drains and unlinks the counter."""
    from test_dnij_port_t0 import burst_words, make_shim

    shim, inner, kv, _ = make_shim("exact", users=2, max_seq=4 * 5120)
    top = TheirTopology(shim, names, monkeypatch)
    try:
        S, words = burst_words(1, 3 * 5120 + 700)
        words = words + [(1 | prefix_reuse.MARKED_FLAG | prefix_reuse.LAST_CHUNK_FLAG, S, S)]  # a declined burst
        for j, (w, s, e) in enumerate(words):
            top.chunk(kv, j, w, s, e)
            top.wait_acks((j + 1) * L)
        assert top.dgen.head == len(words) and shim.chunks == {"computed": len(words) - 1, "empty": 1}
        shim.stop_ack_bridge()
        assert not os.path.exists("/dev/shm" + os.environ[ab.ENV_COUNTER])
        assert shim.ack_bridge.stats()["records"] == len(words) * L
        shim.stop_ack_bridge()  # (atexit calls it again)
    finally:
        top.close()


def test_shim_acks_land_before_the_next_read_without_the_thread(plain, names, monkeypatch):
    """The T5 wedge (DS41F-0183, 2026-12-03 08:44:57): the bridge thread never gets to run (THEIR runner's next-chunk read
    blocks in ttnn holding the GIL), here by not starting it. Every chunk's 40 acks must be in the counter when
    prefill_chunk returns -- a burst, then two declined EMPTY chunks back to back (the wedge's c=1006 / c=1007) -- with
    the router forwarding on its own thread as their C++ router does. Before the flush: 0 acks, tt-d-gen waits forever.
    """
    from test_dnij_port_t0 import burst_words, make_shim

    monkeypatch.setattr(ab.AckBridge, "start", lambda self: self)  # no daemon thread
    shim, inner, kv, _ = make_shim("exact", users=2, max_seq=4 * 5120)
    top = TheirTopology(shim, names, monkeypatch)
    try:
        assert shim.ack_bridge._thread is None
        S, words = burst_words(1, 2 * 5120 + 700)
        empty = 0 | prefix_reuse.MARKED_FLAG | prefix_reuse.LAST_CHUNK_FLAG
        words = words + [(empty, 0, 0), (empty, 0, 0)]
        for j, (w, s, e) in enumerate(words):
            top.chunk(kv, j, w, s, e)
            top.dgen.poll()  # no waiting: the acks are in before the runner would read the next chunk
            assert top.dgen.acked == (j + 1) * L, f"chunk {j} {(w, s, e)}: {top.dgen.acked} acks"
        assert shim.chunks == {"computed": len(words) - 2, "empty": 2}
    finally:
        top.close()


def test_host_prefix_flushes_each_path_before_return(plain, names, monkeypatch):
    """Real bridge with its worker paused: no delayed poll or wait can hide a missing caller-thread drain."""
    from test_dnij_host_prefix import CHUNK, L30, M29, build, send

    rt, kv, _, reports = build(monkeypatch)
    top = TheirTopology(rt, names, monkeypatch)
    try:
        rt.ack_bridge._stop.set()
        rt.ack_bridge._thread.join(5)
        assert not rt.ack_bridge._thread.is_alive()
        ids = list(range(CHUNK))
        for start, end, reused in [(0, CHUNK, 0), (0, CHUNK, CHUNK), (CHUNK, CHUNK, CHUNK), (CHUNK, CHUNK, 0)]:
            top.dgen.submit(0, start, end)
            if end > start:
                send(rt, kv, ids, start, 0)
            else:
                rt.prefill_chunk(None, kv, slot_id=M29 | L30, actual_start=start, actual_end=end)
            assert reports[-1] == (0, reused)
            assert top.dgen.poll() == L
            assert top.dgen.head == len(top.dgen.fifo) and rt.ack_bridge.seq.open_chunks == 0
        assert rt.chunks == {"computed": 1, "restored": 1, "empty": 2}
    finally:
        top.close()


def test_shim_surfaces_a_bridge_failure(plain, names, monkeypatch):
    """A bridge that stopped (a bad record in their ring) fails the runner's NEXT chunk, not silently stalls tt-d-gen."""
    from test_dnij_port_t0 import burst_words, make_shim

    shim, inner, kv, _ = make_shim("exact", users=2, max_seq=4 * 5120)
    top = TheirTopology(shim, names, monkeypatch)
    try:
        _, words = burst_words(0, 2 * 5120 + 3000)
        top.chunk(kv, 0, *words[0])
        top.wait_acks(L)
        assert top.router.sched.try_push(0, 0, 5120, 39, 41)  # a span past the 40 layers
        deadline = time.monotonic() + 5
        while shim.ack_bridge._error is None:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        with pytest.raises(RuntimeError, match="dnij ack bridge failed"):  # allow-pytest.raises: --noconftest
            top.chunk(kv, 1, *words[1])
        top.dgen.poll()
        assert top.dgen.acked == L  # nothing after the failure
    finally:
        top.close()


def test_shim_bridge_only_with_their_runner(plain, monkeypatch):
    from test_dnij_port_t0 import make_shim

    shim, *_ = make_shim("exact")  # env off: OUR runner's callable sink, no bridge
    assert shim.ack_bridge is None
    monkeypatch.setenv(ab.ENV_ENABLE, "1")
    with pytest.raises(ValueError, match="OUR runner's router owns"):  # allow-pytest.raises: --noconftest
        shim.set_layer_completion_sink(lambda layer, rid: None)
    assert shim.ack_bridge is None


# ---- 6. the real C++ on both sides ------------------------------------------------------------------------------------------------
def _fmt_include():
    for d in (ROOT / "build/include", ROOT / "build_Release/include", OUR_METAL / "build_RelWithDebInfo/include",
              OUR_METAL / "build/include", Path("/usr/include")):  # fmt: skip
        if (d / "fmt/format.h").exists():
            return d / "fmt"
    return None


@pytest.fixture(scope="module")
def cpp_tools(tmp_path_factory):
    gxx, fmt = shutil.which("g++"), _fmt_include()
    ours = OUR_METAL / "tt_metal/distributed/inter_process_counter_channel.cpp"
    if gxx is None or fmt is None or not ours.exists():
        pytest.skip(f"needs g++ ({gxx}), fmt headers ({fmt}) and tt-metal-v41-main sources ({ours.exists()})")
    out = tmp_path_factory.mktemp("ack_bridge_cpp")
    (out / "inc").mkdir()
    (out / "inc/fmt").symlink_to(fmt)
    stub_inc, src = HERE / "ack_bridge_cpp/stub", HERE / "ack_bridge_cpp"
    builds = {
        "lcqr_tool": [  # THEIR ring: this tree's queue + NamedShm, unchanged
            "-DFMT_HEADER_ONLY", "-I", stub_inc, "-I", ROOT / "tt_metal/api", "-I", out / "inc",
            ROOT / "tt_metal/distributed/layer_completion/layer_completion_queue.cpp",
            ROOT / "tt_metal/distributed/named_shm.cpp", src / "lcqr_tool.cpp",
        ],
        "counter_tool": [  # OUR counter: tt-metal-v41-main's channel, what tt-d-gen e3364b9df links
            "-I", stub_inc, "-I", OUR_METAL / "tt_metal/api", ours, src / "counter_tool.cpp",
        ],
    }  # fmt: skip
    for name, args in builds.items():
        r = subprocess.run([gxx, "-std=c++20", "-O1", *map(str, args), "-o", str(out / name)], capture_output=True)
        assert r.returncode == 0, r.stderr.decode()[-3000:]
    return out


class Tool:
    def __init__(self, path):
        self.p = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, line: str) -> str:
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().strip()

    def close(self):
        try:
            self.p.stdin.write("quit\n")
            self.p.stdin.flush()
        except BrokenPipeError:
            pass
        self.p.wait(10)


def test_cpp_their_ring_to_our_counter(cpp_tools, names):
    """THEIR C++ queue owns the scheduler ring and pushes (as their master router); the bridge consumes; OUR C++ counter
    connector (tt-d-gen's) consumes the acks; the reader model checks every one."""
    ring_name, ctr_name = names("ring"), names("ctr")
    theirs, ours = Tool(cpp_tools / "lcqr_tool"), Tool(cpp_tools / "counter_tool")
    bridge = dgen = None
    try:
        assert theirs(f"create {ring_name} {L}") == f"ok {L}"
        bridge = ab.AckBridge(ab.LcqrRing.connect(ring_name), ab.AckCounter.create(ctr_name), L)
        assert ours(f"connect {ctr_name} 2000") == "ok 1"  # owner stamped prior_clean_shutdown = 1
        dgen = DgenModel(consume=lambda: int(ours("consume").split()[1]))
        rng = random.Random(3)
        a, b, c = dgen.submit(0, 0, 5120), dgen.submit(1, 0, 5120), dgen.submit(0, 5120, 10240)
        stream = [(a, k, k + 1) for k in range(L)]
        rng.shuffle(stream)
        stream = stream[:25] + [(b, 0, 20)] + stream[25:] + [(c, 0, L), (b, 20, L)]
        for idx, l0, l1 in stream:
            dgen.completed(idx, l0, l1)
            assert theirs("push {} {} {} {} {}".format(*dgen.fifo[idx], l0, l1)) == "ok"
            bridge.pump()
            dgen.poll()
        assert dgen.acked == 3 * L and dgen.head == 3
        assert ours("pending") == "n 0"
        assert theirs("shutdown") == "ok"  # their router unlinks its ring; the bridge's mapping stays valid
        st = bridge.stop()
        assert st["acks"] == 3 * L and st["max_lag_ms"] >= 0
        assert ours("shutdown") == "ok"
        assert ours(f"connect {ctr_name} 100").startswith("error")  # the owner unlinked the counter
    finally:
        if bridge is not None:
            bridge.stop()
        theirs.close()
        ours.close()


def test_cpp_and_python_rings_agree(cpp_tools, names):
    """The bridge's Python LCQR against their C++: C++ -> Python and Python -> C++, a full ring and its recycled cell."""
    n1, n2 = names("cring"), names("pring")
    tool = Tool(cpp_tools / "lcqr_tool")
    py_owner = py_cons = None
    try:
        assert tool(f"create {n1} 40") == "ok 40"
        py_cons = ab.LcqrRing.connect(n1)
        for k in range(ab.LCQR_CAPACITY):
            assert tool(f"push 5 {k} {k + 1} {k % 40} {k % 40 + 1}") == "ok"
        assert tool("push 5 0 1 0 1") == "full"
        assert py_cons.try_pop()[:5] == (5, 0, 1, 0, 1)
        assert tool("push 6 7 8 9 10") == "ok"  # the Python consumer handed the cell back correctly
        got = [py_cons.try_pop() for _ in range(ab.LCQR_CAPACITY)]
        assert got[-1][:5] == (6, 7, 8, 9, 10) and got[0][:5] == (5, 1, 2, 1, 2) and py_cons.try_pop() is None
        assert got[-1][5] > 1_700_000_000 * 10**9  # their host_timestamp_ns (system clock)
        assert tool("shutdown") == "ok"
        py_owner = ab.LcqrRing.create(n2, 33)
        assert py_owner.try_push(3, 10, 20, 4, 9, host_timestamp_ns=123)
        assert tool(f"connect {n2} 1000") == "ok 33"
        assert tool("pop") == "msg 3 10 20 4 9 0 123" and tool("pop") == "empty"
    finally:
        if py_cons is not None:
            py_cons.shutdown()
        if py_owner is not None:
            py_owner.shutdown()
        tool.close()
