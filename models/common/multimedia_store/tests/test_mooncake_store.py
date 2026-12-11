# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MooncakeEmbeddingReader's read logic against a fake Mooncake client. The module imports Mooncake, so this needs the
wheel (models/common/multimedia_store/requirements.txt); the same paths against a real local master are in
test_mooncake_store_integration.py."""

import ctypes
import gc
import hashlib
import os
import sys
import threading
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

from models.common.multimedia_store.config import MediaEmbeddingStoreConfig
from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable

if not sys.platform.startswith("linux"):
    pytest.skip("Mooncake publishes Linux wheels only", allow_module_level=True)
try:
    import models.common.multimedia_store.mooncake_store as mooncake_store
    from models.common.multimedia_store.mooncake_store import OBJECT_NOT_FOUND, MooncakeEmbeddingReader
except ImportError as e:  # a broken env, so it fails rather than skips
    pytest.fail(f"no Mooncake client ({e}): uv pip install -r models/common/multimedia_store/requirements.txt", False)

ME, OTHER = "10.0.0.1:17800", "10.0.0.2:17800"


def _replica(segment: str, data: np.ndarray, status: str = "COMPLETE"):
    desc = SimpleNamespace(transport_endpoint=segment, buffer_address=data.ctypes.data, size=data.nbytes)
    return SimpleNamespace(
        is_memory_replica=lambda: True,
        status=SimpleNamespace(name=status),
        get_memory_descriptor=lambda: SimpleNamespace(buffer_descriptor=desc),
    )


def _write(ptr: int, data: np.ndarray) -> None:
    np.ctypeslib.as_array((ctypes.c_uint8 * data.nbytes).from_address(ptr))[:] = data


class FakeClient:
    """Objects keyed like Mooncake: {key: (segment, bytes, status, replica count)}. Local objects live in this process.
    Counts the round trips to the master and the registered buffers."""

    def __init__(self, setup_rc: int = 0):
        self.objects = {}
        self.master_up = True
        self.lookups = 0
        self.registered = {}
        self.registrable = 1 << 40  # bytes register_buffer accepts in all, like RDMA within `ulimit -l`
        self.setup_rc = setup_rc
        self.unregister_rc = 0
        self.down_hosts = set()  # segments whose transfers fail
        self.failing_keys = set()  # keys whose transfers fail
        self.transferred = []  # the keys of each transfer
        self.closed = False

    def setup(self, segment, metadata, segment_bytes, local_buffer_bytes, protocol, device, master):
        self.env = {name: os.environ.get(name) for name in mooncake_store.MASTER_RPC_TIMEOUT_MS}
        return self.setup_rc

    def get_hostname(self):
        return ME

    def put(self, key, segment: str, data: np.ndarray, status: str = "COMPLETE", replicas: int = 1):
        """Stores under the store key; a bytes media key is written under its lowercase hex, as the encoder does."""
        self.objects[key.hex() if isinstance(key, bytes) else key] = (segment, data, status, replicas)

    def register_buffer(self, ptr, size):
        if sum(self.registered.values()) + size > self.registrable:
            return -1
        self.registered[ptr] = size
        return 0

    def unregister_buffer(self, ptr):
        if self.unregister_rc == 0:
            del self.registered[ptr]
        return self.unregister_rc

    def health_check(self):
        return 0 if self.master_up else 2

    def batch_is_exist(self, keys):
        self.lookups += 1
        if not self.master_up:
            return [-900] * len(keys)  # RPC_FAIL
        return [1 if key in self.objects else 0 for key in keys]

    def batch_get_replica_desc(self, keys):
        self.lookups += 1
        if not self.master_up:
            return {}
        return {k: [_replica(seg, data, status)] * n for k, (seg, data, status, n) in self.objects.items() if k in keys}

    def prepare_get_into_ranges_snapshot(self, keys):
        self.lookups += 1  # one batched lookup
        return frozenset(keys)

    def get_into_ranges_from_snapshot(self, snapshot, ptrs, keys, dst_offsets, src_offsets, sizes):
        ((ptr,), (keys,), (dsts,), (srcs,), (lens,)) = (ptrs, keys, dst_offsets, src_offsets, sizes)
        assert set(keys) <= snapshot and ptr in self.registered
        self.transferred.append(keys)
        out = []
        for key, d_list, s_list, n_list in zip(keys, dsts, srcs, lens):
            if key not in self.objects:
                out.append([OBJECT_NOT_FOUND] * len(n_list))
                continue
            if self.objects[key][0] in self.down_hosts or key in self.failing_keys:
                out.append([mooncake_store.TRANSFER_FAIL] * len(n_list))
                continue
            src = self.objects[key][1]
            for d, s, n in zip(d_list, s_list, n_list):
                assert n > 0 and d + n <= self.registered[ptr], "Mooncake rejects empty or out-of-buffer ranges"
                _write(ptr + d, src[s : s + n])
            out.append(list(n_list))
        return [out]

    def close(self):
        self.closed = True
        return 0


CONFIG = MediaEmbeddingStoreConfig(master="10.0.0.9:50051", segment=ME, segment_bytes=1 << 20, metadata="http://m/x")


def _key(i: int) -> bytes:
    return hashlib.sha256(f"media-{i}".encode()).digest()


@pytest.fixture(autouse=True)
def tcp_timeouts_restored(monkeypatch):
    """open() leaves the TCP transfer timeouts set for the process; restore them after each test."""
    for name in mooncake_store.TRANSFER_TIMEOUT_S:
        monkeypatch.setenv(name, "")  # so monkeypatch restores the variable as it was, not as open() left it
        monkeypatch.delenv(name)


@pytest.fixture
def setup():
    client = FakeClient()
    reader = MooncakeEmbeddingReader(client, ME)
    rng = np.random.default_rng(0)
    local = rng.integers(0, 256, 300_000, dtype=np.uint8)
    remote = rng.integers(0, 256, 200_000, dtype=np.uint8)
    client.put(_key(1), ME, local)
    client.put(_key(2), OTHER, remote)
    return client, reader, local, remote


def test_media_keys_are_read_under_their_hex(setup):
    """By default the caller passes the encoder's raw 32-byte media key, and the reader looks up its lowercase hex, the
    key the encoder wrote under."""
    client, reader, local, remote = setup
    assert reader.key_transform == "hex" and _key(1).hex() in client.objects  # setup's put, as the encoder writes
    assert bytes(reader.fetch(_key(1))) == local.tobytes() and reader.size(_key(2)) == remote.nbytes


def test_untransformed_keys_are_read_as_they_are(setup, expect_error):
    """With MEDIA_STORE_KEY_TRANSFORM=none a media key is its own store key, which Mooncake needs to be valid UTF-8."""
    client, _, local, _ = setup
    reader = MooncakeEmbeddingReader(client, ME, key_transform="none")
    client.put("media-\u00e9", ME, local)  # non-ASCII text is valid UTF-8, so the batched lookup returns it
    assert bytes(reader.fetch("media-\u00e9".encode())) == local.tobytes()
    with expect_error(Missing, "media-\u00e9-absent"):
        reader.fetch("media-\u00e9-absent".encode())
    with expect_error(ValueError, "is not valid UTF-8"):
        reader.fetch(_key(1))  # a raw digest needs the default hex transform


def test_local_value_is_read_in_place_with_one_lookup(setup):
    client, reader, local, _ = setup
    view = reader.fetch(_key(1))
    assert bytes(view) == local.tobytes()
    local[0] ^= 0xFF  # the view aliases the segment
    assert view[0] == local[0] and view.readonly
    assert client.lookups == 1
    assert reader.size(_key(1)) == local.nbytes
    s = reader.stats.snapshot()
    assert (s["local_hits"], s["remote_hits"], s["bytes_read"]) == (1, 0, local.nbytes)


def test_remote_value_is_a_view_into_the_read_buffer(setup):
    client, reader, _, remote = setup
    view = reader.fetch(_key(2))
    assert bytes(view) == remote.tobytes() and view.readonly
    assert np.frombuffer(view, np.uint8).ctypes.data in client.registered  # no copy out of the read buffer
    assert client.lookups == 2  # the reader's batched lookup, then the snapshot's
    s = reader.stats.snapshot()
    assert (s["local_hits"], s["remote_hits"], s["bytes_read"]) == (0, 1, remote.nbytes)


def test_batch_mixes_local_and_remote(setup):
    client, reader, local, remote = setup
    requests = [
        FetchRequest(_key(1), 1000, 5000),
        FetchRequest(_key(2), 64, 2000),
        FetchRequest(_key(2), remote.nbytes - 100),
        FetchRequest(_key(1), 10, 0),
        FetchRequest(_key(2), 10, 0),
        FetchRequest(_key(1)),
    ]
    got = reader.fetch_batch(requests)
    assert bytes(got[0]) == local[1000:6000].tobytes()
    assert bytes(got[1]) == remote[64:2064].tobytes()
    assert bytes(got[2]) == remote[-100:].tobytes()
    assert bytes(got[3]) == bytes(got[4]) == b""
    assert bytes(got[5]) == local.tobytes()
    # One batched lookup for all keys, the snapshot of the one remote key, then the local key again, renewing its lease
    # after the remote read.
    assert client.lookups == 3
    s = reader.stats.snapshot()
    assert (s["local_hits"], s["remote_hits"], s["fetch_calls"]) == (3, 3, 1)


def test_missing_keys_fail_only_their_requests(setup):
    """The keys the lookup left out are checked in one more batched call; only the ones Mooncake says don't exist are
    Missing, and the rest of the batch is read."""
    client, reader, local, remote = setup
    got = reader.fetch_batch(
        [FetchRequest(_key(1)), FetchRequest(_key(9)), FetchRequest(_key(2)), FetchRequest(_key(8))]
    )
    assert bytes(got[0]) == local.tobytes() and bytes(got[2]) == remote.tobytes()
    assert type(got[1]) is Missing and type(got[3]) is Missing
    # The lookup, one existence check for both misses, the remote read's snapshot, the local key again.
    assert client.lookups == 4
    s = reader.stats.snapshot()
    assert (s["misses"], s["hits"], s["errors"]) == (2, 2, 0)


def test_range_outside_value(setup):
    _, reader, local, _ = setup
    (got,) = reader.fetch_batch([FetchRequest(_key(1), local.nbytes - 1, 2)])
    assert type(got) is ValueError and "outside the" in str(got)


def test_read_buffer_starts_empty_and_grows_on_demand(setup):
    client, reader, _, remote = setup
    assert reader.stats.snapshot()["read_buffer_bytes"] == 0 and not client.registered
    reader.fetch(_key(1))  # in place: no buffer needed
    assert not client.registered
    reader.fetch(_key(2))
    assert list(client.registered.values()) == [remote.nbytes]
    big = np.random.default_rng(1).integers(0, 256, 3 << 20, dtype=np.uint8)
    client.put(_key(3), OTHER, big)
    assert bytes(reader.fetch(_key(3))) == big.tobytes()
    grown = reader.stats.snapshot()["read_buffer_bytes"]
    assert grown >= big.nbytes and list(client.registered.values()) == [grown]  # the old buffer was unregistered


def test_failed_buffer_registration_is_unavailable(setup, expect_error):
    """A read buffer Mooncake refuses to register (e.g. over `ulimit -l` with RDMA) fails the reads from other hosts,
    not the values read in place. A buffer that can't grow is kept, also when it had to be unregistered to try."""
    client, reader, local, remote = setup
    client.registrable = remote.nbytes - 1
    got = reader.fetch_batch([FetchRequest(_key(1)), FetchRequest(_key(2))])
    assert bytes(got[0]) == local.tobytes()  # in place: needs no buffer
    assert type(got[1]) is StoreUnavailable and "registering a" in str(got[1])
    s = reader.stats.snapshot()
    assert not client.registered and (s["errors"], s["read_buffer_failures"]) == (1, 1)
    (rows,) = reader.fetch_batch([FetchRequest(_key(2), 0, 4096)])
    assert bytes(rows) == remote[:4096].tobytes() and list(client.registered.values()) == [4096]
    client.registrable = 6000  # 5000 B fits only once the 4096 B buffer is unregistered, and 8192 B not at all
    (rows,) = reader.fetch_batch([FetchRequest(_key(2), 0, 5000)])
    assert bytes(rows) == remote[:5000].tobytes() and list(client.registered.values()) == [5000]
    (got,) = reader.fetch_batch([FetchRequest(_key(2), 0, 7000)])
    assert type(got) is StoreUnavailable and "registering a 7000 B" in str(got)  # neither 10000 nor 7000 B
    s = reader.stats.snapshot()
    assert list(client.registered.values()) == [5000]
    assert (s["read_buffer_bytes"], s["read_buffer_failures"]) == (5000, 2)
    (rows,) = reader.fetch_batch([FetchRequest(_key(2), 0, 4000)])
    assert bytes(rows) == remote[:4000].tobytes() and list(client.registered.values()) == [5000]
    client.registrable = 4000  # 6000 B fits nowhere, and the 5000 B buffer no longer registers again
    (got,) = reader.fetch_batch([FetchRequest(_key(2), 0, 6000)])
    assert type(got) is StoreUnavailable and not client.registered and reader.stats.snapshot()["read_buffer_bytes"] == 0


def test_read_buffer_that_cannot_be_allocated(setup, monkeypatch):
    """Allocating the doubled size can fail where the exact size fits; the old buffer is kept when neither does."""
    client, reader, _, remote = setup
    reader.fetch_batch([FetchRequest(_key(2), 0, 4096)])
    empty = np.empty

    def allocate(size, dtype):
        if size > 6000:
            raise MemoryError
        return empty(size, dtype=dtype)

    monkeypatch.setattr(np, "empty", allocate)
    (rows,) = reader.fetch_batch([FetchRequest(_key(2), 0, 5000)])
    assert bytes(rows) == remote[:5000].tobytes() and list(client.registered.values()) == [5000]
    client.unregister_rc = -1
    (got,) = reader.fetch_batch([FetchRequest(_key(2), 0, 7000)])
    assert type(got) is StoreUnavailable and str(got) == "allocating or registering a 7000 B read buffer failed"
    assert list(client.registered.values()) == [5000]


def test_missing_key(setup, expect_error):
    _, reader, _, _ = setup
    for read in (reader.fetch, reader.size):
        with expect_error(Missing, _key(9).hex()):
            read(_key(9))
    with expect_error(KeyError, _key(9).hex()):  # Missing is a KeyError, not a store failure
        reader.fetch(_key(9))
    s = reader.stats.snapshot()
    assert (s["misses"], s["hits"], s["errors"]) == (2, 0, 0)  # size() is a lookup, not a fetch


def test_unfinished_put_reads_as_missing(setup, expect_error):
    client, reader, local, _ = setup
    client.put(_key(4), ME, local, status="PROCESSING")
    with expect_error(Missing, "not a complete memory replica"):
        reader.fetch(_key(4))


def test_replicated_value_is_unavailable(setup, expect_error):
    client, reader, local, _ = setup
    client.put(_key(5), ME, local, replicas=2)
    with expect_error(StoreUnavailable, "2 replicas") as e:
        reader.fetch(_key(5))
    assert type(e.value) is StoreUnavailable


def test_unreachable_master_fails_the_batch(setup, expect_error):
    client, reader, _, _ = setup
    client.master_up = False
    with expect_error(StoreUnavailable, "unreachable"):
        reader.fetch_batch([FetchRequest(_key(1)), FetchRequest(_key(2))])
    s = reader.stats.snapshot()
    assert (s["errors"], s["unreachable"]) == (2, 1)
    assert client.lookups == 0, "a master the client's pings found gone is not asked, so its timeouts are not waited"


def test_master_that_did_not_answer_is_not_called_again_for_a_while(setup, expect_error, monkeypatch):
    """Without a segment, Mooncake doesn't ping the master, so only calls to it find it gone, after waiting out their
    timeouts. For MASTER_RETRY_S after that, fetches fail without calling it."""
    client, _, local, _ = setup
    reader = MooncakeEmbeddingReader(client, ME, pull=True)
    monkeypatch.setattr(mooncake_store, "MASTER_RETRY_S", 0.2)
    client.health_check = lambda: 0
    client.master_up = False
    for _ in range(2):
        with expect_error(StoreUnavailable, "unreachable"):
            reader.fetch(_key(1))
    assert client.lookups == 2  # the first fetch's two calls
    assert reader.stats.snapshot()["unreachable"] == 2
    client.master_up = True
    time.sleep(0.2)
    assert bytes(reader.fetch(_key(1))) == local.tobytes()


def test_timed_out_check_fails_the_batch_only_when_the_lookup_found_nothing(setup, expect_error):
    """A master that found a key is up. In push mode the client's pings, not a wait, keep later fetches from calling a
    master that is gone."""
    client, reader, local, _ = setup
    client.batch_is_exist = lambda keys: [-901] * len(keys)  # RPC_TIMEOUT
    got = reader.fetch_batch([FetchRequest(_key(1)), FetchRequest(_key(3))])
    assert bytes(got[0]) == local.tobytes() and type(got[1]) is StoreUnavailable and "(-901)" in str(got[1])
    for _ in range(2):
        with expect_error(StoreUnavailable, "unreachable"):
            reader.fetch(_key(3))
    assert client.lookups == 3


def test_open_bounds_waits_unless_the_deployment_does(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(mooncake_store, "MooncakeDistributedStore", lambda: client)
    monkeypatch.delenv("MC_RPC_TIMEOUT_MS", raising=False)
    monkeypatch.setenv("MC_RPC_CONNECT_TIMEOUT_MS", "500")
    monkeypatch.setenv("MC_TCP_PROGRESS_TIMEOUT_SEC", "60")
    MooncakeEmbeddingReader.open(CONFIG).close()
    assert client.env == {"MC_RPC_TIMEOUT_MS": "2000", "MC_RPC_CONNECT_TIMEOUT_MS": "500"}
    assert "MC_RPC_TIMEOUT_MS" not in os.environ and os.environ["MC_RPC_CONNECT_TIMEOUT_MS"] == "500"
    assert (os.environ["MC_TCP_STATUS_TIMEOUT_SEC"], os.environ["MC_TCP_PROGRESS_TIMEOUT_SEC"]) == ("5", "60")


def test_closed_reader_is_unavailable(setup, expect_error):
    _, reader, _, _ = setup
    reader.close()
    for read in (reader.fetch, reader.size):
        with expect_error(StoreUnavailable, "closed"):
            read(_key(1))


def test_latency_stats(setup):
    _, reader, _, _ = setup
    for _ in range(3):
        reader.fetch(_key(1))
    s = reader.stats.snapshot()
    assert s["fetch_calls"] == 3 and 0 <= s["fetch_ms_mean"] <= s["fetch_ms_max"]


def test_plain_tuples_and_an_empty_batch(setup):
    client, reader, local, _ = setup
    (got,) = reader.fetch_batch([(_key(1), 0, 16)])
    assert bytes(got) == local[:16].tobytes()
    lookups = client.lookups
    assert reader.fetch_batch([]) == [] and client.lookups == lookups


def test_failed_remote_read_is_unavailable(setup):
    """The code Mooncake returns when the host holding the value has died fails that request only."""
    client, reader, local, _ = setup
    client.get_into_ranges_from_snapshot = lambda *args: [[[-800]]]
    got = reader.fetch_batch([FetchRequest(_key(1), 0, 8), FetchRequest(_key(2), 0, 8)])
    assert bytes(got[0]) == local[:8].tobytes()
    assert type(got[1]) is StoreUnavailable and "read -800 of" in str(got[1])


def test_host_that_failed_a_read_is_not_read_from_for_a_while(setup, monkeypatch, expect_error):
    """A host the master still lists but this reader can't reach costs a fetch the transfer timeouts once, not once per
    key. For HOST_RETRY_S after that, its values fail without a transfer, and other hosts are read as usual."""
    client, reader, _, remote = setup
    third = np.ones(1000, dtype=np.uint8)
    client.put(_key(3), "10.0.0.3:17800", third)
    client.put(_key(4), OTHER, third)
    client.put(_key(5), "10.0.0.3:17800", third)
    client.down_hosts.add(OTHER)
    requests = [FetchRequest(_key(i)) for i in (2, 3, 4, 5)]
    first, second = reader.fetch_batch(requests), reader.fetch_batch(requests)
    assert "read -800 of" in str(first[0]) and f"transfer from {OTHER} failed" in str(first[2])
    skipped = f"transfer from {OTHER} failed less than {mooncake_store.HOST_RETRY_S} s"
    assert all(skipped in str(second[i]) for i in (0, 2))
    assert all(bytes(got[i]) == third.tobytes() for got in (first, second) for i in (1, 3))
    hexes = [_key(i).hex() for i in (2, 3, 4, 5)]
    assert client.transferred == [hexes[:2], [hexes[3]], [hexes[1]], [hexes[3]]]
    client.down_hosts.clear()
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + mooncake_store.HOST_RETRY_S - 1)
    with expect_error(StoreUnavailable, "failed less than"):
        reader.fetch(_key(2))
    monkeypatch.setattr(time, "monotonic", lambda: now + mooncake_store.HOST_RETRY_S)
    assert bytes(reader.fetch(_key(2))) == remote.tobytes()


def test_empty_range_from_a_host_not_read_from_is_still_empty(setup):
    """An empty range needs no transfer, so it comes back empty even from a host not read from."""
    client, reader, _, _ = setup
    client.down_hosts.add(OTHER)
    reader.fetch_batch([FetchRequest(_key(2))])
    assert bytes(reader.fetch_batch([FetchRequest(_key(2), 0, 0)])[0]) == b""


def test_value_missing_during_a_transfer_does_not_stop_reads_from_its_host(setup, monkeypatch):
    """Only a failed transfer (TRANSFER_FAIL) stops reads from a host."""
    client, reader, _, remote = setup
    with monkeypatch.context() as m:
        m.setattr(client, "get_into_ranges_from_snapshot", lambda *args: [[[OBJECT_NOT_FOUND]]])
        assert type(reader.fetch_batch([FetchRequest(_key(2))])[0]) is Missing
    assert bytes(reader.fetch(_key(2))) == remote.tobytes()


def test_host_failing_after_its_first_key_is_not_read_from_either(setup):
    client, reader, _, _ = setup
    client.put(_key(3), OTHER, np.ones(1000, dtype=np.uint8))
    client.failing_keys.add(_key(3).hex())
    requests = [FetchRequest(_key(2)), FetchRequest(_key(3))]
    reader.fetch_batch(requests)
    assert all("failed less than" in str(got) for got in reader.fetch_batch(requests))
    assert client.transferred == [[_key(2).hex()], [_key(3).hex()]]


def test_master_gone_during_a_remote_read_fails_the_batch(setup, expect_error):
    client, reader, _, _ = setup

    def read(*args):
        client.master_up = False
        return [[[-900]]]

    client.get_into_ranges_from_snapshot = read
    with expect_error(StoreUnavailable, "unreachable"):
        reader.fetch_batch([FetchRequest(_key(2), 0, 8)])  # remote only: no lookup after the read
    assert reader.stats.snapshot()["unreachable"] == 1


def test_mooncake_raising_is_unavailable(setup, expect_error):
    """Mooncake reports most failures in its results, but its binding can raise too; that is a store failure, counted
    as an error, not an exception the caller doesn't expect."""
    client, reader, _, _ = setup

    def raises(*args):
        raise RuntimeError("binding failed")

    for call in ("health_check", "batch_get_replica_desc"):
        setattr(client, call, raises)
        with expect_error(StoreUnavailable, "lookup on segment .* Mooncake raised RuntimeError"):
            reader.fetch(_key(1))
        with expect_error(StoreUnavailable, "lookup on segment"):
            reader.size(_key(1))
        delattr(client, call)
    client.prepare_get_into_ranges_snapshot = raises
    with expect_error(StoreUnavailable, "read on segment .* Mooncake raised RuntimeError"):
        reader.fetch(_key(2))
    assert reader.stats.snapshot()["errors"] == 3  # the three fetches; size() is a lookup, not a fetch


def _raise(*args):
    raise RuntimeError("binding failed")


@pytest.mark.parametrize(
    "fail, message",
    [
        ("setup returns an error", "Mooncake setup failed"),
        ("setup raises", "starting the Mooncake client .* raised RuntimeError"),
        ("master unreachable", "is unreachable"),
        ("health_check raises", "starting the Mooncake client .* raised RuntimeError"),
        ("get_hostname raises", "starting the Mooncake client .* raised RuntimeError"),
    ],
)
def test_failed_start_closes_the_client(monkeypatch, expect_error, fail, message):
    """Starting can fail partway, after Mooncake starts threads or binds a port, whether it returns an error or
    raises; open() closes the client it made either way, and raises StoreUnavailable."""
    client = FakeClient()
    if fail == "setup returns an error":
        client.setup_rc = -1
    elif fail == "setup raises":
        client.setup = _raise
    elif fail == "master unreachable":
        client.master_up = False
    elif fail == "health_check raises":
        client.health_check = _raise
    else:
        client.get_hostname = _raise
    monkeypatch.setattr(mooncake_store, "MooncakeDistributedStore", lambda: client)
    with expect_error(StoreUnavailable, message):
        MooncakeEmbeddingReader.open(CONFIG)
    assert client.closed


def test_failing_to_create_a_client_is_unavailable(monkeypatch, expect_error):
    monkeypatch.setattr(mooncake_store, "MooncakeDistributedStore", _raise)
    with expect_error(StoreUnavailable, "creating a Mooncake client raised RuntimeError"):
        MooncakeEmbeddingReader.open(CONFIG)


def test_closed_reader_is_freed(monkeypatch):
    """open() registers close() to run at exit, and close() removes it again, so a reader closed and replaced (with its
    read buffer) is not kept alive until the process exits."""
    client = FakeClient()
    monkeypatch.setattr(mooncake_store, "MooncakeDistributedStore", lambda: client)
    reader = MooncakeEmbeddingReader.open(CONFIG)
    client.put(_key(2), OTHER, np.zeros(4096, dtype=np.uint8))
    reader.fetch(_key(2))
    assert client.registered and reader.stats.snapshot()["read_buffer_bytes"] == 4096
    gone = weakref.ref(reader)
    reader.close()
    assert client.closed and reader.stats.snapshot()["read_buffer_bytes"] == 0
    del reader
    gc.collect()
    assert gone() is None


def test_close_waits_for_a_read_in_progress(setup):
    """close(), e.g. the one that runs at exit, does not unmount the store under a read on another thread: it waits for
    the read, or past its timeout leaves the store open."""
    client, reader, local, _ = setup
    in_lookup, release = threading.Event(), threading.Event()
    lookup = client.batch_get_replica_desc

    def slow_lookup(keys):
        in_lookup.set()
        release.wait(10)
        return lookup(keys)

    client.batch_get_replica_desc = slow_lookup
    got = []
    read = threading.Thread(target=lambda: got.append(bytes(reader.fetch(_key(1)))))
    read.start()
    assert in_lookup.wait(10)
    reader.close(timeout_s=0.05)  # the read still holds the reader: left open
    assert not client.closed
    closing = threading.Thread(target=reader.close)
    closing.start()
    closing.join(0.2)
    assert closing.is_alive() and not client.closed  # waits for the read
    release.set()
    read.join(10)
    closing.join(10)
    assert got == [local.tobytes()] and client.closed


@pytest.mark.parametrize("change", ["removed", "moved"])
def test_local_value_changed_during_a_remote_read(setup, change):
    """A batch that also reads from another host looks this host's values up again after that read: its lease may
    have run out meanwhile, so one the master removed, or that is no longer on this host, fails its request instead of
    coming back as a view of memory that may hold something else."""
    client, reader, local, remote = setup
    read = client.get_into_ranges_from_snapshot

    def read_then_change(*args):
        out = read(*args)
        if change == "removed":
            del client.objects[_key(1).hex()]
        else:
            client.put(_key(1), OTHER, local)
        return out

    client.get_into_ranges_from_snapshot = read_then_change
    error, message = (Missing, _key(1).hex()) if change == "removed" else (StoreUnavailable, "changed on this host")
    got = reader.fetch_batch([FetchRequest(_key(1)), FetchRequest(_key(2))])
    assert type(got[0]) is error and message in str(got[0]) and bytes(got[1]) == remote.tobytes()


@pytest.mark.parametrize("raises", [False, True])
def test_failed_unregistration_keeps_the_read_buffer(setup, expect_error, raises):
    """Growing the read buffer unregisters the old one. If Mooncake refuses or its binding raises, it may still use
    that memory, so the reader never frees it. The read goes to the new buffer, or fails when the new one fits only
    without the old."""
    client, reader, _, remote = setup
    n = remote.nbytes
    reader.fetch(_key(2))
    old = weakref.ref(reader._read_buffer)
    client.put(_key(3), OTHER, np.zeros(2 * n, dtype=np.uint8))
    client.put(_key(4), OTHER, np.zeros(4 * n, dtype=np.uint8))
    if raises:
        client.unregister_buffer = _raise
    else:
        client.unregister_rc = -1
    assert bytes(reader.fetch(_key(3))) == bytes(2 * n)
    gc.collect()
    assert sorted(client.registered.values()) == [n, 2 * n] and old() is not None
    client.registrable = 6 * n
    with expect_error(StoreUnavailable, "unregistering the .* failed: " + ("RuntimeError" if raises else "-1")):
        reader.fetch(_key(4))
    s = reader.stats.snapshot()
    assert sorted(client.registered.values()) == [n, 2 * n] and s["read_buffer_bytes"] == 2 * n
    assert s["read_buffer_failures"] == 2


@pytest.mark.parametrize(
    "exists, message", [(1, "though the value exists"), (-1, r"checking whether it exists failed \(-1\)")]
)
def test_failed_lookup_with_a_healthy_master_is_unavailable(setup, expect_error, exists, message):
    """The batched lookup also leaves out a key it failed to look up, with the master's heartbeat healthy. That is not
    a miss: only a key Mooncake says doesn't exist is Missing."""
    client, reader, _, _ = setup
    client.batch_get_replica_desc = lambda keys: {}
    client.batch_is_exist = lambda keys: [exists] * len(keys)
    with expect_error(StoreUnavailable, message):
        reader.fetch(_key(1))
    s = reader.stats.snapshot()
    assert (s["errors"], s["misses"]) == (1, 0)
