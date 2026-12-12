# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reads media embeddings from this host's Mooncake store, for the prefill runner.

``MooncakeEmbeddingReader`` is an ``EmbeddingReader`` (reader.py):

- ``fetch_batch(requests)`` reads one byte range from each of several values in one go: one batched lookup at the
  master for the whole batch, plus, for whatever lives on other hosts, a second batched lookup and a batched transfer
  of one value per host, then one of the rest. A batch with values on both this host and others then looks up this
  host's values once more, to renew their leases after the transfers. ``fetch(media_key)`` is a batch of one whole
  value; ``size(media_key)`` returns a value's length.
- A value in this host's segment comes back in place, read-only. A value in another host's segment is read into this
  reader's registered read buffer, which grows on demand, and comes back as a read-only view into it.
- Push or pull: with a segment (PREFILL_MEDIA_STORE_BYTES > 0) writers put values on this host; with none (0) this
  host keeps nothing and reads every value from the host that holds it.
- In a batch, a request that fails alone comes back as its error: ``Missing`` for a missing key, ``StoreUnavailable``
  for a value that cannot be read (also another host's value when no read buffer can be registered for the batch),
  ``ValueError`` for a range outside the value or, with MEDIA_STORE_KEY_TRANSFORM=none, a media key that is not valid
  UTF-8. What fails the whole batch raises ``StoreUnavailable``: the master is unreachable, the reader is closed, or
  Mooncake's binding raises. ``fetch`` and ``size`` raise a request's error instead of returning it.
- ``stats`` counts hits, misses, errors, an unreachable master, read buffers that fail to register or unregister,
  bytes read, fetch latency and the read buffer's size.
- Waits: ``open`` sets Mooncake's timeouts for calls to the master to 2 s (MC_RPC_TIMEOUT_MS,
  MC_RPC_CONNECT_TIMEOUT_MS) and for a stalled TCP transfer to 5 s (TRANSFER_TIMEOUT_S), unless the deployment sets
  them. Fetches fail without calling the master: in push mode while the client's last ping to it failed (one ping
  over 2 s fails them until the next good one, a second later), in pull mode (no pings) for MASTER_RETRY_S once a
  lookup finds it gone. Once a transfer from another host fails (TRANSFER_FAIL), the batch reads nothing more from it,
  and reads from it fail without a transfer for HOST_RETRY_S, by when the master has dropped a host that stopped
  pinging it and its values are Missing.

Media keys are bytes, stored under their lowercase hex, or with MEDIA_STORE_KEY_TRANSFORM=none, as they are.
``MooncakeEmbeddingReader.open(config)`` starts the store from a
``MediaEmbeddingStoreConfig`` (config.py), read from the ``PREFILL_MEDIA_STORE_*`` variables.
"""

import atexit
import contextlib
import ctypes
import os
import threading
import time
from dataclasses import dataclass
from typing import Mapping, NoReturn, Optional, Sequence

import numpy as np
from loguru import logger
from mooncake.store import MooncakeDistributedStore

from models.common.multimedia_store.config import MediaEmbeddingStoreConfig
from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable

# Mooncake ErrorCodes the reader tells apart from other failures (mooncake-store/include/types.h).
OBJECT_NOT_FOUND = -704
# A transfer failed, e.g. the host holding the value didn't answer in time; can be every key's code when the whole batch
# fails.
TRANSFER_FAIL = -800
RPC_ERRORS = range(-999, -899)  # the call to the master failed

# Mooncake's bound on each call to the master (and to other stores), which setup() reads from these variables; unset,
# it is 30 s.
MASTER_RPC_TIMEOUT_MS = {"MC_RPC_TIMEOUT_MS": "2000", "MC_RPC_CONNECT_TIMEOUT_MS": "2000"}
# In pull mode, how long fetches fail without calling the master after a lookup found it gone, rather than each waiting
# out its timeouts.
MASTER_RETRY_S = 10.0
# Mooncake's bounds on a TCP transfer that stopped making progress, read on every transfer from these variables; unset,
# they are 30 s. open() leaves them set, so other Mooncake clients in the process get them too.
TRANSFER_TIMEOUT_S = {"MC_TCP_STATUS_TIMEOUT_SEC": "5", "MC_TCP_PROGRESS_TIMEOUT_SEC": "5"}
# How long reads from a host fail without a transfer after one failed (TRANSFER_FAIL), rather than each waiting out the
# transfer timeouts. At least the time the master takes to drop a host that stopped pinging it, with its default
# --client_active_ttl_sec + --client_suspicion_ttl_sec (10 + 20 s), so a dead host's values are Missing by the end,
# without connecting to it again: Mooncake doesn't bound a TCP connect.
HOST_RETRY_S = 30.0


@contextlib.contextmanager
def _master_rpc_timeouts():
    """Sets the MASTER_RPC_TIMEOUT_MS variables the deployment left unset, for the client's setup only."""
    unset = {name: ms for name, ms in MASTER_RPC_TIMEOUT_MS.items() if name not in os.environ}
    os.environ.update(unset)
    try:
        yield
    finally:
        for name in unset:
            del os.environ[name]


def _store_key(media_key: bytes, transform: str) -> str:
    """The Mooncake key for media_key under transform, the config's key_transform. 'hex' gives the key's lowercase hex.
    'none' gives the key itself, as text: Mooncake's batched lookup (batch_get_replica_desc) returns its results keyed
    by str, decoding each key as UTF-8, so the key must be valid UTF-8, and that text is the same bytes. Raises
    ValueError for a key that is not."""
    if transform == "hex":
        return media_key.hex()
    try:
        return media_key.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"media key {media_key!r} is not valid UTF-8, as an untransformed key must be") from None


class MediaEmbeddingReaderStats:
    """Reader counters. Per request: hits (in this host's segment or another's), misses and store errors; a batch that
    fails as a whole makes each of its requests an error. A request the caller got wrong (ValueError) counts as none.
    Per call: bytes read and fetch latency. Per event, once however many requests it fails: the master found
    unreachable, and a read buffer that fails to register or unregister. Also the read buffer's current size."""

    OUTCOMES = ("local_hits", "remote_hits", "misses", "errors")
    EVENTS = ("unreachable", "read_buffer_failures")

    def __init__(self, log_interval_s: float = 60.0):
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(self.OUTCOMES, 0)
        self._events = dict.fromkeys(self.EVENTS, 0)
        self._bytes_read = 0
        self._calls = 0
        self._latency_ms_total = 0.0
        self._latency_ms_max = 0.0
        self.read_buffer_bytes = 0
        self._log_interval_s = log_interval_s
        self._last_log = time.monotonic()

    def record(self, counts: Mapping[str, int], nbytes: int, ms: float) -> None:
        with self._lock:
            for outcome, n in counts.items():
                self._counts[outcome] += n
            self._bytes_read += nbytes
            self._calls += 1
            self._latency_ms_total += ms
            self._latency_ms_max = max(self._latency_ms_max, ms)
            now = time.monotonic()
            due = now - self._last_log >= self._log_interval_s
            if due:
                self._last_log = now
        if due:
            logger.info(f"[media_embedding_reader] {self.snapshot()}")

    def event(self, name: str) -> None:
        with self._lock:
            self._events[name] += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "hits": self._counts["local_hits"] + self._counts["remote_hits"],
                **self._counts,
                **self._events,
                "bytes_read": self._bytes_read,
                "fetch_calls": self._calls,
                "fetch_ms_mean": round(self._latency_ms_total / self._calls, 3) if self._calls else None,
                "fetch_ms_max": round(self._latency_ms_max, 3) if self._calls else None,
                "read_buffer_bytes": self.read_buffer_bytes,
            }


@dataclass(frozen=True)
class _Value:
    size: int
    local_address: Optional[int]
    """The value's address in this process when it is in this host's segment, else None."""
    segment: str
    """The segment holding the value."""


def _view_at(address: int, nbytes: int) -> memoryview:
    """A read-only memoryview of nbytes at address in this process, with no copy."""
    return memoryview((ctypes.c_uint8 * nbytes).from_address(address)).cast("B").toreadonly()


def _close_client(client) -> None:
    """Closes a Mooncake client that failed to start, logging rather than raising, so the caller's error is the one
    reported."""
    try:
        client.close()
    except Exception as e:
        logger.warning(f"[media_embedding_reader] closing a client that failed to start raised {e!r}")


class MooncakeEmbeddingReader:
    """EmbeddingReader (reader.py) over this host's Mooncake store.

    ``open(config)`` starts the client and mounts the segment; tests may pass an already set up client to the
    constructor. Not tied to a model: values are opaque bytes.

    Reads and close() take a lock, so close() (including the one registered to run at exit) waits for a read in
    progress. Still use a reader from one thread at a time: a view into the read buffer is overwritten by the next
    fetch, whichever thread makes it."""

    def __init__(self, client, segment: str, key_transform: str = "hex", pull: bool = False):
        self._client = client
        self._pull = pull  # no segment, so Mooncake doesn't ping the master
        self.segment = segment
        """This host's segment name, the preferred_segment writers use."""
        self.key_transform = key_transform
        """How media keys become store keys (MediaEmbeddingStoreConfig.key_transform)."""
        self.stats = MediaEmbeddingReaderStats()
        self._read_buffer = np.empty(0, dtype=np.uint8)  # registered on the first read from another host
        # Old read buffers Mooncake refused to unregister: it may still use them.
        self._unreleased: list[np.ndarray] = []
        self._master_retry_at = 0.0  # time.monotonic() before which fetches fail without calling the master
        self._host_retry_at: dict[str, float] = {}  # host -> time.monotonic() before which reads from it fail
        self._closed = False
        self._lock = threading.Lock()  # held by each read and by close()

    @classmethod
    def open(cls, config: MediaEmbeddingStoreConfig) -> "MooncakeEmbeddingReader":
        """Start this host's store: join the master and mount config.segment_bytes of host memory as its segment.
        Raises StoreUnavailable if it can't, having closed the client: setup can fail partway, after starting threads
        or binding the segment's port."""
        t0 = time.perf_counter()
        for name, seconds in TRANSFER_TIMEOUT_S.items():
            os.environ.setdefault(name, seconds)
        try:
            client = MooncakeDistributedStore()
        except Exception as e:
            raise StoreUnavailable(f"creating a Mooncake client raised {e!r}") from e
        try:
            # local_buffer_size 0: reads from other hosts land in this reader's own registered read buffer.
            with _master_rpc_timeouts():
                rc = client.setup(
                    config.segment,
                    config.metadata,
                    config.segment_bytes,
                    0,
                    config.protocol,
                    config.device,
                    config.master,
                )
            if rc != 0:
                raise StoreUnavailable(
                    f"Mooncake setup failed ({rc}): segment {config.segment}, master {config.master}, "
                    f"metadata {config.metadata}, {config.segment_bytes} B over {config.protocol}. RDMA registration "
                    "locks the whole segment, so it must fit under `ulimit -l`."
                )
            if client.health_check() != 0:
                raise StoreUnavailable(f"Mooncake master {config.master} is unreachable")
            segment = client.get_hostname()
        except Exception as e:
            _close_client(client)
            if isinstance(e, StoreUnavailable):
                raise
            raise StoreUnavailable(
                f"starting the Mooncake client (segment {config.segment}, master {config.master}) raised {e!r}"
            ) from e
        reader = cls(client, segment, config.key_transform, pull=not config.segment_bytes)
        atexit.register(reader.close)  # close() unregisters it, so a closed reader isn't kept alive until exit
        mode = "push" if config.segment_bytes else "pull"
        logger.info(
            f"[media_embedding_reader] {mode} mode: segment={segment} master={config.master} "
            f"bytes={config.segment_bytes} protocol={config.protocol} key_transform={config.key_transform} "
            f"ready in {time.perf_counter() - t0:.1f} s"
        )
        return reader

    def close(self, timeout_s: float = 30.0) -> None:
        """Leaves the store, once a read in progress on another thread finishes. Views of values in this host's
        segment are invalid afterwards: Mooncake unmounts the segment they point into. If a read holds the reader for
        more than timeout_s, close() logs that and leaves the store open rather than unmount it under the read."""
        if not self._lock.acquire(timeout=timeout_s):
            logger.warning(
                f"[media_embedding_reader] not closing segment {self.segment}: a read is still in progress after "
                f"{timeout_s} s"
            )
            return
        try:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            logger.info(f"[media_embedding_reader] closing segment {self.segment}: {self.stats.snapshot()}")
            self._client.close()
            self._use_read_buffer(None)  # views a caller still holds keep the old one alive
            self._unreleased.clear()
        finally:
            self._lock.release()

    @contextlib.contextmanager
    def _store_errors(self, what: str):
        """Mooncake reports most failures in its results, which the reader returns per request. Its binding can also
        raise, e.g. on a result it can't build; that fails the whole batch, as StoreUnavailable."""
        try:
            yield
        except StoreUnavailable:
            raise
        except Exception as e:
            raise StoreUnavailable(f"{what} on segment {self.segment}: Mooncake raised {e!r}") from e

    def fetch(self, media_key: bytes) -> memoryview:
        """The whole value stored under media_key, as fetch_batch returns it. Raises Missing, StoreUnavailable or
        ValueError."""
        (got,) = self.fetch_batch([FetchRequest(media_key)])
        if isinstance(got, Exception):
            raise got
        return got

    def size(self, media_key: bytes) -> int:
        """Bytes stored under media_key. Raises Missing, StoreUnavailable or ValueError."""
        key = _store_key(media_key, self.key_transform)
        with self._lock:
            value = self._locate([key])[key]
        if isinstance(value, Exception):
            raise value
        return value.size

    def fetch_batch(self, requests: Sequence[FetchRequest]) -> list[memoryview | Exception]:
        """For each (media_key, offset, length) request, in order, its bytes, or the error that failed it alone:
        Missing, StoreUnavailable (also for another host's value when no read buffer registers), or ValueError for a
        range outside its value or a key the transform rejects. Raises StoreUnavailable when the whole batch fails.

        A value in this host's segment comes back in place. The lookup gives this client a lease on the object (in a
        batch that also reads from other hosts, the lookup after that read): for the master's --default_kv_lease_ttl
        after the call (Mooncake's default is 10 s; deployments set it shorter),
        the master refuses to remove or evict it. After the lease it stays only while the writer's soft pin holds it
        (with allow_evict_soft_pinned_objects=false, the master does not evict it) and nothing removes it, so copy
        what you need before the lease ends.

        A value in another host's segment comes back as a view into this reader's read buffer, valid until the next
        fetch on this reader overwrites it. Callers copy the rows out (to device staging) before fetching again."""
        if not requests:
            return []
        requests = [FetchRequest(*r) for r in requests]
        with self._lock:
            return self._fetch_batch(requests)

    def _fetch_batch(self, requests: list[FetchRequest]) -> list[memoryview | Exception]:
        t0 = time.perf_counter()
        results: list = [None] * len(requests)
        keys: list[Optional[str]] = [None] * len(requests)
        for i, r in enumerate(requests):
            try:
                keys[i] = _store_key(r.media_key, self.key_transform)
            except ValueError as e:
                results[i] = e.with_traceback(None)  # kept past this call: drop the frames it holds
        local, remote = [], []  # (request index, store key, offset, length)
        try:
            located = self._locate(list(dict.fromkeys(k for k in keys if k is not None)))
            now = time.monotonic()
            for i, (r, key) in enumerate(zip(requests, keys)):
                if key is None:  # _store_key rejected it
                    continue
                value = located[key]
                if isinstance(value, Exception):
                    results[i] = value
                    continue
                length = value.size - r.offset if r.length == -1 else r.length
                if r.offset < 0 or length < 0 or r.offset + length > value.size:
                    results[i] = ValueError(f"range ({r.offset}, {r.length}) outside the {value.size} B value {key!r}")
                    continue
                if value.local_address is not None:
                    local.append((i, key, r.offset, length))
                elif length and now < self._host_retry_at.get(value.segment, 0.0):
                    results[i] = StoreUnavailable(
                        f"{key}: a transfer from {value.segment} failed less than {HOST_RETRY_S} s ago"
                    )
                else:
                    remote.append((i, key, r.offset, length))
            if remote:
                self._read_remote(remote, results, located)
                if local:
                    # The remote read can outlast the lookup's lease on the local values, after which the master may
                    # remove them. Looking them up again renews the lease right before their views go to the caller,
                    # and finds any that went in the meantime.
                    located = self._locate(list(dict.fromkeys(key for _, key, _, _ in local)))
            for i, key, offset, length in local:
                value = located[key]
                if isinstance(value, Exception):
                    results[i] = value
                elif value.local_address is None or offset + length > value.size:
                    results[i] = StoreUnavailable(f"{key} changed on this host's segment during the read")
                else:
                    results[i] = _view_at(value.local_address + offset, length)
        except StoreUnavailable:
            errors = sum(not isinstance(r, ValueError) for r in results)
            self.stats.record({"errors": errors}, 0, (time.perf_counter() - t0) * 1e3)
            raise
        hits = {i for i, _, _, _ in local + remote if not isinstance(results[i], Exception)}
        n_remote = sum(i in hits for i, _, _, _ in remote)
        counts = {
            "local_hits": len(hits) - n_remote,
            "remote_hits": n_remote,
            "misses": sum(isinstance(r, Missing) for r in results),
            "errors": sum(isinstance(r, StoreUnavailable) for r in results),
        }
        self.stats.record(counts, sum(results[i].nbytes for i in hits), (time.perf_counter() - t0) * 1e3)
        return results

    def _locate(self, keys: list[str]) -> dict[str, _Value | Exception]:
        """Where each value lives, from one batched lookup at the master, or the error that keeps that key from being
        read. Raises StoreUnavailable when the master is unreachable or the reader is closed."""
        if self._closed:
            raise StoreUnavailable(f"the store on segment {self.segment} is closed")
        if not keys:
            return {}
        # Mooncake reports most failures in its results: an unreachable master leaves keys out of the lookup and gives
        # transfers a negative code. _store_errors covers the binding raising instead.
        with self._store_errors("lookup"):
            if time.monotonic() < self._master_retry_at:
                self._unreachable()
            # health_check reads the client's pings to the master without calling it. Mooncake pings only from a
            # client with a segment.
            if self._client.health_check() != 0:
                self._unreachable()
            found = self._client.batch_get_replica_desc(keys)
            # The lookup leaves out a key with no value, but also one it failed to look up, even with the master's
            # heartbeat healthy. Only a key Mooncake says doesn't exist is Missing; that check is one more round trip,
            # for the misses only.
            left_out = [key for key in keys if not found.get(key)]
            exists = dict(zip(left_out, self._client.batch_is_exist(left_out), strict=True)) if left_out else {}
            # A lookup that found any key means the master is up. One that found none, with the check failing too, means
            # it is gone, or too slow to answer within its timeouts.
            if len(left_out) == len(keys) and all(code in RPC_ERRORS for code in exists.values()):
                if self._pull:
                    self._master_retry_at = time.monotonic() + MASTER_RETRY_S
                self._unreachable()
            out = {}
            for key in keys:
                replicas = found.get(key)
                if key in exists:
                    if exists[key] == 0:
                        out[key] = Missing(key)
                    elif exists[key] == 1:
                        out[key] = StoreUnavailable(f"{key}: the lookup failed, though the value exists")
                    else:
                        out[key] = StoreUnavailable(
                            f"{key}: the lookup failed, and checking whether it exists failed ({exists[key]})"
                        )
                elif len(replicas) != 1:  # writers store one replica; replicated values are not supported yet
                    out[key] = StoreUnavailable(f"{key}: {len(replicas)} replicas, expected 1")
                elif not replicas[0].is_memory_replica() or replicas[0].status.name != "COMPLETE":
                    out[key] = Missing(f"{key}: not a complete memory replica ({replicas[0].status.name})")
                else:
                    d = replicas[0].get_memory_descriptor().buffer_descriptor
                    local_address = d.buffer_address if d.transport_endpoint == self.segment else None
                    out[key] = _Value(d.size, local_address, d.transport_endpoint)
            return out

    def _unreachable(self) -> NoReturn:
        self.stats.event("unreachable")
        raise StoreUnavailable(f"Mooncake master is unreachable (segment {self.segment})")

    def _use_read_buffer(self, buffer: Optional[np.ndarray]) -> None:
        self._read_buffer = np.empty(0, dtype=np.uint8) if buffer is None else buffer
        self.stats.read_buffer_bytes = self._read_buffer.nbytes

    def _new_registered_buffer(self, sizes) -> tuple[Optional[np.ndarray], bool]:
        """A new buffer of the first of sizes that can be allocated and registered, or None, and whether Mooncake
        refused one."""
        refused = False
        for size in sizes:
            try:
                buffer = np.empty(size, dtype=np.uint8)
            except MemoryError:
                continue
            if self._client.register_buffer(buffer.ctypes.data, size) == 0:
                return buffer, refused
            refused = True
            del buffer  # before allocating the next size
        return None, refused

    def _grow_read_buffer(self, nbytes: int) -> None:
        """Make the read buffer at least nbytes, doubling it, or exactly nbytes when the doubled size can't be allocated
        or registered. The old buffer stays registered until a new one is; only when Mooncake refuses the new one beside
        it (RDMA pins both, within `ulimit -l`) is it unregistered first, and registered again if no new one fits.
        Raises StoreUnavailable when the buffer can't grow."""
        if nbytes <= self._read_buffer.nbytes:
            return
        old = self._read_buffer
        sizes = dict.fromkeys((max(nbytes, 2 * old.nbytes), nbytes))
        new, refused = self._new_registered_buffer(sizes)
        if old.nbytes and (new is not None or refused):
            try:
                rc = self._client.unregister_buffer(old.ctypes.data)
            except Exception as e:
                rc = repr(e)
            if rc != 0:  # Mooncake may still use the old buffer, so it is never freed
                if new is None:
                    raise StoreUnavailable(f"unregistering the {old.nbytes} B read buffer failed: {rc}")
                self.stats.event("read_buffer_failures")
                logger.warning(f"[media_embedding_reader] unregistering the {old.nbytes} B read buffer failed: {rc}")
                self._unreleased.append(old)
            elif new is None:
                self._use_read_buffer(None)
                new, _ = self._new_registered_buffer(sizes)
                if new is None and self._client.register_buffer(old.ctypes.data, old.nbytes) == 0:
                    self._use_read_buffer(old)
        if new is None:
            raise StoreUnavailable(f"allocating or registering a {nbytes} B read buffer failed")
        self._use_read_buffer(new)
        logger.info(f"[media_embedding_reader] read buffer is now {new.nbytes} B")

    def _read_remote(self, remote: list[tuple[int, str, int, int]], results: list, located: dict[str, _Value]) -> None:
        """Reads the remote requests' ranges into the read buffer and stores a view of each, or the error Mooncake
        gave its range, in results; the same StoreUnavailable for each when no read buffer registers. Mooncake rejects
        empty ranges, so those are not read and come back empty. Raises StoreUnavailable when a range fails with the
        master down. A host a transfer failed from (TRANSFER_FAIL) is not read from for HOST_RETRY_S.

        The transfers read from a snapshot of the keys' locations, one batched lookup at the master, which Mooncake
        repeats before the second transfer if the first outlasted half the keys' lease; a plain get_into_ranges would
        look each key up again on top of that."""
        by_key: dict[str, list[tuple[int, int, int, int]]] = {}  # key -> [(request index, dst, offset, length)]
        dst = 0
        for i, key, offset, length in remote:
            if length == 0:
                results[i] = memoryview(b"")
                continue
            by_key.setdefault(key, []).append((i, dst, offset, length))
            dst += length
        if not by_key:
            return
        with self._store_errors("read"):
            try:
                self._grow_read_buffer(dst)
            except StoreUnavailable as e:
                self.stats.event("read_buffer_failures")
                logger.warning(f"[media_embedding_reader] {e}; the read buffer is {self._read_buffer.nbytes} B")
                e = e.with_traceback(None)  # kept past this call: drop the frames, and the buffer that failed
                for reads in by_key.values():
                    for i, _, _, _ in reads:
                        results[i] = e
                return
            snapshot = self._client.prepare_get_into_ranges_snapshot(list(by_key))
            # A host that stopped answering costs each of its keys the transfer timeouts in turn, so the first transfer
            # reads one key per host, and the second the rest from the hosts that answered.
            first: dict[str, str] = {}  # host -> its first key
            for key in by_key:
                first.setdefault(located[key].segment, key)
            failed_hosts = {
                located[key].segment for key in self._transfer(snapshot, list(first.values()), by_key, results)
            }
            rest = []
            for key in by_key:
                host = located[key].segment
                if first[host] == key:
                    continue
                if host in failed_hosts:
                    for i, _, _, _ in by_key[key]:
                        results[i] = StoreUnavailable(f"{key}: a transfer from {host} failed")
                else:
                    rest.append(key)
            failed_hosts |= {located[key].segment for key in self._transfer(snapshot, rest, by_key, results)}
            failed = any(isinstance(results[i], StoreUnavailable) for reads in by_key.values() for i, _, _, _ in reads)
            if failed and self._client.health_check() != 0:
                self._unreachable()
            for host in failed_hosts:
                self._host_retry_at[host] = time.monotonic() + HOST_RETRY_S
                logger.warning(
                    f"[media_embedding_reader] a transfer from {host} failed; not reading from it for {HOST_RETRY_S} s"
                )

    def _transfer(self, snapshot, keys: list[str], by_key: dict, results: list) -> set[str]:
        """Reads the keys' ranges in one batched transfer, storing in results a view of each or the error Mooncake gave
        it. Returns the keys whose transfer failed (TRANSFER_FAIL)."""
        if not keys:
            return set()
        got = self._client.get_into_ranges_from_snapshot(
            snapshot,
            [self._read_buffer.ctypes.data],
            [keys],
            [[[d for _, d, _, _ in by_key[k]] for k in keys]],
            [[[o for _, _, o, _ in by_key[k]] for k in keys]],
            [[[n for _, _, _, n in by_key[k]] for k in keys]],
        )[0]
        failed = set()
        # One code per range, as requested: a key Mooncake can't read gets its error in every range.
        for key, rcs in zip(keys, got, strict=True):
            if TRANSFER_FAIL in rcs:
                failed.add(key)
            for rc, (i, d, offset, length) in zip(rcs, by_key[key], strict=True):
                if rc == OBJECT_NOT_FOUND:
                    results[i] = Missing(key)
                elif rc != length:
                    results[i] = StoreUnavailable(f"{key}: read {rc} of {length} B at {offset}")
                else:
                    results[i] = memoryview(self._read_buffer[d : d + length]).toreadonly()
        return failed
