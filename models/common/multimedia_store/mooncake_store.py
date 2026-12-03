# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reads media embeddings from this host's Mooncake store, for the prefill runner.

``MooncakeEmbeddingReader`` is an ``EmbeddingReader`` (reader.py):

- ``fetch_batch(requests)`` reads one byte range from each of several values in one go: one batched lookup at the
  master for the whole batch, plus, for whatever lives on other hosts, a second batched lookup and one batched
  transfer. A batch with values on both this host and others then looks up this host's values once more, to renew
  their leases after the transfer. ``fetch(media_key)`` is a batch of one whole value; ``size(media_key)`` returns a
  value's length.
- A value in this host's segment comes back in place, read-only. A value in another host's segment is read into this
  reader's registered read buffer, which grows on demand, and comes back as a read-only view into it.
- Push or pull: with a segment (PREFILL_MEDIA_STORE_BYTES > 0) writers put values on this host; with none (0) this
  host keeps nothing and reads every value from the host that holds it.
- A missing key raises ``Missing`` and any other store failure ``StoreUnavailable`` (``StoreUnreachable`` when the
  master is unreachable or the reader is closed); in a batch, the first failing request fails the whole batch. A
  malformed call (a range outside the value, or with MEDIA_STORE_KEY_TRANSFORM=none a media key that is not valid
  UTF-8) raises ``ValueError``.
- ``stats`` counts hits, misses, errors, bytes read, fetch latency and the read buffer's size.

Media keys are bytes, stored under their lowercase hex, or with MEDIA_STORE_KEY_TRANSFORM=none, as they are.
``MooncakeEmbeddingReader.open(config)`` starts the store from a
``MediaEmbeddingStoreConfig`` (config.py), read from the ``PREFILL_MEDIA_STORE_*`` variables.
"""

import atexit
import contextlib
import ctypes
import threading
import time
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
from loguru import logger
from mooncake.store import MooncakeDistributedStore

from models.common.multimedia_store.config import MediaEmbeddingStoreConfig
from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable, StoreUnreachable

# Mooncake ErrorCode the reader tells apart from other failures (mooncake-store/include/types.h).
OBJECT_NOT_FOUND = -704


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
    """Reader counters. Hits (in this host's segment or another's) and bytes read per request; misses, errors and
    fetch latency per call. Also the read buffer's current size."""

    OUTCOMES = ("local_hits", "remote_hits", "misses", "errors")

    def __init__(self, log_interval_s: float = 60.0):
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(self.OUTCOMES, 0)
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

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "hits": self._counts["local_hits"] + self._counts["remote_hits"],
                **self._counts,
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

    def __init__(self, client, segment: str, key_transform: str = "hex"):
        self._client = client
        self.segment = segment
        """This host's segment name, the preferred_segment writers use."""
        self.key_transform = key_transform
        """How media keys become store keys (MediaEmbeddingStoreConfig.key_transform)."""
        self.stats = MediaEmbeddingReaderStats()
        self._read_buffer = np.empty(0, dtype=np.uint8)  # registered on the first read from another host
        self._closed = False
        self._lock = threading.Lock()  # held by each read and by close()

    @classmethod
    def open(cls, config: MediaEmbeddingStoreConfig) -> "MooncakeEmbeddingReader":
        """Start this host's store: join the master and mount config.segment_bytes of host memory as its segment.
        Raises StoreUnavailable if it can't, having closed the client: setup can fail partway, after starting threads
        or binding the segment's port."""
        t0 = time.perf_counter()
        try:
            client = MooncakeDistributedStore()
        except Exception as e:
            raise StoreUnavailable(f"creating a Mooncake client raised {e!r}") from e
        try:
            # local_buffer_size 0: reads from other hosts land in this reader's own registered read buffer.
            rc = client.setup(
                config.segment, config.metadata, config.segment_bytes, 0, config.protocol, config.device, config.master
            )
            if rc != 0:
                raise StoreUnavailable(
                    f"Mooncake setup failed ({rc}): segment {config.segment}, master {config.master}, "
                    f"metadata {config.metadata}, {config.segment_bytes} B over {config.protocol}. RDMA registration "
                    "locks the whole segment, so it must fit under `ulimit -l`."
                )
            if client.health_check() != 0:
                raise StoreUnreachable(f"Mooncake master {config.master} is unreachable")
            segment = client.get_hostname()
        except Exception as e:
            _close_client(client)
            if isinstance(e, StoreUnavailable):
                raise
            raise StoreUnavailable(
                f"starting the Mooncake client (segment {config.segment}, master {config.master}) raised {e!r}"
            ) from e
        reader = cls(client, segment, config.key_transform)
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
            self._read_buffer = np.empty(0, dtype=np.uint8)  # views a caller still holds keep the old one alive
            self.stats.read_buffer_bytes = 0
        finally:
            self._lock.release()

    @contextlib.contextmanager
    def _store_errors(self, what: str):
        """Mooncake reports most failures in its results, which the reader turns into Missing or StoreUnavailable. Its
        binding can also raise, e.g. on a result it can't build; that is a store failure too."""
        try:
            yield
        except (Missing, StoreUnavailable):
            raise
        except Exception as e:
            raise StoreUnavailable(f"{what} on segment {self.segment}: Mooncake raised {e!r}") from e

    def fetch(self, media_key: bytes) -> memoryview:
        """The whole value stored under media_key, as fetch_batch returns it. Raises Missing or StoreUnavailable."""
        return self.fetch_batch([FetchRequest(media_key)])[0]

    def size(self, media_key: bytes) -> int:
        """Bytes stored under media_key. Raises Missing or StoreUnavailable."""
        key = _store_key(media_key, self.key_transform)
        with self._lock:
            return self._locate([key])[key].size

    def fetch_batch(self, requests: Sequence[FetchRequest]) -> list[memoryview]:
        """The bytes of each (media_key, offset, length) request, in order. Raises Missing or StoreUnavailable for the
        first request that fails, failing the whole batch, and ValueError for a range outside its value.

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
        keys = [_store_key(r.media_key, self.key_transform) for r in requests]
        with self._lock:
            return self._fetch_batch(requests, keys)

    def _fetch_batch(self, requests: list[FetchRequest], keys: list[str]) -> list[memoryview]:
        t0 = time.perf_counter()
        try:
            located = self._locate(list(dict.fromkeys(keys)))
            results: list[Optional[memoryview]] = [None] * len(requests)
            local, remote = [], []  # (request index, store key, offset, length)
            for i, (r, key) in enumerate(zip(requests, keys)):
                value = located[key]
                length = value.size - r.offset if r.length == -1 else r.length
                if r.offset < 0 or length < 0 or r.offset + length > value.size:
                    raise ValueError(f"range ({r.offset}, {r.length}) outside the {value.size} B value {key!r}")
                (local if value.local_address is not None else remote).append((i, key, r.offset, length))
            if remote:
                self._read_remote(remote, results)
                if local:
                    # The remote read can outlast the lookup's lease on the local values, after which the master may
                    # remove them. Looking them up again renews the lease right before their views go to the caller,
                    # and finds any that went in the meantime.
                    located = self._locate(list(dict.fromkeys(key for _, key, _, _ in local)))
            for i, key, offset, length in local:
                value = located[key]
                if value.local_address is None or offset + length > value.size:
                    raise StoreUnavailable(f"{key} changed on this host's segment during the read")
                results[i] = _view_at(value.local_address + offset, length)
        except (Missing, StoreUnavailable) as e:
            outcome = "misses" if isinstance(e, Missing) else "errors"
            self.stats.record({outcome: 1}, 0, (time.perf_counter() - t0) * 1e3)
            raise
        n_remote = len(remote)
        counts = {"local_hits": len(requests) - n_remote, "remote_hits": n_remote}
        self.stats.record(counts, sum(v.nbytes for v in results), (time.perf_counter() - t0) * 1e3)
        return results

    def _locate(self, keys: list[str]) -> dict[str, _Value]:
        """Where each value lives, from one batched lookup at the master. Raises Missing or StoreUnavailable for the
        first key that has no readable value."""
        if self._closed:
            raise StoreUnreachable(f"the store on segment {self.segment} is closed")
        # Mooncake reports most failures in its results: an unreachable master leaves keys out of the lookup and gives
        # transfers a negative code. _store_errors covers the binding raising instead.
        with self._store_errors("lookup"):
            found = self._client.batch_get_replica_desc(keys)
            out = {}
            for key in keys:
                replicas = found.get(key, [])
                if not replicas:
                    # The lookup leaves out a key with no value, but also one it failed to look up, even with the
                    # master's heartbeat healthy. Only a key Mooncake says doesn't exist is Missing; that check is one
                    # more round trip, on a miss only.
                    exists = self._client.is_exist(key)
                    if exists == 0:
                        raise Missing(key)
                    if self._client.health_check() != 0:
                        raise StoreUnreachable(f"{key}: Mooncake master is unreachable")
                    if exists == 1:
                        raise StoreUnavailable(f"{key}: the lookup failed, though the value exists")
                    raise StoreUnavailable(
                        f"{key}: the lookup failed, and checking whether it exists failed ({exists})"
                    )
                if len(replicas) != 1:  # writers store one replica; replicated values are not supported yet
                    raise StoreUnavailable(f"{key}: {len(replicas)} replicas, expected 1")
                (replica,) = replicas
                if not replica.is_memory_replica() or replica.status.name != "COMPLETE":
                    raise Missing(f"{key}: not a complete memory replica ({replica.status.name})")
                d = replica.get_memory_descriptor().buffer_descriptor
                out[key] = _Value(d.size, d.buffer_address if d.transport_endpoint == self.segment else None)
            return out

    def _grow_read_buffer(self, nbytes: int) -> None:
        """Make the read buffer at least nbytes, doubling it, or exactly nbytes when the doubled size cannot be
        registered, so a long run registers a new buffer only a handful of times. When neither registers, a buffer of
        the previous size is registered again, so reads that fit it still need no registration of their own."""
        old_nbytes = self._read_buffer.nbytes
        if nbytes <= old_nbytes:
            return
        if old_nbytes:  # views a caller still holds keep the old buffer alive; it is only unregistered
            rc = self._client.unregister_buffer(self._read_buffer.ctypes.data)
            if rc != 0:  # Mooncake may still hold the registration, so keep the buffer it points at
                raise StoreUnavailable(f"unregistering the {old_nbytes} B read buffer failed: {rc}")
            self._read_buffer = np.empty(0, dtype=np.uint8)
            self.stats.read_buffer_bytes = 0
        try:
            self._register_read_buffer(dict.fromkeys((max(nbytes, 2 * old_nbytes), nbytes)))
        except StoreUnavailable:
            if old_nbytes:
                try:
                    self._register_read_buffer([old_nbytes])
                    logger.warning(f"[media_embedding_reader] read buffer kept at {old_nbytes} B: growing it failed")
                except StoreUnavailable:
                    logger.exception(
                        f"[media_embedding_reader] registering the {old_nbytes} B read buffer again failed; reads from "
                        "other hosts now register a buffer of their own"
                    )
            raise
        logger.info(f"[media_embedding_reader] read buffer is now {self._read_buffer.nbytes} B")

    def _register_read_buffer(self, sizes) -> None:
        """Register a new read buffer of the first of sizes that registers; raises StoreUnavailable with the last
        size's failure, whether Mooncake returned an error code or raised."""
        for size in sizes:
            try:
                buffer = np.empty(size, dtype=np.uint8)
                rc = self._client.register_buffer(buffer.ctypes.data, size)
            except Exception as e:
                error = StoreUnavailable(f"registering a {size} B read buffer raised {e!r}")
                continue
            if rc == 0:
                break
            error = StoreUnavailable(f"registering a {size} B read buffer failed: {rc}")
        else:
            raise error
        self._read_buffer = buffer
        self.stats.read_buffer_bytes = size

    def _read_remote(self, remote: list[tuple[int, str, int, int]], results: list) -> None:
        """Reads the remote requests' ranges in one batched transfer into the read buffer and stores a view of each in
        results. Mooncake rejects empty ranges, so those are not read and come back empty.

        The transfer reads from a snapshot of the keys' locations, one batched lookup at the master; a plain
        get_into_ranges would look each key up again on top of that."""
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
            self._grow_read_buffer(dst)
            keys = list(by_key)
            snapshot = self._client.prepare_get_into_ranges_snapshot(keys)
            got = self._client.get_into_ranges_from_snapshot(
                snapshot,
                [self._read_buffer.ctypes.data],
                [keys],
                [[[d for _, d, _, _ in by_key[k]] for k in keys]],
                [[[o for _, _, o, _ in by_key[k]] for k in keys]],
                [[[n for _, _, _, n in by_key[k]] for k in keys]],
            )[0]
            # One code per range, as requested: a key Mooncake can't read gets its error in every range.
            for key, rcs in zip(keys, got, strict=True):
                for rc, (i, d, offset, length) in zip(rcs, by_key[key], strict=True):
                    if rc == OBJECT_NOT_FOUND:
                        raise Missing(key)
                    if rc != length:
                        raise StoreUnavailable(f"{key}: read {rc} of {length} B at {offset}")
                    results[i] = memoryview(self._read_buffer[d : d + length]).toreadonly()
