# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What the prefill runner reused, per chunk, for the tt-d-gen prefill worker (tt-blaze G53F-0331). Opt-in:
``GLM53F_REUSE_REPORT=1`` (needs ``GLM53F_PREFIX_REUSE=1`` to report anything but zeros).

Why. With prefill-side prefix reuse (G53F-0311) the runner skips the chunks its device still holds and restores the ones
its host store holds; the engine does not know. The decode node reports ``usage.prompt_tokens_details.cached_tokens``
from the prefill node's SourceMeta (the source's cache hit), which the prefill worker can only fill in if the runner
tells it. The layer-ack channel is a bare counter, so this is a side channel: a small file in /dev/shm that the
runner writes and the prefill worker maps read-only (tt-d-gen ``engine/runtime/runner_reuse_report.hpp``, which holds
the same layout).

Layout (little-endian; the C++ reader static_asserts the same offsets):

* header, 64 bytes: ``u64 magic`` (``b"TTPRRU01"``), ``u32 version`` (1), ``u32 n_records``, ``u32 record_bytes`` (32),
  ``u32 pid``, ``u64 last_seq`` (the newest complete record, 0 = none), 32 reserved bytes;
* ``n_records`` records of 32 bytes at ``64 + (seq % n_records) * 32``: ``u64 seq`` (written LAST; 0 = empty),
  ``u32 slot_word`` (the chunk header's word as received, flags included), ``u32 start``, ``u32 end``,
  ``u32 reused`` (the prompt prefix [0, reused) no chunk of this prompt computed, so far: retained on the device or
  restored from the host store, minus any silent rebuild of the KDA carries), ``u32 restored`` (of ``reused``,
  restored from the host store), ``u32 kind`` (0 computed, 1 retained, 2 restored, 3 empty).

One record per chunk the runner takes off the socket, in order, written BEFORE that chunk's layer acks are pushed, so
the worker -- which reads a chunk's record only after all of its acks -- always finds it complete. ``seq`` counts the
runner's chunks from 1; the worker follows it chunk by chunk (it knows the order, not the runner's count) and matches
each record against the chunk's (slot, start, end). The file is created under a temporary name and renamed into
place, so a reader never maps a half-written header; a restarted runner publishes a new file (new inode).
"""

from __future__ import annotations

import mmap
import os
import struct

MAGIC = struct.unpack("<Q", b"TTPRRU01")[0]
VERSION = 1
HEADER_BYTES = 64
RECORD_BYTES = 32
DEFAULT_RECORDS = 64

KIND_COMPUTED, KIND_RETAINED, KIND_RESTORED, KIND_EMPTY = 0, 1, 2, 3
KINDS = {"computed": KIND_COMPUTED, "retained": KIND_RETAINED, "restored": KIND_RESTORED, "empty": KIND_EMPTY}

_HEADER = struct.Struct("<QIIIIQ")  # magic, version, n_records, record_bytes, pid, last_seq (32 bytes)
_LAST_SEQ_OFFSET = 24
_FIELDS = struct.Struct("<6I")  # slot_word, start, end, reused, restored, kind (at record + 8)
_SEQ = struct.Struct("<Q")


def enabled() -> bool:
    return os.environ.get("GLM53F_REUSE_REPORT", "0") == "1"


def report_path(service_id: str) -> str:
    """The file the prefill worker maps: tt-d-gen ``device.prefill.runner_reuse_report`` derives the same name from
    ``service_id`` (beside the layer-ack channel ``/tt_prefill_layer_acks_<service_id>``)."""
    return f"/dev/shm/tt_prefill_reuse_{service_id}"


class ReuseReport:
    def __init__(self, path: str, n_records: int = DEFAULT_RECORDS):
        assert n_records > 0
        self.path = path
        self.n = int(n_records)
        self.seq = 0
        size = HEADER_BYTES + self.n * RECORD_BYTES
        tmp = f"{path}.{os.getpid()}.tmp"
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(fd, size)
            self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        _HEADER.pack_into(self.mm, 0, MAGIC, VERSION, self.n, RECORD_BYTES, os.getpid(), 0)
        os.replace(tmp, path)  # atomic: a reader sees no file or a complete header

    def write(self, slot_word: int, start: int, end: int, reused: int, restored: int, kind: int) -> int:
        """One chunk's record; call it before the chunk's acks go out. Returns its seq."""
        self.seq += 1
        off = HEADER_BYTES + (self.seq % self.n) * RECORD_BYTES
        _SEQ.pack_into(self.mm, off, 0)  # invalidate the slot first: a reader racing a wrap sees a mismatch, not a mix
        _FIELDS.pack_into(
            self.mm,
            off + 8,
            int(slot_word) & 0xFFFFFFFF,
            int(start),
            int(end),
            int(reused),
            int(restored),
            int(kind),
        )
        _SEQ.pack_into(self.mm, off, self.seq)  # publish
        _SEQ.pack_into(self.mm, _LAST_SEQ_OFFSET, self.seq)
        return self.seq

    def read(self, seq: int):
        """(seq, slot_word, start, end, reused, restored, kind) of the record at ``seq``'s slot (tests, diagnostics)."""
        off = HEADER_BYTES + (seq % self.n) * RECORD_BYTES
        return (_SEQ.unpack_from(self.mm, off)[0],) + _FIELDS.unpack_from(self.mm, off + 8)

    def close(self, unlink: bool = False) -> None:
        self.mm.close()
        if unlink:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass


__all__ = ["ReuseReport", "report_path", "enabled", "KINDS", "MAGIC", "VERSION", "HEADER_BYTES", "RECORD_BYTES"]
