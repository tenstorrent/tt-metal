# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reader for the prefill's DFlash 2 tap export (tap_export.py), run as its own process next to the runner.

Attaches to ``<prefix>stage<k>`` once the runner publishes its sidecar, drains one transfer per chunk with
``read_into`` (GIL released), drops the warm-up transfers, bumps the TapGate counter, and keeps each chunk's real
rows in position order: ``[n_taps, pos_end - pos_start, hidden]`` bf16. With ``--dump-dir`` it writes them as
``s<slot>_<start>_<end>.npy`` (uint16 bit patterns) plus ``layers.json``; ``--dump-spec`` (JSON {slot: length})
limits the dump to those requests. Logs one line per transfer and a rate summary every ``--log-every``.

With ``--sequence-log`` (the producer's ``PREFILL_PRODUCER_SEQUENCE_LOG``) every frame sent carries the training
sequence its request prefills (``seq_id``, ``seq_len``): a slot runs one request at a time, so a stage's k-th chunk at
position 0 on a slot starts the slot's k-th logged request. Frames of the producer's warm-up chunks carry ``NO_SEQ``.

    python -m models.demos.deepseek_v3_d_p.tt.dflash_prefill.tap_reader --service-id dflash_taps_stage0 --dump-dir D
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import struct
import threading
import time
import zlib

import numpy as np

from models.demos.common.prefill.chunk_layout import rotated_chunk_positions


def _wait_for(path: str, timeout_s: float) -> None:
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"[tap-reader] {path} did not appear in {timeout_s:.0f} s")
        time.sleep(0.5)


class TapStream:
    def __init__(self, service_id: str, timeout_s: float):
        import ttnn

        self.sidecar_path = f"/dev/shm/{service_id}.json"
        _wait_for(self.sidecar_path, timeout_s)
        with open(self.sidecar_path) as f:
            self.info = json.load(f)
        self.layers = self.info["layers"]
        self.chunk = self.info["chunk_size"]
        self.hidden = self.info["hidden_size"]
        self.sp = self.info["sp"]
        self.tp = self.info["tp"]
        ax = self.info["sp_axis"]
        local = self.info.get("local_coords")
        # The SP row-chips and TP column-chips this host's shards cover (all of them unless the stage's mesh is
        # shared with another host, whose reader gets the rest).
        self.sp_chips = sorted({c[ax] for c in local}) if local else list(range(self.sp))
        self.tp_chips = sorted({c[1 - ax] for c in local}) if local else list(range(self.tp))
        self.full = len(self.sp_chips) == self.sp and len(self.tp_chips) == self.tp
        hp = self.hidden // self.tp
        self.hidden_cols = np.concatenate([np.arange(t * hp, (t + 1) * hp) for t in self.tp_chips])
        self.svc = ttnn.D2HStreamService.connect(service_id, timeout_ms=int(timeout_s * 1000))
        n = len(self.layers)
        expected = n * self.chunk * self.hidden * 2
        assert self.svc.payload_size_bytes() == expected, (self.svc.payload_size_bytes(), expected)
        self.payload = np.empty(expected, dtype=np.uint8)
        self.meta = np.empty(self.svc.metadata_size_bytes(), dtype=np.uint8)
        done_path = self.info["done_path"]
        tmp = done_path + ".tmp"
        self.done = np.memmap(tmp, dtype=np.int64, mode="w+", shape=(1,))
        self.done[0] = 0
        self.done.flush()
        os.replace(tmp, done_path)
        self.drained = 0
        self._pos_cache = {}

    def read(self):
        """Drain one transfer; returns (slot, start, end) and the raw [n, chunk, hidden] uint16 view."""
        self.svc.read_into(self.payload, self.meta)
        self.drained += 1
        self.done[0] = self.drained
        slot, start, end = (int(v) for v in self.meta.view(np.uint32)[:3])
        return (slot, start, end), self.payload.view(np.uint16).reshape(len(self.layers), self.chunk, self.hidden)

    def real_rows(self, taps: np.ndarray, start: int, end: int):
        """This host's real rows of one chunk in position order: (positions, [n_taps, k, hidden_cols]). With every chip
        local, positions are start..end-1 and the hidden is whole."""
        if start not in self._pos_cache:
            pos = np.asarray(rotated_chunk_positions(start, self.sp, self.chunk // self.sp))  # [sp, chunk_local]
            self._pos_cache[start] = pos
        pos = self._pos_cache[start]
        cl = self.chunk // self.sp
        rows = np.concatenate([np.arange(c * cl, (c + 1) * cl) for c in self.sp_chips])
        p = pos.reshape(-1)[rows]
        keep = rows[p < end]
        order = keep[np.argsort(pos.reshape(-1)[keep], kind="stable")]
        positions = pos.reshape(-1)[order]
        if self.full:
            assert np.array_equal(positions, np.arange(start, end)), f"chunk [{start}, {end}) rows are not contiguous"
            return positions, taps[:, order]
        return positions, taps[:, order][:, :, self.hidden_cols]


# One frame per chunk and stage: header, optional uint32 positions + uint32 hidden_cols (when partial host),
# then the real rows [n_taps, rows, hidden_cols] bf16 bits.
FRAME = struct.Struct(
    "<4sIIIIIIIIIQIQI"
)  # magic, stage, slot, pos_start, pos_end, n_taps, rows, hidden_cols, pos_bytes, col_bytes, nbytes, crc32, seq_id, seq_len
FRAME_MAGIC = b"DFT3"
NO_SEQ = (1 << 64) - 1  # seq_id of a frame that belongs to no training sequence (no --sequence-log, or a warm-up chunk)


class SequenceLog:
    """The producer's request log, read as it grows: one JSON line per request it starts, in start order,
    ``{"slot", "req", "seq_id", "length"}`` (``seq_id`` null for its warm-up chunks). Shared by the stage threads."""

    def __init__(self, path: str, timeout_s: float):
        self.path, self.timeout_s = path, timeout_s
        self.by_slot = collections.defaultdict(list)
        self.offset, self.partial = 0, b""
        self.lock = threading.Lock()

    def _poll(self) -> None:
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except FileNotFoundError:
            return
        self.offset += len(data)
        *lines, self.partial = (self.partial + data).split(b"\n")
        for line in lines:
            if line.strip():
                r = json.loads(line)
                self.by_slot[int(r["slot"])].append(r)

    def get(self, slot: int, k: int) -> dict:
        """The k-th request started on ``slot``; waits for the producer to log it."""
        t0 = time.time()
        while True:
            with self.lock:
                if k >= len(self.by_slot[slot]):
                    self._poll()
                if k < len(self.by_slot[slot]):
                    return self.by_slot[slot][k]
            if time.time() - t0 > self.timeout_s:
                raise TimeoutError(
                    f"[tap-reader] {self.path} has no request {k} on slot {slot} after {self.timeout_s:.0f} s"
                )
            time.sleep(0.02)


class RequestStamper:
    """One stage's view of the request log: which training sequence each of its chunks belongs to."""

    def __init__(self, seqlog: SequenceLog, name: str):
        self.seqlog, self.name = seqlog, name
        self.started = collections.Counter()  # slot -> requests started on it (chunks at position 0)
        self.current = {}  # slot -> its request's log entry

    def stamp(self, slot: int, start: int, end: int) -> tuple:
        """(seq_id, seq_len) of the chunk ``[start, end)`` on ``slot``; a chunk at position 0 starts the slot's next
        logged request."""
        if start == 0:
            self.current[slot] = self.seqlog.get(slot, self.started[slot])
            self.started[slot] += 1
        r = self.current.get(slot)
        if r is None:
            raise RuntimeError(
                f"[tap-reader] {self.name}: slot {slot} chunk [{start}, {end}) continues no logged request"
            )
        seq_len = int(r["length"])
        if end > seq_len:
            raise RuntimeError(
                f"[tap-reader] {self.name}: slot {slot} chunk [{start}, {end}) past its request's {seq_len} tokens ({r})"
            )
        return (NO_SEQ if r["seq_id"] is None else int(r["seq_id"])), seq_len


class TapSender:
    """TCP sender of one stage's frames to the drafter host (tap_receiver.py)."""

    def __init__(self, dest: str, stage: int, checksum: bool):
        host, port = dest.rsplit(":", 1)
        self.stage = stage
        self.checksum = checksum
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection((host, int(port)), timeout=600)
                break
            except OSError:
                if time.time() - t0 > 1800:
                    raise
                time.sleep(1)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 << 20)
        self.send_s = 0.0
        self.crc_s = 0.0
        self.bytes = 0

    def send(
        self,
        slot: int,
        start: int,
        end: int,
        rows: np.ndarray,
        positions: np.ndarray | None = None,
        hidden_cols: np.ndarray | None = None,
        seq_id: int = NO_SEQ,
        seq_len: int = 0,
    ) -> None:
        rows = np.ascontiguousarray(rows)
        buf = memoryview(rows).cast("B") if rows.size > 0 else memoryview(b"")
        if positions is not None and positions.size > 0:
            pos_buf = memoryview(np.ascontiguousarray(positions, dtype=np.uint32)).cast("B")
        else:
            pos_buf = memoryview(b"")
        if hidden_cols is not None and hidden_cols.size > 0:
            col_buf = memoryview(np.ascontiguousarray(hidden_cols, dtype=np.uint32)).cast("B")
        else:
            col_buf = memoryview(b"")
        t0 = time.perf_counter()
        if self.checksum:
            crc = zlib.crc32(pos_buf)
            crc = zlib.crc32(col_buf, crc)
            crc = zlib.crc32(buf, crc)
        else:
            crc = 0
        t1 = time.perf_counter()
        hdr = FRAME.pack(
            FRAME_MAGIC,
            self.stage,
            slot,
            start,
            end,
            rows.shape[0],
            rows.shape[1],
            rows.shape[2],
            len(pos_buf),
            len(col_buf),
            buf.nbytes,
            crc,
            seq_id,
            seq_len,
        )
        self.sock.sendall(hdr)
        if pos_buf:
            self.sock.sendall(pos_buf)
        if col_buf:
            self.sock.sendall(col_buf)
        self.sock.sendall(buf)
        t2 = time.perf_counter()
        self.crc_s += t1 - t0
        self.send_s += t2 - t1
        self.bytes += FRAME.size + len(pos_buf) + len(col_buf) + buf.nbytes


def drain(sid: str, a, spec, seqlog: SequenceLog | None = None) -> None:
    s = TapStream(sid, a.timeout_s)
    warm = s.info["warmup_transfers"]
    dump_dir = os.path.join(a.dump_dir, sid) if a.dump_dir and "," in a.service_id else a.dump_dir
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        with open(os.path.join(dump_dir, "layers.json"), "w") as f:
            json.dump(s.info, f)
    print(f"[tap-reader] attached {sid}: {s.info}; covers SP chips {s.sp_chips} TP chips {s.tp_chips}", flush=True)
    dumped = set()
    n = 0
    t_first = None
    real_tokens = 0
    sender = TapSender(a.send_to, int(sid.rsplit("stage", 1)[-1]), a.checksum) if a.send_to else None
    stamper = RequestStamper(seqlog, sid) if seqlog is not None else None
    cpu0 = os.times()
    while True:
        t0 = time.perf_counter()
        (slot, start, end), taps = s.read()
        t1 = time.perf_counter()
        if s.drained <= warm:
            print(
                f"[tap-reader] {sid} dropped warm-up transfer {s.drained}/{warm} ({slot}, {start}, {end})", flush=True
            )
            continue
        n += 1
        t_first = t_first or t0
        real_tokens += max(0, end - start)
        seq_id, seq_len = stamper.stamp(slot, start, end) if stamper is not None else (NO_SEQ, 0)
        if dump_dir and (spec is None or (slot in spec and end <= spec[slot])) and (slot, start, end) not in dumped:
            positions, rows = s.real_rows(taps, start, end)
            if s.full:
                np.save(os.path.join(dump_dir, f"s{slot}_{start}_{end}.npy"), rows)
            else:
                np.savez(
                    os.path.join(dump_dir, f"s{slot}_{start}_{end}.npz"),
                    taps=rows,
                    positions=positions,
                    hidden_cols=s.hidden_cols,
                )
            dumped.add((slot, start, end))
        if sender is not None:
            positions, rows = s.real_rows(taps, start, end)
            if s.full:
                sender.send(slot, start, end, rows, seq_id=seq_id, seq_len=seq_len)
            else:
                sender.send(
                    slot,
                    start,
                    end,
                    rows,
                    positions=positions,
                    hidden_cols=s.hidden_cols,
                    seq_id=seq_id,
                    seq_len=seq_len,
                )
        t2 = time.perf_counter()
        print(
            f"[tap-reader] {sid} transfer {n}: slot {slot} [{start}, {end}) read {(t1 - t0) * 1e3:.1f} ms "
            f"({s.payload.nbytes / max(t1 - t0, 1e-9) / 1e9:.2f} GB/s) post {(t2 - t1) * 1e3:.1f} ms",
            flush=True,
        )
        if n % a.log_every == 0:
            wall = t2 - t_first
            print(
                f"[tap-reader] {sid} SUMMARY {n} transfers, {n * s.payload.nbytes / 1e9:.2f} GB in {wall:.1f} s wall "
                f"({n * s.payload.nbytes / wall / 1e9:.2f} GB/s avg incl. waits); {real_tokens} real tokens "
                f"({real_tokens * len(s.layers) * s.hidden * 2 / wall / 1e9:.3f} GB/s real-row payload)",
                flush=True,
            )
            c = os.times()
            cpu = (c.user - cpu0.user) + (c.system - cpu0.system)
            print(
                f"[tap-reader] {sid} CPU {cpu:.1f} s = {100 * cpu / wall:.0f}% of one core (process, all threads)"
                + (
                    f"; sent {sender.bytes / 1e9:.2f} GB, sendall {sender.send_s:.1f} s, crc {sender.crc_s:.1f} s, "
                    f"{sender.bytes / wall / 1e9:.3f} GB/s over wall"
                    if sender is not None
                    else ""
                ),
                flush=True,
            )
        if a.max_transfers and n >= a.max_transfers:
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--service-id", default="dflash_taps_stage0", help="one or more (comma-separated) local services")
    ap.add_argument("--dump-dir", default="")
    ap.add_argument("--dump-spec", default="", help="JSON {slot: total length}: dump only these requests")
    ap.add_argument("--timeout-s", type=float, default=3600)
    ap.add_argument("--max-transfers", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--send-to", default="", help="host:port of tap_receiver.py: send every chunk's real rows there")
    ap.add_argument("--checksum", action="store_true", help="crc32 each frame's payload for the receiver to check")
    ap.add_argument(
        "--sequence-log",
        default="",
        help="the producer's PREFILL_PRODUCER_SEQUENCE_LOG: stamp each frame with its request's training sequence",
    )
    a = ap.parse_args()
    spec = {int(k): int(v) for k, v in json.load(open(a.dump_spec)).items()} if a.dump_spec else None
    sids = [x for x in a.service_id.split(",") if x]
    # One thread per stage service on this host (read_into releases the GIL): one forwarder per host.
    seqlog = SequenceLog(a.sequence_log, a.timeout_s) if a.sequence_log else None
    threads = [threading.Thread(target=drain, args=(sid, a, spec, seqlog), name=sid) for sid in sids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
