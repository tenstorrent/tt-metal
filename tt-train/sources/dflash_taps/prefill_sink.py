"""The trainer's ring writer fed by the GLM-5.3 prefill's tap stream (``dflash_prefill``). Pure numpy.

The prefill sends one frame per (stage, chunk) (``frames.py``): ``[n_taps of that stage, end - start, hidden]`` bf16
bits of one request (``slot``) at positions ``[start, end)``. This sidecar receives the frames into a /dev/shm ring
(``frames.Ring``, one ``frames.serve`` thread per connection), and
assembles them into whole sequences and publishes them into the trainer's ``ShmTapRing`` (layout "device"), ``--seqs``
sequences per micro-batch, in the order the sequences complete. It is the ring's writer, as ``receiver.py`` and
``bridge.py sink`` are otherwise; the trainer (``TapIngest``) creates the ring.

Several prefill instances can feed one trainer: each sends to its own port (``--ports``), and the port names the sender,
so requests are keyed by (sender, slot) and the instances' slot numbers never mix. Every sender's stages each open
their own connection.

Per frame: the payload's crc32 is checked when the sender set one (in the connection's receive thread, so streams are
checked in parallel); its shape must match its stage (``--stage-taps``), the full hidden (whole-host frames only) and
``rows == end - start``; each stage's chunks of a request must arrive in order and end at ``--seq-len``. The first
``--skip-per-stage`` frames of every (sender, stage) are the prefill's warm-up chunks and are dropped (logged). Each
request's taps are staged in a host buffer (``[taps, context, hidden]``, a pool of ``--pool``), then scattered into
its micro-batch's ring slot: replica ``r``'s TP device ``d`` gets columns ``[d h, (d+1) h)``; rows past ``--seq-len``
are zero. Tokens are synthetic (the frames carry none). A slot the trainer still holds blocks the consumer, so the TCP
senders (and the prefills behind them) wait: back-pressure, logged as ``trainer_wait_s``; ``rx_lag_s`` is receive
threads waiting for a free frame slot (the consumer falling behind).

    python -m dflash_taps.prefill_sink --ring /dev/shm/dflash_taps_ring --context 1024 --seq-len 1024 --mbs 160 \\
        [--ports 29600,29601]

Training (``--order``, with ``--run``): the prefills prefill the trainer's sequences (``dflash_taps.schedule
--shards``, the producer's ``PREFILL_PRODUCER_SEQUENCES``) and every frame names its sequence (``seq_id``,
``seq_len``; the producer's sequence log). Each sequence is as long as its frames say (at most ``--context``),
frames of no sequence (the producers' warm-up chunks) are dropped instead of ``--skip-per-stage``, and micro-batches
are published in ``--order`` (the trainer's consumption order, ``order.json``), ``--seqs`` at a time, with
``dataset_index`` = ``seq_ids`` = the sequences' ids, ``valid_rows`` = their lengths and their tokens
(``<run>/generations/<seq_id>.npy``). Sequences finish out of order (two prefills, many slots each): a frame that
starts a sequence more than ``--reorder-window`` places past the next one to publish is held back in its connection's
receive thread, so a sender that runs ahead waits (TCP back-pressure) while the others catch up, and the staging
buffers stay bounded by the window. Holding a frame stalls its whole stream, which interleaves all of that prefill's
slots, so nothing the next micro-batches need may be behind it: a stage's stream is never held while it still owes
chunks of one of its admitted sequences inside the window (they may follow in the stream). A stage's stream owes a
sequence only until its own chunks of it are in, not until the other stages' are, or a stage that runs ahead would
never be held and would take every staging buffer. The window covers a
micro-batch plus the requests a prefill can start before its oldest one sends its first chunk
(``--reorder-window > --seqs + senders x --prefill-slots``). Then the sink cannot deadlock.

"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import signal
import socket
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .frames import CANCELLED, NO_SEQ, Ring, serve
from .shm_ring import ShmTapRing


class _Seq:
    def __init__(self, buf: np.ndarray, key, stages: int, length: int, seq_id=None):
        self.buf, self.key = buf, key  # key: (sender, slot)
        self.length, self.seq_id = length, seq_id
        self.pos = [0] * stages
        self.crcs = []  # (stage, start, crc32) of its frames: the sequence's fingerprint
        self.t0 = time.perf_counter()


class _SenderRing:
    """``frames.Ring`` as one connection's ``serve`` sees it: ``publish`` crc-checks the frame in this receive
    thread and tags its header with (sender, crc verdict, receive time)."""

    def __init__(self, ring, sender: int, stats: dict, lock: threading.Lock):
        self._ring, self._sender, self._stats, self._lock = ring, sender, stats, lock
        self.assembler = None  # set once the trainer's ring is attached

    def __getattr__(self, name):
        return getattr(self._ring, name)

    def admit(self, hdr) -> None:
        if self.assembler is not None:
            self.assembler.admit(self._sender, hdr)

    def publish(self, k: int, hdr) -> None:
        n = hdr[8] + hdr[9] + hdr[10]
        ok = None if not hdr[11] else zlib.crc32(self._ring.view(k, n)) == hdr[11]
        with self._lock:
            s = self._stats["senders"].setdefault(str(self._sender), {"frames": 0, "bytes": 0, "t_first": None})
            s["frames"] += 1
            s["bytes"] += n
            s["t_first"] = s["t_first"] or time.perf_counter()
            s["t_last"] = time.perf_counter()
        self._ring.publish(k, tuple(hdr) + (self._sender, ok))


class Assembler:
    """Frames in, micro-batches out. ``frame`` is called by one consumer thread, in receive order; each group of
    ``--seqs`` completed sequences goes to the publisher thread, which waits for its ring slot, scatters it there and
    publishes it, so assembling the next sequences overlaps placing the last ones."""

    def __init__(self, out: ShmTapRing, a, stats: dict):
        self.out, self.a, self.stats = out, a, stats
        self.stage_taps = [int(x) for x in a.stage_taps.split(",")]
        self.tap_off = np.concatenate([[0], np.cumsum(self.stage_taps)]).astype(int)
        self.T = int(self.tap_off[-1])
        if self.T != a.taps:
            raise ValueError(f"--stage-taps {a.stage_taps} sum to {self.T}, the ring has {a.taps} taps")
        self.L, self.C, self.H = a.seq_len, a.context, a.hidden
        if self.L > self.C:
            raise ValueError(f"--seq-len {self.L} > --context {self.C}")
        self.per, self.h = a.seqs // a.dp, a.hidden // a.tp
        self.skipped = collections.Counter()  # (sender, stage) -> warm-up frames dropped
        self.open = collections.defaultdict(list)  # (sender, slot) -> its sequences in arrival order
        self.ready = []
        self.free: queue.Queue = queue.Queue()
        self.n_bufs = 0
        self.pubq: queue.Queue = queue.Queue(maxsize=2)
        self.queued = 0  # micro-batches handed to the publisher
        self.error = None  # the publisher's failure, raised by the consumer
        self.mb = 0
        self.seq_count = 0
        self.tokens = np.random.default_rng(a.token_seed).integers(0, a.vocab, (a.seqs, self.C)).astype(np.int32)
        # Training (--order): publish in the trainer's order. pending[id]: its unpublished places in the order;
        # done[id]: its finished sequences awaiting their turn; nxt: the next place to publish.
        self.order = None
        if a.order:
            self.order = [int(x) for x in json.load(open(a.order))]
            if len(self.order) % a.seqs:
                raise ValueError(f"--order has {len(self.order)} sequences, not a multiple of --seqs {a.seqs}")
            self.pending = collections.defaultdict(collections.deque)
            for i, sid in enumerate(self.order):
                self.pending[sid].append(i)
            self.done = collections.defaultdict(collections.deque)
            self.nxt = 0
            self.gate = threading.Condition()
            self.admit_wait_s = 0.0
            # Admitted, unfinished sequences per sender, by place (in stream order: set by the receive threads).
            self.inflight = collections.defaultdict(collections.Counter)
            self.inflight_place = collections.defaultdict(collections.deque)  # (sender, seq_id) -> their places
            # Sender i prefills order[i::senders] in order (schedule.build_shards), so the k-th start of a sequence
            # on one of its stage streams is that sequence's k-th place in its slice (a sequence recurs each epoch).
            senders = len([p for p in a.ports.split(",") if p]) or 1
            self.shard_places = collections.defaultdict(list)  # (sender, seq_id) -> its places in the sender's slice
            for i, sid in enumerate(self.order):
                self.shard_places[(i % senders, sid)].append(i)
            self.starts = collections.Counter()  # (sender, stage, seq_id) -> starts admitted
        self.pool = ThreadPoolExecutor(a.threads)
        self.crc_slots = {int(x) for x in a.crc_slots.split(",") if x != ""}
        self.crc_done = set()
        self.fingerprints = collections.Counter()
        self.seq_latency = []
        self.busy_s = 0.0  # consumer time spent on frames (its idle time is the rest)
        self.pool_wait_s = 0.0  # consumer waiting for a staging buffer the publisher still holds
        self.handoff_wait_s = 0.0  # consumer waiting to hand a micro-batch to the publisher
        threading.Thread(target=self._publisher, daemon=True).start()

    # --- staging buffers --------------------------------------------------------------------------------------
    def _buf(self) -> np.ndarray:
        try:
            return self.free.get_nowait()
        except queue.Empty:
            pass
        if self.n_bufs < self.a.pool:
            self.n_bufs += 1
            buf = np.empty((self.T, self.C, self.H), np.uint16)
            list(self.pool.map(lambda t: buf[t].fill(0), range(self.T)))  # fault its pages in now, in parallel
            return buf
        t0 = time.perf_counter()
        try:
            buf = self.free.get(timeout=self.a.timeout_s)
        except queue.Empty:
            raise RuntimeError(
                f"all {self.a.pool} staging buffers held for {self.a.timeout_s:.0f} s "
                f"({sum(len(v) for v in self.open.values())} open requests): raise --pool above the prefills' "
                f"concurrent requests + 3 x --seqs"
            ) from None
        self.pool_wait_s += time.perf_counter() - t0
        return buf

    def _skip(self, why: str, sender: int, hdr) -> None:
        self.stats["orphans"] += 1
        print(
            f"[prefill-sink] drop frame sender {sender} stage {hdr[1]} slot {hdr[2]} [{hdr[3]}, {hdr[4]}): {why}",
            flush=True,
        )

    # --- training order ---------------------------------------------------------------------------------------
    def admit(self, sender: int, hdr) -> None:
        """Called by a sender's receive thread before it takes the frame: hold back a frame that starts a sequence
        more than --reorder-window places past the next one to publish, unless this sender still owes a sequence
        inside the window (the module doc)."""
        seq_id, start = hdr[12], hdr[3]
        if self.order is None or seq_id == NO_SEQ or start != 0:
            return
        t0 = time.perf_counter()
        with self.gate:
            k = self.starts[(sender, hdr[1], seq_id)]
            places = self.shard_places.get((sender, seq_id), [])
            if k >= len(places):
                return  # not (or no longer) this sender's to prefill: frame() reports it
            place = places[k]
            self.starts[(sender, hdr[1], seq_id)] += 1
            while True:
                limit = self.nxt + self.a.reorder_window
                owed = any(p < limit and c > 0 for p, c in self.inflight[(sender, hdr[1])].items())
                if place < limit or owed:
                    break
                if not self.gate.wait(timeout=self.a.timeout_s):
                    raise TimeoutError(f"sequence {seq_id} held back {self.a.timeout_s:.0f} s (next place {self.nxt})")
            self.inflight[(sender, hdr[1])][place] += 1
            self.inflight_place[(sender, hdr[1], seq_id)].append(place)
        self.admit_wait_s += time.perf_counter() - t0

    def _stage_done(self, sender: int, stage: int, seq_id: int) -> None:
        """A stage's stream sent its last chunk of a sequence: it no longer owes that sequence."""
        with self.gate:
            q = self.inflight_place.get((sender, stage, seq_id))
            if q:
                p = q.popleft()
                self.inflight[(sender, stage)][p] -= 1
                if not self.inflight[(sender, stage)][p]:
                    del self.inflight[(sender, stage)][p]
            self.gate.notify_all()

    def _handoff(self, group) -> None:
        t1 = time.perf_counter()
        self.pubq.put(group)  # blocks while the publisher waits on the trainer: back-pressure
        self.handoff_wait_s += time.perf_counter() - t1
        self.queued += 1

    def _finished(self, seq) -> None:
        if self.order is None:
            self.ready.append(seq)
            if len(self.ready) == self.a.seqs:
                group, self.ready = self.ready, []
                self._handoff(group)
            return
        self.done[seq.seq_id].append(seq)
        while self.nxt < len(self.order):
            ids = self.order[self.nxt : self.nxt + self.a.seqs]
            if not all(self.done.get(i) for i in ids):
                break
            group = [self.done[i].popleft() for i in ids]
            with self.gate:
                for i in ids:
                    self.pending[i].popleft()
                self.nxt += self.a.seqs
                self.gate.notify_all()
            self._handoff(group)

    # --- frames -----------------------------------------------------------------------------------------------
    def frame(self, hdr, view: memoryview) -> None:
        _, stage, slot, start, end, n_taps, rows, cols, pos_b, col_b, nbytes, crc, seq_id, seq_len, sender, crc_ok = hdr
        st = self.stats
        sk = f"{sender}/{stage}"
        st["stage_frames"][sk] = st["stage_frames"].get(sk, 0) + 1
        if crc_ok is False:
            st["crc_bad"] += 1
            raise RuntimeError(f"crc mismatch: sender {sender} stage {stage} slot {slot} [{start}, {end})")
        if crc_ok:
            st["crc_ok"] += 1
        if stage >= len(self.stage_taps):
            raise ValueError(f"frame from stage {stage}; --stage-taps {self.a.stage_taps} has {len(self.stage_taps)}")
        if self.order is not None and seq_id == NO_SEQ:  # a producer warm-up chunk
            self.skipped[(sender, stage)] += 1
            return
        if self.order is None and self.skipped[(sender, stage)] < self.a.skip_per_stage:
            self.skipped[(sender, stage)] += 1
            print(
                f"[prefill-sink] warm-up frame {self.skipped[(sender, stage)]}/{self.a.skip_per_stage} of sender "
                f"{sender} stage {stage} dropped: slot {slot} [{start}, {end})",
                flush=True,
            )
            return
        if pos_b or col_b:
            raise NotImplementedError("partial-host frames (positions / hidden columns): one sender per stage only")
        if (
            n_taps != self.stage_taps[stage]
            or cols != self.H
            or rows != end - start
            or nbytes != n_taps * rows * cols * 2
        ):
            st["shape_bad"] += 1
            raise ValueError(
                f"sender {sender} stage {stage} slot {slot} [{start}, {end}): frame [{n_taps}, {rows}, {cols}] "
                f"({nbytes} B), expected [{self.stage_taps[stage]}, {end - start}, {self.H}]"
            )
        L = self.L
        if self.order is not None:
            L = seq_len
            if not 0 < L <= self.C:
                raise ValueError(f"sender {sender} slot {slot}: sequence {seq_id} of {L} rows, --context {self.C}")
            if not self.pending.get(seq_id):
                raise RuntimeError(f"sender {sender} slot {slot}: sequence {seq_id} is not (or no longer) scheduled")
        if end > L or start >= end:
            return self._skip(f"outside the expected request [0, {L})", sender, hdr)
        key = (sender, slot)
        seq = next((s for s in self.open[key] if s.pos[stage] < s.length), None)
        if seq is None:
            if start != 0:
                return self._skip("continues no open request", sender, hdr)
            seq = _Seq(self._buf(), key, len(self.stage_taps), L, None if self.order is None else seq_id)
            self.open[key].append(seq)
        if self.order is not None and (seq.seq_id != seq_id or seq.length != L):
            raise RuntimeError(
                f"sender {sender} stage {stage} slot {slot} [{start}, {end}): sequence {seq_id} ({L} rows) in the middle "
                f"of sequence {seq.seq_id} ({seq.length} rows)"
            )
        if start != seq.pos[stage]:
            raise RuntimeError(
                f"sender {sender} stage {stage} slot {slot}: chunk [{start}, {end}) after [.., {seq.pos[stage]}) "
                f"(out of order or lost)"
            )
        src = np.frombuffer(view, np.uint16).reshape(n_taps, rows, cols)
        t0 = self.tap_off[stage]
        blk = self.a.copy_rows
        jobs = [(t, r) for t in range(n_taps) for r in range(0, rows, blk)]
        list(
            self.pool.map(
                lambda j: np.copyto(
                    seq.buf[t0 + j[0], start + j[1] : start + min(j[1] + blk, rows)], src[j[0], j[1] : j[1] + blk]
                ),
                jobs,
            )
        )
        seq.pos[stage] = end
        seq.crcs.append((stage, start, crc))
        if self.order is not None and end == seq.length:
            self._stage_done(sender, stage, seq_id)
        if all(p == seq.length for p in seq.pos):
            self.open[key].remove(seq)
            self._finished(seq)

    def _publisher(self) -> None:
        while True:
            group = self.pubq.get()
            if group is None:
                return
            try:
                self._publish(group)
            except BaseException as e:  # noqa: BLE001  (raised by the consumer)
                self.error = e
                return

    # --- micro-batches ----------------------------------------------------------------------------------------
    def _publish(self, ready) -> None:
        mb, out, st = self.mb, self.out, self.stats
        t0 = time.perf_counter()
        while not out.can_fill(mb):  # the trainer still holds this slot's previous micro-batch
            time.sleep(0.0005)
        st["trainer_wait_s"] += time.perf_counter() - t0
        t1 = time.perf_counter()
        view = out.taps[out.slot(mb)].reshape(self.a.dp, self.a.tp, self.per, self.T, self.C, self.h)
        h = self.h

        def place(job):
            i, d = job
            r, j = divmod(i, self.per)
            L = ready[i].length
            np.copyto(view[r, d, j, :, :L], ready[i].buf[:, :L, d * h : (d + 1) * h])
            if L < self.C:
                view[r, d, j, :, L:] = 0

        list(self.pool.map(place, [(i, d) for i in range(self.a.seqs) for d in range(self.a.tp)]))
        for i, s in enumerate(ready):
            sender, slot = s.key
            if slot in self.crc_slots and s.key not in self.crc_done:  # this slot's first request, read back
                self.crc_done.add(s.key)
                r, j = divmod(i, self.per)
                got = np.concatenate([view[r, d, j, :, : s.length] for d in range(self.a.tp)], axis=-1)
                crc = zlib.crc32(np.ascontiguousarray(got))
                st["slot_crc"][f"{sender}:{slot}"] = crc
                if sender == 0:
                    st["slot_crc"][str(slot)] = crc  # the single-sender key
            self.fingerprints[tuple(sorted(s.crcs))] += 1
            self.seq_latency.append(time.perf_counter() - s.t0)
            st["sender_seqs"][str(sender)] = st["sender_seqs"].get(str(sender), 0) + 1
        valid = np.array([s.length for s in ready], np.uint32)
        if self.order is None:
            ids = np.arange(self.seq_count, self.seq_count + self.a.seqs, dtype=np.uint64)
            src = np.array([s.key[0] * 1000 + s.key[1] for s in ready], np.uint64)  # sender * 1000 + prefill slot
            out.publish(mb, ids, src, valid, self.tokens)
        else:
            ids = np.array([s.seq_id for s in ready], np.uint64)
            tokens = np.zeros((self.a.seqs, self.C), np.int32)
            for i, s in enumerate(ready):
                t = np.load(self.a.run / "generations" / f"{s.seq_id}.npy")[: self.C]
                if len(t) != s.length:
                    raise RuntimeError(f"sequence {s.seq_id}: {len(t)} tokens in {self.a.run}, {s.length} tap rows")
                tokens[i, : len(t)] = t
            out.publish(mb, ids, ids, valid, tokens)
        st["place_s"] += time.perf_counter() - t1
        self.seq_count += self.a.seqs
        for s in ready:
            self.free.put(s.buf)
        self.mb += 1
        st["mbs"] = self.mb
        if self.mb == 1 or self.mb % self.a.log_every == 0:
            print(
                f"[prefill-sink] micro-batch {mb} published (trainer ring {int(out.ctrl[0]['written']) - out.consumed()})",
                flush=True,
            )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=29600)
    ap.add_argument("--ports", default="", help="one port per prefill sender (comma-separated; overrides --port)")
    ap.add_argument("--rx-ring", default="/dev/shm/dflash_taps_rx_ring", help="the frame ring")
    ap.add_argument("--rx-slots", type=int, default=8)
    ap.add_argument("--rx-slot-mb", type=int, default=400)
    ap.add_argument("--ring", required=True, help="the trainer's ShmTapRing (TapIngest creates it)")
    ap.add_argument("--wait-file", default="", help="attach only once this file exists (the trainer's ready mark)")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--seqs", type=int, default=4, help="sequences per micro-batch")
    ap.add_argument("--dp", type=int, default=4)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--taps", type=int, default=6)
    ap.add_argument("--stage-taps", default="3,3", help="taps per prefill stage, in tap order")
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--hidden", type=int, default=6144)
    ap.add_argument(
        "--seq-len", type=int, default=0, help="every request's length (the producer's slot length); not with --order"
    )
    ap.add_argument("--order", default="", help="training: the trainer's consumption order (schedule.py's order.json)")
    ap.add_argument("--run", type=Path, default=None, help="training: the run dir (tokens: generations/<seq_id>.npy)")
    ap.add_argument(
        "--reorder-window", type=int, default=32, help="training: sequences admitted past the next one to publish"
    )
    ap.add_argument("--prefill-slots", type=int, default=10, help="training: each prefill's concurrent requests")
    ap.add_argument("--skip-per-stage", type=int, default=2, help="warm-up frames each sender's stage sends first")
    ap.add_argument("--mbs", type=int, default=0, help="publish this many micro-batches, wait for the trainer, exit")
    ap.add_argument("--pool", type=int, default=16, help="staging buffers (>= prefills' concurrent requests + --seqs)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--copy-rows", type=int, default=256, help="rows per copy task (frame -> staging)")
    ap.add_argument("--vocab", type=int, default=154880)
    ap.add_argument("--token-seed", type=int, default=0)
    ap.add_argument(
        "--crc-slots", default="", help="prefill slots whose first request (per sender) is crc32'd from the ring"
    )
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--log-every", type=int, default=16)
    a = ap.parse_args(argv)
    ports = [int(p) for p in a.ports.split(",") if p] or [a.port]
    if a.order:
        if a.run is None:
            ap.error("--order needs --run")
        need = a.seqs + len(ports) * a.prefill_slots + 1
        if a.reorder_window < need:
            ap.error(f"--reorder-window {a.reorder_window} < --seqs + senders x --prefill-slots + 1 = {need}")
        a.seq_len = a.context  # the longest a sequence may be; each frame says its own
        # Held buffers: the admitted, unpublished sequences (the window, plus what a sender that still owes one
        # starts meanwhile: about two per slot), and the publisher's (<= 3 micro-batches).
        a.pool = max(a.pool, a.reorder_window + 3 * a.seqs + 2 * len(ports) * a.prefill_slots)
        if not a.mbs:
            a.mbs = len(json.load(open(a.order))) // a.seqs
    elif not a.seq_len:
        ap.error("--seq-len or --order is required")

    stats = {
        "frames": 0,
        "stage_frames": {},
        "senders": {},
        "sender_seqs": {},
        "bytes": 0,
        "crc_ok": 0,
        "crc_bad": 0,
        "shape_bad": 0,
        "orphans": 0,
        "mbs": 0,
        "trainer_wait_s": 0.0,
        "place_s": 0.0,
        "rx_lag_s": 0.0,
        "slot_crc": {},
        "t_first": None,
        "t_last": None,
        "samples": [],  # (t, rx frames in ring, trainer micro-batches in ring)
    }
    lock = threading.Lock()
    rx = Ring(a.rx_ring, a.rx_slots, a.rx_slot_mb << 20)

    def listen(sender: int, port: int):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
        srv.bind(("0.0.0.0", port))
        srv.listen(16)
        view = _SenderRing(rx, sender, stats, lock)
        views.append(view)

        def accept():
            while True:
                conn, addr = srv.accept()
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
                print(f"[prefill-sink] sender {sender} (:{port}) connection from {addr}", flush=True)
                threading.Thread(target=serve, args=(conn, view, stats, lock), daemon=True).start()

        return accept

    views = []
    accepts = [listen(i, p) for i, p in enumerate(ports)]  # bound now: senders may connect before the ring exists
    print(f"[prefill-sink] listening on {ports}, rx ring {a.rx_ring}: {a.rx_slots} x {a.rx_slot_mb} MiB", flush=True)
    if a.wait_file:
        deadline = time.monotonic() + a.timeout_s
        while not os.path.exists(a.wait_file):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{a.wait_file} never appeared")
            time.sleep(0.5)
    out = ShmTapRing(
        a.ring,
        a.slots,
        a.seqs,
        a.taps,
        a.context,
        a.hidden,
        create=False,
        timeout_s=a.timeout_s,
        layout="device",
        dp=a.dp,
    )
    print(
        f"[prefill-sink] attached {a.ring}: {a.slots} slots x {a.seqs} x {a.taps} x {a.context} x {a.hidden}",
        flush=True,
    )
    asm = Assembler(out, a, stats)
    for v in views:
        v.assembler = asm
    stop = threading.Event()
    t_start = time.time()

    def summary() -> dict:
        lat = np.array(asm.seq_latency) if asm.seq_latency else np.zeros(1)
        wall = (stats["t_last"] or 0) - (stats["t_first"] or 0)
        s = {k: v for k, v in stats.items() if k != "samples"}
        smp = stats["samples"]
        occ = np.array([x[2] for x in smp]) if smp else np.zeros(1)
        rxo = np.array([x[1] for x in smp]) if smp else np.zeros(1)
        senders = {
            k: {
                "frames": v["frames"],
                "gb": v["bytes"] / 1e9,
                "gb_per_s": v["bytes"] / max(v.get("t_last", 0) - (v["t_first"] or 0), 1e-9) / 1e9,
            }
            for k, v in stats["senders"].items()
        }
        s.update(
            senders=senders,
            sequences=asm.seq_count,
            distinct_fingerprints=len(asm.fingerprints),
            rx_lag_s=rx.lag_s,
            frames_wall_s=wall,
            gb=stats["bytes"] / 1e9,
            gb_per_s=stats["bytes"] / max(wall, 1e-9) / 1e9,
            seq_assembly_s_median=float(np.median(lat)),
            trainer_ring_occupancy_mean=float(occ.mean()),
            trainer_ring_empty_frac=float((occ == 0).mean()),
            trainer_ring_full_frac=float((occ >= a.slots).mean()),
            rx_ring_occupancy_max=int(rxo.max()),
            rx_ring_full_frac=float((rxo >= a.rx_slots).mean()),
            consumer_busy_s=asm.busy_s,
            consumer_busy_frac=asm.busy_s / max(wall, 1e-9),
            pool_wait_s=asm.pool_wait_s,
            handoff_wait_s=asm.handoff_wait_s,
            place_busy_frac=stats["place_s"] / max(wall, 1e-9),
            staging_buffers=asm.n_bufs,
            cpu_s=sum(os.times()[:2]),
            skipped_warmup={f"{k[0]}/{k[1]}": v for k, v in asm.skipped.items()},
            admit_wait_s=getattr(asm, "admit_wait_s", 0.0),
            reorder_waiting=sum(len(q) for q in list(asm.done.values())) if asm.order is not None else 0,
        )
        return s

    def write_stats():
        if a.stats_json:
            json.dump(summary(), open(a.stats_json, "w"), indent=1)

    def on_term(*_):
        write_stats()
        os._exit(143)

    signal.signal(signal.SIGTERM, on_term)

    def heartbeat():
        while not stop.is_set():
            out.beat()
            with rx.cv:
                inflight = rx.written - rx.consumed
            stats["samples"].append((time.time() - t_start, inflight, int(out.ctrl[0]["written"]) - out.consumed()))
            time.sleep(0.5)

    threading.Thread(target=heartbeat, daemon=True).start()
    for acc in accepts:
        threading.Thread(target=acc, daemon=True).start()

    def log_loop():
        last = None
        while not stop.wait(5):
            snap = (stats["frames"], asm.mb)
            if snap != last:
                s = summary()
                print(
                    f"[prefill-sink] {snap[0]} frames {s['stage_frames']}, {s['gb']:.2f} GB, {s['gb_per_s']:.3f} GB/s; "
                    f"{s['sequences']} sequences, {asm.mb} micro-batches; trainer wait {s['trainer_wait_s']:.1f} s, "
                    f"place {s['place_s']:.1f} s, rx lag {s['rx_lag_s']:.1f} s, consumer busy "
                    f"{s['consumer_busy_frac']:.2f}; trainer ring mean {s['trainer_ring_occupancy_mean']:.2f} empty "
                    f"{s['trainer_ring_empty_frac']:.2f}; rx ring max {s['rx_ring_occupancy_max']}; crc ok "
                    f"{s['crc_ok']} bad {s['crc_bad']}; orphans {s['orphans']}; CPU {s['cpu_s']:.0f} s",
                    flush=True,
                )
                last = snap

    threading.Thread(target=log_loop, daemon=True).start()

    # The consumer: frames in ring order, into the assembler.
    rc = 0
    waited = 0.0
    try:
        while not a.mbs or asm.queued < a.mbs:
            if asm.error is not None:
                raise asm.error
            k = rx.consumed
            with rx.cv:
                while rx.consumed >= rx.written or rx.meta[k % rx.slots] is None:
                    if not rx.cv.wait(timeout=a.timeout_s):
                        raise TimeoutError(f"no frame in {a.timeout_s:.0f} s after micro-batch {asm.mb}")
                hdr = rx.meta[k % rx.slots]
            b0 = time.perf_counter()
            if hdr is not CANCELLED:
                asm.frame(hdr, rx.view(k, hdr[8] + hdr[9] + hdr[10]))
            asm.busy_s += time.perf_counter() - b0
            asm.busy_s -= asm.pool_wait_s + asm.handoff_wait_s - waited
            waited = asm.pool_wait_s + asm.handoff_wait_s
            with rx.cv:
                rx.consumed += 1
                rx.cv.notify_all()
        deadline = time.monotonic() + a.timeout_s
        while asm.mb < asm.queued and asm.error is None and time.monotonic() < deadline:  # the publisher's last ones
            time.sleep(0.01)
        if asm.error is not None:
            raise asm.error
        while out.consumed() < asm.mb and time.monotonic() < deadline:  # the trainer finishes the last ones
            time.sleep(0.1)
        print(f"[prefill-sink] done: {asm.mb} micro-batches published, {out.consumed()} consumed", flush=True)
    except BaseException as e:  # noqa: BLE001  (stats first, then fail)
        print(f"[prefill-sink] FAILED: {e!r}", flush=True)
        if asm.order is not None:
            nxt = asm.order[asm.nxt : asm.nxt + a.seqs]
            print(
                f"[prefill-sink] next micro-batch {nxt} (place {asm.nxt}): finished "
                f"{[i for i in nxt if asm.done.get(i)]}; open "
                f"{[(k, s.seq_id, s.pos, s.length) for k, v in asm.open.items() for s in v]}",
                flush=True,
            )
        rc = 1
    stop.set()
    s = summary()
    write_stats()
    print("[prefill-sink] SUMMARY " + json.dumps(s), flush=True)
    if s["crc_bad"] or s["shape_bad"]:
        rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
