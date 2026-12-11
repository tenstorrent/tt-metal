"""Which training sequence each prefill chunk belongs to, from the producer's request log
(``PREFILL_PRODUCER_SEQUENCE_LOG``, ``dflash_prefill.producer``). Pure Python."""

from __future__ import annotations

import collections
import json
import threading
import time

from dflash_taps.frames import NO_SEQ


class SequenceLog:
    """The producer's request log, read as it grows: one JSON line per request it starts, in start order,
    ``{"slot", "req", "seq_id", "length"}`` (``seq_id`` null for its warm-up chunks)."""

    def __init__(self, path: str, timeout_s: float):
        self.path, self.timeout_s = path, timeout_s
        self.by_slot = collections.defaultdict(list)
        self.offset, self.partial = 0, b""
        self.lock = threading.Lock()  # shared by several stamping threads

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
                    f"[dflash-taps] {self.path} has no request {k} on slot {slot} after {self.timeout_s:.0f} s"
                )
            time.sleep(0.02)


class RequestStamper:
    """Which training sequence each chunk of this stage belongs to: a slot runs one request at a time, so the k-th chunk
    at position 0 on a slot starts the slot's k-th logged request."""

    def __init__(self, seqlog: SequenceLog):
        self.seqlog = seqlog
        self.started = collections.Counter()
        self.current = {}

    def stamp(self, slot: int, start: int, end: int) -> tuple:
        if start == 0:
            self.current[slot] = self.seqlog.get(slot, self.started[slot])
            self.started[slot] += 1
        r = self.current.get(slot)
        if r is None:
            raise RuntimeError(f"[dflash-taps] slot {slot} chunk [{start}, {end}) continues no logged request")
        seq_len = int(r["length"])
        if end > seq_len:
            raise RuntimeError(
                f"[dflash-taps] slot {slot} chunk [{start}, {end}) past its request's {seq_len} tokens ({r})"
            )
        return (NO_SEQ if r["seq_id"] is None else int(r["seq_id"])), seq_len
