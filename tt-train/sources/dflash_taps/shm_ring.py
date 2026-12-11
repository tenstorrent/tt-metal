"""The receiver sidecar -> trainer hand-off of whole micro-batches: a ring of ``slots`` buffers in shared memory, each
holding one micro-batch's taps ``[N, T, C, H]`` (bf16 bits) plus its tokens and metadata. Pure numpy.

The receiver's MPI receives land directly in a slot (no copy), so micro-batch ``mb`` lives in slot ``mb % slots``. The
receiver publishes a micro-batch once it is complete and validated (``publish``: writes its metadata, then bumps
``written``); the trainer reads it (``wait``), copies the taps out into device-ready host tensors, and frees the slot
(``consume``: bumps ``consumed``). The receiver may refill slot ``mb % slots`` only when ``consumed > mb - slots``
(``can_fill``). One writer and one reader, each counter written by one side only: no locks.

The receiver also beats a heartbeat while it waits; the trainer gives up when it is older than ``stall_s`` instead of
waiting out ``timeout_s``.

Layout of the file: a 64-byte control block (magic, slots, sequences, taps, context, hidden, written, consumed, slot
layout, dp, heartbeat), the per-slot metadata, then the slots' taps, each aligned to 4 KiB. A slot holds
``[N, T, C, H]`` (layout "rows") or the per-device layout ``[dp, tp, N/dp, T, C, h]`` (layout "device", the same
bytes; ``taps`` is ``[N, T, C, H]``-shaped either way)."""

from __future__ import annotations

import os
import time

import numpy as np

MAGIC = 0x474E5254  # b"TRNG"
_CTRL = np.dtype(
    [
        ("magic", "<u4"),
        ("slots", "<u4"),
        ("seqs", "<u4"),
        ("taps", "<u4"),
        ("context", "<u4"),
        ("hidden", "<u4"),
        ("written", "<u8"),
        ("consumed", "<u8"),
        ("layout", "<u4"),  # 0: [N, T, C, H] per slot; 1: the per-device layout [dp, tp, N/dp, T, C, h]
        ("dp", "<u4"),
        ("heartbeat", "<f8"),  # the receiver's last sign of life (time.monotonic(), system-wide on Linux); 0: none yet
    ]
)
LAYOUTS = ("rows", "device")
_ALIGN = 4096


def _meta_dtype(seqs: int, context: int) -> np.dtype:
    return np.dtype(
        [
            ("mb_index", "<u8"),
            ("seq_ids", "<u8", (seqs,)),
            ("dataset_index", "<u8", (seqs,)),
            ("valid_rows", "<u4", (seqs,)),
            ("tokens", "<i4", (seqs, context)),
        ]
    )


class ShmTapRing:
    def __init__(
        self,
        path: str,
        slots: int,
        seqs: int,
        taps: int,
        context: int,
        hidden: int,
        create: bool,
        timeout_s: float = 300.0,
        layout: str = "rows",
        dp: int = 1,
        stall_s: float | None = None,
    ):
        self.path, self.slots, self.timeout_s, self.stall_s = path, slots, timeout_s, stall_s
        meta = _meta_dtype(seqs, context)
        meta_off = 64
        taps_off = -(-(meta_off + slots * meta.itemsize) // _ALIGN) * _ALIGN
        slot_bytes = -(-(seqs * taps * context * hidden * 2) // _ALIGN) * _ALIGN
        size = taps_off + slots * slot_bytes
        if create:
            with open(path, "wb") as f:
                f.truncate(size)
        else:
            deadline = time.monotonic() + timeout_s
            while not os.path.exists(path) or os.path.getsize(path) < size:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"tap ring {path} never appeared (or is smaller than {size} bytes)")
                time.sleep(0.05)
        self.ctrl = np.memmap(path, dtype=_CTRL, mode="r+", offset=0, shape=(1,))
        self.meta = np.memmap(path, dtype=meta, mode="r+", offset=meta_off, shape=(slots,))
        self.taps = [
            np.memmap(
                path, dtype=np.uint16, mode="r+", offset=taps_off + s * slot_bytes, shape=(seqs, taps, context, hidden)
            )
            for s in range(slots)
        ]
        want = (MAGIC, slots, seqs, taps, context, hidden)
        if create:
            self.ctrl[0] = (*want, 0, 0, LAYOUTS.index(layout), dp, 0.0)
        else:
            deadline = time.monotonic() + timeout_s
            while int(self.ctrl[0]["magic"]) != MAGIC:  # the creator writes the header after sizing the file
                if time.monotonic() > deadline:
                    raise TimeoutError(f"tap ring {path} has no header")
                time.sleep(0.05)
            got = tuple(int(self.ctrl[0][k]) for k in ("magic", "slots", "seqs", "taps", "context", "hidden"))
            if got != want:
                raise ValueError(f"tap ring {path} is {got}, expected {want}")
            got = (LAYOUTS[int(self.ctrl[0]["layout"])], int(self.ctrl[0]["dp"]))
            if got != (layout, dp):
                raise ValueError(f"tap ring {path} has (layout, dp) {got}, expected {(layout, dp)}")

    def slot(self, mb_index: int) -> int:
        return mb_index % self.slots

    # writer (the receiver sidecar)
    def can_fill(self, mb_index: int) -> bool:
        """Whether slot ``mb % slots`` is free for micro-batch ``mb`` (the trainer consumed its previous occupant)."""
        return int(self.ctrl[0]["consumed"]) > mb_index - self.slots

    def beat(self) -> None:
        self.ctrl[0]["heartbeat"] = time.monotonic()

    def publish(self, mb_index: int, seq_ids, dataset_index, valid_rows, tokens) -> None:
        """Its taps are already in the slot: write the rest, then make it visible."""
        if not self.can_fill(mb_index):
            raise RuntimeError(f"tap ring: publishing micro-batch {mb_index} into a slot the trainer still holds")
        m = self.meta[self.slot(mb_index)]
        m["mb_index"], m["seq_ids"], m["dataset_index"], m["valid_rows"] = mb_index, seq_ids, dataset_index, valid_rows
        m["tokens"] = tokens
        self.ctrl[0]["written"] = mb_index + 1  # after the entry: the reader sees a complete micro-batch

    def consumed(self) -> int:
        return int(self.ctrl[0]["consumed"])

    # reader (the trainer)
    def wait(self, mb_index: int) -> dict:
        """Block until micro-batch ``mb`` is published; its taps (a view into the slot) and metadata."""
        deadline = time.monotonic() + self.timeout_s
        while int(self.ctrl[0]["written"]) <= mb_index:
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(f"tap ring {self.path}: timed out waiting for micro-batch {mb_index}")
            beat = float(self.ctrl[0]["heartbeat"])
            if self.stall_s is not None and beat > 0 and now - beat > self.stall_s:
                raise TimeoutError(
                    f"tap ring {self.path}: the receiver sidecar has been silent for {now - beat:.0f} s (waiting for "
                    f"micro-batch {mb_index}; dead or hung?)"
                )
            time.sleep(0.0005)
        s = self.slot(mb_index)
        m = self.meta[s]
        if int(m["mb_index"]) != mb_index:
            raise RuntimeError(f"tap ring slot {s} holds micro-batch {int(m['mb_index'])}, expected {mb_index}")
        out = {k: np.array(m[k]) for k in ("seq_ids", "dataset_index", "valid_rows", "tokens")}
        out["taps"] = self.taps[s]
        return out

    def consume(self, mb_index: int) -> None:
        """Done with micro-batch ``mb``'s slot (its taps are copied out): the receiver may refill it."""
        self.ctrl[0]["consumed"] = mb_index + 1
