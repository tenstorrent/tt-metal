"""MPI transport of DFlash target taps: prefill stage sidecars (``TapSender``) -> the drafter's sidecar (``TapReceiver``).

Pure Python + numpy + mpi4py (no ttnn/ttml), so both sides import it from one checkout. Message format and tags are
``wire.py``. Protocol:

- Start-up: every sender sends HELLO (its owned tap indices, whether it feeds tokens, shapes). The receiver checks
  that the senders' taps cover ``cfg.tap_layers`` exactly once, that one sender feeds tokens, and that shapes agree.
- The receiver keeps a ring of ``ring`` micro-batch buffers ``[N, T, C, H]`` (bf16 as uint16) plus tokens. For a
  free buffer it pre-posts every receive of its N sequences straight into place (a header and a payload per tap
  block, and the tokens), then sends ``CREDIT(seq_id)`` for each to every sender. Nothing is ever sent uncredited,
  so no message waits unmatched in MPI; at most ``ring * N`` sequences are in flight.
- Senders send in sequence order once credited; a buffer goes back to the sender's pool when its sends complete.
- Layout (``TapsConfig.layout``). ``"rows"``: a slot is ``[N, T, C, H]`` and block ``b`` of a tap is rows
  ``[b C/blocks, (b+1) C/blocks)``. ``"device"``: a slot is the drafter's per-device layout
  ``[dp, tp, N/dp, T, C, h]`` (``h = H / tp``, ``tp = blocks``; ``dflash_taps.layout``), and block ``b`` of a tap is
  its TP column segment ``b``, a contiguous ``[C, h]`` the sender cut out (``layout.to_segments``); each lands
  directly where TP device ``b`` of its replica reads it, so the drafter host never rearranges taps.
- Stalls: once any part of a sequence has arrived, all of it must arrive within ``stall_s`` (``timeout_s`` in the
  first micro-batch, which spans start-up); otherwise the receiver aborts every rank, naming the (rank, tap, block)
  still missing. ``timeout_s`` also bounds waits with nothing arriving at all (start-up, compile).
- The feeder's TOKENS header carries the sequence's ``valid_rows``, ``dataset_index`` and slot (``aux``); every tap
  header must agree with it. Validation failures and deadline expiries are fatal: the side that sees one sends ABORT
  to its peers and raises.
"""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import wire

TOKENS_TAP_IDX = wire.tokens_tap_idx()


class TapTransportError(RuntimeError):
    """A protocol violation, a peer's ABORT, or an expired deadline."""


@dataclass(frozen=True)
class TapsConfig:
    """Identical on every rank (checked at HELLO)."""

    tap_layers: tuple
    # Where in the target each tap is read. "attn_input_t+1": for tap layer t, layer t+1's pre-attention input (the
    # standard DFlash tap). Every sender and the receiver must agree (checked at HELLO).
    tap_site: str = "attn_input_t+1"
    context: int = 8192
    hidden: int = 7168
    seqs_per_micro_batch: int = 8
    blocks: int = 8
    timeout_s: float = 300.0
    crc_every: int = 64  # CRC every block of every crc_every-th sequence (0: never)
    layout: str = "rows"  # "rows" or "device" (see the module docstring)
    dp: int = 1  # "device" layout: data-parallel replicas (sequence groups of N/dp)
    stall_s: float = 30.0  # a partly arrived sequence must complete within this

    @property
    def num_taps(self) -> int:
        return len(self.tap_layers)

    @property
    def block_rows(self) -> int:
        return self.context // self.blocks

    def check(self) -> None:
        if self.layout not in ("rows", "device"):
            raise ValueError(f"layout must be 'rows' or 'device', got {self.layout!r}")
        if self.layout == "rows" and self.context % self.blocks:
            raise ValueError(f"context {self.context} is not {self.blocks} equal blocks")
        if self.layout == "device" and (self.hidden % self.blocks or self.seqs_per_micro_batch % self.dp):
            raise ValueError(
                f"device layout: hidden {self.hidden} / tp {self.blocks} or {self.seqs_per_micro_batch} sequences / dp "
                f"{self.dp} do not split"
            )
        if self.num_taps > wire.MAX_TAPS or self.blocks > wire.MAX_BLOCKS:
            raise ValueError(f"{self.num_taps} taps / {self.blocks} blocks exceed the tag layout")

    def crc(self, seq_id: int) -> bool:
        return self.crc_every > 0 and seq_id % self.crc_every == 0

    def as_json(self) -> dict:
        return dict(
            tap_layers=list(self.tap_layers),
            tap_site=self.tap_site,
            context=self.context,
            hidden=self.hidden,
            seqs_per_micro_batch=self.seqs_per_micro_batch,
            blocks=self.blocks,
            layout=self.layout,
            dp=self.dp,
        )

    def block_view(self, buf: np.ndarray, b: int) -> np.ndarray:
        """Block ``b`` of one tap's send buffer (``[C, H]`` uint16; with the device layout it holds the tap's TP
        segments, ``layout.to_segments``)."""
        if self.layout == "rows":
            return buf[b * self.block_rows : (b + 1) * self.block_rows]
        return buf.reshape(self.blocks, -1)[b]

    def block_rows_span(self, b: int) -> tuple:
        """(row_start, row_count) a block's header carries."""
        return (b * self.block_rows, self.block_rows) if self.layout == "rows" else (0, self.context)


@dataclass(frozen=True)
class SeqMeta:
    dataset_index: int
    valid_rows: int
    slot_id: int = 0


@dataclass
class MicroBatch:
    """One received micro-batch. ``taps`` ``[N, T, C, H]`` uint16 (bf16 bits), tap-major; ``tokens`` ``[N, C]`` int32
    (rows past ``valid_rows`` are 0). Views into the receiver's ring: valid until ``release``."""

    mb_index: int
    slot: int
    taps: np.ndarray
    tokens: np.ndarray
    valid_rows: np.ndarray
    seq_ids: np.ndarray
    dataset_index: np.ndarray
    wait_s: float = 0.0


def _now() -> float:
    return time.monotonic()


def _header_buf() -> np.ndarray:
    return np.zeros(wire.HEADER_BYTES, dtype=np.uint8)


def _send_control(comm, dest: int, kind: int, seq_id: int, aux: int = 0, sender: int = 0) -> None:
    comm.Send(
        np.frombuffer(wire.TapHeader(kind, seq_id, sender=sender, aux=aux).pack(), np.uint8), dest, wire.CONTROL_TAG
    )


def _abort_all(comm, peers, code: int, sender: int) -> None:
    for p in peers:
        try:
            req = comm.Isend(
                np.frombuffer(wire.TapHeader(wire.KIND_ABORT, 0, sender=sender, aux=code).pack(), np.uint8),
                p,
                wire.CONTROL_TAG,
            )
            t0 = _now()
            while not req.Test() and _now() - t0 < 1.0:
                time.sleep(0.001)
        except Exception:  # noqa: BLE001  (best effort while failing)
            pass


# --- receiver --------------------------------------------------------------------------------------------------------


class TapReceiver:
    """The drafter side. ``next_micro_batch()`` returns micro-batches in order (None after END); ``release(mb)`` once
    its taps have been forwarded (e.g. after ``forward_to_tensor_bytes`` returns)."""

    def __init__(
        self,
        comm,
        senders: list,
        cfg: TapsConfig,
        ring: int = 3,
        first_seq_id: int = 0,
        taps_buffers: Optional[list] = None,
        on_poll=None,
    ):
        """``taps_buffers``: the ring's ``[N, T, C, H]`` uint16 slot buffers (e.g. a shared-memory ring's), so receives
        land where the consumer reads them; allocated here when None. Micro-batch ``mb`` always uses slot
        ``mb % ring``. With the device layout the buffers hold ``[dp, tp, N/dp, T, C, h]`` (same size, viewed so).
        ``on_poll``: called from every wait loop (e.g. a heartbeat the consumer watches)."""
        cfg.check()
        self.comm, self.senders, self.cfg, self.ring = comm, list(senders), cfg, ring
        n, t, c, h = cfg.seqs_per_micro_batch, cfg.num_taps, cfg.context, cfg.hidden
        if taps_buffers is not None and (
            len(taps_buffers) != ring or any(b.shape != (n, t, c, h) or b.dtype != np.uint16 for b in taps_buffers)
        ):
            raise ValueError(f"taps_buffers must be {ring} uint16 arrays of shape {(n, t, c, h)}")
        self.taps = (
            list(taps_buffers) if taps_buffers is not None else [np.empty((n, t, c, h), np.uint16) for _ in range(ring)]
        )
        self.tokens = [np.zeros((n, c), np.int32) for _ in range(ring)]
        if cfg.layout == "device":
            tp = cfg.blocks
            self.dev = [b.reshape(cfg.dp, tp, n // cfg.dp, t, c, h // tp) for b in self.taps]
        self.on_poll = on_poll or (lambda: None)
        self.stats = dict(stalled_max_s=0.0)
        self.first_seq_id = first_seq_id
        self.next_mb = 0  # next micro-batch handed out
        self.posted = {}  # slot -> (mb_index, [(req, header_buf, i, tap_idx, block)])
        self.free = set(range(ring))
        self.owner = {}  # tap_idx -> sender rank
        self.feeder = None
        self.end_seq: Optional[int] = None  # last seq_id any sender will send (END), if announced
        self.post_mb = 0  # next micro-batch to post
        self.rank = comm.Get_rank()

    # start-up
    def hello(self) -> None:
        """Collect every sender's HELLO and check the tap ownership and shapes."""
        deadline = _now() + self.cfg.timeout_s
        for s in self.senders:
            hdr = self._recv_header(s, wire.CONTROL_TAG, deadline, f"HELLO from rank {s}")
            if hdr.kind != wire.KIND_HELLO:
                self._fail(f"rank {s}: expected HELLO, got kind {hdr.kind}")
            raw = np.empty(hdr.aux, np.uint8)
            self._wait(self.comm.Irecv(raw, s, wire.CONTROL_TAG + 1), deadline, f"HELLO payload from rank {s}")
            info = json.loads(raw.tobytes())
            mine = self.cfg.as_json()
            for k in ("context", "hidden", "tap_site", "blocks", "seqs_per_micro_batch", "tap_layers", "layout", "dp"):
                if info["config"][k] != mine[k]:
                    self._fail(f"rank {s} has {k}={info['config'][k]}, the receiver {mine[k]}")
            for t in info["taps"]:
                if t in self.owner:
                    self._fail(f"tap {t} ({self.cfg.tap_layers[t]}) sent by ranks {self.owner[t]} and {s}")
                self.owner[t] = s
            if info["feeder"]:
                if self.feeder is not None:
                    self._fail(f"two token feeders: ranks {self.feeder} and {s}")
                self.feeder = s
        missing = sorted(set(range(self.cfg.num_taps)) - set(self.owner))
        if missing:
            self._fail(f"no sender owns taps {missing}")
        if self.feeder is None:
            self._fail("no sender feeds tokens")
        for _ in range(self.ring):
            self._post_next()

    # data
    def next_micro_batch(self) -> Optional[MicroBatch]:
        cfg = self.cfg
        mb = self.next_mb
        first = self.first_seq_id + mb * cfg.seqs_per_micro_batch
        slot = next((s for s, (m, _) in self.posted.items() if m == mb), None)
        if slot is None:
            if self.end_seq is not None and first > self.end_seq:
                return None
            self._fail(f"micro-batch {mb} was never posted")
        _, reqs = self.posted[slot]
        t0 = _now()
        deadline = t0 + cfg.timeout_s
        handles = [r[0] for r in reqs]
        done = np.zeros(len(reqs), bool)
        seq_of = np.array([r[2] for r in reqs])
        started = {}  # sequence (index in the micro-batch) -> when its first part arrived
        next_check = t0
        while not done.all():
            # One Testsome over every outstanding receive drives MPI progress for all of them at once; polling them
            # one by one from Python starves the transfers (0.25 GB/s at real shapes).
            idx = self._testsome(handles)
            now = _now()
            if idx:
                done[idx] = True
                for i in set(seq_of[idx].tolist()):
                    started.setdefault(i, now)
                    if done[seq_of == i].all():
                        self.stats["stalled_max_s"] = max(self.stats["stalled_max_s"], now - started[i])
                continue
            if now >= next_check:
                next_check = now + 0.05
                self.on_poll()
                # The first micro-batch spans start-up, when ranks begin at different times (imports, the prefill
                # pipeline filling): it gets timeout_s.
                limit = cfg.timeout_s if mb == 0 else cfg.stall_s
                for i, since in started.items():
                    if now - since > limit and not done[seq_of == i].all():
                        self._fail(f"seq {first + i} stalled: {self._missing(reqs, done, i)}")
            self._poll_control()
            if self.end_seq is not None and first + cfg.seqs_per_micro_batch - 1 > self.end_seq:
                for r, d in zip(reqs, done):
                    if not d:
                        r[0].Cancel()
                del self.posted[slot]
                return None  # the stream ended inside this micro-batch: drop it
            if _now() > deadline:
                r = reqs[int(np.flatnonzero(~done)[0])]
                self._fail(
                    f"timed out after {cfg.timeout_s:.0f} s waiting for seq {first + r[2]} tap {r[3]} block {r[4]} "
                    f"from rank {self.owner.get(r[3], self.feeder)} ({int((~done).sum())} receives pending)"
                )
        wait = _now() - t0
        valid, seqs, dsi = self._validate(slot, mb, reqs)
        self.next_mb += 1
        return MicroBatch(mb, slot, self.taps[slot], self.tokens[slot], valid, seqs, dsi, wait)

    def next_is_posted(self) -> bool:
        """Whether the next micro-batch's receives are posted (its ring slot was free). A caller that holds every slot
        must ``release`` one before ``next_micro_batch``."""
        return any(m == self.next_mb for m, _ in self.posted.values())

    def stream_ended(self) -> bool:
        """An END has arrived and the next micro-batch starts after the last sequence."""
        return self.end_seq is not None and self._first(self.next_mb) > self.end_seq

    def poll(self) -> None:
        """Handle pending control messages (END, ABORT) while waiting on something else."""
        self._poll_control()

    def release(self, mb: MicroBatch) -> None:
        del self.posted[mb.slot]
        self.free.add(mb.slot)
        self._post_next()

    def abort(self, why: str, code: int = 1) -> None:
        _abort_all(self.comm, self.senders, code, self.rank)
        raise TapTransportError(why)

    # internals
    def _missing(self, reqs, done, i) -> str:
        """What sequence ``i`` (of the posted micro-batch) still lacks, by sending rank."""
        by_rank = {}
        for r, d in zip(reqs, done):
            if r[2] == i and not d and r[1] is None:
                rank = self.feeder if r[3] == TOKENS_TAP_IDX else self.owner[r[3]]
                what = "tokens" if r[3] == TOKENS_TAP_IDX else f"tap {self.cfg.tap_layers[r[3]]} block {r[4]}"
                by_rank.setdefault(rank, []).append(what)
        return "; ".join(f"rank {k}: {', '.join(v)}" for k, v in sorted(by_rank.items()))

    def _dest(self, slot: int, i: int, t: int, b: int) -> np.ndarray:
        """Where block ``b`` of tap ``t`` of sequence ``i`` (of a micro-batch) lands in ring slot ``slot``."""
        cfg = self.cfg
        if cfg.layout == "rows":
            return self.taps[slot][i, t, b * cfg.block_rows : (b + 1) * cfg.block_rows]
        per = cfg.seqs_per_micro_batch // cfg.dp
        return self.dev[slot][i // per, b, i % per, t]

    def _post_next(self) -> None:
        if (self.post_mb % self.ring) not in self.free or (
            self.end_seq is not None and self._first(self.post_mb) > self.end_seq
        ):
            return
        cfg = self.cfg
        slot = self.post_mb % self.ring  # fixed slot per micro-batch: consumers locate it by index
        self.free.discard(slot)
        mb = self.post_mb
        self.post_mb += 1
        tokens = self.tokens[slot]
        tokens[:] = 0
        reqs = []
        for i in range(cfg.seqs_per_micro_batch):
            n = self._first(mb) + i
            for t in range(cfg.num_taps):
                src = self.owner[t]
                for b in range(cfg.blocks):
                    hb = _header_buf()
                    reqs.append((self.comm.Irecv(hb, src, wire.tag(n, t, b, True)), hb, i, t, b))
                    reqs.append(
                        (
                            self.comm.Irecv(self._dest(slot, i, t, b), src, wire.tag(n, t, b, False)),
                            None,
                            i,
                            t,
                            b,
                        )
                    )
            hb = _header_buf()
            reqs.append(
                (self.comm.Irecv(hb, self.feeder, wire.tag(n, TOKENS_TAP_IDX, 0, True)), hb, i, TOKENS_TAP_IDX, 0)
            )
            reqs.append(
                (
                    self.comm.Irecv(tokens[i], self.feeder, wire.tag(n, TOKENS_TAP_IDX, 0, False)),
                    None,
                    i,
                    TOKENS_TAP_IDX,
                    0,
                )
            )
        self.posted[slot] = (mb, reqs)
        for i in range(cfg.seqs_per_micro_batch):  # credit only after every receive of the micro-batch is posted
            for s in self.senders:
                _send_control(self.comm, s, wire.KIND_CREDIT, self._first(mb) + i, sender=self.rank)

    def _first(self, mb: int) -> int:
        return self.first_seq_id + mb * self.cfg.seqs_per_micro_batch

    def _validate(self, slot, mb, reqs):
        cfg = self.cfg
        n_seq = cfg.seqs_per_micro_batch
        valid = np.full(n_seq, -1, np.int64)
        dsi = np.full(n_seq, -1, np.int64)
        slots = np.full(n_seq, -1, np.int64)
        seqs = np.arange(n_seq, dtype=np.int64) + self._first(mb)
        tok = [r for r in reqs if r[1] is not None and r[3] == TOKENS_TAP_IDX]
        for _, hb, i, _, _ in tok:
            h = self._parse(hb, f"tokens header of seq {seqs[i]}")
            if h.kind != wire.KIND_TOKENS or h.seq_id != seqs[i] or not 0 < h.valid_rows <= cfg.context:
                self._fail(f"bad tokens header for seq {seqs[i]}: {h}")
            valid[i], dsi[i], slots[i] = h.valid_rows, h.dataset_index, h.aux
        for _, hb, i, t, b in reqs:
            if hb is None or t == TOKENS_TAP_IDX:
                continue
            h = self._parse(hb, f"header of seq {seqs[i]} tap {t} block {b}")
            want = (
                wire.KIND_TAP,
                int(seqs[i]),
                t,
                b,
                *cfg.block_rows_span(b),
                cfg.hidden,
                cfg.num_taps,
                cfg.tap_layers[t],
            )
            got = (h.kind, h.seq_id, h.tap_idx, h.block, h.row_start, h.row_count, h.hidden, h.num_taps, h.tap_layer)
            if got != want:
                self._fail(f"seq {seqs[i]} tap {t} block {b}: header {got} != expected {want}")
            if (h.valid_rows, h.dataset_index, h.aux) != (valid[i], dsi[i], slots[i]):
                self._fail(
                    f"seq {seqs[i]} tap {t}: (valid_rows, dataset_index, slot) {(h.valid_rows, h.dataset_index, h.aux)} "
                    f"disagree with the feeder's {(valid[i], dsi[i], slots[i])}"
                )
            if h.flags & wire.FLAG_CRC:
                crc = zlib.crc32(np.ascontiguousarray(self._dest(slot, i, t, b)))
                if crc != h.payload_crc32:
                    self._fail(f"seq {seqs[i]} tap {t} block {b}: CRC {crc:#x} != sent {h.payload_crc32:#x}")
        return valid, seqs, dsi

    def _parse(self, hb, what):
        try:
            return wire.TapHeader.unpack(hb.tobytes())
        except ValueError as e:
            self._fail(f"{what}: {e}")

    def _poll_control(self) -> None:
        st = self._status()
        while self.comm.Iprobe(source=self._any(), tag=wire.CONTROL_TAG, status=st):
            hb = _header_buf()
            self.comm.Recv(hb, st.Get_source(), wire.CONTROL_TAG)
            h = self._parse(hb, f"control message from rank {st.Get_source()}")
            if h.kind == wire.KIND_ABORT:
                raise TapTransportError(f"rank {st.Get_source()} aborted (code {h.aux})")
            if h.kind == wire.KIND_END:
                self.end_seq = h.seq_id if self.end_seq is None else min(self.end_seq, h.seq_id)
            else:
                self._fail(f"unexpected control kind {h.kind} from rank {st.Get_source()}")

    def _recv_header(self, src, tag_, deadline, what):
        hb = _header_buf()
        self._wait(self.comm.Irecv(hb, src, tag_), deadline, what)
        return self._parse(hb, what)

    def _wait(self, req, deadline, what):
        while not req.Test():
            self.on_poll()
            if _now() > deadline:
                self._fail(f"timed out waiting for {what}")
            time.sleep(0.0005)

    def _fail(self, why: str):
        self.abort(f"tap receiver (rank {self.rank}): {why}")

    def _testsome(self, handles) -> list:
        from mpi4py import MPI

        idx = MPI.Request.Testsome(handles)
        return [] if idx is None or idx is MPI.UNDEFINED else list(idx)

    def _status(self):
        from mpi4py import MPI

        return MPI.Status()

    def _any(self):
        from mpi4py import MPI

        return MPI.ANY_SOURCE


# --- sender ----------------------------------------------------------------------------------------------------------


@dataclass
class _InFlight:
    seq_id: int
    reqs: list
    bufs: list = field(default_factory=list)


class TapSender:
    """A prefill stage's side. ``acquire()`` a ``[C, H]`` uint16 (bf16 bits) buffer per owned tap, fill it, then
    ``submit`` it; buffers come back to the pool once their sends complete. The feeder also ``send_tokens`` for every
    sequence. Each send waits for the receiver's ``CREDIT(seq_id)``."""

    def __init__(self, comm, drafter_rank: int, cfg: TapsConfig, owned: list, feeder: bool = False, pool_seqs: int = 4):
        cfg.check()
        self.comm, self.drafter, self.cfg = comm, drafter_rank, cfg
        self.owned = sorted(owned)
        self.feeder = feeder
        self.rank = comm.Get_rank()
        self.pool = [np.empty((cfg.context, cfg.hidden), np.uint16) for _ in range(pool_seqs * max(1, len(self.owned)))]
        self.inflight: list = []
        self.credited = -1  # credits arrive in sequence order: every seq_id <= this may be sent
        self.credit_wait_s = 0.0
        self.pool_wait_s = 0.0

    def hello(self) -> None:
        payload = json.dumps(dict(taps=self.owned, feeder=self.feeder, config=self.cfg.as_json())).encode()
        _send_control(self.comm, self.drafter, wire.KIND_HELLO, 0, aux=len(payload), sender=self.rank)
        self.comm.Send(np.frombuffer(payload, np.uint8), self.drafter, wire.CONTROL_TAG + 1)

    def acquire(self) -> np.ndarray:
        t0 = _now()
        while not self.pool:
            self._reap()
            if not self.pool:
                self._check_deadline(t0, "a free send buffer (receiver not consuming?)")
                time.sleep(0.0002)
        self.pool_wait_s += _now() - t0
        return self.pool.pop()

    def submit(self, seq_id: int, tap_idx: int, meta: SeqMeta, buf: np.ndarray) -> None:
        if tap_idx not in self.owned:
            raise ValueError(f"rank {self.rank} does not own tap {tap_idx}")
        cfg = self.cfg
        self._wait_credit(seq_id)
        crc = cfg.crc(seq_id)
        reqs = []
        for b in range(cfg.blocks):
            block = cfg.block_view(buf, b)
            h = wire.TapHeader(
                wire.KIND_TAP,
                seq_id,
                meta.dataset_index,
                cfg.tap_layers[tap_idx],
                tap_idx,
                cfg.num_taps,
                self.rank,
                *cfg.block_rows_span(b),
                meta.valid_rows,
                cfg.hidden,
                wire.DTYPE_BF16,
                b,
                cfg.blocks,
                wire.FLAG_CRC if crc else 0,
                zlib.crc32(block) if crc else 0,
                meta.slot_id,
            )
            hb = np.frombuffer(h.pack(), np.uint8)
            reqs.append(self.comm.Isend(hb, self.drafter, wire.tag(seq_id, tap_idx, b, True)))
            reqs.append(self.comm.Isend(block, self.drafter, wire.tag(seq_id, tap_idx, b, False)))
        self.inflight.append(_InFlight(seq_id, reqs, [buf]))
        self._reap()

    def send_tokens(self, seq_id: int, meta: SeqMeta, ids: np.ndarray) -> None:
        if not self.feeder:
            raise ValueError(f"rank {self.rank} is not the token feeder")
        self._wait_credit(seq_id)
        ids = np.ascontiguousarray(ids[: meta.valid_rows], dtype=np.int32)
        h = wire.TapHeader(
            wire.KIND_TOKENS,
            seq_id,
            meta.dataset_index,
            tap_idx=TOKENS_TAP_IDX,
            num_taps=self.cfg.num_taps,
            sender=self.rank,
            valid_rows=meta.valid_rows,
            hidden=self.cfg.hidden,
            aux=meta.slot_id,
        )
        hb = np.frombuffer(h.pack(), np.uint8)
        reqs = [
            self.comm.Isend(hb, self.drafter, wire.tag(seq_id, TOKENS_TAP_IDX, 0, True)),
            self.comm.Isend(ids, self.drafter, wire.tag(seq_id, TOKENS_TAP_IDX, 0, False)),
        ]
        self.inflight.append(_InFlight(seq_id, reqs, [ids]))

    def flush(self) -> None:
        t0 = _now()
        while self.inflight:
            self._reap()
            if self.inflight:
                self._check_deadline(t0, f"sends of seq {self.inflight[0].seq_id} to complete")
                time.sleep(0.0002)

    def end(self, last_seq_id: int) -> None:
        self.flush()
        _send_control(self.comm, self.drafter, wire.KIND_END, last_seq_id, sender=self.rank)

    def abort(self, why: str, code: int = 1) -> None:
        _abort_all(self.comm, [self.drafter], code, self.rank)
        raise TapTransportError(why)

    def poll(self) -> None:
        """Handle control messages already here (credits, the receiver's ABORT, which raises) without blocking: call it
        while waiting on something else, so a receiver-side failure stops this sender promptly."""
        while self.comm.Iprobe(source=self.drafter, tag=wire.CONTROL_TAG):
            hb = _header_buf()
            self.comm.Recv(hb, self.drafter, wire.CONTROL_TAG)
            self._control(wire.TapHeader.unpack(hb.tobytes()))

    # internals
    def _control(self, h) -> None:
        if h.kind == wire.KIND_ABORT:
            raise TapTransportError(f"tap sender (rank {self.rank}): the receiver aborted (code {h.aux})")
        if h.kind != wire.KIND_CREDIT or h.seq_id != self.credited + 1:
            self.abort(
                f"tap sender (rank {self.rank}): expected CREDIT({self.credited + 1}), got kind {h.kind} seq {h.seq_id}"
            )
        self.credited = h.seq_id

    def _reap(self) -> None:
        keep = []
        for f in self.inflight:
            if all(r.Test() for r in f.reqs):
                self.pool.extend(
                    b for b in f.bufs if b.dtype == np.uint16 and b.shape == (self.cfg.context, self.cfg.hidden)
                )
            else:
                keep.append(f)
        self.inflight = keep

    def _wait_credit(self, seq_id: int) -> None:
        t0 = _now()
        while self.credited < seq_id:
            hb = _header_buf()
            req = self.comm.Irecv(hb, self.drafter, wire.CONTROL_TAG)
            while not req.Test():
                self._reap()
                if _now() - t0 > self.cfg.timeout_s:
                    req.Cancel()
                    self.abort(
                        f"tap sender (rank {self.rank}): timed out after {self.cfg.timeout_s:.0f} s waiting for CREDIT({seq_id})"
                    )
                time.sleep(0.0002)
            self._control(wire.TapHeader.unpack(hb.tobytes()))
        self.credit_wait_s += _now() - t0

    def _check_deadline(self, t0: float, what: str) -> None:
        if _now() - t0 > self.cfg.timeout_s:
            self.abort(f"tap sender (rank {self.rank}): timed out after {self.cfg.timeout_s:.0f} s waiting for {what}")
