"""The drafter host's tap sidecar: receives micro-batches over MPI (``TapReceiver``) straight into the trainer's
shared-memory ring (``ShmTapRing``), and publishes each one there once it is complete and validated.

    mpirun ... python -m dflash_taps.receiver --tap-ring /dev/shm/dflash_taps_ring

The trainer (``ttml.models.dflash2.tap_ingest.TapIngest``) creates the ring and builds device-ready host tensors from
each published micro-batch on a background thread, then frees its slot; only then does this process re-credit the
senders for it. Pure Python + numpy + mpi4py: this process never touches the device.
"""

from __future__ import annotations

import argparse
import collections
import os
import signal
import sys
import time

from .shm_ring import ShmTapRing
from .transport import TapReceiver, TapsConfig, TapTransportError


def main() -> int:
    from mpi4py import MPI

    ap = argparse.ArgumentParser()
    ap.add_argument("--tap-ring", required=True, help="the trainer's shared-memory ring (it creates the file)")
    ap.add_argument("--tap-layers", default="7,23,51,67,83")
    ap.add_argument("--tap-site", default=TapsConfig.tap_site, help="must match the senders' (checked at HELLO)")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--seqs-per-mb", type=int, default=8)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--ring", type=int, default=3, help="slots in the trainer's ring (checked)")
    ap.add_argument(
        "--layout", choices=("rows", "device"), default="rows", help="slot layout (checked against the ring)"
    )
    ap.add_argument("--dp", type=int, default=1, help="--layout device: data-parallel replicas")
    ap.add_argument("--timeout-s", type=float, default=300.0, help="waits with nothing arriving (start-up, compile)")
    ap.add_argument("--stall-s", type=float, default=30.0, help="a partly arrived sequence must complete within this")
    ap.add_argument("--first-seq-id", type=int, default=0)
    a = ap.parse_args()

    comm = MPI.COMM_WORLD.Dup()
    rank = comm.Get_rank()
    cfg = TapsConfig(
        tap_layers=tuple(int(x) for x in a.tap_layers.split(",")),
        tap_site=a.tap_site,
        context=a.context,
        hidden=a.hidden,
        seqs_per_micro_batch=a.seqs_per_mb,
        blocks=a.blocks,
        timeout_s=a.timeout_s,
        layout=a.layout,
        dp=a.dp,
        stall_s=a.stall_s,
    )
    log = lambda *m: print(f"[taps-rx r{rank}]", *m, flush=True)
    progress = dict(published=0)

    def on_term(signum, _frame):
        # The job tears the sidecars down when prefill or the trainer ends: leave promptly and say where we were. The
        # loop only ever waits in short MPI polls, so this runs within milliseconds.
        log(f"terminated by signal {signum} after publishing {progress['published']} micro-batches")
        sys.stdout.flush()
        os._exit(128 + signum)  # not sys.exit: MPI_Finalize at exit would wait on the still-posted receives

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    ring = ShmTapRing(
        a.tap_ring,
        a.ring,
        cfg.seqs_per_micro_batch,
        cfg.num_taps,
        cfg.context,
        cfg.hidden,
        create=False,
        timeout_s=a.timeout_s,
        layout=a.layout,
        dp=a.dp,
    )
    rx = TapReceiver(
        comm,
        [r for r in range(comm.Get_size()) if r != rank],
        cfg,
        ring=a.ring,
        first_seq_id=a.first_seq_id,
        taps_buffers=ring.taps,
        on_poll=ring.beat,
    )
    try:
        return _serve(a, cfg, ring, rx, log, progress)
    except TapTransportError as e:  # this side failed or a sender aborted: every rank already knows
        log(f"stopped: {e}")
        sys.stdout.flush()
        os._exit(2)  # not a normal exit: MPI_Finalize would wait on the still-posted receives


def _serve(a, cfg, ring, rx, log, progress) -> int:
    rx.hello()
    log(f"senders ok: taps {rx.owner}, feeder rank {rx.feeder}; receiving into {a.tap_ring} ({a.ring} slots)")

    published = collections.deque()  # micro-batches the trainer has not consumed yet, oldest first
    stats = dict(mbs=0, recv_wait=0.0, slot_wait=0.0)

    def release_consumed():
        while published and ring.consumed() > published[0].mb_index:
            rx.release(published.popleft())  # reposts its slot's receives, re-credits the senders

    t0 = time.perf_counter()
    while True:
        # Every slot may still be held by the trainer: wait for it to consume one before waiting on the next.
        w0 = time.perf_counter()
        while not rx.next_is_posted() and not rx.stream_ended():
            release_consumed()
            rx.poll()
            ring.beat()
            if time.perf_counter() - w0 > a.timeout_s:
                rx.abort(f"the trainer consumed no micro-batch in {a.timeout_s:.0f} s (stalled?)")
            time.sleep(0.0005)
        stats["slot_wait"] += time.perf_counter() - w0
        mb = rx.next_micro_batch()
        if mb is None:
            break
        ring.publish(mb.mb_index, mb.seq_ids, mb.dataset_index, mb.valid_rows, mb.tokens)
        published.append(mb)
        progress["published"] += 1
        stats["recv_wait"] += mb.wait_s
        stats["mbs"] += 1
        release_consumed()
    dt = time.perf_counter() - t0
    n = stats["mbs"] * cfg.seqs_per_micro_batch
    log(
        f"published {stats['mbs']} micro-batches ({n} sequences) in {dt:.1f} s ({dt / max(n, 1):.4f} s/seq); "
        f"receive wait {stats['recv_wait']:.1f} s, waiting for the trainer to free a slot {stats['slot_wait']:.1f} s; "
        f"longest sequence assembly {rx.stats['stalled_max_s']:.2f} s (stall limit {cfg.stall_s:.0f} s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
