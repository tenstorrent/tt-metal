"""Transport self-test under mpirun: ranks 0..S-1 are synthetic senders (taps round-robin, rank 0 feeds tokens), the
last rank is the receiver.

    mpirun -np 3 python -m dflash_taps.selftest --mode exact
    mpirun -np 6 --host a:5,b:1 python -m dflash_taps.selftest --mode throughput --context 8192 --hidden 7168

Modes:
  exact       every byte of every micro-batch checked (small shapes by default)
  slow        the receiver holds micro-batch 0 for --hold-s seconds without calling MPI; every sender must stall
              meanwhile (on a credit, or on its buffer pool once its sends can no longer complete), and none may get
              more than ring*N sequences ahead of the receiver (the credit window)
  kill        the receiver exits abruptly after one micro-batch; senders must fail within --timeout-s (or MPI tears
              the job down)
  throughput  real shapes, CRC spot checks only; prints s/seq and GB/s at the receiver
  seeded      throughput, but every tap is the synthetic pattern made finite bf16 (``synthetic.fill_tap_finite``):
              the same bytes on every run, for runs that must train identically. Each sender precomputes its taps for
              --seeded-period sequences before HELLO and sends sequence n as sequence n % period (no per-send fill)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from mpi4py import MPI

from . import synthetic
from .transport import TapReceiver, TapSender, TapsConfig, TapTransportError


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("exact", "slow", "kill", "throughput", "seeded"), default="exact")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=896)
    ap.add_argument("--taps", type=int, default=5)
    ap.add_argument("--tap-site", default=TapsConfig.tap_site)
    ap.add_argument("--tap-layers", default="7,23,51,67,83", help="must match the receiver's (checked at HELLO)")
    ap.add_argument(
        "--owners",
        default="",
        help="sender rank of each tap index, comma-separated (production split: 0,1,2,2,3 = 7 | 23 | 51,67 | 83); "
        "default round-robin",
    )
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--seqs-per-mb", type=int, default=8)
    ap.add_argument("--micro-batches", type=int, default=6)
    ap.add_argument("--ring", type=int, default=3)
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--hold-s", type=float, default=5.0)
    ap.add_argument("--seeded-period", type=int, default=24, help="--mode seeded: distinct sequences per sender")
    a = ap.parse_args()

    comm = MPI.COMM_WORLD.Dup()
    rank, size = comm.Get_rank(), comm.Get_size()
    receiver = size - 1
    senders = list(range(receiver))
    cfg = TapsConfig(
        tap_layers=tuple(int(x) for x in a.tap_layers.split(","))[: a.taps],
        tap_site=a.tap_site,
        context=a.context,
        hidden=a.hidden,
        seqs_per_micro_batch=a.seqs_per_mb,
        blocks=a.blocks,
        timeout_s=a.timeout_s,
        crc_every=64 if a.mode in ("throughput", "seeded") else 1,
    )
    total = a.micro_batches * a.seqs_per_mb
    log = lambda *m: print(f"[taps r{rank}]", *m, flush=True)

    if rank == receiver:
        rx = TapReceiver(comm, senders, cfg, ring=a.ring)
        rx.hello()
        t0 = time.perf_counter()
        got = 0
        waits = []
        while True:
            mb = rx.next_micro_batch()
            if mb is None:
                break
            waits.append(mb.wait_s)
            if a.mode == "exact":
                synthetic.check_micro_batch(mb, cfg)
            if a.mode == "slow" and mb.mb_index == 0:
                time.sleep(a.hold_s)
            if a.mode == "kill":
                log("receiver exiting abruptly after micro-batch 0")
                sys.stdout.flush()
                os._exit(3)
            got += 1
            rx.release(mb)
        dt = time.perf_counter() - t0
        seqs = got * a.seqs_per_mb
        nbytes = seqs * cfg.num_taps * cfg.context * cfg.hidden * 2
        log(
            f"received {got} micro-batches ({seqs} sequences) in {dt:.2f} s: {dt / max(seqs, 1):.4f} s/seq, "
            f"{nbytes / dt / 1e9:.2f} GB/s; mean wait per micro-batch {np.mean(waits):.3f} s"
        )
        ok = got == a.micro_batches
        log("PASS" if ok else f"FAIL: expected {a.micro_batches} micro-batches")
        return 0 if ok else 1

    owners = [int(x) for x in a.owners.split(",")] if a.owners else [t % len(senders) for t in range(cfg.num_taps)]
    owned = [t for t in range(cfg.num_taps) if owners[t] == rank]
    seeded = {}
    if a.mode == "seeded":
        for n in range(min(a.seeded_period, total)):
            for t in owned:
                seeded[n, t] = np.empty((cfg.context, cfg.hidden), np.uint16)
                synthetic.fill_tap_finite(seeded[n, t], n, t)
    tx = TapSender(comm, receiver, cfg, owned, feeder=(rank == 0))
    tx.hello()
    max_ahead = 0
    window = a.ring * a.seqs_per_mb
    try:
        for n in range(total):
            m = synthetic.meta(n, cfg)
            if tx.feeder:
                tx.send_tokens(n, m, synthetic.tokens(n, cfg))
            for t in owned:
                if a.mode == "seeded":  # sent in place: read-only, so in flight any number of times
                    tx.submit(n, t, m, seeded[n % a.seeded_period, t])
                    continue
                buf = tx.acquire()
                if a.mode != "throughput":
                    synthetic.fill_tap(buf, n, t)
                # throughput: send whatever the pool buffer holds (like mpi_tap_bw.c), so the sender's pattern
                # generation does not bound the measurement; CRC spot checks still cover the bytes.
                tx.submit(n, t, m, buf)
            if a.mode == "slow" and n < window:
                max_ahead = max(max_ahead, tx.credited)
        tx.end(total - 1)
    except TapTransportError as e:
        log(f"sender stopped: {e}")
        return 2
    if a.mode == "slow":
        stalled = tx.credit_wait_s + tx.pool_wait_s
        log(
            f"stalled {stalled:.2f} s (credit {tx.credit_wait_s:.2f}, pool {tx.pool_wait_s:.2f}) while the receiver held "
            f"{a.hold_s} s; credits before the hold reached seq {max_ahead} (window {window})"
        )
        if stalled < 0.8 * a.hold_s or max_ahead != window - 1:
            log("FAIL: the sender did not stall inside the credit window")
            return 1
    log(
        f"sent {total} sequences of taps {owned}; credit wait {tx.credit_wait_s:.2f} s, pool wait {tx.pool_wait_s:.2f} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
