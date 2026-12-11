"""One prefill rank host's tap forwarder: reads the taps this rank's layers produce and sends them to the drafter's
receiver sidecar (``TapSender``), one sequence at a time.

    mpirun ... python -m dflash_taps.forwarder --stage 2 --layer-split 24,24,24,21 --reader d2h ... : \\
               ... python -m dflash_taps.receiver --layout device --dp 4 ...

Tap ``L`` is layer ``L + 1``'s pre-attention input, so the rank holding layer ``L + 1`` owns it
(``layout.tap_owners``); stage 0 also feeds the token ids. Every forwarder runs as one rank of the taps MPI world, the
receiver as its last rank.

Readers (``--reader``):
- ``d2h``: the prefill runner's D2H stream services, one per owned tap, ``<service-prefix><L>`` (``k31_tap_<L>``), each
  delivering one sequence's ``[C, H]`` bf16 per transfer (``read_into``, GIL released). Imports ttnn.
- ``synthetic``: ``synthetic.fill_tap_finite`` per (sequence, tap), with optional per-sequence delay and jitter and
  failure injection (tests).

With ``--layout device`` each tap is cut into its TP column segments here (``layout.to_segments``), on the prefill
host, so the drafter host never rearranges taps. Reads, segment cuts and MPI sends of consecutive sequences overlap:
one thread per owned tap reads and cuts while the main thread drives MPI.

``--sink dump`` runs without MPI or a receiver: it reads every sequence (keeping the TapGate moving), saves the
``--dump-seqs`` ones, then keeps draining until no transfer arrives for ``--drain-idle-s`` (the runner may push more
than ``--sequences``), and exits 0. For collecting taps to train on offline.

Fail-fast: a read (or cut) of one sequence that takes longer than ``--stall-s`` (``--timeout-s`` for the first
sequence, which waits for the runner's compile) aborts every rank of the taps world, naming the stage, sequence and
tap. Pure Python + numpy + mpi4py, plus ttnn for ``--reader d2h``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import synthetic
from .layout import tap_owners, to_segments
from .transport import SeqMeta, TapSender, TapsConfig, TapTransportError


class SyntheticReader:
    """``synthetic.fill_tap_finite`` taps. ``delay_s`` (+ uniform ``jitter_s``) per read imitates prefill's pace;
    ``stall_at`` blocks forever at that sequence and ``die_at`` exits the process there (fail-fast tests)."""

    def __init__(self, tap_idx, delay_s=0.0, jitter_s=0.0, seed=0, stall_at=-1, die_at=-1):
        self.t, self.delay_s, self.jitter_s = tap_idx, delay_s, jitter_s
        self.rng = np.random.default_rng(seed + 1000 * tap_idx)
        self.stall_at, self.die_at = stall_at, die_at

    def read_into(self, seq_id: int, out: np.ndarray) -> None:
        if seq_id == self.die_at:
            print(f"[fwd] synthetic reader: dying at seq {seq_id} (test)", flush=True)
            os._exit(9)
        if seq_id == self.stall_at:
            print(f"[fwd] synthetic reader: stalling at seq {seq_id} (test)", flush=True)
            threading.Event().wait()
        time.sleep(self.delay_s + self.jitter_s * self.rng.random())
        synthetic.fill_tap_finite(out, seq_id, self.t)


class D2HReader:
    """The prefill runner's D2H stream service for one tap: one ``[C, H]`` transfer per sequence."""

    def __init__(self, service_id, nbytes, timeout_ms):
        import ttnn

        self.svc = ttnn.D2HStreamService.connect(service_id, timeout_ms=timeout_ms)
        if self.svc.payload_size_bytes() != nbytes:
            raise ValueError(
                f"service {service_id} sends {self.svc.payload_size_bytes()} B per transfer, expected {nbytes}"
            )

    def read_into(self, seq_id: int, out: np.ndarray) -> None:
        self.svc.read_into(out.reshape(-1).view(np.uint8))


class TapGate:
    """The prefill runner's flow control: transfers drained per service (min over services), in a shared-memory
    counter the runner reads before each replay. The first ``eager + skip`` transfers are warm-up and are dropped."""

    def __init__(self, done_path, eager_path):
        self.done_path = done_path
        self.eager_path = eager_path
        self.drained = 0
        self._publish()

    def _publish(self) -> None:
        tmp = self.done_path + ".tmp"
        self.done = np.memmap(tmp, dtype=np.int64, mode="w+", shape=(1,))
        self.done[0] = self.drained
        self.done.flush()
        os.replace(tmp, self.done_path)
        self._inode = os.stat(self.done_path).st_ino

    def bump(self) -> None:
        self.drained += 1
        try:
            ours = os.stat(self.done_path).st_ino == self._inode
        except FileNotFoundError:
            ours = False
        if ours:
            self.done[0] = self.drained
            self.done.flush()
        else:
            # The runner's tap setup removes a stale counter when it exports its services, so a forwarder that
            # connects as soon as they appear can lose the one it just made; the runner would then never see a drain.
            self._publish()

    def eager(self):
        return int(np.fromfile(self.eager_path, dtype=np.int64)[0]) if os.path.exists(self.eager_path) else None


class PartsWriter:
    """``--dump-parts``: trace entry ``n``'s owned taps, trimmed to its sequence's length, as
    ``<dir>/<seq_id>.tap<L>.npy`` (written to a temporary name, then renamed), skipping filler entries. Before writing
    a sequence no other stage has started yet, it waits while parts of ``max_seqs`` sequences are on disk (the
    assembler deletes them once it has joined them), so a stalled assembler holds the prefill back through the TapGate
    instead of filling the disk."""

    def __init__(self, out_dir, trace, max_seqs: int, log, poll_s: float = 0.5):
        from .schedule import FILLER, load

        self.dir = out_dir
        self.seqs = load(trace)[0]
        self.filler = FILLER
        self.max_seqs = max_seqs
        self.poll_s = poll_s
        self.log = log
        os.makedirs(out_dir, exist_ok=True)

    def in_flight(self) -> set:
        return {f.split(".", 1)[0] for f in os.listdir(self.dir) if ".tap" in f and not f.endswith(".tmp")}

    def write(self, n: int, taps: dict) -> None:
        if n >= len(self.seqs) or self.seqs[n]["seq_id"] == self.filler:
            return
        sid, length = int(self.seqs[n]["seq_id"]), int(self.seqs[n]["length"])
        t0 = time.perf_counter()
        # Only a new sequence counts against the cap: a sequence another stage has started must be completed, or every
        # stage would wait on the others' sequences.
        while str(sid) not in (busy := self.in_flight()) and len(busy) >= self.max_seqs:
            time.sleep(self.poll_s)
        waited = time.perf_counter() - t0
        if waited > 5:
            self.log(f"seq {sid}: waited {waited:.0f} s for the assembler ({self.max_seqs} sequences in flight)")
        for layer, x in taps.items():
            dst = os.path.join(self.dir, f"{sid}.tap{layer}.npy")
            tmp = dst + ".tmp"
            with open(tmp, "wb") as f:
                np.save(f, x[:length])
            os.replace(tmp, dst)


def dump_main(a, layers, owned) -> int:
    """``--sink dump``: read, save and drain; no MPI, no receiver."""
    log = lambda *m: print(f"[fwd s{a.stage} dump]", *m, flush=True)
    if a.reader == "d2h":
        readers = {
            t: D2HReader(f"{a.service_prefix}{layers[t]}", a.context * a.hidden * 2, int(a.timeout_s * 1000))
            for t in owned
        }
    else:
        readers = {
            t: SyntheticReader(t, a.delay_s, a.jitter_s, seed=a.stage, stall_at=a.stall_at, die_at=a.die_at)
            for t in owned
        }
    log(f"connected to taps {[layers[t] for t in owned]} ({a.reader})")
    gate = TapGate(a.tap_gate, a.tap_gate_eager) if a.tap_gate else None
    scratch = {t: np.empty((a.context, a.hidden), np.uint16) for t in owned}
    dump = {int(x) for x in a.dump_seqs.split(",") if x} if a.dump_dir else set()
    if a.dump_dir:
        os.makedirs(a.dump_dir, exist_ok=True)
    parts = PartsWriter(a.dump_parts, a.schedule_trace, a.max_parts_seqs, log) if a.dump_parts else None

    def read_all(n, limit):
        """Read sequence ``n`` of every owned tap (one thread per tap); False if any read is still blocked at
        ``limit`` seconds."""
        errs = {}

        def work(t):
            try:
                readers[t].read_into(n, scratch[t])
            except Exception as e:  # noqa: BLE001
                errs[t] = e

        ths = [threading.Thread(target=work, args=(t,), daemon=True) for t in owned]
        for th in ths:
            th.start()
        for th in ths:
            th.join(limit)
        if errs:
            raise RuntimeError(f"stage {a.stage}: reading seq {n} failed: {errs}")
        return not any(th.is_alive() for th in ths)

    if gate is not None:  # the runner's eager transfers and warm-up replays
        while True:
            eager = gate.eager()
            if eager is not None and gate.drained >= eager + a.skip_replays:
                break
            if not read_all(-1000 - gate.drained, a.timeout_s):  # (-1 is the synthetic reader's die_at default)
                log(f"a warm-up read stalled for {a.timeout_s:.0f} s")
                return 2
            gate.bump()
        log(f"dropped {gate.drained} warm-up transfer(s) per service")
    t0 = time.perf_counter()
    for n in range(a.sequences):
        if not read_all(n, a.timeout_s if n == 0 else a.stall_s):
            log(f"seq {n} stalled")
            return 2
        if parts is not None:
            parts.write(n, {layers[t]: scratch[t] for t in owned})
        if gate is not None:
            gate.bump()
        if n in dump:
            for t in owned:
                np.save(os.path.join(a.dump_dir, f"seq{n}_tap{layers[t]}.npy"), scratch[t])
            log(f"seq {n}: saved taps {[layers[t] for t in owned]}")
    log(f"read {a.sequences} sequences in {time.perf_counter() - t0:.1f} s")
    extra = 0
    while read_all(a.sequences + extra, a.drain_idle_s):
        extra += 1
        if gate is not None:
            gate.bump()
    log(f"drained {extra} more transfer(s); none for {a.drain_idle_s:.0f} s: done")
    sys.stdout.flush()
    os._exit(0)  # a read thread is still blocked on the service


def main() -> int:
    import faulthandler

    # A forwarder the job stops (SIGTERM from mpirun) prints where it was blocked first.
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, help="this host's prefill pipeline rank")
    ap.add_argument("--layer-split", required=True, help="layers per prefill rank, e.g. 24,24,24,21")
    ap.add_argument("--tap-layers", default="7,23,51,67,83")
    ap.add_argument("--tap-site", default=TapsConfig.tap_site)
    ap.add_argument("--sequences", type=int, required=True)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--hidden", type=int, default=7168)
    ap.add_argument("--seqs-per-mb", type=int, default=8)
    ap.add_argument("--layout", choices=("rows", "device"), default="device")
    ap.add_argument("--blocks", type=int, default=8, help="rows layout: row blocks; device layout: the drafter's TP")
    ap.add_argument("--dp", type=int, default=4, help="device layout: the drafter's DP")
    ap.add_argument("--timeout-s", type=float, default=1800.0, help="the first sequence's read, credit waits")
    ap.add_argument("--stall-s", type=float, default=30.0, help="any later sequence's read and cut")
    ap.add_argument("--reader", choices=("d2h", "synthetic"), default="d2h")
    ap.add_argument("--service-prefix", default="k31_tap_")
    ap.add_argument("--tap-gate", default="", help="d2h: TapGate counter path (e.g. /dev/shm/k31_tap_done); '' = none")
    ap.add_argument("--tap-gate-eager", default="/dev/shm/k31_tap_eager")
    ap.add_argument("--skip-replays", type=int, default=0, help="d2h: warm-up replay transfers to drop after the eager")
    ap.add_argument("--tokens-npy", default="", help="[M, C] int32 token ids, row n %% M for sequence n (feeder)")
    ap.add_argument("--tokens-golden", default="", help="golden trace dir: its metadata token_ids for every sequence")
    ap.add_argument(
        "--schedule-trace",
        default="",
        help="a dflash_taps.schedule trace: sequence n is its n-th entry (dataset_index = seq_id, valid_rows = "
        "length, tokens past the length 0); --sequences defaults to its length",
    )
    ap.add_argument("--delay-s", type=float, default=0.0, help="synthetic: per-sequence read time")
    ap.add_argument("--jitter-s", type=float, default=0.0)
    ap.add_argument("--start-lag-s", type=float, default=0.0, help="synthetic: sleep before the first read (skew)")
    ap.add_argument("--stall-at", type=int, default=-1)
    ap.add_argument("--die-at", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=4, help="segment-cut threads per tap")
    ap.add_argument("--stats-json", default="")
    ap.add_argument("--dump-dir", default="", help="save the taps of --dump-seqs as seq<n>_tap<L>.npy ([C, H] uint16)")
    ap.add_argument("--dump-seqs", default="0", help="comma-separated sequence ids")
    ap.add_argument("--sink", choices=("mpi", "dump"), default="mpi", help="dump: no receiver, save --dump-seqs only")
    ap.add_argument("--drain-idle-s", type=float, default=300.0, help="dump: stop after this long without a transfer")
    ap.add_argument(
        "--dump-parts",
        default="",
        help="dump: write every trace sequence's owned taps, trimmed to its length, as <dir>/<seq_id>.tap<L>.npy "
        "(dflash_taps.assemble joins them into one file per sequence)",
    )
    ap.add_argument("--max-parts-seqs", type=int, default=64, help="dump-parts: wait while this many sequences are in")
    a = ap.parse_args()
    layers = tuple(int(x) for x in a.tap_layers.split(","))
    split = [int(x) for x in a.layer_split.split(",")]
    owned = [t for t, r in enumerate(tap_owners(layers, split)) if r == a.stage]
    if a.sink == "dump":
        if not (a.dump_dir or a.dump_parts):
            ap.error("--sink dump needs --dump-dir or --dump-parts")
        if a.dump_parts and not a.schedule_trace:
            ap.error("--dump-parts needs --schedule-trace (the sequence ids and lengths)")
        if not owned:
            print(f"[fwd s{a.stage} dump] owns no taps of {layers} under {split}: nothing to do", flush=True)
            return 0
        return dump_main(a, layers, owned)

    from mpi4py import MPI

    comm = MPI.COMM_WORLD.Dup()
    rank = comm.Get_rank()
    receiver = comm.Get_size() - 1
    log = lambda *m: print(f"[fwd s{a.stage} r{rank}]", *m, flush=True)
    sent = {"n": 0}

    def on_signal(signum, _frame):
        log(f"terminated by signal {signum} after {sent['n']} sequences")
        sys.stdout.flush()
        os._exit(128 + signum)  # MPI_Finalize would wait on the posted Isends

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    feeder = a.stage == 0
    if not owned and not feeder:
        log(f"layer split {split}: stage {a.stage} owns no taps and does not feed tokens; nothing to send")
    cfg = TapsConfig(
        tap_layers=layers,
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
    cfg.check()
    tx = TapSender(comm, receiver, cfg, owned, feeder=feeder, pool_seqs=4)
    tx.hello()
    log(f"hello sent: taps {[layers[t] for t in owned]}, feeder {feeder}, layout {a.layout}, reader {a.reader}")

    shape = (a.context, a.hidden)
    if a.reader == "d2h":
        readers = {
            t: D2HReader(f"{a.service_prefix}{layers[t]}", a.context * a.hidden * 2, int(a.timeout_s * 1000))
            for t in owned
        }
    else:
        readers = {
            t: SyntheticReader(t, a.delay_s, a.jitter_s, seed=a.stage, stall_at=a.stall_at, die_at=a.die_at)
            for t in owned
        }
    tokens = None
    sched = None
    if a.schedule_trace:
        from .schedule import load as load_schedule

        sched, tokens = load_schedule(a.schedule_trace)
        tokens = tokens.copy()
        for i, e in enumerate(sched):
            tokens[i, e["length"] :] = 0
        log(f"schedule trace {a.schedule_trace}: {len(sched)} sequences")
    elif a.tokens_npy:
        tokens = np.load(a.tokens_npy).astype(np.int32)
    elif a.tokens_golden:
        with open(os.path.join(a.tokens_golden, "metadata.json")) as f:
            tokens = np.asarray(json.load(f)["token_ids"][: a.context], dtype=np.int32)[None, :]

    gate = TapGate(a.tap_gate, a.tap_gate_eager) if a.tap_gate else None
    scratch = {t: np.empty(shape, np.uint16) for t in owned}
    if gate is not None:  # drop the runner's eager transfers and warm-up replays, every service in lockstep
        t_skip = time.perf_counter()
        while True:
            eager = gate.eager()
            if eager is not None and gate.drained >= eager + a.skip_replays:
                break
            for t, r in readers.items():
                r.read_into(-1, scratch[t])
            gate.bump()
        log(f"dropped {gate.drained} warm-up transfer(s) per service in {time.perf_counter() - t_skip:.1f} s")

    dump = {int(x) for x in a.dump_seqs.split(",") if x} if a.dump_dir else set()
    if dump:
        os.makedirs(a.dump_dir, exist_ok=True)
    cut_pool = ThreadPoolExecutor(max(1, a.threads * len(owned)))
    stats = dict(read_s={layers[t]: 0.0 for t in owned}, cut_s={layers[t]: 0.0 for t in owned}, wait_s=0.0)
    if a.start_lag_s:
        time.sleep(a.start_lag_s)
    t_first = None
    try:
        for n in range(a.sequences):
            if sched is not None:
                meta = SeqMeta(sched[n]["seq_id"], min(sched[n]["length"], a.context), n % 4)
            else:
                meta = synthetic.meta(n, cfg) if a.reader == "synthetic" else SeqMeta(n, a.context, n % 4)
            if feeder:
                ids = (
                    tokens[n % len(tokens)]
                    if tokens is not None
                    else synthetic.tokens(n, cfg)
                    if a.reader == "synthetic"
                    else np.zeros(a.context, np.int32)
                )
                tx.send_tokens(n, meta, ids)
            bufs = {t: tx.acquire() for t in owned}
            errs = {}

            def work(t):
                try:
                    r0 = time.perf_counter()
                    if a.layout == "device":
                        readers[t].read_into(n, scratch[t])
                        r1 = time.perf_counter()
                        to_segments(scratch[t], bufs[t].reshape(cfg.blocks, a.context, -1), cut_pool)
                    else:
                        readers[t].read_into(n, bufs[t])
                        r1 = time.perf_counter()
                    stats["read_s"][layers[t]] += r1 - r0
                    stats["cut_s"][layers[t]] += time.perf_counter() - r1
                except Exception as e:  # noqa: BLE001  (reported by the main thread)
                    errs[t] = e

            ths = [threading.Thread(target=work, args=(t,), daemon=True) for t in owned]
            w0 = time.perf_counter()
            limit = a.timeout_s if t_first is None else a.stall_s
            for th in ths:
                th.start()
            for t, th in zip(owned, ths):
                while th.is_alive():  # keep the previous sequence's sends moving while this one is read
                    tx._reap()
                    tx.poll()  # the receiver's ABORT stops this rank even while a read is blocked
                    th.join(0.001)
                    if time.perf_counter() - w0 > limit:
                        tx.abort(
                            f"stage {a.stage}: reading tap {layers[t]} of seq {n} stalled for {limit:.0f} s "
                            f"(prefill hung, or its D2H service stopped)"
                        )
            stats["wait_s"] += time.perf_counter() - w0
            if errs:
                tx.abort(f"stage {a.stage}: reading seq {n} failed: {errs}")
            if gate is not None:
                gate.bump()
            if n in dump:  # [C, H] as read (before the segment cut), for PCC against the target's golden taps
                for t in owned:
                    src = scratch[t] if a.layout == "device" else bufs[t]
                    np.save(os.path.join(a.dump_dir, f"seq{n}_tap{layers[t]}.npy"), src)
            if t_first is None:
                t_first = time.perf_counter()
            for t in owned:
                tx.submit(n, t, meta, bufs[t])
            sent["n"] = n + 1
            if (n + 1) % (8 * a.seqs_per_mb) == 0:
                log(f"seq {n}: {(time.perf_counter() - t_first) / max(n, 1):.4f} s/seq since the first")
        tx.end(a.sequences - 1)
    except TapTransportError as e:
        log(f"stopped: {e}")
        os._exit(2)  # a read thread may still be blocked, and MPI_Finalize would wait on the posted Isends
    dt = time.perf_counter() - t_first
    k = max(a.sequences, 1)
    stats.update(
        sequences=a.sequences,
        s_per_seq_after_first=dt / max(a.sequences - 1, 1),
        credit_wait_s=tx.credit_wait_s,
        pool_wait_s=tx.pool_wait_s,
        read_ms_per_seq={L: 1e3 * v / k for L, v in stats["read_s"].items()},
        cut_ms_per_seq={L: 1e3 * v / k for L, v in stats["cut_s"].items()},
        send_gbps=(a.sequences - 1) * len(owned) * a.context * a.hidden * 2 / 1e9 / max(dt, 1e-9),
    )
    log(
        f"sent {a.sequences} sequences of taps {[layers[t] for t in owned]}: {stats['s_per_seq_after_first']:.4f} s/seq "
        f"after the first ({stats['send_gbps']:.2f} GB/s); read ms/seq {stats['read_ms_per_seq']}, cut ms/seq "
        f"{stats['cut_ms_per_seq']}; credit wait {tx.credit_wait_s:.1f} s, pool wait {tx.pool_wait_s:.1f} s"
    )
    if a.stats_json:
        with open(a.stats_json, "w") as f:
            json.dump(stats, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
