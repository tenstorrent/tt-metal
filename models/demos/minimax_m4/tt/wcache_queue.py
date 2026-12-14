# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared claim queue for the MoE FFN weight cache: any number of hosts build one cache directory together.

    python -m models.demos.minimax_m4.tt.wcache_queue --layers 4-67 --out <ROOT> --workers 4 [--min-avail-gb 110]

Every host runs this against the same --out (a shared filesystem, e.g. weka) and the same --queue-dir (claims; on
/data so hosts with a read-only --out, e.g. the sandbox, can still claim). Layers are handed out one at a time:

  * claim: os.mkdir(<QUEUE>/<key>/L<l>) is atomic, so exactly one worker wins a layer. The winner writes
    `owner` (host, pid, start) and touches `hb` every --heartbeat-s while it builds.
  * stale claim: no `hb` touch for --stale-s (a dead host or killed worker) and the layer is not complete. Any worker
    re-queues it with os.rename(L<l>, L<l>.dead.<host>.<pid>.<t>), which only one worker can win, then claims again.
  * build: tt/wcache_builder.py --layers <l> --workers 1 in a child process (it holds the layer's bf16 experts, so RAM
    is freed when it exits) into a private staging root <STAGE>/<host>-<pid>-L<l> (default <ROOT>/.staging), never the
    final dir, so a killed build can't leave a partial layer where ttnn's cache would load truncated files.
  * --publish-host H (for a host whose --out is read-only): the staged layer is rsynced to H:<ROOT>/.staging/... and
    renamed into place on H (ssh with --ssh-key), then the local copy is deleted.
  * publish: the staged layer<l> (with its .complete) is renamed into <ROOT>/<key>/layer<l>. A partial final dir left
    by an older non-queue build is renamed aside first. Then the staging root and the claim are removed.
  * memory: a worker only starts a layer when MemAvailable >= --peak-gb (+ --min-avail-gb headroom) plus what the
    host's running builds still need to reach --peak-gb (one layer peaks at ~120-125 GB RSS, measured 2026-12-14).

A host exits when no layer is left that it could claim; the cache is done when every layer has layer<l>/.complete.
Per-user NPROC in srun steps is 512: launch with `ulimit -u 1024 && srun --propagate=NPROC ...`.
"""

from __future__ import annotations

import argparse
import os
import resource
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HOST = socket.gethostname()


def _span(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def mem_avail_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return 0.0


def user_threads() -> int:
    """Threads of this uid on the host (what RLIMIT_NPROC counts)."""
    uid, n = str(os.getuid()), 0
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                st = (d / "status").read_text()
            except OSError:
                continue
            f = dict(l.split(":", 1) for l in st.splitlines() if ":" in l)
            if f.get("Uid", "").split()[:1] == [uid]:
                n += int(f.get("Threads", "1"))
    return n


RESERVE = "RESERVE"


def reserve(q: "Queue", layers: list[int], heartbeat_s: float) -> int:
    """Claim every unclaimed layer as RESERVE and keep their heartbeats fresh. Workers that predate RESERVE see
    nothing left to claim and exit after their current build; new workers take RESERVE claims. Ends when none
    are left."""
    for l in layers:
        c = q.q / f"L{l}"
        if q.done(l):
            continue
        try:
            c.mkdir()
        except FileExistsError:
            continue
        (c / "owner").write_text(f"{RESERVE} {HOST} {os.getpid()} {time.time():.0f}\n")
        (c / "hb").touch()
    while True:
        mine = [l for l in layers if q.reserved(l)]
        log(f"reserve: holding {len(mine)} layers {mine}")
        if not mine:
            return 0
        for l in mine:
            try:
                (q.q / f"L{l}" / "hb").touch()
            except FileNotFoundError:
                pass
        time.sleep(heartbeat_s)


def child_rss_gb() -> list[float]:
    """RSS (GB) of each running layer build: one entry per wcache_builder child, summed over its process tree."""
    page = os.sysconf("SC_PAGE_SIZE")
    kids: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            st = (d / "stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        pid = int(d.name)
        kids.setdefault(int(st[1]), []).append(pid)  # st[1] = ppid (fields after the comm)
        rss[pid] = int(st[21]) * page  # st[21] = rss pages

    def tree(pid: int) -> int:
        return rss.get(pid, 0) + sum(tree(c) for c in kids.get(pid, []))

    return [tree(c) / 1e9 for c in kids.get(os.getpid(), [])]


def log(msg: str) -> None:
    print(f"[wcache_queue {time.strftime('%H:%M:%S', time.gmtime())} {HOST}] {msg}", flush=True)


class Queue:
    def __init__(
        self, root: Path, key: str, stale_s: float, queue_dir: Path, stage_dir: Path | None, publish_host, ssh_key
    ):
        self.root, self.final = root, root / key
        self.q = queue_dir / key
        self.staging = stage_dir if stage_dir is not None else root / ".staging"
        self.stale_s, self.publish_host, self.ssh_key = stale_s, publish_host, ssh_key
        for d in [self.q, self.staging] + ([] if publish_host else [self.final]):
            d.mkdir(parents=True, exist_ok=True)

    def complete(self, l: int) -> bool:
        return (self.final / f"layer{l}" / ".complete").exists()

    def done(self, l: int) -> bool:
        """Published: the final .complete, or the claim kept with a `done` file. The kept claim makes a re-claim fail
        at the (server-side) mkdir even while another host's NFS/weka view of the final dir is still stale."""
        return (self.q / f"L{l}" / "done").exists() or self.complete(l)

    def claim(self, l: int) -> bool:
        """True if this worker now owns layer l."""
        c = self.q / f"L{l}"
        for _ in range(2):
            try:
                c.mkdir()
            except FileExistsError:
                if not self._steal_if_stale(l, c):
                    return False
                continue
            (c / "owner").write_text(f"{HOST} {os.getpid()} {time.time():.0f}\n")
            (c / "hb").touch()
            if self.complete(l):  # finished between our check and the claim
                self.release(l, done=True)
                return False
            return True
        return False

    def reserved(self, l: int) -> bool:
        try:
            return (self.q / f"L{l}" / "owner").read_text().startswith(RESERVE)
        except FileNotFoundError:
            return False

    def _steal_if_stale(self, l: int, c: Path) -> bool:
        if self.done(l):
            return False
        if self.reserved(l):  # held for a new-code worker by --reserve (to drain old workers): take it
            try:
                c.rename(self.q / f"L{l}.dead.{HOST}.{os.getpid()}.{time.time():.0f}")
            except (FileNotFoundError, OSError):
                return False
            return True
        try:
            age = time.time() - (c / "hb").stat().st_mtime
        except FileNotFoundError:  # claimed a moment ago, hb not written yet
            try:
                age = time.time() - c.stat().st_mtime
            except FileNotFoundError:
                return True  # released meanwhile: try mkdir again
            if age < 60:
                return False
        if age < self.stale_s:
            return False
        try:
            c.rename(self.q / f"L{l}.dead.{HOST}.{os.getpid()}.{time.time():.0f}")
        except (FileNotFoundError, OSError):
            return False  # another worker won the re-queue
        log(f"L{l}: re-queued a stale claim (no heartbeat for {age:.0f}s)")
        return True

    def heartbeat(self, l: int) -> None:
        try:
            os.utime(self.q / f"L{l}" / "hb")
        except FileNotFoundError:
            pass

    def release(self, l: int, done: bool = False) -> None:
        if done:
            (self.q / f"L{l}" / "done").write_text(f"{HOST} {os.getpid()} {time.time():.0f}\n")
        else:
            shutil.rmtree(self.q / f"L{l}", ignore_errors=True)

    def publish(self, l: int, staged_root: Path) -> None:
        src = staged_root / self.final.name / f"layer{l}"
        assert (src / ".complete").exists(), f"staged {src} has no .complete"
        if self.publish_host:
            return self._publish_remote(l, src)
        dst = self.final / f"layer{l}"
        if dst.exists():
            if (dst / ".complete").exists():
                log(f"L{l}: already published by someone else; dropping the staged copy")
                return
            aside = self.staging / f"partial-L{l}-{HOST}-{os.getpid()}-{time.time():.0f}"
            dst.rename(aside)
            shutil.rmtree(aside, ignore_errors=True)
            log(f"L{l}: removed a partial final dir (no .complete) before publishing")
        src.rename(dst)

    def _publish_remote(self, l: int, src: Path) -> None:
        h = self.publish_host
        ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"]
        if self.ssh_key:
            ssh += ["-i", self.ssh_key]
        rstage = f"{self.root}/.staging/{HOST}-{os.getpid()}-L{l}"
        t0 = time.time()
        subprocess.run(ssh + [h, f"mkdir -p {rstage}"], check=True, timeout=120)
        subprocess.run(
            ["rsync", "-a", "-e", " ".join(ssh), f"{src}/", f"{h}:{rstage}/layer{l}/"], check=True, timeout=7200
        )
        dst, aside = f"{self.final}/layer{l}", f"{self.root}/.staging/partial-L{l}-{HOST}-{os.getpid()}"
        script = (
            f"set -e; if [ -e {dst}/.complete ]; then echo ALREADY; rm -rf {rstage}; exit 0; fi; "
            f"if [ -e {dst} ]; then mv {dst} {aside} && rm -rf {aside}; fi; "
            f"mkdir -p {self.final}; mv {rstage}/layer{l} {dst}; rm -rf {rstage}; test -e {dst}/.complete && echo OK"
        )
        r = subprocess.run(ssh + [h, script], check=True, timeout=600, capture_output=True, text=True)
        log(f"L{l}: copied to {h} and renamed into place in {time.time() - t0:.0f}s ({r.stdout.strip()})")


def build_layer(q: Queue, l: int, args, out_root: Path) -> bool:
    stage = q.staging / f"{HOST}-{os.getpid()}-L{l}"
    shutil.rmtree(stage, ignore_errors=True)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "models.demos.minimax_m4.tt.wcache_builder",
        "--layers",
        str(l),
        "--out",
        str(stage),
        "--workers",
        "1",
        "--sp",
        str(args.sp),
        "--chunk",
        str(args.chunk),
    ]
    if args.config:
        cmd += ["--config", args.config]
    t0 = time.time()
    lf = open(q.staging / f"{HOST}-{os.getpid()}-L{l}-{time.strftime('%H%M%S', time.gmtime())}.log", "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    p.wait()
    lf.close()
    ok = p.returncode == 0
    if ok:
        try:
            q.publish(l, stage)
        except Exception as e:  # noqa: BLE001
            log(f"L{l}: publish FAILED {e!r}")
            ok = False
    shutil.rmtree(stage, ignore_errors=True)
    if ok:
        Path(lf.name).unlink(missing_ok=True)
    log(
        f"L{l}: {'built + published' if ok else f'FAILED rc={p.returncode} (log {lf.name})'} in {time.time() - t0:.0f}s"
    )
    return ok


def worker(q: Queue, layers: list[int], args, out_root: Path, slot: int, stats: dict, lock: threading.Lock) -> None:
    time.sleep(slot * args.stagger_s)  # stagger starts: the dequant peaks should not coincide
    while True:
        todo = [l for l in layers if not q.done(l)]
        if not todo:
            return
        got = None
        with lock:  # one claim attempt at a time per host (the RAM check below is per host)
            # A running build keeps growing to ~--peak-gb; count what the running ones still need.
            need = args.min_avail_gb + sum(max(0.0, args.peak_gb - rss) for rss in child_rss_gb())
            # RLIMIT_NPROC counts every thread of this uid on the host (srun steps: 1024): a build is ~115 threads.
            nlim = resource.getrlimit(resource.RLIMIT_NPROC)[0]
            if nlim != resource.RLIM_INFINITY and user_threads() + args.build_threads > 0.9 * nlim:
                need = float("inf")
            if mem_avail_gb() < need:
                got = -1
            else:
                for l in todo:
                    if q.claim(l):
                        got = l
                        break
        if got is None:  # everything left is claimed by live workers
            return
        if got == -1:
            time.sleep(30)
            continue
        log(f"slot {slot}: claimed L{got} (MemAvailable {mem_avail_gb():.0f} GB)")
        stop = threading.Event()

        def beat(l=got):
            while not stop.wait(args.heartbeat_s):
                q.heartbeat(l)

        hb = threading.Thread(target=beat, daemon=True)
        hb.start()
        try:
            ok = build_layer(q, got, args, out_root)
        finally:
            stop.set()
            hb.join()
        q.release(got, done=ok)
        with lock:
            stats["ok" if ok else "failed"].append(got)
        if not ok:
            stats["fail_streak"] += 1
            if stats["fail_streak"] >= 3:
                log(f"slot {slot}: 3 failures in a row, stopping this host")
                return
            time.sleep(10)
        else:
            stats["fail_streak"] = 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layers", required=True, help="global layers, e.g. 4-67 (non-MoE layers are skipped)")
    ap.add_argument("--out", required=True, help="shared cache root (PREFILL_TTNN_CACHE)")
    ap.add_argument("--workers", type=int, default=4, help="layers built at once on this host")
    ap.add_argument("--min-avail-gb", type=float, default=20.0, help="headroom kept free beyond the builds' peaks")
    ap.add_argument("--peak-gb", type=float, default=130.0, help="one layer build's peak RSS (measured ~120-125 GB)")
    ap.add_argument("--build-threads", type=int, default=130, help="threads one build adds (measured ~115)")
    ap.add_argument("--stale-s", type=float, default=900.0)
    ap.add_argument("--heartbeat-s", type=float, default=30.0)
    ap.add_argument("--stagger-s", type=float, default=60.0)
    ap.add_argument("--sp", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=5120)
    ap.add_argument(
        "--queue-dir",
        default="/data/handrews/minimax-m4-prefill/wcache_queue",
        help="claims (small files) shared by every host",
    )
    ap.add_argument("--stage-dir", default=None, help="local staging root (default <out>/.staging)")
    ap.add_argument("--publish-host", default=None, help="rsync + rename on this host (when --out is read-only here)")
    ap.add_argument("--ssh-key", default=None)
    ap.add_argument("--config", default="", help="test only: M4Config overrides")
    ap.add_argument(
        "--reserve", action="store_true", help="hold every unclaimed layer for new-code workers (drains old ones)"
    )
    a = ap.parse_args(argv)

    from models.demos.minimax_m4.reference.weights_source import load_config
    from models.demos.minimax_m4.tt.runners.adapters.minimax_m4 import weight_cache_key

    over = {k: int(v) for k, v in (kv.split("=") for kv in a.config.split(",") if kv)}
    cfg = load_config(**over)
    layers = [l for l in _span(a.layers) if cfg.is_moe(l)]
    out_root = Path(a.out)
    q = Queue(
        out_root,
        weight_cache_key(a.sp, 1),
        a.stale_s,
        Path(a.queue_dir),
        Path(a.stage_dir) if a.stage_dir else None,
        a.publish_host,
        a.ssh_key,
    )
    if a.reserve:
        return reserve(q, layers, a.heartbeat_s)
    log(
        f"{len(layers)} MoE layers, {sum(q.done(l) for l in layers)} already complete -> {q.final} "
        f"({a.workers} workers, min avail {a.min_avail_gb} GB, MemAvailable {mem_avail_gb():.0f} GB)"
    )
    stats, lock = {"ok": [], "failed": [], "fail_streak": 0}, threading.Lock()
    ts = [threading.Thread(target=worker, args=(q, layers, a, out_root, s, stats, lock)) for s in range(a.workers)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    left = [l for l in layers if not q.done(l)]
    log(
        f"host done in {time.time() - t0:.0f}s: built {sorted(stats['ok'])}, failed {sorted(stats['failed'])}; "
        f"cache still missing {len(left)} layers{(' ' + str(left)) if left else ''} (claimed by other hosts or failed)"
    )
    print(
        f"##### WCACHE QUEUE HOST DONE {HOST} built={len(stats['ok'])} failed={len(stats['failed'])} "
        f"missing={len(left)}",
        flush=True,
    )
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
