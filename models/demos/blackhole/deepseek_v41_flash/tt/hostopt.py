# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side serial work of a speculative round, made cheaper without changing a single result bit.

Every switch is an environment variable, default OFF (the shipped path is untouched when unset):

    DSV41_HOSTOPT_FORCE=1     SpecDecoder.set_force: skip the re-upload when the value is unchanged
    DSV41_HOSTOPT_ENGRAM=1    Engram n-gram hash (numpy, gathers only what is read) + table gather / fp8 dequant (LUT, preallocated buffers, written straight into the packed upload)
    DSV41_HOSTOPT_PACK=1      (with ENGRAM) the two host tensors of the packed upload are built once and refilled in place; sampler params: only the uniforms are rebuilt per round
    DSV41_HOSTOPT_READBACK=1  the read-back is enqueued right behind the trace (hidden under the device time): one synchronize instead of two
    DSV41_HOSTOPT_POST=1      vectorised post-process loop of AdaptiveSpec.run / SpecRunner.run
    DSV41_HOSTOPT_WARM=1      keep the round thread's core out of the deep idle state (idle-priority busy loop pinned to the same core)
    DSV41_HOSTOPT_ROWS_NT=N   (with ENGRAM) the Engram dequant while torch runs one intra-op thread (vLLM sets 1 before serving: ``set_torch_threads_for_runtime``): the block sizes above
                              LUT16_MAX_T[_WARM] take the torch path, which only beats the LUT through its thread pool. N=1: the LUT path at every block size; N>1: the torch path with N
                              threads for that call only (CPU bench, B=16: 2.9 / 4.2 ms on one thread -> LUT 1.2 / 1.7-1.9, N=16 1.0 / 1.1 at k=3 / k=5)
    DSV41_HOSTOPT_PREFETCH=1  (with ENGRAM + PACK; server path) the host half of the NEXT round's feed (n-gram hash without cache writes + Engram table gather / fp8 dequant, the ~2 ms of ``r_prep``) runs on a
                              helper thread from the end of ``propose_draft_tokens`` (the block the plugin will offer is known there) while the engine does its scheduling / input build; ``_feed`` takes the
                              result when the block (tokens, positions, live-set epoch) is identical to the prediction, else computes as before (a miss costs nothing but helper CPU). Bit-identical inputs.

Test / benchmark hooks (never needed in production):

    DSV41_HOSTOPT_CYCLE=none,all,allnw   the switch set changes every DSV41_HOSTOPT_WIN rounds (default 4) of a spec pass, cycling through the list ('none', 'all', 'allnw' = all but WARM, or items joined
                                         by '+', e.g. 'engram+pack'): modes are measured interleaved on the SAME token stream (a fresh prefill after a spec pass hangs the compile pass of the next
                                         one, so passes of one process cannot be compared)
    DSV41_HOSTOPT_SAMPLE_WIN=16          rounds alternate greedy / sampled (DSV41_HOSTOPT_SAMPLE=T:top_k:top_p, default 1.0:0:0.95; generator seeded 1234 per pass), like the round timeline's windows
    DSV41_HOSTOPT_DUMP=<path>            at the end of every spec pass write <path>.<n>.json: tokens, accepted counts, per-round (end time, k, mode, sampled) and, with DSV41_HOSTOPT_FULL=1,
                                         every round's block / accepted ids / drafts / confidences (bit-exactness proofs: dsv4-logs/host_opt/compare.py)
"""

import os
import threading
import time

import numpy as np
import torch

ITEMS = ("FORCE", "ENGRAM", "PACK", "READBACK", "POST", "WARM", "PREFETCH")
ACTIVE = {n: os.environ.get(f"DSV41_HOSTOPT_{n}", "0") == "1" for n in ITEMS}
CYCLE = [m for m in os.environ.get("DSV41_HOSTOPT_CYCLE", "").split(",") if m]
WIN = int(os.environ.get("DSV41_HOSTOPT_WIN", "4"))
SAMPLE_WIN = int(os.environ.get("DSV41_HOSTOPT_SAMPLE_WIN", "0"))
CUR_MODE = "env"
_ST = {"armed": False, "n": 0, "gen": None, "t0": 0.0}
_REC, _TIMES = [], []


def on(name):
    return ACTIVE[name]


_WARM = {"proc": None, "mask": None, "cpu": None, "stopped": False, "tids": set()}


def warm_start():
    """DSV41_HOSTOPT_WARM=1: keep the core of the round loop out of the deep idle state. The host thread sleeps ~50 ms of every ~55 ms round inside the device wait; on these hosts (AMD EPYC, acpi_idle C2:
    0.8 ms exit latency, the core's caches are lost) every host phase then runs cold (the same Engram hash takes 0.55 ms after a sleep, 0.29 ms after a busy wait, 0.13 ms back to back). A SCHED_IDLE busy
    loop pinned to the same core (a separate process: no GIL, it never runs while the round thread is runnable) keeps the core out of C2. Numerically a no-op.
    """
    import signal
    import subprocess

    p = _WARM["proc"]
    if p is not None:
        if _WARM["stopped"]:
            os.sched_setaffinity(0, {_WARM["cpu"]})
            os.kill(p.pid, signal.SIGCONT)
            _WARM["stopped"] = False
            _WARM["tids"] = {threading.get_ident()}
        elif threading.get_ident() not in _WARM["tids"]:
            # (server) a round thread other than the one that started the spinner: pin it to the same core too
            os.sched_setaffinity(0, {_WARM["cpu"]})
            _WARM["tids"].add(threading.get_ident())
            print(
                f"HOSTOPT_WARM: round thread {threading.current_thread().name} (ident {threading.get_ident()}) pinned to cpu {_WARM['cpu']}",
                flush=True,
            )
        return
    with open("/proc/thread-self/stat") as f:
        cpu = int(f.read().rsplit(")", 1)[1].split()[36])  # field 39: the core this thread runs on now
    _WARM["mask"], _WARM["cpu"] = os.sched_getaffinity(0), cpu
    _WARM["tids"] = {threading.get_ident()}
    print(
        f"HOSTOPT_WARM: round thread {threading.current_thread().name} (ident {threading.get_ident()}, pid {os.getpid()}) pinned to cpu {cpu}",
        flush=True,
    )
    os.sched_setaffinity(0, {cpu})  # the calling thread only
    try:
        _WARM["proc"] = subprocess.Popen(
            [
                "chrt",
                "-i",
                "0",
                "taskset",
                "-c",
                str(cpu),
                "sh",
                "-c",
                f"while kill -0 {os.getpid()} 2>/dev/null; do :; done",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        os.sched_setaffinity(0, _WARM["mask"])


def warm_stop():
    """(pause, not kill: a mode cycle switches it on and off every few rounds; the spinner is gone when the process ends)"""
    import signal

    p = _WARM["proc"]
    if p is not None and not _WARM["stopped"]:
        os.kill(p.pid, signal.SIGSTOP)
        os.sched_setaffinity(0, _WARM["mask"])
        _WARM["stopped"] = True
    if p is not None:
        _release_pinned_threads()


def _release_pinned_threads():
    """A thread created while the round thread is pinned inherits the one-core mask (torch's intra-op pool, the prefill worker threads: every thread that was first used during a decode round) and
    keeps it for good: their parallel work (the prefill's Engram table gather / fp8 dequant: ~0.1 s per replay on the whole host) then runs on the one pinned core (0.5-0.7 s per replay at Up=2).
    The calling thread was restored by ``warm_stop``; give every other thread of the process that still sits on the one pinned core the full mask back (the spinner is another process).
    """
    cpu, mask = _WARM["cpu"], _WARM["mask"]
    if cpu is None or not mask or len(mask) < 2:
        return
    me, freed = threading.get_native_id(), 0
    try:
        tids = [int(t) for t in os.listdir("/proc/self/task")]
    except OSError:
        return
    for tid in tids:
        if tid == me:
            continue
        try:
            if os.sched_getaffinity(tid) == {cpu}:
                os.sched_setaffinity(tid, mask)
                freed += 1
        except OSError:  # (the thread ended meanwhile)
            pass
    if freed:
        print(
            f"HOSTOPT_WARM: released {freed} thread(s) that inherited the pin to cpu {cpu} (prefill / torch pool threads)",
            flush=True,
        )


def _set_mode(mode):
    sel = set(mode.upper().split("+"))
    for n in ITEMS:
        ACTIVE[n] = mode == "all" or (mode == "allnw" and n != "WARM") or n in sel
    (warm_start if ACTIVE["WARM"] else warm_stop)()
    global CUR_MODE
    CUR_MODE = mode


def begin_run(obj):
    """Start of a spec pass (SpecRunner.run / AdaptiveSpec.run)."""
    _ST.update(armed=True, n=0, t0=time.perf_counter())
    _REC.clear()
    _TIMES.clear()
    if SAMPLE_WIN:
        _ST["gen"] = torch.Generator().manual_seed(1234)
    if CYCLE:
        _set_mode(CYCLE[0])
    elif ACTIVE["WARM"]:
        warm_start()


def round_hook(r):
    """Top of SpecRunner._round: the cycle of switch sets / greedy-sampled windows of the benchmark hooks (rounds of a spec pass only: the seeding rounds run with the environment's switches)."""
    if not _ST["armed"] or not (CYCLE or SAMPLE_WIN):
        return
    j = _ST["n"]
    _ST["n"] = j + 1
    if CYCLE:
        m = CYCLE[(j // WIN) % len(CYCLE)]
        if m != CUR_MODE:
            _set_mode(m)
    if SAMPLE_WIN and r.samp is not None:
        if (j // SAMPLE_WIN) % 2:
            t_, k_, p_ = os.environ.get("DSV41_HOSTOPT_SAMPLE", "1.0:0:0.95").split(":")
            r.sample_cfg = dict(temperature=float(t_), top_k=int(k_), top_p=float(p_), gens=_ST["gen"])
        else:
            r.sample_cfg = None


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# Engram: hash
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class FastNgramHash:
    """Numpy twin of ``RaggedNgramHash.__call__`` (same state, same cache writes, identical ids). Returns int64 [B, L, n_engram_layers, n_hash_cols] (numpy)."""

    def __init__(self, state):
        self.st = state
        self.tmap = state.token_map.numpy().astype(np.int64)
        self.mult = state.multipliers.numpy().astype(np.int64)  # [layers, ngram]
        self.primes = state.primes.numpy().astype(np.int64)  # [layers, ngram - 1, heads]
        self.offsets = state.offsets.numpy().astype(np.int64)  # [layers, (ngram - 1) * heads]
        self.pad = int(state.pad_id)
        self.dead = int(state.DEAD)
        self.ng = int(state.layout.max_ngram_size)
        self.cache = state.cache.numpy()  # shares the memory of the torch cache: both paths see the same token history
        self._shifts = np.arange(self.ng).reshape(1, 1, self.ng)

    def __call__(self, input_ids, start, rows=None, token_mask=None):
        ids = input_ids.numpy() if isinstance(input_ids, torch.Tensor) else np.asarray(input_ids)
        B, L = ids.shape
        start = (start.numpy() if isinstance(start, torch.Tensor) else np.asarray(start)).reshape(B, 1).astype(np.int64)
        pos = start + np.arange(L, dtype=np.int64).reshape(1, L)  # [B, L]
        if rows is None:
            crow = np.arange(B, dtype=np.int64)
        else:
            crow = (rows.numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)).astype(np.int64).reshape(B)
        crow = crow.reshape(B, 1, 1)
        cache = self.cache
        comp = self.tmap[ids]
        if token_mask is not None:  # image spans: cached as DEAD, so an n-gram never spans one (like RaggedNgramHash)
            m = token_mask.numpy() if isinstance(token_mask, torch.Tensor) else np.asarray(token_mask)
            comp = np.where(m, comp, self.dead)
        cache[crow[:, :, 0], pos] = comp
        # all look-backs at once: [B, L, ngram]
        idx = np.maximum(pos[:, :, None] - self._shifts, 0)
        src = cache[crow, idx]
        blocked = np.logical_or.accumulate((pos[:, :, None] < self._shifts) | (src == self.dead), axis=2)
        toks = np.where(blocked, self.pad, src)  # [B, L, ngram]
        prod = toks[:, :, None, :] * self.mult  # [B, L, layers, ngram] (int64 wrap-around exactly like torch)
        roll = np.bitwise_xor.accumulate(prod, axis=3)
        out = [
            roll[..., i : i + 1] % self.primes[:, i - 1] for i in range(1, self.ng)
        ]  # python-style modulo, like torch's
        return np.concatenate(out, axis=-1) + self.offsets


def _peek(self, input_ids, start, rows=None):
    """``FastNgramHash.__call__`` without the cache writes: look-backs that fall inside the block come from the block's own (token-mapped) ids, the rest from the cache (committed history).
    Returns (hashes, comp): ``comp`` [B, L] int64 is what ``commit`` writes into the cache. Same ids as ``__call__`` for distinct cache rows (checked by tests/test_prefetch_cpu.py).
    """
    ids = input_ids.numpy() if isinstance(input_ids, torch.Tensor) else np.asarray(input_ids)
    B, L = ids.shape
    start = (start.numpy() if isinstance(start, torch.Tensor) else np.asarray(start)).reshape(B, 1).astype(np.int64)
    pos = start + np.arange(L, dtype=np.int64).reshape(1, L)
    crow = (
        np.arange(B, dtype=np.int64)
        if rows is None
        else (rows.numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)).astype(np.int64).reshape(B)
    ).reshape(B, 1, 1)
    comp = self.tmap[ids]
    idx = np.maximum(pos[:, :, None] - self._shifts, 0)
    rel = idx - start.reshape(B, 1, 1)
    inblk = rel >= 0
    src = np.where(
        inblk,
        np.take_along_axis(comp, np.clip(rel, 0, L - 1).reshape(B, -1), axis=1).reshape(rel.shape),
        self.cache[crow, idx],
    )
    blocked = np.logical_or.accumulate((pos[:, :, None] < self._shifts) | (src == self.dead), axis=2)
    toks = np.where(blocked, self.pad, src)
    prod = toks[:, :, None, :] * self.mult
    roll = np.bitwise_xor.accumulate(prod, axis=3)
    out = [roll[..., i : i + 1] % self.primes[:, i - 1] for i in range(1, self.ng)]
    return np.concatenate(out, axis=-1) + self.offsets, comp


def _commit(self, comp, start, rows=None):
    """The cache writes of ``__call__`` (no token_mask: spec rounds carry no image spans)."""
    B, L = comp.shape
    start = (start.numpy() if isinstance(start, torch.Tensor) else np.asarray(start)).reshape(B, 1).astype(np.int64)
    pos = start + np.arange(L, dtype=np.int64).reshape(1, L)
    crow = (
        np.arange(B, dtype=np.int64)
        if rows is None
        else (rows.numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)).astype(np.int64).reshape(B)
    ).reshape(B, 1)
    self.cache[crow, pos] = comp


FastNgramHash.peek = _peek
FastNgramHash.commit = _commit


class RoundPrefetch:
    """One helper thread that computes the host half of the next round's feed (see DSV41_HOSTOPT_PREFETCH). At most one job in flight; ``take`` / ``settle`` wait for it.
    The job only READS the token-history cache (the writes happen in ``commit`` on the round thread at take time) and fills the runner's private ``FastRows`` buffer, which nothing else touches while the job runs
    (every ``_feed`` of every runner settles first). ``epoch`` is bumped by every event that rewrites a user's history (prefill, release, seeding); a result of an older epoch is a miss.
    """

    def __init__(self):
        self.epoch = 0
        self._job = None  # (thread-result holder, runner, X, base, epoch)
        self._cv = threading.Condition()
        self._todo = None
        self._thr = None
        self.st = dict(submit=0, hit=0, miss=0, stale=0, err=0, wait_ms=0.0, job_ms=0.0, skipped=0)
        self.nap = float(os.environ.get("DSV41_HOSTOPT_PF_NAP_US", "100")) * 1e-6
        self.off = False

    def bump(self):
        self.epoch += 1

    def _loop(self):
        try:
            os.sched_setaffinity(
                0, _WARM["mask"] or _ALL_CPUS
            )  # (a thread made by the pinned round thread inherits the one-core pin)
        except OSError:
            pass
        idle = 0.0
        while True:
            job = self._todo
            if job is None:
                # short naps (not a futex wait): a sleeping core takes ~0.8 ms to wake on these hosts (see warm_start)
                if idle < 0.5:
                    time.sleep(self.nap)
                    idle += self.nap
                else:
                    with self._cv:
                        while self._todo is None:
                            self._cv.wait(0.5)
                    idle = 0.0
                continue
            idle = 0.0
            holder, runner, X, base, _ep = job
            t = time.perf_counter()
            try:
                fh, fr = runner._fast_hash(), runner._fast_rows()
                h, comp = fh.peek(X, base, rows=runner.phys)
                cat = fr(h)
                holder["res"] = (comp, cat)
            except Exception as e:  # noqa: BLE001
                holder["err"] = e
            holder["ms"] = 1e3 * (time.perf_counter() - t)
            self._todo = None  # (before ``done``: the round thread may submit the next job the moment it sees ``done``)
            holder["done"] = True
            with self._cv:
                self._cv.notify_all()

    def submit(self, runner, X, base):
        self.settle()
        if self.off:
            return
        if self._thr is None:
            self._thr = threading.Thread(target=self._loop, name="dsv41-feed-prefetch", daemon=True)
            self._thr.start()
        holder = {"done": False}
        self._job = (holder, runner, X.clone(), base.clone(), self.epoch)
        self.st["submit"] += 1
        self._todo = self._job
        with self._cv:
            self._cv.notify_all()

    def settle(self):
        """Wait for the job in flight (if any); returns its record or None."""
        j = self._job
        if j is None:
            return None
        t = time.perf_counter()
        holder = j[0]
        while not holder["done"]:
            time.sleep(0)
        self.st["wait_ms"] += 1e3 * (time.perf_counter() - t)
        self.st["job_ms"] += holder.get("ms", 0.0)
        if "err" in holder:
            self.st["err"] += 1
            self.off = True  # never take a serving round down: the shipped feed gives the same bits
            print(f"HOSTOPT_PREFETCH: helper failed ({holder['err']!r}); disabled", flush=True)
        return j

    def take(self, runner, X, base):
        """-> (comp, cat) of the prefetched feed of exactly this block, or None (the caller computes as before)."""
        j = self.settle()
        if j is None:
            return None
        self._job = None
        holder, r, X0, b0, ep = j
        if "res" not in holder:
            return None
        if r is not runner or ep != self.epoch:
            self.st["stale"] += 1
            return None
        if X0.shape != X.shape or not (torch.equal(X0, X.long()) and torch.equal(b0, base.long())):
            self.st["miss"] += 1
            return None
        self.st["hit"] += 1
        return holder["res"]


_ALL_CPUS = set(os.sched_getaffinity(0))
PF = RoundPrefetch()


class TorchFastNgramHash:
    """Drop-in for ``RaggedNgramHash`` (DSV41_PF_HASH_FAST=1, prefill / non-spec path): ``FastNgramHash`` arithmetic, returns a torch int64 tensor (zero-copy view of the numpy result).
    Same ``st`` (cache shared with the torch tensor), same signature, ``token_mask`` supported."""

    def __init__(self, state):
        self.st = state
        self.fast = FastNgramHash(state)
        self._verify = int(
            os.environ.get("DSV41_PF_HASH_VERIFY", "0")
        )  # >0: compare the first N calls against the shipped RaggedNgramHash (ids and history), log the verdict
        self._vstat = [0, 0]  # checked, mismatching

    def __call__(self, input_ids, start, rows=None, token_mask=None):
        if self._verify > 0:
            return self._checked(input_ids, start, rows, token_mask)
        return torch.from_numpy(self.fast(input_ids, start, rows=rows, token_mask=token_mask))

    def _checked(self, input_ids, start, rows, token_mask):
        from models.demos.blackhole.deepseek_v41_flash.tt.engram_ragged import RaggedNgramHash

        self._verify -= 1
        B, L = input_ids.shape
        crow = torch.arange(B) if rows is None else torch.as_tensor(rows).long().reshape(B)
        cache = self.st.cache
        saved = cache[crow].clone()
        got = torch.from_numpy(self.fast(input_ids, start, rows=rows, token_mask=token_mask)).clone()
        after_fast = cache[crow].clone()
        cache[crow] = saved
        want = RaggedNgramHash(self.st)(input_ids, start, rows=rows, token_mask=token_mask)
        ok = torch.equal(got, want) and torch.equal(cache[crow], after_fast)
        self._vstat[0] += 1
        self._vstat[1] += int(not ok)
        if not ok or self._verify == 0 or self._vstat[0] % 50 == 0:
            print(
                f"[PF_HASH_VERIFY] checked={self._vstat[0]} mismatches={self._vstat[1]} last_ok={ok} shape={tuple(got.shape)} masked={token_mask is not None}",
                flush=True,
            )
        return want


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# Engram: table gather + dequant
# ---------------------------------------------------------------------------------------------------------------------------------------------------
_LUT16 = None
LUT16_MAX_T = int(
    os.environ.get("DSV41_HOSTOPT_LUT16_MAX_T", "20")
)  # block tokens (B * n) up to which the 16-bit LUT path is used on a cold core (above: torch's multi-threaded conversion wins, see bench_rows.py)
LUT16_MAX_T_WARM = int(
    os.environ.get("DSV41_HOSTOPT_LUT16_MAX_T_WARM", "48")
)  # ... and with DSV41_HOSTOPT_WARM on (a warm core favours the LUT: 0.49 vs 0.81 ms at T=24, 0.71 vs 0.88 ms at T=32)
ROWS_NT = int(
    os.environ.get("DSV41_HOSTOPT_ROWS_NT", "0")
)  # the two thresholds assume torch's multi-threaded pool (see the switch list)


def _lut16():
    """65536-entry table (e8m0 scale byte << 8 | fp8 e4m3fn byte) -> bf16 bits, built with torch's own conversions and the same float32 multiply + round-to-nearest-even as ``_MappedTable.rows``, so a lookup is bit-identical to
    ``(w.float() * s.float()).to(bfloat16)`` for every byte pair (also NaN / subnormal / overflow)."""
    global _LUT16
    if _LUT16 is None:
        b = torch.arange(256, dtype=torch.uint8)
        prod = b.view(torch.float8_e8m0fnu).float().unsqueeze(1) * b.view(torch.float8_e4m3fn).float().unsqueeze(
            0
        )  # [scale, byte]
        _LUT16 = prod.to(torch.bfloat16).contiguous().view(torch.int16).numpy().reshape(-1).view(np.uint16).copy()
    return _LUT16


class FastRows:
    """Rows of every Engram layer straight into one preallocated bf16 buffer [T, sum(Kin)] (layer-id order = the order ``prepare_packed_inputs`` concatenates).
    Needs the tables in RAM (``in_ram``): the NFS / memmap paths keep the shipped code. Two dequant paths (both bit-identical to the shipped one, checked by bench_rows.py / the round-by-round dumps):
    small T (see LUT16_MAX_T; any T with DSV41_HOSTOPT_ROWS_NT=1 while torch has one thread): gather the fp8 rows + scales (numpy take into reused buffers), one 16-bit LUT lookup per element;
    larger T: torch index_select + float conversion into reused buffers (multi-threaded).
    """

    def __init__(self, host_rows, layer_ids):
        self.hr = host_rows
        self.order = sorted(layer_ids)
        self._bufs = {}
        self._pool = False

    def usable(self):
        return all(t.in_ram for t in self.hr.tables.values())

    def _buf(self, T, nh):
        lut = T <= (LUT16_MAX_T_WARM if ACTIVE["WARM"] else LUT16_MAX_T) or (
            ROWS_NT == 1 and torch.get_num_threads() == 1
        )
        b = self._bufs.get((T, lut))
        if b is None:
            R = T * nh
            out = torch.empty(T, len(self.order) * nh * 256, dtype=torch.bfloat16)
            b = dict(out=out, lut=lut)
            if b["lut"]:
                b.update(
                    lut16=_lut16(),
                    w=np.empty((R, 256), np.uint8),
                    s=np.empty((R, 8), np.uint8),
                    s16=np.empty((R, 8), np.uint16),
                    i16=np.empty((R, 8, 32), np.uint16),
                    o16=np.empty((R, 8, 32), np.uint16),
                    dst=out.view(torch.int16).numpy().reshape(T, len(self.order), nh, 8, 32),
                )
            else:
                b.update(
                    w=torch.empty(R, 256, dtype=torch.uint8),
                    s=torch.empty(R, 8, dtype=torch.uint8),
                    wf=torch.empty(R, 8, 32),
                    sf=torch.empty(R, 8, 1),
                    pf=torch.empty(R, 8, 32),
                    dst=out.view(T, len(self.order), nh, 8, 32),
                )
            self._bufs[(T, lut)] = b
        return b

    def __call__(self, hashes, layer_ids=None):
        """hashes: int64 [B, L, n_engram_layers, n_hash_cols] (numpy). -> bf16 torch [B*L, 1, 1, len(order) * Kin] (a view of a reused buffer: valid until the next call)."""
        B, L = hashes.shape[:2]
        T = B * L
        nh = hashes.shape[-1]
        bf = self._buf(T, nh)
        if not bf["lut"] and ROWS_NT > 1 and torch.get_num_threads() == 1:
            return self._fill_threads(bf, hashes, T)
        return self._fill(bf, hashes, T)

    def _fill_threads(self, bf, hashes, T):
        """DSV41_HOSTOPT_ROWS_NT=N > 1 in a one-thread process: the torch path with N intra-op threads for this call only. The first call runs with the round thread's full mask: a pool
        thread OpenMP starts for it would otherwise inherit the DSV41_HOSTOPT_WARM one-core pin (later calls reuse the pool's threads).
        """
        unpin = (
            not self._pool
            and _WARM["cpu"] is not None
            and not _WARM["stopped"]
            and threading.get_ident() in _WARM["tids"]
        )
        if unpin:
            os.sched_setaffinity(0, _WARM["mask"])
        torch.set_num_threads(ROWS_NT)
        try:
            return self._fill(bf, hashes, T)
        finally:
            torch.set_num_threads(1)
            if unpin:
                os.sched_setaffinity(0, {_WARM["cpu"]})
            self._pool = True

    def _fill(self, bf, hashes, T):
        nh = hashes.shape[-1]
        for j, lid in enumerate(self.order):
            e = self.hr.engram.mods[lid]
            flat = np.ascontiguousarray(hashes[:, :, e.layer_hash_index, :]).reshape(-1)
            tab = self.hr.tables[lid]
            if bf["lut"]:
                if not hasattr(tab, "w_u8"):
                    tab.w_u8, tab.s_u8 = tab.w.view(torch.uint8).numpy(), tab.s.view(torch.uint8).numpy()
                np.take(tab.w_u8, flat, axis=0, out=bf["w"], mode="clip")
                np.take(tab.s_u8, flat, axis=0, out=bf["s"], mode="clip")
                np.copyto(bf["s16"], bf["s"])
                np.left_shift(bf["s16"], 8, out=bf["s16"])
                np.bitwise_or(bf["s16"][:, :, None], bf["w"].reshape(-1, 8, 32), out=bf["i16"])
                np.take(bf["lut16"], bf["i16"], out=bf["o16"], mode="clip")
                bf["dst"][:, j] = bf["o16"].view(np.int16).reshape(T, nh, 8, 32)
            else:
                if not hasattr(tab, "w_t"):
                    tab.w_t, tab.s_t = tab.w.view(torch.uint8), tab.s.view(torch.uint8)
                fl = torch.from_numpy(flat)
                torch.index_select(tab.w_t, 0, fl, out=bf["w"])
                torch.index_select(tab.s_t, 0, fl, out=bf["s"])
                bf["wf"].copy_(bf["w"].view(torch.float8_e4m3fn).view(-1, 8, 32))
                bf["sf"].copy_(bf["s"].view(torch.float8_e8m0fnu).view(-1, 8, 1))
                torch.mul(bf["wf"], bf["sf"], out=bf["pf"])
                bf["dst"][:, j].copy_(bf["pf"].view(T, nh, 8, 32))  # float32 -> bf16 round-to-nearest-even
        return bf["out"].view(T, 1, 1, -1)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# post-process of a round (python lists instead of per-element tensor reads)
# ---------------------------------------------------------------------------------------------------------------------------------------------------
_NAN = float("nan")


def post_round(
    run,
    a,
    mm,
    d,
    X,
    X_cols,
    base,
    done,
    gen,
    emitted,
    ms,
    eos,
    max_new,
    top,
    conf=None,
    newconf=None,
    k=None,
    cal=None,
    draft=True,
):
    """Same state updates as the per-user loop of ``SpecRunner.run`` / ``AdaptiveSpec.run`` (near-tie gaps off: nan), on python lists; the tensors are written once at the end.
    ``X`` [B, W] block tokens for the next round, columns 0 (accepted token) and 1..X_cols (drafts); ``conf``/``newconf``: AdaptiveSpec only (``cal`` collects the calibration records of a drafting round).
    """
    B = base.shape[0]
    a_l, mm_l, d_l = a.tolist(), mm.tolist(), d.tolist()
    done_l, base_l = done.tolist(), base.tolist()
    conf_l = conf.tolist() if cal is not None else None
    base_n, X_n, done_n = (
        base.numpy(),
        X.numpy(),
        done.numpy(),
    )  # views of the torch tensors: element writes without torch dispatch
    conf_n, nc_n = (conf.numpy(), newconf.numpy()) if newconf is not None else (None, None)
    for b in range(B):
        if done_l[b]:
            continue
        mb = mm_l[b]
        if cal is not None:
            cal.append((b, k, conf_l[b], mb))
        toks = a_l[b][: mb + 1]
        if eos is not None and eos in toks:
            toks = toks[: toks.index(eos) + 1]
            done_l[b] = True
        gen[b] += toks
        run.gaps[b] += [_NAN] * len(toks)
        emitted.append(len(toks))
        ms.append(mb)
        run.m_hist[b].append(mb)
        base_l[b] += mb + 1
        base_n[b] = base_l[b]
        X_n[b, 0] = a_l[b][mb]
        if draft:
            X_n[b, 1 : 1 + X_cols] = d_l[b][:X_cols]
        if nc_n is not None:
            conf_n[b] = nc_n[b]
        if len(gen[b]) >= max_new or base_l[b] > top:
            done_l[b] = True
    done_n[:] = done_l


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# bit-exactness / timing test hook
# ---------------------------------------------------------------------------------------------------------------------------------------------------
DUMP = os.environ.get("DSV41_HOSTOPT_DUMP")
FULL = os.environ.get("DSV41_HOSTOPT_FULL") == "1"
_NFLUSH = [0]


def rec(r, k, X, a, mm, d, conf=None):
    if DUMP:
        _TIMES.append((time.perf_counter(), k, CUR_MODE, int(r.sample_cfg is not None)))
        if FULL:
            _REC.append([k, X.tolist(), a.tolist(), mm.tolist(), d.tolist(), None if conf is None else conf.tolist()])


def flush(gen, m_hist, walls=None):
    _ST["armed"] = False
    if DUMP:
        import json

        with open(f"{DUMP}.{_NFLUSH[0]}.json", "w") as f:
            json.dump(
                {"rounds": _REC, "times": _TIMES, "gen": gen, "m_hist": m_hist, "walls": walls, "t0": _ST["t0"]}, f
            )
        _NFLUSH[0] += 1
        _REC.clear()
        _TIMES.clear()
