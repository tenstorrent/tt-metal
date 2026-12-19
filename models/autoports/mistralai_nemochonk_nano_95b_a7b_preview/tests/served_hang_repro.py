"""Reproducer of the rc_served hang (02944439a60, 08:38Z: a traced B=16 decode with 5 of 16 rows active, fused MQA
free-core placement, never completed, ~1 min into the API tests). Replays a served NEMOCHONK_STEP_LOG through the
adapter, without vLLM, in one process: generator as served (B=16, decode buckets 1,16, max_seq NEMO_MAX_SEQ default
1M, NEMO_KV_BLOCKS default 8208 KV blocks), the adapter's warm-up (prefill, decode traces, traced prefill pass), then
every record after the log's warm-up in order:
  gen.prefill        the same (starts, ends, slots), random prompt tokens, first token from the logits (host); the new
                     request takes row 0 and the decoders follow (the plugin re-adds them behind it on a prefill step,
                     TT_DECODE_SLOT_ORDER off), so the next decode remaps every live request's state as served
  release_request    one live request leaves: the plugin's condense (the last row moves into the hole) and its slot_remap
                     gather at the next decode; which request is not logged: the first (NEMO_REPRO_RELEASE=old
                     (default: oldest first) | young) whose condense agrees with the next decode's slot_remap flag
  decode_forward     the live rows at their positions (rows = plugin rows, compact), reload_inputs every step as served
                     (tokens / positions written from the host before each trace replay), the plugin's async readback,
                     host-sampled (logits read back, argmax) or deferred device sampling as the record says
Rows' positions are not in the step log: they follow from the prefills and the decode steps; which request a release
removes is the policy above. After the log, NEMO_REPRO_EXTRA (default 400) more steps of the last live set (the served hang
was within ~14 steps after the last flushed record) and NEMO_REPRO_ALT (default 1500) steps mixing host- and deferred
device-sampled steps at random come after NEMO_REPRO_SWEEP: the served end state from fresh requests
(4 rows from 896, 1 from 100, the short one at each row index), 48 steps each.
Every decode prints one STEP line (the job's stall watchdog sees the hang as silence); a watchdog thread prints HANG
with the step's rows, positions and bucket after NEMO_REPRO_HANG_S (default 90) s without progress and then stays
silent, so the devjob stall triage runs against the live process (set TT_METAL_INSPECTOR_RPC=1 for callstacks).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.served_hang_repro STEPS_JSONL"""
import faulthandler
import json
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from ..tt.generator import NemoGenerator
from ..tt.generator_vllm import NemoChonkForCausalLM

BLOCK = 128


def greedy(n):
    return SimpleNamespace(temperature=[0.0] * n, top_k=[-1] * n, top_p=[1.0] * n, min_p=[0.0] * n, seed=[None] * n)


class Watchdog:
    def __init__(self, limit):
        self.limit, self.what, self.t, self.fired = limit, "start", time.time(), False
        threading.Thread(target=self.run, daemon=True).start()

    def beat(self, what):
        self.what, self.t = what, time.time()
        self.fired = False  # re-arm: a slow cold-compile warm-up must not use up the one report of a later hang

    def run(self):
        while True:
            time.sleep(5)
            if not self.fired and time.time() - self.t > self.limit:
                self.fired = True
                print(f"HANG no progress for {self.limit} s in: {self.what}", flush=True)
                faulthandler.dump_traceback(all_threads=True)
                sys.stdout.flush()


class Replay:
    def __init__(self, mesh, max_seq, nblocks, win):
        self.gen = NemoGenerator(mesh, max_batch=16, max_seq_len=max_seq, block_size=BLOCK)
        self.ad = NemoChonkForCausalLM(self.gen)
        self.ad.allocate_kv_cache((nblocks, 1, BLOCK, 256), None, 8)
        self.W, self.win, self.nblocks = self.gen.W, win, nblocks
        self.base = 66  # warm-up uses blocks 0 .. 65
        self.nwin = (nblocks - self.base) // win
        self.rng = torch.Generator().manual_seed(0)
        self.rows = []  # plugin rows: request dicts {id, pos, tok, win}
        self.slot_of = {}  # request id -> device state slot (ownership; follows the remap gather)
        self.pending_remap = False
        self.next_id = 0
        self.nstep = 0

    def _window(self, rid):
        w = rid % self.nwin
        return torch.arange(self.base + w * self.win, self.base + (w + 1) * self.win, dtype=torch.int32)

    def table(self, n):
        t = torch.zeros(n, self.W, dtype=torch.int32)
        for i, r in enumerate(self.rows[:n]):
            t[i, : self.win] = self._window(r["id"])
        return t

    def prefill(self, starts, ends, slots):
        n = max(ends)
        tok = torch.zeros(len(slots), n, dtype=torch.int64)
        new, fresh = [], []
        for i, s in enumerate(slots):
            if starts[i] == 0:
                r = {"id": self.next_id, "pos": 0, "tok": 0, "steps": 0}
                self.next_id += 1
                fresh.append(r)
                self.slot_of[r["id"]] = int(s)
            else:  # continuation of the request in that state slot
                r = next(x for x in self.rows if self.slot_of[x["id"]] == int(s))
            if starts[i] == 0:
                r["ids"] = torch.randint(1000, 100000, (self.win * BLOCK,), generator=self.rng)
            tok[i, : ends[i]] = r["ids"][: ends[i]]
            new.append(r)
        # page table rows for the prefilled slots: the request's own window
        pt = torch.zeros(len(slots), self.W, dtype=torch.int32)
        for i, r in enumerate(new):
            pt[i, : self.win] = self._window(r["id"])
        self.rows = fresh + self.rows
        self.gen.prefill(tok, starts, ends, slots, pt, [True] * len(slots))
        logits = self.gen.read_logits_rows([int(s) for s in slots])
        for i, r in enumerate(new):
            r["pos"] = int(ends[i])
            r["tok"] = int(logits[i].reshape(-1).float().argmax())

    def release(self, k):
        gone = self.rows[k]
        self.slot_of.pop(gone["id"])
        last = len(self.rows) - 1
        if k != last:  # condense: the last row moves into the hole
            self.rows[k] = self.rows[last]
        self.rows.pop()
        self.pending_remap = True

    def _nonid(self, rows, slot_of):
        return [slot_of[r["id"]] for r in rows] != list(range(len(rows)))

    def resolve(self, n, flag, policy):
        """n pending releases (the log does not say which request): oldest / youngest first, but for a single release
        the first candidate whose condense agrees with the next decode's slot_remap flag (flag None: no check)."""
        for _ in range(n):
            if not self.rows:
                return
            order = sorted(range(len(self.rows)), key=lambda i: self.rows[i]["id"], reverse=(policy == "young"))
            pick = order[0]
            if n == 1 and flag is not None:
                for k in order:
                    rows, so = list(self.rows), dict(self.slot_of)
                    so.pop(rows[k]["id"])
                    if k != len(rows) - 1:
                        rows[k] = rows[-1]
                    rows.pop()
                    if self._nonid(rows, so) == flag:
                        pick = k
                        break
            self.release(pick)

    def reset_to(self, positions):
        """Fresh requests at these positions, row i = slot i (prefill of positions[i] tokens each)."""
        while self.rows:
            self.release(len(self.rows) - 1)
        for i, t in enumerate(positions):
            self.prefill([0], [t], [i])
        self.rows = sorted(self.rows, key=lambda r: self.slot_of[r["id"]])

    def _remap(self, n_slots=16):
        want = [self.slot_of[r["id"]] for r in self.rows]
        if want == list(range(len(want))):
            return None
        remap = want + [s for s in range(n_slots) if s not in set(want)]
        for i, r in enumerate(self.rows):
            self.slot_of[r["id"]] = i
        return torch.tensor(remap, dtype=torch.int32)

    def _read(self, out):
        """The plugin's async decode readback: read_decode_output(async_read=True), then event_synchronize on each
        read event before process_decode_output_host (vllm_tt_plugin async_decode)."""
        host, events = self.ad.read_decode_output(out, async_read=True)
        for ev in events or ():
            ttnn.event_synchronize(ev)
        return host

    def step(self, rec, dog):
        n = len(self.rows)
        if n == 0:
            return
        bucket = next(b for b in self.gen.buckets if b >= n)
        tok = torch.zeros(bucket, dtype=torch.int64)
        pos = torch.full((bucket,), -1, dtype=torch.int64)
        for i, r in enumerate(self.rows):
            tok[i], pos[i] = r["tok"], r["pos"]
            if r["pos"] >= self.win * BLOCK:
                raise RuntimeError(f"row {i} at {r['pos']} past its {self.win}-block window (NEMO_REPRO_WIN)")
        remap = self._remap()
        self.pending_remap = False
        if "slot_remap" in rec and (remap is not None) != bool(rec["slot_remap"]):
            print(f"NOTE step {self.nstep}: slot_remap {remap is not None} vs log {rec['slot_remap']}", flush=True)
        defer = bool(rec.get("defer_device_sampling"))
        what = (f"step {self.nstep} bucket {bucket} active {n} remap {None if remap is None else remap.tolist()} "
                f"pos {[r['pos'] for r in self.rows]} defer {defer}")
        dog.beat(what)
        print("STEP " + what, flush=True)
        kw = dict(enable_trace=True, read_from_device=False, reload_inputs=True,
                  reload_sampling_params=bool(rec.get("reload_sampling_params")),
                  reset_sampling_state=bool(rec.get("reset_sampling_state")), slot_remap=remap)
        if defer:
            payload = self.ad.decode_forward(tok, pos, self.table(bucket), None, defer_device_sampling=True,
                                             sampling_params=None, **kw)
            out = self.ad.sample_deferred_decode(payload, greedy(bucket))
            nxt = self.ad.process_decode_output_host(self._read(out), is_tokens=True).reshape(-1)
        else:
            out = self.ad.decode_forward(tok, pos, self.table(bucket), None, sampling_params=None, **kw)
            host = self.ad.process_decode_output_host(self._read(out), is_tokens=False)
            nxt = host.reshape(host.shape[0], -1).float().argmax(-1)
        for i, r in enumerate(self.rows):
            r["tok"], r["pos"] = int(nxt[i]), r["pos"] + 1
            r["steps"] += 1
        self.nstep += 1


def records(path):
    recs = [json.loads(ln) for ln in open(path) if ln.strip()]
    end = max(i for i, r in enumerate(recs) if r["f"].startswith("warmup_model"))
    return [r for r in recs[end + 1:] if r["f"] in ("gen.prefill", "release_request", "decode_forward")]


def max_position(recs):
    """Upper bound of any row's position: the longest prompt + every decode step of the log."""
    return max([max(r["ends"]) for r in recs if r["f"] == "gen.prefill"] + [0]) + \
        sum(r["f"] == "decode_forward" for r in recs)


def main():
    path = sys.argv[1]
    max_seq = int(os.environ.get("NEMO_MAX_SEQ", "1048576"))
    nblocks = int(os.environ.get("NEMO_KV_BLOCKS", "8208"))
    policy = os.environ.get("NEMO_REPRO_RELEASE", "old")
    extra = int(os.environ.get("NEMO_REPRO_EXTRA", "400"))
    sweep = os.environ.get("NEMO_REPRO_SWEEP", "1") != "0"
    recs = records(path)
    top = max_position(recs) + extra + 1100
    win = int(os.environ.get("NEMO_REPRO_WIN", "0")) or math.ceil(top / BLOCK) + 1  # override: the real max position + extra
    nd = sum(r["f"] == "decode_forward" for r in recs)
    print(f"RES replay {path}: {len(recs)} records ({nd} decodes), release policy {policy}, extra {extra}, "
          f"window {win} blocks, NEMO_DECODE_MQA={os.environ.get('NEMO_DECODE_MQA', 'default')}", flush=True)
    dog = Watchdog(float(os.environ.get("NEMO_REPRO_HANG_S", "90")))
    mesh = open_mesh(trace_region_size=268435456)
    try:
        rp = Replay(mesh, max_seq, nblocks, win)
        print(f"RES decode MQA per bucket: {[(b, s.mqa) for b, s in rp.gen.steps.items()]}", flush=True)
        dog.beat("warm-up")
        t = time.perf_counter()
        rp.ad.warmup_model_prefill()
        rp.ad.warmup_model_decode()
        rp.ad.warmup_model_prefill(enable_trace=True)
        print(f"RES warm-up {time.perf_counter() - t:.1f} s", flush=True)
        pend, credit = 0, 0  # releases logged but not applied yet / applied (slot evidence) but not logged yet
        for k, r in enumerate(recs):
            if r["f"] == "gen.prefill":
                # a fresh prefill into a state slot a live request owns: that request has finished (the plugin may
                # log its release_request after the prefill)
                for st, sl in zip(r["starts"], r["ends"] and r["slots"]):
                    hold = [i for i, x in enumerate(rp.rows) if rp.slot_of[x["id"]] == int(sl)]
                    if st == 0 and hold:
                        rp.release(hold[0])
                        if pend:
                            pend -= 1
                        else:
                            credit += 1
                if pend:
                    rp.resolve(pend, None, policy)
                    pend = 0
                dog.beat(f"prefill {r['starts']} {r['ends']} slots {r['slots']}")
                print(f"PREFILL {r['starts']} {r['ends']} slots {r['slots']}", flush=True)
                rp.prefill(r["starts"], r["ends"], r["slots"])
            elif r["f"] == "release_request":
                if credit:
                    credit -= 1
                else:
                    pend += 1
            else:
                n_extra = len(rp.rows) - pend - int(r.get("active", len(rp.rows) - pend))
                if n_extra > 0:  # releases the log records only after this decode
                    pend += n_extra
                    credit += n_extra
                if pend:
                    rp.resolve(pend, bool(r.get("slot_remap")), policy)
                    pend = 0
                if len(rp.rows) != r.get("active", len(rp.rows)):
                    print(f"NOTE record {k}: log active {r.get('active')} vs replay {len(rp.rows)}", flush=True)
                rp.step(r, dog)
        print(f"RES log replayed: {rp.nstep} decode steps, no hang", flush=True)
        last = {"f": "decode_forward"}
        if sweep:
            # the served end state from fresh requests, 5 steps before the last flushed step's positions, 40 steps
            # (the hang was <= ~14 steps after it); row order: the newest request at row 0 (the plugin's rotation).
            # Which requests the releases removed is not in the log: the candidates consistent with every remap flag
            # (young / old tie-break) and with the completion order of the server log (cohort, new, cohort, new)
            # (oldest-first agrees with every active count and remap flag of rc_served's log; youngest-first misses 2)
            ends = {"flags-old": [115, 125, 243, 306, 911], "flags-young": [115, 125, 243, 911, 911],
                    "completions": [115, 125, 911, 911, 911], "one-short": [115, 912, 911, 911, 911]}
            for name, e in ends.items():
                rp.reset_to([t - 5 for t in e])
                for _ in range(40):
                    rp.step(last, dog)
                print(f"RES sweep {name}: rows from {[t - 5 for t in e]}, 40 steps, no hang", flush=True)
            for p in range(5):  # one short row at each row index
                rp.reset_to([100 if i == p else 896 - (i > 0) for i in range(5)])
                for _ in range(40):
                    rp.step(last, dog)
                print(f"RES sweep: short row at row {p}, 40 steps, no hang", flush=True)
        for _ in range(extra):
            rp.step(last, dog)
        print(f"RES +{extra} steps of the last live set ({len(rp.rows)} rows), no hang", flush=True)
        # host- and deferred-device-sampled steps mixed at bucket 16 (in rc_served the device-sampled steps were all
        # at bucket 1): the per-step input write against the fused program's start under both readbacks
        alt = int(os.environ.get("NEMO_REPRO_ALT", "1500"))
        g = torch.Generator().manual_seed(1)
        prev = None
        for _ in range(alt):
            dev = bool(torch.rand(1, generator=g) < 0.5)
            rp.step({"f": "decode_forward", "defer_device_sampling": dev, "reload_sampling_params": dev != prev}, dog)
            prev = dev
        print(f"RES +{alt} steps alternating host / deferred device sampling at random, no hang", flush=True)
        print("RESULT PASS (no hang)", flush=True)
    finally:
        close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
