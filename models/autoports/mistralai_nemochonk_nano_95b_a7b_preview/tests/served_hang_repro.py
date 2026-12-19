"""Reproducer of the rc_served hang (02944439a60, 08:38Z: a traced B=16 decode with 5 of 16 rows active, fused MQA
free-core placement, never completed, ~1 min into the API tests). Replays a served NEMOCHONK_STEP_LOG through the
adapter, without vLLM, in one process: generator as served (B=16, decode buckets 1,16, max_seq NEMO_MAX_SEQ default
1M, NEMO_KV_BLOCKS default 8208 KV blocks), the adapter's warm-up (prefill, decode traces, traced prefill pass), then
every record after the log's warm-up in order:
  gen.prefill        the same (starts, ends, slots), random prompt tokens, first token from the logits (host)
  release_request    one live request leaves (NEMO_REPRO_RELEASE=young (default: the most recent) | old), the plugin's
                     condense (the last row moves into the hole) and its slot_remap gather at the next decode
  decode_forward     the live rows at their positions (rows = plugin rows, compact), reload_inputs every step as served,
                     host-sampled (logits read back, argmax) or deferred device sampling as the record says
Rows' positions are not in the step log: they follow from the prefills and the decode steps; which request a release
removes is the policy above. After the log, NEMO_REPRO_EXTRA (default 400) more steps of the last live set (the served hang
was within ~14 steps after the last flushed record) come after NEMO_REPRO_SWEEP: the served end state from fresh requests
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
        new = []
        for i, s in enumerate(slots):
            if starts[i] == 0:
                r = {"id": self.next_id, "pos": 0, "tok": 0, "steps": 0}
                self.next_id += 1
                self.rows.append(r)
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
        self.gen.prefill(tok, starts, ends, slots, pt, [True] * len(slots))
        logits = self.gen.read_logits_rows([int(s) for s in slots])
        for i, r in enumerate(new):
            r["pos"] = int(ends[i])
            r["tok"] = int(logits[i].reshape(-1).float().argmax())

    def release(self, policy):
        if not self.rows:
            return
        k = max(range(len(self.rows)), key=lambda i: self.rows[i]["id"]) if policy == "young" else \
            min(range(len(self.rows)), key=lambda i: self.rows[i]["id"])
        gone = self.rows[k]
        self.slot_of.pop(gone["id"])
        last = len(self.rows) - 1
        if k != last:  # condense: the last row moves into the hole
            self.rows[k] = self.rows[last]
        self.rows.pop()
        self.pending_remap = True

    def _remap(self, n_slots=16):
        want = [self.slot_of[r["id"]] for r in self.rows]
        if want == list(range(len(want))):
            return None
        remap = want + [s for s in range(n_slots) if s not in set(want)]
        for i, r in enumerate(self.rows):
            self.slot_of[r["id"]] = i
        return torch.tensor(remap, dtype=torch.int32)

    def step(self, rec, dog):
        n = len(self.rows)
        if n == 0:
            return
        bucket = next(b for b in self.gen.buckets if b >= n)
        tok = torch.zeros(bucket, dtype=torch.int64)
        pos = torch.full((bucket,), -1, dtype=torch.int64)
        for i, r in enumerate(self.rows):
            tok[i], pos[i] = r["tok"], r["pos"]
        remap = self._remap() if (self.pending_remap or rec.get("slot_remap")) else None
        self.pending_remap = False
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
            nxt = self.ad.process_decode_output_host(self.ad.read_decode_output(out), is_tokens=True).reshape(-1)
        else:
            out = self.ad.decode_forward(tok, pos, self.table(bucket), None, sampling_params=None, **kw)
            host = self.ad.process_decode_output_host(self.ad.read_decode_output(out), is_tokens=False)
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
    policy = os.environ.get("NEMO_REPRO_RELEASE", "young")
    extra = int(os.environ.get("NEMO_REPRO_EXTRA", "400"))
    sweep = os.environ.get("NEMO_REPRO_SWEEP", "1") != "0"
    recs = records(path)
    top = max_position(recs) + extra + 1100
    win = math.ceil(top / BLOCK) + 1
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
        for k, r in enumerate(recs):
            if r["f"] == "gen.prefill":
                dog.beat(f"prefill {r['starts']} {r['ends']} slots {r['slots']}")
                print(f"PREFILL {r['starts']} {r['ends']} slots {r['slots']}", flush=True)
                rp.prefill(r["starts"], r["ends"], r["slots"])
            elif r["f"] == "release_request":
                rp.release(policy)
            else:
                if len(rp.rows) != r.get("active", len(rp.rows)):
                    print(f"NOTE record {k}: log active {r.get('active')} vs replay {len(rp.rows)}", flush=True)
                rp.step(r, dog)
        print(f"RES log replayed: {rp.nstep} decode steps, no hang", flush=True)
        last = {"f": "decode_forward"}
        if sweep:
            # the served end state from fresh requests, with the short row at each of the 5 rows (the plugin's row
            # order after its remaps is not in the log): 4 rows 896.. and 1 row 100.., 48 steps (past 128 and 940)
            for p in range(5):
                while rp.rows:
                    rp.release("young")
                for i in range(5):
                    rp.prefill([0], [100 if i == p else 896 - (i > 0)], [i])
                for _ in range(48):
                    rp.step(last, dog)
                print(f"RES sweep: short row at row {p}, 48 steps, no hang", flush=True)
        for _ in range(extra):
            rp.step(last, dog)
        print(f"RES +{extra} steps of the last live set ({len(rp.rows)} rows), no hang", flush=True)
        print("RESULT PASS (no hang)", flush=True)
    finally:
        close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
