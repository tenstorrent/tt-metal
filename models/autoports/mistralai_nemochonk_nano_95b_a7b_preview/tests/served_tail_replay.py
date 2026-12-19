"""Replay of the tail of a long served step log (rc_served5: hung after 156,995 decodes in swe100, the last record a
traced B=16 decode, 3 active rows, slot_remap + trace re-capture + reset_sampling_state + deferred device sampling),
then a stress loop of that exact sequence. served_hang_repro replays a whole log from fresh requests; a 157K-step SWE
log runs at positions ~120K with prefix-cache hits (gen.prefill starts > 0 for a new request), so here:
  host pass   (no device) the whole log's bookkeeping, served_hang_repro's rules (new request at row 0, release =
              condense + remap, which request a release removes: oldest first agreeing with the next remap flag),
              plus: a gen.prefill with start > 0 into a slot no live request holds is a new request whose prefix
              [0, start) was a cache hit. Gives every request's id, slot and position at the tail's start. KV
              blocks come from a free pool (8208 blocks as served) as positions grow, one set per request.
  restore     the live rows at the tail's start (NEMO_TAIL_DECODES decode records before the end, default 10000:
              rows at 33K..199K, peak 6256 KV blocks of 8142 unshared; 20000 would peak at 7913), each
              re-created with the same id / slot / row, KV blocks for its positions, only its last block prefilled (the KV before is garbage: a
              hang test, not an accuracy test).
  tail        every record from there in order as served_hang_repro does (gen.prefill with the logged starts / ends /
              slots, release, traced decode with the logged remap / reset_sampling_state / defer_device_sampling /
              reload_sampling_params, the plugin's async readback), the hung step included.
  stress      NEMO_TAIL_CYCLES (default 6000) cycles of the served pattern before the hang: release the oldest row
              (condense: remap) -> decode with remap + reset + defer (trace re-capture), NEMO_TAIL_K (default 3)
              plain deferred decodes, a prefix-hit prefill of 2K tokens ending at the released request's position
              (the next agent turn) into the free slot -> decode with
              remap + reset + defer, NEMO_TAIL_K decodes. rc_served5 hung at its 3806th remap+reset+defer re-capture;
              6000 cycles = 12000 re-captures (~3x). NEMO_TAIL_MAX_S caps the stress time (default 5400 s).
Not replayed: the prefix cache's GDP snapshot save / restore around a prefill (gen.prefill only, as served_hang_repro).
Every decode prints a STEP line; HANG after NEMO_REPRO_HANG_S (default 90) s without progress (served_hang_repro's
watchdog), so the devjob stall triage runs against the live process (TT_METAL_INSPECTOR_RPC=1 for callstacks).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.served_tail_replay STEPS_JSONL [--host]
(--host: the host pass only, no ttnn import). Bisect: NEMO_TAIL_DECODES=0 skips the tail; NEMO_TAIL_STRESS_POS=P
runs the stress from fresh rows at ~P (same live count) instead of the log's end state."""
import json
import math
import os
import sys
import time

import torch

BLOCK = 128


def records(path):
    recs = []
    with open(path) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r["f"].startswith("warmup_model"):
                recs = []  # keep what follows the last warm-up record
                continue
            if r["f"] in ("gen.prefill", "release_request", "decode_forward"):
                recs.append({k: r[k] for k in ("f", "starts", "ends", "slots", "slot_remap", "reset_sampling_state",
                                               "defer_device_sampling", "reload_sampling_params", "active", "bucket")
                             if k in r})
    return recs


class State:
    """Plugin rows and state-slot ownership (served_hang_repro.Replay's bookkeeping, no device). dev: None (host
    pass) or Dev (device calls)."""

    def __init__(self, dev=None, nblocks=8208, base=66):
        self.dev = dev
        self.rows, self.slot_of, self.next_id, self.nstep = [], {}, 0, 0
        self.maxpos = {}  # host pass: id -> largest position reached
        self.free = list(range(base, nblocks))  # KV block pool
        self.blocks = {}
        self.notes = 0

    # KV blocks, allocated as a request's positions grow (vLLM's pool; no prefix sharing between requests)
    def ensure(self, r, npos):
        if self.dev is None:
            return
        b = self.blocks.setdefault(r["id"], [])
        n = math.ceil(npos / BLOCK) - len(b)
        if n > len(self.free):
            raise RuntimeError(f"KV pool: request {r['id']} needs {n} more blocks, {len(self.free)} free")
        if n > 0:
            b.extend(self.free[:n])
            del self.free[:n]

    def _drop(self, r):
        self.free.extend(self.blocks.pop(r["id"], []))

    def new(self, pos, slot, rid=None):
        r = {"id": self.next_id if rid is None else rid, "pos": pos, "tok": 0, "steps": 0}
        if rid is None:
            self.next_id += 1
        self.slot_of[r["id"]] = int(slot)
        return r

    def holder(self, slot):
        return [i for i, x in enumerate(self.rows) if self.slot_of[x["id"]] == int(slot)]

    def prefill(self, starts, ends, slots):
        new, fresh = [], []
        for st, en, s in zip(starts, ends, slots):
            h = self.holder(s)
            if st > 0 and h:  # a continuation chunk of the request in that slot
                r = self.rows[h[0]]
            else:  # a new request (st > 0: its prefix [0, st) a cache hit)
                r = self.new(int(st), s)
                fresh.append(r)
            new.append((r, int(st), int(en), int(s)))
        self.rows = fresh + self.rows
        if self.dev is not None:
            for r, _st, en, _s in new:
                self.ensure(r, en)
            toks = self.dev.prefill(self, new)
        for i, (r, _st, en, _s) in enumerate(new):
            r["pos"] = en
            r["tok"] = int(toks[i]) if self.dev is not None else 0
            self.maxpos[r["id"]] = max(self.maxpos.get(r["id"], 0), en)

    def release(self, k):
        gone = self.rows[k]
        self.gone_pos = gone["pos"]
        self.slot_of.pop(gone["id"])
        self._drop(gone)
        last = len(self.rows) - 1
        if k != last:
            self.rows[k] = self.rows[last]
        self.rows.pop()

    def _nonid(self, rows, slot_of):
        return [slot_of[r["id"]] for r in rows] != list(range(len(rows)))

    def resolve(self, n, flag):
        for _ in range(n):
            if not self.rows:
                return
            order = sorted(range(len(self.rows)), key=lambda i: self.rows[i]["id"])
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

    def remap(self, n_slots=16):
        want = [self.slot_of[r["id"]] for r in self.rows]
        if want == list(range(len(want))):
            return None
        remap = want + [s for s in range(n_slots) if s not in set(want)]
        for i, r in enumerate(self.rows):
            self.slot_of[r["id"]] = i
        return torch.tensor(remap, dtype=torch.int32)

    def step(self, rec, dog=None):
        if not self.rows:
            return
        remap = self.remap()
        if "slot_remap" in rec and (remap is not None) != bool(rec["slot_remap"]):
            self.notes += 1
            if self.dev is not None:
                print(f"NOTE step {self.nstep}: slot_remap {remap is not None} vs log {rec['slot_remap']}", flush=True)
        if self.dev is not None:
            for r in self.rows:
                self.ensure(r, r["pos"] + 1)
            nxt = self.dev.decode(self, rec, remap, dog)
        for i, r in enumerate(self.rows):
            r["tok"] = int(nxt[i]) if self.dev is not None else 0
            r["pos"] += 1
            r["steps"] += 1
            self.maxpos[r["id"]] = max(self.maxpos.get(r["id"], 0), r["pos"])
        self.nstep += 1


def drive(st, recs, dog=None, carry=None):
    """served_hang_repro.main's record loop. carry: (pend, credit) in, returned out."""
    pend, credit = carry or (0, 0)
    for k, r in enumerate(recs):
        if r["f"] == "gen.prefill":
            for s0, sl in zip(r["starts"], r["slots"]):
                hold = st.holder(sl)
                if s0 == 0 and hold:  # a fresh prefill into a live request's slot: that request has finished
                    st.release(hold[0])
                    if pend:
                        pend -= 1
                    else:
                        credit += 1
            if pend:
                st.resolve(pend, None)
                pend = 0
            if st.dev is not None:
                if dog is not None:
                    dog.beat(f"prefill {r['starts']} {r['ends']} slots {r['slots']}")
                print(f"PREFILL {r['starts']} {r['ends']} slots {r['slots']}", flush=True)
            st.prefill(r["starts"], r["ends"], r["slots"])
        elif r["f"] == "release_request":
            if credit:
                credit -= 1
            else:
                pend += 1
        else:
            n_extra = len(st.rows) - pend - int(r.get("active", len(st.rows) - pend))
            if n_extra > 0:
                pend += n_extra
                credit += n_extra
            if pend:
                st.resolve(pend, bool(r.get("slot_remap")))
                pend = 0
            if len(st.rows) != r.get("active", len(st.rows)):
                st.notes += 1
                if st.dev is not None:
                    print(f"NOTE record {k}: log active {r.get('active')} vs replay {len(st.rows)}", flush=True)
            st.step(r, dog)
    return pend, credit


def host_pass(recs, ntail):
    """(k0, live rows at k0 [(id, pos, slot)], next_id, carry, max position per id, host notes)"""
    dec = [i for i, r in enumerate(recs) if r["f"] == "decode_forward"]
    k0 = dec[max(0, len(dec) - ntail)] if ntail > 0 else len(recs)
    st = State()
    carry = drive(st, recs[:k0])
    live = [(r["id"], r["pos"], st.slot_of[r["id"]]) for r in st.rows]
    nid, notes0 = st.next_id, st.notes
    drive(st, recs[k0:], carry=carry)
    return k0, live, nid, carry, dict(st.maxpos), notes0, st.notes - notes0


class Dev:
    """The device side: generator + adapter as served (served_hang_repro.Replay)."""

    def __init__(self, mesh, max_seq, nblocks):
        from ..tt.generator import NemoGenerator
        from ..tt.generator_vllm import NemoChonkForCausalLM

        self.gen = NemoGenerator(mesh, max_batch=16, max_seq_len=max_seq, block_size=BLOCK)
        self.ad = NemoChonkForCausalLM(self.gen)
        self.ad.allocate_kv_cache((nblocks, 1, BLOCK, 256), None, 8)
        self.W = self.gen.W
        self.rng = torch.Generator().manual_seed(0)

    def table(self, st, n):
        t = torch.zeros(n, self.W, dtype=torch.int32)
        for i, r in enumerate(st.rows[:n]):
            b = st.blocks[r["id"]]
            t[i, : len(b)] = torch.tensor(b, dtype=torch.int32)
        return t

    def prefill(self, st, new):
        n = max(en for _, _, en, _ in new)
        tok = torch.zeros(len(new), n, dtype=torch.int64)
        pt = torch.zeros(len(new), self.W, dtype=torch.int32)
        for i, (r, s0, en, _s) in enumerate(new):
            tok[i, s0:en] = torch.randint(1000, 100000, (en - s0,), generator=self.rng)
            b = st.blocks[r["id"]]
            if en > len(b) * BLOCK:
                raise RuntimeError(f"request {r['id']}: prefill to {en} past its {len(b)} blocks")
            pt[i, : len(b)] = torch.tensor(b, dtype=torch.int32)
        slots = [s for _, _, _, s in new]
        self.gen.prefill(tok, [s0 for _, s0, _, _ in new], [en for _, _, en, _ in new], slots, pt, [True] * len(new))
        logits = self.gen.read_logits_rows([int(s) for s in slots])
        return [int(logits[i].reshape(-1).float().argmax()) for i in range(len(new))]

    def _read(self, out):
        import ttnn

        host, events = self.ad.read_decode_output(out, async_read=True)
        for ev in events or ():
            ttnn.event_synchronize(ev)
        return host

    def decode(self, st, rec, remap, dog):
        from .served_hang_repro import greedy

        n = len(st.rows)
        bucket = next(b for b in self.gen.buckets if b >= n)
        tok = torch.zeros(bucket, dtype=torch.int64)
        pos = torch.full((bucket,), -1, dtype=torch.int64)
        for i, r in enumerate(st.rows):
            tok[i], pos[i] = r["tok"], r["pos"]
            if r["pos"] >= len(st.blocks[r["id"]]) * BLOCK:
                raise RuntimeError(f"row {i} at {r['pos']} past its {len(st.blocks[r['id']])} blocks")
        defer = bool(rec.get("defer_device_sampling"))
        reset = bool(rec.get("reset_sampling_state"))
        what = (f"step {st.nstep} bucket {bucket} active {n} remap {None if remap is None else remap.tolist()} "
                f"reset {reset} defer {defer} pos {[r['pos'] for r in st.rows]}")
        if dog is not None:
            dog.beat(what)
        print("STEP " + what, flush=True)
        kw = dict(enable_trace=True, read_from_device=False, reload_inputs=True,
                  reload_sampling_params=bool(rec.get("reload_sampling_params")), reset_sampling_state=reset,
                  slot_remap=remap)
        if defer:
            payload = self.ad.decode_forward(tok, pos, self.table(st, bucket), None, defer_device_sampling=True,
                                             sampling_params=None, **kw)
            out = self.ad.sample_deferred_decode(payload, greedy(bucket))
            return self.ad.process_decode_output_host(self._read(out), is_tokens=True).reshape(-1)
        out = self.ad.decode_forward(tok, pos, self.table(st, bucket), None, sampling_params=None, **kw)
        host = self.ad.process_decode_output_host(self._read(out), is_tokens=False)
        return host.reshape(host.shape[0], -1).float().argmax(-1)


def stress(st, dog, cycles, k, max_s, prompt=2048):
    """The served pattern before the hang, repeated: release the oldest row -> remap + reset + defer decode, k
    decodes, a prefix-hit prefill into the free slot -> remap + reset + defer decode, k decodes."""
    hot = {"f": "decode_forward", "defer_device_sampling": True, "reset_sampling_state": True,
           "reload_sampling_params": True}
    plain = {"f": "decode_forward", "defer_device_sampling": True}
    t0, recap = time.time(), 0
    keep = max(2, len(st.rows))
    for c in range(cycles):
        if time.time() - t0 > max_s:
            print(f"RES stress: time cap {max_s} s after {c} cycles", flush=True)
            break
        if len(st.rows) >= keep:
            old = min(range(len(st.rows)), key=lambda i: st.rows[i]["id"])
            if old == len(st.rows) - 1 and len(st.rows) > 1:  # the remap needs a condense move: not the last row
                old = 0
            st.release(old)
            st.step(dict(hot, slot_remap=True), dog)
            recap += 1
            for _ in range(k):
                st.step(plain, dog)
        used = {st.slot_of[r["id"]] for r in st.rows}
        slot = min(s for s in range(16) if s not in used)
        # the next turn of the released request's agent: its context again (positions stay bounded)
        s0 = max(0, (getattr(st, "gone_pos", 119552) - prompt) // BLOCK * BLOCK)
        dog.beat(f"stress prefill [{s0}, {s0 + prompt}) slot {slot}")
        st.prefill([s0], [s0 + prompt], [slot])
        st.step(dict(hot, slot_remap=True), dog)
        recap += 1
        for _ in range(k):
            st.step(plain, dog)
        if (c + 1) % 250 == 0:
            print(f"RES stress {c + 1} cycles, {recap} remap+reset+defer re-captures, {time.time() - t0:.0f} s, "
                  f"no hang", flush=True)
    return recap


def main():
    path = sys.argv[1]
    ntail = int(os.environ.get("NEMO_TAIL_DECODES", "10000"))
    t = time.perf_counter()
    recs = records(path)
    k0, live, nid, carry, need, notes0, notes1 = host_pass(recs, ntail)
    nd = sum(r["f"] == "decode_forward" for r in recs[k0:])
    print(f"RES host pass {time.perf_counter() - t:.1f} s: {len(recs)} records, tail from record {k0} ({nd} decodes); "
          f"live at the tail's start [(id, pos, slot)] {live}; next id {nid}; carry {carry}; NOTEs before / in the "
          f"tail {notes0} / {notes1}; largest position in the tail {max(need[i] for i, _, _ in live) if live else 0}",
          flush=True)
    if "--host" in sys.argv:
        return 0
    import ttnn  # noqa: F401

    from ..tt.common import close_mesh, open_mesh
    from .served_hang_repro import Watchdog

    max_seq = int(os.environ.get("NEMO_MAX_SEQ", "1048576"))
    nblocks = int(os.environ.get("NEMO_KV_BLOCKS", "8208"))
    dog = Watchdog(float(os.environ.get("NEMO_REPRO_HANG_S", "90")))
    mesh = open_mesh(trace_region_size=268435456)
    try:
        dev = Dev(mesh, max_seq, nblocks)
        print(f"RES decode MQA per bucket: {[(b, s.mqa) for b, s in dev.gen.steps.items()]}", flush=True)
        dog.beat("warm-up")
        t = time.perf_counter()
        dev.ad.warmup_model_prefill()
        dev.ad.warmup_model_decode()
        dev.ad.warmup_model_prefill(enable_trace=True)
        print(f"RES warm-up {time.perf_counter() - t:.1f} s", flush=True)
        st = State(dev, nblocks)
        st.next_id = nid
        # restore: rows in their order, each its own id / slot, its last block prefilled
        rows = []
        for rid, pos, slot in live:
            r = st.new(pos, slot, rid)
            st.ensure(r, pos)
            s0 = ((pos - 1) // BLOCK) * BLOCK
            dog.beat(f"restore id {rid} [{s0}, {pos}) slot {slot}")
            r["tok"] = dev.prefill(st, [(r, s0, pos, slot)])[0]
            rows.append(r)
        st.rows = rows
        print(f"RES restored {len(rows)} live rows", flush=True)
        t = time.perf_counter()
        drive(st, recs[k0:], dog, carry)
        print(f"RES tail replayed: {st.nstep} decode steps in {time.perf_counter() - t:.0f} s, NOTEs {st.notes}, "
              f"no hang", flush=True)
        spos = int(os.environ.get("NEMO_TAIL_STRESS_POS", "0"))
        if spos:  # bisect position vs re-capture: the same live count, fresh rows at about spos
            n = max(2, len(st.rows))
            while st.rows:
                st.release(len(st.rows) - 1)
            for i in range(n):
                p0 = spos + 64 * i
                st.prefill([(p0 - 1) // BLOCK * BLOCK], [p0], [i])
            st.rows = sorted(st.rows, key=lambda r: st.slot_of[r["id"]])
            st.gone_pos = spos
            print(f"RES stress rows reset to {[r['pos'] for r in st.rows]} (NEMO_TAIL_STRESS_POS)", flush=True)
        cycles = int(os.environ.get("NEMO_TAIL_CYCLES", "6000"))
        rc = stress(st, dog, cycles, int(os.environ.get("NEMO_TAIL_K", "3")),
                    float(os.environ.get("NEMO_TAIL_MAX_S", "5400")))
        print(f"RES stress: {rc} remap+reset+defer re-captures, no hang", flush=True)
        print("RESULT PASS (no hang)", flush=True)
    finally:
        close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
