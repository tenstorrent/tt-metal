"""Compiles and trace re-captures left after the served warm-up, reproduced in one process without vLLM (follow-up of
job served_warm: target 0 new programs after warm-up). Generator as the server builds it (B=16, decode buckets,
max_seq_len NEMO_MAX_SEQ (default 1M), 9216 KV blocks, the adapter's warm-up: warm_prefill, prepare_traces,
warm_prefill again), then:
  bench   the B=1 and B=16 128/128 pattern: prefill slot 0, 4 decodes at bucket 1; prefill slot 0, then slots 1..15
          in one call, 4 decodes at bucket 16 (decode through the adapter's decode_forward with greedy sampling
          params, as the plugin calls it)
  replay  every gen.prefill call (starts after prefix clipping, ends, slots) of a served step log after its warm-up,
          in order, each followed by one decode of its rows
  bits    (NEMOCHONK_PREFILL_RTLAST=1 only) last-token hidden with RT_LAST off vs on at start 0, lengths 21 / 128 /
          300 / 1000: bit-identical expected (the head read is row-wise)
Every ttnn op that adds program cache entries after warm-up is printed (COMPILE: phase, call, op, input shapes,
model frames), and each re-capture with the live post-capture buffers' allocating ops (UNSAFE).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_warmcheck STEPS_JSONL [MAX_CALLS]"""
import json
import math
import os
import sys
import time
import traceback
from types import SimpleNamespace

import torch

import ttnn

from ..tt import model as M
from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator
from ..tt.generator_vllm import NemoChonkForCausalLM

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUR = {"phase": "warmup", "call": None}
LOG = []


def frames():
    out = [f"{os.path.relpath(f.filename, HERE)}:{f.lineno} {f.name}" for f in traceback.extract_stack()[:-2]
           if f.filename.startswith(HERE) and "prefill_warmcheck" not in f.filename]
    return out[-4:]


def hook_ops(mesh):
    import ttnn.decorators as dec

    count = mesh.num_program_cache_entries
    inner = dec.FastOperation.__call__

    def call(op, *args, **kwargs):
        n0 = count()
        try:
            return inner(op, *args, **kwargs)
        finally:
            n1 = count()
            if n1 != n0 and CUR["phase"] != "warmup":
                shapes = []
                for a in list(args)[:4]:
                    try:
                        shapes.append(list(a.shape))
                    except Exception:
                        shapes.append(type(a).__name__)
                rec = dict(CUR, op=op.python_fully_qualified_name, n=n1 - n0, shapes=shapes, at=frames())
                LOG.append(rec)
                print(f"COMPILE {rec['phase']} {rec['call']} op={rec['op']} n={rec['n']} in={shapes} at={rec['at']}",
                      flush=True)

    dec.FastOperation.__call__ = call


def hook_unsafe(gen):
    from ttnn._ttnn.operations.trace import get_unsafe_tracked_ids

    fn = gen._traces_unsafe

    def call():
        r = fn()
        if r is True:
            agg = {}
            for t in gen._traces():
                for _bid, c in dict(get_unsafe_tracked_ids(gen.mesh, t)).items():
                    agg[str(c)] = agg.get(str(c), 0) + 1
            print(f"UNSAFE {CUR['phase']} {CUR['call']} {sum(agg.values())} buffers: {agg}", flush=True)
        return r

    gen._traces_unsafe = call


class Rig:
    def __init__(self, mesh, max_seq, nblocks, slot_window):
        self.gen = NemoGenerator(mesh, max_batch=16, max_seq_len=max_seq, block_size=128)
        self.ad = NemoChonkForCausalLM(self.gen)
        self.ad.allocate_kv_cache((nblocks, 1, 128, 256), None, 8)
        self.W = self.gen.W
        self.win = slot_window
        self.base = 66  # warm-up uses blocks 0 .. 65
        assert self.base + 16 * slot_window <= nblocks
        self.pos = {}  # slot -> next position
        self.rng = torch.Generator().manual_seed(0)
        self.ids = torch.randint(1000, 100000, (16, slot_window * 128), generator=self.rng)

    def table(self, slots):
        t = torch.zeros(len(slots), self.W, dtype=torch.int32)
        for i, s in enumerate(slots):
            t[i, : self.win] = torch.arange(self.base + s * self.win, self.base + (s + 1) * self.win)
        return t

    def counters(self):
        st = self.gen.stats
        return self.gen.mesh.num_program_cache_entries(), st["trace_recaptures"], st["trace_recapture_ms"]

    def prefill(self, starts, ends, slots):
        n = max(ends)
        tok = torch.zeros(len(slots), n, dtype=torch.int64)
        for i, s in enumerate(slots):
            tok[i, : ends[i]] = self.ids[s, : ends[i]]
        c0 = self.counters()
        self.gen.prefill(tok, starts, ends, slots, self.table(slots), [True] * len(slots))
        self.gen.sample_prefill(slots)
        c1 = self.counters()
        for s, e in zip(slots, ends):
            self.pos[s] = e
        return c1[0] - c0[0]

    def decode(self, slots, steps, sp):
        bucket = next(b for b in self.gen.buckets if b >= max(slots) + 1)
        tok = torch.zeros(bucket, dtype=torch.int64)
        pos = torch.full((bucket,), -1, dtype=torch.int64)
        for s in slots:
            pos[s] = self.pos[s]
        c0 = self.counters()
        for k in range(steps):
            out = self.ad.decode_forward(tok, pos, self.table(range(bucket)), None, enable_trace=True,
                                         read_from_device=False, sampling_params=sp, reload_inputs=k == 0,
                                         reload_sampling_params=k == 0, reset_sampling_state=k == 0)
            self.gen.read_output(out)
        for s in slots:
            self.pos[s] += steps
        c1 = self.counters()
        return c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]


def greedy(n):
    return SimpleNamespace(temperature=[0.0] * n, top_k=[-1] * n, top_p=[1.0] * n, min_p=[0.0] * n, seed=[None] * n)


def replay_rows(path, limit):
    """gen.prefill (starts, ends, slots) after the log's warm-up records, in order."""
    rows, warm = [], True
    for ln in open(path):
        r = json.loads(ln)
        if r["f"].startswith("warmup"):
            warm = False
            continue
        if not warm and r["f"] == "gen.prefill":
            rows.append((r["starts"], r["ends"], r["slots"]))
    return rows[:limit]


def bits(rig):
    """RT_LAST off vs on: last-token hidden of start-0 rows into the dummy slot (state reset at start 0)."""
    m = rig.gen.model
    pt = rig.table([0])[0]
    out = []
    for T in (21, 128, 300, 1000):
        ids = rig.ids[0, :T]
        hs = []
        for on in (False, True):
            M.RT_LAST = on
            h = m.prefill_row(ids, 0, m.dummy_slot, pt, want_hidden=True)
            hs.append(ttnn.to_torch(ttnn.get_device_tensors(h)[0]).float().reshape(-1)[: M.ckpt.D])
        M.RT_LAST = True
        same = torch.equal(hs[0], hs[1])
        d = (hs[0] - hs[1]).abs().max().item()
        print(f"BITS T={T}: {'bit-identical' if same else 'DIFFERENT'} max|d|={d:.3g}", flush=True)
        out.append(same)
    return all(out)


def main():
    path = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    max_seq = int(os.environ.get("NEMO_MAX_SEQ", "1048576"))
    rows = replay_rows(path, limit)
    longest = max([max(e) for _, e, _ in rows] + [128])
    win = math.ceil((longest + 64) / 128) + 1
    print(f"RES rt_last={M.RT_LAST} buckets_on={M.buckets_on()} max_seq={max_seq} replay calls {len(rows)} "
          f"longest {longest} slot window {win} blocks", flush=True)
    mesh = open_mesh(trace_region_size=268435456)
    ok = True
    try:
        with heartbeat("prefill_warmcheck"):
            rig = Rig(mesh, max_seq, 9216, win)
            gen = rig.gen
            hook_ops(mesh)
            hook_unsafe(gen)
            t = time.perf_counter()
            p0 = mesh.num_program_cache_entries()
            rig.ad.warmup_model_prefill()
            p1 = mesh.num_program_cache_entries()
            rig.ad.warmup_model_decode()
            p2 = mesh.num_program_cache_entries()
            rig.ad.warmup_model_prefill(enable_trace=True)
            p3 = mesh.num_program_cache_entries()
            print(f"RES warm-up {time.perf_counter() - t:.1f} s: programs prefill {p1 - p0}, decode {p2 - p1}, "
                  f"prefill again {p3 - p2}", flush=True)
            tot = {"programs": 0, "recaptures": 0}

            def note(phase, what, n, rc=(0, 0)):
                tot["programs"] += n
                tot["recaptures"] += rc[0]
                print(f"CALL {phase} {what}: programs {n} recaptures {rc[0]} ({rc[1]} ms)", flush=True)

            # bench pattern
            CUR.update(phase="bench", call="prefill b1 (0,128) [0]")
            note("bench", CUR["call"], rig.prefill([0], [128], [0]))
            CUR.update(call="decode b1 x4")
            n, rc, ms = rig.decode([0], 4, greedy(1))
            note("bench", CUR["call"], n, (rc, ms))
            CUR.update(call="prefill (0,128) [0]")
            note("bench", CUR["call"], rig.prefill([0], [128], [0]))
            CUR.update(call="prefill (0,128) x15 [1..15]")
            note("bench", CUR["call"], rig.prefill([0] * 15, [128] * 15, list(range(1, 16))))
            CUR.update(call="decode b16 x4")
            n, rc, ms = rig.decode(list(range(16)), 4, greedy(16))
            note("bench", CUR["call"], n, (rc, ms))
            CUR.update(call="decode b16 x4 (again)")
            n, rc, ms = rig.decode(list(range(16)), 4, greedy(16))
            note("bench", CUR["call"], n, (rc, ms))
            bench = dict(tot)
            # served replay
            for k, (st, en, sl) in enumerate(rows):
                if max(en) > win * 128 - 64:
                    continue
                CUR.update(phase="replay", call=f"#{k} {list(zip(st, en))} slots {sl}")
                n = rig.prefill(st, en, sl)
                n2, rc, ms = rig.decode(sl, 1, greedy(max(sl) + 1))
                note("replay", CUR["call"], n + n2, (rc, ms))
            print(f"SUMMARY rt_last={M.RT_LAST} after warm-up: bench {bench['programs']} programs "
                  f"{bench['recaptures']} re-captures; replay {tot['programs'] - bench['programs']} programs "
                  f"{tot['recaptures'] - bench['recaptures']} re-captures ({len(rows)} calls)", flush=True)
            by = {}
            for r in LOG:
                key = (r["op"], r["at"][-1] if r["at"] else "")
                by[key] = by.get(key, 0) + r["n"]
            for (op, at), n in sorted(by.items(), key=lambda kv: -kv[1]):
                print(f"BYOP {n:4d} {op} at {at}", flush=True)
            if M.RT_LAST:
                CUR.update(phase="bits", call="bits")
                ok = bits(rig)
        print(f"RESULT {'PASS' if ok else 'FAIL'} (bits {'identical' if ok else 'differ'})", flush=True)
    finally:
        close_mesh(mesh)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
