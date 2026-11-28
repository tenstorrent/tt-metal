"""pfpc device test T1/T3: P standalone (no D, no network), repeated-prefix prompts through the ResidentStore.

Per request of the script: store.begin -> chunks on the chosen slot -> synced wall (compute), time to the first chunk done (proxy for 'time to first record': the first records of a request are readable once the
first chunk's layers are acked), then (P_VERIFY=1) bit-for-bit comparison of the slot's history records [0, cap) and the 40 window snapshots with a SAME-GRID cold control (the conversation's whole chunk history replayed
in a scratch slot) and PCC of the bf16 history rows / snapshots against a cold run on the STANDARD 5,120 grid (the numerics depend on the grid, not on the resume: resume_c [M pf2P]).
env: P_IDS (json with token_ids), P_MAXSEQ (multiple of 10,240), P_SLOTS (resident slots; the control / standard slots are two more), P_SCRIPT ("conv:n,conv:n,..."), P_VERIFY (0/1), P_REPEAT_COLD (0/1: also time the same request cold in
the scratch slot). Prints lines starting with 'PT1'.
CPU part of the cache: pf_two_node/p_prefix.py; design: dsv4-logs/program/pf_bringup/PLAN_P_PREFIX_CACHE.md."""

import json
import os
import time

import numpy as np
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from pf_two_node import frames as F
from pf_two_node import p_prefix as PP
from pf_two_node.export import RecordReader
from pf_two_node.test_p_export2 import build

MAXSEQ = int(os.environ.get("P_MAXSEQ", "102400"))
NSLOT = int(os.environ.get("P_SLOTS", "4"))
SCRIPT = []  # entries "conv:n" or "conv:n@div" (div: the prompt follows the conversation stream up to token div, then another stream = a compaction / divergence)
for x_ in os.environ.get("P_SCRIPT", "0:40000,0:40100,0:41700,0:43300,1:30000,0:46000,1:31500").split(","):
    c_, n_ = x_.split(":")
    SCRIPT.append((int(c_), int(n_.split("@")[0]), int(n_.split("@")[1]) if "@" in n_ else None))
SHARE = int(os.environ.get("P_SHARE", "0"))  # the first SHARE tokens of every conversation are the same (system prefix): cross-conversation sharing for P_XCONV
MULTI = os.environ.get("P_CKPT_MULTI", "0") == "1"
XCONV = os.environ.get("P_XCONV", "0") == "1"
GRID_MAX = int(os.environ.get("P_CKPT_GRID_MAX", "0"))
SMALL = os.environ.get("P_SMALL", "off")  # off | cont | ckpt (small-delta resume kinds, p_prefix.py)
VERIFY = os.environ.get("P_VERIFY", "1") == "1"
REPEAT_COLD = os.environ.get("P_REPEAT_COLD", "1") == "1"
IDS = os.environ["P_IDS"]
S = spec()
LBC = {1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_prefix_t1(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    ctrl, std = NSLOT, NSLOT + 1  # scratch slots
    t0 = time.time()
    runtime, kv = build(mesh_device, NSLOT + 2, MAXSEQ, chunk)
    model = runtime.model
    assert model.skip_mode == "exact"
    mv = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    print(f"PT1 build+compile {time.time()-t0:.1f} s; slots {NSLOT}+2 at max_seq {MAXSEQ}; DRAM allocated/bank {mv.total_bytes_allocated_per_bank/2**20:.0f} MiB free/bank {mv.total_bytes_free_per_bank/2**20:.0f} MiB", flush=True)
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40)
    reader = RecordReader(path, C.device_map(mesh_device, str(tmp_path / "device_map.json")))
    base_ids = np.asarray(json.load(open(IDS))["token_ids"], dtype=np.int64)
    store = PP.ResidentStore(NSLOT, MAXSEQ, small=SMALL, multi=MULTI, xconv=XCONV, grid_max=GRID_MAX)
    assert PP.last_start_exact(10240) == model.last_start(10240) and PP.last_start_exact(14848) == model.last_start(14848)  # the CPU rule is the model's rule

    def prompt(conv, n, div=None):
        a = np.take(base_ids, conv * 100003 + np.arange(n), mode="wrap")  # one stream per conversation: later turns extend earlier prompts
        if SHARE:
            a[:SHARE] = base_ids[:SHARE]
        if div is not None:
            a[div:] = np.take(base_ids, 7777777 + conv * 3 + np.arange(n - div), mode="wrap")
        return a

    def run(slot, plan, ids, first_only=False):
        t = time.perf_counter()
        t_first = None
        for i, (lo, hi, last) in enumerate(plan):
            inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
            runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=lo, actual_end=hi, request_id=0, last=last, global_write_start=lo)
            ttnn.deallocate(inp)
            if i == 0 and t_first is None:
                ttnn.synchronize_device(mesh_device)
                t_first = time.perf_counter() - t
        ttnn.synchronize_device(mesh_device)
        return time.perf_counter() - t, t_first

    def dump(slot, cap):
        d = {}
        for cfg, ls in LBC.items():
            for layer in ls:
                d[(cfg, layer)] = b"".join(reader.record(cfg, slot, layer, p) for p in range(0, cap, 32))
        for layer in range(40):
            d[(0, layer)] = b"".join(reader.record(0, slot, layer, p) for p in range(0, 128, 32))
        return d

    def compare(a, b):
        nrec = bad = 0
        for k, v in a.items():
            if k[0] == 0:
                continue
            rb = F.CFG[k[0]][3]
            n = len(v) // rb
            nrec += n
            bad += sum(v[i * rb : (i + 1) * rb] != b[k][i * rb : (i + 1) * rb] for i in range(n))
        snaps = [k[1] for k, v in a.items() if k[0] == 0 and v != b[k]]
        compare.per = {}
        for k, v in a.items():  # per (cfg, layer): differing records, and the first differing position (rows below the restart base come from the donor copy)
            if k[0] == 0:
                continue
            rb = F.CFG[k[0]][3]
            dif = [i for i in range(len(v) // rb) if v[i * rb : (i + 1) * rb] != b[k][i * rb : (i + 1) * rb]]
            if dif:
                compare.per[f"{k[0]}:{k[1]}"] = (len(dif), dif[0] * 32, dif[-1] * 32)
        return bad, nrec, snaps

    def bf16_pcc(a, b):
        worst = 1.0
        for k, v in a.items():
            if k[0] in (1, 3, 0):  # bf16 rows (compressed latents, window snapshots)
                x = torch.frombuffer(bytearray(v), dtype=torch.bfloat16)
                y = torch.frombuffer(bytearray(b[k]), dtype=torch.bfloat16)
                worst = min(worst, pcc(x.float(), y.float()))
        return worst

    history = {}  # slot -> list of chunk tuples executed in the slot so far (the same-grid control replays them)
    rows = []
    for i, (conv, n, div) in enumerate(SCRIPT):
        ids = prompt(conv, n, div)
        d = store.begin(ids, n, 512)
        if d is None:
            print(f"PT1 req {i} conv {conv} N={n}: NOT SERVABLE / no slot {store.stats}", flush=True)
            continue
        plan = d.chunks
        st_ = runtime.state(kv, d.slot)
        src_hist = history.get(d.donor_slot if d.kind == "xconv" else d.slot, [])  # the chunk history the rows below ``base`` came from
        if d.kind == "xconv":  # host copy of the donor's served rows [0, base)
            src_ = runtime.state(kv, d.donor_slot)
            for l_ in (2, 8, 14, 20):
                for n_, t_ in src_.compress[l_].by_config().items():
                    st_.compress[l_].by_config()[n_].load_host(t_.to_host(d.base)[: d.base // t_.ratio], 0)
            ttnn.synchronize_device(mesh_device)
        if d.kind in ("ckpt", "xconv"):
            for l_ in range(20):
                st_.window[l_].load_ring(d.load_ckpt[l_], d.base)
            st_.load_tokens(torch.tensor(ids[: d.base], dtype=torch.int64))
        orig_check = model._check_last_start
        if d.kind == "cont":
            model._check_last_start = lambda *a_, **k_: None
        ckpt_new, ckpt_at, extra = None, None, {}
        t_all, t_first = 0.0, 0.0
        t0_ = time.perf_counter()
        for k_, (lo, hi, last) in enumerate(plan):
            if GRID_MAX and not last and 0 < lo <= GRID_MAX and lo % chunk == 0:
                ttnn.synchronize_device(mesh_device)
                extra[lo] = {l_: st_.window[l_].ring_host(lo).float().clone() for l_ in range(20)}
            if last and SMALL in ("ckpt", "both"):
                ttnn.synchronize_device(mesh_device)
                ckpt_new, ckpt_at = {l_: st_.window[l_].ring_host(lo).float().clone() for l_ in range(20)}, lo
            inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
            runtime.prefill_chunk(inp, kv, slot_id=d.slot, actual_start=lo, actual_end=hi, request_id=0, last=last, global_write_start=lo)
            ttnn.deallocate(inp)
            if k_ == 0:
                ttnn.synchronize_device(mesh_device)
                t_first = time.perf_counter() - t0_
        ttnn.synchronize_device(mesh_device)
        t_all = time.perf_counter() - t0_ if plan else 0.0
        model._check_last_start = orig_check
        if d.kind in ("resume", "cont"):
            history[d.slot] = history.get(d.slot, []) + list(plan)
        elif d.kind in ("ckpt", "xconv"):
            history[d.slot] = [c for c in src_hist if c[1] <= d.base] + list(plan)  # rows below the restart position come from the earlier chunks (the donor's for xconv); the restart replaces the rest
        elif d.kind == "cold":
            history[d.slot] = list(plan)
        store.commit(d, ids, ckpt=ckpt_new, ckpt_pos=ckpt_at, extra=extra or None)
        line = dict(i=i, conv=conv, n=n, div=div, donor=d.donor_slot, mode=d.mode, kind=d.kind, slot=d.slot, base=d.base, cap=d.cap, reason=d.reason, chunks=len(plan), compute_s=round(t_all, 4), first_chunk_s=round(t_first, 4), evicted=len(d.evicted))
        if REPEAT_COLD:
            tc, tcf = run(std, PP.chunk_plan(0, d.end, d.last_start), ids)  # the same request cold on the standard grid (scratch slot)
            line.update(cold_compute_s=round(tc, 4), cold_first_chunk_s=round(tcf, 4))
        if VERIFY:
            cplan = history[d.slot]
            run(ctrl, cplan, ids)  # same-grid cold control (conversation history of chunks)
            got, ref = dump(d.slot, d.cap), dump(ctrl, d.cap)
            bad, nrec, snaps = compare(got, ref)
            line.update(same_grid_diff_records=bad, of=nrec, same_grid_diff_snapshots=len(snaps), diff_by_cfg_layer=getattr(compare, 'per', {}))
            if REPEAT_COLD:
                run(std, PP.chunk_plan(0, d.end, d.last_start), ids)
                sref = dump(std, d.cap)
                line.update(pcc_vs_standard_grid=round(bf16_pcc(got, sref), 6))
        rows.append(line)
        print("PT1 " + json.dumps(line), flush=True)
    mv = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    print(f"PT1 store stats {dict(store.stats)}; DRAM after: allocated/bank {mv.total_bytes_allocated_per_bank/2**20:.0f} MiB free/bank {mv.total_bytes_free_per_bank/2**20:.0f} MiB", flush=True)
    res = [r for r in rows if r["mode"] == "resume"]
    if VERIFY:
        assert all(r["same_grid_diff_records"] == 0 and r["same_grid_diff_snapshots"] == 0 for r in res), "a resumed request differs from its same-grid control"
    print(f"PT1 DONE resumed {len(res)} of {len(rows)}", flush=True)
