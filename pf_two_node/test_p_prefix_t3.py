"""pfpc device test T3: is the PCC spread of a ckpt resume vs the standard 5,120-grid cold run inherent chunk-grid dependence? For prompts B (conv 0, N_B in P_NBS) compare against the standard-grid cold run the worst PCC (per class:
history bf16 rows cfg1/cfg3, window snapshots of layers 0-19, of layers 20-39) of (a) a ckpt resume of A=P_NA, (b) cold runs on SHIFTED grids (first chunk shorter by P_SHIFTS tokens, then 5,120 chunks, exact last chunk).
env: P_IDS, P_MAXSEQ, P_NA (40000), P_NBS (41700,43300,46000), P_SHIFTS (1408,3584). Lines 'PT3'."""
import json
import os

import numpy as np
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from pf_two_node import p_prefix as PP
from pf_two_node.export import RecordReader
from pf_two_node.test_p_export2 import build

MAXSEQ = int(os.environ.get("P_MAXSEQ", "102400"))
NA = int(os.environ.get("P_NA", "40000"))
NBS = [int(x) for x in os.environ.get("P_NBS", "41700,43300,46000").split(",")]
SHIFTS = [int(x) for x in os.environ.get("P_SHIFTS", "1408,3584").split(",")]
IDS = os.environ["P_IDS"]
S = spec()
LBC = {1: [2, 8, 14], 3: [20]}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_prefix_t3(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    runtime, kv = build(mesh_device, 4, MAXSEQ, chunk)
    reader = RecordReader(C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40), C.device_map(mesh_device, str(tmp_path / "device_map.json")))
    ids = np.asarray(json.load(open(IDS))["token_ids"], dtype=np.int64)[: max(NBS) + 8]

    def run(slot, plan):
        for lo, hi, last in plan:
            inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
            runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=lo, actual_end=hi, request_id=0, last=last, global_write_start=lo)
            ttnn.deallocate(inp)
        ttnn.synchronize_device(mesh_device)

    def dump(slot, cap):
        d = {}
        for cfg, ls in LBC.items():
            for layer in ls:
                d[(cfg, layer)] = b"".join(reader.record(cfg, slot, layer, p) for p in range(0, cap, 32))
        for layer in range(40):
            d[(0, layer)] = b"".join(reader.record(0, slot, layer, p) for p in range(0, 128, 32))
        return d

    bf = lambda v: torch.frombuffer(bytearray(v), dtype=torch.bfloat16).float()

    def classes(a, b):
        hist = min(pcc(bf(a[k]), bf(b[k])) for k in a if k[0] in (1, 3))
        enc = min(pcc(bf(a[(0, l)]), bf(b[(0, l)])) for l in range(20))
        dec = min(pcc(bf(a[(0, l)]), bf(b[(0, l)])) for l in range(20, 40))
        return f"hist {hist:.5f} snap0-19 {enc:.5f} snap20-39 {dec:.5f}"

    def shifted(end, ls, sh):
        first = min(sh, ls)
        plan = [(0, first, False)] + [(lo, min(lo + chunk, ls), False) for lo in range(first, ls, chunk)] + [(ls, end, True)]
        return [p for p in plan if p[1] > p[0]]

    # A once (cold, ckpt captured before its last chunk)
    st = PP.ResidentStore(2, MAXSEQ, small="ckpt")
    dA = st.begin(ids, NA, 512)
    st_ = runtime.state(kv, dA.slot)
    run(dA.slot, dA.chunks[:-1])
    ckptA = {l: st_.window[l].ring_host(dA.chunks[-1][0]).float().clone() for l in range(20)}
    run(dA.slot, dA.chunks[-1:])
    st.commit(dA, ids, ckpt=ckptA, ckpt_pos=dA.chunks[-1][0])
    base_after_A = dA.chunks
    print(f"PT3 A: N={NA} slot {dA.slot} chunks {dA.chunks}", flush=True)
    for nb in NBS:
        endB, _ = PP.plan_end(nb, 512)
        lsB = PP.last_start_exact(endB)
        ref_plan = PP.chunk_plan(0, endB, lsB)
        run(2, ref_plan)
        ref = dump(2, endB)
        # (a) ckpt resume: restore slot dA.slot to 'A computed' (re-run A), then resume
        run(dA.slot, base_after_A)
        d = st.begin(ids, nb, 512)
        if d is None or d.kind != "ckpt":
            print(f"PT3 N_B={nb}: store decision {None if d is None else d.kind} (not ckpt): skip resume", flush=True)
        else:
            for l in range(20):
                st_.window[l].load_ring(d.load_ckpt[l], d.base)
            st_.load_tokens(torch.tensor(ids[: d.base], dtype=torch.int64))
            run(d.slot, d.chunks)
            got = dump(d.slot, endB)
            print(f"PT3 N_B={nb} end={endB} ckpt-resume (base {d.base}, {len(d.chunks)} chunks) vs standard cold: {classes(got, ref)}", flush=True)
            st.abort(d)
            st.commit(st.begin(ids, NA, 512) or dA, ids, ckpt=ckptA, ckpt_pos=base_after_A[-1][0]) if False else None
            st.slots[dA.slot] = None
            st.slots[dA.slot] = PP.Entry(dA.slot, dA.cap, PP.key_at(PP.chain_hashes(ids[: dA.cap]), dA.cap), np.array(ids[: dA.cap], dtype=np.uint32), 0.0, ckpt_pos=base_after_A[-1][0], ckpt=ckptA)
        # (b) cold on shifted grids
        for sh in SHIFTS:
            run(3, shifted(endB, lsB, sh))
            print(f"PT3 N_B={nb} cold shifted grid (first chunk {sh}) vs standard cold: {classes(dump(3, endB), ref)}", flush=True)
    print("PT3 DONE", flush=True)
