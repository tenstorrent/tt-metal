"""pf2P I2 prototype: P takes SMALL deltas by resuming from a checkpoint of the window ring taken at A's last_start (the state just before A's exact tail chunk).
A (N_A) runs on slot 0 with a saved ring checkpoint (layers 0-19 window rows [ls_A-128, ls_A), host copy 20 x 128 KiB) and the ids; for each delta d: B = A + d tokens;
slot 0 is returned to 'A computed' (A re-run), the ring checkpoint + ids are loaded back (state.window[l].load_ring, state.load_tokens), and B is resumed from ls_A:
chunks (ls_A, ls_B, False) [if ls_B > ls_A] + (ls_B, end_B, True). Compared with a cold B on the SAME chunk grid (A's grid below ls_A, then the same chunks), slot 1:
all history records [0, cap_B) and the 40 snapshots, bit for bit. env P_IDS, P_MAXSEQ, P_NA, P_DELTAS."""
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
from pf_two_node.export import RecordReader
from pf_two_node.test_p_export2 import build

MAXSEQ = int(os.environ.get("P_MAXSEQ", "51200"))
NA = int(os.environ.get("P_NA", "10300"))
DELTAS = [int(x) for x in os.environ.get("P_DELTAS", "100,500,1000,2000,2400,3000,4500").split(",")]
IDS = os.environ["P_IDS"]
S = spec()
LBC = {1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_resume2(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    runtime, kv = build(mesh_device, 2, MAXSEQ, chunk)
    model = runtime.model
    assert model.skip_mode == "exact"
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40)
    reader = RecordReader(path, C.device_map(mesh_device, str(tmp_path / "device_map.json")))
    ids = np.asarray(json.load(open(IDS))["token_ids"], dtype=np.int64)[:30000]

    def run(slot, plan):
        t = time.perf_counter()
        for lo, hi, last in plan:
            inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
            runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=lo, actual_end=hi, request_id=0, last=last, global_write_start=lo)
            ttnn.deallocate(inp)
        ttnn.synchronize_device(mesh_device)
        return time.perf_counter() - t

    def cold_plan(n):
        end = (n - 1) // 512 * 512
        ls = model.last_start(end)
        return end, [(lo, min(lo + chunk, ls), False) for lo in range(0, ls, chunk)] + [(ls, end, True)]

    def dump(slot, cap):
        d = {}
        for cfg, ls in LBC.items():
            for layer in ls:
                d[(cfg, layer)] = b"".join(reader.record(cfg, slot, layer, p) for p in range(0, cap, 32))
        for layer in range(40):
            d[(0, layer)] = b"".join(reader.record(0, slot, layer, p) for p in range(0, 128, 32))
        return d

    def diff(a, b):
        nrec = bad = 0
        for k, v in a.items():
            if k[0] == 0:
                continue
            rb = F.CFG[k[0]][3]
            n = len(v) // rb
            nrec += n
            bad += sum(v[i * rb : (i + 1) * rb] != b[k][i * rb : (i + 1) * rb] for i in range(n))
        snap = [k[1] for k, v in a.items() if k[0] == 0 and v != b[k]]
        return bad, nrec, snap

    endA, planA = cold_plan(NA)
    lsA = planA[-1][0]
    pre, tail = planA[:-1], planA[-1:]
    # A: run the chunks before the tail, checkpoint the ring (layers 0-19) and ids, run the tail
    run(0, pre)
    st = runtime.state(kv, 0)
    ckpt = {l: st.window[l].ring_host(lsA).float().clone() for l in range(20)}
    ckpt_bytes = sum(v.numel() * 2 for v in ckpt.values())
    run(0, tail)
    print(f"R2 A: N={NA} cap={endA} last_start={lsA}; ring checkpoint of layers 0-19 at {lsA}: {ckpt_bytes/2**20:.2f} MiB host", flush=True)
    for d in DELTAS:
        NB = NA + d
        endB, planB = cold_plan(NB)
        lsB = planB[-1][0]
        if lsB < lsA:
            print(f"R2 d={d}: N_B={NB} cap_B={endB} last_start_B={lsB} < ckpt position {lsA}: not covered by this checkpoint", flush=True)
            continue
        tail_chunks = ([(lsA, lsB, False)] if lsB > lsA else []) + [(lsB, endB, True)]
        grid = [(lo, min(hi, lsA), False) for lo, hi, _ in planA[:-1]] + tail_chunks
        if any(hi - lo > chunk for lo, hi, _ in tail_chunks):
            print(f"R2 d={d}: needs more than one extra chunk {tail_chunks}", flush=True)
            continue
        # cold control, same grid, slot 1
        tC = run(1, grid)
        cold = dump(1, endB)
        # slot 0: back to 'A computed', then restore the checkpoint and resume from lsA
        run(0, planA)
        st = runtime.state(kv, 0)
        t0 = time.perf_counter()
        for l in range(20):
            st.window[l].load_ring(ckpt[l], lsA)
        st.load_tokens(torch.tensor(ids[:lsA], dtype=torch.int64))
        ttnn.synchronize_device(mesh_device)
        tRestore = time.perf_counter() - t0
        tR = run(0, tail_chunks)
        res = dump(0, endB)
        bad, nrec, snap = diff(res, cold)
        print(f"R2 d={d}: N_B={NB} cap_B={endB} last_start_B={lsB} resume chunks={tail_chunks} restore {tRestore*1e3:.0f} ms + compute {tR*1e3:.0f} ms "
              f"(cold same-grid whole request {tC*1e3:.0f} ms) -> records differing {bad} of {nrec}, snapshot layers differing {len(snap)} {snap[:10]}", flush=True)
    print("R2 DONE", flush=True)
