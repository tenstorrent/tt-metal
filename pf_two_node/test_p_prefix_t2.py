"""pfpc device test T2: can a resumed request continue from the resident cap with the decoder layers ON (no tail recompute), i.e. drop the delta >= 3,072 floor?
A (N_A) runs cold in slot 0 (exact mode). Print the decoder layers' window ``missing`` / ``carry_masked(cap_A)`` (model bookkeeping: attention.py:748-785). For each delta d: B = A + d tokens (end_B = cap_A + d, 512 grid), the
last chunk (cap_A, end_B, True) is run from the resident slot with ``model._check_last_start`` bypassed (CANDIDATE), after A is re-run in slot 0 to restore the state; the REFERENCE is the cold standard-grid
request of B (exact by design, last chunk from last_start(end_B)) in a scratch slot. Compared: the 40 window snapshots (cfg 0; layers 20-39 are the decoder rings: the question) and the history rows [0, cap_B) (PCC of the bf16 rows),
and 'same grid' bit-equality for layers 0-19 history (the candidate's chunk grid differs from the reference below the floor, so exactness is by PCC, with the floor case d >= 3,072 (resume as in resume_c) as the yardstick).
env: P_IDS, P_MAXSEQ (102400), P_NA (40000), P_DELTAS (512,1024,2048,2560,3072,4096). Lines start with 'PT2'."""

import json
import os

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
NA = int(os.environ.get("P_NA", "40000"))
DELTAS = [int(x) for x in os.environ.get("P_DELTAS", "512,1024,2048,2560,3072,4096").split(",")]
IDS = os.environ["P_IDS"]
S = spec()
LBC = {1: [2, 8, 14], 3: [20]}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_prefix_t2(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    runtime, kv = build(mesh_device, 2, MAXSEQ, chunk)
    model = runtime.model
    assert model.skip_mode == "exact"
    reader = RecordReader(C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40), C.device_map(mesh_device, str(tmp_path / "device_map.json")))
    ids = np.asarray(json.load(open(IDS))["token_ids"], dtype=np.int64)[: NA + max(DELTAS) + 8]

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

    def bf(v):
        return torch.frombuffer(bytearray(v), dtype=torch.bfloat16).float()

    endA, capA = PP.plan_end(NA + 1, 512)
    planA = PP.chunk_plan(0, endA, PP.last_start_exact(endA))
    run(0, planA)
    st = runtime.state(kv, 0)
    print(f"PT2 A: end={endA} plan={planA}", flush=True)
    for i in model.decoder:
        w = st.window[i]
        print(f"PT2 decoder layer {i}: missing={w.missing} carry_masked({endA})={w.carry_masked(endA)}", flush=True)
        if i >= model.decoder[0] + 2:
            break
    bypass = lambda *a, **k: None
    for d in DELTAS:
        nb = endA + d + 1
        endB, _ = PP.plan_end(nb, 512)
        lsB = PP.last_start_exact(endB)
        # reference: cold standard grid in slot 1
        run(1, PP.chunk_plan(0, endB, lsB))
        ref = dump(1, endB)
        # candidate: slot 0 back to 'A computed', then ONE continuation chunk from the resident cap with the decoder on
        run(0, planA)
        orig = model._check_last_start
        model._check_last_start = bypass
        try:
            plan = [(endA + k, min(endA + k + chunk, endB), False) for k in range(0, 0)]  # (none: delta <= one chunk)
            plan = [(endA, endB, True)] if endB - endA <= chunk else [(lo, min(lo + chunk, endB), lo + chunk >= endB) for lo in range(endA, endB, chunk)]
            run(0, plan)
        except Exception as e:  # noqa
            print(f"PT2 d={d}: candidate REFUSED/FAILED: {e!r}"[:400], flush=True)
            model._check_last_start = orig
            continue
        model._check_last_start = orig
        got = dump(0, endB)
        sn = {l: pcc(bf(got[(0, l)]), bf(ref[(0, l)])) for l in range(40)}
        hist = {k: pcc(bf(got[k]), bf(ref[k])) for k in got if k[0] in (1, 3)}
        dec_min = min(sn[l] for l in range(20, 40))
        enc_min = min(sn[l] for l in range(0, 20))
        print(f"PT2 d={d} end_B={endB} last_start_B={lsB} floor_ok={endA <= lsB}: snapshot PCC vs cold standard grid: layers 0-19 min {enc_min:.5f}, decoder layers 20-39 min {dec_min:.5f}; history PCC min {min(hist.values()):.5f}; worst decoder layer {min(range(20, 40), key=lambda l: sn[l])}", flush=True)
    print("PT2 DONE", flush=True)
