"""GDP mixer sublayer program (tt/fused/gdp_block.py) on real block weights over consecutive steps vs fp64 references:
the device model (bfp8 weights, activations rounded as their producers round them, bf16 projection) and fp32.

Each step writes a fresh residual X_t (token embeddings in the 3 streams, plus noise), runs the program (parities
alternate), and compares the update Y - X_t; the GDP states of the references run alongside.
    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_gdp_block --batch 1
"""
from __future__ import annotations

import argparse
import time

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.ccl import ccl_cores
import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import gap_report
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.gdp_block import (
    WO_K, GdpMixer, default_layout)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import D, HubPlan, ResidualState
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.resident import Landings
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import GAIN_TOL, gain, round_srcb
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn import (
    MAX_FORGET, rmsnorm, time_pair)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    bfp8_roundtrip, pcc, span_cycles, summarize_trace)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import decode as gd
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import role as gr


class Ref:
    """fp64 reference of the sublayer with its own GDP states; `dev=True` models the device's roundings."""

    def __init__(self, w, conn, TP, B, dev):
        self.w, self.c, self.TP, self.B, self.dev = w, conn, TP, B, dev
        self.Wp, self.Wo = [], []
        for c in range(TP):
            Wp = gd.projection_weight(w, c)  # [3072, 4640]
            Wo = w.wo[:, c * WO_K:(c + 1) * WO_K]
            if dev:
                Wp = bfp8_roundtrip(Wp.T.contiguous()).T
                Wo = bfp8_roundtrip(Wo.contiguous())
            self.Wp.append(Wp.double())
            self.Wo.append(Wo.double())
        nh = TP * gd.H_LOCAL
        self.S = [[torch.zeros(64, 128, dtype=torch.float64) for _ in range(nh)] for _ in range(B)]
        self.C = [[torch.zeros(3, gd.CH, dtype=torch.float64) for _ in range(nh)] for _ in range(B)]

    def step(self, X):
        c = self.c
        a = torch.einsum("s,bsd->bd", torch.sigmoid(c["read"]).double(), X.double())
        g = rmsnorm(a, c["gamma"].double())
        if self.dev:
            g = round_srcb(g.float()).double()
        u = torch.zeros(self.B, D, dtype=torch.float64)
        for ch in range(self.TP):
            proj = g @ self.Wp[ch]
            if self.dev:
                proj = proj.float().bfloat16().double()
            P = torch.zeros(self.B, WO_K, dtype=torch.float64)
            for b in range(self.B):
                for h in range(gd.H_LOCAL):
                    H = ch * gd.H_LOCAL + h
                    p, self.C[b][H], self.S[b][H], _ = gd.reference_step(proj[b], self.C[b][H], self.S[b][H],
                                                                         self.w, ch, h)
                    P[b, h * 64:(h + 1) * 64] = p
            if self.dev:
                P = round_srcb(P.float()).double()
            u += P @ self.Wo[ch].T
        wr = 2.0 * torch.sigmoid(c["write"]).double()
        ret = 1.0 - MAX_FORGET * torch.sigmoid(-c["ret"]).double()
        return X.double() * ret.view(1, 3, 1) + u.unsqueeze(1) * wr.view(1, 3, 1)


# update rel err vs the device model (bfp8 weights, device-rounded activations): good runs <= 1.4e-3; a defect
# (wrong conv rows, gdp_convrows) passed the gain / pcc checks at 2e-2
REL_TOL = 5e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--upc", type=int, default=1)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--per-bank", type=int, default=4)
    ap.add_argument("--ring-blocks", type=int, default=0)
    a = ap.parse_args()
    B, upc = a.batch, a.upc
    block = ckpt.blocks()[a.block]
    assert block.mixer == "gdp", block
    t0 = time.time()
    w = gd.GdpWeights(block)
    P = ckpt.sub(block, "mixer")
    conn = dict(gamma=ckpt.vec(P + "attention_norm.weight"),
                read=ckpt.vec(P + "attention_connection.reader.read_logit"),
                write=ckpt.vec(P + "attention_connection.writer.write_logit"),
                ret=ckpt.vec(P + "attention_connection.writer.discount.retention_logit"))
    torch.manual_seed(0)
    emb = ckpt.raw("tok_embeddings.weight")
    ids = torch.randint(0, emb.shape[0], (a.steps, B, 3))
    Xs = [emb[ids[t]].float() * 30 + 0.05 * torch.randn(B, 3, D) for t in range(a.steps)]
    mesh = fmesh.open_mesh()
    try:
        TP = int(mesh.shape[1])
        refq, reff = Ref(w, conn, TP, B, True), Ref(w, conn, TP, B, False)
        print(f"RES host prep {time.time() - t0:.1f}s", flush=True)
        placement, hub, ccl, relay, gmap = default_layout(mesh, B, upc, a.per_bank)
        print("RES layout streamers", [(c.x, c.y) for _, c in placement], "hub", [(c.x, c.y) for c in hub],
              "ccl", [(c.x, c.y) for c in ccl_cores(ccl)], "relay", (relay.x, relay.y),
              "gdp", sorted((k, (c.x, c.y)) for k, c in gmap.items()), flush=True)
        plan = HubPlan(mesh, B, hub)
        state = ResidualState(plan)
        land = Landings(mesh, B)
        res = gr.GdpResident(mesh, B, users_per_core=upc, placement_map=gmap)
        consts = gd.GdpDecode(mesh, w, B)
        stab = gd.slot_table(mesh, list(range(B)))
        kw = dict(gamma=conn["gamma"], read_logits=conn["read"].tolist(), write_logits=conn["write"].tolist(),
                  retention_logits=conn["ret"].tolist(), placement=placement, ccl_core=ccl, relay_core=relay,
                  users_per_core=upc)
        if a.ring_blocks:
            kw["ring_blocks"] = a.ring_blocks
        m0 = GdpMixer(mesh, state, land, res, consts, stab, w, parity=0, **kw)
        m1 = GdpMixer(mesh, state, land, res, consts, stab, w, parity=1, weight_tensor=m0.weights, **kw)
        wb = m0.floor_bytes
        print(f"RES B={B} upc={upc} weight MB/chip {wb / 1e6:.2f} floor_us@512 {wb / 512e3:.2f}", flush=True)
        ok_all = True
        for t in range(a.steps):
            state.write_x(Xs[t])
            Xin = state.read_x(0)
            (m0 if t % 2 == 0 else m1).run()
            ttnn.synchronize_device(mesh)
            gq, gf = refq.step(Xin), reff.step(Xin)
            for chip in range(TP):
                Y = state.read_x(chip).double()
                ud, uq, uf = Y - Xin, gq - Xin, gf - Xin
                g_q, g_f = gain(ud, uq), gain(ud, uf)
                rel = float((ud - uq).norm() / uq.norm())
                ok = (abs(g_q - 1) <= GAIN_TOL and abs(g_f - 1) <= GAIN_TOL and pcc(ud, uq) > 0.999
                      and rel <= REL_TOL)
                ok_all &= ok
                print(f"RES step{t} chip{chip} update pcc(dev model)={pcc(ud, uq):.6f} pcc(fp32)={pcc(ud, uf):.6f}"
                      f" rel err(dev model) {rel:.3e}"
                      f" gain(dev model) {g_q:.5f} gain(fp32) {g_f:.5f} {'PASS' if ok else 'FAIL'}", flush=True)
        print(f"RES gdp_block {'PASS' if ok_all else 'FAIL'}", flush=True)
        summarize_trace(m1.prog, None)
        us = time_pair(mesh, [m0.prog, m1.prog])
        sp = span_cycles(m1.prog)
        print(f"RES span us {[round(v / 1350, 1) for v in sp]}", flush=True)
        print(f"RES gap (span0, gap, span1) us per chip {gap_report(m0.prog, m1.prog)}; footprint {m1.prog.footprint()}", flush=True)
        print(f"RES TIME B={B} upc={upc} us/program={us:.2f} floor_ratio={us / (wb / 512e3):.3f}", flush=True)
    finally:
        fmesh.close_mesh(mesh)
    return ok_all


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
