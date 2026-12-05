# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generator decode on the GOLDEN prefilled state (load_prefilled + its PLE rings), teacher-forced, vs the golden step
logits; the same setup as test_decode_stack's end-to-end gate (KL ~0.006 at P200) but through Qwen4Generator.decode.
Modes, in this order in one process:
  A  no prefill yet: golden state, the generator's input stream (host embed of the token)
  B  no prefill yet: golden state, golden stream_in of layer 0 as the input stream
  -- one generator prefill of the P prompt tokens (slot 0) --
  C  after the prefill: golden state, generator input stream
  D  after the prefill: golden state, golden stream_in
E: after the prefill with every decode L1 tensor written back from a host copy taken before it (park_l1 keeps
  only <= 4 KB per shard). Run with QWEN4_WARM_PREFILL=0 for A / B / E to be meaningful.
A bad -> the generator's decode setup; A good, C bad -> the prefill corrupts the decode stack (weights / L1 / pools).

  tools/devjob.sh gengold 1800 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_gen_gold --gold decode_P200_T8
"""

import argparse
import json

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROOT, Alloc, Req, prefill, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def kl_top1(lg, gold):
    lg, gold = lg.float()[: gold.numel()], gold.float()
    lp, lq = torch.log_softmax(gold, -1), torch.log_softmax(lg, -1)
    return float((lp.exp() * (lp - lq)).sum()), int(lg.argmax()), int(gold.argmax())


def snapshot(gen, max_elems=1 << 23):
    """checksums (sum, abs sum per chip, fp64) of every decode-program io tensor except the per-step state (GDN / QSA
    caches, decode rows, stream, PLE ring / step); tensors over max_elems per chip are skipped (counted)"""
    st, ds = gen.state, gen.ds
    skip = {id(st.decode.t), id(ds.stream.r)}
    if getattr(ds.stream, "mm", None) is not None:
        skip.add(id(ds.stream.mm))
    for v in st.gdn.values():
        skip |= {id(x) for x in v}
    for v in st.qsa.values():
        skip |= {id(x) for x in v.values() if hasattr(x, "memory_config")}
    for nm in ("ring", "step"):
        if hasattr(gen.ple, nm):
            skip.add(id(getattr(gen.ple, nm)))
    out, seen, big = {}, set(), 0
    for i, p in enumerate(ds.programs):
        for j, t in enumerate(p.io):
            if id(t) in seen or id(t) in skip or not hasattr(t, "memory_config"):
                continue
            seen.add(id(t))
            try:
                dts = ttnn.get_device_tensors(t)
                # large tensors (expert banks, PLE table, LM head): only in the first 3 / last 2 programs (PosSync, layer 0,
                # PLE / layer 1 ... head), up to 32x the limit
                n_p = len(ds.programs)
                cap = max_elems * 32 if (i < 3 or i >= n_p - 2) else max_elems
                if int(dts[0].volume()) > cap:
                    big += 1
                    continue
                cs = []
                for d in dts:
                    x = ttnn.to_torch(d).double()
                    cs.append((float(x.sum()), float(x.abs().sum())))
                bt = "L1" if t.memory_config().buffer_type == ttnn.BufferType.L1 else "DRAM"
                out[id(t)] = (i, j, bt, tuple(t.shape), str(t.dtype), cs)
            except Exception as e:  # noqa: BLE001
                out[id(t)] = (i, j, "?", (), str(e)[:60], None)
    return out, big


def changed(a, b):
    return {k for k in a if k in b and a[k][5] != b[k][5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="decode_P200_T8")
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--prefill-only", action="store_true", help="only the generator prefill's last-token KL vs golden")
    a = ap.parse_args()
    gd = f"{GROOT}/{a.gold}"
    idx = json.load(open(f"{gd}/index.json"))
    P, ids = int(idx["P"]), idx["token_ids"]
    fin = torch.load(f"{gd}/final.pt")
    gin = torch.load(f"{gd}/layer_00.pt")
    gin = gin.get("decode", gin)["stream_in"].float()
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    try:
        gen = Qwen4Generator(mesh, max_batch_size=1, max_seq_len=8192)
        gen.allocate(specs(64), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        st, ds = gen.state, gen.ds
        e0 = gen.embed[ids[P]].float().repeat(4)
        print(f"[gengold] host embed stream vs golden stream_in[0]: rel "
              f"{float((e0 - gin[0]).norm() / gin[0].norm()):.5f}")  # fmt: skip
        orig_set_input = ds.set_input
        r = Req(ids[:P], Alloc(64), 1)
        pt = torch.zeros(1, 64, dtype=torch.int32)
        pt[0] = r.pt[0]

        def run(mode, golden_stream):
            st.load_prefilled(gd, [0])
            ds.reset_ple()
            gen.fresh = {0: (P, (ids[P - 2], ids[P - 1]))}
            out = []
            for t in range(a.T):
                if golden_stream:
                    ds.set_input = lambda tok, emb, t=t: ds.stream.set(gin[t : t + 1])
                else:
                    ds.set_input = orig_set_input
                h = gen.decode(torch.tensor([[ids[P + t]]]), torch.tensor([P + t]), pt, None, reload_inputs=True,
                               reload_page_table=True, reload_sampling_params=False,
                               reset_sampling_state=False)  # fmt: skip
                d = torch.as_tensor(h["logits"]).float().reshape(1, -1)[0]
                kl, t1, g1 = kl_top1(d, fin["logits"][1 + t])
                out.append(f"t{t} KL {kl:.4f} top-1 {t1}/{g1}")
            ds.set_input = orig_set_input
            print(f"[gengold] {mode}: " + " | ".join(out))

        if a.prefill_only:
            r = Req(ids[:P], Alloc(64), 1)
            cuts = list(range(0, P, GC.VB)) + [P]
            for s, e in zip(cuts[:-1], cuts[1:]):
                lg = prefill(gen, 1, r, 0, s, e, final=e == P)
            kl, t1, g1 = kl_top1(lg.flatten(), fin["logits"][0])
            print(f"[gengold] PREFILL-ONLY P={P}: KL {kl:.4f} top-1 {t1}/{g1}")
            if a.T > 0:  # decode on the prefilled state, teacher-forced, vs the golden step logits
                pt = torch.zeros(1, 64, dtype=torch.int32)
                pt[0] = r.pt[0]
                kls, hits = [kl], [int(t1 == g1)]
                for t in range(min(a.T, fin["logits"].shape[0] - 1)):
                    h = gen.decode(torch.tensor([[ids[P + t]]]), torch.tensor([P + t]), pt, None, reload_inputs=True,
                                   reload_page_table=t == 0, reload_sampling_params=False,
                                   reset_sampling_state=False)  # fmt: skip
                    d = torch.as_tensor(h["logits"]).float().reshape(1, -1)[0]
                    k_, t_, g_ = kl_top1(d, fin["logits"][1 + t])
                    kls.append(k_)
                    hits.append(int(t_ == g_))
                print(f"[gengold] P={P} positions {P - 1}..{P - 1 + len(kls) - 1}: KL "
                      f"{' '.join(f'{v:.3f}' for v in kls)}; mean KL {sum(kls) / len(kls):.4f} top-1 "
                      f"{sum(hits)}/{len(hits)}")  # fmt: skip
            return
        S0, big = snapshot(gen)
        print(f"[gengold] probe: {len(S0)} decode io tensors checksummed ({big} larger ones skipped)")
        # the golden state's pages: the request's page table (slot 0) as the device block table
        gen._set_bt_rows({0: pt[0]})
        run("A no prefill, embed stream ", False)
        run("B no prefill, golden stream", True)
        S1, _ = snapshot(gen)
        # every L1 tensor of the stack to host (park_l1 keeps only <= 4 KB per shard; larger ones come back as zeros)
        l1_host = [ttnn.from_device(t) for t in ds.l1_tensors()]
        cuts = list(range(0, P, GC.VB)) + [P]
        for s, e in zip(cuts[:-1], cuts[1:]):
            lg = prefill(gen, 1, r, 0, s, e, final=e == P)
        S2, _ = snapshot(gen)
        dec, pf = changed(S0, S1), changed(S1, S2)
        print(f"[gengold] probe: changed by decode steps (S0->S1) {len(dec)}, by one prefill (S1->S2) {len(pf)}, "
              f"by the prefill only {len(pf - dec)}")  # fmt: skip
        for k in sorted(pf - dec, key=lambda k: S2[k][:2]):
            i, j, bt, shp, dt, cs = S2[k]
            print(f"[gengold]   prefill-only change: program {i} io {j} {bt} {shp} {dt} sum {S1[k][5][0]} -> {cs[0]}")
        for k in sorted(pf & dec, key=lambda k: S2[k][:2]):
            i, j, bt, shp, dt, _ = S2[k]
            print(f"[gengold]   changed by both: program {i} io {j} {bt} {shp} {dt}")
        kl, t1, g1 = kl_top1(lg.flatten(), fin["logits"][0])
        print(f"[gengold] prefill logits at {P - 1}: KL {kl:.4f} top-1 {t1}/{g1}")
        run("C after prefill, embed stream ", False)
        run("D after prefill, golden stream", True)
        now = ds.l1_tensors()
        assert len(now) == len(l1_host), (len(now), len(l1_host))
        for h_, t_ in zip(l1_host, now):
            ttnn.copy_host_to_device_tensor(h_, t_)
        run("E after prefill + ALL L1 restored, embed stream", False)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
