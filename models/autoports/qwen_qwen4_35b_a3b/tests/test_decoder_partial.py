# SPDX-License-Identifier: Apache-2.0
"""Decode chain of the first NL layers (embedding, GDN attention halves, PLE, MoE halves) vs the fp32 reference.

B users, each decoding STEPS tokens from a fresh state; after every step the hyper state after layer NL-1 is
compared with the reference run of the same layers (reference/qwen4_ref.py components). Env: B, NL, STEPS, TRACE, SAVE, FORCED (MoE routing = fp32 reference ids)."""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from qwen4_ref import Qwen4Ref  # noqa: E402


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


CACHE = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/decoder_partial"
REF_ALL = []
REF_IDS = []  # REF_IDS[t][li] = [B, 8] fp32-reference expert ids


def ref_steps(ref, NL, toks):
    """toks [B, STEPS] -> list over steps of [B, 8192] hyper state after layer NL-1 (fp32 reference).
    Also fills REF_ALL[t][li] = [B, 8192] after each layer (for SAVE)."""
    c = ref.cfg
    B, T = toks.shape
    outs = [torch.zeros(B, 8192) for _ in range(T)]
    REF_ALL.clear()
    REF_IDS.clear()
    REF_IDS.extend([[torch.zeros(B, 8, dtype=torch.long) for _ in range(NL)] for _ in range(T)])
    REF_ALL.extend([[torch.zeros(B, 8192) for _ in range(NL)] for _ in range(T)])
    for b in range(B):
        st = ref.new_state()
        for t in range(T):
            tk = toks[b, t : t + 1]
            with torch.no_grad():
                h = ref.embed(tk).repeat(1, c.hc)
                for li in range(NL):
                    if li in st.ple:
                        h = ref.ple(li, h, tk, st.ple[li])
                    xa, inj = ref.hc_mix(f"layers.{li}.attn_hyper_connection.", h)
                    if c.layer_types[li] == "linear_attention":
                        ya = ref.gdn(li, xa, st.layers[li])
                    else:
                        ya = ref.qsa(li, xa, st.layers[li], t)
                    h = ref.hc_combine(h, ya, inj)
                    xm, inj = ref.hc_mix(f"layers.{li}.mlp_hyper_connection.", h)
                    dm = {}
                    h = ref.hc_combine(h, ref.moe(li, xm, dump=dm), inj)
                    REF_IDS[t][li][b] = dm[f"L{li}.router_ids"][0].long()
                    REF_ALL[t][li][b] = h[0]
            outs[t][b] = h[0]
    return outs


def main():
    B = int(os.environ.get("B", "1"))
    NL = int(os.environ.get("NL", "3"))
    T = int(os.environ.get("STEPS", "3"))
    torch.manual_seed(0)
    toks = torch.randint(0, 248000, (B, T))
    ref = Qwen4Ref(cache_dense=False)
    # the CPU reference is cached on disk: run once with REF_ONLY=1 outside the device lock (no ttnn device opened)
    cache = os.path.join(CACHE, f"dec_partial_B{B}_NL{NL}_T{T}.pt")
    if os.path.exists(cache):
        z = torch.load(cache)
        gold = z["gold"]
        REF_ALL.extend(z["all"])
        REF_IDS.extend(z["ids"])
    else:
        t0 = time.time()
        gold = ref_steps(ref, NL, toks)
        print(f"reference {time.time()-t0:.1f} s")
        os.makedirs(CACHE, exist_ok=True)
        torch.save(dict(gold=gold, all=list(REF_ALL), ids=list(REF_IDS)), cache)
    if os.environ.get("REF_ONLY", "0") == "1":
        return
    from tt.fused.common import open_q4_mesh
    from tt.fused.decoder import Qwen4Decoder
    from tt.fused.ple import PleHost, write_emb
    from tt.prefill import Qwen4State
    from tt.weights import WeightLoader

    import ttnn  # opens the devices: only past the reference

    md = open_q4_mesh(256 << 20)  # QWEN4_KCFG_EXTRA_KB (default 72) of worker L1 moved to the config ring
    try:
        L = WeightLoader(md)
        state = Qwen4State(md, L.cfg, num_blocks=32, max_blocks_per_user=1)
        state.page_table[:, 0] = list(range(32))  # one 64-token page per user
        t0 = time.time()
        forced = os.environ.get("FORCED", "0") == "1"
        dec = Qwen4Decoder(md, L, state, B=B, n_layers=NL, lm_head=False, forced=forced)
        print(f"build {time.time()-t0:.1f} s, programs: A {len(dec.prog_a)} B {len(dec.prog_b)}")
        ph = PleHost(ref, li=1)
        for s in range(32):
            ph.fresh(s)
        ok = True
        dev_all = []
        for t in range(T):
            tk = torch.zeros(32, dtype=torch.long)
            tk[:B] = toks[:, t]
            dec.write_tokens(tk)
            slots, ids = ph.ids({s: int(tk[s]) for s in range(32)})
            rows = ph.gather(ids)
            emb = torch.zeros(32, 2048)
            emb[torch.as_tensor(slots)] = rows
            write_emb(dec.ple_emb, emb, md)
            if forced:
                for li in range(NL):
                    dec.set_forced(li, REF_IDS[t][li])
            dec.run_a()
            dec.run_b()
            h = dec.hyper()
            dev_all.append(h[:B].clone())
            p = [pcc(h[b], gold[t][b]) for b in range(B)]
            err = (h[:B] - gold[t]).abs().max().item()
            print(f"step {t}: hyper after L{NL-1}: pcc min {min(p):.6f} mean {sum(p)/len(p):.6f} maxabs {err:.4f}")
            ok &= min(p) > 0.999
        if os.environ.get("SAVE"):
            torch.save(dict(dev=dev_all, ref=REF_ALL, toks=toks), os.environ["SAVE"])
        if os.environ.get("TRACE", "0") == "1":
            dec.capture()
            n = 10
            t0 = time.time()
            for _ in range(n):
                dec.exec_a()
                dec.exec_b()
            ttnn.synchronize_device(md)
            dt = (time.time() - t0) / n
            print(f"traced step of {NL} layers: {dt*1e6:.0f} us ({dt/NL*1e6:.0f} us/layer)")
            dec.release()
            # per-program traced time: each program alone, 20 back-to-back launches in one trace
            for name, f in dec.prog_a + dec.prog_b:
                f()
                ttnn.synchronize_device(md)
                tr = ttnn.begin_trace_capture(md, cq_id=0)
                for _ in range(20):
                    f()
                ttnn.end_trace_capture(md, tr, cq_id=0)
                ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
                t0 = time.time()
                ttnn.execute_trace(md, tr, cq_id=0, blocking=True)
                dt = (time.time() - t0) / 20
                ttnn.release_trace(md, tr)
                print(f"traced alone {name}: {dt*1e6:.0f} us")
        if os.environ.get("LOGITS", "0") == "1":  # serving interface: logits variant, positions, page table, rawbuf
            dec2 = Qwen4Decoder(md, L, state, B=B, n_layers=NL, lm_head=True, logits_variant=True)
            dec2.write_page_table(state.page_table.copy())
            dec2.write_positions([T + 1] * B + [-1] * (32 - B))
            dec2.load_prefill_slot(0, T + 1)
            dec2.run_a()
            dec2.run_b_logits()
            ttnn.synchronize_device(md)
            lg = dec2.read_logits()
            tk = dec2.read_tokens()
            for b in range(B):
                top = lg[b].topk(20).indices.tolist()
                inside = int(tk[b]) in top
                ok &= inside
                print(
                    f"logits variant: user {b} token {int(tk[b])} in top-20 of read_logits {inside}; "
                    f"finite {bool(torch.isfinite(lg[b]).all())}"
                )
        print("PASS" if ok else "FAIL")
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
