#!/usr/bin/env python3
"""Per-slot state leak test through the adapter (fused decode backend), logits compared bit-for-bit.

The same prompt X is prefilled (same length, same pages) and decoded greedily with host-sampled logits (logits
variant) in several situations. Identical inputs and shapes must give bit-identical logits at every step; any
difference means state that survives a new request's prefill (a leak), not numerics.
  a  X in slot 0 (B=1), first request after warm-up
  b  Y in slot 0 (pollutes)        c  X in slot 0 again      d  X in slot 0 again
  e  X in slot 5 (B=32 bucket, only row 5 active)
  f  Y in slot 5                    g  X in slot 5 again
  h  X in slot 5 with Z decoding in slot 2 at the same time (B=32, 2 active rows)
Compared: a~c, c~d (B=1); e~g, e~h (B=32). Per pair: steps with max|dlogit| > 0, first differing step, greedy
token agreement, top1-top2 margin at the first token divergence.
Run through tools/devjob.sh: python -u tests/test_slot_leak.py
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
os.environ["QWEN4_DECODE_BACKEND"] = "fused"
os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")
os.environ.setdefault("QWEN4_WARMUP_MAX_CTX", "4096")

import generator_vllm as G  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402

N_STEPS = int(os.environ.get("N_STEPS", "48"))
W = 64  # pages per user in the page tables used here


class Cfg:
    vocab_size = G.VOCAB
    num_hidden_layers = G.N_LAYERS


def pages(slot):
    return torch.arange(1 + slot * W, 1 + (slot + 1) * W, dtype=torch.int32)


def prefill(ad, toks, slot):
    lg = ad.prefill_forward(
        torch.tensor([toks]), np.array([0]), np.array([len(toks)]), pages(slot).reshape(1, W), None, empty_slots=[slot]
    )
    return lg[0, 0].float()


def run(ad, reqs, n=N_STEPS):
    """reqs: {slot: prompt}. Prefill each, then n greedy decode steps together (host-sampled logits). Returns
    {slot: (tokens, [logits per step])}; logits[0] = prefill's last-token logits."""
    st = {}
    for s, toks in reqs.items():
        lg = prefill(ad, toks, s)
        st[s] = dict(pos=len(toks), toks=[int(lg.argmax())], lg=[lg])
    B = 1 if list(reqs) == [0] else G.SLOTS
    for _ in range(n):
        tok = torch.zeros(B, 1, dtype=torch.long)
        pos = torch.full((B,), -1, dtype=torch.long)
        pt = torch.zeros(B, W, dtype=torch.int32)
        for s, d in st.items():
            tok[s, 0], pos[s], pt[s] = d["toks"][-1], d["pos"], pages(s)
        out = ad.decode_forward(
            tok,
            pos,
            pt,
            None,
            read_from_device=True,
            sampling_params=None,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )
        for s, d in st.items():
            lg = out[s, 0].float().clone()
            d["lg"].append(lg)
            d["toks"].append(int(lg.argmax()))
            d["pos"] += 1
    for s in reqs:
        ad.release_request(s)
    return {s: (d["toks"], d["lg"]) for s, d in st.items()}


def compare(name, A, Bv):
    ta, la = A
    tb, lb = Bv
    diffs = [float((x - y).abs().max()) for x, y in zip(la, lb)]
    nz = [i for i, d in enumerate(diffs) if d > 0]
    tdiv = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
    marg = None
    if tdiv is not None:
        m = []
        for lg in (la[tdiv], lb[tdiv]):
            t2 = torch.topk(lg, 2).values
            m.append(round(float(t2[0] - t2[1]), 4))
        marg = m
    print(
        f"[cmp] {name}: logits bit-identical steps {len(diffs) - len(nz)}/{len(diffs)}; first differing step "
        f"{nz[0] if nz else None} (max|d| there {diffs[nz[0]] if nz else 0:.4g}, overall {max(diffs):.4g}); "
        f"greedy tokens agree {tdiv if tdiv is not None else len(ta)}/{len(ta)}; top1-top2 margin at the token "
        f"divergence (run1, run2) {marg}",
        flush=True,
    )
    return not nz


def main():
    base = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt")["tokens"].tolist()
    X, Y, Z = base[:200], base[500:840], base[1000:1130]
    mesh = open_q4_mesh(268435456)
    ok = True
    try:
        t0 = time.time()
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, G.SLOTS, max_seq_len=4096)
        ad.allocate_kv_cache((1024, 1, 64, 256), None, 40)
        ad.warmup_model_prefill(enable_trace=False)
        ad.warmup_model_decode(enable_trace=False)
        ad.warmup_model_decode(enable_trace=True)
        print(f"[setup] {time.time() - t0:.1f} s", flush=True)
        a = run(ad, {0: X})[0]
        run(ad, {0: Y})
        c = run(ad, {0: X})[0]
        d = run(ad, {0: X})[0]
        e = run(ad, {5: X})[5]
        run(ad, {5: Y})
        g = run(ad, {5: X})[5]
        h = run(ad, {5: X, 2: Z})[5]
        ok &= compare("B=1 slot 0: first after warm-up (a) vs after Y (c)", a, c)
        ok &= compare("B=1 slot 0: repeat (c vs d)", c, d)
        ok &= compare("B=32 slot 5: first (e) vs after Y (g)", e, g)
        ok &= compare("B=32 slot 5: alone (e) vs with Z in slot 2 (h)", e, h)
        compare("bucket: B=1 slot 0 (c) vs B=32 slot 5 (e) [different programs: numerics expected]", c, e)
        print(f"[stats] prefill unaligned {ad.P.stats['unaligned']}", flush=True)
        ad.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
