#!/usr/bin/env python3
"""Which decode program makes a row's result depend on the other rows of the B=32 batch?

X prefilled in slot 5, Z in slot 2 (adapter, fused backend). One decode step on the B=32 decoder, untraced, program
by program, dumping slot 5's row of both hyper-state buffers (and its MoE expert ids) after every program:
  cfg A: only slot 5 active (slot 2 masked, token 0, the adapter's inactive-row input)
  cfg B: slots 2 and 5 active (slot 2 decodes Z's next token)
Slot states are restored from snapshots between the two configs. The first program after which slot 5's row
differs is where the batch dependence enters. Run through tools/devjob.sh.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
os.environ["QWEN4_DECODE_BACKEND"] = "fused"
os.environ.setdefault("QWEN4_WARMUP_MAX_CTX", "4096")

import generator_vllm as G  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402

W = 64


class Cfg:
    vocab_size = G.VOCAB
    num_hidden_layers = G.N_LAYERS


def pages(slot):
    return torch.arange(1 + slot * W, 1 + (slot + 1) * W, dtype=torch.int32)


def rows(d, md, r):
    out = []
    for t in d.hx:
        x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
        h = x.shape[0] // 2
        out.append(torch.stack([x[r], x[h + r]]))
    return out


def step(ad, d, toks, pos, rec):
    from tt.fused.ple import write_emb

    md = ad.mesh
    pt = np.zeros((32, W), dtype=np.int32)
    for s in range(32):
        if pos[s] >= 0:
            pt[s] = pages(s).numpy()
    d.write_tokens(torch.tensor(toks))
    d.write_positions(pos)
    d.write_page_table(pt)
    from tt.fused.lmhead import make_params, write_params

    write_params(d.params, make_params(32, temperature=0.0), md)
    trace = []
    for name, f in d.prog_a:
        f()
        trace.append((name, rows(d, md, rec)))
    write_emb(d.ple_emb, ad.backend.ple.emb_step({s: int(toks[s]) for s in range(32) if pos[s] >= 0}), md)
    for name, f in d.prog_b:
        f()
        trace.append((name, rows(d, md, rec) if name != "lmhead" else [d.read_tokens()[rec : rec + 1].float()]))
    ids = {
        li: ttnn.to_torch(ttnn.get_device_tensors(m.t["ids"])[0]).reshape(-1)[rec * 8 : rec * 8 + 8].tolist()
        for li, m in d.moe.items()
    }
    return trace, ids


def main():
    base = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt")["tokens"].tolist()
    X, Z = base[:200], base[1000:1130]
    mesh = open_q4_mesh(268435456)
    try:
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, G.SLOTS, max_seq_len=4096)
        ad.allocate_kv_cache((1024, 1, 64, 256), None, 40)
        ad.warmup_model_prefill(enable_trace=False)
        ad.warmup_model_decode(enable_trace=False)
        d = ad.backend.dec[G.SLOTS]
        res = {}
        for s, toks in ((5, X), (2, Z)):
            lg = ad.prefill_forward(
                torch.tensor([toks]),
                np.array([0]),
                np.array([len(toks)]),
                pages(s).reshape(1, W),
                None,
                empty_slots=[s],
            )
            res[s] = (int(lg[0, 0].argmax()), len(toks))
        snaps = {s: ad.slots.snapshot(s) for s in (5, 2)}
        out = {}
        for cfg, act in (("A", (5,)), ("B", (5, 2)), ("A2", (5,))):
            for s in (5, 2):
                ad.slots.restore(s, snaps[s])
                ad.backend.after_prefill(s, res[s][1])
            toks = [0] * 32
            pos = [-1] * 32
            for s in act:
                toks[s], pos[s] = res[s]
            out[cfg] = step(ad, d, toks, pos, 5)
        for other in ("A2", "B"):
            # program 0 (L0.attn) also shows the other hyper buffer, still holding the previous step's final state
            # (different between configs by construction): skipped
            seq = []
            for i, ((name, ra), (_, rb)) in enumerate(zip(out["A"][0], out[other][0])):
                if i == 0:
                    continue
                seq.append((name, max(float((x - y).abs().max()) for x, y in zip(ra, rb))))
            first = next(((n, v) for n, v in seq if v > 0), None)
            print(f"[{other} vs A] first differing program {first}", flush=True)
            print(f"[{other} vs A] per program: " + " ".join(f"{n}={v:.2g}" for n, v in seq), flush=True)
            idd = [li for li in out["A"][1] if out["A"][1][li] != out[other][1][li]]
            print(f"[{other} vs A] MoE layers with different expert ids for slot 5: {idd}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
