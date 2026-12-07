"""Per-layer fp32 goldens (layer-streamed reference).

decode : prefill P tokens, then T teacher-forced single-token decode steps (HF decode path: recurrent GDN rule,
         conv-state update, one-token QSA with the cached K/V and indexer keys). Per layer and step: every
         intermediate (see index.json). Also the complete cache state right after the prefill.
           python -m models.autoports.qwen_qwen4_35b_a3b.reference.golden decode --P 200 --T 8
           python -m models.autoports.qwen_qwen4_35b_a3b.reference.golden decode --P 3000 --T 8
prefill: one S-token prefill; the same per-layer keys over all positions; 8192-wide intermediates and logits are
         kept for a subset of positions (`positions_subset`), see index.json.
           python -m models.autoports.qwen_qwen4_35b_a3b.reference.golden prefill --S 4096

Output: /home/ubuntu/bringup/ref/goldens/<case>/{layer_XX.pt, cache_after_prefill/layer_XX.pt, final.pt, index.json}
"""

import argparse
import json
import os
import time

from .common import OUT, assert_no_ttnn, setup_torch

torch = setup_torch()

from . import model as M  # noqa: E402
from .weights import Checkpoint  # noqa: E402

WIDE = 8192


def flatten(rec, pre=""):
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            out.update(flatten(v, pre + k + "."))
        elif v is not None:
            out[pre + k] = v
    return out


def golden_text_ids(n):
    from .texts import SITE, source_review_chat

    ids = source_review_chat(
        [f"{SITE}/requests/models.py", f"{SITE}/requests/sessions.py", f"{SITE}/requests/adapters.py"],
        "Please review these modules and point out any bugs.",
    )
    assert len(ids) >= n
    return torch.tensor(ids[:n])


def snapshot_cache(st):
    c = {}
    if "gdn" in st:
        c["gdn.conv_state"] = st["gdn"]["conv"].clone()
        c["gdn.rec_state"] = st["gdn"]["rec"].clone()
    if "qsa" in st:
        q = st["qsa"]
        c["qsa.k"], c["qsa.v"] = q["k"].clone(), q["v"].clone()
        c["qsa.idx_ckeys"], c["qsa.idx_tail_raw"] = q["ckeys"].clone(), q["tail"].clone()
    if "ple" in st:
        c["ple.ngram_ctx"], c["ple.conv_state"] = st["ple"]["ctx"].clone(), st["ple"]["conv"].clone()
    return c


def stack_steps(recs):
    """List of per-step flattened records (S=1) -> dict of [T, ...] tensors."""
    keys = recs[0].keys()
    out = {}
    for k in keys:
        vals = [r[k] for r in recs]
        if k in ("qsa.idx_scores_rows",):
            continue
        if k == "qsa.idx_ckeys_new":
            out["qsa.idx_ckey_new_valid"] = torch.tensor([v.shape[0] > 0 for v in vals])
            vals = [v[0] if v.shape[0] else torch.zeros(v.shape[1]) for v in vals]
        elif k == "qsa.idx_scores":
            g = max(v.shape[-1] for v in vals)
            vals = [torch.nn.functional.pad(v[0], (0, g - v.shape[-1]), value=float("-inf")) for v in vals]
        elif vals[0].dim() >= 1 and vals[0].shape[0] == 1:
            vals = [v[0] for v in vals]
        out[k] = torch.stack(vals)
    return out


def describe(d):
    return {k: [list(v.shape), str(v.dtype).replace("torch.", "")] for k, v in d.items()}


def run_decode(P, T, outdir):
    ckpt = Checkpoint()
    cfg = M.Cfg()
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    ids = golden_text_ids(P + T)
    stream = head.embed_stream(ids)
    os.makedirs(f"{outdir}/cache_after_prefill", exist_ok=True)
    index = {"case": f"decode P={P} T={T}", "token_ids": ids.tolist(), "P": P, "T": T, "layers": {}}
    t0 = time.time()
    for L in range(cfg.num_layers):
        W = ckpt.layer(L)
        st = {}
        out_p = M.run_layer(cfg, L, W, stream[:P], ids[:P], 0, st, table)
        cache = snapshot_cache(st)
        torch.save(cache, f"{outdir}/cache_after_prefill/layer_{L:02d}.pt")
        recs, outs = [], [out_p]
        for t in range(T):
            rec = {}
            o = M.run_layer(
                cfg, L, W, stream[P + t : P + t + 1], ids[P + t : P + t + 1], P + t, st, table, rec=rec, score_rows=[0]
            )
            recs.append(flatten(rec))
            outs.append(o)
        steps = stack_steps(recs)
        torch.save(steps, f"{outdir}/layer_{L:02d}.pt")
        index["layers"][L] = {
            "type": cfg.layer_types[L],
            "ple": L in cfg.ple_layers,
            "decode": describe(steps),
            "cache_after_prefill": describe(cache),
        }
        stream = torch.cat(outs)
        del W
        print(f"layer {L} done, {time.time() - t0:.0f}s", flush=True)
    rec = {}
    pos = slice(P - 1, P + T)
    logits = head.logits(stream[pos], rec)
    final = {
        "positions": torch.arange(P - 1, P + T),
        "token_ids": ids,
        "mixer.n": rec["n"],
        "mixer.mix": rec["mix"],
        "mixer.x": rec["x"],
        "logits": logits,
        "next_token": ids[P : P + T],
    }
    torch.save(final, f"{outdir}/final.pt")
    index["final"] = describe(final)
    index["seconds"] = time.time() - t0
    return index


def run_prefill(S, outdir, every=32, last=32):
    ckpt = Checkpoint()
    cfg = M.Cfg()
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    ids = golden_text_ids(S)
    sub = sorted(set(range(0, S, every)) | set(range(S - last, S)))
    subt = torch.tensor(sub)
    stream = head.embed_stream(ids)
    os.makedirs(outdir, exist_ok=True)
    index = {"case": f"prefill S={S}", "token_ids": ids.tolist(), "positions_subset": sub, "layers": {}}
    t0 = time.time()
    for L in range(cfg.num_layers):
        W = ckpt.layer(L)
        st = {}
        rec = {}
        stream_new = M.run_layer(cfg, L, W, stream, ids, 0, st, table, rec=rec, score_rows=sub)
        f = flatten(rec)
        f.pop("qsa.idx_scores_rows", None)
        out = {}
        for k, v in f.items():
            if k in ("stream_in", "stream_after_ple"):
                out[k] = v  # full
            elif k == "stream_out":
                if L == cfg.num_layers - 1:
                    out[k] = v
                else:
                    out[k + "@subset"] = v[subt]  # full = next layer's stream_in
            elif k == "qsa.idx_scores":
                out[k + "@subset"] = v
            elif v.dim() >= 2 and v.shape[0] == S and v.shape[-1] >= WIDE:
                out[k + "@subset"] = v[subt]
            else:
                out[k] = v
        torch.save(out, f"{outdir}/layer_{L:02d}.pt")
        index["layers"][L] = {"type": cfg.layer_types[L], "ple": L in cfg.ple_layers, "keys": describe(out)}
        if "qsa" in st:
            n_sel = rec["qsa"]["n_selected"]
            index["layers"][L]["selection_active_queries"] = int((n_sel < torch.arange(S) + 1).sum())
        stream = stream_new
        del W, rec, f, out
        print(f"layer {L} done, {time.time() - t0:.0f}s", flush=True)
    rec = {}
    x_all = M.gated_residual(cfg, stream, head.W, "", rec, inject=False)[0]
    logits = torch.nn.functional.linear(x_all[subt], head.lm_head)
    final = {
        "positions@subset": subt,
        "token_ids": ids,
        "mixer.x": x_all,
        "mixer.n@subset": rec["n"][subt],
        "mixer.mix@subset": rec["mix"][subt],
        "logits@subset": logits,
    }
    torch.save(final, f"{outdir}/final.pt")
    index["final"] = describe(final)
    index["seconds"] = time.time() - t0
    return index


KEY_DOC = {
    "stream_in": "8192-wide residual stream entering the layer (4 branches x 2048)",
    "ple.*": "layer 1 only, applied to stream_in before the attention GR: ngram_rows [16] table rows, emb [2048] "
    "concatenated n-gram embeddings, gate [4] per-branch signed-sqrt gate, value [2048], gated_value [8192], "
    "out [8192] = gated_value + silu(dilated conv of norm_conv(gated_value)); stream_after_ple = stream_in + out",
    "attn_gr.* / mlp_gr.*": "GatedResidual reads: n [8192] group-RMS-normed stream (weight 1+w), mix [8192] "
    "sigmoid mixing weights, x [2048] block input = mean_b(mix*n), c [4] inject coefficients",
    "gdn.*": "conv_state_before/after [8192,4] last 4 pre-conv qkv inputs (oldest first; HF layout, only the last 3 "
    "are used), qkv_conv [8192] conv+silu output, z [4096], g [32] log-decay, beta [32], rec_before/after "
    "[32,128,128] recurrent state (k x v), core_out [4096] before gated norm, y [2048] block output",
    "qsa.*": "q [4096] (16 heads x 256, q_norm + partial RoPE), gate [4096], k_new/v_new [2,256] (k: k_norm+RoPE), "
    "idx_q [4,128] (normed+RoPE), idx_k_raw [128] (un-normed indexer key of this token), idx_ckeys_new [128] "
    "compressed key of the group this token completes (valid if idx_ckey_new_valid), selected [2051] attended "
    "token indices ascending, -1 padded, n_selected, idx_scores [G] indexer score per complete group (-inf "
    "masked), attn_out [4096] attention output before the sigmoid gate, y [2048] (o_proj output)",
    "moe.*": "router_logits [256], topk_ids [8], topk_w [8] (softmax -> top8 -> renormalized), routed [2048], "
    "shared [2048] (already scaled by shared_gate), shared_gate [1], y [2048] = routed + shared",
    "stream_mid": "stream after the attention-block injection",
    "stream_out": "stream leaving the layer",
    "cache_after_prefill": "gdn.conv_state [8192,4], gdn.rec_state [32,128,128]; qsa.k/v [2,P,256] (k after k_norm "
    "and RoPE), qsa.idx_ckeys [P//4,128] compressed indexer keys (mean of 4 raw keys -> "
    "k_layernorm -> RoPE at the group's first position), qsa.idx_tail_raw [P%4,128] raw indexer "
    "keys of the incomplete group; ple.ngram_ctx [2] last two token ids, ple.conv_state [8192,9] "
    "last 9 norm_conv(gated_value) rows (oldest first)",
    "@subset": "tensor kept only at index.json positions_subset (prefill case)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decode", "prefill"])
    ap.add_argument("--P", type=int, default=200)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--S", type=int, default=4096)
    a = ap.parse_args()
    name = f"decode_P{a.P}_T{a.T}" if a.mode == "decode" else f"prefill_S{a.S}"
    outdir = f"{OUT}/goldens/{name}"
    os.makedirs(outdir, exist_ok=True)
    idx = run_decode(a.P, a.T, outdir) if a.mode == "decode" else run_prefill(a.S, outdir)
    idx["key_doc"] = KEY_DOC
    idx["dtype"] = "fp32 (bf16 checkpoint weights upcast), CPU, transformers 5.26.0 qwen4_moe semantics"
    json.dump(idx, open(f"{outdir}/index.json", "w"), indent=1)
    assert_no_ttnn()
    print(f"done {name} in {idx['seconds']:.0f}s")


if __name__ == "__main__":
    main()
