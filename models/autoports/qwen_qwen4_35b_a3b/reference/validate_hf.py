"""Validate the layer-streamed reference (model.py) against the unmodified HF Qwen4MoeForCausalLM on a reduced model
(first N layers of the real checkpoint: GDN, GDN+PLE, GDN, QSA), fp32, eager attention, eager experts.

  short : ~64-token text (with an <|endoftext|> inside, which resets the PLE n-grams): logits + per-layer streams.
  decode: P-token prefill + T single-token steps with HF's DynamicCache vs one long HF forward (no cache) vs the
          reference (prefill + decode steps). P > 2048 so the QSA indexer's top-k selection is active; also compares
          the indexer's selected token sets.

The HF model is built on the meta device, then real fp32 weights are assigned. The 160M-row n-gram table (82 GB in
fp32) is given to HF as a sparse memory-mapped fp32 file in which only the rows the reference computes for the test
texts are filled: if HF hashed to any other row it would read zeros and the comparison would fail.

  python -m models.autoports.qwen_qwen4_35b_a3b.reference.validate_hf [--layers 4] [--P 2600] [--T 8]
"""

import argparse
import json
import os
import time

from .common import CKPT, OUT, assert_no_ttnn, setup_torch

torch = setup_torch()
import torch.nn as nn  # noqa: E402

from . import model as M  # noqa: E402
from .weights import PREFIX, Checkpoint  # noqa: E402


def hf_reduced(n_layers, ckpt, table, rows_needed, sparse_path):
    from transformers import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding

    cd = json.load(open(f"{CKPT}/config.json"))["text_config"]
    cd["num_hidden_layers"] = n_layers
    cd["layer_types"] = cd["layer_types"][:n_layers]
    cd.pop("model_type", None)
    config = Qwen4MoeTextConfig(**cd)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.dtype = torch.float32
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(config)
    emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
    nrows, dim = emb.weight.shape
    emb._parameters["weight"] = None
    model.to_empty(device="cpu")
    sd = {}
    for k in ckpt.weight_map:
        if k.startswith("mtp.") or k.startswith("model.visual") or "ngram_embedding.shard_" in k:
            continue
        if k.startswith(PREFIX + "layers."):
            if int(k[len(PREFIX + "layers.") :].split(".")[0]) >= n_layers:
                continue
        name = "model." + k[len(PREFIX) :] if k.startswith(PREFIX) else k
        sd[name] = ckpt.get(k)
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if "ngram_embedding" not in m]
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
    assert not unexpected, unexpected
    nonpersistent = {n for n, _ in model.named_buffers()} - set(sd)
    print("missing params:", missing, " non-checkpoint buffers:", sorted(nonpersistent))
    assert set(missing) <= {"model.rotary_emb.inv_freq", "model.rotary_emb.original_inv_freq"}, missing
    # sparse mmap fp32 table with only the needed rows filled
    assert nrows == table.num_rows and dim == table.dim
    with open(sparse_path, "wb") as f:
        f.truncate(nrows * dim * 4)
    big = torch.from_file(sparse_path, shared=True, size=nrows * dim, dtype=torch.float32).view(nrows, dim)
    rows = torch.unique(rows_needed)
    big[rows] = table.lookup(rows)
    emb.weight = nn.Parameter(big, requires_grad=False)
    model.eval()
    return model, config


def check_code_paths(model):
    """Report which implementations HF actually dispatches to (torch fallbacks vs packages / hub kernels)."""
    import importlib.util

    from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm

    info = {
        "attn_implementation": model.config._attn_implementation,
        "experts_implementation": model.config._experts_implementation,
        "fla_installed": importlib.util.find_spec("fla") is not None,
        "causal_conv1d_installed": importlib.util.find_spec("causal_conv1d") is not None,
        "use_kernels": bool(getattr(model, "use_kernels", False)),
    }
    for fn in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_update",
        "causal_conv1d_fn",
    ):
        f = getattr(hfm, fn)
        # hub-kernel wrappers are `kernels` Func modules; without kernelize() their forward is HF's wrapper, which
        # falls back to the torch function when the package (fla / causal_conv1d) is missing (warning in the log)
        fwd = getattr(f, "forward", f)
        inner = getattr(fwd, "__wrapped__", fwd)
        info[fn] = f"{type(f).__name__} -> {getattr(inner, '__module__', '?')}.{getattr(inner, '__qualname__', '?')}"
    return info


def ref_forward(cfg, ckpt, table, head, segments, rec_layers=False, score=False):
    """Reference: tokens fed as consecutive blocks `segments` (first = prefill, later = decode steps), layer-major.
    Returns logits per segment-position (all positions) and per-layer streams and QSA selections."""
    ids = torch.cat(segments)
    stream = head.embed_stream(ids)
    streams, sels = [], {}
    for L in range(cfg.num_layers):
        W = ckpt.layer(L)
        st = {}
        outs, pos = [], 0
        sel_l = []
        for seg in segments:
            rec = {} if cfg.layer_types[L] != "linear_attention" else None
            o = M.run_layer(cfg, L, W, stream[pos : pos + len(seg)], seg, pos, st, table, rec=rec)
            if rec is not None:
                sel_l.append(rec["qsa"]["selected"])
            outs.append(o)
            pos += len(seg)
        stream = torch.cat(outs)
        if sel_l:
            sels[L] = torch.cat(sel_l)
        streams.append(stream)
        del W
    return head.logits(stream), streams, sels


def ref_rows(cfg, ckpt, ids):
    W = {
        k: ckpt.text("layers.1." + k, None)
        for k in (
            "ple.ple_embedding.layer_multipliers",
            "ple.ple_embedding.ngram_heads_vocab_sizes",
            "ple.ple_embedding.ngram_heads_offsets",
        )
    }
    return M.ngram_ids(cfg, ids, torch.full((2,), cfg.eos, dtype=torch.long), W)


def hf_selections(model):
    """Install hooks recording each QSA indexer's returned top-k token indices."""
    store = {}

    def mk(L):
        def hook(mod, args, out):
            store.setdefault(L, []).append(out[0].detach().clone())

        return hook

    for L, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn"):
            layer.self_attn.indexer.register_forward_hook(mk(L))
    return store


def to_sets(sel):
    return [set(int(i) for i in row if i >= 0) for row in sel]


def stats(a, b):
    d = (a - b).abs()
    return f"max|d|={d.max().item():.3e} rel={(d.max() / b.abs().max()).item():.3e}"


def kl_top1(ref, oth):
    lp, lq = torch.log_softmax(ref.double(), -1), torch.log_softmax(oth.double(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return kl.max().item(), (ref.argmax(-1) == oth.argmax(-1)).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--P", type=int, default=2600)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--short", type=int, default=64)
    args = ap.parse_args()
    from .texts import validation_tokens

    ckpt = Checkpoint()
    cfg = M.Cfg(num_layers=args.layers)
    table = ckpt.ngram_table()
    head = M.Head(cfg, ckpt)
    # check the checkpoint's hash buffers equal HF's recomputation from the config (seed default 1234)
    mul, sizes, offs = M.ple_hash_params(cfg)
    W1 = {
        k: ckpt.text("layers.1.ple.ple_embedding." + k, None)
        for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
    }
    print(
        "PLE hash buffers == recomputed:",
        torch.equal(mul, W1["layer_multipliers"]),
        torch.equal(sizes, W1["ngram_heads_vocab_sizes"]),
        torch.equal(offs, W1["ngram_heads_offsets"]),
    )

    short_ids, long_ids = validation_tokens(args.short, args.P + args.T)
    rows = torch.cat([ref_rows(cfg, ckpt, short_ids).flatten(), ref_rows(cfg, ckpt, long_ids).flatten()])
    os.makedirs(f"{OUT}/tmp", exist_ok=True)
    sparse = f"{OUT}/tmp/ngram_sparse_fp32.bin"
    t0 = time.time()
    model, config = hf_reduced(args.layers, ckpt, table, rows, sparse)
    print(f"built HF reduced model in {time.time() - t0:.0f}s; code paths: {check_code_paths(model)}")
    assert_no_ttnn()
    results = {}

    # ---------------- short text: full forward, no cache
    ids = short_ids
    # check HF's own n-gram rows equal the reference rows
    seen = []
    h = model.model.layers[1].ple.ple_embedding.ngram_embedding.register_forward_hook(
        lambda m, a, o: seen.append(a[0].detach().clone())
    )
    out = model(input_ids=ids[None], use_cache=False, output_hidden_states=True)
    h.remove()
    rows_hf = seen[0][0]
    rows_ref = ref_rows(cfg, ckpt, ids)
    print("short: HF n-gram rows == reference rows:", torch.equal(rows_hf, rows_ref))
    lg_ref, streams, _ = ref_forward(cfg, ckpt, table, head, [ids])
    hs = out.hidden_states
    print(f"short: {len(ids)} tokens, HF hidden_states: {len(hs)} x {tuple(hs[0].shape)}")
    # hs[0] = embedding stream, hs[L+1] = output of layer L, the last entry is the final mixer output (2048 wide)
    for L in range(args.layers):
        if hs[L + 1].shape[-1] == streams[L].shape[-1]:
            print(f"  layer {L} stream out: {stats(streams[L], hs[L + 1][0])}")
    kl, t1 = kl_top1(out.logits[0], lg_ref)
    print(f"short logits ref vs HF: {stats(lg_ref, out.logits[0])} maxKL={kl:.3e} top1={t1:.4f}")
    results["short"] = dict(
        n=len(ids),
        logits_maxabs=(lg_ref - out.logits[0]).abs().max().item(),
        max_kl=kl,
        top1=t1,
        ngram_rows_equal=bool(torch.equal(rows_hf, rows_ref)),
    )
    del out, hs

    # ---------------- decode semantics: prefill P + T single-token steps with cache vs one long forward
    from transformers import DynamicCache

    P, T = args.P, args.T
    ids = long_ids
    sel_store = hf_selections(model)
    t0 = time.time()
    full = model(input_ids=ids[None], use_cache=False).logits[0, P - 1 :]
    sel_full = {L: v[0] for L, v in sel_store.items()}
    sel_store.clear()
    t_full = time.time() - t0
    cache = DynamicCache(config=config)
    t0 = time.time()
    steps = [model(input_ids=ids[None, :P], cache=cache, use_cache=True).logits[0, -1:]]
    for t in range(T - 1):
        steps.append(model(input_ids=ids[None, P + t : P + t + 1], cache=cache, use_cache=True).logits[0])
    dec = torch.cat(steps)
    sel_dec = {L: torch.cat(v) for L, v in sel_store.items()}
    t_dec = time.time() - t0
    kl, t1 = kl_top1(full[:T], dec)
    print(
        f"HF decode vs HF long forward (P={P}, T={T}): {stats(dec, full[:T])} maxKL={kl:.3e} top1={t1:.3f}"
        f" [{t_full:.0f}s / {t_dec:.0f}s]"
    )
    results["hf_decode_vs_long"] = dict(P=P, T=T, logits_maxabs=(dec - full[:T]).abs().max().item(), max_kl=kl, top1=t1)
    for L in sel_full:
        a = to_sets(sel_full[L][: P + T - 1])
        b = to_sets(sel_dec[L])
        n_active = sum(len(s) < p + 1 for s, p in zip(to_sets(sel_full[L]), range(len(ids))))
        print(
            f"  layer {L}: selection active for {n_active}/{len(ids)} queries; HF decode sets == HF long-forward "
            f"sets (all {P + T - 1} queries): {a == b}"
        )
        results.setdefault("selection", {})[f"hf_decode_eq_long_L{L}"] = a == b

    # reference: prefill P then single-token steps
    segs = [ids[:P]] + [ids[P + t : P + t + 1] for t in range(T)]
    t0 = time.time()
    lg_ref, _, sel_ref = ref_forward(cfg, ckpt, table, head, segs)
    t_ref = time.time() - t0
    lg_ref = lg_ref[P - 1 : P - 1 + T]
    for name, other in (("HF long forward", full[:T]), ("HF cached decode", dec)):
        kl, t1 = kl_top1(other, lg_ref)
        print(f"reference (prefill+decode) vs {name}: {stats(lg_ref, other)} maxKL={kl:.3e} top1={t1:.3f}")
        results[f"ref_vs_{name.replace(' ', '_')}"] = dict(
            logits_maxabs=(lg_ref - other).abs().max().item(), max_kl=kl, top1=t1
        )
    print(f"  reference time {t_ref:.0f}s")
    for L in sel_ref:
        a, b = to_sets(sel_ref[L]), to_sets(sel_full[L])
        neq = [i for i in range(len(a)) if a[i] != b[i]]
        print(
            f"  layer {L}: reference selected sets == HF long-forward sets for {len(a) - len(neq)}/{len(a)} queries"
            + (f"; first differing queries {neq[:5]}" if neq else "")
        )
        results.setdefault("selection", {})[f"ref_eq_hf_L{L}"] = [len(a) - len(neq), len(a)]
    os.remove(sparse)
    json.dump(results, open(f"{OUT}/validate_hf.json", "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
