"""t1161: the prompt embeddings and the text projections before the block stack, ours against the authors', per token.

The authors' side is their own classes (diffusers' context_embedder and MiniMaxH3TokenRefiner) in fp32 with the
checkpoint's weights and the LightX2V adapter added as W + scale * B @ A. The device side is what job sp.1 saved:
the encoder's output (.emb.pt) and the refined text rows that go into the packed sequence (.refined.pt), for the
control arm and for the arm that was fed the authors' embeddings.

usage: emb1161.py [<out json>]     run with the reference venv's python, -I, HF_HUB_OFFLINE=1
"""
import json
import sys
from pathlib import Path

import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TokenRefiner
from safetensors import safe_open
from transformers import AutoTokenizer

D, R = Path("/home/smarton/fasth3/data/t1124"), Path("/home/smarton/fasth3/data/t1161")
MODEL = Path("/home/smarton/models/minimax-h3")
ADAPTER = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
torch.set_num_threads(4)
torch.set_grad_enabled(False)
out = {}

state = torch.load(D / "ref-r3/text-state.pt", weights_only=False)["values"]
theirs = state["prompt_embeds"].float().reshape(-1, 5120)
n = theirs.shape[0]
ids = AutoTokenizer.from_pretrained(MODEL / "tokenizer")((D / "c4-prompt.txt").read_text(), add_special_tokens=False)["input_ids"]
words = AutoTokenizer.from_pretrained(MODEL / "tokenizer").convert_ids_to_tokens(ids)
assert len(ids) == n, (len(ids), n)


def stats(a, b, name, worst=6):
    """Rows of a against rows of b: overall and per token PCC and rms of the difference over b's rms."""
    a, b = a.double(), b.double()
    pcc = float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
    rel = float((a - b).norm() / b.norm())
    ac, bc = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    tok_pcc = (ac * bc).sum(1) / (ac.norm(dim=1) * bc.norm(dim=1))
    tok_rel = (a - b).norm(dim=1) / b.norm(dim=1)
    order = torch.argsort(tok_rel, descending=True)[:worst].tolist()
    q = torch.quantile(tok_rel, torch.tensor([0.5, 0.9, 1.0], dtype=torch.double)).tolist()
    print(f"{name}: pcc {pcc:.6f}, rel rms {rel:.5f}; per token rel rms median {q[0]:.5f}, p90 {q[1]:.5f}, max {q[2]:.5f}; "
          f"per token pcc min {float(tok_pcc.min()):.6f}; worst " + ", ".join(f"{i}:{words[i]!r} {float(tok_rel[i]):.4f}" for i in order))
    out[name] = {"pcc": pcc, "rel": rel, "token_rel": [round(float(x), 6) for x in tok_rel], "token_pcc": [round(float(x), 6) for x in tok_pcc],
                 "max_abs_diff": float((a - b).abs().max())}


def weights(prefixes):
    index = json.loads((MODEL / "transformer/diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    got = {}
    for shard in sorted({v for k, v in index.items() if k.startswith(prefixes)}):
        with safe_open(MODEL / "transformer" / shard, "pt") as f:
            got |= {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefixes)}
    return got


def authors_text_path(adapter):
    w = weights(("context_embedder.", "token_refiner."))
    merged = 0
    if adapter:
        with safe_open(ADAPTER, "pt") as f:
            scale = float(f.metadata()["alpha"]) / 128
            for k in [k for k in f.keys() if k.startswith("token_refiner.") and ".lora_A." in k]:
                a, b = f.get_tensor(k).double(), f.get_tensor(k.replace(".lora_A.", ".lora_B.")).double()
                assert a.shape[0] == 128
                target = k.split(".lora_A.")[0] + ".weight"
                w[target] = (w[target].double() + scale * (b @ a)).float()
                merged += 1
    embed = torch.nn.Linear(5120, 5376, bias=True)
    embed.load_state_dict({"weight": w["context_embedder.weight"], "bias": w["context_embedder.bias"]})
    refiner = MiniMaxH3TokenRefiner(hidden_size=5376, num_attention_heads=56, attention_head_dim=128, ffn_dim=14336, num_layers=2,
                                    norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5)
    refiner.load_state_dict({k.removeprefix("token_refiner."): v for k, v in w.items() if k.startswith("token_refiner.")})
    print(f"authors' text path in fp32: adapter on {merged} refiner modules")
    return lambda rows: (lambda e: (e, refiner(e[None])[0]))(embed(rows.float()))


def device_rows(dump):
    """One host tensor from a dump of every device's copy: equal copies are one tensor, unequal ones are shards of the last axis."""
    parts = dump["unique"]
    rows = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    return rows.float().reshape(-1, rows.shape[-1]), len(parts)


path = authors_text_path(adapter=True)
proj_ref, ref = path(theirs)
print(f"authors' embeddings: {tuple(theirs.shape)}, abs max {float(theirs.abs().max()):.1f} at token {int(theirs.abs().max(1).values.argmax())}, "
      f"rms {float(theirs.pow(2).mean().sqrt()):.3f}; refined rows rms {float(ref.pow(2).mean().sqrt()):.4f}")
stats(path(theirs.to(torch.bfloat16).float())[1], ref, "refined: authors' path on the authors' embeddings as bf16, against on fp32")
stats(authors_text_path(adapter=False)(theirs)[1], ref, "refined: authors' path without the adapter, against with it")

bf16_state = R / "cpu-enc-bf16/text-state.pt"  # fwd1161.py --encoder-dtype bf16: the authors' encoder at its released precision
enc_bf16 = None
if bf16_state.exists():
    enc_bf16 = torch.load(bf16_state, weights_only=False)["values"]["prompt_embeds"].float().reshape(-1, 5120)
    stats(enc_bf16, theirs, "encoder output: authors' encoder in bf16 against in fp32")
    stats(path(enc_bf16)[1], ref, "refined (authors' fp32 path) on the authors' bf16 encode, against on their fp32 encode")

for arm in ("own", "auth"):
    emb, refined = (R / f"out/lx.d/lx.d-c4-s42-{arm}.{kind}.pt" for kind in ("emb", "refined"))
    if not emb.exists():
        print(f"not on disk: {emb}")
        continue
    dump = torch.load(emb, weights_only=True)
    if "input_ids" in dump:
        same = dump["input_ids"].flatten().tolist() == ids
        print(f"{arm}: device token ids {tuple(dump['input_ids'].shape)} equal the authors' tokenizer's: {same}; tags all 1: {bool((dump['tags'] == 1).all())}")
        out[f"{arm}: ids equal"] = same
    own, copies = device_rows(dump["own"])
    print(f"{arm}: device encode {dump['own']['shape']}, {copies} distinct copies over {len(dump['own']['index'])} devices; rows past the prompt: "
          f"{own.shape[0] - n}, their rms {float(own[n:].pow(2).mean().sqrt()) if own.shape[0] > n else 0:.3f}")
    fed = device_rows(dump["fed"])[0][:n] if "fed" in dump else own[:n]
    if arm == "own":
        stats(own[:n], theirs, "encoder output: device against the authors'")
        if enc_bf16 is not None:
            stats(own[:n], enc_bf16, "encoder output: device against the authors' encoder in bf16")
        proj_own, ref_own = path(own[:n])
        stats(proj_own, proj_ref, "context_embedder (authors' fp32) on the device's encode, against on the authors'")
        stats(ref_own, ref, "refined (authors' fp32 path) on the device's encode, against on the authors'")
    else:
        stats(fed, theirs, "fed rows as the device holds them, against the authors' embeddings")
    if refined.exists():
        rows = torch.load(refined, weights_only=True)
        dev, copies = device_rows(rows)
        print(f"{arm}: device refined rows {rows['shape']}, {copies} distinct copies, prompt_len {rows['prompt_len']}, prompt_cap {rows['prompt_cap']}")
        stats(dev[:n], path(fed)[1], f"refined, {arm} arm: device against the authors' fp32 path on the same embeddings")
        stats(dev[:n], ref, f"refined, {arm} arm: device against the authors' (their embeddings, their path)")
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out) + "\n")
