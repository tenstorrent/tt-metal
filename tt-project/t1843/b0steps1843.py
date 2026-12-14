#!/usr/bin/env python3
"""t1843, order 5751: the authors' block 0 alone, every step saved, from the saved inputs of one recorded run.

  venv/bin/python -I b0steps1843.py --weights W --threads 16 --job fp32:<run>/blocks-f1:<out> --job bf16:<run>/blocks-f1:<out>

The block is diffusers' MiniMaxH3TransformerBlock with the checkpoint's transformer_blocks.0.* weights, its own forward;
the steps are caught by hooks. The modulation tables are the run's saved block00.adaln_proj.0..5.pt. Each job checks
itself against the run's saved block00.norm1 / .attn / .norm2 / .ff / block00 points. CPU only.
"""
import argparse
import json
import time
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--sdpa-chunk-gb", type=float, default=8.0)
ap.add_argument("--job", action="append", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)

import diffusers.models.transformers.transformer_minimax_h3 as M  # noqa: E402
from safetensors import safe_open  # noqa: E402

_sdpa = torch.nn.functional.scaled_dot_product_attention
LIMIT = int(a.sdpa_chunk_gb * (1 << 30))


def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    assert attn_mask is None and not is_causal and not dropout_p
    n_q, n_k, heads = query.shape[-2], key.shape[-2], query.shape[-3]
    rows = max(1, LIMIT // (heads * n_k * query.element_size()))
    result = torch.empty(tuple(query.shape[:-1]) + (value.shape[-1],), dtype=query.dtype)
    for start in range(0, n_q, rows):
        result[..., start:start + rows, :] = _sdpa(query[..., start:start + rows, :], key, value, scale=scale,
                                                   enable_gqa=enable_gqa)
    return result


torch.nn.functional.scaled_dot_product_attention = chunked_sdpa


def log(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def rel(x, y):
    x, y = x.double().reshape(-1), y.double().reshape(-1)
    return float((x - y).norm() / y.norm() * 100)


def run(dtype_name, run_dir, out):
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    run_dir, out = Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.weights) / "config.json").read_text())
    blk = M.MiniMaxH3TransformerBlock(cfg["hidden_size"], cfg["num_attention_heads"], cfg["attention_head_dim"],
                                      cfg["ffn_dim"], cfg["time_embed_dim"], cfg["norm_eps"], cfg["qk_norm_eps"])
    sd, stored = {}, {}
    with safe_open(str(Path(a.weights) / "diffusion_pytorch_model-00001-of-00006.safetensors"), "pt") as f:
        for key in f.keys():
            if key.startswith("transformer_blocks.0."):
                t = f.get_tensor(key)
                sd[key[len("transformer_blocks.0."):]] = t
                stored[key] = str(t.dtype)
    blk.load_state_dict(sd, strict=True)
    blk = blk.to(dtype).eval()
    inp = torch.load(run_dir / "inputs.pt", map_location="cpu")
    parts = [torch.load(run_dir / f"{n}.pt", map_location="cpu") for n in ("token_refiner", "audio_proj_in", "proj_in")]
    hidden = torch.cat([p.to(dtype) for p in parts], dim=1)
    seq = hidden.shape[1]
    ti, tags = inp["timestep_indices"].long(), inp["token_tags"].long()
    assert ti.numel() == seq and tags.numel() == seq, (ti.shape, tags.shape, seq)
    assert torch.equal(tags[:100], torch.ones(100, dtype=torch.long)) and int(tags[100]) == 2 and int(tags[-1]) == 0
    idx = ti * M.MINIMAX_H3_MODALITY_NUM + tags
    tables = tuple(torch.load(run_dir / f"block00.adaln_proj.{i}.pt", map_location="cpu").to(dtype) for i in range(6))
    blk.adaln_proj.forward = lambda temb: tables
    rope = tuple(torch.load(run_dir / f"rope.{i}.pt", map_location="cpu") for i in range(2))
    facts = {"dtype": dtype_name, "run_dir": str(run_dir), "seq": seq, "stored_weight_dtypes": stored,
             "input_dtypes": [str(p.dtype) for p in parts], "table_dtype": str(tables[0].dtype),
             "rope": [list(rope[0].shape), str(rope[0].dtype)], "threads": a.threads, "steps": {}, "check": {}}
    got = {}

    def keep(name, t):
        if t.dim() == 4:  # heads apart: [B, N, H, D] or [B, H, N, D] -> [B, N, H * D]
            t = t if t.shape[1] == seq else t.transpose(1, 2)
            t = t.flatten(2, 3)
        assert name not in got and t.shape[1] == seq, (name, tuple(t.shape))
        got[name] = True
        torch.save(t.detach().clone(), out / f"{name}.pt")
        facts["steps"][name] = {"shape": list(t.shape), "dtype": str(t.dtype), "order": len(facts["steps"])}
        log(f"{dtype_name} {name}: {tuple(t.shape)} {t.dtype}")
        return t

    def after(mod, name):
        mod.register_forward_hook(lambda m, args, output: (keep(name, output), None)[1])

    def before(mod, name):
        mod.register_forward_pre_hook(lambda m, args: (keep(name, args[0]), None)[1])

    attn, ff = blk.attn, blk.ff
    after(blk.norm1, "norm1"); before(attn, "norm1mod")
    after(attn.to_q, "q"); after(attn.to_k, "k"); after(attn.to_v, "v")
    after(attn.norm_q, "qn"); after(attn.norm_k, "kn")
    before(attn.to_out[0], "sdpa"); after(attn.to_out[0], "to_out")
    before(blk.norm2, "mid"); after(blk.norm2, "norm2"); before(ff, "norm2mod")
    after(ff.net[0].proj, "ffproj"); after(ff.net[0], "ff1"); after(ff.net[2], "ff2")
    rot0, order = M._apply_rotary_emb, ["qr", "kr"]

    def rotary(hidden_states, cos, sin):
        r = rot0(hidden_states, cos, sin)
        keep(order.pop(0), r)
        return r

    M._apply_rotary_emb = rotary
    t0 = time.time()
    try:
        keep("in", hidden)
        result = blk(hidden, None, idx, rope)
        keep("out", result)
    finally:
        M._apply_rotary_emb = rot0
    facts["seconds"] = round(time.time() - t0, 1)
    for mine, theirs in (("norm1", "block00.norm1"), ("to_out", "block00.attn"), ("norm2", "block00.norm2"),
                         ("ff2", "block00.ff"), ("out", "block00")):
        p = run_dir / f"{theirs}.pt"
        if not p.exists():
            facts["check"][mine] = "no saved point"
            continue
        x, y = torch.load(out / f"{mine}.pt", map_location="cpu"), torch.load(p, map_location="cpu")
        facts["check"][mine] = {"saved": theirs, "saved_dtype": str(y.dtype), "equal": bool(torch.equal(x, y.to(x.dtype))),
                                "rel_err_pct": rel(x, y)}
        log(f"{dtype_name} check {mine} against the run's {theirs}: {facts['check'][mine]}")
    (out / "facts.json").write_text(json.dumps(facts, indent=1))
    (out / "DONE").write_text("done\n")
    log(f"{dtype_name} done in {facts['seconds']} s")


for job in a.job:
    name, run_dir, out = job.split(":")
    run(name, run_dir, out)
