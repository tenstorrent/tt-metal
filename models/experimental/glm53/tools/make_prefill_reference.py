# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host references for GLM-5.3 prefill: runs the first layers on a real prompt and saves, for each layer, its input,
output, latent KV rows, index keys and top-k picks. No device is opened.

    python -m models.experimental.glm53.tools.make_prefill_reference --tokens 5120 --layers 7 --out DIR

Built on the shared CPU reference (``deepseek_v3_d_p/reference/glm_5_3/block.py``), not on HF transformers, whose
indexer ignores the checkpoint's ``indexer_rope_interleave``. Conventions of the saved tensors:

* ``kv`` [T, 576]: 512 latent columns, then 64 RoPE columns with each interleaved pair rotated in place, as decode's
  ``kv_cache`` holds them.
* ``index_keys`` [T, 128] (layers with their own indexer): RoPE in place on the first 64, NOT Hadamard-rotated. The
  device prefill stores them rotated: apply ``rotate_index_keys`` before comparing.
* ``picks`` [T, min(2048, T)] int32: descending score, -1 where a row has fewer causal keys. Shared layers save none;
  ``meta.json`` names the layer whose picks they use.

Every layer with an indexer is checked against a separate fp32 computation of its keys, KV rows and scores.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import glm_decoder_layer_reference, rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.experimental.glm53.reference.checkpoint import (
    default_snapshot_dir,
    load_embedding,
    load_layer_raw,
    shard_headers,
)

DEFAULT_TEXT = Path(__file__).resolve().parents[4] / "tech_reports/LLMs/llms.md"
INDEXER_PREFIX = "indexer."


def mla_weights(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's ``self_attn`` tensors under the shared reference's names."""
    out = {k[len("self_attn.") :]: v for k, v in raw.items() if k.startswith("self_attn.")}
    if "indexer.k_norm.bias" in out:
        out["indexer.k_norm_bias.weight"] = out.pop("indexer.k_norm.bias")
    return out


def ffn(raw: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {p: raw[f"{prefix}{p}.weight"] for p in ("gate_proj", "up_proj", "down_proj")}


def rope_in_place(x: torch.Tensor, start: int = 0) -> torch.Tensor:
    """Interleaved RoPE of [T, ..., 64], written without the reference's complex arithmetic."""
    d = x.shape[-1]
    inv = 1.0 / GLM53Config.ROPE_THETA ** (torch.arange(0, d, 2, dtype=torch.float64) / d)
    ang = (torch.arange(start, start + x.shape[0], dtype=torch.float64)[:, None] * inv).repeat_interleave(2, -1)
    ang = ang.reshape(x.shape[0], *([1] * (x.dim() - 2)), d)
    rot = torch.stack([-x[..., 1::2], x[..., 0::2]], -1).flatten(-2)
    return x * ang.cos().float() + rot * ang.sin().float()


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1].item()


def check_indexer(w: dict, attn_in: torch.Tensor, kv: torch.Tensor, keys: torch.Tensor, picks: torch.Tensor) -> dict:
    """Recomputes one layer's KV rows, index keys and picks in fp32 from its attention input."""
    x = attn_in.float()
    f = lambda n: w[n].float()
    heads, dim, rope = GLM53Config.INDEX_N_HEADS, GLM53Config.INDEX_HEAD_DIM, GLM53Config.QK_ROPE_HEAD_DIM

    kv_a = x @ f("kv_a_proj_with_mqa.weight").t()
    latent = rms_norm(kv_a[:, :-rope], f("kv_a_layernorm.weight"), 1e-6)
    my_kv = torch.cat([latent, rope_in_place(kv_a[:, -rope:])], -1)

    k = torch.nn.functional.layer_norm(
        x @ f("indexer.wk.weight").t(), (dim,), f("indexer.k_norm.weight"), f("indexer.k_norm_bias.weight"), 1e-6
    )
    k = torch.cat([rope_in_place(k[:, :rope]), k[:, rope:]], -1)

    qr = rms_norm(x @ f("q_a_proj.weight").t(), f("q_a_layernorm.weight"), 1e-6)
    q = (qr @ f("indexer.wq_b.weight").t()).view(-1, heads, dim)
    q = torch.cat([rope_in_place(q[..., :rope]), q[..., rope:]], -1)
    head_w = x @ f("indexer.weights_proj.weight").t()

    # Rows with more causal keys than picks are the only ones that test a selection.
    t = x.shape[0]
    rows = torch.arange(picks.shape[1], t)[:: max(1, (t - picks.shape[1]) // 256)]
    overlap = []
    for r in rows.tolist():
        score = head_w[r] @ torch.relu(q[r] @ k[: r + 1].t())
        mine = torch.zeros(t, dtype=torch.bool)
        mine[score.topk(picks.shape[1]).indices] = True
        overlap.append(mine[picks[r].long()].float().mean().item())
    return {
        "kv_pcc": pcc(my_kv, kv),
        "kv_rope_pcc": pcc(my_kv[:, -rope:], kv[:, -rope:]),
        "index_key_pcc": pcc(k, keys),
        "pick_overlap_mean": sum(overlap) / len(overlap) if overlap else None,
        "pick_overlap_min": min(overlap) if overlap else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", type=int, default=5120)
    p.add_argument("--layers", type=int, default=7)
    p.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from transformers import AutoTokenizer

    snapshot = default_snapshot_dir()
    headers = shard_headers(snapshot)
    ids = AutoTokenizer.from_pretrained(snapshot)(args.text.read_text())["input_ids"]
    if len(ids) < args.tokens:
        raise SystemExit(f"{args.text} has {len(ids)} tokens, fewer than --tokens {args.tokens}")
    ids = torch.tensor(ids[: args.tokens], dtype=torch.int32)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(ids, args.out / "tokens.pt")

    config = glm_5_3_hf_config(max_seq=args.tokens)
    kinds = GLM53Config.indexer_types()
    x = load_embedding(snapshot, headers)[ids.long()].to(torch.bfloat16).unsqueeze(0)
    meta = {"tokens": args.tokens, "text": str(args.text), "snapshot": snapshot.name, "layers": []}
    indexer, topk, source = None, None, None
    for layer in range(args.layers):
        t0 = time.perf_counter()
        raw = load_layer_raw(snapshot, layer, headers)
        w = mla_weights(raw)
        full = kinds[layer] == "full"
        if full:
            indexer = {k: v for k, v in w.items() if k.startswith(INDEXER_PREFIX)}
            source = layer
        else:
            # The checkpoint has no indexer for a shared layer. The reference still wants one; its picks are replaced.
            w = {**w, **indexer}
        moe = layer >= GLM53Config.NUM_DENSE_LAYERS
        weights = (
            {
                "moe_weights": {
                    "gate_weights": {
                        "weight": raw["mlp.gate.weight"],
                        "e_score_correction_bias": raw["mlp.gate.e_score_correction_bias"],
                    },
                    "routed_expert_weights": [
                        ffn(raw, f"mlp.experts.{e}.") for e in range(GLM53Config.NUM_ROUTED_EXPERTS)
                    ],
                    "shared_expert_weights": ffn(raw, "mlp.shared_experts."),
                }
            }
            if moe
            else {"ffn_weights": ffn(raw, "mlp.")}
        )
        load_s = time.perf_counter() - t0
        ref = SparseMLAReference(config, w, seq_len=args.tokens)
        with torch.no_grad():
            out, kv, used = glm_decoder_layer_reference(
                config,
                w,
                raw["input_layernorm.weight"],
                raw["post_attention_layernorm.weight"],
                x,
                args.tokens,
                indexer_topk=None if full else topk,
                return_indexer_topk=True,
                mla_ref=ref,
                **weights,
            )
        saved = {"input": x[0].clone(), "output": out[0].clone(), "kv": kv[0, 0].clone()}
        entry = {"layer": layer, "indexer": kinds[layer], "picks_from": source, "moe": moe}
        if full:
            topk = used
            causal = used[0] <= torch.arange(args.tokens)[:, None]
            picks = torch.where(causal, used[0], -1).to(torch.int32)
            saved["index_keys"] = ref.index_cache[0].clone()
            saved["picks"] = picks
            attn_in = rms_norm(x, raw["input_layernorm.weight"], config.rms_norm_eps)[0]
            entry["check"] = check_indexer(w, attn_in, saved["kv"], saved["index_keys"], picks)
        torch.save(saved, args.out / f"layer_{layer:02d}.pt")
        entry["seconds"] = round(time.perf_counter() - t0, 1)
        meta["layers"].append(entry)
        (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
        logger.info(f"REF {entry} load={load_s:.1f}s out_std={out.float().std():.4f}")
        assert torch.isfinite(out.float()).all(), f"layer {layer}: non-finite output"
        x = out


if __name__ == "__main__":
    main()
