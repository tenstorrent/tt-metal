# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which reading of the MTP weights is right, and how often the MTP head would draft the token after next.

The MTP head (tests/mtp_reference.py) takes the main model's final residual at position t and the token at t + 1 and
drafts the token at t + 2. Greedy speculative decoding accepts a draft exactly when it equals the plain greedy token,
so a transcript of prompt + greedy output and the main model's residuals fix the acceptance:

dump (Galaxy): the row-layout model (one user per mesh row, 8 users) prefills each user's prompt (the bench's long
  prompts: a tech-report passage and a question), decodes --osl greedy tokens, then prefills prompt + output again,
  teacher-forced, and keeps every position's final residual (Qwen38FlashNextModel.prefill_residuals) ->
  {"tokens" [users, T], "isl", "residuals" bf16 [users, T, 4H]}.
score (CPU, no device): for each variant of the MTP reading (mtp_reference.VARIANTS), the MTP head runs over each
  user's sequence (causal, its attention over the sequence as over a prompt) and the share of positions whose draft
  equals the next-but-one token: on the generated tokens (the speculative case) and on the prompt (human text). A wrong
  reading scores far lower than the right one.

    python models/demos/qwen38_flash_next/perf/mtp_acceptance.py dump --isl 1024 --osl 128 --out mtp_dump.pt
    python models/demos/qwen38_flash_next/perf/mtp_acceptance.py score mtp_dump.pt --out mtp_score.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

EMBED_KEY = "model.language_model.embed_tokens.weight"
LM_HEAD_KEY = "lm_head.weight"


def dump(a):
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.perf import bench
    from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs

    total = a.isl + a.osl
    padded = -(-total // PREFILL_CHUNK) * PREFILL_CHUNK
    mesh = bench.open_mesh()
    try:
        args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=padded)  # a multiple of 128 (QSA)
        model = Qwen38FlashNextModel(
            mesh, args, args.checkpoint(), n_layers=a.n_layers, cache_dir=args.weight_cache_path(), slot_users=False
        )
        tokenizer = AutoTokenizer.from_pretrained(args.CKPT_DIR)
        prompts = bench.long_text_tokens(tokenizer, model.rows, a.isl)
        t0 = time.perf_counter()
        out = [model.prefill(prompts).argmax(dim=-1)]
        for _ in range(a.osl - 1):
            out.append(model.decode(out[-1]).argmax(dim=-1))
        tokens = torch.cat([prompts, torch.stack(out, dim=1)], dim=1)  # [users, isl + osl]
        pad = torch.full((model.rows, padded - total), int(tokens[0, -1]), dtype=torch.long)
        residuals = model.prefill_residuals(torch.cat([tokens, pad], dim=1))[:, :total]
        print(f"dumped {model.rows} users x {total} positions in {time.perf_counter() - t0:.0f} s")
        torch.save(
            {"tokens": tokens, "isl": a.isl, "residuals": residuals.to(torch.bfloat16), "ckpt": str(args.CKPT_DIR)},
            a.out,
        )
    finally:
        bench.close_mesh(mesh)


# The MTP tensors the device stores as bfp8_b (tt/slot_attention.py load_attention_weights_full, tt/moe.py), [in, out]:
# the attention projections, the routed and shared experts; the lm_head is the model's (bfp8_b too).
BFP8_ON_DEVICE = (
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
)
EXPERTS = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")


def bfp8_round_trip(w_out_in):
    """A [..., out, in] weight as the device holds it: [in, out] in bfp8_b (16 values of a tile row share one exponent),
    back to bf16 [..., out, in]. Host only (ttnn host tensors)."""
    import ttnn

    t = w_out_in.transpose(-1, -2).contiguous().float()
    host = ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(host).to(torch.bfloat16).transpose(-1, -2).contiguous()


def device_rounding(state, lm_head):
    """The MTP weights and lm_head rounded as the device stores them (bfp8_b): state in place, -> the lm_head."""
    for k in BFP8_ON_DEVICE:
        state[k] = bfp8_round_trip(state[k])
    for k in EXPERTS:  # one expert at a time: [experts, out, in]
        state[k] = torch.stack([bfp8_round_trip(w) for w in state[k]])
    return bfp8_round_trip(lm_head)


def score(a):
    from transformers import AutoConfig

    from models.demos.qwen38_flash_next.tests.mtp_reference import VARIANTS, MtpHead, load_mtp_state

    data = torch.load(a.dump, map_location="cpu", weights_only=False)
    ckpt = a.ckpt or data["ckpt"]
    tokens, isl, residuals = data["tokens"], data["isl"], data["residuals"]
    users, total = tokens.shape
    text_config = AutoConfig.from_pretrained(ckpt).get_text_config()
    text_config._attn_implementation = "sdpa"
    dtype = getattr(torch, a.dtype)
    state = load_mtp_state(ckpt, extra=(EMBED_KEY, LM_HEAD_KEY))
    embed, lm_head = state.pop(EMBED_KEY), state.pop(LM_HEAD_KEY)
    if a.device_rounding:
        lm_head = device_rounding(state, lm_head)
    embed, lm_head = embed.to(dtype), lm_head.to(dtype)
    gen = range(isl - 1, total - 2)  # drafts of generated tokens: position t drafts t + 2
    prompt = range(0, isl - 2)
    result = {"users": users, "isl": isl, "osl": total - isl, "device_rounding": a.device_rounding, "variants": {}}
    for variant in a.variants or VARIANTS:
        head = MtpHead(text_config, variant).load(state).to(dtype).eval()
        hits = {"generated": [], "prompt": []}
        t0 = time.perf_counter()
        with torch.no_grad():
            for u in range(users):
                hidden = head(residuals[u : u + 1, : total - 1].to(dtype), embed[tokens[u, 1:total]][None])[0]
                for name, positions in (("generated", gen), ("prompt", prompt)):
                    idx = torch.tensor(list(positions))
                    drafts = (hidden[idx] @ lm_head.T).argmax(dim=-1)
                    hits[name].append((drafts == tokens[u, idx + 2]).float())
        rates = {name: float(torch.cat(h).mean()) for name, h in hits.items()}
        per_user = [float(h.mean()) for h in hits["generated"]]
        result["variants"][variant] = {**rates, "generated_per_user": per_user, "seconds": time.perf_counter() - t0}
        print(f"{variant:22s} generated {rates['generated']:.3f}  prompt {rates['prompt']:.3f}")
        del head
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="Galaxy: greedy transcripts and the main model's final residuals")
    d.add_argument("--n-layers", type=int, default=None)
    d.add_argument("--isl", type=int, default=1024)
    d.add_argument("--osl", type=int, default=128)
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score", help="CPU: acceptance of each MTP reading")
    s.add_argument("dump", type=Path)
    s.add_argument("--ckpt", help="checkpoint dir (default: the dump's)")
    s.add_argument("--variants", nargs="*", help="default: every mtp_reference variant")
    s.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    s.add_argument("--device-rounding", action="store_true", help="the MTP and lm_head weights in bfp8_b, as on device")
    s.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    (dump if a.cmd == "dump" else score)(a)


if __name__ == "__main__":
    main()
