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

cpu-dump (CPU, no device): the same dump from the HF model on the CPU (tests/hf_reference.mapped_causal_lm: bf16,
  the checkpoint memory-mapped), greedy with a KV cache, plus the target's logits at every generated position
  ("logits" bf16 [users, osl, vocab]: entry i predicts token isl + i). Slow (hours at 8 users x 1152) but needs no
  Galaxy; its transcripts are the bf16 reference's, not the device's.
chain (CPU): k chained MTP drafts from every start (mtp_reference.chained_draft_logits) -> per user the greedy tokens
  per verify pass for k = 1..max k (the passes simulated over the transcript; exact for greedy verification of that
  transcript) and the acceptance per draft depth; with the dump's logits, the rejection-sampling estimate at each
  SAMPLING setting (along the greedy transcript, see expected_tokens_per_pass).

    python models/demos/qwen38_flash_next/perf/mtp_acceptance.py dump --isl 1024 --osl 128 --out mtp_dump.pt
    python models/demos/qwen38_flash_next/perf/mtp_acceptance.py cpu-dump --isl 1024 --osl 128 --out mtp_dump.pt
    python models/demos/qwen38_flash_next/perf/mtp_acceptance.py score mtp_dump.pt --out mtp_score.json
    python models/demos/qwen38_flash_next/perf/mtp_acceptance.py chain mtp_dump.pt --k 4 --out mtp_chain.json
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


def prompt_tokens(tokenizer, kind, users, isl):
    """The benchmark prompts: "long" (perf/bench.py long_text_tokens: a tech-report passage and a question, chat
    template; the prototype's MTP dump) or "sample" (perf/bench.py text_tokens: the timing bench's sample text, which
    repeats itself) -> token ids [users, isl]."""
    from models.demos.qwen38_flash_next.perf import bench

    return (bench.long_text_tokens if kind == "long" else bench.text_tokens)(tokenizer, users, isl)


@torch.no_grad()
def greedy_with_residuals(model, prompts, osl):
    """Greedy decode of an HF Qwen4ExpForCausalLM with a KV cache: prompts [users, isl] -> (tokens [users, isl + osl],
    final residuals [users, isl + osl - 1, 4H] (the hyper-connection mixer's input at every position that was fed),
    logits bf16 [users, osl, vocab] (entry i: the logits of token isl + i))."""
    from transformers.cache_utils import DynamicCache

    users = prompts.shape[0]
    captured = []
    hook = model.model.hyper_connection_mixer.register_forward_pre_hook(lambda mod, args: captured.append(args[0]))
    cache = DynamicCache(config=model.config)
    ids, start, picks, logits = prompts, 0, [], []
    try:
        for step in range(osl):
            t0 = time.perf_counter()
            n = ids.shape[1]
            position_ids = (start + torch.arange(n)).expand(users, n)
            out = model(
                input_ids=ids, position_ids=position_ids, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            last = out.logits[:, -1].float()
            logits.append(last.to(torch.bfloat16))
            picks.append(last.argmax(dim=-1))
            start, ids = start + n, picks[-1][:, None]
            print(f"step {step}: {n} positions in {time.perf_counter() - t0:.1f} s", flush=True)
    finally:
        hook.remove()
    tokens = torch.cat([prompts, torch.stack(picks, dim=1)], dim=1)
    return tokens, torch.cat(captured, dim=1), torch.stack(logits, dim=1)


def cpu_dump(a):
    from transformers import AutoTokenizer

    from models.demos.qwen38_flash_next.tests.hf_reference import mapped_causal_lm

    torch.set_num_threads(a.threads)
    model = mapped_causal_lm(a.ckpt, a.n_layers)
    tokenizer = AutoTokenizer.from_pretrained(a.ckpt)
    prompts = prompt_tokens(tokenizer, a.prompts, a.users, a.isl)
    t0 = time.perf_counter()
    tokens, residuals, logits = greedy_with_residuals(model, prompts, a.osl)
    print(f"dumped {a.users} users x {tokens.shape[1]} positions in {time.perf_counter() - t0:.0f} s")
    torch.save(
        {
            "tokens": tokens,
            "isl": a.isl,
            "residuals": residuals.to(torch.bfloat16),
            "logits": logits,
            "ckpt": str(a.ckpt),
            "prompts": a.prompts,
            "source": "CPU HF reference, bf16 (tests/hf_reference.mapped_causal_lm)",
        },
        a.out,
    )


def leading_accepts(drafts, targets):
    """drafts, targets [..., k] -> the number of leading drafts equal to their targets [...] (greedy acceptance)."""
    return torch.cumprod((drafts == targets).long(), dim=-1).sum(dim=-1)


def simulate_passes(accepts, first, end):
    """Greedy speculative decoding of one transcript. accepts[s - first]: the drafts accepted from start s (the
    target has just produced token s + 1); a pass from s yields a + 1 tokens (a accepted drafts and the target's next
    pick) and the next pass starts at s + a + 1. Starts at first, ends once token end - 1 is produced. -> (passes,
    tokens produced); the last pass counts only the tokens up to end - 1."""
    s, passes, produced = first, 0, 0
    while s + 1 < end - 1:
        gain = min(int(accepts[s - first]) + 1, end - 2 - s)
        passes, produced, s = passes + 1, produced + gain, s + gain
    return passes, produced


# Sampling settings of the rejection-sampling estimate: (temperature, top_k, top_p); the graded ones are an open S0
# decision, so a small grid. 0.7 / 20 / 0.8 is the model card's non-thinking setting for Qwen3-family models.
SAMPLING = {
    "t0.6": (0.6, None, None),
    "t0.7_k20_p0.8": (0.7, 20, 0.8),
    "t1.0": (1.0, None, None),
}


def sampling_probs(logits, temperature, top_k=None, top_p=None):
    """logits [..., vocab] -> the sampler's distribution: temperature, then top-k, then top-p (smallest set whose
    mass reaches top_p, the most likely token always kept), renormalised (fp32)."""
    x = logits.float() / temperature
    if top_k is not None:
        kth = x.topk(top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))
    if top_p is not None:
        sorted_x, order = x.sort(dim=-1, descending=True)
        sorted_p = sorted_x.softmax(dim=-1)
        drop = sorted_p.cumsum(dim=-1) - sorted_p >= top_p  # the mass before a token already reaches top_p
        x = x.scatter(-1, order, sorted_x.masked_fill(drop, float("-inf")))
    return x.softmax(dim=-1)


def rejection_acceptance(p, q):
    """Probability that rejection sampling accepts a draft drawn from q when the target is p: sum min(p, q)
    (= 1 - total variation distance). p, q [..., vocab] -> [...]."""
    return torch.minimum(p, q).sum(dim=-1)


def expected_tokens_per_pass(alpha):
    """alpha [..., k]: acceptance probability of draft j given drafts 1..j-1 accepted -> expected tokens per pass
    1 + sum_j prod_{i <= j} alpha_i [...]. The estimate takes the alphas along the greedy transcript (the target's
    and the drafts' context is the greedy text, not the sampled one)."""
    return 1 + torch.cumprod(alpha, dim=-1).sum(dim=-1)


def chain(a):
    from transformers import AutoConfig

    from models.demos.qwen38_flash_next.tests.mtp_reference import MtpHead, chained_draft_logits, load_mtp_state

    torch.set_num_threads(a.threads)
    data = torch.load(a.dump, map_location="cpu", weights_only=False)
    ckpt = a.ckpt or data["ckpt"]
    tokens, isl, residuals = data["tokens"], data["isl"], data["residuals"]
    target_logits = data.get("logits")
    users, total = tokens.shape
    users = min(users, a.users or users)
    text_config = AutoConfig.from_pretrained(ckpt).get_text_config()
    text_config._attn_implementation = "sdpa"
    dtype = getattr(torch, a.dtype)
    state = load_mtp_state(ckpt, extra=(EMBED_KEY, LM_HEAD_KEY))
    embed, lm_head = state.pop(EMBED_KEY), state.pop(LM_HEAD_KEY)
    if a.device_rounding:
        lm_head = device_rounding(state, lm_head)
    elif a.rounding != "none":
        lm_head = emulated_rounding(state, lm_head, a.rounding)
    embed, lm_head = embed.to(dtype), lm_head.to(dtype)
    head = MtpHead(text_config, a.variant).load(state).to(dtype).eval()
    k = a.k
    first = isl - 1  # after the prefill: the residual at isl - 1 is known, the target has produced token isl
    starts = list(range(first, total - 1 - k))  # every start whose k drafts have transcript tokens
    result = {
        "users": users,
        "isl": isl,
        "osl": total - isl,
        "k": k,
        "variant": a.variant,
        "device_rounding": a.device_rounding,
        "rounding": a.rounding,
        "source": data.get("source", "Galaxy dump"),
        "prompts": data.get("prompts", "long"),
        "per_user": [],
    }
    for u in range(users):
        t0 = time.perf_counter()
        logits = chained_draft_logits(head, residuals[u], tokens[u], embed, lm_head, starts, k)
        idx = torch.tensor(starts)[:, None] + 1 + torch.arange(1, k + 1)  # draft j of start s guesses s + 1 + j
        targets = tokens[u][idx]
        hits = logits.argmax(dim=-1) == targets  # [starts, k]
        user = {"depth_hit_rate": hits.float().mean(dim=0).tolist()}
        # The conditional rate of depth j: hit given every earlier depth hit.
        lead = leading_accepts(logits.argmax(dim=-1), targets)
        user["depth_conditional"] = [
            float((lead[lead >= j] > j).float().mean()) if bool((lead >= j).any()) else None for j in range(k)
        ]
        user["tokens_per_pass"] = {}
        user["tokens_per_pass_all_starts"] = {}
        for kk in range(1, k + 1):
            accepts = lead.clamp(max=kk)
            # simulate_passes reads accepts by start; starts past the chain's range count as no accept.
            padded = torch.cat([accepts, torch.zeros(total, dtype=torch.long)])
            passes, produced = simulate_passes(padded, first, total)
            user["tokens_per_pass"][kk] = produced / passes
            user["tokens_per_pass_all_starts"][kk] = float((accepts + 1).float().mean())
        if target_logits is not None:
            user["sampled_tokens_per_pass"] = {}
            p_idx = torch.tensor(starts)[:, None] - first + torch.arange(1, k + 1)  # logits of token s + 1 + j
            for name, (temperature, top_k, top_p) in SAMPLING.items():
                p = sampling_probs(target_logits[u][p_idx], temperature, top_k, top_p)
                q = sampling_probs(logits, temperature, top_k, top_p)
                alpha = rejection_acceptance(p, q)  # [starts, k]
                user["sampled_tokens_per_pass"][name] = {
                    kk: float(expected_tokens_per_pass(alpha[:, :kk]).mean()) for kk in range(1, k + 1)
                }
        user["seconds"] = time.perf_counter() - t0
        result["per_user"].append(user)
        print(
            f"user {u}: depth hit rates {[round(x, 3) for x in user['depth_hit_rate']]}, tokens/pass "
            f"{ {kk: round(v, 3) for kk, v in user['tokens_per_pass'].items()} } ({user['seconds']:.0f} s)",
            flush=True,
        )
    result["summary"] = summarize(result["per_user"], k)
    print(json.dumps(result["summary"], indent=1))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1))
    return result


def summarize(per_user, k):
    """Mean and worst user of each per-user rate: {metric: {k: {"mean", "min"}}}."""
    out = {}
    for metric in ("tokens_per_pass", "tokens_per_pass_all_starts"):
        out[metric] = {}
        for kk in range(1, k + 1):
            v = [u[metric][kk] for u in per_user]
            out[metric][kk] = {"mean": sum(v) / len(v), "min": min(v)}
    if all("sampled_tokens_per_pass" in u for u in per_user):
        out["sampled_tokens_per_pass"] = {}
        for name in per_user[0]["sampled_tokens_per_pass"]:
            out["sampled_tokens_per_pass"][name] = {}
            for kk in range(1, k + 1):
                v = [u["sampled_tokens_per_pass"][name][kk] for u in per_user]
                out["sampled_tokens_per_pass"][name][kk] = {"mean": sum(v) / len(v), "min": min(v)}
    depth = [u["depth_hit_rate"] for u in per_user]
    out["depth_hit_rate_mean"] = [sum(d[j] for d in depth) / len(depth) for j in range(k)]
    return out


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


def bfp_round_trip(w_out_in, mantissa_bits):
    """Pure-torch emulation of a block-float weight as the device holds it ([in, out] TILE: every 16 consecutive values
    of a face row, i.e. 16 consecutive outputs of one input, share one exponent; each value keeps a sign and
    mantissa_bits bits, 7 for bfp8_b, 3 for bfp4_b, rounded to nearest) -> bf16 [..., out, in]. No ttnn: a host
    ttnn.from_torch to a block float starts the device cluster."""
    t = w_out_in.transpose(-1, -2).float()  # [..., in, out]
    out = t.shape[-1]
    pad = (-out) % 16
    if pad:
        t = torch.nn.functional.pad(t, (0, pad))
    g = t.reshape(*t.shape[:-1], -1, 16)
    amax = g.abs().amax(dim=-1, keepdim=True)
    exp = torch.floor(torch.log2(amax.clamp(min=torch.finfo(torch.float32).tiny)))
    step = torch.exp2(exp - (mantissa_bits - 1))
    m = torch.round(g.abs() / step).clamp(max=2**mantissa_bits - 1)
    q = (torch.sign(g) * m * step).reshape(*t.shape)[..., :out]
    return q.to(torch.bfloat16).transpose(-1, -2).contiguous()


# Rounding schemes of the drafter's weights (--rounding): mantissa bits of (the MTP layer's attention and shared
# expert, its routed gate / up, its routed down, the lm_head the drafts use); None keeps bf16.
# - device: what the head runs today: its decoder layer takes the target's QWEN38_MOE_EXPERT_WEIGHTS (bfp4 by default,
#   tt/run_config.py), the attention / shared expert and the lm_head are bfp8_b.
# - bfp8: every drafter weight bfp8_b (Task 143 tried the head's routed experts in bf8 on the Galaxy: acceptance and
#   ms/token level with bfp4, so the head keeps the target's format).
# - bfp4_gate_up: routed gate / up bfp4, down bfp8.
ROUNDINGS = {
    "none": (None, None, None, None),
    "device": (7, 3, 3, 7),
    "bfp8": (7, 7, 7, 7),
    "bfp4_gate_up": (7, 3, 7, 7),
    "bfp8_head4": (7, 7, 7, 3),
    "bfp4": (3, 3, 3, 3),
}


def emulated_rounding(state, lm_head, scheme):
    """The MTP weights (state, in place) and the lm_head rounded per ROUNDINGS[scheme] (pure torch) -> the lm_head."""
    layer_bits, gate_up_bits, down_bits, head_bits = ROUNDINGS[scheme]
    if layer_bits is not None:
        for k in BFP8_ON_DEVICE:
            state[k] = bfp_round_trip(state[k], layer_bits)
    for k, bits in zip(EXPERTS, (gate_up_bits, down_bits)):  # EXPERTS: (gate_up_proj, down_proj)
        if bits is not None:
            state[k] = torch.stack([bfp_round_trip(w, bits) for w in state[k]])
    if head_bits is not None:
        lm_head = torch.cat([bfp_round_trip(c, head_bits) for c in lm_head.split(16384)])  # in parts: memory
    return lm_head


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
    c = sub.add_parser("cpu-dump", help="CPU: the dump from the HF model (memory-mapped bf16), with target logits")
    c.add_argument("--ckpt", required=True, help="checkpoint dir (the pinned revision's snapshot)")
    c.add_argument("--n-layers", type=int, default=None, help="default: all")
    c.add_argument("--isl", type=int, default=1024)
    c.add_argument("--osl", type=int, default=128)
    c.add_argument("--users", type=int, default=8)
    c.add_argument("--prompts", choices=("long", "sample"), default="long")
    c.add_argument("--threads", type=int, default=32, help="torch CPU threads (the host is shared)")
    c.add_argument("--out", type=Path, required=True)
    ch = sub.add_parser("chain", help="CPU: chained drafts k = 1..K, tokens per pass per user, sampled estimate")
    ch.add_argument("dump", type=Path)
    ch.add_argument("--ckpt", help="checkpoint dir (default: the dump's)")
    ch.add_argument("--k", type=int, default=4, help="the longest chain")
    ch.add_argument("--users", type=int, default=None, help="the first users only (default: all)")
    ch.add_argument("--variant", default="per_stream")
    ch.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    ch.add_argument("--device-rounding", action="store_true", help="the MTP and lm_head weights in bfp8_b (ttnn)")
    ch.add_argument(
        "--rounding",
        default="none",
        choices=sorted(ROUNDINGS),
        help="pure-torch block-float emulation of the drafter weights (ROUNDINGS): device = as on device today (routed "
        "experts bfp4, the rest bfp8); bfp8 = every drafter weight bfp8; bfp4_gate_up; "
        "bfp8_head4 = a bfp4 lm_head copy for drafting; bfp4 = every drafter weight in bfp4",
    )
    ch.add_argument("--threads", type=int, default=32)
    ch.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    {"dump": dump, "score": score, "cpu-dump": cpu_dump, "chain": chain}[a.cmd](a)


if __name__ == "__main__":
    main()
