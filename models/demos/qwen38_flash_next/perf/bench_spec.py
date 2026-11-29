# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding on the Galaxy against the plain decode: verify-step cost, tokens per step, ms per token.

Traced, greedy, prompt-lookup drafts (tt/speculative.py, tt/spec_trace.py). One process and one warm-up for the plain
decode and the verify steps of every --k (the model loads once). For each k:
- verify step ms (median, host view: writing the k + 1 input sets, the replay and read-back, the commit when a user
  drops inputs) and its ratio to the plain step;
- tokens per verify step and ms per output token (decode wall time / output tokens, per user), and the speedup over the
  plain decode;
- the users whose output equals the plain greedy output (the one-pass step's dense blocks see more rows per call, so a
  near-tie may round differently).

The prompts: --prompts long (default) gives each user a different passage of the tech reports with a question about it
(perf/bench.py long_text_tokens, real prose, a chat prompt); --prompts sample: the bench's sample text, which repeats
itself (prompt lookup then looks far better than on real requests).

    python models/demos/qwen38_flash_next/perf/bench_spec.py --n-layers 48 --isl 1024 --osl 128 --batch 32 \\
        --k 1 2 3 4 --out spec.json

The trace region must hold the plain decode traces plus a verify and a commit trace per k and QSA width
(QWEN38_TRACE_REGION_SIZE).
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from models.demos.qwen38_flash_next.perf import bench


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n-layers", type=int, default=None, help="layers (default: all)")
    p.add_argument("--isl", type=int, default=1024, help="input tokens per user (a multiple of the prefill chunk)")
    p.add_argument("--osl", type=int, default=128, help="output tokens per user")
    p.add_argument("--batch", type=int, default=32, help="users (one per chip)")
    p.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4], help="draft tokens per verify step")
    p.add_argument("--prompts", choices=("long", "sample"), default="long")
    p.add_argument(
        "--drafter",
        choices=("lookup", "mtp"),
        default="lookup",
        help="mtp: the model's MTP head (k >= 2: chained drafts)",
    )
    p.add_argument("--eager", action="store_true", help="no traces")
    p.add_argument("--max-seq-len", type=int, default=None, help="default: isl + osl + max k, rounded up to 1024")
    p.add_argument("--random-weights", action="store_true", help="the random-weight stack (perf/bench.py)")
    p.add_argument("--random-experts", type=int, default=64)
    p.add_argument(
        "--policy",
        default=None,
        help="also run one generation whose step width a policy picks among --k (tt/spec_policy.py): 'measured' "
        "(SpecPolicy on this run's own step time of each k), 'cost' (SpecPolicy, the StepCost estimates) or a "
        "k-by-live-users table such as '1-8:4,9-16:3,17-32:2'",
    )
    p.add_argument(
        "--sampled",
        action="store_true",
        help="also capture the sampled verify variant (item 6) and run each k sampled (SAMPLED_PARAMS, seeded): its "
        "verify step ms, tokens per step and ms per token beside the greedy run's",
    )
    p.add_argument(
        "--sampled-params",
        choices=tuple(SAMPLED_PARAM_SETS),
        default="recommended",
        help="--sampled settings: 'recommended' (Qwen's non-thinking T 0.7 / top-k 20 / top-p 0.8) or "
        "'generation_config' (the checkpoint's T 1.0 / top-k 20 / top-p 0.95, Milestone 0's); both seeded",
    )
    p.add_argument(
        "--point-mass-drafts",
        action="store_true",
        help="--sampled with point-mass drafts (the head's argmax, model.spec_sampled_drafts off) instead of the "
        "default draft 1 drawn from the head's distribution: the tokens-per-step A/B",
    )
    p.add_argument(
        "--require-identical",
        action="store_true",
        help="--sampled with Gumbel coupling (the model's spec_gumbel): fail unless every user's speculative output "
        "equals the plain sampled reference of the same seed (generate_sampled; needs QWEN38_DEVICE_SAMPLING=1)",
    )
    p.add_argument("--out", type=Path, help="write the results as JSON")
    a = p.parse_args(argv)
    if a.drafter == "mtp":
        assert not a.random_weights, "--drafter mtp: real weights"
        if a.policy is not None:
            assert policy_widths(a), "--drafter mtp with --policy: a width >= 2 in --k (no chain after a width-1 step)"
    if a.max_seq_len is None:
        a.max_seq_len = -(-(a.isl + a.osl + max(a.k)) // 1024) * 1024
    return a


def policy_widths(a):
    """The --k widths a policy picks among: with MTP drafts only k >= 2 (a width-1 step leaves no chain for the next
    step); the fixed-k runs still cover every --k."""
    return [k for k in a.k if k >= 2] if a.drafter == "mtp" else list(a.k)


def prompts(gen, a):
    if a.random_weights:
        g = torch.Generator().manual_seed(0)
        return torch.randint(10, 2000, (a.batch, a.isl), generator=g)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(gen.model.args.CKPT_DIR)
    if a.prompts == "long":
        return bench.long_text_tokens(tokenizer, a.batch, a.isl)
    return bench.text_tokens(tokenizer, a.batch, a.isl)


def mean_user_rate(gen, spec, plain_ms_per_token):
    """The mean user's rate of a speculative generation, as serving with per-user progress sees it: the batch here
    steps until its slowest user is done, so tokens / steps is the slowest user's rate; the mean user gets
    last_spec_stats' tokens_per_step_mean per step it takes (M0's TPOT is per user). -> {"tokens_per_step_mean_user",
    "ms_per_token_mean_user", "speedup_mean_user"}."""
    step_ms = 1e3 * spec.decode_s / max(spec.decode_steps, 1)  # the whole step: verify, MTP chain, host work
    tokens = gen.last_spec_stats["tokens_per_step_mean"]
    ms = step_ms / tokens
    return {
        "step_ms_full": step_ms,
        "tokens_per_step_mean_user": tokens,
        "ms_per_token_mean_user": ms,
        "speedup_mean_user": plain_ms_per_token / ms,
    }


def differs_until_eos(spec_tokens, plain_tokens, eos_ids):
    """Where the speculative output leaves the plain greedy one, up to and including each user's first EOS: plain
    generate repeats the EOS after it, the speculative loop (stop_at_eos=False) keeps decoding, so the tails after the
    EOS are not comparable -> bool [users, osl]."""
    differs = spec_tokens != plain_tokens
    is_eos = torch.isin(plain_tokens, torch.tensor(list(eos_ids), dtype=torch.long))
    after_eos = (torch.cumsum(is_eos.long(), dim=1) - is_eos.long()) > 0  # positions past the first EOS
    return differs & ~after_eos


# The sampled runs (--sampled): Qwen's recommended non-thinking settings, seeded so a rerun draws the same tokens.
SAMPLED_PARAMS = dict(temperature=0.7, top_k=20, top_p=0.8, seed=2026)
# --sampled-params: the recommended ones above, or the checkpoint's generation_config (the Milestone-0 settings).
SAMPLED_PARAM_SETS = {
    "recommended": SAMPLED_PARAMS,
    "generation_config": dict(temperature=1.0, top_k=20, top_p=0.95, seed=2026),
}


def run_sampled(gen, a, ids, result):
    """--sampled: each k with every user sampling. With the model's spec_gumbel (default) the sampled step is the
    greedy step with shared Gumbel noise (tt/gumbel_coupling.py): its tokens must equal the plain sampled decode's of
    the same seed (generate_sampled, the reference run first; with QWEN38_DEVICE_SAMPLING=1 the plain decode draws with
    the same token-keyed noise), counted per k as identical users. Without it: Task 146's rejection sampling on the
    verify rows' candidates (point mass or draft 1 from the head's distribution)."""
    from models.demos.qwen38_flash_next.tt.sampling import UserParams

    out_tokens = a.osl - 1
    params = SAMPLED_PARAM_SETS[a.sampled_params]
    sampling = UserParams(**params)
    coupled = gen.coupled([sampling])
    if coupled:
        drafts = "Gumbel-coupled (verify rows, the head's draft 1 and the traced chain on device)"
    else:
        drafts = "point mass" if a.point_mass_drafts else "draft 1 from the head's distribution"
    result["spec_sampled"] = {"params": params, "drafts": drafts, "coupled": coupled}
    reference = None
    if coupled:  # the plain sampled decode of the same seeded requests: what every k must emit, token for token
        if not gen.model.device_sampling:
            print("sampled reference: QWEN38_DEVICE_SAMPLING is off, so the plain decode samples on the host with "
                  "another RNG: identical users are not expected")  # fmt: skip
        t0 = time.perf_counter()
        reference = gen.generate_sampled(ids, a.osl, sampling)
        result["spec_sampled"]["reference"] = {
            "seconds": time.perf_counter() - t0,
            "ms_per_token": 1e3 * reference.decode_s / out_tokens,
            "device_sampling": bool(gen.model.device_sampling),
            "sampler_paths": dict(gen.sampler.take_path_counts()),
        }
    for k in a.k:
        replays0 = gen._verify_traces[k].gumbel_replays if gen.trace and k in gen._verify_traces else 0
        spec = gen.generate_speculative(ids, a.osl, k, stop_at_eos=False, drafter=a.drafter, sampling=sampling)
        if gen.trace:
            split = gen._verify_traces[k].split_summary(last=spec.decode_steps)
        else:
            split = {"steps": spec.decode_steps, "step_ms": 1e3 * spec.decode_s / max(spec.decode_steps, 1)}
        ms_per_token = 1e3 * spec.decode_s / out_tokens
        result["spec_sampled"][k] = {
            "verify_steps": spec.decode_steps,
            "tokens_per_step": out_tokens / spec.decode_steps,
            "verify_step_ms": split.get("step_ms"),
            "greedy_verify_step_ms": result["spec"][k]["verify_step_ms"],
            "split": split,
            "ms_per_token": ms_per_token,
            "speedup": result["plain"]["ms_per_token"] / ms_per_token,
            "acceptance_mean": gen.last_spec_stats["acceptance_mean"],
            "acceptance_by_depth": gen.last_spec_stats["acceptance_by_depth"],
            "tokens_per_step_mean_user": gen.last_spec_stats["tokens_per_step_mean"],
            "sampled_drafts": gen.last_spec_stats.get("sampled_drafts"),
            "sampler_paths": dict(gen.sampler.take_path_counts()),
        }
        r = result["spec_sampled"][k]
        identical = ""
        if reference is not None:  # speculative == plain, token for token (stop_at_eos off in both: whole rows)
            same = (spec.tokens == reference.tokens).all(dim=1)
            differs = spec.tokens != reference.tokens
            first = torch.where(differs.any(dim=1), differs.float().argmax(dim=1), torch.tensor(a.osl))
            r["users_identical"], r["users"] = int(same.sum()), int(same.numel())
            r["first_difference"] = first.tolist()
            identical = f", IDENTICAL_TO_PLAIN {r['users_identical']}/{r['users']}"
        if gen.trace:
            trace = gen._verify_traces[k]
            r["gumbel_steps"] = trace.gumbel_replays - replays0
            r["coverage_redraws_last_step"] = len(trace.last_coupled_fixed)
            r["coverage_redraw_steps"] = getattr(trace, "coupled_redraw_steps", 0)
            r["coverage_redraw_rows"] = getattr(trace, "coupled_redraw_rows", 0)
        depth = [round(x, 3) for x in gen.last_spec_stats["acceptance_by_depth"]]
        print(
            f"sampled k={k} ({drafts}): verify {split.get('step_ms')} ms (greedy "
            f"{result['spec'][k]['verify_step_ms']}), {out_tokens / spec.decode_steps:.2f} tokens/step (mean user "
            f"{gen.last_spec_stats['tokens_per_step_mean']:.2f}), DEPTH {depth}, {ms_per_token:.1f} ms/token, "
            f"split verify {split.get('verify_ms')} / mtp {split.get('mtp_ms')} / commit {split.get('commit_ms')} / "
            f"chain wait {split.get('chain_wait_read_ms')} ms, gumbel steps {r.get('gumbel_steps')}{identical}, "
            f"paths {r['sampler_paths']}, drafts {gen.last_spec_stats.get('sampled_drafts')}"
        )
        gumbel_parts = {
            key: round(v, 3) for key, v in split.items() if key.startswith("gumbel_") or key == "chain_keys_ms"
        }
        if gumbel_parts:  # where a coupled step's verify time goes (medians), and the coverage fallbacks of the run
            print(
                f"GUMBEL_SPLIT k={k} {gumbel_parts} redraw steps {r.get('coverage_redraw_steps')} rows "
                f"{r.get('coverage_redraw_rows')} of {r.get('gumbel_steps')} coupled steps"
            )
        if a.require_identical and reference is not None:
            assert r["users_identical"] == r["users"], f"k={k}: {r['users'] - r['users_identical']} users differ"


def run(gen, a):
    ids = prompts(gen, a)
    out_tokens = a.osl - 1  # the prefill picks the first output token
    t0 = time.perf_counter()
    plain = gen.generate(ids, a.osl, stop_at_eos=False)
    eager_step = {"step_ms": 1e3 * plain.decode_s / max(plain.decode_steps, 1)}  # eager: the decode loop's mean
    plain_split = gen._decode_trace.split_summary(last=plain.decode_steps) if gen.trace else eager_step
    result = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "warm_up": gen.warm_up_report and {"seconds": gen.warm_up_report["seconds"]},
        "plain": {
            "steps": plain.decode_steps,
            "step_ms": plain_split.get("step_ms"),
            "split": plain_split,
            "ms_per_token": 1e3 * plain.decode_s / out_tokens,
            "seconds": time.perf_counter() - t0,
            "tokens": plain.tokens.tolist(),  # [users, osl]: the greedy reference for offline near-tie checks
        },
        "spec": {},
    }
    for k in a.k:
        spec = gen.generate_speculative(ids, a.osl, k, stop_at_eos=False, drafter=a.drafter)
        if gen.trace:
            split = gen._verify_traces[k].split_summary(last=spec.decode_steps)
        else:
            split = {"steps": spec.decode_steps, "step_ms": 1e3 * spec.decode_s / max(spec.decode_steps, 1)}
        # Where each user's output first leaves the plain greedy one (osl: never), up to its first EOS: a few tokens in
        # points at a bug in the verify step, dozens in at a near-tie the one-pass step rounds differently.
        differs = differs_until_eos(spec.tokens, plain.tokens, gen.eos_token_ids)
        same = ~differs.any(dim=1)
        first_difference = torch.where(differs.any(dim=1), differs.float().argmax(dim=1), torch.tensor(a.osl))
        ms_per_token = 1e3 * spec.decode_s / out_tokens
        result["spec"][k] = {
            "verify_steps": spec.decode_steps,
            "tokens_per_step": out_tokens / spec.decode_steps,
            "verify_step_ms": split.get("step_ms"),
            "step_cost": split.get("step_ms", 0) / plain_split["step_ms"] if plain_split.get("step_ms") else None,
            "split": split,
            "ms_per_token": ms_per_token,
            "speedup": result["plain"]["ms_per_token"] / ms_per_token,
            "users_identical": int(same.sum()),
            # Acceptance per user (Qwen38FlashNextGenerator.last_spec_stats): tokens_per_step is the slowest user's rate
            # (the batch steps until every user is done); the mean is what continuous batching would see.
            "acceptance_mean": gen.last_spec_stats["acceptance_mean"],
            "acceptance_min": gen.last_spec_stats["acceptance_min"],
            "acceptance_per_user": gen.last_spec_stats["acceptance_per_user"],
            # Per draft depth: P(draft j accepted | drafts before it accepted), the drafter's quality (Task 143).
            "acceptance_by_depth": gen.last_spec_stats["acceptance_by_depth"],
            "depth_reached": gen.last_spec_stats["depth_reached"],
            "first_difference": first_difference.tolist(),
            "first_difference_median": float(first_difference.float().median()),
            "users": int(same.numel()),
            # the users that leave the plain output: their tokens (the rest equal plain["tokens"])
            "tokens_differing": {u: spec.tokens[u].tolist() for u in differs.any(dim=1).nonzero().flatten().tolist()},
            **mean_user_rate(gen, spec, result["plain"]["ms_per_token"]),
        }
    if a.sampled:
        run_sampled(gen, a, ids, result)
    if a.policy:
        from models.demos.qwen38_flash_next.tt.spec_policy import KByLive, SpecPolicy, StepCost, TableCost

        if a.policy == "measured":  # this run's own step time of each k (its fixed-k runs above), at its batch
            table = {k: result["spec"][k]["step_ms_full"] for k in policy_widths(a)}
            policy = SpecPolicy(policy_widths(a), cost=TableCost(table))
        else:
            # 'cost': the StepCost estimates of our fixed-shape traces (every slot's rows, live or not: trace_users).
            cost = StepCost(trace_users=gen.batch_size)
            policy = SpecPolicy(policy_widths(a), cost=cost) if a.policy == "cost" else KByLive(a.policy)
        assert set(policy.widths) <= set(a.k), f"policy widths {policy.widths} not all in --k {a.k}"
        spec = gen.generate_speculative(ids, a.osl, max(a.k), stop_at_eos=False, drafter=a.drafter, policy=policy)
        same = ~differs_until_eos(spec.tokens, plain.tokens, gen.eos_token_ids).any(dim=1)
        ms_per_token = 1e3 * spec.decode_s / out_tokens
        result["spec"]["policy"] = {
            "policy": a.policy,
            "verify_steps": spec.decode_steps,
            "tokens_per_step": out_tokens / spec.decode_steps,
            "ms_per_token": ms_per_token,
            "speedup": result["plain"]["ms_per_token"] / ms_per_token,
            "users_identical": int(same.sum()),
            "acceptance_mean": gen.last_spec_stats["acceptance_mean"],
            "steps_per_width": gen.last_spec_stats["policy"]["steps_per_width"],
            "users": int(same.numel()),
            **mean_user_rate(gen, spec, result["plain"]["ms_per_token"]),
        }
    return result


def report(result):
    plain = result["plain"]
    print(f"plain decode: {plain['step_ms']:.1f} ms/step, {plain['ms_per_token']:.1f} ms/token")
    print("k  verify ms  cost  tokens/step  ms/token  speedup  identical users  first difference  acceptance mean/min")
    for k, r in result["spec"].items():
        if k == "policy":
            continue
        cost = f"{r['step_cost']:.2f}x" if r["step_cost"] else "-"
        print(
            f"{k}  {r['verify_step_ms']:9.1f}  {cost:>5}  {r['tokens_per_step']:11.2f}  {r['ms_per_token']:8.1f}  "
            f"{r['speedup']:6.2f}x  {r['users_identical']}/{r['users']}  {r.get('first_difference_median', '-')}  "
            f"{r.get('acceptance_mean', 0):.3f}/{r.get('acceptance_min', 0):.3f}"
        )
    for k, r in result["spec"].items():
        if "acceptance_by_depth" in r:
            print(
                f"DEPTH {k}  conditional acceptance {[round(x, 3) for x in r['acceptance_by_depth']]}  "
                f"reached {r['depth_reached']}"
            )
    # The batch above steps until its slowest user is done; serving (per-user progress) gives the mean user's rate.
    print("mean user (per-user progress): k  full step ms  tokens/step  ms/token  speedup")
    for k, r in result["spec"].items():
        if "ms_per_token_mean_user" in r:
            print(
                f"MEAN_USER {k}  {r['step_ms_full']:8.1f}  {r['tokens_per_step_mean_user']:6.2f}  "
                f"{r['ms_per_token_mean_user']:7.1f}  {r['speedup_mean_user']:5.2f}x"
            )
    r = result["spec"].get("policy")
    if r:
        print(
            f"policy {r['policy']}: {r['tokens_per_step']:.2f} tokens/step, {r['ms_per_token']:.1f} ms/token, "
            f"{r['speedup']:.2f}x, identical {r['users_identical']}/{r['users']}, acceptance {r['acceptance_mean']:.3f}, "
            f"steps per width {r['steps_per_width']}"
        )


def main(argv=None):
    a = parse(argv)
    mesh = bench.open_mesh()
    try:
        gen = bench.build_generator(
            mesh,
            SimpleNamespace(
                random_weights=a.random_weights,
                n_layers=a.n_layers,
                max_seq_len=a.max_seq_len,
                random_experts=a.random_experts,
            ),
        )
        if a.drafter == "mtp":
            args = gen.model.args
            gen.model.load_mtp(args.checkpoint(), cache_dir=args.weight_cache_path() / "mtp")
        gen.trace, gen.spec_tokens = not a.eager, (() if a.eager else tuple(a.k))
        gen.spec_sampled = a.sampled
        gen.model.spec_sampled_drafts = not a.point_mass_drafts  # before the warm-up: the sampled MTP trace's outputs
        result = run(gen, a)
        report(result)
        if a.out:
            a.out.write_text(json.dumps(result, indent=1, default=str))
        gen.release_trace()
    finally:
        bench.close_mesh(mesh)


if __name__ == "__main__":
    main()
