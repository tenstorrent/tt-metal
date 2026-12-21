# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run the router-bias experiments (README.md) and write results.json.

    PYTHONPATH=<tt-metal root> python run_experiment.py [--out results.json] [--quick]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import routing_bias as rb  # noqa: E402

MODES = ("ref", "device", "bf16")
KINDS = ("normal", "rmsnorm")
SPREAD_BIASES = ("2xmin", 1.0, 2.0, 16.0, 1024.0)


def meshes_for(model):
    # 8x4: one Galaxy stage, 5120-token chunks; 4x4: the tray-half stage, 2560-token chunks
    # (tests/kimi_k3/k31_stage.py:26-30,45-47; runner_utils.py:149-152 SP_AXIS = 0)
    return [((8, 4), 5120), ((4, 4), 2560)]


def hot_chips_for(mesh):
    return (0, 7, 31) if mesh == (8, 4) else (0, 7, 15)


def run_case(model, pl, gate, x_cache, hot, label, tokens_list, results_hot, scores_cache):
    E, k = model.experts, model.top_k
    out = {"label": label, "hot_experts": hot.sort()[0].tolist()[:64], "hot_count": int(hot.numel()), "cases": []}
    bstars = []
    for kind in KINDS:
        for T in tokens_list:
            s = scores_cache[(kind, T)]
            bstar = rb.min_bias_for_containment(s, hot, k)
            bstars.append(bstar)
            case = {"kind": kind, "tokens": T, "B_min": bstar}
            # bracket the exact minimum (ref semantics), then 2x for every mode
            for name, B in (("below", bstar * (1 - 1e-3) - 1e-7), ("at_min", bstar * (1 + 1e-6) + 1e-7)):
                bias = torch.zeros(E)
                bias[hot] = B
                case[f"ref_{name}"] = rb.containment(rb.select(s, bias, k, "ref"), hot, E)
            for B_name in SPREAD_BIASES:
                B = 2 * bstar if B_name == "2xmin" else float(B_name)
                bias = torch.zeros(E)
                bias[hot] = B
                per_mode = {}
                for mode in MODES:
                    idx = rb.select(s, bias, k, mode, block_id=pl.block_id)
                    m = {"B": B, **rb.containment(idx, hot, E), **rb.in_hot_spread(idx, s, hot, k)}
                    if B_name == "2xmin" and mode == "device":
                        m["load"] = rb.load_stats(idx, pl, E)
                        w = rb.combine_weights(s, idx, model.route_scale)
                        m["weights"] = {
                            "sum_mean": float(w.sum(-1).mean()),
                            "sum_max_dev": float((w.sum(-1) - model.route_scale).abs().max()),
                            "max_single": float(w.max()),
                            "mean_single": float(w.mean()),
                            # had the bias entered the weights: (s + B) normalized -> near-uniform picks
                            "max_single_if_bias_in_weights": float(
                                rb.combine_weights(s + bias.unsqueeze(0), idx, model.route_scale).max()
                            ),
                            "bias_free_by_construction": True,
                        }
                    per_mode[mode] = m
                case[f"B_{B_name}"] = per_mode
            out["cases"].append(case)
    out["B_min_max_over_cases"] = max(bstars)
    out["B_used"] = 2 * max(bstars)
    # one bias for every case: 2 x the worst-case minimum
    agg = {}
    for mode in MODES:
        pct = []
        for kind in KINDS:
            for T in tokens_list:
                s = scores_cache[(kind, T)]
                bias = torch.zeros(E)
                bias[hot] = out["B_used"]
                pct.append(
                    rb.containment(rb.select(s, bias, k, mode, block_id=pl.block_id), hot, E)["tokens_all_hot_pct"]
                )
        agg[mode] = min(pct)
    out["containment_pct_at_B_used_min_over_cases"] = agg
    if model.n_group == 1:
        # 2c: the grouped-top-k trap is N/A (n_group 1, and the MoE block has no grouped top-k). Informational: the same
        # bias under DeepSeek-V3's grouping (n_group 8, topk_group 4) on the reference path.
        if E % 8 == 0:
            s = scores_cache[("normal", tokens_list[0])]
            bias = torch.zeros(E)
            bias[hot] = out["B_used"]
            idx = rb.select(s, bias, k, "ref", n_group=8, topk_group=4)
            groups = sorted(set((hot // (E // 8)).tolist()))
            out["grouped_hypothetical_ng8_tg4"] = {"hot_groups": groups, **rb.containment(idx, hot, E)}
    results_hot.append(out)
    return out


def per_token_control_demo(model, pl, scores):
    """A bias on two chips' experts at once: which chip a token lands on is the router's choice, not ours."""
    E, k = model.experts, model.top_k
    a, b = pl.chip_experts(0), pl.chip_experts(pl.chips - 1)
    hot = torch.cat([a, b])
    bias = torch.zeros(E)
    bias[hot] = 1.0
    idx = rb.select(scores, bias, k, "ref")
    on_a = torch.isin(idx, a).sum(-1)
    on_b = torch.isin(idx, b).sum(-1)
    T = idx.shape[0]
    return {
        "bias_on_chips": [0, pl.chips - 1],
        "tokens_all_on_chip_a_pct": 100.0 * float((on_a == k).sum()) / T,
        "tokens_all_on_chip_b_pct": 100.0 * float((on_b == k).sum()) / T,
        "tokens_split_pct": 100.0 * float(((on_a > 0) & (on_b > 0)).sum()) / T,
        "note": "the bias adds the same [E] vector to every token's scores, so it cannot send token set A to one chip "
        "and set B to another; which hot chip a token prefers follows its own raw scores",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"))
    ap.add_argument("--quick", action="store_true", help="1 seed, chunk tokens only")
    ap.add_argument("--ubb-layout", default="tray", choices=("tray", "col", "rowpair"))
    ap.add_argument("--models", default=",".join(rb.MODELS))
    args = ap.parse_args()
    torch.set_num_threads(min(32, os.cpu_count() or 1))
    t0 = time.time()
    res = {"main": os.environ.get("RBE_MAIN_SHA", "unknown"), "ubb_layout": args.ubb_layout, "models": {}}
    res["crosscheck_init_helpers"] = rb.crosscheck_init_helpers()
    print("init_helpers crosscheck:", res["crosscheck_init_helpers"], flush=True)
    for key in args.models.split(","):
        model = rb.MODELS[key]
        mres = {"router": model.__dict__, "meshes": {}}
        res["models"][key] = mres
        for mesh, chunk in meshes_for(model):
            pl = rb.Placement(mesh, chunk, args.ubb_layout).bind(model.experts)
            tokens_list = [chunk] if args.quick else sorted({chunk, 1024, 128}, reverse=True)
            mk = f"{mesh[0]}x{mesh[1]}"
            mr = {
                "chunk": chunk,
                "capacity": pl.capacity,
                "experts_per_chip": pl.epc,
                "chips": pl.chips,
                "ubbs": pl.ubbs,
                "avg": [],
                "hot_chip": [],
                "hot_ubb": [],
            }
            mres["meshes"][mk] = mr
            # ---- avg: seeded random router, zero bias
            seeds = range(1 if args.quick else 5)
            gate0, gate0_src = rb.repo_gate_weights(model, 0)
            mr["gate_source_seed0"] = gate0_src
            for si in seeds:
                gate, src = rb.repo_gate_weights(model, si)
                for kind in KINDS:
                    for T in tokens_list:
                        x = rb.hidden_states(kind, T, model.hidden, seed=1000 + 17 * si + model.layer)
                        s = rb.scores_fp32(x, gate["weight"])
                        zero = torch.zeros(model.experts)
                        idx = rb.select(s, zero, model.top_k, "device", block_id=pl.block_id)
                        idx_ref = rb.select(s, zero, model.top_k, "ref")
                        same = float((idx.sort(-1)[0] == idx_ref.sort(-1)[0]).all(-1).float().mean())
                        mr["avg"].append(
                            {
                                "seed_index": si,
                                "gate": src,
                                "kind": kind,
                                "tokens": T,
                                "device_vs_ref_same_picks_pct": 100 * same,
                                **rb.load_stats(idx, pl, model.experts),
                            }
                        )
                print(f"[{time.time()-t0:6.0f}s] {key} {mk} avg seed {si} done", flush=True)
            # ---- hot: seed-0 router, the repo's synthetic gate weight, bias replaced
            scores_cache = {}
            for kind in KINDS:
                for T in tokens_list:
                    x = rb.hidden_states(kind, T, model.hidden, seed=1000 + model.layer)
                    scores_cache[(kind, T)] = rb.scores_fp32(x, gate0["weight"])
            for d in hot_chips_for(mesh):
                run_case(
                    model,
                    pl,
                    gate0,
                    None,
                    pl.chip_experts(d),
                    f"hot-chip{d}",
                    tokens_list,
                    mr["hot_chip"],
                    scores_cache,
                )
                print(f"[{time.time()-t0:6.0f}s] {key} {mk} hot-chip{d} done", flush=True)
            for u in (0, pl.ubbs - 1):
                hot = pl.ubb_experts(u)
                o = run_case(model, pl, gate0, None, hot, f"hot-ubb{u}", tokens_list, mr["hot_ubb"], scores_cache)
                # per-chip spread inside the UBB at B_used (device mode, chunk tokens, normal)
                s = scores_cache[("normal", tokens_list[0])]
                bias = torch.zeros(model.experts)
                bias[hot] = o["B_used"]
                idx = rb.select(s, bias, model.top_k, "device", block_id=pl.block_id)
                chips_u = torch.nonzero(pl.ubb_of_chip == u).flatten()
                per_chip = torch.bincount(pl.chip_of[idx.flatten()], minlength=pl.chips)[chips_u].double()
                o["ubb_chips"] = chips_u.tolist()
                o["per_chip_in_ubb"] = {
                    "min": int(per_chip.min()),
                    "mean": float(per_chip.mean()),
                    "max": int(per_chip.max()),
                    "max_over_mean": float(per_chip.max() / per_chip.mean()),
                }
                print(f"[{time.time()-t0:6.0f}s] {key} {mk} hot-ubb{u} done", flush=True)
            mr["per_token_control"] = per_token_control_demo(model, pl, scores_cache[("normal", tokens_list[0])])
        # ---- cross-check against the repo's own gate (small case, 8x4 placement)
        cc = {}
        try:
            pl = rb.Placement((8, 4), 5120, args.ubb_layout).bind(model.experts)
            gate0, _ = rb.repo_gate_weights(model, 0)
            for kind in KINDS:
                x = rb.hidden_states(kind, 128, model.hidden, seed=4242)
                s = rb.scores_fp32(x, gate0["weight"])
                bstar = rb.min_bias_for_containment(s, pl.chip_experts(7), model.top_k)
                for name, bias in (
                    ("zero_bias", torch.zeros(model.experts)),
                    ("repo_bias", gate0["e_score_correction_bias"].float()),
                    ("hot_chip7_2xmin", torch.zeros(model.experts).index_fill_(0, pl.chip_experts(7), 2 * bstar)),
                ):
                    ridx, rw = rb.reference_gate_select(model, x, gate0, bias)
                    mine = rb.select(s, bias, model.top_k, "ref")
                    dev = rb.select(s, bias, model.top_k, "device", block_id=pl.block_id)
                    myw = rb.combine_weights(s, mine, model.route_scale)
                    # compare as sets (Kimi's gate is sorted=False)
                    rs, rorder = ridx.sort(-1)
                    ms, morder = mine.sort(-1)
                    cc[f"{kind}/{name}"] = {
                        "ref_identical_picks": bool(torch.equal(rs, ms)),
                        # (the device key drops the score's low 8 / 10 mantissa bits: near-ties may flip)
                        "device_same_picks_pct": 100.0 * float((rs == dev.sort(-1)[0]).all(-1).float().mean()),
                        "weights_max_abs_diff": float((rw.gather(1, rorder) - myw.gather(1, morder)).abs().max()),
                    }
            cc["imported"] = True
        except Exception as e:  # noqa: BLE001
            cc["imported"] = False
            cc["error"] = f"{type(e).__name__}: {e}"
        mres["crosscheck_reference_gate"] = cc
        print(f"[{time.time()-t0:6.0f}s] {key} crosscheck: {cc}", flush=True)
    res["elapsed_s"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
