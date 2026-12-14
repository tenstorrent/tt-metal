#!/usr/bin/env python3
"""Task 1880: our sparse pre-pass route against NVIDIA's route on the same Q and K, on CPU.

Input: a sample of 64-token blocks of Q and K after norm + rotary (bf16, [rows, 56 heads, 128]) of task 1843's
block-0 dump (Flash text case, seed 42, 4 s 1344x768, forward 1, authors' code on CPU), copied by
fetch_prio1880.sh as raw bytes.

"nv" is a line-by-line torch transcription of NVIDIA's Triton kernels (NVlabs/Sana branch sol-engine, commit
b4f23614124d, folder models/minimax_h3; they need CUDA and were read, not run):
  Sol-H3/h3_runtime/third_party/sol_attn/preprocess.py  _reduce_kv_kernel (:102-134; its kc buffer is bf16, :348-352),
  _reduce_kc_stats_kernel (:142-182), _diag_threshold_kernel (:190-241)
  Sol-H3/h3_runtime/sparse_attention.py _build_bsa_metadata (:740-835, the score einsum and the sink range)
  Sol-H3/h3_runtime/bsa_metadata.py _route_and_compact_kernel (:82-89, the OR of hit, band and sink)
"us" is our golden: torch_reference of models/tt_dit/tests/models/minimax_h3/test_sol_prepass_minimax_h3.py:48-74
with build_constants of models/tt_dit/models/transformers/minimax_h3/sol_prepass.py:108-180 at origin/ltx-rt
bd5ff4ccf50e (band 1, force_first_block, dense_prefix_queries). The device kernel is tested against this golden;
this script runs no device code.

The key-centroid statistics (mean and variance over all 512 blocks) are estimated from the sample: the 8 prefix
blocks and the ragged last block count once each, the sampled video blocks stand for the 503 video blocks.
"""
import json
import math
import os
import sys

import torch

N, BLOCK, NB, H, D = 32712, 64, 512, 56, 128
SINK_TOKENS = 456  # text 100 + audio 356
SHARD_BLOCKS = 64  # 8 shards of 4096 rows
LOG2E = 1.4426950408889634
VAR_EPS = 1.0e-6
SCALE = D**-0.5
L2S = SCALE * LOG2E
SINK_LAST = math.ceil(SINK_TOKENS / BLOCK)  # 8: blocks 0..7 hold a prefix token


def load(folder, name, b):
    data = open(os.path.join(folder, name, f"b{b}.bin"), "rb").read()
    rows = min(BLOCK, N - b * BLOCK)
    assert len(data) == rows * H * D * 2, (name, b, len(data))
    x = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).view(rows, H, D).float()
    assert torch.isfinite(x).all() and x.abs().max() < 1.0e3, (name, b)
    return x


def stats(kc, w):
    mean = (kc * w[:, None, None]).sum(0) / NB
    var = ((kc * kc * w[:, None, None]).sum(0) / NB - mean * mean).clamp(min=0)
    return mean, var


def threshold(q_bar, mean, var, tau):
    m = (q_bar * mean[None]).sum(-1) * L2S
    v = (q_bar * q_bar * var[None]).sum(-1) * L2S * L2S
    return m + tau * torch.sqrt(v.clamp(min=0) + VAR_EPS)  # [blocks, heads]


def scores(q_bar, kc):
    return torch.einsum("qhd,khd->qkh", q_bar, kc) * L2S


def pct(x):
    return round(100.0 * float(x), 4)


def main():
    folder = sys.argv[1]
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    blocks = [
        b
        for b in range(NB)
        if all(os.path.isfile(os.path.join(folder, n, f"b{b}.bin")) for n in ("kr", "qr"))
    ]
    assert all(b in blocks for b in range(SINK_LAST)), "prefix blocks missing"
    idx = torch.tensor(blocks)
    q_bar = torch.stack([load(folder, "qr", b).mean(0) for b in blocks])  # fp32 centroid, own length
    kc32 = torch.stack([load(folder, "kr", b).mean(0) for b in blocks])
    kc16 = kc32.to(torch.bfloat16).float()  # NVIDIA stores kc as bf16

    video = (idx >= SINK_LAST) & (idx < NB - 1)
    n_video = int(video.sum())
    has_last = (NB - 1) in blocks
    w = torch.ones(len(blocks))
    w[video] = (NB - SINK_LAST - (1 if has_last else 0)) / n_video

    tn = load(folder, "qr", 12).norm(dim=-1)  # layout check: a normed q has one norm on every token and head
    qb, kb = idx[:, None], idx[None, :]
    band = (qb - kb).abs() <= 1
    sink_k = (kb < SINK_LAST).expand(len(blocks), -1)
    sink_q = (qb < SINK_LAST).expand(-1, len(blocks))
    force_k = (kb % SHARD_BLOCKS == 0).expand(len(blocks), -1)
    full_k = (kb != NB - 1).expand(len(blocks), -1)
    # pairs the threshold alone decides in both routes: video query, key outside band, sink, forced and ragged
    free = video[:, None] & video[None, :] & ~band & ~force_k
    out = {
        "blocks_sampled": len(blocks),
        "video_blocks_sampled": n_video,
        "ragged_block_sampled": has_last,
        "forced_key_blocks_sampled": [b for b in blocks if b % SHARD_BLOCKS == 0 and b >= SINK_LAST],
        "pairs": len(blocks) ** 2 * H,
        "free_pairs": int(free.sum()) * H,
        "weights": {"prefix": 1.0, "video": round(float(w[video][0]), 3)},
        "centroid_norm_mean_q_k": [round(float(q_bar.norm(dim=-1).mean()), 3), round(float(kc32.norm(dim=-1).mean()), 3)],
        "token_norm_mean_std_q_block_12": [round(float(x), 4) for x in (tn.mean(), tn.std())],
        "taus": {},
    }

    s_nv = scores(q_bar, kc16)
    s_us = scores(q_bar, kc32)
    st_nv = stats(kc16, w)
    st_us = stats(kc32, w)
    # two halves of the video sample, for how much the sampled statistics move the hits
    vid_pos = torch.nonzero(video).flatten()
    halves = []
    for h in (0, 1):
        wh = torch.ones(len(blocks))
        wh[video] = 0.0
        sel = vid_pos[h::2]
        wh[sel] = (NB - SINK_LAST - (1 if has_last else 0)) / len(sel)
        halves.append(stats(kc16, wh))

    for tau in (1.25, 1.0):
        thr_nv = threshold(q_bar, *st_nv, tau)
        thr_us = threshold(q_bar, *st_us, tau)
        hit_nv = s_nv > thr_nv[:, None, :]
        hit_us = s_us > thr_us[:, None, :]
        hit_nv32 = s_us > threshold(q_bar, *st_us, tau)[:, None, :]  # nv formulas with fp32 kc: must equal ours
        t = {}
        f3 = free[:, :, None].expand_as(hit_nv)
        a, b = hit_nv[f3], hit_us[f3]
        t["free_hit_rate_nv"] = pct(a.float().mean())
        t["free_hit_rate_us"] = pct(b.float().mean())
        t["free_hit_agree"] = pct((a == b).float().mean())
        t["free_hit_differ_pairs"] = int((a != b).sum())
        t["free_hit_union_both"] = pct((a & b).sum() / max(int((a | b).sum()), 1))
        t["all_hit_agree"] = pct((hit_nv == hit_us).float().mean())
        t["all_hit_differ_pairs"] = int((hit_nv != hit_us).sum())
        t["nv_formula_fp32_kc_equals_ours"] = bool((hit_nv32 == hit_us).all())
        # by head: hit rate on the free pairs
        per_head = torch.stack([hit_nv[:, :, h][free].float().mean() for h in range(H)])
        t["free_hit_rate_nv_heads_min_med_max"] = [pct(per_head.min()), pct(per_head.median()), pct(per_head.max())]
        # by query block
        per_q = torch.stack(
            [hit_nv[i][free[i]].float().mean() for i in range(len(blocks)) if bool(video[i]) and free[i].any()]
        )
        t["free_hit_rate_nv_queryblocks_min_med_max"] = [pct(per_q.min()), pct(per_q.median()), pct(per_q.max())]
        # hit rate by distance of key block from query block (video query, free pairs)
        dist = (qb - kb).abs()
        t["free_hit_rate_nv_by_distance"] = {
            name: pct(hit_nv[(free & (dist >= lo) & (dist < hi))[:, :, None].expand_as(hit_nv)].float().mean())
            for name, lo, hi in (("2-8", 2, 9), ("9-40", 9, 41), ("41-160", 41, 161), ("161+", 161, NB))
            if bool((free & (dist >= lo) & (dist < hi)).any())
        }
        # sampled statistics: hits under the two half-sample statistics
        hh = [s_nv > threshold(q_bar, *st, tau)[:, None, :] for st in halves]
        t["free_hit_rate_nv_half_samples"] = [pct(x[f3].float().mean()) for x in hh]
        t["free_hit_flip_between_halves"] = pct((hh[0][f3] != hh[1][f3]).float().mean())

        # final masks
        sel_nv = hit_nv | (band | sink_k | sink_q)[:, :, None]
        band_us = band | sink_q  # dense_prefix_queries: a prefix query block keeps every valid key block
        sel_us = (hit_us | (band_us | sink_k | force_k)[:, :, None]) & full_k[:, :, None]
        t["mask_agree_sampled_pairs"] = pct((sel_nv == sel_us).float().mean())
        only_us = sel_us & ~sel_nv
        only_nv = sel_nv & ~sel_us
        t["mask_only_ours_pairs"] = int(only_us.sum())
        t["mask_only_ours_at_forced_key"] = int((only_us & force_k[:, :, None]).sum())
        t["mask_only_nv_pairs"] = int(only_nv.sum())
        t["mask_only_nv_at_ragged_key"] = int((only_nv & ~full_k[:, :, None]).sum())
        # one interior video query block, all 512 key blocks: the policy part is exact, the hits are estimated
        vq = video[:, None].expand(-1, len(blocks))
        forced_keys = vq & force_k & ~sink_k & ~band
        r_force = float(hit_nv[forced_keys[:, :, None].expand_as(hit_nv)].float().mean()) if forced_keys.any() else None
        ragged_keys = vq & ~full_k & ~band
        r_last = float(hit_nv[ragged_keys[:, :, None].expand_as(hit_nv)].float().mean()) if ragged_keys.any() else None
        r_nv, r_us = float(a.float().mean()), float(b.float().mean())
        n_policy = 3 + SINK_LAST  # band 3 + sink key blocks 0..7
        n_force = NB // SHARD_BLOCKS - 1  # shard starts 64..448
        n_free = NB - n_policy - n_force - 1
        t["hit_rate_nv_at_forced_keys"] = None if r_force is None else pct(r_force)
        t["hit_rate_nv_at_ragged_key"] = None if r_last is None else pct(r_last)
        kept_nv = n_policy + n_force * (r_force or 0.0) + (r_last or 0.0) + n_free * r_nv
        kept_us = n_policy + n_force + n_free * r_us
        t["video_query_exact_key_blocks_of_512"] = {"nv": round(kept_nv, 1), "us": round(kept_us, 1)}
        t["video_query_exact_share"] = {"nv": pct(kept_nv / NB), "us": pct(kept_us / NB)}
        t["prefix_query_exact_key_blocks_of_512"] = {"nv": NB, "us": NB - 1}
        # whole 512 x 512 grid, per head: pairs only one route keeps (hits taken as equal)
        n_vq = NB - SINK_LAST  # video query blocks 8..511
        only_us_grid = n_force * (n_vq - 3) * (1.0 - (r_force or 0.0))
        only_nv_grid = SINK_LAST + 2 + (n_vq - 2) * (r_last or 0.0)
        t["grid_pairs_only_ours_forced_key"] = round(only_us_grid)
        t["grid_pairs_only_nv_ragged_key"] = round(only_nv_grid)
        t["grid_mask_agree_est"] = pct(1.0 - (only_us_grid + only_nv_grid) / (NB * NB))
        out["taus"][str(tau)] = t
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
