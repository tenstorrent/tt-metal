#!/usr/bin/env python3
"""Task 1880: the rows table (markdown) from route_cmp1880.py's JSON, plus the D / P / S call counts.

usage: compose1880.py <rows1880.json>
"""
import json
import sys

# original block ids of 50 that NVIDIA's schedule keeps dense, and the blocks each Flash partition drops
NV_DENSE_BLOCKS = (0, 1, 48, 49)
PARTITIONS = {"fl2va_bf16 (text, first + last)": (6, 21, 22), "ref2va_bf16 (references; first + last + voice)": (9,)}


def calls(dropped, forwards, dense_forwards):
    kept = [b for b in range(50) if b not in dropped]
    edge = [kept.index(b) for b in NV_DENSE_BLOCKS]
    n, e = len(kept), len(edge)
    sparse_fw = forwards - dense_forwards
    return {
        "kept": n,
        "edge_kept_ids": edge,
        "calls": forwards * n,
        "S_dense": dense_forwards * n + sparse_fw * e,
        "S_sparse": sparse_fw * (n - e),
        "classes": {
            "dense forwards, edge blocks": dense_forwards * e,
            "dense forwards, interior blocks": dense_forwards * (n - e),
            "sparse forwards, edge blocks": sparse_fw * e,
            "sparse forwards, interior blocks": sparse_fw * (n - e),
        },
    }


def main():
    d = json.load(open(sys.argv[1]))
    print(
        f"Sample: {d['blocks_sampled']} of 512 blocks ({d['video_blocks_sampled']} video, 8 prefix, "
        f"{'the short last block' if d['ragged_block_sampled'] else 'no last block'}), 56 heads; "
        f"{d['free_pairs']:,} (query block, key block, head) triples that the threshold alone decides, "
        f"{d['pairs']:,} in all.\n"
    )
    print("| row | tau 1.25 (NVIDIA's Flash preset) | tau 1.0 (our default) |")
    print("| --- | --- | --- |")
    a, b = d["taus"]["1.25"], d["taus"]["1.0"]

    def row(name, f):
        print(f"| {name} | {f(a)} | {f(b)} |")

    row("threshold hits, NVIDIA's formulas (bf16 key centroids)", lambda t: f"{t['free_hit_rate_nv']:.2f} %")
    row("threshold hits, ours (fp32 golden)", lambda t: f"{t['free_hit_rate_us']:.2f} %")
    row(
        "same choice, pairs the threshold alone decides",
        lambda t: f"{t['free_hit_agree']:.3f} % ({t['free_hit_differ_pairs']} differ)",
    )
    row("overlap of the two hit sets (both / either)", lambda t: f"{t['free_hit_union_both']:.2f} %")
    row(
        "same choice, all sampled pairs",
        lambda t: f"{t['all_hit_agree']:.3f} % ({t['all_hit_differ_pairs']} differ)",
    )
    row(
        "with fp32 key centroids in NVIDIA's formulas (they read the same as ours, so this is equal by construction, "
        "not an independent test)",
        lambda t: "equal on every pair" if t["nv_formula_fp32_kc_equals_ours"] else "NO",
    )
    row("hits by head: min / median / max", lambda t: " / ".join(f"{x:.1f}" for x in t["free_hit_rate_nv_heads_min_med_max"]) + " %")
    row(
        "hits by query block: min / median / max",
        lambda t: " / ".join(f"{x:.1f}" for x in t["free_hit_rate_nv_queryblocks_min_med_max"]) + " %",
    )
    row(
        "hits by key distance in blocks (2-8 / 9-40 / 41-160 / 161+)",
        lambda t: " / ".join(f"{x:.1f}" for x in t["free_hit_rate_nv_by_distance"].values()) + " %",
    )
    row(
        "hits under the statistics of each half of the sample; pairs that flip",
        lambda t: f"{t['free_hit_rate_nv_half_samples'][0]:.2f} / {t['free_hit_rate_nv_half_samples'][1]:.2f} %; "
        f"{t['free_hit_flip_between_halves']:.2f} %",
    )
    row(
        f"final mask, same on the sampled pairs (the sample holds {len(d.get('forced_key_blocks_sampled', []))} of our 7 "
        "forced key blocks and block 511 on purpose: not the grid's share, that is the last row)",
        lambda t: f"{t['mask_agree_sampled_pairs']:.2f} % (only ours {t['mask_only_ours_pairs']}, of them "
        f"{t['mask_only_ours_at_forced_key']} at a shard-start key; only NVIDIA {t['mask_only_nv_pairs']}, of them "
        f"{t['mask_only_nv_at_ragged_key']} at key block 511)",
    )
    row(
        "threshold hit rate at our forced key blocks / at key block 511",
        lambda t: "n/a" if t["hit_rate_nv_at_forced_keys"] is None else
        f"{t['hit_rate_nv_at_forced_keys']:.1f} % / {t['hit_rate_nv_at_ragged_key']:.1f} %",
    )
    row(
        "a video query block keeps, of 512 key blocks: NVIDIA / ours",
        lambda t: f"{t['video_query_exact_key_blocks_of_512']['nv']} / {t['video_query_exact_key_blocks_of_512']['us']} "
        f"({t['video_query_exact_share']['nv']:.1f} / {t['video_query_exact_share']['us']:.1f} %)",
    )
    row(
        "a prefix query block keeps: NVIDIA / ours",
        lambda t: f"{t['prefix_query_exact_key_blocks_of_512']['nv']} / {t['prefix_query_exact_key_blocks_of_512']['us']}",
    )
    row(
        "whole 512 x 512 grid a head, threshold hits taken as equal: kept only by ours / only by NVIDIA; same",
        lambda t: f"{t['grid_pairs_only_ours_forced_key']} / {t['grid_pairs_only_nv_ragged_key']}; "
        f"{t['grid_mask_agree_est']:.2f} %",
    )
    print()
    for name, dropped in PARTITIONS.items():
        for label, fw, dense_fw in (("6 forwards, NVIDIA's schedule (2 dense)", 6, 2), ("4 forwards, 1-2 dense", 4, 2)):
            c = calls(dropped, fw, dense_fw)
            print(
                f"{name}, {label}: {c['kept']} kept blocks, NVIDIA's dense blocks 0, 1, 48, 49 are kept ids "
                f"{c['edge_kept_ids']}; {c['calls']} block calls: D {c['calls']} dense; P {c['calls']} sparse; "
                f"S {c['S_dense']} dense + {c['S_sparse']} sparse; classes {c['classes']}"
            )


if __name__ == "__main__":
    main()
