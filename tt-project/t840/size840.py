# size840.py <mask dir> <out json> [<name substring>...]
# Task #840 step 3, CPU only. Reads #764 Sol mask dumps (bool [S shards, 14 heads of TP rank 0, nb Q blocks, S * nb K
# blocks], 64-token blocks) and sizes, per mask:
#  (a) a sparse ring: the K / V the ring would not have to move if a block no query keeps were not sent, at four skip
#      sizes, counted per receiving chip (no relay) and per link crossing (a slice is relayed chip to chip: a block
#      still crosses a link when any chip further along keeps it);
#  (b) a head-parallel layout: the K blocks of a head no query of the whole sequence keeps (what the exchange could
#      leave out), and the bytes of the two exchanges against today's ring traffic.
# Ring order as kernels/ring_id_sequencer.hpp streams it: own, then the neighbours outward in both directions; a
# slice goes 4 hops one way and 3 the other (ccl get_forward_backward_configuration, Ring, size 8).
import glob
import json
import os
import sys

import numpy as np

BLOCK, D, TP = 64, 128, 4
ROWS, LOGICAL_N = 9600, 73419  # 10 s: padded rows a shard, real tokens of the sequence
BF8, BF16 = 1088, 2048  # bytes of a tile
PIECE = 4  # blocks of a 256-token K / V piece


def reach(s, S):
    """(forward, backward) hops of shard s's slice: 4 and 3, swapped on even ranks."""
    f = (S - 1 + 1) // 2
    b = S - 1 - f
    return (b, f) if s % 2 == 0 else (f, b)


def grains(need):
    """need [..., heads, nb] bool -> {grain: needed share counted in blocks sent}, a unit is sent whole when any of
    its blocks is needed."""
    h, nb = need.shape[-2:]
    pad = (-nb) % PIECE
    p = np.pad(need, [(0, 0)] * (need.ndim - 1) + [(0, pad)])
    piece = p.reshape(*need.shape[:-1], -1, PIECE).any(-1)
    sizes = np.full(piece.shape[-1], PIECE)
    if pad:
        sizes[-1] = PIECE - pad
    return {
        "block": float(need.mean()),
        "piece": float((piece * sizes).sum() / need.size),
        "head_shard": float(need.any(-1).mean()),
        "shard": float(need.any((-1, -2)).mean()),
    }


def one(path):
    m = np.load(path)["mask"].astype(bool)
    S, H, nb, _ = m.shape
    m5 = m.reshape(S, H, nb, S, nb)  # receiving shard, head, Q block, source shard, K block
    start = (np.arange(S)[:, None] * ROWS + np.arange(nb)[None, :] * BLOCK)
    real = start < LOGICAL_N  # [S, nb] blocks holding real tokens
    q_real, k_real = real.sum(), real.sum()
    out = {"file": os.path.basename(path), "shape": list(m.shape)}
    out["density"] = float(m5.sum() / (H * q_real * k_real))
    need = m5.any(2)  # [r, h, s, b]: some Q block of head h on chip r keeps block b of shard s
    remote = ~np.eye(S, dtype=bool)
    # kept share by ring distance of the source shard (0 = own)
    dist = np.minimum((np.arange(S)[None, :] - np.arange(S)[:, None]) % S, (np.arange(S)[:, None] - np.arange(S)[None, :]) % S)
    pairs = m5.sum((1, 2, 4))  # [r, s]
    out["kept_by_distance"] = [float(pairs[dist == d].sum() / m5.sum()) for d in range(S // 2 + 1)]
    out["density_by_distance"] = [
        float(pairs[dist == d].sum() / (H * sum(real[r].sum() * real[s].sum() for r in range(S) for s in range(S) if dist[r, s] == d)))
        for d in range(S // 2 + 1)
    ]
    out["kept_pairs_per_shard"] = [int(x) for x in m5.sum((1, 2, 3, 4))]
    # per receiving chip, no relay: the remote blocks it keeps, of all it is sent today (150 a shard and head)
    rec = {}
    for r in range(S):
        rec[r] = grains(need[r][:, remote[r]].transpose(1, 0, 2))  # [7 shards, heads, nb]
    out["recv_needed"] = {g: float(np.mean([rec[r][g] for r in range(S)])) for g in rec[0]}
    out["recv_needed_min_max_block"] = [min(rec[r]["block"] for r in range(S)), max(rec[r]["block"] for r in range(S))]
    out["padding_share_of_sent"] = float(1 - real.mean())
    out["recv_needed_of_real_block"] = float(
        np.mean([need[r][:, remote[r]].transpose(1, 0, 2)[np.broadcast_to(real[remote[r]][:, None, :], (S - 1, H, nb))].mean() for r in range(S)])
    )
    # per link crossing, with relay
    tot = 0
    acc = {"block": 0.0, "piece": 0.0, "head_shard": 0.0, "shard": 0.0}
    through = 0.0
    last_hop_only = 0.0
    for s in range(S):
        f, b = reach(s, S)
        for sign, hops in ((1, f), (-1, b)):
            for j in range(1, hops + 1):
                here = need[(s + sign * j) % S, :, s, :]
                u = np.zeros_like(here)
                for jj in range(j, hops + 1):
                    u |= need[(s + sign * jj) % S, :, s, :]
                g = grains(u)
                for k in acc:
                    acc[k] += g[k]
                through += float((u & ~here).mean())
                tot += 1
    out["cross_needed"] = {k: v / tot for k, v in acc.items()}
    out["cross_pass_through_only"] = through / tot
    out["crossings"] = tot
    # head-parallel: K blocks of a head no Q block of the whole sequence keeps
    whole = m5.any((0, 2))  # [h, s, b]
    out["head_blocks_unused_of_real"] = float(1 - whole[:, real].mean())
    # per head: Q-side balance, kept pairs a head (the work a chip holding whole heads would get)
    per_head = m5.sum((0, 2, 3, 4)).astype(float)
    out["kept_per_head_rel"] = [float(x) for x in per_head / per_head.mean()]
    out["kept_per_shard_rel"] = [float(x) for x in m5.sum((1, 2, 3, 4)) / m5.sum() * S]
    return out


def bytes_table(S=8, heads=14, rows=ROWS):
    """Bytes a call moves today (ring) and with the two exchanges, one TP row of S chips (the 4 rows are alike)."""
    tiles = heads * (rows // 32) * (D // 32)  # tiles of one tensor on one chip
    kv = 2 * tiles * BF8  # K and V of one chip (LoFi block float)
    q = tiles * BF16
    o = tiles * BF16
    crossings = S * (S - 1)  # every slice crosses 7 links (4 one way, 3 the other)
    ring = {"per_chip_received": (S - 1) * kv, "per_row_link_bytes": crossings * kv,
            "busiest_link_dir": 4 * kv, "slice": kv}
    # exchange: chip i sends chip j 1/S of its Q, K and V; shortest way round the ring (distance 4 split both ways)
    d_sum = sum(min(d, S - d) for d in range(1, S))  # hops summed over the 7 targets of one chip
    per_link_pairs = d_sum / 2  # ordered pairs crossing one link in one direction
    inb = (q + kv) / S
    ex = {"in_per_chip_sent": (S - 1) * inb, "out_per_chip_sent": (S - 1) * o / S,
          "in_link_bytes_row": S * d_sum * inb, "out_link_bytes_row": S * d_sum * o / S,
          "in_busiest_link_dir": per_link_pairs * inb, "out_busiest_link_dir": per_link_pairs * o / S}
    heads_chip = heads / S
    full_rows = S * rows
    fit = {"heads_per_chip": heads_chip, "chips_with_2_heads": heads - S, "chips_with_1_head": 2 * S - heads,
           "kv_bytes_one_head": 2 * (full_rows // 32) * (D // 32) * BF8,
           "q_bytes_one_head": (full_rows // 32) * (D // 32) * BF16}
    return {"ring": ring, "exchange": ex, "fit": fit, "tiles_one_tensor_one_chip": tiles}


if __name__ == "__main__":
    mdir, dest, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
    res = []
    for p in sorted(glob.glob(os.path.join(mdir, "mask_sol_*.npz"))):
        name = os.path.basename(p)
        if subs and not any(s in name for s in subs):
            continue
        r = one(p)
        res.append(r)
        c, n = r["cross_needed"], r["recv_needed"]
        print(f"{name:38s} dens {r['density']:.4f} recv needed blk {n['block']:.4f} (real {r['recv_needed_of_real_block']:.4f}) "
              f"piece {n['piece']:.4f} head {n['head_shard']:.3f} shard {n['shard']:.3f} | cross blk {c['block']:.4f} piece "
              f"{c['piece']:.4f} head {c['head_shard']:.3f} shard {c['shard']:.3f} thru {r['cross_pass_through_only']:.4f} | "
              f"head unused {r['head_blocks_unused_of_real']:.4f} | dist "
              + " ".join(f"{x:.3f}" for x in r["density_by_distance"]), flush=True)
    b6, b10 = bytes_table(rows=6144), bytes_table(rows=9600)
    json.dump({"masks": res, "bytes_10s": b10, "bytes_6s": b6}, open(dest, "w"), indent=1)
    for tag, b in (("6 s", b6), ("10 s", b10)):
        print(tag, json.dumps({k: {kk: round(vv / 1e6, 3) if vv > 1e4 else vv for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in b.items()}))
