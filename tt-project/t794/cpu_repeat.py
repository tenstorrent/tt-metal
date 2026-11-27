"""t794 step 2: the host side of the Sol pre-pass at the 243-frame shapes, run twice on the same inputs.

Covers what exists on CPU: SolGeometry, build_constants, build_route_constants and the fp32 torch mirror of the
pool + route rule (torch_reference). The pool and route kernels and the two gathers are device-only.
Prints one sha256 per tensor; run it in two processes and diff the output.
"""
import hashlib
import sys

import torch

from models.tt_dit.models.transformers.minimax_h3.sol_prepass import (
    LOG2E,
    NEG,
    VAR_EPS,
    SolGeometry,
    build_constants,
    build_route_constants,
)

H, D = 14, 128
SCALE = 0.08838834764831843
KW = dict(band=1, sink_tokens=843, force_first_block=True, scale=SCALE, dense_prefix_queries=True)


# Copied from test_sol_prepass_minimax_h3.py (its module imports need a ttnn newer than the root build).
def torch_reference(q, k, v, geo: SolGeometry, consts: dict, *, tau: float, scale: float):
    """Host fp32 mirror of the device pre-pass (diag threshold). q/k/v: [S, H, rows, D] (one shard per leading index).

    Returns block_mask [S, H, nb_pad(local Q blocks), n_blocks_pad], pooled k/v [H, nbg, D], bias [S, H, nb_pad, nbg]
    (one row per Q block), q_bar and the per-Q-block threshold.
    """
    S, H, R, D = q.shape
    log2_scale = scale * LOG2E
    pool_t = consts["pool_t"]  # [S,1,R,nbp]
    q_bar = torch.stack([q[s].float().transpose(1, 2) @ pool_t[s, 0] for s in range(S)])  # [S,H,D,nbp]
    q_bar = q_bar.transpose(2, 3)  # [S,H,nbp,D]
    kc = torch.cat(
        [(k[s].float().transpose(1, 2) @ pool_t[s, 0]).transpose(1, 2) for s in range(S)], dim=1
    )  # [H,nbg,D]
    vc = torch.cat([(v[s].float().transpose(1, 2) @ pool_t[s, 0]).transpose(1, 2) for s in range(S)], dim=1)
    nv = consts["n_valid_blocks"]
    mean = kc.sum(dim=1, keepdim=True) / nv  # [H,1,D]
    var = ((kc * kc).sum(dim=1, keepdim=True) / nv - mean * mean).clamp(min=0)
    q_raw_mean = (q_bar * mean[None]).sum(-1, keepdim=True)  # [S,H,nbp,1]
    q_var = (q_bar * q_bar * var[None]).sum(-1, keepdim=True)
    thr = q_raw_mean * log2_scale + tau * torch.sqrt(q_var * log2_scale * log2_scale + VAR_EPS)
    scores = (q_bar @ kc[None].transpose(2, 3)) * log2_scale  # [S,H,nbp,nbg]
    exact = (scores > thr).float() + consts["band"] + consts["sink_row"] + consts["force_row"]
    # Full K blocks only; padding Q rows are zero.
    block_mask = (exact > 0.5).float() * consts["full_row"] * consts["q_row"]
    bias = consts["len_bias_row"] + block_mask * NEG
    return {"block_mask": block_mask, "pooled_k": kc, "pooled_v": vc, "bias": bias, "q_bar": q_bar, "threshold": thr}


def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def once():
    geo = SolGeometry(shards=8, rows=9600, logical_n=73419)
    consts = build_constants(geo, **KW)
    route = build_route_constants(geo, **KW)
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(geo.shards, H, geo.rows, D, generator=g) for _ in range(3))
    ref = torch_reference(q, k, v, geo, consts, tau=1.0, scale=SCALE)
    out = {f"const.{n}": sha(t) for n, t in consts.items() if torch.is_tensor(t)}
    out |= {f"route.{n}": sha(t) for n, t in route.items() if torch.is_tensor(t)}
    out |= {f"ref.{n}": sha(ref[n]) for n in ("block_mask", "pooled_k", "pooled_v", "q_bar", "threshold")}
    out["density"] = f"{float(ref['block_mask'].mean()):.6f}"
    return out


a = once()
b = once()
for n in a:
    print(n, a[n], "same-in-process" if a[n] == b[n] else "DIFFERS-in-process")
sys.exit(0 if a == b else 1)
