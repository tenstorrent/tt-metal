# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Pure helpers of the P4 tier driver ``run_rows_tier_v1.py`` (window W3): numpy / torch and the pure host module ``qsa_rows`` only, so the CPU tests import this file directly.

* ``tier_plans`` / ``slot_cap``: the chunk plans of the two users of a tier cell (prompt = tier - 1 tokens, slot = tier + the engine's 128-row decode window).
* ``rows_sets``: the token set of every REAL row of a rows-path chunk (uint32: positions pass 65535 above the 64K tier; the W2 driver's uint16 would wrap).
* ``check_sets``: one pass against the CPU reference (``qsa_rows.row_set_violation``) and the plan's expected row set.  ``compare_sets``: two passes / two users row by row.
* ``out_compare``: layer-output agreement (PCC over all elements, min token-row PCC, dense / sparse split), streamed in row slices (128K x 2048 float64 is 2 GB).
"""
import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows as rw

CHUNK = 4096  # the largest of the six base chunk widths: a tier above 16384 must be a multiple of it (adapter.max_servable_context)
DECODE_WINDOW = 128  # prefill.driver.DECODE_WINDOW: slot rows = max_model_len + this
SENT = 0xFFFFFFFF


def slot_cap(tier):
    return tier + DECODE_WINDOW


def tier_plans(tier):
    """[plan of user 0, plan of user 1] covering ``tier - 1`` tokens (the longest admissible prompt): user 0 chunks at multiples of 4096; user 1 is a 1024 dense chunk, then 4096
    chunks, then a last chunk of 3071: its chunk starts (1024 + 4096 k) are ALL off user 0's grid, at every depth of the prompt (different chunk boundaries over the same tokens).
    """
    if tier % CHUNK or tier < 4 * CHUNK:
        raise ValueError(f"tier {tier}: a multiple of {CHUNK}, at least {4 * CHUNK}")
    n, m = tier - 1, tier // CHUNK
    last = n - CHUNK * (m - 1)
    return [[CHUNK] * (m - 1) + [last], [1024] + [CHUNK] * (m - 1) + [n - 1024 - CHUNK * (m - 1)]]


def expected_rows(plan):
    """Positions of the rows that run the sparse regime (the chunk ends beyond the dense regime): the rows a rows-path pass must record, each once."""
    out, p0 = [], 0
    for t_ in plan:
        if p0 + t_ > rw.DENSE_CTX:
            out += range(p0, p0 + t_)
        p0 += t_
    return out


def rows_sets(u, p0, t_, cap, blocks):
    """{(user, position): sorted uint32 token positions} of the REAL rows of one rows-path chunk, from the index rows every block handed to sparse_sdpa (static slab: row = user * cap + position)."""
    out = {}
    for blk, idx in blocks:
        ix = idx[0, 0].to(torch.int64) & SENT
        for i in range(min(blk.n, t_ - blk.a)):  # real rows only: the padded rows of the last chunk have no counterpart
            r_ = ix[i][ix[i] != SENT] - u * cap
            out[u, p0 + blk.a + i] = np.sort(r_.numpy()).astype(np.uint32)
    return out


def check_sets(plan, u, sets):
    """One pass of one user against the plan and the CPU reference: no missing / extra row, ``row_set_violation`` empty for every recorded row."""
    exp = expected_rows(plan)
    have = {p for (uu, p) in sets if uu == u}
    bad = []
    for p in exp:
        if p in have:
            why = rw.row_set_violation(p, sets[u, p])
            if why:
                bad.append((p, why))
    sparse = [sets[u, p].size for p in exp if p in have and p >= rw.DENSE_ROWS]
    return dict(
        user=u,
        n_expected=len(exp),
        n_recorded=len(have),
        missing=len(set(exp) - have),
        extra=len(have - set(exp)),
        ref_bad=len(bad),
        ref_first_bad=f"{bad[0][0]}: {bad[0][1]}" if bad else None,
        mean_selected_sparse=round(float(np.mean(sparse)), 3) if sparse else None,
    )


def compare_sets(plan_a, ua, sa, plan_b, ub, sb):
    """Row-by-row comparison of two recordings over the positions both plans expect: exactness and Jaccard, plus the rows one side lacks."""
    ea, eb = set(expected_rows(plan_a)), set(expected_rows(plan_b))
    ka, kb = {p for (uu, p) in sa if uu == ua}, {p for (uu, p) in sb if uu == ub}
    pos = sorted(p for p in ea & eb)
    common = [p for p in pos if p in ka and p in kb]
    jac, dense = [], []
    for p in common:
        x, y = sa[ua, p], sb[ub, p]
        if np.array_equal(x, y):
            jac.append(1.0)
        else:
            i = np.intersect1d(x, y).size
            jac.append(i / max(1, x.size + y.size - i))
        dense.append(p < rw.DENSE_ROWS)
    jac, dense = np.array(jac, dtype=np.float64), np.array(dense, dtype=bool)
    ex = lambda m: round(float((jac[m] == 1.0).mean()), 6) if m.any() else None  # noqa: E731
    return dict(
        n_positions=len(pos),
        n_common=len(common),
        missing_a=len(set(pos) - ka),
        missing_b=len(set(pos) - kb),
        n_dense=int(dense.sum()),
        n_sparse=int((~dense).sum()),
        exact_frac_all=round(float((jac == 1.0).mean()), 6) if jac.size else None,
        exact_frac_sparse=ex(~dense),
        exact_frac_dense=ex(dense),
        mean_jaccard=round(float(jac.mean()), 6) if jac.size else None,
        min_jaccard=round(float(jac.min()), 6) if jac.size else None,
    )


def pcc(a, b, step=8192):
    """Pearson correlation over all elements (float64 sums over row slices of dim 0); equal constants give 1.0."""
    n = sx = sy = sxx = syy = sxy = 0.0
    for i in range(0, a.shape[0], step):
        x, y = a[i : i + step].double().reshape(-1), b[i : i + step].double().reshape(-1)
        n += x.numel()
        sx, sy = sx + float(x.sum()), sy + float(y.sum())
        sxx, syy, sxy = sxx + float((x * x).sum()), syy + float((y * y).sum()), sxy + float((x * y).sum())
    vx, vy, cv = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2, sxy / n - sx * sy / n / n
    if vx <= 0 or vy <= 0:
        return 1.0 if vx <= 0 and vy <= 0 and abs(sx - sy) < 1e-12 * max(1.0, abs(sx)) else 0.0
    return cv / (vx * vy) ** 0.5


def row_pcc(x, y):
    """PCC of every row (last dim) of two [rows, H] tensors; a constant row pair scores 1 when equal."""
    x, y = x.double() - x.double().mean(-1, keepdim=True), y.double() - y.double().mean(-1, keepdim=True)
    den = x.norm(dim=-1) * y.norm(dim=-1)
    return torch.where(den > 0, (x * y).sum(-1) / den.clamp_min(1e-30), (x == y).all(-1).double())


def out_compare(a, b, step=8192):
    """Agreement of two layer outputs [rows, ..., H] (dim 0 = token position): PCC over all elements, the worst token row, the dense / sparse row split, bit-equal fraction."""
    worst, eq = 1.0, 0.0
    for i in range(0, a.shape[0], step):
        x, y = a[i : i + step], b[i : i + step]
        worst = min(worst, float(row_pcc(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])).min()))
        eq += float((x == y).float().sum())
    d = rw.DENSE_ROWS
    return dict(
        pcc_all=round(pcc(a, b), 7),
        min_token_row_pcc=round(worst, 6),
        pcc_dense_rows=round(pcc(a[:d], b[:d]), 7),
        pcc_sparse_rows=round(pcc(a[d:], b[d:]), 7) if a.shape[0] > d else None,
        max_abs=max(float((a[i : i + step] - b[i : i + step]).abs().max()) for i in range(0, a.shape[0], step)),
        bit_equal=round(eq / a.numel(), 6),
        nan=bool(torch.isnan(a).any() or torch.isnan(b).any()),
    )
