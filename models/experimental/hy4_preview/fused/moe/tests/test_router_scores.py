# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The router's picks with the checkpoint's router weights, form by form of its matmul (RoutedExperts(router_mm)):
does another order of the FP32 additions move a pick?

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole_galaxy.yaml> pytest <this file>
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 run_in_ktree.sh mlpt_scores_<form> <this file> -x -k "board and <form>"
    run_in_ktree.sh mlpt_scores_cmp <this file> -k compare       (host only: the forms' dumps against each other)

One chip. Inputs: the HF golden's mlp_in (the MoE's input after the norm) of layers 1 to 5, all 128 token rows of each,
rounded to BF16 as the device holds x: 640 rows, 8 per run. The expert streams are zeros (only the router matters).
Per form: scores, picks and weights against a host router on the same x (fused/moe/layout.py route_golden): rows
with the host's 8 experts, rows in the host's order, the score error, and for rows that differ the host's 8th-to-9th
margin. The dumps go to generated/hy4_preview/logs/mlpt_hist/scores_<form>.pt; ``compare`` reads them: scores bit-equal
between forms, picks and weights equal row by row. Log lines start with HY4_MLPT."""

from pathlib import Path

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe import prepare
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts
from models.experimental.hy4_preview.reference import hf_harness

E = 256
# form -> RoutedExperts options ("matmul": the program as it was)
FORMS = {
    "matmul": {},
    "hifi4": dict(router_mm="hifi4"),
    "hifi4_plain": dict(router_mm="hifi4_plain"),
    # everything of the router: the weights buffered before x, 48 K tiles a matmul call, the rows finished on the
    # router cores; and the same in the launch-argument form with the row mask (every row decoding)
    "router": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True),
    "router_launch": dict(
        router_mm="hifi4_plain", router_prefetch=144, router_rows=True, stream_rt=True, bias_rt=True, row_mask=True
    ),
    "cut2": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, router_cut2=True),
    "all": dict(router_mm="hifi4_plain", router_prefetch=144, router_rows=True, fin_count="relay", row_mask=True),
}
DUMP = Path("generated/hy4_preview/logs/mlpt_hist")
LAYERS = range(1, 6)


def build(device, form, **kw):
    op = RoutedExperts(
        device, L.tp_share(32), router=True, num_experts=E, n_plain=1, plain_id0=E, plain_terms=2, router_candidates=True,
        mode="rect", down_per_bank=4, **FORMS[form], **kw,
    )  # fmt: skip
    sh = op.share
    rows = lambda stride: 64 if MOCK else (E + 2) * stride // L.BFP4_TILE_BYTES * L.TILE
    return (
        op,
        L.to_device_stream(device, torch.zeros(rows(sh.gate_up_stride), 256)),
        L.to_device_stream(device, torch.zeros(rows(sh.down_stride), 256)),
    )


@pytest.mark.parametrize("form", list(FORMS))
def test_board(device, form):
    op, w_gu, w_dn = build(device, form)
    if MOCK:
        op.set_router(torch.eye(E, L.HIDDEN), torch.zeros(E))
        op(w_gu, w_dn)
        return
    golden = hf_harness.find_golden()
    if golden is None:
        pytest.skip(f"no golden under {hf_harness.GOLDEN_ROOT}")
    out = {}
    total = dict(rows=0, same=0, ordered=0)
    for layer in LAYERS:
        prefix = f"model.layers.{layer}.mlp.gate."
        router_w, router_b = prepare.checkpoint_tensors([prefix + "weight", prefix + "e_score_correction_bias"])
        x_all = golden["layers"][layer]["mlp_in"].float().to(torch.bfloat16).float()
        n = x_all.shape[0] // L.ROWS * L.ROWS
        op.set_router(router_w, router_b)
        scores, ids, weights = [], [], []
        for g in range(n // L.ROWS):
            op.set_x(x_all[g * L.ROWS : (g + 1) * L.ROWS])
            op(w_gu, w_dn)
            _, status = op.read_output()
            assert status[1:6] == [
                0,
                0,
                0,
                0,
                0,
            ], f"{form} L{layer} rows {8 * g}..: a core timed out: {[hex(v) for v in status[:6]]}"
            s, i, w = op.read_router()
            scores.append(s), ids.append(i.long()), weights.append(w)
        scores, ids, weights = torch.cat(scores), torch.cat(ids), torch.cat(weights)
        r_scores, r_ids, r_w = L.route_golden(x_all[:n], router_w, router_b)
        biased = r_scores + router_b.float()
        top9 = biased.topk(9, dim=-1).values
        margins = top9[:, 7] - top9[:, 8]
        same = [set(ids[r].tolist()) == set(r_ids[r].tolist()) for r in range(n)]
        ordered = sum(ids[r].tolist() == r_ids[r].tolist() for r in range(n))
        below = (top9[:, 7] - biased.gather(1, ids).min(dim=-1).values).max().item()
        err = (scores - r_scores).abs().max().item()
        total["rows"] += n
        total["same"] += sum(same)
        total["ordered"] += ordered
        logger.info(
            f"HY4_MLPT router scores {form} L{layer}: {sum(same)}/{n} rows have the host router's 8 experts ({ordered} in its "
            f"order); device scores within {err:.2e} of the host's; smallest host margin 8th-9th {margins.min().item():.2e}; "
            f"rows that differ (row: margin) {[(r, f'{margins[r].item():.1e}') for r in range(n) if not same[r]]}; the worst "
            f"device pick is {below:.2e} below the host's cut"
        )
        out[layer] = dict(
            scores=scores, ids=ids, weights=weights, r_ids=r_ids, margins=margins, same=torch.tensor(same)
        )
    logger.info(
        f"HY4_MLPT router scores {form} layers 1..5: {total['same']}/{total['rows']} rows with the host router's 8 experts, "
        f"{total['ordered']} in its order"
    )
    DUMP.mkdir(parents=True, exist_ok=True)
    torch.save(out, DUMP / f"scores_{form}.pt")


def test_compare():
    """Host only: the forms' dumps against the standard matmul's."""
    have = {form: torch.load(DUMP / f"scores_{form}.pt") for form in FORMS if (DUMP / f"scores_{form}.pt").is_file()}
    if "matmul" not in have or len(have) < 2:
        pytest.skip("needs the dumps of test_board")
    base = have["matmul"]
    for form, d in have.items():
        if form == "matmul":
            continue
        rows = bits = picks = order = weights = both_host = 0
        worst = 0.0
        moved = []
        for layer in base:
            a, b = base[layer], d[layer]
            n = a["ids"].shape[0]
            rows += n
            bits += int((a["scores"] == b["scores"]).all(dim=1).sum())
            worst = max(worst, (a["scores"] - b["scores"]).abs().max().item())
            for r in range(n):
                same_set = set(a["ids"][r].tolist()) == set(b["ids"][r].tolist())
                picks += same_set
                order += a["ids"][r].tolist() == b["ids"][r].tolist()
                weights += bool(torch.equal(a["weights"][r], b["weights"][r]))
                if not same_set:
                    moved.append((layer, r, f"{a['margins'][r].item():.1e}", bool(a["same"][r]), bool(b["same"][r])))
            both_host += int((a["same"] & b["same"]).sum())
        logger.info(
            f"HY4_MLPT router scores {form} against the standard matmul, {rows} rows of layers 1..5: scores bit-equal on "
            f"{bits} rows (largest difference {worst:.2e}); the same 8 experts on {picks}, in the same order on {order}, "
            f"the same BF16 weights on {weights}; rows where both have the host router's picks {both_host}; rows whose "
            f"picks moved (layer, row, host margin 8th-9th, matmul has the host's picks, {form} has them): {moved}"
        )
