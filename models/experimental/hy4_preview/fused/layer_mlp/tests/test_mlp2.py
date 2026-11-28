# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP half (expert layout "tp8g4", arena, "p02": test_g50.py's build) at the pass shapes of the serving engine,
for the switches of goal50/mlp2 (option sets of test_g50.OPTIONS: "default" the half as it is, "early" = plain_early).

    pytest <this file> -k cases                                   (host only: the cases and how often each class occurs)
    pytest <this file> -x -k "latency and plain"                  (the option sets of HY4_MLP2_SETS in one job)
    pytest <this file> -x -k "latency and stamps"

Cases: recorded router picks (HF's, every position of three texts, 77 MoE layers: HY4_TP8_PICKS) laid out as a pass:
a conversation's block of w rows is w consecutive positions of one text, single rows are different texts in turn.
Positions of the texts' SECOND halves only (goal50/mlp2/popular.py counts the picks of the first halves for the guesses
of pre_slots: HY4_MLP2_PRE_TABLE). A case's guesses are those of the MoE layer its picks were recorded at.
Per shape two cases with the median union and the median busiest group of 4,000 sampled passes: "x" where the shared
expert's group (3, with its plain slot of two entries) is not what the busiest group's count comes from, and "s"
where it is by the full two entries; the log gives how often each class occurs. Rows that do not decode are masked.
    8x1   8 rows, 8 conversations          1x4   one conversation's block of 4 rows          1x2   a block of 2 rows
and "rec": test_g50's case of record (the union of 48 with groups [14, 11, 15, 8]).
Log lines start with HY4_MLP2."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.layer_mlp.program import is_mock, pre_guesses
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_g50 as g
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_mlp_latency as lat
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_split as ts
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import galaxy
from models.experimental.hy4_preview.fused.moe import layout as L

SHAPES = {"8x1": (1,) * 8, "1x4": (4,), "1x2": (2,)}
SETS = [s for s in os.environ.get("HY4_MLP2_SETS", "default,early").split(",") if s]
SAMPLES = 4000
SHARED_GROUP, PLAIN_ENTRIES = 3, 2


def shape_cases(samples=SAMPLES, seed=0):
    """{name: (picks [rows][8], decoding rows, note)} and {shape: {class: share of the samples}}."""
    d = torch.load(ts.PICKS)
    names = list(d)
    picks = {k: d[k]["picks"].long() for k in names}  # [S, layers, 8]
    gen = torch.Generator().manual_seed(seed)
    rnd = lambda lo, hi: int(torch.randint(lo, hi, (1,), generator=gen))
    out, shares = {}, {}
    for shape, widths in SHAPES.items():
        found = []
        for _ in range(samples):
            layer = rnd(0, picks[names[0]].shape[1])
            rows, used = [], {}
            for i, w in enumerate(widths):
                t = names[(i + rnd(0, len(names))) % len(names)] if len(widths) < len(names) else names[i % len(names)]
                p = rnd(picks[t].shape[0] // 2, picks[t].shape[0] - w)
                while any(abs(p - q) < 64 for q in used.get(t, [])):
                    p = rnd(picks[t].shape[0] // 2, picks[t].shape[0] - w)
                used.setdefault(t, []).append(p)
                rows += picks[t][p : p + w, layer].tolist()
            c = ts.group_counts(rows)
            routed = max(c)
            today = max(max(c[g_] for g_ in range(4) if g_ != SHARED_GROUP), c[SHARED_GROUP] + PLAIN_ENTRIES)
            found.append((len({e for r in rows for e in r}), today, today - routed, rows, c, layer + 1))
        med = lambda v: sorted(v)[len(v) // 2]
        u_med, b_med = med([f[0] for f in found]), med([f[1] for f in found])
        shares[shape] = {k: sum(1 for f in found if f[2] == k) / len(found) for k in (0, 1, 2)}
        for cls, name in ((0, "x"), (PLAIN_ENTRIES, "s")):
            best = min(
                (f for f in found if f[2] == cls), key=lambda f: (abs(f[1] - b_med), abs(f[0] - u_med))
            )
            out[f"{shape} {name}"] = (
                best[3],
                len(best[3]),
                f"union {best[0]} groups {best[4]} busiest with the shared expert {best[1]} (median of the shape: "
                f"union {u_med}, busiest {b_med}); layer {best[5]}",
                best[5],
            )
    rec, groups, where, _ = ts.recorded_cases()[g.UNION]
    layer = int(where[0][2]) + 1
    out["rec"] = (
        rec, 8, f"union {len({e for r in rec for e in r})} groups {ts.group_counts(rec)} (test_g50's case); layer {layer}", layer,
    )  # fmt: skip
    return out, shares


def hits(rows, layer, n, n_plain_group=SHARED_GROUP):
    """per group: how many of a pass's picked experts are among the layer's first guesses (n early slots a chip, one
    of them the plain slot on the shared expert's group), and the guesses."""
    table = pre_guesses(layer, 4)
    union = {int(e) for r in rows for e in r}
    out = []
    for grp in range(4):
        k = n - (1 if grp == n_plain_group else 0)
        ids = list(range(k)) if table is None else table[grp][:k]
        out.append(sum(1 for i in ids if 64 * grp + i in union))
    return out


def test_cases():
    cases, shares = shape_cases()
    for name, (rows, decoding, note, layer) in cases.items():
        logger.info(
            f"HY4_MLP2 case {name}: {decoding} rows decode; {note}; guesses picked, by group, with 4 / 6 early slots "
            f"a chip: {hits(rows, layer, 4)} / {hits(rows, layer, 6)}"
        )
    for shape, s in shares.items():
        logger.info(
            f"HY4_MLP2 shape {shape}: of {SAMPLES} sampled passes the shared expert's two entries add 0 / 1 / 2 slots "
            f"to the busiest group in {s[0]:.3f} / {s[1]:.3f} / {s[2]:.3f}"
        )


@galaxy
@pytest.mark.parametrize("timing", [False, True], ids=["plain", "stamps"])
def test_latency(mesh_device, timing):
    if is_mock():
        pytest.skip("needs the board")
    cases, shares = shape_cases()
    table = {}
    for opt in SETS:
        mlp, _ = g.build(mesh_device, opt, timing=timing)
        for name, (rows, decoding, note, layer) in cases.items():
            label = f"latency {g.SPLIT} {opt} {name}"
            if mlp.op.pre_slots:  # the guesses of the layer the case's picks are from
                mlp.pre = pre_guesses(layer, 4)
                mlp._programs = {}
                note += f"; guesses picked by group {hits(rows, layer, mlp.op.pre_slots)}"
            g.set_case(mlp, rows, decoding)
            g.run_checked(mlp, label, post=True)
            g.check_picks(mlp, rows, decoding, label)
            run = lambda: mlp.run(post=True)
            eight = tracing.traced_ms(mesh_device, run, calls=8)["replay_ms"] * 1e3
            status = mlp.status()
            assert not status, f"{label} after the trace: words not at rest: {status}"
            g.check_picks(mlp, rows, decoding, label + " after the trace")
            table[(opt, name)] = eight
            line = f"HY4_MLP2 {label} [{g.FIDELITY}] stamps={timing}: {eight:.1f} us per call (8 calls a trace); {note}"
            if timing:
                s = lat.stages(mlp)
                eo = s["experts_others"]
                grid = [[s["by_chip"][(r, c)] for c in range(4)] for r in range(8)]
                cols = [sorted(grid[r][c] for r in range(8)) for c in range(4)]
                line += (
                    f"; stages (us, last replay): root site {s['site']:.1f}; X1' send side "
                    f"{s['x_root'] - s['site']:.1f}; router phase root {s['router_root']:.1f} max "
                    f"{s['router_max']:.1f}; experts root {s['experts_root']:.1f}, other chips min {eo[0]:.1f} median "
                    f"{eo[len(eo) // 2]:.1f} max {eo[-1]:.1f}; slowest chip {s['slowest'][0]} x-to-partial "
                    f"{s['slowest'][1]:.1f}; X6 from the last partial to F {s['x6']:.1f}; x-to-partial by group "
                    f"(min / median / max): " + "; ".join(f"g{c} {v[0]:.0f} / {v[4]:.0f} / {v[-1]:.0f}" for c, v in enumerate(cols))
                )
            logger.info(line)
        if mlp.row_mask:
            mlp.set_rows((1 << L.ROWS) - 1)
        ttnn.synchronize_device(mesh_device)
        del mlp
    for name in cases:
        logger.info(
            f"HY4_MLP2 latency {g.SPLIT} stamps={timing} {name}: "
            + ", ".join(f"{opt} {table[(opt, name)]:.1f}" for opt in SETS)
            + " us per call"
        )
    for shape, sh in shares.items():
        if all((opt, f"{shape} {c}") in table for opt in SETS for c in "xs"):
            logger.info(
                f"HY4_MLP2 latency {g.SPLIT} stamps={timing} shape {shape}, the two cases weighted by how often the "
                f"shared expert's group is the bound (not {sh[0]:.2f}, by one entry {sh[1]:.2f} counted half each "
                f"way, by two {sh[2]:.2f}): "
                + ", ".join(
                    f"{opt} {(sh[0] + sh[1] / 2) * table[(opt, shape + ' x')] + (sh[2] + sh[1] / 2) * table[(opt, shape + ' s')]:.1f}"
                    for opt in SETS
                )
                + " us per call"
            )
