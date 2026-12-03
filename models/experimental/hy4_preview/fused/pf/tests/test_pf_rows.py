# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Gate 1 of goal50/pf: the cache rows a stack's passes write with a fusion ON against the same stack with it OFF.

    test_stack_rows    ONE stack alone a device session (fused/short/tests/test_short_stack.py test_stack_alone as it
                       is: the serving form's switches, the prompt by passes, both caches read back and saved, the
                       pass timed), once per entry of HY4_PF_FUSES ("off" first; names joined by "+": those of
                       HY4_PF_FUSE, and the sliced MoE's trims "out", "skip", "xg", "unit", which are added to
                       HY4_SHARED_TRIMS) and per rows of HY4_PF_ROWS; the files go to HY4_PF_OUT/<fuse>/rows_<rows>.pt.
                       "off" runs with the HY4_SHARED_TRIMS of the job's environment: the serving form's set has
                       out,skip, so "off" is the path with NO trim only when the job empties it (HY4_SHARED_TRIMS=,)
                       and names the trims in the entry (off,out+skip+xg+unit). A name "cap<n>" or "capstack"
                       builds that entry's stack with HY4_SHARED_CAPACITY=<n> / stack (the sliced layers' dispatch
                       buffer: tt/hy4/shared_experts.py capacity_factor); an entry without one has the job's own
                       (unset: the picks a token, 8)
    test_rows_equal    CPU: every layer slot's latent rows and index keys of each entry against the reference entry
                       (HY4_PF_REF, default "off"), bit for bit; where they differ, per row (tt/prefill_bridge.py
                       row_report) and the test fails unless HY4_PF_ROWS_REPORT=1. E.g. the serving form's trims
                       and fusions with the earlier buffer of 4 x the tokens against the default:
                       HY4_PF_REF=coef+ihc+cap4 HY4_PF_FUSES=coef+ihc+cap4,coef+ihc

Never two stacks in one process. Lines start with HY4_PF (the stack's own with HY4_SP).
"""

import os

import pytest
import torch
from loguru import logger

from models.demos.deepseek_v3_d_p.tt.hy4 import ihc_fused
from models.experimental.hy4_preview.fused.short.tests import test_short_stack as TS
from models.experimental.hy4_preview.tt import prefill_bridge as pb

FUSES = [v for v in os.environ.get("HY4_PF_FUSES", "off,ihc").split(",") if v]
ROWS = [int(v) for v in os.environ.get("HY4_PF_ROWS", "4096,1024").split(",") if v]
OUT = os.environ.get("HY4_PF_OUT", "generated/hy4_preview/logs/g50pf_rows")
REPORT_ONLY = os.environ.get("HY4_PF_ROWS_REPORT", "0") == "1"
# (names of HY4_PF_FUSES that are trims of tt/hy4/shared_experts.py)
SLICED_TRIMS = ("out", "skip", "xg", "unit")
REF = os.environ.get("HY4_PF_REF", "off")  # the entry the others are held to


@TS.galaxy
@pytest.mark.timeout(0)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("fuse", FUSES)
def test_stack_rows(mesh_device, fuse, rows):
    names = [] if fuse == "off" else fuse.split("+")
    trims = [n for n in names if n in SLICED_TRIMS]  # (a sliced-MoE trim of this line: added to the form's own)
    caps = [n[3:] for n in names if n.startswith("cap")]  # ("cap8" / "capstack": this entry's HY4_SHARED_CAPACITY)
    assert len(caps) <= 1 and all(c == "stack" or c.isdigit() for c in caps), fuse
    ihc_fused.set_override([n for n in names if n not in SLICED_TRIMS and not n.startswith("cap")])
    saved, saved_trims, saved_cap = TS.OUT, os.environ.get("HY4_SHARED_TRIMS"), os.environ.get("HY4_SHARED_CAPACITY")
    TS.OUT = os.path.join(OUT, fuse)
    if trims:
        os.environ["HY4_SHARED_TRIMS"] = ",".join([v for v in (saved_trims or "").split(",") if v] + trims)
    if caps:
        os.environ["HY4_SHARED_CAPACITY"] = caps[0]
    logger.info(
        f"HY4_PF rows [{TS.TD.LAYERS} layers, {rows} rows a pass]: fusions {names or 'none'} (HY4_SHARED_TRIMS "
        f"{os.environ.get('HY4_SHARED_TRIMS', '') or 'none'}, HY4_SHARED_CAPACITY "
        f"{os.environ.get('HY4_SHARED_CAPACITY', '') or 'unset'}), files under {TS.OUT}"
    )
    try:
        TS.test_stack_alone(mesh_device, rows)
    finally:
        TS.OUT = saved
        ihc_fused.set_override(None)
        if caps:
            if saved_cap is None:
                os.environ.pop("HY4_SHARED_CAPACITY", None)
            else:
                os.environ["HY4_SHARED_CAPACITY"] = saved_cap
        if trims:
            if saved_trims is None:
                os.environ.pop("HY4_SHARED_TRIMS", None)
            else:
                os.environ["HY4_SHARED_TRIMS"] = saved_trims


def test_rows_equal():
    compared, bad = 0, []
    for rows in ROWS:
        ref_path = os.path.join(OUT, REF, f"rows_{rows}.pt")
        if not os.path.exists(ref_path):
            continue
        ref = torch.load(ref_path)
        for fuse in FUSES:
            path = os.path.join(OUT, fuse, f"rows_{rows}.pt")
            if fuse == REF or not os.path.exists(path):
                continue
            got = torch.load(path)
            assert (got["layers"], got["tokens"], got["cache_layers"], got["passes"]) == (
                ref["layers"], ref["tokens"], ref["cache_layers"], ref["passes"]
            ), "the two sessions wrote other prompts or other stacks"  # fmt: skip
            n, slots_equal, slots = got["tokens"], 0, 0
            for layer in range(got["cache_layers"]):
                for kind, a, b in (
                    ("latent", ref["latent"][layer], got["latent"][layer]),
                    ("index keys", ref["index"].get(layer), got["index"].get(layer)),
                ):
                    if a is None:
                        continue
                    slots += 1
                    a, b = a[: n - 1], b[: n - 1]  # (row n - 1 is the hand-over's, never read)
                    same = a.contiguous().view(torch.int16) == b.contiguous().view(torch.int16)
                    if bool(same.all()):
                        slots_equal += 1
                        continue
                    rows_differ = int((~same).any(dim=-1).sum())
                    r = pb.row_report(a.float(), b.float())
                    worst = float((a.float() - b.float()).abs().max())
                    logger.info(
                        f"HY4_PF rows, {rows}-row stack, fusion {fuse} against {REF}, slot {layer} {kind}: {rows_differ} of "
                        f"{a.shape[0]} rows differ in a bit; {pb.format_report(r)}; largest difference {worst:.4f}"
                    )
                    bad.append((rows, fuse, layer, kind, rows_differ, round(r["min_row"], 6)))
            logger.info(
                f"HY4_PF rows, {rows}-row stack ({got['layers']} layers, {n} tokens, passes {got['passes']}), fusion {fuse} "
                f"against {REF}: {slots_equal} of {slots} slots (latent rows and index keys) EQUAL IN EVERY BIT"
            )
            compared += 1
    if not compared:
        pytest.skip(f"no pair of sessions under {OUT}")
    assert REPORT_ONLY or not bad, f"rows that are not the unfused stack's in every bit: {bad}"
