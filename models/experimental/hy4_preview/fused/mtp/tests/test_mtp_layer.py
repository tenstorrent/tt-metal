# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer on the device as a layer of the fused decode's programs (fused/mtp/layer_model.py MtpLayerModel)
against reference/mtp.py in fp32 on the recorded sequences (fused/mtp/host_reference.py writes the reference's
files: the block inputs x, the outputs, the drafts).

  fill    every position of every recording, one position a pass, a recording a row (rows 4 .. 7 run the recordings
          of rows 0 .. 3 again): the row's x from the reference file, its draft 1 = the pass's greedy id. Compared:
          draft 1 against the fp32 reference's at every position (and what the reference's top-1 margin is where
          they differ), the acceptance of draft 1 on the recorded tokens against the reference's, the layer's
          output (the HEAD's hub on the root) against the reference's at every HY4_MTPL_OUT_EVERY-th pass.
  chain   (HY4_MTPL_CHAIN=1) vLLM's proposal at device precision: for every anchor, in position order: the fill
          row again (it rewrites the anchor's cache entry), then draft rows on the device's OWN output: the host
          reads the row's output, computes the next block input (layer_model.BlockInput) and the row runs one
          position on. Drafts 1 .. 3 against the reference's, and the accepted counts on the recorded tokens.

    HY4_MOCK=1 ... pytest <this file>                 builds and compiles
    HY4_MTP_REF (the reference files' directory)  HY4_MTP_STREAMS (the layer's expert streams)
    HY4_MTP_X (another directory's x rows: the table form of the block input)
    HY4_MTPL_RECS (C,E,A,L)  HY4_MTPL_POSITIONS (0: all; n: only the first n positions of each: a first run)
    HY4_MTPL_SPLIT (tp8g4)  HY4_MTPL_OUT_EVERY (32)  HY4_MTPL_CHAIN (0)  HY4_MTPL_ANCHORS (0: all)
Lines start with HY4_G50D.
"""

import os
import time

import pytest
import torch
from loguru import logger

from models.experimental.hy4_preview.fused.model.program import is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.mtp.layer_model import HIDDEN, BlockInput, MtpLayerModel
from models.experimental.hy4_preview.tests.common import pcc
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
REF = os.environ.get("HY4_MTP_REF", "generated/hy4_preview/draft/ref")
# the rows' x from the files of ANOTHER directory (host_reference.py --formats device-table: the block input in the
# table form), everything else still against REF's fp32 files
X_DIR = os.environ.get("HY4_MTP_X")
RECS = os.environ.get("HY4_MTPL_RECS", "C,E,A,L").split(",")
POSITIONS = int(os.environ.get("HY4_MTPL_POSITIONS", "0"))
SPLIT = os.environ.get("HY4_MTPL_SPLIT", "tp8g4")
OUT_EVERY = int(os.environ.get("HY4_MTPL_OUT_EVERY", "32"))
CHAIN = os.environ.get("HY4_MTPL_CHAIN", "0") == "1"
ANCHORS = int(os.environ.get("HY4_MTPL_ANCHORS", "0"))
DEPTH = 3
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=worker_l1_size()), MESH)],
    indirect=True,
    ids=["8x4"],
)


def references():
    refs = {}
    for name in RECS:
        path = os.path.join(REF, f"{name}.pt")
        if not os.path.isfile(path):
            pytest.skip(f"no reference file {path} (fused/mtp/host_reference.py)")
        refs[name] = torch.load(path, weights_only=False)
        if X_DIR:
            refs[name]["x"] = torch.load(os.path.join(X_DIR, f"{name}.pt"), weights_only=False)["x"]
            assert refs[name]["x"].shape == refs[name]["out"].shape
    return refs


def run_fill(model, refs, names, label):
    """Every position of the rows' recordings. Returns {row: drafts [S]} and the output comparisons."""
    lengths = [refs[n]["x"].shape[0] if not POSITIONS else min(POSITIONS, refs[n]["x"].shape[0]) for n in names]
    drafts = [torch.zeros(s, dtype=torch.long) for s in lengths]
    out_pcc, t0 = [[] for _ in names], time.perf_counter()
    for r in range(8):
        model.reset_row(r)
    for q in range(max(lengths)):
        x = [refs[n]["x"][q].float() if q < lengths[r] else None for r, n in enumerate(names)]
        ids = model.step(x, [q] * 8)
        for r in range(8):
            if x[r] is not None:
                drafts[r][q] = ids[r]
        if q % OUT_EVERY == OUT_EVERY - 1 or q < 2:
            t1 = time.perf_counter()
            out = model.read_output()
            if q < 2:
                logger.info(
                    f"HY4_G50D {label} fill pass {q}: drafts {ids}; reading the layer's output from the root's hub took "
                    f"{time.perf_counter() - t1:.2f} s"
                )
            for r, n in enumerate(names):
                if x[r] is not None:
                    out_pcc[r].append((q, pcc(refs[n]["out"][q].float(), out[r])))
        if q % 512 == 511:
            logger.info(f"HY4_G50D {label} fill: {q + 1} of {max(lengths)} passes, {time.perf_counter() - t0:.0f} s")
    status = model.status()
    assert not status, f"{label}: {status}"
    logger.info(
        f"HY4_G50D {label} FILL: {max(lengths)} passes in {time.perf_counter() - t0:.0f} s on the host; status at rest"
    )
    return drafts, out_pcc, lengths


def report_fill(refs, names, drafts, out_pcc, lengths, label):
    worst = 1.0
    summary = {}
    for r, n in enumerate(names[:4]):
        ref, S, N, ids = refs[n], lengths[r], refs[n]["prompt_len"], refs[n]["input_ids"]
        same = drafts[r] == ref["d1"][:S]
        again = drafts[r + 4] == drafts[r] if names[r + 4] == n else None
        decode = torch.arange(S) >= N - 1
        margin = ref["margin1"][:S]
        wrong = (~same).nonzero().flatten()
        bins = [(0, 0.5), (0.5, 2), (2, 5), (5, 1e9)]
        by_margin = [
            (int(((margin >= lo) & (margin < hi) & same).sum()), int(((margin >= lo) & (margin < hi)).sum()))
            for lo, hi in bins
        ]
        # acceptance of draft 1 on the recorded tokens: the row at q drafts the token at q + 2
        rows = torch.arange(min(N - 1, S), min(S, ids.numel() - 2))  # (none in a first run of a few positions)
        if rows.numel():
            acc_dev = float((drafts[r][rows] == ids[rows + 2]).float().mean())
            acc_ref = float((ref["d1"][rows] == ids[rows + 2]).float().mean())
        else:
            acc_dev = acc_ref = float("nan")
        pccs = [v for _, v in out_pcc[r]]
        worst = min([worst] + pccs)
        summary[n] = (int(same.sum()), S, acc_dev, acc_ref)
        logger.info(
            f"HY4_G50D {label} FILL {n} (row {r}; prompt {N}, {S} positions): draft 1 on the device = the fp32 reference's on "
            f"{int(same.sum())} of {S} positions ({int(same[decode].sum())} of {int(decode.sum())} of the decode rows); by the "
            f"reference's top-1 margin (below 0.5, 0.5 to 2, 2 to 5, above 5): {by_margin}; the largest reference margin "
            f"where they differ {float(margin[wrong].max()) if wrong.numel() else 0.0:.3f} (median "
            f"{float(margin[wrong].median()) if wrong.numel() else 0.0:.3f}); draft 1 accepted on the recorded tokens: device "
            f"{acc_dev:.3f}, reference {acc_ref:.3f} over {rows.numel()} anchors; the layer's output against the reference's at "
            f"{len(pccs)} passes: pcc min {min(pccs):.5f} mean {sum(pccs) / len(pccs):.5f}; the same recording on row {r + 4}: "
            f"the same draft on {None if again is None else int(again.sum())} of {S}"
        )
    return summary, worst


def run_chain(model, refs, names, block_input, lengths, label):
    """vLLM's proposal at every anchor with the device's own outputs fed back. A recording's anchors are dealt to
    the rows that hold its cache (the fill left every position's entry in each of them)."""
    rows_of = {n: [r for r in range(8) if names[r] == n] for n in dict.fromkeys(names)}
    todo = {}
    for n, rows in rows_of.items():
        anchors = [int(a) for a in refs[n]["anchors"] if a + DEPTH <= lengths[rows[0]]]
        if ANCHORS:
            anchors = anchors[:ANCHORS]
        per = -(-len(anchors) // len(rows))
        for i, r in enumerate(rows):
            todo[r] = anchors[i * per : (i + 1) * per]  # consecutive anchors: ascending positions on a row
    got = {n: {} for n in rows_of}
    t0, passes = time.perf_counter(), 0
    for i in range(max(len(v) for v in todo.values())):
        live = {r: todo[r][i] for r in todo if i < len(todo[r])}
        # the fill row of the anchor again: its entry, and draft 1
        x = [refs[names[r]]["x"][live[r]].float() if r in live else None for r in range(8)]
        for r, p in live.items():
            model.reset_row(r, keep=0)
            model._next[r] = p
        ids = model.step(x, [live.get(r, 0) for r in range(8)])
        passes += 1
        chain = {r: [ids[r]] for r in live}
        for step in P.draft_steps(0, DEPTH):  # (positions relative to the anchor)
            out = model.read_output()
            pos = {r: p + step.position for r, p in live.items()}
            x = [None] * 8
            for r in live:
                x[r] = block_input(out[r][None], [chain[r][-1]], [pos[r]])[0]
            ids = model.step(x, [pos.get(r, 0) for r in range(8)])
            passes += 1
            for r in live:
                chain[r].append(ids[r])
        for r, p in live.items():
            got[names[r]][p] = chain[r]
    status = model.status()
    assert not status, f"{label}: {status}"
    out = {}
    for n in rows_of:
        ref = refs[n]
        index = {int(a): i for i, a in enumerate(ref["anchors"])}
        anchors = sorted(got[n])
        dev = torch.tensor([got[n][a] for a in anchors])
        rd = torch.stack([ref["drafts"][index[a]] for a in anchors])
        ids = ref["input_ids"]
        target = torch.stack([ids[torch.tensor(anchors) + 2 + j] for j in range(DEPTH)], dim=1)
        acc = lambda d: (d == target).long().cumprod(dim=1).sum(dim=1)
        a_dev, a_ref = acc(dev), acc(rd)
        A = lambda a: [round(float(a.clamp(max=j).float().mean()), 3) for j in range(1, DEPTH + 1)]
        equal = [int((dev[:, : j + 1] == rd[:, : j + 1]).all(dim=1).sum()) for j in range(DEPTH)]
        out[n] = (len(anchors), equal, A(a_dev), A(a_ref))
        logger.info(
            f"HY4_G50D {label} CHAIN {n}: {len(anchors)} anchors: the device's drafts 1 / 1-2 / 1-3 equal the fp32 reference's on "
            f"{equal}; accepted on the recorded tokens, A_1 / A_2 / A_3: device {A(a_dev)}, reference {A(a_ref)}; anchors with "
            f"0 / 1 / 2 / 3 accepted: device {[int((a_dev == j).sum()) for j in range(DEPTH + 1)]}, reference "
            f"{[int((a_ref == j).sum()) for j in range(DEPTH + 1)]}"
        )
    logger.info(
        f"HY4_G50D {label} CHAIN: {passes} passes in {time.perf_counter() - t0:.0f} s on the host; status at rest"
    )
    return out


@galaxy
def test_mtp_layer(mesh_device):
    label = f"MTP layer as a fused layer [{SPLIT}, recordings {RECS}{', x from ' + X_DIR if X_DIR else ''}]"
    model = MtpLayerModel(mesh_device, max_positions=8192, trace=True, keep_logits=True, mlp_split=SPLIT)
    if is_mock():
        x = [torch.zeros(HIDDEN)] * 4 + [None] * 4
        model.step(x, [0] * 8)
        model.step_probed(x, [1] * 8, after=lambda name: None)
        logger.info(
            f"HY4_G50D {label}: built and compiled on the mock: {len(model.programs) + 2} programs a pass "
            f"({[name for name, _, _ in model.programs]}), L1 tensors {model.st.l1_bytes()} B per core"
        )
        return
    refs = references()
    names = (RECS * 8)[:4] * 2 if len(RECS) <= 4 else RECS[:8]
    drafts, out_pcc, lengths = run_fill(model, refs, names, label)
    summary, worst = report_fill(refs, names, drafts, out_pcc, lengths, label)
    if CHAIN:
        run_chain(model, refs, names, BlockInput(), lengths, label)
    total, same = sum(v[1] for v in summary.values()), sum(v[0] for v in summary.values())
    logger.info(
        f"HY4_G50D {label} SUMMARY: draft 1 equal to the fp32 reference's on {same} of {total} positions ({same / total:.4f}); "
        f"draft-1 acceptance device / reference per recording {dict((n, (round(v[2], 3), round(v[3], 3))) for n, v in summary.items())}; "
        f"output pcc min {worst:.5f}; canary {model.st.canary_summary()}"
    )
    assert worst > 0.95, f"the layer's output is far from the reference's ({worst})"
    assert same / total > 0.8, "the device's drafts are not the reference's"
