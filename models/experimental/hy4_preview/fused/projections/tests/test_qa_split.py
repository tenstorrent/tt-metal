# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""q_a on two cores of the pre group (program.py pre_units(qa_split=True); fused/layer_attn HY4_P1_QA2=1), on ONE
chip, against the group as it is:

    test_qa_split_equal  every output tile (q_a's two, the pool tile, the gate's 16, on a full layer the 4
                         index-query tiles) and the statistic tile of the split group, bit for bit against the
                         group with one q_a unit, on the same x; several chips' shares and inputs; the units'
                         constant pages built behind the release from the hub's scales and (HY4_UNIT_SCALE_ONE,
                         the layer's form) before it
    test_qa_split_time   traced, HY4_QA2_CALLS calls a trace: both groups plain, as their launch floor ("empty")
                         and with the units' stamps ("timing": the hub's release, every unit's us from its release
                         to its last hand-over: the latest unit of done group 0 is what a layer's hand-over of Xa
                         waits for) and the same without the DRAM reads ("timing noread": the units' time when their
                         streams are in L1 before the release, as in a layer program, where x comes 20 us or more
                         after the launch; as a program of its own the group is released while its streams are read)

The layer's form: the rectangle (0, 0) .. (3, 3) with the hub at (3, 3), whole-stream rings, the fidelity of the run
(HY4_PROJ_FIDELITY; the serving form: recommended). HY4_QA2_CHIPS: the chips whose shares are taken (default 2, 13,
22: a latent pool column, none, the head weights). On the mock the programs are compiled only. Log lines start with
HY4_QA2."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common.tracing import traced_ms
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import program as P
from models.experimental.hy4_preview.fused.projections.tests.harness import (
    FID_KW,
    FID_TAG,
    random_input,
    random_reference,
    tables,
)

CHIPS = [int(v) for v in os.environ.get("HY4_QA2_CHIPS", "2,13,22").split(",") if v]
INPUTS = int(os.environ.get("HY4_QA2_INPUTS", "3"))
CALLS = int(os.environ.get("HY4_QA2_CALLS", "8"))
HUB, RECT = (3, 3), (0, 0, 3, 3)
TRACE_REGION = 64 << 20
CYCLE_US = 1.0 / 1350
SCALE_ONE = [("HY4_UNIT_SCALE_ONE", "1")]


def shares_of(full, seed=0):
    """The chips' shares as the layer takes them (x arrives normalised: no gamma folded; every chip with a pool
    unit, zero weights where it has no pool column)."""
    ref, _, indexer = random_reference(seed, full)
    lw = L.layer_weights(ref.weights(), None, indexer.weights() if full else None)
    out = []
    for chip in CHIPS:
        w = dict(L.chip_weights(lw, chip))
        w.setdefault("pool", torch.zeros(L.HIDDEN, L.TILE))
        out.append(w)
    return out


def inputs(n):
    _, _, d_cos, d_sin = tables()
    out = []
    for seed in range(1, n + 1):
        y, scale = random_input(seed)
        out.append((scale, torch.cat((y, L.rope_tile(d_cos), L.rope_tile(d_sin)), dim=1)))
    return out


def group(device, w, split, defines=()):
    n = len(P.pre_units(w, gate_done=1, qa_split=split))
    x0, y0, x1, y1 = RECT
    cores = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if (x, y) != HUB][:n]
    assert len(cores) == n, (len(cores), n)
    return P.pre_program(
        device,
        w,
        fmt="bfp8",
        gate_done=1,
        qa_split=split,
        cores=cores,
        hub=HUB,
        rect=RECT,
        ring="all",
        defines=list(defines),
        **FID_KW,
    )


def free(op):
    for t in (op.weights, op.go, op.x, op.out, op.stat, op.meta, op.status):
        ttnn.deallocate(t)


def bits(t):
    return t.float().contiguous().view(torch.int32)


@pytest.mark.parametrize("scale_one", [False, True], ids=["scales", "scale1"])
@pytest.mark.parametrize("full", [False, True], ids=["shared", "full"])
def test_qa_split_equal(device, full, scale_one):
    defines = SCALE_ONE if scale_one else []
    xs = inputs(INPUTS)
    kind = f"{'full' if full else 'shared'} {'scale 1' if scale_one else 'scales'}"
    bad, compared, units = [], 0, None
    for chip, w in zip(CHIPS, shares_of(full)):
        got = {}
        for split in (False, True):
            op = group(device, w, split, defines)
            units = len(op.units) if split else units
            runs = []
            for scale, x in xs:
                op.set_x(x)
                op.set_params(scale=scale)
                op()
                if P.MOCK:
                    break
                out, stat, status = op.read()
                op.check_status(status)
                done = (op.out_units_done(0), op.out_units_done(1))
                assert all(a == b for a, b in done), (chip, split, done)
                runs.append((out, stat))
            got[split] = runs
            free(op)
        if P.MOCK:
            continue
        T = L.TILE
        for i, ((out, stat), (out2, stat2)) in enumerate(zip(got[False], got[True])):
            pieces = {
                "q_a": slice(0, 2 * T),
                "pool": slice(2 * T, 3 * T),
                "gate": slice(P.PRE_GATE * T, (P.PRE_GATE + P.PRE_GATE_TILES) * T),
            }
            if full:
                pieces["index query"] = slice(P.PRE_IDX * T, (P.PRE_IDX + P.IDX_TILES) * T)
            for name, cols in pieces.items():
                compared += 1
                if not torch.equal(bits(out[:, cols]), bits(out2[:, cols])):
                    bad.append((chip, i, name))
            compared += 1
            if not torch.equal(bits(stat), bits(stat2)):
                bad.append((chip, i, "statistic"))
            assert bool(stat.abs().sum() > 0) and bool(out[:, : 2 * T].abs().sum() > 0), "an empty run compares nothing"
    if P.MOCK:
        logger.info(f"HY4_QA2 equal{FID_TAG} {kind}: {units} units compiled on the mock")
        return
    logger.info(
        f"HY4_QA2 equal{FID_TAG} {kind}: chips {CHIPS} x {len(xs)} inputs, {compared} pieces (q_a, pool, gate"
        f"{', index query' if full else ''}, statistic) of the group with q_a on two cores ({units} units) against "
        f"the group as it is: {'EQUAL IN EVERY BIT' if not bad else f'DIFFER {bad}'}"
    )
    assert not bad, bad


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
@pytest.mark.parametrize("full", [False, True], ids=["shared", "full"])
def test_qa_split_time(device, full):
    w = shares_of(full)[0]
    scale, x = inputs(1)[0]
    kind = "full" if full else "shared"
    variants = {
        "": [],
        "empty": [("HY4_EMPTY", "1")],
        "timing": [("HY4_TIMING", "1")],
        "timing noread": [("HY4_TIMING", "1"), ("HY4_NO_READ", "1")],
    }
    for split in (False, True):
        for name, defines in variants.items():
            op = group(device, w, split, SCALE_ONE + defines)
            op.set_x(x)
            op.set_params(scale=scale)
            tag = f"{'two cores' if split else 'as it is'} {name}".strip()
            if P.MOCK:
                op()
                free(op)
                continue
            t = traced_ms(device, op, calls=CALLS)
            status = op.read()[2]
            line = (
                f"HY4_QA2 time{FID_TAG} {kind} {tag} ({CALLS} a trace): {t['replay_ms'] * 1e3:.2f} us a call (rounds "
                f"{[round(v * 1e3, 2) for v in t['rounds_ms']]}), {len(op.units)} units, "
                f"{op.weight_bytes / 1e6:.2f} MB of weights, stream rows {op.stream_rows}"
            )
            op.check_status(status)
            if "timing" in name:
                us = {u.name: c * CYCLE_US for u, c in zip(op.units, op.unit_cycles(status))}
                payload = {u.name: us[u.name] for u in op.units if not u.dst_act and u.done == 0}
                gates = [us[u.name] for u in op.units if u.done == 1]
                first = {u.name: round(us[u.name], 2) for u in op.units if u.dst_act}
                line += (
                    f"; hub release sent after {status[8] * CYCLE_US:.2f} us; units, us from their release to their "
                    f"last hand-over: done group 0 { {k: round(v, 2) for k, v in payload.items()} } (the latest "
                    f"{max(payload.values()):.2f}), gate units {min(gates):.2f} .. {max(gates):.2f}, first-stage "
                    f"units {first}"
                )
            logger.info(line)
            free(op)
