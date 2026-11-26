# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The first chain that commits more than one token a pass on the board, with the host as the relay (k = 1):
fused/mtp/spec_model.py SpecDecodeModel (the backbone and the MTP layer in one Stack) driven by spec_loop.spec_pass.

  plain   4 conversations (the recorded texts C, A, E, L) as groups of 2 rows WITHOUT drafts: the prompt as forced
          blocks of 2, then one token a pass. Its tokens are the truth.
  spec    the same conversations from position 0 on other store slots: after every verify pass the host reads the
          rows' final normed hidden, computes the MTP layer's block inputs and runs the draft pass (the layer's
          cache then holds every position, as vLLM's); the anchor row's id is the draft of the next pass's second
          row. Committed: 1 token a pass and conversation, 2 when the draft is the model's own next token.
Checked: every generated token is the plain run's. Reported: accepted drafts and tokens a pass per conversation, the
verify pass and the draft pass on the device (each its trace, 20 replays back to back).

    HY4_MOCK=1 ... pytest <this file>      builds and compiles both passes
    HY4_SPEC_LAYERS (6; at 6 layers the backbone's hidden is not what the layer was trained on: the drafts are
    rarely right, the chain's mechanics are what is tested; 78: the figure)   HY4_SPEC_SPLIT (tp8g4)
    HY4_SPEC_PROMPT (0: each recording's own prompt + 8 tokens of its answer; n: the first n tokens of each)
    HY4_SPEC_GEN (48)   HY4_MTP_REC   HY4_MTP_STREAMS
Lines start with HY4_G50D.
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.model.program import is_mock
from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.fused.mtp import spec_loop
from models.experimental.hy4_preview.fused.mtp.blocks import Blocks
from models.experimental.hy4_preview.fused.mtp.layer_model import BlockInput
from models.experimental.hy4_preview.fused.mtp.spec_model import HIDDEN, SpecDecodeModel
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_SPEC_LAYERS", "6"))
SPLIT = os.environ.get("HY4_SPEC_SPLIT", "tp8g4")
PROMPT = int(os.environ.get("HY4_SPEC_PROMPT", "0"))
GEN = int(os.environ.get("HY4_SPEC_GEN", "48"))
REC = os.environ.get("HY4_MTP_REC", "/mnt/data/zni/hy4/kernel/goal50/mtp/rec")
NAMES = os.environ.get("HY4_SPEC_RECS", "C,A,E,L").split(",")
REPLAYS = 20
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION), MESH)],
    indirect=True,
    ids=["8x4"],
)


def prompts():
    out = []
    for name in NAMES:
        path = f"{REC}/{name}/seq0_greedy.pt"
        if not os.path.isfile(path):
            pytest.skip(f"no recording {path}")
        seq = torch.load(path, weights_only=False)
        n = PROMPT or int(seq["prompt_len"]) + 8
        out.append([int(v) for v in seq["input_ids"][:n]])
    return out


def run(blocks, model, block_input, seqs, slots, drafting, label):
    """The conversations as groups of 2 rows on ``slots``. drafting: the draft pass after every verify pass.
    Returns (generated tokens per conversation, facts)."""
    layout = P.Layout.uniform(8, 2, groups=len(seqs))
    blocks.bind_layout(layout, slots)
    convs = [P.Conv.start(s) for s in seqs]
    left, got = [GEN] * len(seqs), [[] for _ in seqs]
    hist = [dict() for _ in seqs]
    passes, gen_passes, t0, host = 0, [0] * len(seqs), time.perf_counter(), {"verify": 0.0, "relay": 0.0}
    while any(left):
        active = [c if left[g] else None for g, c in enumerate(convs)]
        t1 = time.perf_counter()
        if drafting:
            plan, ids, _, verdicts, _ = spec_loop.spec_pass(blocks, model, block_input, layout, active, left)
        else:
            plan = P.plan_pass(layout, active)
            ids = blocks.step(plan)
            verdicts = P.verify_pass(plan, active, ids, left)
        host["verify" if not drafting else "relay"] += time.perf_counter() - t1
        passes += 1
        for g, v in verdicts.items():
            first, n = plan.blocks[g]
            if v.generated:
                gen_passes[g] += 1
                if len(v.generated) == len(v.tokens):
                    hist[g][(n, v.accepted)] = hist[g].get((n, v.accepted), 0) + 1
            got[g] += v.generated
            left[g] -= len(v.generated)
        if passes % 256 == 0:
            logger.info(f"HY4_G50D {label}: {passes} passes, {time.perf_counter() - t0:.0f} s; left {left}")
    status = model.status()
    assert not status, f"{label}: {status}"
    return got, {
        "passes": passes,
        "gen_passes": gen_passes,
        "hist": hist,
        "seconds": time.perf_counter() - t0,
        "per_pass_ms": 1e3 * (time.perf_counter() - t0) / passes,
    }


def time_verify(model):
    t0 = time.perf_counter()
    for _ in range(REPLAYS):
        ttnn.execute_trace(model.mesh, model.trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(model.mesh)
    return 1e3 * (time.perf_counter() - t0) / REPLAYS


@galaxy
def test_spec_chain(mesh_device):
    label = f"spec chain [{LAYERS} layers + the MTP layer, {SPLIT}, generated {GEN}, recordings {NAMES}]"
    seqs = prompts()
    model = SpecDecodeModel(
        mesh_device, layers=LAYERS, max_positions=8192, trace=True, keep_logits=False, mlp_split=SPLIT
    )
    blocks = Blocks(model)
    if is_mock():
        layout = P.Layout.uniform(8, 2, groups=len(seqs))
        blocks.bind_layout(layout, list(range(len(seqs))))
        convs = [P.Conv.start(s[:6]) for s in seqs]
        for _ in range(2):
            plan = P.plan_pass(layout, convs)
            ids = blocks.step(plan)
            P.verify_pass(plan, convs, ids)
            model.draft_pass(torch.zeros(8, HIDDEN), [None if r.token is None else (0, r.position) for r in plan.rows])
        logger.info(
            f"HY4_G50D {label}: built and compiled on the mock: the verify pass {len(model.programs) + 2} programs, the "
            f"draft pass {len(model.draft_programs) + 1} ({[n for n, _, _ in model.draft_programs]} + its head); L1 tensors "
            f"{model.st.l1_bytes()} B per core"
        )
        return
    block_input = BlockInput()
    n = len(seqs)
    plain, pf = run(blocks, model, block_input, seqs, list(range(n)), False, label + " plain")
    logger.info(
        f"HY4_G50D {label} PLAIN (groups of 2 rows, no drafts): prompts of {[len(s) for s in seqs]} tokens as forced blocks, "
        f"{GEN} generated each: {pf['passes']} passes, {pf['seconds']:.0f} s on the host ({pf['per_pass_ms']:.0f} ms a pass with "
        f"its host work); passes that generated, per conversation {pf['gen_passes']}"
    )
    verify_ms = [time_verify(model) for _ in range(3)]
    spec, sf = run(blocks, model, block_input, seqs, list(range(n, 2 * n)), True, label + " spec")
    draft_ms = [model.time_draft(REPLAYS) for _ in range(3)]
    relay = {k: round(1e3 * v / max(model.draft_passes, 1), 2) for k, v in model.host_s.items()}
    logger.info(
        f"HY4_G50D {label} RELAY on the host, ms a pass over {model.draft_passes} draft passes: {relay}; the whole speculative "
        f"pass {sf['per_pass_ms']:.1f} ms against the plain pass's {pf['per_pass_ms']:.1f} ms (both with their host work)"
    )
    same = [sum(a == b for a, b in zip(x, y)) for x, y in zip(spec, plain)]
    first = [next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None) for x, y in zip(spec, plain)]
    rate = []
    for g in range(n):
        h = sf["hist"][g]
        drafted = sum(v for (rows, _), v in h.items() if rows == 2)
        accepted = sum(v for (rows, a), v in h.items() if rows == 2 and a == 1)
        rate.append((accepted, drafted, round(GEN / max(sf["gen_passes"][g], 1), 3)))
    total_passes = sum(sf["gen_passes"])
    logger.info(
        f"HY4_G50D {label} SPEC (groups of 2 rows, the MTP layer's draft after every pass, the host as the relay): {sf['passes']} "
        f"passes, {sf['seconds']:.0f} s on the host ({sf['per_pass_ms']:.0f} ms a pass with the relay's host work); generated tokens "
        f"equal to the plain run's per conversation {same} of {GEN} (first that differs: {first}); per conversation (drafts "
        f"accepted, blocks with a draft, tokens a pass while generating) {rate}; all: {n * GEN} tokens in {total_passes} "
        f"conversation-passes = {n * GEN / total_passes:.3f} tokens a pass and conversation (plain: 1.000); blocks by (rows, "
        f"accepted) per conversation {sf['hist']}"
    )
    logger.info(
        f"HY4_G50D {label} DEVICE TIME: the verify pass (8 rows, {LAYERS} layers, its trace {REPLAYS} times back to back, 3 times) "
        f"{[round(v, 3) for v in verify_ms]} ms; the draft pass (the MTP layer P1 | P2 | MLP and its head on the same 8 rows, its "
        f"trace) {[round(v, 3) for v in draft_ms]} ms; draft passes {model.draft_passes}; canary {model.st.canary_summary()}"
    )
    assert same == [GEN] * n, f"the speculative run's tokens are not the plain run's: {same}, first {first}"
