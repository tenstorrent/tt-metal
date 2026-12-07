# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One speculative pass with the host as the relay (spec_model.SpecDecodeModel; k = 1 first): the verify pass of the
plan's blocks, the accept walk, then the MTP layer's pass over the same rows, whose output at each block's anchor row
is the conversation's draft for the next pass. Host only; the model, the binding and the block input are arguments,
so the same loop runs on the board and on the host test's models.

    blocks       ``step(plan, want_logits=) -> ids [, logits]``            (blocks.Blocks)
    model        ``read_hidden() -> [rows, hidden]`` of the last verify pass; ``draft_pass(x, visible) -> ids``
    block_input  ``(hidden [R, hidden], tokens [R], positions [R]) -> x [R, hidden]``   (layer_model.BlockInput)

What the device will do itself later, and where it is here: the accept walk (plan.verify), the block input (the
host computes it from the hidden it reads back), the relay of the next pass's tokens and positions (the plan).
"""

from __future__ import annotations

import torch

from models.experimental.hy4_preview.fused.mtp import plan as P

WINDOW = 2048  # entries of the MTP layer a row sees: the newest ones (the layer's top-k)


def spec_pass(
    blocks, model, block_input, layout, convs, limits=None, stop=(), want_logits=False, start=None, own_table=True
):
    """convs[g]: group g's conversation (None: idle). start[g]: the first position of the conversation the MTP
    layer has an entry for (default 0: its passes ran from the conversation's start). own_table=False: the draft
    pass reads the selection the verify pass's last full-indexer layer left (no table from the host; only with
    start 0: the layer must have an entry for every position).
    Returns (plan, ids, logits or None, {group: Verdict}, drafts): every conversation stands behind its committed
    tokens, with one draft when its next token is the model's to choose."""
    plan = P.plan_pass(layout, convs)
    out = blocks.step(plan, want_logits=want_logits)
    ids, logits = out if want_logits else (out, None)
    verdicts = P.verify_pass(plan, convs, ids, limits, stop)
    hidden = model.read_hidden()
    x = torch.zeros(len(plan.rows), hidden.shape[-1])
    visible, anchors = [None] * len(plan.rows), {}
    for g, v in verdicts.items():
        first, n = plan.blocks[g]
        lo = 0 if start is None else start[g]
        for j in range(n):
            # every row of the block appends the layer's entry at its position; a row above the committed ones
            # leaves a stale entry there, which the next pass's row at that position writes again
            q = v.position + j
            visible[first + j] = (max(lo, q - WINDOW + 1), q)
        if v.fill:
            rows = [first + j for j, _, _ in v.fill]
            x[rows] = block_input(hidden[rows], [t for _, _, t in v.fill], [q for _, q, _ in v.fill]).float()
            anchors[g] = rows[-1]
    assert own_table or start is None
    drafts = model.draft_pass(x, visible if own_table else None)
    for g, v in verdicts.items():
        conv = convs[g]
        if g in anchors and not conv.forced and not v.stopped:
            conv.drafts = (int(drafts[anchors[g]]),)
    return plan, ids, logits, verdicts, drafts


def spec_pass_device(blocks, model, layout, convs, limits=None, stop=(), want_logits=False, clock=None):
    """spec_pass for a model whose draft pass runs inside the pass (DecodeModel.set_draft_input): the host writes
    the pass's inputs (and, for rows whose next token is forced, that token for the fill), launches ONE pass and
    reads two id tensors: the verify's and the drafts'. Returns (plan, ids, logits or None, {group: Verdict},
    drafts). clock: a dict that receives the host's seconds by part (plan, forced tokens, the pass with its input
    writes and the id read, the drafts' read, the walk).

    A model with draft steps (set_draft_input(block, steps=)): the LAST row of every block behind which no forced
    token is left runs them (the host writes the steps' positions, RoPE and selection tables before the pass); when every
    draft of the block was right that row is the anchor, and the steps' ids there are the conversation's drafts
    2, .. of the next block. Otherwise the next block has the fill's draft alone."""
    import time

    t = [time.perf_counter()]

    def lap(name):
        t.append(time.perf_counter())
        if clock is not None:
            clock[name] = clock.get(name, 0.0) + t[-1] - t[-2]

    plan = P.plan_pass(layout, convs)
    lap("plan")
    forced = [None] * len(plan.rows)
    for g, (first, n) in plan.blocks.items():
        ahead = convs[g].forced
        for j in range(n):  # the token committed after row j, where it is not the model's to choose
            if j < len(ahead):
                forced[first + j] = ahead[j]
    model.draft_block.set_forced(forced)
    lap("forced tokens")
    steps = len(getattr(model, "draft_steps", ()))
    if steps:
        tops = {}
        for g, (first, n) in plan.blocks.items():
            if len(convs[g].forced) <= n:  # (no forced token is left behind the pass: the next block takes drafts)
                tops[first + n - 1] = plan.rows[first + n - 1].position
        advance = [1] * len(plan.rows)  # (Blocks.step's: a block's rows advance by its width on the device)
        for first, n in plan.blocks.values():
            advance[first : first + n] = [n] * n
        model.set_step_rows(tops, advance)
        lap("draft steps: positions, RoPE, selection tables")
    out = blocks.step(plan, want_logits=want_logits)
    ids, logits = out if want_logits else (out, None)
    lap("the pass: its input writes, the replay, the id read")
    drafts = model.read_drafts()
    chain = model.read_draft_steps() if steps else []
    lap("drafts read")
    verdicts = P.verify_pass(plan, convs, ids, limits, stop)
    for g, v in verdicts.items():
        conv, (first, n) = convs[g], plan.blocks[g]
        if v.fill and not conv.forced and not v.stopped:
            row = first + v.fill[-1][0]
            mine = [int(drafts[row])]
            # the anchor row ran the steps: every row does (chain "rows"), or it is the block's last row
            if getattr(model, "draft_chain", "last") == "rows" or row == first + n - 1:
                for ids_i in chain:
                    if ids_i[row] is None:
                        break
                    mine.append(int(ids_i[row]))
            conv.drafts = tuple(mine)
    lap("accept walk")
    return plan, ids, logits, verdicts, drafts
