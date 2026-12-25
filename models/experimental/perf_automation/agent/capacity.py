"""How much one profiling capture may hold, and which stage gives way when it would hold too much.

THE SIZE OF A CAPTURE IS OPS x CHIPS. Every op dispatches a program on every chip of the mesh and each
dispatch writes device markers, so the host holds a number of markers proportional to the op count
times the chip count. The op budget this tool has always used (measure._capacity_scaled_osl) was
calibrated on small meshes and counted ops only, so a bigger mesh got the same budget for many times
the markers.

Measured on a 32-chip Blackhole Galaxy running a multi-stack vision-language model, the tool's own depth caps left
about 66,000 op invocations in one eager forward -- prefill and vision about 60,000 of them, decode
about 2,900 per step. The profiled worker was OOM-killed at about 414 GB resident (the run scope's
limit is 509 GB) three times in a row, so no device report ever existed for the optimizer to read. The
only knob the budget turned was the token count, which is the 4% of the work that was never the problem.

So the budget is per chip, and what exceeds it is taken from the STAGE THAT HOLDS MOST OF THE OPS,
whatever that stage is called: the stage names come from the model's own stage markers and the knob
that caps each one is layer_depth.stage_layers_var, so nothing here knows a model or a stage.
"""

from __future__ import annotations

# The op budget of a capture on a mesh of up to REFERENCE_CHIPS chips. It is the figure the capture's
# token window has always been sized against; keeping it for those meshes means a model that fits
# today is sized exactly as before.
OP_BUDGET = 60_000

# The largest mesh the budget above is applied to unchanged: a T3K-class 8-chip board, the size the
# captures that fixed it completed on well inside host memory. Larger meshes hold proportionally more
# markers per op, so their budget shrinks by the same factor.
REFERENCE_CHIPS = 8

# Each round costs one op-signature probe on the device, and a stage that is already at its minimum
# gives nothing more, so the number of rounds is bounded rather than run until something fits.
MAX_FIT_ROUNDS = 4


def op_budget(chips) -> int:
    """Op invocations one capture may profile on a mesh of `chips` chips."""
    try:
        n = int(chips or 0)
    except (TypeError, ValueError):
        n = 0
    if n <= REFERENCE_CHIPS:
        return OP_BUDGET
    return max(1, OP_BUDGET * REFERENCE_CHIPS // n)


def shrink_stage_depths(stage_ops: dict, depths: dict, budget: int):
    """The per-stage depths with the heaviest shrinkable stage cut so the total can fit `budget`, or
    None when the total already fits or no stage can give any more.

    `stage_ops` is {stage: op invocations it ran}, `depths` {stage: blocks it currently builds}. The
    stage is cut in proportion: the share of its ops that has to go, taken off its depth. That is
    exact when its ops scale with depth and an under-cut when part of them do not (a fixed prologue),
    which the caller finds out by measuring again -- so the cut is always at least one block, and
    never below one: a stage with no blocks is not a smaller stage, it is a different model.
    """
    total = sum(int(v) for v in stage_ops.values())
    if total <= budget:
        return None
    over = total - budget
    shrinkable = [(int(ops), stage) for stage, ops in stage_ops.items() if int(depths.get(stage) or 0) > 1 and ops]
    if not shrinkable:
        return None
    ops, stage = max(shrinkable)
    depth = int(depths[stage])
    keep = max(0, ops - over)
    new_depth = max(1, min(depth - 1, depth * keep // ops))
    out = dict(depths)
    out[stage] = new_depth
    return out
