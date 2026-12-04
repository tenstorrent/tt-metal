# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""A step-ranked mismatch table, the golden's pre-pack Dest, and the chain.

Use it alongside ``passed_test``. That answers *where*, but it cannot rank an
MX failure, whose tolerance is lattice steps relative to each datum's own
magnitude.
"""

from typing import Optional, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_dict
from helpers.tile_constants import MAX_TILE_ELEMENTS
from helpers.ulp import ulp_elementwise_valid
from helpers.utils import (
    MXFP_COMPARE_PARAMS,
    calculate_pcc,
    mxfp_local_step,
    pcc_threshold,
    tolerances,
)

from .operations.chain import Chain, StageRecord


def lattice_step(
    magnitude: torch.Tensor, output_format: DataFormat
) -> Optional[Tuple[torch.Tensor, int]]:
    """``(step, max_steps)`` for an MX-float output, or ``None`` if unmodelled.

    Delegates to :func:`helpers.utils.mxfp_local_step`, the calculation the
    comparator uses, so a datum this report calls a failure is one the
    comparator rejects.
    """
    params = MXFP_COMPARE_PARAMS.get(output_format)
    if params is None:
        return None
    mantissa_bits, max_steps, element_max_normal, element_min_subnormal = params
    step = mxfp_local_step(
        magnitude, mantissa_bits, element_max_normal, element_min_subnormal
    )
    return step, max_steps


def describe_mismatch(
    golden: torch.Tensor,
    actual: torch.Tensor,
    *,
    context: str = "",
    output_format: Optional[DataFormat] = None,
    datums_per_tile: int = MAX_TILE_ELEMENTS,
    chain: Optional[Chain] = None,
    trace: Optional[Sequence[StageRecord]] = None,
    dest: Optional[torch.Tensor] = None,
    dest_format: Optional[DataFormat] = None,
    worst: int = 8,
    max_ulp: Optional[int] = None,
    near_zero_atol: Optional[float] = None,
    flush_subnormals: Optional[bool] = None,
    L1_to_L1_iterations: int = 1,
) -> str:
    """Rank a golden-vs-device disagreement by lattice steps.

    `output_format` selects the lattice. A format with no MX-float model falls
    back to absolute error and claims no tolerance. `dest` is the golden's
    pre-pack Dest and `dest_format` the format it was held in. The
    flush-to-zero line needs both, since the floor differs by ~2^112 between
    fp16 and bf16.

    Pass the same `max_ulp`, `near_zero_atol`, `flush_subnormals` and
    `L1_to_L1_iterations` you gave :func:`passed_test`. A step budget replaces
    the tolerance and PCC gates there, so a report that did not know about one
    would rank by a tolerance that never ran and name a gate that was skipped.
    """
    g = golden.flatten().float()
    a = actual.flatten().float()
    if g.numel() != a.numel():
        return f"GOLDEN MISMATCH {context}\n  length {g.numel()} vs {a.numel()}"

    # passed_test's rule. A bare subtraction would score a NaN pair as agreeing.
    matching_nonfinite = (torch.isnan(g) & torch.isnan(a)) | (
        torch.isinf(g) & torch.isinf(a) & (g == a)
    )
    err = (g - a).abs()
    err = torch.where(matching_nonfinite, torch.zeros_like(err), err)
    err = torch.where(torch.isnan(err), torch.full_like(err, float("inf")), err)
    # The magnitude is zeroed for non-finite datums exactly as
    # mxfp_block_aware_compare does, so the per-block steps match its verdict.
    magnitude = torch.nan_to_num(
        torch.maximum(g.abs(), a.abs()), nan=0.0, posinf=0.0, neginf=0.0
    )
    # passed_test's own gate rather than a second copy of the rule, so the
    # report can only ever describe the comparison that ran.
    ulp = None
    if max_ulp is not None and output_format is not None:
        gate_dtype = format_dict[output_format]
        valid, distance, _ = ulp_elementwise_valid(
            g.to(gate_dtype),
            a.to(gate_dtype),
            max_ulp,
            near_zero_atol=near_zero_atol,
            flush_subnormals=flush_subnormals,
        )
        ulp = (~valid, distance)

    lattice = None if ulp else lattice_step(magnitude, output_format)
    if ulp:
        # An unmeasurable lane reads -1, which would sort last. A failing one
        # is the most interesting row in the table, so it sorts first instead.
        steps = ulp[1].to(torch.float32)
        steps = torch.where(
            (ulp[1] < 0) & ulp[0], torch.full_like(steps, float("inf")), steps
        )
    elif lattice:
        # Step 0 means magnitude 0. Dividing would give NaN, which sorts first.
        steps = err.clone()
        nonzero = lattice[0] > 0
        steps[nonzero] = err[nonzero] / lattice[0][nonzero]
    else:
        steps = err
    differ = err > 0

    lines = [f"GOLDEN MISMATCH  {context}".rstrip()]
    # Differing is not failing, so say which datums break the test. Most pass.
    if ulp:
        over = ulp[0]
        lines.append(
            f"  {int(differ.sum())} / {g.numel()} datums differ, of which "
            f"{int(over.sum())} are more than {max_ulp} representable "
            f"{'step' if max_ulp == 1 else 'steps'} from the golden. Those are "
            f"the failures, the rest differ but pass"
        )
        lines.append(
            f"  A step budget replaces the tolerance and PCC gates, so neither "
            f"ran and neither is shown. Steps are counted in "
            f"{format_dict[output_format]}"
        )
    elif lattice:
        max_steps = lattice[1]
        over = steps > max_steps
        lines.append(
            f"  {int(differ.sum())} / {g.numel()} datums differ, of which "
            f"{int(over.sum())} exceed the {max_steps}-step tolerance. Those "
            f"are the failures, the rest differ but pass"
            f"   PCC {calculate_pcc(golden, actual):.9f}"
        )
    else:
        pcc = calculate_pcc(golden, actual)
        tolerance = tolerances.get(output_format) if output_format else None
        if tolerance is not None:
            close = torch.isclose(g, a, rtol=tolerance.rtol, atol=tolerance.atol) | (
                torch.isnan(g) & torch.isnan(a)
            )
            over = ~close
            lines.append(
                f"  {int(differ.sum())} / {g.numel()} datums differ, of which "
                f"{int(over.sum())} are outside atol={tolerance.atol} "
                f"rtol={tolerance.rtol}. Those are the failures, the rest "
                f"differ but pass"
                f"   PCC {pcc:.9f} (threshold "
                f"{pcc_threshold(output_format, L1_to_L1_iterations)})"
            )
            lines.append(
                f"  No lattice model for this output format, so the ranking "
                f"below is by absolute error, and with rtol in play a large "
                f"passing datum can outrank a small failing one"
            )
        else:
            over = None
            lines.append(
                f"  {int(differ.sum())} / {g.numel()} datums differ"
                f"   PCC {pcc:.9f}\n"
                f"  No lattice model and no tolerance for this output format, "
                f"so the ranking below is by absolute error and the tolerance "
                f"is not shown"
            )

    order = torch.argsort(steps, descending=True)[:worst]
    d = (
        dest.flatten().float()
        if dest is not None and dest.numel() == g.numel()
        else None
    )
    if dest is not None and d is None:
        lines.append(
            f"  golden dest ignored: {dest.numel()} datums against {g.numel()} compared"
        )
    # Without a lattice model `steps` is just `err`, so leave the column out.
    if ulp:
        ranked_by = "  worst datums, by representable steps:"
    elif lattice:
        ranked_by = "  worst datums, by lattice steps:"
    else:
        ranked_by = "  worst datums, by absolute error:"
    lines.append(ranked_by)
    lines.append(
        f"    {'index':>8} {'tile':>5} {'golden':>14} {'device':>14} {'abs err':>12}"
        + (f" {'steps':>8}" if lattice or ulp else "")
        + (f" {'golden dest':>14}" if d is not None else "")
    )
    for i in order.tolist():
        if err[i] == 0:
            break
        lines.append(
            f"    {i:>8} {i // datums_per_tile:>5} "
            f"{g[i].item():>14.7g} {a[i].item():>14.7g} {err[i].item():>12.6g}"
            + (
                # An unmeasurable lane has no step count to print.
                f" {'-' if steps[i].isinf() else int(steps[i].item()):>8}"
                if ulp
                else f" {steps[i].item():>8.2f}" if lattice else ""
            )
            + (f" {d[i].item():>14.7g}" if d is not None else "")
        )

    # The floor comes from the Dest format, or a pack loss reads as Dest FTZ.
    floor = None
    if dest_format is not None:
        dtype = format_dict[dest_format]
        if dtype.is_floating_point:
            floor = torch.finfo(dtype).smallest_normal
    if d is not None and floor is not None:
        zeroed = (a == 0) & (g != 0)
        if zeroed.any():
            above = int((d[zeroed].abs() >= floor).sum())
            lines.append(
                f"  {int(zeroed.sum())} datums the device zeroed; golden Dest is "
                f">= {floor:.3g} ({dest_format}'s smallest normal) for {above} "
                f"of them"
                + (
                    " -> if the device's math matched, its Dest would have held "
                    "those, so Dest FTZ alone does not explain them"
                    if above
                    else " -> consistent with Dest FTZ"
                )
            )

    if chain is not None:
        lines.append(f"  golden chain: {chain}")
    if trace:
        lines.append("  trace (bN is the block, step index restarts in each):")
        lines.extend(f"    {record}" for record in trace)
    return "\n".join(lines)
