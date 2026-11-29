# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Default accuracy limits (from tt_ops_code_gen eval/metrics.py), keyed by (input dtype, fp32_dest_acc_en)."""

from __future__ import annotations

import ttnn

DEFAULT_TOLERANCES = {
    (ttnn.float32,   True):  (0.999, 0.01),
    (ttnn.bfloat16,  True):  (0.995, 0.04),
    (ttnn.bfloat16,  False): (0.99,  0.13),
    (ttnn.bfloat8_b, True):  (0.99,  0.10),
    (ttnn.bfloat8_b, False): (0.99,  0.13),
}

# Precision-matrix cells below HiFi4 (HiFi3 / HiFi2 / LoFi): gate PCC only,
# at this floor, and print relative RMS. Same 0.99 the precision-matrix
# guidance always used; no DEFAULT_TOLERANCES row is below it, so a lower
# fidelity is never held stricter than HiFi4. No op has measured RMS limits
# for lower fidelities yet.
LOWER_FIDELITY_PCC = 0.99


def default_tolerance(input_dtype, fp32_dest_acc_en: bool = True) -> tuple[float, float]:
    """(pcc, rms) from DEFAULT_TOLERANCES for this input dtype and DEST width."""
    key = (input_dtype, bool(fp32_dest_acc_en))
    if key in DEFAULT_TOLERANCES:
        return DEFAULT_TOLERANCES[key]
    if input_dtype == ttnn.float32 and not fp32_dest_acc_en:
        raise KeyError(
            "No default tolerance for float32 input with fp32_dest_acc_en=False: "
            "the op accepted a cell it must reject (EXCLUSIONS, "
            "references/precision_convention.md)"
        )
    raise KeyError(
        f"No default tolerance for input dtype={input_dtype} "
        f"(DEFAULT_TOLERANCES covers float32, bfloat16 and bfloat8_b). Add an "
        f"entry to the op's helpers.TOLERANCES and pass it as `tolerance=`"
    )

# Catastrophe floor. severity=bug when pcc <= floor or has_inf/has_nan.
# Otherwise (pcc above floor but still missing its target, or rms over
# target) severity=precision. PCC is the sole numeric bug discriminator
# — RMS quantifies how-bad-is-the-miss but does not promote to bug.
BUG_PCC_FLOOR = 0.95
