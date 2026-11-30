# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 accuracy bars and the one check that applies them.

Every GLM-5.4 accuracy assertion goes through ``check``: the family helper ``assert_accurate``
(``tests/kda/kda_test_utils.py``: shape and finiteness first, then PCC and NRMSE), plus the fitted gain
``<actual, expected> / <expected, expected>`` where a bar gates it. PCC cannot see a uniform scale error
(1 - PCC ~ NRMSE^2 / 2), and NRMSE barely sees one under a few percent of noise (sqrt(3%^2 + 0.8%^2) = 3.1%),
while the gain averages the noise away and moves by the scale error itself.

All bars live in ``BARS``, so changing one is one edit here. Each records what it bounds and where its
value comes from: PCC values are the approved acceptance (epic DESIGN) unless noted; NRMSE and gain values are
the clean device value measured on Blackhole 8x4 plus headroom, each shown to fail on the fault it exists for
(the test's negative controls). Every NRMSE, gain and stack value is TENTATIVE, set by the implementer from these
measurements and pending the owner's review.
"""

from dataclasses import dataclass

import torch

from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import assert_accurate, nrmse


@dataclass(frozen=True)
class Bar:
    """PCC floor, NRMSE ceiling (None: not gated) and the largest |gain - 1| (None: reported only)."""

    pcc: float
    nrmse: float | None
    gain: float | None = None


BARS = {
    # --- CPU reference against itself (reference/glm_5_4/tests/test_loop.py), tiny config ---
    # Pass-2 path with bank B masked vs pass-1 attention: one bf16 rounding apart (NRMSE 4.9e-3 measured).
    "ref.pass2_tail": Bar(pcc=0.999, nrmse=0.01),
    # Chunked vs single-shot stack with dense selection: bf16 branch rounding only (NRMSE <= 1.8e-2 measured).
    "ref.chunked_vs_single": Bar(pcc=0.999, nrmse=0.03),
    # --- damp gate op, given exact inputs (test_glm54_damp_gate; teacher-forced gate steps of the stack tests) ---
    # Measured 2026-11-30, scalar / per-channel gate: NRMSE beta 2.0e-3 / 1.9e-3, x_k 1.7e-3 / 1.7e-3, update
    # 2.1e-2 / 1.8e-2; update gain 1.0006 / 0.9993. Faults: an update scaled by 1.0078125 moves the gain to 0.9929 /
    # 0.9916 (NRMSE 2.2e-2 / 1.9e-2: NRMSE cannot see it); a gate without its norm gain gives beta NRMSE 2.7e-2.
    "gate.beta": Bar(pcc=0.999, nrmse=0.005),
    "gate.x_k": Bar(pcc=0.999, nrmse=0.005),
    "gate.update": Bar(pcc=0.999, nrmse=0.03, gain=0.003),
    # In the stack (teacher-forced gate steps, rows < 512): update NRMSE 3.6e-3 / 9.7e-4, beta 2.1e-3 / 1.9e-4 (gate 1 /
    # gate 2); stage gates update NRMSE <= 4.7e-3. Faults: gate 2 reading x0 gives update NRMSE 4.5e-2, gain 1.035.
    # --- one loop-stack layer given the device's own input: its contribution (output - input) ---
    # PCC 0.95 is the device load bar (synthetic weights flip near-tied top-k and expert picks). Measured, rows < 512
    # (dense selection): NRMSE 0.088 (L0) .. 0.155 (L1), gain 0.987 .. 1.015; pass 2 on another layer's weights gives
    # NRMSE 1.30, gain 0.26.
    "layer.contribution": Bar(pcc=0.95, nrmse=0.2, gain=0.03),
    # --- pass-2 two-bank attention output (test_glm54_two_bank: chunked device vs single-shot reference) ---
    # Measured over 2 x 2 two-slot schedules and 2 x 2 short ones (window scaled_fp8 / bf16): NRMSE 0.030 .. 0.039; gain
    # 0.9991 .. 1.0038 (scaled_fp8), 1.0007 .. 1.0100 (bf16): the device output is biased up to +1% against the reference,
    # growing with position (cause not established). The gain bar sits above that bias, so it catches a scale error of
    # >= ~2.5% in every chunk (controls x1.03125 and x0.96875 fail it); a 0.8% one stays inside the clean spread.
    "two_bank.output": Bar(pcc=0.99, nrmse=0.05, gain=0.015),
    # A chunk's first W rows read the carry (NRMSE <= 0.046 measured; a zeroed or misplaced carry fails the PCC);
    # an SP shard's first W rows read the halo (NRMSE <= 0.036 measured).
    "two_bank.carry_window": Bar(pcc=0.995, nrmse=0.07),
    "two_bank.shard_window": Bar(pcc=0.99, nrmse=0.06),
    "two_bank.ring": Bar(pcc=0.998, nrmse=0.04),  # the ring's rows vs pass 2's KVPE: NRMSE 0.028 fp8 / 0.016 bf16
    # A pre-sending layer's sparse_sdpa on the narrower attention sub-device vs the full grid: another split-K plan,
    # so another reduction order (observed PCC >= 0.99988, NRMSE <= 0.0154, max|diff| 8.8e-3). Not an approved bar.
    "two_bank.presend_vs_inline": Bar(pcc=0.9995, nrmse=0.03),
    # --- the free-running looped stack vs glm54_stack_reference (test_glm54_stack_free_running_on_device) ---
    # Tier-1 synthetic weights, one slot, 2 x 5120 tokens, all rows. Floor (stack_floor.py --layer-noise 0.24
    # --gate-noise 0.005 --seeds 5): the reference against itself with Gaussian noise on every layer contribution at
    # 24% and every gate update at 0.5% relative RMS, calibrated from component errors: layer 0, whose input is exact,
    # measures stream NRMSE 0.237 on device; teacher-forced gate updates <= 0.0036. Worst seed (PCC / NRMSE) and the
    # device's value at 2026-11-30: L0 0.9724/0.240 dev 0.9716/0.237; pass-1 out 0.8412/0.570 dev 0.8423/0.569; gate 1
    # 0.9458/0.335 dev 0.9444/0.332; pass-2 out 0.8297/0.587 dev 0.8219/0.606; gate 2 0.8354/0.577 dev 0.8270/0.598;
    # coda 0.7996/0.636 dev 0.7908/0.658 (seed spread <= 0.0008). Bar: worst seed - 0.02 PCC, + 0.04 NRMSE.
    # The low values are synthetic weights' near-tied top-k and expert picks flipping, not a precision limit. Faults
    # through the same reference: the last chunk on empty caches (cross-chunk state lost) drops every tap to PCC
    # <= 0.66, NRMSE >= 0.82 (caught); a skipped gate 2 (coda 0.9963) or a zeroed window carry (0.9998) is far inside
    # the noise, so those stay with the teacher-forced step checks of test_glm54_loop_on_device.
    "stack.free.layer_0": Bar(pcc=0.952, nrmse=0.28),
    "stack.free.layer_2": Bar(pcc=0.821, nrmse=0.61),
    "stack.free.gate1": Bar(pcc=0.925, nrmse=0.375),
    "stack.free.layer_2.pass2": Bar(pcc=0.809, nrmse=0.627),
    "stack.free.gate2": Bar(pcc=0.815, nrmse=0.617),
    "stack.free.layer_3": Bar(pcc=0.779, nrmse=0.676),
}


def fitted_gain(expected: torch.Tensor, actual: torch.Tensor) -> float:
    """Least-squares scale of ``actual`` onto ``expected``: 1 when unbiased, 1.008 for a 0.8% scale error."""
    e, a = expected.detach().double().flatten(), actual.detach().double().flatten()
    return float(torch.dot(a, e) / torch.dot(e, e))


def check(name: str, expected: torch.Tensor, actual: torch.Tensor, bar: Bar) -> tuple[dict, list[str]]:
    """``actual`` against ``expected`` under ``bar``: (metrics, failures). Empty failures means it passed.

    Returns instead of raising so a test can report every check, and a negative control can assert that a fault
    fails. Tensors are compared in FP32 (a device bf16 read against an FP32 reference)."""
    expected, actual = expected.detach().float(), actual.detach().float()
    failures, metrics = [], {}
    try:
        metrics["pcc"] = assert_accurate(expected, actual, name=name, pcc_threshold=bar.pcc, nrmse_threshold=bar.nrmse)
    except AssertionError as error:
        failures.append(str(error))
    if expected.shape != actual.shape or not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
        return metrics, failures
    metrics["nrmse"] = float(nrmse(expected, actual))
    metrics["gain"] = fitted_gain(expected, actual)
    if bar.gain is not None and abs(metrics["gain"] - 1) > bar.gain:
        failures.append(f"{name} gain {metrics['gain']:.5f} off 1 by more than {bar.gain}")
    return metrics, failures


def pearson(expected: torch.Tensor, actual: torch.Tensor) -> float:
    """PCC as ``assert_accurate`` computes it, for reports and comparisons that gate no bar (e.g. which of two
    candidate inputs a device output fits best)."""
    return assert_accurate(expected.detach().float(), actual.detach().float(), pcc_threshold=-1.0, nrmse_threshold=None)
