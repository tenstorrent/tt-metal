# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 accuracy bars and the one check that applies them.

Every GLM-5.4 accuracy assertion goes through ``check``: the shared ``measure_accuracy``
(``tt_py_test_utils_common/measure/accuracy.py``: shape and finiteness first, then PCC and NRMSE), plus the fitted gain
``<actual, expected> / <expected, expected>`` where a bar gates it. PCC cannot see a uniform scale error
(1 - PCC ~ NRMSE^2 / 2), and NRMSE barely sees one under a few percent of noise (sqrt(3%^2 + 0.8%^2) = 3.1%),
while the gain averages the noise away and moves by the scale error itself.

BARS defines the acceptance thresholds. NRMSE and gain bounds allow for Blackhole 8x4 device noise.
Negative controls check that each bound catches the intended fault. NRMSE, gain and stack thresholds
are provisional pending owner review.
"""

from dataclasses import dataclass

import torch

from tt_py_test_utils_common.measure.accuracy import measure_accuracy, pcc


@dataclass(frozen=True)
class Bar:
    """PCC floor, NRMSE ceiling (None: not gated) and the largest |gain - gain_center| (None: reported only).

    ``gain_center`` is 1 for a direct comparison; a composition bar uses a calibrated centre for each tap."""

    pcc: float
    nrmse: float | None
    gain: float | None = None
    gain_center: float = 1.0


BARS = {
    # --- CPU reference against itself (reference/glm_5_4/tests/test_loop.py), tiny config ---
    # Pass-2 path with bank B masked vs pass-1 attention: allow for one bf16 rounding.
    "ref.pass2_tail": Bar(pcc=0.999, nrmse=0.01),
    # Chunked vs single-shot stack with dense selection: allow for bf16 branch rounding.
    "ref.chunked_vs_single": Bar(pcc=0.999, nrmse=0.03),
    # --- damp gate op, given exact inputs (test_glm54_damp_gate; teacher-forced gate steps of the stack tests) ---
    "gate.beta": Bar(pcc=0.999, nrmse=0.005),
    "gate.x_k": Bar(pcc=0.999, nrmse=0.005),
    "gate.update": Bar(pcc=0.999, nrmse=0.03, gain=0.003),
    # --- one loop-stack layer given the device's own input: its contribution (output - input) ---
    # Near ties in top-k and expert selection can change which experts run with synthetic weights.
    "layer.contribution": Bar(pcc=0.95, nrmse=0.2, gain=0.03),
    # --- pass-2 two-bank attention output (test_glm54_two_bank: chunked device vs single-shot reference) ---
    # Pass-2 output gain tends to increase with position. Centre the gain check on the
    # device range so that the tolerance catches scaling errors in both directions.
    "two_bank.output": Bar(pcc=0.99, nrmse=0.05, gain=0.015, gain_center=1.0098),
    # The first W rows of a chunk read the carry. The first W rows of an SP shard read the halo.
    "two_bank.carry_window": Bar(pcc=0.995, nrmse=0.07),
    "two_bank.shard_window": Bar(pcc=0.99, nrmse=0.06),
    "two_bank.ring": Bar(pcc=0.998, nrmse=0.04),  # Ring rows vs pass 2's KVPE.
    # The smaller attention grid used for pre-send can change the split-K reduction order. This threshold is provisional.
    "two_bank.presend_vs_inline": Bar(pcc=0.9995, nrmse=0.03),
    # --- the free-running looped stack vs glm54_stack_reference (test_glm54_stack_free_running_on_device) ---
    # Site checks feed the device input to the CPU reference and compare each layer contribution or gate update.
    # Free-running checks compare outputs across two chunks. PCC and NRMSE use the reference noise floor from
    # stack_floor.py. Gain is centred on unity for L0, the reference mean for gate 1 and device values elsewhere.
    # Check each gate and window carry separately because stack noise can mask a skipped gate or a missing carry.
    **{
        f"stack.site.{name}": Bar(pcc=0.95, nrmse=level, gain=0.03)
        for name, level in (
            ("layer_0", 0.26),
            ("layer_1", 0.19),
            ("layer_2", 0.17),
            ("layer_1.pass2", 0.19),
            ("layer_2.pass2", 0.17),
            ("layer_3", 0.16),
        )
    },
    "stack.site.gate1": Bar(pcc=0.999, nrmse=0.005, gain=0.003),
    "stack.site.gate2": Bar(pcc=0.999, nrmse=0.002, gain=0.003),
    "stack.free.layer_0": Bar(pcc=0.948, nrmse=0.300, gain=0.02, gain_center=1.0000),
    "stack.free.layer_2": Bar(pcc=0.822, nrmse=0.607, gain=0.02, gain_center=0.8978),
    "stack.free.gate1": Bar(pcc=0.922, nrmse=0.386, gain=0.02, gain_center=0.9703),
    "stack.free.layer_2.pass2": Bar(pcc=0.809, nrmse=0.626, gain=0.02, gain_center=0.8831),
    "stack.free.gate2": Bar(pcc=0.815, nrmse=0.617, gain=0.02, gain_center=0.8869),
    "stack.free.layer_3": Bar(pcc=0.780, nrmse=0.673, gain=0.02, gain_center=0.8593),
}


# Checks known to fail against their calibrated bars, by the prefix of their failure message, with the deviation each
# records. A test reports them as an expected failure only when exactly these fail and nothing else
# (expect_known_failures); one that stops failing fails the test, so its entry is removed when the gap closes.
LAYER0_GAIN_GAP = (
    "known deviation: tier-1 free-running layer 0 gain is 0.9747 over 2 x 5120 rows, below the 0.98 minimum"
)
EXPECTED_FAILURES = {"free-running layer_0 gain ": LAYER0_GAIN_GAP}


def expect_known_failures(failures: list[str]) -> list[str]:
    """Split ``failures`` against EXPECTED_FAILURES. Raises AssertionError for any other failure, or if an expected
    one no longer fails; returns the expected ones (all of them) for the caller to report as an expected failure."""
    known = [f for f in failures if any(f.startswith(p) for p in EXPECTED_FAILURES)]
    other = [f for f in failures if f not in known]
    assert not other, other
    closed = [p.strip() for p in EXPECTED_FAILURES if not any(f.startswith(p) for f in known)]
    assert not closed, f"expected failures no longer fail, remove them from EXPECTED_FAILURES: {closed}"
    return known


def fitted_gain(expected: torch.Tensor, actual: torch.Tensor) -> float:
    """Least-squares scale of ``actual`` onto ``expected``: 1 when unbiased, 1.008 for a 0.8% scale error."""
    e, a = expected.detach().double().flatten(), actual.detach().double().flatten()
    return float(torch.dot(a, e) / torch.dot(e, e))


def check(name: str, expected: torch.Tensor, actual: torch.Tensor, bar: Bar) -> tuple[dict, list[str]]:
    """``actual`` against ``expected`` under ``bar``: (metrics, failures). Empty failures means it passed.

    Returns instead of raising so a test can report every check, and a negative control can assert that a fault
    fails. Tensors are compared in FP32 (a device bf16 read against an FP32 reference)."""
    expected, actual = expected.detach().float(), actual.detach().float()
    result = measure_accuracy(expected, actual, name=name, pcc_threshold=bar.pcc, nrmse_threshold=bar.nrmse)
    failures, metrics = list(result.failures), {}
    if expected.shape != actual.shape or not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
        return metrics, failures
    metrics["pcc"] = result.pcc
    metrics["nrmse"] = result.nrmse
    metrics["gain"] = fitted_gain(expected, actual)
    # |actual| / |expected|, reported only. Not a magnitude-only quantity: with actual = s * expected + r (r orthogonal),
    # gain = s and norm_ratio = sqrt(s^2 + |r|^2 / |expected|^2), so uncorrelated error alone lifts it above 1
    # (gain = cos(actual, expected) * norm_ratio exactly).
    metrics["norm_ratio"] = float(actual.double().norm() / expected.double().norm())
    if bar.gain is not None and abs(metrics["gain"] - bar.gain_center) > bar.gain:
        failures.append(f"{name} gain {metrics['gain']:.5f} off {bar.gain_center} by more than {bar.gain}")
    return metrics, failures


def pearson(expected: torch.Tensor, actual: torch.Tensor) -> float:
    """PCC as ``check`` computes it, for reports and comparisons that gate no bar (e.g. which of two candidate inputs a
    device output fits best)."""
    return float(pcc(expected.detach().float(), actual.detach().float()))
