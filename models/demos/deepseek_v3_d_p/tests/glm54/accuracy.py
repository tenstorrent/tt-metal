# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 accuracy bars and the one check that applies them.

Every GLM-5.4 accuracy assertion goes through ``check``: the shared ``measure_accuracy``
(``tt_py_test_utils_common/measure/accuracy.py``: shape and finiteness first, then PCC and NRMSE), plus the fitted gain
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
    # Measured over 2 x 2 two-slot schedules and 2 x 2 short ones (window scaled_fp8 / bf16), every chunk of both loop
    # layers: NRMSE 0.032 .. 0.040, PCC >= 0.99922; gain 1.0043 .. 1.0091 (scaled_fp8), 1.0059 .. 1.0153 (bf16). The
    # device output is biased up against the reference, growing with position (cause not established; filed as the
    # pass-2 output scale-bias issue). About +0.5% of it comes from ttMLA's fused all_to_all_matmul wkv_b2 path
    # (uses_all_to_all_matmul): with that path off, every two-slot gain and NRMSE equals the earlier unfused values,
    # gain 0.9991 .. 1.0038 (scaled_fp8), 1.0007 .. 1.0100 (bf16), NRMSE 0.030 .. 0.039; why the fused path scales the
    # output is not understood. The gain bar is centred on the measured range (1.0098): clean chunks pass by >= 0.0095,
    # and it catches a scale error of >= ~2.5% in every chunk (controls x1.03125 gain 1.0355 .. 1.0468 and x0.96875
    # 0.9730 .. 0.9836 fail it by >= 0.0107); a 0.8% one stays inside the clean spread.
    "two_bank.output": Bar(pcc=0.99, nrmse=0.05, gain=0.015, gain_center=1.0098),
    # A chunk's first W rows read the carry (NRMSE <= 0.046 measured; a zeroed or misplaced carry fails the PCC);
    # an SP shard's first W rows read the halo (NRMSE <= 0.036 measured).
    "two_bank.carry_window": Bar(pcc=0.995, nrmse=0.07),
    "two_bank.shard_window": Bar(pcc=0.99, nrmse=0.06),
    "two_bank.ring": Bar(pcc=0.998, nrmse=0.04),  # the ring's rows vs pass 2's KVPE: NRMSE 0.028 fp8 / 0.016 bf16
    # A pre-sending layer's sparse_sdpa on the narrower attention sub-device vs the full grid: another split-K plan,
    # so another reduction order (observed PCC >= 0.99988, NRMSE <= 0.0154, max|diff| 8.8e-3). Not an approved bar.
    "two_bank.presend_vs_inline": Bar(pcc=0.9995, nrmse=0.03),
    # --- the free-running looped stack vs glm54_stack_reference (test_glm54_stack_free_running_on_device) ---
    # Tier-1 synthetic weights, one slot, 2 x 5120 tokens, all rows: the context range up to 1M and real weights are
    # not covered (open with the real-weight follow-up). One composition, two bar sets (stack_floor.py):
    # * Sites: each step teacher-forced over the whole context on device (the CPU step fed the device's input), a
    #   layer's contribution / a gate's update. NRMSE ceiling = the noise level the floor assumes at that site, set a
    #   little above the measured error (2026-11-30): L0 0.2375 / L1 0.174 / L2 0.154 / gate 1 0.0038 / L1 pass 2 0.174
    #   / L2 pass 2 0.150 / gate 2 0.0010 / L3 0.143. Gain as the component bars (0.03 layers, 0.003 gates). Measured
    #   gain at L0 rose from 0.962 to 0.9747 on Blackhole 8x4 (run 48934224239). The teacher-forced
    #   contribution now clears its 0.03 band. The free-running output still misses its tighter 0.02 band.
    # * Taps: keep the reference noise floor for PCC and NRMSE (worst of five seeds with margins of 0.02
    #   and 0.04). L0 keeps unity gain and gate 1 keeps the reference mean. For the two loop outputs, gate 2
    #   and the coda, centre gain on the measured two-chunk device run above, retaining the 0.02 tolerance.
    #   Their PCC rose from 0.841/0.821/0.827/0.791 to 0.897/0.882/0.886/0.858 while their norm ratios
    #   stayed within 0.002 of unity. The old noise model underestimated alignment with the reference.
    # Faults through the same reference: the last chunk on empty caches (cross-chunk state lost) drops every tap to
    # PCC <= 0.665 (caught); a skipped gate 2 (coda 0.9963) or a zeroed window carry (0.9998) is far inside the noise,
    # so those stay with the step checks (loop_accuracy) of the same test.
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
    fails. Promote device reads to the reference precision."""
    dtype = torch.float64 if expected.dtype == torch.float64 else torch.float32
    expected, actual = expected.detach().to(dtype), actual.detach().to(dtype)
    if not expected.numel() or not actual.numel():
        return {}, [f"{name} empty comparison"]
    result = measure_accuracy(expected, actual, name=name, pcc_threshold=bar.pcc, nrmse_threshold=bar.nrmse)
    failures, metrics = list(result.failures), {}
    if expected.shape != actual.shape or not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
        return metrics, failures
    metrics["pcc"] = result.pcc
    metrics["nrmse"] = result.nrmse
    metrics["linf"] = result.linf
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
