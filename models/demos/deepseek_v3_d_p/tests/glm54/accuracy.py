# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 accuracy bars and the one check that applies them.

Every GLM-5.4 accuracy assertion goes through ``check``: the shared ``measure_accuracy``
(``tests/measure/accuracy.py``: shape and finiteness first, then PCC and NRMSE), plus the fitted gain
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

from models.demos.deepseek_v3_d_p.tests.measure.accuracy import measure_accuracy, pcc


@dataclass(frozen=True)
class Bar:
    """PCC floor, NRMSE ceiling (None: not gated) and the largest |gain - gain_center| (None: reported only).

    ``gain_center`` is 1 for a direct comparison; a composition bar centres it on its noisy reference's gain."""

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
    #   gain: L0 0.962 (PCC 0.996 at 512 rows, 0.972 here, falling with position; a 3.8% shortfall along the reference
    #   plus uncorrelated error fits its NRMSE as well, so scale vs decorrelation is not established; open, filed as
    #   the layer-0 long-context issue). MoE sites were 1.016 on TtMoe (+1.6% along the reference); on the MoE block,
    #   GLM-5.4's MoE (2026-12-09), they are 0.989 .. 0.995, NRMSE 0.138 .. 0.170, every other site and tap inside the
    #   bars below unchanged. L0's gain fails its 0.03 bar until it is resolved (EXPECTED_FAILURES).
    # * Taps: the reference's drift with every site at its noise level (--seeds 5, spread <= 0.001): worst seed - 0.02
    #   PCC, + 0.04 NRMSE, gain within 0.02 of the seeds' mean gain (the floor run on the 2026-11-30 TtMoe site levels).
    #   Device on the MoE block (2026-12-09) vs worst seed (PCC / NRMSE): L0 0.9715 / 0.238 vs 0.9678 / 0.260; pass 1
    #   0.8412 / 0.565 vs 0.8415 / 0.567; gate 1 0.9446 / 0.331 vs 0.9423 / 0.346; pass 2 0.8213 / 0.599 vs 0.8293 /
    #   0.586; gate 2 0.8266 / 0.591 vs 0.8348 / 0.577; coda 0.7907 / 0.648 vs 0.8003 / 0.633. Device gain vs the
    #   seeds': L0 0.962 vs 1.000 and gate 1 0.935 vs 0.970 FAIL (layer 0's gain, carried into gate 1;
    #   EXPECTED_FAILURES); pass 1 0.845 vs 0.852, pass 2 0.823 vs 0.835, gate 2 0.831 vs 0.841, coda 0.794 vs 0.804
    #   (within 0.012 of the 0.02 bar; on TtMoe they were within 0.013, about 0.02 higher). Pass 1, pass 2, gate 2 and
    #   coda sit below the worst seed (PCC by 0.0003 / 0.0080 / 0.0082 / 0.0096) with every site under its level:
    #   additive noise under-predicts the composed drift, and they pass on the margin.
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
    "stack.free.layer_2": Bar(pcc=0.822, nrmse=0.607, gain=0.02, gain_center=0.8524),
    "stack.free.gate1": Bar(pcc=0.922, nrmse=0.386, gain=0.02, gain_center=0.9703),
    "stack.free.layer_2.pass2": Bar(pcc=0.809, nrmse=0.626, gain=0.02, gain_center=0.8354),
    "stack.free.gate2": Bar(pcc=0.815, nrmse=0.617, gain=0.02, gain_center=0.8412),
    "stack.free.layer_3": Bar(pcc=0.780, nrmse=0.673, gain=0.02, gain_center=0.8043),
}


# Checks known to fail against their calibrated bars, by the prefix of their failure message, with the deviation each
# records. A test reports them as an expected failure only when exactly these fail and nothing else
# (expect_known_failures); one that stops failing fails the test, so its entry is removed when the gap closes.
LAYER0_GAIN_GAP = (
    "known deviation: the tier-1 layer-0 output's gain against the reference falls at long context (0.962 over "
    "2 x 5120 rows, 0.987 at 512), open as the layer-0 long-context issue; the bars stay as calibrated"
)
EXPECTED_FAILURES = {
    "site layer_0 gain ": LAYER0_GAIN_GAP,
    "free-running layer_0 gain ": LAYER0_GAIN_GAP,
    "free-running gate1 gain ": LAYER0_GAIN_GAP,  # gate 1 reads layer 0's output as its pass input
}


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
