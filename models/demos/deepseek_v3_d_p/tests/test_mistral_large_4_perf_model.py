# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host tests of the Mistral Large 4 prefill performance model (utils/mistral_large_4_perf_model.py) on its default
layout, two 4x4 stages on one Galaxy cut at 35: hand-computed op bounds, the layer schedule per stage, the GLM-5.3 and
ML4 calibrations, the model against the measured ML4 probes it was not calibrated on, the anchors against the in-tree
tables they copy, and refusals. No device.

The probes are slices of one whole-model run (run_multirank_pcc.sh mistral_large_4 sc1_4x4 with
PREFILL_REQUEST_LEN=1044480 at the default cut 35, ``pm.ML4_SC1_4X4_130W``): positions (probe chunks), stages (layer
acks per stage) and layer kinds (per-layer acks). The calibration uses the first and the deepest period; every other
probe is held out."""

import json
import statistics
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
from models.demos.deepseek_v3_d_p.utils import mistral_large_4_perf_model as pm


def _op(ops, name):
    return next(o for o in ops if o.name == name)


def test_direct_q_projection_is_compute_bound_at_hand_computed_values():
    # 2 x 2560 x 6144 x 8192 / 16 chips = 16,106,127,360 FLOP; HiFi2 = 2 phases of 4096 FLOP/cycle/core
    # -> 7,864,320 core-cycles over 120 cores x 1.35 GHz = 48,545.185 ns.
    # DRAM: 6144 x 8192 / 4 x 1.0625 B = 13,369,344 weight + 640 x (6144 + 2048) x 2 B = 10,485,760 act -> 46,592 ns.
    q = _op(pm.attention_ops(pm.ML4, pm.Layer(1, "moe", True)), "q_proj")
    assert q.matmul_flop == 16_106_127_360
    assert q.compute_ns == pytest.approx(48_545.185, abs=1e-3)
    assert q.dram_bytes == 23_855_104
    assert q.ideal_ns == q.compute_ns


def test_routed_experts_are_weight_dram_bound():
    # ML4: 8 experts a chip x 3 x 6144^2 x 0.5625 B = 509,607,936 + 640 routed rows x (2 x 6144 + 2 x 6144) x 2 B
    # = 31,457,280 -> 541,065,216 B / 512 = 1,056,768 ns; LoFi compute 2 x 640 x 3 x 6144^2 / 4096 / 162 = 218,453 ns.
    ml4 = _op(pm.moe_ops(pm.ML4), "routed_experts")
    assert ml4.dram_bytes == 541_065_216
    assert ml4.ideal_ns == pytest.approx(1_056_768)
    assert ml4.compute_ns == pytest.approx(218_453.33, abs=0.01)
    # GLM-5.3: 16 experts a chip x 3 x 6144 x 2048 x 0.5625 B = 339,738,624 + the same activation bytes (8 x 2048).
    glm = _op(pm.moe_ops(pm.GLM53), "routed_experts")
    assert glm.dram_bytes == 339_738_624 + 1280 * (2 * 6144 + 2 * 2048) * 2


def test_boundary_payloads_and_d2d_time():
    act = 2560 * 6144 * 2
    # The default cut, 35: the KV source 35 (full indexer) sits with all its consumers on stage 1, so the activation
    # alone crosses.
    assert pm.boundary_payload(pm.ML4, 35) == {"activation": act}
    # Cut 36: layer 36 runs a full indexer (no top-k crosses) and layers 39..71 read layer 35's KV record.
    assert pm.boundary_payload(pm.ML4, 36) == {"activation": act, "kv_record": 16 * 640 * 704}
    # Cut 34: layer 34 reuses the top-k in flight after layer 33 (2048 uint32 indices a row), which crosses.
    assert pm.boundary_payload(pm.ML4, 34) == {"activation": act, "topk": 2560 * 2048 * 4}
    assert pm.d2d_ns({"activation": act}) == pytest.approx(604_947.69, abs=0.01)  # 31,457,280 B at 52 B/ns
    assert pm.d2d_ns({"kv_record": 16 * 640 * 704}) == pytest.approx(343_283.81, abs=0.01)  # 7,208,960 B at 21 B/ns


def test_full_indexer_layers_per_stage():
    # From "F" x 17 + "SSFF" x 13 + "SSF": layers 0-16 full, then full at (i - 17) % 4 in {2, 3}, and 71.
    got = []
    for first, count in pm.SPLIT:
        layers = pm.layers_of(pm.ML4, first, count, first + count == 72)
        got.append(sum(la.full_indexer for la in layers))
    assert got == [25, 19]
    first_stage = pm.layers_of(pm.ML4, 0, 35, False)
    assert [la.kind for la in first_stage].count("dense") == 1
    last = pm.layers_of(pm.ML4, 35, 37, True)[-1]
    assert (last.index, last.kind, last.nope) == (71, "kv_only", True)
    # Each layer's KV ownership is the config's (costing drops a consumer's KV branch); 71, the KV-only tail, is one.
    layers = first_stage + pm.layers_of(pm.ML4, 35, 37, True)
    consumers = [la.index for la in layers if not la.owns_kv]
    assert consumers == [la.index for la in layers if not kv_sharing.owns_kv(pm.ML4, la.index)] and 71 in consumers


def test_glm53_full_attention_anchor_extrapolates_to_prefix_zero():
    # 2.16 - (5.99 - 2.16) / (512,000 - 51,200) x 51,200 = 1.734444
    assert pm.glm53_attention_anchor_ms() == pytest.approx({"shared": 1.47, "full": 1.734444}, abs=1e-6)


def test_ml4_full_attention_anchor_extrapolates_to_prefix_zero():
    # ML4's own full-indexer RoPE row: 1.91 - (6.14 - 1.91) / (512,000 - 51,200) x 51,200 = 1.91 - 4.23 / 9 = 1.44
    assert pm.ml4_attention_anchor_ms() == pytest.approx(1.44, abs=1e-6)
    # The anchor layer itself takes no delta; a full layer's NoPE / consumer variants take only theirs.
    anchor = pm.layers_of(pm.ML4, pm.ML4_MLA_ANCHOR_LAYER, 1, last_stage=False)[0]
    assert (anchor.full_indexer, anchor.nope, anchor.owns_kv) == (True, False, True)
    assert pm.ml4_full_delta_ms(anchor, pm.CENTRAL) == 0.0


@pytest.mark.parametrize("scenario", sorted(pm.SCENARIOS))
def test_the_glm53_calibration_solves_the_130w_periods(scenario):
    # A solver check, not a validation: one free number per measured period.
    sc = pm.SCENARIOS[scenario]
    fit = pm.fit_glm53(sc)
    periods = pm.glm53_periods_ms()
    assert periods[0] == pytest.approx(2560 / 24_668.5 * 1e3)
    for idx, m in periods.items():
        glm = max(pm.stage_time(pm.GLM53, f, c, idx * pm.CHUNK, sc, fit).total_ms for f, c in pm.GLM53_SPLIT)
        assert glm == pytest.approx(m, rel=1e-9)
    assert fit.depth_ms[0] == pytest.approx(0.0, abs=1e-9)
    by_prefix = [d for _, d in sorted(fit.depth_ms.items())]
    assert all(b >= a for a, b in zip(by_prefix, by_prefix[1:]))


def test_the_ml4_calibration_solves_its_two_calibration_probes():
    # A solver check, not a validation: excess_ms at the first probe, depth_ratio at the deepest.
    fit, glm = pm.fit_ml4(), pm.fit_glm53(pm.CENTRAL)
    periods = pm.ml4_periods_ms()
    for idx in (min(periods), max(periods)):
        ml4 = max(pm.stage_time(pm.ML4, f, c, idx * pm.CHUNK, pm.CENTRAL, glm, fit).total_ms for f, c in pm.SPLIT)
        assert ml4 == pytest.approx(periods[idx], rel=1e-9)
    # ~1.05 ms a layer the model names but does not attribute, and GLM-5.3's depth: 1.05 and 1.01 at cut 35 with the
    # full layers' top-k overlapped with the KV gather (tt_metal_tracker-5nmd.3.10) and the MoE block re-centred on
    # b09u08. Serial they were 1.15 and 1.49 with that block, 1.27 and 1.49 with its earlier c10u14 numbers (0.11 ms
    # faster a layer); 1.14 and 1.48 when the model borrowed GLM-5.3's attention.
    assert fit.excess_ms == pytest.approx(1.05, abs=0.1)
    assert fit.depth_ratio == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("prefix", [48_640, 519_680, 1_041_920])
def test_the_band_never_puts_depth_below_its_floor(prefix):
    # The overlapped floor at 1M: score 2.84 + (index-K gather 0.89 + KVPE gather 4.60) ms, top-k hidden, minus prefix 0.
    floor = pm.depth_floor_ms(pm.ML4, prefix)
    ops = {o.name: o.ideal_ns / 1e6 for o in pm.indexer_depth_ops(pm.ML4, prefix)}
    assert floor < sum(ops.values())
    for sc in pm.SCENARIOS.values():
        stage = pm.stage_time(pm.ML4, 0, 35, prefix, sc)
        assert stage.terms["depth"] / 25 >= floor - 1e-12
    assert pm.depth_floor_ms(pm.ML4, 1_041_920) == pytest.approx(2.84 + 0.89 + 4.60, abs=0.05)


def test_a_kv_consumer_saves_its_kv_branch():
    # Layer 39 reads layer 35's KV and has no kv_a; layer 3 is a NoPE full layer that owns its KV and is otherwise the
    # same. Central saves 2 ns per ideal ns. kv_a [2560, 6144] @ [6144, 576] replicated over TP is DRAM-bound:
    # 6144 x 576 x 1.0625 B + 640 x (6144 + 576) x 2 B = 3,760,128 + 8,601,600 = 12,361,728 B / 512 B/ns = 24,143.9 ns.
    consumer, owner = pm.Layer(39, "moe", True, nope=True, owns_kv=False), pm.Layer(3, "moe", True, nope=True)
    kv_a = 12_361_728
    delta = pm.ml4_full_delta_ms(consumer, pm.CENTRAL) - pm.ml4_full_delta_ms(owner, pm.CENTRAL)
    assert delta == pytest.approx(-2 * kv_a / 512 / 1e6, rel=1e-9)


def test_predictions_grow_with_context_and_the_band_brackets_the_centre():
    prev = 0.0
    for prefix in (0, 48_640, 256_000, 519_680, pm.MAX_PREFIX):
        p = pm.predict(prefix)
        lo, hi = p.band_ms
        assert lo <= p.period_ms() <= hi
        assert p.period_ms() >= prev
        prev = p.period_ms()


def test_refusals(expect_error):
    with expect_error(ValueError, "prefix"):
        pm.predict(-1)
    with expect_error(ValueError, "prefix"):
        pm.predict(pm.MAX_PREFIX + 1)
    with expect_error(ValueError, "prompt"):
        pm.ttft_s(1000, pm.CENTRAL)
    with expect_error(ValueError, "outside"):
        pm.layers_of(pm.ML4, 70, 3, True)


def test_splits_are_the_runners(monkeypatch):
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.runners.runner_utils import compute_layer_split

    # ML4's split is its manifest's PREFILL_PP_LAYER_COUNTS (the runner applies the manifest's env); GLM-5.3's is the
    # even one.
    manifest = Path(pm.__file__).parents[1] / "tt" / "runners" / "manifests" / "mistral_large_4_4x4.json"
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", json.loads(manifest.read_text())["env"]["PREFILL_PP_LAYER_COUNTS"])
    b = get_adapter("mistral_large_4").layer_split_boundaries(72)
    assert tuple(compute_layer_split(72, 2, b)) == pm.SPLIT
    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS")
    assert tuple(compute_layer_split(78, 2, get_adapter("glm_5_3").layer_split_boundaries(78))) == pm.GLM53_SPLIT


def test_anchors_are_the_in_tree_tables():
    from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import BLOCK_US
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import _TARGETS_MS

    assert pm.MOE_BLOCK_US["mistral_large_4"] == BLOCK_US["mistral_large_4-4x4-2560"]
    assert pm.MOE_BLOCK_US["glm_5_3"] == BLOCK_US["glm53-4x4-2560"]
    warm_traced, long_traced = 1, 3  # (warm untraced, warm traced, long untraced, long traced)
    rows = _TARGETS_MS["Galaxy 4x4"]
    assert pm.GLM53_MLA_4X4_MS["full"][0] == rows["glm_5_3"][warm_traced]
    # The long full point is the gathering one, no longer in the table: "Galaxy 4x4" "glm_5_3" long traced up to
    # 1575029e5d4 (#69249), before #68628 re-centred it to 3.56 ms for full-layer KV dispatch from 165K.
    assert pm.GLM53_MLA_4X4_MS["full"][1] == 5.99
    assert pm.GLM53_MLA_4X4_MS["shared"] == (
        rows["glm_5_3-no_indexer"][warm_traced],
        rows["glm_5_3-no_indexer"][long_traced],
    )
    assert pm.ML4_MLA_4X4_MS["full"] == (rows["mistral_large_4"][warm_traced], rows["mistral_large_4"][long_traced])
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import ML4_PERF_LAYER

    assert pm.ML4_MLA_ANCHOR_LAYER == ML4_PERF_LAYER
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import LONG_CACHE_TOKENS, WARM_CACHE_TOKENS

    assert (pm.MLA_WARM_PREFIX, pm.MLA_LONG_PREFIX) == (WARM_CACHE_TOKENS, LONG_CACHE_TOKENS)
    assert (pm.KVPE_ROW_BYTES, pm.INDEX_K_ROW_BYTES) == (704, 136)


# --- the model against measured ML4 probes ---------------------------------------------------------------------------
# Every measured number: the default cut 35, bh-glx-120-b09u08 at TDP limit 130 W (14 kW class), head 7a196529cc2
# (sparse MLA overlap), 2026-12-11, one run (pm.ML4_SC1_4X4_130W). Compared with the central prediction at the same power only; the GLM-5.3
# anchor is from another host (bh-glx-120-b06u02, 2026-12-09; module docstring, Hosts). Held-out probes are the ones the
# calibration did not use.
_HELD_OUT_CHUNKS = (19, 39, 100, 203)
_PROBE_CHUNKS = tuple(pm.ML4_SC1_4X4_130W["stage_ms"])

# Per-layer means (ms) of ack(i) - ack(i - 1) over each probe's 9-chunk window (5 at the request's edges), by layer
# kind, from the run's CHUNK_RETIRE layers= field. Acks are polled at ~1.07 ms, so a kind's mean is what is compared.
# Layer 0 (first ack) and 35 (inbound D2D and queues) are left out of every kind, and so is the KV-only layer 71: it
# measures 2.5-3.0 ms against 0.07 ms modelled, a fixed per-layer cost the model does not carry (module docstring,
# Not modelled), under 2% of stage 1, which the stage test still covers.
_LAYER_KINDS = {
    "stage 0 full rope": (1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 20, 24, 28, 32),
    "stage 0 full nope, owns KV": tuple(range(3, 32, 4)),
    "stage 0 shared": (17, 18, 21, 22, 25, 26, 29, 30, 33, 34),
    "stage 1 full rope": tuple(range(36, 69, 4)),
    "stage 1 full nope, KV consumer": tuple(range(39, 68, 4)),
    "stage 1 shared": tuple(i for i in range(37, 71) if (i - 17) % 4 in (0, 1)),
}
_LAYER_KIND_MS = {  # probe chunk 0, 19, 39, 100, 203, 407
    "stage 0 full rope": (3.68, 4.18, 4.68, 6.31, 8.84, 13.64),
    "stage 0 full nope, owns KV": (3.92, 4.19, 4.83, 6.58, 9.04, 13.78),
    "stage 0 shared": (3.26, 3.22, 3.28, 3.33, 3.33, 3.37),
    "stage 1 full rope": (4.34, 4.64, 5.36, 6.89, 9.33, 14.04),
    "stage 1 full nope, KV consumer": (4.07, 4.26, 4.79, 6.41, 8.76, 13.59),
    "stage 1 shared": (3.69, 3.61, 3.57, 3.70, 3.80, 3.82),
}
# The ML4 request's TTFT at the deepest probe (the request's first to the probe chunk's last layer ack), s.
_TTFT_S = {407: 105.150}
# Layer 35's gap minus the mean of its own kind on stage 0 (full NoPE, owns KV) at the probes where stage 1 is not
# queued (203, 407; at 100 it waits 73 ms for stage 0): the inbound activation at cut 35 plus the hand-off, ms.
_CUT_35_MS = (1.82, 1.94)


def _within_tolerance(predicted: float, measured: float) -> bool:
    return abs(predicted / measured - 1) <= pm.ACCEPTANCE_TOLERANCE


@pytest.mark.parametrize("chunk", _HELD_OUT_CHUNKS, ids=lambda c: f"chunk{c}")
def test_held_out_period_is_within_tolerance(chunk):
    # Observed (cut 35, 7a196529cc2): +1.5%, +10.2%, +7.4%, -0.2%. The @100k excess is the anchor's: GLM-5.3's period
    # grows faster below 100K than its full layers do, and the fit charges that to the full-layer depth. Measured,
    # stage 1 paces up to @100k (by 10.8 and 8.3 ms at @50k and @100k) and stage 0 from @252k; the model has stage 1 at
    # @50k and stage 0 from @100k.
    p = pm.predict(chunk * pm.CHUNK)
    measured = pm.ml4_periods_ms()[chunk]
    assert _within_tolerance(p.period_ms(), measured), (p.period_ms(), measured)
    if chunk >= 100:
        assert p.pacing_stage() == 0  # stage 0 holds 25 full-indexer layers against stage 1's 19


@pytest.mark.parametrize("chunk", _PROBE_CHUNKS, ids=lambda c: f"chunk{c}")
def test_both_stages_are_within_tolerance(chunk):
    # The stage split is never calibrated: each stage's working time (the model's stage time less its D2D) against the
    # stage's first-to-last layer acks. Observed within -1.9% .. +15.6% (stage 0 at @100k, the anchor's excess above).
    fit, ml4 = pm.fit_glm53(pm.CENTRAL), pm.fit_ml4()
    for (first, count), measured in zip(pm.SPLIT, pm.ML4_SC1_4X4_130W["stage_ms"][chunk]):
        st = pm.stage_time(pm.ML4, first, count, chunk * pm.CHUNK, pm.CENTRAL, fit, ml4)
        assert _within_tolerance(st.total_ms - st.terms["d2d"], measured), (first, st.total_ms, measured)


@pytest.mark.parametrize("kind", sorted(_LAYER_KINDS))
def test_layer_kinds_are_within_tolerance(kind):
    # Full vs shared indexer, NoPE, KV owner vs consumer, per stage, at every probe. A one-layer stage's time less its
    # D2D is the layer's. Observed within -8.2% (stage 1 full rope at @2k) .. +19.5% (stage 0 shared at @50k: the model
    # holds stage 0's shared layers 14-20% above their measured 3.2-3.4 ms at every probe).
    fit, ml4 = pm.fit_glm53(pm.CENTRAL), pm.fit_ml4()

    def layer_ms(i, prefix):
        st = pm.stage_time(pm.ML4, i, 1, prefix, pm.CENTRAL, fit, ml4)
        return st.total_ms - st.terms["d2d"]

    for chunk, measured in zip(_PROBE_CHUNKS, _LAYER_KIND_MS[kind]):
        predicted = statistics.fmean(layer_ms(i, chunk * pm.CHUNK) for i in _LAYER_KINDS[kind])
        assert _within_tolerance(predicted, measured), (chunk, predicted, measured)


def test_ttft_at_the_deepest_probe_is_within_tolerance():
    # 408 chunks; predicted 106.7 s against 105.2 s measured (+1.4%). Mostly the calibrated periods summed.
    chunk, measured = next(iter(_TTFT_S.items()))
    assert _within_tolerance(pm.ttft_s((chunk + 1) * pm.CHUNK, pm.CENTRAL), measured)


def test_the_cut_35_transfer_is_a_lower_bound():
    # The modelled D2D at cut 35 (the activation, 0.60 ms at the relay rate) is a floor: the measured inbound transfer
    # plus hand-off is 1.8-1.9 ms. The residual and excess carry the difference; it is under 1% of a period.
    modelled = pm.d2d_ns(pm.boundary_payload(pm.ML4, 35)) / 1e6
    assert modelled == pytest.approx(0.605, abs=0.001)
    assert all(modelled < m for m in _CUT_35_MS)
