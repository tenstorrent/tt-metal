# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host tests of the Mistral Large 4 prefill performance model (utils/mistral_large_4_perf_model.py): hand-computed
op bounds, the layer schedule per stage, the GLM-5.3 anchor fit, the anchors against the in-tree tables they copy,
and refusals. No device."""

import pytest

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
    assert pm.boundary_payload(pm.ML4, 36) == {"activation": act, "kv_record": 16 * 640 * 704}  # 36 full; 35 -> 39
    assert pm.boundary_payload(pm.ML4, 18) == {"activation": act, "topk": 2560 * 2048 * 4}  # 18 reuses 17's top-k
    assert pm.boundary_payload(pm.ML4, 45) == {"activation": act, "topk": 2560 * 2048 * 4, "kv_record": 16 * 640 * 704}
    assert pm.d2d_ns({"activation": act}) == pytest.approx(604_947.69, abs=0.01)  # 31,457,280 B at 52 B/ns


@pytest.mark.parametrize(
    "layout, full_per_stage",
    [("8x9", [9, 8, 4, 5, 5, 4, 4, 5]), ("2x36", [26, 18])],
)
def test_full_indexer_layers_per_stage(layout, full_per_stage):
    # From "F" x 17 + "SSFF" x 13 + "SSF": layers 0-16 full, then full at (i - 17) % 4 in {2, 3}, and 71.
    got = []
    for first, count in pm.SPLITS[layout]:
        layers = pm.layers_of(pm.ML4, first, count, first + count == 72)
        got.append(sum(la.full_indexer for la in layers))
    assert got == full_per_stage
    first_stage = pm.layers_of(pm.ML4, 0, 9, False)
    assert [la.kind for la in first_stage].count("dense") == 1
    last = pm.layers_of(pm.ML4, 63, 9, True)[-1]
    assert (last.index, last.kind, last.owns_kv, last.nope) == (71, "kv_only", False, True)


def test_glm53_full_attention_anchor_extrapolates_to_prefix_zero():
    # 2.16 - (5.99 - 2.16) / (512,000 - 51,200) x 51,200 = 1.734444
    assert pm.glm53_attention_anchor_ms() == pytest.approx({"shared": 1.47, "full": 1.734444}, abs=1e-6)


@pytest.mark.parametrize("scenario", sorted(pm.SCENARIOS))
def test_the_calibration_solves_the_75w_periods(scenario):
    # A solver check, not a validation: one free number per measured period.
    sc = pm.SCENARIOS[scenario]
    fit = pm.fit_glm53(sc)
    periods = pm.glm53_periods_ms()
    assert periods[0] == pytest.approx(2560 / 22_583.0 * 1e3)
    for idx, m in periods.items():
        glm = max(pm.stage_time(pm.GLM53, f, c, idx * pm.CHUNK, sc, fit).total_ms for f, c in pm.GLM53_SPLIT)
        assert glm == pytest.approx(m, rel=1e-9)
    assert fit.depth_ms[0] == pytest.approx(0.0, abs=1e-9)
    by_prefix = [d for _, d in sorted(fit.depth_ms.items())]
    assert all(b >= a for a, b in zip(by_prefix, by_prefix[1:]))


def test_the_optimistic_depth_factor_is_the_130w_gate():
    # GLM-5.3 at @1020k with the 75 W depth x ~0.807 and the 75 W base: the CI gate's 2560 / 10,703 tok/s = 239.19 ms.
    assert pm.OPTIMISTIC.depth_factor == pytest.approx(0.807, abs=0.001)
    fit = pm.fit_glm53(pm.CENTRAL)
    ci = pm.GLM53_SC1_4X4_CI
    scaled = pm.Glm53Fit(
        fit.scenario, fit.residual_ms, {p: d * pm.OPTIMISTIC.depth_factor for p, d in fit.depth_ms.items()}
    )
    glm = max(
        pm.stage_time(pm.GLM53, f, c, ci["chunk"] * pm.CHUNK, pm.CENTRAL, scaled).total_ms for f, c in pm.GLM53_SPLIT
    )
    assert glm == pytest.approx(2560 / ci["tok_s"] * 1e3, rel=1e-9)


@pytest.mark.parametrize("prefix", [48_640, 519_680, 1_041_920])
def test_the_band_never_puts_depth_below_its_floor(prefix):
    # The overlapped floor at 1M: score 2.84 + (index-K gather 0.89 + KVPE gather 4.60) ms, top-k hidden, minus prefix 0.
    floor = pm.depth_floor_ms(pm.ML4, prefix)
    ops = {o.name: o.ideal_ns / 1e6 for o in pm.indexer_depth_ops(pm.ML4, prefix)}
    assert floor < sum(ops.values())
    for sc in pm.SCENARIOS.values():
        stage = pm.stage_time(pm.ML4, 0, 9, prefix, sc)
        assert stage.terms["depth"] / 9 >= floor - 1e-12
    assert pm.depth_floor_ms(pm.ML4, 1_041_920) == pytest.approx(2.84 + 0.89 + 4.60, abs=0.05)


def test_a_kv_consumer_saves_its_kv_branch():
    # Layer 39 reads layer 35's KV and has no kv_a; layer 3 is a NoPE full layer that owns its KV and is otherwise the
    # same. Central saves 2 ns per ideal ns. kv_a [2560, 6144] @ [6144, 576] replicated over TP is DRAM-bound:
    # 6144 x 576 x 1.0625 B + 640 x (6144 + 576) x 2 B = 3,760,128 + 8,601,600 = 12,361,728 B / 512 B/ns = 24,143.9 ns.
    consumer, owner = pm.Layer(39, "moe", True, nope=True, owns_kv=False), pm.Layer(3, "moe", True, nope=True)
    kv_a = 12_361_728
    delta = pm.attention_delta_ms(consumer, pm.CENTRAL) - pm.attention_delta_ms(owner, pm.CENTRAL)
    assert delta == pytest.approx(-2 * kv_a / 512 / 1e6, rel=1e-9)


@pytest.mark.parametrize("layout", sorted(pm.SPLITS))
def test_predictions_grow_with_context_and_the_band_brackets_the_centre(layout):
    prev = 0.0
    for prefix in (0, 48_640, 256_000, 519_680, pm.MAX_PREFIX):
        p = pm.predict(layout, prefix)
        lo, hi = p.band_ms
        assert lo <= p.period_ms() <= hi
        assert p.period_ms() >= prev
        prev = p.period_ms()


def test_refusals(expect_error):
    with expect_error(ValueError, "prefix"):
        pm.predict("8x9", -1)
    with expect_error(ValueError, "prefix"):
        pm.predict("8x9", pm.MAX_PREFIX + 1)
    with expect_error(ValueError, "layout"):
        pm.predict("8x4", 0)
    with expect_error(ValueError, "prompt"):
        pm.ttft_s(pm.ML4, pm.SPLITS["2x36"], 1000, pm.CENTRAL)
    with expect_error(ValueError, "outside"):
        pm.layers_of(pm.ML4, 70, 3, True)


def test_splits_are_the_runners(monkeypatch):
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.runners.runner_utils import compute_layer_split

    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS", raising=False)
    for layout, stages in pm.SPLITS.items():
        b = get_adapter("mistral_large_4").layer_split_boundaries(72)
        assert tuple(compute_layer_split(72, len(stages), b)) == stages
    assert tuple(compute_layer_split(78, 2, get_adapter("glm_5_3").layer_split_boundaries(78))) == pm.GLM53_SPLIT


def test_anchors_are_the_in_tree_tables():
    import json
    from pathlib import Path

    from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import BLOCK_US
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.test_sparse_mla_perf import _TARGETS_MS

    assert pm.MOE_BLOCK_US["mistral_large_4"] == BLOCK_US["mistral_large_4-4x4-sp0-2560"]
    assert pm.MOE_BLOCK_US["glm_5_3"] == BLOCK_US["glm53-4x4-sp1-2560"]
    warm_traced, long_traced = 1, 3  # (warm untraced, warm traced, long untraced, long traced)
    rows = _TARGETS_MS["Galaxy 4x4"]
    assert pm.GLM53_MLA_4X4_MS["full"] == (rows["glm_5_3"][warm_traced], rows["glm_5_3"][long_traced])
    assert pm.GLM53_MLA_4X4_MS["shared"] == (
        rows["glm_5_3-no_indexer"][warm_traced],
        rows["glm_5_3-no_indexer"][long_traced],
    )
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import LONG_CACHE_TOKENS, WARM_CACHE_TOKENS

    assert (pm.MLA_WARM_PREFIX, pm.MLA_LONG_PREFIX) == (WARM_CACHE_TOKENS, LONG_CACHE_TOKENS)
    assert (pm.KVPE_ROW_BYTES, pm.INDEX_K_ROW_BYTES) == (704, 136)
    baselines = json.loads(Path(pm.GLM53_SC1_4X4_CI["source"].split()[0]).read_text())["baselines"]
    ci = baselines["glm53"]["sc1_4x4"]
    assert ci["probe"] == "@1020k"
    expected = {"tok_s": "throughput_tok_s", "ttft_s": "ttft_s", "chunk_time_ms": "chunk_time_ms"}
    assert {k: pm.GLM53_SC1_4X4_CI[k] for k in expected} == {k: ci["14kw"][v] for k, v in expected.items()}
