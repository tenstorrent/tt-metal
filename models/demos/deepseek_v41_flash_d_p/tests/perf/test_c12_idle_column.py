# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""C12.1 (CPU only, no device): the idle-column parser (tests/perf/c12_idle_column.py) on synthetic rows, and on the
kept profiles when they are on this host: test_kept_profiles writes results/C12.1_report.md (c12_report.md's text with
the rendered tables; a results/<task>_*.md is the gate's own output, F292 / F300, so the gate's test writes it).

    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_c12_idle_column.py
"""

import pytest

from models.demos.deepseek_v41_flash_d_p.tests.perf import c12_idle_column as c12


def test_classify():
    assert c12.classify("linear", "q_a") == "MM"
    assert c12.classify("experimental.minimal_matmul", "engram_kv") == "MM"
    assert c12.classify("bringup.sparse_sdpa", "attention") == "CAP"
    assert c12.classify("bringup.mhc_pre_xing_pack", "engram_add") == "CAP"
    assert c12.classify("bringup.mhc_pre_xing_pack", "attn_hc") == "DM"  # (P1.6d: 120 cores)
    assert c12.classify("bringup.ring_indexer_score_dsa", "indexer") == "PART"
    assert c12.classify("bringup.ring_indexer_score_dsa", "indexer", packed=True) == "CAP"
    assert c12.classify("bringup.moe_block.sparse_dispatch_2d", "experts") == "MOE"
    assert c12.classify("experimental.high_bw_all_gather", "compressor") == "CCL"
    assert c12.classify("experimental.all_to_all_async_generic", "engram_kv") == "CCL"
    assert c12.classify("untilize_with_unpadding", "attention") == "DM"
    assert c12.section_of("bringup.topk_large_indices", "indexer") == "indexer_topk"


def test_current_ms_substitutes_changed_projections():
    wqb = {"op": "linear", "shape": "256x1280 bfp8 · 1280x32768 bfp8", "calls": 1, "ms": 0.2524}
    assert c12.current_ms(wqb) == pytest.approx(4.13 / 21)
    assert c12.current_ms(wqb, packed=True) == pytest.approx(4.38 / 21)
    woa = {"op": "matmul", "shape": "8x256x4096 bfp8 · 8x4096x1024 bfp8", "calls": 1, "ms": 0.18}
    assert c12.current_ms(woa) == pytest.approx(0.1328)
    other = {"op": "linear", "shape": "256x5120 bf16 · 5120x32 bf16", "calls": 1, "ms": 0.017}
    assert c12.current_ms(other) == 0.017


def _ops():
    row = lambda op, shape, ms: {"op": op, "shape": shape, "calls": 1, "ms": ms}  # noqa: E731
    return {
        "L0.attention": [
            row("untilize_with_unpadding", "256x512 bf16", 0.02),
            row("experimental.high_bw_all_gather", "128x320 u8 · 4096x320 u8", 0.1),
            row("multiply", "256x1280 bf16 · 256x1280 bfp8", 0.004),
            row("linear", "256x1280 bfp8 · 1280x32768 bfp8", 0.25),
            row("bringup.rotary_embedding_indexed", "256x32768 bf16 · 256x64 bf16", 0.09),
            row("bringup.sparse_sdpa", "64x256x512 bf16", 0.5),
            row("bringup.rotary_embedding_indexed", "64x256x512 bf16 · 256x64 bf16", 0.08),
        ],
        "L0.q_a": [row("linear", "256x5120 bfp8 · 5120x1792 bfp8", 0.08)],
    }


def test_per_layer_marks_and_scale():
    old = c12.per_layer(_ops())
    att = old[(0, "attention")]
    assert att["_pre_wqb_ccl"] == pytest.approx(0.1)
    assert att["_pre_wqb_dm"] == pytest.approx(0.02)  # (q's multiply reads q: not movable)
    assert att["_wqb"] == pytest.approx(4.13 / 21)
    assert att["_rope_q"] == pytest.approx(0.09)  # the first rope after wq_b only
    cells, notes = c12.scale(old, {"attention": 2.0, "q_a": 0.08, "TOTAL": 2.1})
    a = cells[(0, "attention")]
    assert a["MM"] == pytest.approx(4.13 / 21)
    assert sum(a[c] for c in c12.CLASSES if c in a) == pytest.approx(2.0)  # the section adds up to today's time
    assert not notes


def test_realistic():
    assert c12.realistic(1.0, 0.0, 1.2) == pytest.approx(0.5)  # 2.4x on the column: half of it hides
    assert c12.realistic(0.1, 0.1, 10.0) == pytest.approx(0.2)  # plenty of cover: all of it
    assert c12.realistic(0.0, 1.0, 6.0) == pytest.approx(0.5)  # data movement 12x slower


def test_wide_cover_takes_what_the_layer_candidates_leave():
    old = c12.per_layer(_ops())
    cells, _ = c12.scale(old, {"attention": 2.0, "q_a": 0.08})
    cells[(1, "engram_rows")] = {"CCL": 0.3, "DM": 0.0}
    layers = c12.layer_table(cells)
    out = c12.candidates(cells, layers, "single8192")
    att = [c for c in out if c["what"].startswith("attention window")][0]
    assert att["saving_ub"] == pytest.approx(min(att["ms"], att["cover_idle"]))
    hist = [c for c in out if c["what"].startswith("history")]
    assert len(hist) == 3
    assert hist[0]["cover_left"]["ub"] <= hist[0]["cover_idle"] - att["saving_ub"] + 1e-9


@pytest.mark.skipif(not (c12.PROFILES / c12.OPS_8192).exists(), reason="the kept per-op profiles are not on this host")
def test_kept_profiles():
    res = c12.analyse()
    for k, r in res.items():
        c = r["classes"]
        assert c["MM"] > 0 and c["IDLE"] >= c["MM"], k
        assert 0 <= r["saving_real"] <= r["saving_ub"] + 1e-9, k
        assert r["saving_ub"] < r["total_now"], k
    assert res["single8192_p139264"]["classes"]["MM"] == pytest.approx(res["single8192_p1024000"]["classes"]["MM"])
    assert "## " not in c12.render(res).split("### Table 1")[0]
    text = c12.write_report(res)
    assert c12.MARK not in text and "### Table 3" in text and "## Answer" in text
