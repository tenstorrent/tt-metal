# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of the benchmark tooling (perf/): no device, no checkpoint weights.

Statistics and the noise-floor rule, the input-length cap, the golden guard, the Tracy report attribution and the
baseline / variant comparison, each on small synthetic data.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from models.demos.qwen38_flash_next.perf import analyze_profile, bench, compare, golden, instrument, stats


def test_summary_and_noise_floor():
    s = stats.summarize([100.0, 102.0, 98.0, 101.0, 99.0])
    assert s["median"] == 100.0 and s["n"] == 5
    assert s["spread_pct"] == pytest.approx(4.0)
    faster = stats.summarize([90.0, 91.0, 89.0, 90.0, 90.0])
    # Latency: lower is better, 10% faster beats a 4% noise floor.
    c = stats.compare("decode_ms_per_step", s, faster)
    assert c["verdict"] == "better" and c["delta_pct"] == pytest.approx(10.0)
    # Throughput: higher is better, so the same numbers are a regression.
    assert stats.compare("decode_tok_s_total", s, faster)["verdict"] == "worse"
    assert stats.compare("ttft_ms", s, stats.summarize([97.0, 99.0, 98.0]))["verdict"] == "within noise"


def test_effective_isl_respects_the_context(expect_error):
    assert bench.effective_isl(128, 128, 2048) == (128, None)
    assert bench.effective_isl(512, 128, 2048) == (512, None)
    isl, note = bench.effective_isl(2048, 128, 2048)
    assert isl == 1920 and "1920" in note
    # Prefill needs T < max_seq_len even with a single output token.
    assert bench.effective_isl(2048, 1, 2048)[0] == 1920
    # The default matrix: 4096 (above the QSA budget) + 128 output tokens fits the default 4224-position cache.
    assert bench.effective_isl(4096, 128, bench.MAX_SEQ_LEN) == (4096, None)
    with expect_error(ValueError, "is not a multiple of"):
        bench.effective_isl(100, 128, 2048)


def test_bench_text_is_local_and_long_enough():
    """The prompt text ships with the benchmark (no other model's asset) and holds the longest default input for
    every mesh row (~4.2 chars per token for this prose)."""
    assert bench.TEXT.parent == Path(bench.__file__).parent
    text = json.loads(bench.TEXT.read_text())[0]["prompt"]
    longest = max(int(x) for x in bench.parse_args([]).isl)
    assert len(text) > 4 * longest, f"{bench.TEXT.name}: {len(text)} chars, too short for {longest} tokens"


def test_with_users_takes_one_prompt_per_user():
    """One user per chip: a batch runs exactly its users' prompts (no padding rows)."""
    t = torch.arange(32 * 4).reshape(32, 4)
    assert torch.equal(bench.with_users(t, 2), t[:2])
    assert torch.equal(bench.with_users(t, 32), t)


def _golden_case(users=2, vocab=50, steps=4):
    g = torch.Generator().manual_seed(0)
    logits = {s: torch.randn(users, vocab, generator=g) for s in range(steps)}
    tokens = torch.stack([logits[s].argmax(-1) for s in range(steps)], dim=1)
    return {"input_ids": torch.randint(0, vocab, (users, 128), generator=g), "tokens": tokens, "logits": logits}


def test_guard_teacher_forces_and_checks():
    case = _golden_case()
    guard = golden.Guard(case, batch=8, min_pcc=0.99)
    ids = guard.input_ids()
    assert ids.shape == (8, 128) and torch.equal(ids[7], case["input_ids"][1])
    assert torch.equal(guard.next_tokens(1)[:2], case["tokens"][:, 1])
    for s in range(4):
        rows = torch.cat([case["logits"][s], torch.zeros(6, 50)])
        if s == 2:
            rows[0] = -rows[0]  # a wrong token and an anti-correlated row
        guard.check(s, rows)
    r = guard.result()
    assert r["first_token_mismatch_step"] == 2
    assert r["prefill_pcc"] == pytest.approx(1.0)
    assert r["min_pcc"] < 0 and not r["passed"]
    assert r["token_match_rate"] == pytest.approx(7 / 8)


def test_golden_round_trip(tmp_path):
    rec = golden.Recorder(torch.zeros(8, 128, dtype=torch.long), logit_steps=[0, 2])
    for s in range(3):
        # bf16-exact logits: the golden stores bf16, rounding must not move the argmax.
        rec.add(s, torch.randn(8, 50, generator=torch.Generator().manual_seed(s)).bfloat16().float())
    golden.save(tmp_path / "g.pt", {128: rec.case()}, source="test")
    case = golden.load(tmp_path / "g.pt")["cases"][128]
    assert case["tokens"].shape == (8, 3) and sorted(case["logits"]) == [0, 2]
    # A recorded run checks against itself.
    guard = golden.Guard(case, batch=8, min_pcc=0.99)
    for s in range(3):
        guard.check(s, case["logits"].get(s, torch.nn.functional.one_hot(case["tokens"][:, s], 50).float()))
    assert guard.result()["passed"] and guard.result()["token_match_rate"] == 1.0


def _ops_report():
    """Two chips, a prefill phase with a GDN region holding a matmul and an all-gather, and a decode phase.
    Firmware time is the kernel time + 100 ns, each op starts 1000 ns after the previous one ended (1 cycle = 1 ns),
    and GLOBAL CALL COUNT is unique per op and chip, as in a real report."""
    rows = []
    clock = {0: 0, 1: 0}

    def sp(code):
        rows.append({"OP CODE": f"{code}`", "OP TYPE": "signpost"})

    def op(code, call, kernel):
        for dev, slow in ((0, 1.0), (1, 1.5)):
            fw = kernel * slow + 100
            start = clock[dev] + 1000
            clock[dev] = start + fw
            rows.append(
                {
                    "OP CODE": code,
                    "OP TYPE": "tt_dnn_device",
                    "GLOBAL CALL COUNT": 2 * call + dev,
                    "DEVICE ID": dev,
                    "DEVICE KERNEL DURATION [ns]": kernel * slow,
                    "DEVICE FW DURATION [ns]": fw,
                    "DEVICE FW START CYCLE": start,
                    "DEVICE FW END CYCLE": start + fw,
                    "OP TO OP LATENCY [ns]": 1000,
                    "HOST DURATION [ns]": 5000,
                }
            )

    op("Warmup", 1, 9e9)  # outside any phase: ignored
    sp("QWEN38_PROFILE_BEGIN prefill")
    op("Embedding", 2, 1e5)
    sp("QWEN38_BEGIN gdn")
    op("MatmulDeviceOperation", 3, 1e6)
    op("ttnn::AllGatherAsync", 4, 2e5)
    sp("QWEN38_END gdn")
    sp("QWEN38_PROFILE_END prefill")
    sp("QWEN38_PROFILE_BEGIN decode")
    sp("QWEN38_BEGIN moe")
    op("MatmulDeviceOperation", 5, 3e5)
    sp("QWEN38_END moe")
    sp("QWEN38_PROFILE_END decode")
    return pd.DataFrame(rows)


def test_profile_attribution():
    phases = analyze_profile.attribute(_ops_report())
    assert set(phases) == {"prefill", "decode"}
    pre = analyze_profile.analyze_phase(phases["prefill"], wall_s=0.01)
    assert pre["device_programs_per_chip"] == 3 and pre["chips"] == 2
    # The all-gather inside the GDN region is charged to ccl; the slowest chip (1.5x) sets the module time.
    assert pre["modules"]["gdn"]["max_chip_ms"] == pytest.approx(1.5)
    assert pre["modules"]["ccl"]["max_chip_ms"] == pytest.approx(0.3)
    assert pre["modules"]["other"]["max_chip_ms"] == pytest.approx(0.15)
    top = pre["top_ops"][0]
    assert top["op"] == "MatmulDeviceOperation" and top["calls_per_chip"] == 1
    assert top["total_ms"] == pytest.approx(1.5)
    # Slowest chip: three ops of 1.5x kernel + 100 ns firmware each, two 1000 ns gaps between them.
    fw = 1.5 * (1e5 + 1e6 + 2e5) + 300
    assert pre["device_fw_ms"] == pytest.approx(fw / 1e6)
    assert pre["device_span_ms"] == pytest.approx((fw + 2000) / 1e6)
    assert pre["device_idle_ms"] == pytest.approx(0.002)
    assert pre["op_to_op_median_us"] == pytest.approx(1.0)
    assert pre["host_overhead_ms"] == pytest.approx(10.0 - pre["device_span_ms"])
    dec = analyze_profile.analyze_phase(phases["decode"])
    assert list(dec["modules"]) == ["moe"] and dec["host_overhead_ms"] is None
    assert "| gdn |" in analyze_profile.markdown({"phases": {"prefill": pre}})


def test_instrument_regions_nest():
    """Regions of a stand-in model (no TT-NN calls): the innermost one is current, layers are tagged."""
    from types import SimpleNamespace

    seen = []

    def probe(*_args, **_kwargs):
        seen.append((instrument._layer, instrument.current_module()))

    def obj(**methods):
        return SimpleNamespace(**methods)

    layer = obj(
        layer_idx=3,
        is_linear=False,
        ple=None,
        attn_hc=obj(forward_pre=probe, forward_post=probe),
        mlp_hc=obj(forward_pre=probe, forward_post=probe),
        attention=obj(forward_prefill=probe, forward_decode=probe),
        moe=obj(forward=probe),
    )
    layer.forward = lambda: (layer.attn_hc.forward_pre(), layer.attention.forward_decode(), layer.moe.forward())
    model = obj(_embed=probe, mixer=obj(mix=probe), layers=[layer])
    model._logits = lambda: (probe(), model.mixer.mix())
    instrument.instrument_model(model)
    instrument.instrument_model(model)  # idempotent
    model._embed()
    layer.forward()
    model._logits()
    assert seen == [
        (None, "embedding"),
        (3, "hyper_connection"),
        (3, "attention"),
        (3, "moe"),
        (None, "lm_head"),
        (None, "hyper_connection"),
    ]
    assert instrument.current_module() == "other"


def test_instrument_regions_cover_the_slot_layout():
    """One user per chip: the *_slots entry points, the per-user GDN prefill and the slot PLE get their regions too
    (else their device time lands in "other")."""
    from types import SimpleNamespace as obj

    seen = []

    def probe(*_args, **_kwargs):
        seen.append(instrument.current_module())

    hc = obj(forward_pre=probe, forward_post=probe)
    attention = obj(
        layer_idx=3,
        is_linear=False,
        ple=None,
        attn_hc=hc,
        mlp_hc=hc,
        attention=obj(forward_prefill_slots=probe, forward_decode_slots=probe),
        moe=obj(forward=probe),
    )
    gdn = obj(
        layer_idx=1,
        is_linear=True,
        ple=object(),
        attn_hc=hc,
        mlp_hc=hc,
        attention=obj(forward_prefill=probe, forward_decode=probe, forward_prefill_rows=probe),
        moe=obj(forward=probe),
        _ple_slots=probe,
    )
    for layer in (attention, gdn):
        layer.forward = lambda: None
    model = obj(_embed=probe, _logits=probe, mixer=obj(mix=probe), layers=[attention, gdn])
    instrument.instrument_model(model)
    attention.attention.forward_prefill_slots()
    attention.attention.forward_decode_slots()
    gdn.attention.forward_prefill_rows()
    gdn._ple_slots()
    assert seen == ["attention", "attention", "gdn", "ple_ngram"]


def test_ccl_pattern():
    for op in ("ttnn.all_gather", "ttnn.experimental.all_reduce_async", "AllToAllDispatchDeviceOperation"):
        assert instrument.is_ccl(op), op
    for op in ("ttnn.matmul", "ttnn.linear", "ttnn.embedding"):
        assert not instrument.is_ccl(op), op


def _results(path, label, decode_ms, pcc=0.99, n_layers=48):
    path.mkdir()
    runs = [{"decode_ms_per_step": v} for v in decode_ms]
    config = {
        "isl": 128,
        "batch": 8,
        "trace": "off",
        "n_layers": n_layers,
        "osl": 128,
        "status": "ok",
        "metrics": {"decode_ms_per_step": stats.summarize(decode_ms)},
        "accuracy": {"min_pcc": pcc, "passed": pcc >= 0.95},
        "runs": runs,
    }
    (path / "results.json").write_text(json.dumps({"label": label, "configs": [config]}))
    return path


def test_compare(tmp_path):
    base = _results(tmp_path / "base", "baseline", [1500, 1510, 1490, 1505, 1495])
    fast = _results(tmp_path / "fast", "fast", [1400, 1405, 1395, 1402, 1398])
    noisy = _results(tmp_path / "noisy", "noisy", [1495, 1500, 1490, 1505, 1498], pcc=0.9)
    compare.main([str(base), str(fast), str(noisy), "--out", str(tmp_path / "cmp")])
    rows = json.loads((tmp_path / "cmp/compare.json").read_text())
    by = {r["variant"]: r for r in rows}
    assert by["fast"]["metrics"]["decode_ms_per_step"]["verdict"] == "better"
    assert by["noisy"]["metrics"]["decode_ms_per_step"]["verdict"] == "within noise"
    assert "FAIL" in (tmp_path / "cmp/compare.md").read_text()


def test_single_repetition_has_no_noise_floor():
    one = stats.summarize([1400.0])
    c = stats.compare("decode_ms_per_step", stats.summarize([1500.0, 1510.0, 1490.0]), one)
    assert c["verdict"] == "no noise floor" and c["noise_floor_pct"] is None and c["delta_pct"] > 0


def test_compare_skips_other_stacks(tmp_path):
    base = _results(tmp_path / "base", "baseline", [1500, 1510, 1490])
    stack = _results(tmp_path / "stack", "stack", [180, 181, 182], n_layers=4)
    compare.main([str(base), str(stack), "--out", str(tmp_path / "cmp")])
    (row,) = json.loads((tmp_path / "cmp/compare.json").read_text())
    assert row["not_comparable"] == "n_layers 48 vs 4" and row["metrics"] == {}
    assert "not comparable" in (tmp_path / "cmp/compare.md").read_text()


def test_osl_must_leave_room_for_a_prefill(expect_error):
    assert bench.parse_args(["--osl", "1921", "--max-seq-len", "2048"]).osl == 1921
    # argparse exits with status 2 on a bad argument.
    with expect_error(SystemExit, "2"):
        bench.parse_args(["--osl", "1922", "--max-seq-len", "2048"])
    with expect_error(SystemExit, "2"):
        bench.parse_args(["--osl", "0"])


def test_trace_modes(expect_error):
    """Traced decode by default (as the server runs it), the profile too; --trace off for an eager decode."""
    assert bench.parse_args([]).trace == ["on"]
    assert bench.parse_args(["--profile"]).trace == ["on"]
    assert bench.parse_args(["--trace", "off"]).trace == ["off"]
    with expect_error(SystemExit, "2"):
        bench.parse_args(["--trace", "off,on"])


def test_profile_module_breakdown_by_op_shape_and_fidelity():
    # Two hyper-connection slices of different widths and a matmul inside the region, and an all-gather (ccl, left out).
    df = _ops_report()
    shape = {"MatmulDeviceOperation": ("4096[4096]", "320[320]", "320[320]", "10240[10240]")}
    extra = []
    for i, row in df.iterrows():
        y0, x0, y1, x1 = shape.get(row["OP CODE"], ("4096[4096]", "2560[2560]", "", ""))
        extra.append(
            {
                "INPUT_0_Y_PAD[LOGICAL]": y0,
                "INPUT_0_X_PAD[LOGICAL]": x0,
                "INPUT_1_Y_PAD[LOGICAL]": y1,
                "INPUT_1_X_PAD[LOGICAL]": x1,
                "MATH FIDELITY": "HiFi4",
            }
        )
    df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    pre = analyze_profile.analyze_phase(analyze_profile.attribute(df)["prefill"], modules_detail=("gdn",))
    (row,) = pre["module_ops"]["gdn"]
    assert row["op"] == "MatmulDeviceOperation" and row["shape"] == "4096x320 x 320x10240"
    assert row["fidelity"] == "HiFi4" and row["calls_per_chip"] == 1
    assert row["total_ms"] == pytest.approx(1.5) and row["share_pct"] == pytest.approx(100.0)
    assert "| `MatmulDeviceOperation` | 4096x320 x 320x10240 | HiFi4 |" in analyze_profile.markdown(
        {"phases": {"prefill": pre}}
    )
    # Without the shape columns (an older report) the rows still come out, with no shape.
    plain = analyze_profile.analyze_phase(analyze_profile.attribute(_ops_report())["prefill"], modules_detail=("gdn",))
    assert plain["module_ops"]["gdn"][0]["shape"] == ""
    assert analyze_profile.analyze_phase(analyze_profile.attribute(_ops_report())["prefill"])["module_ops"] == {}


def test_profile_without_device_cycles():
    """No firmware cycles in a phase (profiler buffers overflowed): the analysis reports what it can."""
    df = _ops_report()
    df["DEVICE FW START CYCLE"] = 0
    df["DEVICE FW END CYCLE"] = 0
    phase = analyze_profile.analyze_phase(analyze_profile.attribute(df)["decode"], wall_s=0.01)
    assert phase["device_span_ms"] is None and phase["critical_chip"] is None and phase["host_overhead_ms"] is None
    assert phase["modules"]["moe"]["max_chip_ms"] > 0
    assert "| moe |" in analyze_profile.markdown({"phases": {"decode": phase}})


def test_profile_needs_device_columns(expect_error):
    with expect_error(SystemExit, "no device data"):
        analyze_profile.attribute(_ops_report().drop(columns=["DEVICE FW START CYCLE"]))


def test_guard_fills_the_batch_not_the_mesh():
    """A batch smaller than the mesh gets exactly its users' prompts and teacher-forced tokens; a golden with fewer
    users than the batch repeats its last user up to the batch."""
    case = _golden_case(users=8)
    batch8 = golden.Guard(case, batch=8, min_pcc=0.99)
    assert batch8.input_ids().shape == (8, 128) and batch8.next_tokens(0).shape == (8,)
    small = _golden_case(users=2)
    batch3 = golden.Guard(small, batch=3, min_pcc=0.99)
    assert batch3.input_ids().shape == (3, 128) and torch.equal(batch3.input_ids()[2], small["input_ids"][1])


def test_l1_peak_keeps_the_worst_sample(monkeypatch):
    class View:
        def __init__(self, allocated, free):
            self.total_bytes_per_bank = 1 << 20
            self.total_bytes_allocated_per_bank = allocated
            self.largest_contiguous_bytes_free_per_bank = free

    views = iter([View(100, 900), View(300, 700), View(200, 600)])
    monkeypatch.setattr(instrument.ttnn, "get_memory_view", lambda mesh, buffer_type: next(views))
    peak = instrument.L1Peak(mesh=None)
    with instrument.region("moe"):
        for op in ("ttnn.matmul", "ttnn.all_to_all_combine_untilize", "ttnn.all_to_all_combine"):
            peak._sample(op)
    s = peak.summary()
    assert s["peak_allocated_per_bank_bytes"] == 300 and s["peak_at"] == [
        None,
        "moe",
        "ttnn.all_to_all_combine_untilize",
    ]
    assert s["min_largest_free_per_bank_bytes"] == 600 and s["min_free_at"][2] == "ttnn.all_to_all_combine"
    assert s["op_calls"] == 3 and "peak 0 of 1024 KiB" in peak.line()
