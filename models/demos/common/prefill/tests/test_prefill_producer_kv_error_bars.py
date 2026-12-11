# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The producer's opt-in per-layer KV error bars (PREFILL_KV_ERROR_BARS): PCC and NRMSE per cache half gated, gain
reported."""

import json
import math
import re
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.common.prefill.runners import prefill_producer
from models.demos.common.prefill.runners.kv_error_bars import KvErrorBars, bars_from_verdicts, half_errors, main
from models.demos.deepseek_v3_d_p.utils.test_utils import interleave_pe

ROWS, KV_LORA, ROPE, LAYERS = 64, 8, 4, 3


def _bar_file(tmp_path, layers: dict) -> KvErrorBars:
    path = tmp_path / "bars.json"
    path.write_text(json.dumps({"window": [0, ROWS], "layers": layers}))
    return KvErrorBars(path)


def test_half_errors_of_a_uniform_scale_by_hand():
    golden = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(3, 4)
    errors = half_errors(golden, 0.98 * golden)
    # ‖0.98y − y‖ / ‖y‖ = 0.02 and Σxy / Σyy = 0.98, whatever y is; a scale leaves PCC at 1.
    assert errors.pcc == pytest.approx(1.0, abs=1e-12)
    assert errors.nrmse == pytest.approx(0.02, abs=1e-12)
    assert errors.gain == pytest.approx(0.98, abs=1e-12)


def test_pcc_fails_a_swap_that_nrmse_allows_and_the_breach_carries_the_gain(tmp_path):
    # y = [1, 2, 3, 4] read back as [1, 2, 4, 3]: PCC = 4 / 5 = 0.8, NRMSE = sqrt(2 / 30) = 0.258, gain = 29 / 30.
    golden = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    swapped = torch.tensor([[1.0, 2.0, 4.0, 3.0]])
    bars = _bar_file(tmp_path, {"0": {h: {"pcc_min": 0.9, "nrmse_max": 0.3} for h in ("nope", "pe")}})
    errors = bars.check(0, ((golden, swapped), (golden, golden)))
    assert (errors["nope"].pcc, errors["nope"].gain) == (pytest.approx(0.8), pytest.approx(29 / 30))
    assert bars.failures == ["layer 0 nope PCC 0.800000 < 0.9 (gain 0.96667)"]
    assert bars.gain_summary() == "nope gain [0.96667, 0.96667], pe gain [1.00000, 1.00000]"


@pytest.mark.parametrize(
    "entry",
    [
        {"nope": {"pcc_min": 0.99, "nrmse_max": 0.1}},
        {h: {"pcc_min": 0.99, "nrmse_max": 0.1, "gain": [0.9, 1.1]} for h in ("nope", "pe")},
        {h: {"pcc_min": 1.01, "nrmse_max": 0.1} for h in ("nope", "pe")},
    ],
    ids=["missing-half", "gain-bar", "pcc-above-one"],
)
def test_a_malformed_bar_file_is_rejected(tmp_path, entry, expect_error):
    with expect_error(ValueError, "layer 0"):
        _bar_file(tmp_path, {"0": entry})


@pytest.mark.parametrize("window", [None, [32, 32], [-1, 8], [0.0, 8.0], [0, 8, 16]], ids=str)
def test_a_bar_file_without_a_window_is_rejected(tmp_path, window, expect_error):
    path = tmp_path / "bars.json"
    bar = {h: {"pcc_min": 0.99, "nrmse_max": 0.1} for h in ("nope", "pe")}
    path.write_text(json.dumps({"layers": {"0": bar}} | ({} if window is None else {"window": window})))
    with expect_error(ValueError, re.escape("'window': [start, end)")):
        KvErrorBars(path)


def test_the_window_maps_to_rows_of_a_covering_span_and_refuses_any_other(tmp_path, expect_error):
    path = tmp_path / "bars.json"
    bar = {h: {"pcc_min": 0.99, "nrmse_max": 0.1} for h in ("nope", "pe")}
    path.write_text(json.dumps({"window": [0, 7680], "layers": {"0": bar}}))
    bars = KvErrorBars(path)
    # The CI request scores [0, 7680) and a 1M request [0, 8192) of an 8193-token golden: both cover the window.
    assert bars.rows_of(0, 7680) == slice(0, 7680)
    assert bars.rows_of(0, 8192) == slice(0, 7680)
    # A windowed golden starting at position 512 holds the bars' rows from its row 0.
    path.write_text(json.dumps({"window": [512, 1024], "layers": {"0": bar}}))
    assert KvErrorBars(path).rows_of(256, 1024) == slice(256, 768)
    for start, length in ((0, 4096), (32, 8192), (8192, 4096)):
        with expect_error(
            ValueError, re.escape(f"derived on positions [0,7680) but this slot's KV check scores [{start},")
        ):
            bars.rows_of(start, length)


def test_an_all_zero_golden_half_has_no_pcc_or_gain_and_must_stay_zero(tmp_path):
    # A NoPE layer's pe half: zero in the golden, so only an exactly zero device half meets NRMSE <= 0.
    bars = _bar_file(
        tmp_path,
        {"0": {"nope": {"pcc_min": 0.99, "nrmse_max": 0.1}, "pe": {"pcc_min": None, "nrmse_max": 0}}},
    )
    golden = torch.cat([torch.arange(12.0).reshape(4, 3), torch.zeros(4, 2)], dim=-1)
    errors = bars.check(0, ((golden[:, :3], golden[:, :3]), (golden[:, 3:], golden[:, 3:])))
    assert (errors["pe"].pcc, errors["pe"].nrmse, errors["pe"].gain, bars.failures) == (None, 0.0, None, [])
    bars.check(0, ((golden[:, :3], golden[:, :3]), (golden[:, 3:], golden[:, 3:] + 1e-3)))
    assert bars.failures == ["layer 0 pe NRMSE inf > 0.0 (gain undefined)"]
    assert bars.verdict()["measured"]["0"]["pe"] == {"pcc": None, "nrmse": math.inf, "gain": None}


def test_bars_from_two_runs_hold_the_worst_error_with_headroom_by_hand(expect_error):
    def rank(layer, nope, pe):
        keys = ("pcc", "nrmse", "gain")
        return {"kv_error_bars": {"measured": {str(layer): {"nope": dict(zip(keys, nope)), "pe": dict(zip(keys, pe))}}}}

    runs = [
        [rank(0, (0.99, 0.02, 0.99), (0.999, 0.01, 1.0)), rank(1, (0.98, 0.1, 1.0), (None, 0.0, None))],
        [rank(0, (0.98, 0.04, 1.01), (0.999, 0.01, 1.0)), rank(1, (0.98, 0.1, 1.0), (None, 0.0, None))],
    ]
    layers = bars_from_verdicts(runs, error_factor=1.5)
    # nrmse_max = 1.5 x 0.04; 1 - pcc_min = 1.5 x (1 - 0.98). The gain has no bar.
    assert layers["0"]["nope"] == {"pcc_min": pytest.approx(0.97, abs=1e-6), "nrmse_max": 0.06}
    assert layers["0"]["pe"] == {"pcc_min": pytest.approx(0.9985, abs=1e-6), "nrmse_max": 0.015}
    assert layers["1"]["pe"] == {"pcc_min": None, "nrmse_max": 0.0}
    with expect_error(ValueError, "different layers"):
        bars_from_verdicts([runs[0], runs[1][:1]], error_factor=1.5)


class _Table:
    def num_configs(self):
        return 1

    def config_name(self, index):
        return "0"

    def lookup(self, layer, position, slot, config_id=0):
        return SimpleNamespace(device_group_index=0)

    def get_device_group(self, index):
        return SimpleNamespace(fabric_node_ids=[SimpleNamespace(mesh_id=0, chip_id=0)])


@pytest.fixture
def mla_slot(tmp_path, monkeypatch):
    """A three-layer MLA slot whose layer 2 KV is 2% too small: PCC cannot see it."""
    trace = tmp_path / "trace"
    (trace / "kv_cache").mkdir(parents=True)
    (trace / "metadata.json").write_text(json.dumps({"n_prompt_tokens": ROWS}))
    generator = torch.Generator().manual_seed(5)
    device = {}
    for layer in range(LAYERS):
        golden = torch.randn(ROWS, KV_LORA + ROPE, generator=generator)
        save_file({f"kv_post_transform_layer_{layer}": golden}, trace / "kv_cache" / f"layer_{layer}.safetensors")
        stored = torch.cat([golden[:, :KV_LORA], interleave_pe(golden[:, KV_LORA:])], dim=-1)
        device[layer] = stored * (0.98 if layer == 2 else 1.0)

    def read_slice(table, device_map, config_id, layer, slot_id, read_len, head_dim, decode, *, start=0):
        return device[layer][start:read_len], torch.ones(read_len - start, dtype=torch.bool)

    adapter = SimpleNamespace(
        name="deepseek_v3_d_p",
        model_config=SimpleNamespace(KV_LORA_RANK=KV_LORA, QK_ROPE_HEAD_DIM=ROPE),
        kv_pe_interleave=True,
    )
    monkeypatch.setattr(prefill_producer, "ADAPTER", adapter)
    monkeypatch.setattr(prefill_producer, "NUM_LAYERS", LAYERS)
    monkeypatch.setattr(prefill_producer, "MTP_LEVELS", 0)
    monkeypatch.setattr(prefill_producer, "_read_device_map", lambda *args, **kwargs: {(0, 0): 0})
    monkeypatch.setattr(prefill_producer, "_read_kv_slice_masked", read_slice)
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(tmp_path / "verdicts"))
    for knob in ("PREFILL_PCC_GOLDEN_LEN", "PREFILL_KV_ERROR_BARS", "PREFILL_DUMP_KV_DIR"):
        monkeypatch.delenv(knob, raising=False)

    def verify():
        stats = SimpleNamespace(resident={0: SimpleNamespace(real_len=ROWS)})
        ok = prefill_producer._verify_resident_slots(_Table(), stats, 0.99, {0: trace})
        return ok, json.loads((tmp_path / "verdicts" / "rank0.json").read_text())

    verify.device = device

    def bars(layers, nrmse_max=0.01, window=(0, ROWS)):
        path = tmp_path / "bars.json"
        bar = {"pcc_min": 0.999, "nrmse_max": nrmse_max}
        layer_bars = {str(layer): {"nope": bar, "pe": bar} for layer in layers}
        path.write_text(json.dumps({"window": list(window), "layers": layer_bars}))
        monkeypatch.setenv("PREFILL_KV_ERROR_BARS", str(path))
        return str(path)

    return verify, bars


def test_without_bars_the_verdict_is_pcc_only_and_blind_to_the_scale(mla_slot):
    verify, _ = mla_slot
    ok, verdict = verify()
    assert ok and verdict["ok"] is True
    assert verdict["per_cache"]["kvpe"] == pytest.approx(1.0, abs=1e-6)
    assert set(verdict) == {"rank", "ok", "min_pcc", "per_cache", "slots_checked", "threshold"}


def test_bars_fail_the_scaled_layer_and_name_it(mla_slot):
    verify, bars = mla_slot
    path = bars(range(LAYERS))
    ok, verdict = verify()
    assert not ok and verdict["ok"] is False
    assert verdict["per_cache"]["kvpe"] == pytest.approx(1.0, abs=1e-6)
    assert verdict["kv_error_bars"]["file"] == path
    assert verdict["kv_error_bars"]["window"] == [0, ROWS]
    assert verdict["kv_error_bars"]["layers"] == [0, 1, 2]
    assert verdict["kv_error_bars"]["failures"] == [
        "layer 2 nope NRMSE 0.02000 > 0.01 (gain 0.98000)",
        "layer 2 pe NRMSE 0.02000 > 0.01 (gain 0.98000)",
    ]
    assert verdict["kv_error_bars"]["measured"]["2"]["nope"]["gain"] == pytest.approx(0.98)


def test_bars_met_pass_and_a_layer_without_a_bar_fails(mla_slot):
    verify, bars = mla_slot
    bars(range(LAYERS), nrmse_max=0.03)
    ok, verdict = verify()
    assert ok and verdict["kv_error_bars"]["failures"] == []

    path = bars([0, 2], nrmse_max=0.03)
    ok, verdict = verify()
    assert not ok and verdict["kv_error_bars"]["failures"] == [f"layer 1: no bar in {path}"]


def test_a_model_off_the_mla_path_rejects_bars(mla_slot, monkeypatch, expect_error):
    _, bars = mla_slot
    monkeypatch.setattr(prefill_producer, "ADAPTER", SimpleNamespace(name="llama_3p1_8b"))
    with expect_error(ValueError, "only on the MLA KVPE cache, not llama_3p1_8b"):
        prefill_producer._read_slot_kv_and_check_pcc(
            _Table(), {}, 0, ROWS, None, error_bars=KvErrorBars(bars(range(LAYERS)))
        )


def test_bars_score_their_window_of_a_longer_request(mla_slot):
    # Layer 2's scale fault confined to positions [32, 64): bars derived on [0, 32) do not see it, bars on [32, 64) do.
    verify, bars = mla_slot
    verify.device[2][:32] /= 0.98
    bars(range(LAYERS), window=(0, 32))
    ok, verdict = verify()
    assert ok and verdict["kv_error_bars"]["window"] == [0, 32] and verdict["kv_error_bars"]["failures"] == []
    assert verdict["kv_error_bars"]["measured"]["2"]["nope"]["gain"] == pytest.approx(1.0)

    bars(range(LAYERS), window=(32, ROWS))
    ok, verdict = verify()
    assert not ok and verdict["kv_error_bars"]["failures"] == [
        "layer 2 nope NRMSE 0.02000 > 0.01 (gain 0.98000)",
        "layer 2 pe NRMSE 0.02000 > 0.01 (gain 0.98000)",
    ]


def test_bars_refuse_a_request_that_does_not_cover_their_window(mla_slot, expect_error):
    verify, bars = mla_slot
    path = bars(range(LAYERS), window=(0, 2 * ROWS))
    with expect_error(
        ValueError, re.escape(f"{path}: the bars were derived on positions [0,{2 * ROWS}) but this slot's KV")
    ):
        verify()


def test_the_refresh_cli_writes_the_runs_window_and_refuses_mixed_windows(tmp_path, expect_error):
    measured = {"0": {h: {"pcc": 0.99, "nrmse": 0.02, "gain": 1.0} for h in ("nope", "pe")}}

    def run(name, window):
        run_dir = tmp_path / name
        run_dir.mkdir()
        verdict = {"kv_error_bars": {"window": window, "measured": measured}}
        (run_dir / "rank0.json").write_text(json.dumps(verdict))
        return str(run_dir)

    a, b, c = run("a", [0, 7680]), run("b", [0, 7680]), run("c", [0, 8192])
    out = tmp_path / "bars.json"
    main([a, b, "--error-factor", "1.5", "--source", "test", "--out", str(out)])
    assert json.loads(out.read_text())["window"] == [0, 7680]
    assert KvErrorBars(out).rows_of(0, 8192) == slice(0, 7680)
    with expect_error(ValueError, "different windows"):
        main([a, c, "--error-factor", "1.5", "--source", "test", "--out", str(out)])


def test_the_whole_cache_pcc_keeps_the_full_span_while_the_bars_score_their_window(mla_slot):
    # Noise on layer 0's positions [40, 48), outside the bars' window [0, 32): the bars pass, the whole-cache PCC sees it.
    verify, bars = mla_slot
    verify.device[2][:] /= 0.98
    verify.device[0][40:48] = torch.randn(8, KV_LORA + ROPE, generator=torch.Generator().manual_seed(7))
    bars(range(LAYERS), window=(0, 32))
    ok, verdict = verify()
    assert verdict["kv_error_bars"]["failures"] == []
    assert verdict["kv_error_bars"]["measured"]["0"]["nope"]["pcc"] == pytest.approx(1.0, abs=1e-6)
    assert verdict["per_cache"]["kvpe"] < 0.99
    assert not ok and verdict["ok"] is False
