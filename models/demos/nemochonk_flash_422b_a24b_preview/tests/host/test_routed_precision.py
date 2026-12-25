# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check projection attribution with the actual CPU expert loop."""

import json

import pytest
import torch
from safetensors.torch import save_file

from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts import block_inputs, routed_precision


class _OneExpert:
    _experts = NemoChonkReference._experts
    n_experts = 1
    clamp = 0

    def __init__(self):
        self.w = {3: {"experts": self}}

    def weight(self, expert, projection):
        assert expert == 0
        return torch.eye(2)

    def component(self, layer, name):
        assert layer == 3
        if name == "router":
            return lambda ctx, x: torch.ones(x.shape[0], 1)
        assert name in ("shared_mlp", "latent_down", "latent_up")
        return lambda ctx, x: x


def _packed(expert, projection):
    assert expert == 0
    return torch.eye(2) * {"w1": 2, "w2": 3}[projection]


def _values():
    x = torch.arange(1, 7).reshape(3, 2).float()
    return {
        "shortcut": x,
        "router": torch.ones(3, 1),
        "ffn_norm": x + 1,
        "shared_out": x + 1,
        "routed_out": x.square(),
        "routed_bfp4": 12 * x.square(),
    }


def test_optional_rounding_comparison_keeps_both_controls(expect_error):
    x = _values()
    ref = _OneExpert()
    base = routed_precision.compare(ref, 3, x, _packed)
    trial = routed_precision.compare(ref, 3, x, _packed, candidate_weight=ref.weight)
    assert trial.pop("rounding_trial") == {"pcc": 1.0, "nrmse": 0.0}
    assert trial == base
    x["routed_bfp4"][0, 0] += 1
    with expect_error(AssertionError, "Tensor-likes are not equal"):
        routed_precision.compare(ref, 3, x, _packed, candidate_weight=ref.weight)


def test_up_and_down_control_share_routes_and_include_shared_expert():
    inputs = _values()
    rows = routed_precision.compare(_OneExpert(), 3, inputs, _packed)
    # W1 precedes squared ReLU. W2 follows it. Normalization uses the full MoE.
    ref, shared = inputs["routed_out"], inputs["shared_out"]
    scale = float(ref.norm() / (shared + ref).norm())
    for key, multiplier in (("w1", 4), ("w2", 3), ("both", 12)):
        assert rows[key]["nrmse"] == pytest.approx((multiplier - 1) * scale)


def test_activation_packing_preserves_short_experts_routes_and_shared_output():
    # The first expert sees 35 rows and the second sees 17. Both need padding.
    # Distinct projection weights make confusing the two boundaries observable.
    rows = torch.randn(35, 32, generator=torch.Generator().manual_seed(91))
    routes = torch.tensor([[1.0, 0.0]] * 18 + [[0.25, 0.75]] * 17)

    class TwoExperts(_OneExpert):
        n_experts = 2

        def component(self, layer, name):
            if name == "router":
                return lambda ctx, x: routes
            return super().component(layer, name)

        def weight(self, expert, projection):
            return torch.eye(32) * (1 + expert if projection == "w1" else 3 - expert)

    def combine(x, after):
        first = after(x.relu().square()) * 3
        second = after((2 * x).relu().square()) * 2
        return first * routes[:, :1] + second * routes[:, 1:]

    raw = combine(rows, lambda x: x)
    shared = rows + 2
    values = dict(shortcut=rows, router=routes, ffn_norm=shared, shared_out=shared, routed_out=raw)
    observed = routed_precision.packing_controls(TwoExperts(), 3, values)
    assert observed.pop("assignments") == 52
    pack = routed_precision._bfp8_round_trip

    def bf16(x):
        return x.bfloat16().float()

    expected = {
        "input": combine(pack(rows), lambda x: x),
        "activation": combine(rows, pack),
        "both": combine(pack(rows), pack),
        "both_bf16": combine(bf16(rows), bf16),
    }
    for name, actual in expected.items():
        assert observed[name] == pytest.approx(routed_precision.metrics(shared + actual, shared + raw))
    assert observed["input"]["nrmse"] != observed["activation"]["nrmse"]


@pytest.mark.parametrize("field", ["router", "shared_out", "routed_out"])
def test_activation_packing_requires_the_original_fixture(field, expect_error):
    inputs = _values()
    inputs[field][0, 0] += 1
    with expect_error(AssertionError, "Tensor-likes are not equal"):
        routed_precision.packing_controls(_OneExpert(), 3, inputs)


def test_w1_path_excludes_padding_and_preserves_control_outputs():
    inputs = _values()
    base = routed_precision.compare(_OneExpert(), 3, inputs, _packed)
    traced = routed_precision.compare(_OneExpert(), 3, inputs, _packed, trace_w1=True)
    path = traced.pop("w1_path")
    assert base == traced
    assert path["assignments"] == 3 and path["changed_sign"] == 0.0
    assert path["pre"] == pytest.approx(1.0)
    for name in ("relu2", "weighted", "combined", "restored"):
        assert path[name] == pytest.approx(3.0)


def test_w1_path_checks_routes_and_counts_sign_changes(expect_error):
    trace = routed_precision._W1Path()
    rows = torch.tensor([1, 3])
    signals = torch.tensor([[1.0, -1.0], [2.0, 0.0]])
    with expect_error(ValueError, "Incomplete"):
        trace.report(None, None, None, None)
    trace.save(5, rows, signals, signals, signals)
    with expect_error(ValueError, "selected tokens"):
        trace.check(5, rows.flip(0), signals, signals, signals)
    trace.save(5, rows, signals, signals, signals)
    trace.check(5, rows, -signals, signals, signals)
    measured = trace.report(signals, signals, signals, signals)
    assert measured["changed_sign"] == 0.75
    assert measured["pre"] == 2 and measured["relu2"] == 0


@pytest.mark.parametrize("field", ["router", "shared_out", "routed_out", "routed_bfp4"])
def test_mismatched_baselines_are_rejected(field, expect_error):
    inputs = _values()
    inputs[field][0, 0] += 1
    with expect_error(AssertionError, "Tensor-likes are not equal"):
        routed_precision.compare(_OneExpert(), 3, inputs, _packed)


def test_shared_block_loader_checks_layer_start_and_checkpoint(tmp_path, expect_error):
    source = tmp_path / "params.json"
    source.write_text("{}")
    meta = dict(
        layer="3",
        start="2560",
        source="digest",
        checkpoint_inputs=json.dumps({source.name: block_inputs.fingerprint(source)}),
    )
    path = tmp_path / "2560-L3.safetensors"
    save_file(_values(), path, metadata=meta)
    values, digest = block_inputs.load_inputs(tmp_path, tmp_path, 3, 2560)
    assert digest == "digest" and torch.equal(values["shortcut"], _values()["shortcut"])
    for key in ("layer", "start"):
        save_file(_values(), path, metadata={**meta, key: "0"})
        with expect_error(ValueError, "different layer or start"):
            block_inputs.load_inputs(tmp_path, tmp_path, 3, 2560)
    save_file(_values(), path, metadata=meta)
    source.write_text("changed")
    with expect_error(ValueError, "Checkpoint mismatch"):
        block_inputs.load_inputs(tmp_path, tmp_path, 3, 2560)
