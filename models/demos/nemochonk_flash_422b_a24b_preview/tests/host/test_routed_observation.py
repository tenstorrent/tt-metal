# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bind the route replay to one device timing and one reference input."""

import json

import pytest
import torch

from models.demos.nemochonk_flash_422b_a24b_preview.scripts import routed_observation as observed


@pytest.fixture
def sample(monkeypatch, tmp_path):
    monkeypatch.setattr(observed, "CHUNK", 3)
    ids = torch.tensor([list(range(511, 501, -1)), list(range(10)), list(range(100, 110))])
    weights = torch.linspace(0.05, 0.2, 30).reshape(3, 10).bfloat16()
    bits = weights.view(torch.int16).long()
    actual = torch.arange(3 * 5632).reshape(3, 5632).bfloat16().float()
    row = dict(block="moe", layer=38, start=2560, source="b" * 64)
    row.update({k: observed._digest(t) for k, t in zip(observed._FIELDS, (ids, bits, actual), strict=True)})
    return tmp_path, row, ids, bits, actual


def _save_log(folder, row):
    path = folder / "measured.log"
    path.write_text("Other diagnostic\nFlash block " + json.dumps(row) + "\n")
    return path


def test_checkpoint_ids_preserve_the_exact_bf16_weight_bits(sample, expect_error):
    folder, row, ids, bits, actual = sample
    observed.capture(*sample)
    log = _save_log(folder, row)
    routes, out, rec = observed.load_observation(folder, log, 38, 2560, row["source"])
    assert routes.shape == (3, 512) and routes.count_nonzero() == 30
    assert torch.equal(routes.gather(1, ids).bfloat16().view(torch.int16).long(), bits)
    assert torch.equal(out, actual)
    assert rec == row
    with expect_error(FileExistsError, "File exists"):
        observed.capture(*sample)


@pytest.mark.parametrize("field", ["logical_topk_sha256", "router_weights_sha256", "output_sha256"])
def test_log_checks_all_three_tensors(sample, field, expect_error):
    folder, row, *_ = sample
    observed.capture(*sample)
    row[field] = "0" * 64
    with expect_error(ValueError, "timing record"):
        observed.load_observation(folder, _save_log(folder, row), 38, 2560, row["source"])


def test_duplicate_or_unrelated_inputs_fail_closed(sample, expect_error):
    folder, row, *_ = sample
    observed.capture(*sample)
    log = _save_log(folder, row)
    with expect_error(ValueError, "one matching"):
        observed.load_observation(folder, log, 38, 2560, "a" * 64)
    other = dict(row, source="a" * 64)
    with expect_error(ValueError, "capture source"):
        observed.load_observation(folder, _save_log(folder, other), 38, 2560, other["source"])
    log = _save_log(folder, row)
    log.write_text(log.read_text() * 2)
    with expect_error(ValueError, "one matching"):
        observed.load_observation(folder, log, 38, 2560, row["source"])


@pytest.mark.parametrize(
    "field,value,message",
    [
        (0, 510, "distinct"),
        (0, 512, "distinct"),
        (1, 0x7FC0, "coefficient"),
        (1, 0xBF80, "coefficient"),
        (1, 0x10001, "coefficient"),
        (2, 0.123456, "BF16 MoE output"),
    ],
)
def test_invalid_captures_cannot_be_saved(sample, field, value, message, expect_error):
    folder, row, *values = sample
    values[field][0, 0] = value
    row[observed._FIELDS[field]] = observed._digest(values[field])
    with expect_error(ValueError, message):
        observed.capture(*sample)
    assert not list(folder.glob("*.safetensors"))


def _control():
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_precision import metrics

    x = torch.tensor([[2.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    shared = x + 1
    routes = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    measured = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.5]])

    class TwoExperts:
        _experts = NemoChonkReference._experts
        n_experts = 2
        clamp = 0

        def __init__(self):
            self.w = {3: {"experts": self}}

        def weight(self, expert, projection):
            return torch.eye(2) * (1 + expert if projection == "w2" else 1)

        def component(self, layer, name):
            assert layer == 3
            if name == "router":
                return lambda ctx, z: routes
            assert name in ("shared_mlp", "latent_down", "latent_up")
            return lambda ctx, z: z

    raw = x.square() * torch.tensor([[1.0], [1.0], [2.0]])
    replay = x.square() * torch.tensor([[1.0], [2.0], [1.0]]) + shared
    device = replay.clone()
    device[0, 0] += 1
    record = dict(matched=2, picks=3, output_sha256="a" * 64, **metrics(device, shared + raw))
    return (
        TwoExperts(),
        dict(shortcut=x, router=routes, shared_out=shared, ffn_norm=shared, routed_out=raw),
        (measured, device, record),
        replay,
    )


def test_route_replay_changes_ids_and_coefficients_independently():
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_precision import metrics, routing_controls

    ref, values, observed_case, expected = _control()
    _, device, record = observed_case
    scores = routing_controls(ref, 3, values, observed_case)
    assert scores["route_only"] == metrics(expected, values["shared_out"] + values["routed_out"])
    assert scores["device_vs_route_replay"] == metrics(device, expected)
    assert scores["device"] == {k: record[k] for k in ("pcc", "nrmse")}
    assert scores["changed_rows"] == 1 and scores["matched"] == 2
    assert scores["changed_error_fraction"] == pytest.approx(17 / 100)


@pytest.mark.parametrize("key", ["matched", "picks", "pcc", "nrmse"])
def test_disagreement_with_device_row_is_rejected(key, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_precision import routing_controls

    ref, values, observed_case, _ = _control()
    observed_case[-1][key] += 0.1
    with expect_error(ValueError, "device measurement"):
        routing_controls(ref, 3, values, observed_case)
