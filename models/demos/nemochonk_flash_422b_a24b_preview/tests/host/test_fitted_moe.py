# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise trial-only weight loading without allocating a mesh or checkpoint."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import fitted_digest
from models.demos.nemochonk_flash_422b_a24b_preview.tests import fitted_moe as loader
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE


def test_resident_profile_keeps_fixed_slots_per_chip(expect_error):
    counts = {i: loader.up_residual_count(i, "resident", fitted=True, cached=False) for i in range(52)}
    assert {i: n for i, n in counts.items() if n} == {32: 8, 33: 8, 34: 8, 37: 8, 38: 12, 40: 4, 41: 8, 42: 8}
    assert sum(counts.values()) * (1536 * 7168 // 1024) * 576 == 378 << 20
    assert loader.up_residual_count(38, "0", fitted=False, cached=True) == 0
    assert loader.up_residual_count(38, "6", fitted=True, cached=False) == 6
    for value in ("-1", "33", "invalid"):
        with expect_error(ValueError, "corrected local experts"):
            loader.up_residual_count(38, value, fitted=True, cached=False)
    for value in ("resident", "4"):
        for fitted, cached in ((True, True), (False, False)):
            with expect_error(ValueError, "require calibration"):
                loader.up_residual_count(3, value, fitted=fitted, cached=cached)


def test_resident_conversion_has_one_weight_source(expect_error):
    def mode(rank, conversion="half-w1", calibrated=False, cached=False, selection=None):
        return loader.resident_conversion(rank, conversion, calibrated=calibrated, cached=cached, selection=selection)

    for rank in (0, 1):
        assert mode(rank) == "half-w1"
        for name in ("half-both", "wide-both", "full-both"):
            assert mode(rank, name) == name
            with expect_error(ValueError, "uncached checkpoint"):
                mode(rank, name, cached=True)
            with expect_error(ValueError, "uncached checkpoint"):
                mode(rank, name, calibrated=True)
        for override in (dict(calibrated=True), dict(cached=True)):
            with expect_error(ValueError, "uncached checkpoint"):
                mode(rank, **override)
        with expect_error(ValueError, "overrides"):
            mode(rank, selection="resident")
    assert mode(1, None, calibrated=True) is None
    assert mode(1, "plain", calibrated=True, cached=True) is None
    for args in ((0, None, True), (1, "projected"), (1, None)):
        with expect_error(ValueError, "lower-stage profile"):
            mode(*args)
    with expect_error(ValueError, "rank 0 or 1"):
        mode(2)


def _weights():
    return {
        "gate.weight": torch.zeros(512, 1),
        "router_biases": torch.zeros(512),
        "experts": object(),
        "shared_experts.w1.weight": None,
        "shared_experts.w2.weight": None,
        "routed_expert_down_proj.weight": None,
        "routed_expert_norm.weight": None,
        "routed_expert_up_proj.weight": None,
    }


def _candidate():
    w = torch.ones(1, 1, dtype=torch.bfloat16)
    return SimpleNamespace(source=SimpleNamespace(n=512), pairs={e: {"w1": w, "w2": w} for e in range(512)})


@pytest.mark.parametrize(
    "count,conversion", [(0, None), (4, None), (0, "projected"), (32, "half-w1"), (32, "full-both")]
)
def test_trial_layer_verifies_before_upload_and_releases_afterward(
    tmp_path, monkeypatch, expect_error, count, conversion
):
    mesh = SimpleNamespace(shape=(4, 4))
    ref = SimpleNamespace(w={40: _weights()})
    before = ref.w[40]["experts"]
    plain = FlashMoE(
        mesh, 40, ref.w[40], cache_path=tmp_path, combine_landing="shared_flat_cores", pin_two_experts=True
    )
    layer = SimpleNamespace(layer=40, feed_forward=plain, ffn="moe")
    runtime = SimpleNamespace(ref=ref, model=SimpleNamespace(layers=[SimpleNamespace(ffn="dense"), layer]))
    fitted = []
    extra = {}
    down = {}
    verified = []
    uploads = []

    def load(model, i, folder, *prompts):
        assert model is ref and i == 40 and folder == tmp_path and prompts == ("primary", "second")
        fitted.append(_candidate())
        return fitted[-1], "calibration"

    def prepare(correction, owners):
        assert correction.per_chip == count
        for e in owners[:, :count].flatten().tolist():
            correction.delta[e] = torch.ones((1, 1), dtype=torch.bfloat16)
            if conversion == "full-both":
                down[e] = torch.full((1, 1), 0.5, dtype=torch.bfloat16)
        return owners

    def upload(moe, block):
        assert not plain._routed_w and plain.cache == tmp_path
        assert moe.cache is None and moe.options.up_residual_experts == count
        assert moe.options.up_residual_k_blocks == {"half-w1": 3, "full-both": 6}.get(conversion, 0)
        assert moe.options.down_residual_k_blocks == (14 if conversion == "full-both" else 0)
        assert len(down) == (512 if conversion == "full-both" else 0)
        assert moe.options.pin_two_experts and moe.options.combine_landing == "shared_flat_cores"
        assert fitted[-1].pairs and verified[-1] is fitted[-1]
        assert len(extra) == 16 * count
        assert block == (2560, 1)
        moe._routed_w["F1"] = "loaded"
        uploads.append(moe)

    monkeypatch.setattr(loader, "load_calibrated", load)
    monkeypatch.setattr(loader, "verify_packing", verified.append)
    monkeypatch.setattr(
        loader,
        "UpResiduals",
        lambda w, k: SimpleNamespace(
            per_chip=k,
            fitted=w,
            delta=extra,
            prepare=lambda ids: prepare(SimpleNamespace(per_chip=k, delta=extra), ids),
        ),
    )
    monkeypatch.setattr(FlashMoE, "_block", lambda self, *args: args)
    monkeypatch.setattr(FlashMoE, "_weights", upload)
    profile = {"calibration_sha256": {"40": "calibration"}, "up_residual_experts": {"40": count} if count else {}}
    if conversion:

        def from_checkpoint(weights, recipe):
            assert recipe == conversion and weights is ref.w[40]
            obj = _candidate()
            fitted.append(obj)
            correction = loader.UpResiduals(obj, count) if count else None
            if correction:
                correction.k_blocks = 3
                if conversion == "full-both":
                    correction.k_blocks = 6
                    correction.down_k_blocks = 14
                    correction.down_delta = down
                    correction.bind_down = lambda digest: digest + "-both"
            return obj, correction

        monkeypatch.setattr(loader, "checkpoint_experts", from_checkpoint)
        profile = {"routed_conversion": loader.CHECKPOINT_CONVERSIONS[conversion]}
    valid = {e: torch.ones((1, 1), dtype=torch.bfloat16) for e in range(512) if e % 32 < count}
    digests = {40: fitted_digest(_candidate(), valid)}
    if conversion == "full-both":
        digests[40] += "-both"
    replay = ("primary", profile, digests)
    folder = None if conversion else tmp_path

    def materialize():
        loader.prepare_trial(runtime, folder, replay, "second", conversion=conversion)

    invalid = [(digests, 40, "residual tensors changed")]
    if conversion:
        invalid.append((profile, "routed_conversion", "same uniform"))
        invalid.append((profile, "up_residual_experts", "same uniform"))
        with expect_error(ValueError, "requires its conversion"):
            loader.prepare_trial(runtime, None, replay)
    else:
        invalid.append((profile["calibration_sha256"], "40", "Changed calibration"))
    for field, key, message in invalid:
        with monkeypatch.context() as trial:
            trial.setitem(field, key, "wrong")
            with expect_error(ValueError, message):
                materialize()
            assert not uploads and layer.feed_forward is plain
    materialize()
    assert uploads == [layer.feed_forward]
    assert ref.w[40]["experts"] is before and not extra and not down
    assert verified and all(not model.pairs for model in verified)
    with expect_error(ValueError, "unused BFP4_B"):
        materialize()
