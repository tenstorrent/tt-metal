# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Keep independent calibration separate from the original Flash accuracy gates."""

from types import SimpleNamespace

import torch

from models.demos.nemochonk_flash_422b_a24b_preview.reference.golden import fingerprint
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_calibration import (
    CHUNK,
    CalibratedExperts,
    _fit,
    _samples,
    check_disjoint,
    load_calibrated,
    save_layer,
)
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_rounding import _closest_grid
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import verify_packing


def test_discrete_updates_preserve_grid_and_reduce_regularized_error():
    g = torch.Generator().manual_seed(407)
    w = torch.randn(32, 64, generator=g).bfloat16().float()
    basis = torch.randn(64, 12, generator=g)
    target = w @ basis + torch.randn(32, 12, generator=g) * 0.25
    original, step = _closest_grid(w)
    original = original.reshape_as(w)
    reg = 2.0 * basis.square().sum(1).mean()

    def loss(q):
        return (target - q @ basis).square().sum(1) + reg * (q - w).square().sum(1)

    fitted, _ = _fit(w, basis, target=target)
    assert torch.all(loss(fitted) <= loss(original) + 1e-4)
    assert loss(fitted).sum() < loss(original).sum()
    codes = fitted.view(2, 16, 64) / step
    assert torch.equal(codes, codes.round()) and codes.abs().max() <= 7
    assert torch.equal(_fit(w, basis, target=target)[0], fitted)
    assert torch.equal(_fit(w, basis.zero_())[0], original)


def test_sampling_sparse_and_unused_experts_is_stable():
    x = torch.arange(16).reshape(8, 2)
    routes = torch.zeros(8)
    assert torch.equal(_samples(x, routes, 4, 123), x[::2])
    routes[7] = 1
    sparse = _samples(x, routes, 4, 123)
    assert sparse.shape == (4, 2) and torch.equal(sparse[0], x[7])
    routes.fill_(1)
    random_state = torch.get_rng_state()
    actual = _samples(x, routes, 4, 123)
    assert torch.equal(actual, _samples(x, routes, 4, 123))
    assert torch.equal(random_state, torch.get_rng_state())


def test_fitted_pair_round_trips_in_donor_order(expect_error):
    g = torch.Generator().manual_seed(414)
    up = torch.randint(-6, 7, (2, 64, 32), generator=g).bfloat16() / 64
    down = torch.randint(-6, 7, (2, 32, 64), generator=g).bfloat16() / 64
    calls = []

    def weight(expert, projection):
        calls.append((expert, projection))
        return {"w1": up, "w2": down}[projection][expert]

    source = SimpleNamespace(n=2, weight=weight)
    latent = torch.randn(64, 32, generator=g)
    routes = torch.ones(64, 2)
    routes[:, 1] = 0  # Still check packing for the unused expert.
    fitted = CalibratedExperts(3, source, latent, routes, 16.0, rank=8, points=16)
    assert fitted.weight(1, "w2").shape == (32, 64)
    assert fitted.weight(0, "w1").dtype == torch.bfloat16
    verify_packing(fitted)
    assert calls == [(1, "w1"), (1, "w2"), (0, "w1"), (0, "w2")]
    with expect_error(ValueError, "valid routed expert"):
        fitted.weight(0, "gate")
    with expect_error(ValueError, "nonnegative"):
        CalibratedExperts(3, source, latent, -routes, 16.0, rank=8, points=16)
    with torch.inference_mode():
        fitted.pairs[1]["w1"][0, 0] = 1.015625
    with expect_error(ValueError, "changed fitted expert"):
        verify_packing(fitted)


def test_disjointness_catches_overlap_across_chunk_boundary(expect_error):
    tokens = torch.arange(CHUNK)[None]
    evaluation = list(range(CHUNK, CHUNK * 3))
    check_disjoint(tokens, evaluation)
    evaluation[CHUNK - 12 : CHUNK + 12] = tokens[0, -24:].tolist()
    with expect_error(ValueError, "overlaps"):
        check_disjoint(tokens, evaluation)
    with expect_error(ValueError, "full calibration"):
        check_disjoint(tokens[:, :-1], evaluation)


def test_calibration_manifest_and_routes(tmp_path, expect_error):
    weights = {"routed_expert_down_proj.weight": torch.empty(160, 16), "experts": SimpleNamespace(n=2)}
    ref = SimpleNamespace(ckpt=SimpleNamespace(path=tmp_path), w={3: weights}, top_k=1, n_experts=2, clamp=16)
    checkpoint = tmp_path / "params.json"
    checkpoint.write_text("{}")
    tokens = torch.arange(CHUNK)[None]
    evaluation = list(range(CHUNK, CHUNK * 2))
    manifest = dict(
        tokens=evaluation, inputs={"params.json": fingerprint(checkpoint)}, profile=ORIGINAL_PROFILE, chunk_size=CHUNK
    )
    routes = torch.zeros(1, CHUNK, 2)
    latent = torch.ones(1, CHUNK, 160)
    save_layer(tmp_path, 3, tokens, latent, routes, manifest["inputs"])
    with expect_error(ValueError, "Incomplete calibration"):
        load_calibrated(ref, 3, tmp_path, manifest)
    routes[..., 0] = 1
    save_layer(tmp_path, 3, tokens, latent, routes, manifest["inputs"])
    _, digest = load_calibrated(ref, 3, tmp_path, manifest)
    assert digest == fingerprint(tmp_path / "3.safetensors")
    second = dict(manifest, tokens=list(range(2 * CHUNK, 4 * CHUNK)))
    _, repeated = load_calibrated(ref, 3, tmp_path, manifest, second)
    assert repeated == digest
    with expect_error(ValueError, "overlaps"):
        load_calibrated(ref, 3, tmp_path, manifest, dict(second, tokens=tokens[0].tolist()))
    with expect_error(ValueError, "different checkpoint or layer"):
        load_calibrated(ref, 3, tmp_path, manifest, dict(second, inputs={"another": "checkpoint"}))
    with expect_error(ValueError, "original full-chunk"):
        load_calibrated(ref, 3, tmp_path, manifest, dict(second, profile="stored"))
    with expect_error(ValueError, "different checkpoint or layer"):
        load_calibrated(ref, 3, tmp_path, {**manifest, "inputs": {}})
    with expect_error(ValueError, "original full-chunk"):
        load_calibrated(ref, 3, tmp_path, {**manifest, "profile": "stored"})
    checkpoint.write_text("changed")
    with expect_error(ValueError, "Checkpoint mismatch"):
        load_calibrated(ref, 3, tmp_path, manifest)
