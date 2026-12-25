# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the CPU storage control independently of the full checkpoint."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from models.demos.nemochonk_flash_422b_a24b_preview.reference._bringup_interface import Step
from models.demos.nemochonk_flash_422b_a24b_preview.scripts import stored_replay
from models.demos.nemochonk_flash_422b_a24b_preview.tests import moe_reference


@pytest.mark.parametrize("bad", [torch.ones((2, 2)), torch.tensor([1.0, float("nan"), 3.0, 4.0])])
def test_reject_bad_record(bad, expect_error):
    good = torch.arange(4)
    with expect_error(ValueError, "Invalid comparison"):
        stored_replay.metrics(good, bad)
    with expect_error(ValueError, "Invalid comparison"):
        stored_replay.metrics(bad, good)


def test_scoring_retains_double_precision():
    # A one-unit change near 2**24 disappears if the scorer first casts to float32.
    expected = torch.tensor([2**24, 2**24 + 2, 2**24 + 4], dtype=torch.float64)
    actual = expected.clone()
    actual[0] += 1
    result = stored_replay.metrics(actual, expected)
    assert result["nrmse"] == pytest.approx(1 / expected.norm().item(), rel=1e-12, abs=0)
    assert result["pcc"] == pytest.approx(torch.corrcoef(torch.stack([actual, expected]))[0, 1].item(), rel=1e-12)


def test_prompt_tokens_requires_matching_manifests(tmp_path, monkeypatch, expect_error):
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "manifest.json"
    template = dict(inputs={"params": "hash"}, tokens=[4, 5, 6, 7], chunk_size=2)
    original = dict(template, profile=stored_replay.ORIGINAL_PROFILE)
    path.write_text(json.dumps(original))
    other = tmp_path / "stored"
    control = dict(template, profile=stored_replay.STORED_PROFILE, parent=stored_replay.fingerprint(path))
    monkeypatch.setattr(
        stored_replay, "terminal", lambda directory, **kwargs: (original if directory == raw else control, None)
    )
    assert stored_replay.prompt_tokens(raw) == ([4, 5, 6, 7], 2)
    assert stored_replay.prompt_tokens(raw, other) == ([4, 5, 6, 7], 2)
    with monkeypatch.context() as trial:
        trial.setitem(control, "profile", stored_replay.CALIBRATED_PROFILE)
        with expect_error(ValueError, "stored control"):
            stored_replay.prompt_tokens(raw, other)
    for field, wrong in (("tokens", [7, 6, 5, 4]), ("chunk_size", 4), ("inputs", {})):
        with monkeypatch.context() as trial:
            trial.setitem(control, field, wrong)
            with expect_error(ValueError, field):
                stored_replay.prompt_tokens(raw, other)
    with expect_error(ValueError, "raw checkpoint"):
        stored_replay.prompt_tokens(other, raw)
    with expect_error(ValueError, "stored control"):
        stored_replay.prompt_tokens(raw, raw)
    path.write_text("different parent")
    with expect_error(ValueError, "stored control"):
        stored_replay.prompt_tokens(raw, other)


@pytest.mark.parametrize("tail", [None, 1])
@pytest.mark.parametrize("fitted", [False, True, "corrected", "projected", "half-w1", "full-both"])
def test_stored_control_propagates_outputs_and_recomputes_routes(tmp_path, monkeypatch, expect_error, tail, fitted):
    recorded = []
    source = tmp_path / "original"
    source.mkdir()
    manifest = {"tokens": [0, 1, 2], "chunk_size": 2, "inputs": {}, "profile": "torch-fp32-bf16-weights-no-fp8"}
    if tail:
        manifest["layer_record_start"] = 2
    (source / "manifest.json").write_text(json.dumps(manifest))

    class Experts:
        def __init__(self, layer):
            self.layer = layer

        def weight(self, expert, projection):
            recorded.append((self.layer, expert, projection))
            return torch.tensor(1.9)

    class Ref:
        layer_ids = [3, 4]
        dtype, S = torch.float32, 1
        w = {i: {"experts": Experts(i)} for i in (3, 4)}
        ckpt = SimpleNamespace(close=lambda: None)

        def embed_weight(self):
            return torch.tensor([[1.0, 2.0], [2.0, 3.0], [1.0, 3.0]])

        def new_state(self, n):
            return {i: torch.zeros(2) for i in self.layer_ids}

        def block_graph(self, i):
            return [Step("router", ("in",), "router"), Step("experts", ("in", "router"), "out")]

        def chunk_context(self, layer, start, length, state):
            return state[layer]

        def component(self, layer, name):
            assert name == "router"

            def route(carry, x):
                carry.add_(x.sum(0))
                return torch.nn.functional.one_hot((x[:, 0] >= 2).long(), 2).float()

            return route

        def _experts(self, weights, x, router):
            assert torch.equal(router.argmax(1), (x[:, 0] >= 2).long())
            return x + weights["experts"].weight(0, "w1")

        def state_tensors(self, state, layer, length):
            return {"conv_state": state[layer]}

        def final_norm(self, x):
            return x

        def logits(self, x):
            return x

    ref = Ref()
    for start in (0, 2):
        x = ref.embed_weight()[start : start + 2].contiguous()
        save_file({"embed": x}, source / f"{start}-embed.safetensors")
        for i in ref.layer_ids:
            if tail and start == 0:
                continue
            save_file(
                {"out": x, "router": torch.ones_like(x), "post.conv_state": x.sum(0)},
                source / f"{start}-L{i}.safetensors",
            )
        save_file({"final_norm": x}, source / f"{start}-final_norm.safetensors")
        save_file({"logits": x[-1:]}, source / f"{start}-logits.safetensors")

    def source_manifest(path, *, layer_tail_chunks):
        assert path == source and layer_tail_chunks == tail
        return manifest, None

    monkeypatch.setattr(stored_replay, "terminal", source_manifest)
    monkeypatch.setattr(stored_replay, "NemoChonkReference", lambda spec: ref)
    monkeypatch.setattr(moe_reference, "_bfp4_round_trip", torch.floor)
    calibration = None
    packed = []
    conversion = fitted if fitted in stored_replay.CHECKPOINT_CONVERSIONS else None
    corrections = [(3, 8)] if fitted == "corrected" else []
    released = []
    if fitted:
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts import routed_calibration

        ref.cfg = {"ffn_layer_types": ["moe" if i in ref.layer_ids else "dense" for i in range(52)]}
        if not conversion:
            calibration = tmp_path / "calibration"
            calibration.mkdir()
            for i in ref.layer_ids:
                (calibration / f"{i}.safetensors").write_bytes(bytes([i]))

        def converted(layer):
            pairs = {0: {p: torch.tensor([[1.5]], dtype=torch.bfloat16) for p in ("w1", "w2")}}

            def weight(expert, projection):
                recorded.append((layer, expert, projection))
                return pairs[expert][projection]

            return SimpleNamespace(weight=weight, pairs=pairs, source=SimpleNamespace(n=1))

        def load_calibrated(model, layer, folder, original):
            assert model is ref and original == manifest and folder == calibration
            return converted(layer), stored_replay.fingerprint(folder / f"{layer}.safetensors")

        monkeypatch.setattr(routed_calibration, "load_calibrated", load_calibrated)
        monkeypatch.setattr(stored_replay, "verify_packing", lambda experts: packed.append(experts.pairs))

    if corrections or conversion in ("half-w1", "full-both"):
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts import routed_correction

        class Correction:
            def __init__(self, base, per_chip):
                self.base = base
                assert per_chip == (32 if conversion else 8)
                self.delta = {}
                released.append(self.delta)
                if conversion == "full-both":
                    self.down_k_blocks = 14
                    self.down_delta = {0: torch.tensor([[0.25]], dtype=torch.bfloat16)}
                    released.append(self.down_delta)

            def bind_down(self, digest):
                from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import PairedCorrection

                self.fitted = self.base
                return PairedCorrection.bind_down(self, digest)

            def prepare(self, owners):
                assert owners.shape == (16, 32)
                assert sorted(owners.flatten().tolist()) == list(range(512))
                self.delta[0] = torch.tensor([[0.125]], dtype=torch.bfloat16)

            def weight(self, expert, projection):
                return self.base.weight(expert, projection) + self.delta[expert]

        monkeypatch.setattr(routed_correction, "UpResiduals", Correction)

    if conversion:

        def from_checkpoint(weights, method):
            assert method == conversion
            obj = converted(weights["experts"].layer)
            return obj, Correction(obj, 32) if method in ("half-w1", "full-both") else None

        monkeypatch.setattr(stored_replay, "checkpoint_experts", from_checkpoint)
    dest = tmp_path / "stored"
    if tail:
        save_progress = stored_replay._save_progress

        def interrupt(*args):
            save_progress(*args)
            raise RuntimeError("Interrupted after first layer")

        with monkeypatch.context() as trial:
            trial.setattr(stored_replay, "_save_progress", interrupt)
            with expect_error(RuntimeError, "Interrupted after first layer"):
                stored_replay.record(
                    tmp_path,
                    source,
                    dest,
                    layer_tail_chunks=1,
                    checkpoint_layers=1,
                    calibration=calibration,
                    up_residuals=corrections,
                    conversion=conversion,
                )
        assert (dest / ".progress.safetensors").exists()
        options = dict(
            layer_tail_chunks=1,
            checkpoint_layers=1,
            resume=True,
            calibration=calibration,
            up_residuals=corrections,
            conversion=conversion,
        )
        if corrections:
            with expect_error(ValueError, "identical prompt"):
                stored_replay.record(tmp_path, source, dest, **{**options, "up_residuals": [(3, 12)]})
        if conversion:
            with expect_error(ValueError, "identical prompt"):
                stored_replay.record(tmp_path, source, dest, **{**options, "conversion": None})
        elif fitted:
            old = calibration / "3.safetensors"
            old.write_bytes(b"changed")
            with expect_error(ValueError, "identical prompt"):
                stored_replay.record(tmp_path, source, dest, **options)
            old.write_bytes(bytes([3]))
        stored_replay.record(tmp_path, source, dest, **options)
        assert not (dest / ".progress.safetensors").exists()
    else:
        stored_replay.record(
            tmp_path, source, dest, calibration=calibration, up_residuals=corrections, conversion=conversion
        )
    saved = json.loads((dest / "manifest.json").read_text())
    assert json.loads((dest / "metadata.json").read_text())["token_ids"] == saved["tokens"]
    if conversion:
        assert saved["routed_conversion"] == stored_replay.CHECKPOINT_CONVERSIONS[conversion]
        assert "calibration_sha256" not in saved and "up_residual_experts" not in saved
        assert packed == [{}, {}]
        assert released == [{}] * {"half-w1": 2, "full-both": 4}.get(conversion, 0)

        def uniform_manifest(path, *, layer_tail_chunks):
            assert layer_tail_chunks == tail and path in (dest, source)
            return (saved if path == dest else manifest), None

        monkeypatch.setattr(stored_replay, "terminal", uniform_manifest)

        def verify_profile():
            return stored_replay.checkpoint_replay(source, dest, ref.cfg, conversion, layer_tail_chunks=tail)

        raw, trial, hashes = verify_profile()
        assert raw == manifest and trial == saved and len(set(hashes.values())) == 1 and set(hashes) == {3, 4}
        for field, bad, reason in (
            ("routed_conversion", "plain", "recipe"),
            ("sources", {}, "recipe"),
            ("calibration_sha256", {}, "recipe"),
            ("owner_order", [], "recipe"),
            ("up_residual_experts", {"3": 8}, "recipe"),
            ("tokens", [1], "parent"),
        ):
            with monkeypatch.context() as edit:
                edit.setitem(saved, field, bad)
                with expect_error(ValueError, reason):
                    verify_profile()
    elif fitted:
        if corrections:
            assert saved["profile"] == stored_replay.CORRECTED_PROFILE
            assert saved["up_residual_experts"] == {"3": 8}
            assert len(saved["owner_order"]) == 16 and len(saved["owner_order"][0]) == 32
            assert released == [{}]
        else:
            assert saved["profile"] == stored_replay.CALIBRATED_PROFILE
            assert "up_residual_experts" not in saved
        assert saved["calibration_sha256"] == {
            str(i): stored_replay.fingerprint(calibration / f"{i}.safetensors") for i in ref.layer_ids
        }
        assert packed == [{}, {}]  # Both per-layer caches were released after the last chunk.

        def verified(path, *, layer_tail_chunks):
            assert layer_tail_chunks == tail and path in (dest, source)
            return (saved if path == dest else manifest), None

        monkeypatch.setattr(stored_replay, "terminal", verified)

        def check_trial():
            return stored_replay.fitted_replay(source, dest, calibration, ref.cfg, layer_tail_chunks=tail)

        raw, checked, digests = check_trial()
        assert raw == manifest and checked == saved and set(digests) == {3, 4}
        assert (digests[3] != digests[4]) == bool(corrections)
        for key, value, reason in [
            ("parent", "bad", "same raw checkpoint"),
            ("tokens", [15], "same raw checkpoint"),
            ("sources", {}, "sources changed"),
            ("calibration_sha256", {}, "calibration changed"),
            ("up_residual_experts", {"0": 8}, "Invalid fitted"),
            ("up_residual_experts", {"3": 33}, "Invalid fitted"),
            ("owner_order", [], "expert placement" if corrections else "without W1 corrections"),
            ("profile", stored_replay.STORED_PROFILE, "expert placement" if corrections else "without W1 corrections"),
        ]:
            with monkeypatch.context() as trial:
                trial.setitem(saved, key, value)
                with expect_error(ValueError, reason):
                    check_trial()
        first = dest / f"{2 if tail else 0}-L3.safetensors"
        data = load_file(first)
        save_file(data, first)
        with expect_error(ValueError, "Missing routed digest"):
            check_trial()
    else:
        assert saved["profile"] == "torch-fp32-bf16-weights-bfp4-b-routed"
        assert "calibration_sha256" not in saved
    assert len(saved["records"]) == (8 if tail else 10)
    assert saved.get("layer_record_start", 0) == (2 if tail else 0)
    assert recorded == [(i, 0, "w1") for i in ref.layer_ids for _ in range(2 if fitted else 1)]
    last = load_file(dest / "2-L4.safetensors")
    delta = 1.5 if fitted else 1.0
    extra = 0.125 if corrections or conversion in ("half-w1", "full-both") else 0
    second = extra if conversion in ("half-w1", "full-both") else 0
    assert torch.equal(last["out"], ref.embed_weight()[-1:] + 2 * delta + extra + second)
    assert torch.equal(last["post.conv_state"], (ref.embed_weight() + delta + extra).sum(0))
    assert last["router"].argmax(1).item() == 1
    assert torch.equal(load_file(dest / "2-logits.safetensors")["logits"], last["out"])


def test_paired_tail_keeps_explicit_coverage_for_both_replays(tmp_path, monkeypatch):
    original, stored = tmp_path / "original", tmp_path / "stored"
    original.mkdir()
    parent = original / "manifest.json"
    parent.write_text("parent")
    calls = []

    def terminal(root, *, layer_tail_chunks):
        calls.append((root, layer_tail_chunks))
        manifest = dict(tokens=[1, 2], inputs={}, chunk_size=1)
        if root == stored:
            manifest.update(profile=stored_replay.STORED_PROFILE, parent=stored_replay.fingerprint(parent))
        else:
            manifest.update(profile=stored_replay.ORIGINAL_PROFILE)
        return manifest, None

    monkeypatch.setattr(stored_replay, "terminal", terminal)
    assert stored_replay.prompt_tokens(original, stored, layer_tail_chunks=1) == ([1, 2], 1)
    assert calls == [(original, 1), (stored, 1)]


@pytest.mark.parametrize("corrections", [[(3, 0)], [(3, 33)], [(3, 8), (3, 4)], [(3, True)], [(False, 2)]])
def test_bad_residual_profile(corrections, tmp_path, expect_error):
    with expect_error(ValueError, "W1 corrections require calibration"):
        stored_replay.record(None, None, None, calibration=tmp_path, up_residuals=corrections)
    with expect_error(ValueError, "W1 corrections require calibration"):
        stored_replay.record(None, None, None, up_residuals=[(3, 8)])


def test_fitted_digest_checks_weights_and_placement(expect_error):
    base = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    pairs = {i: {"w1": base.clone(), "w2": base.T.contiguous().clone()} for i in range(2)}
    model = SimpleNamespace(pairs=pairs, source=SimpleNamespace(n=2))
    before = stored_replay.fitted_digest(model, {})
    first = stored_replay.fitted_digest(model, {0: base})
    second = stored_replay.fitted_digest(model, {1: base})
    assert len({before, first, second}) == 3
    pairs[1]["w2"][0, 0] = -1
    assert before != stored_replay.fitted_digest(model, {})
    with expect_error(ValueError, "verified BF16"):
        stored_replay.fitted_digest(model, {0: base.float()})


@pytest.mark.parametrize(
    "recipe,folder,extra", [("invalid", None, ()), ("projected", "calibration", ()), ("half-w1", None, [(3, 8)])]
)
def test_uniform_replay_rejects_mixed_recipes_before_loading(tmp_path, expect_error, recipe, folder, extra):
    with expect_error(ValueError, "uniform checkpoint conversion"):
        stored_replay.record(
            tmp_path, tmp_path, tmp_path / "result", conversion=recipe, calibration=folder, up_residuals=extra
        )
    assert not (tmp_path / "result").exists()
