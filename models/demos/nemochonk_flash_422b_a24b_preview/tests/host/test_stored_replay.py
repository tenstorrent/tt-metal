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


def test_checkpoint_replay_requires_original_profile(tmp_path, monkeypatch, expect_error):
    manifest = dict(tokens=[4, 5, 6, 7], chunk_size=2, profile=stored_replay.ORIGINAL_PROFILE)
    monkeypatch.setattr(stored_replay, "terminal", lambda *a, **kw: (manifest, None))
    assert stored_replay.checkpoint_replay(tmp_path, None, {}) == (manifest, None)
    manifest["profile"] = stored_replay.STORED_PROFILE
    with expect_error(ValueError, "raw checkpoint"):
        stored_replay.checkpoint_replay(tmp_path, None, {})


@pytest.mark.parametrize("tail", [None, 1])
def test_stored_control_propagates_outputs_and_recomputes_routes(tmp_path, monkeypatch, expect_error, tail):
    recorded = []
    source = tmp_path / "original"
    source.mkdir()
    manifest = {"tokens": [0, 1, 2], "chunk_size": 2, "inputs": {}, "profile": "torch-fp32-bf16-weights-no-fp8"}
    if tail:
        manifest["layer_record_start"] = 2
    (source / "manifest.json").write_text(json.dumps(manifest))

    class Ref:
        layer_ids = [3, 4]
        dtype, S = torch.float32, 1
        w = {i: {"experts": SimpleNamespace(layer=i)} for i in (3, 4)}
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
    packed = []
    ref.cfg = {"ffn_layer_types": ["moe" if i in ref.layer_ids else "dense" for i in range(52)]}

    def converted(layer):
        pairs = {0: {p: torch.tensor([[1.5]], dtype=torch.bfloat16) for p in ("w1", "w2")}}

        def weight(expert, projection):
            recorded.append((layer, expert, projection))
            return pairs[expert][projection]

        return SimpleNamespace(weight=weight, pairs=pairs, source=SimpleNamespace(n=1))

    monkeypatch.setattr(stored_replay, "verify_packing", lambda experts: packed.append(experts.pairs))
    monkeypatch.setattr(stored_replay, "CheckpointExperts", lambda weights: converted(weights["experts"].layer))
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
                )
        assert (dest / ".progress.safetensors").exists()
        options = dict(
            layer_tail_chunks=1,
            checkpoint_layers=1,
            resume=True,
        )
        with monkeypatch.context() as patch:
            threads = torch.get_num_threads()
            patch.setattr(torch, "get_num_threads", lambda: threads + 1)
            with expect_error(ValueError, "CPU math"):
                stored_replay.record(tmp_path, source, dest, **options)
        stored_replay.record(tmp_path, source, dest, **options)
        assert not (dest / ".progress.safetensors").exists()
    else:
        stored_replay.record(tmp_path, source, dest)
    saved = json.loads((dest / "manifest.json").read_text())
    assert json.loads((dest / "metadata.json").read_text())["token_ids"] == saved["tokens"]
    assert saved["cpu_math"] == stored_replay.cpu_math()
    assert saved["routed_conversion"] == stored_replay.RECIPE
    assert "calibration_sha256" not in saved and "up_residual_experts" not in saved
    assert packed == [{}, {}]

    def uniform_manifest(path, *, layer_tail_chunks):
        assert layer_tail_chunks == tail and path in (dest, source)
        return (saved if path == dest else manifest), None

    monkeypatch.setattr(stored_replay, "terminal", uniform_manifest)

    def verify_profile():
        return stored_replay.checkpoint_replay(source, dest, ref.cfg, layer_tail_chunks=tail)

    raw, hashes = verify_profile()
    assert raw == manifest and len(set(hashes.values())) == 1 and set(hashes) == {3, 4}
    for field, bad, reason in (
        ("routed_conversion", "plain", "recipe"),
        ("sources", {}, "recipe"),
        ("calibration_sha256", {}, "recipe"),
        ("owner_order", [], "recipe"),
        ("up_residual_experts", {"3": 8}, "recipe"),
        ("tokens", [1], "parent"),
        ("chunk_size", 4, "parent"),
        ("inputs", {"params": "changed"}, "parent"),
        ("layer_record_start", 7, "parent"),
        ("parent", "different", "parent"),
        ("profile", "legacy", "recipe"),
    ):
        with monkeypatch.context() as edit:
            edit.setitem(saved, field, bad)
            with expect_error(ValueError, reason):
                verify_profile()
    assert len(saved["records"]) == (8 if tail else 10)
    assert saved.get("layer_record_start", 0) == (2 if tail else 0)
    assert recorded == [(i, 0, "w1") for i in ref.layer_ids for _ in range(2)]
    last = load_file(dest / "2-L4.safetensors")
    delta = 1.5
    assert torch.equal(last["out"], ref.embed_weight()[-1:] + 2 * delta)
    assert torch.equal(last["post.conv_state"], (ref.embed_weight() + delta).sum(0))
    assert last["router"].argmax(1).item() == 1
    assert torch.equal(load_file(dest / "2-logits.safetensors")["logits"], last["out"])


def test_conversion_digest_binds_matrix_and_order(expect_error):
    base = torch.tensor([[1.0]], dtype=torch.bfloat16)
    pair = {"w1": base, "w2": base + 1}
    model = SimpleNamespace(source=SimpleNamespace(n=1), pairs={0: pair})
    before = stored_replay.conversion_digest(model)
    pair["w1"], pair["w2"] = pair["w2"], pair["w1"]
    assert before != stored_replay.conversion_digest(model)
    pair["w2"] = base.float()
    with expect_error(ValueError, "BF16 representation"):
        stored_replay.conversion_digest(model)
