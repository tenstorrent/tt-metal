# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check reference inputs, recording, resumption and replay with small tensors."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash import golden
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import token_hash
from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.graph import Step
from models.demos.deepseek_v3_d_p.scripts.mistral_5_flash.retokenize_prompt import convert_prompt
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layer_state import value_projections
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layers import resident_replay as resident
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import metrics


@pytest.mark.parametrize("bad", [torch.ones((2, 2)), torch.tensor([1.0, float("nan"), 3.0, 4.0])])
def test_reject_bad_record(bad, expect_error):
    good = torch.arange(4)
    with expect_error(ValueError, "Invalid comparison"):
        metrics(good, bad)
    with expect_error(ValueError, "Invalid comparison"):
        metrics(bad, good)


def test_scoring_retains_double_precision():
    # A one-unit change near 2**24 disappears if the scorer first casts to float32.
    expected = torch.tensor([2**24, 2**24 + 2, 2**24 + 4], dtype=torch.float64)
    actual = expected.clone()
    actual[0] += 1
    result = metrics(actual, expected)
    assert result["nrmse"] == pytest.approx(1 / expected.norm().item(), rel=1e-12, abs=0)
    assert result["pcc"] == pytest.approx(torch.corrcoef(torch.stack([actual, expected]))[0, 1].item(), rel=1e-12)


class TinyReference(golden.NemoChonkReference):
    """Keep the real graph runner and recorder, with a small causal running sum."""

    def __init__(self, checkpoint, *, fp8_diagnostic=False):
        self.dtype = torch.float32
        self.S, self.H = 3, 2
        self.cfg = {"max_position_embeddings": 8, "vocab_size": 5}
        self.layer_ids = [0, 1]
        self.ckpt = SimpleNamespace(close=lambda: None)
        self.w = {i: {} for i in self.layer_ids}

    def new_state(self, length):
        return SimpleNamespace(layers={i: torch.zeros(2) for i in self.layer_ids})

    def state_tensors(self, state, layer, length):
        return {"sum": state.layers[layer].clone()}

    def load_state(self, state, layer, tensors, length):
        state.layers[layer].copy_(tensors["sum"])

    def embed_weight(self):
        return torch.arange(10).reshape(5, 2).float()

    def block_graph(self, layer):
        return [Step("mix", ("in",), "out")]

    def component(self, layer, name):
        def mix(ctx, x):
            assert x.shape[0] == ctx.length * self.S
            out = x.cumsum(dim=0) + ctx.state
            ctx.state.copy_(out[-1])
            return out

        return mix

    def final_norm(self, h):
        return h.reshape(-1, self.S, self.H).mean(dim=1)

    def logits(self, x):
        return x @ self.embed_weight().T


def test_layer_major_matches_every_retained_chunk_major_record(tmp_path, monkeypatch):
    monkeypatch.setattr(golden, "NemoChonkReference", TinyReference)
    full, tail = tmp_path / "all", tmp_path / "tail"
    for path, retain in [(full, None), (tail, 2)]:
        golden.record(tmp_path, path, [1, 2, 3, 4, 1], 2, layer_tail_chunks=retain, layer_records_only=True)
    manifest = json.loads((tail / "manifest.json").read_text())
    assert manifest["cpu_math"] == {
        "torch_version": str(torch.__version__),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    assert json.loads((tail / "metadata.json").read_text())["token_ids"] == manifest["tokens"]
    assert manifest["layer_record_start"] == 2
    assert len(manifest["records"]) == 3 * 3 + 2 * 2
    assert not (tail / "0-L0.safetensors").exists()
    for name in manifest["records"]:
        f = name + ".safetensors"
        torch.testing.assert_close(load_file(tail / f), load_file(full / f), atol=0, rtol=0)


def test_resume_verifies_prefix_then_matches_uninterrupted_replay(tmp_path, monkeypatch, expect_error):
    seen = []

    class Interrupted(TinyReference):
        def forward_layer(self, i, h, start, state, rec):
            if i == 1 and start == 2:
                raise RuntimeError("interrupt layer")
            return super().forward_layer(i, h, start, state, rec)

    class Restarted(TinyReference):
        def forward_layer(self, i, h, start, state, rec):
            seen.append((i, start))
            return super().forward_layer(i, h, start, state, rec)

    tokens, dst = [1, 2, 3, 4, 1], tmp_path / "out"
    options = dict(chunk_size=2, layer_tail_chunks=1, layer_records_only=True, checkpoint_layers=1)
    monkeypatch.setattr(golden, "NemoChonkReference", Interrupted)
    with expect_error(RuntimeError, "interrupt layer"):
        golden.record(tmp_path, dst, tokens, **options)
    assert not (dst / "manifest.json").exists()
    progress = dst / ".progress.safetensors"
    assert progress.exists()
    monkeypatch.setattr(golden, "NemoChonkReference", Restarted)
    with expect_error(ValueError, "identical prompt"):
        golden.record(tmp_path, dst, tokens[::-1], resume=True, **options)
    threads = torch.get_num_threads()
    for target, method, value in (
        (torch, "get_num_threads", lambda: threads + 1),
        (torch, "get_float32_matmul_precision", lambda: "different"),
        (torch.backends.cpu, "get_cpu_capability", lambda: "different"),
        (torch, "__version__", f"{torch.__version__.split('+')[0]}+changed"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, method, value)
            with expect_error(ValueError, "CPU math"):
                golden.record(tmp_path, dst, tokens, resume=True, **options)
    assert not seen
    prefix = dst / "4-L0.safetensors"
    old = prefix.read_bytes()
    prefix.write_bytes(b"stale")
    with expect_error(ValueError, "Changed replay record"):
        golden.record(tmp_path, dst, tokens, resume=True, **options)
    prefix.write_bytes(old)
    old = progress.read_bytes()
    progress.write_bytes(old[:-1] + bytes([old[-1] ^ 1]))
    with expect_error(ValueError, "Changed hidden chunk"):
        golden.record(tmp_path, dst, tokens, resume=True, **options)
    progress.write_bytes(old)
    golden.record(tmp_path, dst, tokens, resume=True, **options)
    assert seen == [(1, 0), (1, 2), (1, 4)]
    assert not progress.exists()
    with expect_error(ValueError, "finished replay"):
        golden.record(tmp_path, dst, tokens, resume=True, **options)
    monkeypatch.setattr(golden, "NemoChonkReference", TinyReference)
    baseline = tmp_path / "baseline"
    golden.record(tmp_path, baseline, tokens, 2, layer_records_only=True, layer_tail_chunks=1)
    for name in json.loads((baseline / "manifest.json").read_text())["records"]:
        file = f"{name}.safetensors"
        torch.testing.assert_close(load_file(dst / file), load_file(baseline / file), atol=0, rtol=0)


def test_checkpoint_rejects_incompatible_modes(tmp_path, expect_error):
    for args in (dict(checkpoint_layers=1), dict(resume=True), dict(checkpoint_layers=-1, layer_tail_chunks=1)):
        with expect_error(ValueError, "Layer checkpoints"):
            golden.record(tmp_path, tmp_path / "out", [1], 1, **args)


@pytest.mark.parametrize("width", [1, 4])
def test_first_chunk_streams_preserve_lane_row_and_column_order(monkeypatch, width, expect_error):
    monkeypatch.setattr(resident, "CHUNK", 8)
    x = torch.arange(width * 8 * 3 * 5632).view(width, 8, 3, 5632)
    rows = torch.cat([x[:, 2 * r : 2 * r + 2].flatten(0, 1) for r in range(4)])
    packed = rows.transpose(0, 1).unsqueeze(0)
    for live in (1, 5, 8):
        assert torch.equal(resident.first_chunk_streams(packed, width, live), x[:, :live])
    for w, n in ((2, 8), (width, 0), (width, 9), (5 - width, 5)):
        with expect_error(ValueError, "complete device chunks"):
            resident.first_chunk_streams(packed, w, n)


@pytest.mark.parametrize("rank", [0, 1])
def test_replay_enters_at_tokens_or_current_seam(tmp_path, rank, monkeypatch):
    start = resident.CHUNK
    chunk = PrefillChunk(11, start, start + 2)
    rows = torch.arange(6 * 5632, dtype=torch.float32).reshape(6, -1)
    if rank:
        # Only the current boundary is present. A hard-coded chunk zero must fail.
        save_file({"in": rows}, tmp_path / f"{start}-L26.safetensors")
    loaded = []

    def upload(tensor, **kwargs):
        loaded.append((kwargs["mesh_mapper"], kwargs["layout"]))
        return tensor

    fake = SimpleNamespace(
        from_torch=upload,
        ShardTensor2dMesh=lambda mesh, mesh_shape, dims: dims,
        uint32="uint32",
        bfloat16="bf16",
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
    )
    monkeypatch.setattr(resident, "ttnn", fake)
    stage = SimpleNamespace(layout=SimpleNamespace(layers=list(range(26 * rank, 26 * (rank + 1)))))
    state = object()

    def forward(x, carry, *, chunks, prefix_lengths, after_layer):
        assert state is carry and chunks == [chunk] and prefix_lengths == {11: start}
        if rank:
            assert loaded == [((2, 3), "tile")]
            expected = rows.reshape(2, 3, 5632).transpose(0, 1)
            assert torch.equal(x[0, :, :2], expected)
        else:
            assert loaded == [((2, None), "row")]
            assert x.shape == (1, 1, resident.CHUNK)
            assert x.flatten()[:4].tolist() == [8, 5, 8, 5]
        for i in stage.layout.layers:
            after_layer(i, x)
        return x, {11: start + 2}

    model = SimpleNamespace(stage=stage, forward=forward)
    seen = []
    resident.run_stage_chunk(None, model, state, tmp_path, chunk, [8, 5], lambda layer, _: seen.append(layer))
    assert seen == list(stage.layout.layers)


def test_value_controls_use_transposed_weights_and_independent_fp8_groups(expect_error):
    import ttnn
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import fp8_roundtrip

    g = torch.Generator().manual_seed(19)
    weight = torch.randn(256, 64, generator=g).bfloat16()
    weight[128:] *= 32
    streams = torch.randn(12, 64, generator=g).bfloat16()
    ref = SimpleNamespace(
        H=64,
        S=3,
        w={23: {"attention.wv.weight": weight}},
        component=lambda layer, name: lambda ctx, x: x[::3] - x[1::3] * 0.2,
    )
    values = value_projections(ref, 23, streams)
    norm = streams[::3].float() - streams[1::3].float() * 0.2
    incoming = norm @ weight.float().T
    packed = ttnn.from_torch(weight.T.contiguous().float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    projection = (norm.bfloat16().float() @ ttnn.to_torch(packed).float()).bfloat16().float()
    assert not torch.equal(projection, incoming)
    torch.testing.assert_close(values["incoming"], incoming)
    torch.testing.assert_close(values["projection"], projection)
    for actual, target in [("cache_only", incoming), ("packed", projection)]:
        torch.testing.assert_close(values[actual], torch.cat([fp8_roundtrip(t) for t in target.chunk(2, dim=1)], dim=1))
    with expect_error(ValueError, "complete residual streams"):
        value_projections(ref, 23, streams[:-1])


class Tokenizer:
    def __init__(self, words):
        self.words = words

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return " ".join(self.words[i] for i in ids)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[self.words.index(w) for w in text.split()])


def test_long_performance_prompt_uses_flash_vocabulary():
    source = Tokenizer(["blue", "red", "yellow"])
    flash = Tokenizer(["yellow", "blue", "red"])
    result = convert_prompt([2, 1, 0], source, flash, 3, count=2)
    assert result["perf_only"] and result["n_prompt_tokens"] == 2
    assert result["token_ids"] == [0, 2]
    assert result["derived_from"]["flash_token_count"] == 3
    assert result["derived_from"]["token_ids_sha256"] == token_hash([0, 2])


def test_long_performance_prompt_rejects_bad_inputs(expect_error):
    source = Tokenizer(["blue", "red", "red"])
    flash = Tokenizer(["red", "blue"])
    with expect_error(ValueError, "round trip"):
        convert_prompt([2], source, flash, 2, count=1)
    with expect_error(ValueError, "need 2"):
        convert_prompt([1], source, flash, 2, count=2)
    with expect_error(ValueError, "outside"):
        convert_prompt([0], source, flash, 1, count=1)
    with expect_error(ValueError, "nonempty"):
        convert_prompt([], source, flash, 2, count=1)
