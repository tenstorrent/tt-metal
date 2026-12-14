# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""ttml.models.qwen3_5.safetensors_loader: HF weight-layout transforms (host) and the HF -> ttml -> HF round trip (device)."""

from __future__ import annotations

import numpy as np
import pytest

from ttml.models.qwen3_5.safetensors_loader import (
    _deinterleave_rotary_rows,
    _interleave_rotary_rows,
    _regroup_q_gate,
)

HEADS, HEAD_DIM, ROTARY, HIDDEN = 3, 16, 8, 5


def test_rotary_interleave_reorders_only_the_rotated_rows():
    rows = np.arange(HEADS * HEAD_DIM, dtype=np.float32)
    out = _interleave_rotary_rows(rows, HEADS, HEAD_DIM, ROTARY).reshape(HEADS, HEAD_DIM)
    half = ROTARY // 2
    for h in range(HEADS):
        base = h * HEAD_DIM
        expected_rot = [base + j for pair in zip(range(half), range(half, ROTARY)) for j in pair]
        np.testing.assert_array_equal(out[h, :ROTARY], expected_rot)  # [0, r/2, 1, r/2+1, ...]
        np.testing.assert_array_equal(out[h, ROTARY:], base + np.arange(ROTARY, HEAD_DIM))  # untouched


@pytest.mark.parametrize("shape", [(HEADS * HEAD_DIM,), (HEADS * HEAD_DIM, HIDDEN)], ids=["norm-1d", "proj-2d"])
def test_rotary_interleave_round_trips(shape):
    w = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    back = _deinterleave_rotary_rows(_interleave_rotary_rows(w, HEADS, HEAD_DIM, ROTARY), HEADS, HEAD_DIM, ROTARY)
    np.testing.assert_array_equal(back, w)


def test_q_gate_regroup_splits_per_head_interleave():
    # HF q_proj rows per head: [query (HEAD_DIM) | gate (HEAD_DIM)]
    q = np.arange(HEADS * 2 * HEAD_DIM, dtype=np.float32)[:, None].repeat(HIDDEN, axis=1)
    out = _regroup_q_gate(q, HEADS, HEAD_DIM)
    queries, gates = out[: HEADS * HEAD_DIM, 0], out[HEADS * HEAD_DIM :, 0]
    for h in range(HEADS):
        np.testing.assert_array_equal(
            queries[h * HEAD_DIM : (h + 1) * HEAD_DIM], 2 * h * HEAD_DIM + np.arange(HEAD_DIM)
        )
        np.testing.assert_array_equal(
            gates[h * HEAD_DIM : (h + 1) * HEAD_DIM], (2 * h + 1) * HEAD_DIM + np.arange(HEAD_DIM)
        )


@pytest.mark.requires_device
@pytest.mark.parametrize("tie", [False, True], ids=["untied", "tied"])
def test_export_round_trips_the_checkpoint(tmp_path, tie):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from safetensors.torch import load_file

    import qwen3_5_tiny as tiny
    from ttml.common.utils import apply_precision
    from ttml.models.qwen3_5 import Qwen3_5, export_hf_model, load_from_safetensors

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    path, _, cfg = tiny.make_tiny_checkpoint(src_dir, tie=tie)
    model = Qwen3_5(cfg)
    apply_precision(model, {"master_dtype": "float32"})  # exact fp32 values on device
    load_from_safetensors(model, path, cfg)
    out = tmp_path / "out"
    export_hf_model(model, cfg, out, hf_source_dir=path)

    source = load_file(str(path / "model.safetensors"))
    exported = {}
    for f in out.glob("*.safetensors"):
        exported.update(load_file(str(f)))
    assert set(exported) == set(source)  # tied: no lm_head.weight either way
    for name, src in source.items():
        assert exported[name].dtype == src.dtype, name  # bf16, with fp32 A_log and DeltaNet norms
        # one ulp of the dtype: (1 + w) - 1 for the zero-centered norms can differ in the last bit
        rtol = 2**-7 if src.dtype == torch.bfloat16 else 1e-6
        torch.testing.assert_close(exported[name].float(), src.float(), rtol=rtol, atol=1e-6, msg=name)


@pytest.mark.requires_device
def test_truncated_export_writes_a_matching_config(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    import json

    from safetensors import safe_open

    import qwen3_5_tiny as tiny
    from ttml.models.qwen3_5 import export_hf_model, from_pretrained

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    path, _, _ = tiny.make_tiny_checkpoint(src_dir)
    model, cfg = from_pretrained(str(path), tiny.MAX_SEQ, num_hidden_layers=2)
    out = tmp_path / "out"
    export_hf_model(model, cfg, out, hf_source_dir=path)

    text = json.loads((out / "config.json").read_text())["text_config"]
    assert text["num_hidden_layers"] == 2 and text["layer_types"] == ["linear_attention"] * 2
    names = set()
    for f in out.glob("*.safetensors"):
        with safe_open(str(f), framework="pt") as h:
            names.update(h.keys())
    layers = {int(n.split(".")[3]) for n in names if n.startswith("model.language_model.layers.")}
    assert layers == {0, 1}
