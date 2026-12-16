# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from models.demos.deepseek_v3_d_p.tests.v4.dsv41_replay import compare_taps, load_taps


def test_component_faults(expect_error):
    x = torch.tensor([[-10.0, 10.0], [-1.0, 1.0]])
    ids = torch.tensor([[7, 2], [3, 4]], dtype=torch.int32)
    expected = {"kv": x, "q_resid": x.clone(), "topk": ids}
    scaled = x.clone()
    scaled[1] *= 2
    scores = compare_taps(expected, {**expected, "kv": scaled})
    assert scores["kv"].pcc == pytest.approx(1)
    assert scores["kv"].nrmse == scores["kv"].linf == 1
    assert scores["q_resid"].nrmse == 0
    assert scores["topk"].linf == 0
    with expect_error(ValueError, "Expected taps"):
        compare_taps(expected, {"kv": x})
    with expect_error(AssertionError, "topk values differ"):
        compare_taps(expected, {**expected, "topk": ids.flip(1)})
    for bad, reason in ((x.double(), "dtype"), (x[:1], "shape"), (x * torch.nan, "finiteness")):
        with expect_error(AssertionError, f"kv .*{reason}"):
            compare_taps(expected, {**expected, "kv": bad})


def test_compressed_token_span(tmp_path, expect_error):
    chunk = tmp_path / "chunk_00"
    chunk.mkdir()
    manifest = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "numerics": "native",
        "compute_dtype": "float32",
        "layers": [2, 20],
        "chunk": 6,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    rows = torch.arange(6.0).unsqueeze(1)
    compressed = rows.repeat(1, 640)
    kv = rows.repeat(1, 512)
    save_file({"compressed": compressed[:3], "kv": kv, "out": rows}, chunk / "layer_02.safetensors")
    save_file({"compressed": compressed, "topk": kv}, chunk / "layer_20.safetensors")
    taps = load_taps(chunk, 2, "kv", "compressed", start=2, stop=6)
    assert taps["kv"][:, 0].tolist() == [2, 3, 4, 5]
    assert taps["compressed"][:, 0].tolist() == [1, 2]
    head = load_taps(chunk, 20, "compressed", start=2, stop=6)
    assert head["compressed"][:, 0].tolist() == [2, 3, 4, 5]
    with expect_error(ValueError, "aligned"):
        load_taps(chunk, 2, "compressed", start=1, stop=4)
    with expect_error(ValueError, "span"):
        load_taps(chunk, 2, "kv", start=1, stop=7)
    with expect_error(ValueError, "out metadata"):
        load_taps(chunk, 2, "out", start=1, stop=2)
    with expect_error(ValueError, "topk metadata"):
        load_taps(chunk, 20, "topk", start=1, stop=2)
    path.write_text(json.dumps({**manifest, "numerics": "official"}))
    with expect_error(ValueError, "native"):
        load_taps(chunk, 2, "kv", start=0, stop=2)


def test_native_replay():
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK for native layer taps")
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    expected = load_taps(chunk, 2, "attn_in", "mlp_out", start=32, stop=40)
    for _ in range(2):
        taps = load_taps(chunk, 2, "in", "experts_out", "shared_out", start=32, stop=40)
        streams, pre = taps["in"].split([4 * 5120, 4], dim=1)
        actual = {
            "attn_in": (streams.reshape(-1, 4, 5120) * pre.unsqueeze(-1)).sum(1),
            "mlp_out": taps["experts_out"] + taps["shared_out"],
        }
        scores = compare_taps(expected, actual)
        for name, score in scores.items():
            assert (score.pcc, score.nrmse, score.linf) == (1, 0, 0), (name, score)
