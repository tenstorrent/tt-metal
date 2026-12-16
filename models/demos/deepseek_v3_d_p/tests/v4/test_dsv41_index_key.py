# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_rope import rotated_tail
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_codecs import index_fp4_round_trip
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_compressed_kv import TtCompressedKV
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_key import TtIndexKey
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_roles import prefill_roles


@pytest.mark.parametrize("layer", [20, 2])
def test_index_key(device, layer: int) -> None:
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for index key taps")
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    config = json.loads((root / "config.json").read_text())["text_config"]
    start = int(chunk.name.removeprefix("chunk_")) * json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    role = prefill_roles(config)[layer]
    checkpoint = PrefillCheckpoint(root)
    compressor = TtCompressedKV(device, checkpoint, role, config)
    op = TtIndexKey(device, checkpoint, role, config)
    with safe_open(chunk / f"layer_{layer:02}.safetensors", framework="pt") as taps:
        x = taps.get_slice("attn_norm")[:67].bfloat16()
        frozen = taps.get_slice("compressed")[: 67 // role.compress_ratio, 512:]
    inputs = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)
    if role.compress_ratio == 2:
        assert op.forward(compressor.forward(inputs[:1, :], start=start)) is None
    compressed = compressor.forward(inputs, start=start)
    keys = ttnn.to_torch(op.forward(compressed))
    assert keys.dtype == torch.bfloat16
    assert_equal(keys, ttnn.to_torch(op.forward(compressed)), name="repeat")

    prefix = f"layers.{layer}.attn.indexer."
    weights = checkpoint.load(prefix + "wk.weight", prefix + "k_norm.weight")
    projected = F.linear(ttnn.to_torch(compressed.latent).float(), weights[prefix + "wk.weight"].float()).bfloat16()
    normalized = F.rms_norm(
        projected.float(), (128,), weights[prefix + "k_norm.weight"].float(), config["rms_norm_eps"]
    ).bfloat16()
    positions = start + torch.arange(len(frozen)) * role.compress_ratio
    tail = rotated_tail(normalized, positions, compressed=True, inverse=False)
    expected = torch.cat((normalized[:, :64], tail.bfloat16()), dim=-1)
    # Blackhole 6794da019fb, chunk 10, device.tnuBnH, worst per-row PCC / NRMSE / relative Linf
    # across 67 L20 and 33 L2 rows. Same-latent Torch .999990 / .004563 / .03681,
    # native FP32 .999989 / .004693 / .04141. The separate logical E2M1 comparison
    # includes codec error against that same native target (.989642 / .1497 / .9927).
    assert_accurate(
        expected,
        keys,
        name="projection",
        slice_dim=0,
        pcc_threshold=0.99998,
        nrmse_threshold=0.006,
        linf_threshold=0.05,
    )
    assert_accurate(
        frozen,
        keys.float(),
        name="native",
        slice_dim=0,
        pcc_threshold=0.99998,
        nrmse_threshold=0.006,
        linf_threshold=0.055,
    )
    assert_accurate(
        frozen,
        index_fp4_round_trip(keys.float()),
        name="logical",
        slice_dim=0,
        pcc_threshold=0.985,
        nrmse_threshold=0.17,
        linf_threshold=1.1,
    )
