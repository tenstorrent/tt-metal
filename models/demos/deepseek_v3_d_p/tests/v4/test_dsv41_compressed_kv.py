# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_accurate, assert_equal
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import PrefillReplayChunk
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_codecs import kv_fp4_round_trip
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_compressed_kv import TtCompressedKV
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_roles import prefill_roles
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


@pytest.mark.parametrize("layer", [20, 2])
def test_compressed_kv(device, layer: int) -> None:
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK and DSV41_HF for compressor taps")
    root = Path(os.environ["DSV41_HF"])
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    config = json.loads((root / "config.json").read_text())["text_config"]
    start = int(chunk.name.removeprefix("chunk_")) * json.loads((chunk.parent / "manifest.json").read_text())["chunk"]
    role = prefill_roles(config)[layer]
    ratio = role.compress_ratio
    ckpt = PrefillCheckpoint(root)
    compressor = TtCompressedKV(device, ckpt, role, config)
    with safe_open(chunk / f"layer_{layer:02}.safetensors", framework="pt") as taps:
        x = taps.get_slice("attn_norm")[:128].bfloat16()
        frozen = taps.get_slice("compressed")[32 // ratio : 99 // ratio, :512].bfloat16()
    x[:32] = x[99:] = torch.nan

    def upload(rows):
        return ttnn.from_torch(rows, device=device, layout=ttnn.TILE_LAYOUT)

    def replay(end):
        return compressor.replay(
            upload(x),
            PrefillReplayChunk(
                PrefillChunk(0, start, start + end),
                chunk_size=128,
                num_users=1,
                max_seq_len=1048576,
                cached_prefix=start + 32,
                prev_token_ids=(1, 2, 3),
            ),
        )

    empty = replay(32)
    assert not empty.positions and empty.latent is empty.kv is empty.partial is None
    result = replay(99)
    assert result.positions == range(start + 32, start + 99 - 99 % ratio, ratio)
    latent = ttnn.to_torch(result.latent)
    kv = ttnn.to_torch(result.kv)
    if ratio == 2:
        assert result.partial.position == start + 98
        first = compressor.forward(upload(x[32:33]), start=start + 32)
        assert first.latent is first.kv is None
        rest = compressor.forward(upload(x[33:98]), start=start + 33, partial=first.partial)
        assert rest.positions == result.positions and rest.partial is None
        assert_equal(latent, ttnn.to_torch(rest.latent), name="split latent")
        assert_equal(kv, ttnn.to_torch(rest.kv), name="split KV")
    else:
        assert result.partial is None

    def weight(name):
        key = f"layers.{layer}.attn.compressor.{name}.weight"
        return ckpt.load(key)[key].float()

    rows = x[32 : 99 - 99 % ratio].float()
    pooled = rows @ weight("wkv").T
    if ratio == 2:
        gates = (rows @ weight("wgate").T).view(-1, 2, 512)
        pooled = (pooled.view(-1, 2, 512) * gates.softmax(1)).sum(1)
    expected = torch.nn.functional.rms_norm(
        pooled.bfloat16().float(), (512,), weight("norm"), config["rms_norm_eps"]
    ).bfloat16()
    rope = TtV41RoPE(
        device, torch.tensor(result.positions), theta=config["compress_rope_theta"], scaling=config["rope_scaling"]
    )
    rotated = ttnn.to_torch(rope.forward(ttnn.reshape(result.latent, (1, 1, len(latent), 512))))[0, 0].float()
    groups = rotated.view(-1, 16)
    step = 2.0 ** (groups.abs().amax(1, keepdim=True).clamp_min(2**-126).log2().floor() - 2)
    bfp = ((groups / step).round().clamp(-7, 7) * step).view_as(rotated)
    logical = kv_fp4_round_trip(rotated)
    # Blackhole, chunk 10, logs/compressed-kv/device.XJmd9V, 67 L20 + 33 L2 rows.
    # Worst PCC / NRMSE / relative Linf measured independently per row:
    # latent .999996 / .002998 / .02204, Frozen .992140 / .1255 / .3577.
    # Same-input E2M1 vs BFP4 .987387 / .1592 / .7919 is entirely codec error:
    # BFP4 must match nearest-even exactly (native tile cast reached only .965685 PCC).
    assert_equal(bfp.bfloat16(), kv, name="nearest-even BFP4")
    assert_accurate(
        expected, latent, name="latent", slice_dim=0, pcc_threshold=0.99999, nrmse_threshold=0.004, linf_threshold=0.03
    )
    assert_accurate(
        frozen, kv, name="frozen", slice_dim=0, pcc_threshold=0.99, nrmse_threshold=0.14, linf_threshold=0.4
    )
    assert_accurate(
        logical.bfloat16(),
        kv,
        name="logical",
        slice_dim=0,
        pcc_threshold=0.985,
        nrmse_threshold=0.17,
        linf_threshold=0.85,
    )
