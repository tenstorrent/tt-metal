# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only coverage for the chunked-prefill trace plumbing the standalone runner depends on:
resolve_trace_dir (descend into the vllm run-hash subdir), load_trace_token_ids, and the
format-aware golden loader that reassembles GLM row shards into one [seq, 576] tensor."""

import json
from pathlib import Path

import pytest

from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.runners.runner_utils import (
    load_trace_golden_span,
    load_trace_token_ids,
    resolve_trace_dir,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.glm54.golden_trace import cache_positions, pass2_positions, snapshot_streams
from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import _load_golden_index_k, _load_golden_kv_post
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS

KVPE_DIM = 576  # kv_lora_rank (512) + qk_rope_head_dim (64)


def _trace_or_skip(variant_name):
    trace = get_adapter(variant_name).prefill_trace_default
    if not Path(trace).exists():
        pytest.skip(f"golden trace not staged: {trace}")
    return resolve_trace_dir(trace)


@pytest.mark.parametrize("variant_name", ["glm_5_3"])
def test_resolve_trace_dir_has_metadata(variant_name):
    """resolve_trace_dir lands on a dir with metadata.json (descending the vllm hash subdir for GLM)."""
    trace = _trace_or_skip(variant_name)
    assert (trace / "metadata.json").exists(), trace


@pytest.mark.parametrize("variant_name", ["glm_5_3"])
def test_load_trace_token_ids(variant_name):
    """token_ids load, truncate to the requested length, and span >= one production chunk."""
    trace = _trace_or_skip(variant_name)
    assert len(load_trace_token_ids(trace, PREFILL_CHUNK_TOKENS)) == PREFILL_CHUNK_TOKENS
    assert len(load_trace_token_ids(trace)) >= PREFILL_CHUNK_TOKENS


@pytest.mark.parametrize("variant_name", ["glm_5_3"])
@pytest.mark.parametrize("layer", [0, 30])
def test_golden_kv_post_shape(variant_name, layer):
    """Reassemble finite KV rows from the GLM trace."""
    import torch

    trace = _trace_or_skip(variant_name)
    total_len = 10240
    g = _load_golden_kv_post(trace, layer, total_len)
    assert g.shape == (total_len, KVPE_DIM), g.shape
    assert g.dtype == torch.float32
    assert torch.isfinite(g).all()


def test_golden_row_shard_concat_is_contiguous():
    """GLM row-shards concatenate in start-row order (no gaps/overlaps): a longer slice strictly
    extends the shorter one row-for-row."""
    import torch

    trace = _trace_or_skip("glm_5_3")
    short = _load_golden_kv_post(trace, 0, 4096)
    long = _load_golden_kv_post(trace, 0, 8192)
    assert torch.equal(short, long[:4096])


def _write_windowed_trace(root: Path, *, capture_rows, rows_per_shard=64, total_rows=256, dim=8):
    import torch
    from safetensors.torch import save_file

    (root / "kv_cache" / "layer_0").mkdir(parents=True)
    (root / "dsa" / "indexer_k_layer_0").mkdir(parents=True)
    for first in range(0, total_rows, rows_per_shard):
        last = first + rows_per_shard
        name = f"rows_{first:08d}_{last:08d}.safetensors"
        rows = torch.arange(first, last, dtype=torch.float32).unsqueeze(1).expand(rows_per_shard, dim).contiguous()
        save_file({"kv_post_transform_layer_0": rows}, str(root / "kv_cache" / "layer_0" / name))
        save_file({"indexer_k_layer_0": rows}, str(root / "dsa" / "indexer_k_layer_0" / name))
    (root / "metadata.json").write_text(
        json.dumps({"token_ids": list(range(total_rows)), "capture_rows": list(capture_rows)})
    )
    return root


def test_golden_span_defaults_to_prefix(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"token_ids": list(range(4096))}))
    assert load_trace_golden_span(tmp_path) == (0, 4096)


def test_golden_span_reads_capture_rows(tmp_path):
    trace = _write_windowed_trace(tmp_path, capture_rows=(250880, 256000))
    assert load_trace_golden_span(trace) == (250880, 256000)


@pytest.mark.parametrize("load", [_load_golden_kv_post, _load_golden_index_k])
def test_sharded_offset_read_crosses_shards(tmp_path, load):
    import torch

    trace = _write_windowed_trace(tmp_path, capture_rows=(0, 256))
    g = load(trace, 0, 96, start=100)
    assert g.shape == (96, 8), g.shape
    assert torch.equal(g[:, 0], torch.arange(100, 196, dtype=torch.float32))


def test_sharded_offset_read_past_the_end_raises(tmp_path, expect_error):
    trace = _write_windowed_trace(tmp_path, capture_rows=(0, 256))
    with expect_error(FileNotFoundError, "no shard covering rows"):
        _load_golden_kv_post(trace, 0, 32, start=1024)


def test_sharded_read_partly_past_the_end_raises(tmp_path, expect_error):
    trace = _write_windowed_trace(tmp_path, capture_rows=(0, 256))
    with expect_error(FileNotFoundError, "cover only 56 of rows"):
        _load_golden_kv_post(trace, 0, 64, start=200)


@pytest.mark.parametrize(
    "load, path, key",
    [
        (_load_golden_kv_post, "kv_cache/layer_0.safetensors", "kv_post_transform_layer_0"),
        (_load_golden_index_k, "indexer/indexer_k_layer_0.safetensors", "indexer_k_layer_0"),
    ],
)
def test_single_file_read_past_the_end_raises(tmp_path, expect_error, load, path, key):
    """The single-file layout (DeepSeek's kv_cache, Kimi-K3.1's indexer key) refuses a short read as the shards do."""
    import torch
    from safetensors.torch import save_file

    (tmp_path / path).parent.mkdir(parents=True)
    save_file({key: torch.arange(256, dtype=torch.float32).unsqueeze(1).expand(256, 8).contiguous()}, tmp_path / path)
    assert torch.equal(load(tmp_path, 0, 16, start=240)[:, 0], torch.arange(240, 256, dtype=torch.float32))
    with expect_error(FileNotFoundError, "covers only 56 of rows"):
        load(tmp_path, 0, 64, start=200)


@pytest.mark.parametrize("position0", [0, 65536])
def test_index_k_rope_rebase_uses_absolute_position(tmp_path, position0):
    """A half-split tail golden re-bases to the device's interleaved pairing at its own prompt
    positions: row r of a window starting at ``position0`` was roped at ``position0 + r``, not r."""
    import torch
    from safetensors.torch import save_file

    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_cos_sin_matrix

    hf_config = glm_5_3_hf_config(max_seq=4096)
    n, d = 64, hf_config.qk_rope_head_dim

    def rope(x, interleave):
        cos, sin = get_cos_sin_matrix(hf_config, interleave=interleave, num_positions=position0 + n)
        cos, sin = cos[0, 0, position0:].float(), sin[0, 0, position0:].float()
        pe = x[:, :d]
        if interleave:
            y = pe.reshape(n, d // 2, 2)
            rot = torch.stack([-y[:, :, 1], y[:, :, 0]], dim=-1).reshape(n, d)
        else:
            rot = torch.cat([-pe[:, d // 2 :], pe[:, : d // 2]], dim=-1)
        return torch.cat([pe * cos + rot * sin, x[:, d:]], dim=-1)

    key = torch.randn(n, 2 * d, generator=torch.Generator().manual_seed(0))
    (tmp_path / "dsa" / "indexer_k_layer_0").mkdir(parents=True)
    save_file(
        {"indexer_k_layer_0": rope(key, interleave=False)},
        str(tmp_path / "dsa" / "indexer_k_layer_0" / f"rows_00000000_{n:08d}.safetensors"),
    )
    g = _load_golden_index_k(tmp_path, 0, n, rope_layout="half_split", hf_config=hf_config, position0=position0)
    torch.testing.assert_close(g, rope(key, interleave=True), rtol=1e-4, atol=1e-4)


def test_golden_positions_follow_the_execution_order():
    """GLM-5.4's trace numbers layer passes: 0..53 prelude and loop pass 1, 54..81 pass 2, 82..105 coda (54..77)."""
    glm54 = glm_5_4_hf_config()
    streams = snapshot_streams(glm54, 78)
    assert len(streams) == 105 + 2  # every pass but the kv-only last layer, plus two damp gates
    assert {k: streams[k] for k in ("layer_0", "layer_53", "gate1", "layer_26.pass2", "layer_53.pass2", "gate2")} == {
        "layer_0": "decoder_output_layer_0",
        "layer_53": "decoder_output_layer_53",
        "gate1": "decoder_input_layer_54",
        "layer_26.pass2": "decoder_output_layer_54",
        "layer_53.pass2": "decoder_output_layer_81",
        "gate2": "decoder_input_layer_82",
    }
    assert streams["layer_54"] == "decoder_output_layer_82" and streams["layer_76"] == "decoder_output_layer_104"
    assert cache_positions(glm54, 78) == [*range(54), *range(82, 106)]
    assert pass2_positions(glm54, 78) == list(range(54, 82))
    # A stack that stops before the loop, and a model without one, use the layer index.
    for config, layers in ((glm54, 10), (glm_5_3_hf_config(), 78)):
        assert snapshot_streams(config, layers) == {
            f"layer_{i}": f"decoder_output_layer_{i}" for i in range(layers - 1)
        }
        assert cache_positions(config, layers) == list(range(layers)) and pass2_positions(config, layers) == []
