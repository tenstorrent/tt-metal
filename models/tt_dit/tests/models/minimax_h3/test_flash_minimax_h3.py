# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ....pipelines.minimax_h3.pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import (
    FLASH_SIGMA_GRIDS,
    MiniMaxH3FlashLayout,
    MiniMaxH3FlashPipeline,
    compact_blocks,
    densify_lowrank,
    flash_state_to_base,
    pad_time_embed_dim,
    resolve_flash_dir,
)

FL2VA_CONFIG = {
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "patch_size": [1, 2, 2],
    "text_dim": 5120,
    "freq_dim": 256,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 16,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "qk_norm_eps": 1e-05,
    "final_norm_eps": 1e-05,
    "hyperflow_gate": 0.25,
    "dropped_blocks": [6, 21, 22],
    "lowrank_ranks": {"transformer_blocks.2.attn.to_q": 1587},
    "auto_map": {"AutoModel": "hyperflow_h3_flash_transformer.HyperFlowH3FlashTransformer3DModel"},
}


def test_layout_from_fl2va_config():
    layout = MiniMaxH3FlashLayout.from_config(FL2VA_CONFIG)
    assert layout.gate == 0.25
    assert layout.dropped_blocks == (6, 21, 22)
    assert len(layout.kept_blocks) == 47
    assert layout.padded_time_embed_dim == 32

    base = layout.base_config(FL2VA_CONFIG)
    assert base["num_layers"] == 47
    assert base["time_embed_dim"] == 32
    assert not {"hyperflow_gate", "dropped_blocks", "lowrank_ranks", "auto_map"} & set(base)


def test_layout_refuses_int8(expect_error):
    config = {**FL2VA_CONFIG, "quantization": {"method": "int8_convrot", "group": 256, "linears": []}}
    with expect_error(ValueError, "bf16"):
        MiniMaxH3FlashLayout.from_config(config)


def test_densify_matches_lowrank_forward():
    torch.manual_seed(0)
    down = torch.randn(70, 192, dtype=torch.bfloat16) / 14
    up = torch.randn(256, 70, dtype=torch.bfloat16) / 8
    state = {"blk.to_q.down.weight": down, "blk.to_q.up.weight": up, "blk.to_k.weight": torch.zeros(4, 4)}
    assert densify_lowrank(state) == 1
    assert set(state) == {"blk.to_q.weight", "blk.to_k.weight"}

    x = torch.randn(64, 192)
    lowrank = (x @ down.float().T) @ up.float().T
    dense = x @ state["blk.to_q.weight"].float().T
    assert state["blk.to_q.weight"].dtype == torch.bfloat16
    rel = (dense - lowrank).norm() / lowrank.norm()
    assert rel < 1e-2, f"densified linear off the factored one by {rel:.3e}"


def test_densify_refuses_half_pairs(expect_error):
    with expect_error(KeyError, "no matching"):
        densify_lowrank({"a.down.weight": torch.zeros(2, 4)})
    with expect_error(KeyError, "without a `down` half"):
        densify_lowrank({"a.up.weight": torch.zeros(4, 2)})


def test_compact_blocks_renumbers_kept_blocks(expect_error):
    layout = MiniMaxH3FlashLayout(gate=0.25, num_layers=5, dropped_blocks=(1, 3), time_embed_dim=16)
    state = {f"transformer_blocks.{b}.norm1.weight": torch.full((2,), float(b)) for b in reversed(layout.kept_blocks)}
    state["norm_out.norm.weight"] = torch.ones(2)
    compact_blocks(state, layout)
    assert {k for k in state if k.startswith("transformer_blocks")} == {
        f"transformer_blocks.{i}.norm1.weight" for i in range(3)
    }
    assert [state[f"transformer_blocks.{i}.norm1.weight"][0].item() for i in range(3)] == [0.0, 2.0, 4.0]

    with expect_error(KeyError, "dropped"):
        compact_blocks({"transformer_blocks.3.norm1.weight": torch.ones(2)}, layout)


def _embed(state, prefix, freq):
    hidden = torch.nn.functional.silu(freq @ state[f"{prefix}linear_1.weight"].T + state[f"{prefix}linear_1.bias"])
    return hidden @ state[f"{prefix}linear_2.weight"].T + state[f"{prefix}linear_2.bias"]


def _toy_flash_state(ted=16, hidden=40, freq=8, adaln_out=24):
    g = torch.Generator().manual_seed(0)
    state = {}
    for prefix in ("time_embedder.", "endpoint_time_embedder."):
        state[f"{prefix}linear_1.weight"] = torch.randn(hidden, freq, generator=g)
        state[f"{prefix}linear_1.bias"] = torch.randn(hidden, generator=g)
        state[f"{prefix}linear_2.weight"] = torch.randn(ted, hidden, generator=g)
        state[f"{prefix}linear_2.bias"] = torch.randn(ted, generator=g)
    for b in (0, 2):
        state[f"transformer_blocks.{b}.adaln_proj.linear.weight"] = torch.randn(adaln_out, ted, generator=g)
        state[f"transformer_blocks.{b}.adaln_proj.linear.bias"] = torch.randn(adaln_out, generator=g)
        state[f"transformer_blocks.{b}.attn.to_q.down.weight"] = torch.randn(6, hidden, generator=g)
        state[f"transformer_blocks.{b}.attn.to_q.up.weight"] = torch.randn(hidden, 6, generator=g)
    state["norm_out.linear.weight"] = torch.randn(adaln_out, ted, generator=g)
    state["norm_out.linear.bias"] = torch.randn(adaln_out, generator=g)
    return state


def test_padded_time_embedding_keeps_every_modulation():
    state = _toy_flash_state()
    padded = dict(state)
    pad_time_embed_dim(padded, 32)
    assert padded["time_embedder.linear_2.weight"].shape == (32, 40)
    assert padded["transformer_blocks.0.adaln_proj.linear.weight"].shape == (24, 32)
    assert padded["norm_out.linear.weight"].shape == (24, 32)

    freq_t, freq_r, gate = torch.randn(3, 8), torch.randn(3, 8), 0.25

    def modulations(s):
        emb_t = _embed(s, "time_embedder.", freq_t)
        emb_r = _embed(s, "endpoint_time_embedder.", freq_r)
        temb = emb_t + gate * (emb_r - emb_t)
        act = torch.nn.functional.silu(temb)
        return [
            act @ s[f"{name}.linear.weight"].T + s[f"{name}.linear.bias"]
            for name in ("transformer_blocks.0.adaln_proj", "norm_out")
        ]

    for before, after in zip(modulations(state), modulations(padded), strict=True):
        torch.testing.assert_close(after, before, rtol=0, atol=1e-5)


def test_flash_state_to_base_end_to_end():
    layout = MiniMaxH3FlashLayout(gate=0.25, num_layers=3, dropped_blocks=(1,), time_embed_dim=16)
    state = flash_state_to_base(_toy_flash_state(), layout)
    assert state["time_embedder.linear_2.weight"].shape == (32, 40)
    assert not any(k.startswith("endpoint_time_embedder.") for k in state)
    assert not any(".down." in k or ".up." in k for k in state)
    assert {k for k in state if k.startswith("transformer_blocks.")} == {
        f"transformer_blocks.{i}.{rest}"
        for i in (0, 1)
        for rest in ("adaln_proj.linear.weight", "adaln_proj.linear.bias", "attn.to_q.weight")
    }


def _toy_flash_folder(root):
    """What a Flash pipeline reads before its transformer: the config, the index and the two time embedders."""
    directory = root / "fl2va_bf16"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(FL2VA_CONFIG))
    state = {k: v for k, v in _toy_flash_state(freq=FL2VA_CONFIG["freq_dim"]).items() if "time_embedder." in k}
    save_file(state, str(directory / "shard.safetensors"))
    index = {"weight_map": {key: "shard.safetensors" for key in state}}
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))
    return root


def _built_base_pipeline():
    """A built pipeline as a server's hot swap sees it: no mesh-bound constructor, another model's shifts."""
    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.task = "t2va"
    pipeline.transformer_file = None
    pipeline.weights_dir, pipeline.transformer_subfolder = Path("base-weights"), "transformer"
    pipeline.video_shift, pipeline.audio_shift = 5.0, 5.0
    pipeline._warming = False
    return pipeline


def test_a_built_pipeline_adopts_flash_and_goes_back(tmp_path):
    pipeline = _built_base_pipeline()
    assert pipeline._lowres_weights() is None
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))

    assert type(pipeline) is MiniMaxH3FlashPipeline
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT)
    # Its own name in the per-weights default tables: none of the plain model's rows apply to Flash.
    assert pipeline._lowres_weights() == pipeline._flash_digest != None  # noqa: E711

    pipeline.__class__ = MiniMaxH3Pipeline
    assert pipeline._partition_dir("transformer") == pipeline.weights_dir / "transformer"
    assert pipeline._lowres_weights() is None


def test_endpoint_embedder_is_read_from_the_flash_folder_and_padded(tmp_path):
    """What the device's two-time mix loads: Flash's own endpoint embedder, as wide as the padded time embedder."""
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    checkpoint = _toy_flash_state(freq=FL2VA_CONFIG["freq_dim"])

    state = pipeline._endpoint_embedder_state()
    assert set(state) == {"linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"}
    torch.testing.assert_close(state["linear_1.weight"], checkpoint["endpoint_time_embedder.linear_1.weight"])
    for name in ("linear_2.weight", "linear_2.bias"):
        assert state[name].shape[0] == pipeline.flash_layout.padded_time_embed_dim == 32
        torch.testing.assert_close(state[name][:16], checkpoint[f"endpoint_time_embedder.{name}"])
        assert not state[name][16:].any(), "the padding rows must leave every modulation as it was"


def test_adopt_leaves_the_pipeline_as_it_was_when_the_folder_is_not_flash(tmp_path, expect_error):
    pipeline = _built_base_pipeline()
    with expect_error(FileNotFoundError, "holds no Flash partition"):
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=tmp_path)
    assert type(pipeline) is MiniMaxH3Pipeline


def test_a_file_model_that_adopts_flash_drops_its_file(tmp_path):
    """A server swapping from a single-file model (10Eros-Max): Flash must build from its folder, with no time table."""
    pipeline = _built_base_pipeline()
    pipeline.transformer_file, pipeline.transformer_layout = tmp_path / "eros.safetensors", "comfy_pruned"
    pipeline._adaln_t_table, pipeline._pdd, pipeline._pdd_active = torch.zeros(2), object(), object()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))

    assert (pipeline.transformer_file, pipeline.transformer_layout) == (None, "diffusers")
    assert pipeline._adaln_t_table is None and pipeline._pdd is None and pipeline._pdd_active is None


def test_flash_refuses_a_single_transformer_file(tmp_path, monkeypatch, expect_error):
    monkeypatch.setenv("H3_TRANSFORMER_FILE", str(tmp_path / "eros.safetensors"))
    with expect_error(ValueError, "unset H3_TRANSFORMER_FILE"):
        MiniMaxH3FlashPipeline(flash_path=_toy_flash_folder(tmp_path), task="t2va")


def test_a_cache_without_the_partition_is_not_taken_for_flash(tmp_path, monkeypatch, expect_error):
    """A Hugging Face cache that holds only the other partition must not pass for this one."""
    import huggingface_hub

    monkeypatch.delenv("MINIMAX_H3_FLASH_PATH", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(tmp_path))
    with expect_error(FileNotFoundError, "fl2va_bf16/ not found"):
        resolve_flash_dir("fl2va_bf16", allow_download=False)


@pytest.mark.parametrize("num_forwards", sorted(FLASH_SIGMA_GRIDS))
def test_flash_schedule_is_its_contracts(tmp_path, num_forwards):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    contract = pipeline.contract(num_forwards)

    schedulers = pipeline._build_schedulers(num_forwards + 1)
    endpoints = pipeline._step_endpoints(*schedulers)
    for scheduler, shift, endpoint in zip(schedulers, (VIDEO_SHIFT, AUDIO_SHIFT), endpoints, strict=True):
        torch.testing.assert_close(scheduler.sigmas, contract.modality_sigmas(shift), rtol=0, atol=0)
        assert len(scheduler.timesteps) == len(endpoint) == num_forwards
        assert endpoint[-1].item() == 1.0


def test_flash_refuses_other_step_counts(tmp_path, expect_error):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    with expect_error(ValueError, "forwards"):
        pipeline._build_schedulers(51)
