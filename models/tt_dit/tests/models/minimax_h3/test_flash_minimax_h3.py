# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ....pipelines.minimax_h3 import pipeline_minimax_h3 as base_pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import (
    FLASH_SIGMA_GRIDS,
    MiniMaxH3FlashLayout,
    MiniMaxH3FlashPipeline,
    MiniMaxH3FlashTimeEmbedding,
    compact_blocks,
    densify_lowrank,
    flash_state_to_base,
    pad_time_embed_dim,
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
    assert base["temb_from_host"] is True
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
    state, endpoint = flash_state_to_base(_toy_flash_state(), layout)
    assert set(endpoint) == {"linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"}
    assert endpoint["linear_2.weight"].shape == (32, 40)
    assert not any(k.startswith("endpoint_time_embedder.") for k in state)
    assert not any(".down." in k or ".up." in k for k in state)
    assert {k for k in state if k.startswith("transformer_blocks.")} == {
        f"transformer_blocks.{i}.{rest}"
        for i in (0, 1)
        for rest in ("adaln_proj.linear.weight", "adaln_proj.linear.bias", "attn.to_q.weight")
    }


def _flash_namespace():
    ns = SimpleNamespace(
        flash_layout=MiniMaxH3FlashLayout(gate=0.25, num_layers=50, dropped_blocks=(6, 21, 22), time_embed_dim=16),
        video_shift=VIDEO_SHIFT,
        audio_shift=AUDIO_SHIFT,
        _warming=False,
    )
    ns.contract = lambda n: MiniMaxH3FlashPipeline.contract(ns, n)
    return ns


@pytest.mark.parametrize("num_forwards", sorted(FLASH_SIGMA_GRIDS))
def test_flash_schedule_matches_reference(num_forwards):
    ns = _flash_namespace()
    scheduler, audio_scheduler = MiniMaxH3FlashPipeline._build_schedulers(ns, num_forwards + 1)
    grid = torch.tensor(FLASH_SIGMA_GRIDS[num_forwards], dtype=torch.float32)
    for sched, shift in ((scheduler, VIDEO_SHIFT), (audio_scheduler, AUDIO_SHIFT)):
        expected = shift * grid / (1.0 + (shift - 1.0) * grid)
        torch.testing.assert_close(sched.sigmas, expected, rtol=0, atol=0)
        torch.testing.assert_close(sched.timesteps, 1.0 - expected[:-1], rtol=0, atol=0)
        assert len(sched.timesteps) == num_forwards

    video_r, audio_r = MiniMaxH3FlashPipeline._step_endpoints(ns, scheduler, audio_scheduler)
    torch.testing.assert_close(video_r, 1.0 - scheduler.sigmas[1:], rtol=0, atol=0)
    torch.testing.assert_close(audio_r, 1.0 - audio_scheduler.sigmas[1:], rtol=0, atol=0)
    assert video_r[-1].item() == audio_r[-1].item() == 1.0


def test_flash_refuses_other_step_counts(expect_error):
    ns = _flash_namespace()
    with expect_error(ValueError, "forwards"):
        MiniMaxH3FlashPipeline._build_schedulers(ns, 51)


def _toy_embedders(hidden=40, ted=16, freq=256, seed=0):
    g = torch.Generator().manual_seed(seed)

    def one():
        return {
            "linear_1.weight": torch.randn(hidden, freq, generator=g),
            "linear_1.bias": torch.randn(hidden, generator=g),
            "linear_2.weight": torch.randn(ted, hidden, generator=g) * 1e3,
            "linear_2.bias": torch.randn(ted, generator=g),
        }

    return one(), one()


def test_host_time_embedding_matches_diffusers():
    diffusers = pytest.importorskip("diffusers.models.embeddings")
    time, endpoint = _toy_embedders()
    host = MiniMaxH3FlashTimeEmbedding(time=time, endpoint=endpoint, gate=0.25, width=32)

    proj = diffusers.Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)

    def reference(state, x):
        emb = diffusers.TimestepEmbedding(256, 40, out_dim=16).double()
        emb.load_state_dict({k: v.double() for k, v in state.items()})
        return emb(proj(x).double())

    t = torch.tensor([0.0, 0.05, 0.5, 0.93, 0.999])
    r = torch.tensor([0.16, 0.2, 0.7, 1.0, 0.999])
    with torch.no_grad():
        emb_t, emb_r = reference(time, t.double()), reference(endpoint, r.double())
    expected = (emb_t + 0.25 * (emb_r - emb_t)).float()

    temb = host(t, r)
    assert temb.shape == (5, 32) and temb.dtype == torch.float32
    assert temb[:, 16:].abs().max().item() == 0.0
    torch.testing.assert_close(temb[:, :16], expected, rtol=1e-5, atol=1e-2)
    with torch.no_grad():
        anchor = (emb_t + 0.25 * (reference(endpoint, t.double()) - emb_t)).float()
    torch.testing.assert_close(host(t, t)[:, :16], anchor, rtol=1e-5, atol=1e-2)


def test_timestep_rows_hand_over_temb(expect_error):
    time, endpoint = _toy_embedders()
    ns = SimpleNamespace(time_embedding=MiniMaxH3FlashTimeEmbedding(time=time, endpoint=endpoint, gate=0.25, width=32))
    levels = torch.tensor([0.1, 0.4, 0.999, 1.0])
    rows, endpoint_rows = MiniMaxH3FlashPipeline._timestep_rows(ns, levels, levels + 0.05)
    assert rows.shape == (4, 32) and endpoint_rows is None
    torch.testing.assert_close(rows, ns.time_embedding(levels, levels + 0.05))
    with expect_error(ValueError, "single-time"):
        MiniMaxH3FlashPipeline._timestep_rows(ns, levels, None)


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
    pipeline.video_shift, pipeline.audio_shift = 5.0, 5.0
    pipeline._warming = False
    return pipeline


def test_a_built_pipeline_adopts_flash_and_goes_back(tmp_path):
    pipeline = _built_base_pipeline()
    assert pipeline._lowres_weights() is None
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))

    assert type(pipeline) is MiniMaxH3FlashPipeline
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT)
    video, _ = pipeline._build_schedulers(7)
    assert video.num_inference_steps == 6
    width = pipeline.flash_layout.padded_time_embed_dim
    rows, endpoint_rows = pipeline._timestep_rows(torch.tensor([500.0]), torch.tensor([250.0]))
    assert rows.shape == (1, width) and endpoint_rows is None  # both times go into the one host row
    # Its own name in the per-weights default tables: none of the plain model's rows apply to Flash.
    assert pipeline._lowres_weights() == pipeline._flash_digest != None  # noqa: E711

    pipeline.__class__ = MiniMaxH3Pipeline
    rows, endpoint_rows = pipeline._timestep_rows(torch.tensor([500.0]), None)
    assert rows.shape == (1, 1) and endpoint_rows is None
    assert pipeline._lowres_weights() is None


def test_adopt_leaves_the_pipeline_as_it_was_when_the_folder_is_not_flash(tmp_path, expect_error):
    pipeline = _built_base_pipeline()
    with expect_error(FileNotFoundError, "holds no Flash partition"):
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=tmp_path)
    assert type(pipeline) is MiniMaxH3Pipeline


class _BuildProbe(MiniMaxH3Pipeline):
    kv_gather_capacity = None

    def _dit_weight_mode(self) -> str:
        return "probe"

    def _host_log(self, message: str) -> None:
        pass


def test_the_transformer_is_built_from_the_config_of_the_class_the_pipeline_has_now(tmp_path, monkeypatch):
    """A class swap on a built pipeline (to or from Flash's pruned layout) must not build from the old config."""
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps({"num_layers": 50, "patch_size": [1, 2, 2]}))
    pipeline = object.__new__(_BuildProbe)
    pipeline.weights_dir, pipeline.transformer_subfolder = tmp_path, "transformer"
    pipeline.transformer_config = {"num_layers": 47, "patch_size": [1, 2, 2], "temb_from_host": True}
    pipeline._adaln_t_table = pipeline.transformer_file = None
    for name in ("tp_factor", "sp_factor", "mesh_device", "ccl_manager", "dit_parallel_config", "dit_fsdp"):
        setattr(pipeline, name, None)
    for name in ("dynamic_length", "agmm_mode", "ff1_output_dtype", "vsa_config"):
        setattr(pipeline, name, None)
    monkeypatch.setattr(base_pipeline, "MiniMaxH3Transformer3DModel", lambda **kwargs: kwargs)

    built = pipeline._build_transformer()

    assert built["num_layers"] == 50 and "temb_from_host" not in built
    assert pipeline.transformer_config == {"num_layers": 50, "patch_size": [1, 2, 2]}
