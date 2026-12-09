# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

import ttnn

from ....layers import linear
from ....layers.module import Parameter
from ....models.transformers.minimax_h3 import agmm_config
from ....models.transformers.minimax_h3 import attention_minimax_h3 as ta
from ....models.transformers.minimax_h3 import transformer_minimax_h3 as tm
from ....pipelines.minimax_h3 import packing
from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from ....pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
from ....pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from ....pipelines.minimax_h3 import policy
from ....pipelines.minimax_h3.pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import (
    FLASH_SIGMA_GRIDS,
    FLOOR_EVERY_CANVAS_FLAG,
    TABLE_FLOOR_FLAG,
    MiniMaxH3FlashLayout,
    MiniMaxH3FlashPipeline,
    compact_blocks,
    densify_lowrank,
    flash_state_to_base,
    pad_time_embed_dim,
    resolve_flash_dir,
)
from .test_trace_release_minimax_h3 import _denoise_until_metadata, _fake_pipeline

FIRST_LAST = ("first", "last")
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
    assert base["temb_from_host"] is True, "the device takes Flash's temb from host and mixes nothing"
    assert not {"hyperflow_gate", "dropped_blocks", "lowrank_ranks", "auto_map"} & set(base)


def test_densify_matches_lowrank_forward():
    torch.manual_seed(0)
    down = torch.randn(70, 192, dtype=torch.bfloat16) / 14
    up = torch.randn(256, 70, dtype=torch.bfloat16) / 8
    state = {"blk.to_q.down.weight": down, "blk.to_q.up.weight": up, "blk.to_k.weight": torch.zeros(4, 4)}
    densify_lowrank(state)
    assert set(state) == {"blk.to_q.weight", "blk.to_k.weight"}

    x = torch.randn(64, 192)
    lowrank = (x @ down.float().T) @ up.float().T
    dense = x @ state["blk.to_q.weight"].float().T
    assert state["blk.to_q.weight"].dtype == torch.bfloat16
    rel = (dense - lowrank).norm() / lowrank.norm()
    assert rel < 1e-2, f"densified linear off the factored one by {rel:.3e}"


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


def _toy_flash_state(ted=16, hidden=40, freq=8, adaln_out=24, seed=0):
    g = torch.Generator().manual_seed(seed)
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
    assert padded["transformer_blocks.0.adaln_proj.linear.weight"].shape == (24, 32)
    assert padded["norm_out.linear.weight"].shape == (24, 32)

    freq_t, freq_r, gate = torch.randn(3, 8), torch.randn(3, 8), 0.25

    def modulations(s):
        emb_t = _embed(s, "time_embedder.", freq_t)
        emb_r = _embed(s, "endpoint_time_embedder.", freq_r)
        temb = emb_t + gate * (emb_r - emb_t)
        # The host zero-pads its mix to the projections' width, as `MiniMaxH3FlashTimeEmbedding` does.
        temb = torch.nn.functional.pad(temb, (0, s["norm_out.linear.weight"].shape[1] - temb.shape[1]))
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
    assert not any("time_embedder." in k for k in state)
    assert state["norm_out.linear.weight"].shape == (24, 32)
    assert not any(".down." in k or ".up." in k for k in state)
    assert {k for k in state if k.startswith("transformer_blocks.")} == {
        f"transformer_blocks.{i}.{rest}"
        for i in (0, 1)
        for rest in ("adaln_proj.linear.weight", "adaln_proj.linear.bias", "attn.to_q.weight")
    }


def _float64_temb(state, gate, t, r):
    """Flash's two-time mix from a checkpoint's two time embedders, in plain float64."""
    state = {key: value.double() for key, value in state.items()}
    half = state["time_embedder.linear_1.weight"].shape[1] // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)

    def embed(prefix, time):
        arg = time.double().reshape(-1, 1) * freqs
        return _embed(state, prefix, torch.cat([arg.cos(), arg.sin()], dim=-1))

    emb_t, emb_r = embed("time_embedder.", t), embed("endpoint_time_embedder.", r)
    return emb_t + gate * (emb_r - emb_t)


@pytest.mark.parametrize("offset", [0.0, 1e4], ids=["plain", "cancelling"])
def test_host_time_embedding_is_the_float64_mix(offset):
    """The checkpoint's two embeddings are far larger than their mix; float32 would lose the mix's low digits."""
    from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashTimeEmbedding

    gate, state = 0.25, _toy_flash_state()
    # An offset the mix cancels: emb_t = offset + ..., emb_r = -(1 - gate) / gate * offset + ...
    state["time_embedder.linear_2.bias"] += offset
    state["endpoint_time_embedder.linear_2.bias"] -= (1 - gate) / gate * offset
    embedding = MiniMaxH3FlashTimeEmbedding(
        time={k.removeprefix("time_embedder."): v for k, v in state.items() if k.startswith("time_embedder.")},
        endpoint={k.removeprefix("endpoint_time_embedder."): v for k, v in state.items() if k.startswith("endpoint_")},
        gate=gate,
        width=32,
        freq_dim=8,
    )
    t, r = torch.tensor([1.0, 0.5, 0.25]), torch.tensor([0.5, 0.25, 0.0])
    temb = embedding(t, r)
    expected = _float64_temb(state, gate, t, r)
    top = expected.abs().max()
    assert offset == 0 or offset > 500 * top, "the embeddings must dwarf their mix for this to test the cancellation"

    assert temb.shape == (3, 32) and temb.dtype == torch.float32
    assert not temb[:, 16:].any(), "the padding must leave every modulation as it was"
    error = (temb[:, :16].double() - expected).abs().max()
    assert error < 1e-6 * top, f"host temb off the float64 mix by {error:.3e} at a top value of {top:.3e}"


def _toy_flash_folder(root, seed=0):
    """What a Flash pipeline reads before its transformer: the config, the index and the two time embedders."""
    directory = root / "fl2va_bf16"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(FL2VA_CONFIG))
    checkpoint = _toy_flash_state(freq=FL2VA_CONFIG["freq_dim"], seed=seed)
    state = {k: v for k, v in checkpoint.items() if "time_embedder." in k}
    save_file(state, str(directory / "shard.safetensors"))
    index = {"weight_map": {key: "shard.safetensors" for key in state}}
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(index))
    return root


def _built_base_pipeline():
    """A built pipeline as a server's hot swap sees it: no mesh-bound constructor, another model's shifts."""
    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.task, pipeline.tp_factor, pipeline.sp_factor = "t2va", 4, 8
    pipeline.bucket_ladder, pipeline._force_bucket = pm.MINIMAX_H3_BUCKET_LADDER_4X8, None
    pipeline.transformer_file, pipeline.transformer_layout = None, "diffusers"
    pipeline._adaln_t_table = pipeline._pdd = pipeline._pdd_active = None
    pipeline.weights_dir, pipeline.transformer_subfolder = Path("base-weights"), "transformer"
    pipeline.video_shift, pipeline.audio_shift = 5.0, 5.0
    pipeline._warming, pipeline.bucket_denoise = False, True
    return pipeline


def test_a_built_pipeline_adopts_flash_and_release_puts_it_back(tmp_path, monkeypatch):
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    pipeline = _built_base_pipeline()
    before = dict(vars(pipeline))
    assert pipeline._lowres_weights() is None and pipeline._select_bucket(77824, FIRST_LAST) == 82688
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))

    assert type(pipeline) is MiniMaxH3FlashPipeline
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT)
    assert pipeline._select_bucket(77824, FIRST_LAST) == 77824, "Flash's table-floor rung is served"
    # Its own name in the per-weights default tables: none of the plain model's rows apply to Flash.
    assert pipeline._lowres_weights() == pipeline._flash_digest != None  # noqa: E711

    MiniMaxH3FlashPipeline.release(pipeline)
    assert type(pipeline) is MiniMaxH3Pipeline
    assert vars(pipeline) == before, "the shifts, file, layout and ladder it had, and no Flash state"
    assert pipeline._lowres_weights() is None
    # The base's rows again: the two times as they are, for the device to embed.
    rows, endpoint_rows = pipeline._timestep_rows(torch.tensor([0.5, 0.25]), torch.tensor([0.25, 0.0]))
    assert rows.tolist() == [[0.5], [0.25]] and endpoint_rows.tolist() == [[0.25], [0.0]]


@pytest.mark.parametrize("how", ["built", "adopted", "adopted_twice"])
def test_flash_sends_its_host_temb_and_no_endpoint(tmp_path, how):
    """The device is never asked to mix: it gets the float64 host temb rows of the folder in use and no endpoint."""
    timestep, endpoint = torch.tensor([1.0, 0.5]), torch.tensor([0.5, 0.0])
    folder, seed = _toy_flash_folder(tmp_path / "flash"), 0
    if how == "built":
        # What `__init__` does ahead of the mesh-bound base constructor.
        pipeline = object.__new__(MiniMaxH3FlashPipeline)
        pipeline.transformer_subfolder, pipeline._adaln_t_table = "transformer", None
        pipeline._load_flash("t2va", folder)
    else:
        pipeline = _built_base_pipeline()
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=folder)
    if how == "adopted_twice":
        pipeline._timestep_rows(timestep, endpoint)  # the first folder's embedders are loaded by now
        seed = 1
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path / "other", seed=seed))

    rows, endpoint_rows = pipeline._timestep_rows(timestep, endpoint)
    assert endpoint_rows is None
    assert rows.shape == (2, pipeline.flash_layout.padded_time_embed_dim) == (2, 32)
    expected = _float64_temb(_toy_flash_state(freq=FL2VA_CONFIG["freq_dim"], seed=seed), 0.25, timestep, endpoint)
    torch.testing.assert_close(rows[:, :16].double(), expected, rtol=1e-6, atol=1e-6)
    timestep_value, endpoint_value = pipeline._timestep_inputs((timestep, endpoint))
    assert timestep_value.shape == (1, 1, 2, 32) and endpoint_value is None

    if how == "adopted_twice":
        MiniMaxH3FlashPipeline.release(pipeline)
        assert type(pipeline) is MiniMaxH3Pipeline, "a second adopt keeps the class the first one found"


def test_adopt_leaves_the_pipeline_as_it_was_when_the_folder_is_not_flash(tmp_path, expect_error):
    pipeline = _built_base_pipeline()
    with expect_error(FileNotFoundError, "holds no Flash partition"):
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=tmp_path)
    assert type(pipeline) is MiniMaxH3Pipeline


def test_a_second_adopt_onto_a_folder_that_cannot_be_read_keeps_the_first(tmp_path, expect_error):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path / "flash"))
    before = dict(vars(pipeline))
    other = _toy_flash_folder(tmp_path / "other")
    (other / "fl2va_bf16" / "config.json").write_text(json.dumps({"num_layers": 50}))
    with expect_error(ValueError, "no `hyperflow_gate`"):
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=other)
    assert type(pipeline) is MiniMaxH3FlashPipeline and vars(pipeline) == before


def test_a_file_model_that_adopts_flash_drops_its_file_until_release(tmp_path):
    """A server swapping from a single-file model (10Eros-Max): Flash must build from its folder, with no time table."""
    pipeline = _built_base_pipeline()
    pipeline.transformer_file, pipeline.transformer_layout = tmp_path / "eros.safetensors", "comfy_pruned"
    pipeline._adaln_t_table, pipeline._pdd, pipeline._pdd_active = torch.zeros(2), object(), object()
    before = dict(vars(pipeline))
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))

    assert (pipeline.transformer_file, pipeline.transformer_layout) == (None, "diffusers")
    assert pipeline._adaln_t_table is None and pipeline._pdd is None and pipeline._pdd_active is None

    MiniMaxH3FlashPipeline.release(pipeline)
    assert vars(pipeline) == before, "the file, its layout, time table and step heads are the model's own again"


class _Embedder:
    def __init__(self, **kwargs):
        self.linear_1 = SimpleNamespace(in_features=256, out_features=40)
        self.linear_2 = SimpleNamespace(out_features=16)
        self.state = None

    def load_torch_state_dict(self, state):
        self.state = state


def test_release_to_the_8_step_hyperflow_gets_both_time_embedders_on_the_next_transformer(tmp_path, monkeypatch):
    """A server swapping Flash out with `release` alone: the transformer it builds next is the adapter's first again."""
    states = {"time_embedder": {"t": 1}, "endpoint_time_embedder": {"r": 1}}
    pipeline = _built_base_pipeline()
    pipeline.__class__ = pt.MiniMaxH3TurboPipeline
    pipeline.mesh_device, pipeline.coresident = None, True
    pipeline.hyperflow = SimpleNamespace(
        gate=0.25, num_forwards=8, assert_supports_task=lambda task: None, assert_supports_subfolder=lambda sub: None
    )
    pipeline._time_embedder_states = states  # fused and attached to the transformer Flash is about to replace
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    MiniMaxH3FlashPipeline.release(pipeline)

    transformer = SimpleNamespace(time_embedder=_Embedder(), two_time=None)  # the caller's `_build_transformer`
    monkeypatch.setattr(MiniMaxH3Pipeline, "_prepare_transformer", lambda self: transformer)
    monkeypatch.setattr(pt.MiniMaxH3TurboPipeline, "_fused_time_embedder_states", lambda self: states)
    monkeypatch.setattr(pt, "MiniMaxH3TimestepEmbedding", _Embedder)
    assert pipeline._prepare_transformer() is transformer
    assert transformer.time_embedder.state == states["time_embedder"]
    assert transformer.two_time is not None, "the 8-step model would run with one time embedder"
    assert (transformer.two_time.embedder.state, transformer.two_time.gate) == (states["endpoint_time_embedder"], 0.25)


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


def _one_block_transformer(monkeypatch, floor_rows, balanced_rows=(), **kwargs):
    """Built with no device: two patched names upload at construction, and the SDPA config's arguments differ between
    builds."""
    monkeypatch.delenv("MINIMAX_H3_AGMM_MODE", raising=False)
    monkeypatch.setattr(tm, "Timesteps", MagicMock())
    monkeypatch.setattr(ta, "bf16_tensor", MagicMock())
    monkeypatch.setattr(ttnn, "SDPAProgramConfig", MagicMock())
    tp, sp = SimpleNamespace(factor=4, mesh_axis=0), SimpleNamespace(factor=8, mesh_axis=1)
    return tm.MiniMaxH3Transformer3DModel(
        num_layers=1,
        mesh_device=SimpleNamespace(
            shape=(4, 8),
            arch=lambda: ttnn.device.Arch.BLACKHOLE,
            compute_with_storage_grid_size=lambda: ttnn.CoreCoord(12, 10),
        ),
        ccl_manager=SimpleNamespace(topology=ttnn.Topology.Ring, num_links=2),
        parallel_config=SimpleNamespace(tensor_parallel=tp, sequence_parallel=sp),
        agmm_table_floor_rows=frozenset(floor_rows),
        agmm_balanced_rows=frozenset(balanced_rows),
        **kwargs,
    )


def test_a_request_s_keyframes_reach_the_rung_choice_and_the_floor_rows_each_fused_matmul(monkeypatch, expect_error):
    # `_denoise` hands the keyframes to the rung choice, through `_vsa_geometry` under VSA.
    pipeline = _fake_pipeline(trace_denoise=False)
    pipeline.bucket_denoise, pipeline._select_bucket = True, MagicMock(side_effect=LookupError("no rung"))
    pipeline._vsa_geometry = lambda *args: MiniMaxH3Pipeline._vsa_geometry(pipeline, *args)
    monkeypatch.setattr(pm, "prefix_segments_from_layout", lambda layout, grid: ())
    monkeypatch.setattr(pm, "vsa_min_padded_len", lambda segments, grid, sp_factor: 2000)
    request = dict(condition_rows=2, keyframe_anchors=FIRST_LAST, canvas=(84, 48), stops=(LookupError, "no rung"))
    for vsa_grid, tokens in ((None, 1000), ((1, 2, 2), 2000)):
        _denoise_until_metadata(pipeline, monkeypatch, expect_error, vsa_grid=vsa_grid, **request)
        assert pipeline._select_bucket.call_args.args == (tokens, FIRST_LAST)
        assert pipeline._select_bucket.call_args.kwargs == {"canvas": (84, 48)}, "the canvas reaches it too"

    # The transformer hands its floor rows to the block and its attention, whose fused matmuls read the table with
    # them.
    monkeypatch.setattr(agmm_config, "agmm_block_size", lambda k, n, m, *, floor: (k, n, floor))
    floor_rows, other_rows = 77824 // 8, 82688 // 8
    block = _one_block_transformer(monkeypatch, {floor_rows}).transformer_blocks[0]
    attn, ff1, to_qkv, to_out = block.attn, (5376, 7168), (5376, 5376), (7168, 1344)  # each layer's (K, N) per device
    for rows in (floor_rows, other_rows):
        x = SimpleNamespace(padded_shape=(1, 1, rows, 1))
        qkv, out = attn._agmm_kwargs(attn._qkv_pins, *to_qkv, x), attn._agmm_kwargs(attn._out_pins, *to_out, x)
        read = [kwargs["default_block_size"] for kwargs in (block._ff1_kwargs(x), qkv, out)]
        assert read == [(*layer, rows == floor_rows) for layer in (ff1, to_qkv, to_out)]


def test_flash_s_balanced_pins_run_at_the_10_s_first_last_rung_on_the_measured_canvas_alone(monkeypatch):
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    monkeypatch.delenv("MINIMAX_H3_AGMM_MODE", raising=False)
    pipeline = _built_base_pipeline()
    pipeline.agmm_mode, pipeline.vae_config = None, SimpleNamespace(spatial_compression_ratio=16)
    canvases = {(48, 84): True, (42, 96): False, (84, 48): False}  # latent (height, width) of 1344x768 and two others
    assert pipeline._balanced_pin_rows() == frozenset(), "every model but Flash keeps its mode's pins"
    assert all(pipeline._balanced_pins_at(77824, canvas) for canvas in canvases), "and has no gate"
    pipeline.__class__ = MiniMaxH3FlashPipeline
    # 77824 tokens over 8 devices: not the 15 s first + last rung (14208 rows) and no text rung.
    assert pipeline._balanced_pin_rows() == frozenset({9728})
    assert {canvas: pipeline._balanced_pins_at(77824, canvas) for canvas in canvases} == canvases
    assert all(pipeline._balanced_pins_at(73728, canvas) for canvas in canvases), "a rung without the pins: one trace"
    monkeypatch.setenv("MINIMAX_H3_AGMM_MODE", "accurate")
    assert pipeline._balanced_pin_rows() == frozenset(), "the off value: a mode asked in the environment"
    assert all(pipeline._balanced_pins_at(77824, canvas) for canvas in canvases), "leaves no rows to gate"
    monkeypatch.delenv("MINIMAX_H3_AGMM_MODE")
    pipeline.agmm_mode = agmm_config.AgmmMode.ACCURATE
    assert pipeline._balanced_pin_rows() == frozenset(), "or by the argument"

    # The transformer hands those rows down: there to_qkv and ff1 run BALANCED's blocking with its Dst accumulation.
    # At the 10 s text rung's rows, and at the pinned rows with the gate off, they read the table with their own
    # compute config; on puts the pins back. to_out, which BALANCED does not pin, always reads the table.
    transformer = _one_block_transformer(monkeypatch, {9728}, balanced_rows={9728})
    block = transformer.transformer_blocks[0]
    attn = block.attn
    for rows, on in ((9728, None), (73728 // 8, None), (9728, False), (9728, True)):  # None: as built
        if on is not None:
            transformer.set_balanced_rows_pins(on)
        pinned = rows == 9728 and on is not False
        x = SimpleNamespace(padded_shape=(1, 1, rows, 1))
        ff1, qkv = block._ff1_kwargs(x), attn._agmm_kwargs(attn._qkv_pins, 5376, 5376, x)
        configs = (ff1["ff1_compute_kernel_config"], qkv["compute_kernel_config"])
        assert [config.fp32_dest_acc_en for config in configs] == [not pinned] * 2
        assert [("matmul_config" in kwargs, "default_block_size" in kwargs) for kwargs in (ff1, qkv)] == [
            (pinned, not pinned)
        ] * 2
        assert "default_block_size" in attn._agmm_kwargs(attn._out_pins, 7168, 1344, x)
    assert (ff1_pin := block._ff1_pins[9728].matmul_config).M_block_size == 8 and ff1_pin.N_block_size == 16


@pytest.mark.parametrize("alone", [False, True], ids=["both", "alone"])
@pytest.mark.parametrize(
    ("layer", "rank", "own"),
    [(lambda block: block.ff.ff1, 100, "ff."), (lambda block: block.attn.to_qkv, 120, "attn.")],
    ids=["ff1", "to_qkv"],
)
def test_a_low_rank_pair_goes_to_the_device_as_the_dense_layer_s_weight(
    monkeypatch, expect_error, layer, rank, own, alone
):
    """`down @ up`, as a load prepares the pair, is the weight the dense layer uploads: each device's shard of the
    output (heads, rotary channels, SwiGLU halves) is the dense layer's, and the padded rank adds nothing. `alone`,
    the block's other layer is dense."""
    torch.manual_seed(0)
    dims = dict(hidden_size=256, num_attention_heads=8, attention_head_dim=32, ffn_dim=256, rope_freq_dim=4)
    # (out, rank) of each pair: q, k and v are 120 as one, and both layers pad to 128.
    shapes = {"attn.to_q": (256, 40), "attn.to_k": (256, 50), "attn.to_v": (256, 30), "ff.net.0.proj": (512, 100)}
    pairs = {name: (torch.randn(r, 256), torch.randn(out, r)) for name, (out, r) in shapes.items()}
    dense_state = {f"{name}.weight": up @ down for name, (down, up) in pairs.items()}
    pair_state = {f"{name}.{half}.weight": w for name, pair in pairs.items() for half, w in zip(("down", "up"), pair)}

    def record(parameter, tensor):
        assert tuple(tensor.shape) == parameter.total_shape
        parameter.prepared = tensor

    monkeypatch.setattr(Parameter, "load_torch_tensor", record)
    factored = (128, 128)
    if alone:
        factored = (128, 0) if own == "ff." else (0, 128)
        pair_state = {key: w for key, w in pair_state.items() if key.startswith(own)}
        pair_state |= {key: w for key, w in dense_state.items() if not key.startswith(own)}
    layers = []
    for state, ranks in ((dense_state, ()), (pair_state, [factored])):
        block = _one_block_transformer(monkeypatch, (), **dims, factored_ranks=ranks).transformer_blocks[0]
        block.load_torch_state_dict(state, strict=False)
        layers.append(layer(block))
    kept = [isinstance(each, linear.LowRankColParallelLinear) for each in (block.ff.ff1, block.attn.to_qkv)]
    assert kept == [bool(rank) for rank in factored]
    dense, (down, up) = layers[0].weight.prepared, (half.weight.prepared for half in (layers[1].down, layers[1].up))
    assert down.shape[1] == up.shape[0] == 128 and not down[:, rank:].any() and not up[rank:].any()
    torch.testing.assert_close(down @ up, dense, rtol=1e-4, atol=1e-3)
    # A pair past the layer's rank is refused: padding it would cut it.
    with expect_error(AssertionError, "rank 129 does not fit the layer's 128"):
        layers[1]._prepare_torch_state({"down.weight": torch.zeros(129, 256), "up.weight": torch.zeros(8, 129)})


def test_a_factored_layer_runs_the_compute_config_it_was_built_with_at_the_balanced_pins_rows(monkeypatch):
    """The BALANCED pins are the dense all-gather matmul's: at their rows a dense ff1 and to_qkv take the pin's
    blocking and its compute config (no fp32 accumulation), and a pair takes neither."""
    block = _one_block_transformer(
        monkeypatch, {9728}, balanced_rows={9728}, factored_ranks=[(1664, 1024)]
    ).transformer_blocks[0]
    attn, x = block.attn, SimpleNamespace(padded_shape=(1, 1, 9728, 1))
    # What the feed-forward and the attention pass their layer at the pinned rows.
    ff1_kwargs = block._ff1_kwargs(x)
    ff1_kwargs["compute_kernel_config"] = ff1_kwargs.pop("ff1_compute_kernel_config")
    qkv_kwargs = attn._agmm_kwargs(attn._qkv_pins, 5376, 5376, x, attn.qkv_compute_kernel_config)
    halves = []
    for cls in (linear.RowParallelLinear, linear.ColParallelLinear):
        monkeypatch.setattr(cls, "forward", lambda self, x, **kwargs: halves.append((self, kwargs)))
    monkeypatch.setattr(ttnn, "deallocate", MagicMock())
    block.ccl_manager.all_gather = MagicMock()
    for layer, kwargs in ((block.ff.ff1, ff1_kwargs), (attn.to_qkv, qkv_kwargs)):
        assert "matmul_config" in kwargs and not kwargs["compute_kernel_config"].fp32_dest_acc_en, "the pin"
        layer(x, parallel_config=block.parallel_config, force_transpose=False, persistent_buffer_rows=None, **kwargs)
        (down, down_kwargs), (up, up_kwargs) = halves[-2:]
        assert (down, up) == (layer.down, layer.up)
        for half, passed in ((down, down_kwargs), (up, up_kwargs)):
            assert not {"compute_kernel_config", "matmul_config", "default_block_size"} & set(passed)
            assert half.compute_config.fp32_dest_acc_en, "its own config: fp32 accumulation, as built"


@pytest.mark.parametrize("wide", [False, True], ids=["bfloat16", "float32"])
def test_a_wide_factored_layer_carries_float32_from_down_to_up_and_returns_the_dtype_it_does_without(monkeypatch, wide):
    block = _one_block_transformer(
        monkeypatch, (), factored_ranks=[(1664, 1024)], factored_wide=wide
    ).transformer_blocks[0]
    halves = []
    for cls in (linear.RowParallelLinear, linear.ColParallelLinear):
        monkeypatch.setattr(cls, "forward", lambda self, x, **kwargs: halves.append((x, kwargs)))
    monkeypatch.setattr(ttnn, "deallocate", MagicMock())
    block.ccl_manager.all_gather = MagicMock()
    x = SimpleNamespace(get_dtype=lambda: ttnn.bfloat16)
    for layer in (block.ff.ff1, block.attn.to_qkv):
        # `asked` is the caller's output dtype: the feed-forward's ff1 -> ff2 intermediate may be block-float.
        for asked in (None, ttnn.bfloat8_b):
            layer(x, parallel_config=block.parallel_config, dtype=asked)
            (_, down), (gathered, up) = halves[-2:]
            assert down["dtype"] == (ttnn.float32 if wide else None)
            assert gathered is block.ccl_manager.all_gather.return_value
            assert up["dtype"] == (ttnn.bfloat16 if wide and asked is None else asked)


def test_the_factored_switch_keeps_the_pairs_within_the_rank_limits_and_off_is_the_dense_load(monkeypatch):
    block = "transformer_blocks.{}.{}".format
    kept = [block(0, name) for name in ("ff.net.0.proj", "attn.to_q", "attn.to_k", "attn.to_v")]
    ranks = dict(zip(kept, (1664, 300, 300, 400)))  # q, k and v: 1000 as one, 1024 padded
    ranks[block(0, "attn.to_out.0")] = ranks[block(0, "ff.net.2")] = 64  # never kept
    # Block 2 is past both limits, and block 3's v is dense.
    ranks |= {block(2, "ff.net.0.proj"): 1665, block(2, "attn.to_q"): 400, block(2, "attn.to_k"): 400}
    ranks |= {block(2, "attn.to_v"): 225, block(3, "attn.to_q"): 64, block(3, "attn.to_k"): 64}
    # Block 4 follows the dropped block 1: its ff1 pair, 256 padded, is block 3's in the base module.
    ranks[block(4, "ff.net.0.proj")] = 200
    moved = {name: name for name in kept} | {block(4, "ff.net.0.proj"): block(3, "ff.net.0.proj")}
    config = FL2VA_CONFIG | {"num_layers": 5, "dropped_blocks": [1], "lowrank_ranks": ranks}
    halves = {".down.weight": lambda rank: torch.randn(rank, 8), ".up.weight": lambda rank: torch.randn(8, rank)}
    state = {name + half: make(rank) for name, rank in ranks.items() for half, make in halves.items()}

    monkeypatch.delenv(pf.FACTORED_FLAG, raising=False)
    off = MiniMaxH3FlashLayout.from_config(config)
    assert off.factored == () and "factored_ranks" not in off.base_config(config)
    dense, expected = flash_state_to_base(dict(state), off), dict(state)
    densify_lowrank(expected)
    compact_blocks(expected, off)
    assert list(dense) == list(expected) and all(torch.equal(dense[key], expected[key]) for key in dense)

    monkeypatch.setenv(pf.FACTORED_FLAG, "1")
    on = MiniMaxH3FlashLayout.from_config(config)
    assert on.factored == ((1664, 1024), (0, 0), (0, 0), (256, 0)) == on.base_config(config)["factored_ranks"]
    assert on.factored_blocks == (2, 1) and off.factored_blocks == (0, 0)
    factored = flash_state_to_base(dict(state), on)
    pairs = {new + half: state[old + half] for old, new in moved.items() for half in halves}
    assert set(factored) == set(dense) - {f"{name}.weight" for name in moved.values()} | set(pairs)
    assert all(torch.equal(factored[key], pairs[key] if key in pairs else dense[key]) for key in factored)

    # A layer's name keeps that layer's pairs alone: the other's are multiplied to dense with the rest.
    layouts = {"1": on}
    for value, layer, kept_at in (
        ("ff1", "ff.", ((1664, 0), (0, 0), (0, 0), (256, 0))),
        ("to_qkv", "attn.", ((0, 1024), (0, 0), (0, 0), (0, 0))),
    ):
        monkeypatch.setenv(pf.FACTORED_FLAG, value)
        layouts[value] = only = MiniMaxH3FlashLayout.from_config(config)
        assert only.factored == kept_at
        one = flash_state_to_base(dict(state), only)
        own = {key: pair for key, pair in pairs.items() if f".{layer}" in key}
        assert set(one) == set(dense) - {key.replace(".down", "").replace(".up", "") for key in own} | set(own)
        assert all(torch.equal(one[key], own[key] if key in own else dense[key]) for key in one)

    # Each choice caches under its own name, and off under the name it has without the switch.
    monkeypatch.setattr(MiniMaxH3Pipeline, "_dit_weight_mode", lambda self: "bf16")
    pipeline = object.__new__(MiniMaxH3FlashPipeline)
    pipeline.flash_subfolder, pipeline._flash_digest, pipeline.flash_layout = "fl2va_bf16", "0" * 64, off
    assert (name := pipeline._dit_weight_mode()) == "bf16_flash_fl2va_bf16_000000000000"
    names = set()
    for layout in layouts.values():
        pipeline.flash_layout = layout
        names.add(pipeline._dit_weight_mode())
    assert len(names) == len(layouts) and all(each.startswith(f"{name}_factored_") for each in names)

    # On with no pair within the limits is the dense load, a layer's name with none of that layer's within them too.
    no_qkv = config | {"lowrank_ranks": {name: rank for name, rank in ranks.items() if ".ff." in name}}
    for value, without in (("1", FL2VA_CONFIG), ("to_qkv", no_qkv)):
        monkeypatch.setenv(pf.FACTORED_FLAG, value)
        assert MiniMaxH3FlashLayout.from_config(without).factored == ()


def test_the_wide_key_reaches_the_transformer_beside_the_pairs_kept_and_keeps_their_cache_name(
    monkeypatch, expect_error
):
    names = ("ff.net.0.proj", "attn.to_q", "attn.to_k", "attn.to_v")
    config = FL2VA_CONFIG | {"lowrank_ranks": {f"transformer_blocks.0.{name}": 64 for name in names}}
    monkeypatch.setattr(MiniMaxH3Pipeline, "_dit_weight_mode", lambda self: "bf16")
    pipeline = object.__new__(MiniMaxH3FlashPipeline)
    pipeline.flash_subfolder, pipeline._flash_digest = "fl2va_bf16", "0" * 64
    monkeypatch.setenv(pf.FACTORED_FLAG, "1")
    monkeypatch.delenv(pf.FACTORED_WIDE_FLAG, raising=False)
    pipeline.flash_layout = on = MiniMaxH3FlashLayout.from_config(config)
    assert on.factored and not on.factored_wide
    on_name = pipeline._dit_weight_mode()
    for value, wide in (("", False), ("0", False), ("1", True)):
        monkeypatch.setenv(pf.FACTORED_WIDE_FLAG, value)
        monkeypatch.setenv(pf.FACTORED_FLAG, "1")
        pipeline.flash_layout = MiniMaxH3FlashLayout.from_config(config)
        assert pipeline.flash_layout == replace(on, factored_wide=wide)
        assert pipeline.flash_layout.base_config(config)["factored_wide"] is wide
        assert pipeline._dit_weight_mode() == on_name, "the weights are the same"
        monkeypatch.setenv(pf.FACTORED_FLAG, "0")
        assert "factored_wide" not in MiniMaxH3FlashLayout.from_config(config).base_config(config), "no pair kept"
    monkeypatch.setenv(pf.FACTORED_WIDE_FLAG, "yes")
    with expect_error(ValueError, "must be 0 or 1"):
        MiniMaxH3FlashLayout.from_config(config)


def test_only_t2va_with_unsharded_weights_keeps_its_pairs(tmp_path, monkeypatch, expect_error):
    """ref2va, never measured and sharded over SP at dynamic length, loads dense with the switch on, and so does t2va
    with its weights sharded over SP."""
    names = ("ff.net.0.proj", "attn.to_q", "attn.to_k", "attn.to_v")
    ranks = {f"transformer_blocks.0.{name}": 64 for name in names}
    config = FL2VA_CONFIG | {"num_layers": 4, "dropped_blocks": [1], "lowrank_ranks": ranks}
    monkeypatch.setenv(pf.FACTORED_FLAG, "1")
    for task, subfolder in pf.FLASH_SUBFOLDERS.items():
        folder = _toy_flash_folder(tmp_path / task)
        (folder / "fl2va_bf16").rename(folder / subfolder)
        (folder / subfolder / "config.json").write_text(json.dumps(config))
        pipeline = object.__new__(MiniMaxH3FlashPipeline)
        pipeline._load_flash(task, folder)
        assert bool(pipeline.flash_layout.factored) == (task == "t2va")

    # A hot swap learns of the sharding at the build: there the layout turns dense, under the dense cache name.
    monkeypatch.setattr(MiniMaxH3Pipeline, "_build_transformer", lambda self: self._read_config("transformer"))
    for sharded in (False, True):
        pipeline = _built_base_pipeline()
        pipeline.dit_fsdp = sharded
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=tmp_path / "t2va")
        assert ("factored_ranks" in pipeline._build_transformer()) == (not sharded)
        assert ("_factored_" in pipeline._dit_weight_mode()) == (not sharded)

    dims = dict(hidden_size=256, num_attention_heads=8, attention_head_dim=32, ffn_dim=256, rope_freq_dim=4)
    with expect_error(ValueError, "FSDP off"):
        _one_block_transformer(monkeypatch, (), **dims, factored_ranks=[(128, 128)], is_fsdp=True)


def test_a_kept_pair_lands_on_its_block_s_new_index_past_a_dropped_block():
    """Block 2 follows the dropped block 1: its ff1 pair is block 1's in the base module, and block 0's is dense."""
    layout = MiniMaxH3FlashLayout(
        gate=0.25, num_layers=3, dropped_blocks=(1,), time_embed_dim=16, factored=((0, 0), (128, 0))
    )
    key, shapes = "transformer_blocks.{}.ff.net.0.proj.{}".format, {"down.weight": (2, 4), "up.weight": (4, 2)}
    state = {key(block, half): torch.randn(shape) for block in (0, 2) for half, shape in shapes.items()}
    base = flash_state_to_base(dict(state), layout)
    assert set(base) == {key(0, "weight"), key(1, "down.weight"), key(1, "up.weight")}
    assert all(base[key(1, half)] is state[key(2, half)] for half in shapes)
    assert torch.equal(base[key(0, "weight")], state[key(0, "up.weight")] @ state[key(0, "down.weight")])


@pytest.mark.parametrize(
    ("cls", "task", "mesh", "blackhole", "flag", "rungs"),
    [
        (MiniMaxH3FlashPipeline, "t2va", (4, 8), True, None, (77824, 113664)),
        (MiniMaxH3FlashPipeline, "t2va", (4, 8), True, "0", ()),
        # Not measured there: the reference-picture task, the other meshes and Wormhole's 4x8 read the table as it is.
        (MiniMaxH3FlashPipeline, "ref2va", (4, 8), True, None, ()),
        (MiniMaxH3FlashPipeline, "t2va", (2, 4), True, None, ()),
        (MiniMaxH3FlashPipeline, "t2va", (4, 8), False, None, ()),
        # Every other model: the base class, and the step-distilled class LightX2V, HyperFlow and the Eros family run.
        (MiniMaxH3Pipeline, "t2va", (4, 8), True, None, ()),
        (pt.MiniMaxH3TurboPipeline, "t2va", (4, 8), True, None, ()),
    ],
)
def test_only_flash_reads_the_block_table_floor_and_only_at_its_measured_rungs(
    monkeypatch, cls, task, mesh, blackhole, flag, rungs
):
    monkeypatch.setattr(pf, "is_blackhole", lambda: blackhole)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    if flag is not None:
        monkeypatch.setenv(TABLE_FLOOR_FLAG, flag)
    pipeline = _built_base_pipeline()
    pipeline.__class__ = cls
    pipeline.task, (pipeline.tp_factor, pipeline.sp_factor) = task, mesh
    assert pipeline._table_floor_rungs() == rungs
    # The transformer reads the floor at a rung's rows per device: the two counts it was measured at.
    assert pipeline._table_floor_rows() == frozenset({9728, 14208} if rungs else ())
    pipeline.bucket_denoise = False
    assert pipeline._table_floor_rungs() == (), "the unpadded path was never measured with the floor"


@pytest.mark.parametrize(
    ("floor_rows", "flag", "extra_flag", "rows", "pair", "extra_cores"),
    [
        # Flash's 15 s first + last rung, 14208 rows a device, takes the CCL column's last two cores and the pair that
        # deals evenly over 112.
        ((9728, 14208), None, None, 14208, (256, 512), 2),
        # Without them it takes the pair measured there.
        ((9728, 14208), None, "0", 14208, (192, 512), 0),
        ((9728, 14208), "0", None, 14208, (256, 512), 0),
        # Its 10 s rung keeps the length-keyed pair.
        ((9728, 14208), None, None, 9728, (256, 512), 0),
        # A model without floor rungs (every model but Flash) keeps its pair at 14208 rows too.
        ((), None, None, 14208, (256, 512), 0),
    ],
)
def test_only_a_floor_rung_takes_the_sdpa_chunk_pair_measured_there(
    monkeypatch, floor_rows, flag, extra_flag, rows, pair, extra_cores
):
    for name, value in ((ta.FLOOR_RUNG_SDPA_CHUNKS_FLAG, flag), (ta.FLOOR_RUNG_SDPA_EXTRA_CORES_FLAG, extra_flag)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    attn = _one_block_transformer(monkeypatch, floor_rows).transformer_blocks[0].attn
    attn._ring_sdpa_program_config(rows)
    made = ttnn.SDPAProgramConfig.call_args.kwargs
    assert (made["q_chunk_size"], made["k_chunk_size"]) == pair
    if extra_cores:
        last = ttnn.CoreRange(ttnn.CoreCoord(11, 10 - extra_cores), ttnn.CoreCoord(11, 9))
        assert made["sub_core_grids"] == ttnn.CoreRangeSet([last])
    else:
        assert made["sub_core_grids"] is None


def test_every_floor_rung_sdpa_chunk_pair_sits_at_a_flash_floor_rung():
    floor_rows = {rung // 8 for rung in pf.FLASH_TABLE_FLOOR_RUNGS[("t2va", 4, 8)]}
    assert set(ta.FLOOR_RUNG_SDPA_CHUNKS) | set(ta.FLOOR_RUNG_SDPA_EXTRA_CORES) <= floor_rows


@pytest.mark.parametrize(
    ("cls", "flag", "added"),
    [
        (MiniMaxH3FlashPipeline, None, (73728, 77824, 109568, 113664)),
        (MiniMaxH3FlashPipeline, "0", ()),
        # Every other model keeps the very tuple it was given, whatever the flag says.
        (MiniMaxH3Pipeline, None, ()),
        (MiniMaxH3Pipeline, "1", ()),
        (pt.MiniMaxH3TurboPipeline, "1", ()),
    ],
)
def test_a_ladder_gains_the_table_floor_rungs_it_lacks_and_is_itself_without_any(monkeypatch, cls, flag, added):
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    if flag is not None:
        monkeypatch.setenv(TABLE_FLOOR_FLAG, flag)
    pipeline = _built_base_pipeline()
    pipeline.__class__ = cls
    served = pipeline.bucket_ladder
    pipeline.bucket_ladder = ladder = pipeline._ladder_with_floor_rungs(served)
    if not added:
        assert ladder is served
        return
    assert ladder == tuple(sorted(served + added)) and len(ladder) == len(served) + len(added)
    tokens = (76800, 76801, 77824, 77825, 82688)
    tokens_15s = (111616, 111617, 113664, 113665)
    for anchors in (FIRST_LAST, ("first", "first_hold", "last")):
        assert [pipeline._select_bucket(n, anchors) for n in tokens] == [76800, 77824, 77824, 82688, 82688]
        assert [pipeline._select_bucket(n, anchors) for n in tokens_15s] == [111616, 113664, 113664, 120320]
    # Measured on first + last clips only: a text, first-keyframe or last-keyframe request of that length keeps the
    # rung it had, and so does a first + last one once the floor is off.
    for anchors in ((), ("first",), ("first", "first_hold"), ("last",)):
        assert [pipeline._select_bucket(n, anchors) for n in tokens] == [76800, 82688, 82688, 82688, 82688]
        assert [pipeline._select_bucket(n, anchors) for n in tokens_15s] == [111616, 120320, 120320, 120320]
    for anchors in (("first",), ("first", "first_hold"), ("last",)):
        assert pipeline._request_ladder(anchors, 73386) == served
    assert pipeline._request_ladder((), 73386) == tuple(sorted(served + (73728, 109568)))
    assert pipeline._request_ladder(FIRST_LAST, 73386) == tuple(sorted(served + (77824, 113664)))
    # 15 s at 1344x768 packs to 109151 tokens from text alone: the rung of its own, which no keyframe request reads.
    kinds = ((), ("first",), ("first", "first_hold"), ("last",), FIRST_LAST)
    by_kind = [pipeline._select_bucket(109151, anchors) for anchors in kinds]
    assert by_kind == [109568, 111616, 111616, 111616, 111616]
    # 10 s packs to 73386 tokens and the prompt's: under the text rung 73728, which no keyframe request reads.
    assert [pipeline._select_bucket(73386 + 89, anchors) for anchors in kinds[1:]] == [76800] * 4
    for pipeline._force_bucket in (73728, 77824):
        assert pipeline._select_bucket(1000) == pipeline._force_bucket, "warm-up reaches the rung with any request"
    pipeline._force_bucket = None
    # Nothing to add: the rung is there already, or it is not under the top rung (the admission cap stays).
    assert pipeline._ladder_with_floor_rungs(ladder) is ladder
    short = tuple(rung for rung in served if rung < 73728)
    assert pipeline._ladder_with_floor_rungs(short) is short


@pytest.mark.parametrize(
    "aspect, seconds, anchors, rung",
    [
        ((9, 16), 10, FIRST_LAST, 82688),
        ((9, 16), 15, FIRST_LAST, 113664),
        ((16, 9), 10, FIRST_LAST, 77824),
        ((16, 9), 15, FIRST_LAST, 113664),
        ((21, 9), 10, FIRST_LAST, 77824),
        ((21, 9), 15, FIRST_LAST, 113664),
        ((9, 16), 10, (), 73728),
    ],
    ids=["768x1344-10s", "768x1344-15s", "1344x768-10s", "1344x768-15s", "1536x672-10s", "1536x672-15s", "text"],
)
def test_first_last_at_768x1344_takes_no_floor_rung_at_10_s_and_every_other_cell_keeps_its_rung(
    monkeypatch, aspect, seconds, anchors, rung
):
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    monkeypatch.delenv(FLOOR_EVERY_CANVAS_FLAG, raising=False)
    pipeline = _built_base_pipeline()
    pipeline.__class__ = MiniMaxH3FlashPipeline
    pipeline.bucket_ladder = pipeline._ladder_with_floor_rungs(pipeline.bucket_ladder)
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16)
    height, width = packing.resolve_canvas_size(*aspect)
    rows = (height // packing.MINIMAX_H3_CANVAS_MULTIPLE) * (width // packing.MINIMAX_H3_CANVAS_MULTIPLE)
    frames = policy.get_num_frames(seconds)
    audio, video = packing.audio_latent_num_frames(frames), packing.video_latent_num_frames(frames) * rows
    # The served first + last request packs its prompt and two pictures to 2288 tokens: 77690 at 10 s, 113366 at 15 s.
    tokens = packing.packed_sequence_length(2288 if anchors else 100, audio, video, len(anchors) * rows)
    canvas = (height // 16, width // 16)
    assert pipeline._select_bucket(tokens, anchors, canvas=canvas) == rung
    monkeypatch.setenv(FLOOR_EVERY_CANVAS_FLAG, "1")
    every_canvas = 77824 if rung == 82688 else rung
    assert pipeline._select_bucket(tokens, anchors, canvas=canvas) == every_canvas, "the switch gives the rung back"


@pytest.mark.parametrize("aspect", [(16, 9), (21, 9), (9, 16)], ids=["1344x768", "1536x672", "768x1344"])
def test_the_text_rung_73728_serves_only_the_10_s_request_it_was_measured_on(monkeypatch, aspect):
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    pipeline = _built_base_pipeline()
    pipeline.__class__ = MiniMaxH3FlashPipeline
    pipeline.bucket_ladder = pipeline._ladder_with_floor_rungs(pipeline.bucket_ladder)
    height, width = packing.resolve_canvas_size(*aspect)
    rows = (height // packing.MINIMAX_H3_CANVAS_MULTIPLE) * (width // packing.MINIMAX_H3_CANVAS_MULTIPLE)

    def rungs(seconds, prompts):
        frames = policy.get_num_frames(seconds)
        audio, video = packing.audio_latent_num_frames(frames), packing.video_latent_num_frames(frames) * rows
        return [pipeline._select_bucket(packing.packed_sequence_length(prompt, audio, video)) for prompt in prompts]

    assert rungs(10, range(1, 344)) == [73728] * 342 + [76800]
    # 9 s reaches the rung's length only with its longest prompts, which no clip was rendered at.
    assert rungs(9, (2878, 2879, 3008)) == [71168, 76800, 76800]
