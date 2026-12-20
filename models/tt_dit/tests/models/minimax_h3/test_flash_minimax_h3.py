# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

import ttnn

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
    FLASH_LOWRES_6_ENV,
    FLASH_SIGMA_GRIDS,
    FLASH_STEPS_JOB_ENV,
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


def _toy_flash_folder(root, seed=0, subfolder="fl2va_bf16"):
    """What a Flash pipeline reads before its transformer: the config, the index and the two time embedders."""
    directory = root / subfolder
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
    monkeypatch.delenv("MINIMAX_H3_FLASH_VOICE_OWN_LENGTH", raising=False)
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    pipeline = _built_base_pipeline()
    before = dict(vars(pipeline))
    assert pipeline._lowres_weights() is None and pipeline._select_bucket(77824, FIRST_LAST) == 82688
    assert pipeline._reference_audio_pad_to_max_duration is True
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))

    assert type(pipeline) is MiniMaxH3FlashPipeline
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT)
    assert pipeline._select_bucket(77824, FIRST_LAST) == 77824, "Flash's table-floor rung is served"
    # Its own name in the per-weights default tables: none of the plain model's rows apply to Flash.
    assert pipeline._lowres_weights() == pipeline._flash_digest != None  # noqa: E711
    assert pipeline._reference_audio_pad_to_max_duration is True, "a reference voice is encoded padded to 604 hops"
    monkeypatch.setenv("MINIMAX_H3_FLASH_VOICE_OWN_LENGTH", "1")
    assert pipeline._reference_audio_pad_to_max_duration is False, "the off key gives the own-length rows"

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


@pytest.mark.parametrize(
    ("cls", "shape", "key", "expected"),
    [
        (MiniMaxH3Pipeline, (4, 8), None, True),
        (MiniMaxH3FlashPipeline, (4, 8), None, False),
        (MiniMaxH3FlashPipeline, (4, 32), None, True),
        (MiniMaxH3FlashPipeline, (4, 8), "1", True),
        (MiniMaxH3Pipeline, (4, 8), "0", False),
    ],
)
def test_reference_voice_encoder_split_by_model_and_mesh(cls, shape, key, expected):
    """Both Blackhole presets split the encoder over time; Flash leaves the 4x8's off unless the build found the
    env key at 1."""
    pipeline = object.__new__(cls)
    pipeline.mesh_device = SimpleNamespace(shape=shape)
    pipeline._preset_audio_t_shard, pipeline._audio_t_shard_key = pm._PRESETS_BH[shape]["audio_t_shard"], key
    assert pipeline.audio_t_shard is expected


def test_adopt_and_release_build_the_reference_voice_encoder_again_for_their_split(tmp_path, monkeypatch):
    """A 4x8 pipeline's encoder is built split; Flash adopts it and the next use builds an unsplit one, the split
    one evicted through the table; after `release` the next use builds a split one again."""
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.setattr(pm, "_is_host_rank", lambda: False)  # no build log, no device

    def encoder(**kwargs):
        module = MagicMock(parallel_config=kwargs["parallel_config"])
        module.is_loaded.return_value = True
        return module

    monkeypatch.setattr(pm, "MiniMaxH3AudioEncoder", encoder)
    pipeline = _built_base_pipeline()
    pipeline.mesh_device, pipeline._preset_audio_t_shard = SimpleNamespace(shape=(4, 8)), True
    pipeline.audio_ccl_manager, pipeline._audio_encoder, pipeline.trace_denoise = object(), None, False
    pipeline.audio_config = dict(encoder_dim=1, encoder_rates=[2], latent_dim=1, latent_channels=1)
    pipeline.audio_config["num_attention_heads"] = 1
    pipeline._ensure_residency_entry = pipeline._load_resident = lambda module: None
    evicted: list = []
    pipeline.residency = SimpleNamespace(evict=evicted.append)

    split = pipeline._prepare_audio_encoder()
    assert pipeline.audio_t_shard is True and split.parallel_config.factor == 8
    assert pipeline._prepare_audio_encoder() is split

    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    assert pipeline.audio_t_shard is False
    unsplit = pipeline._prepare_audio_encoder()
    assert unsplit is not split and unsplit.parallel_config is None
    assert evicted == [split]
    assert pipeline._prepare_audio_encoder() is unsplit

    MiniMaxH3FlashPipeline.release(pipeline)
    assert pipeline.audio_t_shard is True
    assert pipeline._prepare_audio_encoder().parallel_config.factor == 8
    assert evicted == [split, unsplit]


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


def test_release_drops_what_c2s_mode_full_kept(tmp_path, monkeypatch):
    """Mode full keeps a host mask, device buffers and the attention's dispatch record: none outlives Flash."""
    pipeline = _built_base_pipeline()
    before = dict(vars(pipeline))
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    pipeline._c2s, pipeline._c2s_late, pipeline._c2s_bound, pipeline._c2s_sound_hold = "full", True, True, True
    pipeline._c2s_host, pipeline._c2s_held, pipeline._c2s_warm = object(), {(): object()}, frozenset({1024})
    monkeypatch.setattr(ta, "dispatch_record", [])

    MiniMaxH3FlashPipeline.release(pipeline)
    assert vars(pipeline) == before and ta.dispatch_record is None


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


CARD_4_STEP_GRID = (1.0, 0.681872, 0.205019, 0.036496, 0.0)


@pytest.mark.parametrize(
    ("job", "passed", "grid"),
    [
        ("4", None, CARD_4_STEP_GRID),
        ("4", 7, CARD_4_STEP_GRID),  # the key wins over the count a request passes
        (None, None, FLASH_SIGMA_GRIDS[6]),
        ("", None, FLASH_SIGMA_GRIDS[6]),
        ("6", None, FLASH_SIGMA_GRIDS[6]),
        (None, 5, CARD_4_STEP_GRID),  # no key: the request's own count
    ],
)
@pytest.mark.parametrize("task", ["t2va", "ref2va"])  # text and first + last jobs; reference jobs
def test_the_per_job_steps_key_picks_the_grid_a_request_samples(
    tmp_path, monkeypatch, expect_error, job, passed, grid, task
):
    pipeline = _built_base_pipeline()
    pipeline.task = task
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path, subfolder=pf.FLASH_SUBFOLDERS[task]))
    # The base call itself, down the task's own route to where it builds the request's schedulers: the prompt encode
    # is a stand-in, the rest is what the route reads on its way there, and what follows needs a device.
    pipeline._force_pad_to = pipeline.vae_output_type = None
    pipeline._log_generation, pipeline.transformer_config = False, {"patch_size": (1, 2, 2)}
    pipeline.vae_config, pipeline.audio_config = SimpleNamespace(spatial_compression_ratio=16), {"decoder_rates": [800]}
    pipeline.mesh_device = SimpleNamespace(num_program_cache_entries=lambda: 0)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_encode_request_prompt", lambda *args: (None, None))
    schedulers, build = [], pipeline._build_schedulers

    def stop(num_inference_steps):
        schedulers.extend(build(num_inference_steps))
        raise RuntimeError("the schedulers are built")

    pipeline._build_schedulers = stop
    monkeypatch.delenv(FLASH_STEPS_JOB_ENV, raising=False)
    if job is not None:
        monkeypatch.setenv(FLASH_STEPS_JOB_ENV, job)

    request = {"references": [pm.MiniMaxH3Reference(image=Image.new("RGB", (64, 64)))]} if task == "ref2va" else {}
    if passed is not None:
        request["num_inference_steps"] = passed
    with expect_error(RuntimeError, "the schedulers are built"):
        pipeline("a prompt", **request)
    contract = pipeline.contract(len(grid) - 1)
    assert contract.sigmas == grid
    for scheduler, shift in zip(schedulers, (VIDEO_SHIFT, AUDIO_SHIFT), strict=True):
        torch.testing.assert_close(scheduler.sigmas, contract.modality_sigmas(shift), rtol=0, atol=0)


@pytest.mark.parametrize("job", ["8", "5", "4-6", "four"])
@pytest.mark.parametrize("warming", [False, True])  # a job; a warm-up, so a worker begun with a bad value never serves
def test_the_per_job_steps_key_refuses_any_value_but_4_and_6(tmp_path, monkeypatch, expect_error, job, warming):
    pipeline = _built_base_pipeline()
    pipeline._warming = warming
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, **kwargs: pytest.fail("reached the base"))
    monkeypatch.setenv(FLASH_STEPS_JOB_ENV, job)
    with expect_error(ValueError, FLASH_STEPS_JOB_ENV):
        pipeline("a prompt")


_SPARSE_2_TO_4 = [True, False, False, False, True, True]


@pytest.mark.parametrize("sparse_key", [policy.SOL_SPARSE_STEPS_ENV, policy.SOL_SPARSE_STEPS_JOB_ENV])  # worker, job
@pytest.mark.parametrize(
    ("job", "passed", "dense"),
    [
        ("4", None, [True] * 4),
        ("4", 7, [True] * 4),
        (None, 5, [True] * 4),  # 4 forwards by the request's own count
        ("6", None, _SPARSE_2_TO_4),
        ("6", 5, _SPARSE_2_TO_4),
        (None, None, _SPARSE_2_TO_4),
    ],
)
def test_a_request_of_4_forwards_runs_every_forward_dense(tmp_path, monkeypatch, sparse_key, job, passed, dense):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    pipeline._sol_schedule = policy.SolSchedule(tau=1.25, dense_steps=1, dense_layers=0)
    for name in (policy.SOL_DENSE_JOB_ENV, policy.SOL_SPARSE_STEPS_ENV, policy.SOL_SPARSE_STEPS_JOB_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(sparse_key, "2-4")
    monkeypatch.delenv(FLASH_STEPS_JOB_ENV, raising=False)
    if job:
        monkeypatch.setenv(FLASH_STEPS_JOB_ENV, job)

    def dense_forwards(self, prompt, *, num_inference_steps):
        """The base call, cut down to what `_denoise` asks of each forward of a 10 s text job with no low-res stage."""
        forwards = num_inference_steps - 1
        return [self._is_sol_dense_step(step, num_latent_frames=61, job=("text", forwards)) for step in range(forwards)]

    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", dense_forwards)
    request = {} if passed is None else {"num_inference_steps": passed}
    assert pipeline("a prompt", **request) == dense

    # With no Sol-Attn schedule in force there is no dense step to name.
    pipeline._sol_schedule = None
    assert not any(pipeline("a prompt", **request))


def test_a_warm_up_keeps_its_step_count_under_the_per_job_steps_key(tmp_path, monkeypatch):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, *, num_inference_steps: num_inference_steps)
    monkeypatch.setenv(FLASH_STEPS_JOB_ENV, "4")
    pipeline._warming = True
    assert pipeline("a prompt", num_inference_steps=3) == 3


_PICTURE = Image.new("RGB", (64, 64))


@pytest.mark.parametrize(
    "job, six, pictures, stage",
    [
        ("4", None, {}, (1, 64, 112)),  # the fast setting's text job: its first forward at 2/3 of 96x168
        ("4", None, {"image": _PICTURE}, None),
        ("4", None, {"image": _PICTURE, "last_image": _PICTURE}, None),
        ("4", None, {"references": [pm.MiniMaxH3Reference(image=_PICTURE)]}, None),
        ("6", None, {}, None),
        ("6", "1", {}, (1, 64, 112)),  # the 6-forward text job under its own key
        ("6", "1", {"image": _PICTURE}, None),
        ("6", "1", {"image": _PICTURE, "last_image": _PICTURE}, None),
    ],
)
def test_a_text_job_of_4_forwards_or_6_under_its_key_takes_a_lowres_first_stage(
    tmp_path, monkeypatch, job, six, pictures, stage
):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    pipeline.transformer_config = FL2VA_CONFIG
    monkeypatch.setenv(FLASH_STEPS_JOB_ENV, job)
    if six:
        monkeypatch.setenv(FLASH_LOWRES_6_ENV, six)
    else:
        monkeypatch.delenv(FLASH_LOWRES_6_ENV, raising=False)

    def first_stage(self, prompt, *, num_inference_steps, **kwargs):
        """The base call, cut down to the low-res first stage it asks for a 10 s 1344x768 job."""
        return self._lowres_stage(num_inference_steps - 1, 61, 96, 168)

    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", first_stage)
    # Without the keys, and under the 0 a server sends to turn the stage off, no job has one.
    monkeypatch.delenv(pm.LOWRES_STEPS_ENV, raising=False)
    monkeypatch.delenv(policy.LOWRES_SCALE_ENV, raising=False)
    assert pipeline("a prompt", **pictures) is None
    monkeypatch.setenv(pm.LOWRES_STEPS_ENV, "0")
    assert pipeline("a prompt", **pictures) is None
    # The keys reach a job through the environment, whether its request or its worker set them.
    monkeypatch.setenv(pm.LOWRES_STEPS_ENV, "1")
    monkeypatch.setenv(policy.LOWRES_SCALE_ENV, "2/3")
    assert pipeline("a prompt", **pictures) == stage


@pytest.mark.parametrize(
    "key, pictures, warming, on",
    [
        ("0.005", {"image": _PICTURE}, False, True),
        (None, {"image": _PICTURE}, False, False),  # unset: the request's own rows and schedule
        ("0", {"image": _PICTURE}, False, False),
        ("0.005", {"image": _PICTURE}, True, False),  # a warm-up keeps its own schedule
        ("0.005", {}, False, False),
        ("0.005", {"image": _PICTURE, "last_image": _PICTURE}, False, True),  # the still is the start picture's
    ],
)
def test_the_start_prior_key_starts_a_start_picture_job_as_a_still_clip_at_its_sigma(
    tmp_path, monkeypatch, expect_error, key, pictures, warming, on
):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    pipeline._warming = warming
    anchors = 4 if "last_image" in pictures else 2  # 2 rows a picture, then 3 latent frames of 2 rows
    rows = torch.randn(anchors + 6, 3, generator=torch.Generator().manual_seed(0))
    grid = pipeline.contract(pf.FLASH_DEFAULT_FORWARDS).modality_sigmas(VIDEO_SHIFT)

    def to_the_denoise(self, prompt, *, num_inference_steps, **kwargs):
        """The base call, cut down to what it hands on: the request's rows and the schedule of its 6 forwards."""
        scheduler = pm.MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
        scheduler.set_timesteps(sigmas=grid)
        return self._denoise_and_decode(
            layout=SimpleNamespace(num_condition_video_rows=anchors),
            video_rows=rows.clone(),
            scheduler=scheduler,
            num_latent_frames=3,
        )

    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", to_the_denoise)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_denoise_and_decode", lambda self, **kwargs: kwargs)
    monkeypatch.delenv(pf.FLASH_START_PRIOR_ENV, raising=False)
    if key is not None:
        monkeypatch.setenv(pf.FLASH_START_PRIOR_ENV, key)
    handed = pipeline("a prompt", **pictures)
    scheduler = handed["scheduler"]
    # A value that is no share in the range is refused by name, whatever the request and in a warm-up too.
    for bad in ("0.02", "-0.005", "half"):
        monkeypatch.setenv(pf.FLASH_START_PRIOR_ENV, bad)
        with expect_error(ValueError, pf.FLASH_START_PRIOR_ENV):
            pipeline("a prompt", **pictures)
    if not on:
        assert torch.equal(handed["video_rows"], rows) and torch.equal(scheduler.sigmas, grid)
        return
    # The pictures' rows stay; each latent frame is its noise with 0.5 % of them, the sample at sigma 0.995.
    assert torch.equal(handed["video_rows"][:anchors], rows[:anchors])
    torch.testing.assert_close(handed["video_rows"][anchors:], 0.995 * rows[anchors:] + 0.005 * rows[:2].repeat(3, 1))
    # The first forward starts at that sigma and ends where it did; the others are the grid's.
    torch.testing.assert_close(scheduler.sigmas, torch.cat([torch.tensor([0.995]), grid[1:]]), rtol=0, atol=0)
    torch.testing.assert_close(scheduler.timesteps[0], torch.tensor(0.005), rtol=0, atol=1e-7)
    assert torch.equal(pipeline._step_endpoints(scheduler, scheduler)[0], 1.0 - grid[1:])
    # The largest share still leaves the first forward a step on every grid.
    for forwards in FLASH_SIGMA_GRIDS:
        assert 1.0 - pf.FLASH_START_PRIOR_MAX > pipeline.contract(forwards).modality_sigmas(VIDEO_SHIFT)[1]


def _one_block_transformer(monkeypatch, floor_rows, balanced_rows=()):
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
    assert {canvas: pipeline._balanced_pins_at(79872, canvas) for canvas in canvases} == canvases, "the floor's gate"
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
    transformer = _one_block_transformer(monkeypatch, {9728, 9984}, balanced_rows={9728})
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
        assert attn.agmm_table_floor_rows == block.agmm_table_floor_rows == ({9728} if on is False else {9728, 9984})
    assert (ff1_pin := block._ff1_pins[9728].matmul_config).M_block_size == 8 and ff1_pin.N_block_size == 16


def test_warmup_runs_a_balanced_pins_rung_on_the_table_canvas_too(monkeypatch):
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    monkeypatch.delenv("MINIMAX_H3_AGMM_MODE", raising=False)
    pipeline = _built_base_pipeline()
    pipeline.agmm_mode, pipeline.vae_config = None, SimpleNamespace(spatial_compression_ratio=16)
    pipeline.bucket_ladder = (73728, 77824, 82688)
    ran = []

    def run_forced(rung, prompt, request):
        """What `_denoise` leaves: the bucket warm for the request's pins."""
        pins = pipeline._balanced_pins_at(rung, (request["height"] // 16, request["width"] // 16))
        state = pipeline._buckets.setdefault(rung, pm._BucketState())
        state.warm, state.warm_table = state.warm or pins, state.warm_table or not pins
        ran.append((rung, request["width"], request["height"]))

    monkeypatch.setattr(pipeline, "_run_forced", run_forced)
    monkeypatch.setattr(pm, "_is_host_rank", lambda: False)
    request = dict(num_frames=124, height=768, width=1344)
    # Every model but Flash walks the ladder once. Flash runs its pinned rung a second time, at 1536x672: the gate
    # turns that canvas down, so its first request would compile the table's programs there.
    for cls, table in ((MiniMaxH3Pipeline, []), (MiniMaxH3FlashPipeline, [(77824, 1536, 672)])):
        pipeline.__class__, pipeline._buckets = cls, {}
        ran.clear()
        for _ in range(2):  # the second warmup finds every program made
            pipeline._warm_denoise_buckets("prompt", request, {})
        assert ran == [(82688, 1344, 768), (77824, 1344, 768), *table, (73728, 1344, 768)]
    monkeypatch.setenv("MINIMAX_H3_AGMM_MODE", "accurate")
    assert pipeline._table_key_request(77824, request) is None, "the off value leaves the rung one key"


def test_warmup_of_named_rungs_binds_them_all_then_captures_them_and_runs_nothing_else(monkeypatch):
    """A host's own ladder, set after the load: the rungs its requests land on are cold until it names them."""
    pipeline = _built_base_pipeline()
    pipeline.dynamic_length, pipeline.trace_audio, pipeline.trace_denoise = False, True, True
    pipeline.bucket_ladder, pipeline._buckets = (73728, 77824, 79872, 81920), {}
    ran, captured, encodes = [], set(), []
    # A kept reference-audio encoder is run once a call, before any bind: its first forward is not the first job's.
    pipeline.task, pipeline._audio_encoder_kept, pipeline.audio_ccl_manager = "ref2va", True, None
    encoder = lambda waveform: encodes.append((tuple(waveform.shape), list(ran)))
    monkeypatch.setattr(pipeline, "_prepare_audio_encoder", lambda: encoder)

    def run_forced(rung, prompt, request):
        assert pipeline.trace_audio, "audio decodes as served: an untraced decode beside a live trace raises"
        state = pipeline._buckets.setdefault(rung, pm._BucketState())
        ran.append((rung, request["references"], "capture" if state.warm else "bind"))
        captured.update({rung} if state.warm else ())
        state.warm = state.warm_table = True

    monkeypatch.setattr(pipeline, "_run_forced", run_forced)
    monkeypatch.setattr(pipeline, "_rung_captured", captured.__contains__)
    monkeypatch.setattr(pm, "_is_host_rank", lambda: False)
    shape = dict(num_frames=124, height=768, width=1344)
    requests = {79872: dict(shape, references="audio"), 81920: dict(shape, references="pictures")}
    for _ in range(2):  # the second call finds both rungs warm and captured
        pipeline.warmup(rungs=tuple(requests), rung_requests=requests)
        assert ran == [
            (81920, "pictures", "bind"),
            (79872, "audio", "bind"),
            (81920, "pictures", "capture"),
            (79872, "audio", "capture"),
        ]
    assert set(pipeline._buckets) == set(requests) and (pipeline.trace_audio, pipeline._warming) == (True, False)
    padded = tuple(pm.pad_waveform_to_max_duration(torch.zeros(2, 1))[:, None].shape)
    assert encodes == [(padded, [])] + [(padded, ran)], "one padded encode a call, ahead of the binds"
    pipeline.task = "t2va"
    pipeline.warmup(rungs=tuple(requests), rung_requests=requests)
    assert len(encodes) == 2, "a task with no reference audio loads and runs no encoder"


@pytest.mark.parametrize("rungs, message", [((75776,), "not on bucket_ladder"), ((77824,), "no rung_requests entry")])
def test_warmup_of_named_rungs_refuses_a_rung_off_the_ladder_or_with_no_request(expect_error, rungs, message):
    pipeline = _built_base_pipeline()
    pipeline.dynamic_length, pipeline.bucket_ladder, pipeline._buckets = False, (73728, 77824), {}
    with expect_error(ValueError, message):
        pipeline.warmup(rungs=rungs, rung_requests={73728: {}, 75776: {}})
    assert pipeline._buckets == {} and not pipeline._warming, "nothing ran"


@pytest.mark.parametrize(
    ("cls", "task", "mesh", "blackhole", "flag", "rungs", "rows"),
    [
        (MiniMaxH3FlashPipeline, "t2va", (4, 8), True, None, (77824, 79872, 113664), {9728, 9984, 14208}),
        (MiniMaxH3FlashPipeline, "t2va", (4, 8), True, "0", (), set()),
        # A reference job reads it at the one rung its 10 s request packs to.
        (MiniMaxH3FlashPipeline, "ref2va", (4, 8), True, None, (79872,), {9984}),
        # Not measured there: the other meshes and Wormhole's 4x8 read the table as it is.
        (MiniMaxH3FlashPipeline, "t2va", (2, 4), True, None, (), set()),
        (MiniMaxH3FlashPipeline, "t2va", (4, 8), False, None, (), set()),
        # Every other model: the base class, and the step-distilled class LightX2V, HyperFlow and the Eros family run.
        (MiniMaxH3Pipeline, "t2va", (4, 8), True, None, (), set()),
        (pt.MiniMaxH3TurboPipeline, "t2va", (4, 8), True, None, (), set()),
    ],
)
def test_only_flash_reads_the_block_table_floor_and_only_at_its_measured_rungs(
    monkeypatch, cls, task, mesh, blackhole, flag, rungs, rows
):
    monkeypatch.setattr(pf, "is_blackhole", lambda: blackhole)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    if flag is not None:
        monkeypatch.setenv(TABLE_FLOOR_FLAG, flag)
    pipeline = _built_base_pipeline()
    pipeline.__class__ = cls
    pipeline.task, (pipeline.tp_factor, pipeline.sp_factor) = task, mesh
    assert pipeline._table_floor_rungs() == rungs
    # The transformer reads the floor at a rung's rows per device: the counts it was measured at.
    assert pipeline._table_floor_rows() == rows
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
        (MiniMaxH3FlashPipeline, None, (73728, 77824, 79872, 109568, 113664)),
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
        assert [pipeline._select_bucket(n, anchors) for n in tokens] == [76800, 77824, 77824, 79872, 82688]
        assert [pipeline._select_bucket(n, anchors) for n in tokens_15s] == [111616, 113664, 113664, 120320]
    # Measured on first + last clips only: a text, first-keyframe or last-keyframe request of that length keeps the
    # rung it had, and so does a first + last one once the floor is off.
    for anchors in ((), ("first",), ("first", "first_hold"), ("last",)):
        assert [pipeline._select_bucket(n, anchors) for n in tokens] == [76800, 82688, 82688, 82688, 82688]
        assert [pipeline._select_bucket(n, anchors) for n in tokens_15s] == [111616, 120320, 120320, 120320]
    for anchors in (("first",), ("first", "first_hold"), ("last",)):
        assert pipeline._request_ladder(anchors, 73386) == served
    assert pipeline._request_ladder((), 73386) == tuple(sorted(served + (73728, 109568)))
    assert pipeline._request_ladder(FIRST_LAST, 73386) == tuple(sorted(served + (77824, 79872, 113664)))
    # The served 10 s first + last request with a full-length prompt packs to 77925 tokens: its rung reads the floor.
    assert pipeline._select_bucket(77925, FIRST_LAST) // 8 == 9984 in pipeline._table_floor_rows()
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


def _flash_reference_pipeline(monkeypatch):
    """A Flash reference pipeline (ref2va) on a Blackhole mesh, with its own rungs in the served ladder."""
    monkeypatch.setattr(pf, "is_blackhole", lambda: True)
    monkeypatch.delenv(TABLE_FLOOR_FLAG, raising=False)
    monkeypatch.delenv("MINIMAX_H3_AGMM_MODE", raising=False)
    pipeline = _built_base_pipeline()
    pipeline.__class__, pipeline.task = MiniMaxH3FlashPipeline, "ref2va"
    pipeline.agmm_mode, pipeline.vae_config = None, SimpleNamespace(spatial_compression_ratio=16)
    pipeline.bucket_ladder = pipeline._ladder_with_floor_rungs(pm.MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8)
    return pipeline


def test_a_reference_job_reads_the_floor_at_its_10_s_rung_on_the_measured_canvas_alone(monkeypatch):
    pipeline = _flash_reference_pipeline(monkeypatch)
    assert pipeline.bucket_ladder == tuple(sorted(pm.MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 + (79872,)))
    # Its start and last pictures are references, so no keyframe reaches the rung choice. The 10 s job at 1344x768
    # packs to 78025 tokens with a voice and to 79700 with a picture sheet.
    assert [pipeline._select_bucket(tokens) for tokens in (78025, 79700, 79873)] == [79872, 79872, 90368]
    assert pipeline._one_canvas_rows() == {9984}
    # Rendered at 1344x768 only: any other canvas keeps the rung and reads the table without its floor.
    assert pipeline._balanced_pins_at(79872, (48, 84)) and not pipeline._balanced_pins_at(79872, (84, 48))


_START_AND_LAST = [pm.MiniMaxH3Reference(image=_PICTURE, anchor=anchor) for anchor in FIRST_LAST]
_SHEET_JOB = [pm.MiniMaxH3Reference(image=_PICTURE)] + _START_AND_LAST
_VOICE_JOB = _START_AND_LAST + [pm.MiniMaxH3Reference(audio=torch.zeros(1, 16000))]
_VIDEO_JOB = _START_AND_LAST + [pm.MiniMaxH3Reference(video=torch.zeros(9, 64, 64, 3, dtype=torch.uint8))]


@pytest.mark.parametrize(
    "forwards, references, tokens, floor",
    [
        (4, _SHEET_JOB, 79700, False),
        (4, _VOICE_JOB, 78025, True),
        (4, _VIDEO_JOB, 79700, True),
        (6, _SHEET_JOB, 79700, True),
        (6, _VOICE_JOB, 78025, True),
    ],
)
def test_a_sheet_job_of_4_forwards_keeps_its_rung_and_reads_the_table_without_the_floor(
    monkeypatch, forwards, references, tokens, floor
):
    pipeline = _flash_reference_pipeline(monkeypatch)
    monkeypatch.delenv(FLASH_STEPS_JOB_ENV, raising=False)

    def at_its_rung(self, prompt, *, num_inference_steps, references):
        """The base call, cut down to the rung a 10 s 1344x768 job packs to and what `_denoise` asks of it there."""
        rung = self._select_bucket(tokens)
        return rung, self._balanced_pins_at(rung, (48, 84))

    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", at_its_rung)
    assert pipeline("a prompt", num_inference_steps=forwards + 1, references=references) == (79872, floor)


@pytest.mark.parametrize(
    "aspect, seconds, anchors, rung",
    [
        ((9, 16), 10, FIRST_LAST, 79872),
        ((9, 16), 15, FIRST_LAST, 113664),
        ((16, 9), 10, FIRST_LAST, 77824),
        ((16, 9), 15, FIRST_LAST, 113664),
        ((21, 9), 10, FIRST_LAST, 77824),
        ((21, 9), 15, FIRST_LAST, 113664),
        ((9, 16), 10, (), 73728),
    ],
    ids=["768x1344-10s", "768x1344-15s", "1344x768-10s", "1344x768-15s", "1536x672-10s", "1536x672-15s", "text"],
)
def test_first_last_at_768x1344_skips_the_floor_rung_77824_at_10_s_and_every_other_cell_keeps_its_rung(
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
    every_canvas = 77824 if rung == 79872 else rung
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


def test_flash_uploads_a_short_reference_at_its_short_rows(monkeypatch):
    monkeypatch.delenv(pm._CONDITION_SHORT_ENV, raising=False)
    short, cap = object(), object()
    fake = SimpleNamespace(
        _tt_cond_video=cap,
        _tt_cond_video_short=short,
        condition_video_short_rows=pf.MiniMaxH3FlashPipeline.condition_video_short_rows,
    )

    def pick(rows, cap_rows):
        return pm.MiniMaxH3Pipeline._condition_video_buffer(fake, rows, cap_rows)

    assert pick(3024, 149632) == (short, 8192)  # start + last + a sheet
    assert pick(2016, 149632) == (short, 8192)  # start + last with a voice
    assert pick(8193, 149632) == (cap, 149632)  # a video-clip reference
    assert pick(2016, 2112) == (cap, 2112)  # the plain twin: its cap is below the short rows
    fake.condition_video_short_rows = pm.MiniMaxH3Pipeline.condition_video_short_rows
    assert pick(2016, 149632) == (short, 8192)  # every other model
    monkeypatch.setenv(pm._CONDITION_SHORT_ENV, "0")
    assert pick(2016, 149632) == (cap, 149632)  # the off switch


def test_a_short_condition_stream_keeps_its_caps_rows_in_the_source_table(monkeypatch):
    monkeypatch.setattr(ttnn, "to_layout", lambda tensor, layout: tensor)

    def stream(rows):
        return SimpleNamespace(shape=(1, 1, rows, 8))

    fake = SimpleNamespace(
        token_refiner=lambda rows, cu_window_seqlens: rows,
        context_embedder=lambda rows: rows,
        proj_in=lambda rows: rows,
        audio_proj_in=lambda rows: rows,
        _pending_prefix=None,
    )
    tm.MiniMaxH3Transformer3DModel.prepare_static_sources(
        fake,
        prompt_1BLP=stream(2048),
        prompt_len=2048,
        condition_video_1BKC=stream(8192),
        condition_audio_1BKC=stream(2432),
        prompt_cap=2048,
        condition_video_cap=149632,
        traced=True,
    )
    assert [at for _, at in fake._pending_prefix] == [0, 2048, 2048 + 149632]
    assert fake._static_prefix_rows == 2048 + 149632 + 2432


def test_flash_limits_a_waveform_past_full_scale_by_its_peak_and_leaves_every_other_one_bit_for_bit():
    for peak in (1.001, 1.017, 1.6):  # the threshold is full scale: a peak just past it is scaled, not clamped
        hot = torch.tensor([[[0.5, -peak, 0.8, 0.9 * peak]]])
        scaled = pf.limit_waveform(hot, "scale")
        assert scaled.abs().max() == 1.0 and (scaled.abs() >= 1.0).sum() == 1, "one sample at the peak, none clipped"
        assert torch.allclose(scaled, hot / peak)  # the shape is kept
        assert not (scaled == hot.clamp(-1, 1))[hot.abs() < peak].any(), "no other sample is the hard clamp's"
        assert torch.equal(pf.limit_waveform(hot, "off"), hot.clamp(-1, 1)), "the off key is the hard clamp"
    for peak in (0.7, 1.0):
        quiet = torch.tensor([[[0.5, -peak, 0.3, peak]]])
        assert torch.equal(pf.limit_waveform(quiet, "scale"), quiet), "a clip within full scale is byte-equal"


def test_flash_decodes_audio_with_the_clamp_left_off_only_for_the_call_and_the_off_key_keeps_it(
    monkeypatch, expect_error
):
    seen = []

    def base_decode(self, audio_decoder, *args, **kwargs):
        seen.append(audio_decoder.pre_clamp)
        return torch.tensor([[[0.5, -2.0]]])

    monkeypatch.setattr(MiniMaxH3Pipeline, "_decode_audio", base_decode)
    decoder = SimpleNamespace(pre_clamp=False)
    flash = object.__new__(MiniMaxH3FlashPipeline)
    monkeypatch.setattr(flash, "_prepare_audio_decoder", lambda: decoder, raising=False)
    monkeypatch.delenv(pf.FLASH_AUDIO_LIMIT_ENV, raising=False)
    out = flash._decode_audio(decoder, None, 1)
    assert seen == [True] and decoder.pre_clamp is False, "set for the call, put back after"
    assert out.abs().max() == 1.0 and torch.allclose(out, torch.tensor([[[0.25, -1.0]]]))
    monkeypatch.setenv(pf.FLASH_AUDIO_LIMIT_ENV, "off")
    out = flash._decode_audio(decoder, None, 1)
    assert seen == [True, False] and torch.equal(out, torch.tensor([[[0.5, -1.0]]])), "off: the hard clamp, as it was"
    monkeypatch.setenv(pf.FLASH_AUDIO_LIMIT_ENV, "soft")
    with expect_error(ValueError, pf.FLASH_AUDIO_LIMIT_ENV):
        flash._decode_audio(decoder, None, 1)


def test_flash_turns_a_loud_waveform_down_to_the_level_key_and_leaves_it_bit_for_bit_with_the_key_unset(
    monkeypatch, expect_error
):
    loud = torch.tensor([[[0.5, -0.5, 0.5, -0.5], [0.5, -0.5, 0.5, -0.5]]])  # mean square 0.25: -6.02 dB
    assert pf.level_waveform(loud, None) is loud
    assert pf.level_waveform(loud, -6.0) is loud and pf.level_waveform(loud, 0.0) is loud, "never turned up"
    down = pf.level_waveform(loud, -18.0)
    assert torch.allclose(10 * torch.log10(down.square().mean()), torch.tensor(-18.0), atol=1e-4)
    assert torch.allclose(down / loud, (down / loud).flatten()[0].expand_as(down)), "one gain: the shape is kept"
    broken = torch.tensor([[[1.0, float("nan")]]])
    assert pf.level_waveform(broken, -18.0) is broken, "one NaN sample never becomes a whole NaN clip"

    monkeypatch.setattr(MiniMaxH3Pipeline, "_decode_audio", lambda self, audio_decoder, *a, **k: loud * 3.2)
    decoder = SimpleNamespace(pre_clamp=False)
    flash = object.__new__(MiniMaxH3FlashPipeline)
    monkeypatch.setattr(flash, "_prepare_audio_decoder", lambda: decoder, raising=False)
    monkeypatch.delenv(pf.FLASH_AUDIO_LIMIT_ENV, raising=False)
    monkeypatch.delenv(pf.FLASH_AUDIO_LEVEL_ENV, raising=False)
    limited = pf.limit_waveform(loud * 3.2, "scale")
    assert torch.equal(flash._decode_audio(decoder, None, 1), limited), "unset: the limit's waveform, bit for bit"
    monkeypatch.setenv(pf.FLASH_AUDIO_LEVEL_ENV, "-18.3")
    out = flash._decode_audio(decoder, None, 1)
    assert torch.allclose(10 * torch.log10(out.square().mean()), torch.tensor(-18.3), atol=1e-4)
    assert torch.allclose(out, limited * (out.flatten()[0] / limited.flatten()[0])), "after the limit, one gain"
    monkeypatch.setenv(pf.FLASH_AUDIO_LEVEL_ENV, "-61")
    monkeypatch.setattr(MiniMaxH3Pipeline, "_warm_audio_decode", lambda self: None)
    with expect_error(ValueError, pf.FLASH_AUDIO_LEVEL_ENV):
        flash._warm_audio_decode()  # a bad level fails at warm-up, not at the end of a request


def test_flash_warms_and_captures_the_audio_decode_with_the_clamp_left_off_like_the_serving_call(monkeypatch):
    seen = []
    decoder = SimpleNamespace(pre_clamp=False)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_warm_audio_decode", lambda self: seen.append(("warm", decoder.pre_clamp)))
    monkeypatch.setattr(
        MiniMaxH3Pipeline, "_capture_audio", lambda self, trace: seen.append(("capture", decoder.pre_clamp))
    )
    flash = object.__new__(MiniMaxH3FlashPipeline)
    monkeypatch.setattr(flash, "_prepare_audio_decoder", lambda: decoder, raising=False)
    monkeypatch.delenv(pf.FLASH_AUDIO_LIMIT_ENV, raising=False)
    flash._warm_audio_decode()
    flash._capture_audio(True)
    monkeypatch.setenv(pf.FLASH_AUDIO_LIMIT_ENV, "off")
    flash._warm_audio_decode()
    assert seen == [("warm", True), ("capture", True), ("warm", False)] and decoder.pre_clamp is False


def _voice(f0: float, sample_rate: int = 32000, seconds: float = 1.0) -> torch.Tensor:
    t = torch.arange(int(sample_rate * seconds)) / sample_rate
    return sum(torch.sin(2 * math.pi * f0 * k * t) / k for k in range(1, 6)).expand(2, -1)


def test_flash_voice_pitch_reads_a_low_and_a_high_voice_on_either_side_of_the_split():
    for f0 in (98.0, 120.0):
        assert abs(pf.voice_pitch(_voice(f0), 32000) - f0) < 3 and f0 < pf.FLASH_VOICE_SPLIT_HZ
    for f0 in (186.0, 230.0):
        assert abs(pf.voice_pitch(_voice(f0), 32000) - f0) < 5 and f0 > pf.FLASH_VOICE_SPLIT_HZ
    assert pf.voice_pitch(torch.zeros(2, 32000), 32000) is None and pf.voice_pitch(torch.zeros(2, 10), 32000) is None


def test_flash_voice_words_go_before_the_first_spoken_line_or_in_place_of_an_unnamed_voice():
    man = pf.FLASH_VOICE_WORDS[0]
    said = 'A shop. The rabbit stands up and says clearly: "Hello there." The hedgehog says: "Hi."'
    assert (
        pf.voice_worded(said, man)
        == f'A shop. The rabbit stands up and says clearly, in {man}: "Hello there." The hedgehog says: "Hi."'
    )
    calm = 'The rabbit says clearly, in a calm voice: "Hello."'  # the prompt of tasks 2089 and 2091's arm W2
    assert pf.voice_worded(calm, man) == f'The rabbit says clearly, in {man}: "Hello."'
    hat = 'The rabbit in a red hat says in a calm voice: "Hi."'  # only the "in a ... voice" next to "voice" goes
    assert pf.voice_worded(hat, man) == f'The rabbit in a red hat says in {man}: "Hi."'
    assert pf.voice_worded("The rabbit says „Hallo“.", man) == f"The rabbit says, in {man}: „Hallo“."
    assert pf.voice_pitch(torch.zeros(2, 0), 32000) is None
    for kept in (
        f'The rabbit says, in {man}: "Hello."',
        'The rabbit says, speaking with the voice of <Audio 1>: "Hello."',
        'A sign reads "OPEN". Nobody talks.',
        "No line at all.",
    ):
        assert pf.voice_worded(kept, man) == kept


def test_flash_voice_words_key_changes_the_prompt_of_a_one_voice_request_only(tmp_path, monkeypatch):
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, **kwargs: prompt)
    said = 'The rabbit says: "Hello."'
    voice = pm.MiniMaxH3Reference(audio=_voice(186.0), sample_rate=32000)
    assert pipeline(said, references=[voice]) == said, "off by default"
    monkeypatch.setenv(pf.FLASH_VOICE_WORDS_ENV, "1")
    assert pipeline(said, references=[voice]) == f'The rabbit says, in {pf.FLASH_VOICE_WORDS[1]}: "Hello."'
    assert pipeline(said, references=[voice, voice]) == said, "two voices: whose words is unknown"
    assert pipeline(said) == said
    pipeline._warming = True
    assert pipeline(said, references=[voice]) == said


def test_flash_quiet_prompt_key_tells_a_clip_with_one_short_line_to_stay_silent_after_it(
    tmp_path, monkeypatch, expect_error
):
    said = 'The hedgehog says: "Welcome to Greenfield! We have the best new garden tools!"'
    quiet = pf.FLASH_QUIET_PROMPT_HEAD + said + pf.FLASH_QUIET_PROMPT_TAIL
    assert pf.quiet_worded(said, 10.0) == quiet
    assert pf.quiet_worded("He says: “Hello there.”", 5.0).startswith(pf.FLASH_QUIET_PROMPT_HEAD)
    assert pf.quiet_worded(said, 5.0) == said, "10 words fill 5 s"
    two = 'He says: "Hello." She says: "Hi."'
    kept_prompts = (
        two,
        "No line at all.",
        'He holds a sign: "".',
        'A neon sign reads "OPEN" above a quiet street.',
        'A narrator talks about the town. A sign reads "Welcome".',
        'He says: "Hello." She replies: «Salut tout le monde»',
        "他说：“欢迎来到绿地！我们有最好的新园艺工具，今天全部半价”",
        "A long scene. " * 150 + said,
    )
    for kept in kept_prompts:
        assert pf.quiet_worded(kept, 10.0) == kept
    pipeline = _built_base_pipeline()
    MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=_toy_flash_folder(tmp_path))
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, **kwargs: prompt)
    assert pipeline(said, num_frames=243) == said, "off by default"
    monkeypatch.setenv(pf.FLASH_QUIET_PROMPT_ENV, "1")
    picture = Image.new("RGB", (64, 64))
    assert pipeline(said, num_frames=243) == quiet
    assert pipeline(said, num_frames=243, image=picture, last_image=picture) == quiet
    assert pipeline(said, num_frames=124) == said
    assert pipeline(said) == said, "no length given is 124 frames"
    voice = pm.MiniMaxH3Reference(audio=_voice(186.0), sample_rate=32000)
    assert pipeline(said, num_frames=243, references=[voice]) == said, "a job with references is left as given"
    pipeline._warming = True
    assert pipeline(said, num_frames=243) == said
    pipeline._warming = False
    monkeypatch.setenv(pf.FLASH_QUIET_PROMPT_ENV, "yes")
    with expect_error(ValueError, pf.FLASH_QUIET_PROMPT_ENV):
        pipeline(said, num_frames=243)
