# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A module put into a built pipeline is served: the transformer of a serving weights switch between two transformer
files, and the ref2v video encoder or the rebuilt vision tower of a serving task switch on the same weights.

Host tests of the residency table after each, and device tests with a render after each switch: one ErosMax to
Mystic switch and back, and start picture to reference picture and back on ErosMax. MINIMAX_H3_SWITCH_FILES names
the two `comfy_pruned` files, ErosMax first, joined by a comma.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ....models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline, MiniMaxH3Reference
from ....pipelines.minimax_h3.policy import get_num_frames
from ....utils import cache
from ....utils.tracing import StateTensor
from ...unit.test_residency import _StubModule as _Module
from .common import GALAXY_MESHES, create_fractal_image
from .common_av import weights_dir
from .test_policy_minimax_h3 import _encode_voice, _VoiceEncoder

SWITCH_FILES = [Path(f) for f in os.environ.get("MINIMAX_H3_SWITCH_FILES", "").split(",") if f]
PROMPT = "a hedgehog walks along a mossy log in a sunlit forest, shallow depth of field"


def _built_pipeline(tmp_path, monkeypatch, log, *, coresident):
    """A pipeline as the build leaves it, on stub modules: an ErosMax transformer loaded, its residency table filled."""

    def load_model(module, **spec):
        module._loaded = True
        log.append(("load_model", module.name, spec["subfolder"]))

    monkeypatch.setattr(cache, "load_model", load_model)
    monkeypatch.setattr(pm, "minimax_h3_vision_sources", lambda path: [])
    files = {name: tmp_path / f"{name}.safetensors" for name in ("erosmax", "mystic")}
    files["erosmax"].write_bytes(b"123")
    files["mystic"].write_bytes(b"12345")
    vae_modules = [_Module("vae_encoder", log, loaded=False), _Module("vae_decoder", log, loaded=False)]
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.coresident, pipeline.vae_residency_mode = coresident, "deallocate"
    pipeline.mesh_device, pipeline.weights_dir = SimpleNamespace(shape=(4, 8)), tmp_path
    pipeline.transformer_file, pipeline.transformer_layout = files["erosmax"], "comfy_pruned"
    pipeline.vsa_config, pipeline.dit_fsdp, pipeline.dit_parallel_config, pipeline.ccl_manager = None, False, None, None
    pipeline._vision_parallel_config = None
    pipeline._text_encoder = _Module("text_encoder", log, loaded=False)
    pipeline._vae = SimpleNamespace(modules=vae_modules, decoder=vae_modules[1], video_encoder=None)
    pipeline._vision_tower = _Module("vision_tower", log, loaded=True)
    pipeline._audio_encoder, pipeline._audio_decoder = None, _Module("audio_decoder", log, loaded=False)
    pipeline._text_encoder_spec = lambda: {"subfolder": "text_encoder"}
    pipeline._vae_spec = lambda module: {"subfolder": module.name}
    pipeline._audio_decoder_spec = lambda: {"subfolder": "audio_decoder"}
    pipeline.release_traces = lambda: log.append(("release",))
    pipeline._buckets, pipeline._request_state, pipeline._index_shape_key = {}, SimpleNamespace(shape_key=None), None
    pipeline._transformer = _Module("erosmax", log, loaded=True)
    pipeline._register_residency()
    return pipeline, files


@pytest.mark.parametrize("coresident", [True, False])
def test_assigned_transformer_takes_the_old_ones_place_in_residency(tmp_path, monkeypatch, coresident):
    log: list = []
    pipeline, files = _built_pipeline(tmp_path, monkeypatch, log, coresident=coresident)
    old, text_encoder, decoder = pipeline._transformer, pipeline._text_encoder, pipeline._vae.decoder
    leaf = "comfy_pruned_mystic_5_resident_adaln"

    # A serving weights switch: the target file's state, the old weights freed, a new transformer the caller placed.
    pipeline.transformer_file = files["mystic"]
    old.deallocate_weights()
    new = _Module("mystic", log, loaded=True)
    pipeline._transformer = new
    log.clear()

    assert pipeline._prepare_transformer() is new
    assert log == [], "a transformer the caller placed is neither loaded a second time nor evicted"
    entries = pipeline.residency._entries
    assert old not in entries and not any(old in entry.evicts for entry in entries.values())
    assert entries[new].spec["subfolder"] == leaf

    pipeline.residency.load(text_encoder)
    assert (("deallocate", "mystic") in log) == (not coresident), "only a task that is not coresident evicts it"
    pipeline._prepare_transformer()
    pipeline.residency.load(decoder)
    log.clear()
    pipeline._prepare_transformer()
    if coresident:
        assert log == [("deallocate", "vae_decoder")], "the new transformer evicts the VAE as the old one did"
    else:
        assert log == [("deallocate", "vae_decoder"), ("release",), ("load_model", "mystic", leaf)]


@pytest.mark.parametrize("coresident", [True, False])
def test_video_encoder_of_a_task_switch_gets_its_residency_entry(tmp_path, monkeypatch, coresident):
    """Start picture -> reference picture -> start picture on the same weights."""
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=coresident)
    transformer, vae = pipeline._transformer, pipeline._vae
    image_encoder, decoder = vae.modules

    # A serving task switch to reference pictures: the VAE gets its ref2v video encoder, not loaded, and lists it.
    video_encoder = _Module("vae_video_encoder", log)
    vae.video_encoder = video_encoder
    vae.modules = (decoder, image_encoder, video_encoder)
    log.clear()

    pipeline._load_vae_module(video_encoder)
    evicted = [] if coresident else [("deallocate", "erosmax"), ("release",)]
    assert log == [*evicted, ("load_model", "vae_video_encoder", "vae_video_encoder")]
    assert video_encoder in pipeline.residency._entries[transformer].evicts, "it yields to the transformer as a VAE"
    log.clear()
    pipeline._prepare_transformer()
    reload = [] if coresident else [("release",), ("load_model", "erosmax", "comfy_pruned_erosmax_3_resident_adaln")]
    assert log == [("deallocate", "vae_video_encoder"), *reload]

    # The switch back changes no module: a start-picture job's loads are served from the same table.
    table = pipeline.residency
    pipeline._load_vae_module(image_encoder)
    pipeline._prepare_transformer()
    pipeline._load_vae_module(decoder)
    assert pipeline.residency is table and decoder.is_loaded()


def test_dropped_vision_tower_is_built_again_with_its_residency_entry(tmp_path, monkeypatch):
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=True)
    monkeypatch.setattr(
        pipeline, "_build_vision_tower", lambda: setattr(pipeline, "_vision_tower", _Module("vision_tower", log))
    )

    def drop():
        """A serving task switch that does not keep the tower."""
        old = pipeline._vision_tower
        old.deallocate_weights()
        pipeline._vision_tower = None
        log.clear()
        return old

    old = drop()
    new = pipeline._prepare_vision_tower()
    assert new is not old and log == [("load_model", "vision_tower", "vision_tower")]
    assert old not in pipeline.residency._entries

    # The table is filled without it while it is dropped (a weights switch), and with the next one built.
    drop()
    pipeline._transformer = _Module("mystic", log, loaded=True)
    assert None not in pipeline.residency._entries
    assert pipeline._prepare_vision_tower().is_loaded() and pipeline._prepare_vision_tower() is pipeline._vision_tower


def test_audio_encoder_a_task_switch_built_none_of_is_built_with_its_residency_entry(tmp_path, monkeypatch):
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=True)
    pipeline._audio_encoder_spec = lambda: {"subfolder": "audio_encoder"}
    monkeypatch.setattr(
        pipeline, "_build_audio_encoder", lambda: setattr(pipeline, "_audio_encoder", _Module("audio_encoder", log))
    )

    # Built for start pictures, switched to reference pictures: a reference soundtrack asks for the encoder.
    encoder = pipeline._prepare_audio_encoder()
    assert encoder.is_loaded() and log == [("load_model", "audio_encoder", "audio_encoder")]

    # Serving may also fill the table itself after its switch, by assigning the transformer again.
    pipeline._transformer = pipeline._transformer
    assert pipeline._prepare_audio_encoder() is encoder and encoder in pipeline.residency._entries


@pytest.mark.parametrize("coresident", [True, False])
def test_kept_audio_encoder_is_listed_by_no_module(tmp_path, monkeypatch, coresident):
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=coresident)
    encoder = _Module("audio_encoder", log)
    pipeline._audio_encoder, pipeline._audio_encoder_spec = encoder, lambda: {"subfolder": "audio_encoder"}
    pipeline._register_residency()
    listed = lambda: any(encoder in e.evicts for e in pipeline.residency._entries.values())
    assert listed()  # as before: the transformer evicts it
    pipeline.keep_audio_encoder = True
    pipeline._register_residency()
    assert not listed() and encoder in pipeline.residency._entries


@pytest.mark.parametrize(
    "keep, t_shard, quad, coresident, vae_mode, kept",
    [
        (None, False, False, True, "keep", True),
        (False, False, False, True, "keep", False),
        (None, True, False, True, "keep", True),
        (None, True, True, True, "keep", False),
        (None, False, True, True, "keep", True),
        (None, False, False, True, "deallocate", False),
        (None, False, False, False, "keep", False),
    ],
)
def test_audio_encoder_beside_a_kept_vae_loads_once(
    tmp_path, monkeypatch, keep, t_shard, quad, coresident, vae_mode, kept
):
    """Two ref2va jobs, the denoise traced: one load beside a kept VAE (co-resident tasks, mode "keep"), T-sharded
    or not, unless `keep_audio_encoder` is False or the T-sharded encoder is the quad's (unmeasured there)."""
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=coresident)
    pipeline.vae_residency_mode, pipeline.trace_denoise, pipeline.keep_audio_encoder = vae_mode, True, keep
    pipeline._preset_audio_t_shard = t_shard
    monkeypatch.setattr(pm.ttnn, "using_distributed_env", lambda: quad, raising=False)
    monkeypatch.setattr(pipeline, "_release_denoise_traces", lambda: log.append("denoise traces released"))
    pipeline._audio_encoder_spec = lambda: {"subfolder": "audio_encoder"}
    monkeypatch.setattr(
        pipeline, "_build_audio_encoder", lambda: setattr(pipeline, "_audio_encoder", _Module("audio_encoder", log))
    )

    def job():
        log.clear()
        pipeline._prepare_audio_encoder()
        pipeline._prepare_transformer()
        return [event for event in log if "audio_encoder" in event or event == "denoise traces released"]

    load = ("load_model", "audio_encoder", "audio_encoder")
    if kept:
        # A replay of a denoise trace captured before the late load could overwrite the kept weights.
        assert job() == ["denoise traces released", load]
        pipeline._transformer = pipeline._transformer
        assert job() == [], "the next job finds it loaded, after the table is filled again"
    else:
        first = job()
        assert [event[:2] for event in first] == [load[:2], ("deallocate", "audio_encoder")]
        assert job() == first


@pytest.mark.parametrize("coresident", [True, False])
def test_audio_encoder_built_for_the_other_split_is_evicted_and_built_again(tmp_path, monkeypatch, coresident):
    """The pipeline's class was swapped (Flash's `adopt`): the next reference soundtrack evicts the encoder built
    for the other split as the table says, its `on_evict` run, and loads a new one that has the table's entry."""
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=coresident)
    pipeline.trace_denoise, pipeline._preset_audio_t_shard = False, True
    pipeline._audio_encoder_spec = lambda: {"subfolder": "audio_encoder"}
    built: list = []

    def build():
        built.append(_Module(f"audio_encoder_{len(built)}", log))
        pipeline._audio_encoder, pipeline._audio_encoder_t_sharded = built[-1], pipeline.audio_t_shard

    monkeypatch.setattr(pipeline, "_build_audio_encoder", build)
    split = pipeline._prepare_audio_encoder()
    assert pipeline._prepare_audio_encoder() is split and split.is_loaded()

    log.clear()
    pipeline._audio_t_shard_off_meshes = frozenset({(4, 8)})  # as the class Flash's `adopt` swaps in says
    unsplit = pipeline._prepare_audio_encoder()
    assert log == [
        ("deallocate", "audio_encoder_0"),
        *([] if coresident else [("release",)]),
        ("load_model", "audio_encoder_1", "audio_encoder"),
    ]
    assert unsplit is built[1] and pipeline._prepare_audio_encoder() is unsplit
    assert unsplit in pipeline.residency._entries and split not in pipeline.residency._entries


def test_voice_repeated_after_the_split_key_changed_reads_kept_rows_of_the_split_in_force(tmp_path, monkeypatch):
    """`MINIMAX_H3_AUDIO_T_SHARD` counts as the build found it: turned on in the live process it leaves the split off,
    so the rows a repeated voice finds kept are never those of another split."""
    log: list = []
    pipeline, _ = _built_pipeline(tmp_path, monkeypatch, log, coresident=True)
    pipeline.trace_denoise, pipeline._preset_audio_t_shard, pipeline._audio_t_shard_key = False, True, "0"
    pipeline._audio_encoder_spec = lambda: {"subfolder": "audio_encoder"}
    built: list = []  # the split of each encoder built

    def build():
        built.append(pipeline.audio_t_shard)
        pipeline._audio_encoder, pipeline._audio_encoder_t_sharded = _Module("audio_encoder", log), built[-1]

    def prepare(*_):  # as the pipeline's `encode_audio`: only a voice whose rows are not kept prepares the encoder
        pipeline._prepare_audio_encoder()

    monkeypatch.setattr(pipeline, "_build_audio_encoder", build)
    waveform, voice_encoder, kept = torch.randn(2, 2000), _VoiceEncoder(4), {}
    voice_encoder.register_forward_pre_hook(prepare)
    rows = _encode_voice(waveform, voice_encoder, kept=kept)[0]
    monkeypatch.setenv("MINIMAX_H3_AUDIO_T_SHARD", "1")
    assert not pipeline.audio_t_shard and torch.equal(_encode_voice(waveform, voice_encoder, kept=kept)[0], rows)
    assert built == [False] and len(voice_encoder.seen) == 1, "one encoder, one encode: the split never changed"


needs_switch_files = pytest.mark.skipif(
    len(SWITCH_FILES) != 2 or not all(f.exists() for f in SWITCH_FILES),
    reason="set MINIMAX_H3_SWITCH_FILES to two comfy_pruned transformer files: ErosMax,Mystic",
)
on_galaxy = pytest.mark.parametrize(
    ("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"]
)


def _erosmax_pipeline(mesh_device, monkeypatch) -> MiniMaxH3Pipeline:
    monkeypatch.setenv("H3_TRANSFORMER_LAYOUT", "comfy_pruned")
    monkeypatch.setenv("H3_TRANSFORMER_FILE", str(SWITCH_FILES[0]))
    return MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        trace_audio=False,  # no warm-up here, and only the warm-up captures the audio traces
        warmup=False,
    )


def _render(pipeline, **pictures) -> np.ndarray:
    output = pipeline(
        PROMPT, num_frames=get_num_frames(5), height=768, width=1344, num_inference_steps=7, seed=44, **pictures
    )
    return np.array(output.video)  # the default output: planar yuv420 frames, uint8


@needs_switch_files
@on_galaxy
@pytest.mark.timeout(3600)
def test_transformer_file_switch_renders_each_way(mesh_device, monkeypatch):
    from safetensors import safe_open

    erosmax, mystic = SWITCH_FILES
    pipeline = _erosmax_pipeline(mesh_device, monkeypatch)

    def switch(file: Path) -> None:
        """The steps of a serving weights switch, the new transformer's weights placed by the caller."""
        monkeypatch.setenv("H3_TRANSFORMER_FILE", str(file))
        pipeline.transformer_file, pipeline.transformer_layout = pm._transformer_file_from_env()
        with safe_open(str(file), framework="pt") as f:
            pipeline._adaln_t_table = f.get_tensor(comfy_h3.CURVE_TABLE_KEY).float()
        pipeline._pdd, pipeline._pdd_active = pipeline._read_pdd_heads(), None
        new = pipeline._build_transformer()
        pipeline.release_traces()
        for state in (*pipeline._buckets.values(), pipeline._request_state):
            state.warm = False
        pipeline._transformer.deallocate_weights()
        cache.load_model(new, **pipeline._transformer_spec())
        pipeline._transformer = new

    first = _render(pipeline)
    switch(mystic)
    other = _render(pipeline)
    switch(erosmax)
    back = _render(pipeline)
    assert not np.array_equal(first, other), "the clip after the switch is the first model's clip"
    assert np.array_equal(first, back), "the clip after the switch back is not the first model's clip"


def _release_states(value) -> None:
    if isinstance(value, StateTensor):
        value.release()
    elif isinstance(value, dict):
        for item in value.values():
            _release_states(item)
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            _release_states(getattr(value, field.name, None))


def _descendants(module):
    yield module
    for _, child in module.named_children():
        yield from _descendants(child)


def _switch_task(pipeline, task: str) -> None:
    """The steps of a serving task switch on the same weights, the vision tower dropped rather than kept."""
    ref = task == "ref2va"
    preset = pm.resolve_mesh_preset(tuple(pipeline.mesh_device.shape))
    caps = preset.get(f"{task}_arena_caps") or pm.MiniMaxH3ArenaCaps.for_task(task)
    pipeline.task, pipeline.transformer_subfolder = task, "transformer_ref" if ref else "transformer"
    pipeline.bucket_ladder, pipeline.arena_caps = tuple(preset["bucket_ladder"][task]), caps
    pipeline.presentation_ladder = (
        *(rung for rung in pm.MINIMAX_H3_REF2VA_PRESENTATION_RUNGS if rung < caps.prompt),
        caps.prompt,
    )
    pipeline.vision_patch_ladder = pm.MINIMAX_H3_VISION_PATCH_LADDER if ref else None
    pipeline.max_sequence_length = pm._resolve_max_sequence_length(
        pipeline.bucket_ladder,
        None,
        bucket_denoise=pipeline.bucket_denoise,
        dynamic_length=pipeline.dynamic_length,
        sp_alignment=pipeline.sp_factor * pm.ttnn.TILE_SIZE,
    )
    pipeline.adaln_slot_roles = tuple(pm.MINIMAX_H3_ADALN_ROLES) if ref else ("video", "audio", "condition_video")

    # The old task's traces, per-request state and the buffers sized by its capacities go; the kept modules take
    # the new task's capacities.
    pipeline.release_traces()
    for value in list(vars(pipeline).values()):
        _release_states(value)
    pipeline._buckets, pipeline._request_state = {}, type(pipeline._request_state)()
    if pipeline._adaln_plan is not None:
        pipeline._adaln_plan = type(pipeline._adaln_plan)(pipeline._adaln_plan.capacity, pipeline.adaln_slot_roles)
    for manager in (pipeline.ccl_manager, pipeline.vae_ccl_manager, pipeline.audio_ccl_manager):
        manager.release_shape_buffers()
    for module in _descendants(pipeline._transformer):
        if "kv_gather_capacity" in vars(module):
            module.kv_gather_capacity = pipeline.kv_gather_capacity
    for module in _descendants(pipeline._text_encoder):
        if "_kv_gather_capacity" in vars(module):
            module._kv_gather_capacity = pm.padded_sequence_length(caps.prompt, pipeline.sp_factor)

    pipeline._vision_tower.deallocate_weights()
    pipeline._vision_tower = None
    vae = pipeline._vae
    vae.task = task
    if ref and vae.video_encoder is None:
        vae.video_encoder = vae._make_encoder(num_frames=vae.config.clip_length, temporal_taps=3)
        vae.modules = tuple(m for m in (vae.decoder, vae.image_encoder, vae.video_encoder) if m is not None)


@needs_switch_files
@on_galaxy
@pytest.mark.timeout(3600)
def test_task_switch_renders_each_way(mesh_device, monkeypatch):
    """Start picture -> reference picture -> start picture on ErosMax."""
    pipeline = _erosmax_pipeline(mesh_device, monkeypatch)
    picture = create_fractal_image(1344, 768)

    first = _render(pipeline, image=picture)
    _switch_task(pipeline, "ref2va")
    reference = _render(pipeline, references=[MiniMaxH3Reference(image=picture)])
    _switch_task(pipeline, "t2va")
    back = _render(pipeline, image=picture)
    assert not np.array_equal(first, reference), "the reference-picture clip is the start-picture clip"
    assert np.array_equal(first, back), "the clip after the switch back is not the first start-picture clip"
