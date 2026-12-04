# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A transformer assigned to a built pipeline (a serving weights switch between two transformer files) is served.

Host tests of the residency table after the assignment, and a device test of one ErosMax to Mystic switch and one
back with a render each way: MINIMAX_H3_SWITCH_FILES names the two `comfy_pruned` files, ErosMax first, joined by a
comma.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ....models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import get_num_frames
from ....utils import cache
from .common import GALAXY_MESHES
from .common_av import weights_dir

SWITCH_FILES = [Path(f) for f in os.environ.get("MINIMAX_H3_SWITCH_FILES", "").split(",") if f]
PROMPT = "a hedgehog walks along a mossy log in a sunlit forest, shallow depth of field"


class _Module:
    def __init__(self, name: str, log: list, *, loaded: bool) -> None:
        self.name, self._log, self._loaded = name, log, loaded

    def is_loaded(self) -> bool:
        return self._loaded

    def is_transiently_sharded(self) -> bool:
        return False

    def deallocate_weights(self) -> None:
        self._loaded = False
        self._log.append(("deallocate", self.name))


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
    pipeline._vae = SimpleNamespace(modules=vae_modules, decoder=vae_modules[1])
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


@pytest.mark.skipif(
    len(SWITCH_FILES) != 2 or not all(f.exists() for f in SWITCH_FILES),
    reason="set MINIMAX_H3_SWITCH_FILES to two comfy_pruned transformer files: ErosMax,Mystic",
)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
@pytest.mark.timeout(3600)
def test_transformer_file_switch_renders_each_way(mesh_device, monkeypatch):
    from safetensors import safe_open

    erosmax, mystic = SWITCH_FILES
    monkeypatch.setenv("H3_TRANSFORMER_LAYOUT", "comfy_pruned")
    monkeypatch.setenv("H3_TRANSFORMER_FILE", str(erosmax))
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        trace_audio=False,  # no warm-up here, and only the warm-up captures the audio traces
        warmup=False,
    )

    def switch(file: Path) -> None:
        """The steps of a serving weights switch: the target file's state, a new transformer, the traces released,
        the old one's weights freed, the new one's placed by the caller, the plain assignment."""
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

    def render() -> np.ndarray:
        output = pipeline(PROMPT, num_frames=get_num_frames(5), height=768, width=1344, num_inference_steps=7, seed=44)
        return np.array(output.video)  # the default output: planar yuv420 frames, uint8

    first = render()
    switch(mystic)
    other = render()
    switch(erosmax)
    back = render()
    assert not np.array_equal(first, other), "the clip after the switch is the first model's clip"
    assert np.array_equal(first, back), "the clip after the switch back is not the first model's clip"
