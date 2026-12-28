# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Sound rows through weights of their own on the last SP column (`MINIMAX_H3_SOUND_LORA_PATH`): the row order, which
weights load where, and what is refused. Host only: the merge on the chips is checked in a render."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ....pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from ....pipelines.minimax_h3.packing import padded_sequence_length
from ....pipelines.minimax_h3.packing_ref2va import MiniMaxH3PreparedReference, build_ref2va_packed_sequence
from ....pipelines.minimax_h3.sound_column import build_sound_column_geometry, sound_column_length
from ....utils import cache
from ...unit.test_residency import _StubModule

SP = 8


def _layout(frames=8, height=24, width=42, audio=60):
    text = torch.ones(77, dtype=torch.long)
    text[20:40] = 0  # a picture's vision block
    voice = MiniMaxH3PreparedReference("audio", has_audio=True, num_audio_latents=40)
    picture = MiniMaxH3PreparedReference("image", latent_height=height, latent_width=width, anchor="first")
    return build_ref2va_packed_sequence(text, [picture, voice], frames, height, width, audio, (1, 2, 2))


@pytest.mark.parametrize(
    ("shape", "longer", "given_fits"),
    [
        ({}, 0, False),
        ({"frames": 2, "audio": 300}, 0, False),
        ({"frames": 72}, 0, True),
        ({"height": 48, "width": 84}, 0, True),
        ({}, 8192, True),
    ],
)
def test_prompt_and_picture_are_on_the_first_columns_and_every_sound_row_on_the_last(shape, longer, given_fits):
    layout = _layout(**shape)
    shortest = sound_column_length(layout, SP)
    assert padded_sequence_length(shortest, SP) == shortest
    geometry = build_sound_column_geometry(layout, sp_factor=SP, padded_len=shortest + longer)
    start = geometry.padded_len // SP * (SP - 1)
    first, last = geometry.row_source[:start], geometry.row_source[start:]
    target = layout.video_indices[layout.num_condition_video_rows :]
    assert len(geometry.row_source) == geometry.padded_len and geometry.seq_len == layout.sequence_length
    assert (layout.token_tags[first] != 2).all() and not torch.isin(last, target).any()
    assert torch.isin(layout.text_indices, first).all()
    # each packed row is where the outputs read it
    rows = torch.arange(layout.sequence_length)
    assert torch.equal(geometry.permute_metadata(rows)[geometry.untile_index], rows)
    assert geometry.untile_index.max() + 1 == geometry.logical_n
    # the given pictures fill the last column; what does not fit stays with the clip's picture
    given = layout.video_indices[: layout.num_condition_video_rows]
    left = first[torch.isin(first, given)]
    assert (len(left) == 0) == given_fits
    assert given_fits or (geometry.logical_n == geometry.padded_len and torch.equal(left, given[-len(left) :]))
    # the rows left over before the last column repeat the clip's own picture, from its first row to its last
    spare = first[len(layout.text_indices) + len(left) + len(target) :]
    assert torch.isin(spare, target).all() and (len(spare) < 2 or (spare[0], spare[-1]) == (target[0], target[-1]))


def test_a_length_the_rows_do_not_fit_is_refused(expect_error):
    layout = _layout()
    padded_len = sound_column_length(layout, SP) - 1024
    with expect_error(ValueError, "do not fit"):
        build_sound_column_geometry(layout, sp_factor=SP, padded_len=padded_len)


class _Module(_StubModule):
    def register_eviction_hook(self, hook):
        self.hooks = [*getattr(self, "hooks", ()), hook]

    def deallocate_weights(self):
        super().deallocate_weights()
        for hook in getattr(self, "hooks", ()):
            hook()


@pytest.fixture
def log():
    return []


@pytest.fixture
def pipeline(tmp_path, monkeypatch, log):
    """A ref2va pipeline with its DiT not loaded; `log.leaves` are the weight cache's complete leaves."""
    monkeypatch.setenv("TT_DIT_CACHE_DIR", str(tmp_path))
    leaves = {"transformer_ref_resident_adaln_fusion_5555_x1.0"}

    def load_model(module, **spec):
        module._loaded = True
        leaves.add(spec["subfolder"])
        log.append(("load_model", spec["subfolder"], spec["get_torch_state_dict"].__self__.lora_path.stem))

    def load_sound_column(module, leaf, **_):
        assert module._loaded
        log.append(("sound", leaf.name))

    monkeypatch.setattr(cache, "load_model", load_model)
    monkeypatch.setattr(cache, "model_cache_dir", lambda **spec: tmp_path / spec["subfolder"])
    monkeypatch.setattr(cache, "_cache_is_complete", lambda leaf, module, key: leaf.name in leaves)
    monkeypatch.setattr(pt, "load_sound_column", load_sound_column)
    p = pt.MiniMaxH3TurboPipeline.__new__(pt.MiniMaxH3TurboPipeline)
    p.task, p.coresident, p.dynamic_length = "ref2va", True, False
    p.trace_denoise = p.dit_fsdp = False
    p.sp_factor, p.sp_axis, p.ccl_manager, p.dit_parallel_config = SP, 1, None, None
    p.mesh_device, p.transformer_file, p.vsa_config, p.hyperflow = SimpleNamespace(shape=(4, 8)), None, None, None
    p.lora_path, p._lora_digest, p.lora_strength = Path("v13.safetensors"), "1313", 1.0
    p.sound_lora_path, p._sound_lora_digest = Path("fusion.safetensors"), "5555"
    p.transformer_subfolder = p._task_subfolder(p.task)
    p._buckets, p._request_state, p._index_shape_key = {}, SimpleNamespace(shape_key=None), None
    p._transformer = _Module("dit", log)
    residency = SimpleNamespace(load=lambda m: m._loaded or load_model(m, **p._transformer_spec()))
    p._load_resident = residency.load
    p.leaves = leaves
    return p


PICTURE = ("load_model", "transformer_resident_adaln_v13_1313_x1.0", "v13")
SOUND = ("sound", "transformer_ref_resident_adaln_fusion_5555_x1.0")


def test_the_picture_models_weights_load_and_the_sound_models_go_on_the_last_column(pipeline, log):
    for _ in range(2):  # once per load
        assert pipeline._prepare_transformer().sound_column == "5555"
        assert log == [PICTURE, SOUND]
    log.clear()
    pipeline._transformer.deallocate_weights()
    log.clear()
    pipeline._prepare_transformer()
    assert log == [PICTURE, SOUND]
    # a transformer the server built and placed
    log.clear()
    pipeline._transformer = _Module("placed", log, loaded=True)
    assert pipeline._prepare_transformer().sound_column == "5555" and log == [SOUND]
    # the clip's recipe goes by the sound's file, the pipeline's own adapter is the picture's still
    assert pipeline._lowres_weights() == "5555" and pipeline.lora_path.stem == "v13"


def test_a_sound_leaf_the_cache_lacks_is_written_first(pipeline, log):
    pipeline.leaves.clear()
    pipeline._prepare_transformer()
    write = ("load_model", "transformer_ref_resident_adaln_fusion_5555_x1.0", "fusion")
    assert log == [PICTURE, ("deallocate", "dit"), write, ("deallocate", "dit"), PICTURE, SOUND]


def test_without_a_weight_cache_it_is_refused(pipeline, monkeypatch, expect_error):
    monkeypatch.setattr(cache, "model_cache_dir", lambda **spec: None)
    with expect_error(ValueError, "TT_DIT_CACHE_DIR"):
        pipeline._prepare_transformer()


def test_weights_of_two_models_are_never_served_by_mistake(pipeline, monkeypatch, expect_error):
    transformer = pipeline._prepare_transformer()
    pipeline.sound_lora_path = pipeline._sound_lora_digest = None  # the key is off, the weights are not whole
    with expect_error(RuntimeError, "load it again"):
        pipeline._prepare_transformer()
    transformer.deallocate_weights()
    assert pipeline._prepare_transformer().sound_column is None

    def fails(*_, **__):
        raise RuntimeError("half way")

    pipeline.sound_lora_path, pipeline._sound_lora_digest = Path("fusion.safetensors"), "5555"
    monkeypatch.setattr(pt, "load_sound_column", fails)
    with expect_error(RuntimeError, "half way"):
        pipeline._prepare_transformer()
    assert not transformer.is_loaded()


@pytest.mark.parametrize(
    ("name", "value", "why"),
    [
        ("task", "t2va", "ref2va"),
        ("transformer_subfolder", "transformer_ref", "partition"),
        ("trace_denoise", True, "traced"),
        ("dit_fsdp", True, "dit_fsdp"),
        ("sp_factor", 1, "column"),
        ("transformer_file", "eros.safetensors", "single transformer file"),
        ("hyperflow", SimpleNamespace(), "HyperFlow"),
        ("vsa_config", SimpleNamespace(), "VSA"),
    ],
)
def test_what_it_does_not_run_with_is_refused_before_the_weights_load(
    pipeline, log, tmp_path, name, value, why, expect_error
):
    if name == "transformer_file":
        value = tmp_path / value
        save_file({"weight": torch.zeros(1)}, value)
    setattr(pipeline, name, value)
    with expect_error(ValueError, why):
        pipeline._prepare_transformer()
    assert log == []


def test_the_length_goes_in_steps_and_warmup_keeps_the_packed_order(pipeline, expect_error):
    pipeline.max_sequence_length = 122880
    pipeline._force_bucket = pipeline._force_pad_to = None
    for frames, height, width in ((29, 32, 56), (72, 32, 56), (29, 48, 84), (72, 48, 84)):  # 4 and 10 s, both stages
        layout = _layout(frames, height, width, audio=5 * frames)
        geometry = pipeline._sound_column_geometry(layout)
        assert geometry.padded_len % 1024 == 0
        column = geometry.padded_len // SP
        first = geometry.row_source[: (SP - 1) * column]
        repeats = len(first) - len(first.unique())
        assert 0 <= repeats < 0.1 * (len(layout.video_indices) - layout.num_condition_video_rows)
    pipeline.max_sequence_length = 1024
    with expect_error(ValueError, "over 1024"):
        pipeline._sound_column_geometry(layout)
    pipeline._force_bucket = 4096
    assert pipeline._sound_column_geometry(layout) is None


@pytest.mark.parametrize(("key", "value"), [("H3_SOL_ATTN", "1"), ("MINIMAX_H3_STEP_CACHE", "0.08")])
def test_what_reads_the_packed_order_is_refused(pipeline, log, monkeypatch, key, value, expect_error):
    monkeypatch.setenv(key, value)
    with expect_error(ValueError, key):
        pipeline._prepare_transformer()
    assert log == []


def test_off_by_default(pipeline):
    pipeline.sound_lora_path = pipeline._sound_lora_digest = None
    assert pipeline._task_subfolder("ref2va") == "transformer_ref" and pipeline._task_subfolder("t2va") == "transformer"
    assert pipeline._sound_column_geometry(_layout()) is None and pipeline._lowres_weights() == "1313"
