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

import ttnn

from ....models.transformers.minimax_h3.attention_minimax_h3 import fewest_rounds_chunks
from ....pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from ....pipelines.minimax_h3.packing import padded_sequence_length
from ....pipelines.minimax_h3.packing_ref2va import MiniMaxH3PreparedReference, build_ref2va_packed_sequence
from ....pipelines.minimax_h3.sound_column import build_sound_column_geometry, row_counts, sound_column_length
from ....utils import cache
from ...unit.test_residency import _StubModule
from .test_flash_minimax_h3 import _one_block_transformer

SP = 8


def _layout(frames=8, height=24, width=42, audio=60):
    text = torch.ones(77, dtype=torch.long)
    text[20:40] = 0  # a picture's vision block
    voice = MiniMaxH3PreparedReference("audio", has_audio=True, num_audio_latents=40)
    picture = MiniMaxH3PreparedReference("image", latent_height=height, latent_width=width, anchor="first")
    return build_ref2va_packed_sequence(text, [picture, voice], frames, height, width, audio, (1, 2, 2))


@pytest.mark.parametrize("given_share", [1, 1 / 8])
@pytest.mark.parametrize(
    ("shape", "longer"),
    [
        ({}, 0),
        ({"frames": 2, "audio": 300}, 0),
        ({"frames": 72}, 0),
        ({"height": 48, "width": 84}, 0),
        ({}, 8192),
    ],
)
def test_the_picture_is_on_the_first_columns_and_every_sound_row_on_the_last(shape, longer, given_share):
    layout = _layout(**shape)
    shortest = sound_column_length(*row_counts(layout), SP, given_share)
    assert padded_sequence_length(shortest, SP) == shortest
    geometry = build_sound_column_geometry(layout, sp_factor=SP, padded_len=shortest + longer)
    start = geometry.padded_len // SP * (SP - 1)
    first, last = geometry.row_source[:start], geometry.row_source[start:]
    given, target = layout.video_indices.tensor_split([layout.num_condition_video_rows])
    assert len(geometry.row_source) == geometry.padded_len and geometry.seq_len == layout.sequence_length
    assert (layout.token_tags[first] != 2).all() and not torch.isin(last, target).any()
    assert torch.isin(layout.text_indices, first).all()
    # each packed row is where the outputs read it
    rows = torch.arange(layout.sequence_length)
    assert torch.equal(geometry.permute_metadata(rows)[geometry.untile_index], rows)
    assert geometry.untile_index.max() + 1 == geometry.logical_n
    # the given pictures' rows that go to the last column are those that do not fit before it, and no more than asked
    moved = given[torch.isin(given, last)]
    own = len(layout.text_indices) + len(given) + len(target)
    assert len(moved) == max(own - start, 0) <= given_share * len(given)
    assert not torch.isin(moved, first).any()
    # the rows left over before the last column repeat the clip's own picture, from its first row to its last
    spare = first[own - len(moved) :]
    assert torch.isin(spare, target).all() and (len(spare) < 2 or (spare[0], spare[-1]) == (target[0], target[-1]))


def test_the_given_pictures_rows_beside_the_sound_are_from_all_over_the_pictures():
    layout = _layout(height=48, width=84)
    padded_len = sound_column_length(*row_counts(layout), SP, 0) - 1024
    geometry = build_sound_column_geometry(layout, sp_factor=SP, padded_len=padded_len)
    given = layout.video_indices[: layout.num_condition_video_rows]
    moved = torch.nonzero(torch.isin(given, geometry.row_source[padded_len // SP * (SP - 1) :]))[:, 0]
    assert 2 < len(moved) < len(given) and (moved[0], moved[-1]) == (0, len(given) - 1)
    steps = moved.diff()
    assert steps.max() - steps.min() <= 1


def test_a_length_the_rows_do_not_fit_is_refused(expect_error):
    layout = _layout()
    padded_len = sound_column_length(*row_counts(layout), SP, 1) - 1024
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

    def load_sound_column(module, leaf, read, **_):
        assert module._loaded
        log.append(("sound", leaf.name) if read is None else ("sound", leaf.name, read))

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


def test_a_server_names_the_sound_leaf_and_gives_its_weights(pipeline, log):
    assert pipeline._sound_pipeline()._transformer_spec()["subfolder"] == SOUND[1]
    assert log == [] and pipeline.lora_path.stem == "v13" and pipeline._sound_lora_digest == "5555"
    pipeline._transformer = _Module("placed", log, loaded=True)
    read = object()
    pipeline._prepare_sound_column(pipeline._transformer, read)
    assert pipeline._prepare_transformer().sound_column == "5555" and log == [(*SOUND, read)]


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
        given, target = layout.video_indices.tensor_split([layout.num_condition_video_rows])
        for after_lowres in (False, True):
            geometry = pipeline._sound_column_geometry(layout, after_lowres)
            assert geometry.padded_len % 1024 == 0
            first, last = geometry.row_source.tensor_split([(SP - 1) * geometry.padded_len // SP])
            assert 0 <= len(first) - len(first.unique()) < 0.1 * len(target)
            # a clip's first steps read nearly all of the given pictures by the picture model
            assert after_lowres or torch.isin(given, last).sum() <= len(given) / 8
            assert pipeline.sound_column_fits(*row_counts(layout))
            if not after_lowres:  # a clip's longest pass, for these counts
                pipeline.max_sequence_length = geometry.padded_len - 1024
                assert not pipeline.sound_column_fits(*row_counts(layout))
                pipeline.max_sequence_length = 122880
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


@pytest.mark.parametrize(
    ("tiles", "chunks"),  # the fastest measured pairs: the small stage at 5, 8 and 10 s, the full one at 8 and 10 s
    [(88, (352, 320, 2)), (128, (256, 512, 2)), (160, (320, 384, 2)), (280, (224, 512, 2)), (336, (224, 512, 2))],
)
def test_the_attention_s_block_sizes_leave_the_busiest_core_the_fewest_rows(tiles, chunks):
    assert fewest_rounds_chunks(tiles * 32, heads=14, cores=110) == chunks


def test_the_block_sizes_are_a_sound_columns_until_the_next_packed_order(monkeypatch):
    transformer = _one_block_transformer(monkeypatch, {9728})
    block = transformer.transformer_blocks[0]
    transformer.set_sound_column_rows(10752)
    block.attn._ring_sdpa_program_config(10752)
    made = ttnn.SDPAProgramConfig.call_args.kwargs
    assert (made["q_chunk_size"], made["k_chunk_size"]) == (224, 512)
    assert block.agmm_table_floor_rows == block.attn.agmm_table_floor_rows == {10752}
    transformer.set_balanced_rows_pins(True)
    block.attn._ring_sdpa_program_config(10752)
    made = ttnn.SDPAProgramConfig.call_args.kwargs
    assert (made["q_chunk_size"], made["k_chunk_size"]) != (224, 512)
    assert block.agmm_table_floor_rows == block.attn.agmm_table_floor_rows == {9728}
