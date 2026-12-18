# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verification for the qwen36 decode-batch bucketing fix (branch atupe/qwen36-bucketing-fix).

1. ``test_bucket_selection`` (no device): bucket-picking arithmetic for padded vLLM batches.
2. ``test_bucketed_decode_matches_full_width`` (device): width-B matches full-width rows.
3. ``test_decode_width_scaling_traced`` (device): traced step time vs decode width.
"""

import os
import statistics
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from loguru import logger
from ttnn.tools import trace_allocation_tracker

import ttnn
from models.common.tests.vllm_stubs import stub_vllm_if_missing
from models.common.utility_functions import comp_pcc
from models.demos.blackhole.qwen36.tests.test_factory import model_path, parametrize_mesh_tp
from models.demos.blackhole.qwen36.tt.model import Qwen36Model

N_LAYERS = 8

BLOCK = 64
# ISL under test. Override with QWEN36_BUCKET_TEST_CTX to compare against a server run at a
# different ISL (the benchmark sweep was trimmed to 4096).
CTX = int(os.environ.get("QWEN36_BUCKET_TEST_CTX", "8192"))
BPU = CTX // BLOCK  # blocks per user


def _pick_bucket(tokens, start_pos, width):
    """Bucket arithmetic lifted verbatim from qwen36_vllm.decode_forward (the code under test)."""
    num_active = int((start_pos != -1).sum()) if start_pos is not None else width
    num_active = max(1, min(num_active, width))
    return min(width, 1 << max(0, (num_active - 1).bit_length()))


def _padded_decode_batch(num_active, width):
    """Reproduce what tt_model_runner.py:907-926 hands to decode_forward."""
    tokens = torch.cat(
        [
            torch.randint(1, 1000, (num_active, 1), dtype=torch.int32),
            torch.zeros(width - num_active, 1, dtype=torch.int32),
        ]
    )
    positions = torch.cat(
        [torch.full((num_active,), 4096, dtype=torch.int32), torch.ones(width - num_active, dtype=torch.int32) * -1]
    )
    return tokens, positions


def _import_qwen36_vllm(monkeypatch):
    """Import the vLLM adapter, stubbing vLLM where it is not installed (the tt-metal unit-test runner)."""
    stub_vllm_if_missing(monkeypatch)
    from models.demos.blackhole.qwen36.tt.qwen36_vllm import Qwen36ForCausalLM

    return Qwen36ForCausalLM


def test_bucket_selection():
    """The runner pads to max_num_seqs and marks pad rows with position -1."""
    for width in (8, 32):
        for num_active in range(1, width + 1):
            tokens, positions = _padded_decode_batch(num_active, width)
            got = _pick_bucket(tokens, positions, width)
            expect = min(width, 1 << max(0, (num_active - 1).bit_length()))
            assert got == expect, f"width={width} active={num_active}: bucket {got} != {expect}"
            assert got >= num_active, f"bucket {got} drops active rows (active={num_active})"
    # The case this whole exercise is about.
    tokens, positions = _padded_decode_batch(1, 8)
    assert _pick_bucket(tokens, positions, 8) == 1
    logger.info("PASSED: bucket selection picks smallest pow2 >= num_active and never drops active rows")


def test_positional_slot_remap_keeps_full_width_and_moves_no_gdn_state(monkeypatch):
    """GDN state lives in vLLM KV cache blocks, so a row move needs no GDN state gather; the step keeps full width
    because the sampler's slot remap indexes the full slot space."""
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    from models.tt_transformers.tt.generator import Generator

    remaps = []
    forwarded = []
    model = SimpleNamespace(
        num_devices=2,
        args=SimpleNamespace(max_batch_size=4),
        sampling=None,
        _remap_gdn_slots=remaps.append,
    )
    wrapper = Qwen36ForCausalLM.__new__(Qwen36ForCausalLM)
    wrapper.model = [model]
    wrapper.data_parallel = 1  # read by Generator.__del__
    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    monkeypatch.setattr(
        Generator,
        "decode_forward",
        lambda self, *args, **kwargs: forwarded.append((args, kwargs)) or "output",
    )
    tokens, positions = _padded_decode_batch(1, 4)
    slot_remap = [0, 1, 2, 3]

    result = Qwen36ForCausalLM.decode_forward(
        wrapper,
        tokens,
        positions,
        None,
        None,
        True,
        True,
        None,
        None,
        None,
        slot_remap,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
    )

    assert result == "output"
    assert remaps == []
    assert forwarded[0][0][0].shape[0] == 4


@pytest.mark.parametrize("sampling", ["host", "device"])
@pytest.mark.parametrize("passing", ["keyword", "positional"])
def test_condense_rewrites_the_gdn_page_index_before_decode(monkeypatch, sampling, passing):
    """#51982 with GDN state in vLLM KV cache blocks: a batch condense must point every row at its request's state
    blocks before the decode reads them, whether the step samples on host or device. The adapter sets the page index
    from mamba_state (the blocks of each row after the move) and moves no state; mamba_state is not forwarded."""
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    from models.tt_transformers.tt.generator import Generator

    events = []
    model = SimpleNamespace(
        num_devices=4,
        args=SimpleNamespace(max_batch_size=8),
        sampling=None,
        _remap_gdn_slots=lambda remap: events.append(("remap", list(remap))),
        gdn_blocks=SimpleNamespace(set_decode_blocks=lambda state: events.append(("index", state))),
    )
    wrapper = Qwen36ForCausalLM.__new__(Qwen36ForCausalLM)
    wrapper.model = [model]
    wrapper.data_parallel = 1  # read by Generator.__del__

    def fake_decode(self, *args, **kwargs):
        assert "mamba_state" not in kwargs
        remap = kwargs["slot_remap"] if "slot_remap" in kwargs else args[9]
        tokens = kwargs["tokens"] if "tokens" in kwargs else args[0]
        events.append(("decode", list(remap), int(tokens.shape[0])))
        return "output"

    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    monkeypatch.setattr(Generator, "decode_forward", fake_decode)

    # Slots 0-3 held A, B, C, D; B finished and D was condensed into B's row. Three rows stay live
    # in an 8-wide batch, so plain bucketing would shrink this step to width 4.
    tokens, positions = _padded_decode_batch(3, 8)
    slot_remap = [0, 3, 2, 3, 4, 5, 6, 7]
    mamba_state = object()
    sampling_params = SimpleNamespace() if sampling == "device" else None
    reload = dict(reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False)

    if passing == "keyword":
        result = Qwen36ForCausalLM.decode_forward(
            wrapper,
            tokens=tokens,
            start_pos=positions,
            page_table=None,
            kv_cache=None,
            sampling_params=sampling_params,
            slot_remap=slot_remap,
            mamba_state=mamba_state,
            **reload,
        )
    else:
        result = Qwen36ForCausalLM.decode_forward(
            wrapper,
            tokens,
            positions,
            None,
            None,
            True,
            True,
            sampling_params,
            None,
            None,
            slot_remap,
            mamba_state=mamba_state,
            **reload,
        )

    assert result == "output"
    # The index is set once, before the forward; no GDN state moves; the remap still reaches Generator (seed RNG);
    # the step keeps full width because the remap indexes the full slot space.
    assert events == [("index", mamba_state), ("decode", slot_remap, 8)]


@pytest.mark.parametrize("devices", [1, 2])
def test_unsupported_device_sampling_fails_at_startup(expect_error, monkeypatch, devices):
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    from models.common.sampling import vocab_sampler
    from models.demos.blackhole.qwen36.tt import qwen36_vllm

    model = SimpleNamespace(
        sampling=None,
        mesh_device=SimpleNamespace(shape=(1, devices)),
        num_devices=devices,
        args=SimpleNamespace(vocab_size=248320),
        init_vision_model=lambda: None,
    )
    config = SimpleNamespace(additional_config={"tt": {"sample_on_device_mode": "decode_only"}})
    monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: config)
    monkeypatch.setenv("MODEL_WEIGHTS_DIR", ".")
    monkeypatch.setattr(qwen36_vllm, "create_tt_model", lambda *a, **kw: (model.args, model, None))
    monkeypatch.setattr(qwen36_vllm, "_vision_warmup_patches", lambda model: 0)

    def init(self, models, args, mesh):
        self.model = models
        self.data_parallel = 1

    monkeypatch.setattr(Qwen36ForCausalLM, "__init__", init)
    # Explicit device sampling must fail even when the operator skips warmup.
    with expect_error(RuntimeError, "requires a certified TP topology"):
        Qwen36ForCausalLM.initialize_vllm_model(None, model.mesh_device, 8, 4096)

    config.additional_config["tt"].clear()
    wrapper = Qwen36ForCausalLM.initialize_vllm_model(None, model.mesh_device, 8, 4096)
    wrapper._validate_device_sampling_request(False)
    with expect_error(RuntimeError, "requires a certified TP topology"):
        wrapper._validate_device_sampling_request(True)


def test_trace_buffer_reuse_is_opt_in(monkeypatch):
    from models.tt_transformers.tt.generator import _maybe_acknowledge_trace_buffers_corruptible

    marked = []
    monkeypatch.setattr(trace_allocation_tracker, "acknowledge_corruptible", marked.append)
    _maybe_acknowledge_trace_buffers_corruptible(SimpleNamespace(), ["default"])
    _maybe_acknowledge_trace_buffers_corruptible(
        SimpleNamespace(_tt_allow_decode_trace_buffer_reuse=True),
        ["input", None, ("output",)],
    )
    assert marked == ["input", "output"]


def test_bucket_warmup_compiles_all_widths_before_capture(monkeypatch):
    from models.demos.blackhole.qwen36.tt.generator_interface import warmup_decode_buckets

    calls = []

    def record_warmup(*args, **kwargs):
        calls.append(
            (
                kwargs["max_batch_size"],
                kwargs["enable_trace"],
                kwargs.get("skip_trace_precompile", False),
            )
        )

    monkeypatch.setattr(ttnn, "synchronize_device", lambda *_: None)
    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    generator = SimpleNamespace(mesh_device=object())

    warmup_decode_buckets(
        generator,
        record_warmup,
        kv_cache=None,
        enable_trace=False,
        max_batch_size=8,
        num_blocks=1,
        can_sample_on_device=True,
    )
    warmup_decode_buckets(
        generator,
        record_warmup,
        kv_cache=None,
        enable_trace=True,
        max_batch_size=8,
        num_blocks=1,
        can_sample_on_device=True,
    )

    assert calls == [
        (1, False, False),
        (2, False, False),
        (4, False, False),
        (8, False, False),
        (1, True, True),
        (2, True, True),
        (4, True, True),
        (8, True, True),
    ]


def test_bucket_trace_teardown_releases_all_stores(monkeypatch):
    from models.tt_transformers.tt.generator import Generator

    released = []
    sampling_resets = []
    monkeypatch.setattr(ttnn, "release_trace", lambda device, trace_id: released.append((device, trace_id)))

    sampling = SimpleNamespace(reset_trace=lambda: sampling_resets.append(True))
    generator = object.__new__(Generator)
    generator.model = [SimpleNamespace(sampling=sampling)]
    generator.model_args = [SimpleNamespace(mesh_device="mesh")]
    generator.mesh_device = "mesh"
    generator.data_parallel = 1
    width1 = ({True: {0: 11}}, {}, {}, {})
    width8 = ({True: {0: 88}}, {}, {}, {})
    generator._bucket_trace_store = {1: width1, 8: width8}
    generator.trace_ids_decode = width8[0]

    generator.__del__()

    assert sampling_resets == [True]
    assert released == [("mesh", 11), ("mesh", 88)]

    generator._bucket_trace_store = {}
    generator.trace_ids_decode = {}
    generator.model = []
    del generator


def _decode_warmup_harness(monkeypatch):
    """Qwen adapter + real Generator staging/capture code, with device work stubbed out."""
    from models.tt_transformers.tt.generator import Generator

    monkeypatch.setenv("TT_DECODE_BUCKETING", "1")
    monkeypatch.setattr(ttnn, "synchronize_device", lambda *_: None)
    events = []
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    gen = object.__new__(Qwen36ForCausalLM)
    gen.model = [
        SimpleNamespace(
            num_devices=4,
            args=SimpleNamespace(max_batch_size=8),
            sampling=SimpleNamespace(set_trace_bucket=lambda _: None),
        )
    ]
    gen.mesh_device = object()
    gen.data_parallel = 1
    gen.live_traces = 0

    def prepare(tokens, current_pos, page_table=None, kv_cache=None, on_device_sampling=False, **kwargs):
        events.append(("prepare", tokens.shape[0], on_device_sampling, gen.live_traces))
        prepared = {"width": tokens.shape[0], "num_blocks": page_table.shape[1], "sampling": on_device_sampling}
        if kwargs.get("return_compile_output"):
            prepared["compile_output"] = None
        return prepared

    def record(prepared):
        assert prepared["width"] == gen.capture_width, "capture consumed another width's staged inputs"
        events.append(("record", prepared["width"], prepared["sampling"], gen.live_traces))
        gen.live_traces += 1
        return {0: gen.live_traces}, "out", "in"

    gen._uses_prefetcher = lambda: False
    gen._decode_forward_no_trace_text = lambda *args, **kwargs: None
    gen._prepare_decode_trace_text = prepare
    gen._record_decode_trace_text = record

    def dispatch(
        self,
        tokens=None,
        start_pos=None,
        page_table=None,
        kv_cache=None,
        enable_trace=True,
        sampling_params=None,
        prepare_trace=False,
        skip_trace_precompile=False,
        **_,
    ):
        # Mirrors Generator.decode_forward / _decode_forward_trace_text capture-vs-stage dispatch.
        kw = dict(page_table=page_table, kv_cache=kv_cache, on_device_sampling=sampling_params is not None)
        if enable_trace:
            if not self.trace_ids_decode[kw["on_device_sampling"]]:
                self.capture_width = tokens.shape[0]
                ids, out, *inputs = self._capture_decode_trace_text(
                    tokens, start_pos, skip_precompile=skip_trace_precompile, **kw
                )
                self.trace_ids_decode[kw["on_device_sampling"]] = ids
                self.trace_inputs_decode[kw["on_device_sampling"]] = inputs
                self.trace_output_decode[kw["on_device_sampling"]] = out
        elif prepare_trace:
            self._prepare_decode_trace_variant(tokens, start_pos, **kw)

    monkeypatch.setattr(Generator, "decode_forward", dispatch)
    return gen, events


def _release_harness(gen):
    gen._bucket_trace_store = {}
    gen.trace_ids_decode = {}
    gen.model = []


def test_decode_warmup_stages_every_width_before_capture(monkeypatch):
    """#56474: eager warmup stages every width x sampling variant; trace warmup only records them."""
    gen, events = _decode_warmup_harness(monkeypatch)
    warmup = dict(kv_cache=None, max_batch_size=8, num_blocks=4, can_sample_on_device=True)
    try:
        gen.warmup_model_decode(enable_trace=False, **warmup)
        gen.live_traces += 1  # the plugin records the prefill trace between the two phases
        gen.warmup_model_decode(enable_trace=True, **warmup)
    finally:
        _release_harness(gen)

    expected = {(width, sampling) for width in (1, 2, 4, 8) for sampling in (False, True)}
    prepares = [event for event in events if event[0] == "prepare"]
    assert sorted((w, s) for _, w, s, _ in prepares) == sorted(expected)
    assert all(live == 0 for *_, live in prepares), f"staged behind a live trace: {prepares}"
    assert sorted((w, s) for kind, w, s, _ in events if kind == "record") == sorted(expected)


def test_decode_warmup_restages_when_num_blocks_changes(monkeypatch):
    """A repeated eager warmup with a new page-table width replaces the staged inputs of every width."""
    gen, events = _decode_warmup_harness(monkeypatch)
    try:
        gen.warmup_model_decode(
            enable_trace=False, kv_cache=None, max_batch_size=8, num_blocks=4, can_sample_on_device=False
        )
        gen.warmup_model_decode(
            enable_trace=False, kv_cache=None, max_batch_size=8, num_blocks=8, can_sample_on_device=False
        )
        staged = {width: entry[3][False]["num_blocks"] for width, entry in gen._bucket_trace_store.items()}
    finally:
        _release_harness(gen)

    assert len([event for event in events if event[0] == "prepare"]) == 8
    assert staged == {1: 8, 2: 8, 4: 8, 8: 8}


def _warmup_model(calls, max_batch_size):
    """A stand-in model whose prefill trace preparation and capture record their calls."""
    model = SimpleNamespace(
        num_devices=4,
        args=SimpleNamespace(max_batch_size=max_batch_size),
        _chunked_trace_id=None,
        _masked_traces_recorded=False,
    )

    def record(device):
        calls.append("record")
        model._chunked_trace_id = 7

    def record_masked():
        calls.append("record masked")
        model._masked_traces_recorded = True

    model.prepare_prefill_trace_chunked = lambda device, page_table, chunk_size: calls.append(
        ("prepare", tuple(page_table.shape))
    )
    model.record_prefill_trace_chunked = record
    model.prepare_prefill_traces_masked = lambda: calls.append("prepare masked")
    model.record_prefill_traces_masked = record_masked
    model.gdn_blocks = SimpleNamespace(
        warmup=lambda: calls.append("blocks"), record_traces=lambda: calls.append("block traces")
    )
    return model


def test_prefill_warmup_prepares_eagerly_and_only_records_when_traced(monkeypatch):
    """#56474: the eager call allocates/compiles prefill (the chunk trace and the masked-bucket traces); the traced
    call records on the same buffers. Both phases compile the GDN state-block programs (idempotent) before any trace
    can be captured after them."""
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    calls = []
    model = _warmup_model(calls, 8)
    wrapper = SimpleNamespace(model=[model], mesh_device="mesh", _PER_ROW_ROPE_DELTA=False)
    kv_cache = [(SimpleNamespace(shape=(100, 1, 64, 128)), None)]

    Qwen36ForCausalLM.warmup_model_prefill(wrapper, kv_cache, False)
    Qwen36ForCausalLM.warmup_model_prefill(wrapper, kv_cache, True)
    Qwen36ForCausalLM.warmup_model_prefill(wrapper, kv_cache, True)

    prepare = ("prepare", (1, 128))
    assert calls == [
        prepare,
        "prepare masked",
        "blocks",
        prepare,
        "prepare masked",
        "record",
        "record masked",
        "blocks",
        "block traces",
    ]
    # A chunk trace recorded without the masked-bucket traces is kept; only those are recorded.
    calls.clear()
    model._masked_traces_recorded = False
    Qwen36ForCausalLM.warmup_model_prefill(wrapper, kv_cache, True)
    assert calls == [prepare, "prepare masked", "record masked", "blocks", "block traces"]


@pytest.mark.parametrize("max_batch_size, per_row_rope_delta", [(1, False), (8, True)])
def test_prefill_warmup_warms_vision_before_any_trace(monkeypatch, max_batch_size, per_row_rope_delta):
    """A vision program first created after trace capture can be overwritten by a trace replay, so the eager prefill
    warmup of a launch that serves visual requests (B=1, or the MTP class at any B) runs the vision tower first and
    the traced call does not run it again."""
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    calls = []
    model = _warmup_model(calls, max_batch_size)
    wrapper = SimpleNamespace(
        model=[model],
        mesh_device="mesh",
        warmup_vision=lambda: calls.append("vision"),
        _PER_ROW_ROPE_DELTA=per_row_rope_delta,
    )
    kv_cache = [(SimpleNamespace(shape=(100, 1, 64, 128)), None)]

    Qwen36ForCausalLM.warmup_model_prefill(wrapper, kv_cache, False)
    Qwen36ForCausalLM.warmup_model_prefill(wrapper, kv_cache, True)

    prepare = ("prepare", (1, 128))
    assert calls == [
        "vision",
        prepare,
        "prepare masked",
        "blocks",
        prepare,
        "prepare masked",
        "record",
        "record masked",
    ] + ["blocks", "block traces"]


def test_vision_warmup_covers_each_patch_bucket_once(monkeypatch):
    """warmup_vision runs one image per vision patch bucket up to the warmup limit, and each image lands in the
    bucket DropInVisionTransformer pads it to ((n // 2048 + 1) * 2048)."""
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda d: None)
    patches = []

    def get_image_features(pixels, grid):
        assert pixels.shape == (int(grid.prod()), 3 * 2 * 16 * 16)
        patches.append(int(grid.prod()))
        return "rows"

    vc = SimpleNamespace(in_channels=3, temporal_patch_size=2, patch_size=16)
    model = SimpleNamespace(
        vision_model=object(),
        vision_args=SimpleNamespace(hf_config=SimpleNamespace(vision_config=vc)),
        get_image_features=get_image_features,
    )
    wrapper = SimpleNamespace(model=[model], mesh_device="mesh", _vision_warmup_patches=8191)

    Qwen36ForCausalLM.warmup_vision(wrapper)

    assert [(n // 2048 + 1) * 2048 for n in patches] == [2048, 4096, 6144, 8192]
    assert wrapper._vision_warmed_bucket == 8192


def test_visual_input_above_the_warmed_vision_bucket_is_refused(monkeypatch, expect_error):
    """An image or video of a prefill row whose patch bucket was not warmed raises before the vision tower runs, also
    when the row's other item fits; an input inside the warmed buckets runs."""
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    gen = SimpleNamespace(_vision_warmed_bucket=8192, _row_visual=Qwen36ForCausalLM._row_visual)
    gen._check_vision_bucket = lambda grid: Qwen36ForCausalLM._check_vision_bucket(gen, grid)
    ran = []
    model = SimpleNamespace(
        vision_rows=lambda tokens, image=None, video=None: ran.append(
            tuple(int(g[1].prod()) if g is not None else None for g in (image, video))
        )
        or "rows"
    )

    def vision_rows(*items):
        """The vision rows of one prefill row with the items (kind, t, h, w), in vllm-tt-plugin's per-row lists."""
        kwargs = {}
        for key, kind in (("pixel_values", "image"), ("pixel_values_videos", "video")):
            kwargs[key] = [[torch.zeros(t * h * w, 8) if k == kind else None for k, t, h, w in items]]
            kwargs[f"{kind}_grid_thw"] = [[torch.tensor([t, h, w]) if k == kind else None for k, t, h, w in items]]
        return Qwen36ForCausalLM._row_vision_rows(gen, model, kwargs, 0, torch.zeros(4))

    assert vision_rows(("image", 1, 80, 102)) == "rows"  # 8160 patches: bucket 8192
    with expect_error(ValueError, "Vision input of 8192 patches needs vision bucket 10240"):
        vision_rows(("image", 1, 64, 128))
    with expect_error(ValueError, "max_pixels"):
        vision_rows(("image", 1, 32, 32), ("video", 4, 64, 64))
    assert vision_rows(("image", 1, 32, 32), ("video", 2, 32, 32)) == "rows"
    assert ran == [(8160, None), (1024, 2048)]


def test_prefill_prepare_is_idempotent_and_record_requires_it(monkeypatch, expect_error):
    """prepare_prefill_trace_chunked re-runs only for new args; record needs a prior prepare."""
    released, prepared = [], []
    monkeypatch.setattr(ttnn, "release_trace", lambda device, trace_id: released.append(trace_id))
    model = SimpleNamespace(num_devices=4, _chunked_prepared_key=None, _chunked_trace_id=None)

    model._prepare_prefill_trace_chunked_tp = lambda device, page_table, chunk_size, warmup: prepared.append(
        tuple(page_table.shape)
    )
    page_table = torch.zeros(1, 64, dtype=torch.int32)

    with expect_error(AssertionError, "prepare_prefill_trace_chunked first"):
        Qwen36Model.record_prefill_trace_chunked(model, "mesh")
    Qwen36Model.prepare_prefill_trace_chunked(model, "mesh", page_table)
    Qwen36Model.prepare_prefill_trace_chunked(model, "mesh", page_table)
    model._chunked_trace_id = 5
    Qwen36Model.prepare_prefill_trace_chunked(model, "mesh", page_table)
    assert prepared == [(1, 64)] and model._chunked_trace_id == 5 and released == []

    Qwen36Model.prepare_prefill_trace_chunked(model, "mesh", torch.zeros(1, 128, dtype=torch.int32))
    assert prepared == [(1, 64), (1, 128)] and released == [5] and model._chunked_trace_id is None


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_bucketed_host_logits_are_padded_to_serving_width(monkeypatch, width):
    """Host sampling must keep one complete vocabulary vector per active row."""
    serving_width, vocab = 8, 16
    device_logits = torch.arange(width * vocab, dtype=torch.float32).reshape(1, 1, width, vocab)
    opaque = object()
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda tensor: [device_logits])
    monkeypatch.setattr(ttnn, "to_torch", lambda tensor: tensor)
    model = SimpleNamespace(num_devices=4, args=SimpleNamespace(vocab_size=vocab))

    got = Qwen36Model.process_output_decode(model, opaque, serving_width, S=1)

    assert got.shape == (serving_width, 1, vocab)
    assert torch.equal(got[:width, 0], device_logits.reshape(width, vocab))
    assert torch.count_nonzero(got[width:]) == 0


def test_tp8_device_logprobs_complete_full_decode_warmup(monkeypatch):
    """TP8 returns old-path sampled-token log-probs that Qwen must read from one replica."""
    from models.common.warmup import WarmupForwardMixin
    from models.tt_transformers.tt.generator import Generator

    batch_size, sampler_batch = 4, 32
    token_output, logprob_output = object(), object()
    device_outputs = {
        token_output: torch.arange(sampler_batch, dtype=torch.int32).reshape(1, 1, sampler_batch, 1),
        logprob_output: torch.linspace(-1.0, -2.0, sampler_batch).reshape(1, 1, 1, sampler_batch),
    }
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda tensor: [device_outputs[tensor]])
    monkeypatch.setattr(ttnn, "to_torch", lambda tensor: tensor)
    monkeypatch.delenv("TT_LEAN_DECODE_WARMUP", raising=False)

    model = SimpleNamespace(num_devices=8)

    def process_output_decode(tt_out, B, S=1, is_tokens=False, is_log_probs=False):
        return Qwen36Model.process_output_decode(
            model,
            tt_out,
            B,
            S=S,
            is_tokens=is_tokens,
            is_log_probs=is_log_probs,
        )

    model.process_output_decode = process_output_decode
    generator = object.__new__(Generator)
    generator.model = [model]
    generator.model_args = [SimpleNamespace(max_batch_size=batch_size)]
    generator.data_parallel = 1

    class WarmupHarness(WarmupForwardMixin):
        def __init__(self):
            self.logprob_outputs = []

        def decode_forward(self, sampling_params=None, **_):
            enabled = sampling_params is not None and sampling_params.enable_log_probs
            if isinstance(enabled, list):
                enabled = any(enabled)
            if enabled:
                self.logprob_outputs.append(
                    generator.process_decode_output_host(
                        [(token_output, logprob_output)],
                        is_tokens=True,
                    )
                )

    harness = WarmupHarness()
    harness.warmup_model_decode(
        kv_cache=None,
        enable_trace=False,
        max_batch_size=batch_size,
        num_blocks=1,
        can_sample_on_device=True,
    )

    # Full warmup covers log-probs with penalties both enabled and disabled.
    assert len(harness.logprob_outputs) == 2
    for sampled_tokens, sampled_logprobs in harness.logprob_outputs:
        assert torch.equal(sampled_tokens, device_outputs[token_output].reshape(-1)[:batch_size])
        assert torch.equal(sampled_logprobs, device_outputs[logprob_output].reshape(-1)[:batch_size])


def _build(mesh_device, bmax):
    model = Qwen36Model.from_pretrained(
        mesh_device, max_batch_size=bmax, max_seq_len=CTX, n_layers=N_LAYERS, hf_model=model_path()
    )
    num_blocks = bmax * BPU
    kv_shape = (num_blocks, model.args.n_local_kv_heads, BLOCK, model.args.head_dim)
    model.allocate_kv_caches(kv_shape, ttnn.bfloat16, batch_size=bmax)
    page_table = torch.stack(
        [torch.arange(u * BPU, (u + 1) * BPU, dtype=torch.int32) for u in range(bmax)]
    )  # [bmax, BPU]
    return model, page_table


def _decode_once(model, tokens, positions, page_table):
    dev = model.prepare_inputs_decode(tokens, positions, page_table)
    out, _ = model.ttnn_decode_forward(dev[0], dev[1], rot_mat_idxs=dev[2], page_table=dev[3])
    return out


@torch.no_grad()
@parametrize_mesh_tp()
def test_bucketed_decode_matches_full_width(mesh_device, reset_seeds, ensure_gc):
    """Each bucket must equal the same rows of a width-8 decode.

    Every run starts from zeroed GDN state and uses the same token, position,
    and page-table row for each active user. This is the correctness
    precondition for bucketing and for active-prefix recurrent-state writes.
    """
    BMAX = 8
    model, page_table = _build(mesh_device, BMAX)
    vocab = model.args.vocab_size

    tok0, pos0 = 42, 4096
    # --- width-8 reference: user 0 real, users 1..7 also real (distinct tokens) ---
    model.reset_tp()
    tokens8 = torch.tensor([[tok0]] + [[100 + u] for u in range(1, BMAX)], dtype=torch.int32)
    pos8 = torch.full((BMAX,), pos0, dtype=torch.int32)
    out8 = _decode_once(model, tokens8, pos8, page_table)
    lg8 = model.process_output_decode(out8, BMAX)[:, 0, :vocab].float()

    for width in (1, 2, 4):
        model.reset_tp()
        out = _decode_once(model, tokens8[:width], pos8[:width], page_table[:width])
        lg = model.process_output_decode(out, width)[:, 0, :vocab].float()
        _, pcc = comp_pcc(lg8[:width], lg, 0.99)
        logger.info(f"width-{width} vs width-8 rows [0:{width}] logits PCC = {pcc}")
        assert float(pcc) >= 0.99, f"bucketed width-{width} does not match full-width rows [0:{width}]: PCC {pcc}"
    logger.info("PASSED: bucket widths 1, 2, and 4 are numerically equivalent to full width")


def _parametrize_traced(max_tp=8, trace_bytes=1073741824):
    """Same mesh/fabric params as parametrize_mesh_tp, plus a trace region (needed to capture)."""
    from models.demos.blackhole.qwen36.tests.test_factory import _resolve_mesh_shape
    from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE

    shape = _resolve_mesh_shape(max_tp)

    def decorator(fn):
        fn = pytest.mark.parametrize(
            "device_params",
            [
                {
                    "fabric_config": ttnn.FabricConfig.FABRIC_1D,
                    "l1_small_size": GDN_CONV1D_L1_SMALL_SIZE,
                    "trace_region_size": trace_bytes,
                }
            ],
            indirect=True,
        )(fn)
        fn = pytest.mark.parametrize("mesh_device", [pytest.param(shape, id=f"{shape[0]}x{shape[1]}")], indirect=True)(
            fn
        )
        return fn

    return decorator


def _acknowledge_trace_buffers_corruptible(value):
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _acknowledge_trace_buffers_corruptible(item)
        return
    trace_allocation_tracker.acknowledge_corruptible(value)


@torch.no_grad()
@_parametrize_traced()
def test_gdn_prefix_write_trace(mesh_device, reset_seeds, ensure_gc):
    """Prove a trace-safe prefix update for the fixed-capacity GDN state.

    The recurrent state is TILE/DRAM ``[Bmax,Nv,Dk,Dv]``. A bucketed decode
    produces only ``[B,Nv,Dk,Dv]``. The current model preserves idle rows by
    slicing them, concatenating them with the new active state, and copying the
    complete Bmax tensor. This test instead height-shards the active state in L1
    and uses ``slice_write`` to update only rows ``[0:B]`` of the original
    fixed-address TILE buffer.

    The sharded input is important: the non-sharded TILE slice_write wrapper
    converts the output through ROW_MAJOR buffers, which is not suitable for a
    trace-persistent state address. The tiled-sharded path writes directly into
    the supplied interleaved TILE output.
    """
    BMAX, NV, DK, DV = 8, 12, 128, 128
    B = int(os.environ.get("QWEN36_PREFIX_WRITE_WIDTH", "1"))
    assert B in (1, 2, 4, 8), f"QWEN36_PREFIX_WRITE_WIDTH must be 1, 2, 4, or 8; got {B}"
    iters = int(os.environ.get("QWEN36_PREFIX_WRITE_ITERS", "100"))
    assert iters > 0

    # 48 cores make every supported width tile-aligned:
    # flattened NHW = B*12*128, shard height = NHW/48 = B*32.
    grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(
                ttnn.CoreCoord(0, 0),
                ttnn.CoreCoord(7, 5),
            )
        }
    )
    nhw = B * NV * DK
    assert nhw % 48 == 0
    shard_memcfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (nhw // 48, DV), ttnn.ShardOrientation.ROW_MAJOR),
    )

    # Give every inactive row a distinct value so an accidental overwrite is
    # visible. Use fp32 because that is the production recurrent-state dtype.
    baseline = torch.arange(BMAX, dtype=torch.float32).reshape(BMAX, 1, 1, 1).expand(BMAX, NV, DK, DV).contiguous()
    active = (100.0 + torch.arange(B, dtype=torch.float32)).reshape(B, 1, 1, 1).expand(B, NV, DK, DV).contiguous()
    expected = baseline.clone()
    expected[:B] = active

    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    state = ttnn.from_torch(
        baseline,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    active_interleaved = ttnn.from_torch(
        active,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    active_sharded = ttnn.to_memory_config(active_interleaved, shard_memcfg)
    baseline_host = ttnn.from_torch(
        baseline,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=rep,
    )

    start = [0, 0, 0, 0]
    end = [B, NV, DK, DV]
    step = [1, 1, 1, 1]

    # Compile and check the eager operation first.
    ttnn.experimental.slice_write(active_sharded, state, start, end, step)
    ttnn.synchronize_device(mesh_device)
    eager = ttnn.to_torch(ttnn.get_device_tensors(state)[0]).reshape(BMAX, NV, DK, DV)
    assert torch.equal(eager, expected), "eager prefix write changed active or inactive GDN rows"

    # Reset the same output buffer, capture against its stable address, then
    # reset once more so correctness depends on the replay.
    ttnn.copy_host_to_device_tensor(baseline_host, state)
    ttnn.synchronize_device(mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    ttnn.experimental.slice_write(active_sharded, state, start, end, step)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)
    ttnn.copy_host_to_device_tensor(baseline_host, state)
    ttnn.synchronize_device(mesh_device)

    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    replay = ttnn.to_torch(ttnn.get_device_tensors(state)[0]).reshape(BMAX, NV, DK, DV)
    assert torch.equal(replay, expected), "trace replay changed active or inactive GDN rows"

    # Time only replay of the prefix-write trace. Rewriting the same prefix is
    # idempotent, so no reset is needed between iterations.
    t0 = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    prefix_ms = (time.perf_counter() - t0) * 1000.0 / iters
    logger.info(f"GDN_PREFIX_WRITE_RESULT width={B} bmax={BMAX} dtype=fp32 " f"cores=48 ms_per_write={prefix_ms:.6f}")

    ttnn.release_trace(mesh_device, tid)


@torch.no_grad()
@_parametrize_traced()
@pytest.mark.parametrize("n_layers", [None], ids=["all64"])
def test_decode_width_scaling_traced(mesh_device, n_layers, reset_seeds, ensure_gc):
    """DEVICE time vs decode width on the traced path. Full layer count for served tok/s compare."""
    from models.tt_transformers.tt.common import copy_host_to_device

    BMAX = 8
    ITERS = 50
    model = Qwen36Model.from_pretrained(
        mesh_device, max_batch_size=BMAX, max_seq_len=CTX, n_layers=n_layers, hf_model=model_path()
    )
    num_blocks = BMAX * BPU
    kv_shape = (num_blocks, model.args.n_local_kv_heads, BLOCK, model.args.head_dim)
    model.allocate_kv_caches(kv_shape, ttnn.bfloat16, batch_size=BMAX)
    page_table_full = torch.stack([torch.arange(u * BPU, (u + 1) * BPU, dtype=torch.int32) for u in range(BMAX)])
    n_layers_actual = len(model.layers)
    logger.info(f"model built with {n_layers_actual} layers, ctx={CTX}, Bmax={BMAX}")

    out = {}
    # QWEN36_BUCKET_TEST_WIDTHS restricts the widths measured. Needed to run this harness against a
    # tree WITHOUT the bucketing change, whose decode graph only accepts the full width: width 1
    # there dies in reshape (new_volume == old_volume). "8" then yields the full-width baseline the
    # bucketing saving must be measured against.
    widths = tuple(int(w) for w in os.environ.get("QWEN36_BUCKET_TEST_WIDTHS", "1,8").split(","))
    for width in widths:
        model.reset_tp()
        tokens = torch.tensor([[100 + u] for u in range(width)], dtype=torch.int32)
        positions = torch.full((width,), CTX - 64, dtype=torch.int32)
        pt = page_table_full[:width]

        # compile run (eager) so trace capture records only pre-compiled programs
        dev0 = model.prepare_inputs_decode(tokens, positions, pt)
        model.ttnn_decode_forward(dev0[0], dev0[1], rot_mat_idxs=dev0[2], page_table=dev0[3])
        ttnn.synchronize_device(mesh_device)

        host = model.prepare_decode_inputs_host(tokens, positions, page_table=pt)
        dev = copy_host_to_device(host, mesh_device=mesh_device)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        model.ttnn_decode_forward(dev[0], dev[1], rot_mat_idxs=dev[2], page_table=dev[3])
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)

        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)  # warm replay
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(ITERS):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        ms = (time.perf_counter() - t0) * 1000.0 / ITERS
        out[width] = ms
        logger.info(f"TRACED width={width}: {ms:.3f} ms/step device time  ({1000.0 / ms:.2f} tok/s ceiling)")
        ttnn.release_trace(mesh_device, tid)

    if 1 in out and 8 in out:
        d = out[8] - out[1]
        logger.info(
            f"RESULT ({n_layers_actual} layers): traced device step width8={out[8]:.3f} ms, width1={out[1]:.3f} ms, "
            f"saving={d:.3f} ms ({100.0 * d / out[8]:.1f}%)  -> tok/s {1000.0 / out[8]:.2f} vs {1000.0 / out[1]:.2f}"
        )
    assert all(v > 0 for v in out.values())


@torch.no_grad()
@_parametrize_traced()
def test_decode_capacity_width1_traced(mesh_device, reset_seeds, ensure_gc):
    """Capacity-only device cost at live width 1 (true Bmax=1 vs Bmax=8).

    Set ``QWEN36_CAPACITY_TEST_BMAX`` to 1 or 8 in separate pytest processes.
    On-device logits; no sampling replay (both round to 32 slots). Optional:
    ``N_LAYERS``, ``LAYER_INDEX`` (3 = first full-attn), ``EAGER_PROFILE=1``
    for per-op Tracy rows instead of aggregate trace time.
    """
    from tracy import signpost

    from models.tt_transformers.tt.common import copy_host_to_device

    bmax = int(os.environ.get("QWEN36_CAPACITY_TEST_BMAX", "8"))
    assert bmax in (1, 8), f"QWEN36_CAPACITY_TEST_BMAX must be 1 or 8, got {bmax}"
    n_layers_env = os.environ.get("QWEN36_CAPACITY_TEST_N_LAYERS")
    n_layers = int(n_layers_env) if n_layers_env is not None else None
    assert n_layers is None or 1 <= n_layers <= 64, f"QWEN36_CAPACITY_TEST_N_LAYERS must be in [1,64], got {n_layers}"
    layer_index_env = os.environ.get("QWEN36_CAPACITY_TEST_LAYER_INDEX")
    layer_indices = [int(layer_index_env)] if layer_index_env is not None else None
    assert not (n_layers is not None and layer_indices is not None), (
        "Set only one of QWEN36_CAPACITY_TEST_N_LAYERS or " "QWEN36_CAPACITY_TEST_LAYER_INDEX"
    )
    assert (
        layer_indices is None or 0 <= layer_indices[0] < 64
    ), f"QWEN36_CAPACITY_TEST_LAYER_INDEX must be in [0,63], got {layer_indices}"
    trials = int(os.environ.get("QWEN36_CAPACITY_TEST_TRIALS", "5"))
    iters = int(os.environ.get("QWEN36_CAPACITY_TEST_ITERS", "20"))
    warmup = int(os.environ.get("QWEN36_CAPACITY_TEST_WARMUP", "3"))
    eager_profile = os.environ.get("QWEN36_CAPACITY_TEST_EAGER_PROFILE") == "1"
    assert trials > 0 and iters > 0 and warmup >= 0

    # Start decode at CTX and leave enough RoPE/KV capacity for every captured,
    # warmup, and measured replay. Round the page-table width to 8 blocks because
    # each int32 row-major stick must be 32-byte aligned for paged SDPA.
    max_seq_len = CTX + 1 + warmup + trials * iters + 8
    blocks_per_user = (max_seq_len + BLOCK - 1) // BLOCK
    blocks_per_user = ((blocks_per_user + 7) // 8) * 8

    model = Qwen36Model.from_pretrained(
        mesh_device,
        max_batch_size=bmax,
        max_seq_len=max_seq_len,
        n_layers=n_layers,
        layer_indices=layer_indices,
        hf_model=model_path(),
    )
    assert model.sampling is not None, "on-device logits require the sampling module"
    sampler_batch = model.sampling.tt_sampling.max_batch_size
    assert sampler_batch == 32, (
        f"capacity comparison expects the same 32-slot sampler, got {sampler_batch} " f"for model capacity {bmax}"
    )

    num_blocks = bmax * blocks_per_user
    kv_shape = (num_blocks, model.args.n_local_kv_heads, BLOCK, model.args.head_dim)
    model.allocate_kv_caches(kv_shape, ttnn.bfloat16, batch_size=bmax)
    page_table_full = torch.stack(
        [torch.arange(u * blocks_per_user, (u + 1) * blocks_per_user, dtype=torch.int32) for u in range(bmax)]
    )
    page_table = page_table_full[:1]
    tokens = torch.tensor([[100]], dtype=torch.int32)
    positions = torch.tensor([CTX], dtype=torch.int32)

    model.reset_tp()
    dev0 = model.prepare_inputs_decode(tokens, positions, page_table)
    model.ttnn_decode_forward(
        dev0[0],
        dev0[1],
        rot_mat_idxs=dev0[2],
        page_table=dev0[3],
        on_device_logits=True,
    )
    ttnn.synchronize_device(mesh_device)

    if eager_profile:
        # Use fresh inputs after the compile run, then profile exactly one eager
        # decode. No sampler is invoked: this produces one logits row, not a
        # generated output-token sequence.
        profile_positions = torch.tensor([CTX + 1], dtype=torch.int32)
        profile_dev = model.prepare_inputs_decode(tokens, profile_positions, page_table)
        ttnn.synchronize_device(mesh_device)
        signpost("start")
        t0 = time.perf_counter()
        model.ttnn_decode_forward(
            profile_dev[0],
            profile_dev[1],
            rot_mat_idxs=profile_dev[2],
            page_table=profile_dev[3],
            on_device_logits=True,
        )
        ttnn.synchronize_device(mesh_device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        signpost("stop")
        logger.info(
            f"CAPACITY_EAGER_PROFILE_RESULT bmax={bmax} live_width=1 ctx={CTX} "
            f"layer_indices={model.layer_indices} sampler_batch={sampler_batch} elapsed_ms={elapsed_ms:.3f}"
        )
        return

    host = model.prepare_decode_inputs_host(tokens, positions, page_table=page_table)
    dev = copy_host_to_device(host, mesh_device=mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    model.ttnn_decode_forward(
        dev[0],
        dev[1],
        rot_mat_idxs=dev[2],
        page_table=dev[3],
        on_device_logits=True,
    )
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)

    for _ in range(warmup):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)

    samples_ms = []
    # These markers isolate only the measured trace replays in Tracy's ops CSV;
    # compile, capture, and warmup operations remain outside the comparison.
    signpost("start")
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(iters):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        samples_ms.append((time.perf_counter() - t0) * 1000.0 / iters)
    signpost("stop")

    median_ms = statistics.median(samples_ms)
    stdev_ms = statistics.pstdev(samples_ms)
    logger.info(
        f"CAPACITY_RESULT bmax={bmax} live_width=1 ctx={CTX} layer_indices={model.layer_indices} "
        f"sampler_batch={sampler_batch} trials={trials} iters_per_trial={iters} "
        f"samples_ms={[round(v, 3) for v in samples_ms]} median_ms={median_ms:.3f} "
        f"stdev_ms={stdev_ms:.3f} range_ms={max(samples_ms) - min(samples_ms):.3f}"
    )

    ttnn.release_trace(mesh_device, tid)
    assert all(v > 0 for v in samples_ms)


@torch.no_grad()
@_parametrize_traced()
def test_decode_step_host_overhead(mesh_device, reset_seeds, ensure_gc):
    """Time per-step host preparation and H2D copy against device replay."""
    from models.tt_transformers.tt.common import copy_host_to_device

    BMAX, ITERS, WIDTH = 8, 50, 1
    model = Qwen36Model.from_pretrained(
        mesh_device, max_batch_size=BMAX, max_seq_len=CTX, n_layers=None, hf_model=model_path()
    )
    num_blocks = BMAX * BPU
    kv_shape = (num_blocks, model.args.n_local_kv_heads, BLOCK, model.args.head_dim)
    model.allocate_kv_caches(kv_shape, ttnn.bfloat16, batch_size=BMAX)
    page_table = torch.stack([torch.arange(u * BPU, (u + 1) * BPU, dtype=torch.int32) for u in range(BMAX)])[:WIDTH]
    tokens = torch.tensor([[100 + u] for u in range(WIDTH)], dtype=torch.int32)
    positions = torch.full((WIDTH,), CTX - 64, dtype=torch.int32)

    model.reset_tp()
    dev0 = model.prepare_inputs_decode(tokens, positions, page_table)
    model.ttnn_decode_forward(dev0[0], dev0[1], rot_mat_idxs=dev0[2], page_table=dev0[3])
    ttnn.synchronize_device(mesh_device)

    host = model.prepare_decode_inputs_host(tokens, positions, page_table=page_table)
    dev = copy_host_to_device(host, mesh_device=mesh_device)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    model.ttnn_decode_forward(dev[0], dev[1], rot_mat_idxs=dev[2], page_table=dev[3])
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    ttnn.synchronize_device(mesh_device)

    # (a) pure device: replay only
    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    for _ in range(ITERS):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    replay_ms = (time.perf_counter() - t0) * 1000.0 / ITERS

    # (b) device + our per-step host input prep, exactly as always-refresh does it
    t0 = time.perf_counter()
    for k in range(ITERS):
        pos_k = torch.full((WIDTH,), CTX - 64 + k, dtype=torch.int32)
        host_k = model.prepare_decode_inputs_host(tokens, pos_k, page_table=page_table)
        copy_host_to_device(host_tensors=host_k, device_tensors=dev)
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    full_ms = (time.perf_counter() - t0) * 1000.0 / ITERS

    ours = full_ms - replay_ms
    logger.info(f"replay only            : {replay_ms:.2f} ms/step")
    logger.info(f"replay + our host prep : {full_ms:.2f} ms/step   (our host cost = {ours:.2f} ms)")
    logger.info(f"SERVER TPOT was 46.7 ms at 4k/conc-1 -> vLLM-side overhead ~= {46.7 - full_ms:.2f} ms")
    ttnn.release_trace(mesh_device, tid)
    assert replay_ms > 0 and full_ms >= replay_ms


def _sample_bucket(model, logits, width, top_k, *, enable_trace):
    """Update live rows before choosing the trace for this width and sampling program."""
    from models.common.sampling import SamplingParams, format_sampling_params

    sampler = model.sampling
    sampler.set_trace_bucket(width)
    params = SamplingParams(temperature=[1.0] * width, top_k=top_k, top_p=0.9)
    sampler.reset_sampling_params(format_sampling_params(params, 32, clamp_top_k=False))
    full = sampler.tt_sampling.ttnn_sampler
    full.prepare(None, range(width))
    tokens, _ = sampler.sample(logits, enable_trace=enable_trace, skip_precompile=True)
    assert full.state.short == (0 < top_k <= 64)
    return tokens


def _check_sampling_replay(model, logits, width):
    """Replay both programs. The general trace recorded at k=0 must also serve k=65."""
    for top_k in (10, 65, 0):
        tokens = _sample_bucket(model, logits, width, top_k, enable_trace=True)
        ttnn.synchronize_device(model.mesh_device)
        ids = ttnn.to_torch(tokens, mesh_composer=ttnn.ConcatMeshToTensor(model.mesh_device, dim=0)).reshape(-1)
        ids = ids[:width].to(torch.int64)
        assert ids.numel() == width and torch.all((ids >= 0) & (ids < model.args.vocab_size)), (width, top_k, ids)


@torch.no_grad()
@_parametrize_traced()
def test_bucketed_on_device_sampling_traces(mesh_device, reset_seeds, ensure_gc):
    """Each decode width owns a logits buffer. Replay both sampling programs against the correct buffer."""
    from models.tt_transformers.tt.common import copy_host_to_device

    BMAX = 8
    model = Qwen36Model.from_pretrained(
        mesh_device, max_batch_size=BMAX, max_seq_len=CTX, n_layers=N_LAYERS, hf_model=model_path()
    )
    if model.sampling is None:
        pytest.skip("on-device sampling unsupported on this mesh/vocab; nothing to verify")
    model.sampling.enable_full_vocab_sampling()

    num_blocks = BMAX * BPU
    kv_shape = (num_blocks, model.args.n_local_kv_heads, BLOCK, model.args.head_dim)
    model.allocate_kv_caches(kv_shape, ttnn.bfloat16, batch_size=BMAX)
    page_table_full = torch.stack([torch.arange(u * BPU, (u + 1) * BPU, dtype=torch.int32) for u in range(BMAX)])

    # Allocate GDN state ONCE, up front, at Bmax. reset_tp() -> TPGatedDeltaNet.reset_state()
    # REALLOCATES the state buffers (ttnn.from_torch), which would invalidate the baked addresses
    # of any already-captured trace and hang the device on replay. Both traces must stay live here,
    # so state is allocated once and only ever zeroed in place afterwards.
    model.reset_tp()
    _warm = model.prepare_inputs_decode(
        torch.tensor([[7]] * BMAX, dtype=torch.int32),
        torch.full((BMAX,), CTX - 64, dtype=torch.int32),
        page_table_full,
    )
    model.ttnn_decode_forward(_warm[0], _warm[1], rot_mat_idxs=_warm[2], page_table=_warm[3], on_device_logits=True)
    ttnn.synchronize_device(mesh_device)

    # Compile every width before capturing the first trace.
    case_of = {}
    for width in (1, BMAX):
        model._reset_gdn_state_for_new_sequence()  # in-place; preserves baked trace addresses
        tokens = torch.tensor([[100 + u] for u in range(width)], dtype=torch.int32)
        positions = torch.full((width,), CTX - 64, dtype=torch.int32)
        pt = page_table_full[:width]
        case_of[width] = (tokens, positions, pt)

        dev0 = model.prepare_inputs_decode(tokens, positions, pt)
        lg0 = model.ttnn_decode_forward(
            dev0[0], dev0[1], rot_mat_idxs=dev0[2], page_table=dev0[3], on_device_logits=True
        )
        ttnn.synchronize_device(mesh_device)
        for top_k in (10, 0):
            _sample_bucket(model, lg0, width, top_k, enable_trace=False)
        ttnn.synchronize_device(mesh_device)

    # Each width has one decode trace and two sampling traces bound to its logits.
    logits_of, dtrace_of, host_of, dev_of = {}, {}, {}, {}
    for width in (1, BMAX):
        model._reset_gdn_state_for_new_sequence()
        tokens, positions, pt = case_of[width]
        host = model.prepare_decode_inputs_host(tokens, positions, page_table=pt)
        dev = copy_host_to_device(host, mesh_device=mesh_device)
        _acknowledge_trace_buffers_corruptible(dev)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        lg = model.ttnn_decode_forward(dev[0], dev[1], rot_mat_idxs=dev[2], page_table=dev[3], on_device_logits=True)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        _acknowledge_trace_buffers_corruptible(lg)
        logits_of[width], dtrace_of[width] = lg, tid
        host_of[width], dev_of[width] = host, dev

        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        for top_k in (10, 0):
            _sample_bucket(model, lg, width, top_k, enable_trace=True)
        ttnn.synchronize_device(mesh_device)

    assert len(model.sampling._trace_states) == 4
    for width in (1, BMAX, 1, BMAX, 1):
        copy_host_to_device(host_tensors=host_of[width], device_tensors=dev_of[width])
        ttnn.execute_trace(mesh_device, dtrace_of[width], cq_id=0, blocking=False)
        _check_sampling_replay(model, logits_of[width], width)
    assert len(model.sampling._trace_states) == 4

    model.sampling.reset_trace()
    for tid in dtrace_of.values():
        ttnn.release_trace(mesh_device, tid)
    logger.info("PASSED: per-bucket sampling traces survive alternating widths with on-device sampling")


@torch.no_grad()
@_parametrize_traced(trace_bytes=1073741824)  # exactly the b8 model spec's trace_region_size
# The full 64-layer 27B build from /mnt/MLPerf dominates this test: 44 s of a 63 s warm run, 231 s of a
# 251 s cold run in CI, and >5 min on a cold NAS tile. The trace-region check itself is ~20 s. The
# repo-wide 300 s default therefore sat below the test's median and it flaked 60-70% of scheduled runs.
@pytest.mark.timeout(1800)
def test_all_buckets_fit_trace_region(mesh_device, reset_seeds, ensure_gc):
    """Four decode traces and both sampling programs per width fit in 1 GiB and remain replay-safe."""
    from models.tt_transformers.tt.common import copy_host_to_device

    BMAX = 8
    model = Qwen36Model.from_pretrained(
        mesh_device, max_batch_size=BMAX, max_seq_len=CTX, n_layers=None, hf_model=model_path()
    )
    num_blocks = BMAX * BPU
    kv_shape = (num_blocks, model.args.n_local_kv_heads, BLOCK, model.args.head_dim)
    model.allocate_kv_caches(kv_shape, ttnn.bfloat16, batch_size=BMAX)
    page_table_full = torch.stack([torch.arange(u * BPU, (u + 1) * BPU, dtype=torch.int32) for u in range(BMAX)])
    on_dev = model.sampling is not None
    if on_dev:
        model.sampling.enable_full_vocab_sampling()

    # Allocate GDN state once (reset_state reallocates and would invalidate live traces).
    model.reset_tp()
    widths = (1, 2, 4, BMAX)
    case_of = {}

    # Compile all program-cache shapes before the first trace exists.
    for width in widths:
        model._reset_gdn_state_for_new_sequence()
        tokens = torch.tensor([[100 + u] for u in range(width)], dtype=torch.int32)
        positions = torch.full((width,), CTX - 64, dtype=torch.int32)
        pt = page_table_full[:width]
        case_of[width] = (tokens, positions, pt)

        dev0 = model.prepare_inputs_decode(tokens, positions, pt)
        lg0 = model.ttnn_decode_forward(
            dev0[0], dev0[1], rot_mat_idxs=dev0[2], page_table=dev0[3], on_device_logits=on_dev
        )
        ttnn.synchronize_device(mesh_device)
        if on_dev:
            for top_k in (10, 0):
                _sample_bucket(model, lg0, width, top_k, enable_trace=False)
            ttnn.synchronize_device(mesh_device)

    tids, host_of, dev_of, logits_of = {}, {}, {}, {}
    for width in (1, 2, 4, BMAX):
        model._reset_gdn_state_for_new_sequence()
        tokens, positions, pt = case_of[width]
        host = model.prepare_decode_inputs_host(tokens, positions, page_table=pt)
        dev = copy_host_to_device(host, mesh_device=mesh_device)
        _acknowledge_trace_buffers_corruptible(dev)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        lg = model.ttnn_decode_forward(dev[0], dev[1], rot_mat_idxs=dev[2], page_table=dev[3], on_device_logits=on_dev)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        ttnn.synchronize_device(mesh_device)
        _acknowledge_trace_buffers_corruptible(lg)
        tids[width], host_of[width], dev_of[width], logits_of[width] = tid, host, dev, lg
        if on_dev:
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            for top_k in (10, 0):
                _sample_bucket(model, lg, width, top_k, enable_trace=True)
            ttnn.synchronize_device(mesh_device)
        logger.info(f"bucket width={width}: decode{'+sampling' if on_dev else ''} trace captured and live")

    # Re-copy each acknowledged input before use. This replays B1 only after every later
    # compilation, allocation, and capture has completed.
    for width in widths:
        copy_host_to_device(host_tensors=host_of[width], device_tensors=dev_of[width])
        ttnn.execute_trace(mesh_device, tids[width], cq_id=0, blocking=False)
        if on_dev:
            assert len(model.sampling._trace_states) == 2 * len(widths)
            _check_sampling_replay(model, logits_of[width], width)
        else:
            ttnn.synchronize_device(mesh_device)
            logits = logits_of[width][0] if isinstance(logits_of[width], tuple) else logits_of[width]
            assert model.process_output_decode(logits, width).shape == (width, 1, model.args.vocab_size)

    assert len(tids) == 4
    logger.info(
        f"PASSED: all {len(tids)} bucket decode traces (+ sampling traces) captured inside the "
        f"1 GB trace_region_size and replayed after all later allocations"
    )
    if on_dev:
        assert len(model.sampling._trace_states) == 2 * len(widths)
        model.sampling.reset_trace()
    for tid in tids.values():
        ttnn.release_trace(mesh_device, tid)


@pytest.mark.timeout(900)
@torch.no_grad()
@_parametrize_traced()
@pytest.mark.parametrize("prefill_first", [True, False], ids=["prefill_first", "decode_first"])
@pytest.mark.parametrize("sampling", [False, True], ids=["host_sampling", "device_sampling"])
def test_vllm_warmup_leaves_no_late_allocations(
    mesh_device, prefill_first, sampling, reset_seeds, ensure_gc, monkeypatch
):
    """#56474: after the two-phase vLLM warmup (either order, host or device sampling) every trace replays clean.
    The adapter allocates through allocate_kv_cache_per_layer, as vllm-tt-plugin does, with the GDN state of each row
    in its own KV cache blocks. Between the replays it also runs what prefix caching (mamba_cache_mode "align") adds: a
    prefill that writes a checkpoint, a prefix hit that restores the checkpoint, and a decode step whose rows cross
    into new state blocks. Every partial last chunk, and every prompt up to one chunk, replays a masked-bucket trace."""
    if not trace_allocation_tracker.TRACE_ALLOC_TRACKING:
        pytest.skip("needs TT_METAL_TRACE_ALLOC_TRACKING=1")
    from models.common.sampling.sampling_params import SamplingParams
    from models.demos.blackhole.qwen36.tests.gdn_block_helpers import PluginLayout

    bmax = 8
    model = Qwen36Model.from_pretrained(
        mesh_device, max_batch_size=bmax, max_seq_len=CTX, n_layers=N_LAYERS, hf_model=model_path()
    )
    if sampling and model.sampling is None:
        pytest.skip("on-device sampling unsupported on this mesh")
    Qwen36ForCausalLM = _import_qwen36_vllm(monkeypatch)
    gen = Qwen36ForCausalLM([model], [model.args], mesh_device)
    if sampling:
        from models.common.sampling import vocab_sampler

        config = SimpleNamespace(additional_config={"tt": {"sample_on_device_mode": "decode_only"}})
        monkeypatch.setattr(vocab_sampler, "_current_vllm_config", lambda: config)
        vocab_sampler.configure_vllm_sampling(gen, gen.model, bmax, decode_only=True)
        assert model.sampling.tt_sampling.ttnn_sampler is not None
    gen._tt_allow_decode_trace_buffer_reuse = False  # let the tracker see the decode trace inputs too
    probe = PluginLayout.for_model(model, num_blocks=1)
    bpu = -(-CTX // probe.block_size)
    # Block 0 is the null block; row u owns bpu attention blocks and one state block per GDN group.
    per_row = bpu + probe.num_groups
    # Then 3 more blocks per GDN group: a prefill checkpoint, the destination of a prefix hit, and a crossing target.
    extra = 1 + bmax * per_row
    layout = PluginLayout.for_model(model, num_blocks=extra + 3 * probe.num_groups)
    kv_cache = gen.allocate_kv_cache_per_layer(layout.per_layer_specs)
    page_table = torch.stack(
        [torch.arange(1 + u * per_row, 1 + u * per_row + bpu, dtype=torch.int32) for u in range(bmax)]
    )
    state_blocks = [tuple(1 + u * per_row + bpu + g for g in range(layout.num_groups)) for u in range(bmax)]
    ckpt, hit, cross = (tuple(extra + k * layout.num_groups + g for g in range(layout.num_groups)) for k in range(3))
    prefill_kw = dict(kv_cache=kv_cache, can_sample_on_device=False)
    decode_kw = dict(kv_cache=kv_cache, max_batch_size=bmax, num_blocks=bpu, can_sample_on_device=sampling)
    gen.warmup_model_prefill(enable_trace=False, **prefill_kw)
    gen.warmup_model_decode(enable_trace=False, **decode_kw)
    record = [
        lambda: gen.warmup_model_prefill(enable_trace=True, **prefill_kw),
        lambda: gen.warmup_model_decode(enable_trace=True, **decode_kw),
    ]
    for step in record if prefill_first else record[::-1]:
        step()

    T = 2048 + 100  # one traced chunk plus a masked tail
    prompt = torch.randint(1, 1000, (1, T), dtype=torch.int64)
    # Long enough for the longest checkpoint case below at any block size (bf8 KV cache at TP=4 picks 2048-row blocks).
    long_ends = (2048 + layout.block_size + 100, 4096)
    assert max(long_ends) <= CTX, (long_ends, CTX)
    long_prompt = torch.randint(1, 1000, (1, max(long_ends)), dtype=torch.int64)
    greedy = SamplingParams(temperature=[0.0] * bmax, top_k=[1] * bmax, top_p=[1.0] * bmax)
    params = [None]
    if sampling:
        # A missing program must fail here, even if a late capture would fit in the trace region.
        monkeypatch.setattr(model.sampling, "capture_trace", Mock(side_effect=AssertionError("late sampling trace")))
        params = [greedy] + [
            SamplingParams(temperature=[1.0] * bmax, top_k=[k] * bmax, top_p=[0.9] * bmax) for k in (10, 0, 65)
        ]

    def decode(width, sampling_params, rows=None, starts=None, dests=None, **kwargs):
        start_pos = torch.full((bmax,), -1, dtype=torch.int32)
        start_pos[:width] = T
        rows = list(range(bmax)) if rows is None else rows
        flags = dict(
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=sampling_params is not None,
            reset_sampling_state=False,
        )
        flags.update(kwargs)
        gen.decode_forward(
            torch.zeros(bmax, 1, dtype=torch.int32),
            start_pos,
            page_table=page_table[rows],
            kv_cache=kv_cache,
            enable_trace=True,
            read_from_device=True,
            sampling_params=sampling_params,
            mamba_state=layout.step_state(
                dests or [state_blocks[r] if i < width else None for i, r in enumerate(rows)], bmax, start_blocks=starts
            ),
            **flags,
        )

        if sampling:
            full = model.sampling.tt_sampling.ttnn_sampler
            assert full.k[:width] == sampling_params.top_k[:width]
            assert full.state.short == (0 < sampling_params.top_k[0] <= 64)

    for _ in range(2):  # every trace replays after every other one
        gen.prefill_forward(
            prompt, page_table[:1], kv_cache, [T], mamba_state=layout.step_state(state_blocks[:1], bmax)
        )
        for sampling_params in params:
            for width in (1, 2, 4, 8):
                decode(width, sampling_params)
        # A batch condense that moves every slot; device sampling state must be reloaded with it.
        remap = torch.tensor([*range(1, bmax), 0], dtype=torch.int32)
        decode(bmax, params[-1], rows=remap.tolist(), slot_remap=remap, reset_sampling_state=sampling)
        # Prefix caching: a prefill that writes its state after 2048 tokens into the checkpoint blocks, a prefix hit
        # that resumes there, and a decode step in which row 0 crosses from the hit's blocks into new ones.
        for start, kw in ((0, dict(checkpoints=[(2048, ckpt)])), (2048, dict(start_blocks=[ckpt]))):
            state = layout.step_state([hit], bmax, **kw)
            gen.prefill_forward(prompt, page_table[:1], kv_cache, [T], start_pos=[start], mamba_state=state)
        decode(1, params[-1], starts=[hit] + [None] * (bmax - 1), dests=[cross] + [None] * (bmax - 1))
        # Checkpoints inside the prompt's last chunk, which that chunk's masked-bucket trace computes: after a replayed
        # chunk, and in a whole last chunk.
        for end in long_ends:
            state = layout.step_state(
                [hit], bmax, checkpoints=[((end - 1) // layout.block_size * layout.block_size, ckpt)]
            )
            gen.prefill_forward(long_prompt, page_table[:1], kv_cache, [end], mamba_state=state)
        # Prompts up to one chunk replay a masked-bucket trace from zero state, with a checkpoint when a block
        # boundary falls inside them.
        for end in (600, 2000):
            p = (end - 1) // layout.block_size * layout.block_size
            state = layout.step_state([hit], bmax, checkpoints=[(p, ckpt) if p else None])
            gen.prefill_forward(long_prompt, page_table[:1], kv_cache, [end], mamba_state=state)


@pytest.mark.parametrize(
    "tt_config,mtp,unsafe",
    [
        ({"sample_on_device_mode": "decode_only", "enable_model_warmup": False}, False, True),
        (
            {"sample_on_device_mode": "decode_only", "trace_mode": "decode_only", "enable_model_warmup": False},
            False,
            True,
        ),
        ({"sample_on_device_mode": "decode_only", "trace_mode": "none", "enable_model_warmup": False}, False, False),
        ({"sample_on_device_mode": "decode_only"}, False, False),
        ({"enable_model_warmup": False}, False, False),
        ({"sample_on_device_mode": "decode_only", "enable_model_warmup": False}, True, False),
    ],
)
def test_traced_device_sampling_requires_startup_warmup(expect_error, monkeypatch, tt_config, mtp, unsafe):
    cls = _import_qwen36_vllm(monkeypatch)
    from models.demos.blackhole.qwen36.tt import qwen36_vllm

    class ModelLoad(Exception):
        pass

    monkeypatch.setattr(cls, "_ENABLE_MTP", mtp)
    monkeypatch.setattr(
        qwen36_vllm, "_current_vllm_config", lambda: SimpleNamespace(additional_config={"tt": tt_config})
    )
    monkeypatch.setenv("MODEL_WEIGHTS_DIR", ".")
    load = Mock(side_effect=ModelLoad("loading model weights"))
    monkeypatch.setattr(qwen36_vllm, "create_tt_model", load)
    if unsafe:
        with expect_error(ValueError, "requires enable_model_warmup=True"):
            cls.initialize_vllm_model(None, None, 32, 4096)
        load.assert_not_called()
    else:
        with expect_error(ModelLoad, "loading model weights"):
            cls.initialize_vllm_model(None, None, 32, 4096)
        load.assert_called_once()
