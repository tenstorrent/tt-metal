# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import time
import types
from collections import OrderedDict

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn

from ....pipelines.flux3_klein.dbcache_flux3_klein import flux3_klein_dbcache_config
from ....pipelines.flux3_klein.pipeline_flux3_klein import (
    SIZES,
    TRACE_REGION_BYTES,
    Flux3KleinPipeline,
    Flux3KleinRequest,
    _transformer_state_key,
)
from ....utils.test import preset_row

PROMPT = "A man in a red jacket walks a golden retriever along a snowy forest path at sunrise, photorealistic"
# A traced image vs the eager one where they are not bit-identical
TRACE_MIN_PSNR_DB = 40.0


def test_free_other_plans_keeps_the_request_layout():
    freed = []
    ids = {"image": torch.zeros(1, 4)}

    def key(image_rows, reference_length):
        return _transformer_state_key(
            "distilled", 0, 4, {"image": image_rows, "image_cond": reference_length, "text": 512}, 7, ids
        )

    def state(name):
        return types.SimpleNamespace(deallocate=lambda: freed.append(name))

    pipeline = object.__new__(Flux3KleinPipeline)
    pipeline._tracers = {}
    pipeline._transformer_states = OrderedDict(
        [(key(65536, 1024), state("same")), (key(4096, 1024), state("image")), (key(65536, 256), state("cond"))]
    )
    pipeline._free_other_transformer_states(65536, 1024)
    assert list(pipeline._transformer_states) == [key(65536, 1024)] and sorted(freed) == ["cond", "image"]


@pytest.mark.parametrize(("rope_cached", "expected"), [(True, ["encode"]), (False, ["release", "encode"])])
def test_traced_request_releases_the_traces_before_a_new_rope(expect_error, rope_cached, expected):
    calls = []

    def encode(*args, **kwargs):
        calls.append("encode")
        raise InterruptedError

    pipeline = object.__new__(Flux3KleinPipeline)
    pipeline._trace, pipeline._upsampler = True, None
    pipeline._release_traces = lambda: calls.append("release")
    pipeline._prompt_encoder = types.SimpleNamespace(rope_cached=lambda mask: rope_cached, encode=encode)
    request = Flux3KleinRequest(PROMPT, width=1024, height=1024, seed=0)
    prepared = types.SimpleNamespace(
        request=request,
        references=[],
        ref_bucket=0,
        prompt=PROMPT,
        text_rows=80,
        tokens=(None, torch.ones(1, 80), 80),
        timings={"encode": 0.0},
    )
    with expect_error(InterruptedError, ""):
        pipeline._encode_and_denoise(prepared)
    assert calls == expected


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"),
    [preset_row(Flux3KleinPipeline, (4, 8), id="mesh_device0-device_params0")],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("model", ["distilled"])
@pytest.mark.parametrize("dbcache", [False, True], ids=["no_cache", "dbcache"])
def test_pipeline(*, mesh_device: ttnn.MeshDevice, pipeline_config: dict, model: str, dbcache: bool) -> None:
    pipeline = Flux3KleinPipeline.create_pipeline(
        mesh_device=mesh_device, pipeline_config=pipeline_config, models=(model,)
    )
    pipeline.warmup()

    reference = Image.new("RGB", (1024, 1024), (90, 120, 160))
    for size in SIZES:
        for images in ((), (reference,)):
            cache = flux3_klein_dbcache_config(len(images)) if dbcache else None
            request = Flux3KleinRequest(
                PROMPT, model=model, width=size, height=size, seed=0, images=images, cache=cache
            )
            t0 = time.time()
            result = pipeline.generate(request)
            total = time.time() - t0
            filename = f"flux3_klein_{model}_{size}_refs{len(images)}{'_dbcache' if dbcache else ''}.png"
            result.image.save(filename)
            logger.info(f"{filename}: {total:.2f} s end to end, {result.cached_steps} cached steps, {result.timings}")
            assert result.image.size == (size, size)
            assert float(np.asarray(result.image, dtype=np.float32).std()) >= 10, "flat image"
            assert (result.cached_steps > 0) == dbcache
            assert pipeline.generate(request).image.tobytes() == result.image.tobytes()
    pipeline.close()


_TRACED = {"trace_region_size": TRACE_REGION_BYTES}


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config", "sp_ring", "fused_proj_out"),
    [
        preset_row(Flux3KleinPipeline, (4, 8), id="sp8_tp4", device=_TRACED, extra=(True, True)),
        preset_row(Flux3KleinPipeline, (4, 2), id="sp4_tp2", device=_TRACED, extra=(True, False)),
        preset_row(Flux3KleinPipeline, (2, 2), id="sp2_tp2", device=_TRACED, extra=(False, False)),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_traced_request_matches_eager(
    *,
    mesh_device: ttnn.MeshDevice,
    pipeline_config: dict,
    sp_ring: bool,
    fused_proj_out: bool,
) -> None:
    """A text-only distilled 1024 request: traced, its image matches the eager one, and its second request replays with
    no new programs. Each case first checks it runs its group's CCL path."""
    sp_axis = pipeline_config["sp_axis"]
    wraps = ttnn.get_axis_topology(mesh_device, ttnn.get_fabric_config(mesh_device), sp_axis) == ttnn.Topology.Ring
    if tuple(mesh_device.shape) == (4, 2) and not wraps:
        pytest.skip("a fixture (4, 2) block does not close the 4-chip ring; DP4 groups do via their PCIe ids")
    pipeline = Flux3KleinPipeline.create_pipeline(mesh_device=mesh_device, pipeline_config=pipeline_config, trace=True)
    try:
        ring = ttnn.Topology.Ring if sp_ring else ttnn.Topology.Linear
        assert pipeline._ccl.get_topology(sp_axis) == ring, f"SP axis {sp_axis} is not {ring}"
        block = pipeline._transformers["distilled"].single_blocks[0]
        assert block.fuses_proj_out == fused_proj_out
        pipeline.warmup(sizes=(1024,))
        request = Flux3KleinRequest(PROMPT, width=1024, height=1024, seed=0)
        pipeline._trace = False
        eager = pipeline.generate(request).image
        pipeline._trace = True
        traced = pipeline.generate(request).image
        before = mesh_device.num_program_cache_entries()
        replayed = pipeline.generate(request)
        programs = mesh_device.num_program_cache_entries() - before
        pipeline._trace = False
        eager_after = pipeline.generate(request).image
        psnr = _psnr(traced, eager)
        logger.info(f"traced vs eager {psnr:.2f} dB, replay +{programs} programs, {replayed.timings}")
        assert replayed.image.tobytes() == traced.tobytes()
        assert programs == 0
        assert psnr >= TRACE_MIN_PSNR_DB
        assert eager_after.tobytes() == eager.tobytes()
    finally:
        pipeline.close()


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    ("mesh_device", "device_params", "pipeline_config"),
    [preset_row(Flux3KleinPipeline, (4, 8), id="device_params0-mesh_device0", device=_TRACED)],
    indirect=["mesh_device", "device_params"],
)
def test_traced_prompts_sharing_a_text_bucket_match_eager(
    *, mesh_device: ttnn.MeshDevice, pipeline_config: dict
) -> None:
    """Two prompts with one attended text length (so one step trace) but different real lengths (so different RoPE):
    the second prompt's RoPE is allocated with no trace captured, and its replayed image matches its eager one."""
    pipeline = Flux3KleinPipeline.create_pipeline(mesh_device=mesh_device, pipeline_config=pipeline_config, trace=True)
    try:
        other = PROMPT + ", wide shot"
        (_, mask, valid), (_, other_mask, other_valid) = (pipeline._prompt_encoder.tokenize(p) for p in (PROMPT, other))
        assert valid == other_valid and mask.sum() != other_mask.sum()
        pipeline.warmup(sizes=(1024,))
        first, second = (Flux3KleinRequest(p, width=1024, height=1024, seed=0) for p in (PROMPT, other))
        pipeline.generate(first)
        pipeline.generate(second)
        replayed = pipeline.generate(second).image
        pipeline._trace = False
        eager = pipeline.generate(second).image
        psnr = _psnr(replayed, eager)
        logger.info(f"second prompt replayed vs eager {psnr:.2f} dB")
        assert psnr >= TRACE_MIN_PSNR_DB
    finally:
        pipeline.close()


def _psnr(a: Image.Image, b: Image.Image) -> float:
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)
