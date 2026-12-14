# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import os
import time
import types
from collections import OrderedDict

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn

from ....pipelines.flux3_klein import dp_processes as dp
from ....pipelines.flux3_klein.dbcache_flux3_klein import flux3_klein_dbcache_config
from ....pipelines.flux3_klein.pipeline_flux3_klein import (
    SIZES,
    TRACE_REGION_BYTES,
    Flux3KleinPipeline,
    Flux3KleinRequest,
    _plan_key,
)
from ....utils.test import line_params_8k, ring_params_8k

PROMPT = "A man in a red jacket walks a golden retriever along a snowy forest path at sunrise, photorealistic"
# A traced image vs the eager one where they are not bit-identical
TRACE_MIN_PSNR_DB = 40.0
# precision "reordered" / "reduced" images vs "exact" ones (bf16 linears at HiFi4 instead of HiFi2 reach 29.8 dB at 2048)
PRECISION_MIN_PSNR_DB = 27.0


def test_free_other_plans_keeps_the_request_layout():
    freed = []
    ids = {"image": torch.zeros(1, 4)}

    def key(image_rows, cond_rows):
        return _plan_key("distilled", 0, 4, {"image": image_rows, "image_cond": cond_rows, "text": 512}, 7, ids)

    def plan(name):
        return types.SimpleNamespace(deallocate=lambda: freed.append(name))

    pipeline = object.__new__(Flux3KleinPipeline)
    pipeline._traces = {}
    pipeline._plan_cache = OrderedDict(
        [(key(65536, 1024), plan("same")), (key(4096, 1024), plan("image")), (key(65536, 256), plan("cond"))]
    )
    pipeline._free_other_plans(65536, 1024)
    assert list(pipeline._plan_cache) == [key(65536, 1024)] and sorted(freed) == ["cond", "image"]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [{**ring_params_8k, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("model", ["distilled"])
@pytest.mark.parametrize("dbcache", [False, True], ids=["no_cache", "dbcache"])
def test_pipeline(*, mesh_device: ttnn.MeshDevice, model: str, dbcache: bool) -> None:
    pipeline = Flux3KleinPipeline.create(mesh_device, models=(model,))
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


def _psnr(a: Image.Image, b: Image.Image) -> float:
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    ("pcie_ids", "group_shape"), [(dp.HALF_PCIE_IDS[0], (4, 2)), (dp.QUARTER_PCIE_IDS[0], (2, 2))], ids=["dp4", "dp8"]
)
def test_traced_request_matches_eager(pcie_ids: tuple[int, ...], group_shape: tuple[int, int]) -> None:
    """A text-only distilled 1024 request on the first group of a served process: traced, its image matches the eager
    one, and its second request replays with no new programs. Runs with the process's dp.group_env set."""
    env = dp.group_env(pcie_ids, group_shape)
    if any(os.environ.get(k) != v for k, v in env.items()):
        pytest.skip(f"needs {env}")
    mesh, pipelines = dp.open_groups(dp.process_groups(pcie_ids, group_shape), group_shape, sizes=(1024,), trace=True)
    try:
        pipeline, request = pipelines[0], Flux3KleinRequest(PROMPT, width=1024, height=1024, seed=0)
        pipeline._trace = False
        eager = pipeline.generate(request).image
        pipeline._trace = True
        traced = pipeline.generate(request).image
        before = pipeline._device.num_program_cache_entries()
        replayed = pipeline.generate(request)
        programs = pipeline._device.num_program_cache_entries() - before
        pipeline._trace = False
        eager_after = pipeline.generate(request).image
        psnr = _psnr(traced, eager)
        logger.info(f"{group_shape}: traced vs eager {psnr:.2f} dB, replay +{programs} programs, {replayed.timings}")
        assert replayed.image.tobytes() == traced.tobytes()
        assert programs == 0
        assert psnr >= TRACE_MIN_PSNR_DB
        assert eager_after.tobytes() == eager.tobytes()
    finally:
        for pipeline in pipelines:
            pipeline.close()
        ttnn.close_mesh_device(mesh)


# "exact" images from the first case of test_pipeline_4chip_precision, compared against by the later cases.
_EXACT_IMAGES = {}


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    "device_params",
    [{**line_params_8k, "l1_small_size": 65536, "trace_region_size": TRACE_REGION_BYTES}],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [dp.LINE_GROUP_SHAPE], indirect=True)
@pytest.mark.parametrize("precision", ["exact", "reordered", "reduced"])
def test_pipeline_4chip_precision(mesh_device: ttnn.MeshDevice, precision: str) -> None:
    """A 4-chip Blackhole box (QuietBox: 4x p150, QuietBox 2: 2x p300c) as one (2, 2) mesh on a line, the DP8 group
    layout: text-only requests are deterministic at 1024 and 2048, traced 1024 matches eager, and "reordered" /
    "reduced" images are within PRECISION_MIN_PSNR_DB of the "exact" ones when the "exact" case ran first. Each
    precision gets its own mesh device, as a deployment would."""
    sp_axis, tp_axis = dp.GROUP_AXES[dp.LINE_GROUP_SHAPE]
    pipeline = Flux3KleinPipeline.create(
        mesh_device,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        topology=ttnn.Topology.Linear,
        free_other_sizes=True,
        trace=True,
        precision=precision,
    )
    try:
        for size in (1024, 2048):
            request = Flux3KleinRequest(PROMPT, width=size, height=size, seed=0)
            pipeline._trace = False
            result = pipeline.generate(request)
            assert result.image.size == (size, size)
            assert float(np.asarray(result.image, dtype=np.float32).std()) >= 10, "flat image"
            assert pipeline.generate(request).image.tobytes() == result.image.tobytes()
            if size == 1024:
                pipeline._trace = True
                traced = pipeline.generate(request).image
                assert _psnr(traced, result.image) >= TRACE_MIN_PSNR_DB
            logger.info(f"{precision} {size}: {result.timings}")
            if precision == "exact":
                _EXACT_IMAGES[size] = result.image
            elif size in _EXACT_IMAGES:
                psnr = _psnr(result.image, _EXACT_IMAGES[size])
                logger.info(f"{precision} {size}: {psnr:.2f} dB vs exact")
                assert psnr >= PRECISION_MIN_PSNR_DB, (precision, size)
    finally:
        pipeline.close()
