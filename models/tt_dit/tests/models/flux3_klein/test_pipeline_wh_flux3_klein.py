# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""End-to-end FLUX 3 Klein on a Wormhole Galaxy: real weights, text-to-image at each served size, one warmup
generation then timed warm runs. WH fabric caps packets below the 8 KB the Blackhole test uses."""

import os
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn

from ....pipelines.flux3_klein.dbcache_flux3_klein import flux3_klein_dbcache_config
from ....pipelines.flux3_klein.pipeline_flux3_klein import Flux3KleinPipeline, Flux3KleinRequest
from ....pipelines.flux3_klein.upsampler_flux3_klein import SHARED_MESH_PARAMS
from ....utils.test import ring_params_4k, ring_params_8k

# KLEIN_FABRIC_8K=1 runs at Blackhole's 8 KB fabric packets, to time the same test there.
RING_PARAMS = ring_params_8k if os.environ.get("KLEIN_FABRIC_8K") else ring_params_4k

PROMPT = "A man in a red jacket walks a golden retriever along a snowy forest path at sunrise, photorealistic"
# KLEIN_PROMPT_FILE swaps in a longer prompt, e.g. to land in a larger text bucket.
# KLEIN_NUM_LINKS sets the ethernet links per CCL (the pipeline default is 2).
NUM_LINKS = int(os.environ.get("KLEIN_NUM_LINKS", "2"))
if os.environ.get("KLEIN_PROMPT_FILE"):
    PROMPT = Path(os.environ["KLEIN_PROMPT_FILE"]).read_text().strip()
RUNS = 3


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("device_params", [{**RING_PARAMS, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("sizes", [(1024,), (2048,), (4096,), (1024, 2048, 4096)], ids=["1k", "2k", "4k", "all"])
@pytest.mark.parametrize("dbcache", [False, True], ids=["no_cache", "dbcache"])
def test_pipeline_wh(*, mesh_device: ttnn.MeshDevice, sizes: tuple[int, ...], dbcache: bool) -> None:
    holds = []
    if os.environ.get("KLEIN_DRAM_HOLD_GIB"):
        view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        page = 8192
        pages = int(float(os.environ["KLEIN_DRAM_HOLD_GIB"]) * 2**30) // (view.num_banks * page)
        while pages:
            n = min(pages, 16384)
            holds.append(
                ttnn.empty(
                    [1, 1, view.num_banks * n, page // 2],
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    mesh_device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            pages -= n
        logger.info(f"holding {os.environ['KLEIN_DRAM_HOLD_GIB']} GiB of DRAM per chip")
    t0 = time.time()
    pipeline = Flux3KleinPipeline.create(mesh_device, models=("distilled",), num_links=NUM_LINKS)
    logger.info(f"pipeline loaded in {time.time() - t0:.1f} s")

    for size in sizes:
        cache = flux3_klein_dbcache_config() if dbcache else None
        request = Flux3KleinRequest(PROMPT, width=size, height=size, seed=0, cache=cache)
        t0 = time.time()
        pipeline.generate(request)
        logger.info(f"{size}: warmup (compile) {time.time() - t0:.1f} s")

        totals, results = [], []
        for _ in range(RUNS):
            t0 = time.time()
            result = pipeline.generate(request)
            totals.append(time.time() - t0)
            results.append(result)
        result = results[-1]
        filename = f"flux3_klein_wh_{size}{'_dbcache' if dbcache else ''}.png"
        result.image.save(filename)
        stages = {k: round(statistics.median(r.timings[k] for r in results), 3) for k in result.timings}
        logger.info(
            f"RESULT {size}x{size} cached_steps={result.cached_steps}: median {statistics.median(totals):.3f} s end to end "
            f"(runs {[round(t, 3) for t in totals]}), stages {stages}, saved {filename}"
        )
        assert result.image.size == (size, size)
        assert float(np.asarray(result.image, dtype=np.float32).std()) >= 10, "flat image"
        assert results[0].image.tobytes() == result.image.tobytes(), "non-deterministic output"
    pipeline.close()


@pytest.mark.timeout(7200)
# The upsampler's prefill trace overflows L1 next to a 32 KiB L1 small region.
@pytest.mark.parametrize(
    "device_params", [{**ring_params_4k, "l1_small_size": 24576, **SHARED_MESH_PARAMS}], indirect=True
)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_pipeline_upsampled_wh(*, mesh_device: ttnn.MeshDevice) -> None:
    """The prompt upsampler shares a (1, 4) submesh with the DiT and rewrites the prompt before every generation. With
    it resident the mesh serves up to 2048 (policy), as on Blackhole."""
    t0 = time.time()
    pipeline = Flux3KleinPipeline.create(mesh_device, models=("distilled",), upsample=True)
    logger.info(f"pipeline loaded in {time.time() - t0:.1f} s")

    for size in [int(s) for s in os.environ.get("KLEIN_SIZES", "1024,2048").split(",")]:
        request = Flux3KleinRequest(PROMPT, width=size, height=size, seed=0)
        t0 = time.time()
        pipeline.generate(request)
        logger.info(f"{size}: warmup (compile) {time.time() - t0:.1f} s")

        totals, results = [], []
        for _ in range(RUNS):
            t0 = time.time()
            results.append(pipeline.generate(request))
            totals.append(time.time() - t0)
        result = results[-1]
        filename = f"flux3_klein_wh_upsampled_{size}.png"
        result.image.save(filename)
        stages = {k: round(statistics.median(r.timings[k] for r in results), 3) for k in result.timings}
        logger.info(
            f"RESULT upsampled {size}x{size}: median {statistics.median(totals):.3f} s end to end "
            f"(runs {[round(t, 3) for t in totals]}), stages {stages}, saved {filename}"
        )
        logger.info(f"caption: {result.prompt}")
        assert result.prompt != PROMPT and all(r.prompt == result.prompt for r in results)
        assert results[0].image.tobytes() == result.image.tobytes(), "non-deterministic output"
    pipeline.close()


REFERENCE_MP = {"none": None, "1mp": 1024, "4mp": 2048, "16mp": 4096}


def reference_image(side: int) -> Image.Image:
    """A square reference of ``side`` px: KLEIN_REF_IMAGE resized, else seeded noise (the timing ignores content)."""
    if os.environ.get("KLEIN_REF_IMAGE"):
        return Image.open(os.environ["KLEIN_REF_IMAGE"]).convert("RGB").resize((side, side), Image.Resampling.LANCZOS)
    noise = torch.randint(0, 256, (side // 16, side // 16, 3), generator=torch.Generator().manual_seed(0))
    return Image.fromarray(noise.to(torch.uint8).numpy()).resize((side, side), Image.Resampling.BICUBIC)


@pytest.mark.timeout(10800)
@pytest.mark.parametrize("device_params", [{**RING_PARAMS, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_pipeline_stages_wh(*, mesh_device: ttnn.MeshDevice) -> None:
    """Per-stage time of each size with no reference and with a 1, 4 and 16 MP reference (a reference is fitted to
    4 MP), each stage synchronized. KLEIN_SIZES and KLEIN_REFS pick the cases."""
    os.environ["KLEIN_SYNC_STAGES"] = "1"
    pipeline = Flux3KleinPipeline.create(mesh_device, models=("distilled",), num_links=NUM_LINKS)
    sizes = [int(s) for s in os.environ.get("KLEIN_SIZES", "1024,2048,4096").split(",")]
    refs = os.environ.get("KLEIN_REFS", ",".join(REFERENCE_MP)).split(",")
    for size in sizes:
        for ref in refs:
            images = () if REFERENCE_MP[ref] is None else (reference_image(REFERENCE_MP[ref]),)
            cache = flux3_klein_dbcache_config(len(images)) if os.environ.get("KLEIN_DBCACHE") else None
            request = Flux3KleinRequest(PROMPT, width=size, height=size, seed=0, images=images, cache=cache)
            t0 = time.time()
            pipeline.generate(request)
            logger.info(f"{size} ref {ref}: warmup (compile) {time.time() - t0:.1f} s")
            totals, results = [], []
            for _ in range(RUNS):
                t0 = time.time()
                results.append(pipeline.generate(request))
                totals.append(time.time() - t0)
            stages = {k: round(statistics.median(r.timings[k] for r in results), 3) for k in results[-1].timings}
            total = statistics.median(totals)
            results[-1].image.save(f"flux3_klein_wh_stages_{size}_{ref}.png")
            logger.info(
                f"RESULT stages {size} ref {ref}: total {total:.3f} s, {stages}, "
                f"untracked {total - sum(stages.values()):.3f} s"
            )
    pipeline.close()
