# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""End-to-end FLUX 3 Klein on a Wormhole Galaxy: real weights, text-to-image at each served size, one warmup
generation then timed warm runs. WH fabric caps packets below the 8 KB the Blackhole test uses."""

import statistics
import time

import numpy as np
import pytest
from loguru import logger

import ttnn

from ....pipelines.flux3_klein.dbcache_flux3_klein import flux3_klein_dbcache_config
from ....pipelines.flux3_klein.pipeline_flux3_klein import Flux3KleinPipeline, Flux3KleinRequest
from ....utils.test import ring_params_4k

PROMPT = "A man in a red jacket walks a golden retriever along a snowy forest path at sunrise, photorealistic"
RUNS = 3


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("device_params", [{**ring_params_4k, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("sizes", [(1024,), (2048,), (4096,), (1024, 2048, 4096)], ids=["1k", "2k", "4k", "all"])
@pytest.mark.parametrize("dbcache", [False, True], ids=["no_cache", "dbcache"])
def test_pipeline_wh(*, mesh_device: ttnn.MeshDevice, sizes: tuple[int, ...], dbcache: bool) -> None:
    t0 = time.time()
    pipeline = Flux3KleinPipeline.create(mesh_device, models=("distilled",))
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
