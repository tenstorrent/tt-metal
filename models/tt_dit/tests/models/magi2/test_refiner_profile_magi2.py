# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""PROFILING ONLY (not to be merged): the full-size lossless refiner's CFG pass with every model resident, for a device
profile (python -m tracy -p). Two CFG passes (cond + uncond each); the profiler is drained after the pre-adapter, after
each layer and after the post-adapter, so each shows as its own segment between long op-to-op gaps."""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.common import FULL_SIZE, checkpoint_dir
from models.tt_dit.tests.models.magi2.test_performance_magi2 import MESH_PRODUCTION, TEXT_TOKENS
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import SEED, log_dram

pytestmark = FULL_SIZE


@MESH_PRODUCTION
@pytest.mark.timeout(5400)
def test_refiner_profile(mesh_device):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    pipe.load()
    log_dram(mesh_device, "all models loaded")
    model, cfg = pipe.refiner, pipe.config
    (t_len, _, _), _ = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    thw = pipe.refiner_latent_shape(t_len)

    for layer in model.layers:

        def drained(*args, _fn=layer.forward, **kwargs):
            out = _fn(*args, **kwargs)
            ttnn.ReadDeviceProfiler(mesh_device)
            return out

        layer.forward = drained
    for adapter in (model.pre_adapter.video_embedder, model.post_adapter):

        def drained_adapter(*args, _fn=adapter.forward, **kwargs):
            out = _fn(*args, **kwargs)
            ttnn.ReadDeviceProfiler(mesh_device)
            return out

        adapter.forward = drained_adapter

    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(thw[0] * thw[1] * thw[2], cfg.z_dim, generator=gen)
    with pipe.layout.ccl_manager.transient_ping_pong_buffers():
        seqs = [model.sequence(thw, n) for n in TEXT_TOKENS]
        rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
        logger.info(f"refiner full size: latent {thw}, tokens {[s.n for s in seqs]}")
        for p in range(2):
            for s, r in zip(seqs, rows):
                t0 = time.time()
                out = model(s, r, tv)
                logger.info(f"PROFILE pass {p} forward n={s.n}: {time.time() - t0:.3f} s (profiler drains included)")
                assert torch.isfinite(out).all()
            log_dram(mesh_device, f"after pass {p}")
        ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)
