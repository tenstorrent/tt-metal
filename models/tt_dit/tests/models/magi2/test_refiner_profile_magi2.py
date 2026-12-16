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


@MESH_PRODUCTION
@pytest.mark.timeout(1800)
def test_refiner_host_split(mesh_device):
    """Every model resident: wall time of a full-size lossless forward split at device syncs: upload + pre-adapter, layers, post-adapter,
    download; and the fabric links per mesh axis."""
    logger.info(f"LINKS axis 0 {ttnn.get_num_links(mesh_device, 0)}, axis 1 {ttnn.get_num_links(mesh_device, 1)}")
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir(), text_encoder_dir=os.environ.get("MAGI2_TEXT_ENCODER"),
                         preview_cache_dir=os.environ.get("MAGI2_DIT_CACHE"),
                         refiner_cache_dir=os.environ.get("MAGI2_REFINER_CACHE"))  # fmt: skip
    pipe.load()
    log_dram(mesh_device, "all models loaded")
    model, cfg = pipe.refiner, pipe.config
    (t_len, _, _), _ = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    thw = pipe.refiner_latent_shape(t_len)
    marks = {}

    def mark(name):
        ttnn.synchronize_device(mesh_device)
        marks[name] = time.time()

    first, post = model.layers[0], model.post_adapter
    first_fwd, post_fwd = first.forward, post.forward

    def first_marked(*args, **kwargs):
        mark("pre")
        return first_fwd(*args, **kwargs)

    def post_marked(*args, **kwargs):
        mark("layers")
        out = post_fwd(*args, **kwargs)
        mark("post")
        return out

    first.forward, post.forward = first_marked, post_marked
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(thw[0] * thw[1] * thw[2], cfg.z_dim, generator=gen)
    with pipe.layout.ccl_manager.transient_ping_pong_buffers():
        seqs = [model.sequence(thw, n) for n in TEXT_TOKENS]
        rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
        for p in range(3):
            for s, r in zip(seqs, rows):
                ttnn.synchronize_device(mesh_device)
                t0 = time.time()
                model(s, r, tv)
                t1 = time.time()
                split = {"upload_pre": marks["pre"] - t0, "layers": marks["layers"] - marks["pre"],
                         "post": marks["post"] - marks["layers"], "download": t1 - marks["post"], "total": t1 - t0}  # fmt: skip
                logger.info(f"HOST SPLIT pass {p} n={s.n}: " + " ".join(f"{k} {v:.3f}" for k, v in split.items()))
            log_dram(mesh_device, f"after pass {p}")
        ttnn.synchronize_device(mesh_device)
        s = seqs[0]
        for p in range(2):
            t0 = time.time()
            dv = s.upload_video(tv, model.pre_adapter.channels[0])
            ttnn.synchronize_device(mesh_device)
            t1 = time.time()
            s.download_video(dv, 48)
            t2 = time.time()
            ttnn.deallocate(dv)
            logger.info(f"HOST IO pass {p}: upload_video {t1 - t0:.3f} download_video {t2 - t1:.3f}")

    from models.tt_dit.pipelines.magi2.pipeline_magi2 import flow_unipc_scheduler, set_flow_timesteps

    rc, z = pipe.refiner_config, cfg.z_dim
    sched = flow_unipc_scheduler(rc.shift)
    set_flow_timesteps(sched, rc.num_inference_steps, rc.shift)
    x = torch.randn(1, z, *thw, generator=gen)
    for t in sched.timesteps:
        t0 = time.time()
        tokens = x[0].permute(1, 2, 3, 0).reshape(-1, z)
        t1 = time.time()
        vc, vu = tokens * 0.5, tokens * 0.25
        t2 = time.time()
        v = vu + rc.video_guidance * (vc - vu)
        v = v.reshape(*thw, z).permute(3, 0, 1, 2).unsqueeze(0)
        t3 = time.time()
        x = sched.step(v, t, x, return_dict=False)[0]
        t4 = time.time()
        logger.info(f"HOST STEP t={int(t)}: tokens {t1 - t0:.3f} cfg {t3 - t2:.3f} sched {t4 - t3:.3f}")
