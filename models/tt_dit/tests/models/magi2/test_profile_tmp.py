"""Temporary (not for the PR): device profile of a 4-layer preview at 10 s, as stage 4's test_preview_layer_profile_full."""

import os
import time

import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer, PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_performance_magi2 import TEXT_TOKENS
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import MESH, SEED, checkpoint_dir


@MESH
def test_profile_4layers(mesh_device):
    pipe = Magi2Pipeline(mesh_device, checkpoint_dir())
    model = Magi2PreviewTransformer(pipe.layout, num_layers=4)
    model.load_cache(os.environ["MAGI2_DIT_CACHE"])
    cfg = pipe.config
    (t_len, h, w), n_audio = pipe.latent_shape(cfg.seconds, cfg.width, cfg.height)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    pair = PreviewSequencePair(*seqs)
    rows = model.pair_text_rows([model.prepare_text(s, x) for s, x in zip(seqs, texts)])

    def run():
        model.forward_cfg(pair, rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)

    for _ in range(2):
        run()
    ttnn.ReadDeviceProfiler(mesh_device)
    for i, layer in enumerate(model.block.layers):
        fwd = layer.forward

        def profiled(*a, _fwd=fwd, _i=i, **k):
            ttnn.synchronize_device(mesh_device)
            ttnn.ReadDeviceProfiler(mesh_device)
            t0 = time.time()
            out = _fwd(*a, **k)
            ttnn.synchronize_device(mesh_device)
            logger.info(f"PROFILED layer {_i}: {1000 * (time.time() - t0):.1f} ms (synchronized)")
            ttnn.ReadDeviceProfiler(mesh_device)
            return out

        layer.forward = profiled
    run()
    ttnn.ReadDeviceProfiler(mesh_device)
