"""Stage 4's code: the full 40-layer preview CFG step at 10 s with a device sync around every layer."""

import json
import os
import time

import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import HEIGHT, MESH, SEED, TEXT_TOKENS, WIDTH, _ckpt


@MESH
def test_s4cmp_layer_times(mesh_device):
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ["MAGI2_DIT_CACHE"])
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(10.0, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    pair = PreviewSequencePair(*seqs)
    rows = model.pair_text_rows([model.prepare_text(s, x) for s, x in zip(seqs, texts)])

    def step():
        t0 = time.perf_counter()
        model.forward_cfg(pair, rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return time.perf_counter() - t0

    for _ in range(2):
        step()
    plain = [step() for _ in range(2)]
    times = {}
    for i, layer in enumerate(model.block.layers):
        fwd = layer.forward

        def timed(*a, _fwd=fwd, _i=i, **k):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            out = _fwd(*a, **k)
            ttnn.synchronize_device(mesh_device)
            times.setdefault(_i, []).append(round(1000 * (time.perf_counter() - t0), 2))
            return out

        layer.forward = timed
    synced = [step() for _ in range(2)]
    logger.info(f"LAYER TIMES {json.dumps({'plain_s': plain, 'synced_s': synced, 'layers_ms': times})}")
