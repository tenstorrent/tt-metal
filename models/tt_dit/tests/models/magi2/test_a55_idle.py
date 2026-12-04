# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""a55: where the full-size preview CFG step's time goes outside the device kernels. Times the phases of one
forward_cfg separately (each followed by a device sync): host input rows + upload, PreAdapter embed, the 40 layers,
PostAdapter, output read to host; the 40 layers again with a device sync after each layer (per-layer wall times);
and the whole step unsynchronized as test_full_size_step_time does."""

import json
import os
import time

import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.transformer_magi2 import CoreMultiHeadMoE, PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, HEIGHT, MESH, SEED, TEXT_TOKENS, WIDTH, _ckpt


def _setup(mesh_device):
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    return model, PreviewSequencePair(*seqs), model.pair_text_rows(rows), tv, ta


@MESH
def test_io_ab(mesh_device):
    """The CFG step's host IO variants (PAIR_IO): input rows old / buf / rm and output read tile / row-major, each
    timed alone (median of 5, synchronized) and checked bitwise against the old path; then the step, base vs the
    chosen variant (MAGI2_A55_IN, default rm, + row-major output), alternated."""
    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

    model, pair, pair_rows, tv, ta = _setup(mesh_device)
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731
    c = model.pre_adapter.channels[0]
    to_t = lambda t: model.layout.rows_to_torch(t).float()  # noqa: E731

    def step():
        t0 = time.perf_counter()
        model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        sync()
        return time.perf_counter() - t0

    makers = {
        "old": lambda: pair.rows([model._noisy_rows(s, tv, ta) for s in pair.seqs]),
        "buf": lambda: model.layout.rows(pair.host_rows(tv, ta, c)),
        "rm": lambda: pair.rows_io(tv, ta, c),
    }
    step()
    out = {}
    ref = to_t(makers["old"]())
    for name, make in makers.items():
        ts, x = [], None
        for _ in range(5):
            if x is not None:
                ttnn.deallocate(x)
            sync()
            t0 = time.perf_counter()
            x = make()
            sync()
            ts.append(round(1000 * (time.perf_counter() - t0), 2))
        out[f"in_{name}_ms"] = ts
        out[f"in_{name}_equal"] = bool(torch.equal(to_t(x), ref))
    x = makers["old"]()
    sync()
    outs = {}
    for _ in range(3):
        for flag in (False, True):
            tm.PAIR_IO["out"] = flag
            sync()
            t0 = time.perf_counter()
            o = pair.to_host(x)
            out.setdefault(f"out_rm{int(flag)}_ms", []).append(round(1000 * (time.perf_counter() - t0), 2))
            outs[flag] = o
    out["out_equal"] = all(torch.equal(a, b) for a, b in zip(outs[False], outs[True]))
    tm.PAIR_IO["out"] = False
    logger.info(f"A55 IO {json.dumps(out)}")
    variant = os.environ.get("MAGI2_A55_IN", "rm")
    for rnd in range(3):
        for tag, cfg_in, cfg_out in (("base", "", False), ("new", variant, True)):
            tm.PAIR_IO["in"], tm.PAIR_IO["out"] = cfg_in, cfg_out
            step()
            out.setdefault(f"step_{tag}_s", []).extend(round(step(), 4) for _ in range(3))
    tm.PAIR_IO["in"], tm.PAIR_IO["out"] = "", False
    logger.info(f"A55 IO AB {json.dumps(out)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a55_io.json"), "w") as f:
        json.dump(out, f, indent=1)


@MESH
def test_step_phases(mesh_device):
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, cfg = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    (t_len, h, w), n_audio = pipe.latent_shape(seconds, WIDTH, HEIGHT)
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen) * 0.5 for n in TEXT_TOKENS]
    tv = torch.randn(t_len * h * w, cfg.z_dim, generator=gen)
    ta = torch.randn(n_audio, cfg.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    sync = lambda: ttnn.synchronize_device(mesh_device)  # noqa: E731

    def step():
        t0 = time.perf_counter()
        model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        sync()
        return time.perf_counter() - t0

    def phases(per_layer: bool = False):
        res = {}
        sync()
        t = time.perf_counter()

        def mark(k):
            nonlocal t
            now = time.perf_counter()
            res[k] = round(1000 * (now - t), 2)
            t = now

        host = [model._noisy_rows(s, tv, ta) for s in pair.seqs]
        mark("host_noisy_rows_ms")
        x = pair.rows(host)
        mark("rows_issue_ms")
        sync()
        mark("rows_sync_ms")
        hh = model.embed(pair, x, pair_rows, 500.0)
        mark("embed_issue_ms")
        sync()
        mark("embed_sync_ms")
        originals, layer_ms = [], []
        if per_layer:
            for layer in model.block.layers:
                fwd = layer.forward

                def synced(*a, _fwd=fwd, **k):
                    t0 = time.perf_counter()
                    o = _fwd(*a, **k)
                    sync()
                    layer_ms.append(round(1000 * (time.perf_counter() - t0), 2))
                    return o

                originals.append((layer, fwd))
                layer.forward = synced
        try:
            s = model.block(hh, pair.rope, pair.masks, pair.segments)
        finally:
            for layer, fwd in originals:
                layer.forward = fwd
        mark("block_issue_ms")
        sync()
        mark("block_sync_ms")
        p = model.post_adapter(s, pair.masks)
        mark("post_issue_ms")
        sync()
        mark("post_sync_ms")
        pair.to_host(p)
        mark("to_host_ms")
        CoreMultiHeadMoE.finish_speculative(model.moes())
        mark("finish_moe_ms")
        res["block_ms"] = round(res["block_issue_ms"] + res["block_sync_ms"], 2)
        res["sum_ms"] = round(sum(v for k, v in res.items() if k != "block_ms"), 2)
        if per_layer:
            res["layer_ms"] = layer_ms
        return res

    first = step()
    steps = [round(step(), 4) for _ in range(3)]
    ph = [phases() for _ in range(2)]
    ph_layer = [phases(per_layer=True) for _ in range(2)]
    ph += [phases()]
    steps += [round(step(), 4) for _ in range(2)]
    out = {"first_s": first, "step_s": steps, "phases": ph, "phases_per_layer_synced": ph_layer}
    logger.info(f"A55 STEP PHASES {json.dumps(out)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a55_phases.json"), "w") as f:
        json.dump(out, f, indent=1)
