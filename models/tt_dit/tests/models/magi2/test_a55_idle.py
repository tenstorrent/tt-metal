# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""a55: where the full-size preview CFG step's time goes outside the device kernels. Times the phases of one
forward_cfg separately (each followed by a device sync): host input rows + upload, PreAdapter embed, the 40 layers,
PostAdapter, output read to host; and the whole step unsynchronized as test_full_size_step_time does."""

import json
import os
import time

import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.magi2.transformer_magi2 import CoreMultiHeadMoE, PreviewSequencePair
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline

from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, HEIGHT, MESH, SEED, TEXT_TOKENS, WIDTH, _ckpt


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

    def phases():
        res = {}
        sync()
        t = time.perf_counter()

        def mark(k):
            nonlocal t
            now = time.perf_counter()
            res[k] = round(1000 * (now - t), 2)
            t = now

        from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

        if tm.PAIR_IO["on"]:
            mark("host_noisy_rows_ms")
            x = pair.noisy_rows_io(tv, ta, model.pre_adapter.channels[0])
        else:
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
        s = model.block(hh, pair.rope, pair.masks, pair.segments)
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
        return res

    from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm

    first = step()
    out = {"first_s": first}
    # input rows: the PAIR_IO path vs rows(_noisy_rows), bitwise
    x_ref = pair.rows([model._noisy_rows(s, tv, ta) for s in pair.seqs])
    x_new = pair.noisy_rows_io(tv, ta, model.pre_adapter.channels[0])
    to_t = lambda t: model.layout.rows_to_torch(t).float()  # noqa: E731
    out["rows_io_equal"] = None if x_new is None else bool(torch.equal(to_t(x_ref), to_t(x_new)))
    prev = None
    for tag, on in (("off", False), ("on", True), ("off2", False), ("on2", True)):
        tm.PAIR_IO["on"] = on
        step()  # warm (on: new programs)
        res = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        diff = None if prev is None else [float((a - b).abs().max()) for o1, o2 in zip(prev, res) for a, b in zip(o1, o2)]
        res2 = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        same = [float((a - b).abs().max()) for o1, o2 in zip(res, res2) for a, b in zip(o1, o2)]
        prev = res2
        steps = [round(step(), 4) for _ in range(3)]
        ph = [phases() for _ in range(2)]
        out[tag] = {"step_s": steps, "max_diff_vs_prev_config": diff, "max_diff_repeat": same, "phases": ph}
        logger.info(f"A55 {tag} {json.dumps(out[tag])}")
    tm.PAIR_IO["on"] = False
    logger.info(f"A55 STEP PHASES {json.dumps(out)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a55_phases.json"), "w") as f:
        json.dump(out, f, indent=1)
