# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a74 (stage 4 session 22): the lossless linears and routed experts at HiFi2 (the new default, fp32 accumulation)
vs HiFi4 (MAGI2_HIFI4=1, layers_magi2.LIN_FID), same job:
  test_hifi_full_ab      full-size preview CFG step (test_full_size_step_time's inputs), HiFi4 / HiFi2 alternated
                         MAGI2_AB_REPS times untraced, then traced; output PCC / RMSE of HiFi2 vs HiFi4; then the
                         low-precision configuration on top (it must still run; its output vs both). hifi_ab.json.
  test_pipeline_hifi4 / test_pipeline_hifi2   the pipeline test (same prompt and seed) with the linears at HiFi4 /
                         HiFi2, outputs in <MAGI2_OUTPUT>_hifi4 / _hifi2.
  test_compare_pipelines latents PCC, CLIP of both, frames side by side (<MAGI2_OUTPUT>_hifi_compare/)."""

import json
import os
import time

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger

from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import (
    CLIP_TEXT,
    FULL_SECONDS,
    HEIGHT,
    MESH,
    PROMPT,
    SEED,
    TEXT_TOKENS,
    WIDTH,
    _ckpt,
    _pipeline,
)


def _out_dir(suffix: str = "") -> str:
    return os.environ.get("MAGI2_OUTPUT", "magi2_output") + suffix


def _cmp(outs, ref) -> list[dict]:
    res = []
    for o1, o2 in zip(outs, ref):
        for a, b in zip(o1, o2):
            a, b = a.double().flatten(), b.double().flatten()
            pcc = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
            res.append({"pcc": round(pcc, 7), "rel_rmse": round(float((a - b).pow(2).mean().sqrt() / b.std()), 6),
                        "max_diff": round(float((a - b).abs().max()), 5)})  # fmt: skip
    return res


@MESH
@pytest.mark.timeout(1500)
def test_hifi_full_ab(mesh_device):
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair

    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    reps = int(os.environ.get("MAGI2_AB_REPS", "3"))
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
    logger.info(f"HIFI AB full size {seconds} s: tokens {[s.n for s in seqs]}")

    def step():
        t0 = time.time()
        out = model.forward_cfg(pair, pair_rows, tv, ta, 500.0)
        ttnn.synchronize_device(mesh_device)
        return round(time.time() - t0, 4), [tuple(t.clone().float() for t in o) for o in out]

    names = {True: "hifi4", False: "hifi2"}
    only = [k for k, env in (("experts_hifi4", "MAGI2_AB_EXPERTS_ONLY"), ("split_hifi4", "MAGI2_AB_SPLIT_ONLY"))
            if os.environ.get(env, "0") == "1"]  # fmt: skip
    if only:  # session 24: "hifi4" = only the routed experts and / or the MoE split linear on HiFi4

        def set_fid(m, hi):
            for k in only:
                lm.LIN_FID[k] = hi
            lm.set_linear_fidelity_orig(m, False)

        if not hasattr(lm, "set_linear_fidelity_orig"):
            lm.set_linear_fidelity_orig = lm.set_linear_fidelity
        lm.set_linear_fidelity = set_fid
        logger.info(f"HIFI AB: only {only} switched (other linears HiFi2 on both sides)")
    res = {"tokens": [s.n for s in seqs], "hifi4": {"untraced": [], "traced": []},
           "hifi2": {"untraced": [], "traced": []}}  # fmt: skip
    outs, first = {}, {}
    for hi in (True, False):  # warm-up (compile) of both
        lm.set_linear_fidelity(model, hi)
        res[names[hi]]["first_s"], first[hi] = step()
    for _ in range(reps):
        for hi in (True, False):
            lm.set_linear_fidelity(model, hi)
            dt, outs[hi] = step()
            res[names[hi]]["untraced"].append(dt)
            logger.info(f"HIFI AB {names[hi]} untraced {dt:.4f} s")
    res["hifi2_vs_hifi4"] = _cmp(outs[False], outs[True])
    res["hifi4_repeat_vs_first"] = _cmp(outs[True], first[True])  # run-to-run floor
    res["hifi2_repeat_vs_first"] = _cmp(outs[False], first[False])
    logger.info(f"HIFI AB hifi2 vs hifi4 {res['hifi2_vs_hifi4']}")
    if os.environ.get("MAGI2_FULL_TRACE", "1") == "1":
        try:
            model.trace = True
            for _ in range(reps):
                for hi in (True, False):
                    lm.set_linear_fidelity(model, hi)  # (drops the trace: captured again)
                    res[names[hi]].setdefault("capture_s", []).append(step()[0])
                    for _ in range(2):
                        dt = step()[0]
                        res[names[hi]]["traced"].append(dt)
                        logger.info(f"HIFI AB {names[hi]} traced {dt:.4f} s")
        except Exception as e:  # noqa: BLE001 - recorded; the untraced numbers stand
            res["trace_error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"HIFI AB traced failed: {res['trace_error']}")
        model.trace = False
        model.release_trace()
    for k in ("hifi4", "hifi2"):
        for m in ("untraced", "traced"):
            if res[k][m]:
                res[k][f"{m}_mean"] = round(sum(res[k][m]) / len(res[k][m]), 4)
    lm.set_linear_fidelity(model, os.environ.get("MAGI2_HIFI4", "0") == "1")
    if os.environ.get("MAGI2_FULL_LP", "1") == "1":  # the low-precision configuration on top of the new default
        try:
            model.set_low_precision(**model.low_precision_env())
            model.prepare_expert_weights()
            res["lp_config"] = model.low_precision
            res["lp_first_s"] = step()[0]
            lp = []
            for _ in range(reps):
                dt, lp_out = step()
                lp.append(dt)
            res["lp_untraced"], res["lp_untraced_mean"] = lp, round(sum(lp) / len(lp), 4)
            res["lp_vs_hifi4"], res["lp_vs_hifi2"] = _cmp(lp_out, outs[True]), _cmp(lp_out, outs[False])
            logger.info(f"HIFI AB LP {lp} s, vs hifi4 {res['lp_vs_hifi4']}")
        except Exception as e:  # noqa: BLE001
            res["lp_error"] = f"{type(e).__name__}: {e}"
            logger.warning(f"HIFI AB LP failed: {res['lp_error']}")
    os.makedirs(_out_dir(), exist_ok=True)
    with open(os.path.join(_out_dir(), "hifi_ab.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    logger.info(f"HIFI AB {json.dumps(res, default=str)}")
    assert "lp_error" not in res


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_hifi4(mesh_device, monkeypatch):
    monkeypatch.setitem(lm.LIN_FID, "hifi4", True)
    _pipeline(mesh_device, PROMPT, CLIP_TEXT, _out_dir("_hifi4"))


@MESH
@pytest.mark.timeout(3600)
def test_pipeline_hifi2(mesh_device, monkeypatch):
    monkeypatch.setitem(lm.LIN_FID, "hifi4", False)
    _pipeline(mesh_device, PROMPT, CLIP_TEXT, _out_dir("_hifi2"))


def test_compare_pipelines():
    from PIL import Image

    a_dir, b_dir, out = _out_dir("_hifi4"), _out_dir("_hifi2"), _out_dir("_hifi_compare")
    os.makedirs(out, exist_ok=True)
    sa, sb = (json.load(open(os.path.join(d, "summary.json"))) for d in (a_dir, b_dir))
    la, lb = (torch.load(os.path.join(d, "latents.pt")) for d in (a_dir, b_dir))
    res = {"clip_hifi4": sa["clip_mean"], "clip_hifi2": sb["clip_mean"], "clip_diff": sb["clip_mean"] - sa["clip_mean"],
           "clip_per_frame_hifi4": sa["clip_scores"], "clip_per_frame_hifi2": sb["clip_scores"],
           "frame_stats_hifi4": sa["frame_stats"], "frame_stats_hifi2": sb["frame_stats"]}  # fmt: skip
    for k in ("video_latent", "audio_latent"):
        a, b = la[k].double().flatten(), lb[k].double().flatten()
        res[f"{k}_pcc"] = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
        res[f"{k}_rel_rmse"] = float((a - b).pow(2).mean().sqrt() / a.std())
    rows, diffs = [], []
    for i in sa["frame_indices"]:
        fa, fb = (np.asarray(Image.open(os.path.join(d, f"frame_{i:03d}.png")).convert("RGB")) for d in (a_dir, b_dir))
        diffs.append(round(float(np.abs(fa.astype(np.float32) - fb.astype(np.float32)).mean()), 3))
        rows.append(np.concatenate([fa, fb], axis=1))  # left HiFi4, right HiFi2
    res["frame_mean_abs_diff"] = diffs
    grid = np.concatenate(rows[::2], axis=0) if len(rows) > 4 else np.concatenate(rows, axis=0)
    Image.fromarray(grid).save(os.path.join(out, "side_by_side_hifi4_left_hifi2_right.png"))
    with open(os.path.join(out, "compare.json"), "w") as f:
        json.dump(res, f, indent=1)
    logger.info(f"HIFI PIPELINE COMPARE {json.dumps({k: v for k, v in res.items() if 'stats' not in k})}")
    assert abs(res["clip_diff"]) <= 1.0, res["clip_diff"]
