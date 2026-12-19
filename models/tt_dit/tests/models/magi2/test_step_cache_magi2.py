# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 preview step caching (`pipelines.magi2.step_cache_magi2`) on a 2-layer preview DiT with random weights.

Run: MAGI2_CODE=<reference code dir> pytest models/tt_dit/tests/models/magi2/test_step_cache_magi2.py
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger

from models.tt_dit.models.transformers.magi2 import transformer_magi2 as tm
from models.tt_dit.pipelines.magi2.step_cache_magi2 import CATEGORIES, PreviewCacheConfig, PreviewStepCache
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.common import GALAXY, check, mesh_layout
from models.tt_dit.tests.models.magi2.test_transformer_magi2 import (
    GALAXY_TRACE,
    PREVIEW_AUDIO,
    PREVIEW_TEXT,
    PREVIEW_VIDEO,
    _adapter_config,
    _ref_layer,
)
from models.tt_dit.utils.dbcache import DBCacheConfig


def _model(mesh_device, gen: torch.Generator) -> tm.Magi2PreviewTransformer:
    """Layers 0 and 1 (multi-modality dense) between the adapters, random weights."""
    P, _ = shim.load()
    acfg = _adapter_config(P)
    ref_pre, ref_post = P.PreAdapter(acfg).eval(), P.PostAdapter(acfg).eval()
    shim.randomize_(ref_pre, gen)
    shim.randomize_(ref_post, gen)
    state = {f"pre_adapter.{k}": v for k, v in ref_pre.state_dict().items()}
    state.update({f"post_adapter.{k}": v for k, v in ref_post.state_dict().items()})
    for i in (0, 1):
        state.update({f"block.layers.{i}.{k}": v for k, v in _ref_layer(P, i, gen).state_dict().items()})
    model = tm.Magi2PreviewTransformer(mesh_layout(mesh_device), num_layers=2)
    model.load_torch_state_dict(state)
    return model


def _equal(a, b) -> None:
    for (av, aa), (bv, ba) in zip(a, b):
        assert torch.equal(av, bv) and torch.equal(aa, ba), "outputs differ"


@GALAXY
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("video_thw", [PREVIEW_VIDEO, (16, 32, 64)], ids=["rows", "row-split"])
@pytest.mark.parametrize("order", [0, 1], ids=["reuse", "taylorseer1"])
def test_preview_step_cache(mesh_device, video_thw, order):
    """The CFG pair forward with a step cache, layer 0 computed and layer 1 cacheable: a computed step matches the
    plain forward bit for bit; the same input again measures no change in any category and caches, matching the
    computed output to bf16 rounding (TaylorSeer: two computed steps first, the forecast's derivative then zero); a
    changed video input measures a change and computes."""
    gen = torch.Generator().manual_seed(7)
    model = _model(mesh_device, gen)
    n_texts, t = (PREVIEW_TEXT, 429), 900.0
    seqs = model.cfg_sequences(video_thw, PREVIEW_AUDIO, n_texts, equal_layouts=True)
    pair = tm.PreviewSequencePair(*seqs)
    texts = [torch.randn(n, 5120, generator=gen) for n in n_texts]
    text_rows = model.prepare_run_text(pair, texts)
    assert model.row_split(pair) == (video_thw != PREVIEW_VIDEO)
    video = torch.randn(seqs[0].n_video, 48, generator=gen)
    audio = torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    plain = model.forward_cfg(pair, text_rows, video, audio, t)

    warmup = 1 + order  # computed steps before the first cacheable one: every derivative formed
    db = DBCacheConfig(Fn_compute_blocks=1, residual_diff_threshold=0.05, max_warmup_steps=warmup,
                       max_continuous_cached_steps=-1, taylorseer_order=order)  # fmt: skip
    cache = PreviewStepCache(PreviewCacheConfig(db), num_layers=2)
    cache.begin(model, pair)
    try:
        for _ in range(warmup):
            _equal(plain, model.forward_cfg(pair, text_rows, video, audio, t, step_cache=cache))
        cached = model.forward_cfg(pair, text_rows, video, audio, t, step_cache=cache)
        assert cache.cached == [False] * warmup + [True], cache.cached
        diffs = cache.step_diffs[warmup]
        assert set(diffs) == set(CATEGORIES) and all(d is not None and d < 1e-6 for d in diffs.values()), diffs
        for (pv, pa), (cv, ca) in zip(plain, cached):
            check("cached video", cv, pv, pcc=0.9999, rmse=0.01)
            check("cached audio", ca, pa, pcc=0.9999, rmse=0.01)

        moved = video + 0.5 * torch.randn(video.shape, generator=gen)
        computed = model.forward_cfg(pair, text_rows, moved, audio, t, step_cache=cache)
        assert not cache.cached[-1], cache.step_diffs
        diffs = cache.step_diffs[warmup + 1]
        assert diffs["cond_video"] > 0.05 and diffs["uncond_video"] > 0.05, diffs
        _equal(model.forward_cfg(pair, text_rows, moved, audio, t), computed)
        summary = cache.summary()
        assert summary["cached_steps"] == [warmup] and summary["computed"] == warmup + 1, summary
    finally:
        cache.release()
        model.release_run_buffers()


@GALAXY_TRACE
@pytest.mark.timeout(1800)
def test_preview_step_cache_traced(mesh_device):
    """A traced preview with a step cache (row-split): each layer range runs untraced once, then captured; the
    computed, cached and again computed steps match the untraced plain forward to bf16 rounding."""
    gen = torch.Generator().manual_seed(11)
    model = _model(mesh_device, gen)
    n_texts, t = (PREVIEW_TEXT, 429), 900.0
    seqs = model.cfg_sequences((16, 32, 64), PREVIEW_AUDIO, n_texts, equal_layouts=True)
    pair = tm.PreviewSequencePair(*seqs)
    texts = [torch.randn(n, 5120, generator=gen) for n in n_texts]
    text_rows = model.prepare_run_text(pair, texts)
    video = torch.randn(seqs[0].n_video, 48, generator=gen)
    moved = video + 0.5 * torch.randn(video.shape, generator=gen)
    audio = torch.randn(PREVIEW_AUDIO, 64, generator=gen)
    plain = {k: model.forward_cfg(pair, text_rows, v, audio, t) for k, v in (("same", video), ("moved", moved))}

    db = DBCacheConfig(Fn_compute_blocks=1, residual_diff_threshold=0.05, max_warmup_steps=2,
                       max_continuous_cached_steps=-1)  # fmt: skip
    cache = PreviewStepCache(PreviewCacheConfig(db), num_layers=2)
    model.trace = True
    cache.begin(model, pair)
    try:
        # untraced, captured, replayed (cached), replayed (computed)
        inputs = [("same", video), ("same", video), ("same", video), ("moved", moved), ("same", video)]
        outs = [model.forward_cfg(pair, text_rows, v, audio, t, step_cache=cache) for _, v in inputs]
        logger.info(f"traced step cache: cached {cache.cached}, diffs {cache.step_diffs}")
        assert cache.cached == [False, False, True, False, False], cache.cached
        for i, ((key, _), out) in enumerate(zip(inputs, outs)):
            for (pv, pa), (cv, ca) in zip(plain[key], out):
                check(f"step {i} video", cv, pv, pcc=0.9999, rmse=0.01, asserted=False)
                check(f"step {i} audio", ca, pa, pcc=0.9999, rmse=0.01, asserted=False)
        for i, ((key, _), out) in enumerate(zip(inputs, outs)):
            for (pv, pa), (cv, ca) in zip(plain[key], out):
                check(f"step {i} video", cv, pv, pcc=0.9999, rmse=0.01)
                check(f"step {i} audio", ca, pa, pcc=0.9999, rmse=0.01)
    finally:
        model.trace = False
        cache.release()
        model.release_run_buffers()


def test_speed_presets():
    """Host only: the presets are off by default and each gives valid configs for both modes."""
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import (
        SPEED_PRESETS,
        Magi2Config,
        Magi2RefinerConfig,
        preset_configs,
    )

    base, rbase = Magi2Config(), Magi2RefinerConfig()
    assert base.preview_cache is None and base.uncond_interval == 1 and rbase.uncond_steps is None
    assert preset_configs(base, rbase, None, "t2v") == (base, rbase)
    runs, refiner_steps = {"fast": 2, "fastest": 3}, {"fast": 5, "fastest": 3}
    assert set(SPEED_PRESETS) == set(runs)
    for name in SPEED_PRESETS:
        for mode in ("t2v", "i2v"):
            cfg, rcfg = preset_configs(base, rbase, name, mode)
            db = cfg.preview_cache.dbcache
            assert (db.residual_diff_threshold, db.max_warmup_steps, db.max_continuous_cached_steps) == (
                0.05, 10, runs[name]
            ), (name, mode, db)
            assert (db.Fn_compute_blocks, db.Bn_compute_blocks, db.taylorseer_order) == (1, 0, 0), (name, mode, db)
            assert cfg.num_inference_steps == base.num_inference_steps and cfg.uncond_interval == 1, (name, mode)
            assert rcfg.uncond_steps == 0 and rcfg.num_inference_steps == refiner_steps[name], (name, mode, rcfg)
    with pytest.raises(ValueError):
        PreviewCacheConfig(audio_residual_diff_threshold=0.0)
    with pytest.raises(ValueError):
        preset_configs(base, rbase, "nope", "t2v")
