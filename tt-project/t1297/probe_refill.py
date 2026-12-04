"""Throwaway CPU probe (#1297): serving's own refill after its task switch (ltx-server 92c215187, hotswap
_h3_task_device: `p._build_audio_encoder()` then `p._transformer = p._transformer`) on top of the tree's fix.
Run from the tree with the host-test plugins:  pytest <this file>"""
import pytest

from models.tt_dit.tests.models.minimax_h3 import test_transformer_switch_minimax_h3 as t
from models.tt_dit.tests.unit.test_residency import _StubModule as _Module


@pytest.mark.parametrize("coresident", [True, False])
@pytest.mark.parametrize("fix_first", [True, False])
def test_serving_refill_sits_on_the_fix(tmp_path, monkeypatch, coresident, fix_first):
    log: list = []
    pipeline, _ = t._built_pipeline(tmp_path, monkeypatch, log, coresident=coresident)
    pipeline._audio_encoder_spec = lambda: {"subfolder": "audio_encoder"}
    vae = pipeline._vae
    image_encoder, decoder = vae.modules
    video_encoder = _Module("vae_video_encoder", log)
    vae.modules = (decoder, image_encoder, video_encoder)
    if fix_first:  # the tree's fix has already given the module its entry
        pipeline._load_vae_module(video_encoder)
    built_table = pipeline.residency

    # serving's refill, as in 92c215187
    pipeline._audio_encoder = _Module("audio_encoder", log)
    pipeline._transformer = pipeline._transformer

    entries = pipeline.residency._entries
    assert pipeline.residency is not built_table
    current = {pipeline._transformer, pipeline._text_encoder, decoder, image_encoder, video_encoder,
               pipeline._vision_tower, pipeline._audio_encoder, pipeline._audio_decoder}
    assert set(entries) == current, "a key that is no current module"
    assert all(set(e.evicts) <= current for e in entries.values()), "an evicts entry that is no current module"
    for module in (video_encoder, pipeline._transformer, decoder, pipeline._audio_encoder, image_encoder):
        pipeline._load_resident(module)
        assert module.is_loaded()
    assert pipeline._prepare_vision_tower() is pipeline._vision_tower

    # twice more: the fill can be repeated
    pipeline._transformer = pipeline._transformer
    pipeline._transformer = pipeline._transformer
    assert set(pipeline.residency._entries) == current
