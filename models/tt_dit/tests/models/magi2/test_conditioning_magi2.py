# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 reference-image conditioning on the host vs the reference code (MAGI2_CODE, SandAI-org/MAGI-2-preview @
f68a0f9), CPU only: the preview sequence layout with reference images vs `preview_data_proxy.SingleData`; the images
argument, prompt hint and prompt normalisation vs `inference_engine` / `qwen35`; the special tokens vs
`Qwen35TextEncoder.get_special_token` (needs the tokenizer: MAGI2_TEXT_ENCODER or MAGI2_CKPT); the image
preprocessing and Wan2.2 encoding vs `Magi2InferenceEngine._encode_image` with the reference VAE (needs MAGI2_CKPT).

The reference engine module imports the distributed runtime, so its helpers are taken from its source (ast) and run
with the few globals they use.
"""

from __future__ import annotations

import ast
import json
import os
import re
import time
from types import SimpleNamespace
from typing import Literal, Optional

import pytest
import torch
from loguru import logger

from models.tt_dit.models.transformers.magi2.transformer_magi2 import preview_layout
from models.tt_dit.pipelines.magi2 import conditioning_magi2 as cond
from models.tt_dit.pipelines.magi2.pipeline_magi2 import LATENT_MEAN, LATENT_STD, ReferenceImages, load_tokenizer
from models.tt_dit.tests.models.magi2 import reference_shim_magi2 as shim
from models.tt_dit.tests.models.magi2.reference_shim_vae_magi2 import _torch_compile_disabled, code_dir

PREVIEW_HW = (512, 896)  # the preview's generation size (height, width)
VIDEO_1S, AUDIO_1S = (4, 32, 56), 25  # 1 s clip latent, audio latent frames
# latent (h, w) of the test images: "original" (2710 x 1510 -> 896 x 499 -> 896 x 480), "square" (320 x 320)
ORIGINAL_HW, SQUARE_HW = (30, 56), (20, 20)
REF_LAYOUTS = {
    "t2v": [],
    "1-original": [ORIGINAL_HW],
    "2-original": [ORIGINAL_HW] * 2,
    "1-square": [SQUARE_HW],
    "2-square": [SQUARE_HW] * 2,
    "4-original": [ORIGINAL_HW] * 4,
}


def asset(name: str) -> str:
    return os.path.join(code_dir(), "assets", name)


def reference_defs(path: str, names: list[str], scope: dict) -> dict:
    """The named functions / methods (any class) of a reference source file, decorators dropped, compiled with the
    globals in `scope`."""
    tree = ast.parse(open(path).read())
    defs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            defs[node.name] = node
    missing = set(names) - set(defs)
    assert not missing, f"{missing} not in {path}"
    ns = dict(scope)
    exec(compile(ast.Module(body=list(defs.values()), type_ignores=[]), path, "exec"), ns)
    return {k: ns[k] for k in names}


def engine_defs(names: list[str], **scope) -> dict:
    from PIL import Image

    base = dict(json=json, re=re, Image=Image, Optional=Optional, Literal=Literal, torch=torch)
    return reference_defs(os.path.join(code_dir(), "inference/pipeline/inference_engine.py"), names, {**base, **scope})


@pytest.mark.parametrize("refs", list(REF_LAYOUTS.values()), ids=list(REF_LAYOUTS))
@pytest.mark.parametrize("video, n_audio, n_text", [(VIDEO_1S, AUDIO_1S, 98), ((32, 32, 56), 250, 700)],
                         ids=["1s", "10s"])  # fmt: skip
def test_layout_matches_proxy(video, n_audio, n_text, refs):
    """Token order, RoPE coords, modality and which tokens carry time 0, vs SingleData of the reference data proxy."""
    DP = shim.load_data_proxy()
    nv = video[0] * video[1] * video[2]
    t = 0.5
    sd = DP.SingleData(video_x_t=torch.zeros(nv, 48), audio_x_t=torch.zeros(n_audio, 64), audio_feat_len=n_audio,
                       txt_feat=torch.zeros(n_text, 5120), txt_feat_len=n_text, t=video[0], h=video[1], w=video[2],
                       patch_size=1, t_patch_size=1, spatial_rope_interpolation="extra",
                       per_token_video_t=torch.full((nv, 1), t), per_token_audio_t=torch.full((n_audio, 1), t),
                       time_channel_dim=1, ref_image_feats=[torch.zeros(h * w, 48) for h, w in refs],
                       ref_image_feat_lens=[[h, w] for h, w in refs],
                       ref_image_special_tokens=[torch.zeros(1, 5120) for _ in refs])  # fmt: skip
    coords, modality = preview_layout(video, n_audio, n_text, refs)
    assert coords.shape[0] == sd.total_token_num == nv + n_audio + n_text + sum(1 + h * w for h, w in refs)
    assert torch.equal(coords, sd.coords_mapping)
    assert torch.equal(modality, sd.modality_mapping.long())
    clean = torch.arange(len(modality)) >= nv + n_audio  # PreviewSequence.clean_mask: text and reference rows
    assert torch.equal(clean, sd.time_token_sequence[:, 0] == 0)


def test_images_argument_and_hint():
    ref = engine_defs(["_parse_image_paths", "_parse_figure_id", "_ensure_figure_tokens"])
    for images in (None, "", "  ", "a.jpg", ' {"<Figure 2>": "b.png", "<Figure 1>": "a.png"}', '{"<Figure 10>": "c"}'):
        assert cond.parse_images(images) == ref["_parse_image_paths"](images), images
    assert cond.parse_images({"<Figure 2>": "b"}) == {"<Figure 2>": "b"}
    for key in ("<Figure 1>", "<Figure 12>", "figure", "<Fig 3> 4"):
        assert cond.figure_id(key) == ref["_parse_figure_id"](key)
    with open(asset("sample_enhanced_t2v.json")) as f:
        structured = f.read()
    for prompt in ("A fox runs.", structured, "[1, 2]", "42", '{"a": 1}'):
        assert cond.ensure_figure_tokens(prompt) == ref["_ensure_figure_tokens"](prompt, [1, 2]), prompt


def _qwen35():
    """inference/model/qwen35.py (imports only the tokenizer libraries at module level)."""
    import importlib.util

    path = os.path.join(code_dir(), "inference/model/qwen35.py")
    spec = importlib.util.spec_from_file_location("magi2_reference_qwen35", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prompt_normalization():
    q = _qwen35()
    with open(asset("sample_enhanced_t2v.json")) as f:
        structured = f.read()
    with open(asset("sample_000.txt")) as f:
        plain = f.read()
    for prompt in (structured, cond.ensure_figure_tokens(structured), plain, cond.ensure_figure_tokens(plain), "[1]"):
        expected = q.Qwen35TextEncoder._normalize_prompt(None, prompt)
        assert cond.normalize_prompt(prompt) == expected


def _tokenizer_dir() -> str:
    path = os.environ.get("MAGI2_TEXT_ENCODER") or (
        os.path.join(os.environ["MAGI2_CKPT"], "text_encoder") if os.environ.get("MAGI2_CKPT") else None
    )
    if not path or not os.path.exists(os.path.join(path, "tokenizer.json")):
        pytest.skip("set MAGI2_TEXT_ENCODER or MAGI2_CKPT (the tokenizer)")
    return path


def test_special_tokens_match_reference():
    q = _qwen35()
    tok = load_tokenizer(_tokenizer_dir())
    encoder = q.Qwen35TextEncoder.__new__(q.Qwen35TextEncoder)
    encoder.tokenizer, encoder.max_length = tok, 7000  # its __init__ also loads the 27B model
    with open(asset("sample_enhanced_t2v.json")) as f:
        structured = f.read()
    with open(asset("sample_000.txt")) as f:
        plain = f.read()
    gen = torch.Generator().manual_seed(0)
    for prompt in (plain + " The clay figure from <Figure 2> waits in the clearing.", structured):
        prompt = cond.ensure_figure_tokens(prompt)
        n = tok([cond.normalize_prompt(prompt)], return_tensors="pt")["input_ids"].shape[1]
        text = torch.randn(n, 5120, generator=gen).bfloat16()
        figures = [1, 2, 3]  # <Figure 3> is not in the prompt: zeros
        expected = encoder.get_special_token(prompt, [f"<Figure {i}>" for i in figures], text.unsqueeze(0))
        got = cond.special_tokens(tok, prompt, figures, text, 7000)
        idx = cond.figure_token_indices(tok, prompt, "<Figure 1>", 7000)
        logger.info(f"prompt of {n} tokens: <Figure 1> at tokens {idx}")
        assert idx and got[0].abs().sum() > 0 and got[2].abs().sum() == 0
        assert got.dtype == expected.dtype and torch.equal(got, expected)


class _Broadcaster:
    is_src_rank = True

    @staticmethod
    def broadcast(x):
        return x


@pytest.mark.timeout(1800)
def test_image_encoding_matches_reference():
    """preprocess_image + Wan22ImageEncoder (the checkpoint's vae/) vs the reference's _encode_image with its VAE, for
    both test images at "original" and "square"; also ReferenceImages' token order vs the data proxy's img2tokens."""
    from diffusers.utils import load_image
    from diffusers.video_processor import VideoProcessor

    ckpt = os.environ.get("MAGI2_CKPT")
    if not ckpt:
        pytest.skip("set MAGI2_CKPT (vae/Wan2.2_VAE.pth)")
    # by file: the preview shim (other tests here) replaces the `inference.model` package with a stub
    with _torch_compile_disabled():
        vae2_2 = shim._load("magi2_reference_vae2_2", os.path.join(code_dir(), "inference/model/vae2_2.py"))
    # as get_vae2_2 (fp32), built on the CPU (its default device is CUDA)
    ref_vae = vae2_2.Wan2_2_VAE(vae_pth=os.path.join(ckpt, "vae", "Wan2.2_VAE.pth"), device="cpu").to(torch.float32)
    offload = SimpleNamespace(maybe_load=lambda *a: None, maybe_offload=lambda *a: None)
    ref = engine_defs(["_encode_image", "resizepad"], load_image=load_image, OffloadUtils=offload)
    engine = SimpleNamespace(image_broadcaster=_Broadcaster(), video_processor=VideoProcessor(vae_scale_factor=32),
                             device="cpu", dtype=torch.bfloat16, vae=ref_vae, _vae_mode=None)  # fmt: skip
    ref_encode = ref["_encode_image"].__get__(engine)  # its global resizepad: the reference's, compiled beside it

    t0 = time.time()
    ours = cond.Wan22ImageEncoder.from_checkpoint_dir(ckpt, LATENT_MEAN, LATENT_STD)
    logger.info(f"host image encoder loaded in {time.time() - t0:.1f} s")
    h, w = PREVIEW_HW
    for name in ("sample_000.jpeg", "sample_001.jpeg"):
        for kind, hw in (("original", ORIGINAL_HW), ("square", SQUARE_HW)):
            with torch.no_grad():
                expected = ref_encode(asset(name), kind, h, w)[0, :, 0]
            t0 = time.time()
            pixels = cond.preprocess_image(asset(name), kind, h, w)
            t1 = time.time()
            got = ours(pixels)
            logger.info(f"{name} {kind}: latent {tuple(got.shape)}, preprocess {t1 - t0:.2f} s, encode "
                        f"{time.time() - t1:.2f} s, max |diff| {(got - expected).abs().max():.3g}")  # fmt: skip
            assert tuple(got.shape) == (48, *hw)
            torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
    refs = ReferenceImages([got], [1])
    tokens = refs.tokens()[0]
    assert torch.equal(tokens, got.reshape(48, -1).T)  # img2tokens of (1, 48, 1, h, w): raster (h, w) rows
