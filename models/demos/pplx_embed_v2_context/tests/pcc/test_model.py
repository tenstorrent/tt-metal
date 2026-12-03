# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Full model end to end vs HF fp32: `encode` (contextual and non-contextual), `encode_queries`,
`encode_images`, through the host wrapper (demo/embedding_model.py) with real weights.

Reference: HF's own encode / encode_queries / encode_images on CPU in fp32 (reference/hf_e2e_reference.py),
which also captures the unquantized projected float vectors from the same forward.
Gates: per chunk / query / band cosine of the projected float vectors >= 0.99 and of the int8
vectors >= 0.99 (min over all vectors); returned shapes equal HF's; README example rankings identical
to HF; cross-modal: page ranking and top band identical to HF, band pairs ordered differently from
HF only where HF's score gap is <= BAND_TIE_GAP. Int8 exact-agreement fraction and max
abs diff are logged. Also: determinism (bit-identical repeat) and a runtime fallback audit of the
whole forward incl. pooling, projection and quantization (no torch call, no host transfer).
Long contextual documents: tests/pcc/test_model_long.py.
"""

import pytest
import torch
from torch.overrides import TorchFunctionMode

import ttnn
from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import (
    CROSS_MODAL_IMAGES,
    CROSS_MODAL_QUERIES,
    README_DOCUMENTS,
    README_QUERIES,
    cached_hf,
    padded_documents,
)
from models.demos.pplx_embed_v2_context.reference.hf_vision_reference import load_test_image
from models.demos.pplx_embed_v2_context.tests.e2e_common import (
    COS_BAR,
    check_shapes,
    e2e_metrics,
    log_metrics,
    normalized,
    ranking,
)

IMAGE_SETS = {
    "min_pixels": ["min_pixels"],  # 128x128 after the processor, 4 bands (4 merged rows)
    "page_800x1100": ["page_800x1100"],  # rendered document page, 8 bands
    "max_pixels": ["max_pixels"],  # 1.78 Mpx, 1734 visual tokens, 8 bands
    "batch2": ["cat_640x480", "ocr_248x76"],  # 2 images in one forward (right-padded)
}

# Cross-modal: a band pair may be ordered differently from HF only if HF's own score gap between
# the two bands is at most this (absolute cosine), ~2x the measured TT-HF band score error 0.0022.
# Such pairs are ties within the model error; see doc/full_model/README.md.
BAND_TIE_GAP = 0.005


@pytest.fixture(scope="module")
def embedder(pplx_device):
    from models.demos.pplx_embed_v2_context.demo.embedding_model import TtPplxContextualEmbedder

    return TtPplxContextualEmbedder(pplx_device)


@pytest.fixture(scope="session")
def hf_e2e(hf_model_fn):
    def get(kind, payload, batch_size=None, **kw):
        return cached_hf(hf_model_fn, kind, payload, batch_size, **kw)

    return get


def _gate(name, tt_q, tt_p, ref, seconds=None, extra=""):
    check_shapes(tt_q, ref)
    m = e2e_metrics(tt_q, tt_p, ref)
    log_metrics(name, m, seconds, extra)
    assert m["min_cos_float"] >= COS_BAR, f"{name}: worst vector {m['worst_vector']}"
    assert m["min_cos_int8"] >= COS_BAR
    return m


def test_model_readme_example(embedder, hf_e2e):
    """HF model card example: contextual documents (3 + 2 chunks), the query, non-contextual flattening;
    scores and ranking identical to HF."""
    ref_docs = hf_e2e("documents", README_DOCUMENTS)
    ref_q = hf_e2e("queries", README_QUERIES)
    flat = [[c] for doc in README_DOCUMENTS for c in doc]
    ref_flat = hf_e2e("documents", flat)

    q, p = embedder.encode(README_DOCUMENTS, convert_to_numpy=False, return_projected=True)
    t_docs = embedder.last_device_seconds
    _gate("readme/contextual_documents", q, p, ref_docs, t_docs)
    qq, qp = embedder.encode_queries(README_QUERIES, convert_to_numpy=False, return_projected=True)
    _gate("readme/query", qq, qp, ref_q, embedder.last_device_seconds)
    fq, fp = embedder.encode(flat, convert_to_numpy=False, return_projected=True)
    _gate("readme/non_contextual", fq, fp, ref_flat, embedder.last_device_seconds)
    assert [r.shape for r in embedder.encode(README_DOCUMENTS)] == [(3, 1024), (2, 1024)]

    # normalize_embeddings=True on device vs HF's F.normalize of its int8 output
    tt_docs_n = embedder.encode(README_DOCUMENTS, normalize_embeddings=True, convert_to_numpy=False)
    tt_q_n = embedder.encode_queries(README_QUERIES, normalize_embeddings=True, convert_to_numpy=False)
    tt_flat_n = embedder.encode(flat, normalize_embeddings=True, convert_to_numpy=False)
    hf_docs_n, hf_q_n, hf_flat_n = normalized(ref_docs["int8"]), normalized(ref_q["int8"]), normalized(ref_flat["int8"])
    for a, b in zip(tt_docs_n + tt_q_n + tt_flat_n, hf_docs_n + hf_q_n + hf_flat_n):
        assert (a - b).abs().max().item() < 0.02  # int8 values differ by at most a few units
        assert torch.allclose(a.norm(dim=-1), torch.ones(a.shape[0]), atol=1e-5)

    from loguru import logger

    for label, tt_rows, hf_rows in (
        ("contextual", tt_docs_n, hf_docs_n),
        ("non_contextual", [torch.cat(tt_flat_n)], [torch.cat(hf_flat_n)]),
    ):
        tt_s = torch.cat(tt_rows) @ tt_q_n[0][0]
        hf_s = torch.cat(hf_rows) @ hf_q_n[0][0]
        logger.info(
            f"E2E readme/{label} scores TT={[round(x, 4) for x in tt_s.tolist()]} "
            f"HF={[round(x, 4) for x in hf_s.tolist()]} ranking TT={ranking(tt_s).tolist()} HF={ranking(hf_s).tolist()}"
        )
        assert torch.equal(ranking(tt_s), ranking(hf_s))
        assert (tt_s - hf_s).abs().max().item() < 5e-3
    # the model card's per-document score (chunk_embeddings[0] @ query_embeddings[0][0])
    assert torch.equal(ranking(tt_docs_n[0] @ tt_q_n[0][0]), ranking(hf_docs_n[0] @ hf_q_n[0][0]))


def test_model_padded_batch(embedder, hf_e2e):
    """Two contextual documents of different lengths (1139 / 92 tokens) in one right-padded batch."""
    docs = padded_documents()
    ref = hf_e2e("documents", docs)
    q, p = embedder.encode(docs, batch_size=2, convert_to_numpy=False, return_projected=True)
    _gate("padded_batch2", q, p, ref, embedder.last_device_seconds, f"chunks={[len(d) for d in docs]}")


@pytest.mark.parametrize("set_name", list(IMAGE_SETS))
def test_model_images(set_name, embedder, hf_e2e):
    images = [load_test_image(n) for n in IMAGE_SETS[set_name]]
    bs = len(images)
    ref = hf_e2e("images", images, batch_size=bs)
    q, p = embedder.encode_images(images, batch_size=bs, convert_to_numpy=False, return_projected=True)
    m = _gate(f"images/{set_name}", q, p, ref, embedder.last_device_seconds, f"bands={[r.shape[0] for r in q]}")
    if set_name == "max_pixels":
        assert q[0].shape[0] == 8
    assert m["vectors"] == sum(r.shape[0] for r in ref["int8"])


def test_model_cross_modal(embedder, hf_e2e):
    """Text queries ranked against the row bands of 5 images (cosine of int8 vectors). Per query:
    page ranking (max band score per page) identical to HF, top band identical to HF, and every band
    pair TT orders differently from HF has an HF score gap <= BAND_TIE_GAP."""
    from loguru import logger

    images = [load_test_image(n) for n in CROSS_MODAL_IMAGES]
    ref_img = hf_e2e("images", images)
    ref_q = hf_e2e("queries", CROSS_MODAL_QUERIES)
    tq, tp = embedder.encode_images(images, convert_to_numpy=False, return_projected=True)
    _gate("cross_modal/images", tq, tp, ref_img, embedder.last_device_seconds)
    qq, qp = embedder.encode_queries(CROSS_MODAL_QUERIES, convert_to_numpy=False, return_projected=True)
    _gate("cross_modal/queries", qq, qp, ref_q, embedder.last_device_seconds)

    owner = torch.cat([torch.full((r.shape[0],), i) for i, r in enumerate(tq)])
    tt_s = torch.stack([x[0] for x in normalized(qq)]) @ torch.cat(normalized(tq)).T
    hf_s = torch.stack([x[0] for x in normalized(ref_q["int8"])]) @ torch.cat(normalized(ref_img["int8"])).T
    tt_page = torch.stack([tt_s[:, owner == i].max(dim=1).values for i in range(len(images))], dim=1)
    hf_page = torch.stack([hf_s[:, owner == i].max(dim=1).values for i in range(len(images))], dim=1)
    for k, query in enumerate(CROSS_MODAL_QUERIES):
        logger.info(
            f"E2E cross_modal query={query[0]!r}: page ranking TT={[CROSS_MODAL_IMAGES[i] for i in ranking(tt_page[k])]} "
            f"HF={[CROSS_MODAL_IMAGES[i] for i in ranking(hf_page[k])]} top band TT={int(ranking(tt_s[k])[0])} "
            f"HF={int(ranking(hf_s[k])[0])} max |score diff|={(tt_s[k] - hf_s[k]).abs().max():.4f}"
        )
    # Full band order: count band pairs ordered differently from HF and the largest HF score gap
    # among them (near-tie pairs within the model error can swap; gated by BAND_TIE_GAP below).
    dt = tt_s[:, :, None] - tt_s[:, None, :]
    dh = hf_s[:, :, None] - hf_s[:, None, :]
    discordant = (dt * dh < 0) | ((dt == 0) != (dh == 0))
    n_pairs = len(owner) * (len(owner) - 1) // 2 * len(qq)
    n_disc = int(discordant.sum()) // 2
    max_gap = dh.abs()[discordant].max().item() if n_disc else 0.0
    logger.info(
        f"E2E cross_modal band ranking: identical={torch.equal(ranking(tt_s), ranking(hf_s))} "
        f"discordant_pairs={n_disc}/{n_pairs} max_hf_gap_of_discordant={max_gap:.5f} "
        f"max_abs_score_diff={(tt_s - hf_s).abs().max():.5f}"
    )
    # same count on the unquantized projected vectors (separates model error from int8 rounding)
    tf = torch.stack([x[0] for x in normalized(qp)]) @ torch.cat(normalized(tp)).T
    hf_f = torch.stack([x[0] for x in normalized(ref_q["projected"])]) @ torch.cat(normalized(ref_img["projected"])).T
    dtf, dhf = tf[:, :, None] - tf[:, None, :], hf_f[:, :, None] - hf_f[:, None, :]
    disc_f = int((dtf * dhf < 0).sum()) // 2
    logger.info(
        f"E2E cross_modal band ranking (projected float): identical={torch.equal(ranking(tf), ranking(hf_f))} "
        f"discordant_pairs={disc_f}/{n_pairs} max_abs_score_diff={(tf - hf_f).abs().max():.5f}"
    )
    assert torch.equal(ranking(tt_page), ranking(hf_page)), "page ranking differs from HF"
    assert torch.equal(ranking(tt_s)[:, 0], ranking(hf_s)[:, 0]), "top band differs from HF"
    assert max_gap <= BAND_TIE_GAP, (
        f"band pair ordered differently from HF with HF score gap {max_gap:.5f} > {BAND_TIE_GAP} "
        f"({n_disc} discordant pairs)"
    )


def test_model_determinism(embedder):
    """Same inputs twice -> bit-identical int8 and projected vectors (text and image paths)."""
    a = embedder.encode(README_DOCUMENTS, convert_to_numpy=False, return_projected=True)
    b = embedder.encode(README_DOCUMENTS, convert_to_numpy=False, return_projected=True)
    img = [load_test_image("page_800x1100")]
    c = embedder.encode_images(img, convert_to_numpy=False, return_projected=True)
    d = embedder.encode_images(img, convert_to_numpy=False, return_projected=True)
    for x, y in ((a, b), (c, d)):
        for rx, ry in zip(x[0] + x[1], y[0] + y[1]):
            assert torch.equal(rx, ry)


def test_image_merge_plan_matches_masked_scatter(embedder):
    """plan_image_merge applied on host reproduces HF's inputs_embeds.masked_scatter(image_mask,
    image_embeds) for a real 2-image batch (different image sizes, right padding)."""
    from models.demos.pplx_embed_v2_context.tt.model import plan_image_merge

    feats = embedder.inputs.prepare_images([load_test_image(n) for n in IMAGE_SETS["batch2"]])
    model = embedder.model
    inputs = model.prepare(feats, "image")
    ids = feats["input_ids"]
    batch, seq_len = ids.shape
    s_pad = inputs.text.s_pad
    segs = inputs.vision.segments
    n_img = sum(s.n // 4 for s in segs)
    merged_rows = sum(s.s_pad // 4 for s in segs)
    feats_dev = torch.randn(merged_rows, 8)  # stands in for the merged vision rows (padding rows included)
    image_embeds = torch.cat([feats_dev[s.offset // 4 : s.offset // 4 + s.n // 4] for s in segs])
    assert image_embeds.shape[0] == n_img == int((ids == model.image_token_id).sum())
    text = torch.randn(batch, s_pad, 8)
    mask = torch.zeros(batch, s_pad, dtype=torch.bool)
    mask[:, :seq_len] = ids == model.image_token_id
    ref = text.masked_scatter(mask[..., None], image_embeds)
    image_rows = [(s.offset // 4, s.n // 4) for s in segs]
    pieces = plan_image_merge(ids, inputs.text.seq_lens, s_pad, model.image_token_id, image_rows)
    flat = text.reshape(batch * s_pad, 8)
    out = torch.cat([(flat if p.source == "text" else feats_dev)[p.src : p.src + p.length] for p in pieces])
    assert torch.equal(out.reshape(batch, s_pad, 8), ref)
    inputs.deallocate()


def test_half_step_rope_matches_hf(embedder, pplx_device):
    """Device cos/sin from the half-step tables at the image path's 3D positions (integer grid
    positions plus half-integer separator positions) vs HF Qwen3_5TextRotaryEmbedding (fp32)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    feats = embedder.inputs.prepare_images([load_test_image("page_800x1100")])
    pos = feats["position_ids"].float()  # [3, 1, L]
    assert bool((pos != pos.round()).any())  # separator positions are half-integers
    hf_rope = Qwen3_5TextRotaryEmbedding(embedder.inputs.config.text_config)
    hf_cos, hf_sin = hf_rope(torch.zeros(1, dtype=torch.float32), pos)
    n = pos.shape[-1]
    rows = torch.zeros(3, (n + 31) // 32 * 32, dtype=torch.int32)
    rows[:, :n] = (pos[:, 0] * 2).round().to(torch.int32)
    idx = ttnn.from_torch(rows, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=pplx_device)
    cos, sin = embedder.model.rope(idx)
    if cos.shape[-1] != hf_cos.shape[-1]:  # head_dim-wide permuted tables (fused attention path) -> HF layout
        from models.demos.pplx_embed_v2_context.tt.rope import narrow_cos_sin

        cos, sin = narrow_cos_sin(cos, sin, hf_cos.shape[-1])
    tt_cos = ttnn.to_torch(cos).float().reshape(rows.shape[1], -1)[:n]
    tt_sin = ttnn.to_torch(sin).float().reshape(rows.shape[1], -1)[:n]
    # bf16 tables: |error| <= 2^-9 relative
    assert (tt_cos - hf_cos[0]).abs().max().item() < 4e-3
    assert (tt_sin - hf_sin[0]).abs().max().item() < 4e-3


class _TorchCallRecorder(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls.append(getattr(func, "__name__", str(func)))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("task", ["document", "image"])
def test_model_fallback_audit(task, embedder, monkeypatch):
    """PplxContextualModelTT.forward (vision tower, image merge, text stack, pooling, projection,
    quantization, normalization) runs no torch function and no host<->device conversion; inputs are
    prepared before and read back after. Document: padded batch of 2 (key bias, GDN token mask);
    image: 2-image batch (multi-image merge)."""
    from loguru import logger

    model = embedder.model
    if task == "document":
        feats = embedder.inputs.prepare_inputs(padded_documents(), "document")
    else:
        feats = embedder.inputs.prepare_images([load_test_image(n) for n in IMAGE_SETS["batch2"]])
    inputs = model.prepare(feats, task)
    ttnn.deallocate(model(inputs, normalize=True))  # warm-up (program compile)

    host_calls = []

    def spy(name, fn):
        def wrapped(*a, **k):
            host_calls.append(name)
            return fn(*a, **k)

        return wrapped

    for name in ("from_torch", "to_torch", "as_tensor"):
        monkeypatch.setattr(ttnn, name, spy(name, getattr(ttnn, name)))
    monkeypatch.setattr(ttnn.Tensor, "cpu", spy("Tensor.cpu", ttnn.Tensor.cpu))
    monkeypatch.setattr(ttnn.Tensor, "to_torch", spy("Tensor.to_torch", ttnn.Tensor.to_torch))
    rec = _TorchCallRecorder()
    with rec:
        out, proj = model(inputs, normalize=True, return_projected=True)
    monkeypatch.undo()
    logger.info(f"E2E fallback_audit/{task}: torch_calls={len(rec.calls)} host_conversions={len(host_calls)}")
    assert not rec.calls, f"torch calls inside forward: {sorted(set(rec.calls))}"
    assert not host_calls, f"host conversions inside forward: {host_calls}"
    rows = model.to_torch(out, inputs)
    assert all(torch.allclose(r.norm(dim=-1), torch.ones(r.shape[0]), atol=1e-5) for r in rows)
    ttnn.deallocate(out)
    ttnn.deallocate(proj)
    inputs.deallocate()
