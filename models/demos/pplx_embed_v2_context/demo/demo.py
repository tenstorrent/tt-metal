# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""pplx-embed-v2-context-0.6b demo on one Blackhole P150a.

1. The HF model card example: two documents encoded in contextual mode (3 + 2 chunks), one query,
   and the same chunks in non-contextual mode; prints chunk scores.
2. Image retrieval: five images (photos, a handwriting crop, a rendered document page) encoded as
   row bands with encode_images; text queries scored against each page (max band score).
3. Optional (PPLX_LONG_CONTEXT=1): one contextual document of 32768 tokens with 52 chunks.

    python models/demos/pplx_embed_v2_context/demo/demo.py          # TT only
    python models/demos/pplx_embed_v2_context/demo/demo.py --hf     # + HF fp32 CPU scores side by side
    pytest models/demos/pplx_embed_v2_context/demo/demo.py          # TT only, as a test

With --hf the HF reference runs on CPU in fp32 (results memoized under PPLX_REF_CACHE_DIR, see
reference/hf_e2e_reference.py).
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.demos.pplx_embed_v2_context.demo.embedding_model import TtPplxContextualEmbedder
from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import (
    CROSS_MODAL_IMAGES,
    CROSS_MODAL_QUERIES,
    README_DOCUMENTS,
    README_QUERIES,
)
from models.demos.pplx_embed_v2_context.reference.hf_vision_reference import load_test_image

DEVICE_PARAMS = {"l1_small_size": 0, "trace_region_size": 0, "num_command_queues": 1}


def _hf_runner(enabled: bool):
    if not enabled:
        return None
    from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import cached_hf
    from models.demos.pplx_embed_v2_context.reference.hf_reference import load_reference_model

    holder = {}

    def model():
        if "m" not in holder:
            holder["m"] = load_reference_model()
        return holder["m"]

    def run(kind, payload, batch_size=None):
        return [torch.as_tensor(v) for v in cached_hf(model, kind, payload, batch_size)["int8"]]

    return run


def _norm(rows):
    return [F.normalize(torch.as_tensor(r).float(), p=2, dim=-1) for r in rows]


def _fmt(xs):
    return "[" + ", ".join(f"{x:.4f}" for x in xs) + "]"


def readme_example(embedder: TtPplxContextualEmbedder, hf) -> dict:
    t0 = time.perf_counter()
    chunks = embedder.encode(README_DOCUMENTS, normalize_embeddings=True)
    queries = embedder.encode_queries(README_QUERIES, normalize_embeddings=True)
    flat_docs = [[c] for doc in README_DOCUMENTS for c in doc]
    flat = embedder.encode(flat_docs, normalize_embeddings=True)
    tt_seconds = time.perf_counter() - t0
    q = torch.as_tensor(queries[0][0])
    tt_ctx = torch.cat([torch.as_tensor(c) for c in chunks]) @ q
    tt_flat = torch.cat([torch.as_tensor(c) for c in flat]) @ q
    print(f"\nQuery: {README_QUERIES[0][0]!r}   (TT wall {tt_seconds:.2f} s incl. host prep)")
    print(f"chunk_embeddings shapes: {[c.shape for c in chunks]}")
    result = {"tt_contextual": tt_ctx, "tt_non_contextual": tt_flat}
    if hf is not None:
        hq = _norm(hf("queries", README_QUERIES))[0][0]
        result["hf_contextual"] = torch.cat(_norm(hf("documents", README_DOCUMENTS))) @ hq
        result["hf_non_contextual"] = torch.cat(_norm(hf("documents", flat_docs))) @ hq
    texts = [c for doc in README_DOCUMENTS for c in doc]
    for k, text in enumerate(texts):
        line = f"  ctx TT {tt_ctx[k]:.4f}  non-ctx TT {tt_flat[k]:.4f}"
        if hf is not None:
            line += f"  | ctx HF {result['hf_contextual'][k]:.4f}  non-ctx HF {result['hf_non_contextual'][k]:.4f}"
        print(f"{line}  {text}")
    best = int(tt_ctx.argmax())
    print(f"best contextual chunk (TT): {texts[best]!r}")
    return result


def image_retrieval(embedder: TtPplxContextualEmbedder, hf) -> dict:
    images = [load_test_image(n) for n in CROSS_MODAL_IMAGES]
    t0 = time.perf_counter()
    bands = embedder.encode_images(images, normalize_embeddings=True)
    queries = embedder.encode_queries(CROSS_MODAL_QUERIES, normalize_embeddings=True)
    tt_seconds = time.perf_counter() - t0
    q = torch.stack([torch.as_tensor(x[0]) for x in queries])
    tt_page = torch.stack([(q @ torch.as_tensor(b).T).max(dim=1).values for b in bands], dim=1)
    result = {"tt_page_scores": tt_page}
    if hf is not None:
        hq = torch.stack([x[0] for x in _norm(hf("queries", CROSS_MODAL_QUERIES))])
        hb = _norm(hf("images", images))
        result["hf_page_scores"] = torch.stack([(hq @ b.T).max(dim=1).values for b in hb], dim=1)
    print(f"\nImage retrieval: page score = max band cosine   (TT wall {tt_seconds:.2f} s incl. host prep)")
    print(f"bands per image: {dict(zip(CROSS_MODAL_IMAGES, [b.shape[0] for b in bands]))}")
    print(f"images: {CROSS_MODAL_IMAGES}")
    for k, query in enumerate(CROSS_MODAL_QUERIES):
        line = f"  TT {_fmt(tt_page[k].tolist())} -> {CROSS_MODAL_IMAGES[int(tt_page[k].argmax())]}"
        if hf is not None:
            hp = result["hf_page_scores"][k]
            line += f"\n  HF {_fmt(hp.tolist())} -> {CROSS_MODAL_IMAGES[int(hp.argmax())]}"
        print(f"{query[0]!r}\n{line}")
    return result


def long_document_example(embedder: TtPplxContextualEmbedder, hf) -> None:
    from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import long_document

    doc = long_document(32768)
    t0 = time.perf_counter()
    out = embedder.encode([doc], convert_to_numpy=False)
    seconds = time.perf_counter() - t0
    print(f"\nLong contextual document: {len(doc)} chunks, shape {tuple(out[0].shape)}, TT wall {seconds:.1f} s")
    if hf is not None:
        ref = hf("documents", [doc])[0]
        cos = F.cosine_similarity(out[0].double(), ref.double(), dim=-1)
        print(f"  int8 cosine TT vs HF per chunk: min {cos.min():.6f} mean {cos.mean():.6f}")


def run_demo(device, compare_hf: bool = False, long_context: bool = False) -> dict:
    embedder = TtPplxContextualEmbedder(device)
    hf = _hf_runner(compare_hf)
    out = {"readme": readme_example(embedder, hf), "images": image_retrieval(embedder, hf)}
    if long_context:
        long_document_example(embedder, hf)
    return out


def test_demo(pplx_device):
    out = run_demo(pplx_device, long_context=os.environ.get("PPLX_LONG_CONTEXT", "0") == "1")
    ctx = out["readme"]["tt_contextual"]
    assert int(ctx.argmax()) == 2  # "Scientific breakthroughs often start with a curious question."


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf", action="store_true", help="also run HF fp32 on CPU and print its scores")
    parser.add_argument("--device-id", type=int, default=0)
    args = parser.parse_args()
    device = ttnn.open_device(device_id=args.device_id, **DEVICE_PARAMS)
    try:
        run_demo(device, compare_hf=args.hf, long_context=os.environ.get("PPLX_LONG_CONTEXT", "0") == "1")
    finally:
        ttnn.close_device(device)
    logger.info("demo done")


if __name__ == "__main__":
    main()
