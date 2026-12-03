# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""HF fp32 end-to-end reference: the model's own `encode` / `encode_queries` / `encode_images`.

`run_hf(model, kind, payload, ...)` calls the public HF method and, through a wrapper around the
instance's `_pool`, also captures the unquantized projected float vectors that method computed
(`_pool` output: [B, chunks, 1024], fp32) in the same forward. Nothing in HF is modified: the wrapper
returns `_pool`'s output unchanged.

  int8      list (one per document / query / image) of [chunks, 1024] float32 integer values
            (HF's return value, normalize_embeddings=False)
  projected list of [chunks, 1024] float32: the vectors HF quantizes (round(tanh(x) * 127))
  seconds   wall time of the HF call (CPU, fp32)

End-to-end cases (shared by tests/pcc/test_model*.py and demo/demo.py):
  README_DOCUMENTS / README_QUERIES   the HF model card example (2 documents, 3 + 2 chunks; 1 query)
  padded_documents()                  2 documents of different lengths (right-padded batch)
  long_document(target_tokens)        one contextual document of about target_tokens tokens with
                                      many chunks, short ones (16-64 tokens) spread over the length
  image sets / CROSS_MODAL_QUERIES    real images (hf_vision_reference.TEST_IMAGES) and text queries

References are memoized under reference_cache_dir() (`e2e_<hash>.pt`), keyed by the payload, the
call arguments and `e2e_reference_code_hash()`.
"""

from __future__ import annotations

import hashlib
import inspect
import time

import torch

from models.demos.pplx_embed_v2_context.reference.hf_reference import (
    _corpus_text,
    load_reference_model,
    load_tokenizer,
    reference_cache_dir,
)
from models.demos.pplx_embed_v2_context.tt.config import HF_REVISION

README_DOCUMENTS = [
    [
        "Curiosity begins in childhood with endless questions about the world.",
        "As we grow, curiosity drives us to explore new ideas.",
        "Scientific breakthroughs often start with a curious question.",
    ],
    [
        "The curiosity rover explores Mars searching for ancient life.",
        "Each discovery on Mars sparks new questions about the universe.",
    ],
]
README_QUERIES = [["What drives scientific breakthroughs?"]]

# Text queries for the cross-modal check (ranked against the bands of CROSS_MODAL_IMAGES).
CROSS_MODAL_QUERIES = [
    ["A photo of a dog."],
    ["A cat."],
    ["Handwritten text on paper."],
    ["The digit seven."],
    ["Documentation about running an embedding model on Tenstorrent hardware."],
]
CROSS_MODAL_IMAGES = ["dog_512", "cat_640x480", "ocr_248x76", "min_pixels", "page_800x1100"]

# Chunk sizes in tokens, cycled through a long document: short (16-64) chunks every other chunk.
LONG_CHUNK_CYCLE = (16, 700, 32, 1500, 64, 300, 24, 3000, 48, 120, 2000, 40)


def _token_spans():
    """Corpus text and its tokens' character spans (offset mapping), computed once."""
    if not hasattr(_token_spans, "cache"):
        text = _corpus_text()
        enc = load_tokenizer()(text, add_special_tokens=False, split_special_tokens=True, return_offsets_mapping=True)
        _token_spans.cache = (text, enc["offset_mapping"])
    return _token_spans.cache


def chunks_from_corpus(sizes: list[int], start_token: int = 0) -> list[str]:
    """Consecutive corpus pieces of about sizes[i] tokens each (cut at token boundaries); the text
    between pieces is kept in the following piece, so the chunks tile the corpus without overlap."""
    text, offsets = _token_spans()
    n = len(offsets)
    out, t = [], start_token
    for size in sizes:
        if t + size > n:
            raise ValueError("corpus too short for the requested chunks")
        a = offsets[t][0]
        b = offsets[t + size - 1][1]
        piece = text[a:b]
        if not piece.strip():
            piece = text[a : offsets[min(n - 1, t + size + 8)][1]]
        out.append(piece)
        t += size
    return out


def long_document_sizes(target_tokens: int) -> list[int]:
    """Chunk sizes summing to target_tokens - 16 (room for the prefix, separators and tokenizer drift)."""
    budget = target_tokens - 16
    sizes, i = [], 0
    while True:
        s = LONG_CHUNK_CYCLE[i % len(LONG_CHUNK_CYCLE)]
        used = sum(sizes) + len(sizes)  # one separator token per boundary
        if used + s + 1 > budget:
            rest = budget - used - 1
            if rest >= 16:
                sizes.append(rest)
            break
        sizes.append(s)
        i += 1
    return sizes


def long_document(target_tokens: int, start_token: int = 1000) -> list[str]:
    return chunks_from_corpus(long_document_sizes(target_tokens), start_token)


def padded_documents() -> list[list[str]]:
    """Two documents of different lengths (about 1200 and 90 tokens) in one right-padded batch."""
    return [
        chunks_from_corpus([20, 400, 48, 600, 64], start_token=5000),
        chunks_from_corpus([40, 48], start_token=20000),
    ]


def e2e_reference_code_hash() -> str:
    import transformers

    parts = [HF_REVISION, transformers.__version__, torch.__version__]
    parts += [inspect.getsource(f) for f in (load_reference_model, run_hf)]
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]


def payload_fingerprint(kind: str, payload) -> str:
    h = hashlib.sha1(kind.encode())
    if kind == "images":
        for img in payload:
            h.update(img.tobytes() + repr(img.size).encode())
    else:
        h.update(repr(payload).encode())
    return h.hexdigest()[:16]


@torch.inference_mode()
def run_hf(model, kind: str, payload, batch_size: int | None = None, **image_kwargs) -> dict:
    """kind: "documents" (model.encode), "queries" (model.encode_queries), "images" (model.encode_images).
    Returns {"int8": [...], "projected": [...], "seconds": float} (see module docstring)."""
    captured = []
    original = model._pool

    def pool(features, task):
        out = original(features, task)
        captured.append((out.detach().clone(), features["chunk_mask"].detach().clone()))
        return out

    model._pool = pool
    try:
        t0 = time.perf_counter()
        if kind == "documents":
            int8 = model.encode(payload, batch_size=batch_size or 32)
        elif kind == "queries":
            int8 = model.encode_queries(payload, batch_size=batch_size or 32)
        elif kind == "images":
            int8 = model.encode_images(payload, batch_size=batch_size or 1, **image_kwargs)
        else:
            raise ValueError(kind)
        seconds = time.perf_counter() - t0
    finally:
        del model._pool
    projected = []
    for out, mask in captured:
        for row in range(out.shape[0]):
            projected.append(out[row][mask[row]].float())
    if kind != "images":  # encode keeps the first len(chunks) rows; chunk_mask marks the same rows
        assert [p.shape[0] for p in projected] == [len(d) for d in payload]
    int8 = [torch.as_tensor(v).float() for v in int8]
    assert [v.shape for v in int8] == [p.shape for p in projected]
    return {"int8": int8, "projected": projected, "seconds": seconds}


def cached_hf(model_fn, kind: str, payload, batch_size: int | None = None, **image_kwargs) -> dict:
    """run_hf memoized on disk. model_fn: zero-arg callable returning the HF model (cache miss only)."""
    key = "|".join(
        [
            e2e_reference_code_hash(),
            kind,
            payload_fingerprint(kind, payload),
            repr(batch_size),
            repr(sorted(image_kwargs.items())),
        ]
    )
    path = reference_cache_dir() / f"e2e_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    out = run_hf(model_fn(), kind, payload, batch_size, **image_kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


if __name__ == "__main__":
    # Precompute (cache) the HF references of the long contextual documents:
    #   python -m models.demos.pplx_embed_v2_context.reference.hf_e2e_reference 8192 32768 ...
    import sys

    from loguru import logger

    holder = {}

    def get_model():
        if "m" not in holder:
            holder["m"] = load_reference_model()
        return holder["m"]

    for arg in sys.argv[1:]:
        doc = long_document(int(arg))
        out = cached_hf(get_model, "documents", [doc])
        logger.info(f"HF long document target={arg}: {len(doc)} chunks, {out['seconds']:.1f} s")
