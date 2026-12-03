# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Long contextual documents end to end vs HF fp32 `encode` (one document per length).

Each document (reference/hf_e2e_reference.long_document) has many chunks cycling through 16 to 3000
tokens, so short chunks (16-64 tokens) are spread over the whole length (8192: 14 chunks,
32768: 52, 131072: 200, 262144: 404; token counts 8178 / 32754 / 131058 / 262130).
Gates: min over chunks of the projected-float cosine >= 0.99 and of the int8 cosine >= 0.99; the worst
chunk's index, token span and length are logged with the int8 agreement and runtimes.

Default run: 8192. PPLX_LONG_CONTEXT=1 adds 32768, 131072 and 262144. HF fp32 CPU references are
cached (first run: about 11 s, 68 s, 13 min, 46 min; host RSS about 33 GB at 262144); precompute
them with `python -m models.demos.pplx_embed_v2_context.reference.hf_e2e_reference 8192 32768 131072 262144`.
"""

import os

import pytest

from models.demos.pplx_embed_v2_context.reference.hf_e2e_reference import cached_hf, long_document
from models.demos.pplx_embed_v2_context.tests.e2e_common import COS_BAR, check_shapes, e2e_metrics, log_metrics

LONG = os.environ.get("PPLX_LONG_CONTEXT", "0") == "1"
needs_long = pytest.mark.skipif(not LONG, reason="set PPLX_LONG_CONTEXT=1 for documents >= 32768 tokens")

TARGETS = [8192] + [pytest.param(n, marks=needs_long) for n in (32768, 131072, 262144)]


@pytest.fixture(scope="module")
def embedder(pplx_device):
    from models.demos.pplx_embed_v2_context.demo.embedding_model import TtPplxContextualEmbedder

    return TtPplxContextualEmbedder(pplx_device, with_vision=False)


@pytest.mark.timeout(4 * 3600)
@pytest.mark.parametrize("target", TARGETS)
def test_model_long_document(target, embedder, hf_model_fn, pplx_device):
    import ttnn

    doc = long_document(target)
    ref = cached_hf(hf_model_fn, "documents", [doc])
    peak = [0]
    dealloc = ttnn.deallocate

    def sampling_dealloc(t, *a, **k):  # peak allocated DRAM, sampled before every deallocation
        v = ttnn.get_memory_view(pplx_device, ttnn.BufferType.DRAM)
        peak[0] = max(peak[0], v.total_bytes_allocated_per_bank * v.num_banks)
        return dealloc(t, *a, **k)

    ttnn.deallocate = sampling_dealloc
    try:
        q, p = embedder.encode([doc], convert_to_numpy=False, return_projected=True)
    finally:
        ttnn.deallocate = dealloc
    check_shapes(q, ref)
    m = e2e_metrics(q, p, ref)
    spans = embedder.inputs.prepare_inputs([doc], "document")["chunk_token_spans"][0]
    w = m["worst_vector"]
    a, b = (int(x) for x in spans[w])
    cos = m["cos_float"]
    below = [(i, round(cos[i].item(), 4), int(spans[i, 0])) for i in range(len(cos)) if cos[i] < COS_BAR]
    log_metrics(
        f"long_document/{target}",
        m,
        embedder.last_device_seconds,
        f"chunks={len(doc)} tokens={int(spans.max())} worst_chunk_span=[{a}, {b}) len={b - a} "
        f"peak_dram_sampled_GiB={peak[0] / 2**30:.2f} below_bar={below}",
    )
    assert m["min_cos_float"] >= COS_BAR, f"chunks below {COS_BAR} (index, cos, start token): {below}"
    assert m["min_cos_int8"] >= COS_BAR
