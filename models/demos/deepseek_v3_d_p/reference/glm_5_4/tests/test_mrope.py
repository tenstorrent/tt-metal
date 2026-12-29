# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline GLM-5.4 contracts and optional live Transformers comparisons."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.utils import apply_rotary_emb
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import PAIR_AXES, MediaSpan, frequencies, position_ids
from models.demos.deepseek_v3_d_p.reference.glm_5_4.tests.helpers import MULTI_MEDIA, tiny_stack_inputs

CASES = {
    "text": (24, []),
    "rect": (24, [MediaSpan(10, 16, 2, 3)]),
    "multi": MULTI_MEDIA,
    "wide": (24, [MediaSpan(4, 16, 2, 6)]),
    "tall": (24, [MediaSpan(4, 16, 3, 4)]),
    "split": (5137, [MediaSpan(5119, 5131, 3, 4)]),
}
TRANSFORMERS_SRC = os.getenv("GLM54_TRANSFORMERS_SRC")
REVISION = "253bd4a79290501c0b8872347e2ce5a15a237566"


@pytest.fixture(scope="module")
def upstream(tmp_path_factory):
    """Point GLM54_TRANSFORMERS_SRC at src/ and GLM54_TRANSFORMERS_PYTHON at its Python >=3.11."""
    source = Path(TRANSFORMERS_SRC).resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    assert revision == REVISION
    subprocess.run(["git", "-C", source, "diff", "--exit-code", "HEAD", "--", "transformers"], check=True)
    print(f"GLM loop oracle {source} at {revision}")
    prompts = {name: (n, [(g.start, g.end, g.height, g.width) for g in grids]) for name, (n, grids) in CASES.items()}
    output = tmp_path_factory.mktemp("glm54") / "live.pt"
    python = os.getenv("GLM54_TRANSFORMERS_PYTHON", sys.executable)
    subprocess.run(
        [python, "-I", Path(__file__).with_name("upstream_mrope.py"), source, output],
        input=json.dumps(prompts),
        text=True,
        check=True,
    )
    return torch.load(output, weights_only=True)


@pytest.mark.skipif(not TRANSFORMERS_SRC, reason="set GLM54_TRANSFORMERS_SRC to the pinned Transformers src/")
@pytest.mark.parametrize("name", CASES)
def test_live_transformers(name, upstream):
    expected, shift, cos, sin, q, k, mla, index = upstream[name]
    ids, delta = position_ids(*CASES[name])
    assert torch.equal(ids[:, None], expected)
    assert delta == shift.item()
    phases = frequencies(ids)
    for actual, table in ((phases.real, cos), (phases.imag, sin)):
        torch.testing.assert_close(actual.repeat(1, 2), table[0], atol=2e-7, rtol=0)
    for x, m, i in zip((q, k), mla, index):
        y = apply_rotary_emb(x, phases, interleaved=True)
        grouped = torch.cat((y[..., ::2], y[..., 1::2]), dim=-1)
        torch.testing.assert_close(grouped.transpose(1, 2), m, atol=1e-6, rtol=0)
        torch.testing.assert_close(grouped, i, atol=1e-6, rtol=0)


def test_split_positions_and_delta():
    ids, delta = position_ids(*CASES["split"])
    assert ids[:, [5118, 5119, 5120, 5130, 5131]].T.tolist() == [
        [5118, 5118, 5118],
        [5119, 5119, 5119],
        [5119, 5119, 5120],
        [5119, 5121, 5122],
        [5123, 5123, 5123],
    ]
    assert delta == -8
    multi, shift = position_ids(*CASES["multi"])
    assert shift == -11
    assert multi[:, [11, 12, 15, 26, 27]].T.tolist() == [[6, 7, 8], [9, 9, 9], [12, 12, 12], [12, 14, 15], [16, 16, 16]]
    text, shift = position_ids(*CASES["text"])
    assert shift == 0 and torch.equal(text, torch.arange(24).expand(3, -1))


def test_post_media_text_and_shape_sensitivity():
    ids, delta = position_ids(*CASES["rect"])
    assert ids[:, 15].tolist() == [10, 11, 12]
    assert ids[:, 16].tolist() == [13, 13, 13] and delta == -3
    a, wide = position_ids(*CASES["wide"])
    b, tall = position_ids(*CASES["tall"])
    assert (wide, tall) == (-6, -8)
    assert a[:, [9, 15, 16]].T.tolist() == [[4, 4, 9], [4, 5, 9], [10, 10, 10]]
    assert b[:, [9, 15, 16]].T.tolist() == [[4, 5, 5], [4, 6, 7], [8, 8, 8]]
    assert not torch.equal(frequencies(a)[4:16], frequencies(b)[4:16])


@pytest.mark.parametrize(
    "media",
    [
        [MediaSpan(1, 7, 0, 6)],
        [MediaSpan(1, 7, 2, 4)],
        [MediaSpan(1, 7, 2, 3), MediaSpan(6, 10, 2, 2)],
        [MediaSpan(2, 14, 3, 4)],
    ],
)
def test_invalid_grid_or_span(media, expect_error):
    with expect_error(ValueError, "Media spans|Invalid merged media grid"):
        position_ids(12, media)


def _pair_angles():
    # Literal pair order, independent of both table builders.
    axes = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 1, 1, 2, 1, 1, 2, 2, 2]
    assert PAIR_AXES.tolist() == axes
    ids, _ = position_ids(*CASES["multi"])
    return ids[axes].T.float() * (1 / torch.pow(8_000_000.0, torch.arange(0, 64, 2).float() / 64))


@pytest.mark.parametrize("bad", [torch.empty(31, 32, dtype=torch.complex64), torch.empty(32, 32)])
def test_invalid_frequencies(bad, expect_error):
    seq_len = 32
    cfg, layers, _, _ = tiny_stack_inputs(seq_len, mrope=True)
    with expect_error(ValueError, "rotary_freqs must be complex64 with shape"):
        SparseMLAReference(cfg, layers[1]["mla_weights"], seq_len=seq_len, rotary_freqs=bad)


def test_sparse_loop_text_identity_and_media_positions():
    seq_len, chunk_size = MULTI_MEDIA[0], 8
    args = tiny_stack_inputs(seq_len, mrope=True)
    original = glm54_stack_reference(*args, chunk_size=chunk_size)
    text = glm54_stack_reference(*args, rotary_freqs=frequencies(position_ids(seq_len, [])[0]), chunk_size=chunk_size)
    assert torch.equal(original.output, text.output)
    for name, expected in original.checkpoints.items():
        assert torch.equal(expected, text.checkpoints[name]), name

    phases = frequencies(position_ids(*CASES["multi"])[0])
    actual = glm54_stack_reference(*args, rotary_freqs=phases, chunk_size=chunk_size)
    a, b = actual.checkpoints, original.checkpoints
    assert torch.equal(a["L1.pass1.topk"], a["L2.pass1.topk"])
    assert not torch.equal(a["L1.pass1.topk"].sort(-1).values, b["L1.pass1.topk"].sort(-1).values)
    for name in ["L1.pass1.kvpe", "L1.pass2.kvpe"]:
        assert torch.equal(a[name][:6], b[name][:6])
        assert not torch.equal(a[name][7:], b[name][7:])
    assert torch.isfinite(actual.output).all()


@torch.no_grad()
def test_projected_mla_and_sparse_indexer_against_pair_angles():
    cfg, layers, _, x = tiny_stack_inputs(MULTI_MEDIA[0], mrope=True)
    seq_len, rope_dim, chunk_size = x.shape[1], cfg.qk_rope_head_dim, 8
    num_rotary_pairs = rope_dim // 2
    phases = frequencies(position_ids(*CASES["multi"])[0])
    ref = SparseMLAReference(cfg, layers[1]["mla_weights"], seq_len=seq_len, rotary_freqs=phases)
    mla, idx = ref._mla, ref._mla.indexer

    angles = _pair_angles()

    def rotate(a):
        c = angles.cos().view(1, seq_len, 1, num_rotary_pairs)
        s = angles.sin().view(1, seq_len, 1, num_rotary_pairs)
        u, v = a.float()[..., ::2], a.float()[..., 1::2]
        return torch.stack((u * c - v * s, u * s + v * c), dim=-1).flatten(-2)

    qr = mla.q_norm(mla.wq_a(x))
    mq = mla.wq_b(qr).view(1, seq_len, mla.n_heads, -1)
    mk = mla.wkv_a(x).unsqueeze(2)
    mq, mk = rotate(mq[..., -rope_dim:]), rotate(mk[..., -rope_dim:])
    iq = idx.wq_b(qr).view(1, seq_len, idx.n_heads, idx.head_dim)
    ik = idx.k_norm(idx.wk(x)).unsqueeze(2)
    iq = torch.cat((rotate(iq[..., :rope_dim]).to(iq.dtype), iq[..., rope_dim:]), dim=-1)
    ik = torch.cat((rotate(ik[..., :rope_dim]).to(ik.dtype), ik[..., rope_dim:]), dim=-1).squeeze(2)
    scores = torch.einsum("bshd,btd->bsht", iq.float(), ik.float()).relu()
    scales = idx.weights_proj(x.float()) * idx.n_heads**-0.5 * idx.head_dim**-0.5
    scores = (scores * scales.unsqueeze(-1)).sum(dim=2)
    scores.masked_fill_(torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1), -torch.inf)
    for start in range(0, seq_len, chunk_size):
        end = start + chunk_size
        chunk = x[:, start:end]
        ref.forward(chunk, actual_start=start)
        q, kv = ref.absorbed_query_and_kvpe(chunk, actual_start=start)
        # Compare to unrounded FP32. Adjacent BF16 results can straddle a
        # rounding midpoint between torch.polar and separate sin/cos evaluations.
        tol = dict(rtol=torch.finfo(torch.bfloat16).eps / 2, atol=1e-6)
        torch.testing.assert_close(q.transpose(1, 2)[..., -rope_dim:].float(), mq[:, start:end], **tol)
        torch.testing.assert_close(kv[:, -rope_dim:].float(), mk[0, start:end, 0], **tol)
        assert torch.equal(kv, ref.kvpe_cache[0, 0, start:end])
        assert torch.equal(ref.index_cache, ik[:, :end])
        expected = scores[:, start:end, :end]
        torch.testing.assert_close(ref.indexer_logits, expected, atol=1e-6, rtol=1e-5)
        keep = expected.topk(cfg.index_topk, dim=-1).indices
        assert torch.equal(ref.indexer_topk.sort(-1).values, keep.sort(-1).values)
