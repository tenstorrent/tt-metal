# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only (no device): top-p with top-k off on the verify sampler (tt/spec_top_p.py,
vllm-tt-plugin supports_spec_device_top_p).

* The certificate rule: where q - top_p >= CERT_EPS and no cut decision lies within CERT_EPS of 1 - top_p / q, the
  nucleus cut inside the top-32 at 1 - top_p / q (the float32 arithmetic of the certificate trace, mirrored on the
  host) keeps exactly the tokens of vLLM's full-vocabulary nucleus in (value descending, id ascending) order, ties at
  the cut included, with their probabilities; a row with a nucleus past the top-32 or an ambiguous cut fails.
* The host redo draws vLLM's distribution (chi-square over seeds) and repeats for a seed.
* The engine: a step with a certificate row draws it with top-k 32 and top-p 1 under the certificate trace, runs no
  device acceptance and drafter, and its read redoes a failed row from the step's logits (with exact logprobs).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tests.sampling_reference import chi_square_p, target_probs
from models.demos.blackhole.qwen36.tt import spec_engine
from models.demos.blackhole.qwen36.tt.spec_logprobs import exact_logprobs
from models.demos.blackhole.qwen36.tt.spec_sample import SAMPLER_TOP_K, sampling_plan, with_draws
from models.demos.blackhole.qwen36.tt.spec_top_p import (
    CERT_EPS,
    CertificateRows,
    ambiguous_cut,
    certificate_cut,
    certificate_rows,
    failed_rows,
    redo_draws,
    row_distribution,
    sampler_params,
)

P_MIN = 1e-4


def _logits(g, V, kind):
    scale = {"random": 2.5, "peaked": 1.5, "flat": 0.4, "tied": 2.0}[kind]
    x = torch.randn(V, generator=g) * scale
    if kind == "tied":
        x = torch.round(x / 0.5) * 0.5
    if kind == "peaked":
        idx = torch.randint(0, V, (5,), generator=g)
        x[idx] += torch.tensor([12.0, 10.0, 9.0, 8.0, 7.0])
    return x.to(torch.bfloat16).float()


def _certificate_distribution(x, T, p, M=SAMPLER_TOP_K):
    """The certificate trace's arithmetic on one row, float32: (ids [M] in (value desc, id asc) order, prob [M] float64
    over the kept prefix, q, fail (a nucleus past the top-32 or an ambiguous cut), the margin to the nearest cut
    decision)."""
    v = x.to(torch.float32)
    order = torch.sort(v, descending=True, stable=True).indices[:M]
    top = v[order]
    t = 1.0 / T
    e = torch.exp((top - top[0]) * t)
    full = torch.exp((v - top[0]) * t).sum()
    q, omp, fail = certificate_cut(e.sum(), full, torch.tensor(p))
    cum = (e / e.sum()).flip(0).cumsum(0).flip(0)
    drop = cum <= omp
    drop[0] = False
    prob = torch.where(~drop, torch.exp((top.double() - top[0].double()) * t), torch.zeros(M, dtype=torch.float64))
    fail = bool(fail) or bool(ambiguous_cut(cum, omp))
    return order, prob / prob.sum(), float(q), fail, float((cum[1:] - omp).abs().min())


def _nucleus(x, T, p):
    """vLLM's full-vocabulary nucleus in (value desc, id asc) order, dense [V] float64 (``row_distribution``)."""
    ids, prob = row_distribution(x, T, 0, p)
    return torch.zeros(x.numel(), dtype=torch.float64).index_put((ids,), prob)


@pytest.mark.parametrize("kind", ["random", "peaked", "flat", "tied"])
def test_a_passing_certificate_keeps_vllms_full_vocabulary_nucleus(kind):
    g = torch.Generator().manual_seed({"random": 1, "peaked": 2, "flat": 3, "tied": 4}[kind])
    V = 3000
    passed = failed = 0
    for _ in range(40):
        x = _logits(g, V, kind)
        for p in (0.5, 0.8, 0.9, 0.95, 0.99):
            for T in (0.3, 0.6, 1.0, 1.5):
                order, prob, q, fail, margin = _certificate_distribution(x, T, p)
                want = _nucleus(x, T, p)
                fits = float(want[order].sum()) > 1 - 1e-9
                if fail:
                    failed += 1
                    continue
                assert margin >= CERT_EPS, "a passing row's cut decisions are clear of the cut"
                passed += 1
                assert fits, f"{kind} T={T} p={p}: the certificate passed (q={q}) with a nucleus past the top-32"
                got = torch.zeros(V, dtype=torch.float64)
                got[order] = prob
                assert torch.allclose(got, want, atol=1e-6), f"{kind} T={T} p={p}: the device nucleus differs"
    if kind == "flat":
        assert failed > 0, "a flat row's nucleus reaches past the top-32"
    else:
        assert passed > 0


def test_a_tie_at_the_cut_keeps_vllms_mass_per_value():
    """Four equal logits over 248316 logits of -100 at top_p 0.4: the nucleus keeps two of the four. The certificate
    keeps the lowest ids (its tie order, value descending then id ascending); vLLM's host cut sorts equal values in an
    unspecified order and can keep other ids. Checked against vLLM itself: the kept logits and their probabilities are
    the same, which ids of the tie group stay may differ."""
    pytest.importorskip("vllm")
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    V, p = 248320, 0.4
    x = torch.full((V,), -100.0)
    x[:4] = 0.0
    order, prob, q, fail, margin = _certificate_distribution(x, 1.0, p)
    assert not fail and q == 1.0 and margin >= CERT_EPS
    kept = order[prob > 0]
    assert kept.tolist() == [0, 1], "the certificate keeps the lowest ids of the tie"
    upstream = apply_top_k_top_p_pytorch(x.reshape(1, V).clone(), None, torch.tensor([p]))[0]
    upstream_kept = upstream.isfinite().nonzero().reshape(-1)
    assert sorted(x[upstream_kept].tolist()) == sorted(x[kept].tolist()), "the same logits stay"
    want = upstream[upstream_kept].softmax(-1).sort().values.double()
    assert torch.allclose(prob[prob > 0].sort().values, want, atol=1e-6), "with the same probabilities"


def test_a_cut_within_cert_eps_fails_and_its_redo_keeps_vllms_nucleus():
    """A row whose float32 cut keeps one token more than vLLM: 8 logits over 4088 logits of -100, temperature 1, top_p
    on the cut. The certificate's arithmetic keeps ids 0, 3 and 7 with a cut decision 3e-8 from 1 - top_p / q; vLLM
    (float32, ascending cumulative sum) and float64 keep ids 0 and 3. The row fails, and its redo keeps 0 and 3."""
    pytest.importorskip("vllm")
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

    V, p = 4096, 0.6482435464859009
    x = torch.full((V,), -100.0)
    x[:8] = torch.tensor([1.984375, 0.80078125, 0.1845703125, 1.8671875, -1.359375, -0.498046875, -4.5625, 1.1484375])
    order, prob, q, fail, margin = _certificate_distribution(x, 1.0, p)
    assert sorted(order[prob > 0].tolist()) == [0, 3, 7] and margin < CERT_EPS, "the float32 cut is ambiguous"
    assert fail and q - p >= CERT_EPS, "it fails on the cut, not on q"
    upstream = apply_top_k_top_p_pytorch(x.reshape(1, V).clone(), None, torch.tensor([p]))
    assert upstream.isfinite().nonzero()[:, 1].tolist() == [0, 3]
    assert (_nucleus(x, 1.0, p) > 0).nonzero().reshape(-1).tolist() == [0, 3]


def test_certificate_rows_and_the_sampler_parameters_of_their_step():
    V = 1000
    params = SimpleNamespace(
        temperature=[1.0, 0.7, 0.0, 0.8, 0.9],
        top_k=[V, 20, 1, 0, V],
        top_p=[0.9, 0.9, 1.0, 0.95, 1.0],
        seed=[None, 3, None, 4, None],
    )
    cert = certificate_rows(params, 5, V)
    assert cert.rows == [True, False, False, True, False] and cert.top_p[0] == 0.9 and cert.temperature[3] == 0.8
    sp = sampler_params(params, cert)
    assert sp.top_k == [32, 20, 1, 32, V] and sp.top_p == [1.0, 0.9, 1.0, 1.0, 1.0]
    assert sp.temperature == [1.0, 0.7, 0.0, 1.0, 0.9] and sp.seed is params.seed
    plan = sampling_plan(sp, [10, 20, 30, 40, -1], 2)
    assert plan.sampled == [True] * 4 + [False] * 2 + [True] * 2 + [False] * 2
    assert certificate_rows(SimpleNamespace(temperature=[1.0], top_k=[20], top_p=[0.9], seed=[None]), 1, V) is None
    assert sampler_params(params, None) is params


def test_failed_rows_are_certificate_rows_below_the_margin():
    cert = CertificateRows(rows=[True, False], top_p=[0.9, 1.0], temperature=[1.0, 1.0])
    q = torch.tensor([0.95, 0.9 + CERT_EPS / 2, 0.5, 0.5])
    assert failed_rows(q, cert, 2).tolist() == [False, True, False, False]
    q = torch.tensor([float("nan"), 0.95, float("nan"), 0.5])
    assert failed_rows(q, cert, 2).tolist() == [True, False, False, False], "a non-finite q fails"


def test_a_redo_draws_vllms_distribution_and_repeats_for_a_seed():
    g = torch.Generator().manual_seed(9)
    V, T, N = 400, 2, 3000
    x = _logits(g, V, "flat").reshape(1, V).expand(2, V).contiguous()
    cert = CertificateRows(rows=[True], top_p=[0.9], temperature=[0.8])
    fail = torch.tensor([False, True])
    draws = [int(redo_draws(torch.zeros(1, T), x, fail, cert, [0, s], T)[0, 1]) for s in range(N)]
    assert chi_square_p(torch.bincount(torch.tensor(draws), minlength=V), target_probs(x[1], 0.8, 0, 0.9)) > P_MIN
    again = redo_draws(torch.tensor([[7, 8]]), x, fail, cert, [0, 123], T)
    assert int(again[0, 0]) == 7 and torch.equal(again, redo_draws(torch.tensor([[7, 8]]), x, fail, cert, [0, 123], T))
    ids, prob = row_distribution(x[1], 0.8, 0, 0.9)
    assert torch.allclose(torch.zeros(V, dtype=torch.float64).index_put((ids,), prob), target_probs(x[1], 0.8, 0, 0.9))


# ------------------------------------------------------------------------------ the engine


@pytest.fixture
def engine(monkeypatch):
    """MTPBlockEngine over a model whose deferred verify records its calls; the device reads are host tensors."""
    B, K, V = 2, 3, 64
    T = K + 1
    log = {}
    g = torch.Generator().manual_seed(5)
    full = torch.randn(B * T, V, generator=g) * 0.3  # flat rows: their nuclei reach past 32 tokens
    full[:T] = torch.randn(T, V, generator=g) * 4.0  # user 0: peaked rows
    model = SimpleNamespace(
        mtp=SimpleNamespace(attention=SimpleNamespace()),
        num_devices=8,
        mesh_device=MagicMock(**{"arch.return_value": ttnn.device.Arch.BLACKHOLE}),
        args=SimpleNamespace(vocab_size=V, max_batch_size=B, dim=64),
        layers=[SimpleNamespace(is_full_attention=False, attention=SimpleNamespace())],
        gdn_blocks=SimpleNamespace(verify_tokens=T, set_verify_blocks=lambda s: None),
        _fit_spec_page_table=lambda pt, nb: torch.as_tensor(pt).to(torch.int32),
        spec_feed_rows=lambda h: h,
        _vfy_rows_out="feed",
        _vfy_ids_out=torch.arange(32, dtype=torch.int64).reshape(1, 1, 1, 32),
        _vfy_sampler=SimpleNamespace(draws=torch.full((1, 1, 1, 32), 3, dtype=torch.int64)),
        _vfy_top_p=SimpleNamespace(q=torch.tensor([0.99] * T + [0.5] * T + [1.0] * (32 - 2 * T))),
        verify_logits_source=lambda bucket=None: (full, False),
    )

    def verify_enqueue(*args, **kw):
        log["enqueue"] = kw

    model.verify_enqueue = verify_enqueue
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda t: [t])
    monkeypatch.setattr(ttnn, "from_device", lambda t, blocking=True: t)
    monkeypatch.setattr(ttnn, "record_event", lambda mesh, cq_id: None)
    monkeypatch.setattr(ttnn, "event_synchronize", lambda event: None)
    monkeypatch.setattr(ttnn, "to_torch", lambda t, **kw: t)
    eng = spec_engine.MTPBlockEngine(model, B, K)
    eng.captured, eng.nb, eng.block_size, eng._scratch_block = True, 128, 64, 10**6
    eng.sample_on_device = True
    eng._active |= {0, 1}
    return eng, log, full


def test_a_failed_certificate_row_is_drawn_again_from_the_steps_logits(engine):
    eng, log, full = engine
    T, V = eng.T, full.shape[1]
    params = SimpleNamespace(temperature=[0.9, 1.0], top_k=[V, V], top_p=[0.9, 0.8], seed=[11, None])
    counts = dict(spec_engine._CERTIFICATE_COUNTS)
    res = eng.decode_forward(
        torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32),
        torch.tensor([[10 + j for j in range(T)], [20 + j for j in range(T)]]),
        num_valid_drafts=torch.tensor([3, 3], dtype=torch.int32),
        accepted_counts=torch.ones(2, dtype=torch.int32),
        page_table=torch.ones(2, 128, dtype=torch.int32),
        spec_mode="argmax_ids",
        mamba_state="S",
        sampling=params,
        logprobs=False,
    )
    pending = res.argmax_ids
    kw = log["enqueue"]
    assert "accept_rows" not in kw, "a certificate step runs no device acceptance and drafter"
    assert kw["top_p"].rows == [True, True] and kw["sample_plan"].k[: 2 * T] == [SAMPLER_TOP_K] * (2 * T)
    assert kw["sample_plan"].p[: 2 * T] == [1.0] * (2 * T)
    assert kw["sample_plan"].temp[: 2 * T] == [1.0] * (2 * T), "certificate rows draw at temperature 1"
    ids = pending.result()
    # user 0 passes (q = 0.99 > 0.9): the device draws; user 1 fails (q = 0.5 < 0.8): each column drawn again.
    assert ids[0].tolist() == [3, 3, 3, 3]
    assert pending.redone.tolist() == [False] * T + [True] * T
    # the counts the server log reports: one certificate verify of 2 x T columns, T of them drawn again on the host
    now = spec_engine._CERTIFICATE_COUNTS
    assert [now[k] - counts.get(k, 0) for k in ("verifies", "columns", "redone")] == [1, 2 * T, T]
    seeds = kw["sample_plan"].seeds
    want = redo_draws(torch.full((2, T), 3), full, pending.redone, kw["top_p"], seeds, T)
    assert torch.equal(ids.to(torch.int64), want)
    for j in range(T):
        assert float(target_probs(full[T + j], 1.0, 0, 0.8)[int(ids[1, j])]) > 0


def test_a_redone_rows_logprobs_come_from_the_full_logits(engine):
    eng, log, full = engine
    T, V = eng.T, full.shape[1]
    params = SimpleNamespace(temperature=[0.9, 1.0], top_k=[V, V], top_p=[0.9, 0.8], seed=[11, 12])
    model = eng.model
    cand = torch.sort(full, dim=1, descending=True, stable=True)
    rows = 2 * T
    model._vfy_logprobs = SimpleNamespace(
        outputs=[
            cand.values[:, :SAMPLER_TOP_K].reshape(1, 1, rows, -1),
            cand.indices[:, :SAMPLER_TOP_K].reshape(1, 1, rows, -1),
            torch.exp(full - full.max(dim=1, keepdim=True).values).sum(1).reshape(1, 1, rows, 1),
            (full >= cand.values[:, SAMPLER_TOP_K - 1 : SAMPLER_TOP_K]).sum(1).float().reshape(1, 1, rows, 1),
        ]
    )
    res = eng.decode_forward(
        torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32),
        torch.tensor([[10 + j for j in range(T)], [20 + j for j in range(T)]]),
        num_valid_drafts=torch.tensor([3, 3], dtype=torch.int32),
        accepted_counts=torch.ones(2, dtype=torch.int32),
        page_table=torch.ones(2, 128, dtype=torch.int32),
        spec_mode="argmax_ids",
        mamba_state="S",
        sampling=params,
        logprobs=True,
    )
    pending = res.argmax_ids
    # the device's draws for user 0 (token 3 at every column) must be among its candidates
    model._vfy_sampler.draws[0, 0, 0, :T] = cand.indices[:T, 0]
    ids = pending.result()
    lp, rank, top_lp, top_ids = pending.logprobs_result()
    for j in range(T):
        want = exact_logprobs(full[T + j], ids[1, j])
        assert torch.allclose(lp[1, j], want[0]) and int(rank[1, j]) == int(want[1])
        assert torch.equal(top_ids[1, j], want[3])
    assert torch.allclose(
        lp[0].double(), torch.log_softmax(full[:T].double(), -1).gather(1, ids[0, :, None].long())[:, 0]
    )


def test_no_prefill_runs_behind_an_unread_certificate_verify(engine, expect_error):
    eng, log, full = engine
    T, V = eng.T, full.shape[1]
    params = SimpleNamespace(temperature=[0.9, 1.0], top_k=[V, V], top_p=[0.9, 0.8], seed=[11, None])
    eng.decode_forward(
        torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32),
        torch.tensor([[10 + j for j in range(T)], [20 + j for j in range(T)]]),
        num_valid_drafts=torch.tensor([3, 3], dtype=torch.int32),
        accepted_counts=torch.ones(2, dtype=torch.int32),
        page_table=torch.ones(2, 128, dtype=torch.int32),
        spec_mode="argmax_ids",
        mamba_state="S",
        sampling=params,
        defer=True,
    )
    with expect_error(ValueError, "certificate rows"):
        eng.prefill_over_pending([5])


def test_the_plan_of_a_step_without_certificate_rows_is_unchanged():
    params = SimpleNamespace(temperature=[0.9, 0.0], top_k=[20, 1], top_p=[0.9, 1.0], seed=[1, None])
    plan = sampling_plan(sampler_params(params, certificate_rows(params, 2, 1000)), [5, 6], 2)
    assert plan.k[:2] == [20, 20] and plan.p[0] == pytest.approx(0.9, abs=1e-3)
    assert with_draws(torch.zeros(2, 2), torch.arange(4), plan).tolist() == [[0, 1], [0, 0]]


class _TorchTtnn:
    """The ttnn ops TopPCertificate.body uses, over torch tensors (comparisons give 1.0 / 0.0 in the input dtype)."""

    float32, int32, bfloat16 = torch.float32, torch.int32, torch.bfloat16
    typecast = staticmethod(lambda t, dtype: t.to(dtype))
    deallocate = staticmethod(lambda t: None)
    subtract, multiply, add, divide = (staticmethod(f) for f in (torch.sub, torch.mul, torch.add, torch.div))
    maximum, abs = staticmethod(torch.maximum), staticmethod(torch.abs)
    exp = staticmethod(lambda t, fast_and_approximate_mode=False: torch.exp(t))
    sum = staticmethod(lambda t, dim, keepdim, compute_kernel_config=None: t.sum(dim=dim, keepdim=keepdim))
    max = staticmethod(lambda t, dim, keepdim: t.amax(dim=dim, keepdim=keepdim))
    min = staticmethod(lambda t, dim, keepdim: t.amin(dim=dim, keepdim=keepdim))
    rsub = staticmethod(lambda t, v: v - t)
    le = staticmethod(lambda a, b: (a <= b).to(a.dtype))
    lt = staticmethod(lambda a, b: (a < b).to(a.dtype))
    gt = staticmethod(lambda a, b: (a > b).to(a.dtype))
    eq = staticmethod(lambda a, b: (a == b).to(a.dtype))
    copy = staticmethod(lambda src, dst: dst.copy_(src))

    @staticmethod
    def slice(t, start, end):
        return t[tuple(slice(int(a), int(b)) for a, b in zip(start, end))].clone()

    @staticmethod
    def topk(t, k, dim=-1, largest=True, sorted=True, stable=True):
        v, i = torch.sort(t, dim=dim, descending=True, stable=True)
        return v[..., :k].clone(), i[..., :k].clone()

    @staticmethod
    def cumsum(t, dim, reverse_order=False):
        return t.flip(dim).cumsum(dim).flip(dim) if reverse_order else t.cumsum(dim)

    @staticmethod
    def where(c, a, b):
        a = torch.as_tensor(a, dtype=torch.float32)
        b = torch.as_tensor(b, dtype=torch.float32)
        return torch.where(c != 0, a, b)


def test_the_certificate_body_cuts_at_the_last_kept_value_and_passes_other_rows(monkeypatch):
    """TopPCertificate.body in torch over one shard. Row 0 is a certificate row (top_p 0.3) whose three largest logits
    tie far above zero (an extreme repetition penalty below 1) and whose other candidates are masked: the nucleus is
    the first of the tie, so one candidate reaches the sampler. Lifting a dropped candidate by adding a constant leaves
    a masked one below the kept value and cuts there instead, keeping the whole tie. Row 1, not a certificate row,
    reaches the sampler as its candidates are."""
    from models.demos.blackhole.qwen36.tt import spec_top_p
    from models.demos.blackhole.qwen36.tt.spec_mask import MASK_NEG
    from models.demos.blackhole.qwen36.tt.spec_sample import PAD_LOGIT, SAMPLER_ROWS

    R, V, K = SAMPLER_ROWS, 64, SAMPLER_TOP_K
    x = torch.zeros(1, 1, R, V)
    x[0, 0, 0] = MASK_NEG
    x[0, 0, 0, [3, 5, 9]] = 1e32
    x[0, 0, 1] = torch.randn(V, generator=torch.Generator().manual_seed(3)) * 4
    logits = x.to(torch.bfloat16)
    seen = {}

    def candidates(t):
        v, i = torch.sort(t, dim=-1, descending=True, stable=True)
        return v[..., :K].clone(), i[..., :K].clone()

    def draw(masked, gidx):
        seen["masked"], seen["gidx"] = masked, gidx
        return "draws"

    monkeypatch.setattr(spec_top_p, "ttnn", _TorchTtnn)
    monkeypatch.setattr(
        spec_top_p,
        "vocab_exp_sum",
        lambda lg, m, shards, vocab, compute, scale: torch.exp((lg.float() - m) * scale).sum(-1, keepdim=True),
    )
    cert = object.__new__(spec_top_p.TopPCertificate)
    cert.sampler = SimpleNamespace(candidates=candidates, draw=draw)
    cert.rows, cert.vocab, cert.shards, cert.compute = R, V, 1, None
    col = torch.ones(1, 1, R, K)
    col[..., 0] = 0.0
    cert.notfirst = col
    cert.flag = torch.zeros(1, 1, R, 1)
    cert.flag[0, 0, 0] = 1.0
    cert.top_p = torch.ones(1, 1, R, 1)
    cert.top_p[0, 0, 0] = 0.3
    cert.inv_t, cert.q = torch.ones(1, 1, R, 1), torch.ones(1, 1, R, 1)
    cert.floor = torch.full((1, 1, R, 1), -spec_top_p._BIG)
    cert.ceiling = torch.full((1, 1, R, 1), spec_top_p._BIG)
    cert.pad = torch.full((1, 1, R, K), PAD_LOGIT)
    cert.iota = torch.arange(K, dtype=torch.float32).expand(1, 1, R, K).contiguous()
    assert cert.body(logits) == "draws"
    masked = seen["masked"].float()
    pad = torch.tensor(PAD_LOGIT, dtype=torch.bfloat16).float()
    assert (masked[0, 0, 0] > pad).nonzero().reshape(-1).tolist() == [0], "the nucleus is the tie's first id"
    assert seen["gidx"][0, 0, 0, 0].item() == 3
    want = candidates(logits)[0][0, 0, 1].float()
    assert torch.equal(masked[0, 0, 1], want), "a row that is not a certificate row passes unchanged"


def test_a_column_past_a_rows_valid_drafts_is_not_drawn_again(engine):
    """A failing certificate user with one valid draft: only its columns 0 and 1 are redone; result() discards the
    others."""
    eng, log, full = engine
    T, V = eng.T, full.shape[1]
    params = SimpleNamespace(temperature=[0.9, 1.0], top_k=[V, V], top_p=[0.9, 0.8], seed=[11, None])
    res = eng.decode_forward(
        torch.tensor([[1, 2, 3, 4], [5, 6, -1, -1]], dtype=torch.int32),
        torch.tensor([[10 + j for j in range(T)], [20 + j for j in range(T)]]),
        num_valid_drafts=torch.tensor([3, 1], dtype=torch.int32),
        accepted_counts=torch.ones(2, dtype=torch.int32),
        page_table=torch.ones(2, 128, dtype=torch.int32),
        spec_mode="argmax_ids",
        mamba_state="S",
        sampling=params,
        logprobs=False,
    )
    ids = res.argmax_ids.result()
    assert res.argmax_ids.redone.tolist() == [False] * T + [True, True, False, False]
    assert ids[1, 2:].tolist() == [-1, -1]


def _contract(monkeypatch, pending, K):
    from models.demos.blackhole.qwen36.tt.qwen36_vllm import Qwen36MTPContractForCausalLM

    model = object.__new__(Qwen36MTPContractForCausalLM)
    model._SPEC_K = K
    calls = []

    def decode_forward(*args, **kw):
        calls.append(kw)
        return spec_engine.VerifyResult(kw["spec_mode"], pending, None)

    monkeypatch.setattr(model, "_ensure_ready", lambda: SimpleNamespace(decode_forward=decode_forward), raising=False)
    monkeypatch.setattr(model, "_table", lambda pt: pt, raising=False)
    return model, calls


def _unread(B, K, num_valid):
    lanes = torch.zeros(1, 1, 1, 32, dtype=torch.int64)
    lanes[0, 0, 0, : B * (K + 1)] = torch.arange(B * (K + 1))
    return spec_engine.PendingVerify(
        B, K, num_valid, [True] * B, None, 1, set(), reads=SimpleNamespace(result=lambda: [lanes])
    )


def test_a_verify_read_now_returns_host_ids_when_the_engine_returns_it_unread(monkeypatch):
    """A step with certificate rows comes back from the engine unread (PendingVerify) even without logprobs: a caller
    that asked for host ids (read_from_device, the default) gets them, as does an ordinary decode step."""
    B, K = 2, 3
    model, calls = _contract(monkeypatch, _unread(B, K, [3, 1]), K)
    out = model.decode_forward(
        tokens=torch.zeros(B, K + 1, dtype=torch.int32),
        start_pos=torch.zeros(B, K + 1, dtype=torch.int32),
        page_table=torch.zeros(B, 1, dtype=torch.int32),
        mamba_state=SimpleNamespace(),
        spec_mode="argmax_ids",
        num_valid_drafts=torch.tensor([3, 1], dtype=torch.int32),
        accepted_counts=torch.ones(B, dtype=torch.int32),
        sampling_params=SimpleNamespace(),
    )
    assert isinstance(out.argmax_ids, torch.Tensor) and out.argmax_ids.tolist() == [[0, 1, 2, 3], [4, 5, -1, -1]]
    model, calls = _contract(monkeypatch, _unread(B, K, [0, 0]), K)
    tokens = model.decode_forward(
        tokens=torch.zeros(B, 1, dtype=torch.int32),
        start_pos=torch.zeros(B, 1, dtype=torch.int32),
        page_table=torch.zeros(B, 1, dtype=torch.int32),
        mamba_state=SimpleNamespace(),
        sampling_params=SimpleNamespace(),
    )
    assert calls[-1]["spec_mode"] == "argmax_ids" and tokens.tolist() == [[0], [4]]
