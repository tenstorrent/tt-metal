# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device: the certificate sampler of a verify with top-k off and top_p < 1 rows (tt/spec_top_p.py TopPCertificate)
on controlled logits.

The trace runs as the model runs it: a trace of its own over a persistent buffer holding each device's vocabulary shard
[1, 1, rows, V / TP] bfloat16 (V = 248320), warmed eagerly, captured with program cache misses disallowed, and replayed
with a fresh sampling plan per verify (the plan of spec_top_p.sampler_params). B = 8 users x T = 4 columns. Every row
is checked before the test fails; a row with chi-square p below 0.01 logs its 10 most likely tokens with logit,
reference probability, expected and observed counts:

* users 0 to 3: peaked rows whose nucleus lies inside the top-32 at their (temperature, top_p): q equals the float64
  host value within 1e-4 and q >= top_p + CERT_EPS on every device, and over N replays each column's draws follow
  vLLM's full-vocabulary nucleus in (value descending, id ascending) order (spec_top_p.row_distribution, top-k off; a
  tie at the cut is split in that order): Pearson chi-square p-value above P_MIN per column;
* user 4: rows with a plateau of 200 tokens, whose nucleus reaches far past the top-32: q < top_p, so
  spec_top_p.failed_rows marks every column, and the redo from the logits read back from the devices (the reads the
  engine makes) follows vLLM's nucleus (chi-square over seeds);
* user 5: a top-k 20 top_p 0.9 row next to them draws as on the sampler trace: vLLM's top-k then top-p in the same
  (value descending, id ascending) order (spec_top_p.row_distribution), so of equal values at the top-p cut the lower
  ids stay, as the sampler's candidates order them; chi-square p-value above P_MIN per column;
* user 6 greedy, user 7 padding: they draw nothing.

A second test runs one replay of a row whose cut lies within CERT_EPS of 1 - top_p / q (8 logits over -100): the
device writes q = 0 for it, which fails the row, and the host q for a row of the same logits at a clear top_p.

    pytest models/demos/blackhole/qwen36/tests/test_spec_top_p.py    (Blackhole, up to 2 chips; MESH_DEVICE=P150x8)
"""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tests.sampling_reference import chi_square_p
from models.demos.blackhole.qwen36.tests.test_factory import _resolve_mesh_shape
from models.demos.blackhole.qwen36.tt.spec_sample import VerifySampler, sampling_plan
from models.demos.blackhole.qwen36.tt.spec_top_p import (
    CERT_EPS,
    TopPCertificate,
    certificate_rows,
    failed_rows,
    redo_draws,
    row_distribution,
    sampler_params,
)

VOCAB = 248320
MESH = _resolve_mesh_shape(2)
P_MIN = 1e-4
B, T = 8, 4
# (temperature, top_k, top_p) per user; top_k VOCAB is off, as the plugin sends it.
USERS = [
    (1.0, VOCAB, 0.9),
    (0.7, VOCAB, 0.95),
    (1.2, VOCAB, 0.8),
    (0.6, VOCAB, 0.5),
    (1.0, VOCAB, 0.9),
    (1.0, 20, 0.9),
    (0.0, 1, 1.0),
    (0.0, 1, 1.0),
]


def _parametrize(fn):
    params = {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "trace_region_size": 64 << 20}
    fn = pytest.mark.parametrize("device_params", [params], indirect=True)(fn)
    return pytest.mark.parametrize("mesh_device", [pytest.param(MESH, id=f"{MESH[0]}x{MESH[1]}")], indirect=True)(fn)


def _shards(mesh):
    return mesh.get_num_devices()


def _mapper(mesh):
    return ttnn.ShardTensorToMesh(mesh, dim=3) if _shards(mesh) > 1 else ttnn.ReplicateTensorToMesh(mesh)


def _row_logits(r, g):
    """Users 0 to 3 and 5: 12 large logits (30 down to 25) over N(0, 1), a nucleus inside the top-32 at every
    temperature here; user 4: a plateau of 200 tokens 16 above N(0, 1), a nucleus of far more than 32 tokens; the
    greedy and padding users: N(0, 1)."""
    u = r // T
    x = torch.randn(VOCAB, generator=g)
    if u == 4:
        x[torch.randperm(VOCAB, generator=g)[:200]] += 16.0
    elif u in (0, 1, 2, 3, 5):
        x[torch.randperm(VOCAB, generator=g)[:12]] += torch.linspace(30.0, 25.0, 12)
    return x.to(torch.bfloat16).float()


def _nucleus(x, temperature, top_p, top_k=0):
    """vLLM's distribution of a row (top-k, 0 = off, then top-p) in (value descending, id ascending) order, dense [V]
    float64."""
    ids, prob = row_distribution(x, temperature, top_k, top_p)
    return torch.zeros(x.numel(), dtype=torch.float64).index_put((ids,), prob)


def _host_q(x, temperature):
    """q of a row in float64: the top-32's share of the vocabulary at the row's temperature."""
    e = torch.exp((x.double() - x.max()) / temperature)
    return float(torch.topk(e, 32).values.sum() / e.sum())


def _check_draws(r, counts, want, logits, failures):
    """Pearson chi-square p of row ``r``'s draw ``counts`` [V] against ``want`` [V]. Below P_MIN the row is added to
    ``failures``; below 0.01 its 10 most likely tokens are logged with their logit, reference probability, expected
    and observed counts, and every token drawn outside them."""
    pv = chi_square_p(counts, want)
    if pv < 0.01:
        n = float(counts.sum())
        top = torch.argsort(want, descending=True, stable=True)[:10].tolist()
        drawn = sorted(set(counts.nonzero().reshape(-1).tolist()) - set(top))
        rows = [
            f"{t}: logit {float(logits[t]):.4f} p {float(want[t]):.4f} expected {n * float(want[t]):.1f} "
            f"observed {int(counts[t])}"
            for t in top
        ]
        logger.warning(f"row {r}: chi-square p {pv:.3g}; " + "; ".join(rows) + f"; drawn outside the top 10: {drawn}")
    if pv <= P_MIN:
        failures.append((r, pv))
    return pv


def _capture(mesh, fn):
    mesh.set_program_cache_misses_allowed(False)
    try:
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            fn()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
    finally:
        mesh.set_program_cache_misses_allowed(True)
    ttnn.synchronize_device(mesh)
    return trace


def _params():
    return SimpleNamespace(
        temperature=[u[0] for u in USERS],
        top_k=[u[1] for u in USERS],
        top_p=[u[2] for u in USERS],
        seed=[None] * B,
    )


@_parametrize
def test_certificate_rows_draw_vllms_nucleus_and_failed_rows_redo_from_the_device_logits(mesh_device):
    g = torch.Generator().manual_seed(2026)
    logits = torch.stack([_row_logits(r, g) for r in range(B * T)])
    sampler = VerifySampler(mesh_device, B, T, VOCAB, shards=_shards(mesh_device))
    cert_dev = TopPCertificate(sampler)
    buf = ttnn.from_torch(
        logits.reshape(1, 1, B * T, VOCAB), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
        mesh_mapper=_mapper(mesh_device),
    )  # fmt: skip
    params = _params()
    cert = certificate_rows(params, B, VOCAB)
    assert cert.rows == [True] * 5 + [False] * 3
    positions = [100 + 9 * u for u in range(B - 1)] + [-1]
    plan = sampling_plan(sampler_params(params, cert), positions, T)
    sampler.stage(plan)
    cert_dev.stage(cert, T)
    cert_dev.body(buf)
    ttnn.synchronize_device(mesh_device)
    trace = _capture(mesh_device, lambda: cert_dev.body(buf))
    N = 2000
    try:
        draws = []
        for i in range(N):
            plan = sampling_plan(sampler_params(params, cert), [p + i if p >= 0 else p for p in positions], T)
            sampler.stage(plan)
            cert_dev.stage(cert, T)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            per_device = [
                ttnn.to_torch(d).reshape(-1)[: B * T].to(torch.int64) for d in ttnn.get_device_tensors(sampler.draws)
            ]
            assert all(torch.equal(d, per_device[0]) for d in per_device), "devices drew different tokens"
            draws.append(per_device[0])
        draws = torch.stack(draws)
        qs = [ttnn.to_torch(d).reshape(-1)[: B * T].float() for d in ttnn.get_device_tensors(cert_dev.q)]
        assert all(torch.allclose(q, qs[0]) for q in qs), "devices computed different q"
        q = qs[0]
        fail = failed_rows(q, cert, T)
        logger.info(f"certificate q per user: {[round(float(q[u * T]), 4) for u in range(B)]}")
        for r in range(5 * T):
            want = _host_q(logits[r], USERS[r // T][0])
            assert abs(float(q[r]) - want) < 1e-4, f"row {r}: q {float(q[r])} on the device, {want} on the host"
        assert fail.tolist() == [False] * (4 * T) + [True] * T + [False] * (3 * T)
        failures = []
        for u in range(4):
            temp, _, p = USERS[u]
            assert bool((q[u * T : u * T + T] >= p + CERT_EPS).all())
            for j in range(T):
                r = u * T + j
                counts = torch.bincount(draws[:, r], minlength=VOCAB)
                pv = _check_draws(r, counts, _nucleus(logits[r], temp, p), logits[r], failures)
                logger.info(f"user {u} column {j}: chi-square p {pv:.3g}")
        temp, k, p = USERS[5]
        for j in range(T):
            r = 5 * T + j
            counts = torch.bincount(draws[:, r], minlength=VOCAB)
            pv = _check_draws(r, counts, _nucleus(logits[r], temp, p, k), logits[r], failures)
            logger.info(f"user 5 column {j}: chi-square p {pv:.3g}")
        # the redo of the failed user from the logits the engine reads back
        parts = [ttnn.to_torch(ttnn.from_device(t, blocking=True)) for t in ttnn.get_device_tensors(buf)]
        full = torch.cat([t.reshape(-1, t.shape[-1])[: B * T] for t in parts], dim=1).float()
        assert torch.equal(full, logits), "the logits read back differ from the staged ones"
        temp, _, p = USERS[4]
        redone = [int(redo_draws(torch.zeros(B, T), full, fail, cert, [s] * (B * T), T)[4, 0]) for s in range(1, 1501)]
        counts = torch.bincount(torch.tensor(redone), minlength=VOCAB)
        pv = _check_draws(4 * T, counts, _nucleus(logits[4 * T], temp, p), logits[4 * T], failures)
        logger.info(f"failed user 4: redo chi-square p {pv:.3g}")
        assert not failures, f"rows whose draws do not follow their distribution (row, p): {failures}"
    finally:
        ttnn.release_trace(mesh_device, trace)
        ttnn.deallocate(buf)


@_parametrize
def test_a_cut_within_cert_eps_fails_the_certificate(mesh_device):
    """User 0's top_p puts a cut decision 3e-8 from 1 - top_p / q, where float32 keeps ids 0, 3 and 7 and vLLM keeps
    0 and 3 (test_spec_top_p_host.py); user 1 has the same logits at top_p 0.5, a clear cut."""
    b, t = 2, 4
    x = torch.full((VOCAB,), -100.0)
    x[:8] = torch.tensor([1.984375, 0.80078125, 0.1845703125, 1.8671875, -1.359375, -0.498046875, -4.5625, 1.1484375])
    logits = x.reshape(1, VOCAB).expand(b * t, VOCAB).contiguous()
    sampler = VerifySampler(mesh_device, b, t, VOCAB, shards=_shards(mesh_device))
    cert_dev = TopPCertificate(sampler)
    buf = ttnn.from_torch(
        logits.reshape(1, 1, b * t, VOCAB), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device,
        mesh_mapper=_mapper(mesh_device),
    )  # fmt: skip
    params = SimpleNamespace(
        temperature=[1.0, 1.0], top_k=[VOCAB, VOCAB], top_p=[0.6482435464859009, 0.5], seed=[None, None]
    )
    cert = certificate_rows(params, b, VOCAB)
    sampler.stage(sampling_plan(sampler_params(params, cert), [100, 200], t))
    cert_dev.stage(cert, t)
    cert_dev.body(buf)
    ttnn.synchronize_device(mesh_device)
    qs = [ttnn.to_torch(d).reshape(-1)[: b * t].float() for d in ttnn.get_device_tensors(cert_dev.q)]
    logger.info(f"certificate q: {qs[0].tolist()}")
    assert all(torch.equal(q, qs[0]) for q in qs), "devices computed different q"
    assert qs[0][:t].tolist() == [0.0] * t, "the ambiguous cut fails"
    assert bool(((qs[0][t:] - _host_q(x, 1.0)).abs() < 1e-4).all()), "the clear cut keeps its q"
    assert failed_rows(qs[0], cert, t).tolist() == [True] * t + [False] * t
    ttnn.deallocate(buf)
