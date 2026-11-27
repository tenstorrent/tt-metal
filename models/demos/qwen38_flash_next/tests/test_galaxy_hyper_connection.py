# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Flash-Next hyper-connections on Galaxy (8, 4) vs the official HF Qwen4ExpTextGatedResidual
(random weights, real Flash-Next dims: 4 streams x 2560, rank 320).

Each mesh row gets its own tokens (residual streams h and block output y); every chip must match its row's
reference: the block input, the per-stream gains and the updated residual. The streams get different scales so
a norm over the wrong group cannot pass.
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import assert_rows_match, parametrize_galaxy, per_device, to_rows
from models.demos.qwen38_flash_next.tt.fused import hc_write
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection, expand_streams

PCC = 0.999
# Tokens per row: decode batches of 17 and 32 users, prefills of 100 and 128 tokens (17 and 100 leave tile padding),
# then both sides of each stream-norm path switch (NORM_SHARD_GRIDS): 64 | 65 is the 16- | 40-core grid, 256 | 257 the
# 40-core grid | interleaved norm, and 512 stays interleaved.
TOKENS = [17, 32, 100, 128, 64, 65, 256, 257, 512]
TOKEN_IDS = ["decode17", "decode32", "prefill100", "prefill128"]
TOKEN_IDS += ["prefill64", "prefill65", "prefill256", "prefill257", "prefill512"]
STREAM_SCALES = (0.5, 1.0, 2.0, 4.0)
# The fused write (tt/fused/hc_write.py): decode batches (one tile row, one with tile padding) and prefills (several
# tile rows, one with padding; 4096 the 1024 x 32 users bench prefill's rows per chip).
FUSED_TOKENS = [4, 17, 32]
FUSED_PREFILL_TOKENS = [100, 128, 4096]


def _hc(mesh_device, cfg, hf_module, combine=True, cache_dir=None, sd=None, fused=False):
    return HyperConnection(
        mesh_device,
        cfg.hidden_size,
        cfg.hc_count,
        cfg.hc_lowrank,
        ref.state_dict(hf_module) if sd is None else sd,
        eps=cfg.rms_norm_eps,
        combine=combine,
        cache_dir=cache_dir,
        fused=fused,
    )


def _inputs(rows, tokens, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    scales = torch.tensor(STREAM_SCALES).repeat_interleave(cfg.hidden_size)
    h = (torch.randn(rows, tokens, cfg.hc_count * cfg.hidden_size, generator=g) * scales).to(torch.bfloat16)
    y = torch.randn(rows, tokens, cfg.hidden_size, generator=g).to(torch.bfloat16)
    return h, y


def _reference(hf_module, h, y=None):
    outs = [ref.run_hyper_connection(hf_module, h[r], None if y is None else y[r]) for r in range(h.shape[0])]
    return [None if o[0] is None else torch.stack(o) for o in zip(*outs)]


def _check_hyper_connection(mesh_device, tokens, y_dtype):
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg)
    hc = _hc(mesh_device, cfg, hf_hc)
    h, y = _inputs(mesh_device.shape[0], tokens, cfg, seed=1)
    x_ref, inj_ref, post_ref = _reference(hf_hc, h, y)

    h_tt = to_rows(mesh_device, h[:, None])
    x_tt, gains_tt = hc.forward_pre(h_tt)
    assert_rows_match(per_device(mesh_device, x_tt), x_ref, PCC, f"block input N={tokens}")
    gains = 2 * per_device(mesh_device, gains_tt)[..., : cfg.hc_count]  # device keeps sigmoid(.), HF 2 sigmoid(.)
    for c in range(mesh_device.shape[1]):
        torch.testing.assert_close(gains[:, c], inj_ref, atol=2e-2, rtol=0)

    post = per_device(mesh_device, hc.forward_post(h_tt, to_rows(mesh_device, y[:, None], dtype=y_dtype), gains_tt))
    assert_rows_match(post, post_ref, PCC, f"residual update N={tokens}")
    # The update alone (post - h): bf16 rounding of h dominates its error, so a looser bound.
    assert_rows_match(post - h.float()[:, None], post_ref - h.float(), 0.99, f"injection N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", TOKENS, ids=TOKEN_IDS)
def test_hyper_connection_matches_hf(mesh_device, tokens):
    _check_hyper_connection(mesh_device, tokens, ttnn.bfloat16)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", [32, 128], ids=["decode32", "prefill128"])
def test_hyper_connection_takes_fp32_block_output(mesh_device, tokens):
    """The GDN prefill block returns its all-reduced output in fp32; forward_post must accept it."""
    _check_hyper_connection(mesh_device, tokens, ttnn.float32)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", TOKENS, ids=TOKEN_IDS)
def test_final_mixer_matches_hf(mesh_device, tokens):
    cfg = ref.text_config()
    hf_mixer = ref.hyper_connection(cfg, seed=2, combine=False)
    mixer = _hc(mesh_device, cfg, hf_mixer, combine=False)
    h, _ = _inputs(mesh_device.shape[0], tokens, cfg, seed=3)
    x_ref, _, _ = _reference(hf_mixer, h)
    out = per_device(mesh_device, mixer.mix(to_rows(mesh_device, h[:, None])))
    assert_rows_match(out, x_ref, PCC, f"final mixer N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", FUSED_PREFILL_TOKENS, ids=[f"prefill{n}" for n in FUSED_PREFILL_TOKENS])
def test_fused_prefill_final_mixer_matches_hf(mesh_device, tokens):
    """The final mixer (no injection) with fused_prefill: the stream norms, the activation (tt/fused/hc_act.py without
    the inject tile) and the stream sum fused, close to the chain and matching HF."""
    cfg = ref.text_config()
    hf_mixer = ref.hyper_connection(cfg, seed=2, combine=False)
    mixer = _hc(mesh_device, cfg, hf_mixer, combine=False)
    h, _ = _inputs(mesh_device.shape[0], tokens, cfg, seed=3)
    x_ref, _, _ = _reference(hf_mixer, h)
    h_tt = to_rows(mesh_device, h[:, None])
    chain = per_device(mesh_device, mixer.mix(h_tt))
    mixer.fused_prefill = True
    fused = per_device(mesh_device, mixer.mix(h_tt))
    assert_rows_match(fused, chain[:, 0], 0.9999, f"fused final mixer vs chain N={tokens}")
    assert_rows_match(fused, x_ref, PCC, f"fused final mixer vs HF N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
def test_expand_streams_copies_embedding(mesh_device):
    cfg = ref.text_config()
    e = torch.randn(mesh_device.shape[0], 32, cfg.hidden_size).to(torch.bfloat16)
    out = per_device(mesh_device, expand_streams(to_rows(mesh_device, e[:, None]), cfg.hc_count))
    expected = e.float().repeat(1, 1, cfg.hc_count)[:, None].expand(-1, mesh_device.shape[1], -1, -1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize(
    "tokens",
    [17, 32, 64, 65, 128],
    ids=["decode17", "decode32", "boundary64", "boundary65", "prefill128"],
)
@pytest.mark.parametrize("combine", [True, False], ids=["block", "final"])
def test_ten83_balanced_stream_reduction(mesh_device, tokens, combine, monkeypatch):
    """TEN-83: balanced FP32 stream reduction versus sequential baseline."""
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg, seed=83, combine=combine)
    monkeypatch.setenv("QWEN38_BALANCED_STREAM_REDUCE", "0")
    hc = _hc(mesh_device, cfg, hf_hc, combine=combine)
    assert hc.balanced_stream_reduce is False

    h, _ = _inputs(mesh_device.shape[0], tokens, cfg, seed=83)
    h_tt = to_rows(mesh_device, h[:, None])

    if combine:
        baseline, baseline_gains = hc.forward_pre(h_tt)
    else:
        baseline = hc.mix(h_tt)
        baseline_gains = None

    monkeypatch.setenv("QWEN38_BALANCED_STREAM_REDUCE", "1")
    hc = _hc(mesh_device, cfg, hf_hc, combine=combine)
    assert hc.balanced_stream_reduce is True
    if combine:
        optimized, optimized_gains = hc.forward_pre(h_tt)
    else:
        optimized = hc.mix(h_tt)
        optimized_gains = None

    baseline_host = per_device(mesh_device, baseline)
    optimized_host = per_device(mesh_device, optimized)

    # Both outputs are per-device tensors [rows, cols, N, H].
    # assert_rows_match expects a row-only reference [rows, N, H],
    # so compare each chip directly instead.
    from models.demos.qwen38_flash_next.tests.galaxy import pcc

    worst = min(
        pcc(optimized_host[r, c], baseline_host[r, c])
        for r in range(optimized_host.shape[0])
        for c in range(optimized_host.shape[1])
    )
    assert worst >= 0.9999, f"TEN-83 balanced reduction N={tokens}, " f"combine={combine}: worst PCC={worst:.6f}"

    if combine:
        torch.testing.assert_close(
            per_device(mesh_device, optimized_gains),
            per_device(mesh_device, baseline_gains),
            rtol=0,
            atol=0,
        )

    for tensor in (baseline, optimized, baseline_gains, optimized_gains, h_tt):
        if tensor is not None:
            ttnn.deallocate(tensor)


class _NoReads(dict):
    """A state dict that fails on any tensor lookup: proves the weights came from the device cache."""

    def __getitem__(self, key):
        raise AssertionError(f"checkpoint tensor {key!r} read although its device cache exists")


@torch.no_grad()
@parametrize_galaxy()
def test_hyper_connection_loads_weights_from_device_cache(mesh_device, tmp_path):
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg)
    first = _hc(mesh_device, cfg, hf_hc, cache_dir=tmp_path)
    cached = _hc(mesh_device, cfg, hf_hc, cache_dir=str(tmp_path), sd=_NoReads())  # a str path works too
    h, y = _inputs(mesh_device.shape[0], 32, cfg, seed=4)
    h_tt, y_tt = to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None])
    outs = []
    for hc in (first, cached):
        x, gains = hc.forward_pre(h_tt)
        outs.append((per_device(mesh_device, x), per_device(mesh_device, hc.forward_post(h_tt, y_tt, gains))))
    for a, b in zip(*outs):
        torch.testing.assert_close(b, a, rtol=0, atol=0)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("y_dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "tokens",
    FUSED_TOKENS + FUSED_PREFILL_TOKENS,
    ids=[f"decode{n}" for n in FUSED_TOKENS] + [f"prefill{n}" for n in FUSED_PREFILL_TOKENS],
)
def test_fused_write_is_the_chain(mesh_device, tokens, y_dtype):
    """With fused=True, forward_post is bitwise the unfused chain (the same SFPU addcmul, gains doubled exactly) and
    matches HF, at one tile row (decode) and at several (prefill). An fp32 block output (the GDN's) is rounded to bf16
    first on both paths."""
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg)
    hc = _hc(mesh_device, cfg, hf_hc)
    h, y = _inputs(mesh_device.shape[0], tokens, cfg, seed=5)
    _, _, post_ref = _reference(hf_hc, h, y)
    h_tt, y_tt = to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None], dtype=y_dtype)
    _, gains = hc.forward_pre(h_tt)
    y_bf16 = to_rows(mesh_device, y[:, None])
    assert hc_write.supports(h_tt, y_bf16, gains, cfg.hc_count)
    chain = per_device(mesh_device, hc.forward_post(h_tt, y_tt, gains))
    assert hc.norm_scale_all is None, "the fused read's norm scale is built only with fused"
    hc.fused = hc.fused_prefill = True
    assert hc.norm_scale_all is not None
    fused = per_device(mesh_device, hc.forward_post(h_tt, y_tt, gains))
    torch.testing.assert_close(fused, chain, rtol=0, atol=0)
    assert_rows_match(fused, post_ref, PCC, f"fused residual update N={tokens}")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", FUSED_PREFILL_TOKENS, ids=[f"prefill{n}" for n in FUSED_PREFILL_TOKENS])
def test_fused_prefill_read_matches_the_chain(mesh_device, tokens):
    """With fused_prefill, a prefill's read starts and ends in one program each (tt/fused/hc_stream_norm.py: the stream
    RMSNorms with fp32 statistics, bf16 once; tt/fused/hc_stream_sum.py: bf16 gate * xn, the fp32 stream sum, bf16
    once) instead of the chain's slices, norms, concat, multiply, adds and typecast: the block input and the gains stay
    the chain's to their rounding and match HF."""
    cfg = ref.text_config()
    hf_hc = ref.hyper_connection(cfg)
    hc = _hc(mesh_device, cfg, hf_hc)
    h, y = _inputs(mesh_device.shape[0], tokens, cfg, seed=8)
    x_ref, inj_ref, _ = _reference(hf_hc, h, y)  # the reference needs a block output; only the read is compared
    h_tt = to_rows(mesh_device, h[:, None])
    x_chain, gains_chain = (per_device(mesh_device, t) for t in hc.forward_pre(h_tt))
    hc.fused_prefill = True
    x_fused, gains_fused = (per_device(mesh_device, t) for t in hc.forward_pre(h_tt))
    assert_rows_match(x_fused, x_chain[:, 0], 0.9999, f"fused read vs chain N={tokens}")
    assert_rows_match(x_fused, x_ref, PCC, f"fused read vs HF N={tokens}")
    gains = 2 * gains_fused[..., : cfg.hc_count]  # device keeps sigmoid(.), HF 2 sigmoid(.)
    torch.testing.assert_close(gains_fused, gains_chain, atol=2e-2, rtol=0)
    for c in range(mesh_device.shape[1]):
        torch.testing.assert_close(gains[:, c], inj_ref, atol=2e-2, rtol=0)
    differs = (x_fused != x_chain).float().mean().item()
    print(f"N={tokens}: {100 * differs:.3f}% of block-input elements differ from the chain (rounding)")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=16 << 20)
def test_fused_write_caches_and_traces(mesh_device):
    """The fused write compiles once (new tensors are a program-cache hit) and replays from a trace on the inputs its
    capture read, rewritten in place."""
    cfg = ref.text_config()
    hc = _hc(mesh_device, cfg, ref.hyper_connection(cfg), fused=True)
    rows = mesh_device.shape[0]
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None))

    def host(t):
        return ttnn.from_torch(t[:, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)

    def expected(h, y, gains):
        hc.fused = False
        out = per_device(
            mesh_device, hc.forward_post(to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None]), gains)
        )
        hc.fused = True
        return out

    h, y = _inputs(rows, 32, cfg, seed=6)
    h_tt, y_tt = to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None])
    _, gains = hc.forward_pre(h_tt)
    ttnn.deallocate(hc.forward_post(h_tt, y_tt, gains))  # compiles
    programs = mesh_device.num_program_cache_entries()
    h2, y2 = _inputs(rows, 32, cfg, seed=7)
    other = hc.forward_post(to_rows(mesh_device, h2[:, None]), to_rows(mesh_device, y2[:, None]), gains)
    assert mesh_device.num_program_cache_entries() == programs, "a new set of tensors compiled the fused write again"
    torch.testing.assert_close(per_device(mesh_device, other), expected(h2, y2, gains), rtol=0, atol=0)

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = hc.forward_post(h_tt, y_tt, gains)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (8, 9):
            h3, y3 = _inputs(rows, 32, cfg, seed=seed)
            ttnn.copy_host_to_device_tensor(host(h3), h_tt)
            ttnn.copy_host_to_device_tensor(host(y3), y_tt)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            torch.testing.assert_close(per_device(mesh_device, traced), expected(h3, y3, gains), rtol=0, atol=0)
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("tokens", FUSED_TOKENS + [128], ids=[f"decode{n}" for n in FUSED_TOKENS] + ["prefill128"])
def test_fused_read_matches_hf(mesh_device, tokens):
    """With fused=True, forward_pre (block input and gains) and the final mixer run the fused read at one tile row: they
    match HF like the chain does, and the chain closely (same rounding points, another summation order); a prefill
    keeps the chain (identical)."""
    cfg = ref.text_config()
    hf_hc, hf_mixer = ref.hyper_connection(cfg), ref.hyper_connection(cfg, seed=2, combine=False)
    hc, mixer = _hc(mesh_device, cfg, hf_hc), _hc(mesh_device, cfg, hf_mixer, combine=False)
    h, y = _inputs(mesh_device.shape[0], tokens, cfg, seed=10)
    x_ref, inj_ref, _ = _reference(hf_hc, h, y)
    mix_ref, _, _ = _reference(hf_mixer, h)
    h_tt = to_rows(mesh_device, h[:, None])
    out = {}
    for fused in (False, True):
        hc.fused = mixer.fused = fused
        x, gains = hc.forward_pre(h_tt)
        out[fused] = [per_device(mesh_device, t) for t in (x, gains, mixer.mix(h_tt))]
    x_f, gains_f, mix_f = out[True]
    assert_rows_match(x_f, x_ref, PCC, f"fused block input N={tokens}")
    assert_rows_match(mix_f, mix_ref, PCC, f"fused final mixer N={tokens}")
    for c in range(mesh_device.shape[1]):
        torch.testing.assert_close(2 * gains_f[:, c, :, : cfg.hc_count], inj_ref, atol=2e-2, rtol=0)
    for actual, chain, what in zip(out[True], out[False], ("block input", "gains", "final mixer")):
        if tokens > ttnn.TILE_SIZE:
            torch.testing.assert_close(actual, chain, rtol=0, atol=0, msg=f"prefill {what} must keep the chain")
        elif what == "gains":
            # hc_count values per token: a PCC over so few is swung by one bf16 rounding; allow 2 ulps of a sigmoid.
            torch.testing.assert_close(
                actual[..., : cfg.hc_count],
                chain[..., : cfg.hc_count],
                atol=2**-7,
                rtol=0,
                msg=f"fused gains N={tokens}",
            )
        else:
            _assert_chips_match(actual, chain, 0.9999, f"fused {what} vs the chain N={tokens}")


def _assert_chips_match(actual, chain, min_pcc, what):
    """actual and chain both [rows, cols, ...]: every chip must match the same chip on the chain."""
    for c in range(actual.shape[1]):
        assert_rows_match(actual[:, c : c + 1], chain[:, c], min_pcc, f"{what} (col {c})")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=16 << 20)
def test_fused_read_caches_and_traces(mesh_device):
    """The fused read compiles once (new tensors are program-cache hits) and replays from a trace on its rewritten
    input, through the whole hyper-connection (read, then write)."""
    cfg = ref.text_config()
    hc = _hc(mesh_device, cfg, ref.hyper_connection(cfg), fused=True)
    rows = mesh_device.shape[0]
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None))

    def step(h_tt, y_tt):
        x, gains = hc.forward_pre(h_tt)
        return x, hc.forward_post(h_tt, y_tt, gains)

    def expected(h, y):
        hc.fused = False
        x, post = step(to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None]))
        hc.fused = True
        return per_device(mesh_device, x), per_device(mesh_device, post)

    h, y = _inputs(rows, 32, cfg, seed=11)
    h_tt, y_tt = to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None])
    step(h_tt, y_tt)  # compiles
    programs = mesh_device.num_program_cache_entries()
    h2, y2 = _inputs(rows, 32, cfg, seed=12)
    x2, post2 = step(to_rows(mesh_device, h2[:, None]), to_rows(mesh_device, y2[:, None]))
    assert mesh_device.num_program_cache_entries() == programs, "a new set of tensors compiled the fused read again"
    for actual, chain in zip((x2, post2), expected(h2, y2)):
        _assert_chips_match(per_device(mesh_device, actual), chain, 0.9999, "fused vs chain, new tensors")

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced_x, traced_post = step(h_tt, y_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (13, 14):
            h3, y3 = _inputs(rows, 32, cfg, seed=seed)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(h3[:, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), h_tt
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(y3[:, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), y_tt
            )
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            for actual, chain in zip((traced_x, traced_post), expected(h3, y3)):
                _assert_chips_match(per_device(mesh_device, actual), chain, 0.9999, f"trace replay seed {seed}")
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=16 << 20)
def test_fused_programs_survive_repeated_replays_and_cache_reuse(mesh_device):
    """Stress the fused programs' semaphores and CBs across launches: 32 rounds of new inputs, each replaying the
    traced read (with gains and the final mixer) and write 3 times back to back with nothing read in between, then an
    eager fused step on fresh tensors (program-cache hits at other addresses). Every round matches the chain, and
    nothing compiles after the first step."""
    cfg = ref.text_config()
    hc = _hc(mesh_device, cfg, ref.hyper_connection(cfg), fused=True)
    mixer = _hc(mesh_device, cfg, ref.hyper_connection(cfg, seed=2, combine=False), combine=False, fused=True)
    rows = mesh_device.shape[0]
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None))

    def step(h_tt, y_tt):
        x, gains = hc.forward_pre(h_tt)
        return x, hc.forward_post(h_tt, y_tt, gains), mixer.mix(h_tt)

    def expected(h, y):
        hc.fused = mixer.fused = False
        out = step(to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None]))
        hc.fused = mixer.fused = True
        return [per_device(mesh_device, t) for t in out]

    def check(outs, h, y, what):
        for actual, chain, name in zip(outs, expected(h, y), ("block input", "residual", "final mixer")):
            _assert_chips_match(per_device(mesh_device, actual), chain, 0.9999, f"{what}: {name}")

    def upload(t, dst):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t[:, None], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper), dst
        )

    h, y = _inputs(rows, 32, cfg, seed=20)
    h_tt, y_tt = to_rows(mesh_device, h[:, None]), to_rows(mesh_device, y[:, None])
    step(h_tt, y_tt)  # compiles every fused program (and the chain's below)
    expected(h, y)
    programs = mesh_device.num_program_cache_entries()

    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = step(h_tt, y_tt)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for i in range(32):
            h3, y3 = _inputs(rows, 32, cfg, seed=100 + i)
            upload(h3, h_tt)
            upload(y3, y_tt)
            for _ in range(3):  # back to back: each launch starts from what the previous one left in L1
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            check(traced, h3, y3, f"round {i}, after 3 replays")
            h4, y4 = _inputs(rows, 32, cfg, seed=200 + i)
            eager = step(to_rows(mesh_device, h4[:, None]), to_rows(mesh_device, y4[:, None]))
            if i % 4 == 0:
                check(eager, h4, y4, f"round {i}, eager on fresh tensors")
            for t in eager:
                ttnn.deallocate(t)
        assert mesh_device.num_program_cache_entries() == programs, "the stress compiled a program again"
    finally:
        ttnn.release_trace(mesh_device, trace_id)
