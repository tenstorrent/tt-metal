# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device tests of TTSampling's exact full-vocabulary path (models/common/sampling/tt_gumbel.py).

The path is opt-in (args.full_vocab_device_sampling) and takes batches of greedy rows and rows without a top-k /
top-p filter (OpenAI defaults). It must:
* return the right global vocabulary ids from every vocab shard and noise core, never a padded id;
* keep greedy rows bit-exact (argmax over the real vocabulary, lowest id on ties), also when the top two logits
  differ by less than the smallest normal FP32 number;
* draw from softmax(logits / T) over the WHOLE vocabulary: per-row chi-square, the mass outside the top-32
  candidates the top-k path keeps, total variation against torch.multinomial with the same number of draws;
* draw independently for identical rows, and fresh noise on every trace replay without host writes;
* not depend on a common offset added to a row's logits, up to +-2^30 (the row maximum is subtracted before the
  noise, see the precision note in tt_gumbel.py);
* not overflow or underflow at the ends of the temperature range (2^-64, 2^64), with logits up to +-2^127;
* give the same tokens on every device;
* route mixed / seeded / log-prob batches back to the top-k path.
* select the path for the constructor's parameters too, and reject tensors the kernels cannot read or write.
Thresholds: |z| < Z_FAIL for every z-score (Wilson-Hilferty for chi-square, binomial otherwise). The noise seed
is fixed, so a run is reproducible.

Host-only rules (routing, seeds, core layout) are tested in models/common/tests/host/test_full_vocab_sampling.py.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.sampling.full_vocab import NO_TOP_K, core_base_seeds, core_work, mesh_coords, unsupported_mesh_reason
from models.common.sampling.generator import SamplingGenerator, SamplingParams, format_sampling_params
from models.common.sampling.tt_sampling import TTSampling

BATCH_SIZE = 32
MAX_TOP_K = 32
NOISE_SEED = 20261207
# The TV check compares against TV_REFS torch.multinomial samples (seeded, so a run is reproducible). With 10 the
# std estimate is so noisy that an exact sampler trips tv_z > Z_FAIL in ~0.2 % of rows, about every other run of
# the ~300 rows here (QB2: 2 of 18 cells; the same rows at 4x the draws and 3 other noise seeds stay below z 3).
# With 100 it is ~2 % of runs.
TV_REFS = 100
Z_FAIL = 4.0
PAD_VALUE = 100.0  # logit written into every padded vocab id: it must never be drawn


def _mesh(shape):
    """mesh_device parameter with a readable id (1x1, 1x2, 1x4) for -k selection."""
    return pytest.param(shape, id="1x1" if shape == 1 else f"{shape[0]}x{shape[1]}")


# The meshes TTSampling accepts the path on (full_vocab.unsupported_mesh_reason): Blackhole 1x1, 1x2 and 1x4. Elsewhere it
# raises, so the device tests skip on other architectures.
MESHES = [_mesh(s) for s in (1, (1, 2), (1, 4))]
BLACKHOLE_ONLY = pytest.mark.skipif(
    unsupported_mesh_reason(ttnn.get_arch_name(), (1, 1)) is not None,
    reason="full-vocab device sampling is validated on Blackhole only (full_vocab.unsupported_mesh_reason)",
)
# Vocabularies of Llama 2 / Mistral, GPT-2 (not a multiple of 32: the last tile is partial), Llama 3, Qwen 2-3,
# gpt-oss, Gemma 3
VOCABS = [32000, 50257, 128256, 151936, 201088, 262144]
FABRIC_DEVICE_PARAMS = [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}] if len(ttnn.get_device_ids()) > 1 else [{}]
TRACE_DEVICE_PARAMS = [{**FABRIC_DEVICE_PARAMS[0], "trace_region_size": 23887872}]
# Identical-logit row pairs (same face, across the 16-row face boundary, first / last row)
SAME_ROWS = [(0, 1), (0, 8), (0, 17), (0, 31), (2, 3), (15, 16)]


@dataclass
class _Args:
    vocab_size: int
    padded_vocab_size: int
    max_batch_size: int
    max_top_k: int
    cluster_shape: tuple[int, int]
    sampling_all_gather_axis: int
    sampling_dp: int
    sub_core_grids: ttnn.CoreRangeSet | None
    sub_core_grid_topk: ttnn.CoreRangeSet | None
    start_core: ttnn.CoreCoord
    model_config: dict
    use_topk_logprobs: bool = False
    full_vocab_device_sampling: bool = True
    full_vocab_sampling_seed: int | None = NOISE_SEED
    full_vocab_sampling_cores: int = 32


def make_args(mesh_device, vocab_size: int, *, full_vocab: bool = True, pad_to: int = 32, extra: int = 0) -> _Args:
    """Vocab sharded along the long axis of 1-D meshes and along the columns of 2-D meshes (rows replicate). Each
    device's shard is rounded up to a multiple of pad_to, plus `extra` columns (an LM head padded beyond the tile)."""
    shape = tuple(mesh_device.shape)
    axis = 0 if (shape[1] == 1 and shape[0] > 1) else 1
    shards = shape[axis]
    per_device = -(-vocab_size // shards)
    per_device = -(-per_device // pad_to) * pad_to + extra
    grid = mesh_device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    return _Args(
        vocab_size=vocab_size,
        padded_vocab_size=per_device * shards,
        max_batch_size=BATCH_SIZE,
        max_top_k=MAX_TOP_K,
        cluster_shape=shape,
        sampling_all_gather_axis=axis,
        sampling_dp=1,
        sub_core_grids=cores,
        sub_core_grid_topk=cores,
        start_core=ttnn.CoreCoord(0, 0),
        model_config={},
        full_vocab_device_sampling=full_vocab,
    )


def to_device_logits(logits: torch.Tensor, mesh_device, args: _Args, *, dtype=ttnn.bfloat16, tile=None):
    """[32, padded vocab] host logits -> tile logits (bf16 by default), vocab sharded like the LM head output."""
    if mesh_device.get_num_devices() == 1:
        mapper = None
    elif args.cluster_shape[0] > 1 and args.cluster_shape[1] > 1:
        dims = (None, 3) if args.sampling_all_gather_axis == 1 else (3, None)
        mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=args.cluster_shape)
    else:
        mapper = ttnn.ShardTensorToMesh(mesh_device, dim=3)
    return ttnn.from_torch(
        logits.reshape(1, 1, BATCH_SIZE, -1),
        device=mesh_device,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        tile=tile,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


def device_tokens(tt_tokens, device_idx: int = 0) -> list[int]:
    t = ttnn.to_torch(ttnn.get_device_tensors(tt_tokens)[device_idx]).reshape(-1).to(torch.int64)
    return (t[:BATCH_SIZE] & 0xFFFFFFFF).tolist()


def all_device_tokens(tt_tokens) -> list[list[int]]:
    return [device_tokens(tt_tokens, d) for d in range(len(ttnn.get_device_tensors(tt_tokens)))]


def openai_params(n_rows: int = BATCH_SIZE, temperature=1.0, top_k=-1) -> SamplingParams:
    temps = temperature if isinstance(temperature, list) else [temperature] * n_rows
    return SamplingParams(temperature=temps, top_k=[top_k] * len(temps), top_p=[1.0] * len(temps))


def ref_probs(logits_bf16: torch.Tensor, vocab_size: int, temp: float) -> torch.Tensor:
    """Exact sampling distribution of one row: softmax over the real vocabulary of the bf16 logits / T (float64)."""
    return torch.softmax(logits_bf16[:vocab_size].double() / temp, dim=-1)


def wilson_hilferty_z(chi2: float, dof: int) -> float:
    return ((chi2 / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))


def chi2_z(counts: torch.Tensor, probs: torch.Tensor, draws: int) -> tuple[float, int]:
    """Chi-square of observed counts against probs: bins with expected >= 5, the rest pooled into one bin."""
    expected = probs * draws
    big = expected >= 5
    obs = torch.cat([counts[big].double(), counts[~big].double().sum().reshape(1)])
    exp = torch.cat([expected[big], expected[~big].sum().reshape(1)])
    keep = exp > 0
    obs, exp = obs[keep], exp[keep]
    dof = int(keep.sum()) - 1
    if dof < 1:
        return 0.0, 0
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    return wilson_hilferty_z(chi2, dof), dof


def binomial_z(hits: int, draws: int, p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0 if (hits == 0 and p <= 0.0) or (hits == draws and p >= 1.0) else math.inf
    return (hits / draws - p) / math.sqrt(p * (1 - p) / draws)


def occupancy_z(row: torch.Tensor, sampler, vocab_size: int, draws: int) -> tuple[float, int]:
    """Chi-square z of a flat row's draws over the (shard, noise core) id ranges against each range's share of the
    vocabulary: a bias towards low ids, one shard or one core shows here."""
    edges = []
    for shard in range(sampler.num_shards):
        for _, n, id_base, cols in core_work(vocab_size, sampler.shard_width, shard, sampler.n_slots):
            if n:
                edges.append((id_base, id_base + (n - 1) * 32 + cols))
    occ = torch.tensor([int(((row >= a) & (row < b)).sum()) for a, b in edges], dtype=torch.float64)
    share = torch.tensor([(b - a) / vocab_size for a, b in edges], dtype=torch.float64)
    return chi2_z(occ, share, draws)


def head_tail_row(gen: torch.Generator, vocab: int, head: int, head_lse_offset: float, offset: int) -> torch.Tensor:
    """A long tail over the whole vocabulary plus `head` tokens spread over every shard and core, scaled so the
    head holds a set share of the mass (head_lse_offset = log(head mass / tail mass), roughly)."""
    row = torch.randn(vocab, generator=gen) - 4.0
    tail_lse = torch.logsumexp(row, dim=0)
    ids = (torch.linspace(0, vocab - 1, head).long() + offset) % vocab
    row[ids] = tail_lse + head_lse_offset + torch.linspace(1.0, -3.0, head) - math.log(head)
    return row


def build_rows(vocab: int, padded: int, batch: int, *, seed: int = 7):
    """[32, padded] logits and per-row (kind, T): flat-64 rows (identical, for the independence check),
    head + tail rows at several temperatures, one flat row over the whole vocabulary; padded ids = PAD_VALUE.
    batch 1: row 0 only samples, rows 1..31 are greedy (format_sampling_params padding)."""
    gen = torch.Generator().manual_seed(seed)
    logits = torch.full((BATCH_SIZE, padded), -30.0)
    kinds, temps = [], []
    flat64 = torch.full((vocab,), -30.0)
    flat64[(torch.arange(64) * (vocab // 64)) % vocab] = 0.0
    for r in range(BATCH_SIZE):
        if any(r in pair for pair in SAME_ROWS):
            logits[r, :vocab], kind, temp = flat64, "flat64", 1.0
        elif r == 30:
            logits[r, :vocab], kind, temp = torch.zeros(vocab), "flat", 1.0
        else:
            temp = (0.5, 0.8, 1.0, 1.3)[r % 4]
            logits[r, :vocab], kind = head_tail_row(gen, vocab, 24, -1.0 * temp, offset=r * 97), "head_tail"
        kinds.append(kind)
        temps.append(temp)
    logits[:, vocab:] = PAD_VALUE
    if batch == 1:
        # row 0 keeps a head + tail row; the greedy padding rows get a random argmax each
        logits[0, :vocab] = head_tail_row(gen, vocab, 24, -1.0, offset=11)
        kinds[0], temps[0] = "head_tail", 1.0
        for r in range(1, BATCH_SIZE):
            logits[r, :vocab] = torch.randn(vocab, generator=gen)
            kinds[r], temps[r] = "greedy", 0.0
    return logits.to(torch.bfloat16), kinds, temps


def new_generator(mesh_device, args):
    sg = SamplingGenerator(args=args, mesh_device=mesh_device, tt_ccl=None)
    sg.seed_manager.reset_seed(None, list(range(BATCH_SIZE)))
    return sg


def reset(sg, params: SamplingParams):
    clamp = not sg.tt_sampling.full_vocab_enabled
    sg.reset_sampling_params(format_sampling_params(params, BATCH_SIZE, clamp_top_k=clamp))


def draw(sg, tt_logits, steps: int, *, check_devices_every: int = 0) -> list[list[int]]:
    out = []
    for step in range(steps):
        sg.seed_manager.get_new_values()
        tt_tokens, _ = sg.sample(tt_logits, enable_trace=True)
        ttnn.synchronize_device(sg.mesh_device)
        if check_devices_every and step % check_devices_every == 0:
            views = all_device_tokens(tt_tokens)
            assert all(v == views[0] for v in views), f"step {step}: devices disagree: {views}"
        out.append(device_tokens(tt_tokens))
    return out


# --- format_sampling_params (host only) ---


def test_format_keeps_unbounded_top_k_only_when_asked():
    params = SamplingParams(temperature=[1.0, 0.0, 0.7, 1.0], top_k=[-1, 50, 0, 64], top_p=[1.0, 1.0, 1.0, 0.9])
    clamped = format_sampling_params(params, BATCH_SIZE)
    assert clamped.top_k[:4] == [32, 1, 32, 32]
    kept = format_sampling_params(params, BATCH_SIZE, clamp_top_k=False)
    assert kept.top_k[:4] == [NO_TOP_K, 1, NO_TOP_K, 64]
    assert kept.temperature[:4] == clamped.temperature[:4]
    assert kept.top_p[:4] == clamped.top_p[:4]
    assert kept.top_k[4:] == clamped.top_k[4:] == [1] * (BATCH_SIZE - 4)


# --- device tests ---


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", MESHES, indirect=True)
@pytest.mark.parametrize("device_params", FABRIC_DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("vocab_size", VOCABS)
# (pad_to, extra): 64 keeps the top-k path's single-device split tile-aligned (padded_vocab_size / 2); the wide case
# adds 16 whole padded tiles per device.
@pytest.mark.parametrize("pad_to, extra", [(64, 0), (512, 512)], ids=["tile_pad", "wide_pad"])
def test_full_vocab_ids_padding_and_device_agreement(mesh_device, vocab_size, pad_to, extra):
    """One dominant token per row (+40 over everything else) at ids on tile, core and shard boundaries: the draw
    must return exactly that global id on every device; padded ids hold PAD_VALUE and must never win."""
    args = make_args(mesh_device, vocab_size, pad_to=pad_to, extra=extra)
    tt_sampling = TTSampling(mesh_device=mesh_device, tt_ccl=None, args=args)
    sampler = tt_sampling.full_vocab_sampler
    shard_width = sampler.shard_width
    targets = [0, 31, 32, 33, vocab_size - 1, vocab_size - 32, vocab_size // 2]
    for shard in range(sampler.num_shards):
        for t0, n, id_base, cols in core_work(vocab_size, shard_width, shard, sampler.n_slots)[:3]:
            if n:
                targets += [id_base, id_base + (n - 1) * 32 + cols - 1]
        targets += [shard * shard_width - 1, shard * shard_width]
    targets = sorted({t for t in targets if 0 <= t < vocab_size})
    gen = torch.Generator().manual_seed(3)
    for start in range(0, len(targets), BATCH_SIZE):
        chunk = targets[start : start + BATCH_SIZE]
        chunk += [chunk[-1]] * (BATCH_SIZE - len(chunk))
        logits = torch.randn(BATCH_SIZE, args.padded_vocab_size, generator=gen)
        logits[:, vocab_size:] = PAD_VALUE
        for r, t in enumerate(chunk):
            logits[r, t] = 40.0
        tt_sampling.reset_params(
            k=torch.tensor([NO_TOP_K] * BATCH_SIZE),
            p=torch.ones(BATCH_SIZE),
            temp=torch.ones(BATCH_SIZE),
        )
        assert tt_sampling.full_vocab_sampling
        tt_logits = to_device_logits(logits.to(torch.bfloat16), mesh_device, args)
        tt_tokens, tt_log_probs = tt_sampling(tt_logits)
        assert tt_log_probs is None
        views = all_device_tokens(tt_tokens)
        for d, view in enumerate(views):
            assert view == chunk, f"device {d}: {view} != {chunk}"
        # the reference subtracted before the noise: every row's maximum over the real ids (40), not PAD_VALUE
        for d, ref in enumerate(ttnn.get_device_tensors(sampler.ref_tile)):
            ref = ttnn.to_torch(ref).reshape(BATCH_SIZE, 32)
            assert torch.equal(ref, torch.full_like(ref, 40.0)), f"device {d}: row maxima {ref[:, 0].tolist()}"
        ttnn.deallocate(tt_logits)


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1), _mesh((1, 4))], indirect=True)
@pytest.mark.parametrize("device_params", FABRIC_DEVICE_PARAMS, indirect=True)
def test_full_vocab_greedy_rows_bit_exact(mesh_device):
    """A batch mixing greedy (temperature 0) and default rows takes the full-vocab path; greedy rows return the
    argmax over the real vocabulary of the bf16 logits, lowest id on ties (ties planted across shards), also when
    the two top logits differ by less than the smallest normal FP32 number (greedy rows do not subtract M)."""
    vocab_size = 151936
    args = make_args(mesh_device, vocab_size)
    sg = new_generator(mesh_device, args)
    gen = torch.Generator().manual_seed(5)
    logits = torch.randn(BATCH_SIZE, args.padded_vocab_size, generator=gen).to(torch.bfloat16)
    logits[:, vocab_size:] = PAD_VALUE
    width = args.padded_vocab_size // args.cluster_shape[args.sampling_all_gather_axis]
    for r in range(0, BATCH_SIZE, 2):
        a = (r * 4099) % vocab_size
        b = min(a + width, vocab_size - 1)  # usually another shard
        logits[r, a] = logits[r, b] = 9.0  # exact tie: a must win
    for r in (28, 30):  # row maximum 0, as -0.0 at the lower id and +0.0 at a higher id (another shard): a must win
        a, b = 1000 + r, vocab_size - 1 - r
        logits[r, :vocab_size] = -logits[r, :vocab_size].abs() - 1.0
        logits[r, a], logits[r, b] = -0.0, 0.0
    # Adjacent bf16 values near the smallest normal number, the higher id strictly larger: b must win. Their gap
    # (2^-132, 2^-133) is below the smallest normal FP32 number, so logit - M would flush it to 0 (a tie, a wins).
    tiny = {
        22: (5000, 5001, 2.0**-126, (1 + 2.0**-7) * 2.0**-126),
        24: (0, 1, 2.0**-125, (1 + 2.0**-7) * 2.0**-125),
        26: (2000, vocab_size - 2000, -(1 + 2.0**-7) * 2.0**-125, -(2.0**-125)),  # another shard on 1x4
    }
    for r, (a, b, la, lb) in tiny.items():
        logits[r, :vocab_size] = -1.0
        logits[r, a], logits[r, b] = la, lb
        assert float(logits[r, a]) == la and float(logits[r, b]) == lb and lb > la
    temps = [0.0 if r % 2 == 0 else 1.0 for r in range(BATCH_SIZE)]
    reset(sg, openai_params(temperature=temps))
    assert sg.tt_sampling.full_vocab_sampling
    tt_logits = to_device_logits(logits, mesh_device, args)
    tokens = draw(sg, tt_logits, 3, check_devices_every=1)
    expected = torch.argmax(logits[:, :vocab_size].float(), dim=-1).tolist()  # first maximum = lowest id
    assert all(expected[r] == b for r, (_, b, _, _) in tiny.items())
    for step in tokens:
        for r in range(0, BATCH_SIZE, 2):
            assert step[r] == expected[r], f"greedy row {r}: {step[r]} != {expected[r]}"
        assert all(0 <= t < vocab_size for t in step)
    sg.reset_trace()


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", MESHES, indirect=True)
@pytest.mark.parametrize("device_params", TRACE_DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("vocab_size", [32000, 201088, 262144])
@pytest.mark.parametrize("batch", [1, 32])
def test_full_vocab_distribution(mesh_device, vocab_size, batch):
    """Statistical exactness over the whole vocabulary, traced decode (fresh noise on every replay)."""
    draws = 4000
    args = make_args(mesh_device, vocab_size)
    logits, kinds, temps = build_rows(vocab_size, args.padded_vocab_size, batch)
    sg = new_generator(mesh_device, args)
    n_rows = 1 if batch == 1 else BATCH_SIZE
    reset(sg, openai_params(n_rows, temperature=temps[:n_rows]))
    assert sg.tt_sampling.full_vocab_sampling
    tt_logits = to_device_logits(logits, mesh_device, args)
    t0 = time.perf_counter()
    tokens = torch.tensor(draw(sg, tt_logits, draws, check_devices_every=97))  # [draws, 32]
    logger.info(f"{draws} draws in {time.perf_counter() - t0:.1f} s (with token readback)")
    sg.reset_trace()

    assert int(tokens.min()) >= 0 and int(tokens.max()) < vocab_size, "padded or invalid id drawn"
    failures = []
    ref_gen = torch.Generator().manual_seed(NOISE_SEED)
    for r in range(BATCH_SIZE):
        row = tokens[:, r]
        if kinds[r] == "greedy":
            expected = int(torch.argmax(logits[r, :vocab_size].float()))
            assert bool((row == expected).all()), f"greedy row {r} not constant {expected}"
            continue
        p = ref_probs(logits[r], vocab_size, temps[r])
        counts = torch.bincount(row, minlength=vocab_size)
        z, dof = chi2_z(counts, p, draws)
        # mass outside the top-32 candidates (what the top-k path cannot draw)
        top32 = torch.topk(p, MAX_TOP_K).indices
        outside = torch.ones(vocab_size, dtype=torch.bool)
        outside[top32] = False
        tail_p = float(p[outside].sum())
        tail_z = binomial_z(int(outside[row].sum()), draws, tail_p)
        # total variation against torch.multinomial with the same number of draws
        tv = 0.5 * float((counts.double() / draws - p).abs().sum())
        refs = [
            0.5
            * float(
                (
                    torch.bincount(
                        torch.multinomial(p, draws, replacement=True, generator=ref_gen), minlength=vocab_size
                    )
                    / draws
                    - p
                )
                .abs()
                .sum()
            )
            for _ in range(TV_REFS)
        ]
        ref_mean = sum(refs) / len(refs)
        ref_std = (sum((x - ref_mean) ** 2 for x in refs) / (len(refs) - 1)) ** 0.5
        tv_z = (tv - ref_mean) / max(ref_std, 1e-4)
        logger.info(
            f"row {r} {kinds[r]} T={temps[r]}: chi2 z={z:+.2f} (dof {dof}), outside-top-32 mass {tail_p:.3f} "
            f"z={tail_z:+.2f}, TV={tv:.4f} vs multinomial {ref_mean:.4f}+-{ref_std:.4f}"
        )
        if abs(z) > Z_FAIL or abs(tail_z) > Z_FAIL or tv_z > Z_FAIL:
            failures.append((r, z, tail_z, tv_z))
        if kinds[r] == "flat":
            # occupancy of every (shard, noise core) range against its share of the vocabulary
            occ_z, occ_dof = occupancy_z(row, sg.tt_sampling.full_vocab_sampler, vocab_size, draws)
            logger.info(f"row {r} flat: (shard, core) occupancy chi2 z={occ_z:+.2f} (dof {occ_dof})")
            if abs(occ_z) > Z_FAIL:
                failures.append((r, "occupancy", occ_z))
    if batch == BATCH_SIZE:
        # identical rows draw independently: agreement rate = sum p^2
        p = ref_probs(logits[SAME_ROWS[0][0]], vocab_size, 1.0)
        agree_p = float((p * p).sum())
        for a, b in SAME_ROWS:
            agree = int((tokens[:, a] == tokens[:, b]).sum())
            z = binomial_z(agree, draws, agree_p)
            logger.info(f"rows {a},{b}: agree {agree}/{draws} vs {agree_p * draws:.0f} expected, z={z:+.2f}")
            if abs(z) > Z_FAIL:
                failures.append(((a, b), "independence", z))
    assert not failures, f"statistical failures: {failures}"


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1), _mesh((1, 4))], indirect=True)
@pytest.mark.parametrize("device_params", TRACE_DEVICE_PARAMS, indirect=True)
def test_full_vocab_noise_state_and_trace_replay(mesh_device):
    """The per-core seeds reach the device unchanged (uint32), every launch advances the device-side counter by
    one (trace replays included, no host writes) and replays draw different tokens."""
    vocab_size = 128256
    args = make_args(mesh_device, vocab_size)
    sg = new_generator(mesh_device, args)
    sampler = sg.tt_sampling.full_vocab_sampler
    for d, coord in enumerate(mesh_coords(args.cluster_shape)):
        state = ttnn.to_torch(ttnn.get_device_tensors(sampler.state)[d]).reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF
        seeds = core_base_seeds(sampler.base_seed, sampler.shard_of[coord], sampler.group_of[coord], sampler.n_slots)
        assert state[:, 0].tolist() == seeds, f"device {d}: core seeds changed on upload"
        assert state[:, 1].tolist() == [0] * sampler.n_slots

    logits = torch.zeros(BATCH_SIZE, args.padded_vocab_size)  # uniform rows: every draw is fresh noise
    logits[:, vocab_size:] = PAD_VALUE
    reset(sg, openai_params())
    tt_logits = to_device_logits(logits.to(torch.bfloat16), mesh_device, args)
    draw(sg, tt_logits, 2)  # compile + capture + first replay

    def counters():
        t = ttnn.to_torch(ttnn.get_device_tensors(sampler.state)[0]).reshape(-1, 16).to(torch.int64)
        return (t[:, 1] & 0xFFFFFFFF).tolist()

    before = counters()
    steps = 50
    tokens = draw(sg, tt_logits, steps, check_devices_every=10)
    after = counters()
    busy = [n > 0 for _, n, _, _ in core_work(vocab_size, sampler.shard_width, 0, sampler.n_slots)]
    for slot, (b, a) in enumerate(zip(before, after)):
        assert a - b == (steps if busy[slot] else 0), f"core {slot}: counter {b} -> {a}, expected +{steps}"
    distinct = len({tuple(t) for t in tokens})
    assert distinct == steps, f"only {distinct} distinct token vectors in {steps} replays"
    sg.reset_trace()


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1)], indirect=True)
def test_full_vocab_routing(mesh_device):
    """Which batches take the full-vocab path, and that the switch is off by default."""
    vocab_size = 32000
    args = make_args(mesh_device, vocab_size)
    sg = new_generator(mesh_device, args)
    tts = sg.tt_sampling

    def route(params):
        reset(sg, params)
        return tts.full_vocab_sampling

    assert route(openai_params())  # temperature 1, top_p 1, no top_k
    assert route(openai_params(top_k=0))
    assert route(openai_params(top_k=vocab_size))
    assert route(openai_params(temperature=[0.0] * 16 + [0.7] * 16))
    assert not route(openai_params(top_k=50))
    assert not route(openai_params(temperature=[0.0] * BATCH_SIZE))  # all greedy: argmax path
    mixed = openai_params()
    mixed.top_k[3] = 40
    assert not route(mixed)
    top_p = openai_params()
    top_p.top_p[7] = 0.9
    assert not route(top_p)
    seeded = replace(openai_params(), seed=[None] * 5 + [1234] + [None] * (BATCH_SIZE - 6))
    assert not route(seeded)

    off = SamplingGenerator(
        args=make_args(mesh_device, vocab_size, full_vocab=False), mesh_device=mesh_device, tt_ccl=None
    )
    assert off.tt_sampling.full_vocab_sampler is None and not off.tt_sampling.full_vocab_enabled
    reset(off, openai_params())
    assert not off.tt_sampling.full_vocab_sampling


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1)], indirect=True)
def test_full_vocab_constructor_params_and_tensor_checks(mesh_device, expect_error):
    """The constructor's k / p / temp select the path like reset_params does; logits and token tensors the kernels
    cannot read or write raise before any program runs."""
    vocab_size = 32000
    args = make_args(mesh_device, vocab_size)
    ones = torch.ones(BATCH_SIZE)

    def built(k):
        return TTSampling(
            mesh_device=mesh_device, tt_ccl=None, args=args, k=torch.full((BATCH_SIZE,), k), p=ones, temp=ones
        )

    assert not TTSampling(mesh_device=mesh_device, tt_ccl=None, args=args).full_vocab_sampling  # default: greedy
    assert not built(50).full_vocab_sampling
    tts = built(NO_TOP_K)
    assert tts.full_vocab_sampling

    sampler = tts.full_vocab_sampler
    logits = torch.zeros(BATCH_SIZE, args.padded_vocab_size)
    logits[:, 123] = 40.0
    tt_logits = to_device_logits(logits.to(torch.bfloat16), mesh_device, args)
    for lead in ((2, 1), (1, 2)):
        stacked = ttnn.from_torch(
            torch.zeros(*lead, BATCH_SIZE, args.padded_vocab_size),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        with expect_error(ValueError, "tile logits"):
            sampler(stacked)

    def tokens(dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, BATCH_SIZE),
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=memory_config,
        )

    with expect_error(ValueError, "uint32 / int32"):
        sampler(tt_logits, tokens(ttnn.bfloat16))
    # the token row split over two cores (16 tokens, 64 bytes each): the pick kernel writes all 32 to one page
    two_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))])
    width_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(two_cores, [1, BATCH_SIZE // 2], ttnn.ShardOrientation.ROW_MAJOR),
    )
    with expect_error(ValueError, "interleaved"):
        sampler(tt_logits, tokens(ttnn.uint32, width_sharded))
    for dtype, memory_config in (
        (ttnn.uint32, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.int32, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.uint32, ttnn.L1_MEMORY_CONFIG),
    ):
        out = tokens(dtype, memory_config)
        sampler(tt_logits, out)
        assert device_tokens(out) == [123] * BATCH_SIZE, f"{dtype}: tokens not written into the given tensor"
    # same shape, layout and dtype with 16 x 32 tiles (half the bytes per tile), after a program is already bound
    half_tiles = to_device_logits(logits.to(torch.bfloat16), mesh_device, args, tile=ttnn.Tile([16, 32]))
    with expect_error(ValueError, "32 x 32"):
        sampler(half_tiles)
    # and at the address of the logits the bound program reads (the allocator reuses the freed buffer)
    bound_addr = tt_logits.buffer_address()
    ttnn.deallocate(half_tiles)
    ttnn.deallocate(tt_logits)
    reused = to_device_logits(logits.to(torch.bfloat16), mesh_device, args, tile=ttnn.Tile([16, 32]))
    logger.info(
        f"16 x 32 logits at {reused.buffer_address():#x}, bound program at {bound_addr:#x}: "
        f"same address {reused.buffer_address() == bound_addr}"
    )
    with expect_error(ValueError, "32 x 32"):
        sampler(reused)


# Common logit offsets. Without the row maximum subtracted, FP32 scores at 2^24 are on a grid of 2 and at 2^30 on a
# grid of 128, which rounds the whole noise range (-2.8 to 22.2) away: a flat row always drew its lowest id.
FLAT_OFFSETS = [0.0, 1000.0, -4096.0, 2.0**14, 2.0**24, -(2.0**24), 2.0**30, -(2.0**30)]
# head + tail rows keep their shape on the FP32 grid up to 2^24 (at 2^30 they become flat rows)
HEAD_TAIL_OFFSETS = [0.0, 64.0, -1000.0, 4096.0, 2.0**14, -(2.0**20), 2.0**24, -(2.0**24)]


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1), _mesh((1, 4))], indirect=True)
@pytest.mark.parametrize("device_params", TRACE_DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16], ids=["fp32", "bf16"])
def test_full_vocab_common_offset(mesh_device, dtype):
    """The same constant added to a row's logits leaves softmax unchanged, and must leave the draw unchanged too.
    Offsets up to +-2^30: flat rows (a bias to low ids, one shard or one core shows in the occupancy) and head + tail
    rows at T 1 and 0.5 (chi-square against the exact distribution of the offset row, after rounding to dtype)."""
    draws = 2000
    vocab_size = 32000
    args = make_args(mesh_device, vocab_size)
    gen = torch.Generator().manual_seed(11)
    bases = {
        "flat": torch.zeros(vocab_size),
        "head_tail": head_tail_row(gen, vocab_size, 24, -1.0, offset=5),
        "head_tail_cold": head_tail_row(gen, vocab_size, 24, -0.5, offset=7),
    }
    groups = (("flat", 1.0), ("head_tail", 1.0), ("head_tail_cold", 0.5), ("flat", 0.5))
    logits = torch.full((BATCH_SIZE, args.padded_vocab_size), PAD_VALUE)
    kinds, temps, offsets = [], [], []
    for r in range(BATCH_SIZE):
        kind, temp = groups[r // len(FLAT_OFFSETS)]
        offset = (FLAT_OFFSETS if kind == "flat" else HEAD_TAIL_OFFSETS)[r % len(FLAT_OFFSETS)]
        logits[r, :vocab_size] = bases[kind] + offset
        kinds.append(kind)
        temps.append(temp)
        offsets.append(offset)
    logits = logits.to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32).float()  # what the device holds
    sg = new_generator(mesh_device, args)
    reset(sg, openai_params(BATCH_SIZE, temperature=temps))
    assert sg.tt_sampling.full_vocab_sampling
    tt_logits = to_device_logits(logits, mesh_device, args, dtype=dtype)
    tokens = torch.tensor(draw(sg, tt_logits, draws, check_devices_every=97))  # [draws, 32]
    sg.reset_trace()

    assert int(tokens.min()) >= 0 and int(tokens.max()) < vocab_size, "padded or invalid id drawn"
    sampler = sg.tt_sampling.full_vocab_sampler
    failures = []
    for r in range(BATCH_SIZE):
        row = tokens[:, r]
        if kinds[r] == "flat":
            z, dof = occupancy_z(row, sampler, vocab_size, draws)
        else:
            p = ref_probs(logits[r], vocab_size, temps[r])
            z, dof = chi2_z(torch.bincount(row, minlength=vocab_size), p, draws)
        logger.info(f"row {r} {kinds[r]} T={temps[r]} offset {offsets[r]:+g}: chi2 z={z:+.2f} (dof {dof})")
        if abs(z) > Z_FAIL:
            failures.append((r, kinds[r], offsets[r], z))
    assert not failures, f"statistical failures: {failures}"


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1), _mesh((1, 4))], indirect=True)
@pytest.mark.parametrize("device_params", TRACE_DEVICE_PARAMS, indirect=True)
def test_full_vocab_temperature_range_ends(mesh_device):
    """The ends of the temperature range the path takes (full_vocab.MIN_TEMPERATURE / MAX_TEMPERATURE, 2^-64 and
    2^64), with logits as far apart as bf16 allows. No overflow or underflow may change the draw:
    * T = 2^64, one token at +2^127, all others at -2^127: logit - M overflows, and softmax gives the others
      exp(-2^64) = 0 too, so the draw is that token every time;
    * T = 2^-64, one token 2 above all others: the draw is that token every time;
    * flat rows at T = 2^64 and T = 2^-64: T * G must neither overflow nor flush to zero, so the draw stays uniform
      (occupancy of the (shard, core) id ranges; a flushed noise would always draw the lowest id)."""
    draws = 1000
    vocab_size = 32000
    args = make_args(mesh_device, vocab_size)
    gen = torch.Generator().manual_seed(13)
    logits = torch.full((BATCH_SIZE, args.padded_vocab_size), PAD_VALUE)
    groups = (("overflow", 2.0**64), ("cold_one", 2.0**-64), ("flat", 2.0**64), ("flat", 2.0**-64))
    kinds, temps, expected = [], [], {}
    for r in range(BATCH_SIZE):
        kind, temp = groups[r // 8]
        if kind == "overflow":
            logits[r, :vocab_size] = -(2.0**127)
            expected[r] = (r * 3989) % vocab_size
            logits[r, expected[r]] = 2.0**127
        elif kind == "cold_one":
            logits[r, :vocab_size] = torch.randn(vocab_size, generator=gen).clamp(-6.0, 6.0)
            expected[r] = (r * 7919) % vocab_size
            logits[r, expected[r]] = 8.0
        else:
            logits[r, :vocab_size] = 0.0
        kinds.append(kind)
        temps.append(temp)
    sg = new_generator(mesh_device, args)
    reset(sg, openai_params(BATCH_SIZE, temperature=temps))
    assert sg.tt_sampling.full_vocab_sampling
    tt_logits = to_device_logits(logits, mesh_device, args)
    tokens = torch.tensor(draw(sg, tt_logits, draws, check_devices_every=97))  # [draws, 32]
    sg.reset_trace()

    assert int(tokens.min()) >= 0 and int(tokens.max()) < vocab_size, "padded or invalid id drawn"
    sampler = sg.tt_sampling.full_vocab_sampler
    failures = []
    for r in range(BATCH_SIZE):
        row = tokens[:, r]
        if r in expected:
            wrong = int((row != expected[r]).sum())
            logger.info(f"row {r} {kinds[r]} T={temps[r]:g}: {wrong} of {draws} draws not {expected[r]}")
            if wrong:
                failures.append((r, kinds[r], f"{wrong} draws not {expected[r]}"))
        else:
            z, dof = occupancy_z(row, sampler, vocab_size, draws)
            logger.info(f"row {r} flat T={temps[r]:g}: occupancy z={z:+.2f} (dof {dof}), lowest id {int(row.min())}")
            if abs(z) > Z_FAIL:
                failures.append((r, kinds[r], z))
    assert not failures, f"failures: {failures}"


@BLACKHOLE_ONLY
@pytest.mark.parametrize("mesh_device", [_mesh(1), _mesh((1, 4))], indirect=True)
@pytest.mark.parametrize("device_params", TRACE_DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("vocab_size", [128256, 201088])
def test_full_vocab_timing(mesh_device, vocab_size):
    """Device time per traced draw: full-vocab path vs the top-k path on the same logits (logged; the bound
    only catches a pathological slowdown)."""
    args = make_args(mesh_device, vocab_size)
    sg = new_generator(mesh_device, args)
    gen = torch.Generator().manual_seed(9)
    logits = torch.randn(BATCH_SIZE, args.padded_vocab_size, generator=gen).to(torch.bfloat16)
    tt_logits = to_device_logits(logits, mesh_device, args)
    steps = 200
    results = {}
    for name, params in (("full_vocab", openai_params()), ("top_k_32", openai_params(top_k=32))):
        reset(sg, params)
        assert sg.tt_sampling.full_vocab_sampling == (name == "full_vocab")
        for _ in range(3):
            sg.sample(tt_logits, enable_trace=True)
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(steps):
            sg.sample(tt_logits, enable_trace=True)
        ttnn.synchronize_device(mesh_device)
        results[name] = (time.perf_counter() - t0) / steps * 1e3
    logger.info(
        f"mesh {tuple(mesh_device.shape)}, vocab {vocab_size}: full-vocab {results['full_vocab']:.3f} ms/draw, "
        f"top-k {results['top_k_32']:.3f} ms/draw (host-paced trace replays, 32 rows)"
    )
    sg.reset_trace()
    assert results["full_vocab"] < 10.0
