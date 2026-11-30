# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gumbel-coupled speculative decoding of sampled requests (TEN-146, tt/gumbel_coupling.py): host tests, no device.

The scheme, emulated in pure torch on small random "models" (a target p and a drafter q, each a function of the
prefix), with the implementation's own pick (gumbel_coupling.full_pick: the fp32 cut, the token-keyed noise):
- exactness: the speculative tokens equal the non-speculative coupled draws of the same requests bit for bit, for
  k = 1..4, with a good drafter, a bad drafter, and the shipped shape (draft 1 coupled, the chain greedy);
- the distribution: the emitted tokens (pairs of consecutive tokens) follow the target's filtered distribution
  (chi-square), with the speculative loop's acceptance mixing in;
- the key: noise keyed by the absolute token index is what makes it exact; keying it by the depth in the step gives
  other tokens than the non-speculative run, keying it by the slot (one noise vector for every index) biases the
  pairs (the chi-square rejects it).
The noise: token_bits equals an independent integer implementation of the hash; per key iid standard Gumbel over ids
(Kolmogorov-Smirnov), bounded, a bijection of the ids; token_draw matches the device distribution (chi-square); the
token-keyed noise couples two distributions whatever their candidates' order (the rank-keyed noise of TEN-148 does
not).
The device op chains on fake mesh tensors (tests/test_device_sampling.py's fakes plus the uint32 ops): DeviceSampler
(draw="token", users = n * cols token-major rows) draws exactly the host emulation's tokens, greedy rows keep their
greedy ids in a mixed batch; CoupledRows writes both families' keys at p + j + 1 / p + j + 2; the read-back layout.
The traced gumbel step (SlotVerifyTrace on stubbed ttnn): replays the gumbel verify and MTP traces, one wait and one
read, then the greedy accept trace and the deferred chain; a flagged row is re-drawn from the full logits and that step
accepts on the host; an all-greedy step keeps the greedy traces; a request the device draw does not serve is refused.
"""

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import test_device_sampling as tds
from models.demos.qwen38_flash_next.tests.test_device_sampling import (  # noqa: F401 - fake_mesh: a fixture
    CHIPS,
    GENERATION_CONFIG,
    PARAMS,
    PART,
    K,
    MeshTensor,
    chi_square_pvalue,
    fake_mesh,
)
from models.demos.qwen38_flash_next.tt import device_sampling as ds
from models.demos.qwen38_flash_next.tt import gumbel_coupling as gc
from models.demos.qwen38_flash_next.tt import spec_trace
from models.demos.qwen38_flash_next.tt.device_sampling import (
    DRAW_WIDTH,
    TOKEN_GUMBEL_BOUND,
    DeviceSampler,
    NoiseBases,
    device_distribution,
    fp32_cut,
    key_words,
    step_key,
    token_bits,
    token_draw,
    token_gumbel,
)
from models.demos.qwen38_flash_next.tt.model import greedy_merge_host
from models.demos.qwen38_flash_next.tt.sampling import SlotRequest, TokenSampler, UserParams
from models.demos.qwen38_flash_next.tt.spec_sampling import VerifySampling
from models.demos.qwen38_flash_next.tt.spec_trace import SAMPLED, SlotVerifyTrace

# ------------------------------------------------------------------------------------- the scheme, in pure torch

VOCAB = 48
TABLE = 101


class ToyModel:
    """A next-token distribution over VOCAB ids as a function of the last two tokens: logits from a fixed random table
    (scale: how peaked). A drafter is the target's table plus a perturbation (good) or another table (bad)."""

    def __init__(self, seed, scale=2.5, base=None, noise=0.0):
        g = torch.Generator().manual_seed(seed)
        own = torch.randn(TABLE, VOCAB, generator=g) * scale
        self.table = own if base is None else base.table + noise * own

    def logits(self, prefix):
        return self.table[(prefix[-1] * 31 + prefix[-2] * 7) % TABLE]


TARGET = ToyModel(1)
GOOD = ToyModel(2, base=TARGET, noise=0.25)  # close to the target: long accepted runs
BAD = ToyModel(3)  # unrelated: mostly rejected


def absolute_key(base, index, depth):
    return step_key(base, index)


def depth_key(base, index, depth):  # wrong: keyed by the row's depth in the step
    return step_key(base, depth)


def slot_key(base, index, depth):  # wrong: one noise vector per request
    return step_key(base, 0)


def plain(prompt, n, params, base, key_of=absolute_key):
    """Non-speculative coupled sampling: token at index t = full_pick(p(prefix), key(t))."""
    seq = list(prompt)
    while len(seq) < len(prompt) + n:
        t = len(seq)
        seq.append(gc.full_pick(TARGET.logits(seq), params, key_of(base, t, 0)))
    return seq[len(prompt) :]


def speculative(prompt, n, params, base, k, drafter, key_of=absolute_key, greedy_chain=False):
    """The coupled verify step as the implementation runs it: drafts d_1..d_k (d_i at index p + i: the drafter's
    coupled pick, or its argmax for i >= 2 with greedy_chain), the target's pick of every verify row j (index p + j + 1,
    the prefix with d_1..d_j), the greedy accept (keep while d_{j+1} == pick_j), emit pick_0..pick_a. Returns (tokens,
    tokens per step)."""
    seq, steps = list(prompt), 0
    while len(seq) < len(prompt) + n:
        p = len(seq) - 1  # the last emitted token's index (input 0)
        drafts = []
        for i in range(1, k + 1):
            logits = drafter.logits(seq + drafts)
            if greedy_chain and i >= 2:
                drafts.append(int(logits.argmax()))
            else:
                drafts.append(gc.full_pick(logits, params, key_of(base, p + i, i)))
        picks = [
            gc.full_pick(TARGET.logits(seq + drafts[:j]), params, key_of(base, p + j + 1, j)) for j in range(k + 1)
        ]
        a = 0
        while a < k and drafts[a] == picks[a]:
            a += 1
        seq += picks[: a + 1]
        steps += 1
    out = seq[len(prompt) : len(prompt) + n]
    return out, len(seq[len(prompt) :]) / steps


PROMPT = [5, 17]
PARAM_SETS = [GENERATION_CONFIG, UserParams(temperature=0.7, top_k=20, top_p=0.8), UserParams(temperature=1.5, top_k=8)]


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("drafter", ["good", "bad"])
@pytest.mark.parametrize("greedy_chain", [False, True], ids=["coupled chain", "greedy chain"])
def test_speculative_tokens_equal_the_plain_coupled_draws(k, drafter, greedy_chain):
    model = {"good": GOOD, "bad": BAD}[drafter]
    for i, params in enumerate(PARAM_SETS):
        base = ds.request_base(1000 + i, None)
        ref = plain(PROMPT, 40, params, base)
        out, rate = speculative(PROMPT, 40, params, base, k, model, greedy_chain=greedy_chain)
        assert out == ref, f"k={k} {drafter} {params}: speculative != plain"
        if drafter == "good" and not greedy_chain and k >= 2:
            assert rate > 1.5, f"a good drafter is accepted (tokens/step {rate:.2f})"


def test_a_good_drafter_is_accepted_more_than_a_bad_one():
    params = GENERATION_CONFIG
    good = np.mean([speculative(PROMPT, 30, params, ds.request_base(s, None), 3, GOOD)[1] for s in range(20)])
    bad = np.mean([speculative(PROMPT, 30, params, ds.request_base(s, None), 3, BAD)[1] for s in range(20)])
    assert good > bad + 0.5, f"tokens/step good {good:.2f}, bad {bad:.2f}"


def _pair_counts(gen, params, draws):
    """Counts of the first two emitted tokens (t1, t2) over `draws` request seeds -> counts [VOCAB * VOCAB]."""
    counts = torch.zeros(VOCAB * VOCAB, dtype=torch.float64)
    for s in range(draws):
        t1, t2 = gen(ds.request_base(s, None))
        counts[t1 * VOCAB + t2] += 1
    return counts


def _pair_reference(params):
    """The target's joint distribution of the first two tokens: p(t1 | prompt) p(t2 | prompt, t1), the fp32 cut's."""

    def dist(prefix):
        logits = TARGET.logits(prefix)
        order = torch.argsort(logits, descending=True, stable=True)[:DRAW_WIDTH]
        out = torch.zeros(VOCAB, dtype=torch.float64)
        out[order] = device_distribution(logits[order], params.temperature, params.top_k, params.top_p)
        return out

    first = dist(PROMPT)
    joint = torch.zeros(VOCAB, VOCAB, dtype=torch.float64)
    for t1 in first.nonzero().flatten().tolist():
        joint[t1] = first[t1] * dist(PROMPT + [t1])
    return joint.reshape(-1)


PAIR_PARAMS = UserParams(temperature=1.0, top_k=5, top_p=0.95)  # few cells: a sharp chi-square
PAIR_DRAWS = 4000


@pytest.mark.parametrize("k", [1, 3])
def test_the_emitted_pairs_follow_the_target(k):
    def gen(base):
        return speculative(PROMPT, 2, PAIR_PARAMS, base, k, GOOD)[0][:2]

    pvalue = chi_square_pvalue(_pair_counts(gen, PAIR_PARAMS, PAIR_DRAWS), _pair_reference(PAIR_PARAMS))
    assert pvalue > 1e-3, f"k={k}: the emitted pairs vs the target's joint distribution, p {pvalue}"


def test_noise_keyed_by_depth_is_not_the_plain_run():
    params = GENERATION_CONFIG
    differ = 0
    for s in range(10):
        base = ds.request_base(s, None)
        ref = plain(PROMPT, 30, params, base)
        assert speculative(PROMPT, 30, params, base, 3, GOOD, key_of=absolute_key)[0] == ref
        differ += speculative(PROMPT, 30, params, base, 3, GOOD, key_of=depth_key)[0] != ref
    assert differ >= 8, f"depth keying gave the plain run's tokens for {10 - differ} of 10 requests"


def test_noise_keyed_by_slot_biases_the_output():
    """One noise vector for every index (the slot's): consecutive tokens are correlated; the pairs' chi-square
    rejects it, while the absolute-index keying passes the same test (test_the_emitted_pairs_follow_the_target)."""

    def gen(base):
        return speculative(PROMPT, 2, PAIR_PARAMS, base, 3, GOOD, key_of=slot_key)[0][:2]

    pvalue = chi_square_pvalue(_pair_counts(gen, PAIR_PARAMS, PAIR_DRAWS), _pair_reference(PAIR_PARAMS))
    assert pvalue < 1e-6, f"slot keying should be rejected, p {pvalue}"


# ---------------------------------------------------------------------------------------------------- the noise


def _lowbias32_int(x):
    """lowbias32 (improved constants) on a python int: an independent implementation of mix32_np."""
    m = 0xFFFFFFFF
    x &= m
    x ^= x >> 16
    x = (x * 0x21F0AAAD) & m
    x ^= x >> 15
    x = (x * 0x735A2D97) & m
    x ^= x >> 15
    return x


def test_token_bits_equal_an_independent_implementation():
    keys = [step_key(ds.request_base(s, None), 1000 + s) for s in range(20)]
    lo, hi = key_words(keys)
    for i, key in enumerate(keys):
        assert int(lo[i]) == key & ds.KEY_WORD_MASK and int(hi[i]) == (key >> 31) & ds.KEY_WORD_MASK
        assert int(lo[i]) < 1 << 31 and int(hi[i]) < 1 << 31, "31-bit words: the int32 upload keeps them"
        ids = [0, 1, 7, 62_079, 62_080, 248_319]
        got = token_bits(lo[i], hi[i], ids)
        want = [_lowbias32_int(_lowbias32_int(t ^ int(lo[i])) ^ int(hi[i])) for t in ids]
        assert got.tolist() == want


def test_the_token_noise_is_iid_gumbel_bounded_and_a_bijection():
    lo, hi = key_words([step_key(12345, 77)])
    ids = np.arange(200_000)
    bits = token_bits(lo[0], hi[0], ids)
    assert len(np.unique(bits)) == ids.size, "distinct ids: distinct hashes (a bijection per key)"
    g = token_gumbel(lo[0], hi[0], ids).double()
    assert g.abs().max() < TOKEN_GUMBEL_BOUND + 1e-3
    euler = 0.5772156649
    assert abs(float(g.mean()) - euler) < 0.01 and abs(float(g.var()) - np.pi**2 / 6) < 0.02
    # Kolmogorov-Smirnov against the Gumbel CDF exp(-exp(-x)), over ids and over keys
    for sample in (g[:20_000], _over_keys()):
        x = torch.sort(sample).values
        cdf = torch.exp(-torch.exp(-x))
        n = x.numel()
        d = float(torch.maximum(torch.arange(1, n + 1) / n - cdf, cdf - torch.arange(n) / n).abs().max())
        assert d < 1.63 / n**0.5, f"KS distance {d} (1 % level {1.63 / n ** 0.5})"
    # neighbouring ids / keys are not correlated
    assert abs(float(torch.corrcoef(torch.stack([g[:-1], g[1:]]))[0, 1])) < 0.01


def _over_keys():
    keys = [step_key(999, t) for t in range(20_000)]
    lo, hi = key_words(keys)
    return token_gumbel(lo, hi, np.full(len(keys), 4242)).double()


@pytest.mark.parametrize("p", PARAMS, ids=lambda p: f"T{p.temperature}-k{p.top_k}-p{p.top_p}")
def test_the_token_draw_follows_the_device_distribution(p):
    g = torch.Generator().manual_seed(3)
    vals = torch.randn(CHIPS * K, generator=g) * 2.5 + 20
    ids = torch.randperm(4 * PART, generator=g)[: CHIPS * K]
    masked, order = fp32_cut(vals, p.temperature, p.top_k, p.top_p)
    draws = 20_000
    keys = [step_key(55, 100 + s) for s in range(draws)]
    pos = token_draw(masked[None].expand(draws, -1), ids[order][None].expand(draws, -1), keys)
    counts = torch.bincount(order[pos], minlength=vals.numel()).double()
    ref = device_distribution(vals, p.temperature, p.top_k, p.top_p)
    assert float(counts[ref == 0].sum()) == 0, "a token outside the kept set"
    assert chi_square_pvalue(counts, ref) > 1e-4


def test_the_token_noise_couples_two_distributions_whatever_their_order():
    """The same distribution with its candidates in another order (another chip split, ties): the token-keyed draw
    picks the same token every time; TEN-148's rank-keyed noise would not (its noise follows the sorted position)."""
    g = torch.Generator().manual_seed(4)
    vals = torch.randn(64, generator=g) + 5
    vals[:8] = 7.0  # exact ties: the sort's order among them is arbitrary
    ids = torch.randperm(10_000, generator=g)[:64]
    perm = torch.randperm(64, generator=g)
    p = GENERATION_CONFIG
    for t in range(200):
        key = step_key(77, t)
        masked, order = fp32_cut(vals, p.temperature, p.top_k, p.top_p)
        masked2, order2 = fp32_cut(vals[perm], p.temperature, p.top_k, p.top_p)
        a = ids[order][token_draw(masked, ids[order], key)]
        b = ids[perm][order2][token_draw(masked2, ids[perm][order2], key)]
        assert int(a) == int(b)


def test_full_pick_equals_the_draw_over_covering_candidates():
    """The coverage fallback (full_pick over the full logits) draws what the device draw does over candidates that
    hold every kept logit."""
    g = torch.Generator().manual_seed(6)
    logits = torch.randn(4 * PART, generator=g) * 3
    top = torch.argsort(logits, descending=True, stable=True)[: CHIPS * K]
    for p in PARAMS:
        for t in range(50):
            key = step_key(9, t)
            masked, order = fp32_cut(logits[top], p.temperature, p.top_k, p.top_p)
            want = int(top[order][token_draw(masked, top[order], key)])
            assert gc.full_pick(logits, p, key) == want


def test_indices_of_the_row_families():
    start = torch.tensor([[10, 20], [30, 40]])
    v = gc.verify_indices(start, 3, 2)
    assert v.tolist() == [[11, 21, 12, 22, 13, 23], [31, 41, 32, 42, 33, 43]], "row j * cols + c: p_c + j + 1"
    assert torch.equal(gc.mtp_indices(start, 3, 2), v + 1), "the head's row j proposes p + j + 2"


def test_coupled_requests():
    greedy = SlotRequest(0, UserParams())
    sampled = SlotRequest(1, GENERATION_CONFIG)
    assert gc.coupled_requests({(0, 0): greedy, (0, 1): sampled}) == {(0, 1): GENERATION_CONFIG}
    assert gc.coupled_requests({(0, 0): greedy}) == {}
    for bad in (
        UserParams(temperature=1.0, top_k=0),
        UserParams(temperature=1.0, top_k=64),
        UserParams(temperature=1.0, top_k=20, repetition_penalty=1.1),
        UserParams(temperature=1.0, top_k=20, logprobs=True),
    ):
        assert gc.coupled_requests({(0, 0): sampled, (0, 1): SlotRequest(2, bad)}) is None


def test_generator_coupled_takes_a_list_of_params():
    """Generator.coupled on a plain list of UserParams (bench_spec, generate_sampled's first tokens)."""
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    gen = SimpleNamespace(model=SimpleNamespace(spec_gumbel=True))
    coupled = Qwen38FlashNextGenerator.coupled
    assert coupled(gen, [GENERATION_CONFIG, UserParams()]) is True
    assert coupled(gen, [UserParams(temperature=1.0, top_k=0)]) is False, "top_k off: the device draw cannot serve it"
    assert not coupled(SimpleNamespace(model=SimpleNamespace(spec_gumbel=False)), [GENERATION_CONFIG])


# ------------------------------------------------------------------------- the device op chains on fake meshes


@pytest.fixture
def int_mesh(fake_mesh, monkeypatch):  # noqa: F811 - the imported fixture
    """tests/test_device_sampling.py's fake mesh plus the uint32 ops of the token noise (each on TILE, wrapping as
    the device's), ttnn.log, and slices of ROW_MAJOR tensors."""
    TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    float_multiply, float_slice = ttnn.multiply, ttnn.slice
    m32 = (1 << 32) - 1

    def u32(a, b, op):
        assert a.layout == b.layout == TILE and a.dtype == b.dtype == ttnn.uint32, "uint32 TILE operands"
        return MeshTensor(op(a.data.long(), b.data.long()) & m32, TILE, ttnn.uint32)

    def multiply(a, b, memory_config=None, dtype=None):
        if getattr(a, "dtype", None) == ttnn.uint32:
            return u32(a, b, lambda x, y: (x * y) & m32)  # int64 holds the 64-bit product of two 32-bit values
        return float_multiply(a, b, memory_config=memory_config, dtype=dtype)

    def tslice(t, start, end):
        if t.layout == TILE:
            return float_slice(t, start, end)
        sl = tuple(slice(a, b) for a, b in zip(start, end))
        return MeshTensor(t.data[(slice(None), slice(None)) + sl].clone(), RM, t.dtype)

    def log(t, memory_config=None):
        assert t.layout == TILE and t.dtype == ttnn.float32
        return MeshTensor(torch.log(t.data), TILE, ttnn.float32)

    def to_mesh(self, name, values):  # as the fake's upload, with users rows per mesh row
        dtype, layout, shape = self._layout(name)
        per_chip = values.reshape(self.rows, *shape(self.users))
        data = per_chip[:, None].expand(self.rows, self.cols, *per_chip.shape[1:]).clone()
        return MeshTensor(data.to(torch.int64) if dtype == ttnn.uint32 else data.float(), layout, dtype)

    def write(self, name, values):
        fake_mesh.writes.append(name)
        self.tensors[name].data = to_mesh(self, name, values).data

    monkeypatch.setattr(DeviceSampler, "_upload", to_mesh)
    monkeypatch.setattr(DeviceSampler, "_write", write)
    monkeypatch.setattr(ttnn, "multiply", multiply)
    monkeypatch.setattr(ttnn, "bitwise_xor", lambda a, b: u32(a, b, torch.bitwise_xor))
    monkeypatch.setattr(ttnn, "bitwise_or", lambda a, b: u32(a, b, torch.bitwise_or))
    monkeypatch.setattr(ttnn, "logical_right_shift", lambda a, b: u32(a, b, torch.bitwise_right_shift))
    monkeypatch.setattr(ttnn, "slice", tslice)

    def concat(tensors, dim, memory_config=None):  # any layout (the key stack's rotation is on uint32 TILE)
        assert dim == -1 and all(x.layout == tensors[0].layout and x.dtype == tensors[0].dtype for x in tensors)
        return MeshTensor(torch.cat([x.data for x in tensors], dim=-1), tensors[0].layout, tensors[0].dtype)

    def copy(src, dst):
        assert src.data.shape == dst.data.shape and src.layout == dst.layout and src.dtype == dst.dtype
        dst.data = src.data.clone()

    monkeypatch.setattr(ttnn, "log", log)
    monkeypatch.setattr(ttnn, "concat", concat)
    monkeypatch.setattr(ttnn, "copy", copy)
    return fake_mesh


ROWS = tds.ROWS
N = 4  # verify rows per user (k = 3)


def _family_candidates(g, users, per_chip=K):
    """Candidates of `users` rows per mesh row (token-major), as _candidates_device gives them per chip -> (idx, val
    MeshTensors, merged values [rows, users, chips * K], global ids [rows, users, chips * K], greedy ids [rows, users],
    the greedy ids' device tensor)."""
    vals = torch.stack(
        [torch.stack([tds._candidate_logits(g, CHIPS * per_chip) for _ in range(users)]) for _ in range(ROWS)]
    )
    local = torch.stack([torch.randperm(PART, generator=g)[: CHIPS * per_chip] for _ in range(ROWS * users)])
    local = local.reshape(ROWS, users, CHIPS, per_chip)
    v = vals.reshape(ROWS, users, CHIPS, per_chip)
    global_ids = local + (torch.arange(CHIPS) * PART).reshape(1, 1, CHIPS, 1)
    idx = MeshTensor(local.permute(0, 2, 1, 3).reshape(ROWS, CHIPS, 1, 1, users, per_chip).clone(), ttnn.ROW_MAJOR_LAYOUT,
                     ttnn.uint32)  # fmt: skip
    val = MeshTensor(v.permute(0, 2, 1, 3).reshape(ROWS, CHIPS, 1, 1, users, per_chip).clone(), ttnn.ROW_MAJOR_LAYOUT,
                     ttnn.float32)  # fmt: skip
    best = v.argmax(dim=-1)
    greedy = greedy_merge_host(local.gather(-1, best[..., None])[..., 0], v.amax(dim=-1), PART)
    greedy_t = MeshTensor(greedy[:, None, None].expand(ROWS, CHIPS, 1, users).clone(), ttnn.ROW_MAJOR_LAYOUT,
                          ttnn.uint32)  # fmt: skip
    return idx, val, vals, global_ids.reshape(ROWS, users, CHIPS * per_chip), greedy, greedy_t


def _lanes():
    """Sampled chips: every chip but (0, 0) and (1, 3) (greedy), cycling through PARAMS."""
    return {
        (r, c): PARAMS[(r * CHIPS + c) % len(PARAMS)]
        for r in range(ROWS)
        for c in range(CHIPS)
        if (r, c) not in ((0, 0), (1, 3))
    }


@pytest.mark.parametrize("per_chip", [K, 32], ids=["64 candidates", "32 candidates (spec_candidates_32)"])
@pytest.mark.parametrize("users", [CHIPS, N * CHIPS], ids=["decode step", "verify rows"])
def test_the_token_draw_op_chain_equals_the_host_emulation(int_mesh, users, per_chip):
    g = torch.Generator().manual_seed(21)
    idx, val, vals, global_ids, greedy, greedy_t = _family_candidates(g, users, per_chip)
    bases = NoiseBases(torch.Generator().manual_seed(0))
    sampler = DeviceSampler(None, ROWS, CHIPS, PART, tp_axis=1, per_chip=per_chip, users=users, bases=bases)
    assert sampler.draw == "token" and sampler.step_input == "keys"
    lanes = {chip: UserParams(**{**vars(p), "seed": 11}) for chip, p in _lanes().items()}
    sampler.set_requests(lanes)
    for step in range(5):
        positions = torch.arange(ROWS * users).reshape(ROWS, users) + 100 * step
        assert sampler.write_step_inputs(positions)
        out, readback = sampler.sample(idx, val, greedy_t)
        assert out.data.shape == (ROWS, CHIPS, 1, users) and readback.data.shape == (ROWS, CHIPS, 1, 2 * users)
        assert torch.equal(out.data, out.data[:, :1].expand_as(out.data)), "the chips of a row drew different tokens"
        tokens = out.data[:, 0, 0]
        for r in range(ROWS):
            for u in range(users):
                chip = (r, u % CHIPS)
                if chip not in lanes:
                    assert int(tokens[r, u]) == int(greedy[r, u]), "a greedy row keeps its exact greedy id"
                    continue
                p = lanes[chip]
                masked, order = fp32_cut(vals[r, u], p.temperature, p.top_k, p.top_p)
                key = step_key(ds.request_base(11, None), int(positions[r, u]))
                want = global_ids[r, u][order][token_draw(masked, global_ids[r, u][order], key)]
                assert int(tokens[r, u]) == int(want), f"row {(r, u)} step {step}: device chain != host emulation"


def test_the_token_draw_op_chain_follows_vllms_distribution(int_mesh):
    g = torch.Generator().manual_seed(22)
    idx, val, vals, global_ids, greedy, greedy_t = _family_candidates(g, CHIPS)
    sampler = DeviceSampler(None, ROWS, CHIPS, PART, tp_axis=1, per_chip=K)
    lanes = _lanes()
    sampler.set_requests(lanes)
    counts = torch.zeros(ROWS, CHIPS, CHIPS * K)
    for step in range(1500):
        sampler.write_step_inputs(torch.full((ROWS, CHIPS), 100 + step))
        tokens = sampler.sample(idx, val, greedy_t)[0].data[:, 0, 0]
        for chip in lanes:
            counts[chip][(global_ids[chip] == tokens[chip]).nonzero()[0]] += 1
    for chip, p in lanes.items():
        ref = ds.reference_distribution(vals[chip], p.temperature, p.top_k, p.top_p)
        assert float(counts[chip][ref == 0].sum()) == 0
        assert chi_square_pvalue(counts[chip], ref) > 1e-4, f"user {chip} {p}"


def _rows_model(bases):
    return SimpleNamespace(
        rows=ROWS,
        cols=CHIPS,
        vocab=CHIPS * PART,
        mesh=None,
        args=SimpleNamespace(tp_axis=1),
        noise_bases=bases,
    )


def test_coupled_rows_write_both_families_keys(int_mesh):
    bases = NoiseBases(torch.Generator().manual_seed(0))
    rows = gc.CoupledRows.__new__(gc.CoupledRows)
    rows.model, rows.n, rows.steps = _rows_model(bases), N, 0
    kw = dict(per_chip=K, users=N * CHIPS, draw="token", bases=bases)
    rows.verify = DeviceSampler(None, ROWS, CHIPS, PART, 1, **kw)
    rows.mtp = DeviceSampler(None, ROWS, CHIPS, PART, 1, **kw)
    rows.chain = DeviceSampler(None, ROWS, CHIPS, PART, 1, **dict(kw, users=CHIPS, key_depths=N - 2, key_choices=N))
    lanes = {(0, 1): GENERATION_CONFIG, (1, 2): UserParams(temperature=0.7, top_k=20, top_p=0.8, seed=5)}
    start = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])
    rows.prepare(lanes, start)
    assert rows.chain.host["select"].nonzero().tolist() == [[0, 1], [1, 2]], "the chain draws the sampled users"
    # The chain's key window, written with the other keys: block b at index p + 3 + b, every index a depth reaches.
    block = 2 * ds.DRAW_WIDTH
    assert rows.chain.key_blocks == 2 * N - 3
    for b in range(rows.chain.key_blocks):
        for chip in lanes:
            key = step_key(bases.held[chip][1], int(start[chip]) + 3 + b)
            got = rows.chain.host["key_stack"][chip][b * block : (b + 1) * block]
            assert torch.equal(got, ds.token_key_lanes([key])[0]), f"{chip} block {b}"
    assert not rows.chain.host["key_stack"][0, 0].any(), "a greedy user gets no key"
    assert rows.chain.writes["key_stack"] == 1
    rows.prepare(lanes, start, count=False)  # written ahead already: nothing to write
    assert rows.chain.writes["key_stack"] == 1 and rows.steps == 1
    rows.chain_replayed()  # the depths rotated the device window: the next prepare writes it again
    rows.prepare(lanes, start)
    assert rows.chain.writes["key_stack"] == 2 and rows.steps == 2
    for sampler, offset in ((rows.verify, 1), (rows.mtp, 2)):
        keys = sampler.host["keys"]
        for r in range(ROWS):
            for u in range(N * CHIPS):
                chip, j = (r, u % CHIPS), u // CHIPS
                if chip not in lanes:
                    assert not keys[r, u].any() and sampler.host["select"][r, u] == 0
                    continue
                key = step_key(bases.held[chip][1], int(start[chip]) + j + offset)
                assert torch.equal(keys[r, u], ds.token_key_lanes([key])[0]), f"{chip} row {j}"
                assert sampler.host["select"][r, u] == 1 and sampler.host["k_col"][r, u] == lanes[chip].top_k
    assert rows.keys_of((1, 2), start) == [step_key(bases.held[(1, 2)][1], 70 + j + 1) for j in range(N)]
    assert bases.held[(1, 2)][1] == ds.request_base(5, None), "a seeded request's base"


def test_chain_indices_and_host_kept():
    start = torch.tensor([[10, 20]])
    kept = torch.tensor([[1, 4]])
    assert gc.chain_indices(start, kept, 2).tolist() == [[13, 26]], "depth d proposes p + kept + d"
    tokens = torch.tensor([[[0, 5, 6, 7], [0, 5, 6, 7], [0, 5, 6, 7], [0, 5, 6, 7], [0, 5, 6, 7]]])
    picks = torch.tensor([[[5, 6, 7, 1], [5, 9, 7, 1], [4, 6, 7, 1], [5, 6, 7, 1], [5, 6, 7, 1]]])
    takes = torch.ones(1, 5, 4, dtype=torch.bool)
    takes[0, 3, 2:] = False  # took one draft
    takes[0, 4] = False  # took no input
    assert gc.host_kept(tokens, takes, picks).tolist() == [[4, 2, 1, 2, 1]]


def test_read_coupled_layout():
    n, picks = 3, torch.arange(ROWS * CHIPS * 3).reshape(ROWS, CHIPS, 3)
    flags = torch.zeros(ROWS, CHIPS, 3, dtype=torch.long)
    flags[1, 2, 1] = 1
    drafts = picks + 100

    def token_major(x):  # [rows, cols, n] -> [rows, n * cols]
        return x.transpose(1, 2).reshape(ROWS, -1)

    row = torch.cat([token_major(picks), token_major(flags), token_major(drafts)], dim=1)
    model = SimpleNamespace(
        _row_values_host=lambda t, fields, cq_id=None: t.reshape(ROWS, fields, CHIPS).unbind(dim=1),
        rows=ROWS,
        cols=CHIPS,
    )
    reads = gc.read_coupled(model, row, n)
    assert torch.equal(reads.picks, picks) and torch.equal(reads.drafts, drafts)
    assert reads.uncovered.dtype == torch.bool and reads.uncovered.nonzero().tolist() == [[1, 2, 1]]


# ------------------------------------------------------------------------------------- the traced gumbel step


VK = 3


def _gumbel_trace(monkeypatch, log, uncovered=()):
    """A SlotVerifyTrace with a gumbel variant on stubbed ttnn and a stand-in model; the read-back holds picks 7,
    drafts 9, and the given coverage flags (chip, row)."""
    monkeypatch.setattr(
        spec_trace.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid))
    )
    monkeypatch.setattr(spec_trace.ttnn, "record_event", lambda mesh, cq: "event")
    monkeypatch.setattr(spec_trace.ttnn, "event_synchronize", lambda event: log.append(("wait",)))
    n = VK + 1
    picks = torch.full((ROWS, CHIPS, n), 7)
    flags = torch.zeros(ROWS, CHIPS, n, dtype=torch.long)
    for chip, j in uncovered:
        flags[chip][j] = 1
    drafts = torch.full((ROWS, CHIPS, n), 9)
    logits = torch.full((ROWS, n * CHIPS, 64), -5.0)
    logits[..., 33] = 20.0  # the full logits: one token holds all the mass

    def row_values(t, fields, cq_id=None):
        assert t == "readback" and fields == 3 * n
        log.append(("read", t) if cq_id is None else ("read", t, cq_id))
        return [x for block in (picks, flags, drafts) for x in block.unbind(dim=-1)]

    model = SimpleNamespace(
        rows=ROWS,
        cols=CHIPS,
        mesh=None,
        args=SimpleNamespace(max_seq_len=4096),
        slots=SimpleNamespace(position=torch.full((ROWS, CHIPS), 50), live=torch.ones(ROWS, CHIPS).bool()),
        decode_width=lambda active, positions: 512,
        verify_inputs=lambda tokens, active, inputs, width, **extra: log.append(("inputs",)) or [],
        check_verify_positions=lambda takes: None,
        _row_values_host=row_values,
        decode_logits_read=lambda rm: log.append(("read", rm)) or rm,
        _logits_compose=lambda host: logits,
        select_gdn_slots=lambda kept, active: log.append(("select",)),
        gdn_selection=SimpleNamespace(values=None),
    )
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    model.verify_input_activity = Qwen38FlashNextModel.verify_input_activity.__get__(model)
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k, trace.mtp, trace.sampled, trace.gumbel = model, VK, True, True, True
    trace.picks_on_device, trace.sampled_replays, trace.gumbel_replays, trace.commits = True, 0, 0, 0
    trace._pending, trace.replays, trace.step_times, trace.drafts = None, {}, deque(), None
    trace.accept_on_device, trace.defer_chain, trace._accepted, trace.chain = True, True, False, None
    trace.chain_prologue, trace.chain_prologue_trace = False, None  # no chain prologue (TEN-152)
    trace.masks = SimpleNamespace(write=lambda kept: log.append(("masks",)))
    bases = NoiseBases(torch.Generator().manual_seed(0))
    trace.coupled = SimpleNamespace(
        n=n,
        prepare=lambda requests, start, count=True: log.append(("prepare", sorted(requests), start.clone(), count)),
        keys_of=lambda chip, start: [step_key(bases.base(chip, None), int(start[chip]) + j + 1) for j in range(n)],
    )
    trace.traces = {
        512: {
            "inputs": None,
            "verify": "verify",
            "mtp": "mtp",
            "accept": "accept",
            "commit": "commit",
            "rollback": False,
            "mtp_outputs": ("midx", "mval", "drafts ids", "both"),
            SAMPLED: {
                "verify": "gumbel verify",
                "mtp": "gumbel mtp",
                "commit": "gumbel commit",
                "rollback": False,
                "outputs": ("idx", "val", "cidx", "cval", "rm"),
                "readback": "readback",
            },
        }
    }
    return trace, picks, drafts


def _with_chain(trace, log):
    """The traced gumbel step's stand-in model with a chain fed on device (k = VK: depths 2..VK)."""
    model = trace.model
    model.settle_mtp_block_sum = lambda: log.append(("settle",))
    trace.chain = SimpleNamespace(save_block_sum=lambda: None, restore_block_sum=lambda: None)
    trace.chain_on_device = True
    trace.chain_token_ids = SimpleNamespace(replayed=lambda: None)
    trace.coupled.chain = "chain sampler"
    trace.coupled.chain_replayed = lambda: log.append(("rotated",))
    entry = trace.traces[512]
    entry["chain"], entry[SAMPLED]["chain"] = "chain", "gumbel chain"


def _sampling(params):
    return VerifySampling({chip: SlotRequest(i, p) for i, (chip, p) in enumerate(params.items())}, TokenSampler(64))


def _all(params):
    return {(r, c): params for r in range(ROWS) for c in range(CHIPS)}


def test_a_sampled_step_is_the_greedy_step_with_the_gumbel_variant(monkeypatch):
    log = []
    trace, picks, drafts = _gumbel_trace(monkeypatch, log)
    params = _all(UserParams())
    params[(0, 1)] = params[(1, 2)] = GENERATION_CONFIG
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    out = trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                       sampling=_sampling(params))  # fmt: skip
    assert torch.equal(out, picks) and torch.equal(trace.drafts, drafts)
    names = [e[0] if e[0] != "replay" else e[1] for e in log]
    assert names == ["inputs", "prepare", "gumbel verify", "gumbel mtp", "wait", "read", "accept"]
    assert log[1][1] == [(0, 1), (1, 2)] and torch.equal(log[1][2], torch.full((ROWS, CHIPS), 50)), "keys at p"
    assert trace._accepted and trace.gumbel_replays == 1 and trace.draft_candidates() is None
    assert trace.step_times[-1]["gumbel"] and trace.step_times[-1]["sampled"]
    log.clear()
    trace.commit(torch.full((ROWS, CHIPS), 2))
    assert log == [], "the accept trace wrote the selection: the commit only records it"


def test_a_coupled_steps_chain_replays_the_gumbel_chain_without_host_data(monkeypatch):
    """Without the read queue: the read, then the accept and the gumbel chain's depths, with no host write between
    them (the keys: the window prepare wrote and the accept's kept - 1); the window is marked rotated."""
    log = []
    trace, picks, _ = _gumbel_trace(monkeypatch, log)
    _with_chain(trace, log)
    params = _all(UserParams())
    params[(0, 1)] = params[(1, 2)] = GENERATION_CONFIG
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                 sampling=_sampling(params))  # fmt: skip
    names = [e[0] if e[0] != "replay" else e[1] for e in log]
    assert names[names.index("read") :] == ["read", "accept", "settle", "gumbel chain", "gumbel chain", "rotated"]
    assert trace._accepted and not trace.step_times[-1]["accept_ahead"]


def _read_queue(monkeypatch, trace, log):
    """The trace's second command queue (READ_CQ) and the event wait on it, logged."""
    trace.read_cq = "read cq"
    monkeypatch.setattr(spec_trace.ttnn, "wait_for_event", lambda cq, event: log.append(("wait on", cq)))


def test_with_the_read_queue_a_coupled_step_enqueues_the_accept_and_chain_before_its_read(monkeypatch):
    """As the greedy step (Task 142): the accept and the gumbel chain go behind the MTP replay, the read waits for the
    MTP replay only, on the read queue."""
    log = []
    trace, picks, drafts = _gumbel_trace(monkeypatch, log)
    _with_chain(trace, log)
    _read_queue(monkeypatch, trace, log)
    trace.traces[512]["chain"] = trace.traces[512][SAMPLED]["chain"] = "x"  # every chain width traced
    trace.traces[512][SAMPLED]["chain"] = "gumbel chain"
    params = _all(UserParams())
    params[(0, 1)] = GENERATION_CONFIG
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    out = trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                       sampling=_sampling(params))  # fmt: skip
    names = [e[0] if e[0] != "replay" else e[1] for e in log]
    assert names == ["inputs", "prepare", "gumbel verify", "gumbel mtp", "accept", "settle", "gumbel chain",
                     "gumbel chain", "rotated", "wait on", "read"]  # fmt: skip
    assert log[-1] == ("read", "readback", "read cq"), "the read on the read queue"
    assert torch.equal(out, picks) and torch.equal(trace.drafts, drafts)
    assert trace._accepted and trace.step_times[-1]["accept_ahead"] and trace._chain_pending is not None


def test_a_flagged_row_after_a_read_ahead_drops_the_device_accept(monkeypatch):
    """The accept and chain ran ahead on the device picks; a re-drawn row: wait for them, drop the chain, accept on the
    host (the commit writes the selection)."""
    log = []
    trace, picks, _ = _gumbel_trace(monkeypatch, log, uncovered=[((0, 1), 2)])
    _with_chain(trace, log)
    _read_queue(monkeypatch, trace, log)
    trace.chain_token_ids.invalidate = lambda: log.append(("invalidate",))
    trace.traces[512]["chain"], trace.traces[512][SAMPLED]["chain"] = "chain", "gumbel chain"
    params = _all(UserParams())
    params[(0, 1)] = GENERATION_CONFIG
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    out = trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                       sampling=_sampling(params))  # fmt: skip
    assert out[0, 1, 2] == 33 and trace.last_coupled_fixed == [(0, 1, 2)]
    names = [e[0] if e[0] != "replay" else e[1] for e in log]
    assert names[names.index("read") :][-2:] == ["wait", "invalidate"], "the enqueued accept and chain waited for"
    assert not trace._accepted and trace._chain_pending is None and not trace.step_times[-1]["accept_ahead"]
    log.clear()
    trace.commit(torch.full((ROWS, CHIPS), 2))
    assert log == [("select",)], "the host writes the selection"


def test_build_ahead_prepares_the_next_coupled_steps_keys(monkeypatch):
    """After a coupled step, _build_ahead (while the chain runs) prepares the next step's keys at the committed
    positions, not counted as a step; then nothing is pending."""
    log = []
    trace, _, _ = _gumbel_trace(monkeypatch, log)
    trace.model.verify_positions_ahead = lambda takes, limits: log.append(("positions",))
    trace._coupled_requests = {(0, 1): GENERATION_CONFIG}
    trace.model.slots.position = torch.full((ROWS, CHIPS), 53)
    trace._ahead = (torch.ones(ROWS, CHIPS, dtype=torch.bool), torch.full((ROWS, CHIPS), 9), VK)
    trace.step_times.append({})
    trace._build_ahead()
    assert [e[0] for e in log] == ["positions", "prepare"]
    _, requests, start, count = log[1]
    assert requests == [(0, 1)] and torch.equal(start, torch.full((ROWS, CHIPS), 53)) and count is False
    assert trace._coupled_requests is None and "gumbel_ahead_prepare_ms" in trace.step_times[-1]


def test_a_greedy_steps_chain_keeps_the_greedy_chain_trace(monkeypatch):
    log = []
    trace, _, _ = _gumbel_trace(monkeypatch, log)
    _with_chain(trace, log)
    trace.traces[512]["outputs"] = ("idx", "val", "picks ids")
    trace.model.verify_picks_and_drafts_from_ids = lambda both: (torch.zeros(ROWS, CHIPS, VK + 1),) * 2
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                 sampling=_sampling(_all(UserParams())))  # fmt: skip
    replays = [e[1] for e in log if e[0] == "replay"]
    assert replays == ["verify", "mtp", "accept", "chain", "chain"] and not any(e[0] == "keys" for e in log)


def test_a_flagged_row_is_redrawn_from_the_full_logits_and_accepted_on_the_host(monkeypatch):
    log = []
    trace, picks, _ = _gumbel_trace(monkeypatch, log, uncovered=[((0, 1), 2), ((0, 0), 1)])
    params = _all(UserParams())
    params[(0, 1)] = GENERATION_CONFIG  # (0, 0) greedy: its flag is ignored
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    out = trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                       sampling=_sampling(params))  # fmt: skip
    want = picks.clone()
    want[0, 1, 2] = 33
    assert torch.equal(out, want), "the flagged sampled row re-drawn on the host; the greedy row's flag ignored"
    assert trace.last_coupled_fixed == [(0, 1, 2)]
    assert ("replay", "accept") not in log and not trace._accepted, "no device accept on a re-drawn pick"
    log.clear()
    trace.commit(torch.full((ROWS, CHIPS), 2))
    assert log == [("select",)], "the host writes the selection"


def test_an_all_greedy_step_keeps_the_greedy_traces(monkeypatch):
    log = []
    trace, _, _ = _gumbel_trace(monkeypatch, log)
    trace.traces[512]["outputs"] = ("idx", "val", "picks ids")
    trace.model.verify_picks_and_drafts_from_ids = lambda both: (torch.zeros(ROWS, CHIPS, VK + 1),) * 2
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), limits=torch.full((ROWS, CHIPS), 9),
                 sampling=_sampling(_all(UserParams())))  # fmt: skip
    replays = [e[1] for e in log if e[0] == "replay"]
    assert replays == ["verify", "mtp", "accept"] and trace.gumbel_replays == 0


def test_a_request_the_device_draw_does_not_serve_is_refused(monkeypatch, expect_error):
    trace, _, _ = _gumbel_trace(monkeypatch, [])
    params = _all(GENERATION_CONFIG)
    params[(1, 1)] = UserParams(temperature=1.0, top_k=0)
    tokens = torch.zeros(ROWS, CHIPS, VK + 1, dtype=torch.long)
    with expect_error(AssertionError, "does not serve"):
        trace.verify(tokens, torch.ones(ROWS, CHIPS, dtype=torch.bool), sampling=_sampling(params))


def test_the_chain_key_stack_hands_each_depth_its_keys_and_rotates_back(int_mesh):
    """DeviceSampler(key_depths=D): write_key_stack writes D draws' keys at once; each next_keys (traced with the
    draw) puts the stack's first block into the draw's keys and rotates the stack, so D replays take depths 1..D in
    order and leave the stack as written."""
    bases = NoiseBases(torch.Generator().manual_seed(3))
    sampler = DeviceSampler(None, ROWS, CHIPS, PART, 1, per_chip=K, users=CHIPS, draw="token", bases=bases,
                            key_depths=2)  # fmt: skip
    lanes = {(0, 1): GENERATION_CONFIG, (1, 2): UserParams(temperature=0.7, top_k=20, top_p=0.8, seed=5)}
    sampler.set_requests(lanes)
    positions = [torch.full((ROWS, CHIPS), 100 + d) for d in (2, 3)]
    sampler.write_key_stack(positions)
    written = sampler.tensors["key_stack"].data.clone()
    for depth_positions in positions:
        sampler.next_keys()
        expected = sampler.step_inputs_at(depth_positions)  # what write_step_inputs would have written
        got = sampler.tensors["keys"].data[:, 0].reshape(expected.shape)  # every chip of a row: the row's users
        assert expected[0, 1].any() and torch.equal(got, expected.to(got.dtype)), "the depth's keys"
    assert torch.equal(sampler.tensors["key_stack"].data, written), "D rotations restore the stack"


def test_the_key_window_hands_each_user_its_kept_block_at_every_depth(int_mesh):
    """key_choices: a user's draw at chain depth d (replay d - 2) takes the window block kept - 1 + d - 2, i.e. the
    keys at index p + kept + d (chain_indices), whatever its kept; kept - 1 comes from the device (key_sel)."""
    bases = NoiseBases(torch.Generator().manual_seed(4))
    n = N
    sampler = DeviceSampler(None, ROWS, CHIPS, PART, 1, per_chip=K, users=CHIPS, draw="token", bases=bases,
                            key_depths=n - 2, key_choices=n)  # fmt: skip
    lanes = {(r, c): GENERATION_CONFIG for r in range(ROWS) for c in range(CHIPS)}
    sampler.set_requests(lanes)
    start = torch.arange(ROWS * CHIPS).reshape(ROWS, CHIPS) * 10 + 100
    kept = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    assert sampler.write_key_stack(gc.chain_window(start, n))
    sel = (kept - 1).float()
    sampler.tensors["key_sel"].data = (
        sel[:, None, None, None, :, None].expand_as(sampler.tensors["key_sel"].data).clone()
    )
    for depth in range(2, n):  # the chain's depths, in replay order
        sampler.next_keys()
        expected = sampler.step_inputs_at(gc.chain_indices(start, kept, depth))
        got = sampler.tensors["keys"].data[:, 0].reshape(expected.shape)
        assert torch.equal(got, expected.to(got.dtype)), f"depth {depth}"


# ------------------------------------------------------------------------- exact sort order (DeviceSampler sort_keys)


def _keyed_mesh(int_mesh, monkeypatch, bf16_float_sort):
    """int_mesh plus ttnn.bitcast (fp32 <-> uint32 bits, uint32 -> int32 two's complement) and a ttnn.sort that orders
    integer keys exactly (stable); bf16_float_sort: fp32 rows ordered by their bf16 value only, a tie in reverse index
    order (the order a bf16-comparing sort may give), as the Task 148 Galaxy failure suggests the device's does."""
    TILE, m32 = ttnn.TILE_LAYOUT, (1 << 32) - 1
    float_sort = ttnn.sort

    def bitcast(t, dtype):
        if t.dtype == ttnn.float32 and dtype == ttnn.uint32:
            return MeshTensor(t.data.float().contiguous().view(torch.int32).long() & m32, t.layout, ttnn.uint32)
        assert t.dtype == ttnn.uint32 and dtype == ttnn.int32, (t.dtype, dtype)
        return MeshTensor(((t.data + (1 << 31)) % (1 << 32)) - (1 << 31), t.layout, ttnn.int32)

    def sort(t, dim, descending):
        assert dim == -1 and descending and t.layout == TILE
        if t.dtype in (ttnn.uint32, ttnn.int32):
            keys, order = torch.sort(t.data, dim=-1, descending=True, stable=True)
            return MeshTensor(keys, TILE, t.dtype), MeshTensor(order, TILE, ttnn.uint32)
        if not bf16_float_sort:
            return float_sort(t, dim=dim, descending=descending)
        n = t.data.shape[-1]
        rank = t.data.bfloat16().float() * n + torch.arange(n, dtype=torch.float32)  # bf16 first, ties: reverse index
        order = torch.sort(rank.double(), dim=-1, descending=True, stable=True).indices
        return MeshTensor(t.data.gather(-1, order), TILE, ttnn.float32), MeshTensor(order, TILE, ttnn.uint32)

    def gt(a, b, memory_config=None, dtype=None):  # broadcast both ways, as binary_ng
        assert a.layout == b.layout == TILE and a.dtype == b.dtype == ttnn.float32
        return MeshTensor(torch.gt(a.data, b.data).float(), TILE, ttnn.float32)

    def tsum(t, dim, keepdim=False):  # an fp32 sum (exact here: counts and one nonzero term per position)
        assert t.layout == TILE and t.dtype == ttnn.float32 and keepdim
        return MeshTensor(t.data.sum(dim=dim, keepdim=True), TILE, ttnn.float32)

    monkeypatch.setattr(ttnn, "bitcast", bitcast)
    monkeypatch.setattr(ttnn, "sort", sort)
    monkeypatch.setattr(ttnn, "gt", gt)
    monkeypatch.setattr(ttnn, "sum", tsum)
    return int_mesh


def test_order_keys_order_like_the_fp32_values(int_mesh, monkeypatch):
    """_order_keys: uint32 (and int32) keys whose order is the fp32 order, negatives, zeros and -inf included."""
    _keyed_mesh(int_mesh, monkeypatch, bf16_float_sort=False)
    bases = NoiseBases(torch.Generator().manual_seed(1))
    for sort_keys in ("uint32", "int32"):
        sampler = DeviceSampler(None, ROWS, CHIPS, PART, 1, per_chip=K, users=CHIPS, bases=bases, sort_keys=sort_keys)
        g = torch.Generator().manual_seed(2)
        v = torch.randn(ROWS, CHIPS, 1, 1, CHIPS, CHIPS * K, generator=g) * 30
        v[..., :3] = torch.tensor([0.0, -0.0, float("-inf")])
        keys = sampler._order_keys(MeshTensor(v.clone(), ttnn.TILE_LAYOUT, ttnn.float32), lambda x: x).data
        by_key = torch.sort(keys, dim=-1, descending=True, stable=True).values
        want = torch.sort(v, dim=-1, descending=True, stable=True).values
        got = v.gather(-1, torch.sort(keys, dim=-1, descending=True, stable=True).indices)
        assert torch.equal(got, want) or torch.equal(got.abs(), want.abs()), f"{sort_keys}: keys out of fp32 order"
        assert (by_key[..., :-1] >= by_key[..., 1:]).all()


@pytest.mark.parametrize("sort_keys", [None, "uint32", "rank"], ids=["fp32 sort", "integer keys", "ranks, no sort"])
def test_a_cut_inside_a_bf16_tie_needs_the_exact_order(int_mesh, monkeypatch, sort_keys):
    """Task 148's failing row (user (0, 1) of the Galaxy rows: its top-p cut between candidates one bf16 value apart).
    With a sort that orders fp32 values by bf16 only, the fp32 path keeps another token at the cut (some draws differ
    from the exact host emulation); with integer keys every draw equals it."""
    _keyed_mesh(int_mesh, monkeypatch, bf16_float_sort=True)
    row = tds._galaxy_rows()[1]  # [CHIPS * K]
    vals = row[None, None].expand(ROWS, CHIPS, -1).clone()
    local = torch.arange(CHIPS * K).reshape(CHIPS, K)  # chip c's candidate j: id j in its part
    idx = MeshTensor(local[None, :, None, None, None].expand(ROWS, CHIPS, 1, 1, CHIPS, K).clone(), ttnn.ROW_MAJOR_LAYOUT,
                     ttnn.uint32)  # fmt: skip
    v4 = vals.reshape(ROWS, CHIPS, CHIPS, K).permute(0, 2, 1, 3)  # chip c holds its block of every user's row
    val = MeshTensor(v4[:, :, None, None].clone(), ttnn.ROW_MAJOR_LAYOUT, ttnn.float32)
    greedy_t = MeshTensor(torch.zeros(ROWS, CHIPS, 1, CHIPS, dtype=torch.int64), ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32)
    global_ids = (local + (torch.arange(CHIPS) * PART)[:, None]).reshape(-1)
    bases = NoiseBases(torch.Generator().manual_seed(0))
    sampler = DeviceSampler(None, ROWS, CHIPS, PART, 1, per_chip=K, users=CHIPS, bases=bases, sort_keys=sort_keys)
    p = UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=11)
    sampler.set_requests({(r, c): p for r in range(ROWS) for c in range(CHIPS)})
    masked, order = fp32_cut(row, p.temperature, p.top_k, p.top_p)
    differ = 0
    for step in range(40):
        positions = torch.arange(ROWS * CHIPS).reshape(ROWS, CHIPS) + 1000 + 8 * step
        sampler.write_step_inputs(positions)
        out, _ = sampler.sample(idx, val, greedy_t)
        tokens = out.data[:, 0, 0]
        for r in range(ROWS):
            for u in range(CHIPS):
                key = step_key(ds.request_base(11, None), int(positions[r, u]))
                want = global_ids[order][token_draw(masked, global_ids[order], key)]
                differ += int(tokens[r, u]) != int(want)
    if sort_keys is None:
        assert differ > 0, "the bf16-ordered sort should keep another token at this row's cut"
    else:
        assert differ == 0, f"{differ} draws differ from the exact host emulation ({sort_keys})"


def test_rank_order_is_the_stable_descending_order(int_mesh, monkeypatch):
    """_rank_order: the inverse permutation of the ranks is torch's stable descending argsort, ties (equal fp32
    values) by index, -inf last."""
    _keyed_mesh(int_mesh, monkeypatch, bf16_float_sort=True)
    bases = NoiseBases(torch.Generator().manual_seed(1))
    sampler = DeviceSampler(None, ROWS, CHIPS, PART, 1, per_chip=K, users=CHIPS, bases=bases, sort_keys="rank")
    g = torch.Generator().manual_seed(4)
    v = (torch.randn(ROWS, CHIPS, 1, 1, CHIPS, CHIPS * K, generator=g) * 3).round()  # many exact ties
    v[..., 5] = float("-inf")
    order = sampler._rank_order(MeshTensor(v.clone(), ttnn.TILE_LAYOUT, ttnn.float32), lambda x: x).data
    want = torch.argsort(v, dim=-1, descending=True, stable=True)
    assert torch.equal(order, want)
