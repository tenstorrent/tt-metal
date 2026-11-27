# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device sampling (TEN-111 increment 1c, tt/device_sampling.py): sampled decode tokens drawn on device from the
TEN-40 candidates. The tokens are not expected to equal vLLM's host sampler's (another RNG); the distribution is.

Host (fakes, no device):
- the statistics: the host sampler (tt/sampling.py, vLLM's semantics) draws from reference_distribution (chi-square),
  which validates the harness the device checks use;
- the device's distribution as emulated (device_distribution: bf16 logits, probabilities, p and uniform) against
  vLLM's: total variation per parameter set on random candidate logits (the price of the device's bf16), top-k
  respected, temperature applied;
- DeviceSampler.sample's op chain on fake mesh tensors (torch ops with each op's layout rules; ttnn.manual_seed and
  ttnn.sampling emulated after the kernel): greedy users keep the exact merged greedy id, a row's chips agree, drawn
  tokens are in the user's top-k, the draws follow device_distribution (chi-square), seeds make the draws
  reproducible and differ per step;
- persistent inputs: parameters written only when a user's request changes, the step's seeds written ahead;
- the coverage check on device (DeviceSampler._uncovered) flags exactly the users sampling.candidates_cover rejects
  (planted flat blocks, a block's smallest candidate at the threshold and one fp32 step below it), never a greedy user;
- routing (sample_step) and DecodeStepOutputs.sampled: device_samplable requests drawn on device (greedy users read in
  the same read), the rest on the host (top_k off or > 32, penalties, logprobs), a device user the coverage check
  flags drawn on the host from the full logits, the result fed to the next step;
  the vLLM wrapper samples none of them on the host.
Galaxy (test_device_sampling_distribution_galaxy): DeviceSampler on the mesh with synthetic candidates, many draws per
user: rows agree, greedy users exact, top-k respected, draws vs device_distribution (chi-square) and vs vLLM's
distribution (total variation), reproducible with the same seeds, no coverage flag on spread candidates;
test_device_coverage_check_galaxy: the device flags vs candidates_cover on planted ties."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt import device_sampling as ds
from models.demos.qwen38_flash_next.tt.device_sampling import (
    DeviceSampler,
    device_distribution,
    device_p,
    reference_distribution,
    step_seed,
    uniform_grid,
)
from models.demos.qwen38_flash_next.tt.model import DecodeStepOutputs, greedy_merge_host
from models.demos.qwen38_flash_next.tt.sampling import (
    COVER_MAGNITUDE_FLOOR,
    COVER_REL_MARGIN,
    SlotRequest,
    TokenSampler,
    UserParams,
    candidates_cover,
    device_samplable,
    merge_candidates,
    sample_step,
)
from models.demos.qwen38_flash_next.tt.slots import DecodeTokenIds, SlotTable

K = 64  # candidates per chip (CANDIDATES_PER_CHIP)
CHIPS = 4  # chips (users) per mesh row
PART = 62_080  # vocabulary ids per chip: 248,320 / 4
GENERATION_CONFIG = UserParams(temperature=1.0, top_k=20, top_p=0.95)  # the checkpoint's generation_config
PARAMS = [
    GENERATION_CONFIG,
    UserParams(temperature=0.7, top_k=32, top_p=0.9),
    UserParams(temperature=1.5, top_k=5, top_p=1.0),
    UserParams(temperature=0.3, top_k=20, top_p=0.95),
]


def chi_square_pvalue(counts, probs):
    """Pearson's chi-square goodness of fit of counts [M] to probs [M]; cells with expected count < 5 pooled."""
    n = counts.sum()
    expected = probs * n
    big = expected >= 5
    obs = torch.cat([counts[big], counts[~big].sum()[None]]).double()
    exp = torch.cat([expected[big], expected[~big].sum()[None]]).double()
    keep = exp > 0
    obs, exp = obs[keep], exp[keep]
    stat = float(((obs - exp) ** 2 / exp).sum())
    df = max(int(keep.sum()) - 1, 1)
    return float(torch.special.gammaincc(torch.tensor(df / 2.0), torch.tensor(stat / 2.0)))


def total_variation(a, b):
    return 0.5 * float((a - b).abs().sum())


def _device_values(vals, temperature):
    """The values the device's top-k orders: bf16 of (logit - max) / T."""
    return ds.bf16((vals - vals.max()) / temperature)


def _candidate_logits(g, n=CHIPS * K):
    """A user's merged candidate logits as the LM head gives them: a spread of values with a few peaks."""
    v = torch.randn(n, generator=g) * 2.5 + 20
    v[torch.randint(0, n, (3,), generator=g)] += 4
    return v


# ---------------------------------------------------------------------------------------------- distributions


def test_step_seeds_are_reproducible_distinct_and_in_range():
    seeds = [step_seed(12345, p) for p in range(1000)]
    assert seeds == [step_seed(12345, p) for p in range(1000)], "the same base and position: the same seed"
    assert len(set(seeds)) == 1000 and all(1 <= s < ds.SEED_SKIP for s in seeds)
    assert step_seed(12346, 7) != step_seed(12345, 7)
    g = torch.Generator().manual_seed(0)
    assert ds.request_base(42, g) == ds.request_base(42, torch.Generator()), "a seeded request: reproducible"


def test_the_host_sampler_draws_from_the_reference_distribution():
    """The harness: vLLM's sampler over candidates (TokenSampler.from_candidates) follows reference_distribution."""
    g = torch.Generator().manual_seed(1)
    sampler = TokenSampler(vocab=CHIPS * K, seed=3)
    for p in PARAMS[:2]:
        vals = _candidate_logits(g)
        ids, merged = merge_candidates(torch.arange(vals.numel()), vals)
        chip_vals = vals.reshape(CHIPS, K)
        counts = torch.zeros(vals.numel())
        for _ in range(20_000):
            counts[sampler.from_candidates(0, p, ids, merged, chip_vals)] += 1
        pvalue = chi_square_pvalue(counts, reference_distribution(vals, p.temperature, p.top_k, p.top_p))
        assert pvalue > 1e-4, f"{p}: chi-square p-value {pvalue}"


# The bounds of the emulated TV distance from vLLM over USERS random users: (median, max) with and without the fp32
# cut. Measured 2026-11-18 over 200 users: cut median 0.002-0.021, max <= 0.030; no cut max 0.18 (a bf16 tie on a
# cut).
USERS = 200
TV_BOUNDS = {True: (0.025, 0.035), False: (0.025, 0.2)}


def _tvs(p, fp32_cut_on, users=USERS, seed=2):
    g = torch.Generator().manual_seed(seed)
    grid = uniform_grid()
    out = []
    for _ in range(users):
        vals = _candidate_logits(g)
        dev = device_distribution(vals, p.temperature, p.top_k, p.top_p, grid, fp32_cut_on=fp32_cut_on)
        ref = reference_distribution(vals, p.temperature, p.top_k, p.top_p)
        # The fp32 cut keeps the exact top-k; the op's own cut ranks the bf16 (shifted, scaled) values, so a bf16 tie
        # at its cut can let in a token just outside the exact top-k (part of its TV).
        ranked = vals if fp32_cut_on else _device_values(vals, p.temperature)
        top = torch.argsort(ranked, descending=True, stable=True)[: p.top_k]
        outside = torch.ones(vals.numel(), dtype=torch.bool)
        outside[top] = False
        assert float(dev[outside].sum()) == 0, "a token outside the top-k"
        assert abs(float(dev.sum()) - 1) < 1e-5
        out.append(total_variation(dev, ref))
    return torch.tensor(out)


@pytest.mark.parametrize("fp32_cut_on", [True, False], ids=["fp32_cut", "op_cut"])
@pytest.mark.parametrize("p", PARAMS, ids=lambda p: f"T{p.temperature}-k{p.top_k}-p{p.top_p}")
def test_the_device_distribution_is_close_to_vllms(p, fp32_cut_on):
    """The op keeps logits, probabilities and its uniform in bf16 (and without the fp32 cut, p and the cuts too): the
    total variation from vLLM's distribution over the same candidates, on random candidate logits."""
    tvs = _tvs(p, fp32_cut_on)
    median, worst = TV_BOUNDS[fp32_cut_on]
    print(f"{p} fp32 cut {fp32_cut_on}: TV device vs vLLM median {float(tvs.median()):.4f}, max {float(tvs.max()):.4f}")
    assert float(tvs.median()) < median and float(tvs.max()) < worst


def test_the_fp32_cut_removes_the_bf16_cut_outliers():
    """The earlier worst cases (top_k 5 at T 1.5; top_p 0.8 at T 0.6): a bf16 tie on the op's cut moves a whole token,
    the fp32 cut does not."""
    for p in (UserParams(temperature=1.5, top_k=5, top_p=1.0), UserParams(temperature=0.6, top_k=20, top_p=0.8)):
        op_cut, cut = _tvs(p, False), _tvs(p, True)
        print(f"{p}: max TV op cut {float(op_cut.max()):.4f} -> fp32 cut {float(cut.max()):.4f}")
        assert float(op_cut.max()) > 0.1 and float(cut.max()) < 0.01


def test_the_temperature_is_applied():
    g = torch.Generator().manual_seed(4)
    vals = _candidate_logits(g)
    cold = device_distribution(vals, 0.5, 32, 1.0)
    hot = device_distribution(vals, 1.5, 32, 1.0)
    assert total_variation(cold, hot) > 0.1
    assert total_variation(cold, reference_distribution(vals, 0.5, 32, 1.0)) < 0.05


def test_no_top_p_never_cuts():
    """top_p 1 goes to the device as DEVICE_P_OFF: bf16 probabilities summing above 1 do not cut the tail."""
    assert device_p(1.0) == ds.DEVICE_P_OFF and device_p(0.95) == float(ds.bf16(0.95))
    vals = torch.zeros(CHIPS * K)
    vals[:5] = torch.tensor([3.0, 2.9, 2.8, 2.7, 2.6])
    dist = device_distribution(vals, 1.0, 5, 1.0)
    assert (dist[:5] > 0.1).all()


# ------------------------------------------------------------------------------- the op chain on fake meshes


class MeshTensor:
    """A fake mesh tensor: data [mesh rows, mesh cols, *per-chip shape], a layout and a dtype."""

    def __init__(self, data, layout, dtype):
        self.data, self.layout, self.dtype, self.freed = data, layout, dtype, False

    def buffer_address(self):
        return id(self)


class FakeKernel:
    """ttnn.manual_seed and ttnn.sampling after the kernel (sampling/device/kernels): a torch generator per chip and
    user core, a bf16 uniform per draw, stable top-k, bf16 probabilities, cut at cumulative > p, cumulative draw."""

    def __init__(self):
        self.generators = {}
        self.calls = []

    def manual_seed(self, seeds, user_ids, sub_core_grids):
        assert seeds.dtype == user_ids.dtype == ttnn.uint32 and seeds.layout == ttnn.ROW_MAJOR_LAYOUT
        rows, cols = seeds.data.shape[:2]
        for r in range(rows):
            for c in range(cols):
                for core, seed in zip(user_ids.data[r, c].tolist(), seeds.data[r, c].tolist()):
                    self.generators[(r, c, core)] = torch.Generator().manual_seed(int(seed))
        self.calls.append("manual_seed")

    def sampling(self, values, ids, k, p, temp, sub_core_grids):
        assert values.layout == ttnn.TILE_LAYOUT and values.dtype == ttnn.bfloat16
        assert ids.layout == k.layout == p.layout == temp.layout == ttnn.ROW_MAJOR_LAYOUT and ids.dtype == ttnn.uint32
        rows, cols, _, _, users, width = values.data.shape
        out = torch.zeros(rows, cols, 1, 1, 1, users, dtype=torch.int64)
        for r in range(rows):
            for c in range(cols):
                for u in range(users):
                    x = ds.bf16(values.data[r, c, 0, 0, u] * temp.data[r, c, u])
                    kk = int(k.data[r, c, u])
                    order = torch.argsort(x, descending=True, stable=True)[:kk]
                    probs = ds.bf16(x[order].softmax(dim=-1))
                    cum = probs.cumsum(dim=-1)
                    over = (cum > float(p.data[r, c, u])).nonzero()
                    kept = int(over[0]) + 1 if over.numel() else kk
                    rand = float(ds.bf16(torch.rand(1, generator=self.generators[(r, c, u)])))
                    edges = (probs[:kept] / probs[:kept].sum()).cumsum(dim=-1)
                    pick = int(torch.searchsorted(edges, torch.tensor([rand]), right=True))
                    pick = 0 if pick >= kept else pick
                    out[r, c, 0, 0, 0, u] = ids.data[r, c, 0, 0, u, order[pick]]
        self.calls.append("sampling")
        return MeshTensor(out, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32)


def _bcast(a, b):
    return a.data, b.data


@pytest.fixture
def fake_mesh(monkeypatch):
    """ttnn ops on MeshTensor with the layout each needs on device; the kernel fake; DeviceSampler's uploads."""
    RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    kernel = FakeKernel()

    def all_gather(t, dim, cluster_axis, memory_config=None):
        assert cluster_axis == 1 and t.layout == RM and dim == 3
        cols = t.data.shape[1]
        gathered = torch.cat([t.data[:, k] for k in range(cols)], dim=1 + dim)
        return MeshTensor(gathered[:, None].expand(-1, cols, *gathered.shape[1:]).clone(), RM, t.dtype)

    def to_layout(t, layout, memory_config=None):
        return MeshTensor(t.data.clone(), layout, t.dtype)

    def typecast(t, dtype):
        assert t.layout == TILE, "typecast on TILE"
        if dtype == ttnn.uint32:
            assert torch.equal(t.data, t.data.round()) and (t.data >= 0).all()
            return MeshTensor(t.data.to(torch.int64), TILE, dtype)
        data = t.data.float()
        return MeshTensor(ds.bf16(data) if dtype == ttnn.bfloat16 else data, TILE, dtype)

    def binary(op):
        def run(a, b, memory_config=None, dtype=None):
            if not isinstance(b, MeshTensor):  # a scalar
                assert a.layout == TILE and a.dtype == ttnn.float32, "fp32 TILE operand"
                return MeshTensor(op(a.data, torch.tensor(float(b))).float(), TILE, ttnn.float32)
            assert a.layout == b.layout == TILE and a.dtype == b.dtype == ttnn.float32, "fp32 TILE operands"
            return MeshTensor(op(a.data, b.data).float(), TILE, ttnn.float32)

        return run

    def sort(t, dim, descending):
        assert t.layout == TILE and t.dtype == ttnn.float32 and dim == -1 and descending
        values, order = torch.sort(t.data, dim=-1, descending=True, stable=True)
        return MeshTensor(values, TILE, ttnn.float32), MeshTensor(order, TILE, ttnn.uint32)

    def gather(t, dim, index):
        assert t.layout == index.layout == RM and dim == -1 and index.dtype == ttnn.uint32
        return MeshTensor(t.data.gather(-1, index.data), RM, t.dtype)

    def tslice(t, start, end):
        assert t.layout == TILE
        sl = tuple(slice(a, b) for a, b in zip(start, end))
        return MeshTensor(t.data[(slice(None), slice(None)) + sl].clone(), TILE, t.dtype)

    def unary(op):
        def run(t, dim=None):
            assert t.layout == TILE and t.dtype == ttnn.float32
            return MeshTensor(op(t.data) if dim is None else op(t.data, dim), TILE, ttnn.float32)

        return run

    def tmax(t, dim, keepdim):
        assert t.layout == TILE and dim == -1 and keepdim
        return MeshTensor(ds.bf16(t.data.amax(dim=-1, keepdim=True)), TILE, t.dtype)  # a max rounds its inputs

    def reshape(t, shape):
        return MeshTensor(t.data.reshape(*t.data.shape[:2], *shape), t.layout, t.dtype)

    def where(cond, a, b):
        assert cond.layout == a.layout == TILE and a.dtype == ttnn.float32 and not isinstance(b, MeshTensor)
        return MeshTensor(torch.where(cond.data.bool(), a.data, torch.tensor(float(b))), TILE, ttnn.float32)

    def transpose(t, a, b):
        assert t.layout == TILE and (a, b) == (-2, -1)
        return MeshTensor(t.data.transpose(-2, -1).clone(), TILE, t.dtype)

    def concat(tensors, dim, memory_config=None):
        assert dim == -1 and all(x.layout == RM and x.dtype == tensors[0].dtype for x in tensors)
        return MeshTensor(torch.cat([x.data for x in tensors], dim=-1), RM, tensors[0].dtype)

    def deallocate(t):
        t.freed = True

    ops = dict(
        all_gather=all_gather,
        to_layout=to_layout,
        typecast=typecast,
        add=binary(torch.add),
        subtract=binary(torch.sub),
        multiply=binary(torch.mul),
        lt=binary(torch.lt),
        eq=binary(torch.eq),
        ge=binary(torch.ge),
        maximum=binary(torch.maximum),
        exp=unary(torch.exp),
        abs=unary(torch.abs),
        where=where,
        transpose=transpose,
        concat=concat,
        cumsum=lambda t, dim: unary(lambda x: x.cumsum(dim=-1))(t),
        sort=sort,
        gather=gather,
        slice=tslice,
        max=tmax,
        reshape=reshape,
        deallocate=deallocate,
        manual_seed=kernel.manual_seed,
        sampling=kernel.sampling,
    )
    for name, fn in ops.items():
        monkeypatch.setattr(ttnn, name, fn)

    def to_mesh(self, name, values):
        dtype, layout, shape = DeviceSampler.LAYOUTS[name]
        per_chip = values.reshape(self.rows, *shape(self.cols))
        data = per_chip[:, None].expand(self.rows, self.cols, *per_chip.shape[1:]).clone()
        data = data.to(torch.int64) if dtype == ttnn.uint32 else data.float()
        if dtype == ttnn.bfloat16:
            data = ds.bf16(data)
        return MeshTensor(data, layout, dtype)

    writes = []

    def write(self, name, values):
        writes.append(name)
        self.tensors[name].data = to_mesh(self, name, values).data

    def replicate(self, host, dtype, layout):
        data = host[None, None].expand(self.rows, self.cols, *host.shape).clone()
        return MeshTensor(data.to(torch.int64) if dtype == ttnn.uint32 else data.float(), layout, dtype)

    monkeypatch.setattr(DeviceSampler, "_upload", to_mesh)
    monkeypatch.setattr(DeviceSampler, "_write", write)
    monkeypatch.setattr(DeviceSampler, "_replicate", replicate)
    return SimpleNamespace(kernel=kernel, writes=writes)


ROWS = 2


def _sampler(fp32_cut=True):
    return DeviceSampler(None, ROWS, CHIPS, PART, tp_axis=1, per_chip=K, fp32_cut=fp32_cut)


def _row_candidates(g, vals=None):
    """Candidates of every user (ROWS x CHIPS), as _candidates_device gives them per chip -> (idx, val MeshTensors,
    merged candidate logits [rows, users, chips * K] with their global ids [rows, users, chips * K], greedy ids
    [rows, users] and the greedy ids as the 1b merge's device tensor)."""
    if vals is None:
        vals = torch.stack([torch.stack([_candidate_logits(g) for _ in range(CHIPS)]) for _ in range(ROWS)])
    local = torch.stack([torch.randperm(PART, generator=g)[: CHIPS * K] for _ in range(ROWS * CHIPS)])
    local = local.reshape(ROWS, CHIPS, CHIPS, K)  # [rows, users, chips, K]: distinct local ids per chip block
    v = vals.reshape(ROWS, CHIPS, CHIPS, K)
    global_ids = local + (torch.arange(CHIPS) * PART).reshape(1, 1, CHIPS, 1)
    # Chip (r, c) holds [1, 1, users, K]: user u's candidates in chip c's part.
    idx = MeshTensor(local.permute(0, 2, 1, 3).reshape(ROWS, CHIPS, 1, 1, CHIPS, K).clone(), ttnn.ROW_MAJOR_LAYOUT,
                     ttnn.uint32)  # fmt: skip
    val = MeshTensor(v.permute(0, 2, 1, 3).reshape(ROWS, CHIPS, 1, 1, CHIPS, K).clone(), ttnn.ROW_MAJOR_LAYOUT,
                     ttnn.float32)  # fmt: skip
    best = v.argmax(dim=-1)  # per chip block: its best candidate
    greedy = greedy_merge_host(local.gather(-1, best[..., None])[..., 0], v.amax(dim=-1), PART)
    greedy_t = MeshTensor(greedy[:, None, None].expand(ROWS, CHIPS, 1, CHIPS).clone(), ttnn.ROW_MAJOR_LAYOUT,
                          ttnn.uint32)  # fmt: skip
    return idx, val, vals, global_ids.reshape(ROWS, CHIPS, CHIPS * K), greedy, greedy_t


def _lanes():
    """Users drawn on device: every user but (0, 0) and (1, 3) (greedy), cycling through PARAMS."""
    out = {}
    for r in range(ROWS):
        for c in range(CHIPS):
            if (r, c) not in ((0, 0), (1, 3)):
                out[(r, c)] = PARAMS[(r * CHIPS + c) % len(PARAMS)]
    return out


def _draw(sampler, cands, positions, flags=False):
    """One device draw -> the tokens [rows, users] (and the coverage flags [rows, users] with flags)."""
    idx, val, _, _, _, greedy_t = cands
    sampler.write_seeds(positions)
    out, readback = sampler.sample(idx, val, greedy_t)
    assert (
        out.dtype == ttnn.uint32 and out.layout == ttnn.ROW_MAJOR_LAYOUT and out.data.shape == (ROWS, CHIPS, 1, CHIPS)
    )
    assert readback.dtype == ttnn.uint32 and readback.layout == ttnn.ROW_MAJOR_LAYOUT
    assert readback.data.shape == (ROWS, CHIPS, 1, 2 * CHIPS), "the tokens, then the coverage flags"
    assert torch.equal(out.data, out.data[:, :1].expand_as(out.data)), "the chips of a row drew different tokens"
    assert torch.equal(readback.data, readback.data[:, :1].expand_as(readback.data)), "a row's chips disagree"
    assert torch.equal(readback.data[..., :CHIPS], out.data), "the read-back tensor starts with the tokens"
    tokens, uncovered = out.data[:, 0, 0], readback.data[:, 0, 0, CHIPS:]
    return (tokens, uncovered) if flags else tokens


@pytest.mark.parametrize("fp32_cut", [True, False], ids=["fp32_cut", "op_cut"])
def test_the_op_chain_draws_from_the_device_distribution(fake_mesh, fp32_cut):
    g = torch.Generator().manual_seed(5)
    cands = _row_candidates(g)
    _, _, vals, global_ids, greedy, _ = cands
    sampler = _sampler(fp32_cut)
    lanes = _lanes()
    sampler.set_requests(lanes)
    steps = 1500
    counts = torch.zeros(ROWS, CHIPS, CHIPS * K)
    for step in range(steps):
        tokens = _draw(sampler, cands, torch.full((ROWS, CHIPS), 100 + step))
        for r in range(ROWS):
            for c in range(CHIPS):
                if (r, c) not in lanes:
                    assert int(tokens[r, c]) == int(greedy[r, c]), "a greedy user takes the exact greedy id"
                    continue
                pos = (global_ids[r, c] == tokens[r, c]).nonzero()
                assert pos.numel() == 1, f"user {(r, c)} drew {int(tokens[r, c])}, not one of its candidates"
                counts[r, c, int(pos)] += 1
    for (r, c), p in lanes.items():
        dist = device_distribution(vals[r, c], p.temperature, p.top_k, p.top_p, fp32_cut_on=fp32_cut)
        assert float(counts[r, c][dist == 0].sum()) == 0, f"user {(r, c)}: a token outside its kept set"
        pvalue = chi_square_pvalue(counts[r, c], dist)
        assert pvalue > 1e-4, f"user {(r, c)} {p}: draws vs device_distribution, chi-square p-value {pvalue}"
    assert fake_mesh.kernel.calls[:2] == ["manual_seed", "sampling"], "seeded right before the draw"


def test_seeds_make_the_draws_reproducible(fake_mesh):
    g = torch.Generator().manual_seed(6)
    cands = _row_candidates(g)
    lanes = {chip: PARAMS[0] for chip in _lanes()}
    seeded = {chip: UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=7) for chip in lanes}

    def run(params, sampler=None):
        sampler = sampler or _sampler()
        sampler.set_requests(params)
        return torch.stack([_draw(sampler, cands, torch.full((ROWS, CHIPS), 50 + s)) for s in range(30)])

    a, b = run(seeded), run(seeded)
    assert torch.equal(a, b), "a seeded request draws the same tokens from the same candidates"
    assert not torch.equal(a[:-1], a[1:]), "the draws differ from step to step"
    assert not torch.equal(run(lanes), run(lanes)), "unseeded requests: other bases"


def test_parameters_are_written_only_when_a_request_changes_and_seeds_ahead(fake_mesh):
    g = torch.Generator().manual_seed(7)
    cands = _row_candidates(g)
    sampler = _sampler()
    lanes = _lanes()
    sampler.set_requests(lanes)
    first = list(fake_mesh.writes)
    assert set(first) == {"k_col", "p_col", "inv_temp", "select"}, "the fp32 cut's inputs (the op's k / p: constants)"
    fake_mesh.writes.clear()
    sampler.set_requests(lanes)
    assert fake_mesh.writes == [], "the same requests: nothing written"
    positions = torch.full((ROWS, CHIPS), 10)
    assert sampler.write_seeds(positions)
    sampler.sample(*cands[:2], cands[5])
    sampler.write_seeds(positions + 1)  # ahead
    fake_mesh.writes.clear()
    assert not sampler.write_seeds(positions + 1), "the next step's seeds were written ahead"
    changed = dict(lanes)
    old = changed[(0, 1)]
    changed[(0, 1)] = UserParams(temperature=0.5, top_k=old.top_k, top_p=old.top_p)  # a new request: its temperature
    paused = {chip: p for chip, p in changed.items() if chip != (1, 2)}
    sampler.set_requests(paused)
    assert sorted(fake_mesh.writes) == ["inv_temp", "select"], "only what changed"
    assert int(sampler.host["k_col"][1, 2]) == PARAMS[(1 * CHIPS + 2) % len(PARAMS)].top_k, "a paused user keeps its k"


def _cover_threshold(kth):
    """candidates_cover's threshold for a k-th largest value, in fp32: kth - margin."""
    kth = torch.tensor(float(kth), dtype=torch.float32)
    return kth - kth.abs().clamp(min=COVER_MAGNITUDE_FLOOR) * COVER_REL_MARGIN


def _planted_ties(g, users=CHIPS):
    """Candidate logits [ROWS, users, chips * K] with planted cases, by user (r, c) -> (vals, the cases):
    - "flat": chip 2's block is one value above everything else: all of it within the margin of the k-th;
    - "at": chip 1's block holds the top values; its smallest is exactly at the threshold (uncovered: >=);
    - "below": the same, its smallest one fp32 step below the threshold (covered);
    - any other user: spread candidates (covered)."""
    vals = torch.stack([torch.stack([_candidate_logits(g) for _ in range(users)]) for _ in range(ROWS)])
    cases = {(0, 1): "flat", (0, 2): "at", (0, 3): "below", (1, 3): "flat", (1, 2): "at"}
    lanes = _lanes()
    for (r, c), case in cases.items():
        block = vals[r, c].view(users, K)
        if case == "flat":
            block[2] = 40.0
            continue
        top_k = lanes[(r, c)].top_k if (r, c) in lanes else 1
        block[1, : K - 1] = 50.0 + 0.01 * torch.arange(K - 1, 0, -1, dtype=torch.float32)  # above the rest, distinct
        threshold = _cover_threshold(block[1, top_k - 1])
        block[1, K - 1] = threshold if case == "at" else torch.nextafter(threshold, torch.tensor(float("-inf")))
    return vals, cases


@pytest.mark.parametrize("fp32_cut", [True, False], ids=["fp32_cut", "op_cut"])
def test_the_device_coverage_check_flags_what_the_host_check_rejects(fake_mesh, fp32_cut):
    g = torch.Generator().manual_seed(11)
    vals, cases = _planted_ties(g)
    cands = _row_candidates(g, vals)
    sampler = _sampler(fp32_cut)
    lanes = _lanes()
    sampler.set_requests(lanes)
    _, uncovered = _draw(sampler, cands, torch.full((ROWS, CHIPS), 3), flags=True)
    for r in range(ROWS):
        for c in range(CHIPS):
            if (r, c) not in lanes:
                assert int(uncovered[r, c]) == 0, f"greedy user {(r, c)} is never flagged"
                continue
            k = lanes[(r, c)].top_k
            merged = torch.sort(vals[r, c], descending=True).values
            host_covers = candidates_cover(vals[r, c].view(CHIPS, K), merged[k - 1])
            assert int(uncovered[r, c]) == int(not host_covers), f"user {(r, c)} ({cases.get((r, c), 'spread')})"
    expected = {"flat": 1, "at": 1, "below": 0}
    for chip, case in cases.items():
        if chip in lanes:
            assert int(uncovered[chip]) == expected[case], f"planted case {case} at {chip}"
    assert not uncovered[(1, 1)], "spread candidates are covered"


# --------------------------------------------------------------------------------------- routing and wrapper


class FakeOutputs:
    def __init__(self, rows=2, cols=4, uncovered=()):
        self.calls = []
        self.shape = (rows, cols)
        self.uncovered = uncovered  # the device users whose coverage check fails

    def sampled(self, requests):
        self.calls.append(("sampled", sorted(requests)))
        flags = torch.zeros(self.shape, dtype=torch.bool)
        for chip in self.uncovered:
            flags[chip] = True
        return torch.full(self.shape, 7), flags

    def greedy(self):
        self.calls.append(("greedy",))
        return torch.full(self.shape, 3)

    def candidates(self):
        self.calls.append(("candidates",))
        rows, cols = self.shape
        ids = torch.arange(CHIPS * K).reshape(1, 1, CHIPS, K).expand(rows, cols, CHIPS, K)
        vals = -torch.arange(CHIPS * K, dtype=torch.float32).reshape(1, 1, CHIPS, K).expand(rows, cols, CHIPS, K)
        return ids, vals

    def logits(self):
        self.calls.append(("logits",))
        return torch.zeros(*self.shape, 256)


def test_sample_step_draws_what_the_device_serves_and_samples_the_rest_on_the_host():
    p = {
        (0, 0): GENERATION_CONFIG,  # device
        (0, 1): UserParams(),  # greedy: from the same read
        (0, 2): UserParams(temperature=1.0, top_k=0, top_p=0.95),  # top_k off: full logits on the host
        (0, 3): UserParams(temperature=1.0, top_k=64, top_p=1.0),  # top_k > 32: host
        (1, 0): UserParams(temperature=1.0, top_k=20, repetition_penalty=1.1),  # penalties: host
        (1, 1): UserParams(temperature=1.0, top_k=20, logprobs=True),  # logprobs: host
        (1, 2): UserParams(temperature=0.8, top_k=32, top_p=0.9, seed=3),  # device
    }
    assert [device_samplable(x) for x in p.values()] == [True, False, False, False, False, False, True]
    requests = {chip: SlotRequest(i, params) for i, (chip, params) in enumerate(p.items())}
    sampler = TokenSampler(vocab=256, seed=0)
    outputs = FakeOutputs()
    tokens, _ = sample_step(outputs, requests, sampler, on_device=True)
    assert outputs.calls[0] == ("sampled", [(0, 0), (1, 2)])
    assert ("greedy",) not in outputs.calls, "the greedy ids come with the device draw's read"
    assert tokens[(0, 0)] == tokens[(1, 2)] == tokens[(0, 1)] == 7
    assert ("logits",) in outputs.calls
    assert sampler.path_counts["device"] == 2 and sampler.path_counts["greedy"] == 1
    off = FakeOutputs()
    sample_step(off, requests, TokenSampler(vocab=256, seed=0), on_device=False)
    assert all(c[0] != "sampled" for c in off.calls), "switch off: host sampling"


def test_a_device_user_the_coverage_check_flags_is_drawn_from_the_full_logits():
    requests = {
        (0, 0): SlotRequest(0, GENERATION_CONFIG),  # device, covered
        (0, 1): SlotRequest(1, UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=4)),  # device, flagged
    }
    sampler = TokenSampler(vocab=256, seed=0)
    outputs = FakeOutputs(uncovered=[(0, 1)])
    logits = torch.full((2, 4, 256), -10.0)
    logits[0, 1, 200] = 10.0  # the flagged user's full logits: one token holds all the mass
    outputs.logits = lambda: (outputs.calls.append(("logits",)), logits)[1]
    tokens, _ = sample_step(outputs, requests, sampler, on_device=True)
    assert tokens[(0, 0)] == 7, "a covered device user keeps its device draw"
    assert tokens[(0, 1)] == 200, "the flagged user is drawn on the host from its full logits"
    assert outputs.calls == [("sampled", [(0, 0), (0, 1)]), ("logits",)], "one draw read, then the full logits"
    assert sampler.path_counts["device"] == 1 and sampler.path_counts["device_full_ties"] == 1


def test_sampled_feeds_the_draw_back_and_writes_the_next_seeds(fake_mesh, monkeypatch):
    g = torch.Generator().manual_seed(8)
    cands = _row_candidates(g)
    sampler = _sampler()
    copies = []
    monkeypatch.setattr(ttnn, "copy", lambda src, dst: copies.append((src, dst)))
    token_ids = DecodeTokenIds()
    token_ids.tensor = "shared ids"
    stamp = token_ids.replayed()
    slots = SlotTable(ROWS, CHIPS)
    slots.position[:] = 40
    model = SimpleNamespace(
        device_sampler=sampler,
        device_sampling=True,
        slots=slots,
        device_sample=lambda idx, val, greedy: sampler.sample(idx, val, greedy),
        _row_values_host=lambda t, fields: t.data[:, 0, 0].reshape(ROWS, fields, CHIPS).unbind(dim=1),
        candidates_device=lambda logits, logits_rm: cands[:2],
    )
    outputs = DecodeStepOutputs(model, ("logits", None, None, "rm", cands[5]), owned=False, token_ids=token_ids,
                                stamp=stamp)  # fmt: skip
    lanes = {(0, 1): GENERATION_CONFIG}
    ids, uncovered = outputs.sampled(lanes)
    assert uncovered.dtype == torch.bool and not uncovered.any(), "spread candidates: no coverage fallback"
    assert copies and copies[0][1] == "shared ids", "the draw is copied into the shared token ids"
    assert torch.equal(token_ids.held, ids), "recorded: a next step fed these ids writes none"
    assert int(ids[0, 0]) == int(cands[4][0, 0]), "a greedy user's id"
    assert torch.equal(sampler.host["seeds"], sampler.seeds_at(slots.position + 1)), "the next step's seeds, ahead"


def test_the_wrapper_samples_no_device_request_on_the_host(monkeypatch):
    from models.demos.qwen38_flash_next.tests import test_vllm_wrapper as tw
    from models.demos.qwen38_flash_next.tt import qwen38_vllm
    from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM

    monkeypatch.setattr(qwen38_vllm, "log_active_config", lambda *a, **k: None)  # (the recording model has no layers)
    model = tw.RecordingModel()
    started = []
    model.device_sampling = True
    model.device_sampler = SimpleNamespace(start=started.append)

    class Outputs(tw._StepOutputs):
        def sampled(self, requests):
            self.requests = requests
            return torch.full((tw.ROWS, tw.COLS), 9), torch.zeros(tw.ROWS, tw.COLS, dtype=torch.bool)

    model.decode_slots_outputs = lambda tokens, active: Outputs(model.decode_slots(tokens, active))
    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=tw.COLS)
    n = tw.ROWS * tw.COLS
    tw._prefill(wrapper, [[1, 2, 3, 4]], [0])
    assert started == [(0, 0)], "a new request resets its device seed base"
    monkeypatch.setattr(wrapper.sampler, "from_candidates", lambda *a: pytest.fail("host draw of a device request"))
    start_pos = torch.full((n,), -1)
    start_pos[0] = 4
    sampling = SimpleNamespace(temperature=[1.0] * n, top_k=[20] * n, top_p=[0.95] * n, seed=[None] * n)
    out = wrapper.decode_forward(torch.zeros(n, dtype=torch.long), start_pos, sampling_params=sampling)
    assert int(out[0]) == 9


# ------------------------------------------------------------------------------------------------------ Galaxy


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("fp32_cut", [True, False], ids=["fp32_cut", "op_cut"])
def test_device_sampling_distribution_galaxy(mesh_device, fp32_cut):
    """DeviceSampler on the Galaxy (8 x 4) with synthetic candidates, with the fp32 cut and with the op's own bf16 cut:
    STEPS draws per user. Every row's chips agree, greedy users keep the merged greedy id, drawn tokens are in the
    user's top-k, the draws follow device_distribution (chi-square; a failure points at the uniform / rounding model)
    and, with the fp32 cut, stay close to vLLM's distribution (total variation; the op cut's is printed: its bf16 cut
    can move a whole token), and the same seeds draw the same tokens. The per-parameter-set TV lines (the serving
    settings are T 1.0 / top_k 20 / top_p 0.95) decide QWEN38_DEVICE_SAMPLING's default."""
    steps = 2000
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(9)
    sampler = DeviceSampler(mesh_device, rows, cols, PART, tp_axis=1, fp32_cut=fp32_cut)
    vals = torch.stack([torch.stack([_candidate_logits(g) for _ in range(cols)]) for _ in range(rows)])
    global_ids, greedy, idx4, val4, greedy_t = _galaxy_candidates(mesh_device, g, vals)
    lanes = {(r, c): PARAMS[(r * cols + c) % len(PARAMS)] for r in range(rows) for c in range(cols) if (r + c) % 5}
    sampler.set_requests(lanes)

    def draw(position):
        tokens, uncovered = _galaxy_draw(mesh_device, sampler, position, idx4, val4, greedy_t)
        assert not uncovered.any(), f"position {position}: spread candidates flagged {uncovered.nonzero().tolist()}"
        return tokens

    try:
        counts = torch.zeros(rows, cols, cols * K)
        first = []
        for step in range(steps):
            tokens = draw(1000 + step)
            if step < 20:
                first.append(tokens)
            for r in range(rows):
                for c in range(cols):
                    if (r, c) not in lanes:
                        assert int(tokens[r, c]) == int(greedy[r, c]), f"greedy user {(r, c)}"
                        continue
                    pos = (global_ids[r, c] == tokens[r, c]).nonzero()
                    assert pos.numel() == 1, f"user {(r, c)} drew {int(tokens[r, c])}, not a candidate"
                    counts[r, c, int(pos)] += 1
        again = [draw(1000 + step) for step in range(20)]
        assert all(torch.equal(a, b) for a, b in zip(first, again)), "the same seeds drew other tokens"
        worst_tv, worst_p = 0.0, 1.0
        for (r, c), p in lanes.items():
            dev = device_distribution(vals[r, c], p.temperature, p.top_k, p.top_p, fp32_cut_on=fp32_cut)
            ref = reference_distribution(vals[r, c], p.temperature, p.top_k, p.top_p)
            ranked = vals[r, c] if fp32_cut else _device_values(vals[r, c], p.temperature)
            top = torch.argsort(ranked, descending=True, stable=True)[: p.top_k]
            outside = torch.ones(cols * K, dtype=torch.bool)
            outside[top] = False
            assert float(counts[r, c][outside].sum()) == 0, f"user {(r, c)}: a token outside its top-k"
            emp = counts[r, c] / steps
            tv = total_variation(emp, ref)
            pvalue = chi_square_pvalue(counts[r, c], dev)
            emulated = total_variation(dev, ref)  # the emulated gap, without the sampling noise
            print(
                f"user {(r, c)} T {p.temperature} top_k {p.top_k} top_p {p.top_p} fp32 cut {fp32_cut}: TV vs vLLM "
                f"{tv:.4f} (emulated {emulated:.4f}), chi-square vs device_distribution p {pvalue:.3g}"
            )
            worst_tv, worst_p = max(worst_tv, tv), min(worst_p, pvalue)
            # Sampling noise of 2000 draws over <= 32 tokens is ~0.03-0.05 TV; plus the bf16 effects (~0.01).
            assert not fp32_cut or tv < 0.08, f"user {(r, c)}: draws far from vLLM's distribution (TV {tv:.4f})"
        print(
            f"device sampling (fp32 cut {fp32_cut}): worst TV vs vLLM {worst_tv:.4f}, worst chi-square p vs emulation "
            f"{worst_p:.3g}"
        )
        assert worst_p > 1e-6, "the draws do not follow device_distribution: check the uniform / rounding model"
    finally:
        for t in (idx4, val4, greedy_t):
            ttnn.deallocate(t)


def _galaxy_candidates(mesh_device, g, vals):
    """Candidate logits vals [rows, users, chips * K] -> (global ids [rows, users, chips * K], the merged greedy ids
    [rows, users], and on the mesh: idx and val per chip [1, 1, users, K] (as _candidates_device makes them), the row's
    merged greedy ids [1, users] per chip (as _resolve_greedy_device makes them))."""
    rows, cols = mesh_device.shape
    local = torch.stack([torch.randperm(PART, generator=g)[: cols * K] for _ in range(rows * cols)])
    local = local.reshape(rows, cols, cols, K)  # [rows, users, chips, K]
    v = vals.reshape(rows, cols, cols, K)
    global_ids = (local + (torch.arange(cols) * PART).reshape(1, 1, cols, 1)).reshape(rows, cols, cols * K)
    greedy = greedy_merge_host(local.gather(-1, v.argmax(-1, keepdim=True))[..., 0], v.amax(-1), PART)

    def upload(x, dtype, dims):
        return ttnn.from_torch(
            x,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=dims),
        )

    idx4 = upload(local.permute(0, 2, 1, 3).contiguous().to(torch.int32), ttnn.uint32, (0, 1))
    val4 = upload(v.permute(0, 2, 1, 3).contiguous().float(), ttnn.float32, (0, 1))
    greedy_t = upload(greedy.to(torch.int32), ttnn.uint32, (0, None))
    return global_ids, greedy, idx4, val4, greedy_t


def _galaxy_draw(mesh_device, sampler, position, idx4, val4, greedy_t):
    """One device draw on the mesh -> (tokens [rows, users], coverage flags [rows, users]) from the read-back tensor
    (the chips of a row must agree; it starts with the tokens the draw feeds back)."""
    rows, cols = mesh_device.shape
    compose = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))
    sampler.write_seeds(torch.full((rows, cols), position))
    out, readback = sampler.sample(idx4, val4, greedy_t)
    try:
        tokens = ttnn.to_torch(out, mesh_composer=compose).reshape(rows, cols, cols).long()
        both = ttnn.to_torch(readback, mesh_composer=compose).reshape(rows, cols, 2 * cols).long()
    finally:
        ttnn.deallocate(out)
        ttnn.deallocate(readback)
    assert torch.equal(both, both[:, :1].expand_as(both)), f"position {position}: a row's chips disagree"
    assert torch.equal(both[..., :cols], tokens), "the read-back tensor starts with the tokens"
    return both[:, 0, :cols], both[:, 0, cols:]


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("fp32_cut", [True, False], ids=["fp32_cut", "op_cut"])
def test_device_coverage_check_galaxy(mesh_device, fp32_cut):
    """The coverage check on the Galaxy (DeviceSampler._uncovered): on planted ties in every row (_planted_ties: a
    flat block, a block's smallest candidate exactly at the threshold, one fp32 step below it) the device flags
    exactly the device users sampling.candidates_cover rejects, and no greedy user."""
    rows, cols = mesh_device.shape
    assert cols == CHIPS, "the planted cases assume 4 users per row"
    g = torch.Generator().manual_seed(12)
    planted = [_planted_ties(g) for _ in range(rows // ROWS)]
    vals, cases = torch.cat([v for v, _ in planted]), planted[0][1]
    lanes = {(r, c): p for r in range(rows) for (rr, c), p in _lanes().items() if rr == r % ROWS}
    sampler = DeviceSampler(mesh_device, rows, cols, PART, tp_axis=1, fp32_cut=fp32_cut)
    _, _, idx4, val4, greedy_t = _galaxy_candidates(mesh_device, g, vals)
    try:
        sampler.set_requests(lanes)
        _, uncovered = _galaxy_draw(mesh_device, sampler, 5, idx4, val4, greedy_t)
    finally:
        for t in (idx4, val4, greedy_t):
            ttnn.deallocate(t)
    expected = torch.zeros(rows, cols, dtype=torch.long)
    for (r, c), p in lanes.items():
        merged = torch.sort(vals[r, c], descending=True).values
        expected[r, c] = int(not candidates_cover(vals[r, c].view(cols, K), merged[p.top_k - 1]))
    print(f"coverage flags (fp32 cut {fp32_cut}): device {uncovered.tolist()}, host {expected.tolist()}")
    assert int(expected.sum()) > 0, "the planted cases flag some device users"
    missed = (expected.bool() & ~uncovered.bool()).nonzero().tolist()
    assert not missed, f"users candidates_cover rejects that the device did not flag: {missed}"
    # The device's fp32 multiply / subtract may round the threshold to a neighbour of the host's, so a smallest
    # candidate within an fp32 step or two of it can be flagged on device only (one more fallback to the full logits,
    # never a missed one). Only the planted "below" case sits there; every other user must agree exactly.
    extra = {tuple(rc) for rc in (uncovered.bool() & ~expected.bool()).nonzero().tolist()}
    at_threshold = {
        (r, c) for r in range(rows) for (rr, c), case in cases.items() if rr == r % ROWS and case == "below"
    }
    assert extra <= at_threshold, f"device-only flags away from the threshold: {sorted(extra - at_threshold)}"


def test_the_generator_samples_like_the_server(monkeypatch):
    """generator.decode_forward(sampling=...) (the bench's --sampling): sample_step with the model's device_sampling;
    a new batch restarts every user's device seed base."""
    from models.demos.qwen38_flash_next.tests import test_generator as tg
    from models.demos.qwen38_flash_next.tt import generator as generator_module
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    monkeypatch.setattr(generator_module, "log_active_config", lambda *a, **k: None)  # (no layers here)
    model = tg.ScriptedModel({s: [1, 2, 3] for s in range(tg.ROWS * tg.COLS)})
    started, drawn = [], []
    model.device_sampling = True
    model.device_sampler = SimpleNamespace(start=started.append)

    class Outputs:
        def sampled(self, requests):
            drawn.append(sorted(requests))
            return torch.full((tg.ROWS, tg.COLS), 5), torch.zeros(tg.ROWS, tg.COLS, dtype=torch.bool)

        def close(self):
            pass

    model.decode_slots_outputs = lambda tokens, active: (model.slots.position.__iadd__(active.long()), Outputs())[1]
    gen = Qwen38FlashNextGenerator(model)
    gen.prefill_forward([torch.tensor([1, 2]), torch.tensor([3, 4])])
    assert started == [divmod(s, model.cols) for s in gen.slots]
    out = gen.decode_forward(torch.tensor([1, 1]), sampling=GENERATION_CONFIG)
    assert out.tolist() == [5, 5] and drawn == [sorted(divmod(s, model.cols) for s in gen.slots)]
