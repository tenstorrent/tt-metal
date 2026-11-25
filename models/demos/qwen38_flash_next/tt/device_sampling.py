# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sampled decode tokens drawn on device from the TEN-40 candidates (device token feedback, TEN-111 increment 1c).

Input: each chip's CANDIDATES_PER_CHIP best logits per user of its row over its vocabulary part, as
Qwen38FlashNextModel._candidates_device makes them (index in the part uint32, exact fp32 value, ROW_MAJOR
[1, 1, users, K]). Only that interface is consumed, so a later producer (a candidate kernel inside the LM head) can
replace it. Per step (DeviceSampler.sample, device ops only):
- the row's candidates are gathered on every chip of the row (all_gather along the row: [1, 1, users, chips * K]) and
  rebased to global vocabulary ids (fp32 add of each chip block's first id on TILE: exact below 2**24);
- with the fp32 cut (DeviceSampler(fp32_cut=True), the default): the row's candidates are sorted in fp32 (ttnn.sort,
  descending), shifted by the first (the maximum) and multiplied by 1 / temperature in fp32; top-k keeps the first k
  positions, top-p keeps a position while the probability mass before it (fp32 exp, cumsum) is below p of the kept
  mass, as vLLM's apply_top_k_top_p; dropped logits go to -1e30. Then ttnn.sampling (bf16 inside) only draws among
  the kept candidates: k = 32 >= any kept count, p = DEVICE_P_OFF (no second cut);
- without it (fp32_cut=False, measurable for comparison): the values are shifted by the user's maximum and scaled in
  fp32, and ttnn.sampling applies top-k (k <= 32) and top-p (cumulative > p, bf16 p) itself on bf16 values: a bf16
  tie at either cut can move a whole token (emulated TV from vLLM up to ~13 %);
- either way the values reach the op in bf16 (after the shift the kept logits lie near 0, where bf16 is finest);
  each user's PRNG is seeded with the step's seed (ttnn.manual_seed on the user's core) right before the draw;
- greedy users keep the exactly merged greedy id of the step (Qwen38FlashNextModel._resolve_greedy_device): the
  sampled and greedy ids are combined in fp32 (exact integers) by a per-user 0 / 1 selector, cast to uint32;
- the host path's candidate coverage check (sampling.candidates_cover) runs on device too (_uncovered): a chip's
  top-k selects on bf16 values, so when all of a chip's candidates lie at or above the k-th largest minus its bf16
  rounding margin, a logit the chip left out may belong in the kept set. The draw cannot recover it, so the step
  returns a per-user flag with the tokens (one read) and the host draws those users from the full logits
  (sampling.sample_step), as it does for its own requests.
Every chip of a row runs the same draw on the same inputs and seeds, so the row agrees (checked at the read-back).

Persistent device inputs (allocated with the model, before any decode trace): per-user k, p, 1 / temperature and the
selector, written only when a user's request changes (a join, a leave, other parameters); the per-step seeds, a
function of the request's seed and the user's position (step_seed), written for the next step right after a draw
(behind it on the queue, like the position inputs written ahead), so a steady step writes nothing before its draw.
A fixed seed per user would repeat the same uniform every step, and the PRNG state does not survive the step's other
SFPU work (upstream reseeds before every draw too), hence a seed per step.

What is served on device (device_samplable): temperature > 0, 0 < top_k <= DEVICE_SAMPLING_MAX_TOP_K, no penalties,
no logprobs. Everything else keeps the host path of tt/sampling.py (candidates or full logits).

The distribution, not the tokens, matches vLLM's host sampler: inside ttnn.sampling the logits and probabilities are
bf16 and the uniform is one bf16 value (and without the fp32 cut, p is bf16 and the cuts see bf16 values).
device_distribution emulates that (for a given uniform grid model), and reference_distribution is vLLM's over the same
candidates; tests/test_device_sampling.py bounds their difference.
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.sampling import (  # noqa: F401 - device_samplable: re-exported
    CANDIDATES_PER_CHIP,
    COVER_MAGNITUDE_FLOOR,
    COVER_REL_MARGIN,
    DEVICE_SAMPLING_MAX_TOP_K,
    device_samplable,
    top_k_top_p,
)
from models.demos.qwen38_flash_next.tt.slots import DECODE_CQ

# ttnn.manual_seed skips the PRNG initialization for this seed value; seeds stay in [1, SEED_SKIP).
SEED_SKIP = 0xFFFFFFFF
# The device p of a request without top-p (top_p = 1): above any cumulative probability, so ttnn.sampling's cut
# (cumulative > p) never fires. p = 1.0 itself would cut the tail whenever the bf16 probabilities' sum rounds above 1
# (an emulated TV distance up to ~0.1 from vLLM at top_k 5). The op documents p in [0, 1] but checks only its dtype.
DEVICE_P_OFF = 2.0
# The fp32 cut's stand-in for -inf on the dropped candidates: finite (bf16 keeps it), exp of it is 0.
DROPPED_LOGIT = -1e30
MASK64 = (1 << 64) - 1
GOLDEN64 = 0x9E3779B97F4A7C15  # 2**64 / golden ratio: splitmix64's increment


def splitmix64(x):
    """The splitmix64 finalizer: a well-mixed 64-bit hash of x (int)."""
    x = (x + GOLDEN64) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def step_seed(base, position):
    """The device PRNG seed of a user's draw at this position (the tokens before it): a hash of the request's base
    (request_base) and the position, in [1, SEED_SKIP). The same request seed and position give the same seed."""
    return 1 + splitmix64(base ^ ((position * GOLDEN64) & MASK64)) % (SEED_SKIP - 1)


def request_base(seed, generator):
    """A request's seed base: from its seed when it has one (reproducible), else drawn from generator."""
    if seed is None:
        return int(torch.randint(0, 1 << 62, (1,), generator=generator))
    return splitmix64(int(seed) & MASK64)


def bf16(x):
    return torch.as_tensor(x, dtype=torch.float32).bfloat16().float()


def reference_distribution(vals, temperature, top_k, top_p):
    """vLLM's sampling distribution over one user's merged candidates (vals [M] fp32; tt/sampling.py's host path):
    softmax(top_k_top_p(vals / T)) -> probabilities [M]."""
    return top_k_top_p(vals.float() / temperature, top_k, top_p).softmax(dim=-1)


def uniform_grid():
    """The device's uniform draw as modelled here: a uniform fp32 in [0, 1) rounded to bf16 (round to nearest even)
    -> (bf16 values [G] ascending, their probabilities [G]). A value that rounds up to 1.0 is kept (its draw falls
    through to the first token, as the kernel's default)."""
    lo = torch.arange(0x0000, 0x3F80 + 1, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()  # 0 .. 1.0
    mid = torch.cat([torch.zeros(1), (lo[1:] + lo[:-1]) / 2, torch.ones(1)])
    widths = (mid[1:].clamp(max=1.0) - mid[:-1].clamp(max=1.0)).clamp(min=0)
    return lo, widths / widths.sum()


def device_p(top_p):
    """The p the device takes for a request's top_p: bf16 of it, DEVICE_P_OFF without top-p."""
    return DEVICE_P_OFF if top_p >= 1.0 else float(bf16(top_p))


def fp32_cut(vals, temperature, top_k, top_p):
    """The fp32 cut of one user's merged candidates (vals [M] fp32), as DeviceSampler.sample computes it on device ->
    (the values passed to ttnn.sampling in sorted order [M]: (v - max) * (1 / T), DROPPED_LOGIT where cut; the sort
    order [M]). Top-k: the first k sorted positions; top-p: a position is kept while the mass before it is below p of
    the top-k mass (vLLM: drop while the ascending cumulative probability <= 1 - p; at least one kept)."""
    order = torch.argsort(vals.float(), descending=True, stable=True)
    v = vals.float()[order]
    inv_temp = torch.tensor(1.0 / temperature, dtype=torch.float32)
    scaled = (v - v[0]) * inv_temp
    keep_k = (torch.arange(v.numel()) < top_k).float()
    e = scaled.exp() * keep_k
    cum = e.cumsum(dim=-1)
    p = top_p if top_p < 1.0 else DEVICE_P_OFF
    keep = keep_k * ((cum - e) < p * cum[-1]).float()
    return scaled + (keep - 1.0) * -DROPPED_LOGIT, order


def op_distribution(x, k, p, grid=None):
    """ttnn.sampling's draw over values x [M] (any order; emulating its kernel): bf16 values, a stable top-k (lowest
    position among equal values), softmax probabilities in bf16, top-p as the shortest prefix with fp32 cumulative > p,
    and the first kept token whose cumulative / total exceeds the bf16 uniform (uniform_grid) -> probabilities [M]."""
    lo, w = uniform_grid() if grid is None else grid
    x = bf16(x)
    order = torch.argsort(x, descending=True, stable=True)[:k]
    probs = bf16(x[order].softmax(dim=-1))
    cum = probs.cumsum(dim=-1)
    over = (cum > p).nonzero()
    kept = int(over[0]) + 1 if over.numel() else k
    probs = probs[:kept]
    total = probs.sum()
    edges = (probs / total).cumsum(dim=-1)  # the kernel adds prob / total one by one; fp32 rounding ignored here
    pick = torch.searchsorted(edges, lo, right=True)  # first edge > u
    pick = torch.where(pick >= kept, torch.zeros_like(pick), pick)  # no edge > u: the first token
    out = torch.zeros(x.numel())
    out.index_add_(0, order[:kept][pick], w)
    return out


def device_distribution(vals, temperature, top_k, top_p, grid=None, fp32_cut_on=True):
    """The device draw's distribution over one user's merged candidates (vals [M] fp32), emulating
    DeviceSampler.sample and ttnn.sampling's kernel (op_distribution) -> probabilities [M]. fp32_cut_on: the cut in
    fp32 before the op (fp32_cut), else the op's own bf16 cut."""
    if fp32_cut_on:
        x, order = fp32_cut(vals, temperature, top_k, top_p)
        out = torch.zeros(vals.numel())
        out[order] = op_distribution(x, DEVICE_SAMPLING_MAX_TOP_K, DEVICE_P_OFF, grid)
        return out
    x = (vals.float() - vals.float().max()) * torch.tensor(1.0 / temperature, dtype=torch.float32)
    return op_distribution(x, top_k, device_p(top_p), grid)


class DeviceSampler:
    """The persistent device inputs of the device draw and its ops (module docstring). Built with the model, before
    any decode trace; rows x cols users, one per chip, chip c of a row holding vocabulary ids [c * part, (c + 1) *
    part)."""

    def __init__(self, mesh, rows, cols, part, tp_axis, per_chip=CANDIDATES_PER_CHIP, fp32_cut=True):
        width = cols * per_chip
        tiles = width // ttnn.TILE_SIZE
        assert width % ttnn.TILE_SIZE == 0 and tiles & (tiles - 1) == 0, f"ttnn.sampling needs 2^n tiles, not {width}"
        self.mesh, self.rows, self.cols, self.tp_axis = mesh, rows, cols, tp_axis
        self.width, self.per_chip = width, per_chip
        # Top-k / top-p in fp32 before ttnn.sampling (module docstring); False: the op's own bf16 cut (comparison).
        self.fp32_cut = fp32_cut
        # One core per user of the row: the cores the draw runs on and whose PRNGs manual_seed sets.
        self.cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, 0))})
        # The host record of what the device inputs hold, per user [rows, cols].
        self.host = {
            "k": torch.ones(rows, cols, dtype=torch.int64),  # the op's top-k (without the fp32 cut)
            "p": torch.ones(rows, cols),  # the op's top-p, bf16 (without the fp32 cut)
            "k_col": torch.ones(rows, cols),  # the fp32 cut's top-k (and the coverage check's, either way)
            "p_col": torch.ones(rows, cols),  # the fp32 cut's top-p (DEVICE_P_OFF without top-p)
            "inv_temp": torch.ones(rows, cols),
            "select": torch.zeros(rows, cols),  # 1: the user's token is the device draw, 0: the greedy id
            "seeds": torch.ones(rows, cols, dtype=torch.int64),
        }
        self.writes = {name: 0 for name in self.host}
        self.bases = {}  # (row, col) -> (request seed, base): the seed base of the user's request
        self.generator = torch.Generator().manual_seed(int(torch.randint(0, 1 << 62, (1,))))
        self.tensors = {name: self._upload(name, self.host[name]) for name in self.host}
        starts = torch.arange(cols, dtype=torch.float32).repeat_interleave(per_chip) * part
        self.constants = {
            "block_starts": self._replicate(starts.reshape(1, 1, 1, width), ttnn.float32, ttnn.TILE_LAYOUT),
            "temp": self._replicate(torch.ones(cols), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),  # 1 / T applied before
            "user_ids": self._replicate(torch.arange(cols, dtype=torch.int64), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            # The op's k and p behind the fp32 cut: every kept candidate, no second cut.
            "k_all": self._replicate(
                torch.full((cols,), DEVICE_SAMPLING_MAX_TOP_K), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
            ),
            "p_off": self._replicate(torch.full((cols,), DEVICE_P_OFF), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            "positions": self._replicate(
                torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width), ttnn.float32, ttnn.TILE_LAYOUT
            ),
        }

    # The device layout of each per-user input: (dtype, layout, per-chip shape of a row's users).
    LAYOUTS = {
        "k": (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, lambda c: (c,)),
        "p": (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, lambda c: (c,)),
        "inv_temp": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)),
        "k_col": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)),
        "p_col": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)),
        "select": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, 1, c)),
        "seeds": (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, lambda c: (c,)),
    }

    def _host_tensor(self, name, values, device=None):
        """values [rows, cols] -> the mesh-mapped tensor of input `name`: chip (r, c) holds row r's users."""
        dtype, layout, shape = self.LAYOUTS[name]
        per_chip = shape(self.cols)
        host = values.reshape(self.rows, *per_chip).reshape(self.rows * per_chip[0], *per_chip[1:])
        host = host.to(torch.int32) if dtype == ttnn.uint32 else host.float()
        return ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG if device is not None else None,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, None)),
        )

    def _upload(self, name, values):
        return self._host_tensor(name, values, device=self.mesh)

    def _write(self, name, values):
        ttnn.copy_host_to_device_tensor(self._host_tensor(name, values), self.tensors[name], cq_id=DECODE_CQ)

    def _replicate(self, host, dtype, layout):
        host = host.to(torch.int32) if dtype == ttnn.uint32 else host.float()
        return ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _set(self, name, values):
        """Write input `name` when values [rows, cols] differ from what it holds. -> whether it was written."""
        if torch.equal(values, self.host[name]):
            return False
        self._write(name, values)
        self.host[name] = values.clone()
        self.writes[name] += 1
        return True

    def start(self, chip):
        """A new request on chip (row, col): its seed base is set again at its first draw."""
        self.bases.pop(tuple(chip), None)

    def set_requests(self, requests):
        """The users drawn on device this step: {(row, col): UserParams} -> the per-user inputs, written only where a
        user's parameters changed. The others' select goes to 0; their other inputs keep their values (no write when a
        user only pauses)."""
        # The cut's k / p, or the op's (behind the fp32 cut the op's are constants); k_col for the coverage check.
        names = ("k_col", "p_col", "inv_temp", "select") if self.fp32_cut else ("k", "p", "k_col", "inv_temp", "select")
        new = {n: self.host[n].clone() for n in names}
        new["select"].zero_()
        for chip, params in requests.items():
            chip = tuple(chip)
            assert device_samplable(params), f"user {chip} is not drawn on device: {params}"
            values = {
                "k": params.top_k,
                "p": device_p(params.top_p),
                "k_col": float(params.top_k),
                "p_col": params.top_p if params.top_p < 1.0 else DEVICE_P_OFF,
                "inv_temp": 1.0 / params.temperature,
                "select": 1.0,
            }
            for n in names:
                new[n][chip] = values[n]
            seed = params.seed
            held = self.bases.get(chip)
            if held is None or held[0] != seed:
                self.bases[chip] = (seed, request_base(seed, self.generator))
        for name in names:
            self._set(name, new[name])

    def seeds_at(self, positions):
        """The seeds of the device users' draws at positions [rows, cols] (1 elsewhere)."""
        seeds = torch.ones(self.rows, self.cols, dtype=torch.int64)
        for chip, (_, base) in self.bases.items():
            if self.host["select"][chip]:
                seeds[chip] = step_seed(base, int(positions[chip]))
        return seeds

    def write_seeds(self, positions):
        """The seeds of the draws at positions [rows, cols], written unless already there (written ahead)."""
        return self._set("seeds", self.seeds_at(positions))

    def sample(self, idx, val, greedy_ids):
        """Device ops (no host read): the row's candidates (idx uint32 / val fp32 ROW_MAJOR [1, 1, users, K] per chip)
        and the step's merged greedy ids ([1, users] uint32 ROW_MAJOR) -> (each user's token, [1, users] uint32
        ROW_MAJOR on every chip of the row: the device draw where select is 1, the greedy id elsewhere; the read-back
        tensor, [1, 2 * users] uint32 ROW_MAJOR: the tokens, then per user 1 where the coverage check failed (_uncovered),
        else 0). The caller frees both."""
        TILE, RM, dram, F32 = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32
        users, t, c = self.cols, self.tensors, self.constants
        owned = []

        def own(x):
            owned.append(x)
            return x

        try:
            # The row's candidates on every chip of it, ids rebased to global ids (chip block b: + b * part).
            index = own(ttnn.all_gather(idx, dim=3, cluster_axis=self.tp_axis, memory_config=dram))
            values = own(ttnn.all_gather(val, dim=3, cluster_axis=self.tp_axis, memory_config=dram))
            index_f32 = own(ttnn.typecast(own(ttnn.to_layout(index, TILE, memory_config=dram)), F32))
            ids_f32 = own(ttnn.add(index_f32, c["block_starts"], memory_config=dram))
            v = own(ttnn.to_layout(values, TILE, memory_config=dram))
            sorted_v, order = ttnn.sort(v, dim=-1, descending=True)  # fp32 TILE, uint32 TILE
            own(sorted_v), own(order)
            uncovered = self._uncovered(v, sorted_v, own)
            if self.fp32_cut:
                logits, ids = self._cut(sorted_v, order, ids_f32, own)
                k, p = c["k_all"], c["p_off"]
            else:
                ids = own(ttnn.to_layout(own(ttnn.typecast(ids_f32, ttnn.uint32)), RM, memory_config=dram))
                # (logit - the user's max) / T in fp32, then bf16. The max only shifts every value of a user alike,
                # so its own rounding does not change the distribution.
                top = own(ttnn.max(v, dim=-1, keepdim=True))
                scaled = own(ttnn.multiply(own(ttnn.subtract(v, top)), t["inv_temp"]))
                logits = own(ttnn.typecast(scaled, ttnn.bfloat16))
                k, p = t["k"], t["p"]
            # Seed every user's core right before its draw (no SFPU work in between).
            ttnn.manual_seed(seeds=t["seeds"], user_ids=c["user_ids"], sub_core_grids=self.cores)
            drawn = own(
                ttnn.sampling(logits, ids, k=k, p=p, temp=c["temp"], sub_core_grids=self.cores)
            )  # uint32 [1, 1, 1, users]
            # token = greedy + select * (drawn - greedy), in fp32: exact for ids below 2**24.
            drawn_f32 = own(ttnn.typecast(own(ttnn.to_layout(drawn, TILE, memory_config=dram)), F32))
            greedy = own(ttnn.reshape(greedy_ids, (1, 1, 1, users)))
            greedy_f32 = own(ttnn.typecast(own(ttnn.to_layout(greedy, TILE, memory_config=dram)), F32))
            delta = own(ttnn.multiply(own(ttnn.subtract(drawn_f32, greedy_f32)), t["select"]))
            token_f32 = own(ttnn.add(greedy_f32, delta))
            token = own(ttnn.to_layout(own(ttnn.typecast(token_f32, ttnn.uint32)), RM, memory_config=dram))
            out = ttnn.reshape(token, (1, users))
            if out.buffer_address() == token.buffer_address():  # a view: token's buffer is the result's
                # By identity: list.remove compares with ==, which ttnn maps to an on-device ttnn.eq.
                owned[:] = [x for x in owned if x is not token]
            readback = ttnn.concat([out, uncovered], dim=-1, memory_config=dram)
            # greedy is a reshape of the caller's greedy_ids: a view must not be freed here.
            if greedy.buffer_address() == greedy_ids.buffer_address():
                owned[:] = [x for x in owned if x is not greedy]
        finally:
            for x in owned:
                ttnn.deallocate(x)
        return out, readback

    def _uncovered(self, v, sorted_v, own):
        """sampling.candidates_cover on device, per user: 1 where some chip's candidates may have left out a logit >=
        the user's k-th largest, else 0 (0 for the users not drawn on device: select 0). v: the row's candidates, chip
        block b in columns [b * K, (b + 1) * K) (fp32 TILE [1, 1, users, W]); sorted_v: them sorted descending ->
        uint32 ROW_MAJOR [1, users]. A chip is uncovered when its smallest candidate is >= k-th - margin, i.e. when
        all its K candidates are: counted with an fp32 cumsum of 0 / 1 (exact), so no reduction rounds a value."""
        TILE, RM, dram, F32 = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32
        users, width, per_chip, t, c = self.cols, self.width, self.per_chip, self.tensors, self.constants
        chips = width // per_chip

        def column(x, end):  # [1, 1, users, 1]: column end - 1 of x
            return own(ttnn.slice(x, (0, 0, 0, end - 1), (1, 1, users, end)))

        # The k-th largest: the sorted value at position k - 1, picked by a one-hot (where: no 0 * inf) and an fp32
        # cumsum of one nonzero value (exact).
        at_k = own(ttnn.eq(c["positions"], own(ttnn.subtract(t["k_col"], 1.0)), dtype=F32))
        kth = column(own(ttnn.cumsum(own(ttnn.where(at_k, sorted_v, 0.0)), dim=-1)), width)
        magnitude = own(ttnn.maximum(own(ttnn.abs(kth)), COVER_MAGNITUDE_FLOOR))
        threshold = own(ttnn.subtract(kth, own(ttnn.multiply(magnitude, COVER_REL_MARGIN))))
        # Candidates >= the threshold, counted per chip block from the running count at the block edges.
        running = own(ttnn.cumsum(own(ttnn.ge(v, threshold, dtype=F32)), dim=-1))
        uncovered = None
        for b in range(chips):
            count = column(running, (b + 1) * per_chip)
            if b > 0:
                count = own(ttnn.subtract(count, column(running, b * per_chip)))
            full = own(ttnn.ge(count, float(per_chip), dtype=F32))  # every candidate of the chip
            uncovered = full if uncovered is None else own(ttnn.maximum(uncovered, full))
        # As a row [1, 1, 1, users], for the device users only.
        flags = own(ttnn.multiply(own(ttnn.transpose(uncovered, -2, -1)), t["select"]))
        flags_rm = own(ttnn.to_layout(own(ttnn.typecast(flags, ttnn.uint32)), RM, memory_config=dram))
        out = ttnn.reshape(flags_rm, (1, users))
        if out.buffer_address() != flags_rm.buffer_address():  # a copy: freed with the other intermediates
            own(out)
        return out

    def _cut(self, sorted_v, order, ids_f32, own):
        """The fp32 cut (module docstring; host emulation: fp32_cut) of the row's candidates sorted descending
        (sorted_v fp32 TILE [1, 1, users, W], their positions order uint32 TILE) with their global ids (fp32 TILE) ->
        (bf16 TILE values in sorted order, DROPPED_LOGIT where cut; their uint32 ROW_MAJOR global ids), the op's
        inputs."""
        TILE, RM, dram, F32 = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32
        users, width, t, c = self.cols, self.width, self.tensors, self.constants
        # The ids in the same order: gathered (a copy, exact) on ROW_MAJOR, as fp32 like _resolve_greedy_device.
        ids_rm = own(ttnn.to_layout(ids_f32, RM, memory_config=dram))
        sorted_ids = own(ttnn.gather(ids_rm, dim=-1, index=own(ttnn.to_layout(order, RM, memory_config=dram))))
        ids_tile = own(ttnn.to_layout(sorted_ids, TILE, memory_config=dram))
        ids = own(ttnn.to_layout(own(ttnn.typecast(ids_tile, ttnn.uint32)), RM, memory_config=dram))
        # (v - max) * (1 / T): the first sorted value is the maximum (a slice: exact).
        first = own(ttnn.slice(sorted_v, (0, 0, 0, 0), (1, 1, users, 1)))
        scaled = own(ttnn.multiply(own(ttnn.subtract(sorted_v, first)), t["inv_temp"]))
        keep_k = own(ttnn.lt(c["positions"], t["k_col"], dtype=F32))  # the first k positions
        e = own(ttnn.multiply(own(ttnn.exp(scaled)), keep_k))  # unnormalized probabilities of the top-k
        cum = own(ttnn.cumsum(e, dim=-1))  # fp32 accumulation
        total = own(ttnn.slice(cum, (0, 0, 0, width - 1), (1, 1, users, width)))
        before = own(ttnn.subtract(cum, e))  # the mass before each position
        keep_p = own(ttnn.lt(before, own(ttnn.multiply(t["p_col"], total)), dtype=F32))
        keep = own(ttnn.multiply(keep_k, keep_p))
        # kept: scaled + 0 (exact); cut: scaled + DROPPED_LOGIT.
        drop = own(ttnn.multiply(own(ttnn.subtract(keep, 1.0)), -DROPPED_LOGIT))
        masked = own(ttnn.add(scaled, drop))
        return own(ttnn.typecast(masked, ttnn.bfloat16)), ids
