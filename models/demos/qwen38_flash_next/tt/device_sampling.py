# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sampled decode tokens drawn on device from the TEN-40 candidates (device token feedback, TEN-111 increment 1c;
the exact draw: TEN-148).

Input: each chip's CANDIDATES_PER_CHIP best logits per user of its row over its vocabulary part, as
Qwen38FlashNextModel._candidates_device makes them (index in the part uint32, exact fp32 value, ROW_MAJOR
[1, 1, users, K]). Only that interface is consumed, so a later producer (a candidate kernel inside the LM head) can
replace it. Per step (DeviceSampler.sample, device ops only):
- the row's candidates are gathered on every chip of the row (all_gather along the row: [1, 1, users, chips * K]) and
  rebased to global vocabulary ids (fp32 add of each chip block's first id on TILE: exact below 2**24);
- the fp32 cut (_cut): the row's candidates are sorted in fp32 (ttnn.sort, descending), shifted by the first (the
  maximum) and multiplied by 1 / temperature in fp32; top-k keeps the first k positions, top-p keeps a position while
  the probability mass before it (fp32 exp, cumsum) is below p of the kept mass, as vLLM's apply_top_k_top_p (the
  temperature first, then top-k, then top-p); dropped logits go to DROPPED_LOGIT;
- the draw (draw="gumbel", the default): a Gumbel-max over the first DRAW_WIDTH sorted positions (every kept one:
  top_k <= DRAW_WIDTH) in fp32: argmax(masked + G) with G = -log(-log(u)) iid per position, the step's noise tensor
  (gumbel_noise, written by the host); the drawn global id is gathered from the sorted ids at that position. vLLM's
  own draw is an exponential race (argmax(probs / Exp(1)) = argmax(log probs + G)), so this is the same distribution,
  exact up to fp32 rounding (the kept set's fp32 exp / cumsum, the scaled logits, one add); a dropped position
  (DROPPED_LOGIT + G) can never win against a kept one (|G| < GUMBEL_BOUND);
- draw="op" (the previous draw, kept as the Galaxy test's negative control only): ttnn.manual_seed with the step's
  seed, then ttnn.sampling over the bf16 masked logits. ~1.2 % TV from vLLM at T 1.0 / top_k 20 / top_p 0.95 on flat
  rows: its softmax uses the approximate exp_tile<true> (Schraudolph) and its uniform is one bf16 value;
- greedy users keep the exactly merged greedy id of the step (Qwen38FlashNextModel._resolve_greedy_device): the
  sampled and greedy ids are combined in fp32 (exact integers) by a per-user 0 / 1 selector, cast to uint32;
- the host path's candidate coverage check (sampling.candidates_cover) runs on device too (_uncovered): a chip's
  top-k selects on bf16 values, so when all of a chip's candidates lie at or above the k-th largest minus its bf16
  rounding margin, a logit the chip left out may belong in the kept set. The draw cannot recover it, so the step
  returns a per-user flag with the tokens (one read) and the host draws those users from the full logits
  (sampling.sample_step), as it does for its own requests.
Every chip of a row runs the same draw on the same inputs (the noise is replicated across the row's chips), so the
row agrees (checked at the read-back).

Persistent device inputs (allocated with the model, before any decode trace): per-user k, p, 1 / temperature and the
selector, written only when a user's request changes (a join, a leave, other parameters); the per-step draw input
(the Gumbel noise, or the op's seeds), a function of the request's seed and the user's position, written for the next
step right after a draw (behind it on the queue, like the position inputs written ahead), so a steady step writes
nothing before its draw. A seeded request draws the same tokens from the same candidates. ttnn.rand cannot make the
noise: its seed is a host runtime argument (frozen in a trace) and it reseeds on every call.

What is served on device (device_samplable): temperature > 0, 0 < top_k <= DEVICE_SAMPLING_MAX_TOP_K, no penalties,
no logprobs. Everything else keeps the host path of tt/sampling.py (candidates or full logits).

The distribution matches vLLM's host sampler (the tokens do not: another RNG). device_distribution is the draw's
exact distribution over the fp32 cut (softmax over the kept fp32 logits), reference_distribution vLLM's over the same
candidates; gumbel_draw emulates the device chain on the host; tests/test_device_sampling.py checks them against
each other.
"""

import math

import numpy as np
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

# The draws: "gumbel" (exact, the default), "op" (manual_seed + ttnn.sampling: the negative control of the Galaxy test).
DRAWS = ("gumbel", "op")
# The sorted positions the Gumbel-max draws over: every kept position (top_k <= DEVICE_SAMPLING_MAX_TOP_K), one tile.
DRAW_WIDTH = DEVICE_SAMPLING_MAX_TOP_K
# ttnn.manual_seed skips the PRNG initialization for this seed value; seeds stay in [1, SEED_SKIP) (draw="op").
SEED_SKIP = 0xFFFFFFFF
# The cut's p of a request without top-p (top_p = 1): above any mass fraction, so the cut never fires. (ttnn.sampling,
# draw="op", takes it too: p = 1.0 would cut the tail whenever its bf16 probabilities' sum rounds above 1.)
DEVICE_P_OFF = 2.0
# The fp32 cut's stand-in for -inf on the dropped candidates: finite (bf16 keeps it), exp of it is 0, and
# DROPPED_LOGIT + G stays at DROPPED_LOGIT in fp32 for any noise value (|G| < GUMBEL_BOUND).
DROPPED_LOGIT = -1e30
MASK64 = (1 << 64) - 1
GOLDEN64 = 0x9E3779B97F4A7C15  # 2**64 / golden ratio: splitmix64's increment
# The uniform behind each noise value: the top 53 bits of a splitmix64 output, v = (n + 1/2) * 2**-53 in (0, 1).
UNIFORM_BITS = 53
# |G| over every possible v: E = -log1p(-v) lies in [-log1p(-2**-54), -log(2**-54)] ~ [5.6e-17, 37.4], G = -log(E) in
# [-3.62, 37.4].
GUMBEL_BOUND = -math.log(-math.log1p(-(2.0 ** -(UNIFORM_BITS + 1))))


def splitmix64(x):
    """The splitmix64 finalizer: a well-mixed 64-bit hash of x (int)."""
    x = (x + GOLDEN64) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def splitmix64_np(x):
    """splitmix64 on a numpy uint64 array (wrapping arithmetic, as the int version's & MASK64)."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(GOLDEN64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def step_key(base, position):
    """A user's draw key at this position (the tokens before it): a hash of the request's base (request_base) and the
    position. The same request seed and position give the same key."""
    return splitmix64(base ^ ((position * GOLDEN64) & MASK64))


def step_seed(base, position):
    """The device PRNG seed of a user's draw at this position (draw="op"), in [1, SEED_SKIP)."""
    return 1 + step_key(base, position) % (SEED_SKIP - 1)


def request_base(seed, generator):
    """A request's seed base: from its seed when it has one (reproducible), else drawn from generator."""
    if seed is None:
        return int(torch.randint(0, 1 << 62, (1,), generator=generator))
    return splitmix64(int(seed) & MASK64)


def gumbel_noise(keys, width=DRAW_WIDTH):
    """The Gumbel noise of draws with these keys (step_key; a sequence of n ints) -> fp32 [n, width]: position j of key
    s is G = -log(E), E = -log1p(-v), v the uniform of splitmix64(s + j * GOLDEN64) (the splitmix64 stream seeded with
    s). E is Exp(1) (log1p: accurate for small v, the large G), G standard Gumbel; computed in fp64, then fp32."""
    keys = np.asarray([int(k) & MASK64 for k in keys], dtype=np.uint64).reshape(-1, 1)
    with np.errstate(over="ignore"):
        state = keys + np.arange(width, dtype=np.uint64) * np.uint64(GOLDEN64)
    bits = splitmix64_np(state) >> np.uint64(64 - UNIFORM_BITS)
    v = (bits.astype(np.float64) + 0.5) * 2.0**-UNIFORM_BITS
    return torch.from_numpy(-np.log(-np.log1p(-v))).float()


def reference_distribution(vals, temperature, top_k, top_p):
    """vLLM's sampling distribution over one user's merged candidates (vals [M] fp32; tt/sampling.py's host path):
    softmax(top_k_top_p(vals / T)) -> probabilities [M]."""
    return top_k_top_p(vals.float() / temperature, top_k, top_p).softmax(dim=-1)


def fp32_cut(vals, temperature, top_k, top_p):
    """The fp32 cut of one user's merged candidates (vals [M] fp32), as DeviceSampler._cut computes it on device ->
    (the masked logits in sorted order [M]: (v - max) * (1 / T), plus DROPPED_LOGIT where cut; the sort order [M]).
    Top-k: the first k sorted positions; top-p: a position is kept while the mass before it is below p of the top-k
    mass (vLLM: drop while the ascending cumulative probability <= 1 - p; at least one kept)."""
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


def gumbel_draw(masked, noise):
    """The device's draw on the host (DeviceSampler.sample, draw="gumbel"): masked logits in sorted order (fp32_cut;
    [..., M]) and noise [..., DRAW_WIDTH] (gumbel_noise) -> the drawn sorted positions [...]: argmax of one fp32 add over
    the first DRAW_WIDTH positions (torch.argmax and ttnn.argmax: the first maximum)."""
    width = noise.shape[-1]
    return (masked[..., :width].float() + noise.float()).argmax(dim=-1)


def device_distribution(vals, temperature, top_k, top_p):
    """The device draw's distribution over one user's merged candidates (vals [M] fp32): softmax over the fp32 cut's
    kept logits (a Gumbel-max is exact) -> probabilities [M] in the candidates' order."""
    masked, order = fp32_cut(vals, temperature, top_k, top_p)
    kept = torch.where(masked > DROPPED_LOGIT / 2, masked.double(), torch.tensor(float("-inf"), dtype=torch.float64))
    out = torch.zeros(vals.numel(), dtype=torch.float64)
    out[order] = kept.softmax(dim=-1)
    return out


def fp32_cumsum(x, own):
    """Running sums along the last dim of fp32 TILE x, in fp32. Not ttnn.cumsum(x, dim=-1): it permutes (3, 1, 2, 0)
    around the accumulation, and that permute's program (both tile dims move) passes the values through srcA at TF32
    (no UnpackToDestFp32), so the sums came back with 10 mantissa bits: a top-p margin under ~4.9e-4 cut one token too
    many or too few (Task 148's user (0, 1) kept 15 tokens of 16). The WH transpose and a cumsum on dim -2 keep fp32.
    own frees the intermediate; the caller owns the result."""
    return ttnn.transpose(own(ttnn.cumsum(own(ttnn.transpose(x, -2, -1)), dim=-2)), -2, -1)


class DeviceSampler:
    """The persistent device inputs of the device draw and its ops (module docstring). Built with the model, before
    any decode trace; rows x cols users, one per chip, chip c of a row holding vocabulary ids [c * part, (c + 1) *
    part). draw: "gumbel" (exact, the default) or "op" (the previous ttnn.sampling draw, for comparison only)."""

    def __init__(self, mesh, rows, cols, part, tp_axis, per_chip=CANDIDATES_PER_CHIP, draw="gumbel"):
        assert draw in DRAWS, f"draw {draw!r} not in {DRAWS}"
        width = cols * per_chip
        tiles = width // ttnn.TILE_SIZE
        assert width % ttnn.TILE_SIZE == 0 and tiles & (tiles - 1) == 0, f"2^n tiles of candidates, not {width}"
        assert width >= DRAW_WIDTH, f"the draw takes the first {DRAW_WIDTH} sorted candidates, not {width}"
        self.mesh, self.rows, self.cols, self.tp_axis = mesh, rows, cols, tp_axis
        self.width, self.per_chip, self.draw = width, per_chip, draw
        # The per-step input of the draw: the Gumbel noise, or the op's PRNG seeds.
        self.step_input = "gumbel" if draw == "gumbel" else "seeds"
        # The host record of what the device inputs hold, per user [rows, cols] (the noise: [rows, cols, DRAW_WIDTH]).
        self.host = {
            "k_col": torch.ones(rows, cols),  # the fp32 cut's top-k (and the coverage check's)
            "p_col": torch.ones(rows, cols),  # the fp32 cut's top-p (DEVICE_P_OFF without top-p)
            "inv_temp": torch.ones(rows, cols),
            "select": torch.zeros(rows, cols),  # 1: the user's token is the device draw, 0: the greedy id
        }
        if draw == "gumbel":
            self.host["gumbel"] = torch.zeros(rows, cols, DRAW_WIDTH)
        else:
            self.host["seeds"] = torch.ones(rows, cols, dtype=torch.int64)
        self.writes = {name: 0 for name in self.host}
        self.bases = {}  # (row, col) -> (request seed, base): the seed base of the user's request
        self.generator = torch.Generator().manual_seed(int(torch.randint(0, 1 << 62, (1,))))
        self.tensors = {name: self._upload(name, self.host[name]) for name in self.host}
        starts = torch.arange(cols, dtype=torch.float32).repeat_interleave(per_chip) * part
        self.constants = {
            "block_starts": self._replicate(starts.reshape(1, 1, 1, width), ttnn.float32, ttnn.TILE_LAYOUT),
            "positions": self._replicate(
                torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width), ttnn.float32, ttnn.TILE_LAYOUT
            ),
        }
        if draw == "op":
            # One core per user of the row: the cores the op runs on and whose PRNGs manual_seed sets.
            self.cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, 0))})
            rm = ttnn.ROW_MAJOR_LAYOUT
            self.constants.update(
                temp=self._replicate(torch.ones(cols), ttnn.bfloat16, rm),  # 1 / T applied in the cut
                user_ids=self._replicate(torch.arange(cols, dtype=torch.int64), ttnn.uint32, rm),
                # The op's k and p behind the fp32 cut: every kept candidate, no second cut.
                k_all=self._replicate(torch.full((cols,), DEVICE_SAMPLING_MAX_TOP_K), ttnn.uint32, rm),
                p_off=self._replicate(torch.full((cols,), DEVICE_P_OFF), ttnn.bfloat16, rm),
            )

    # The device layout of each per-user input: (dtype, layout, per-chip shape of a row's users).
    LAYOUTS = {
        "inv_temp": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)),
        "k_col": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)),
        "p_col": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)),
        "select": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, 1, c)),
        # One tile per chip: the users' noise rows, added to the first DRAW_WIDTH sorted logits.
        "gumbel": (ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, DRAW_WIDTH)),
        "seeds": (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, lambda c: (c,)),
    }

    def _host_tensor(self, name, values, device=None):
        """values [rows, cols, ...] -> the mesh-mapped tensor of input `name`: chip (r, c) holds row r's users."""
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
        """Write input `name` when values [rows, cols, ...] differ from what it holds. -> whether it was written."""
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
        names = ("k_col", "p_col", "inv_temp", "select")
        new = {n: self.host[n].clone() for n in names}
        new["select"].zero_()
        for chip, params in requests.items():
            chip = tuple(chip)
            assert device_samplable(params), f"user {chip} is not drawn on device: {params}"
            values = {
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

    def step_inputs_at(self, positions):
        """The per-step draw input of the device users' draws at positions [rows, cols]: the Gumbel noise [rows, cols,
        DRAW_WIDTH] (0 for the other users: their select is 0), or the op's seeds [rows, cols] (1 elsewhere)."""
        chips = [chip for chip in self.bases if self.host["select"][chip]]
        keys = [step_key(self.bases[chip][1], int(positions[chip])) for chip in chips]
        if self.draw == "gumbel":
            out = torch.zeros(self.rows, self.cols, DRAW_WIDTH)
            noise = gumbel_noise(keys) if keys else None
            for i, chip in enumerate(chips):
                out[chip] = noise[i]
            return out
        seeds = torch.ones(self.rows, self.cols, dtype=torch.int64)
        for chip, key in zip(chips, keys):
            seeds[chip] = 1 + key % (SEED_SKIP - 1)  # step_seed
        return seeds

    def write_step_inputs(self, positions):
        """The per-step draw input of the draws at positions [rows, cols], written unless already there (written
        ahead) -> whether it was written."""
        return self._set(self.step_input, self.step_inputs_at(positions))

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

        def own_new(out, source):  # out made from source: owned unless it shares source's buffer (freed with it)
            if out.buffer_address() != source.buffer_address():
                owned.append(out)
            return out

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
            masked, sorted_ids = self._cut(sorted_v, order, ids_f32, own)
            if self.draw == "gumbel":
                # argmax(masked + G) over the first DRAW_WIDTH sorted positions (every kept one), all fp32.
                head = own(ttnn.slice(masked, (0, 0, 0, 0), (1, 1, users, DRAW_WIDTH)))  # fp32 TILE [1, 1, users, 32]
                score = own(ttnn.add(head, t["gumbel"], memory_config=dram))
                pos = own(ttnn.argmax(own(ttnn.to_layout(score, RM, memory_config=dram)), dim=-1, keepdim=True))
                picked = own(ttnn.gather(sorted_ids, dim=-1, index=pos))  # fp32 RM [1, 1, users, 1]: the drawn id
                row = own_new(ttnn.reshape(picked, (1, 1, 1, users)), picked)  # the id column as a row
                drawn_f32 = own(ttnn.to_layout(row, TILE, memory_config=dram))
            else:
                ids_tile = own(ttnn.to_layout(sorted_ids, TILE, memory_config=dram))
                ids = own(ttnn.to_layout(own(ttnn.typecast(ids_tile, ttnn.uint32)), RM, memory_config=dram))
                logits = own(ttnn.typecast(masked, ttnn.bfloat16))
                # Seed every user's core right before its draw (no SFPU work in between).
                ttnn.manual_seed(seeds=t["seeds"], user_ids=c["user_ids"], sub_core_grids=self.cores)
                drawn = own(
                    ttnn.sampling(logits, ids, k=c["k_all"], p=c["p_off"], temp=c["temp"], sub_core_grids=self.cores)
                )  # uint32 [1, 1, 1, users]
                drawn_f32 = own(ttnn.typecast(own(ttnn.to_layout(drawn, TILE, memory_config=dram)), F32))
            # token = greedy + select * (drawn - greedy), in fp32: exact for ids below 2**24.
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
        kth = column(own(fp32_cumsum(own(ttnn.where(at_k, sorted_v, 0.0)), own)), width)
        magnitude = own(ttnn.maximum(own(ttnn.abs(kth)), COVER_MAGNITUDE_FLOOR))
        threshold = own(ttnn.subtract(kth, own(ttnn.multiply(magnitude, COVER_REL_MARGIN))))
        # Candidates >= the threshold, counted per chip block from the running count at the block edges.
        running = own(fp32_cumsum(own(ttnn.ge(v, threshold, dtype=F32)), own))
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
        (fp32 TILE masked logits in sorted order: (v - max) / T, plus DROPPED_LOGIT where cut; their global ids in the
        same order, fp32 ROW_MAJOR [1, 1, users, W])."""
        RM, dram, F32 = ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32
        users, width, t, c = self.cols, self.width, self.tensors, self.constants
        # The ids in the same order: gathered (a copy, exact) on ROW_MAJOR, as fp32 like _resolve_greedy_device.
        ids_rm = own(ttnn.to_layout(ids_f32, RM, memory_config=dram))
        sorted_ids = own(ttnn.gather(ids_rm, dim=-1, index=own(ttnn.to_layout(order, RM, memory_config=dram))))
        # (v - max) * (1 / T): the first sorted value is the maximum (a slice: exact).
        first = own(ttnn.slice(sorted_v, (0, 0, 0, 0), (1, 1, users, 1)))
        scaled = own(ttnn.multiply(own(ttnn.subtract(sorted_v, first)), t["inv_temp"]))
        keep_k = own(ttnn.lt(c["positions"], t["k_col"], dtype=F32))  # the first k positions
        e = own(ttnn.multiply(own(ttnn.exp(scaled)), keep_k))  # unnormalized probabilities of the top-k
        cum = own(fp32_cumsum(e, own))  # fp32 sums (fp32_cumsum: not ttnn.cumsum on dim -1)
        total = own(ttnn.slice(cum, (0, 0, 0, width - 1), (1, 1, users, width)))
        before = own(ttnn.subtract(cum, e))  # the mass before each position
        keep_p = own(ttnn.lt(before, own(ttnn.multiply(t["p_col"], total)), dtype=F32))
        keep = own(ttnn.multiply(keep_k, keep_p))
        # kept: scaled + 0 (exact); cut: scaled + DROPPED_LOGIT.
        drop = own(ttnn.multiply(own(ttnn.subtract(keep, 1.0)), -DROPPED_LOGIT))
        return own(ttnn.add(scaled, drop)), sorted_ids
