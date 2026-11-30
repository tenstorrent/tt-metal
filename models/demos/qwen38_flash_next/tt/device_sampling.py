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
- draw="token" (the default since TEN-146's Gumbel-coupled speculative decoding): the same Gumbel-max, but each kept
  candidate's noise is a function of (the step's key, its global token id) instead of its sorted position: the device
  hashes the id with the key (token_bits: two rounds of a 32-bit integer mix, uint32 xor / shift / multiply), takes 23
  bits as a uniform u = (n + 1/2) * 2**-23 and G = -log(-log(u)) in fp32 (token_gumbel). Per key the noise is iid over
  token ids, so the draw is exact as above (up to fp32 rounding and the 23-bit uniform); what it adds is that two
  distributions over the same position see the SAME noise per token: the speculative step's target and the MTP head's
  draft (tt/gumbel_coupling.py) both draw argmax(log p + G_t), and a plain decode step at the same position (same
  request base, same position) draws the token the speculative step emits. The host writes only the step's key (two
  31-bit words per user, replicated over the DRAW_WIDTH lanes: "keys"), not the noise;
- draw="gumbel" (TEN-148's draw): the noise is a function of the sorted position (lane j of key s), written by the
  host per step (gumbel_noise). Exact too, but not coupled across distributions (a token's noise depends on its rank);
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
(the step keys, the Gumbel noise, or the op's seeds), a function of the request's seed and the user's position, written
for the next step right after a draw (behind it on the queue, like the position inputs written ahead), so a steady
step writes nothing before its draw. A seeded request draws the same tokens from the same candidates. ttnn.rand cannot
make the noise: its seed is a host runtime argument (frozen in a trace) and it reseeds on every call.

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

# How the draw sorts a row's fp32 candidates: None = ttnn.sort on the fp32 values; "uint32" / "int32" = ttnn.sort on
# integer keys with the fp32 order (_order_keys: the sign-flipped bits), the values then gathered by the order. Off
# (None) until the Galaxy shows which integer dtype ttnn.sort orders exactly: tests/test_galaxy_sort_precision.py. Why
# keys at all: Task 148's Galaxy acceptance failed one user of 32 whose top-p cut falls inside a bf16 tie (three
# candidates one bf16 value), consistent with ttnn.sort comparing fp32 values to bf16 precision only (an arbitrary
# order inside the tie keeps the wrong token at the cut); integer compares are exact.
SORT_KEYS = (None, "uint32", "int32", "rank")
# "rank": no sort at all (the fallback if ttnn.sort takes no integer dtype): each candidate's rank = the candidates with a
# larger fp32 value, or an equal one at a lower index (exact compares; counts of 0 / 1, exact at any accumulation
# precision), the order = the inverse permutation (a one-hot of rank == position, summed against the indices: one
# nonzero term per position, exact), the values gathered by it (_rank_order). [users, W, W] compares per draw.
DEFAULT_SORT_KEYS = None
# The draws: "token" (exact, token-keyed noise computed on device: the default), "gumbel" (exact, rank-keyed noise
# written by the host, TEN-148), "op" (manual_seed + ttnn.sampling: the negative control of the Galaxy test).
DRAWS = ("token", "gumbel", "op")
DEFAULT_DRAW = "token"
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
# The token-keyed noise (draw="token"): a 32-bit hash of (key words, token id), lowbias32's improved constants (Chris
# Wellons' hash-prospector: x ^= x >> 16; x *= M1; x ^= x >> 15; x *= M2; x ^= x >> 15; a bijection of uint32), two
# rounds: h = mix(mix(id ^ lo) ^ hi). Both multipliers below 2**31 (the uint32 uploads go through int32).
TOKEN_HASH_M1 = 0x21F0AAAD
TOKEN_HASH_M2 = 0x735A2D97
TOKEN_HASH_SHIFTS = (16, 15, 15)
# The step key's two words (31 bits each: below 2**31 for the int32 upload): 62 of the key's 64 bits.
KEY_WORD_BITS = 31
KEY_WORD_MASK = (1 << KEY_WORD_BITS) - 1
# The uniform behind a token's noise: the hash's top 23 bits n, u = (2 n + 1) * 2**-24 (exact in fp32: 24 significant
# bits) in [2**-24, 1 - 2**-24]; G = -log(-log(u)) in [-2.81, 16.64].
TOKEN_UNIFORM_BITS = 23
TOKEN_UNIFORM_SHIFT = 32 - TOKEN_UNIFORM_BITS
TOKEN_GUMBEL_BOUND = -math.log(-math.log1p(-(2.0**-24)))
assert TOKEN_GUMBEL_BOUND < GUMBEL_BOUND  # DROPPED_LOGIT + G stays DROPPED_LOGIT for the token noise too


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


def key_words(keys):
    """Step keys (step_key; a sequence of n ints) -> (lo, hi) numpy uint32 [n]: bits 0..30 and 31..61 of each key."""
    k = np.asarray([int(x) & MASK64 for x in keys], dtype=np.uint64)
    lo = (k & np.uint64(KEY_WORD_MASK)).astype(np.uint32)
    hi = ((k >> np.uint64(KEY_WORD_BITS)) & np.uint64(KEY_WORD_MASK)).astype(np.uint32)
    return lo, hi


def mix32_np(x):
    """lowbias32 (TOKEN_HASH_M1 / M2) on a numpy uint32 array, wrapping as the device's uint32 multiply."""
    x = np.asarray(x, dtype=np.uint32)
    s1, s2, s3 = (np.uint32(s) for s in TOKEN_HASH_SHIFTS)
    with np.errstate(over="ignore"):
        x = x ^ (x >> s1)
        x = (x * np.uint32(TOKEN_HASH_M1)).astype(np.uint32)
        x = x ^ (x >> s2)
        x = (x * np.uint32(TOKEN_HASH_M2)).astype(np.uint32)
        x = x ^ (x >> s3)
    return x


def token_bits(lo, hi, ids):
    """The token-keyed hash (draw="token"): key words lo, hi (uint32, broadcast against ids) and global token ids ->
    uint32 mix32(mix32(ids ^ lo) ^ hi), as the device computes it (DeviceSampler._token_noise)."""
    ids = np.asarray(ids, dtype=np.int64).astype(np.uint32)
    return mix32_np(mix32_np(ids ^ np.asarray(lo, dtype=np.uint32)) ^ np.asarray(hi, dtype=np.uint32))


def token_uniform(bits):
    """The hash's top TOKEN_UNIFORM_BITS bits n -> fp32 u = n * 2**-23 + 2**-24, as the device (exact in fp32)."""
    n = torch.from_numpy((np.asarray(bits, dtype=np.uint32) >> np.uint32(TOKEN_UNIFORM_SHIFT)).astype(np.int64))
    return n.float() * 2.0**-TOKEN_UNIFORM_BITS + 2.0 ** -(TOKEN_UNIFORM_BITS + 1)


def token_gumbel(lo, hi, ids):
    """The token-keyed Gumbel noise (draw="token") of these ids under key words (lo, hi) -> fp32, ids' shape:
    G = -log(-log(u)), both logs in fp32 (the device's ttnn.log is accurate to a few fp32 ulps, so its noise can
    differ from this emulation in the last bits; an argmax flips only on a near-exact tie)."""
    u = token_uniform(token_bits(lo, hi, ids))
    return -torch.log(-torch.log(u))


def token_key_lanes(keys, width=DRAW_WIDTH):
    """The host value of DeviceSampler's "keys" input for draws with these step keys (n ints) -> int64 [n, 2 * width]:
    lanes 0 .. width - 1 hold the key's low word, lanes width .. 2 * width - 1 its high word (replicated, so the
    device's per-lane uint32 ops need no broadcast)."""
    lo, hi = key_words(keys)
    lo = torch.from_numpy(lo.astype(np.int64))[:, None].expand(-1, width)
    hi = torch.from_numpy(hi.astype(np.int64))[:, None].expand(-1, width)
    return torch.cat([lo, hi], dim=-1).contiguous()


def token_draw(masked, sorted_ids, keys):
    """The device's draw="token" on the host: masked logits in sorted order (fp32_cut; [..., M]), their global ids in
    the same order ([..., M]) and the draws' step keys (python ints: one, or a flat list in the leading rows' order;
    keys are 64-bit unsigned, beyond int64) -> the drawn
    sorted positions [...]: argmax(masked[:W] + token_gumbel(key, ids[:W])) (first maximum)."""
    width = DRAW_WIDTH
    lead = masked.shape[:-1]
    flat_keys = list(keys) if isinstance(keys, (list, tuple)) else [keys]
    assert len(flat_keys) == math.prod(lead), f"{len(flat_keys)} keys for {math.prod(lead)} draws"
    lo, hi = key_words(flat_keys)
    ids = sorted_ids[..., :width].reshape(-1, width).numpy()
    noise = token_gumbel(lo[:, None], hi[:, None], ids).reshape(*lead, width)
    return (masked[..., :width].float() + noise).argmax(dim=-1)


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


class NoiseBases:
    """The seed base of each chip's request (request_base), shared by every sampler that draws for it (the plain
    decode's DeviceSampler and the speculative step's row samplers, tt/gumbel_coupling.py), so a seeded request draws
    from one noise stream whichever step serves a position. held: {(row, col): (request seed, base)}."""

    def __init__(self, generator=None):
        self.held = {}
        self.generator = generator or torch.Generator().manual_seed(int(torch.randint(0, 1 << 62, (1,))))

    def start(self, chip):
        """A new request on chip (row, col): its base is set again at its first draw."""
        self.held.pop(tuple(chip), None)

    def base(self, chip, seed):
        """The base of the request on chip with this seed (made on first use, or when the seed changed)."""
        chip = tuple(chip)
        held = self.held.get(chip)
        if held is None or held[0] != seed:
            held = (seed, request_base(seed, self.generator))
            self.held[chip] = held
        return held[1]


class DeviceSampler:
    """The persistent device inputs of the device draw and its ops (module docstring). Built with the model, before
    any decode trace; rows x cols chips, chip c of a row holding vocabulary ids [c * part, (c + 1) * part). users: the
    draws per mesh row (default cols: one user per chip, a decode step; a speculative step's row family draws n * cols
    token-major rows, row t * cols + c belonging to chip c's user: tt/gumbel_coupling.py). draw: "token" (exact,
    token-keyed noise: the default), "gumbel" (exact, rank-keyed host noise) or "op" (the previous ttnn.sampling draw,
    for comparison only). bases: a shared NoiseBases (default: its own)."""

    def __init__(
        self,
        mesh,
        rows,
        cols,
        part,
        tp_axis,
        per_chip=CANDIDATES_PER_CHIP,
        draw=DEFAULT_DRAW,
        users=None,
        bases=None,
        key_depths=1,
        key_choices=1,
        sort_keys=DEFAULT_SORT_KEYS,
    ):
        assert draw in DRAWS, f"draw {draw!r} not in {DRAWS}"
        assert (key_depths, key_choices) == (1, 1) or draw == "token", "a key stack holds token-draw keys"
        users = cols if users is None else users
        assert draw != "op" or users == cols, "the op draw seeds one core per user of a decode step"
        width = cols * per_chip
        tiles = width // ttnn.TILE_SIZE
        assert width % ttnn.TILE_SIZE == 0 and tiles & (tiles - 1) == 0, f"2^n tiles of candidates, not {width}"
        assert width >= DRAW_WIDTH, f"the draw takes the first {DRAW_WIDTH} sorted candidates, not {width}"
        self.mesh, self.rows, self.cols, self.tp_axis, self.users = mesh, rows, cols, tp_axis, users
        self.width, self.per_chip, self.draw = width, per_chip, draw
        # key_depths > 1: the step keys of that many consecutive draws (a chain's depths) written at once into a stack
        # ("key_stack": block j's keys in lanes [j * 2W, (j + 1) * 2W)); each draw first takes its keys from the stack
        # and rotates the stack by one block (next_keys, device ops inside the draw's trace), so the host writes once
        # before the draws instead of between them. key_choices > 1: each user's keys are block "key_sel" of the
        # stack (an fp32 0 .. key_choices - 1 per user, written on device: the speculative accept's kept - 1), so the
        # stack holds key_depths + key_choices - 1 blocks (every block any choice reaches) and the host writes it
        # before it knows the choice (the accept and the chain run before the host reads the picks).
        assert sort_keys in SORT_KEYS, f"sort_keys {sort_keys!r} not in {SORT_KEYS}"
        self.sort_keys = sort_keys
        self.key_depths, self.key_choices = key_depths, key_choices
        self.key_blocks = key_depths + key_choices - 1
        # The per-step input of the draw: the step keys (token), the Gumbel noise (gumbel), or the op's PRNG seeds.
        self.step_input = {"token": "keys", "gumbel": "gumbel", "op": "seeds"}[draw]
        # The host record of what the device inputs hold, per user [rows, users] (the noise: [rows, users, DRAW_WIDTH]).
        self.host = {
            "k_col": torch.ones(rows, users),  # the fp32 cut's top-k (and the coverage check's)
            "p_col": torch.ones(rows, users),  # the fp32 cut's top-p (DEVICE_P_OFF without top-p)
            "inv_temp": torch.ones(rows, users),
            "select": torch.zeros(rows, users),  # 1: the user's token is the device draw, 0: the greedy id
        }
        if draw == "token":
            self.host["keys"] = torch.zeros(rows, users, 2 * DRAW_WIDTH, dtype=torch.int64)
            if self.key_blocks > 1:
                self.host["key_stack"] = torch.zeros(rows, users, 2 * DRAW_WIDTH * self.key_blocks, dtype=torch.int64)
            if key_choices > 1:
                self.host["key_sel"] = torch.zeros(rows, users)  # written by the accept on device, not the host
        elif draw == "gumbel":
            self.host["gumbel"] = torch.zeros(rows, users, DRAW_WIDTH)
        else:
            self.host["seeds"] = torch.ones(rows, users, dtype=torch.int64)
        self.writes = {name: 0 for name in self.host}
        self.noise_bases = bases if bases is not None else NoiseBases()
        self.bases = self.noise_bases.held  # (row, col) -> (request seed, base): the seed base of the chip's request
        self.generator = self.noise_bases.generator
        self.tensors = {name: self._upload(name, self.host[name]) for name in self.host}
        starts = torch.arange(cols, dtype=torch.float32).repeat_interleave(per_chip) * part
        self.constants = {
            "block_starts": self._replicate(starts.reshape(1, 1, 1, width), ttnn.float32, ttnn.TILE_LAYOUT),
            "positions": self._replicate(
                torch.arange(width, dtype=torch.float32).reshape(1, 1, 1, width), ttnn.float32, ttnn.TILE_LAYOUT
            ),
        }
        for b in range(key_choices if key_choices > 1 else 0):  # block b's selector value on every key lane
            self.constants[f"key_block_{b}"] = self._replicate(
                torch.full((1, 1, users, 2 * DRAW_WIDTH), float(b)), ttnn.float32, ttnn.TILE_LAYOUT
            )
        if sort_keys == "rank":  # _rank_order's constants: index rows / columns and the lower-triangle tie break
            ar = torch.arange(width, dtype=torch.float32)
            rep4 = lambda x: self._replicate(x, ttnn.float32, ttnn.TILE_LAYOUT)  # noqa: E731
            self.constants["rank_cols"] = rep4(ar.reshape(1, 1, 1, width))  # position j along the last dim
            self.constants["rank_rows"] = rep4(ar.reshape(1, 1, width, 1))  # candidate i down the rows
            self.constants["rank_lower"] = rep4((ar[None, :] < ar[:, None]).float().reshape(1, 1, width, width))
        elif sort_keys is not None:  # _order_keys' uint32 constants on every candidate lane
            lanes = (1, 1, users, width)
            for name, value in (("key_shift", 31), ("key_low31", 0x7FFFFFFF), ("key_half", 1 << 30), ("key_two", 2)):
                self.constants[name] = self._replicate(
                    torch.full(lanes, value, dtype=torch.int64), ttnn.uint32, ttnn.TILE_LAYOUT
                )
            # 2**31 is not an int32 value to upload: made on device once (an eager op, before any trace)
            self.constants["key_sign"] = ttnn.multiply(self.constants["key_half"], self.constants["key_two"])
        if draw == "token":  # the hash's uint32 constants, one per lane of every user's noise row
            lanes = (1, 1, users, DRAW_WIDTH)
            for name, value in (
                ("hash_m1", TOKEN_HASH_M1),
                ("hash_m2", TOKEN_HASH_M2),
                ("shift_a", TOKEN_HASH_SHIFTS[0]),
                ("shift_b", TOKEN_HASH_SHIFTS[1]),
                ("shift_u", TOKEN_UNIFORM_SHIFT),
            ):
                self.constants[name] = self._replicate(
                    torch.full(lanes, value, dtype=torch.int64), ttnn.uint32, ttnn.TILE_LAYOUT
                )
            assert TOKEN_HASH_SHIFTS[1] == TOKEN_HASH_SHIFTS[2], "one constant serves both 15-bit shifts"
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
        # The users' step keys (token_key_lanes): the low word on the first DRAW_WIDTH lanes, the high word after.
        "keys": (ttnn.uint32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 2 * DRAW_WIDTH)),
        "seeds": (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, lambda c: (c,)),
    }

    def _layout(self, name):
        if name == "key_stack":  # the keys of key_blocks draws side by side
            return ttnn.uint32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 2 * DRAW_WIDTH * self.key_blocks)
        if name == "key_sel":  # each user's block of the stack (a column: it broadcasts over the key lanes)
            return ttnn.float32, ttnn.TILE_LAYOUT, lambda c: (1, 1, c, 1)
        return self.LAYOUTS[name]

    def _host_tensor(self, name, values, device=None):
        """values [rows, users, ...] -> the mesh-mapped tensor of input `name`: chip (r, c) holds row r's users."""
        dtype, layout, shape = self._layout(name)
        per_chip = shape(self.users)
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
        self.noise_bases.start(chip)

    def owner(self, user):
        """The chip column whose request draw `user` of a mesh row belongs to (token-major rows: user % cols)."""
        return user % self.cols

    def set_requests(self, requests):
        """The chips whose users are drawn on device this step: {(row, col): UserParams} -> the per-user inputs (every
        user of the chip: one in a decode step, its n rows in a speculative row family), written only where a user's
        parameters changed. The others' select goes to 0; their other inputs keep their values (no write when a user
        only pauses)."""
        names = ("k_col", "p_col", "inv_temp", "select")
        new = {n: self.host[n].clone() for n in names}
        new["select"].zero_()
        for chip, params in requests.items():
            r, c = chip = tuple(chip)
            assert device_samplable(params), f"user {chip} is not drawn on device: {params}"
            values = {
                "k_col": float(params.top_k),
                "p_col": params.top_p if params.top_p < 1.0 else DEVICE_P_OFF,
                "inv_temp": 1.0 / params.temperature,
                "select": 1.0,
            }
            for n in names:
                new[n][r, c :: self.cols] = values[n]
            self.noise_bases.base(chip, params.seed)
        for name in names:
            self._set(name, new[name])

    def step_keys(self, positions):
        """The step keys of the device users' draws at positions [rows, users] (the index of the token each draws) ->
        ([(row, user)], [key]) of the users whose select is 1."""
        positions = torch.as_tensor(positions, dtype=torch.long).reshape(self.rows, self.users)
        users = [(r, u) for r in range(self.rows) for u in range(self.users) if self.host["select"][r, u]]
        keys = [step_key(self.bases[(r, self.owner(u))][1], int(positions[r, u])) for r, u in users]
        return users, keys

    def step_inputs_at(self, positions):
        """The per-step draw input of the device users' draws at positions [rows, users]: their step keys [rows, users,
        2 * DRAW_WIDTH] (token_key_lanes), the Gumbel noise [rows, users, DRAW_WIDTH] (0 for the other users: their
        select is 0), or the op's seeds [rows, users] (1 elsewhere)."""
        users, keys = self.step_keys(positions)
        if self.draw == "token":  # one indexed write (a speculative family has n * cols users per row)
            out = torch.zeros(self.rows, self.users, 2 * DRAW_WIDTH, dtype=torch.int64)
            if keys:
                at = torch.tensor(users, dtype=torch.long)
                out[at[:, 0], at[:, 1]] = token_key_lanes(keys)
            return out
        if self.draw == "gumbel":
            out = torch.zeros(self.rows, self.users, DRAW_WIDTH)
            noise = gumbel_noise(keys) if keys else None
            for i, ru in enumerate(users):
                out[ru] = noise[i]
            return out
        seeds = torch.ones(self.rows, self.users, dtype=torch.int64)
        for ru, key in zip(users, keys):
            seeds[ru] = 1 + key % (SEED_SKIP - 1)  # step_seed
        return seeds

    def write_key_stack(self, positions):
        """The stack's key_blocks blocks, block j the step keys at positions[j] ([rows, users] each), in one write,
        unless the device stack holds them already (stack_rotated marks it stale after draws rotated it) -> whether it
        was written."""
        assert self.key_blocks > 1 and len(positions) == self.key_blocks
        stack = torch.cat([self.step_inputs_at(p) for p in positions], dim=-1)
        if self._stack_current and torch.equal(stack, self.host["key_stack"]):
            return False
        self._write("key_stack", stack)
        self.host["key_stack"] = stack
        self.writes["key_stack"] += 1
        self._stack_current = True
        return True

    _stack_current = False  # the device stack holds host["key_stack"] (no draw rotated it since the write)

    def stack_rotated(self):
        """Draws replayed with next_keys (each rotates the device stack): the next write_key_stack writes."""
        self._stack_current = False

    def next_keys(self):
        """Device ops (traced with the draw): the draw's keys from the key stack (its first block; with key_choices,
        each user's block key_sel) and the stack rotated by one block, so the next replay takes the next depth's
        keys (block key_sel + 1 of the stack as written, for a user that chose key_sel)."""
        t, c, block, dram = self.tensors, self.constants, 2 * DRAW_WIDTH, ttnn.DRAM_MEMORY_CONFIG
        users, total = self.users, 2 * DRAW_WIDTH * self.key_blocks
        temps = []

        def own(x):
            temps.append(x)
            return x

        def block_at(b):
            return own(ttnn.slice(t["key_stack"], (0, 0, 0, b * block), (1, 1, users, (b + 1) * block)))

        first = block_at(0)
        if self.key_choices == 1:
            keys = first
        else:  # each user's block key_sel: the blocks masked by (key_sel == b), 0 / 1 per lane in uint32, or-ed
            keys = None
            for b in range(self.key_choices):
                hit = own(ttnn.eq(t["key_sel"], c[f"key_block_{b}"], dtype=ttnn.float32))
                part = own(ttnn.multiply(block_at(b), own(ttnn.typecast(hit, ttnn.uint32))))
                keys = part if keys is None else own(ttnn.bitwise_or(keys, part))
        rest = own(ttnn.slice(t["key_stack"], (0, 0, 0, block), (1, 1, users, total)))
        rotated = own(ttnn.concat([rest, first], dim=-1, memory_config=dram))
        ttnn.copy(keys, t["keys"])
        ttnn.copy(rotated, t["key_stack"])
        for x in temps:
            ttnn.deallocate(x)

    def write_step_inputs(self, positions):
        """The per-step draw input of the draws at positions [rows, users], written unless already there (written
        ahead) -> whether it was written."""
        return self._set(self.step_input, self.step_inputs_at(positions))

    def sample(self, idx, val, greedy_ids):
        """Device ops (no host read): the row's candidates (idx uint32 / val fp32 ROW_MAJOR [1, 1, users, K] per chip)
        and the step's merged greedy ids ([1, users] uint32 ROW_MAJOR) -> (each user's token, [1, users] uint32
        ROW_MAJOR on every chip of the row: the device draw where select is 1, the greedy id elsewhere; the read-back
        tensor, [1, 2 * users] uint32 ROW_MAJOR: the tokens, then per user 1 where the coverage check failed (_uncovered),
        else 0). The caller frees both."""
        TILE, RM, dram, F32 = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32
        users, t, c = self.users, self.tensors, self.constants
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
            if self.sort_keys is None:
                sorted_v, order = ttnn.sort(v, dim=-1, descending=True)  # fp32 TILE, uint32 TILE
                own(sorted_v), own(order)
            else:  # the exact fp32 order (integer keys, or ranks), the values gathered (a copy: exact) by it
                if self.sort_keys == "rank":
                    order = self._rank_order(v, own)
                else:
                    keys_sorted, order = ttnn.sort(self._order_keys(v, own), dim=-1, descending=True)
                    own(keys_sorted), own(order)
                v_rm = own(ttnn.to_layout(v, RM, memory_config=dram))
                order_rm = own(ttnn.to_layout(order, RM, memory_config=dram))
                sorted_v = own(ttnn.to_layout(own(ttnn.gather(v_rm, dim=-1, index=order_rm)), TILE, memory_config=dram))
            uncovered = self._uncovered(v, sorted_v, own)
            masked, sorted_ids = self._cut(sorted_v, order, ids_f32, own)
            if self.draw == "token":
                # argmax(masked + G(key, id)) over the first DRAW_WIDTH sorted positions, the noise from the ids.
                head = own(ttnn.slice(masked, (0, 0, 0, 0), (1, 1, users, DRAW_WIDTH)))  # fp32 TILE [1, 1, users, 32]
                head_ids = own(ttnn.slice(sorted_ids, (0, 0, 0, 0), (1, 1, users, DRAW_WIDTH)))  # fp32 ROW_MAJOR
                ids_u32 = own(ttnn.typecast(own(ttnn.to_layout(head_ids, TILE, memory_config=dram)), ttnn.uint32))
                score = own(ttnn.add(head, self._token_noise(ids_u32, own), memory_config=dram))
                pos = own(ttnn.argmax(own(ttnn.to_layout(score, RM, memory_config=dram)), dim=-1, keepdim=True))
                picked = own(ttnn.gather(sorted_ids, dim=-1, index=pos))  # fp32 RM [1, 1, users, 1]: the drawn id
                row = own_new(ttnn.reshape(picked, (1, 1, 1, users)), picked)  # the id column as a row
                drawn_f32 = own(ttnn.to_layout(row, TILE, memory_config=dram))
            elif self.draw == "gumbel":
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

    def _rank_order(self, v, own):
        """The descending fp32 order of v (TILE [1, 1, users, W]) without ttnn.sort -> uint32 TILE [1, 1, users, W]
        (position j: the index of the j-th largest; equal values by index, as a stable sort). rank_i = #{j: v_j > v_i}
        + #{j < i: v_j == v_i} (a permutation of 0 .. W - 1); order_j = sum_i i * (rank_i == j)."""
        c, users, width, F32 = self.constants, self.users, self.width, ttnn.float32
        rows = own(ttnn.reshape(v, (1, users, 1, width)))  # v_j along the last dim, one row block per user
        cols = own(ttnn.reshape(v, (1, users, width, 1)))  # v_i down the rows
        above = own(ttnn.gt(rows, cols, dtype=F32))  # [1, users, W, W]: v_j > v_i
        tied = own(ttnn.multiply(own(ttnn.eq(rows, cols, dtype=F32)), c["rank_lower"]))  # v_j == v_i, j < i
        rank = own(ttnn.sum(own(ttnn.add(above, tied)), dim=-1, keepdim=True))  # [1, users, W, 1]: exact counts
        hit = own(ttnn.eq(rank, c["rank_cols"], dtype=F32))  # [1, users, W, W]: rank_i == j
        order = own(ttnn.sum(own(ttnn.multiply(hit, c["rank_rows"])), dim=-2, keepdim=True))  # [1, users, 1, W]
        return own(ttnn.typecast(own(ttnn.reshape(order, (1, 1, users, width))), ttnn.uint32))

    def _order_keys(self, v, own):
        """Integer keys with the order of the fp32 values v (TILE [1, 1, users, W]): bits = v's bits as uint32; a
        non-negative value's key is bits | 2**31, a negative one's ~bits (bits ^ (2**31 | s * (2**31 - 1)), s the sign
        bit), so uint32 order == fp32 order (-inf lowest; equal values equal keys). sort_keys "int32": key ^ 2**31, the
        same order as signed int32."""
        c = self.constants
        bits = own(ttnn.bitcast(v, ttnn.uint32))
        sign = own(ttnn.logical_right_shift(bits, c["key_shift"]))
        flip = own(ttnn.bitwise_or(c["key_sign"], own(ttnn.multiply(sign, c["key_low31"]))))
        keys = own(ttnn.bitwise_xor(bits, flip))
        if self.sort_keys == "int32":
            keys = own(ttnn.bitcast(own(ttnn.bitwise_xor(keys, c["key_sign"])), ttnn.int32))
        return keys

    def _token_bits(self, ids_u32, own):
        """token_bits on device: global ids uint32 TILE [1, 1, users, DRAW_WIDTH] and the step keys (input "keys") ->
        uint32 TILE mix32(mix32(ids ^ lo) ^ hi) (owned by the caller through own)."""
        users, t, c = self.users, self.tensors, self.constants
        lo = own(ttnn.slice(t["keys"], (0, 0, 0, 0), (1, 1, users, DRAW_WIDTH)))
        hi = own(ttnn.slice(t["keys"], (0, 0, 0, DRAW_WIDTH), (1, 1, users, 2 * DRAW_WIDTH)))

        def xor_shift(x, shift):  # x ^ (x >> shift)
            return own(ttnn.bitwise_xor(x, own(ttnn.logical_right_shift(x, shift))))

        def mix(x):  # mix32_np
            x = xor_shift(x, c["shift_a"])
            x = xor_shift(own(ttnn.multiply(x, c["hash_m1"])), c["shift_b"])
            return xor_shift(own(ttnn.multiply(x, c["hash_m2"])), c["shift_b"])

        return mix(own(ttnn.bitwise_xor(mix(own(ttnn.bitwise_xor(ids_u32, lo))), hi)))

    def _token_noise(self, ids_u32, own):
        """The token-keyed Gumbel noise on device (token_gumbel; draw="token"): global ids uint32 TILE [1, 1, users,
        DRAW_WIDTH] and the step keys (input "keys": low words, then high words) -> fp32 TILE noise of the same shape.
        uint32 xor / logical right shift / multiply (low 32 bits of the product), then the top 23 bits as an fp32
        uniform (an exact typecast below 2**24, an exact scale and offset) and two fp32 logs."""
        c, dram = self.constants, ttnn.DRAM_MEMORY_CONFIG
        bits = self._token_bits(ids_u32, own)
        n = own(ttnn.typecast(own(ttnn.logical_right_shift(bits, c["shift_u"])), ttnn.float32))
        u = own(ttnn.add(own(ttnn.multiply(n, 2.0**-TOKEN_UNIFORM_BITS)), 2.0 ** -(TOKEN_UNIFORM_BITS + 1)))
        e = own(ttnn.multiply(own(ttnn.log(u)), -1.0))  # Exp(1)
        return own(ttnn.multiply(own(ttnn.log(e)), -1.0, memory_config=dram))

    def _uncovered(self, v, sorted_v, own):
        """sampling.candidates_cover on device, per user: 1 where some chip's candidates may have left out a logit >=
        the user's k-th largest, else 0 (0 for the users not drawn on device: select 0). v: the row's candidates, chip
        block b in columns [b * K, (b + 1) * K) (fp32 TILE [1, 1, users, W]); sorted_v: them sorted descending ->
        uint32 ROW_MAJOR [1, users]. A chip is uncovered when its smallest candidate is >= k-th - margin, i.e. when
        all its K candidates are: counted with an fp32 cumsum of 0 / 1 (exact), so no reduction rounds a value."""
        TILE, RM, dram, F32 = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32
        users, width, per_chip, t, c = self.users, self.width, self.per_chip, self.tensors, self.constants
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
        users, width, t, c = self.users, self.width, self.tensors, self.constants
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
