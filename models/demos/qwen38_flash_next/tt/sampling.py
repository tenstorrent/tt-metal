# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Token sampling of a decode step from on-device candidates (host side), with vLLM's semantics.

Each chip holds a quarter of the vocabulary of its row's users (Qwen38FlashNextModel._logits_device). Per decode step
the device keeps each chip's CANDIDATES_PER_CHIP best logits per user (Qwen38FlashNextModel._candidates_device: a
stable bf16 top-k for the positions, then the exact fp32 logits gathered there), so the host reads ~2 KB per chip
instead of the 32 MB of full logits. merge_candidates joins a row's chips into one candidate list per user.

Which requests the candidates serve exactly (TokenSampler.needs_logits):
- greedy (temperature 0): the best candidate is the argmax (lowest id among equal maxima, as torch.argmax);
- top_k <= MAX_CANDIDATE_TOP_K: vLLM keeps only the logits >= the k-th largest, and those are all among the
  candidates, so top-p, the temperature and the draw over the candidates are the same as over the full vocabulary.
  Kept unless bf16 ties at the cut could hide a logit >= the k-th (candidates_cover, checked per user and step; the
  device draw runs the same check on device and its uncovered users are drawn here from the full logits).
Everything else reads the full logits and samples on the host, in the same step: top_k off or above
MAX_CANDIDATE_TOP_K at a temperature > 0, penalties (they change logits outside the candidates), and logprobs (they
need the full softmax).

vLLM's order (vllm/v1/sample/sampler.py): raw logits -> penalties -> greedy argmax, or logits / temperature ->
top-k / top-p (apply_top_k_top_p: keep logits >= the k-th largest, then the smallest set with cumulative probability
>= top_p, at least one) -> softmax -> draw with exponential noise (probs / q, q ~ Exp(1)), from the request's own
generator when it has a seed. Logprobs (vLLM's default raw_logprobs): log_softmax of the raw logits at the sampled id.
"""

from collections import Counter
from dataclasses import dataclass

import torch

# Device top-k per chip and user: twice the served top_k, so bf16 ties at the cut rarely force the fallback.
CANDIDATES_PER_CHIP = 64
# The largest top_k served from the candidates (the model's generation_config default is 20).
MAX_CANDIDATE_TOP_K = 32
# The path a user's decode token takes (sample_step; TokenSampler.path_counts and .step_paths): drawn on device, the
# device greedy id, the candidates, or the full logits because of the request's parameters or because of bf16 ties at
# the top-k cut.
PATH_DEVICE = "device"
PATH_GREEDY = "greedy"
PATH_CANDIDATES = "candidates"
PATH_FULL_NEEDS_LOGITS = "full_needs_logits"
PATH_FULL_TIES = "full_ties"
PATH_DEVICE_FULL_TIES = "device_full_ties"  # a device request whose candidates the device's coverage check rejects
FULL_LOGITS_PATHS = (PATH_FULL_NEEDS_LOGITS, PATH_FULL_TIES, PATH_DEVICE_FULL_TIES)
# The largest top_k drawn on device (tt/device_sampling.py): its Gumbel-max draws over one tile of sorted candidates.
DEVICE_SAMPLING_MAX_TOP_K = 32
assert MAX_CANDIDATE_TOP_K <= DEVICE_SAMPLING_MAX_TOP_K
SAMPLING_EPS = 1e-5  # vLLM: temperature below this is greedy
BF16_REL_ULP = 2.0**-7  # bf16 keeps 8 significant bits: neighbouring values differ by at most this, relatively
# candidates_cover's margin below the k-th largest logit: two bf16 steps of it (the chip's cut and the k-th each round
# once), relative to |k-th| but at least to COVER_MAGNITUDE_FLOOR (a k-th of 0 still gets a nonzero margin).
COVER_REL_MARGIN = 2 * BF16_REL_ULP
COVER_MAGNITUDE_FLOOR = 1e-30


@dataclass
class UserParams:
    """One request's sampling parameters, as vllm-tt-plugin passes them (TTSamplingParams, one entry per slot)."""

    temperature: float = 0.0
    top_k: int = 0  # <= 0 or >= vocab: off (the plugin sends vocab_size)
    top_p: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    logprobs: bool = False

    @property
    def greedy(self):
        return self.temperature < SAMPLING_EPS

    @property
    def has_penalties(self):
        return self.presence_penalty != 0.0 or self.frequency_penalty != 0.0 or self.repetition_penalty != 1.0

    def top_k_on(self, vocab):
        return 0 < self.top_k < vocab


def device_samplable(p):
    """Whether a request's step is drawn on device (tt/device_sampling.py): temperature > 0, 0 < top_k <=
    DEVICE_SAMPLING_MAX_TOP_K, no penalties, no logprobs. The rest keeps the host sampler (needs_logits, candidates)."""
    return (
        not p.greedy
        and not p.logprobs
        and not p.has_penalties
        and 0 < p.top_k <= DEVICE_SAMPLING_MAX_TOP_K
        and 0.0 < p.top_p <= 1.0
    )


def params_per_slot(sampling_params, n):
    """vllm-tt-plugin TTSamplingParams (lists, one entry per slot) -> [UserParams] * n."""

    def entry(name, i, default):
        v = getattr(sampling_params, name, default)
        if isinstance(v, (list, tuple)) or torch.is_tensor(v):
            v = v[i]
            v = v.item() if torch.is_tensor(v) else v
        return default if v is None and name != "seed" else v

    out = []
    for i in range(n):
        enable = getattr(sampling_params, "enable_log_probs", None)
        logprobs = bool(entry("enable_log_probs", i, False)) if enable is not None else False
        out.append(
            UserParams(
                temperature=float(entry("temperature", i, 0.0)),
                top_k=int(entry("top_k", i, 0)),
                top_p=float(entry("top_p", i, 1.0)),
                presence_penalty=float(entry("presence_penalty", i, 0.0)),
                frequency_penalty=float(entry("frequency_penalty", i, 0.0)),
                repetition_penalty=float(entry("repetition_penalty", i, 1.0)),
                seed=entry("seed", i, None),
                logprobs=logprobs,
            )
        )
    return out


def merge_candidates(ids, vals):
    """A user's candidates from its row's chips: ids (global vocabulary ids) and fp32 values [..., chips * K] ->
    sorted by value descending, then id ascending (so the first is torch.argmax of the full logits when they hold no
    NaN). NaN values come last (after -inf), ids ascending: the candidate programs' order (tt/lm_head_topk.py
    order_key)."""
    order = torch.argsort(ids, dim=-1, stable=True)  # id ascending first: the value sorts below are stable
    ids, vals = ids.gather(-1, order), vals.gather(-1, order)
    nan = torch.isnan(vals)
    order = torch.argsort(vals.masked_fill(nan, float("-inf")), dim=-1, descending=True, stable=True)
    ids, vals, nan = ids.gather(-1, order), vals.gather(-1, order), nan.gather(-1, order)
    order = torch.argsort(nan.to(torch.uint8), dim=-1, stable=True)  # NaN after -inf
    return ids.gather(-1, order), vals.gather(-1, order)


def candidates_cover(chip_vals, kth):
    """Whether every logit >= kth (the user's k-th largest) is among the candidates. chip_vals [chips, K]: one user's
    exact candidate values per chip. A chip's device top-k selects on bf16 values; a logit it left out rounds to at
    most the bf16 value of its smallest candidate, so it is < kth unless that smallest candidate lies within the bf16
    rounding of kth. In fp32, as the device's check (device_sampling.DeviceSampler._uncovered)."""
    kth = torch.as_tensor(kth, dtype=torch.float32)
    threshold = kth - kth.abs().clamp(min=COVER_MAGNITUDE_FLOOR) * COVER_REL_MARGIN
    smallest = chip_vals.float().min(dim=-1).values
    return bool((smallest < threshold).all())


def apply_penalties(logits, prompt_ids, output_ids, p):
    """vLLM's penalties on one user's raw logits [vocab] (in place). prompt_ids / output_ids: 1-D ids (padding < 0
    or >= vocab is dropped). Repetition: logits of tokens in the prompt or the output, / p if > 0, * p otherwise;
    frequency: - p * count in the output; presence: - p if in the output."""
    vocab = logits.shape[-1]

    def valid(t):
        t = torch.as_tensor(t if t is not None else [], dtype=torch.long).reshape(-1)
        return t[(t >= 0) & (t < vocab)]

    prompt, output = valid(prompt_ids), valid(output_ids)
    if p.repetition_penalty != 1.0:
        seen = torch.zeros(vocab, dtype=torch.bool)
        seen[prompt] = True
        seen[output] = True
        rp = p.repetition_penalty
        logits[seen] = torch.where(logits[seen] > 0, logits[seen] / rp, logits[seen] * rp)
    if p.frequency_penalty != 0.0 or p.presence_penalty != 0.0:
        counts = torch.bincount(output, minlength=vocab).to(logits.dtype)
        logits -= p.frequency_penalty * counts + p.presence_penalty * (counts > 0).to(logits.dtype)
    return logits


def top_k_top_p(logits, top_k, top_p):
    """vLLM's apply_top_k_top_p on one user's logits [n] (already divided by the temperature): -inf outside the kept
    set. top_k <= 0: off."""
    sorted_logits, order = logits.sort(descending=False)
    n = sorted_logits.numel()
    if 0 < top_k < n:
        kth = sorted_logits[n - top_k]
        sorted_logits = sorted_logits.masked_fill(sorted_logits < kth, float("-inf"))
    if top_p < 1.0:
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        drop = cum <= 1 - top_p
        drop[-1] = False  # at least one
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
    return torch.empty_like(logits).scatter_(0, order, sorted_logits)


def candidates_cover_rows(chip_vals, kth):
    """candidates_cover of many rows: chip_vals [R, chips, K], kth [R] -> bool [R]."""
    kth = torch.as_tensor(kth, dtype=torch.float32)
    threshold = kth - kth.abs().clamp(min=COVER_MAGNITUDE_FLOOR) * COVER_REL_MARGIN
    smallest = chip_vals.float().min(dim=-1).values
    return (smallest < threshold[:, None]).all(dim=-1)


def draw(logits, generator):
    """Index drawn from softmax(logits) with exponential noise (vLLM's random_sample)."""
    probs = logits.softmax(dim=-1)
    q = torch.empty_like(probs).exponential_(generator=generator)
    return int((probs / q).argmax())


class TokenSampler:
    """Per-slot sampling state: one torch.Generator per seeded request (seeded when its slot starts a request), one
    shared generator for the unseeded ones."""

    def __init__(self, vocab, seed=None):
        self.vocab = vocab
        self.shared = torch.Generator()
        if seed is not None:
            self.shared.manual_seed(seed)
        else:
            self.shared.seed()
        self._seeded = {}  # slot -> (seed, generator)
        # Decode tokens per path since the last report (take_path_counts): device (drawn on device), greedy,
        # candidates, and the full-logits fallback split by cause (full_needs_logits: the request's parameters;
        # full_ties: bf16 ties at the top-k cut; device_full_ties: the same for a device request, found on device).
        self.path_counts = Counter()
        # The path of each user of the last sample_step: {(row, col): PATH_*}.
        self.step_paths = {}

    def take_path_counts(self):
        """The path counts since the last call, then reset."""
        counts, self.path_counts = self.path_counts, Counter()
        return counts

    def start(self, slot):
        """A new request in slot: its seeded generator restarts at the next draw."""
        self._seeded.pop(slot, None)

    def generator(self, slot, seed):
        if seed is None:
            return self.shared
        held = self._seeded.get(slot)
        if held is None or held[0] != seed:
            held = (seed, torch.Generator().manual_seed(int(seed)))
            self._seeded[slot] = held
        return held[1]

    def needs_logits(self, p):
        """Whether this request's step needs the full logits (module docstring); the candidate check is separate."""
        if p.logprobs or p.has_penalties:
            return True
        if p.greedy:
            return False
        return not (0 < p.top_k <= MAX_CANDIDATE_TOP_K)

    def from_candidates(self, slot, p, ids, vals, chip_vals):
        """One user's token from its merged candidates (merge_candidates: ids, vals [M], sorted) -> token id, or None
        when the candidates may not hold every logit the request keeps (candidates_cover): read the full logits."""
        if p.greedy:
            return int(ids[0])
        k = min(p.top_k, vals.numel())
        if not candidates_cover(chip_vals, vals[k - 1]):
            return None
        scaled = vals / p.temperature
        kept = top_k_top_p(scaled, p.top_k, p.top_p)
        return int(ids[draw(kept, self.generator(slot, p.seed))])

    def from_logits(self, slot, p, logits, prompt_ids=None, output_ids=None):
        """One user's token from its full logits [vocab] (fp32) -> (token id, logprob of it or None)."""
        raw = logits.float()
        logprob_of = raw.log_softmax(dim=-1) if p.logprobs else None
        x = raw.clone()
        if p.has_penalties:
            apply_penalties(x, prompt_ids, output_ids, p)
        if p.greedy:
            token = int(x.argmax())
        else:
            x = top_k_top_p(x / p.temperature, p.top_k if p.top_k_on(self.vocab) else 0, p.top_p)
            token = draw(x, self.generator(slot, p.seed))
        return token, (float(logprob_of[token]) if logprob_of is not None else None)


@dataclass
class SlotRequest:
    """One active slot of a decode step: its slot id (for the generators), parameters and penalty history."""

    slot: int
    params: UserParams
    prompt_ids: object = None  # 1-D ids, padding < 0 (penalties only)
    output_ids: object = None


def sample_step(outputs, requests, sampler, on_device=False):
    """The tokens of one decode step. outputs: the step's DecodeStepOutputs (greedy() [rows, cols], candidates() (ids,
    values) [rows, cols, chips, K], logits() [rows, cols, vocab], sampled(requests) [rows, cols]); requests:
    {(row, col): SlotRequest} of the active slots -> ({(row, col): token id}, {(row, col): logprob of it, or None}).
    Reads back only what the step's requests need: the greedy ids, the candidates, and the full logits only for the
    requests the candidates cannot serve. on_device (the model's device_sampling): the device_samplable requests are
    drawn on device (outputs.sampled, which also returns the greedy ids of the others and, per user, whether the
    device's candidates_cover check failed: one read). A device user whose candidates may miss a kept logit is drawn
    here from the full logits instead, as the host path does; the next step embeds that token (the host writes the
    token ids when they differ from the device's, Qwen38FlashNextModel.feed_token_ids). Each user's path:
    sampler.step_paths."""
    tokens, logprobs, full = {}, {}, []
    greedy_ids = candidates = None
    paths = sampler.step_paths = {}

    def took(chip, path):
        paths[chip] = path
        sampler.path_counts[path] += 1

    device = {chip: req.params for chip, req in requests.items() if on_device and device_samplable(req.params)}
    if device:
        greedy_ids, uncovered = outputs.sampled(device)
    for chip, req in requests.items():
        p = req.params
        logprobs[chip] = None
        if chip in device and bool(uncovered[chip]):
            full.append(chip)
            took(chip, PATH_DEVICE_FULL_TIES)
        elif chip in device:
            took(chip, PATH_DEVICE)
            tokens[chip] = int(greedy_ids[chip])
        elif sampler.needs_logits(p):
            full.append(chip)
            took(chip, PATH_FULL_NEEDS_LOGITS)
        elif p.greedy:
            took(chip, PATH_GREEDY)
            if greedy_ids is None:
                greedy_ids = outputs.greedy()
            tokens[chip] = int(greedy_ids[chip])
        else:
            if candidates is None:
                candidates = outputs.candidates()
            ids, vals = candidates[0][chip], candidates[1][chip]  # [chips, K]
            merged_ids, merged_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
            token = sampler.from_candidates(req.slot, p, merged_ids, merged_vals, vals)
            if token is None:
                full.append(chip)
                took(chip, PATH_FULL_TIES)
            else:
                tokens[chip] = token
                took(chip, PATH_CANDIDATES)
    if full:
        logits = outputs.logits()
        # A device user the coverage check flags: the device draw's own rule on the full logits when the outputs have it
        # (the token-keyed draw: the same token a covered draw would give, so a coupled speculative run stays equal).
        redraw = getattr(outputs, "coupled_full_draw", None)
        for chip in full:
            req = requests[chip]
            token = redraw(chip, logits[chip], req.params) if redraw is not None and chip in device else None
            if token is not None:
                tokens[chip] = token
                continue
            tokens[chip], logprobs[chip] = sampler.from_logits(
                req.slot, req.params, logits[chip], req.prompt_ids, req.output_ids
            )
    return tokens, logprobs
