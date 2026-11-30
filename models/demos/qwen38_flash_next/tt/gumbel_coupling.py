# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gumbel-coupled speculative decoding of sampled requests (TEN-146): the sampled verify step IS the greedy step,
with shared noise.

The scheme. For each sampled request and each ABSOLUTE token
index t (the token's position in the sequence) a Gumbel vector G_t over token ids, from the request's noise base and t
only (device_sampling.step_key(base, t), then the token-keyed hash: device_sampling.token_gumbel):
- the target token at t = argmax(log p_filtered(. | prefix) + G_t): an exact draw from p (the request's temperature,
  then top-k, then top-p, renormalised: the fp32 cut, device_sampling.fp32_cut, vLLM's order);
- the draft for t = argmax(log q_filtered(. | draft prefix) + G_t): the MTP head's distribution with the request's
  temperature / top-k / top-p (the draft's filter only moves the acceptance);
- the accept is the greedy rule, unchanged: keep drafts while draft == target.
The token emitted at t depends only on the emitted prefix and G_t, and G_t never influenced that prefix (a rejection at
an earlier index is decided by earlier noise; a target or draft at t computed and discarded emits nothing), so every
emitted token is an exact draw given its prefix and the output equals a NON-speculative run with the same noise (same
seed) bit for bit, whatever k and the acceptance. Keying by depth or slot instead would reuse one noise vector for
consecutive emitted positions (correlated tokens, a biased output): the key is (base, absolute index), never the depth.

Indices (the convention of the plain decode's device draw, DecodeStepOutputs.sampled: the index of the drawn token).
A verify step at slot position p (input 0, the last emitted token, sits at p; input j at p + j):
- verify row j (the main model after input j) proposes the token at p + j + 1: key index p + j + 1 (verify_indices);
- MTP-verify row j (the head on the residual after input j and pick j, the token at p + j + 1) proposes the token at
  p + j + 2: key index p + j + 2 (mtp_indices); the next step's draft 1 is row (kept - 1)'s: index p + kept + 1;
- chain depth d (after kept inputs: the head at position p' + d - 2, p' = p + kept) proposes the token at p' + d: key
  index p + kept + d (chain_indices). The traced deferred chain of a coupled step draws it (CoupledRows.chain, the
  gumbel chain trace); the chains that run from the host (a step accepted on the host, the eager OnePassVerifier) keep
  the head's argmax there (exact either way: a draft only moves the acceptance).
The first token after a prefill of L tokens sits at index L (first_token).

Device (one family of rows each, DeviceSampler(users=n * cols, draw="token"): CoupledRows): the verify rows' and the
MTP-verify rows' candidates (each chip's CANDIDATES_PER_CHIP fp32 logits per row) go through the plain decode's device
draw: all_gather along the row, fp32 sort, the fp32 cut, + token-keyed noise (computed on device from the row's step key
and each candidate's global id), argmax, the drawn id; greedy users (select 0) keep the exact merged greedy id, so one
trace serves mixed batches. The host writes per step only the rows' step keys (two 31-bit words per row) and, when a
request changes, its temperature / top-k / top-p. The picks and drafts then go where the greedy step's go (the device
accept, the deferred chain, one read): tt/spec_trace.py's gumbel variant.

Coverage (sampling.candidates_cover): a row whose candidates may miss a kept logit (bf16 ties at a chip's top-k cut)
is flagged on device with its pick (one read). Such a row of a sampled user is re-drawn on the host from the full
logits of the verify rows (full_pick: the same cut and noise over the full vocabulary), and the step accepts on the
host (no device accept, the chain from the host) — exact, rare.

What the device filter does not serve (device_sampling.device_samplable: top_k off or > 32, penalties, logprobs) keeps
Task 146's host path when the switch is off; serving routes those requests to plain steps anyway
(qwen38_vllm.spec_plain_step_reason). Switch: Qwen38FlashNextModel.spec_gumbel (run_config QWEN38_SPEC_GUMBEL).

The chain (depths 2..k, k >= 2): CoupledRows.chain, a DeviceSampler(users=cols, draw="token") on the same bases, draws
each depth's drafts in the width's gumbel chain trace (model.mtp_chain_device(coupled=...): the head's candidates, the
fp32 cut, the token-keyed noise; greedy users keep the head's argmax). Depth d's keys are at p + kept + d, and kept is
known on the device before the host reads the picks: the host writes a key window with the step's other keys
(chain_window: blocks p + 3 .. p + n + k - 1, every index a depth reaches for any kept), the accept trace writes each
user's kept - 1 (the chain sampler's key_sel) and each depth's draw takes its block (DeviceSampler.next_keys: select
by key_sel, then rotate the window by one block). So the chain needs no host data after the verify replay and goes
ahead of the read as the greedy chain does (host_kept: the same kept on the host, for the tests). CPU estimate at
generation_config, k = 3: 2.669 tokens/step with every depth coupled vs ~2.62 with a greedy chain.
"""

from dataclasses import dataclass

import torch

from models.demos.qwen38_flash_next.tt.device_sampling import (
    DRAW_WIDTH,
    DeviceSampler,
    device_samplable,
    fp32_cut,
    step_key,
    token_draw,
)


def verify_indices(start, n, cols):
    """The token index each verify row's pick proposes: start int [rows, cols] (the slots' positions before the step),
    n rows per user -> int64 [rows, n * cols] token-major (row j * cols + c: p_c + j + 1)."""
    start = torch.as_tensor(start, dtype=torch.long)
    return torch.cat([start + j + 1 for j in range(n)], dim=1).reshape(start.shape[0], n * cols)


def mtp_indices(start, n, cols):
    """The token index each MTP-verify row's draft proposes (row j: p + j + 2), token-major as verify_indices."""
    return verify_indices(start, n, cols) + 1


def chain_indices(start, kept, depth):
    """The token index chain depth `depth` (2..k) proposes after a step that kept `kept` inputs: start + kept + depth
    (start int [rows, cols]: the slots' positions before the step) -> int64 [rows, cols]."""
    return torch.as_tensor(start, dtype=torch.long) + torch.as_tensor(kept, dtype=torch.long) + depth


def chain_window(start, n):
    """The chain draw's key window of a step of n rows per user from start int [rows, cols]: block b at the token index
    start + 3 + b, b = 0 .. 2n - 4 (n + k - 2 blocks, k = n - 1). Depth d after kept inputs proposes start + kept + d
    (chain_indices): block kept - 1 + d - 2, so a user's block for depth 2 is its kept - 1 and each later depth the
    next one (the device's next_keys: block key_sel of a window rotated once per depth) -> [int64 [rows, cols]]."""
    start = torch.as_tensor(start, dtype=torch.long)
    return [start + 3 + b for b in range(2 * n - 3)]


def host_kept(tokens, takes, picks):
    """The inputs each user keeps, from what a coupled step read: tokens int [rows, cols, n] (input t; input 0 the last
    emitted token), takes bool [rows, cols, n] (input t taken), picks int [rows, cols, n] (pick t follows input t)
    -> int64 [rows, cols]: 1 + the leading t with pick t == input t + 1 over the drafts the user took (the greedy
    accept, as accept_device's kept and SpeculativeBatch.advance); 1 for a user that takes no input."""
    tokens, picks = torch.as_tensor(tokens, dtype=torch.long), torch.as_tensor(picks, dtype=torch.long)
    takes = torch.as_tensor(takes, dtype=torch.bool)
    match = (picks[..., :-1] == tokens[..., 1:]) & takes[..., 1:]
    return 1 + match.long().cumprod(dim=-1).sum(dim=-1)


def coupled_requests(requests):
    """A verify step's requests {(row, col): SlotRequest or UserParams} -> {(row, col): UserParams} of its sampled
    users when the device draw serves every one of them (device_samplable), else None (empty: an all-greedy step)."""
    out = {}
    for chip, req in requests.items():
        params = getattr(req, "params", req)
        if params.greedy:
            continue
        if not device_samplable(params):
            return None
        out[tuple(chip)] = params
    return out


def full_pick(logits, params, key):
    """The coupled draw of one row from its full logits [vocab] (the coverage fallback, and the first token after a
    prefill): the DRAW_WIDTH largest logits (value descending, id ascending), the fp32 cut over them (every logit the
    request keeps is among them: top_k <= DRAW_WIDTH), the token-keyed noise of the key -> the token id. The same cut
    and noise as the device draw over candidates that cover the kept set."""
    logits = torch.as_tensor(logits, dtype=torch.float32).reshape(-1)
    ids = torch.arange(logits.numel())
    order = torch.argsort(ids, stable=True)  # id ascending, then a stable value sort
    order = order[torch.argsort(logits[order], descending=True, stable=True)][:DRAW_WIDTH]
    vals, top_ids = logits[order], ids[order]
    masked, cut_order = fp32_cut(vals, params.temperature, params.top_k, params.top_p)
    return int(top_ids[cut_order][token_draw(masked, top_ids[cut_order], key)])


def first_token(bases, chip, params, logits, index):
    """A sampled request's first token from its prefill logits [vocab], coupled: full_pick at its index (the prompt
    length L) under the chip's request base (NoiseBases)."""
    return full_pick(logits, params, step_key(bases.base(chip, params.seed), int(index)))


@dataclass
class CoupledStepReads:
    """What a coupled verify step reads back (one read): picks, the verify rows' coverage flags and the MTP drafts,
    each int64 [rows, cols, n]."""

    picks: torch.Tensor
    uncovered: torch.Tensor
    drafts: torch.Tensor


class CoupledRows:
    """The device draws of a verify step's two row families (module docstring): verify (the main model's n * cols rows)
    and mtp (the MTP head's), each a DeviceSampler(users=n * cols, draw="token") on the model's shared NoiseBases, and
    with n >= 3 (k >= 2) the chain's (chain: users=cols, one draw per user and depth). Allocated with the verify
    traces, before any capture."""

    def __init__(self, model, n):
        self.model, self.n = model, n
        rows, cols = model.rows, model.cols
        # Each family draws from the candidates its head makes (verify_candidates_k: 32 per chip by default).
        kw = dict(users=n * cols, draw="token", bases=model.noise_bases, per_chip=model.verify_candidates_k(n * cols))
        part = model.vocab // cols
        self.verify = DeviceSampler(model.mesh, rows, cols, part, model.args.tp_axis, **kw)
        self.mtp = DeviceSampler(model.mesh, rows, cols, part, model.args.tp_axis, **kw)
        # The chain's k - 1 depths draw from one key window written with the step's other keys (prepare): offsets
        # p + 3 .. p + n + k - 1 (chain_window), every index a depth reaches for any kept; each user's block is its
        # kept - 1, which the accept on device writes (key_sel), so the chain needs no host data after the step's
        # read and can run ahead of it as the greedy chain does.
        chain_kw = dict(kw, users=cols, key_depths=n - 2, key_choices=n)
        self.chain = DeviceSampler(model.mesh, rows, cols, part, model.args.tp_axis, **chain_kw) if n >= 3 else None
        self.steps = 0  # coupled steps whose inputs were written

    def prepare(self, requests, start, count=True):
        """Before a coupled step's replay: the sampled users' parameters (written when they changed) and both
        families' step keys at the step's indices (start: the slots' positions before the step); the chain's
        parameters and key window too (chain_window). Each write only where the device does not hold the values
        already (count=False: written ahead for the next step, while the current step's chain runs)."""
        cols = self.model.cols
        for sampler, indices in ((self.verify, verify_indices), (self.mtp, mtp_indices)):
            sampler.set_requests(requests)
            sampler.write_step_inputs(indices(start, self.n, cols))
        if self.chain is not None:
            self.chain.set_requests(requests)
            self.chain.write_key_stack(chain_window(start, self.n))
        self.steps += count  # count=False: written ahead for the next step (its own prepare then writes nothing)

    def chain_replayed(self):
        """The chain's depth replays rotated its key window: prepare writes it again."""
        self.chain.stack_rotated()

    def keys_of(self, chip, start):
        """The verify rows' step keys of one sampled chip (row, col) at start int [rows, cols] -> [n] ints (row j:
        index p + j + 1), as prepare wrote them."""
        base = self.verify.bases[tuple(chip)][1]
        return [step_key(base, int(start[chip]) + j + 1) for j in range(self.n)]

    def free(self):
        for sampler in (s for s in (self.verify, self.mtp, self.chain) if s is not None):
            for t in (*sampler.tensors.values(), *sampler.constants.values()):
                _deallocate(t)


def _deallocate(t):
    import ttnn

    ttnn.deallocate(t)


def read_coupled(model, readback, n, cq_id=None):
    """A coupled step's read-back tensor (uint32 [1, 3 * n * cols] per chip: the picks, the verify rows' coverage
    flags, the MTP drafts, each token-major) -> CoupledStepReads. One read (on command queue cq_id: default 0); the
    chips of a row must agree."""
    fields = model._row_values_host(readback, 3 * n, cq_id=cq_id)  # 3n tensors [rows, cols], field-major
    picks, flags, drafts = (torch.stack(fields[i * n : (i + 1) * n], dim=-1) for i in range(3))
    return CoupledStepReads(picks=picks, uncovered=flags.bool(), drafts=drafts)


def fix_uncovered(model, rows, reads, requests, takes, start, logits_rm):
    """The coverage fallback: every taken verify row of a sampled user whose flag is set gets its pick re-drawn on the
    host from the full logits (full_pick at the row's key) -> (picks int64 [rows, cols, n], the rows re-drawn). Reads
    the verify rows' full logits once, only when some row needs it."""
    need = torch.zeros_like(reads.uncovered)
    for chip in requests:
        need[chip] = reads.uncovered[chip] & takes[chip]
    picks = reads.picks.clone()
    if not need.any():
        return picks, []
    cols = model.cols
    logits = model._logits_compose(model.decode_logits_read(logits_rm))  # [rows, n * cols, vocab]
    fixed = []
    for r, c, j in need.nonzero().tolist():
        key = rows.keys_of((r, c), start)[j]
        picks[r, c, j] = full_pick(logits[r, j * cols + c], requests[(r, c)], key)
        fixed.append((r, c, j))
    return picks, fixed
