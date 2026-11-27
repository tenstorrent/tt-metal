# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Greedy speculative decoding of the slot decode, host side: draft tokens and their verification.

A plain decode step emits one token per user. A verify step feeds each user k + 1 tokens at positions p .. p + k: the
last emitted token and k draft tokens. Its greedy pick on row i is the model's token after input i, so the drafts are
checked in one pass: the step emits the longest prefix of drafts the model agrees with, plus the model's own token
after it (1 .. k + 1 tokens). Greedy output is exactly that of the plain decode, whatever the drafts.

In the serving decode a mesh row's dense matmuls hold its 4 users in one 32-row tile, so the k + 1 rows per user ride
in rows that are padding today; that is why a verify step costs little more than a plain step.

This module holds the parts without device work:
- PromptLookupDrafter: drafts by copying from the user's own context (prompt + generated tokens): the continuation of
  the most recent earlier occurrence of the last n tokens, longest n first. No draft model.
- accept(): the accepted drafts and emitted tokens of one user's verify step.
- SpeculativeBatch: the users of a batch: verify inputs [users, k + 1] and, from the step's greedy picks, the emitted
  tokens and how many of the k + 1 inputs each user keeps (its rollback point: the device keeps a user's recurrent
  state after that many inputs and drops the rest).
- simulate(): greedy speculative decoding of a known greedy continuation, for acceptance measurements offline
  (perf/spec_acceptance.py) and tests.
"""

from dataclasses import dataclass

import torch

from models.demos.qwen38_flash_next.tt.spec_sampling import Candidates, rejection_verify

DEFAULT_MAX_NGRAM = 3  # longest context suffix matched; longer matches are rarer and add little
DEFAULT_MIN_NGRAM = 1


class PromptLookupDrafter:
    """Draft tokens for one user from its own context. index[n] maps every n-gram of the context to the position of
    the token that followed its most recent occurrence, so a draft is one dictionary lookup per n. The n-gram that ends
    the context enters its index only when the next token arrives: a lookup always finds an earlier occurrence."""

    def __init__(self, max_ngram=DEFAULT_MAX_NGRAM, min_ngram=DEFAULT_MIN_NGRAM):
        assert 1 <= min_ngram <= max_ngram, f"n-gram sizes {min_ngram}..{max_ngram}"
        self.ngram_sizes = range(max_ngram, min_ngram - 1, -1)  # longest first
        self.tokens = []
        self.index = {n: {} for n in self.ngram_sizes}

    def extend(self, tokens):
        for t in tokens:
            i = len(self.tokens)  # position of t: it follows the n-grams that end at i - 1
            for n in self.ngram_sizes:
                if i >= n:
                    self.index[n][tuple(self.tokens[i - n : i])] = i
            self.tokens.append(int(t))

    def draft(self, k):
        """Up to k tokens that followed the most recent earlier occurrence of the context's last n tokens (the longest
        n with a match); [] without a match."""
        for n in self.ngram_sizes:
            if len(self.tokens) < n:
                continue
            pos = self.index[n].get(tuple(self.tokens[-n:]))
            if pos is not None:
                return self.tokens[pos : pos + k]
        return []


class GivenDrafter:
    """Drafts set from outside (the MTP head's, Qwen38FlashNextModel.mtp_first_draft / verify_slots): draft(k)
    returns the given ones, extend() keeps nothing. A SpeculativeBatch drafter like PromptLookupDrafter."""

    def __init__(self):
        self.tokens = []
        self.next = []

    def extend(self, tokens):
        pass

    def draft(self, k):
        return [int(t) for t in self.next[:k]]


def accept(drafts, target):
    """One user's verify step. drafts: its d real draft tokens (d <= k); target: the step's greedy picks for its k + 1
    inputs [last, drafts..., padding] (target[i] follows input i). Returns (a, emitted): a accepted drafts, emitted =
    drafts[:a] + [target[a]] (a + 1 tokens, exactly the plain greedy decode's next a + 1 tokens)."""
    assert len(target) > len(drafts), f"{len(target)} picks for {len(drafts)} drafts"
    a = 0
    while a < len(drafts) and int(drafts[a]) == int(target[a]):
        a += 1
    return a, [int(t) for t in drafts[:a]] + [int(target[a])]


@dataclass
class StepResult:
    """A verify step of a batch: per user, the emitted tokens (empty for inactive users) and kept inputs: how many of
    its k + 1 inputs the device keeps the state of (a + 1; 0 for inactive users)."""

    emitted: list
    kept: torch.Tensor  # int64 [users]

    @property
    def accepted(self):
        return torch.clamp(self.kept - 1, min=0)


class SpeculativeBatch:
    """Speculative decoding of a batch of users with prompt-lookup drafts: k drafts per user per verify step."""

    def __init__(self, n_users, k, max_ngram=DEFAULT_MAX_NGRAM, min_ngram=DEFAULT_MIN_NGRAM):
        assert k >= 1, f"k={k}: a verify step checks at least one draft"
        self.k = k
        self.ngram_range = (max_ngram, min_ngram)  # of every prompt-lookup drafter, joiners' too (add_user)
        self.drafters = [PromptLookupDrafter(max_ngram, min_ngram) for _ in range(n_users)]
        self.last = torch.zeros(n_users, dtype=torch.long)  # each user's last emitted token: the step's first input
        self._drafts = [[] for _ in range(n_users)]
        self.width = k  # the current step's width (verify_inputs): k, or fewer drafts per user (tt/spec_policy.py)

    def start(self, prompts, first_tokens):
        """After the prefill: each user's prompt ids and the first token the prefill picked."""
        assert len(prompts) == len(self.drafters) == len(first_tokens)
        for drafter, prompt, t in zip(self.drafters, prompts, first_tokens):
            drafter.extend(list(prompt) + [int(t)])
        self.last = torch.as_tensor(first_tokens, dtype=torch.long).clone()

    def add_user(self, prompt, first_token, drafter=None):
        """A user that joins the running batch after its own prefill (prompt ids, the first token the prefill picked):
        its drafter (default: prompt lookup, as the batch's; an MTP join passes a GivenDrafter) starts from its prompt
        and first token, its last token is that first token. It takes the next verify_inputs like any other user,
        with as many drafts as its drafter has (none: a 0-draft row, input 0 only). -> its user index."""
        if drafter is None:
            drafter = PromptLookupDrafter(*self.ngram_range)
        drafter.extend(list(prompt) + [int(first_token)])
        self.drafters.append(drafter)
        self.last = torch.cat([self.last, torch.tensor([int(first_token)], dtype=torch.long)])
        self._drafts.append([])
        return len(self.drafters) - 1

    def verify_inputs(self, limits=None, width=None):
        """tokens int64 [users, width + 1]: the last emitted token, then the drafts. limits int [users]: the most drafts
        a user may take (e.g. its tokens left - 1: a step never verifies past what the user still needs; 0: a plain
        decode step). width: this step's drafts per user, 1..k (default k; a step policy picks it, tt/spec_policy.py);
        input_activity and advance then take this width. A user with d < width drafts gets its last emitted token as
        padding; input_activity leaves those inputs out of the step, and accept() never accepts them."""
        self.width = self.k if width is None else int(width)
        assert 1 <= self.width <= self.k, f"step width {self.width} of a k={self.k} batch"
        tokens = self.last[:, None].repeat(1, self.width + 1)
        for u, drafter in enumerate(self.drafters):
            limit = self.width if limits is None else max(0, min(self.width, int(limits[u])))
            self._drafts[u] = drafter.draft(self.k)[:limit]
            if self._drafts[u]:
                tokens[u, 1 : 1 + len(self._drafts[u])] = torch.as_tensor(self._drafts[u])
        return tokens

    @property
    def draft_counts(self):
        """int64 [users]: the drafts of each user's current step (verify_inputs)."""
        return torch.tensor([len(d) for d in self._drafts], dtype=torch.long)

    def input_activity(self, active):
        """bool [users, width + 1]: the inputs each user's step takes, its last emitted token and its d drafts (inputs
        0..d), none for an inactive user. A user without drafts takes input 0 only: a plain decode step, the k = 0 case
        of the verify step."""
        active = torch.as_tensor(active, dtype=torch.bool)
        return active[:, None] & (torch.arange(self.width + 1)[None, :] <= self.draft_counts[:, None])

    def advance(self, target, active=None, sampling=None):
        """The verify step's greedy picks target [users, width + 1] -> StepResult; the active users' contexts and last
        tokens advance by their emitted tokens. sampling: None (greedy: accept() of the picks), or per user None
        (greedy) or (target Candidates [k + 1, K], draft Candidates [k, K], SamplingParams, torch.Generator): that
        user's step is verified by rejection sampling (tt/spec_sampling.py), its picks are not read."""
        target = torch.as_tensor(target)
        n = len(self.drafters)
        assert tuple(target.shape) == (
            n,
            self.width + 1,
        ), f"picks {tuple(target.shape)} for {n} users, k={self.k}, width={self.width}"
        active = torch.ones(n, dtype=torch.bool) if active is None else torch.as_tensor(active, dtype=torch.bool)
        emitted, kept = [], torch.zeros(n, dtype=torch.long)
        for u, drafter in enumerate(self.drafters):
            if not active[u]:
                emitted.append([])
                continue
            user_sampling = None if sampling is None else sampling[u]
            if user_sampling is None:
                a, out = accept(self._drafts[u], target[u].tolist())
            else:
                a, out = rejection_accept(self._drafts[u], *user_sampling)
            drafter.extend(out)
            self.last[u] = out[-1]
            emitted.append(out)
            kept[u] = a + 1
        return StepResult(emitted, kept)


def rejection_accept(drafts, target, draft, params, generator):
    """accept() of a sampled step (tt/spec_sampling.py rejection_verify) for a user with d <= k drafts: its first
    d + 1 target rows and d draft rows -> (a, emitted)."""
    d = len(drafts)  # a user with d < k drafts: its first d + 1 target rows and d draft rows
    target = Candidates(target.values[: d + 1], target.ids[: d + 1])
    draft = Candidates(draft.values[:d], draft.ids[:d])
    return rejection_verify(target, draft, drafts, params, generator)


def simulate(prompt, continuation, k, max_ngram=DEFAULT_MAX_NGRAM, min_ngram=DEFAULT_MIN_NGRAM):
    """Greedy speculative decoding of one user whose greedy continuation is known: continuation[0] is the prefill's
    token, continuation[i] the plain decode's i-th next token. Returns (emitted tokens, verify steps, accepted drafts
    per step). The emitted tokens equal the continuation (that is the exactness property); a verify step that would
    run past its end sees the end as a mismatch."""
    drafter = PromptLookupDrafter(max_ngram, min_ngram)
    drafter.extend(list(prompt) + [continuation[0]])
    out, accepted = [int(continuation[0])], []
    while len(out) < len(continuation):
        drafts = drafter.draft(k)
        # The target model's picks for [last, drafts...]: the true continuation from here while the drafts match it.
        target = list(continuation[len(out) : len(out) + k + 1])
        target += [-1] * (k + 1 - len(target))  # past the end: no draft can match
        a, emitted = accept(drafts, target)
        emitted = [t for t in emitted if t != -1]
        drafter.extend(emitted)
        out += emitted
        accepted.append(a)
    return out, len(accepted), accepted
