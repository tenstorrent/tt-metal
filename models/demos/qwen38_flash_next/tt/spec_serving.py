# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculative decoding one verify step at a time, per chip slot: the server's form of generate_speculative (Task 145).

Qwen38FlashNextGenerator.generate_speculative runs a whole generation in one loop: it owns the users, their drafts and
their ends. A server (vLLM) owns those instead: each step it says which slots decode, with which last token and which
drafts (the drafts this module returned the step before, maybe shortened: vLLM schedules a request's drafts as its
speculative tokens and may cut them at its token budget or the request's end), and it decides when a request ends.
SpecSteps keeps only what the device side needs between steps (the step width a policy chose) and makes the same
device calls in the same order as generate_speculative with MTP drafts:

    join      new requests (after their prefill and first token): the MTP head's pair at their last prompt position
              -> draft 1 of each (model.mtp_first_draft, the generator's join path; their slots only)
    step      a verify step of the given slots: input 0 = the last token, then the drafts (verifier.verify), greedy
              accept per slot (speculative.accept), commit, then the next drafts: the head's draft after the last kept
              input and its chain (verifier.chain_drafts) -> per slot the emitted tokens (accepted drafts + the target's
              own token) and the next drafts; with sampled slots the verify step returns their sampled targets, which
              the same accept turns into their emitted tokens
    settle    before anything else runs on the slots (a plain decode step, a prefill): the GDN prefix scan's states
              back into the live slots (model.settle_gdn_slots), as generate_speculative does at its end

Greedy and sampled requests (Task 146): a greedy slot keeps a draft when it equals the target's argmax, so it emits
the plain greedy decode's tokens. A sampled slot (temperature > 0) goes through the same verify step with exact
rejection sampling of its drafts (step(sampling=...): tt/spec_sampling.py VerifySampling / sample_verify_targets,
drawn from the verify rows' candidates with the request's own seeded generator), so its tokens are distributed as
plain sampled decode's. Greedy and sampled slots share a step; an all-greedy step replays the greedy traces (device
accept, deferred chain) exactly as before, a step with a sampled slot replays the sampled variant
(SlotVerifyTrace(sampled=True)) and accepts on the host. With the model's spec_sampled_drafts (on by default) a sampled
slot's next draft 1 is drawn from the MTP head's own distribution (the request's temperature / top-k / top-p;
SampledDrafts) and its next step verifies it with the general rejection rule (more drafts accepted, still exact); a
seeded request stays reproducible given its seed but no longer emits plain sampled decode's tokens one for one (with
point-mass drafts, the switch off, it does while the verify rows' candidates equal the decode step's). The vLLM
wrapper keeps a plain decode step only for what the sampled verify does not serve (logprobs, penalties, top-k beyond
the candidates: qwen38_vllm.spec_plain_step_reason).

Gumbel-coupled sampled steps (TEN-146, the model's spec_gumbel, on by default; tt/gumbel_coupling.py): with it a
sampled slot's verify step is the greedy step with shared noise instead of the rejection sampling above: its picks and
the MTP head's drafts are drawn on device (argmax of the filtered logits + Gumbel noise keyed by the request and the
absolute token index), the greedy accept keeps its drafts, the device accept and the deferred chain run as for greedy
steps, and its tokens equal plain sampled decode's with the same noise (exact; SampledDrafts draws nothing then).

Positions: a verify step moves each slot to its start + kept inputs (verifier.commit), which is what vLLM computes from
its speculative-token accounting (num_computed_tokens + 1 + drafts - rejected), so the wrapper's position check holds
on the next step.
"""

import torch

from models.demos.qwen38_flash_next.tt.spec_sampling import SampledDrafts
from models.demos.qwen38_flash_next.tt.speculative import accept


class SpecSteps:
    """Verify steps of a server's slots with MTP drafts. verifiers: {width: verifier} (traced SlotVerifyTrace or eager
    OnePassVerifier, each built for its width); policy: None (every step at the widest width) or a step-width policy
    (tt/spec_policy.py SpecPolicy / KByLive) over those widths, indexed by chip slot (row * cols + col)."""

    def __init__(self, model, verifiers, policy=None):
        assert verifiers, "speculative serving needs a verifier of at least one width"
        self.model = model
        self.verifiers = dict(verifiers)
        self.widths = sorted(self.verifiers)
        self.k = self.widths[-1]
        self.policy = policy
        self.n_slots = model.rows * model.cols
        if policy is not None:
            missing = set(policy.widths) - set(self.widths)
            assert not missing, f"policy widths {sorted(missing)} have no verifier (widths {self.widths})"
            # As generate_speculative: the MTP chain of a width-1 step does not exist, so after one the policy could not
            # widen again.
            assert min(policy.widths) >= 2, f"MTP drafts with a step policy: widths >= 2 (got {policy.widths})"
            policy.start(self.n_slots)
        for v in self.verifiers.values():
            # Without a policy every step has the same width, so the verify step may enqueue its own chain (it serves
            # its own width only); a policy picks the next width after the accept, so the chain waits for it.
            if hasattr(v, "defer_chain"):
                v.defer_chain = policy is None
        self.next_width = self.k  # the width the next step's drafts were made for
        self.dirty = False  # a verify step ran since the last settle
        # Drafts offered / accepted per depth since start-up (index d - 1: draft d), for the server's statistics.
        self.offered_by_depth = torch.zeros(self.k, dtype=torch.long)
        self.accepted_by_depth = torch.zeros(self.k, dtype=torch.long)
        self.steps = 0
        self.sampled_steps = 0  # steps with a sampled slot (the sampled verify variant)
        # Sampled slots' draft 1 drawn from the head's distribution (model.spec_sampled_drafts; tt/spec_sampling.py).
        self.sampled_drafts = SampledDrafts()

    def _rc(self, slot):
        return divmod(int(slot), self.model.cols)

    def _room(self, limits=None):
        """Per slot [rows, cols]: the drafts that fit in its context (model.context_room, < 0: full), capped by the
        server's limits {slot: most drafts} where it gives one."""
        room = torch.as_tensor(self.model.context_room(), dtype=torch.long).clone()
        for s, n in (limits or {}).items():
            rc = self._rc(s)
            room[rc] = min(int(room[rc]), int(n))
        return room

    def join(self, firsts):
        """New requests {chip slot: first token} (prefilled, their first token picked) -> {slot: [draft 1]} (empty when
        its context has no room). Only these slots run (the MTP head's pair at their last prompt position); every other
        slot keeps its state, as generate_speculative's joins."""
        if not firsts:
            return {}
        self.settle()
        model = self.model
        self.sampled_drafts.forget(self._rc(s) for s in firsts)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        for s, t in firsts.items():
            tokens[self._rc(s)] = int(t)
            active[self._rc(s)] = True
            if self.policy is not None:
                self.policy.reset_user(int(s))
        drafts = model.mtp_first_draft(tokens, active)
        room = self._room()
        return {s: [int(drafts[self._rc(s)])] if int(room[self._rc(s)]) >= 1 else [] for s in firsts}

    def width_for(self, drafts):
        """The width of a step whose slots bring these drafts: the width the drafts were made for, or the narrowest
        that holds the longest of them when a server brings longer ones (it never should)."""
        longest = max((len(d) for d in drafts), default=0)
        if longest <= self.next_width:
            return self.next_width
        wider = [w for w in self.widths if w >= longest]
        return wider[0] if wider else self.k

    def step(self, inputs, limits=None, sampling=None):
        """One verify step. inputs: {chip slot: (last token, drafts)} of the slots that decode; limits: optional
        {chip slot: most drafts} (e.g. the tokens a request may still emit - 1); sampling: None (every slot greedy) or
        a tt/spec_sampling.py VerifySampling of the step's slots ({(row, col): SlotRequest}: params, seeded generator
        key) when one of them samples. -> {slot: (emitted tokens, next drafts)}: emitted = the accepted drafts + the
        target's token after them (1 .. d + 1 tokens: the plain greedy decode's, or for a sampled slot a draw of
        plain sampled decode's distribution), next drafts = the drafts for the slot's next step (empty when its context
        is full)."""
        assert inputs, "a verify step of no slot"
        model = self.model
        rows, cols = model.rows, model.cols
        drafts_in = {s: [int(t) for t in d] for s, (_, d) in inputs.items()}
        width = self.width_for(drafts_in.values())
        verifier = self.verifiers[width]
        room = self._room(limits)
        tokens = torch.zeros(rows, cols, width + 1, dtype=torch.long)
        takes = torch.zeros(rows, cols, width + 1, dtype=torch.bool)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        used = {}
        for s, (last, _) in inputs.items():
            rc = self._rc(s)
            assert not active[rc], f"slot {s} twice in one step"
            d = drafts_in[s][: max(0, min(width, int(room[rc])))]
            used[s] = d
            tokens[rc][0] = int(last)
            if d:
                tokens[rc][1 : 1 + len(d)] = torch.tensor(d, dtype=torch.long)
            takes[rc][: 1 + len(d)] = True
            active[rc] = True
        extra = {}
        if getattr(verifier, "accept_on_device", False):  # the device accept's chain activity needs the limits
            extra["limits"] = room.clamp(min=0)
        sampled_step = sampling is not None and sampling.active
        # The recorded q of the sampled slots whose draft 1 was drawn from the head (cleared every step).
        drafts_q = self.sampled_drafts.take(tokens, takes, sampling.requests if sampled_step else {})
        if sampled_step:  # its sampled targets in place of the picks (the greedy slots' picks unchanged)
            sampling.drafts = drafts_q
            extra["sampling"] = sampling
            self.sampled_steps += 1
        picks = verifier.verify(tokens, takes, **extra)
        kept = torch.zeros(rows, cols, dtype=torch.long)
        emitted = {}
        offered = torch.zeros(self.n_slots, dtype=torch.long)
        accepted = torch.zeros(self.n_slots, dtype=torch.long)
        for s, d in used.items():
            rc = self._rc(s)
            a, out = accept(d, picks[rc][: len(d) + 1].tolist())
            kept[rc] = a + 1
            emitted[s] = out
            offered[int(s)], accepted[int(s)] = len(d), a
            if d:
                self.offered_by_depth[: len(d)] += 1
                self.accepted_by_depth[:a] += 1
        firsts = None  # each slot's draft 1: the head's draft after its last kept input
        if sampled_step and getattr(model, "spec_sampled_drafts", False):
            # Before the commit (its replay need not finish for this read): the sampled slots' draft 1 from the head's
            # distribution after their last kept input. A slot whose request ends here draws one it never uses.
            read = getattr(verifier, "draft_candidates", None)
            held = read() if read is not None else None
            if held is not None:
                argmax = verifier.drafts.gather(-1, (kept - 1).clamp(min=0)[..., None])[..., 0]
                firsts = self.sampled_drafts.draw(
                    held.candidates(), argmax, kept, active, sampling.requests, sampling.sampler
                )
        verifier.commit(kept)
        self.dirty = True
        self.steps += 1
        running = active.reshape(-1)
        after = self._room(limits)  # positions moved: the room the next drafts have
        if self.policy is not None:
            self.policy.update(offered, accepted, running)
            self.next_width = self.policy.choose(running, limits=after.clamp(min=0).reshape(-1))
        depth = self.next_width
        go_on = active & (after >= 0)  # a slot at the end of its context gets no drafts (its request ends there)
        if firsts is None:
            firsts = verifier.drafts.gather(-1, (kept - 1).clamp(min=0)[..., None])[..., 0]
        nxt = firsts[..., None]
        if depth > 1:
            extra = {} if depth == getattr(verifier, "k", depth) else {"depth": depth}
            nxt = verifier.chain_drafts(firsts, kept, go_on, after.clamp(min=0), True, **extra)
        out = {}
        for s in used:
            rc = self._rc(s)
            n = max(0, min(depth, int(after[rc]))) if go_on[rc] else 0
            out[s] = (emitted[s], [int(t) for t in nxt[rc][:n].tolist()])
        return out

    def settle(self):
        """Before a plain decode step or a prefill after verify steps: the GDN prefix scan's states into the live
        slots (generate_speculative does it at its end). Nothing to do when no verify step ran since."""
        if self.dirty:
            self.model.settle_gdn_slots()
            self.dirty = False

    def acceptance_by_depth(self):
        """Per draft depth d (index d - 1): accepted / offered since start-up (0 where none was offered)."""
        return (self.accepted_by_depth.float() / self.offered_by_depth.clamp(min=1).float()).tolist()
