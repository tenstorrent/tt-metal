# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generator for Qwen3.8-Flash-Next on Blackhole Galaxy: prefill + batched decode of up to 32 users, one per chip.

Mirrors the qwen36 generator contract (prefill_forward / decode_forward returning host logits) on the layout the vLLM
server runs (Qwen38FlashNextModel(slot_users=True), tt/slots.py): user i of a batch goes to mesh row i % rows,
column i // rows, so the users spread over the rows first (as vLLM's lanes fill). Prompts may have any length and
different lengths; every user decodes at its own position. Per-user state stays in the model: its chip's KV caches,
its row's GDN / PLE state for its column.

Greedy sampling on the host. With trace set, decode replays captured traces (tt/slot_trace.py): warm_up compiles every
prefill variant and captures every QSA width's trace before the first batch (prefill_forward runs it if nobody did),
and the traces stay captured across batches.

A batch of one prompt longer than split_min_tokens takes the row split (prefill_slot_split: every mesh row computes
1/8 of it), as the vLLM server does for a request alone (row_split.takes_row_split, QWEN38_ROW_SPLIT and
QWEN38_SPLIT_MIN_TOKENS in tt/run_config.py), so the bench measures the server's prefill path.
"""

import gc
import time
from typing import NamedTuple

import torch

from models.demos.qwen38_flash_next.tt.gumbel_coupling import coupled_requests, first_token
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.row_split import row_split_mode, takes_row_split
from models.demos.qwen38_flash_next.tt.run_config import RunConfig, active_config, log_active_config, with_extra
from models.demos.qwen38_flash_next.tt.sampling import SlotRequest, TokenSampler, sample_step
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.spec_sampling import SampledDrafts, VerifySampling
from models.demos.qwen38_flash_next.tt.spec_trace import SlotVerifyTrace, warm_up_all
from models.demos.qwen38_flash_next.tt.spec_verify import OnePassVerifier, ReferenceVerifier
from models.demos.qwen38_flash_next.tt.speculative import GivenDrafter, SpeculativeBatch


def user_slots(n_users, rows, cols):
    """Slots of a batch's users: user i on mesh row i % rows, column i // rows (slot cols * row + column)."""
    assert 0 < n_users <= rows * cols, f"{n_users} users on {rows * cols} chips"
    return [(i % rows) * cols + i // rows for i in range(n_users)]


def slot_index_tensors(slots, cols):
    """Users' slots (row * cols + column, unique) -> (rows, columns) int64 [n] each: grid[rows, columns] indexes every
    user's chip of a [rows, cols, ...] grid at once (gather, or scatter with an assignment)."""
    slots = torch.as_tensor(slots, dtype=torch.long)
    assert slots.unique().numel() == slots.numel(), f"two users on one chip: {slots.tolist()}"
    return slots // cols, slots % cols


class Generation(NamedTuple):
    tokens: torch.Tensor  # [batch, n] generated ids, n <= max_new_tokens; a user's tokens after its EOS are that EOS
    finished: list  # [batch] whether the user reached an EOS
    prefill_s: float
    decode_s: float
    decode_steps: int  # plain decode: n - 1 (the prefill produces the first token); speculative: verify steps

    def row(self, i):
        """User i's generated ids up to (excluding) its EOS."""
        ids = self.tokens[i].tolist()
        return ids[: ids.index(ids[-1])] if self.finished[i] else ids


def eos_token_ids(checkpoint_dir):
    """All EOS ids of the checkpoint: generation_config.json lists both <|im_end|> and <|endoftext|>, config.json
    and the tokenizer only one of them."""
    from transformers import AutoConfig, GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(checkpoint_dir).eos_token_id
    except OSError:
        eos = AutoConfig.from_pretrained(checkpoint_dir).get_text_config().eos_token_id
    return tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)


def depth_acceptance_counts(offered, accepted, k):
    """One verify step's per-depth counts: offered, accepted int [users] (drafts each user verified and accepted; a
    greedy accept stops at the first miss, so accepted <= offered) -> (reached, hit) int64 [k]: per depth j = 1..k, the
    users that reached depth j (draft j offered, drafts 1..j-1 accepted) and those that accepted draft j."""
    offered, accepted = torch.as_tensor(offered, dtype=torch.long), torch.as_tensor(accepted, dtype=torch.long)
    assert bool((accepted <= offered).all()), f"accepted {accepted.tolist()} beyond offered {offered.tolist()}"
    depth = torch.arange(1, k + 1)
    reached = (offered[:, None] >= depth) & (accepted[:, None] >= depth - 1)
    hit = accepted[:, None] >= depth
    return reached.sum(dim=0), hit.sum(dim=0)


class Qwen38FlashNextGenerator:
    def __init__(self, model: Qwen38FlashNextModel, eos_token_ids=()):
        assert model.slots is not None, "the generator serves one user per chip: build the model with slot_users=True"
        self.model = model
        self.batch_size = model.rows * model.cols  # the most users of one batch: one per chip
        self.eos_token_ids = tuple(eos_token_ids)
        self.slots = []  # the slots of the current batch's users (prefill_forward)
        self.trace = False  # decode on captured traces (tt/slot_trace.py)
        self._decode_trace = None
        # Speculative decoding: drafts per verify step (generate_speculative), an int or several; with trace, set it
        # before the warm-up, which then captures the verify traces of each too (tt/spec_trace.py).
        self.spec_tokens = 0
        # Whether the verify traces also capture their sampled variant (generate_speculative(sampling=...) with a
        # sampling request; tt/spec_trace.py). Set before the warm-up. Off by default here because the generator's
        # callers (benches, demos, Galaxy tests) say whether they sample (bench_spec --sampled sets it), and the
        # variant adds a verify, an MTP and a commit trace per QSA width to the trace region. Serving
        # (tt/qwen38_vllm.py warmup_model_decode) always captures it when speculative decoding is on.
        self.spec_sampled = False
        self._verify_traces = {}  # k -> SlotVerifyTrace
        self.warm_up_report = None  # what warm_up did and how long it took
        # The row split of a single long prompt, as the vLLM wrapper takes it (tt/run_config.py, row_split.py).
        run_config = getattr(getattr(model, "args", None), "run_config", None) or RunConfig.from_env()
        self.row_split = run_config.row_split
        self.split_min_tokens = run_config.split_min_tokens
        self.last_prefill_path = None  # "row split" or "slots": how the last prefill_forward ran
        # Sampled decode (decode_forward(sampling=...)): the host sampler, or the device draw with device_sampling.
        self.sampler = TokenSampler(model.vocab, seed=0)

    @classmethod
    def from_pretrained(cls, mesh, n_layers=None, max_seq_len=2048, use_cache=True):
        """The checkpoint at HF_MODEL, streamed layer by layer; device weights cached under
        args.weight_cache_path() unless use_cache=False."""
        # max_batch_size counts users per device: one (see the ModelArgs).
        args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=max_seq_len)
        cache_dir = args.weight_cache_path() if use_cache else None
        model = Qwen38FlashNextModel(
            mesh, args, args.checkpoint(), n_layers=n_layers, cache_dir=cache_dir, slot_users=True
        )
        return cls(model, eos_token_ids(args.CKPT_DIR))

    def warm_up(self):
        """Startup of a traced decode: run every prefill program variant (Qwen38FlashNextModel.warm_up_prefill), then
        capture the decode trace of every QSA width (SlotDecodeTrace.capture_all), so that serving never compiles a
        program or captures a trace, then wait for the n-gram table preload
        (Qwen38FlashNextModel.wait_for_ngram_preload). Ends every user; once only.
        -> {"prefill": ..., "decode": ..., "ngram_preload": state, "seconds": ...}"""
        if self.warm_up_report is not None:
            return self.warm_up_report
        t0 = time.perf_counter()
        self.model.slots.live[:] = False
        self.slots = []
        if self._decode_trace is None:
            self._decode_trace = SlotDecodeTrace(self.model)

        try:
            # Prefill traces are captured in the warm-up (slot prefill passes, row-split steps): the decode programs
            # compile first, so that none compiles once a trace exists.
            if self.model.slot_prefill_cache_enabled or self.model.captures_split_at_startup():
                self._decode_trace.warm_up_programs()
                self._decode_trace.prepare_capture_inputs()

            report = {"prefill": self.model.warm_up_prefill()}
            ks = self._spec_ks()
            if ks:  # compiles every k's verify steps, then lets the decode trace capture, then captures them
                self._verify_traces = {k: SlotVerifyTrace(self.model, k, sampled=self.spec_sampled) for k in ks}
                verify = warm_up_all(list(self._verify_traces.values()), self._decode_trace)
                report["decode"] = verify[ks[0]]["decode"]
                report["verify"] = {k: v["widths"] for k, v in verify.items()}
            else:
                # The row-split step traces, before the decode traces (with verify steps they are captured on first
                # use instead: the verify programs compile after this point).
                report["split_traces"] = self.model.capture_split_traces()
                report["decode"] = self.model.capture_decode_traces(self._decode_trace)
            report["dram"] = self.model.log_serving_dram()  # every start-up trace is live: what serving starts with
            # Decode is timed / served from here on: the n-gram table in the page cache first (bounded wait).
            report["ngram_preload"] = self.model.wait_for_ngram_preload()
        except BaseException:
            if self.model.slot_prefill_cache_enabled:
                self.model.release_slot_prefill_trace_cache()
            if self.model.split_trace is not None:
                self.model.split_trace.release()
            self._decode_trace.release()
            raise
        report["seconds"] = time.perf_counter() - t0
        self.warm_up_report = report
        return report

    def _config_extra(self):
        """The generator's own settings in the active-configuration line: its row split, as the server's."""
        return {"row_split": row_split_mode(self.model, self.row_split), "split_min_tokens": self.split_min_tokens}

    def active_config(self):
        """The active configuration the generator runs and logs (run_config.active_config with its row split): what
        the bench stores with each result."""
        return with_extra(active_config(self.model, traced=self.trace), self._config_extra())

    def prefill_forward(self, prompts):
        """A new batch: prompts [batch, T] or a list of 1-D token ids (any lengths), one per user -> last-token logits
        [batch, vocab]. Earlier users end; the batch's users take the slots user_slots(batch)."""
        model = self.model
        if self.trace and self.warm_up_report is None:
            self.warm_up()
        log_active_config(model, traced=self.trace, extra=self._config_extra())  # logged again only when it changes
        prompts = [torch.as_tensor(p, dtype=torch.long).flatten() for p in prompts]
        model.slots.live[:] = False
        self.slots = user_slots(len(prompts), model.rows, model.cols)
        for s in self.slots:  # new requests: their sampling generators and device seed bases restart
            self.sampler.start(s)
            if model.device_sampler is not None:
                model.device_sampler.start(divmod(s, model.cols))
        # Earlier users have ended, so no other user is live: a single long prompt takes the row split, as on the server.
        lengths = [p.numel() for p in prompts]
        if takes_row_split(model, lengths, False, self.row_split, self.split_min_tokens):
            (slot,) = self.slots
            logits = {slot: model.prefill_slot_split(slot, prompts[0])}
            self.last_prefill_path = "row split"
        else:
            logits = model.prefill_slots(dict(zip(self.slots, prompts)))
            self.last_prefill_path = "slots"
        return torch.stack([logits[s] for s in self.slots])

    def decode_forward(self, tokens, active=None, greedy=False, sampling=None):
        """tokens [batch] (each user's next token) -> logits [batch, vocab]. active: optional bool [batch], the users
        that take the step (default all); the others keep their position and get unused logits. greedy: the greedy
        next tokens [batch] instead, picked on device (the logits are not read back). sampling: a UserParams every
        user samples with -> the sampled next tokens [batch], as the vLLM wrapper samples them (tt/sampling.py
        sample_step: drawn on device with the model's device_sampling, else on the host from the candidates); a traced
        step's step_times gets its sampling time (sample_ms)."""
        model = self.model
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        assert tokens.numel() == len(self.slots), f"{tokens.numel()} tokens for {len(self.slots)} users"
        active = torch.ones(len(self.slots), dtype=torch.bool) if active is None else torch.as_tensor(active)
        grid_tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        grid_active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        for i, s in enumerate(self.slots):
            rc = divmod(s, model.cols)
            grid_tokens[rc] = tokens[i]
            grid_active[rc] = bool(active[i])
        if self.trace and self._decode_trace is None:
            self._decode_trace = SlotDecodeTrace(model)
        if sampling is not None:
            out = self._sampled(grid_tokens, grid_active, sampling)
        elif self.trace:
            out = self._decode_trace.decode(grid_tokens, grid_active, greedy=greedy)
        else:
            out = model.decode_slots(grid_tokens, grid_active, greedy=greedy)
        return torch.stack([out[divmod(s, model.cols)] for s in self.slots])

    def _sampled(self, grid_tokens, grid_active, params):
        """One sampled decode step of the grid -> tokens [rows, cols] (inactive users: 0)."""
        model, trace = self.model, self._decode_trace if self.trace else None
        if trace is not None:
            outputs = trace.decode_outputs(grid_tokens, grid_active)
        else:
            outputs = model.decode_slots_outputs(grid_tokens, grid_active)
        cols = model.cols
        requests = {divmod(s, cols): SlotRequest(s, params) for s in self.slots if grid_active[divmod(s, cols)]}
        t0 = time.perf_counter()
        try:
            picked, _ = sample_step(outputs, requests, self.sampler, on_device=model.device_sampling)
        finally:
            outputs.close()
        if trace is not None:
            times = trace.step_times[-1]
            times["sample_ms"] = 1e3 * (time.perf_counter() - t0)  # read-back + host sampling, or the device draw
            times["step_ms"] += times["sample_ms"]
        out = torch.zeros(model.rows, cols, dtype=torch.long)
        for chip, token in picked.items():
            out[chip] = token
        return out

    def _spec_ks(self):
        ks = self.spec_tokens if isinstance(self.spec_tokens, (list, tuple)) else (self.spec_tokens,)
        return [int(k) for k in ks if k]

    def release_trace(self):
        """Free the captured decode and verify traces (they are kept across batches otherwise)."""
        for trace in self._verify_traces.values():
            trace.release()
        self._verify_traces = {}
        if self._decode_trace is not None:
            self._decode_trace.release()
            self._decode_trace = None

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens, stop_at_eos=True):
        """Greedy decoding: prompts (see prefill_forward) -> Generation with ids [batch, n], n <= max_new_tokens.

        A user that reaches an EOS stops taking decode steps (its later ids are that EOS); with stop_at_eos, generation
        stops as soon as every user has reached one of self.eos_token_ids."""
        assert max_new_tokens >= 1, f"max_new_tokens={max_new_tokens}"
        eos = torch.tensor(self.eos_token_ids, dtype=torch.long)
        t0 = time.perf_counter()
        logits = self.prefill_forward(prompts)
        prefill_s = time.perf_counter() - t0
        out = []
        end = torch.full((logits.shape[0],), -1, dtype=torch.long)  # the EOS each user ended with, -1 while running
        t0 = time.perf_counter()
        next_tokens = logits.argmax(dim=-1)
        while True:
            out.append(torch.where(end >= 0, end, next_tokens))
            end = torch.where((end < 0) & torch.isin(next_tokens, eos), next_tokens, end)
            if len(out) == max_new_tokens or (stop_at_eos and bool((end >= 0).all())):
                break
            next_tokens = self.decode_forward(next_tokens, active=end < 0, greedy=True)  # picked on device
        decode_s = time.perf_counter() - t0
        return Generation(torch.stack(out, dim=1), (end >= 0).tolist(), prefill_s, decode_s, len(out) - 1)

    def coupled(self, params):
        """Whether sampled steps of these params (a list of UserParams) are Gumbel-coupled (tt/gumbel_coupling.py): the
        model's spec_gumbel and every sampled request served by the device draw."""
        return (
            getattr(self.model, "spec_gumbel", False)
            and coupled_requests({(0, i): p for i, p in enumerate(params)}) is not None
        )

    def _first_tokens(self, prefill_logits, prompts, params):
        """Each user's first token from its prefill logits [batch, vocab]: the argmax, or a sampled user's draw. With
        coupled params the draw is the coupled one at the token's index (the prompt length; gumbel_coupling.first_token,
        the chip's request base), so a speculative and a plain sampled generation of a seeded request start alike and
        stay alike (the coupled noise of every later index); otherwise the host sampler's, as a plain sampled request
        draws it."""
        first = prefill_logits.argmax(dim=-1)
        if params is None:
            return first
        coupled = self.coupled(params)
        for i, (s, p) in enumerate(zip(self.slots, params)):
            if p.greedy:
                continue
            if coupled:
                chip = divmod(s, self.model.cols)
                first[i] = first_token(self.model.noise_bases, chip, p, prefill_logits[i], len(prompts[i]))
            else:
                first[i] = self.sampler.from_logits(s, p, prefill_logits[i])[0]
        return first

    @torch.no_grad()
    def generate_sampled(self, prompts, max_new_tokens, sampling):
        """Plain (non-speculative) sampled decoding with one UserParams for every user: prompts (see prefill_forward) ->
        Generation (stop_at_eos off: max_new_tokens each). The first token as generate_speculative draws it
        (_first_tokens), then one decode_forward(sampling=...) per token. With the model's device_sampling (the
        token-keyed draw, device_sampling.DEFAULT_DRAW) and coupled params this is the reference a Gumbel-coupled
        speculative generation of the same seeded requests equals token for token (tt/gumbel_coupling.py); with host
        sampling it is only distributed alike."""
        assert max_new_tokens >= 1, f"max_new_tokens={max_new_tokens}"
        t0 = time.perf_counter()
        prompts = [torch.as_tensor(p, dtype=torch.long).flatten() for p in prompts]
        logits = self.prefill_forward(prompts)
        prefill_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        tokens = self._first_tokens(logits, prompts, [sampling] * len(prompts))
        out = [tokens]
        while len(out) < max_new_tokens:
            tokens = self.decode_forward(tokens, sampling=sampling)
            out.append(tokens)
        decode_s = time.perf_counter() - t0
        return Generation(torch.stack(out, dim=1), [False] * len(prompts), prefill_s, decode_s, len(out) - 1)

    def join_slot(self, busy):
        """The slot a joining request takes: the first slot in user_slots order (rows first, as vLLM's lanes fill, so
        up to 8 users share column 0) that is not in busy (the slots of running users); None when every slot is."""
        model = self.model
        for s in user_slots(model.rows * model.cols, model.rows, model.cols):
            if s not in busy:
                return s
        return None

    def prefill_join(self, slot, prompt):
        """A new request into a free slot while every other slot keeps its state, so the users already decoding go on
        after it (Qwen38FlashNextModel.prefill_slots of this slot alone; never the row split, other users are live)
        -> its last-token logits [vocab]. Its samplers restart, as prefill_forward's."""
        model = self.model
        prompt = torch.as_tensor(prompt, dtype=torch.long).flatten()
        self.sampler.start(slot)
        if getattr(model, "device_sampler", None) is not None:
            model.device_sampler.start(divmod(slot, model.cols))
        return model.prefill_slots({slot: prompt})[slot]

    @torch.no_grad()
    def generate_speculative(
        self,
        prompts,
        max_new_tokens,
        k=None,
        stop_at_eos=True,
        one_pass=True,
        drafter="lookup",
        policy=None,
        joins=None,
        sampling=None,
    ):
        """Greedy speculative decoding, k drafts per user per verify step: generate()'s tokens in fewer steps when
        drafts are accepted. one_pass: every user's k + 1 inputs in one pass through the layers (tt/spec_verify.py
        OnePassVerifier; traced with self.trace: tt/spec_trace.py, which needs spec_tokens = k before the warm-up);
        False: the reference verify step (k + 1 plain decode steps and a rollback, eager), exactly generate()'s
        tokens. drafter: "lookup" (prompt lookup, tt/speculative.py) or "mtp" (the model's MTP head, load_mtp before the
        warm-up, one-pass: its first draft for the next step comes out of each verify step, drafts 2..k from the head's
        chain, tt/mtp.py MtpChain). policy: a step-width policy (tt/spec_policy.py SpecPolicy / KByLive) that picks each
        step's k among policy.widths (each needs its verify traces: every width in spec_tokens before the warm-up);
        k then defaults to the widest. sampling: None (greedy), a tt/sampling.py UserParams every user samples with, or
        one per user (item 6, sampled verify: the first token is drawn from the prefill logits, each verify step's
        tokens by point-mass rejection sampling of the drafts on the verify rows' candidates, tt/spec_sampling.py
        sample_verify_targets: distributed as decode_forward(sampling=...)'s tokens; one-pass only, traced it needs
        spec_sampled before the warm-up; with the model's spec_gumbel, the default, the sampled steps are Gumbel-coupled
        instead, tt/gumbel_coupling.py: the first token and every step's tokens equal generate_sampled's of the same
        seeded requests). Greedy users (temperature 0) take the greedy step's tokens bit for bit; a step
        where every user is greedy replays the greedy traces. Not with joins (a join's sampling is not wired here; the
        serving path, tt/spec_serving.py, takes per-request params).

        joins: requests that join the running generation, [(step, prompt)] in arrival order (continuous batching; the
        upstream "join as a 0-draft row"). Each is prefilled into a free slot (join_slot: no running user there, a
        finished user's included) by prefill_join, which leaves every other slot's state alone, at the first step
        boundary at or after verify step `step` (0: before the first) with a free slot, or at once when nobody is
        running. From the next verify step on it is a row of the same step like any other: with prompt lookup its
        drafts come from its prompt; with MTP drafts its first step carries one draft, the head's first draft
        (mtp_first_draft for its slot alone, which also completes the head's KV at its last prompt position), then
        its chain from each verify step. A join whose drafter has nothing takes input 0 only (a 0-draft row). The
        joined users' tokens follow the batch's in the result (row len(prompts) + j); last_spec_stats["joins"] lists
        each join's user, slot, step and prefill seconds (inside decode_s, as on a server).
        -> Generation (decode_steps: verify steps)."""
        assert max_new_tokens >= 1, f"max_new_tokens={max_new_tokens}"
        if policy is not None:
            k = policy.max_width if k is None else k
            assert policy.max_width <= k, f"policy widths {policy.widths} beyond k={k}"
            assert 0 not in policy.widths, "width 0 (a plain step inside the loop) is not wired yet"
        assert k is not None and k >= 1, f"k={k}"
        widths = [k] if policy is None else list(policy.widths)
        assert drafter in ("lookup", "mtp"), f"drafter {drafter!r}"
        mtp = drafter == "mtp"
        if mtp:
            assert self.model.mtp is not None, "drafter='mtp' needs the MTP head (model.load_mtp)"
            assert one_pass, "MTP drafts: one-pass verify steps (traced or eager)"
        if self.trace:
            assert one_pass, "the reference verify step runs eager only"
            missing = [w for w in widths if w not in self._spec_ks()]
            assert not missing, f"traced verify steps of k={missing}: put them in spec_tokens before the warm-up"
        model = self.model
        eos = set(self.eos_token_ids)
        prompts = [torch.as_tensor(p, dtype=torch.long).flatten() for p in prompts]
        pending = [(int(step), torch.as_tensor(p, dtype=torch.long).flatten()) for step, p in (joins or [])]
        assert all(step >= 0 for step, _ in pending), "a join's step is >= 0"
        params = None
        if sampling is not None:
            params = list(sampling) if isinstance(sampling, (list, tuple)) else [sampling] * len(prompts)
            assert len(params) == len(prompts), f"{len(params)} sampling params for {len(prompts)} users"
            assert not pending, "sampled speculative decoding with joins is not wired (generate_speculative)"
            assert one_pass, "sampled verify steps: one-pass (the reference step is greedy only)"
            if self.trace and any(not p.greedy for p in params):
                assert self.spec_sampled, "traced sampled verify steps: set spec_sampled before the warm-up"
        t0 = time.perf_counter()
        prefill_logits = self.prefill_forward(prompts)
        first = self._first_tokens(prefill_logits, prompts, params)
        prefill_s = time.perf_counter() - t0
        assert (
            not mtp or self.last_prefill_path == "slots"
        ), "MTP drafts: the row-split prefill keeps no last prompt residual (no first draft)"
        n = len(prompts)
        out = [[int(t)] for t in first]
        done = [int(t) in eos and stop_at_eos or max_new_tokens == 1 for t in first]
        batch = SpeculativeBatch(n, k)
        batch.start([p.tolist() for p in prompts], first.tolist())
        # Per user: its slot; per slot: the user that holds it now (a finished user's slot can take a join).
        user_slot = list(self.slots)
        holder = {s: i for i, s in enumerate(user_slot)}
        if self.trace:
            verifiers = {w: self._verify_traces[w] for w in widths}  # the warm-up (in prefill_forward) captured them
        else:  # before the first MTP draft: they prepare the chains the drafts write their residuals into
            verifiers = {w: (OnePassVerifier if one_pass else ReferenceVerifier)(model, w) for w in widths}
        if policy is not None:
            policy.start(n)
            if mtp and any(w >= 2 for w in widths):
                # The MTP chain of a width-1 step does not exist (no rows to chain from): after a width-1 step only one
                # draft per user could be made, so the loop could not widen again. Keep MTP steps at width >= 2.
                assert min(widths) >= 2, f"MTP drafts with a step policy: widths >= 2 (got {widths})"

        def held():
            """(user, (row, column)) of every user that holds its slot (a finished user whose slot took a join does
            not)."""
            return [(i, divmod(s, model.cols)) for i, s in enumerate(user_slot) if holder[s] == i]

        def running():
            return torch.tensor([not d for d in done])

        def tokens_left():
            return torch.tensor([max_new_tokens - len(row) for row in out])

        def context_room():
            """Per user: model.context_room at its slot (drafts that fit in its context; < 0: the context is full)."""
            room = model.context_room()
            return torch.tensor([int(room[divmod(user_slot[i], model.cols)]) for i in range(len(out))])

        def draft_limits():
            """Per user: the most drafts its next step may take: its tokens left - 1 (a step never verifies past
            max_new_tokens; the pass adds one token of its own), and the positions left in its context (a user at its
            last positions takes fewer drafts, down to a plain step)."""
            return torch.minimum(tokens_left() - 1, context_room().clamp(min=0))

        def next_width():
            if policy is None:
                return k
            return policy.choose(running(), limits=draft_limits())

        width = next_width()
        verifier = verifiers[width]

        def grid(values, dtype=torch.long):
            """Per user values [users] -> [rows, cols] at the slots of the users that hold them (zeros elsewhere)."""
            at_slots = torch.zeros(model.rows, model.cols, dtype=dtype)
            for i, rc in held():
                at_slots[rc] = values[i]
            return at_slots

        def set_mtp_drafts(firsts, kept, active, from_verify, source, depth):
            """Each active user's next drafts: draft 1 = firsts (grid), 2..depth chained on the chain of `source` (the
            verifier whose step made draft 1: its rows are the chain's input), at most its tokens left - 1 (as
            verify_inputs' limits)."""
            limits = draft_limits()
            drafts = firsts[..., None]
            if depth > 1:
                # depth only when it differs from the source's own k (a step policy changed the width).
                extra = {} if depth == getattr(source, "k", depth) else {"depth": depth}
                drafts = source.chain_drafts(
                    firsts, grid(kept), grid(active, torch.bool), grid(limits), from_verify, **extra
                )
            for i, rc in held():
                if active[i]:
                    batch.drafters[i].next = drafts[rc].tolist()

        for v in verifiers.values():  # a step policy picks the next width after the accept: no chain inside verify
            if hasattr(v, "defer_chain"):
                v.defer_chain = policy is None and mtp
        # Sampled users' draft 1 drawn from the MTP head's distribution, verified with the general rule (the model's
        # spec_sampled_drafts; tt/spec_sampling.py SampledDrafts). The first drafts (mtp_first_draft) stay argmaxes.
        sampled_drafts = None
        if params is not None and mtp and getattr(model, "spec_sampled_drafts", False):
            sampled_drafts = SampledDrafts()
        # Decode time from here: the first MTP drafts (the head's pair at the last prompt position, then its chain) are
        # work every request needs before its first verify step, so they count in its TPOT, not between the timers.
        t0 = time.perf_counter()
        if mtp:  # the first drafts: the MTP head's pair (last prompt residual, first output token)
            batch.drafters = [GivenDrafter() for _ in range(n)]
            live = running()
            first_drafts = model.mtp_first_draft(grid(first), grid(live, torch.bool))
            set_mtp_drafts(first_drafts, torch.ones(n, dtype=torch.long), live, False, verifier, width)
        steps = 0
        # Per user: verify steps it took and drafts it accepted (last_spec_stats); the batch steps until its slowest
        # user is done, so steps alone give the slowest user's rate, not the mean acceptance.
        active_steps, accepted = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
        offered = torch.zeros(n, dtype=torch.long)  # drafts each user verified
        # Over all users and steps, per draft depth j = 1..k: the verify steps that reached depth j (draft j offered and
        # drafts 1..j-1 accepted) and those that accepted draft j (depth_acceptance: the drafter's conditional rate).
        depth_reached, depth_hit = torch.zeros(k, dtype=torch.long), torch.zeros(k, dtype=torch.long)
        join_log = []

        def admit():
            """The joins due at this step boundary, each into a free slot (none free: it waits)."""
            nonlocal active_steps, accepted, offered
            while pending and (pending[0][0] <= steps or all(done)):
                busy = {s for i, s in enumerate(user_slot) if holder[s] == i and not done[i]}
                slot = self.join_slot(busy)
                if slot is None:
                    return
                _, prompt = pending.pop(0)
                tj = time.perf_counter()
                token = int(self.prefill_join(slot, prompt).argmax())
                u = len(out)
                user_slot.append(slot)
                holder[slot] = u
                out.append([token])
                done.append(token in eos and stop_at_eos or max_new_tokens == 1)
                drafter_u = GivenDrafter() if mtp else None
                batch.add_user(prompt.tolist(), token, drafter_u)
                if mtp and not done[u]:  # its slot alone: the head's pair at its last prompt position, draft 1
                    active = grid(torch.tensor([i == u for i in range(u + 1)]), torch.bool)
                    draft = model.mtp_first_draft(grid(torch.tensor([0] * u + [token])), active)
                    drafter_u.next = [int(draft[divmod(slot, model.cols)])]
                if policy is not None and hasattr(policy, "add_user"):
                    policy.add_user()
                active_steps = torch.cat([active_steps, torch.zeros(1, dtype=torch.long)])
                accepted = torch.cat([accepted, torch.zeros(1, dtype=torch.long)])
                offered = torch.cat([offered, torch.zeros(1, dtype=torch.long)])
                join_log.append({"user": u, "slot": slot, "step": steps, "prefill_s": time.perf_counter() - tj})

        admit()
        # No Python GC pauses inside the step loop (a collection can stall a step by ~1 ms); re-enabled after it, also
        # when it raises (else GC stays off for the whole process).
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            while not all(done):
                active = running()
                # A step never verifies past a user's max_new_tokens or its context: draft_limits.
                limits = draft_limits()
                inputs = batch.verify_inputs(limits=limits, width=width)  # [users, width + 1]
                takes = batch.input_activity(active)  # [users, width + 1]: input 0 and the user's real drafts
                grid_tokens = torch.zeros(model.rows, model.cols, width + 1, dtype=torch.long)
                grid_active = torch.zeros(model.rows, model.cols, width + 1, dtype=torch.bool)
                for i, rc in held():
                    grid_tokens[rc] = inputs[i]
                    grid_active[rc] = takes[i]
                step = {}  # greedy: verify() as before
                if getattr(verifier, "accept_on_device", False):  # the device accept's chain activity needs the limits
                    step["limits"] = grid(limits)
                if params is not None:  # the active users' requests; an all-greedy step keeps the greedy verify
                    requests = {rc: SlotRequest(user_slot[i], params[i]) for i, rc in held() if active[i]}
                    step["sampling"] = VerifySampling(requests, self.sampler)
                    if sampled_drafts is not None:  # the draft 1s drawn from the head last step, with their q
                        step["sampling"].drafts = sampled_drafts.take(grid_tokens, grid_active, requests)
                picks = verifier.verify(grid_tokens, grid_active, **step)
                target = torch.zeros(len(out), width + 1, dtype=torch.long)  # a user that gave up its slot is inactive
                for i, rc in held():
                    target[i] = picks[rc]
                result = batch.advance(target, active)
                kept = grid(result.kept)
                drawn_firsts = None  # the sampled users' draft 1 drawn from the head (spec_sampled_drafts)
                held_candidates = None
                if sampled_drafts is not None and "sampling" in step and step["sampling"].active:
                    read = getattr(verifier, "draft_candidates", None)
                    held_candidates = read() if read is not None else None
                if held_candidates is not None:  # before the commit, as SpecSteps.step
                    argmax = verifier.drafts.gather(-1, (kept - 1).clamp(min=0)[..., None])[..., 0]
                    everyone = torch.ones(model.rows, model.cols, dtype=torch.bool)  # requests: the active users
                    drawn_firsts = sampled_drafts.draw(
                        held_candidates.candidates(), argmax, kept, everyone, step["sampling"].requests, self.sampler
                    )
                verifier.commit(kept)
                active_steps += active.long()
                accepted += torch.where(active, result.accepted, 0)
                step_offered = torch.where(active, batch.draft_counts, 0)
                offered += step_offered
                reached, hit = depth_acceptance_counts(step_offered, torch.where(active, result.accepted, 0), k)
                depth_reached += reached
                depth_hit += hit
                if policy is not None:
                    policy.update(step_offered, result.accepted, active)
                steps += 1
                for i, emitted in enumerate(result.emitted):
                    for t in emitted:
                        if done[i]:
                            break
                        out[i].append(t)
                        done[i] = (stop_at_eos and t in eos) or len(out[i]) == max_new_tokens
                full = context_room() < 0  # its next input would sit at max_seq_len
                for i, _ in held():
                    done[i] = done[i] or bool(full[i])
                source, width = verifier, next_width() if not all(done) else width
                verifier = verifiers[width]
                if mtp:  # each user's next drafts: the head's draft after its last kept input, then its chain
                    firsts = drawn_firsts
                    if firsts is None:
                        firsts = source.drafts.gather(-1, (kept - 1).clamp(min=0)[..., None])[..., 0]
                    set_mtp_drafts(firsts, result.kept, active & ~torch.tensor(done), True, source, width)
                # Joins after the running users' next drafts exist: a join's prefill and first draft leave their state
                # alone (and its first-draft pass overwrites the chain residual, which their chains have read by now).
                admit()
            assert not pending, f"{len(pending)} joins never found a free slot"
        finally:
            if gc_was_enabled:
                gc.enable()
        decode_s = time.perf_counter() - t0
        model.settle_gdn_slots()  # the GDN prefix scan's states back into the live slot, for whatever runs next
        self.slots = [s for i, s in enumerate(user_slot) if holder[s] == i]  # each slot's last user, in user order
        rate = accepted.float() / offered.clamp(min=1).float()
        # Per user, not lockstep: the tokens a user got per verify step it took (its own rate; with continuous
        # batching a finished user's slot takes a new request, so the mean user's rate is the serving rate).
        tokens_per_step = (accepted + active_steps).float() / active_steps.clamp(min=1).float()
        self.last_spec_stats = {
            "active_steps": active_steps.tolist(),
            "accepted": accepted.tolist(),
            "acceptance_per_user": rate.tolist(),
            "acceptance_mean": float(accepted.sum()) / max(int(offered.sum()), 1),
            "acceptance_min": float(rate.min()),
            "tokens_per_step_per_user": tokens_per_step.tolist(),
            "tokens_per_step_mean": float(tokens_per_step.mean()),
            "tokens_per_step_min": float(tokens_per_step.min()),
            "joins": join_log,
            # Draft depth j = 1..k: P(draft j accepted | drafts 1..j-1 accepted), and how many steps reached depth j.
            "acceptance_by_depth": (depth_hit.float() / depth_reached.clamp(min=1).float()).tolist(),
            "depth_reached": depth_reached.tolist(),
        }
        if policy is not None:
            self.last_spec_stats["policy"] = policy.summary()
        if sampled_drafts is not None:  # draft 1s drawn from the head, and those verified with their q
            self.last_spec_stats["sampled_drafts"] = {"drawn": sampled_drafts.drawn, "used": sampled_drafts.used}
        finished = [bool(row) and row[-1] in eos for row in out]
        longest = max(len(row) for row in out)
        tokens = torch.stack(
            [torch.tensor(row + [row[-1]] * (longest - len(row)), dtype=torch.long) for row in out]
        )  # a user's ids after its EOS are that EOS, as in generate()
        return Generation(tokens, finished, prefill_s, decode_s, steps)
