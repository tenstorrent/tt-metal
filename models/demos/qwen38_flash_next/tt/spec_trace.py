# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced verify steps of greedy speculative decoding, one user per chip (tt/spec_verify.py has the steps).

As the plain decode (tt/slot_trace.py), one verify trace per QSA width: a step replays the trace of the width its
users' last inputs (positions p + k) need, a width that also serves its earlier inputs. Before a replay the step's
k + 1 input sets (Qwen38FlashNextModel.verify_inputs) are written from the host into the trace's fixed input row, one
packed write for all of them (tt/slots.py VerifyInputs).
The trace's state snapshots (the state after each input but the last) are its outputs, at fixed addresses. After the
host accepts, a commit trace of the same width selects every user's state from them (spec_verify.commit_device) with
the commit masks (fixed inputs, spec_verify.CommitMasks); a step where every user keeps all its inputs needs none.

With the MTP head loaded (Qwen38FlashNextModel.load_mtp), each width also has an MTP trace: the verify trace keeps
its final residual and unpacked inputs as outputs, the host writes the step's picks (token ids, token-major) into the
MTP trace's fixed id tensor, and the MTP trace runs the head on the same pass (mtp_verify_device): drafts holds its
drafts after a step. The commit trace is captured after it, so it rolls the head's state back too. The head's first
draft after a prefill (mtp_first_draft) runs eager: compile runs it once, so its programs exist before any capture.
With k >= 2 each width also has a chain trace (chained drafts 2..k, tt/mtp.py MtpChain): one depth of the head alone
on fixed decode inputs, replayed once per depth (chain_drafts; the depth is in its inputs: positions, tokens, the
select of its input residual), so one trace per width serves every depth.

Sampled verify steps (upstream spec-decoding item 6; SlotVerifyTrace(sampled=True)): each width also gets a sampled
variant captured on the same fixed inputs: a verify trace whose head keeps the greedy pair, each chip's candidates per
verify row and the ROW_MAJOR logits (Qwen38FlashNextModel._verify_sampled), its own MTP trace (the host writes the
step's targets as the head's tokens) and its own commit trace (on its own snapshots). A step replays it only when one
of its requests samples (verify(sampling=...)); the host draws the targets from the candidates
(tt/spec_sampling.py sample_verify_targets: point-mass rejection sampling of the drafts). All-greedy steps replay the
greedy traces as before. The chain trace is shared (it reads the chain rows both MTP traces write). With the model's
spec_sampled_drafts the sampled MTP trace also keeps the head's candidates of every verify row (mtp_candidates;
draft_candidates() reads them), from which the host draws a sampled user's next draft 1 (spec_sampling.SampledDrafts).

Gumbel-coupled sampled steps (TEN-146, tt/gumbel_coupling.py; the model's spec_gumbel, on by default): with it a
sampled SlotVerifyTrace captures the gumbel variant instead (entry[SAMPLED], kinds "gumbel ..."): a verify trace whose
head also keeps each chip's candidates and the ROW_MAJOR logits (_verify_sampled), draws every row's pick on device
(model.coupled_picks_device: argmax of the fp32-cut logits + Gumbel noise keyed by the request and the row's absolute
token index; greedy users keep their greedy id) and copies the picks (and the pass's input ids) into the tensors the
greedy entry's MTP and accept traces read; an MTP trace that draws the head's drafts the same way
(model.coupled_drafts_device) and copies them where the greedy accept reads them. So a sampled step is the greedy step:
replay the gumbel verify and MTP traces, then as the greedy step the accept trace and the deferred chain enqueued
before the one read (picks, coverage flags, drafts) on the read queue. The host writes only the rows' step keys
(CoupledRows.prepare), ahead: while the previous step's chain runs (_build_ahead). With k >= 2 the gumbel variant also
has a chain trace (kind "gumbel chain", on the greedy chain's inputs): each depth's drafts are the coupled draw of the
head (model.mtp_chain_device(coupled=...)), its keys at index p + kept + d from a key window the host writes with the
step's other keys (gumbel_coupling.chain_window: every index any kept reaches) and the user's kept - 1, which the
accept trace writes (model.accept_verify_device key_sel): no host data between the verify replay and the chain. A row
of a sampled user whose candidates fail the coverage check is re-drawn on the host from the kept logits
(gumbel_coupling.fix_uncovered) and that step accepts on the host (an accept and chain already enqueued are waited for
and dropped; the host commit writes the selection, the host runs the chain).

No program may compile once a trace exists (Qwen38FlashNextModel.ensure_warm). capture_all therefore compiles the
verify and commit steps of every width untraced first (compile: every slot inactive, so no state moves; it is still
saved and restored), then lets the plain decode trace, if any, compile and capture its widths
(SlotDecodeTrace.capture_all), and only then captures the verify and commit traces (capture). With verify steps of
several k, every one compiles before any captures (warm_up_all). A capture that fails releases what the call captured.
"""

import statistics
import time
from collections import deque

import torch
from loguru import logger

import ttnn
from models.demos.qwen38_flash_next.tt.gdn_slots import selection_after_commit
from models.demos.qwen38_flash_next.tt.gumbel_coupling import coupled_requests, fix_uncovered, read_coupled
from models.demos.qwen38_flash_next.tt.model import DraftCandidates, VerifySampledOutputs
from models.demos.qwen38_flash_next.tt.mtp import chain_activity, chain_depths
from models.demos.qwen38_flash_next.tt.slot_trace import trace_region_usage
from models.demos.qwen38_flash_next.tt.slots import (
    DECODE_CQ,
    READ_CQ,
    DecodeTokenIds,
    SlotDecodeInputs,
    VerifyInputs,
    has_command_queue,
)
from models.demos.qwen38_flash_next.tt.spec_verify import CommitMasks, commit_device, restore_contexts

# The key of a width's sampled variant in its entry (SlotVerifyTrace._capture_sampled), released with the entry.
SAMPLED = "sampled"
# The traces of a width, in the order SlotVerifyTrace.trace_bytes and the warm-up's log line list them.
TRACE_KINDS = (
    "verify",
    "mtp",
    "accept",
    "commit",
    "chain",
    "sampled verify",
    "sampled mtp",
    "sampled commit",
    "gumbel verify",
    "gumbel mtp",
    "gumbel commit",
    "gumbel chain",
)


class SlotVerifyTrace:
    """Verify steps of k drafts on captured traces: verify() then commit(), as spec_verify.OnePassVerifier."""

    def __init__(self, model, k, decode_trace=None, sampled=False):
        assert model.slots is not None, "a traced verify step needs slot_users=True"
        assert k >= 1, f"k={k}"
        self.model, self.k = model, k
        # Whether each width also captures the sampled variant (module docstring; fixed when the traces are compiled).
        self.sampled = sampled
        self.sampled_replays = 0  # verify steps that replayed the sampled variant
        self.last_sampled_reads = []  # what the last sampled step read back (VerifySampledOutputs.reads)
        self.decode_trace = decode_trace  # tt/slot_trace.py SlotDecodeTrace, captured by capture_all after compiling
        self.traces = {}  # QSA width -> {"verify", "commit": trace ids, "inputs", "outputs": (idx, val), "vpass"}
        self.masks = None  # CommitMasks, shared by every width's commit trace
        self.replays = {}  # QSA width -> verify steps replayed
        self.commits = 0  # commit traces replayed
        self.trace_bytes = {}  # QSA width -> {trace kind (TRACE_KINDS): bytes it takes in the trace region, per chip}
        self._region_mark = 0  # the trace region's bytes in use after the last capture of this object (_note_trace)
        self.step_times = deque(maxlen=4096)  # host view: {"inputs_ms", "verify_ms", "mtp_ms", "commit_ms"}
        self.mtp = model.mtp is not None  # MTP traces too (fixed when the traces are compiled)
        self.drafts = None  # the MTP head's drafts of the last step [rows, cols, k + 1] (draft j follows pick j)
        # Chained drafts 2..k (tt/mtp.py MtpChain), allocated before any capture: the traces read them where they are.
        self.chain = model.prepare_mtp_chain(k) if self.mtp else None
        # The chain fed on device (model.spec_device_feedback, fixed when the traces are captured): every width's chain
        # inputs share one token-ids tensor (a chain's depths may replay different widths' traces), which each depth's
        # trace overwrites with its drafts (DeviceChain).
        self.chain_on_device = self.chain is not None and model.spec_device_feedback
        # The picks and the MTP drafts merged on device (model.spec_device_feedback, fixed with the traces): the verify
        # trace copies its picks into the MTP trace's ids, so both replay back to back before one wait.
        self.picks_on_device = model.spec_device_feedback
        self.chain_token_ids = DecodeTokenIds() if self.chain_on_device else None
        self.device_chain = DeviceChain(self) if self.chain_on_device else None
        # The chain prologue (model.chain_prologue_device: every depth's pack, depth 2's residual), captured once with
        # the first chain traces and replayed before each chain's depths (model.chain_prologue, fixed with the traces).
        self.chain_prologue = self.chain_on_device and getattr(model, "chain_prologue", False)
        self.chain_prologue_trace = None
        self._pending = None
        self._compiled = {}  # QSA width -> its input sets, compiled but not captured yet
        model.prepare_gdn_scan(k)  # before any capture: the traces read the prefix slots where they are
        # The sampled variant as Gumbel-coupled greedy steps (module docstring; the model's spec_gumbel, fixed with the
        # traces): needs the picks merged on device (the accept and the MTP trace read them there).
        self.gumbel = sampled and getattr(model, "spec_gumbel", False) and self.picks_on_device
        self.coupled = model.coupled_rows(k + 1) if self.gumbel else None  # before any capture (persistent inputs)
        self.gumbel_replays = 0  # verify steps that replayed the gumbel variant
        self.last_coupled_fixed = []  # the last gumbel step's rows re-drawn on the host (coverage fallback)
        # Accept on device (model.spec_accept_on_device, tt/accept_device.py): an accept trace per width after the MTP
        # trace writes the GDN slot selection and the chain's select / state / first tokens, and verify() enqueues the
        # chain right after reading the picks, so the host's accept and the next inputs overlap the chain. Needs the
        # device feedback, the MTP head and the GDN prefix scan (no commit rollback: checked per width at capture).
        self.accept_on_device = (
            getattr(model, "spec_accept_on_device", False)
            and self.picks_on_device
            and self.mtp
            and getattr(model, "gdn_selection", None) is not None
        )
        self.defer_chain = True  # the generator turns it off for a step policy (its next width is chosen after accept)
        # Accept ahead of the read (model.spec_read_cq, run_config.SPEC_READ_CQ_ENV): the accept and the chain are
        # enqueued right behind the MTP replay, before the host reads the picks and drafts, which it then reads on
        # READ_CQ once an event says the MTP replay is done. On DECODE_CQ the read would wait for the chain as well, so
        # this needs a mesh with that second queue; without it (or the accept on device) the read comes first.
        self.read_cq = None
        if self.accept_on_device and getattr(model, "spec_read_cq", False):
            if has_command_queue(model.mesh, READ_CQ):
                self.read_cq = READ_CQ
            else:
                logger.warning(
                    f"speculative steps read their picks before the accept: the mesh has no command queue {READ_CQ} "
                    "(open it with run_config.command_queues())"
                )
        self._accepted = False  # the last verify step's accept ran on device (commit writes nothing)
        self._chain_pending = None  # (depths, enqueue time) of a chain verify() enqueued, until chain_drafts collects
        self._ahead = None  # (active, limits, next width) for the next step's position rows (_build_ahead)
        model.verify_traces.append(self)

    def width(self, active, positions=None):
        """The QSA width of a verify step from these positions (default now): its last inputs' (p + k), at most the
        last position (a user near the end of its context takes fewer inputs; the ones past it are not real)."""
        model = self.model
        start = model.slots.position if positions is None else positions
        last = (start + self.k).clamp(max=model.args.max_seq_len - 1)
        return model.decode_width(active, torch.where(active, last, start))

    def verify(self, tokens, active, limits=None, sampling=None):
        """As spec_verify.OnePassVerifier.verify (active: per slot or per input, model.verify_input_activity), on the
        trace of the step's QSA width -> picks int64 [rows, cols, k + 1]. limits int [rows, cols]: each user's tokens left
        - 1 before the step (the device accept's chain activity; accept_on_device). sampling: a VerifySampling, whose
        sampling steps replay the sampled variant and return its targets (spec_sampling.sample_verify_targets). A
        sampled step accepts on the host (the device accept is greedy): no accept trace, no deferred chain; its commit
        writes the GDN selection and chain_drafts runs the chain from the host, as a greedy step without defer_chain."""
        model, k = self.model, self.k
        assert self._pending is None, "verify: commit the previous step first"
        sampled_step = sampling is not None and sampling.active
        assert not sampled_step or self.sampled, "a sampled verify step needs SlotVerifyTrace(sampled=True)"
        coupled = None  # a gumbel step's sampled users {(row, col): UserParams}
        if sampled_step and getattr(self, "gumbel", False):
            coupled = coupled_requests(sampling.requests)
            assert coupled is not None, (
                "a sampled request the device draw does not serve (top_k off or > 32, penalties, logprobs): serve it "
                "with a plain step (qwen38_vllm.spec_plain_step_reason) or run with QWEN38_SPEC_GUMBEL=0"
            )
        self._draft_candidates = None  # a sampled step's (_verify_sampled)
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        inputs_taken = model.verify_input_activity(active, k + 1)
        active = inputs_taken[..., 0]
        assert not (active & ~model.slots.live).any(), "verify of a slot without a user"
        model.check_verify_positions(inputs_taken)
        start = model.slots.position.clone()
        width = self.width(active)
        if width not in self.traces:
            self.capture_all()
        entry = self.traces[width]
        t0 = time.perf_counter()
        extra = (
            {"limits": limits} if getattr(self, "accept_on_device", False) else {}
        )  # set 0's state row carries them (accept)
        contexts = model.verify_inputs(tokens, inputs_taken, entry["inputs"], width=width, **extra)
        t1 = time.perf_counter()
        used = entry[SAMPLED] if sampled_step else entry  # the traces this step replays (its commit's too)
        self._accepted = False  # set below only by a step whose accept trace runs
        ahead = False  # the accept and the chain enqueued before the read (greedy steps with the read queue)
        if coupled is not None:
            picks, t2, t3, ahead = self._verify_gumbel(entry, start, active, coupled, inputs_taken, tokens)
        elif sampled_step:
            picks, t2, t3 = self._verify_sampled(used, tokens, inputs_taken, sampling)
        elif self.picks_on_device:  # the verify trace wrote its picks into mtp_ids: the head follows without the host
            ttnn.execute_trace(model.mesh, entry["verify"], cq_id=DECODE_CQ, blocking=False)
            if self.mtp:
                ttnn.execute_trace(model.mesh, entry["mtp"], cq_id=DECODE_CQ, blocking=False)
            self._accepted = (
                getattr(self, "accept_on_device", False) and self.defer_chain and entry.get("accept") is not None
            )
            read_cq = getattr(self, "read_cq", None)  # (test fakes of the trace have none)
            # The chain's depths and trace widths, planned once per step: the ahead check and the enqueue both use it.
            plan = self._chain_plan(start, active) if self._accepted and self.chain is not None else []
            ahead = self._accepted and read_cq is not None and self._chain_traced(plan)
            if ahead:  # the accept and the chain queue behind the MTP replay now; the read waits for the MTP only
                # Buffers: the read below takes the stacked picks and drafts (mtp_outputs[3], the concat the MTP
                # trace writes, _capture_one). The accept trace reads the ids it was copied from (outputs[2],
                # mtp_outputs[2]) and writes the GDN selection, the chain's state and its first tokens; the chain
                # depths write their own inputs and outputs. Neither writes mtp_outputs[3]: its only writer is the
                # next step's MTP replay, which queues behind the next verify replay, enqueued only after this read
                # returns. Every trace's tensors stay held in their entry from capture to release, so no other
                # allocation reuses that storage while READ_CQ reads it. test_spec_accept_ahead checks the order.
                mtp_done = ttnn.record_event(model.mesh, DECODE_CQ)
                self._start_accept(entry, plan)
                ttnn.wait_for_event(read_cq, mtp_done)
            else:
                ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
            on_queue = {"cq_id": read_cq} if ahead else {}
            if self.mtp:  # the picks and the drafts in one read (the MTP trace stacks their ids)
                picks, self.drafts = model.verify_picks_and_drafts_from_ids(entry["mtp_outputs"][3], **on_queue)
            else:
                picks = model.verify_picks_from_ids(entry["outputs"][2])
            t2 = t3 = time.perf_counter()  # one wait for both: verify_ms holds the MTP pass too, mtp_ms is 0
            if (
                self._accepted and not ahead
            ):  # the accept and the chain follow the read; the host accepts while they run
                self._start_accept(entry, plan)
        else:
            ttnn.execute_trace(model.mesh, entry["verify"], cq_id=DECODE_CQ, blocking=False)
            picks, t2, t3 = self._verify_picks_host(entry)
        model.slots.position[active] += k + 1
        self.replays[width] = self.replays.get(width, 0) + 1
        self.step_times.append(
            {
                "inputs_ms": 1e3 * (t1 - t0),
                "verify_ms": 1e3 * (t2 - t1),
                "mtp_ms": 1e3 * (t3 - t2),
                "commit_ms": 0.0,
                "accept_ahead": float(ahead),  # the accept and the chain were enqueued before the read
                "sampled": sampled_step,
                "gumbel": coupled is not None,
                **(self._gumbel_times if coupled is not None else {}),
                **getattr(entry["inputs"], "last_times", {}),
            }
        )
        self._pending = (used, start, active, contexts)
        return picks

    def _start_accept(self, entry, plan, coupled=False):
        """The accept trace and, with k >= 2, the chain of `plan` (_chain_plan; _enqueue_chain; coupled: a gumbel step's,
        on the gumbel chain trace), on DECODE_CQ, without host data."""
        ttnn.execute_trace(self.model.mesh, entry["accept"], cq_id=DECODE_CQ, blocking=False)
        if self.chain is not None:
            self._enqueue_chain(plan, coupled=coupled)

    def _chain_plan(self, start, active):
        """The chain depths of the step after a verify from `start`, each with the QSA width of its trace: the width of
        the furthest position it could run at (every draft kept); a wider width serves the nearer positions, as a
        verify trace's width serves its earlier inputs -> [(depth, width)]."""
        model, k = self.model, self.k
        top = model.args.max_seq_len - 1
        plan = []
        for d in chain_depths(k):
            positions = torch.where(active, (start + k + 1 + d - 2).clamp(max=top), start)
            plan.append((d, model.decode_width(active, positions)))
        return plan

    def _chain_traced(self, plan):
        """Whether every chain depth of `plan` (_chain_plan) has its trace: the accept goes ahead of the read only then
        (a capture behind replays still in flight is not allowed: _enqueue_chain would capture)."""
        return self.chain is None or all(w in self.traces for _, w in plan)

    def _verify_gumbel(self, entry, start, active, requests, takes, tokens):
        """A Gumbel-coupled sampled step (module docstring) on the width's gumbel variant: the rows' step keys (and
        changed parameters, and the chain's key window) written unless written ahead (_build_ahead), the gumbel verify
        and MTP replays, then as a greedy step: with the read queue, the greedy accept trace and the gumbel chain
        enqueued before the read (the accept writes each user's kept - 1 where the chain's draws pick their keys, so
        the chain needs nothing from the read), one read (picks, coverage flags, drafts) on the read queue; else one
        wait and read, then the accept and the chain. A flagged row of a sampled user is re-drawn on the host from the
        full logits (fix_uncovered); its step accepts on the host: an accept and chain already enqueued on the device
        picks are waited for and dropped (the host commit writes the selection, the host runs the chain) -> (picks,
        time after the read, the same time, whether the accept and the chain went ahead of the read)."""
        model, sub = self.model, entry[SAMPLED]
        t0 = time.perf_counter()
        self.coupled.prepare(requests, start)
        self._coupled_requests = requests  # what _build_ahead prepares for the next step
        t_prepared = time.perf_counter()
        ttnn.execute_trace(model.mesh, sub["verify"], cq_id=DECODE_CQ, blocking=False)
        if self.mtp:
            ttnn.execute_trace(model.mesh, sub["mtp"], cq_id=DECODE_CQ, blocking=False)
        t_enqueued = time.perf_counter()
        accept_ok = getattr(self, "accept_on_device", False) and self.defer_chain and entry.get("accept") is not None
        read_cq = getattr(self, "read_cq", None)
        plan = self._chain_plan(start, active) if accept_ok and self.chain is not None else []
        ahead = accept_ok and read_cq is not None and self._chain_traced(plan)
        if ahead:  # as the greedy step: the read waits for the MTP replay only (buffers: verify()'s comment)
            mtp_done = ttnn.record_event(model.mesh, DECODE_CQ)
            self._start_accept(entry, plan, coupled=True)
            ttnn.wait_for_event(read_cq, mtp_done)
        else:
            ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
        t_waited = time.perf_counter()
        reads = read_coupled(model, sub["readback"], self.k + 1, cq_id=read_cq if ahead else None)
        t_read = time.perf_counter()
        picks, fixed = fix_uncovered(model, self.coupled, reads, requests, takes, start, sub["outputs"][4])
        self.drafts = reads.drafts if self.mtp else None
        self.gumbel_replays += 1
        self.last_coupled_fixed = fixed
        self.coupled_redraw_rows = getattr(self, "coupled_redraw_rows", 0) + len(fixed)
        self.coupled_redraw_steps = getattr(self, "coupled_redraw_steps", 0) + bool(fixed)
        if ahead and fixed:  # the device accepted the device picks: wait for that accept and chain, drop them
            ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
            self._chain_pending = None
            if self.chain_token_ids is not None:
                self.chain_token_ids.invalidate()
            self._accepted = False
        elif ahead:
            self._accepted = True
        else:  # a re-drawn row changes a pick the device accept would read: that step accepts on the host instead
            self._accepted = accept_ok and not fixed
            if self._accepted:  # the copies put the picks and drafts where the greedy accept trace reads them
                self._start_accept(entry, plan, coupled=True)
        t2 = time.perf_counter()
        # Where a coupled step's verify time goes (step_times): the host writes of the rows' keys and parameters, the
        # replays' enqueue, the wait for the device (with the read queue: for the MTP replay only), the read, the
        # coverage fallback (full logits read + host draws).
        self._gumbel_times = {
            "gumbel_prepare_ms": 1e3 * (t_prepared - t0),
            "gumbel_enqueue_ms": 1e3 * (t_enqueued - t_prepared),
            "gumbel_wait_ms": 1e3 * (t_waited - t_enqueued),
            "gumbel_read_ms": 1e3 * (t_read - t_waited),
            "gumbel_fix_ms": 1e3 * (t2 - t_read),
            "gumbel_redraw_rows": float(len(fixed)),
        }
        return picks, t2, t2, ahead and not fixed

    def _verify_sampled(self, sub, tokens, takes, sampling):
        """A sampled step on the width's sampled variant (sub): replay, wait, the host draws the targets from the read
        candidates (VerifySampledOutputs, sample_verify_targets), then the MTP head on them (the host writes them as its
        ids) -> (targets, time after the targets, time after the drafts). With picks_on_device the variant merges the
        greedy picks and the MTP drafts on device (_capture_sampled), so a greedy user's picks and the drafts are read
        as ids (one small read each, from one chip per row) instead of each chip's (index, value) pair merged here."""
        model = self.model
        ttnn.execute_trace(model.mesh, sub["verify"], cq_id=DECODE_CQ, blocking=False)
        ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
        outputs = VerifySampledOutputs(model, *sub["outputs"])
        targets = sampling.targets(outputs, tokens, takes)
        self.sampled_replays += 1
        self.last_sampled_reads = list(outputs.reads)
        t2 = time.perf_counter()
        if self.mtp:  # the head on the same pass, the targets as its tokens (row a: the emitted token)
            ids = targets.permute(0, 2, 1).reshape(model.rows, -1)  # token-major, as the pass's rows
            ttnn.copy_host_to_device_tensor(model._token_ids(ids, on_device=False), sub["mtp_ids"], cq_id=DECODE_CQ)
            ttnn.execute_trace(model.mesh, sub["mtp"], cq_id=DECODE_CQ, blocking=False)
            ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
            mtp_outputs = sub["mtp_outputs"]
            if len(mtp_outputs) > 2:  # merged on device (picks_on_device): one read of the ids, no host merge
                self.drafts = model.verify_picks_from_ids(mtp_outputs[2])
            else:
                self.drafts = model.verify_picks(*mtp_outputs)
            if sub.get("mtp_candidates") is not None:  # read on demand (draft_candidates), before the next replay
                self._draft_candidates = DraftCandidates(model, sub["mtp_candidates"])
        return targets, t2, time.perf_counter()

    def draft_candidates(self):
        """The MTP head's candidates of the last step's verify rows (tt/model.py DraftCandidates, read on first use)
        when it was a sampled step on a variant captured with spec_sampled_drafts, else None."""
        return getattr(self, "_draft_candidates", None)

    def _verify_picks_host(self, entry):
        """Without device feedback: wait, read the candidates, merge on the host, write the picks as the MTP head's
        ids, replay it, wait, read and merge its drafts -> (picks, time after the picks, time after the drafts)."""
        model = self.model
        ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
        picks = model.verify_picks(*entry["outputs"])
        t2 = time.perf_counter()
        if self.mtp:  # the head on the same pass, the picks as its tokens
            tokens = picks.permute(0, 2, 1).reshape(model.rows, -1)  # token-major, as the pass's rows
            ttnn.copy_host_to_device_tensor(
                model._token_ids(tokens, on_device=False), entry["mtp_ids"], cq_id=DECODE_CQ
            )
            ttnn.execute_trace(model.mesh, entry["mtp"], cq_id=DECODE_CQ, blocking=False)
            ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
            self.drafts = model.verify_picks(*entry["mtp_outputs"])
        return picks, t2, time.perf_counter()

    def commit(self, kept):
        """As spec_verify.OnePassVerifier.commit: the commit trace of the step's width, when a user drops inputs."""
        model, k = self.model, self.k
        assert self._pending is not None, "commit without a verify step"
        used, start, active, contexts = self._pending  # used: the replayed traces' entry (greedy or sampled)
        self._pending = None
        kept = torch.where(active, torch.as_tensor(kept, dtype=torch.long), k + 1)
        assert bool(((kept >= 1) & (kept <= k + 1)).all()), f"kept {kept.tolist()} outside 1..{k + 1}"
        t0 = time.perf_counter()
        if getattr(self, "_accepted", False):  # the accept trace wrote the selection: the host keeps its record only
            assert not used.get("rollback", True), "accept on device with a commit rollback"
            model.gdn_selection.values = selection_after_commit(kept, active)
        else:
            # Every step with the GDN prefix scan: each user's slot (a small write, queued behind the verify replay).
            model.select_gdn_slots(kept, active)
        t1 = time.perf_counter()
        if bool((kept <= k).any()):
            if used.get("rollback", True):
                self.masks.write(kept)
                # Not waited for: the next step's input writes queue behind it on DECODE_CQ (in order), so the host
                # builds them while the commit runs; the next verify waits for its own replay.
                ttnn.execute_trace(model.mesh, used["commit"], cq_id=DECODE_CQ, blocking=False)
                self.commits += 1
            restore_contexts(model, contexts, kept, k)
        model.slots.position[active] = start[active] + kept[active]
        if self.step_times:
            self.step_times[-1]["commit_ms"] = 1e3 * (time.perf_counter() - t0)
            self.step_times[-1]["select_ms"] = 1e3 * (t1 - t0)

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        """As spec_verify.OnePassVerifier.chain_drafts, each depth a replay of the chain trace of its QSA width. After
        a step whose accept ran on device the chain is already enqueued (verify): collect it. Either way the next
        step's position rows are built while the chain runs (_build_ahead, just before its wait)."""
        self._ahead = (active, limits, self.k if depth is None else depth)
        if getattr(self, "_chain_pending", None) is not None:
            assert from_verify and depth in (None, self.k), "a chain enqueued by verify serves its own width only"
            return self._collect_chain(first, active, limits)
        return self.model.mtp_chain_drafts(
            first,
            kept,
            active,
            limits,
            self.k,
            from_verify,
            depth_runner=self._chain_depth_traced,
            depth=depth,
            deferred=self.device_chain,
        )

    def _enqueue_chain(self, plan, coupled=False):
        """Right after the accept trace: the head's block-sum settle and save, every chain depth's replay (each on the
        trace of its `plan` width, _chain_plan), the restore, all on DECODE_CQ with no host data (the accept trace wrote
        the select, the state, the first tokens and, for a coupled chain, each user's block of the key window).
        coupled (a Gumbel-coupled step): each depth replays the width's gumbel chain trace, its keys from the window
        the step's prepare wrote (CoupledRows.prepare; each replay rotates it: CoupledRows.chain_replayed)."""
        model, chain = self.model, self.chain
        t0 = time.perf_counter()
        model.settle_mtp_block_sum()
        chain.save_block_sum()
        self.replay_chain_prologue()  # the accept wrote the chain state and the select
        self.chain_token_ids.replayed()  # the accept wrote the first tokens; each depth writes its drafts
        depths = [d for d, _ in plan]
        coupled = coupled and self._couples_chain()
        for d, width in plan:
            if width not in self.traces:
                self.capture_all()
            replayed = self.traces[width][SAMPLED] if coupled else self.traces[width]
            ttnn.execute_trace(model.mesh, replayed["chain"], cq_id=DECODE_CQ, blocking=False)
            self.chain_token_ids.replayed()
        if coupled:
            self.coupled.chain_replayed()
        chain.restore_block_sum()
        self._chain_pending = (depths, t0, time.perf_counter())

    def replay_chain_prologue(self):
        """With chain_prologue: the prologue's replay on DECODE_CQ (after the writes of the chain state and the select,
        before the first depth); nothing without it."""
        if self.chain_prologue:
            assert self.chain_prologue_trace is not None, "the chain prologue was not captured"
            ttnn.execute_trace(self.model.mesh, self.chain_prologue_trace, cq_id=DECODE_CQ, blocking=False)

    def _collect_chain(self, first, active, limits):
        """The chain verify() enqueued: one wait, one read of every depth's drafts -> drafts int64 [rows, cols, k] as
        mtp_chain_drafts assembles them (the host's chain activity picks which device drafts count)."""
        model = self.model
        depths, t0, t_enqueued = self._chain_pending
        self._chain_pending = None
        t1 = time.perf_counter()
        self._build_ahead()  # the next step's position rows while the chain runs
        t2 = time.perf_counter()
        ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
        outs = model.chain_drafts_host(len(depths))
        if self.step_times:
            # chain_enqueue_ms: the host enqueueing the chain only. chain_ahead_ms: from the end of that enqueue to
            # the collect, while the chain already runs: the host's accept and, when the chain went ahead of the read
            # (accept_ahead), the wait for the picks too, which verify_ms also holds; it is overlap, not a cost to add
            # to the step. chain_wait_read_ms: the wait + read after the ahead build.
            self.step_times[-1]["chain_enqueue_ms"] = 1e3 * (t_enqueued - t0)
            self.step_times[-1]["chain_ahead_ms"] = 1e3 * (t1 - t_enqueued)
            self.step_times[-1]["chain_wait_read_ms"] = 1e3 * (time.perf_counter() - t2)
        first = torch.as_tensor(first, dtype=torch.long)
        takes = chain_activity(torch.as_tensor(active, dtype=torch.bool), limits, self.k)
        drafts = first[..., None].repeat(1, 1, self.k)
        for d, out in zip(depths, outs):
            drafts[..., d - 1] = torch.where(takes[d - 2], out, drafts[..., d - 2])
        return drafts

    def _build_ahead(self):
        """With the chain enqueued and before waiting for it: the next verify step's position rows
        (model.verify_positions_ahead), from the users chain_drafts got (active after this step, their limits) and
        the next step's width (its drafts: the chain's depth). Each user takes input 0 and min(width, limit) drafts, as
        SpeculativeBatch.verify_inputs / input_activity give them with the chain's drafts; a step that differs (a
        join, a drafter with fewer drafts) builds its own (verify_inputs checks)."""
        ahead, self._ahead = getattr(self, "_ahead", None), None
        if ahead is None:
            return
        active, limits, width = ahead
        active = torch.as_tensor(active, dtype=torch.bool)
        limits = torch.as_tensor(limits, dtype=torch.long)
        drafts = limits.clamp(min=0, max=width)
        takes = active[..., None] & (torch.arange(width + 1) <= drafts[..., None])
        self.model.verify_positions_ahead(takes, limits if getattr(self, "accept_on_device", False) else None)
        requests, self._coupled_requests = getattr(self, "_coupled_requests", None), None
        if requests is not None:  # a coupled step: the next one's keys at the committed positions, while the chain runs
            t0 = time.perf_counter()  # (queued behind the chain on DECODE_CQ; the next prepare finds them written)
            self.coupled.prepare(requests, self.model.slots.position.clone(), count=False)
            if self.step_times:
                self.step_times[-1]["gumbel_ahead_prepare_ms"] = 1e3 * (time.perf_counter() - t0)

    def _chain_depth_traced(self, chain, tokens, takes, positions):
        model = self.model
        width = model.decode_width(takes, positions)
        if width not in self.traces:
            self.capture_all()
        entry = self.traces[width]
        model.decode_position_inputs(takes, inputs=entry["chain_inputs"], width=width, positions=positions)
        model.decode_token_inputs(tokens, takes, entry["chain_inputs"], ngram=model._zero_ngram())
        ttnn.execute_trace(model.mesh, entry["chain"], cq_id=DECODE_CQ, blocking=False)
        ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
        return model._greedy_host(*entry["chain_outputs"])

    def split_summary(self, last=None):
        """Medians of the host phases of the last `last` verify steps (default every kept one) and the share that
        needed a commit: {"steps", "commit_rate", "inputs_ms", "verify_ms", "commit_ms", "step_ms"}."""
        steps = list(self.step_times)[-last:] if last else list(self.step_times)
        if not steps:
            return {"steps": 0}
        out = {"steps": len(steps), "commit_rate": sum(s["commit_ms"] > 0 for s in steps) / len(steps)}
        out["accept_ahead_rate"] = sum(s.get("accept_ahead", 0.0) for s in steps) / len(steps)
        for key in ("inputs_ms", "verify_ms", "mtp_ms", "commit_ms", "select_ms"):
            out[key] = statistics.median(s.get(key, 0.0) for s in steps)  # select_ms: part of commit_ms
        # Parts of inputs_ms (Qwen38FlashNextModel.verify_inputs) and the MTP chain after the step (DeviceChain).
        for key in (
            "inputs_ngram_ms",
            "inputs_fields_ms",
            "inputs_host_tensor_ms",
            "inputs_write_ms",
            "chain_enqueue_ms",
            "chain_ahead_ms",
            "chain_wait_read_ms",
            "inputs_ahead_ms",
            "inputs_ahead_hit",
            # A Gumbel-coupled step's verify_ms and chain parts (_verify_gumbel, _enqueue_chain).
            "gumbel_prepare_ms",
            "gumbel_enqueue_ms",
            "gumbel_wait_ms",
            "gumbel_read_ms",
            "gumbel_fix_ms",
            "gumbel_redraw_rows",
            "gumbel_ahead_prepare_ms",
        ):
            values = [s[key] for s in steps if key in s]
            if values:
                out[key] = statistics.median(values)
        out["step_ms"] = statistics.median(
            s["inputs_ms"] + s["verify_ms"] + s["mtp_ms"] + s["commit_ms"] for s in steps
        )
        return out

    def capture_all(self):
        """Capture the verify and commit traces of every QSA width (Qwen38FlashNextModel.decode_widths) not captured
        yet, and the plain decode trace's (decode_trace) after compiling. -> {"widths", "seconds", "decode"}"""
        return warm_up_all([self], self.decode_trace)[self.k]

    def compile(self):
        """Run (compile) the verify and commit steps of every QSA width not captured yet, untraced, every slot
        inactive (the state is saved and restored); allocates their inputs and the commit masks. -> the widths."""
        model, k = self.model, self.k
        widths = [w for w in model.decode_widths() if w not in self.traces and w not in self._compiled]
        if not widths:
            return list(self._compiled)
        # Fails before anything runs when a variant is new while traces exist: it would compile among them.
        sampled_variant = "verify_gumbel" if getattr(self, "gumbel", False) else "verify_sampled"
        variants = ("verify", sampled_variant) if self.sampled else ("verify",)
        keys = model.ensure_warm({(v, k, w) for v in variants for w in widths})
        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, k + 1, dtype=torch.long)
        inputs = {w: VerifyInputs(k + 1) for w in widths}
        chain_inputs = (
            {w: SlotDecodeInputs(token_ids=self.chain_token_ids) for w in widths} if self.chain is not None else {}
        )
        if self.chain_on_device:  # one draft slot per chain depth of the widest captured k, before any capture
            model.ensure_mtp_depth_slots(max(t.k for t in model.verify_traces) - 1)
        if self.masks is None:
            self.masks = CommitMasks(model, k)
            self.masks.write(torch.full((model.rows, model.cols), k + 1, dtype=torch.long))  # allocates them
        try:
            saved = self._save_state()
            try:
                for w in widths:  # allocates every width's inputs (a replay writes into them: no program)
                    model.verify_inputs(tokens, idle, inputs[w], width=w)
                for w in widths:  # compiles every program of the verify (MTP) and commit steps
                    self._compile_one(inputs[w])
                    if self.sampled and getattr(self, "gumbel", False):
                        self._compile_gumbel(inputs[w])
                    elif self.sampled:
                        self._compile_sampled(inputs[w])
                if self.mtp:  # the head's eager first draft after a prefill: its programs too
                    model.mtp_first_draft(torch.zeros(model.rows, model.cols, dtype=torch.long), idle)
                for w, chain_in in chain_inputs.items():  # one chain depth per width (every slot inactive)
                    self._compile_chain(w, chain_in)
                    if self._couples_chain():  # the gumbel chain's draw: its programs
                        self._compile_chain(w, chain_in, coupled=self.coupled.chain)
                if self.accept_on_device:  # the accept's programs (every slot inactive: sel 0, no chain takes)
                    for w in widths:
                        self._compile_accept(inputs[w])
            finally:
                self._restore_state(saved)
        except BaseException:
            for step_inputs in (*inputs.values(), *chain_inputs.values()):
                step_inputs.free()
            raise
        model._mark_warm(keys)
        for w, chain_in in chain_inputs.items():
            inputs[w].chain_inputs = chain_in  # rides with the width's verify inputs into _capture_one
        self._compiled.update(inputs)
        return list(self._compiled)

    def _chain_key_sel(self):
        """The coupled chain draw's key_sel input when the gumbel variant has a coupled chain (the accept trace writes
        each user's kept - 1 there for it), else None."""
        return self.coupled.chain.tensors["key_sel"] if self._couples_chain() else None

    def _couples_chain(self):
        """Whether the gumbel variant has a coupled chain: a gumbel trace with a chain fed on device (the deferred
        chain's; the coupled draw feeds its drafts on device)."""
        coupled = getattr(self, "coupled", None)
        return (
            bool(getattr(self, "gumbel", False))
            and self.chain_on_device
            and getattr(coupled, "chain", None) is not None
        )

    def _compile_chain(self, width, chain_inputs, coupled=None):
        """One untraced chain depth at this width, every slot inactive (allocates its inputs), and the copies of the
        head's block sum around a chain: their programs. coupled: the gumbel chain's (its candidates and draw too)."""
        model, chain = self.model, self.chain
        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        model.decode_position_inputs(idle, inputs=chain_inputs, width=width)
        model.decode_token_inputs(
            torch.zeros(model.rows, model.cols, dtype=torch.long), idle, chain_inputs, ngram=model._zero_ngram()
        )
        chain.write_select(torch.zeros(model.rows, model.cols, dtype=torch.long) + (self.k + 1) * model.cols)
        chain.save_block_sum()
        if self.chain_prologue:  # its programs (the select is the residual's: the residual stays as it is)
            model.chain_prologue_device(chain)
        outputs = model.mtp_chain_device(
            chain_inputs, chain, feedback=self.chain_on_device, device_positions=self.chain_on_device, coupled=coupled
        )
        chain.restore_block_sum()
        if self.chain_on_device:  # DeviceChain's copy of a depth's drafts into its slot: its program
            ttnn.copy(outputs[2], model.mtp_depth_ids[0])
            self.chain_token_ids.invalidate()  # the device wrote its ids
        ttnn.synchronize_device(model.mesh)
        for t in outputs:
            if t is not None:  # idx / val are None with the shard argmax (model.chain_shard_argmax)
                ttnn.deallocate(t)

    def _compile_accept(self, inputs):
        """One untraced accept on these (idle) inputs with zero picks / drafts: its programs. Every slot is inactive,
        so it writes sel 0 (what the selection holds before any step) and no chain activity."""
        model = self.model
        assert not model.gdn_selection.pending, "compile the accept before any verify step moved a user's slot"
        ids = model._token_ids(torch.zeros(model.rows, (self.k + 1) * model.cols, dtype=torch.long))
        temps = model.accept_verify_device(
            inputs, ids, ids, ids, self.k, self.chain, self.chain_token_ids, key_sel=self._chain_key_sel()
        )
        ttnn.synchronize_device(model.mesh)
        if self.chain_token_ids is not None:
            self.chain_token_ids.invalidate()
        for t in (*temps, ids):
            ttnn.deallocate(t)

    def _compile_one(self, inputs):
        """One untraced verify (+ MTP) + commit step on these inputs (every slot inactive): compiles their programs."""
        model = self.model
        temps = []
        if self.mtp:
            idx, val, vpass, h, owned = model.verify_slots_device(inputs, keep=True)
            ids = model._token_ids(torch.zeros(model.rows, h.shape[-2], dtype=torch.long))
            temps += [h, *owned, ids]
            if self.picks_on_device:  # the merge of the picks and their copy into the head's ids: their programs
                picks_ids = model._resolve_greedy_device(idx, val, users=(self.k + 1) * model.cols)
                ttnn.copy(picks_ids, ids)
                temps.append(picks_ids)
            midx, mval = model.mtp_verify_device(h, vpass, ids)
            temps += [midx, mval]
            if self.picks_on_device:  # the drafts' merge and the stack of both ids (read once): their programs
                drafts_ids = model._resolve_greedy_device(midx, mval, users=(self.k + 1) * model.cols)
                temps += [drafts_ids, ttnn.concat([picks_ids, drafts_ids], dim=0)]
        else:
            idx, val, vpass = model.verify_slots_device(inputs)
            if self.picks_on_device:
                temps.append(model._resolve_greedy_device(idx, val, users=(self.k + 1) * model.cols))
        commit_device(model, vpass.snapshots, self.masks)
        ttnn.synchronize_device(model.mesh)
        vpass.free_snapshots()
        for t in (idx, val, *temps):
            ttnn.deallocate(t)

    def _compile_sampled(self, inputs):
        """One untraced sampled verify (+ MTP) + commit step on these inputs (every slot inactive): the programs of
        the sampled head (_verify_sampled's candidates) on top of _compile_one's."""
        model, head = self.model, self.model._verify_sampled
        users = (self.k + 1) * model.cols
        temps = []
        if self.mtp:
            *outs, vpass, h, owned = model.verify_slots_device(inputs, keep=True, head=head)
            ids = model._token_ids(torch.zeros(model.rows, h.shape[-2], dtype=torch.long))
            temps += [h, *owned, ids]
            outs_mtp = model.mtp_verify_device(h, vpass, ids, **self._sampled_drafts())
            temps += list(outs_mtp)
            midx, mval = outs_mtp[:2]
            if self.picks_on_device:  # the drafts' device merge (_capture_sampled): its programs
                temps.append(model._resolve_greedy_device(midx, mval, users=users))
        else:
            *outs, vpass = model.verify_slots_device(inputs, head=head)
        if self.picks_on_device:  # the greedy picks' device merge (_capture_sampled): its programs
            temps.append(model._resolve_greedy_device(outs[0], outs[1], users=users))
        commit_device(model, vpass.snapshots, self.masks)
        ttnn.synchronize_device(model.mesh)
        vpass.free_snapshots()
        for t in (*outs, *temps):
            ttnn.deallocate(t)

    def _compile_gumbel(self, inputs):
        """One untraced gumbel step on these inputs (every slot inactive, every user greedy): the programs of the
        sampled head, the coupled draws of both row families, the copies and the read-back's concat (_capture_gumbel).
        """
        model, rows = self.model, self.coupled
        temps = []
        if self.mtp:
            *outs, vpass, h, owned = model.verify_slots_device(inputs, keep=True, head=model._verify_sampled)
            temps += [h, *owned]
        else:
            *outs, vpass = model.verify_slots_device(inputs, head=model._verify_sampled)
        temps += list(outs)
        greedy, picks, picks_rb = model.coupled_picks_device(outs, rows)
        temps += [greedy, picks, picks_rb]
        drafts = picks
        if self.mtp:
            ids = model._token_ids(torch.zeros(model.rows, (self.k + 1) * model.cols, dtype=torch.long))
            temps.append(ids)
            ttnn.copy(picks, ids)
            mtp_outs = model.coupled_drafts_device(h, vpass, ids, rows)
            temps += list(mtp_outs)
            drafts = mtp_outs[5]
        temps.append(ttnn.concat([picks_rb, drafts], dim=-1))
        commit_device(model, vpass.snapshots, self.masks)
        ttnn.synchronize_device(model.mesh)
        vpass.free_snapshots()
        for t in temps:
            ttnn.deallocate(t)

    def capture(self):
        """Capture the traces of the compiled widths (compile). All or nothing for this call. -> the widths."""
        model = self.model
        widths = list(self._compiled)
        captured = []
        try:
            for w in widths:
                self.traces[w] = self._capture_one(w, self._compiled[w])
                captured.append(w)
        except BaseException:
            for w in captured:
                self._release_entry(self.traces.pop(w, None))
                self.trace_bytes.pop(w, None)
            for w in widths:
                _free_compiled(self._compiled[w])
            self._compiled = {}
            raise
        self._compiled = {}
        if model.gdn_selection is not None:  # after the verify traces: the selection unpack (one write per step)
            model.gdn_selection.capture_trace()
        if self.chain is not None:  # the MTP head's block-sum settle before each chain (model.settle_mtp_block_sum)
            model.capture_mtp_settle()
        if self.chain_prologue and self.chain_prologue_trace is None:  # compiled with the chain (_compile_chain)
            self.chain_prologue_trace = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                model.chain_prologue_device(self.chain)
            finally:
                ttnn.end_trace_capture(model.mesh, self.chain_prologue_trace, cq_id=DECODE_CQ)
        return widths

    def _capture_one(self, width, inputs):
        """The verify trace of this width on its inputs, then its commit trace on the verify trace's snapshots."""
        model = self.model
        entry = {"inputs": inputs, "verify": None, "commit": None, "mtp": None, "outputs": None, "vpass": None}
        self._region_mark = trace_region_usage(model.mesh)[0]
        try:
            if self.mtp:  # the MTP trace's fixed id input, allocated before the captures
                rows = len(inputs) * model.cols
                entry["mtp_ids"] = model._token_ids(torch.zeros(model.rows, rows, dtype=torch.long))
            entry["verify"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                if self.mtp:  # keep the residual and the unpacked inputs: the MTP trace reads them
                    idx, val, vpass, entry["h"], entry["owned"] = model.verify_slots_device(inputs, keep=True)
                else:
                    idx, val, vpass = model.verify_slots_device(inputs)
                entry["outputs"], entry["vpass"] = (idx, val), vpass
                if self.picks_on_device:  # merged on device; the MTP head's ids are the picks, copied here
                    picks_ids = model._resolve_greedy_device(idx, val, users=(self.k + 1) * model.cols)
                    entry["outputs"] = (idx, val, picks_ids)
                    if self.mtp:
                        ttnn.copy(picks_ids, entry["mtp_ids"])
            finally:
                ttnn.end_trace_capture(model.mesh, entry["verify"], cq_id=DECODE_CQ)
            self._note_trace(width, "verify")
            if self.mtp:
                entry["mtp"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
                try:
                    entry["mtp_outputs"] = model.mtp_verify_device(entry["h"], entry["vpass"], entry["mtp_ids"])
                    if self.picks_on_device:
                        drafts_ids = model._resolve_greedy_device(
                            *entry["mtp_outputs"], users=(self.k + 1) * model.cols
                        )
                        # The picks' and the drafts' ids stacked ([2, n * cols]): the host reads both at once.
                        both = ttnn.concat([entry["outputs"][2], drafts_ids], dim=0)
                        entry["mtp_outputs"] = (*entry["mtp_outputs"], drafts_ids, both)
                finally:
                    ttnn.end_trace_capture(model.mesh, entry["mtp"], cq_id=DECODE_CQ)
                self._note_trace(width, "mtp")
            # Whether the commit has a state to roll back: none when every layer keeps its states in prefix slots (GDN
            # scan, PLE rows, attention P4; the step records no snapshot). Then commit() writes no masks and replays
            # nothing (the empty trace and the mask writes cost ~6 ms of host time per step, 2026-11-24 [M]).
            entry["rollback"] = any(bool(snap) for snap in entry["vpass"].snapshots)
            if self.accept_on_device and not entry["rollback"] and entry["vpass"].ids_device is not None:
                model.accept_ops(self.k)  # its constants exist before the capture (uploads are writes)
                entry["accept"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
                try:
                    entry["accept_temps"] = model.accept_verify_device(
                        inputs,
                        entry["vpass"].ids_device,
                        entry["outputs"][2],
                        entry["mtp_outputs"][2],
                        self.k,
                        self.chain,
                        self.chain_token_ids,
                        key_sel=self._chain_key_sel(),
                    )
                finally:
                    ttnn.end_trace_capture(model.mesh, entry["accept"], cq_id=DECODE_CQ)
                self._note_trace(width, "accept")
            entry["commit"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                commit_device(model, entry["vpass"].snapshots, self.masks)
            finally:
                ttnn.end_trace_capture(model.mesh, entry["commit"], cq_id=DECODE_CQ)
            self._note_trace(width, "commit")
            if self.chain is not None:
                entry["chain_inputs"] = inputs.chain_inputs
                entry["chain"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
                try:
                    entry["chain_outputs"] = model.mtp_chain_device(
                        entry["chain_inputs"],
                        self.chain,
                        feedback=self.chain_on_device,
                        device_positions=self.chain_on_device,
                    )
                finally:
                    ttnn.end_trace_capture(model.mesh, entry["chain"], cq_id=DECODE_CQ)
                self._note_trace(width, "chain")
            if self.sampled and getattr(self, "gumbel", False):
                entry[SAMPLED] = self._capture_gumbel(width, inputs, entry)
            elif self.sampled:
                entry[SAMPLED] = self._capture_sampled(width, inputs)
        except BaseException:
            entry["inputs"] = entry["chain_inputs"] = None  # the caller frees them (_free_compiled)
            self._release_entry(entry)
            self.trace_bytes.pop(width, None)
            raise
        return entry

    def _note_trace(self, width, kind):
        """After a capture of this width: the trace region bytes the trace took (the growth since the last capture;
        _capture_one marks the region before its first), per chip -> trace_bytes[width][kind]."""
        used = trace_region_usage(self.model.mesh)[0]
        self.trace_bytes.setdefault(width, {})[kind] = used - self._region_mark
        self._region_mark = used

    def _capture_sampled(self, width, inputs):
        """The sampled variant of a width on the greedy traces' inputs (not owned: the width's entry frees them): its
        verify trace (_verify_sampled head), MTP trace (on its own fixed ids) and commit trace (on its own snapshots).
        With picks_on_device the verify trace also merges the greedy picks on device (outputs: the head's five, then
        the picks' ids; VerifySampledOutputs reads a greedy user's picks from them) and the MTP trace its drafts
        (mtp_outputs: (idx, val, drafts' ids)), as the greedy traces do: _resolve_greedy_device, the same ids as the
        host merge bit for bit (greedy_merge_device_emulation; ties to the lowest id).
        """
        model = self.model
        users = (self.k + 1) * model.cols
        sub = {"inputs": None, "verify": None, "commit": None, "mtp": None, "outputs": None, "vpass": None}
        try:
            if self.mtp:
                sub["mtp_ids"] = model._token_ids(torch.zeros(model.rows, len(inputs) * model.cols, dtype=torch.long))
            sub["verify"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                if self.mtp:
                    *outs, vpass, sub["h"], sub["owned"] = model.verify_slots_device(
                        inputs, keep=True, head=model._verify_sampled
                    )
                else:
                    *outs, vpass = model.verify_slots_device(inputs, head=model._verify_sampled)
                sub["outputs"], sub["vpass"] = tuple(outs), vpass
                if self.picks_on_device:
                    sub["outputs"] = (*outs, model._resolve_greedy_device(outs[0], outs[1], users=users))
            finally:
                ttnn.end_trace_capture(model.mesh, sub["verify"], cq_id=DECODE_CQ)
            self._note_trace(width, "sampled verify")
            if self.mtp:
                sub["mtp"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
                try:
                    outs_mtp = model.mtp_verify_device(sub["h"], sub["vpass"], sub["mtp_ids"], **self._sampled_drafts())
                    sub["mtp_outputs"] = tuple(outs_mtp[:2])
                    if len(outs_mtp) > 2:  # the head's candidates (spec_sampled_drafts): read by draft_candidates
                        sub["mtp_candidates"] = tuple(outs_mtp[2:])
                    if self.picks_on_device:
                        drafts_ids = model._resolve_greedy_device(*sub["mtp_outputs"], users=users)
                        sub["mtp_outputs"] = (*sub["mtp_outputs"], drafts_ids)
                finally:
                    ttnn.end_trace_capture(model.mesh, sub["mtp"], cq_id=DECODE_CQ)
                self._note_trace(width, "sampled mtp")
            sub["rollback"] = any(bool(snap) for snap in sub["vpass"].snapshots)
            sub["commit"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                commit_device(model, sub["vpass"].snapshots, self.masks)
            finally:
                ttnn.end_trace_capture(model.mesh, sub["commit"], cq_id=DECODE_CQ)
            self._note_trace(width, "sampled commit")
        except BaseException:
            self._release_entry(sub)
            raise
        return sub

    def _capture_gumbel(self, width, inputs, entry):
        """The gumbel variant of a width (module docstring) on the greedy traces' inputs (not owned: the width's entry
        frees them): its verify trace (the sampled head, the coupled picks, their copies into the greedy entry's picks,
        MTP ids and input ids), its MTP trace (the coupled drafts, their copy into the greedy entry's drafts, the
        read-back concat [1, 3 * n * cols]: picks, coverage flags, drafts) and its commit trace (on its own
        snapshots)."""
        model, rows = self.model, self.coupled
        sub = {"inputs": None, "verify": None, "commit": None, "mtp": None, "outputs": None, "vpass": None}
        try:
            sub["verify"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                if self.mtp:
                    *outs, vpass, sub["h"], sub["owned"] = model.verify_slots_device(
                        inputs, keep=True, head=model._verify_sampled
                    )
                else:
                    *outs, vpass = model.verify_slots_device(inputs, head=model._verify_sampled)
                greedy, picks, picks_rb = model.coupled_picks_device(outs, rows)
                sub["outputs"], sub["vpass"] = (*outs, greedy, picks, picks_rb), vpass
                ttnn.copy(picks, entry["outputs"][2])  # the picks the greedy accept trace reads
                if self.mtp:
                    ttnn.copy(picks, entry["mtp_ids"])  # the head's tokens
                if vpass.ids_device is not None and entry["vpass"].ids_device is not None:
                    ttnn.copy(vpass.ids_device, entry["vpass"].ids_device)  # the accept's input ids
                if not self.mtp:  # the read-back: picks and flags, the picks again in the drafts' place
                    sub["outputs"] = (*sub["outputs"], ttnn.concat([picks_rb, picks], dim=-1))
            finally:
                ttnn.end_trace_capture(model.mesh, sub["verify"], cq_id=DECODE_CQ)
            self._note_trace(width, "gumbel verify")
            if self.mtp:
                sub["mtp"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
                try:
                    mtp_outs = model.coupled_drafts_device(sub["h"], sub["vpass"], entry["mtp_ids"], rows)
                    drafts = mtp_outs[5]
                    if len(entry.get("mtp_outputs") or ()) > 2:
                        ttnn.copy(drafts, entry["mtp_outputs"][2])  # the drafts the greedy accept trace reads
                    sub["mtp_outputs"] = (*mtp_outs, ttnn.concat([picks_rb, drafts], dim=-1))
                finally:
                    ttnn.end_trace_capture(model.mesh, sub["mtp"], cq_id=DECODE_CQ)
                self._note_trace(width, "gumbel mtp")
            sub["readback"] = (sub["mtp_outputs"] if self.mtp else sub["outputs"])[-1]  # freed with its tuple
            sub["rollback"] = any(bool(snap) for snap in sub["vpass"].snapshots)
            sub["commit"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
            try:
                commit_device(model, sub["vpass"].snapshots, self.masks)
            finally:
                ttnn.end_trace_capture(model.mesh, sub["commit"], cq_id=DECODE_CQ)
            self._note_trace(width, "gumbel commit")
            if self._couples_chain():  # on the greedy chain's inputs
                sub["chain"] = ttnn.begin_trace_capture(model.mesh, cq_id=DECODE_CQ)
                try:
                    sub["chain_outputs"] = model.mtp_chain_device(
                        entry["chain_inputs"],
                        self.chain,
                        feedback=True,
                        device_positions=self.chain_on_device,
                        coupled=self.coupled.chain,
                    )
                finally:
                    ttnn.end_trace_capture(model.mesh, sub["chain"], cq_id=DECODE_CQ)
                self._note_trace(width, "gumbel chain")
        except BaseException:
            self._release_entry(sub)
            raise
        return sub

    def _sampled_drafts(self):
        """The sampled MTP head's extra arguments: candidates=True (it keeps the head's candidates) with the model's
        spec_sampled_drafts, else none (the call of the point-mass variant)."""
        return {"candidates": True} if getattr(self.model, "spec_sampled_drafts", False) else {}

    def _release_entry(self, entry):
        if entry is None:
            return
        self._release_entry(entry.pop(SAMPLED, None))
        for name in ("verify", "mtp", "accept", "commit", "chain"):
            if entry.get(name) is not None:
                try:
                    ttnn.release_trace(self.model.mesh, entry[name])
                except Exception as err:  # noqa: BLE001 - logged; the original error propagates
                    logger.error(f"releasing a {name} trace failed: {err!r}")
        outputs = (
            *(entry.get("outputs") or ()),
            *(entry.get("mtp_outputs") or ()),
            *(entry.get("mtp_candidates") or ()),
            *(entry.get("chain_outputs") or ()),
        )
        for t in (*outputs, *(entry.get("owned") or ()), *(entry.get("accept_temps") or ())):
            if t is not None:  # a chain's idx / val with the shard argmax
                ttnn.deallocate(t)
        for name in ("h", "mtp_ids"):
            if entry.get(name) is not None:
                ttnn.deallocate(entry[name])
        if entry.get("vpass") is not None:
            entry["vpass"].free_snapshots()
        if entry.get("inputs") is not None:
            entry["inputs"].free()
        if entry.get("chain_inputs") is not None:
            entry["chain_inputs"].free()

    def _save_state(self):
        """Copies of the state an all-inactive step may still touch: GDN state, PLE conv history, n-gram contexts, QSA
        running block sums and their prefix slots (the MTP head's too)."""
        saved = []
        head = getattr(self.model.mtp, "layer", None) if self.model.mtp is not None else None
        for layer in [*self.model.layers, *([head] if head is not None else [])]:
            if layer.is_linear:
                saved += [(t, ttnn.clone(t)) for t in layer.attention.state_buffers()]
            else:
                acc = layer.attention.indexer._acc
                saved.append((acc, ttnn.clone(acc)))
                ahead = getattr(layer.attention.indexer, "_acc_ahead", None)
                if ahead is not None:  # a warm-up pass rewrites the block sums' prefix slots, sel may point there
                    saved.append((ahead, ttnn.clone(ahead)))
            if layer.ple is not None:
                saved.append((layer.ple_history, ttnn.clone(layer.ple_history)))
                if getattr(layer, "_ple_ahead", None) is not None:  # a warm-up pass rewrites it, sel may point there
                    saved.append((layer._ple_ahead, ttnn.clone(layer._ple_ahead)))
                saved += [(state, state.token_context.clone()) for state in layer.ple_states]
        return saved

    @staticmethod
    def _restore_state(saved):
        for target, copy in saved:
            if isinstance(copy, torch.Tensor):
                target.token_context = copy
            else:
                ttnn.copy(copy, target)
                ttnn.deallocate(copy)

    def release(self):
        """Free every verify / commit trace and their inputs, outputs and snapshots (teardown)."""
        for entry in self.traces.values():
            self._release_entry(entry)
        self.traces = {}
        self.trace_bytes = {}
        for step_inputs in self._compiled.values():
            _free_compiled(step_inputs)
        self._compiled = {}
        if self in self.model.verify_traces:
            self.model.verify_traces.remove(self)
        if not self.model.verify_traces and self.model.gdn_selection is not None:  # the last verify trace's user
            self.model.gdn_selection.release_trace()
        if not self.model.verify_traces:
            self.model.release_mtp_settle()
        if self.chain_prologue_trace is not None:
            ttnn.release_trace(self.model.mesh, self.chain_prologue_trace)
            self.chain_prologue_trace = None
        if self.chain_token_ids is not None:
            self.chain_token_ids.free()
        if not self.model.verify_traces:  # the last user of the per-depth draft slots and the chain state
            for t in self.model.mtp_depth_ids:
                ttnn.deallocate(t)
            self.model.mtp_depth_ids = []
            for name in (
                "mtp_chain_state",
                "_chain_state_zero",
                "mtp_drafts_stack",
                "mtp_chain_packs",
                "_chain_pack_zero",
            ):
                if getattr(self.model, name, None) is not None:
                    ttnn.deallocate(getattr(self.model, name))
                    setattr(self.model, name, None)
            if getattr(self.model, "_pack_ops", None) is not None:
                self.model._pack_ops.free()
                self.model._pack_ops = None
        if self.masks is not None:
            self.masks.free()
            self.masks = None
        if not self.model.verify_traces:  # the last user of the coupled draws' persistent inputs
            for rows in getattr(self.model, "coupled_rows_by_n", {}).values():
                rows.free()
            self.model.coupled_rows_by_n = {}
        self._pending = None


class DeviceChain:
    """The chained MTP drafts of a SlotVerifyTrace fed on device (model.spec_device_feedback; the runner of
    Qwen38FlashNextModel.mtp_chain_drafts(deferred=...)): the host writes depth 2's input tokens (the first drafts)
    into the chain's shared token ids and every depth's positions into the model's chain state (one write,
    device_positions), then per depth only the replay, whose trace builds the depth's position pack from that state
    (tt/decode_pack_device.py), merges the depth's drafts on device and copies them into the token ids for the next
    depth; a device copy keeps each depth's drafts in its slot (model.mtp_depth_ids). One wait and one read of all depths at the end, instead of a wait, a read
    and a host merge per depth (tt/mtp.py run_chain_deferred assembles them). The chain's n-gram row stays the zero
    row its compile wrote (the head takes none), so no token row is written per depth. reads: chains read back."""

    device_positions = True  # mtp_chain_drafts writes the chain state; the traces build each depth's pack from it

    def __init__(self, trace):
        self.trace = trace
        self.reads = 0
        self.enqueued = []  # the depths of the current chain, in launch order

    def start(self, chain, first, active):
        """first int [rows, cols]: draft 1 of every user, depth 2's input tokens."""
        trace = self.trace
        self._t0 = time.perf_counter()
        trace.model.feed_token_ids(first, trace.chain_token_ids, active)
        prologue = getattr(trace, "replay_chain_prologue", None)  # (test fakes of the trace have none)
        if prologue is not None:
            prologue()  # mtp_chain_drafts wrote the chain state and the select before start
        self.enqueued = []

    def enqueue(self, chain, depth, takes, positions):
        trace, model = self.trace, self.trace.model
        width = model.decode_width(takes, positions)
        if width not in trace.traces:
            trace.capture_all()
        entry = trace.traces[width]
        ttnn.execute_trace(model.mesh, entry["chain"], cq_id=DECODE_CQ, blocking=False)
        trace.chain_token_ids.replayed()  # the replay writes this depth's drafts into the token ids (and the stack)
        self.enqueued.append(depth)

    def collect(self, depths):
        """After the last enqueue: one wait, then each depth's drafts int64 [rows, cols]."""
        model = self.trace.model
        assert list(depths) == self.enqueued, f"collect {list(depths)}, enqueued {self.enqueued}"
        t1 = time.perf_counter()
        build_ahead = getattr(self.trace, "_build_ahead", None)  # (test fakes of the trace have none)
        if build_ahead is not None:
            build_ahead()  # the next step's position rows while the chain runs
        t2 = time.perf_counter()
        ttnn.event_synchronize(ttnn.record_event(model.mesh, DECODE_CQ))
        self.reads += 1
        out = model.chain_drafts_host(len(depths))  # one read: the trace pushed every depth's drafts on the stack
        steps = getattr(self.trace, "step_times", None)
        if steps:  # this chain follows the last verify step: its host time and its wait + read (after the ahead build)
            self.trace.step_times[-1]["chain_enqueue_ms"] = 1e3 * (t1 - getattr(self, "_t0", t1))
            self.trace.step_times[-1]["chain_wait_read_ms"] = 1e3 * (time.perf_counter() - t2)
        return out


def _free_compiled(step_inputs):
    """A width's compiled verify inputs and the chain inputs riding with them (SlotVerifyTrace.compile)."""
    step_inputs.free()
    chain_inputs = getattr(step_inputs, "chain_inputs", None)
    if chain_inputs is not None:
        chain_inputs.free()


def warm_up_all(verify_traces, decode_trace=None):
    """Capture verify steps of several k and the plain decode: compile every verify trace's steps, then let the decode
    trace compile and capture, then capture every verify trace. -> {k: {"widths", "seconds", "decode"}}"""
    t0 = time.perf_counter()
    for vt in verify_traces:
        vt.compile()
    decode = decode_trace.capture_all() if decode_trace is not None else None
    out = {}
    for vt in verify_traces:
        widths = vt.capture()
        out[vt.k] = {"widths": widths, "seconds": time.perf_counter() - t0, "decode": decode}
        logger.info(f"verify traces (k={vt.k}) of QSA widths {widths} captured")
    if verify_traces:
        used, free = trace_region_usage(verify_traces[0].model.mesh)
        logger.info(verify_trace_region_line(verify_traces, used, free))
        for vt in verify_traces:
            for width, kinds in sorted(vt.trace_bytes.items()):
                logger.debug(f"verify traces (k={vt.k}) of QSA width {width}: {_kinds_mib(kinds)}")
    return out


def _mib(n):
    return f"{n / 2**20:.1f} MiB"


def _kinds_mib(kinds):
    """{trace kind: bytes} -> "verify 1.0 MiB, mtp 0.5 MiB, ..." in TRACE_KINDS order (the kinds captured)."""
    return ", ".join(f"{kind} {_mib(kinds[kind])}" for kind in TRACE_KINDS if kind in kinds)


def verify_trace_region_line(verify_traces, used, free):
    """The warm-up's log line of the trace region the speculative traces take (per chip): per k the bytes of every QSA
    width's traces, split by kind (verify, MTP, accept, commit, chain and the sampled variant's), their total, and the
    trace region used / free after the captures (the decode traces included: their own line is slot_trace's), so the
    serving spec's trace_region_size can be sized from a measurement."""
    parts, total = [], 0
    for vt in verify_traces:
        kinds = {}
        for per_width in vt.trace_bytes.values():
            for kind, n in per_width.items():
                kinds[kind] = kinds.get(kind, 0) + n
        k_total = sum(kinds.values())
        total += k_total
        parts.append(f"k={vt.k}: {_mib(k_total)} over QSA widths {sorted(vt.trace_bytes)} ({_kinds_mib(kinds)})")
    return (
        f"verify traces take {_mib(total)} of the trace region per chip; {'; '.join(parts)}; trace region "
        f"{_mib(used)} used, {_mib(free)} free after the captures"
    )
