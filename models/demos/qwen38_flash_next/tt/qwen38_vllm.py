# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM wrapper for Qwen3.8-Flash-Next on a Blackhole Galaxy (8x4): up to 32 independent requests, one per chip.

vllm-tt-plugin registers Qwen4ExpForConditionalGeneration (and its TT-prefixed alias) to this class. The model runs
one user per chip (Qwen38FlashNextModel(slot_users=True), tt/slots.py) and the wrapper declares lane DP: vLLM's 8 lanes
are the 8 mesh rows, each with up to 4 slots (its columns), so vLLM's global slot lane * per_lane + i is chip
(lane, i). Slots never move under lane DP, so the model's per-chip state needs no remapping.

- prefill_forward: the new requests (empty_slots) are prefilled together from position 0 while the other slots keep
  their state; the model chunks long prompts itself (one vLLM call, no supports_chunked_prefill). Any prompt length.
  Concurrency 1: one new request longer than split_min_tokens while no other slot is in use is prefilled on all 8
  mesh rows (Qwen38FlashNextModel.prefill_slot_split, each row 1/8 of the prompt) instead of one row. The plugin
  passes the slots other live requests hold (occupied_slots, capability accepts_prefill_occupied_slots); without
  them every prefill takes prefill_slots.
  With prefix caching (tt/prefix_cache.py; QWEN38_PREFIX_CACHE=0: off), a request vLLM reports as a hit of start_pos
  tokens lands on the chip whose KV holds them (vllm-tt-plugin's row-local KV cache) and resumes at the chip's
  latest GDN / PLE state snapshot at or before start_pos, recomputing the tokens from there; requests that resume at
  the same position are prefilled together. The row split takes precedence (it recomputes the prompt, and
  overwrites every chip's KV, so the snapshots of every chip are dropped: Qwen38FlashNextModel.prefill_slot_split).
- decode_forward: every slot with start_pos >= 0 takes one step at its own position; -1 marks an empty slot. With
  enable_trace (vllm-tt-plugin's trace_mode "all" or "decode_only") the step replays a captured trace
  (tt/slot_trace.py): warmup_model_prefill runs every prefill program variant (Qwen38FlashNextModel.warm_up_prefill)
  and warmup_model_decode captures the trace of every QSA width, so serving never compiles a program or captures a
  trace. The traces stay valid across requests and context lengths.
- sampling (supports_sample_on_device; serve with override_tt_config sample_on_device_mode "all" or "decode_only"):
  with sampling_params, decode returns the token ids (tt/sampling.py: greedy and top_k <= 32 from on-device
  candidates, the rest from the full logits in the same step) and prefill samples from the prompt's last logits.
  With QWEN38_DEVICE_SAMPLING=1 (default off, tt/run_config.py) the sampled requests with top_k <= 32 and no penalties
  or logprobs are drawn on device (tt/device_sampling.py) and fed to the next step there; the host samples the rest.
- speculative decoding (Task 145, capability supports_model_owned_spec_decode): when vllm-tt-plugin serves with a
  --speculative-config of the plugin's model-owned proposer, it passes num_speculative_tokens k to
  initialize_vllm_model (spec_tokens), which loads the MTP head; warmup_model_decode then also captures the verify
  traces of each step width (k, or the widths of QWEN38_SPEC_POLICY), and decode steps go through spec_decode_forward:
  each slot's last token and the drafts vLLM scheduled for it (its speculative tokens: the drafts this wrapper returned
  the step before) in one verify step (tt/spec_serving.py) -> each slot's emitted tokens (1 .. drafts + 1) and its next
  drafts. vLLM's own speculative-token accounting (num_computed_tokens + 1 + drafts - rejected) then equals the
  model's position. Greedy and sampled requests share the verify step (Task 146): a sampled request's drafts are
  accepted by exact rejection sampling (tt/spec_sampling.py), with its own seeded generator, the one its plain steps
  draw from (with QWEN38_SPEC_GUMBEL, the default, the sampled step is Gumbel-coupled instead: tt/gumbel_coupling.py,
  the greedy step with shared noise, exact). A step with a request the sampled verify does not serve
  (spec_plain_step_reason: logprobs, penalties, top-k off or beyond the candidates) is a plain sampled decode step
  instead (decode_forward), every slot emitting one token and getting no drafts.

The model keeps its own per-chip KV caches and GDN / PLE state, so the paged KV cache and page tables vLLM passes in
are accepted but unused, as in qwen36_vllm. The model owns its RoPE (text only, no M-RoPE deltas), up to the
positions of the served RoPE: 1,048,576 with the YaRN --hf-overrides of the serving spec (262,144 without them);
vLLM's hf_config (overrides applied) goes to the model args.

Serve on MESH_DEVICE="(8,4)" with the FABRIC_2D_TORUS_XY fabric, --data_parallel_size 8 and --max_num_seqs 1..4 (per
lane); a traced decode needs the trace region of slot_trace.TRACE_REGION_SIZE (override_tt_config trace_region_size,
the plugin's default of 50 MB is too small).
"""

import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger

from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.device_memory import (
    census_diff_line,
    census_groups,
    device_tensor_census,
    dram_line,
)
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import DEFAULT_HF_MODEL, Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.prefix_cache import MIN_RECOMPUTE
from models.demos.qwen38_flash_next.tt.rope import RopeConfig
from models.demos.qwen38_flash_next.tt.row_split import row_split_mode, takes_row_split
from models.demos.qwen38_flash_next.tt.run_config import RunConfig, log_active_config, repo_commit
from models.demos.qwen38_flash_next.tt.sampling import SlotRequest, TokenSampler, params_per_slot, sample_step
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace, check_trace_region
from models.demos.qwen38_flash_next.tt.sparse_moe import fabric2d_router_config
from models.demos.qwen38_flash_next.tt.spec_policy import KByLive, SpecPolicy, StepCost
from models.demos.qwen38_flash_next.tt.spec_sampling import VerifySampling
from models.demos.qwen38_flash_next.tt.spec_serving import SpecSteps
from models.demos.qwen38_flash_next.tt.spec_trace import SlotVerifyTrace, warm_up_all
from models.demos.qwen38_flash_next.tt.spec_verify import OnePassVerifier

MESH_SHAPE = (8, 4)
SAMPLING_REPORT_STEPS = 64  # sampled decode steps between two log lines of the sampling path counts
LANES, MAX_PER_LANE = MESH_SHAPE  # one lane per mesh row, one slot per chip of the row

# Prefix caching (QWEN38_PREFIX_CACHE, tt/run_config.py), read when the class is imported, before vLLM checks the
# capabilities.
PREFIX_CACHE = rc.prefix_cache()


def prefix_snapshots():
    """Snapshots per user of the served model (QWEN38_PREFIX_CACHE_SNAPSHOTS): 0 without prefix caching."""
    return rc.prefix_snapshots() if PREFIX_CACHE else 0


def served_max_position(hf_config):
    """Positions the served RoPE covers (YaRN: original x factor), as Qwen38FlashNextModelArgs checks them."""
    text_config = hf_config.get_text_config()
    return RopeConfig.from_text_config(text_config).max_position or text_config.max_position_embeddings


def model_seq_len(max_model_len, max_position):
    """The model's max_seq_len for vLLM's max_model_len: whole 128-position tiles (the QSA caches), never past the
    served RoPE's positions."""
    return min(-(-max_model_len // PREFILL_CHUNK) * PREFILL_CHUNK, max_position)


def check_serving_config(mesh_shape, max_batch_size, max_seq_len, tt_data_parallel, max_position):
    """Reject the vLLM settings this wrapper cannot serve, before any weights load. max_batch_size is the global
    batch (lanes x per-lane max_num_seqs)."""
    if tuple(mesh_shape) != MESH_SHAPE:
        raise ValueError(
            f'Qwen3.8-Flash-Next needs an {MESH_SHAPE} mesh (MESH_DEVICE="(8,4)"), got {tuple(mesh_shape)}'
        )
    if tt_data_parallel != LANES or max_batch_size % LANES or not 0 < max_batch_size // LANES <= MAX_PER_LANE:
        raise ValueError(
            f"Qwen3.8-Flash-Next serves one lane per mesh row: use --data_parallel_size {LANES} and --max_num_seqs "
            f"1..{MAX_PER_LANE} (got data parallel {tt_data_parallel}, global batch {max_batch_size})"
        )
    if max_seq_len > max_position:
        raise ValueError(
            f"--max-model-len {max_seq_len} > {max_position} positions of the served RoPE; contexts beyond 262,144 "
            "need the YaRN --hf-overrides"
        )


def serving_revisions():
    """The vllm-tt-plugin and tt-inference-server commits of this server (run_config.repo_commit; 'unknown' where
    they are not git checkouts). The server's app directory is APP_DIR, set by tt-inference-server's launcher."""
    try:
        import vllm_tt_plugin

        plugin = str(Path(vllm_tt_plugin.__file__).resolve().parent)
    except ImportError:
        plugin = None
    return {"vllm_tt_plugin": repo_commit(plugin), "tt_inference_server": repo_commit(os.environ.get("APP_DIR"))}


# Qwen38FlashNextForCausalLM.split_snapshot_at: a row-split prompt at least this share of which vLLM has cached is a
# conversation turn, split so that it leaves a prefix snapshot for the next turn.
SPLIT_SNAPSHOT_CACHED_SHARE = 0.5


def spec_widths(k, policy_spec):
    """The verify widths speculative serving captures for vLLM's k (0: none) and QWEN38_SPEC_POLICY (policy_spec):
    (k,) without a policy, 2..k for 'cost', the spec's widths for a k-by-live-users policy (each <= k). -> (widths,
    the policy spec in effect: '' when k leaves nothing to choose)."""
    if not k:
        return (), ""
    if not policy_spec or (policy_spec == "cost" and k < 3):
        return (k,), ""
    if policy_spec == "cost":
        return tuple(range(2, k + 1)), policy_spec
    widths = tuple(KByLive(policy_spec).widths)
    if max(widths) > k:
        raise ValueError(f"QWEN38_SPEC_POLICY={policy_spec!r}: widths {widths} beyond num_speculative_tokens {k}")
    return widths, policy_spec


def make_spec_policy(policy_spec, wrapper):
    """A fresh step-width policy of a spec_widths result: None (fixed width), SpecPolicy on the StepCost estimates of
    our fixed-shape traces (every slot's rows: trace_users = all slots) or KByLive."""
    if not policy_spec:
        return None
    if policy_spec == "cost":
        model = wrapper.model
        return SpecPolicy(wrapper.spec_widths, cost=StepCost(trace_users=model.rows * model.cols))
    return KByLive(policy_spec)


def spec_plain_step_reason(params, sampler):
    """Why a speculative serving step of requests with these params (UserParams of the live slots) runs as a plain
    decode step instead of a verify step, or None when the verify step serves every one of them. The sampled verify
    (tt/spec_sampling.py sample_verify_targets) draws from the verify rows' candidates; it does not serve:
    - logprobs and penalties (any request, greedy included: a greedy request with penalties takes the penalised
      argmax): their history would have to include the step's own accepted drafts, not wired (they raise there);
    - a sampled request whose top-k is off or beyond MAX_CANDIDATE_TOP_K (TokenSampler.needs_logits): every verify
      row would need the full logits read back (n * cols rows per mesh row, tens of ms per step), which costs more
      than the drafts save; the plain step reads one row per slot."""
    if any(p.logprobs for p in params):
        return "logprobs"
    if any(p.has_penalties for p in params):
        return "penalties"
    if any(sampler.needs_logits(p) for p in params):
        return "top-k off or beyond the candidates"
    return None


@dataclass(frozen=True)
class RowSplitDecision:
    """Row split or slot prefill of a request that can take the row split (Qwen38FlashNextForCausalLM.use_row_split):
    the estimated seconds of both paths (run_config.PREFILL_PATH_COSTS) and of the other chips' recent snapshots a split
    would overwrite; without a snapshot hit (resume 0) it splits, as before the estimates."""

    split: bool
    tokens: int
    resume: int  # where the slot prefill would resume (prefix-snapshot hit; 0: none)
    t_resume: float  # math.inf without a snapshot hit (resume 0)
    t_split: float
    # The split conversation turn's snapshot position (split_snapshot_at), whichever path won:
    # - split True, snapshot > 0: the split stopped here, saved a snapshot, and resumed the rest from it;
    # - split False, snapshot > 0: a conversation turn (vLLM cached >= SPLIT_SNAPSHOT_CACHED_SHARE of it) whose resume
    #   was estimated faster: where the split would have stopped. Informational only, no snapshot is saved;
    # - 0: a whole split, or not a conversation turn.
    # So snapshot > 0 does not mean a snapshot was saved: check split first.
    snapshot: int = 0
    # How many other chips hold recent snapshots a split would overwrite (counted only with a snapshot hit,
    # run_config.RunConfig.split_keep_snapshots_s): the request resumes instead when its extra time is below what
    # rebuilding them would cost (kept_value_s).
    recent_chips: int = 0
    # With recent_chips: the kept snapshots' depth summed over those chips, and the estimated seconds this request
    # loses by resuming instead of splitting (0 when the resume was estimated faster anyway).
    kept_tokens: int = 0
    extra_s: float = 0.0
    # The estimated seconds a split would cost those chips (kept_value_s): it keeps them when extra_s is below this.
    kept_value_s: float = 0.0
    # The split won although the snapshots were worth more, because keeping them would have added more than
    # run_config.RunConfig.split_keep_max_extra_s to this request.
    capped: bool = False

    def __str__(self):
        path = "row split" if self.split else f"resume at {self.resume}"
        if self.split and self.snapshot:
            path += f" to {self.snapshot}, snapshot there, resume the last {self.tokens - self.snapshot}"
        hit = (
            f"snapshot at {self.resume}, {self.tokens - self.resume} tokens left" if self.resume else "no snapshot hit"
        )
        t_resume = f"{self.t_resume:.2f} s" if math.isfinite(self.t_resume) else "n/a"
        kept = ""
        if self.recent_chips:
            what = f"the recent snapshots of {self.recent_chips} other chips ({self.kept_tokens} tokens, worth "
            if self.split:
                kept = f"; splits over {what}{self.kept_value_s:.2f} s, +{self.extra_s:.2f} s estimated to keep)"
                if self.capped:
                    kept += ": over the most a keep may add"
            elif self.extra_s > 0:
                kept = f"; keeps {what}{self.kept_value_s:.2f} s, +{self.extra_s:.2f} s estimated to keep)"
            else:  # the resume was faster anyway: they survive without the keep
                kept = f"; the resume is faster anyway, {what}{self.kept_value_s:.2f} s) survive"
        return f"path {path} ({hit}; estimated resume {t_resume}, row split {self.t_split:.2f} s{kept})"


class Qwen38FlashNextForCausalLM:
    """vLLM-compatible wrapper for Qwen3.8-Flash-Next (text only), one request per chip."""

    # Lane DP (one lane per mesh row) and the model's own RoPE (text only: no M-RoPE deltas, so prefill returns
    # logits only and decode gets no deltas) and sampling (tt/sampling.py; the sampled token's logprob, no top-k
    # logprobs). Prefix caching unless QWEN38_PREFIX_CACHE=0: the KV is per chip (row local), so a hit must land on the
    # row that computed it. Nothing else yet: no vLLM chunked prefill (the model chunks a prompt itself), no async
    # decode.
    model_capabilities = {
        "supports_tt_lane_dp": True,
        "supports_chunked_prefill": False,
        "supports_async_decode": False,
        "supports_prefix_caching": PREFIX_CACHE,
        "has_row_local_kv_cache": PREFIX_CACHE,
        "supports_sample_on_device": True,
        "supports_topk_logprobs": False,
        "supports_model_owned_rope_deltas": True,
        # prefill_forward takes occupied_slots (the slots other live requests hold) and uses the row split when none is.
        "accepts_prefill_occupied_slots": True,
        # After each prefill_forward, row_split_prefilled says whether it took the row split, which overwrites every
        # chip's KV (vllm-tt-plugin must forget the rows' cached prefixes then). row_split_decision has the estimates;
        # its snapshot != 0 does NOT mean a snapshot was saved (a conversation turn that resumed): check .split first.
        "exposes_row_split_decision": True,
        # Speculative decoding with drafts the model makes itself (its MTP head): spec_decode_forward takes the drafts
        # vLLM scheduled and returns each slot's emitted tokens and next drafts (Task 145). Used only when the server
        # passes a --speculative-config; greedy and sampled requests (spec_plain_step_reason: what decodes plainly).
        "supports_model_owned_spec_decode": True,
    }

    def __init__(self, model, per_lane, spec_tokens=0, **kwargs):
        # **kwargs: vLLM's protocol check wants an __init__ that takes vllm_config (see the shim below).
        self.model = model
        self.per_lane = per_lane
        self._decode_trace = None  # SlotDecodeTrace, from the traced warmup
        self.decode_mode = None  # "traced" or "op by op": how the last decode_forward ran (logged when it changes)
        # Token selection on the device as vllm-tt-plugin set it up (can_sample_on_device of its warmup calls, from its
        # sample_on_device_mode); host sampling until a warmup says otherwise.
        self._can_sample_on_device = False
        # Row-split prefill (concurrency 1) for prompts longer than split_min_tokens; QWEN38_ROW_SPLIT=0 turns it off
        # (tt/run_config.py).
        run_config = getattr(getattr(model, "args", None), "run_config", None) or RunConfig.from_env()
        self.split_min_tokens = run_config.split_min_tokens
        self.split_keep_snapshots_s = run_config.split_keep_snapshots_s
        self.split_keep_max_extra_s = run_config.split_keep_max_extra_s
        self.split_keep_reuse = run_config.split_keep_reuse
        self.dram_census = run_config.dram_census
        self._last_census = None
        self.row_split = run_config.row_split
        self.path_costs = rc.PREFILL_PATH_COSTS
        self.row_split_decision = None  # RowSplitDecision of the last use_row_split
        # The prefix-resume plan use_row_split estimated from ({chip slot: ResumePlan}), which the slot prefill then
        # runs: the path is chosen and run from one lookup.
        self._prefix_resume_plan = {}
        self.row_split_prefilled = False  # whether the last prefill_forward took the row split
        self.sampler = TokenSampler(model.vocab)
        self._decode_steps = 0  # sampled decode steps, for the path report every SAMPLING_REPORT_STEPS
        # Speculative decoding (spec_decode_forward): k = vLLM's num_speculative_tokens (0: off), the step widths and
        # their policy (QWEN38_SPEC_POLICY), the verify traces (captured by warmup_model_decode) and the step driver of
        # each mode ({traced: SpecSteps}, built on first use).
        self.spec_tokens = int(spec_tokens or 0)
        self.spec_widths, self._spec_policy_spec = spec_widths(self.spec_tokens, run_config.spec_policy)
        self._verify_traces = {}  # width -> SlotVerifyTrace
        self._spec_steps = {}
        self._spec_joined = set()  # chip slots whose MTP head has its pair at the last prompt position (SpecSteps.join)
        # Chip slots prefilled by a whole row split: the split runs the MTP head over the prompt (the head's KV and QSA
        # state, Qwen38FlashNextModel._split_runs_mtp) but keeps no last prompt residual (mtp_first_draft would fail or
        # read another request's), so no join: the head's last prompt position keeps the split's pad pair, and the
        # slot's drafts come from its verify steps (its first step has none, as every new request's).
        self._spec_no_prompt_pass = set()
        self._spec_drafts = {}  # vLLM slot -> next drafts, from the last step (take_spec_drafts)
        self._spec_plain_reason = None  # why the last speculative step ran plainly (logged when it changes)

    @classmethod
    def fabric_router_config(cls, vllm_config=None):
        """vllm-tt-plugin hook, called before the serving mesh opens: the fabric-2D sparse MoE needs larger fabric
        packets than the default (sparse_moe.fabric2d_router_config), so with QWEN38_SPARSE_FABRIC2D on the mesh opens
        with its router config, as demo.open_galaxy does; None (ttnn's default routers) otherwise."""
        return fabric2d_router_config() if RunConfig.from_env().sparse_fabric2d else None

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len, max_num_seqs=None, **kwargs):
        """vLLM's paged KV pool (per lane) only has to cover the lane's requests; the model keeps its own state."""
        return int(max_model_len) * int(max_num_seqs or 1)

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config,
        mesh_device,
        max_batch_size,
        max_seq_len,
        tt_data_parallel=1,
        optimizations=None,
        spec_tokens=0,
        **kwargs,
    ):
        max_position = served_max_position(hf_config)
        check_serving_config(mesh_device.shape, max_batch_size, max_seq_len, tt_data_parallel, max_position)
        os.environ.setdefault("HF_MODEL", getattr(hf_config, "_name_or_path", None) or DEFAULT_HF_MODEL)
        # hf_config carries the served RoPE (--hf-overrides), which replaces config.json's. max_batch_size of the
        # args counts users per device: one.
        args = Qwen38FlashNextModelArgs(
            mesh_device, max_batch_size=1, max_seq_len=model_seq_len(max_seq_len, max_position), hf_config=hf_config
        )
        model = Qwen38FlashNextModel(
            mesh_device,
            args,
            args.checkpoint(),
            cache_dir=args.weight_cache_path(),
            slot_users=True,
            prefix_snapshots=prefix_snapshots(),
        )
        if spec_tokens:  # vllm-tt-plugin serves speculative decoding: the drafts come from the MTP head
            model.load_mtp(args.checkpoint(), cache_dir=args.weight_cache_path() / "mtp")
        return cls(model, max_batch_size // tt_data_parallel, spec_tokens=spec_tokens)

    def _free_released_slots(self, occupied_slots):
        """Mark free every model slot vLLM no longer holds (occupied_slots: the slots other live requests hold). The
        model is not told when a request finishes, so its slot table would still show it live, and the row split
        refuses to run while another slot is live."""
        held = {self._chip_slot(s) for s in occupied_slots}
        table = self.model.slots
        index = getattr(self.model, "prefix_cache", None)
        for s in range(table.n_slots):
            if s not in held:
                if index is not None and bool(table.live[table.chip(s)]):
                    # Its request just finished: the chip's snapshots were in use until now (a long answer can keep a
                    # chip busy for minutes after its prefill saved them), so they count as recent (use_row_split).
                    index.touch(table.chip(s))
                table.free(s)

    def _chip_slot(self, slot):
        """vLLM's global slot (lane * per_lane + i) -> the model's slot of chip (lane, i)."""
        lane, i = divmod(int(slot), self.per_lane)
        return lane * self.model.cols + i

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """The model holds its own KV / GDN / PLE state per chip; nothing to allocate."""
        return []

    def row_split_mode(self):
        """The row split as it can run (row_split.row_split_mode): 'on', 'off' or 'unsupported(<why>)'; each prefill's
        log line says which path it took."""
        return row_split_mode(self.model, self.row_split)

    def use_row_split(self, prompts, occupied_slots, cached=None):
        """Whether a prefill of prompts {chip slot: tokens} (cached {chip slot: tokens vLLM has cached}; None: none)
        takes the row split: it must be able to (row_split.takes_row_split: one new request, longer than
        split_min_tokens and within the split's padded length, and no other slot in use; occupied_slots: the vLLM
        slots other live requests hold, None: unknown, so no split), and with a prefix-snapshot hit
        (model.plan_prefix_resume) it must also be estimated faster than the resume (PREFILL_PATH_COSTS) by more than
        the other chips' recent snapshots it would overwrite are worth (kept_value_s). Without a hit it splits. The
        decision and the estimates are kept in row_split_decision."""
        others_live = occupied_slots is None or len(list(occupied_slots)) > 0
        lengths = [int(p.numel()) for p in prompts.values()]
        can = takes_row_split(self.model, lengths, others_live, self.row_split, self.split_min_tokens)
        self.row_split_decision = None
        self._prefix_resume_plan = {}  # never a plan of an earlier call
        if not can:
            return False
        ((slot, tokens),) = prompts.items()
        n = lengths[0]
        resume = 0
        if getattr(self.model, "prefix_cache", None) is not None:
            plan = self.model.plan_prefix_resume(slot, tokens, (cached or {}).get(slot, 0))
            resume = plan.resume
            self._prefix_resume_plan = {slot: plan}  # the slot prefill resumes where this estimate assumed
        model = self.model
        costs = self.path_costs
        # Without a snapshot hit: no resume to estimate (the resume table was measured from snapshots at 8K and deeper,
        # not a prefill from 0), and the split is taken anyway. A miss also keeps no snapshots: it often means the
        # load changed, so the old ones are the least likely to be reused, and its prefill from 0 would hold up every
        # request queued behind it (measured 2026-11-27: a 153 s prefill from 0 to keep another load's snapshots put
        # the first wave's p90 TTFT up from 188 to 298 s).
        t_resume = costs.t_resume(resume, n - resume, model.prefill_chunk) if resume else math.inf
        # The split overwrites every chip's KV. A request with a snapshot hit that is alone on the mesh while other
        # chips hold recent snapshots (a load between two waves: the requests that saved them come back with the same
        # prefixes) may resume instead: a few passes more for it, against every other chip's cache. Each kept snapshot
        # is weighed by what rebuilding it would cost (kept_value_s): it resumes when its extra time is below that.
        recent = {}
        if resume and getattr(model, "prefix_cache", None) is not None and self.split_keep_snapshots_s > 0:
            recent = model.prefix_cache.recent(self.split_keep_snapshots_s, exclude={model.slots.chip(slot)})
        snapshot = self.split_snapshot_at(n, (cached or {}).get(slot, 0))
        if snapshot:
            t_split = costs.t_split(snapshot, model.rows * model.split_chunk)
            t_split += costs.snapshot + costs.t_resume(snapshot, n - snapshot, model.prefill_chunk)
        else:
            t_split = costs.t_split(n, model.rows * model.split_chunk)
        extra_s = max(0.0, t_resume - t_split)
        kept_value_s = self.kept_value_s(recent)
        # Worth it for the cache, and within the most a request may lose to it (requests queued behind it wait too).
        keeps = bool(recent) and extra_s < kept_value_s and extra_s <= self.split_keep_max_extra_s
        split = t_split < t_resume and not keeps
        if keeps and t_split < t_resume:
            # The keep changed the path: the split was faster.
            model.prefix_cache.keep(recent, extra_s)
        elif recent and not split:
            model.prefix_cache.resumed_anyway()
        self.row_split_decision = RowSplitDecision(
            split,
            n,
            resume,
            t_resume,
            t_split,
            snapshot,
            recent_chips=len(recent),
            kept_tokens=sum(recent.values()),
            extra_s=extra_s if recent else 0.0,
            kept_value_s=kept_value_s,
            capped=bool(recent) and split and extra_s < kept_value_s,
        )
        return split

    def kept_value_s(self, recent):
        """Estimated seconds a row split would cost the other chips' recent snapshots ({chip: deepest position}): a
        request that comes back to a chip whose snapshot at q was overwritten prefills those q tokens from 0 in its
        slot (other requests run, so it cannot split); a fresh 50K snapshot weighs ~140 s, a 1K one ~3 s. Each is
        weighted by its expected reuses: split_keep_reuse while fresh, falling linearly with its age to 0 at
        split_keep_snapshots_s (run_config.RunConfig)."""
        prefill_chunk = self.model.prefill_chunk
        index = self.model.prefix_cache
        window = self.split_keep_snapshots_s
        value = 0.0
        for chip, q in recent.items():
            age = index.age(chip, q) or 0.0
            weight = self.split_keep_reuse * max(0.0, 1.0 - age / window) if window > 0 else 0.0
            value += weight * self.path_costs.t_resume(0, q, prefill_chunk)
        return value

    def split_snapshot_at(self, n, cached):
        """Where a row split of an n-token prompt stops to leave a prefix snapshot (0: it splits the whole prompt).

        The split saves no snapshots, so after a split the next turn of the same conversation has none to resume from
        and would split its whole prompt again, every turn (an agentic conversation alone on the mesh: each turn a
        few K tokens on top of 100K+). A turn that vLLM mostly has cached (at least SPLIT_SNAPSHOT_CACHED_SHARE of it:
        it continues an earlier prompt, so a next turn is likely) therefore splits only up to the last prefill_chunk
        position that leaves MIN_RECOMPUTE tokens, snapshots there (Qwen38FlashNextModel.snapshot_slot) and resumes
        the rest (one slot pass): the next turn resumes from the snapshot. Other prompts (a first turn, unrelated
        prompts) split whole: the extra pass would only add to their time to first token."""
        model = self.model
        if getattr(model, "prefix_cache", None) is None or cached < SPLIT_SNAPSHOT_CACHED_SHARE * n:
            return 0
        return (n - MIN_RECOMPUTE) // model.prefill_chunk * model.prefill_chunk

    def _prefill_trace_hit_requests(self):
        """Completed model requests that replayed a prefill trace."""
        stats = self.model.slot_prefill_cache_stats()
        return sum(value["requests"] for key, value in stats.items() if key.endswith(":hit"))

    def _record_serving_prefill(self, requests, hits, row_split):
        """Count incoming requests once, independently of model subcalls."""
        if not 0 <= hits <= requests:
            raise AssertionError(f"Invalid prefill trace hits: {hits}/{requests}")

        stats = getattr(self, "_serving_prefill_stats", None)
        if stats is None:
            stats = {
                "calls": 0,
                "requests": 0,
                "hit_requests": 0,
                "row_split_requests": 0,
            }
            self._serving_prefill_stats = stats

        stats["calls"] += 1
        stats["requests"] += requests
        stats["hit_requests"] += hits
        stats["row_split_requests"] += requests if row_split else 0

        report = {
            **stats,
            "non_hit_requests": stats["requests"] - stats["hit_requests"],
            "request_hit_rate": stats["hit_requests"] / stats["requests"],
            "model_stats": self.model.slot_prefill_cache_stats(),
        }
        logger.info("PREFILL_CACHE_STATS {}", json.dumps(report, sort_keys=True))

    def prefill_forward(
        self,
        tokens,
        page_table,
        kv_cache,
        prompt_lens,
        start_pos=None,
        empty_slots=None,
        occupied_slots=None,
        sampling_params=None,
        **kwargs,
    ):
        """New requests: tokens [k, T] (row i's first prompt_lens[i] tokens are its prompt), empty_slots their vLLM
        slots, start_pos [k] the tokens of each prompt vLLM has cached (prefix caching; 0: none), occupied_slots the
        slots other live requests hold (None: not known) -> [k, 1, vocab] logits of each prompt's last token, in call
        order; with sampling_params (on-device sampling) the sampled first tokens [k] instead, and (tokens, logprobs
        [k]) when a request asks for logprobs."""
        k = tokens.shape[0]
        model = self.model
        track_prefill = callable(getattr(model, "slot_prefill_cache_stats", None))
        hits_before = self._prefill_trace_hit_requests() if track_prefill else 0
        cached = [0] * k if start_pos is None else [int(p) for p in torch.as_tensor(start_pos).reshape(-1)]
        if any(cached) and getattr(model, "prefix_cache", None) is None:
            raise ValueError(
                "prefill must start at position 0: chunked prefill is not supported, and prefix caching is off "
                "(QWEN38_PREFIX_CACHE=0)"
            )
        slots = list(range(k)) if empty_slots is None else [int(s) for s in empty_slots]
        assert len(slots) == k, f"{k} prompts for {len(slots)} slots"
        lengths = [int(n) for n in prompt_lens] if prompt_lens is not None else [tokens.shape[1]] * k
        chip_slots = [self._chip_slot(s) for s in slots]
        prompts = {cs: tokens[i, : lengths[i]].to(torch.long) for i, cs in enumerate(chip_slots)}
        if occupied_slots is not None:
            self._free_released_slots(occupied_slots)
        self._settle_spec()  # the GDN states of earlier verify steps into the live slots before anything else runs
        self._spec_joined.difference_update(chip_slots)  # new requests: the MTP head's pair comes at their first step
        self._spec_no_prompt_pass.difference_update(chip_slots)
        # row_split_prefilled reports the path taken: set once the split (and its snapshot / resume) completed. A split
        # that fails part way leaves it False, and the model's snapshot index was already cleared before the split ran
        # (prefill_slot_split: index.overwritten()), so nothing claims the overwritten KV.
        self.row_split_prefilled = False
        if self.use_row_split(prompts, occupied_slots, dict(zip(chip_slots, cached))):
            # A full prefill on all mesh rows (the prompt is all there, cached tokens included).
            (cs,) = chip_slots
            snapshot = self.row_split_decision.snapshot
            if snapshot:  # a conversation turn: split to the snapshot position, save it, resume the rest from it
                model.prefill_slot_split(cs, prompts[cs][:snapshot])
                model.snapshot_slot(cs)
                logits = model.prefill_slots({cs: prompts[cs]}, start=snapshot)
            else:
                logits = {cs: model.prefill_slot_split(cs, prompts[cs])}
                self._spec_no_prompt_pass.add(cs)
            self.row_split_prefilled = True
            done = f"Prefilled {k} request(s) of {min(lengths)}..{max(lengths)} tokens on all mesh rows (row split) {slots}"
            if any(cached):
                done += f"; prefix cache: vLLM cached {sum(cached)} tokens, the row split recomputed them"
        else:
            # Prefill passes are shared by the call's users, so requests that resume at the same position go together.
            groups = defaultdict(dict)
            for i, cs in enumerate(chip_slots):
                # The plan the path was chosen by (a request alone); otherwise (several requests, no prefix cache)
                # looked up here. The chip's KV and snapshots do not change in between.
                plan = self._prefix_resume_plan.get(cs) or model.plan_prefix_resume(cs, prompts[cs], cached[i])
                if plan.cached > plan.held:
                    logger.warning(
                        f"vLLM slot {slots[i]}: {plan.cached} cached tokens, the chip's KV holds {plan.held}; recomputing"
                    )
                groups[plan.resume][cs] = plan.saves
            logits = {}
            for resume in sorted(groups):
                group = groups[resume]  # {chip slot: its snapshot positions}
                logits.update(model.prefill_slots({cs: prompts[cs] for cs in group}, start=resume, save_at=group))
            done = f"Prefilled {k} request(s) of {min(lengths)}..{max(lengths)} tokens into slots {slots}"
            if any(cached) or len(groups) > 1 or 0 not in groups:
                resumed = sum(resume * len(group) for resume, group in groups.items())
                done += (
                    f"; prefix cache: vLLM cached {sum(cached)} tokens, resumed {resumed}, "
                    f"recomputed {sum(cached) - resumed} of them"
                )
        if self.row_split_decision is not None:
            done += f"; {self.row_split_decision}"
        index = getattr(model, "prefix_cache", None)
        if index is not None and (index.keeps.decisions or index.keeps.free):
            # Running totals on every prefill once a keep happened: a later resume from a kept snapshot shows here
            # (perf/prefix_cache_load/parse_log.py takes the change over a window).
            done += f"; snapshot keeping so far: {index.keeps}"
        dram = dram_line(getattr(model, "mesh", None))
        if dram:  # what serving leaves free (an eager prefill allocates its buffers; DRAM is tight at the 1M context)
            done += f"; {dram}"
        logger.info(done)
        if getattr(self, "dram_census", False):
            groups = census_groups(device_tensor_census(model))
            before = self._last_census if self._last_census is not None else groups
            logger.info(f"DRAM census after the prefill: {census_diff_line(before, groups)}")
            self._last_census = groups
        for s, cs in zip(slots, chip_slots):
            self.sampler.start(s)  # a new request: its seeded generator restarts
            if model.device_sampler is not None:  # and its device seed base (tt/device_sampling.py)
                model.device_sampler.start(divmod(cs, model.cols))
        if sampling_params is None:
            result = torch.stack([logits[cs] for cs in chip_slots])[:, None]
        else:
            params = params_per_slot(sampling_params, k)  # in call order
            out = [
                self.sampler.from_logits(s, params[i], logits[cs], prompts[cs], [])
                for i, (s, cs) in enumerate(zip(slots, chip_slots))
            ]
            result = self._sampled_output([t for t, _ in out], [lp for _, lp in out], params)

        if track_prefill:
            hits = self._prefill_trace_hit_requests() - hits_before
            self._record_serving_prefill(k, hits, self.row_split_prefilled)

        return result

    @staticmethod
    def _sampled_output(token_ids, logprobs, params):
        """Token ids (and logprobs) in vLLM's order -> tokens [n] int32, or (tokens, logprobs [n] fp32) when any entry
        of params (one per slot of the batch, inactive ones included) asks for logprobs: vllm-tt-plugin expects the
        tuple exactly when its enable_log_probs has any True over the whole batch. Slots with no logprob get 0."""
        out = torch.tensor(token_ids, dtype=torch.int32)
        if not any(p.logprobs for p in params):
            return out
        return out, torch.tensor([0.0 if lp is None else lp for lp in logprobs], dtype=torch.float32)

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table=None,
        kv_cache=None,
        sampling_params=None,
        prompt_tokens=None,
        output_tokens=None,
        enable_trace=False,
        **kwargs,
    ):
        """One step of every slot: tokens [N] or [N, 1], start_pos [N] (-1: empty slot), N = lanes x per_lane in
        vLLM's slot order -> [N, 1, vocab] logits in that order; with sampling_params (on-device sampling) the next
        tokens [N] instead (empty slots: 0), and (tokens, logprobs [N]) when a request asks for logprobs.
        prompt_tokens / output_tokens [N, L] (padding -1): the requests' history, for penalties. enable_trace: replay
        the captured decode trace (op by op otherwise, for debugging)."""
        tokens = torch.as_tensor(tokens).reshape(-1)
        start_pos = torch.as_tensor(start_pos).reshape(-1)
        model, rows, cols = self.model, self.model.rows, self.model.cols
        n = start_pos.shape[0]
        self._settle_spec()  # a plain step after verify steps: their GDN states into the live slots first
        grid_tokens = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        chip_of = {}
        for slot in (start_pos >= 0).nonzero().flatten().tolist():
            r, c = divmod(self._chip_slot(slot), cols)
            position = int(model.slots.position[r, c])
            if position != int(start_pos[slot]):
                raise RuntimeError(f"vLLM slot {slot} at position {int(start_pos[slot])}, the model at {position}")
            grid_tokens[r, c] = int(tokens[slot])
            active[r, c] = True
            chip_of[slot] = (r, c)
        self._note_decode_mode(enable_trace)
        if enable_trace and self._decode_trace is None:
            self._decode_trace = SlotDecodeTrace(model)
        trace = self._decode_trace if enable_trace else None
        if sampling_params is None:
            if trace is not None:
                logits = trace.decode(grid_tokens, active)  # [rows, cols, vocab]
            else:
                logits = model.decode_slots(grid_tokens, active)
            out = torch.zeros(n, logits.shape[-1])
            for slot in range(n):
                r, c = divmod(self._chip_slot(slot), cols)
                out[slot] = logits[r, c]
            return out[:, None]
        params = params_per_slot(sampling_params, n)
        requests = {
            chip: SlotRequest(
                slot,
                params[slot],
                None if prompt_tokens is None else prompt_tokens[slot],
                None if output_tokens is None else output_tokens[slot],
            )
            for slot, chip in chip_of.items()
        }
        if trace is not None:
            outputs = trace.decode_outputs(grid_tokens, active)  # owned by the trace: read before the next replay
        else:
            outputs = model.decode_slots_outputs(grid_tokens, active)
        try:
            # With device sampling the device draws the requests it serves; the host samples none of them.
            picked, logprobs = sample_step(outputs, requests, self.sampler, on_device=model.device_sampling)
        finally:
            outputs.close()
        self._decode_steps += 1
        if self._decode_steps % SAMPLING_REPORT_STEPS == 0:
            counts = self.sampler.take_path_counts()
            logger.info(
                f"Sampled decode tokens, last {SAMPLING_REPORT_STEPS} steps: device draw {counts['device']}, greedy "
                f"{counts['greedy']}, candidates "
                f"{counts['candidates']}, full logits {counts['full_needs_logits']} (request parameters) + "
                f"{counts['full_ties']} (bf16 ties at the top-k cut) + {counts['device_full_ties']} (device requests, "
                f"bf16 ties at the top-k cut)"
            )
        token_ids = [picked.get(chip_of.get(slot), 0) for slot in range(n)]
        lps = [logprobs.get(chip_of.get(slot)) for slot in range(n)]
        return self._sampled_output(token_ids, lps, params)

    def _settle_spec(self):
        for steps in self._spec_steps.values():
            steps.settle()

    def _spec_steps_for(self, enable_trace):
        """The step driver of this mode: the captured verify traces (warmup_model_decode) when traced, else eager
        one-pass verifiers of every width."""
        mode = bool(enable_trace)
        if mode not in self._spec_steps:
            if mode:
                missing = [w for w in self.spec_widths if w not in self._verify_traces]
                assert not missing, f"verify traces of widths {missing} not captured: warmup_model_decode(enable_trace)"
                verifiers = {w: self._verify_traces[w] for w in self.spec_widths}
            else:
                verifiers = {w: OnePassVerifier(self.model, w) for w in self.spec_widths}
            self._settle_spec()  # one driver at a time touches the slots
            self._spec_steps[mode] = SpecSteps(self.model, verifiers, make_spec_policy(self._spec_policy_spec, self))
        return self._spec_steps[mode]

    def take_spec_drafts(self):
        """The drafts of the last decode step, {vLLM slot: [draft tokens]} (vllm-tt-plugin hands them to vLLM as the
        requests' speculative tokens of the next step), and forget them."""
        drafts, self._spec_drafts = self._spec_drafts, {}
        return drafts

    def spec_decode_forward(
        self,
        tokens,
        start_pos,
        spec_tokens=None,
        page_table=None,
        kv_cache=None,
        sampling_params=None,
        prompt_tokens=None,
        output_tokens=None,
        enable_trace=False,
        **kwargs,
    ):
        """One speculative step of every slot: tokens [N] (each slot's last token), start_pos [N] (-1: empty slot),
        spec_tokens: per vLLM slot the drafts vLLM scheduled for it (None or [] for none), sampling_params as
        decode_forward's -> (emitted, drafts): per vLLM slot the tokens it emits this step ([] for an empty slot; 1 ..
        drafts + 1 tokens: the plain greedy decode's, or a sampled request's draw by rejection sampling, distributed as
        plain sampled decode's) and the drafts of its next step (also kept for take_spec_drafts). Greedy and sampled
        requests share the verify step; a batch with a request it does not serve (spec_plain_step_reason: logprobs,
        penalties, top-k off or beyond the candidates) takes a plain decode step (decode_forward): one token each, no
        drafts. Without sampling_params the host samples, so the step is plain too and returns decode_forward's logits
        in place of the emitted tokens."""
        assert self.spec_tokens, "spec_decode_forward needs speculative serving (initialize_vllm_model spec_tokens)"
        tokens = torch.as_tensor(tokens).reshape(-1)
        start_pos = torch.as_tensor(start_pos).reshape(-1)
        model, cols = self.model, self.model.cols
        n = start_pos.shape[0]
        live = (start_pos >= 0).nonzero().flatten().tolist()
        params = None if sampling_params is None else params_per_slot(sampling_params, n)
        self._spec_drafts = {}
        no_drafts = [[] for _ in range(n)]
        plain_reason = None if params is None else spec_plain_step_reason([params[s] for s in live], self.sampler)
        if plain_reason != self._spec_plain_reason:  # logged when it changes, not every step
            if plain_reason is not None:
                logger.info(f"Speculative serving: plain decode steps while a request has {plain_reason}")
            else:
                logger.info("Speculative serving: verify steps again")
            self._spec_plain_reason = plain_reason
        if params is None or plain_reason is not None:  # the host samples / the verify step does not serve them
            out = self.decode_forward(
                tokens,
                start_pos,
                page_table,
                kv_cache,
                sampling_params=sampling_params,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                enable_trace=enable_trace,
            )
            if sampling_params is None:  # logits: the caller samples
                return out, no_drafts
            ids = out[0] if isinstance(out, tuple) else out
            return [[int(ids[s])] if s in live else [] for s in range(n)], no_drafts
        self._note_decode_mode(enable_trace)
        steps = self._spec_steps_for(enable_trace)
        inputs, joins, requests = {}, {}, {}
        for slot in live:
            cs = self._chip_slot(slot)
            r, c = divmod(cs, cols)
            position = int(model.slots.position[r, c])
            if position != int(start_pos[slot]):
                raise RuntimeError(f"vLLM slot {slot} at position {int(start_pos[slot])}, the model at {position}")
            drafts = [] if spec_tokens is None or spec_tokens[slot] is None else [int(t) for t in spec_tokens[slot]]
            if cs not in self._spec_joined and cs in self._spec_no_prompt_pass:
                # A whole row split: no last prompt residual to pair with; its first step is a 0-draft row, its later
                # drafts come from the verify steps (the split filled the head's prompt context).
                self._spec_joined.add(cs)
                drafts = []
            elif cs not in self._spec_joined:
                # A new request's first step: the MTP head's pair at its last prompt position first (as the generator's
                # joins), so its next drafts come from a complete head context. vLLM scheduled no drafts for it.
                joins[cs] = int(tokens[slot])
                drafts = []
            inputs[cs] = (int(tokens[slot]), drafts)
            # Keyed by the vLLM slot, as decode_forward's requests: a seeded request draws from one generator whether
            # its step is a verify step or a plain one.
            requests[(r, c)] = SlotRequest(slot, params[slot])
        sampling = VerifySampling(requests, self.sampler)
        if joins:
            steps.join(joins)  # its draft 1 is dropped: this step has no draft of the slot to check it against
            self._spec_joined.update(joins)
        result = steps.step(inputs, sampling=sampling if sampling.active else None)
        emitted, drafts = [[] for _ in range(n)], [[] for _ in range(n)]
        for slot in live:
            emitted[slot], drafts[slot] = result[self._chip_slot(slot)]
            self._spec_drafts[slot] = drafts[slot]
        return emitted, drafts

    def _note_decode_mode(self, enable_trace):
        """Log how decode runs whenever that changes. enable_trace comes from vllm-tt-plugin (its trace_mode "all" or
        "decode_only"); a step without it after the traced warmup runs op by op, which is several times slower."""
        mode = "traced" if enable_trace else "op by op"
        if mode == self.decode_mode:
            return
        self.decode_mode = mode
        self._log_config(enable_trace)
        if enable_trace:
            logger.info("Qwen3.8-Flash-Next decode: replaying the captured decode trace")
        elif self._decode_trace is not None:
            logger.warning(
                "Qwen3.8-Flash-Next decode: running op by op (enable_trace=False) although a decode trace was captured"
            )
        else:
            logger.info("Qwen3.8-Flash-Next decode: running op by op (enable_trace=False)")

    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, **kwargs):
        """Run every program variant a prefill can (Qwen38FlashNextModel.warm_up_prefill: every pass length, column and
        QSA chunk shape up to max_seq_len) and one decode step, with pad prompts (no tracing yet), then free the slots.
        A variant first run while the decode traces exist would fail (Qwen38FlashNextModel.ensure_warm). Done once it
        has succeeded; a failed warm-up leaves no user and runs again on the next call."""
        if enable_trace or getattr(self, "already_warmed_up_prefill", False):
            return
        model = self.model
        logger.info("Qwen3.8-Flash-Next warmup: every prefill program variant and one decode step")
        try:
            # Prefill traces are captured in the warm-up (slot prefill passes, row-split steps): the decode programs
            # compile first, and with speculative decoding the verify steps too (below), so that none compiles once a
            # trace exists. (Before, speculative serving skipped the start-up split capture and the first request of
            # each prompt length captured its split traces, 12-17 s each in its TTFT.)
            split_at_startup = model.captures_split_at_startup()
            if getattr(model, "slot_prefill_cache_enabled", False) or split_at_startup:
                if self._decode_trace is None:
                    self._decode_trace = SlotDecodeTrace(model)
                self._decode_trace.warm_up_programs()
                self._decode_trace.prepare_capture_inputs()

            model.warm_up_prefill()
            length = min(PREFILL_CHUNK, model.args.max_seq_len - 1)
            token = model.prefill_slots({0: torch.zeros(length, dtype=torch.long)})[0].argmax()
            active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
            active[0, 0] = True
            tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
            tokens[0, 0] = token
            model.decode_slots(tokens, active)
            # The row-split step traces serving replays: captured now (every variant ran), before the decode traces.
            if split_at_startup:
                if self.spec_tokens:
                    # The verify steps of every width compile now, untraced (their traces are captured with the decode
                    # traces in warmup_model_decode); their SlotVerifyTrace objects also make the split capture keep
                    # room for those traces (split_trace.decode_trace_reserve).
                    self._compile_verify_steps()
                census = census_groups(device_tensor_census(model)) if getattr(self, "dram_census", False) else None
                model.capture_split_traces()
                if census is not None:  # what the captured keys keep allocated, by attribute
                    after = census_groups(device_tensor_census(model))
                    logger.info(f"DRAM census over the start-up split capture: {census_diff_line(census, after)}")
        except BaseException:
            self._release_failed_warmup()
            raise
        finally:
            model.slots.live[:] = False  # the warm-up's pad users, also when it fails
            if getattr(model, "prefix_cache", None) is not None:  # nothing of the warm-up is a prefix of a request
                model.prefix_cache.clear()
        # Exclude startup's dummy prefill from serving measurements.
        reset_stats = getattr(model, "reset_slot_prefill_cache_stats", None)
        if callable(reset_stats):
            reset_stats()
        self._serving_prefill_stats = None
        self.already_warmed_up_prefill = True

    def _compile_verify_steps(self):
        """Make the SlotVerifyTrace of every served step width (each width also captures the sampled verify variant:
        the Gumbel-coupled one with QWEN38_SPEC_GUMBEL, the default, tt/gumbel_coupling.py) and compile its steps,
        untraced (SlotVerifyTrace.compile; no-op for widths already compiled)."""
        if not self._verify_traces:
            self._verify_traces = {w: SlotVerifyTrace(self.model, w, sampled=True) for w in self.spec_widths}
        for trace in self._verify_traces.values():
            trace.compile()

    def _capture_spec_traces(self):
        """The decode and verify traces of speculative serving (spec_trace.warm_up_all: every verify width compiles,
        then the decode traces capture, then the verify traces), after the start-up split traces. When they do not fit
        next to the split traces (the reserve, split_trace.decode_trace_reserve, was too small), the split traces are
        released (their steps run eagerly; the set stays frozen) and the decode and verify traces captured again, so
        the server still starts (as Qwen38FlashNextModel.capture_decode_traces does without speculative decoding)."""
        self._compile_verify_steps()
        try:
            warm_up_all(list(self._verify_traces.values()), self._decode_trace)
        except RuntimeError as err:
            split = getattr(self.model, "split_trace", None)
            if split is None or not split.traces:
                raise
            logger.warning(
                f"decode / verify trace capture failed with {len(split.traces)} row-split trace(s) live ({err}); "
                f"releasing them (row-split steps run eagerly) and capturing again. Raise QWEN38_DECODE_TRACE_RESERVE_MB "
                f"or the trace region."
            )
            split.release()
            for trace in self._verify_traces.values():
                trace.release()
            self._verify_traces = {}
            self._decode_trace.release()
            self._decode_trace = SlotDecodeTrace(self.model)
            self._compile_verify_steps()
            warm_up_all(list(self._verify_traces.values()), self._decode_trace)

    def _release_failed_warmup(self):
        """Release startup traces in dependency order before retrying."""
        if getattr(self.model, "slot_prefill_cache_enabled", False):
            self.model.release_slot_prefill_trace_cache()
        if getattr(self.model, "split_trace", None) is not None:
            self.model.split_trace.release()

        for trace in self._verify_traces.values():
            trace.release()
        self._verify_traces, self._spec_steps = {}, {}
        if self._decode_trace is not None:
            self._decode_trace.release()
            self._decode_trace = None

        self.already_warmed_up_prefill = False

    def sample_on_device_mode(self):
        """Token selection as the server runs it: 'unsupported' (this class declares no device sampling; vllm-tt-plugin
        then refuses a sample_on_device_mode), 'on' when the plugin set it up (can_sample_on_device), else 'off'."""
        if not self.model_capabilities["supports_sample_on_device"]:
            return "unsupported"
        return "on" if self._can_sample_on_device else "off"

    def _log_config(self, enable_trace):
        """The active-configuration line (tt/run_config.py), as every Flash-Next entry point logs it."""
        log_active_config(
            self.model,
            traced=enable_trace,
            sample_on_device=self.sample_on_device_mode(),
            extra={
                "row_split": self.row_split_mode(),
                "split_min_tokens": self.split_min_tokens,
                # What serves the model besides tt-metal: identical switches on other revisions are other runs.
                **serving_revisions(),
            },
        )

    def warmup_model_decode(self, *args, enable_trace=False, **kwargs):
        """With enable_trace, capture the decode trace of every QSA width (SlotDecodeTrace.capture_all), after
        warmup_model_prefill. The first call (traced or not) also waits for the n-gram table preload
        (Qwen38FlashNextModel.wait_for_ngram_preload)."""
        self._can_sample_on_device = bool(kwargs.get("can_sample_on_device", False))
        if not getattr(self, "_waited_for_ngram_preload", False):
            # The end of startup (vllm-tt-plugin's first decode warmup, traced or not): the n-gram table should be in
            # the page cache before the first decode step is served (bounded by QWEN38_NGRAM_PRELOAD_WAIT_S).
            self.model.wait_for_ngram_preload()
            self._waited_for_ngram_preload = True
        if not enable_trace:
            # vllm-tt-plugin warms the decode untraced first, then traced (trace_mode "all"); a server that never
            # traces logs its line at the first decode step (_note_decode_mode).
            return
        check_trace_region(self.model.mesh)  # the spec's trace_region_size against QWEN38_TRACE_REGION_SIZE
        self._log_config(enable_trace)  # at start-up, before the capture
        if self._decode_trace is None:
            self._decode_trace = SlotDecodeTrace(self.model)
        try:
            if self.spec_tokens:  # compiles every width's verify steps, lets the decode trace capture, captures them
                logger.info(
                    f"Qwen3.8-Flash-Next warmup: capturing the decode traces and the verify traces of widths "
                    f"{self.spec_widths} (speculative decoding, k={self.spec_tokens}) of every QSA width"
                )
                self._capture_spec_traces()
            else:
                logger.info("Qwen3.8-Flash-Next warmup: capturing the decode traces of every QSA width")
                self.model.capture_decode_traces(self._decode_trace)  # SlotDecodeTrace.warm_up, after the split traces
            self.model.log_serving_dram()  # every start-up trace is live: the DRAM serving starts with
            if getattr(self, "dram_census", False):  # the baseline the first served prefill is compared with
                self._last_census = census_groups(device_tensor_census(self.model))
                logger.info(f"DRAM census after start-up: tracked {sum(self._last_census.values()) / 2**20:.0f} MiB")
        except BaseException:
            self._release_failed_warmup()
            raise

    # vLLM ``VllmModelForTextGeneration`` protocol shim, as in gemma4's generator_vllm: vLLM has no upstream
    # qwen4_exp model, so its ``runner_type == "generate"`` check inspects this class and looks for these methods.
    # The TT runner only calls prefill_forward / decode_forward, so they are never invoked.
    def embed_input_ids(self, input_ids):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")

    def compute_logits(self, hidden_states, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")
