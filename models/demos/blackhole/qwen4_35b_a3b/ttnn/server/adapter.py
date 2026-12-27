# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""tt vLLM plugin adapter of the Qwen4-35B-A3B MTP V2 ring decode (SERVING track, D-326 / D-330).

One plain class (no Generator base, the qwen38_27b_qb2 / qwen36 pattern) that owns the loop ``MtpV2Model.generate_mtp`` runs in-process:
* build = the demo's SP4 V2 branch (decode_demo.run_mtp_v2) on the mesh the plugin opened; B in (4, 8, 16), k = 1, greedy only;
* prefill = ``driver.prefill_forward(prompt, tag, user=lane)`` per request (serial SP4, first token = the plugin's first output token);
* decode = every step is a [B, 2] verify: ``round(x, d, pos)`` in physical-lane order, the plugin walks acceptance, ``propose_draft_tokens`` commits (``commit(pos, acc)``, ``accepted_counts == 2``) and
  returns the next drafts.  VA (verdict advance) is NOT driven here (D-330 item 4): host-fed rounds, ``QWEN4_VERDICT_ADVANCE=0`` in the catalog;
* plugin slot -> physical lane table (``lanes.LaneTable``): the per-user state is lane-resident, ``slot_remap`` only permutes the table.
Idle lanes run dummy rounds (x = 0, d = 0, parked position).  A row fresh from prefill has ``num_valid_drafts == 0``: its first round is the D-152 forced-reject round (d = 0, drafts are verified, tokens stay exact).
K-F (DFLASH2_PLAN 3.7): ``QWEN4_DFL_K=<K>`` (default off, everything above unchanged) makes every step a ``[B, 1 + K]`` verify and ``propose_draft_tokens`` commit ``accepted_counts`` rows and return ``[B, K]`` drafts; see ``wide.py``.
Nothing here allocates device memory after warmup (D-177): SP4 constants are warmed at ``entry.attach`` (``QWEN4_SP4_EAGER_CONSTS``) and the warmup runs both lane pairs before any trace capture.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import admission as adm
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import boot_facts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.lanes import LaneTable
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PoolFull
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.routing import pick_pair
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import enabled as prefix_enabled

try:
    from vllm.exceptions import VLLMValidationError
except ImportError:  # CPU host tests without vllm

    class VLLMValidationError(Exception):
        def __init__(self, message, *, parameter=None, value=None):
            super().__init__(message)
            self.parameter, self.value = parameter, value


try:
    import ttnn

    _FABRIC = {"config": ttnn.FabricConfig.FABRIC_1D_RING}
except ImportError:  # no ttnn: capability dict only matters on a chip host
    ttnn, _FABRIC = None, None

# S2 window 3 (D-339): the '[qwen4]' INFO lines never reached the server log.  vLLM configures only its own "vllm" logger tree in the EngineCore process (a plain module-name logger gets the root
# logger's WARNING lastResort); a child of "vllm" inherits its handler and INFO level, like the plugin's own lines.
logger = logging.getLogger("vllm.qwen4.adapter")


def prompt_digest(ids) -> str:
    """8 hex chars of the sha1 of the comma-joined token ids: the key that joins a '[qwen4] bind' log line to a client request (s2_client.py computes the same)."""
    return hashlib.sha1(",".join(str(int(t)) for t in ids).encode()).hexdigest()[:8]


ADMITTED_B = (
    4,
    8,
    16,
)  # the validated MTP V2 ring batches (D-330 1): 2 rows per user in the 32-row tile, B > 16 refused
PARK_POS = 0  # position of an idle lane's dummy round (any value in [0, context - 2])
RING_CHIPS = (0, 1, 2, 3)
DRAFT_ZERO_ENV = "QWEN4_DRAFT_ZERO"  # A12 (D-551): 1 = zero the draft chain's pages of a lane at admission (ttnn/draft_zero.py); default 0 = nothing changes
DEFAULT_ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
LANE_BOUND_ENV = "QWEN4_PREFIX_CACHE_LANE_BOUND_IDX"  # 1: the prefix cache runs on the per-lane index SLAB (no QWEN4_PAGED_IDX): a hit is valid only on the donor's lane with the slab untouched since its commit.  Set by window scripts only, never in a serving env
TIP_ENV = "QWEN4_PREFIX_TIP"  # =1: PrefixCache(tip=True), D-633
A12_ENV = "QWEN4_A12_DRAFT_ZERO"  # 1: device-side zero of the draft chain's new pages at admission (needs ``model.zero_draft_pages``); default 0 = nothing changes


def _lens(name, default):
    raw = os.environ.get(name)
    return default if raw is None else tuple(int(x) for x in raw.split(",") if x)


# S1 audit F4: the SP4 chunk width is ceil(n / 128) * 128 (full chunks 4096), so every first-chunk width is 128 .. 4096 step 128 (32 widths): lane 0 warms ALL of them (plus 4100 / 8000 for the multi-chunk path: a continuation chunk of
# width 128 / 3968), the other QSA pair's lane a spread.  Not warmed (compiled on first use, a latency spike of a program build, nothing persistent): the 28 other continuation-chunk widths (prompts > 4096 tokens whose remainder pads to
# 256 .. 3840).  Overrides (comma lists): QWEN4_SERVER_WARMUP_LENS (lane 0) / QWEN4_SERVER_WARMUP_LENS_PAIR (the other pair's lane), e.g. to trade warm-boot seconds against first-use spikes.
WARMUP_LENS = _lens("QWEN4_SERVER_WARMUP_LENS", tuple(range(128, 4097, 128)) + (4100, 8000))
WARMUP_LENS_PAIR = _lens("QWEN4_SERVER_WARMUP_LENS_PAIR", (128, 2048, 4096, 8000))
# D-339 (b5 SP4_FINISH_ALLOC): every OTHER lane (B = 4: lanes 1 and 3) gets one short prefill before the first capture: GdnPrefill.write_lane builds a lane-dependent concat program, and a program first launched after the
# capture is a persistent device allocation the persist_guard prints (window 3: '+12288 B / +4096 B per bank since the previous request' in the first requests that landed on lanes 1 and 3).  Override: QWEN4_SERVER_WARMUP_LENS_LANE (empty = none).
WARMUP_LENS_LANE = _lens("QWEN4_SERVER_WARMUP_LENS_LANE", (128,))
# D-341 (b5 SP4_N_PROGRAMS, optional): every ladder n is ALIGNED (n == its padded width W), but the QSA runs at tp = ceil64(n), so an n in (W-128, W-64] builds its own tp / slice / mask program set (~28 programs) that no aligned
# warmup builds.  QWEN4_SERVER_WARMUP_PARTNERS=1 adds the unaligned partner W - 64 (64, 192, 320, 448, 960, 1984, 4032 for the 7-width ladder) of every lane-0 length that is a multiple of 128 (<= 4096): +7 prefills for that
# ladder.  It prebuilds the biggest class, it does NOT remove the per-n slice / index-block programs of a new prompt length (those are by design built at the first use of each n).
WARMUP_PARTNERS = os.environ.get("QWEN4_SERVER_WARMUP_PARTNERS") == "1"
ROUND_LOG = (
    os.environ.get("QWEN4_SERVER_ROUND_LOG") == "1"
)  # D-339, window only: one INFO line per decode round (live lanes, lanes whose draft was accepted) for the S2 canary attribution
MEDIA_REFUSED = (
    "input_features",
    "input_features_mask",
)  # processor fields of the kinds this server refuses (audio): any non-None entry is a 4xx
TRACE_WARMUP_ROUNDS = 6  # the stage traces and the commit trace capture during the first rounds (round 0 eager)


def bucket_warmup_lens(context):
    """D-343: with ``QWEN4_PF_WIDTH_BUCKETS`` every SP4 chunk runs at a bucket width, so the lane-0 warmup is one prompt per bucket (n = the width) plus the shapes the S1 audit F4 asked for: a full chunk followed by a
    chunk at the smallest bucket, and the longest prompt (context - 2; it pads to the widest width a prompt of this context uses).  Returns (lane 0 lengths, pair-lane lengths) or None when the lever is off.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver

    allb = driver.width_buckets()
    if not allb:
        return None
    full = max(
        w for w in allb if w <= 4096
    )  # the full-chunk width plan_chunks uses (the widest bucket <= the 4096 chunk)
    top = next(
        (w for w in allb if w >= context - 1), allb[-1]
    )  # the widest width one chunk of a prompt of this context pads to
    lens = {w for w in allb if w <= context - 2} | {context - 2}
    if full + allb[0] <= context - 2:
        lens.add(full + allb[0])
    return tuple(sorted(lens)), tuple(sorted({allb[0], min(top, full)}))


def boot_lengths(max_model_len, exhaustive_to=32768):
    """Prompt lengths the boot checks replay.  Up to ``exhaustive_to`` every length (as before).  Above it the all-n replay is O(n^2 / 4096) (P5 T5: ~2 min of CPU at 1M for ``plan_chunks`` alone): a plan depends on n through the
    chunk count and the tail, so take the first four chunks and the last two (slot end) with every tail within 1 of a multiple of 128 (bucket / alignment edges), plus max_model_len - 1.
    """
    mml = int(max_model_len)
    if mml <= exhaustive_to:
        return range(1, mml)
    last = (mml - 1) // 4096
    ns = {mml - 1, 1}
    for k in (0, 1, 2, 3, last - 1, last):
        for m in range(0, 4097, 128):
            ns.update(n for n in (k * 4096 + m - 1, k * 4096 + m, k * 4096 + m + 1) if 0 < n < mml)
    return sorted(ns)


def check_width_buckets(max_model_len):
    """Boot check (``initialize_vllm_model``): with the buckets on, EVERY admissible prompt (1 .. max_model_len - 1 tokens) must plan inside its slot, else a request would die with PromptTooLong at runtime."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver

    if not driver.width_buckets():
        return
    slot_rows = int(max_model_len) + driver.DECODE_WINDOW
    for n in boot_lengths(max_model_len):
        try:
            driver.plan_chunks(n, 4096, slot_rows)
        except ValueError as e:
            raise ValueError(
                f"QWEN4_PF_WIDTH_BUCKETS={sorted(driver.width_buckets())} does not fit max_model_len {max_model_len}: a prompt of {n} tokens: {e}"
            ) from e


def max_servable_context():
    """S4 (b) / P4 T3: the largest ``max_model_len`` the SP4 QSA prefill can serve.  Composite (``QWEN4_PF_QSA_ROWS`` unset): its block mask is ``qsa_prefill.BLK_COLS`` wide and needs ``ctx // 4 + TILE < BLK_COLS`` compressed
    rows for a pool of ``ctx = context + 128`` rows, so with BLK_COLS = 4096 the bound is context 16127 -> 16000 (a multiple of 128): 16384 is NOT servable (``chunk_violation`` refuses every prompt above 2051 tokens).
    Rows path (``QWEN4_PF_QSA_ROWS=1``, ``qsa_rows``): no block mask, so the bound is the probed tier (``qsa_rows.PROBED_CONTEXT``, 131072; raised with each tier's window up to the program's 1 << 20), and with the six
    base chunk widths a tier above 16384 must be a multiple of 4096 (an other tail pads past the slot: ``check_width_buckets`` refuses it at boot).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_rows
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import BLK_COLS, TILE, rows_enabled

    if rows_enabled():
        return qsa_rows.PROBED_CONTEXT
    ctx_max = (BLK_COLS - 1 - TILE) * 4 + 3  # block_rows = ctx // 4 + TILE <= BLK_COLS - 1
    return (ctx_max - driver.DECODE_WINDOW) // 128 * 128


def check_context_admissible(max_model_len):
    """Boot check (``initialize_vllm_model``): replay ``prefill_admissible`` over EVERY prompt length 1 .. max_model_len - 1 (microseconds each); the first refusal is a configuration error, not a request error."""
    for n in boot_lengths(max_model_len):
        why = prefill_admissible(n, max_model_len)
        if why:
            raise ValueError(f"max_model_len {max_model_len}: a prompt of {n} tokens is not admissible: {why}")


def prefill_admissible(n, context, chunk=4096, start=0, splits=()):
    """D-348: None when a prompt of ``n`` tokens can be prefilled, else the reason.  Host replay of the SP4 planner (``driver.plan_chunks`` on the slot) and of every device-op precondition of its QSA chunks
    (``qsa_prefill.chunk_violation``): a violated one is a TT_FATAL inside the prefill, which kills the whole EngineCore (S2 window 7: n = 4097).  Costs microseconds, touches no device.
    P3: ``start`` = the prefix-cache resume position, ``splits`` = extra chunk ends (T1b); for a ``start`` on the cold grid the chunks are a suffix of the cold plan's, so this is the cold answer.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import chunk_violation

    ctx = int(context) + driver.DECODE_WINDOW  # the QSA pool rows of one user (model_build: ctx = context + 128)
    try:
        plan = driver.plan_chunks(int(n), chunk, ctx, start=int(start), splits=splits)
    except ValueError as e:  # PromptTooLong, an empty prompt, a bucket list that cannot hold the chunk
        return str(e)
    for c in plan:
        why = chunk_violation(c.start, c.n_real, ctx)
        if why:
            return f"chunk {c.index} (positions {c.start}..{c.end - 1}): {why}"
    return None


class Qwen4RequestError(VLLMValidationError, ValueError):
    """A request this server cannot serve (HTTP 4xx), raised before any device state changes."""


def _spec():
    from vllm_tt_plugin import spec_decode

    return spec_decode


def chunked_enabled() -> bool:
    """D-628: ``QWEN4_CHUNKED_PREFILL=1`` AND the prefix cache AND ADM-2 (the hold carries the request's full prompt and the plugin passes ``request_ids``): the plugin may then split a long prompt into chunks and run decode steps between them."""
    return os.environ.get("QWEN4_CHUNKED_PREFILL", "0") == "1" and prefix_enabled() and adm.enabled()


def _vocab_size() -> int:
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    return int(CFG.vocab_size)


class _Chunked:
    """A prefill under way between two ``prefill_forward`` calls: the lane it holds, its prefix handle, the resumable driver job and the full prompt (from the admission hold).  (A plain class: the host tests load this module without registering it in ``sys.modules``, which ``@dataclass`` needs under ``from __future__ import annotations``.)"""

    __slots__ = ("lane", "tag", "h", "job", "ids", "nxt")

    def __init__(self, lane, tag, h, job, ids):
        self.lane, self.tag, self.h, self.job, self.ids = lane, tag, h, job, ids
        self.nxt = None  # where the SCHEDULER's next call for this request starts (it can lag the job: a resident hit resumes the job past the scheduler's first cuts)


class Qwen4MTPForCausalLM:
    _dz = None  # A12: ``draft_zero.DraftZero`` iff QWEN4_DRAFT_ZERO=1 (class default: flag off never sets or reads anything else)
    _wide = None  # K-F: ``wide.WideState`` iff QWEN4_DFL_K=<K> (class default: flag off = the width-2 path, nothing of wide.py is read)
    _carry = (
        _sel
    ) = None  # K-F: a folded commit (pos, adv) waiting for the next round; the previous round's prefetched candidate tables

    # ---- vLLM inspects this protocol before selecting the TT loader; execution is through prefill_forward / decode_forward
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the TT plugin prefill_forward/decode_forward interface")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use the TT plugin prefill_forward/decode_forward interface")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("The decode owns the LM head and the (greedy) sampling")

    model_capabilities = {
        "supports_spec_decode": True,
        "spec_requirements": ("device_propose", "hidden_feed"),
        "spec_hidden_handoff": ("on_device",),
        "supports_async_decode": False,  # sync scheduling: commit + next drafts inside propose_draft_tokens (host gap ~1.3-2.3 ms, HOST_GAP_MEMO)
        "output_tokens_per_step": 1,
        "supports_sample_on_device": True,  # prefill / verify return token ids (greedy); sampled requests are refused at admission
        "max_device_top_k": 1,
        "supports_device_penalties": False,
        "supports_device_grammar": False,
        # P3h: off = SP4 starts at position 0 only (D-330 6); QWEN4_PREFIX_CACHE=1 = the paged prefix cache resumes at a record (``confirm_prefix_cache_hit`` tells the scheduler what it will really skip)
        "supports_prefix_caching": prefix_enabled(),
        "supports_chunked_prefill": chunked_enabled(),  # D-628: off = every prompt is one call (the call as before)
        **(
            {"prefill_next_token_ids": True} if chunked_enabled() else {}
        ),  # the plugin tells an intermediate chunk from the last (next token id vs -1)
        "supports_multimodal_prefill_resume": False,
        "fabric_config": _FABRIC,
        **({"confirms_prefix_cache_hits": True} if prefix_enabled() else {}),
        # ADM-2: the plugin asks ``admit_request`` before it schedules a prefill, WAITs instead of refusing, passes ``request_ids`` to ``prefill_forward`` (needs the prefix cache: the gate pins its chains)
        **({"gates_admission": True} if prefix_enabled() and adm.enabled() else {}),
    }
    decode_input_update_contract = 1  # every input is staged from the host each step

    # ------------------------------------------------------------------------------------------------------------------ config time
    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        """Config-time plan; never raises, never touches devices."""
        sd = _spec()
        if max_num_seqs not in ADMITTED_B:
            return sd.SpecReject(
                reason=f"max_num_seqs={max_num_seqs}: validated MTP V2 ring batches are {ADMITTED_B} (2 rows per user in the 32-row tile, B > 16 refused)"
            )
        plan = cls._spec_plan_wide(sd, int(max_num_seqs), requested_k)  # K-F: None unless QWEN4_DFL_K is set
        if plan is not None:
            return plan
        return sd.SpecPlan(
            effective_k=1,  # k = 1: the plugin admits requested_k >= 1 and reduces to 1
            lanes_per_request=2,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,  # the draft layer's KV / state is model-owned and allocated at build
            accept_modes=("argmax_ids",),
            drafter_state="internal",
            supports_narrow_decode=False,
        )

    @classmethod
    def _spec_plan_wide(cls, sd, B, requested_k):
        """K-F: the plan of ``QWEN4_DFL_K=<K>`` (None when the flag is off).  effective_k = K (the plugin needs ``requested_k >= K``: it publishes effective_k as num_speculative_tokens and reserves K + 1 lookahead rows),
        lanes_per_request = 1 + K rows of the tile, ``k_by_rows`` from QWEN4_DFL_KBR (the per-concurrency draft cap, FlashSpec's K by c).  Never raises: a bad value is a SpecReject.
        """
        try:
            k = wide.dfl_k()
            if k is None:
                return None
            kbr = wide.parse_kbr(os.environ.get(wide.ENV_KBR), k, B)
        except ValueError as e:
            return sd.SpecReject(reason=str(e), supported_k=tuple(range(1, wide.k_max(B) + 1)))
        supported = tuple(range(1, wide.k_max(B) + 1))
        if k > wide.k_max(B):
            return sd.SpecReject(
                reason=f"{wide.ENV}={k}: {B} users x {1 + k} rows = {B * (1 + k)} > the {wide.rows_limit()}-row tile limit",
                supported_k=supported,
            )
        if int(requested_k) < k:
            return sd.SpecReject(
                reason=f"{wide.ENV}={k} needs num_speculative_tokens >= {k} (effective_k above the request is refused), got {requested_k}",
                supported_k=supported,
            )
        return sd.SpecPlan(
            effective_k=k,
            lanes_per_request=1 + k,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,  # the drafter's KV / ring is model-owned and allocated at build (K-E)
            accept_modes=("argmax_ids",),
            drafter_state="internal",
            supports_narrow_decode=False,
            **({"k_by_rows": kbr} if kbr else {}),
        )  # fmt: skip

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len=None, max_num_seqs=1, **kwargs):
        """The KV is model-owned and sized at build (one pool slot per lane): vLLM only does admission accounting, so offer every lane its full context."""
        n = int(max_num_seqs) * int(max_model_len)
        pages = os.environ.get("QWEN4_PAGED_KV_PAGES")
        # P3h: the pool may hold more than one slab; vLLM's own hash cache must not forget what the model's index still holds (an answer is only ever <= its proposal)
        return max(n, 2 * int(pages) * PAGE) if prefix_enabled() and pages else n

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        return None  # the plugin's homogeneous default; the allocation below is a sentinel

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        if tuple(mesh_device.shape) != (1, len(RING_CHIPS)) or tt_data_parallel != 1:
            raise ValueError(
                f"Qwen4 needs one MeshShape(1, {len(RING_CHIPS)}) ring and tt_data_parallel 1, got {tuple(mesh_device.shape)} / {tt_data_parallel}"
            )
        if max_batch_size not in ADMITTED_B:
            raise ValueError(f"max_num_seqs {max_batch_size} not in {ADMITTED_B}")
        if prefix_enabled():
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv

            if not paged_kv.enabled():
                raise ValueError(
                    f"QWEN4_PREFIX_CACHE=1 needs {paged_kv.ENV}=1 (the prefix cache shares KV pages of the paged pool)"
                )
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx

            lane_bound = os.environ.get(LANE_BOUND_ENV, "0") == "1"
            if paged_idx.enabled() and lane_bound:
                raise ValueError(
                    f"{LANE_BOUND_ENV}=1 is the form WITHOUT the paged index; {paged_idx.ENV}=1 is set: unset {LANE_BOUND_ENV}"
                )
            if lane_bound and adm.enabled():
                raise ValueError(
                    f"{LANE_BOUND_ENV}=1 with {adm.ENV}=1: the admission gate promises the pages of the pinned hit chain, the lane-bound slab guard may serve less of it (the lane's slab is not the chain's)"
                )
            if not paged_idx.enabled() and not lane_bound:
                raise ValueError(
                    f"QWEN4_PREFIX_CACHE=1 needs {paged_idx.ENV}=1: the index keys are a per-lane slab, a prefix hit shares KV pages by id but not index rows, and any request that touches the lane's slab "
                    f"between the donor's commit and the hit silently changes what the hit reads (W-A v3d A8 H1; REQ_A8_LANE_SLAB_GENERATION.md).  The lane-bound form is reachable only with {LANE_BOUND_ENV}=1 "
                    f"(window scripts)"
                )
        elif adm.enabled():
            raise ValueError(
                f"{adm.ENV}=1 needs QWEN4_PREFIX_CACHE=1 (the admission gate pins the prefix cache's chains)"
            )
        limit = max_servable_context()
        if (
            max_seq_len % 128 or not 256 <= max_seq_len <= limit
        ):  # SP4 SlotTable / plan_chunks need a multiple of 128 (driver.py); S4: the upper bound is the QSA prefill block mask (``max_servable_context``), no longer a build_driver constant
            raise ValueError(
                f"max_model_len {max_seq_len}: need a multiple of 128 in 256..{limit} "
                + (
                    "(P4: the rows path is cleared up to qsa_rows.PROBED_CONTEXT, raised with each tier's window)"
                    if limit > 16000
                    else "(S4: the SP4 QSA prefill block mask is {} pool rows wide at most, qsa_prefill.BLK_COLS; a longer tier needs QWEN4_PF_QSA_ROWS=1, the P4 index-rows path)".format(
                        limit + 128
                    )
                )
            )
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import levers

        levers.check_levers(max_batch_size)  # D-330 5: a stale catalog fails the boot
        check_width_buckets(max_seq_len)  # D-343: every prompt length must plan inside its slot at the bucket widths
        check_context_admissible(
            max_seq_len
        )  # S4: ... and every chunk of every prompt must satisfy the QSA prefill op preconditions (a tier that would 4xx every long prompt is refused at boot)
        if dram.enabled():
            dram.check(
                cls.model_options(max_batch_size, max_seq_len)
            )  # pool + slab + arena + the rest fit the catalog's free DRAM per chip, before anything is loaded
        if (
            wide.spec_k() is not None
        ):  # K-S: the drafter's own refusals (B, K, checkpoint dir, taps) before the multi-minute build, not after it
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build

            spec_build.check_boot(max_batch_size, wide.spec_k())
        return cls._build(hf_config, mesh_device, max_batch_size, max_seq_len)

    @staticmethod
    def model_options(B, context):
        """The demo's SP4 V2 ring options (built directly, never through ``ModelOptions.best()``: that sets device_feed / early_positions, which the MTP round refuses; levers come from the catalog env)."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M

        return M.ModelOptions(
            live=B,
            context=context,
            split_trace=True,
            use_trace=True,
            share_qsa_inputs=True,
            ple_mode=os.environ.get("QWEN4_PLE_MODE", "pread"),
            mtp_lanes=True,
            ring_devices=len(RING_CHIPS),
            mesh_chips=RING_CHIPS,
        )  # device_feed / early_positions off: the round feeds x | d from the host

    # PLE gather mode: ``pread`` + WILLNEED, not ``mmap``.  This path builds ModelOptions directly (it never goes
    # through ``ModelOptions.best``) and does NOT set ``ple_warm``, so the 41 GB ngram table is not held resident:
    # on a box where other jobs own most of RAM ``mmap`` first-touches a fresh 2 MB page-cache folio per gathered
    # row and maps it into the process (ttnn/ple_host.py), which costs 150-210 ms per 512-row round and grows RSS
    # ~1 GB per round, while ``pread`` + ``posix_fadvise(WILLNEED)`` does the same 512 rows in ~4.5 ms (0.1-0.7 ms
    # once resident) with RSS flat.  Measured on the four-chip box 2026-12-24 with both paths on the same ids.
    # ``QWEN4_PLE_MODE=mmap`` restores the old gather (the right choice only when the table IS resident).

    VISION = False  # the image-capable subclass (server/vlm.py) sets True: the tower (device by default, host by QWEN4_VISION_TOWER=host) is loaded once at build

    @classmethod
    def _make_vision(cls, mesh=None):
        """``vision`` object of an image-capable entry (PLUGIN_INTERFACE.md section 8): ``encode(pixel_values, grid_thw) -> bf16 [N, 2048]``, ``build(ids, grids, features, context=) -> VisionPrompt``.
        ``QWEN4_VISION_TOWER`` (D-419): unset or ``device`` = the V3 device tower, which runs on ``mesh`` (weights + every row bucket's programs are loaded here, at build, before any decode capture, D-177; its defaults are the validated
        configuration C1, see vision_device.py); ``host`` = the host tower V2 (the explicit opt-out).  This is the one place the TIS / vLLM catalog entry reads the choice (it does not go through launch.py).
        """
        if not cls.VISION:
            return None
        from models.demos.blackhole.qwen4_35b_a3b import vision

        tower = os.environ.get("QWEN4_VISION_TOWER", "device")
        if tower not in ("host", "device"):
            raise ValueError(f"QWEN4_VISION_TOWER is 'device' (default) or 'host', got {tower!r}")
        if tower == "device":
            from models.demos.blackhole.qwen4_35b_a3b.vision_device import DeviceVisionEncoder

            return SimpleNamespace(
                encode=DeviceVisionEncoder.load(mesh, os.environ["QWEN4_VISION_ROOT"]).encode,
                build=vision.build,
                runs=vision.media_runs,
            )
        from models.demos.blackhole.qwen4_35b_a3b.vision_encoder import VisionEncoder

        t0 = time.perf_counter()
        enc = VisionEncoder.load(
            os.environ["QWEN4_VISION_ROOT"], dtype=torch.bfloat16, threads=2
        )  # HF snapshot dir with the shards, 0.89 GB host RAM
        logger.info(
            "[qwen4] vision tower loaded: host SDPA tower (V2), %s, %.1f s",
            os.environ["QWEN4_VISION_ROOT"],
            time.perf_counter() - t0,
        )
        return SimpleNamespace(encode=enc.encode, build=vision.build, runs=vision.media_runs)

    @classmethod
    def _build(cls, hf_config, mesh, B, context):
        """The demo's SP4 V2 branch (decode_demo.run_mtp_v2) on the plugin's mesh.  Not called by the host tests."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

        wide_on = (
            wide.spec_k() is not None
        )  # K-H: K >= 2 = the W-row model (no in-model MTP head: the drafts come from the drafter), K = 1 / unset = today's V2 round
        if wide_on:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan

            wide_plan.apply_env()  # QWEN4_WIDE = K + 1 and QWEN4_QSA_INDEX_K2=1 (K-D audit F1) BEFORE the layers are built; the server path does not go through apply_lever_defaults
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel as MtpV2Model  # noqa: F811

        gdn_p3.configure()  # before the layer modules import gdn_step
        opts = cls.model_options(B, context)
        ms = msl.MeshSlices(mesh, RING_CHIPS)
        hooks = M.RingHooks(cluster_axis=1, topology=ttnn.Topology.Ring, reduce_memory_config=ttnn.DRAM_MEMORY_CONFIG)
        fkw, holder = entry.sp4_build_kw(ms, RING_CHIPS, draft=not wide_on)
        ms.install()
        try:
            model = MtpV2Model(
                mesh, CFG, os.environ.get("QWEN4_WEIGHTS_ROOT", DEFAULT_ROOT), chip=RING_CHIPS[0], layer_ids=list(range(40)),
                options=opts, hooks=hooks, log=lambda s: logger.info("  %s", s), **fkw,
            )  # fmt: skip
        finally:
            ms.uninstall()
        logger.info(
            "[qwen4] SP4 SDPA chunks: causal %s, masked %s (QWEN4_PF_SDPA_CHUNK / QWEN4_PF_MASK_CHUNKS; D-337: 256 / 256 clashes with the decode persistent L1)",
            os.environ.get("QWEN4_PF_SDPA_CHUNK", "256 (default)"),
            os.environ.get("QWEN4_PF_MASK_CHUNKS", "256,128 (default)"),
        )
        driver, io = entry.attach(model, mesh, ms, RING_CHIPS, holder, ttnn.Topology.Ring, chunk=4096, max_ctx=context)
        if boot_facts.on():
            paged = getattr(model, "paged", None)
            boot_facts.note(
                logger,
                mesh,
                "model_built",
                pool_layers=boot_facts.pool_layers(model),
                pages=getattr(paged, "n_pages", None),
            )
        drafter = carry = None
        if (
            wide_on
        ):  # K-S: the mesh drafter on the model's mesh, the per-chunk ring hook armed, the ring carry for the prefix records (spec_build.py); the drafter must exist before the first capture
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import spec_build

            drafter, carry = spec_build.attach(model, mesh, driver, B, wide.spec_k())
        boot_facts.note(logger, mesh, "drafter_built")
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP

        logger.info(
            "[qwen4] persistent L1 vs the GDN CB region: %s", CP.check_persistent_l1(boot_facts.views(mesh, ttnn)["L1"])
        )
        prefix = cls._make_prefix(model, driver, context, draft=carry) if prefix_enabled() else None
        if boot_facts.on():
            boot_facts.note(
                logger, mesh, "prefix_ready", budget=boot_facts.budget_terms(dram, cls.model_options(B, context))
            )
        return cls(
            model,
            driver,
            io,
            B,
            context,
            mrope=_uses_mrope(hf_config),
            ms_cls=msl.MeshSlices,
            vision=cls._make_vision(mesh),
            prefix=prefix,
            drafter=drafter,
        )

    @staticmethod
    def _make_prefix(model, driver, context, draft=None):
        """QWEN4_PREFIX_CACHE=1: shared pages of the model's own PagedKV + ``QWEN4_PREFIX_RECORD_SLOTS`` (197) device records of the SP4 backend's carries on the cold plan's chunk grid.  The slots are allocated at the warmup
        (``DeviceRecordStore.prepare``, before any capture).  Not called by the host tests."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as drv
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.records import DeviceRecordStore
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache

        paged = getattr(model, "paged", None)
        if paged is None:
            raise ValueError("QWEN4_PREFIX_CACHE=1 needs QWEN4_PAGED_KV=1 (no paged KV on this build)")
        if adm.enabled():
            adm.check_pool_holds_a_request(paged, context)
        slots = dram.slots()
        salt = f"{os.environ.get('QWEN4_WEIGHTS_ROOT', DEFAULT_ROOT)}|{context}".encode()
        return PrefixCache(
            paged,
            salt,
            arena_slots=slots,
            store=DeviceRecordStore(driver.backend, slots, draft=draft),
            grid=drv.grid_chunk(4096),
            tip=os.environ.get(TIP_ENV, "0")
            == "1",  # D-633: a record at the last full page of every prompt (off the grid): the next turn resumes there, not at the 4096 point below it
            slab_guard=os.environ.get(LANE_BOUND_ENV, "0")
            == "1",  # the per-lane index slab: a hit only where the lane still holds the chain
        )

    # ------------------------------------------------------------------------------------------------------------------ instance
    def __init__(
        self,
        model,
        driver,
        io,
        B,
        context,
        *,
        mrope=True,
        ms_cls=None,
        vision=None,
        prefix=None,
        drafter=None,
        **vllm_kwargs,
    ):
        # **vllm_kwargs: vLLM's ``is_vllm_model`` (interfaces_base) needs ``__init__`` to accept ``vllm_config``; without it ModelConfig refuses
        # ``--runner generate`` whenever this class is what an architecture resolves to (the bare arch registered by hand, VLLM_PLUGINS="").  Never
        # passed on the TT path (the plugin builds the model through ``initialize_vllm_model``); accepted and ignored.
        self.model, self.driver, self.io, self.B, self.context = model, driver, io, int(B), int(context)
        self.paged = getattr(
            model, "paged", None
        )  # P1: ``paged_kv.PagedKV`` (QWEN4_PAGED_KV=1) or None = the static slab
        self.prefix = prefix  # P3h: ``prefix_cache.PrefixCache`` over ``self.paged`` (QWEN4_PREFIX_CACHE=1) or None = every prefill starts at 0
        # A12 (``QWEN4_A12_DRAFT_ZERO=1``, default off): the draft chain's rows of every NEW page of a request and the lane's draft page are zeroed on the device before the first prefill chunk (b5, p3/P3_DRAFT_ZERO_SPEC_v1.md).
        # The model supplies ``zero_draft_pages(lane, lo, hi)`` (logical pages [lo, hi) of the lane's owner pair + the lane's draft page; lo == hi == 0: the draft page only); a build without it refuses the flag at construction.
        self._a12 = None
        if os.environ.get(A12_ENV, "0") == "1":
            zero = getattr(model, "zero_draft_pages", None)
            if self.paged is None or zero is None:
                raise ValueError(
                    f"{A12_ENV}=1 needs the paged KV pool and a model with zero_draft_pages(lane, lo, hi) (b5's device-side draft zero, branch ssinghal/qwen4-35B-p1-a12): this build has "
                    + ("no paged KV" if self.paged is None else "no such method")
                )
            self._a12 = lambda b, fresh: zero(b.user, *(fresh or (0, 0)))
        if prefix is not None and prefix.kv is not self.paged:
            raise ValueError("the prefix cache must be built over the model's own PagedKV")
        # ADM-2: ``admission.AdmissionGate`` (QWEN4_ADMISSION=1): holds a lane + pages + the hit chain per admitted request until ``prefill_forward(request_ids=)`` binds it
        self.gate = (
            adm.AdmissionGate(prefix, self.context, self._occupied_lanes, **adm.from_env())
            if prefix is not None and adm.enabled()
            else None
        )
        self.mrope, self._ms_cls = bool(mrope), ms_cls
        # A12: built (and its flag rows created) here, before any trace capture; flag off = this branch never runs
        if os.environ.get(DRAFT_ZERO_ENV, "0") == "1":
            from models.demos.blackhole.qwen4_35b_a3b.ttnn import draft_zero

            self._dz = draft_zero.DraftZero(model, io, lanes_per_pair=self.B // 2)
            self._dz.warm()
            if (
                self._a12 is None
            ):  # one admission hook (the driver's ``on_reserve``): b5's DraftZero behind it; both flags on = A's ``model.zero_draft_pages``
                self._a12 = self._zero_fresh
        self.vision = vision  # None: a text-only entry (media is a 4xx)
        self._S_lane = np.zeros(
            self.B, dtype=np.int64
        )  # rope shift S = -rope_delta of the image request in each PHYSICAL lane (0 = text): lane-resident like the rest of the state, so slot_remap never moves it
        self.lanes = LaneTable(self.B)
        self._tags: dict[int, str] = {}  # physical lane -> request tag bound in the SP4 driver
        self._chunk: dict[
            str, _Chunked
        ] = {}  # D-628: request id -> its prefill under way (a lane in here is bound but not decoding)
        self._pending = None  # the round awaiting its commit (propose_draft_tokens)
        self._seq = 0
        self._calls = (
            0  # prefill_forward calls (a bind line names its call: rows of one call were prefilled back to back)
        )
        self._live_log = None  # live-lane set of the last decode round (logged when it changes)
        self._warmed_prefill = False
        self.stats = SimpleNamespace(rounds=0, prefills=0, flushes=0)
        k = (
            wide.dfl_k()
        )  # K-F: QWEN4_DFL_K=<K>, default off (``_wide`` stays the class default None and no line below runs)
        if k is not None:
            self._wide = wide.WideState(self.B, k, model, drafter)
            if wide.step_timing():
                self._wide.timer = wide.RoundTimer(time.perf_counter, logger.info)
                if (
                    getattr(model, "phase_s", False) is None
                ):  # the model's own launch / read phases (mtp_v2._ph), logged per (n, pair split)
                    model.phase_s = {}
            if self.paged is not None:
                from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import EXTRA

                if EXTRA < wide.required_extra(
                    k
                ):  # the pool maps tokens + EXTRA rows per lane: a K-draft round writes W = 1 + K rows
                    raise ValueError(
                        f"{wide.ENV}={k}: paged_kv.EXTRA = {EXTRA} < {wide.required_extra(k)} rows past a request's last token (a round writes {1 + k} rows): K-D raises EXTRA from the flag"
                    )
        elif drafter is not None:
            raise ValueError(f"drafter= given but {wide.ENV} is not set")

    def confirm_prefix_cache_hit(self, token_ids, mm_items, num_computed_tokens):
        """The scheduler's question (``confirms_prefix_cache_hits``): of vLLM's ``num_computed_tokens`` hash hit, how many will this model really skip?  Pure and idempotent (no request id, no abort notice): the answer is
        a prediction, ``PrefixCache.begin`` serves what is resident when the prefill runs and counts any shortfall as ``phantom``.  An image request never resumes (its rows are not content-keyed).
        """
        if self.prefix is None or mm_items:
            return 0
        return self.prefix.confirm(token_ids, int(num_computed_tokens))

    def _occupied_lanes(self):
        """Lanes with pages mapped (a live request or a prefill under way): what the admission gate counts as taken (read from the pool, so a concurrent bind is never invisible)."""
        h = self.paged.h
        return [p * h + u for p, pool in enumerate(self.paged.pools) for u in range(h) if pool.mapped[u]]

    # ADM-2: the plugin's admission gate (capability ``gates_admission``); the methods are published as bound methods like ``confirm_prefix_cache_hit``
    def admit_request(self, request_id, prompt_token_ids, max_tokens, mm_items=()):
        """ADMIT (a hold exists: lane of ``pair``, pages, the hit chain pinned) or WAIT (nothing exists, nothing evicted); idempotent per ``request_id``.  ``hit_tokens`` is what the prefill will skip: the scheduler must start the request there."""
        r = self.gate.admit(str(request_id), prompt_token_ids, max_tokens, mm_items)
        ple = getattr(
            self.driver, "ple", None
        )  # D-798: the suffix rows of an admitted request are gathered NOW (the scheduler's
        if (
            ple is not None and r.verdict == adm.ADMIT
        ):  # queue time before chunk 0 hides the gather that chunk 0 would wait on)
            try:
                ple.prefetch(prompt_token_ids, int(r.hit_tokens))
            except (
                Exception
            ) as e:  # noqa: BLE001 - a prefetch is an optimization: the chunk's own lookup is the fallback
                logger.warning("[qwen4] PLE prefetch for %s skipped: %r", request_id, e)
        return r

    def release_admission(self, request_id):
        self.gate.release(str(request_id))

    def begin_pass(self):
        self.gate.begin_pass()

    def validate_admissible(self, prompt_len, max_tokens):
        """Static impossibility (pure): why a request can never be admitted, else None."""
        return self.gate.inadmissible(int(prompt_len), max_tokens)

    def _sync(self):
        """Host fence on the mesh (the demo's ``entry._sync``): ``io`` is None in the host tests."""
        if self.io is not None:
            self.io.sync()

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """Sentinel: the KV / state is model-owned (allocated at build, D-177: nothing is allocated later)."""
        return [(None, None)] * int(num_layers)

    # ------------------------------------------------------------------------------------------------------------------ warmup
    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, *args, **kwargs):
        """SP4 on every chunk width and BOTH lane pairs, before any decode trace is captured (the plugin's order = the product 'sp4_first' order, D-177)."""
        if self._warmed_prefill:
            return
        pair = max(1, self.B // 2)
        t0, done = time.perf_counter(), 0
        lens0 = WARMUP_LENS + (
            tuple(w - 64 for w in WARMUP_LENS if w % 128 == 0 and w <= 4096 and w - 64 not in WARMUP_LENS)
            if WARMUP_PARTNERS
            else ()
        )
        lens_pair, bw = WARMUP_LENS_PAIR, bucket_warmup_lens(self.context)
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as _drv

        logger.info(
            "[qwen4] SP4 width buckets %s (QWEN4_PF_WIDTH_BUCKETS; [] = the natural 128-aligned widths)",
            list(_drv.width_buckets()),
        )
        if (
            bw is not None and os.environ.get("QWEN4_SERVER_WARMUP_LENS") is None
        ):  # D-343: exactly the bucket widths (the lens env keeps the last word)
            lens0 = bw[0]
            if os.environ.get("QWEN4_SERVER_WARMUP_LENS_PAIR") is None:
                lens_pair = bw[1]
        plan = [(0, lens0), (pair, lens_pair)] + [(ln, WARMUP_LENS_LANE) for ln in range(self.B) if ln not in (0, pair)]
        for (
            lane,
            lens,
        ) in plan:  # lane // (B / 2) = QSA pair; D-339: every lane runs write_lane once before the first capture
            for n in sorted({min(n, self.context - 2) for n in lens}):
                t1 = time.perf_counter()
                try:
                    self._bind_and_prefill(lane, [1 + (i % 1000) for i in range(n)])
                except Exception as e:  # D-337: S2 window 2 died here with no hint of the width; name it, still raise
                    logger.error(
                        "[qwen4] prefill warmup FAILED: lane %d n=%d (prefill #%d, %.1f s in): %s",
                        lane,
                        n,
                        done + 1,
                        time.perf_counter() - t0,
                        str(e)[:300],
                    )
                    if hasattr(e, "add_note"):
                        e.add_note(f"qwen4 warmup_model_prefill: lane {lane}, n={n}, prefill #{done + 1}")
                    raise
                self._release_lane(lane)
                done += 1
                logger.info(
                    "[qwen4] warmup prefill lane %d n=%d: %.2f s (#%d)", lane, n, time.perf_counter() - t1, done
                )
        if self.prefix is not None and hasattr(self.prefix.store, "prepare"):
            self.prefix.store.prepare()  # P3h-4: the record slots (shapes of the last warmup prefill's carries) + one snapshot / restore round trip, before any trace capture (D-177)
        self.model.reset_state()  # whole batch: allowed here, nothing is live (also zeroes the MTP draft layer)
        self._sync()
        self._warmed_prefill = True
        logger.info(
            "[qwen4] prefill warmup: %d SP4 prefills (lane 0: %d lengths, lane %d: %d, the other %d lane(s): %d each) in %.1f s",
            done,
            len(lens0),
            pair,
            len(lens_pair),
            self.B - len({0, pair}),
            len(WARMUP_LENS_LANE),
            time.perf_counter() - t0,
        )

    def warmup_model_decode(self, kv_cache=None, enable_trace=False, *args, **kwargs):
        """Idle rounds: round 0 compiles eagerly, the first rounds capture the stage traces and the commit trace."""
        if not self._warmed_prefill:
            self.warmup_model_prefill()
        if self._wide is not None:  # K-F
            return self._warmup_decode_wide(enable_trace)
        z = np.zeros(self.B, dtype=np.int64)
        for _ in range(TRACE_WARMUP_ROUNDS if enable_trace else 1):
            self._round(z, z, np.full(self.B, PARK_POS, dtype=np.int64), np.zeros(self.B, dtype=bool))
            self._commit(np.zeros(self.B, dtype=bool))
        if enable_trace:
            self.model.reset_state()
            self._sync()

    # ------------------------------------------------------------------------------------------------------------------ prefill
    def prefill_forward(
        self,
        tokens,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        start_pos=None,
        empty_slots=None,
        request_ids=None,
        **kwargs,
    ):
        self._flush()
        N = int(tokens.shape[0])
        ends = (
            [int(tokens.shape[1])] * N if prompt_lens is None else [int(x) for x in np.asarray(prompt_lens).reshape(-1)]
        )
        starts = [0] * N if start_pos is None else [int(x) for x in np.asarray(start_pos).reshape(-1)]
        slots = list(range(N)) if empty_slots is None else [int(s) for s in empty_slots]
        if len(ends) != N or len(slots) != N:
            raise ValueError(f"prefill_forward: {N} rows, prompt_lens {len(ends)}, empty_slots {len(slots)}")
        if self._chunk_rows(request_ids, kwargs, N):
            return self._prefill_chunked(tokens, N, ends, starts, slots, request_ids, kwargs)
        for i in range(N):  # all checks before the first lane is touched
            if starts[i] != 0 and self.prefix is None:
                raise Qwen4RequestError(
                    f"prefill resumes from position {starts[i]}: SP4 starts at 0 (prefix cache and chunked prefill are off)"
                )
            if (
                not 1 <= ends[i] <= self.context - 1
            ):  # vLLM admits 1..max_model_len - 1; a prompt of context - 1 needs no decode round (the cap is max_model_len)
                raise Qwen4RequestError(
                    f"prompt of {ends[i]} tokens: need 1..{self.context - 1} (max_model_len {self.context})"
                )
            if not 0 <= starts[i] < ends[i]:  # at least the last token is always computed
                raise Qwen4RequestError(f"prefill resumes from position {starts[i]} of a prompt of {ends[i]} tokens")
            if not 0 <= slots[i] < self.B:
                raise ValueError(f"empty slot {slots[i]} outside 0..{self.B - 1}")
            why = prefill_admissible(ends[i], self.context)
            if why:  # D-348: a request-level error here, not a TT_FATAL in the device op
                raise Qwen4RequestError(f"prompt of {ends[i]} tokens cannot be prefilled: {why}")
        media = self._media(
            kwargs, N
        )  # after the admission check above: an inadmissible n (placeholders included) never reaches the encoder
        for i in media:
            # the cache never answers for a request with an image (confirm_prefix_cache_hit): a resume here is a scheduler bug
            if starts[i]:
                raise Qwen4RequestError(f"an image request cannot resume from position {starts[i]}")
        vps = {}
        for i in media:  # the encoder runs here, on the request thread, before any lane is touched
            t1 = time.perf_counter()
            ids_i = [int(t) for t in tokens[i, : ends[i]]]
            vps[i] = self._vision_prompt(ids_i, *media[i])
            logger.info(
                "[qwen4] vision row=%d/%d n=%d digest=%s img_tokens=%d S=%d encode=%.2f s",
                i + 1, N, len(ids_i), prompt_digest(ids_i), len(vps[i].lanes), vps[i].shift, time.perf_counter() - t1,
            )  # fmt: skip
        first = [None] * N
        self._calls += 1
        idss = [[int(t) for t in tokens[i, : ends[i]]] for i in range(N)]
        holds = self._take_holds(
            request_ids, N
        )  # ADM-2: row -> the admission hold (pair, rows, pinned chain) the gate made for it
        try:
            if self.prefix is not None:
                self._route(slots, idss, starts, vps, holds)
            rows = [(self.lanes.lane[slots[i]], idss[i]) for i in range(N)]
            pending = self._begin_rows(rows, starts, vps, holds) if self.prefix is not None else {}
        finally:  # every held row has its lane's own pages by now (or the call failed): the hold is over, its pin is given back if begin did not
            for x in holds.values():
                self.gate.release(x.rid)
        try:
            for i in range(N):
                lane, ids_i = rows[i]
                tag, h = pending.get(i, (None, None))
                if h is None and i not in pending:
                    self._release_lane(
                        lane
                    )  # a preempted / resumed request re-prefills into a lane that may still be bound
                t1, live_before = time.perf_counter(), sorted(self._tags)
                first[i] = self._bind_and_prefill(
                    lane, ids_i, vps.get(i), tag=tag, h=h, reserve=holds[i].tokens if i in holds else None
                )
                pending.pop(i, None)  # committed: from here on the row is a live request, not an open handle
                self._S_lane[lane] = vps[i].shift if i in vps else 0
                # D-339 (canary attribution): which request (digest) took which slot / lane / QSA pair, in which prefill call and decode round, with which lanes already live
                logger.info(
                    "[qwen4] bind call=%d row=%d/%d slot=%d lane=%d pair=%d n=%d digest=%s round=%d live_before=%s %.2f s",
                    self._calls, i + 1, N, slots[i], lane, lane // max(1, self.B // 2), len(ids_i), prompt_digest(ids_i), self.stats.rounds, live_before, time.perf_counter() - t1,
                )  # fmt: skip
                self._l1_note(f"after bind call={self._calls} n={len(ids_i)}")
                if h is not None:
                    logger.info(
                        "[qwen4] prefix call=%d row=%d/%d lane=%d pair=%d n=%d hit=%d digest=%s",
                        self._calls, i + 1, N, lane, h.pair, len(ids_i), h.start, prompt_digest(ids_i),
                    )  # fmt: skip
        except BaseException:
            # the failing row (its handle is already aborted) and the rows never reached: their pages and slots go back
            for i, (_, h) in pending.items():
                if h is not None:
                    self.prefix.abort(h)
                self.paged.release(rows[i][0])
            raise
        self._sync()  # S1 audit F3: the host-visible fence entry.prefill_batch has after its prefill loop
        ids = torch.tensor(first, dtype=torch.int32).reshape(N, 1)
        deltas = torch.tensor(
            [vps[i].delta if i in vps else 0 for i in range(N)], dtype=torch.int64
        )  # the M-RoPE delta per request (<= 0; 0 for text)
        return (ids, deltas) if self.mrope else ids

    def _media(self, kwargs, N):
        """Rows that carry a media item -> (items, placeholder offsets, lengths); audio / a stripped payload / a text-only entry are 4xx.

        ``items`` = the request's items in ITEM order: ``(kind, pixels, grid)`` with ``kind`` ``"image"`` or
        ``"video"``; images first, then videos (the prompt order is recovered from the pad runs).
        """
        for name in MEDIA_REFUSED:
            if any(v is not None for v in (kwargs.get(name) or ())):
                raise Qwen4RequestError(f"{name}: only images and videos are served")
        pv, grid = kwargs.get("pixel_values"), kwargs.get("image_grid_thw")
        vpv, vgrid = kwargs.get("pixel_values_videos"), kwargs.get("video_grid_thw")
        offs, lens = kwargs.get("mm_placeholder_offsets"), kwargs.get("mm_placeholder_lengths")
        rows = {}
        for i in range(N):
            items = []
            for pixels, grids, kind in ((pv, grid, "image"), (vpv, vgrid, "video")):
                if pixels is None or pixels[i] is None:
                    continue
                if self.vision is None:
                    raise Qwen4RequestError(f"{kind}s are not enabled on this entry")
                if grids is None or grids[i] is None or len(pixels[i]) != len(grids[i]):
                    raise Qwen4RequestError(f"one {kind} with its pixels and grid per item")
                for p, g in zip(pixels[i], grids[i]):
                    # The runner aligns every field with the request's media features.  A video-only
                    # feature therefore carries ``pixel_values=[None]`` / ``image_grid_thw=[None]``
                    # (and an image-only feature has the equivalent video holes); those are not items.
                    if p is None and g is None:
                        continue
                    if p is None or g is None:
                        raise Qwen4RequestError(f"one {kind} with its pixels and grid per item")
                    items.append((kind, p, g))
            if items:
                rows[i] = (items, None if offs is None else offs[i], None if lens is None else lens[i])
        return rows

    def _vision_prompt(self, ids, items, offs, lens):
        """Encode every item (one tower call per item: each stays inside the device ladder) and build the
        ``VisionPrompt``: the pad runs' grids and the feature rows follow the PROMPT order, not the item
        order, so a mixed prompt's positions and features line up with its pads."""
        try:
            feats = torch.cat(
                [self.vision.encode(torch.as_tensor(p), torch.as_tensor(g).reshape(-1)) for _, p, g in items]
            )
        except ValueError as e:  # the tower refuses the item (shape / size): the client's
            raise Qwen4RequestError(str(e)) from e
        plan = self.vision.runs(
            ids,
            [g for kind, _, g in items if kind == "image"],
            [g for kind, _, g in items if kind == "video"],
        )  # a run / item mismatch here is an engine error (the processor and the adapter disagree)
        try:
            vp = self.vision.build(ids, plan.run_grids, feats[plan.rows], context=self.context)
        except ValueError as e:  # a prompt the engine cannot place (aspect / index block / features): the client's
            raise Qwen4RequestError(str(e)) from e
        if offs is not None and lens is not None:
            # the plugin's per-item placeholder ranges, in PROMPT order: every item's pads lie inside its
            # range (an image's range IS its pads; a video's range starts at its leading timestamp text)
            pads = {}
            for item, (start, stop) in zip(plan.item_of_run, plan.spans):
                pads.setdefault(item, []).extend(range(start, stop))
            order = sorted(pads, key=lambda item: pads[item][0])
            if len(order) != len(items) or len(offs) < len(order):
                raise ValueError(
                    f"{len(order)} media items in the prompt vs {len(items)} items / {len(offs)} placeholder ranges"
                )
            for k, item in enumerate(order):
                o, l = int(offs[k]), int(lens[k])
                span = pads[item]
                if items[item][0] == "image":
                    if span != list(range(o, o + l)):
                        raise ValueError(
                            f"image pads {span} != the plugin's placeholder [{o}, {o + l})"
                        )  # processor / encoder disagree: engine error
                elif not (o <= span[0] and span[-1] < o + l):
                    raise ValueError(
                        f"video pads [{span[0]}, {span[-1]}] outside the plugin's placeholder [{o}, {o + l})"
                    )
        return vp

    def _shifts(self, live_lane, deltas):
        """The per-lane rope shifts the next round runs with: a live lane keeps its request's S, an idle / parked lane (its dummy round sits at PARK_POS, P - S would be negative) gets 0; the model is touched only when
        that differs from what it holds, so a text-only batch never reaches it.  ``deltas`` (plugin ``rope_deltas_all_users``, slot order, None = unknown) is only cross-checked.
        """
        if deltas is not None and (self._S_lane.any() or any(d for d in deltas if d is not None)):
            for slot, d in enumerate(deltas):
                if d is not None and -int(d) != int(self._S_lane[self.lanes.lane[slot]]):
                    raise ValueError(
                        f"rope delta {int(d)} of slot {slot} != the shift {int(self._S_lane[self.lanes.lane[slot]])} of its lane"
                    )
        eff, cur = np.where(live_lane, self._S_lane, 0), getattr(
            self.model, "rope_shifts", None
        )  # cur None == all zero
        if not (np.array_equal(cur, eff) if cur is not None else not eff.any()):
            self.model.set_rope_shifts(eff)

    def _take_holds(self, request_ids, N):
        """ADM-2: the admission holds of this call's rows (``request_ids`` = one per row, the runner's ``row_req_ids``); {} without the gate.  A row without a hold takes the inline path (ADM-1 routing, ``PoolFull`` = a request error)."""
        if self.gate is None or request_ids is None:
            return {}
        ids = list(request_ids)
        if len(ids) != N:
            raise ValueError(f"prefill_forward: {N} rows, request_ids {len(ids)}")
        taken = {i: self.gate.take(str(rid)) for i, rid in enumerate(ids)}
        return {i: x for i, x in taken.items() if x is not None}

    def _place(self, slots, targets, others):
        """ADM-2: put row i of ``targets`` ({row: pair}, from the holds) on an idle lane of its pair.  The rows' previous requests are being replaced, so their lanes are idle first; a row already on its pair keeps its lane,
        the others swap labels with the idle slot of the lowest free lane of their pair (``LaneTable.to_lane``).  ``others`` = lanes of this call's rows that have no hold (not ours to take).  The gate counted a lane per hold,
        so one exists; not finding it is a bug, refused as a request error rather than put on a wrong pair.
        """
        h = self.paged.h
        for i in targets:
            self._release_lane(self.lanes.lane[slots[i]])
        stay = {i for i, p in targets.items() if self.lanes.lane[slots[i]] // h == p}
        taken = set(others) | {self.lanes.lane[slots[i]] for i in stay}
        for i, p in targets.items():
            if i in stay:
                continue
            free = [l for l in range(p * h, (p + 1) * h) if l not in self._tags and l not in taken]
            if not free:
                raise Qwen4RequestError(
                    f"no idle lane on pair {p} for slot {slots[i]} (the admission gate counted one)"
                )
            old = self.lanes.lane[slots[i]]
            self.lanes.to_lane(slots[i], free[0])
            taken.add(free[0])
            logger.info(
                "[qwen4] route call=%d slot=%d lane %d -> %d (pair %d -> %d) by admission hold",
                self._calls, slots[i], old, free[0], old // h, p,
            )  # fmt: skip

    def _route(self, slots, idss, starts, vps, holds=None):
        """ADM-1: the plugin's slot decides the lane and the lane decides the DP pair, but a prefix chain lives on ONE pair.  Put every text row on the pair that serves it best (``routing.pick_pair``: the longest resume among
        the pairs with an idle lane and the pages, the slot's own pair on a tie) by swapping the slot's lane label with an IDLE slot's (``LaneTable.to_lane``): never a lane with a live request, never a lane of another row
        of this call.  Rows with the longest ask choose first.  Nothing fits anywhere: the row stays and ``_begin_rows`` refuses it as before.  ADM-2: a row with an admission hold goes to the pair of its hold (``_place``), first.
        """
        h, pairs = self.paged.h, self.paged.pairs
        holds = holds or {}
        if holds:
            self._place(
                slots,
                {i: x.pair for i, x in holds.items()},
                {self.lanes.lane[slots[i]] for i in range(len(slots)) if i not in holds},
            )
        claimed = {self.lanes.lane[s] for s in slots}  # the lanes of this call's rows are nobody else's to take
        for i in sorted((i for i in range(len(slots)) if i not in vps and i not in holds), key=lambda i: -starts[i]):
            lane = self.lanes.lane[slots[i]]
            info = self.prefix.route_info(idss[i], starts[i], self.context)
            free = [
                [l for l in range(p * h, (p + 1) * h) if l not in self._tags and l not in claimed] for p in range(pairs)
            ]
            usable = [fits and (bool(free[p]) or p == lane // h) for p, (_, fits) in enumerate(info)]
            p = pick_pair([r for r, _ in info], usable, lane // h)
            if p is None or p == lane // h:
                continue
            # a re-prefill of this slot's previous request: its lane goes to the slot that takes the label
            self._release_lane(lane)
            self.lanes.to_lane(slots[i], free[p][0])
            claimed.discard(lane)
            claimed.add(free[p][0])
            logger.info(
                "[qwen4] route call=%d row=%d slot=%d lane %d -> %d (pair %d -> %d) resume=%s",
                self._calls, i + 1, slots[i], lane, free[p][0], lane // h, p, [r for r, _ in info],
            )  # fmt: skip

    def _begin_rows(self, rows, starts, vps, holds=None):
        """Prefix cache on: open every text row before the first prefill runs (``PrefixCache.begin``: its cached pages are mapped and its record pinned), rows with a hit first so a miss row's reservation cannot evict
        their chain.  A row with an image bypasses the cache.  ``PoolFull`` / any failure gives every opened row back and is a request error.  ADM-2: a row with a hold reserves the hold's rows (not the whole context) and
        takes over its pinned chain; an image row with a hold reserves its pages here too (its entry is ``(None, None)``), so no lane is ever promised twice or not at all.
        """
        pending, lane, holds = {}, None, holds or {}
        try:
            for i in sorted((i for i in range(len(rows)) if i not in vps or i in holds), key=lambda i: -starts[i]):
                lane, ids = rows[i]
                x = holds.get(i)
                self._release_lane(lane)
                if i in vps:
                    self.paged.reserve(lane, x.tokens)
                    pending[i] = (None, None)
                    continue
                tag = self._new_tag()
                kw = {} if x is None else {"pin": x.pin}  # the hold's pinned chain becomes the lane's own references
                h = self.prefix.begin(lane, ids, starts[i], self.context if x is None else x.tokens, req=tag, **kw)
                if self.prefix.tip and (h.start % self.prefix.grid or self._offgrid(h)):
                    # D-633: an off-grid resume / a tip split makes chunks the cold plan never has: replay the device preconditions of every piece on the host (a violation kills the engine); on a refusal
                    # the row is opened again capped to the grid point below (the cold plan's own chunks)
                    why = prefill_admissible(h.n, self.context, start=h.start, splits=self._offgrid(h))
                    if why:
                        logger.warning("[qwen4] tip plan refused for req=%s n=%d start=%d: %s", tag, h.n, h.start, why)
                        self.prefix.abort(h)
                        self.paged.release(lane)
                        cap = h.start // self.prefix.grid * self.prefix.grid
                        h = self.prefix.begin(
                            lane, ids, min(starts[i], cap), self.context if x is None else x.tokens, req=tag
                        )
                        h.positions = [
                            p for p in h.positions if p % self.prefix.grid == 0
                        ]  # the cold plan's own chunks: no tip split for this request
                pending[i] = (tag, h)
        except BaseException as e:
            for i, (_, h) in pending.items():
                if h is not None:
                    self.prefix.abort(h)
                self.paged.release(rows[i][0])
            if isinstance(e, PoolFull):
                raise Qwen4RequestError(f"no KV pages for lane {lane}: {e}") from e
            raise
        return pending

    def _offgrid(self, h):
        """D-633: the record positions of ``h`` that are off the 4096 grid (the tip) = the extra chunk ends of its plan."""
        return tuple(p for p in h.positions if p % self.prefix.grid) if self.prefix is not None else ()

    def _zero_fresh(self, b, fresh):
        """The driver's ``on_reserve(binding, fresh)`` for ``QWEN4_DRAFT_ZERO=1``: ``fresh`` = ``PagedKV.take_fresh`` = the logical pages [lo, hi) newly mapped (None: none; static slab: the lane's whole slot) -> b5's
        ``DraftZero.zero_lane(lane, page_ids)`` (those pages of the lane's pair + the lane's draft scratch page)."""
        new = None
        if self.paged is not None:
            lo, hi = fresh or (0, 0)
            pair, user = self.paged.where(b.user)
            new = [int(p) for p in self.paged.pools[pair].table[user, lo:hi]]
        return self._dz.zero_lane(b.user, new)

    def _new_tag(self):
        tag = f"s{self._seq}"
        self._seq += 1
        return tag

    def _l1_note(self, what, dump=False):
        """D-631 diagnostic: L1 / L1_SMALL allocator state per bank (a prefill program whose static CBs end above the lowest L1 buffer kills the engine); ``dump``: the allocator's buffer list into QWEN4_L1_DUMP_DIR."""
        if self.io is None:
            return
        try:
            import ttnn

            l1 = ttnn.get_memory_view(self.io.mesh, ttnn.BufferType.L1)
            sm = ttnn.get_memory_view(self.io.mesh, ttnn.BufferType.L1_SMALL)
            logger.info(
                "[qwen4] L1 %s: allocated %d B/bank, free %d B, largest free block %d B; l1_small allocated %d B",
                what, l1.total_bytes_allocated_per_bank, l1.total_bytes_free_per_bank, l1.largest_contiguous_bytes_free_per_bank, sm.total_bytes_allocated_per_bank,
            )  # fmt: skip
            boot_facts.note(logger, self.io.mesh, what, bind=True)
            if dump:
                d = os.environ.get("QWEN4_L1_DUMP_DIR", "/tmp")
                ttnn.dump_device_memory_state(self.io.mesh, f"{d}/l1dump_{int(time.time())}_")
        except Exception as e:  # diagnostic only
            logger.warning("[qwen4] L1 note failed: %s", e)

    def _draft_hook_targets(self, lane, h):
        """QWEN4_DRAFT_HOOK_TAIL_ONLY=1: tell the draft hook where this request needs a valid ring (its record positions + n); no handle = every chunk."""
        try:
            hook = self.driver.backend.views[0].g0_tap
            hook.set_targets
        except AttributeError:
            return
        hook.set_targets(lane, None if h is None else list(h.positions) + [h.n])

    def _bind_prepare(self, lane, ids, vision=None, tag=None, h=None, reserve=None):
        """The front half of the bind (pages, slab, the driver keywords) -> (tag, kw).  ``h`` = the open ``PrefixCache`` handle of a row ``_begin_rows`` already reserved the lane for (``tag`` = the one it was opened under); it is committed when the prefill succeeds, aborted when it fails.  ``reserve`` =
        rows of an admission hold (ADM-2); None: the adapter does not know max_tokens at prefill, a lane gets the static slab's capacity (the whole context).
        """
        tag = tag or self._new_tag()
        if self.paged is not None and h is None:
            try:
                self.paged.reserve(lane, self.context if reserve is None else reserve)
            except PoolFull as e:
                raise Qwen4RequestError(f"no KV pages for lane {lane}: {e}") from e
        if h is None and self.prefix is not None:
            self.prefix.slab_invalidate(
                lane
            )  # a prefill the cache did not open rewrites the lane's index slab (a no-op unless the lane-bound guard is on)
        kw = {} if vision is None else {"vision": vision}
        self._draft_hook_targets(lane, h)
        if h is not None:
            kw = dict(
                start=h.start,
                restore=lambda b: self.prefix.restore(h, b),
                on_chunk=lambda b, end: self.prefix.on_chunk(h, end, b),
            )
            if self._offgrid(h):
                kw["splits"] = self._offgrid(
                    h
                )  # D-633: only a tip plan has extra chunk ends (a driver without ``splits`` is the one-argument call as before)
        if self._a12 is not None:
            kw["on_reserve"] = self._a12  # A12: after every page of the lane is mapped, before any chunk
        if reserve is not None:
            kw[
                "reserve_rows"
            ] = reserve  # B-1: the driver grows the lane to the hold's rows, not to the whole slot (the gate's books are for the hold)
        return tag, kw

    def _bind_begin(self, lane, ids, vision=None, tag=None, h=None, reserve=None):
        """D-628: the first half of a chunked bind (``_bind_prepare`` + ``driver.begin_job``) -> (tag, job); the lane is registered so no other request is routed onto it."""
        tag, kw = self._bind_prepare(lane, ids, vision, tag, h, reserve)
        try:
            job = self.driver.begin_job(ids, tag, user=lane, **kw)
        except Exception:
            self._bind_failed(lane, ids, tag, h)
            raise
        self._tags[lane] = tag
        return tag, job

    def _bind_failed(self, lane, ids, tag, h):
        if h is not None:
            self.prefix.abort(h)
        if self.paged is not None:
            self.paged.release(lane)
        self._tags.pop(lane, None)
        logger.error(
            "[qwen4] prefill FAILED: lane %d n=%d tag=%s round=%d", lane, len(ids), tag, self.stats.rounds
        )  # D-339: a raising persist_guard / device error names its lane and width
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as _qp

        logger.error("[qwen4] last pre-indexer L1 probe: %s", _qp.L1_LAST[0])
        self._l1_note("at the prefill failure", dump=True)

    def _bind_done(self, lane, tag, h, res, n=None):
        self._tags[lane] = tag
        if h is not None:
            try:
                self.prefix.commit(h)
            except BaseException:
                self.prefix.abort(h)
                self._release_lane(lane)
                raise
        self.stats.prefills += 1
        tm = getattr(res, "timings", None) or {}
        chunks = [v for k, v in tm.items() if k.startswith("chunk")]
        logger.info(
            "[qwen4] prefill phases lane=%d pre=%.2f begin=%.2f (backend %.2f restore %.2f) chunks=%d sum %.2f finish=%.2f (hand-off %.2f ple %.2f head %.2f req %.2f) total=%.2f s",
            lane, tm.get("pre_s", 0.0), tm.get("begin_s", 0.0), tm.get("backend_begin_s", 0.0), tm.get("restore_s", 0.0),
            len(chunks), sum(chunks), tm.get("finish_s", 0.0), tm.get("ho_layers_s", 0.0), tm.get("ho_ple_s", 0.0), tm.get("head_s", 0.0), tm.get("req_s", 0.0), tm.get("total_s", 0.0),
        )  # fmt: skip
        self._drafter(
            "lane_prefilled", lane, n
        )  # K-S: the lane's draft ring holds the prompt (a cold start otherwise); no-op unless the K-draft drafter has the method
        return int(res.first_token)

    def _bind_and_prefill(self, lane, ids, vision=None, tag=None, h=None, reserve=None):
        """The whole prefill in one call (``_bind_prepare`` + ``driver.prefill_forward``)."""
        tag, kw = self._bind_prepare(lane, ids, vision, tag, h, reserve)
        try:
            res = self.driver.prefill_forward(ids, tag, user=lane, **kw)
        except Exception:
            self._bind_failed(lane, ids, tag, h)
            raise
        return self._bind_done(lane, tag, h, res, len(ids))

    # ------------------------------------------------------------------------------------------------------------------ D-628 chunked prefill
    def _chunk_rows(self, request_ids, kwargs, N):
        """True when this call belongs to the chunked path: chunked prefill is on and a row continues a prefill under way or is an intermediate chunk (the plugin's ``next_token_ids``: the next chunk's first token, -1 on the last)."""
        if not chunked_enabled() or request_ids is None:
            return False
        nxt = kwargs.get("next_token_ids")
        return any(str(r) in self._chunk for r in request_ids) or (
            nxt is not None and any(int(x) >= 0 for x in np.asarray(nxt).reshape(-1))
        )

    def _chunk_drop(self, rid):
        """Give a prefill under way back (stale restart, failure, abort): its job releases the driver lane and pages, the handle is aborted, the lane is free."""
        ent = self._chunk.pop(rid, None)
        if ent is None:
            return
        try:
            ent.job.abort()
        finally:
            if ent.h is not None:
                self.prefix.abort(ent.h)
            if self.paged is not None:
                self.paged.release(ent.lane)
            self._tags.pop(ent.lane, None)

    def _prefill_chunked(self, tokens, N, ends, starts, slots, request_ids, kwargs):
        if self._media(kwargs, N):
            raise Qwen4RequestError("an image request is prefilled whole: chunked prefill serves text rows only")
        nxt = kwargs.get("next_token_ids")
        nxt = None if nxt is None else np.asarray(nxt).reshape(-1)
        self._calls += 1
        holds = self._take_holds(request_ids, N)
        first = [0] * N
        try:
            for i in range(N):
                rid, start, end = str(request_ids[i]), starts[i], ends[i]
                final = nxt is None or int(nxt[i]) < 0
                ent = self._chunk.get(rid)
                if ent is not None and start != ent.nxt:
                    logger.warning(
                        "[qwen4] chunked prefill rid=%s: call resumes at %d, the scheduler was at %d (the job at %d): restarted, the old job is dropped", rid, start, ent.nxt, ent.job.pos
                    )  # fmt: skip
                    self._chunk_drop(rid)
                    ent = None
                if ent is None:
                    ent = self._chunk_begin(i, rid, tokens, start, end, slots[i], holds.get(i), final)
                    ent.nxt = start
                elif [int(t) for t in tokens[i, start:end]] != list(ent.ids[start:end]):
                    self._chunk_drop(rid)
                    raise ValueError(
                        f"chunked prefill rid={rid}: the tokens of [{start}, {end}) differ from the admitted prompt"
                    )
                t1 = time.perf_counter()
                first[i] = self._chunk_step(ent, rid, end, final)
                ent.nxt = end
                logger.info(
                    "[qwen4] chunk call=%d row=%d/%d rid=%s lane=%d [%d, %d) of %d %s %.2f s",
                    self._calls, i + 1, N, rid, ent.lane, start, end, len(ent.ids), "final" if final else "more", time.perf_counter() - t1,
                )  # fmt: skip
        finally:
            for x in holds.values():
                self.gate.release(x.rid)
        self._sync()
        if nxt is not None and (nxt >= 0).any() and (nxt < 0).any():
            # A call that mixes an intermediate chunk with a last chunk is host-sampled by the plugin (an intermediate row must not advance the device RNG), which reads [rows, 1, vocab] logits: the
            # tokens the device already chose go back as one-hot logits (greedy and any temperature pick them; the argmax-only model samples nothing else).
            vocab = getattr(self, "_vocab", None) or _vocab_size()
            lg = torch.zeros(N, 1, vocab, dtype=torch.float32)
            for i in range(N):
                if int(nxt[i]) < 0:
                    lg[i, 0, first[i]] = 1e4
            return (lg, torch.zeros(N, dtype=torch.int64)) if self.mrope else lg
        ids = torch.tensor(first, dtype=torch.int32).reshape(N, 1)
        deltas = torch.zeros(N, dtype=torch.int64)
        return (ids, deltas) if self.mrope else ids

    def _chunk_begin(self, i, rid, tokens, start, end, slot, hold, final):
        """The first call of a request: the full prompt comes from the admission hold (the plugin gives one chunk of it), the lane is routed and its pages / prefix handle opened exactly as for a whole prompt, then the resumable job begins (nothing has run yet)."""
        ids = list(hold.ids) if hold is not None and hold.ids is not None else None
        if ids is None:
            if not final:
                raise Qwen4RequestError("chunked prefill needs the admission hold (the request's full prompt)")
            ids = [int(t) for t in tokens[i, :end]]
        n = len(ids)
        if [int(t) for t in tokens[i, start:end]] != ids[start:end]:
            raise ValueError(
                f"chunked prefill rid={rid}: the tokens of [{start}, {end}) differ from the admitted prompt"
            )
        if not 1 <= n <= self.context - 1:
            raise Qwen4RequestError(f"prompt of {n} tokens: need 1..{self.context - 1} (max_model_len {self.context})")
        if not 0 <= start < end <= n:
            raise Qwen4RequestError(f"prefill chunk [{start}, {end}) of a prompt of {n} tokens")
        if not 0 <= slot < self.B:
            raise ValueError(f"empty slot {slot} outside 0..{self.B - 1}")
        why = prefill_admissible(n, self.context)
        if why:
            raise Qwen4RequestError(f"prompt of {n} tokens cannot be prefilled: {why}")
        holds = {0: hold} if hold is not None else None
        self._route([slot], [ids], [start], {}, holds)
        lane = self.lanes.lane[slot]
        pending = self._begin_rows([(lane, ids)], [start], {}, holds)
        tag, h = pending[0]
        if hold is not None:
            self.gate.release(
                hold.rid
            )  # the lane's own pages are mapped: the hold is over (the finally of the call releases the rest)
        tag, job = self._bind_begin(lane, ids, None, tag, h, hold.tokens if hold is not None else None)
        self._S_lane[lane] = 0
        ent = self._chunk[rid] = _Chunked(lane, tag, h, job, ids)
        logger.info(
            "[qwen4] chunked prefill begin rid=%s slot=%d lane=%d pair=%d n=%d start=%d plan=%s",
            rid, slot, lane, lane // max(1, self.B // 2), n, job.pos, job.boundaries()[:6],
        )  # fmt: skip
        return ent

    def _chunk_step(self, ent, rid, end, final):
        try:
            ent.job.step(end)
            res = ent.job.finish() if final else None
        except BaseException:
            self._chunk.pop(rid, None)
            if not ent.job.closed:
                ent.job.abort()
            self._bind_failed(ent.lane, ent.ids, ent.tag, ent.h)
            raise
        if not final:
            return 0  # an intermediate chunk samples nothing (the runner drops this placeholder)
        self._chunk.pop(rid, None)
        return self._bind_done(ent.lane, ent.tag, ent.h, res, len(ent.ids))

    def _release_lane(self, lane):
        self._S_lane[lane] = 0
        for rid in [r for r, e in self._chunk.items() if e.lane == lane]:
            self._chunk_drop(rid)  # a prefill under way on this lane: aborted, the lane is free
        if self.paged is not None:
            self.paged.release(
                lane
            )  # its pages go back to the pair's free list; the next round's block table / feeds see the lane as empty
        tag = self._tags.pop(lane, None)
        if tag is not None:
            self.driver.release(tag)
        self._drafter("lane_released", lane)  # K-S: DLEN = 0, a request that takes the lane later never sees this ring

    # ------------------------------------------------------------------------------------------------------------------ decode
    def decode_forward(self, tokens, start_pos, page_table=None, kv_cache=None, enable_trace=True, read_from_device=True,
                       sampling_params=None, slot_remap=None, **kwargs):  # fmt: skip
        sd = _spec()
        if "spec_mode" not in kwargs:
            raise ValueError(
                f"Qwen4MTPForCausalLM serves only the [B, {2 if self._wide is None else 1 + self._wide.K}] verify call (supports_narrow_decode is False)"
            )
        if kwargs["spec_mode"] != "argmax_ids":
            raise ValueError(f"spec_mode {kwargs['spec_mode']!r}: only argmax_ids is served")
        if kwargs.get("reload_inputs", True) is not True or "reset_batch" in kwargs:
            raise ValueError(
                f"every input is staged from the host: reload_inputs={kwargs.get('reload_inputs')}, reset_batch={'reset_batch' in kwargs}"
            )
        tokens, start_pos = torch.as_tensor(tokens), torch.as_tensor(start_pos)
        nv, acc_prev = kwargs["num_valid_drafts"], kwargs["accepted_counts"]
        if self._wide is not None:  # K-F: the [B, 1 + K] verify
            return self._decode_wide(tokens, start_pos, nv, acc_prev, slot_remap, kwargs)
        if tuple(tokens.shape) != (self.B, 2) or tuple(start_pos.shape) != (self.B, 2):
            raise ValueError(
                f"verify block must be [{self.B}, 2], got tokens {tuple(tokens.shape)}, start_pos {tuple(start_pos.shape)}"
            )
        sd.check_spec_side_tensors(nv, acc_prev, self.B, 1)
        self._flush()
        self.lanes.remap(slot_remap)
        lv = tuple(int(x) for x in np.flatnonzero(start_pos[:, 0].numpy() >= 0))
        if lv != self._live_log:  # logged on change only: the round at which a request's rows start / stop decoding
            logger.info(
                "[qwen4] live rows %s -> %s (lanes %s) at round %d",
                self._live_log,
                lv,
                [self.lanes.lane[r] for r in lv],
                self.stats.rounds,
            )
            self._live_log = lv
        pos0, live, nvn = start_pos[:, 0].numpy().astype(np.int64), start_pos[:, 0].numpy() >= 0, nv.numpy()
        if live.any() and int(pos0[live].max()) + 2 > self.context:
            raise Qwen4RequestError(f"position {int(pos0[live].max())} + 2 exceeds the context {self.context}")
        x = np.where(live, tokens[:, 0].numpy(), 0).astype(np.int64)
        d = np.where(live & (nvn > 0), tokens[:, 1].numpy(), 0).astype(
            np.int64
        )  # no draft: the dummy d = 0 (forced-reject round, D-152)
        pos = np.where(live, pos0, PARK_POS)
        self._shifts(self.lanes.to_lanes(live), kwargs.get("rope_deltas_all_users"))
        ro, ctx_after = self._round(
            self.lanes.to_lanes(x), self.lanes.to_lanes(d), self.lanes.to_lanes(pos), self.lanes.to_lanes(live)
        )
        self._pending.update(live=live, nv=nvn)
        y = torch.stack([ro.y0, ro.y1], dim=1).numpy().astype(np.int32)  # [B lanes, 2]
        ids = torch.from_numpy(np.ascontiguousarray(self.lanes.to_rows(y)))
        return sd.VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)

    def _round(self, x, d, pos, live_lane=None):
        """``live_lane`` [B lanes] bool: the lanes whose request decodes this round (the others run their dummy round at PARK_POS).  Paged KV needs it (an idle lane must write nowhere and read nothing): required then."""
        if self.paged is not None:
            if live_lane is None:
                raise ValueError("paged KV: every round states which lanes are live")
            lv = np.zeros(
                2 * self.paged.h, dtype=bool
            )  # PagedKV counts pairs x h lanes (B itself when B is even and unbalanced pairs are not configured)
            lv[: self.B] = live_lane
            self.paged.set_live(lv)
        ro, ctx_after = self.model.round(
            torch.as_tensor(x, dtype=torch.int64),
            torch.as_tensor(d, dtype=torch.int64),
            np.asarray(pos, dtype=np.int64),
        )
        self._pending = {
            "ro": ro,
            "ctx_after": ctx_after,
            "pos": np.asarray(pos, dtype=np.int64),
            "lane_of_row": list(self.lanes.lane),
        }
        self.stats.rounds += 1
        return ro, ctx_after

    def _commit(self, acc):
        """Host commit of the pending round: ``acc`` [B lanes] bool.  The PLE n-gram contexts advance first, exactly as ``generate_mtp``."""
        p, B = self._pending, self.B
        host = self.model.parts.ple_host if self.model.uses_ple else None
        if host is not None:
            adv = 1 + acc.astype(np.int64)
            host.contexts[:B] = p["ctx_after"][np.arange(B), adv]
        self.model.commit(p["pos"], acc)
        self._pending = None

    def _flush(self):
        """A round whose propose never ran (every row finished): commit it with no acceptance, so the next round / prefill finds the model idle."""
        if (
            self._wide is not None
        ):  # K-F: nothing accepted = every lane advances one row; a carried (folded) commit is issued now
            return self._flush_wide(carry=True)
        if self._pending is not None:
            self.stats.flushes += 1
            self._commit(np.zeros(self.B, dtype=bool))

    def read_decode_output(self, tt_out, async_read=False, **kwargs):
        return (tt_out, []) if async_read else tt_out  # the verify ids are already on the host

    def process_decode_output_host(self, tt_out, is_tokens=False, **kwargs):
        return tt_out

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        sd = _spec()
        if self._wide is not None:  # K-F: commit accepted_counts rows, return [B, K] drafts
            return self._propose_wide(num_drafts, committed_tokens, accepted_counts)
        sd.check_spec_side_tensors(torch.zeros(self.B, dtype=torch.int32), accepted_counts, self.B, 1, call="propose")
        p = self._pending
        if p is None:  # no verify ran since the last commit (a plain step): nothing to continue
            return sd.DraftOutput(
                draft_token_ids=torch.zeros(self.B, 1, dtype=torch.int32),
                num_valid=torch.zeros(self.B, dtype=torch.int32),
            )
        live, nv = p["live"], p["nv"]
        row_acc = (
            (np.asarray(accepted_counts.numpy()) == 2) & live & (nv > 0)
        )  # the plugin's walk: d accepted iff y0 == d (a dummy d never counts)
        acc = np.zeros(self.B, dtype=bool)
        acc[
            p["lane_of_row"]
        ] = row_acc  # rows -> lanes of THIS round (the table cannot move between decode_forward and propose)
        ro = p["ro"]
        if (
            ROUND_LOG
        ):  # D-339: the acceptance of every live lane in every round (the canary attribution: round alignment of a late-joining user)
            logger.info(
                "[qwen4] round %d live lanes %s accepted lanes %s",
                self.stats.rounds,
                sorted(p["lane_of_row"][r] for r in np.flatnonzero(live)),
                np.flatnonzero(acc).tolist(),
            )
        self._commit(acc)
        nd = (
            torch.where(torch.as_tensor(acc), ro.d1, ro.d0).numpy().astype(np.int32)
        )  # [B lanes] next draft = d of the advanced position
        draft = np.where(live, nd[p["lane_of_row"]], 0).astype(np.int32).reshape(self.B, 1)
        return sd.DraftOutput(
            draft_token_ids=torch.from_numpy(draft), num_valid=torch.from_numpy(live.astype(np.int32))
        )

    # ------------------------------------------------------------------------------------------------------------------ K-F: [B, 1 + K] verify (QWEN4_DFL_K), see wide.py
    def set_draft_ceiling(self, k):
        """The runtime 'use fewer drafts' bound: every proposal offers at most ``k`` drafts per row (0 = none: every step is a nv = 0 verify).  Takes effect at the next propose; a compiled width the rows no longer need is skipped."""
        if self._wide is None:
            raise ValueError(f"{wide.ENV} is not set")
        if not 0 <= int(k) <= self._wide.K:
            raise ValueError(f"draft ceiling {k} outside [0, K={self._wide.K}]")
        self._wide.ceiling = int(k)

    def _note_live(self, live):
        lv = tuple(int(x) for x in np.flatnonzero(live))
        if lv != self._live_log:  # logged on change only (as the width-2 path)
            logger.info(
                "[qwen4] live rows %s -> %s (lanes %s) at round %d", self._live_log, lv, [self.lanes.lane[r] for r in lv], self.stats.rounds
            )  # fmt: skip
            self._live_log = lv

    def _decode_wide(self, tokens, start_pos, nv, acc_prev, slot_remap, kwargs):
        """The plugin's ``[B, 1 + K]`` verify block -> one round at the narrowest compiled width that holds every row's drafts.  Column 0 = x at position p, columns 1..nv = drafts at p + 1 .. p + nv, the columns past nv are the plugin's
        PLACEHOLDER / -1 and reach the model as the dummy 0 (they are never accepted: the walk and ``commit_lengths`` stop at nv).  Returns the argmax ids ``[B, 1 + K]`` (columns past the round's width are 0: never read, the walk counts <= nv + 1).
        Host cost per round is O(B x W) in a handful of numpy ops (no per-row Python); the commit of the previous round rides in the launch (``commit=``) when the model folds it, the feeds go as ONE packed block (``feed=``),
        and the next round's candidate positions / PLE contexts are built inside the launch -> read window."""
        sd, w = _spec(), self._wide
        K, B, T = w.K, self.B, w.timer
        if T is not None:
            T.mark("df_in")
        tokens, start_pos = torch.as_tensor(tokens), torch.as_tensor(start_pos)
        if tuple(tokens.shape) != (B, 1 + K) or tuple(start_pos.shape) != (B, 1 + K):
            raise ValueError(
                f"verify block must be [{B}, {1 + K}] ({wide.ENV}={K}), got tokens {tuple(tokens.shape)}, start_pos {tuple(start_pos.shape)}"
            )
        sd.check_spec_side_tensors(nv, acc_prev, B, K)
        self._flush_wide(
            carry=False
        )  # an uncommitted round is committed as 'nothing accepted'; the carried commit rides in this round
        self.lanes.remap(slot_remap)
        tok, sp, nvn = tokens.numpy().astype(np.int64), start_pos.numpy().astype(np.int64), nv.numpy().astype(np.int64)
        pos0 = sp[:, 0]
        live = pos0 >= 0
        self._note_live(live)
        if (
            live.any() and int(pos0[live].max()) + 2 > self.context
        ):  # the plugin's own limit (last input position <= max_model_len - 2); the W rows past it are mapped (paged_kv.EXTRA >= W, checked at build)
            raise Qwen4RequestError(f"position {int(pos0[live].max())} + 2 exceeds the context {self.context}")
        offered = wide.offered(live, nvn, K)  # [B, K]: the real draft columns
        if (offered & ((tok[:, 1:] < 0) | (sp[:, 1:] != pos0[:, None] + 1 + np.arange(K)[None, :]))).any():
            raise ValueError(
                "verify block: a draft column inside num_valid_drafts must carry a token >= 0 at position p + 1 + j"
            )
        nv_live = np.where(live, nvn, 0)
        width = wide.pick_width(w.widths, 1 + int(nv_live.max()))
        x = np.where(live, tok[:, 0], 0).astype(np.int64)
        d = np.where(offered, tok[:, 1:], 0).astype(np.int64)[:, : width - 1]
        pos = np.where(live, pos0, PARK_POS)
        self._shifts(self.lanes.to_lanes(live), kwargs.get("rope_deltas_all_users"))
        x_l, d_l, pos_l, live_l = (self.lanes.to_lanes(v) for v in (x, d, pos, live))
        commit, self._carry = self._carry, None
        stage, win = None, SimpleNamespace(cand=None)
        host = self.model.parts.ple_host if self.model.uses_ple else None
        if w.feeds:
            adv_prev = commit[1] if commit is not None else np.ones(B, dtype=np.int64)
            stage = wide.FeedStage(
                wide.pack_feed(x_l, pos_l, adv_prev, live_l, self.lanes.to_lanes(nv_live), d_l), width
            )
            sel, self._sel = self._sel, None
            if (
                sel is not None
            ):  # the previous round prefetched the tables of every commit length: lane l continues with candidate ``adv[l]``, valid where its actual position is the candidate's
                stage.prefetched, stage.prefetched_adv = sel.prefetched, sel.adv
                stage.prefetched_ok = live_l & (pos_l == sel.next_pos)

        def window():  # host-only work inside the launch -> read window (hidden behind the device round on a split model)
            t0 = time.perf_counter()
            win.cand = (
                wide.candidates(x_l, d_l, pos_l, host.contexts[:B], width)
                if host is not None
                else (wide.candidates(x_l, d_l, pos_l, np.zeros((B, 0), dtype=np.int64), width)[0], None)
            )
            if stage is not None:
                stage.cand_pos, stage.cand_ctx = win.cand
                if w.prefetch:
                    stage.prefetched_next = self.model.prefetch_candidates(stage)
            if T is not None:
                T.span("overlap", t0, time.perf_counter())

        if T is not None:
            T.mark("launch")
        ro = self._round_wide(
            x_l, d_l, pos_l, live_l, width, commit=commit if w.folds else None, feed=stage, window=window
        )
        if T is not None:
            T.mark("read")
        y = np.asarray(ro.y.numpy() if hasattr(ro.y, "numpy") else ro.y)
        if y.shape != (B, width):
            raise ValueError(f"model.round_wide returned y {y.shape}, expected {(B, width)}")
        cand_pos, cand_ctx = win.cand
        if ro.ctx_after is not None and cand_ctx is not None and not np.array_equal(np.asarray(ro.ctx_after), cand_ctx):
            raise ValueError(
                "model ctx_after differs from the host-derived PLE contexts of the round (wide.candidates)"
            )
        self._pending.update(
            live=live, nv=nv_live, cand_pos=cand_pos, ctx_after=cand_ctx if ro.ctx_after is None else ro.ctx_after,
            prefetched=None if stage is None else stage.prefetched_next,
        )  # fmt: skip
        ids = np.zeros((B, 1 + K), dtype=np.int32)
        ids[:, :width] = self.lanes.to_rows(y.astype(np.int32))
        out = sd.VerifyOutput(spec_mode="argmax_ids", argmax_ids=torch.from_numpy(ids), hidden=None)
        if T is not None:
            ps = getattr(self.model, "phase_s", None)
            ph = {} if not ps else {k: v[-1] for k, v in ps.items() if v}
            if ps:
                ps.clear()
            h = B // 2  # pair 0 = lanes 0..h-1, pair 1 = h..B-1
            T.mark("df_out", int(live.sum()), width, (int(live_l[:h].sum()), int(live_l[h:].sum())), ph)
        return out

    def _round_wide(self, x, d, pos, live_lane, width, commit=None, feed=None, window=None):
        """``_round`` at ``width`` rows: x [B], d [B, width - 1], pos [B] in lane order.  The model returns ``wide.WideOut``.  ``commit`` = (pos, adv) of the previous round for a model that folds it into this round's first programs,
        ``feed`` = the packed ``FeedStage`` for a model that takes it, ``window`` = host work to run between the launch and the read of a model that splits them (else it runs after the round).
        """
        if self.paged is not None:
            lv = np.zeros(2 * self.paged.h, dtype=bool)
            lv[: self.B] = live_lane
            self.paged.set_live(lv)
        xt, dt, pt = (
            torch.as_tensor(x, dtype=torch.int64),
            torch.as_tensor(d, dtype=torch.int64),
            np.asarray(pos, dtype=np.int64),
        )
        kw = {k: v for k, v in (("commit", commit), ("feed", feed)) if v is not None}
        if self._wide.split:
            h = self.model.launch_wide(xt, dt, pt, width=width, **kw)
            if window is not None:
                window()
            ro = self.model.read_wide(h)
        else:
            ro = self.model.round_wide(xt, dt, pt, width=width, **kw)
            if window is not None:
                window()
        self._pending = {
            "ro": ro,
            "ctx_after": ro.ctx_after,
            "pos": np.asarray(pos, dtype=np.int64),
            "lane_of_row": list(self.lanes.lane),
            "width": width,
            "live_lane": np.asarray(live_lane, dtype=bool),
        }
        self.stats.rounds += 1
        self._wide.width_hist[width] += 1
        return ro

    def _commit_wide(self, adv):
        """Host commit of the pending round: ``adv`` [B lanes] in [1, width] = the rows each lane keeps (1 + accepted drafts).  The PLE n-gram contexts advance first, as ``_commit``.  A model that folds the commit gets it with the NEXT
        round (``commit=(pos, adv)``: no launch, no read here; ``_flush`` / ``_apply_carry`` issue it explicitly before a prefill, a warmup end or a shutdown); any other model is committed now.
        """
        p, B = self._pending, self.B
        host = self.model.parts.ple_host if self.model.uses_ple else None
        if host is not None and p["ctx_after"] is not None:
            host.contexts[:B] = wide.select_ctx(p["ctx_after"], adv)
        c = (p["pos"], np.asarray(adv, dtype=np.int64))
        if (
            self._wide.commit_live
        ):  # the real chunked GDN round: a lane that was not live replays no pending record (its table word is 0)
            c += (p["live_lane"],)
        if self._wide.folds:
            self._carry = c
        else:
            self.model.commit_wide(*c)
        self._pending = None

    def _drafter(self, name, *args):
        """K-S (serve_drafter.py): the drafter's optional lane-lifecycle hooks (``lane_prefilled`` / ``lane_released`` / ``warmup`` / ``flush_unproposed``); a no-op without the K-draft state or when the drafter has no such method
        (the toy / test drafters, the width-2 path: nothing of serve_drafter.py is read)."""
        w = self._wide
        fn = getattr(None if w is None else w.drafter, name, None)
        if fn is not None:
            fn(*args)

    def _flush_wide(self, carry):
        """A round whose propose never ran is committed with no acceptance; ``carry``: also issue a carried (folded) commit now (a prefill is about to touch lanes, the warmup / shutdown ends)."""
        if self._pending is not None:
            self.stats.flushes += 1
            p = self._pending
            self._drafter(
                "flush_unproposed", p["ro"], p["live_lane"], p["pos"]
            )  # the ring follows the model by the anchor row (before the commit: the tap slots are the round's)
            self._commit_wide(np.ones(self.B, dtype=np.int64))
        if carry:
            self._apply_carry()

    def _apply_carry(self):
        c, self._carry, self._sel = self._carry, None, None
        if c is not None:
            self.model.commit_wide(*c)

    def _warmup_decode_wide(self, enable_trace):
        """``warmup_model_decode`` for every compiled width: idle rounds capture each width's traces (D-177: nothing allocates after this)."""
        z = np.zeros(self.B, dtype=np.int64)
        for width in self._wide.widths:
            for _ in range(TRACE_WARMUP_ROUNDS if enable_trace else 1):
                commit, self._carry = self._carry, None
                self._round_wide(
                    z,
                    np.zeros((self.B, width - 1), dtype=np.int64),
                    np.full(self.B, PARK_POS, dtype=np.int64),
                    np.zeros(self.B, dtype=bool),
                    width,
                    commit=commit if self._wide.folds else None,
                )
                self._commit_wide(np.ones(self.B, dtype=np.int64))
        self._apply_carry()
        if boot_facts.on():
            boot_facts.note(logger, self.io.mesh, "model_traces")
        self._drafter(
            "warmup", self.model
        )  # K-S: the drafter's eager steps + trace captures AFTER the model's (D-738); it releases every lane when done
        if boot_facts.on():
            boot_facts.note(logger, self.io.mesh, "drafter_traces")
        if enable_trace:
            self.model.reset_state()
            self._sync()
        self._wide.width_hist = {w: 0 for w in self._wide.widths}

    def _propose_wide(self, num_drafts, committed_tokens, accepted_counts):
        """Commit the pending round by the plugin's accepted counts, then draft: ``DraftOutput`` [B, K] (row order) with ``num_valid`` = min(the drafter's own count, the runtime ceiling, ``k_by_rows`` of this step's live rows)."""
        sd, w = _spec(), self._wide
        K, B, T = w.K, self.B, w.timer
        if T is not None:
            T.mark("pr_in")
        if int(num_drafts) != K:
            raise ValueError(f"propose_draft_tokens num_drafts {num_drafts} != {K} ({wide.ENV})")
        sd.check_spec_side_tensors(torch.zeros(B, dtype=torch.int32), accepted_counts, B, K, call="propose")
        p = self._pending
        if p is None:  # no verify ran since the last commit: nothing to continue
            return sd.DraftOutput(
                draft_token_ids=torch.zeros(B, K, dtype=torch.int32), num_valid=torch.zeros(B, dtype=torch.int32)
            )
        live, nv, ro, lor = p["live"], p["nv"], p["ro"], p["lane_of_row"]
        adv_row = wide.commit_lengths(accepted_counts.numpy(), live, nv)
        y_rows = wide.gather(ro.y.numpy() if hasattr(ro.y, "numpy") else ro.y, lor)
        wide.check_committed_is_the_models_prefix(np.asarray(committed_tokens), adv_row, y_rows, live)
        adv = wide.scatter(
            adv_row, lor, fill=1
        )  # rows -> lanes of THIS round (the table cannot move between decode_forward and propose)
        live_lane = wide.scatter(live, lor, fill=False)
        if (
            getattr(ro, "device_adv", None) is not None
        ):  # stage 1: the plugin's count is the source; a device verdict must agree
            wide.check_device_adv(ro.device_adv, adv, live_lane)
        w.adv_hist += np.bincount(adv_row[live], minlength=K + 2)
        if ROUND_LOG:
            logger.info(
                "[qwen4] round %d live lanes %s committed %s",
                self.stats.rounds, sorted(lor[r] for r in np.flatnonzero(live)), {lor[r]: int(adv_row[r]) for r in np.flatnonzero(live)},
            )  # fmt: skip
        prefetched, cand_pos = p.get("prefetched"), p.get("cand_pos")
        self._commit_wide(adv)
        if (
            w.feeds
        ):  # the next round continues each lane with candidate adv[l] (known now, before the drafts): its prefetched tables + the candidate position it must find
            self._sel = SimpleNamespace(prefetched=prefetched, adv=adv, next_pos=cand_pos[adv - 1, np.arange(B)])
        if T is not None:
            T.mark("pr_commit")
        res = w.drafter.propose(
            ro, adv, live_lane, K, **({"pos": p["pos"]} if getattr(w.drafter, "wants_pos", False) else {})
        )
        if T is not None:
            T.mark("pr_draft")
        ids = np.asarray(res.ids.numpy() if hasattr(res.ids, "numpy") else res.ids, dtype=np.int64)
        if ids.shape != (B, K):
            raise ValueError(f"drafter returned ids {ids.shape}, expected {(B, K)}")
        k_row = np.full(B, K, dtype=np.int64)
        if res.num_valid is not None:
            k_row = np.minimum(k_row, wide.gather(np.asarray(res.num_valid, dtype=np.int64), lor))
        k_row = np.where(live, np.minimum(k_row, w.cap(int(live.sum())) if live.any() else 0), 0)
        offer = np.arange(K)[None, :] < k_row[:, None]
        rows_ids = wide.gather(ids, lor)
        if (offer & (rows_ids < 0)).any():
            raise ValueError("drafter offered a negative token id")
        draft = np.where(offer, rows_ids, 0).astype(np.int32)
        out = sd.DraftOutput(
            draft_token_ids=torch.from_numpy(draft), num_valid=torch.from_numpy(k_row.astype(np.int32))
        )
        if T is not None:
            T.mark("pr_out")
        return out

    # ------------------------------------------------------------------------------------------------------------------ lifecycle
    def release_request(self, slot):
        lane = self.lanes.lane[int(slot)]
        logger.info(
            "[qwen4] release slot=%d lane=%d tag=%s round=%d", int(slot), lane, self._tags.get(lane), self.stats.rounds
        )
        self._release_lane(lane)  # host free only: the next prefill overwrites the lane's state

    def note_state_slots_moved(self, moves):
        """decode_forward already moved the slot -> lane table; the lane-resident state never moves."""

    def release_persistent_capture(self):
        """Called while the mesh is still open (the plugin disables the fabric after closing it)."""
        logger.info("[qwen4] release_persistent_capture: start")
        self._flush()
        self._sync()  # S1 audit F2: a committed last round may still be replaying (non-blocking) when the traces are released
        for lane in list(self._tags):
            self._release_lane(lane)
        self.model.close()
        if self._ms_cls is not None:
            self._ms_cls.reset_programs()
        logger.info("[qwen4] release_persistent_capture: done")


def _uses_mrope(hf_config) -> bool:
    """vLLM's own test (the plugin sends request-specific RoPE when it holds); True when vLLM is absent (the HF config declares M-RoPE)."""
    try:
        from vllm.transformers_utils.config import uses_mrope
    except ImportError:
        return True
    return bool(uses_mrope(hf_config))
