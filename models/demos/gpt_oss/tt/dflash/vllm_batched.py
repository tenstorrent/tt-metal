# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (tt/dflash/batched.py BatchedDFlashRunner, 32 users) served through vllm-tt-plugin's
speculative-decoding contract. The rounds commit the target's argmax (DFLASH_SAMPLE: temperature / top-k / top-p
draws); a step with a row they cannot serve (a sampled row without DFLASH_SAMPLE, a penalty, logprobs, a grammar, a
host-sampled step, or a row without a proposal whose anchor has no KV block) runs the plain decode.

Select it with
    TT_MODEL_CLASS_OVERRIDES="TTGptOssForCausalLM=models.demos.gpt_oss.tt.dflash.vllm_batched:GptOssBatchedDFlashForCausalLM"
    --speculative-config '{"method": "custom_class", "model": "vllm_tt_plugin.model_owned_drafter",
                           "num_speculative_tokens": 7}'
    --max-num-seqs 32 --no-async-scheduling   additional_config tt.worker_l1_size = 1461120 - 48 KB

One traced round of the runner (draft, verify, context for every user's 8-row block) proposes for every live row:

1. prefill_forward runs each prompt eagerly, one user at a time, with the drafter's target-layer taps on, and writes
   the drafter's prompt context into the drafter cache of the request's state slot.
2. propose_draft_tokens builds the round's inputs from each live row's committed token and position (rows no request
   owns read a spare drafter cache and vLLM's null KV block), replays one round and keeps every row's drafts and
   target argmaxes (RetainedProposal). A row offers only the drafts whose KV positions vLLM has allocated.
3. The next decode step (a [B, 8] verify, or an ordinary [B, 1] step) is answered from the retained argmaxes. A live
   row without a matching proposal (its first step after prefill) gets one more round, with only such rows live.

vLLM moves a request's device state to its decode row with slot_remap: the drafter caches follow by permuting which
cache each row's drafter page table points at (no data moves).
"""


# (diagnosis, DFLASH_GCLOG=1) log garbage-collection pauses over 3 ms in this process
import os as _gos

if _gos.environ.get("DFLASH_GCLOG", "0") == "1":
    import gc as _gc
    import sys as _gsys
    import time as _gt

    _gst = {}

    def _gcb(phase, info):
        if phase == "start":
            _gst["t"] = _gt.perf_counter()
        elif "t" in _gst:
            d = (_gt.perf_counter() - _gst.pop("t")) * 1e3
            if d > 3:
                print(
                    f"DFLASH_GC pid {_gos.getpid()} gen {info.get('generation')} {d:.1f} ms collected {info.get('collected')}",
                    file=_gsys.stderr,
                    flush=True,
                )

    _gc.callbacks.append(_gcb)

import json as _json_sh
import os
import time

import torch
from loguru import logger

import ttnn
from models.ttt_compat.tt.common import get_padded_prefill_len
from models.ttt_compat.tt.generator_vllm import GptOssForCausalLM

from . import devlook as _dl
from . import pf_split as _pfs
from .vllm import DRAFT_WINDOW, TAP_DEFER, GptOssDFlashForCausalLM, K, RetainedProposal, _gather_tap

USERS = 32  # the runner's users per pass (8-row blocks, 256-row passes)
# lanes: runners of 4 / 8 / 16 / 32 users (8-row blocks: 32- to 256-row passes) sharing the 32-user runner's drafter
# (weights, per-user caches) and MoE weights, one trace each; a round runs on the smallest lane holding its live rows
# (vLLM packs the running requests into rows 0 ..), so a few users do not pay for a 256-row pass
PREFILL_LOG = os.environ.get("DFLASH_PREFILL_LOG", "0") == "1"  # log each prefill call's time (synchronizes)
# compare the on-device prompt features with the host-built ones (reads them back; slow, for checking only)
FEAT_CHECK = os.environ.get("DFLASH_FEAT_CHECK", "0") == "1"
RING = int(
    os.environ.get("DFLASH_RING", str(DRAFT_WINDOW // 64 + 8))
)  # (24 at window 1024) each user's drafter cache: a ring of 24 blocks of 64 (the window's 1024 positions + a block)
# up to B1_ROWS live requests: their rounds run one after another on the batch-1 runner (dflash/runner.py DFlashRunner:
# an 8-row fused verify, about a third of the 4-user lane's round time). Its drafter reads and writes the batched
# drafter's caches (its page table maps a request's logical blocks onto that request's ring), so a request switches
# between the two runners without moving data. Its resident L1 (a batch-1 model's fused decode buffers, the fused verify)
# leaves the prefill ops ~913 KB of L1: the prefill norms then stream their rows (RMSNorm.set_small) and prefill SDPA
# takes smaller chunks.
B1 = os.environ.get("DFLASH_B1", "1") == "1"
LANES = tuple(int(x) for x in os.environ.get("DFLASH_LANES", "4,8,16,32").split(","))
MAX_USERS = max(LANES)
B1_ROWS = int(os.environ.get("DFLASH_B1_ROWS", "2"))  # most live rows whose rounds run on the batch-1 runner
# A prompt longer than the window: its drafter window (DRAFT_WINDOW + a block of positions from the window's first
# block) is gathered from each tapped layer's output by row index (ttnn.embedding: exact, one program per tensor
# shape, the rows picked are data) and the drafter's RoPE rows likewise, so the prompt adds no programme that depends
# on its length or position (a new programme after capture re-captures every round trace, ~1 s). The prefill warmup
# taps the padded lengths up to SEL_WARM, so their programmes exist before the traces are captured.
SEL = os.environ.get("DFLASH_TAP_SEL", "1") == "1"
SEL_WARM = int(os.environ.get("DFLASH_SEL_WARM", "16384"))
# batch-1 rounds from the inputs the previous round's verify pass wrote on the device skip the host writes of them
B1_DEVIN = os.environ.get("DFLASH_B1_DEVIN", "1") == "1"
# exactly 2 live requests: one round advances both (dflash/two_user.py: both users' drafts, then one 8-row verify pass of
# their [last, 3 drafts] blocks) instead of alternating them on the batch-1 runner. Off by default
B2 = os.environ.get("DFLASH_B2", "0") == "1"
# (r1x, with DFLASH_B2) a 2-row step runs the two-user round only when neither row has a lookup draft this round (the
# two-user round has no lookup path); otherwise the batch-1 rounds (each row's lookup result is reused, not recomputed)
B2_GATE = os.environ.get("DFLASH_B2_GATE", "1") == "1"
# (r1x, with DFLASH_B2) a 3-row step: one two-user round of 2 rows without a lookup draft, then the third row's
# batch-1 round, instead of three batch-1 rounds
B2_3 = os.environ.get("DFLASH_B2_3", "0") == "1"
# (with DFLASH_B2 and DFLASH_LOOKUP) a 2-row step where a row has a lookup draft still runs the two-user round: that
# row verifies [anchor, its first 3 lookup tokens] and skips its draft pass (dflash/two_user.py round_pass_look),
# instead of two batch-1 rounds. Greedy-verified like every lookup round. Off by default
B2_LOOK = os.environ.get("DFLASH_B2_LOOK", "0") == "1"
# (r1x, with DFLASH_B2) a two-user round whose users and (token, position) are the previous two-user round's
# device-written next inputs (its verify pass's accept wrote them into the users' drafter inputs and its positions)
# skips the 9 host writes of set_round. Invalidated by any other launch, a prefill, a reseed, a dropped round
B2_DEVIN = os.environ.get("DFLASH_B2_DEVIN", "0") == "1"
# (with DFLASH_B2) DFLASH_B2_R8=1: a two-user round may verify 8 rows per user (dflash/two_user.py round_pass_r8: both
# users' [last, 7 drafts] in one 16-row verify, host acceptance, inputs written from the host) instead of 4, when both
# rows' drafter acceptance EMA (_dema, tokens per round) >= DFLASH_B2_R8_T (default 4.5) and both have all 8 positions'
# KV allocated; otherwise the 8-row two-user round. With it, two-user rounds update _dema too (a 4-row round that
# accepts every draft counts DFLASH_B1_V4_FULL). Off by default (and then _dema is not touched by two-user rounds)
B2_R8 = os.environ.get("DFLASH_B2_R8", "0") == "1"
B2_R8_T = float(os.environ.get("DFLASH_B2_R8_T", "4.5"))
# (with DFLASH_B2_R8 and DFLASH_B2_LOOK) DFLASH_B2_R8_LOOK=1: a two-user round with a lookup draft runs as a 16-row
# round (each lookup row verifies [anchor, 7 lookup tokens]) when every row without one has _dema >= DFLASH_B2_R8_LT
B2_R8_LOOK = os.environ.get("DFLASH_B2_R8_LOOK", "0") == "1"
B2_R8_LT = float(os.environ.get("DFLASH_B2_R8_LT", "0"))
# lane rounds: when the round queued ahead ends, queue the round after it at once from the inputs its acceptance
# wrote on the device (each user's accepted drafts capped at its last allocated KV position, batched.py LANE_KCAP,
# as the host's commit is), then read and decode the result; the host checks the guess afterwards. The early round
# has no lookup drafts (they need the accepted tokens): not after a round with lookup drafts, and not after the
# host finds a lookup candidate for the early round's anchors (the next round then goes the host's way)
LANE_EARLY = os.environ.get("DFLASH_LANE_EARLY", "0") == "1"
# (DFLASH_INSKIP, with LANE_EARLY) a host-path lane round (lookup drafts) skips the input upload when the lane's previous
# round, the last one enqueued on any lane since no prefill, had every row live and wrote on the device exactly the
# (token, position) each row starts from now (as the early round would use them; rows keep that round's lane order)
INSKIP = os.environ.get("DFLASH_INSKIP", "0") == "1"
INSKIP_CHECK = os.environ.get("DFLASH_INSKIP_CHECK", "0") == "1"  # (diagnosis: compare the device inputs, blocking)
# (DFLASH_DEV_LOOK, with DFLASH_LOOKUP) lane rounds take their prompt-lookup drafts from a lookup on the device
# (dflash/devlook.py: a token history per request on the device, appended by each round's acceptance; the lookup and its
# acceptance gate run at the start of each round) instead of the host's _lookup: a round queued early (LANE_EARLY) has
# them too, so lookup rows no longer hold early enqueue back. The host reads which rows took a lookup from the round's
# drafts (a flag in the rows no one reads) and keeps its bookkeeping from them. TAIL_FUSE lanes (8-row blocks) and the
# unfused DFLASH_SAMPLE round (blocks <= 8 rows; the start program writes the look tile; the end program appends the
# emitted tokens, sampled or argmax). Batch-1 / two-user rounds keep the host lookup. Off by default. devlook_design.md
DEV_LOOK = _dl.DEV_LOOK
# the KV cache's token budget over all users (the plugin's default is one 131K user, ~14 users at 8K + 1K: the rest
# queue for blocks and wait seconds for their first token)
KV_TOKENS = int(os.environ.get("DFLASH_KV_TOKENS", "0"))
# DFLASH_KVX=1: the batch-32 model holds no dense decode expert gate / up / down (experts/weights.py DeferredDense):
# its routed prefill reads the batch-1 model's GPTQ weights instead (the same tile values), so the KV cache gets their
# 2.75 GB per device. DFLASH_KVX_CHECK=1: at boot, every layer's routed prefill MoE on a random 1024-row input through
# both weight sources, bit-compared.
KVX = os.environ.get("DFLASH_KVX", "0") == "1"
KVX_CHECK = os.environ.get("DFLASH_KVX_CHECK", "0") == "1"
# prompt lookup for batch-1 rounds: when the request's tokens (prompt + output) end in a suffix seen earlier, at least
# LOOKUP_MIN tokens long, the round verifies the 7 tokens after that earlier occurrence instead of the drafter's
LOOKUP = os.environ.get("DFLASH_LOOKUP", "0") == "1"
GAPT = os.environ.get("DFLASH_GAPT", "0") == "1"
# (lv) DFLASH_B1TAB: device-resident batch-1 tables per request (verify page table per row, drafter and sliding
# tables per drafter cache): switching the batch-1 runner to another row is a device copy instead of host writes,
# which queue behind a running round and hold the host. DFLASH_TABSTAT: count / time the batch-1 table writes.
B1TAB = os.environ.get("DFLASH_B1TAB", "0") == "1"
# DFLASH_SAMPLE: temperature / top-k / top-p DFlash. Each request's (seed, temperature, top_k, top_p) (the step's
# sampling_params; seed: the request's, else a random one drawn at its prefill) is loaded into the batch-1 / two-user
# verify's merge parameters before its round (dflash/argmax.py sample; kernels/argmax_merge.cpp SAMPLE)
SAMPLE = os.environ.get("DFLASH_SAMPLE", "0") == "1"
PSEED = os.environ.get("DFLASH_SAMPLE_PSEED", "0") == "1"  # (measurement) per-request seed = hash of the prompt
SUBT = os.environ.get("DFLASH_SUBT", "0") == "1"  # (r1x) per-sub launch host time
# (r1x) DFLASH_B1STAGE: a step with 2+ batch-1 rounds writes every round's host inputs (drafter inputs, verify positions,
# lookup tokens, changed page tables) before the first round is queued (staging tensors for rounds 2..), then queues
# per round device copies staging -> inputs and the trace: no host write waits behind a running round
B1STAGE = os.environ.get("DFLASH_B1STAGE", "0") == "1"
TABSTAT = B1TAB or os.environ.get("DFLASH_TABSTAT", "0") == "1"
# (lv) DFLASH_FASTBT: vllm_tt_plugin InputBatch.block_tables_for_rows (every step, every KV group: a clone of
# [rows, max blocks] and a full-width mask) replaced by zeros + each row's live prefix: the same tensors. The first
# DFLASH_FASTBT_CHECK calls also run the original and raise on any difference.
FASTBT = os.environ.get("DFLASH_FASTBT", "0") == "1"


def _fastbt_install():
    import numpy as _np
    from vllm_tt_plugin.input_batch import InputBatch as _IB

    orig = _IB.block_tables_for_rows
    left = [int(os.environ.get("DFLASH_FASTBT_CHECK", "300"))]

    def fast(self, rows, width):
        rl = [int(x) for x in (rows.reshape(-1).tolist() if isinstance(rows, torch.Tensor) else rows)]
        out = []
        for bt in self.block_table.block_tables:
            src = bt.get_cpu_tensor()
            live = _np.asarray(bt.num_blocks_per_row)
            w = min(int(src.shape[1]), int(width))
            o = torch.zeros(len(rl), max(int(width), 0) if src.shape[1] >= width else int(width), dtype=src.dtype)
            for i, r in enumerate(rl):
                n = min(int(live[r]), w)
                if n > 0:
                    o[i, :n] = src[r, :n]
            out.append(o)
        if left[0] > 0:
            left[0] -= 1
            ref = orig(self, rows, width)
            if len(ref) != len(out) or any(
                x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y) for x, y in zip(ref, out)
            ):
                raise RuntimeError(f"DFLASH_FASTBT differs from block_tables_for_rows: rows {rl} width {width}")
            if left[0] == 0:
                logger.info("gpt-oss batched DFlash: DFLASH_FASTBT matched the original on every checked call")
        return out

    _IB.block_tables_for_rows = fast
    logger.info("gpt-oss batched DFlash: DFLASH_FASTBT installed")


if FASTBT:
    _fastbt_install()

# (lv) DFLASH_TOPK_ONLY: vLLM's host sampler (prefill first tokens: sample_on_device_mode decode_only) applies top-k
# (override-generation-config top_k 32, no top-p) by sorting the whole 201K vocab because the TT platform is not "cpu";
# its own apply_top_k_only (topk threshold, the same mask) is used instead for CPU logits with top-k only. Bitwise the
# same logits; the first DFLASH_TOPK_CHECK calls run both and raise on any difference.
TOPK_ONLY = os.environ.get("DFLASH_TOPK_ONLY", "0") == "1"


def _topk_install():
    import vllm.v1.sample.ops.topk_topp_sampler as _tts

    orig = _tts.apply_top_k_top_p_pytorch
    left = [int(os.environ.get("DFLASH_TOPK_CHECK", "50"))]
    st = [0, 0.0]

    def fast(logits, k, p, allow_cpu_sync=False):
        if p is not None or k is None or logits.device.type != "cpu":
            return orig(logits, k, p, allow_cpu_sync=allow_cpu_sync)
        t_ = time.perf_counter()
        ref = orig(logits.clone(), k.clone(), None, allow_cpu_sync=allow_cpu_sync) if left[0] > 0 else None
        out = _tts.apply_top_k_only(logits, k.clone())
        if ref is not None:
            left[0] -= 1
            if not torch.equal(ref, out):
                raise RuntimeError("DFLASH_TOPK_ONLY: apply_top_k_only differs from the sorted top-k mask")
            if left[0] == 0:
                logger.info("gpt-oss batched DFlash: DFLASH_TOPK_ONLY matched the sorted top-k on every checked call")
        else:
            st[0] += 1
            st[1] += time.perf_counter() - t_
            if st[0] % 200 == 0:
                logger.info(
                    f"gpt-oss batched DFlash: DFLASH_TOPK_ONLY {st[0]} calls, {st[1] / st[0] * 1e3:.2f} ms/call"
                )
        return out

    _tts.apply_top_k_top_p_pytorch = fast
    logger.info("gpt-oss batched DFlash: DFLASH_TOPK_ONLY installed")


if TOPK_ONLY:
    _topk_install()

# (lv, diagnosis) DFLASH_SAMPT: time the plugin's host sampler (prefill first tokens) per call; every 100 calls log the
# mean ms, rows and how many calls were all-greedy (argmax path) vs sampled.
SAMPT = os.environ.get("DFLASH_SAMPT", "0") == "1"


def _sampt_install():
    from vllm_tt_plugin.host_sampler import TTHostSampler as _HS

    orig = _HS.forward
    st = dict(n=0, ms=0.0, rows=0, greedy=0)

    def timed(self, logits, sampling_metadata, *a, **k):
        t_ = time.perf_counter()
        out = orig(self, logits, sampling_metadata, *a, **k)
        st["n"] += 1
        st["ms"] += (time.perf_counter() - t_) * 1e3
        st["rows"] += int(logits.shape[0])
        st["greedy"] += 1 if getattr(sampling_metadata, "all_greedy", False) else 0
        if st["n"] % 100 == 0:
            logger.info(
                f"gpt-oss batched DFlash: DFLASH_SAMPT {st['n']} host sampler calls, {st['ms'] / st['n']:.2f} ms/call, "
                f"{st['rows'] / st['n']:.2f} rows/call, all-greedy {st['greedy']}"
            )
        return out

    _HS.forward = timed
    logger.info("gpt-oss batched DFlash: DFLASH_SAMPT installed")


if SAMPT:
    _sampt_install()
# (lv) DFLASH_SHIFT: a row whose commit differs from the round queued for it takes the rest of the latest round that
# wrote its positions (drafts past the commit, already verified there) instead of a synchronous round of its own.
# DFLASH_FOLD: a row that still has no round offers no drafts this step and joins the queued round (its verify answer
# is read from that round in the next decode step). DFLASH_RT: per-step host / device-idle timing in the 500-step log.
SHIFT = os.environ.get("DFLASH_SHIFT", "0") == "1"
FOLD = os.environ.get("DFLASH_FOLD", "0") == "1"
RT = os.environ.get("DFLASH_RT", "0") == "1"
# (lv) DFLASH_SWR_RELSNAP: at release, snapshot the sliding layers' window before the last 256-aligned position of the
# request's tokens (prompt + output) from its ring into the pool, so the next turn resumes near the output's end
RELSNAP = os.environ.get("DFLASH_SWR_RELSNAP", "0") == "1"
# (lv EARLY) batch-1 rows: collect the queued round row by row and queue each row's next round as soon as its own
# result is read (inputs from the host, as _queue_next would write them), while the other rows' rounds still run
EARLY = os.environ.get("DFLASH_EARLY", "0") == "1"
EARLY_B2 = os.environ.get("DFLASH_EARLY_B2", "0") == "1"  # (EARLY) relaunch a finished two-user pair as a pair
# (b1 diagnosis) DFLASH_B1_OPPROF=P: the first batch-1 drafter round at position >= P runs one eager per-op device-profiled
# round (b1_devprof.py; needs TT_METAL_DEVICE_PROFILER=1); later output of that server is NOT valid. 0: off
B1_OPPROF = int(os.environ.get("DFLASH_B1_OPPROF", "0") or 0)
# (lv DRING, with SWR + RELSNAP + SEL) at release, also copy the drafter's ring blocks of the window before the
# snapshot position x into a pool of drafter caches (DRING_POOL), keyed like the sliding-layer snapshot; a resume at
# such an x restores them, so the resume is not capped at n - DRAFT_WINDOW - 2 blocks (only the new tokens' target
# features are computed: the drafter context of [x, n) from them, of [n - window, x) from the snapshot)
DRING = os.environ.get("DFLASH_DRING", "0") == "1"
DRING_POOL = int(os.environ.get("DFLASH_DRING_POOL", "32")) if DRING else 0
# (lv DRING_PF) the snapshot at the end of each prefill instead of at release (a next turn's prompt holds the previous
# prompt, not its reasoning, so release snapshots past the prompt never match): the prefill writes the drafter context
# of DRING_EXTRA more positions before the window, so the window before x = n // 256 * 256 is in the ring
DRING_PF = DRING and os.environ.get("DFLASH_DRING_PF", "0") == "1"
DRING_EXTRA = int(os.environ.get("DFLASH_DRING_EXTRA", "384")) if DRING_PF else 0
NPIDX = os.environ.get("DFLASH_NPIDX", "0") == "1"  # prompt-lookup index as a numpy hash array (_KeyIdx)
if int(os.environ.get("DFLASH_LOOKAHEAD", "0") or 0) > 0:
    try:
        import vllm_tt_plugin.scheduler as _tts

        if not getattr(_tts, "_dflash_lookahead", False):
            _orig_sla = _tts.spec_lookahead_tokens
            _tts.spec_lookahead_tokens = lambda plan, n, m: max(
                _orig_sla(plan, n, m), int(os.environ["DFLASH_LOOKAHEAD"])
            )
            _tts._dflash_lookahead = True
    except Exception as _e:
        print(f"DFLASH_LOOKAHEAD patch failed: {_e!r}", flush=True)
# decode-priority prefill: while a request decodes, a new request's prefill waits up to PREFILL_HOLD_MS (its TTFT
# grows; the running requests' decode no longer stalls behind the prefill). 0: off (the plugin prefers prefill)
PREFILL_HOLD = float(os.environ.get("DFLASH_PREFILL_HOLD_MS", "0") or 0) / 1e3
if PREFILL_HOLD > 0:
    try:
        import vllm_tt_plugin.scheduler as _tts2

        if not getattr(_tts2, "_dflash_hold", False):
            _orig_sched = _tts2.TTScheduler.schedule

            def _hold_sched(self, throttle_prefills=False):
                if self._forced_mode == _tts2.TTSchedulingMode.DEFAULT and self._has_pending_prefill():
                    if any(not r.is_prefill_chunk for r in self.running):
                        arr = [r.arrival_time for q in (self.waiting, self.kv_holding_waiting) for r in q]
                        if arr and time.time() - min(arr) < PREFILL_HOLD:
                            self._dflash_held = getattr(self, "_dflash_held", 0) + 1
                            return self._finalize_scheduler_output(self._schedule_decode_only(), is_decode=True)
                return _orig_sched(self, throttle_prefills)

            _tts2.TTScheduler.schedule = _hold_sched
            _tts2._dflash_hold = True
            print(f"DFLASH_PREFILL_HOLD {PREFILL_HOLD * 1e3:.0f} ms installed", flush=True)
    except Exception as _e:
        print(f"DFLASH_PREFILL_HOLD patch failed: {_e!r}", flush=True)
# lookup rounds skip the draft (~4.9 vs ~5.7 ms): take one when its tokens per round beat GATE x the drafter's
LTRACE = os.environ.get("DFLASH_LTRACE", "0") == "1"  # (diagnosis) per lane round timing lines
BA_SORT = os.environ.get("DFLASH_BA_SORT", "0") == "1"  # compacted lane rows by position, longest first
COMPACT = os.environ.get("DFLASH_COMPACT", "1") == "1"  # batched rounds pack the live rows into the smallest lane


def _start_sampler():
    """DFLASH_SAMPLER=DELAY,SECS: in-process stack sampler (py-spy cannot attach here). After DELAY s, sample all
    threads every 2 ms for SECS s; log inclusive/exclusive function counts per thread."""
    import collections
    import sys
    import threading

    delay, secs = (float(x) for x in os.environ["DFLASH_SAMPLER"].split(","))
    me = [None]

    def run():
        time.sleep(delay)
        me[0] = threading.get_ident()
        names = {t.ident: t.name for t in threading.enumerate()}
        incl, excl, tot = collections.Counter(), collections.Counter(), collections.Counter()
        t_end = time.perf_counter() + secs
        while time.perf_counter() < t_end:
            for tid, f in sys._current_frames().items():
                if tid == me[0]:
                    continue
                tn = names.get(tid) or str(tid)
                tot[tn] += 1
                seen = set()
                leaf = True
                while f is not None:
                    c = f.f_code
                    k = (
                        tn,
                        f"{c.co_filename.rsplit('/', 2)[-2:][-1]}:{c.co_name}:{f.f_lineno if leaf else c.co_firstlineno}",
                    )
                    if leaf:
                        excl[k] += 1
                        leaf = False
                    k2 = (tn, f"{c.co_filename.rsplit('/', 1)[-1]}:{c.co_name}")
                    if k2 not in seen:
                        seen.add(k2)
                        incl[k2] += 1
                    f = f.f_back
            time.sleep(0.002)
        for tn, n in tot.most_common():
            if n < 50:
                continue
            logger.info(f"DFLASH_SAMPLER thread {tn}: {n} samples")
            for (t2, k), c in sorted(((k, c) for k, c in incl.items() if k[0] == tn), key=lambda x: -x[1])[:70]:
                logger.info(f"DFLASH_SAMPLER incl {tn} {100.0 * c / n:5.1f}% {k}")
            for (t2, k), c in sorted(((k, c) for k, c in excl.items() if k[0] == tn), key=lambda x: -x[1])[:40]:
                logger.info(f"DFLASH_SAMPLER excl {tn} {100.0 * c / n:5.1f}% {k}")

    threading.Thread(target=run, daemon=True, name="dflash-sampler").start()


def _install_timefn():
    """DFLASH_TIMEFN=mod:Class.meth,...: wrap host functions with cumulative timers; log totals every 30 s."""
    import functools
    import importlib

    acc, cnt = {}, {}
    last = [time.perf_counter()]
    depth = {}

    def wrap(key, fn):
        @functools.wraps(fn)
        def w(*a, **k):
            d = depth.get(key, 0)
            depth[key] = d + 1
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                depth[key] = d
                if d == 0:
                    acc[key] = acc.get(key, 0.0) + time.perf_counter() - t
                    cnt[key] = cnt.get(key, 0) + 1
                now = time.perf_counter()
                if now - last[0] > 30.0:
                    span = now - last[0]
                    last[0] = now
                    logger.info(
                        "DFLASH_TIMEFN %.1f s: " % span
                        + "; ".join(
                            f"{k2} {1e3 * v / max(1, cnt[k2]):.2f} ms x{cnt[k2]} = {100 * v / span:.1f}%"
                            for k2, v in sorted(acc.items(), key=lambda x: -x[1])
                        )
                    )
                    acc.clear()
                    cnt.clear()

        return w

    for spec in os.environ["DFLASH_TIMEFN"].split(","):
        mod, path = spec.split(":")
        cls, meth = path.split(".")
        try:
            C = getattr(importlib.import_module(mod), cls)
            setattr(C, meth, wrap(f"{cls}.{meth}", getattr(C, meth)))
        except Exception as e:  # (diagnostic only)
            logger.warning(f"DFLASH_TIMEFN {spec}: {e}")
    logger.info("DFLASH_TIMEFN installed")


def _install_fastadd():
    """DFLASH_FASTADD=1: vLLM's InputBatch.add_request copies the whole prompt (a Python list, ~60K ids at AgentX
    contexts, ~1.3 ms) into token_ids_cpu, and the runner re-adds every request that a step did not schedule (every
    prefill step), ~2 adds per step. The prompt never changes: convert it to a numpy array once per request and let
    the same slice assignment copy array to array (~20 us). Output ids are left as they are."""
    import numpy as np
    from vllm_tt_plugin.input_batch import InputBatch

    orig = InputBatch.add_request
    if getattr(orig, "_dflash_fastadd", False):
        return

    def add_request(self, request, *a, **k):
        ids = request.prompt_token_ids
        if ids is None or isinstance(ids, np.ndarray) or len(ids) < 4096:
            return orig(self, request, *a, **k)
        c = request.__dict__.get("_dflash_np")
        if c is None or c[0] is not ids:
            c = (ids, np.asarray(ids, dtype=self.token_ids_cpu.dtype))
            request.__dict__["_dflash_np"] = c
        request.prompt_token_ids = c[1]
        try:
            return orig(self, request, *a, **k)
        finally:
            request.prompt_token_ids = ids
            b = self.sampling.batch_update_builder  # (keep the list in the logits-processor record, as before)
            if b.added and b.added[-1][2] is c[1]:
                b.added[-1] = (b.added[-1][0], b.added[-1][1], ids) + tuple(b.added[-1][3:])

    add_request._dflash_fastadd = True
    InputBatch.add_request = add_request
    logger.info("DFLASH_FASTADD installed")


LANE_LOOK = os.environ.get("DFLASH_LANE_LOOK", "1") == "1"
LANE4_LOOK = os.environ.get("DFLASH_LANE4_LOOK", "0") == "1"  # lookup drafts in the 4-row-block lanes too
# (DFLASH_LOOK2) a row with a lookup draft takes two consecutive 4-row slots of a 4-row-block lane: slot 2 starts at
# position + 4 with the 4th lookup token as its last token, the same tables (its K / V rows land after slot 1's in the
# same layer's write, so its block attention sees them), so the round verifies all 7 lookup tokens (8 rows) while the
# drafter rows pay for 4 rows only
LOOK2 = os.environ.get("DFLASH_LOOK2", "0") == "1"
# (DFLASH_LOOKUP_K=15) longer lookup drafts: vLLM's draft length becomes 15 (--speculative-config num_speculative_tokens
# 15); a row with a lookup draft in an 8-row-block lane takes two adjacent slots when the lane has a free one (slot 2
# starts at position + 8 with the 8th lookup token as its last token, as DFLASH_LOOK2 does for 4-row lanes), so the
# round verifies 15 lookup tokens (16 rows). Drafter rounds and batch-1 rounds still offer 7 drafts. 0: off
LOOKUP_KX = int(os.environ.get("DFLASH_LOOKUP_K", "0") or 0)
# (with DFLASH_LOOKUP_K) take the next larger 8-row lane when at least this many lookup rows would then get two slots
# (0: never; only free slots of the smallest lane are used)
LOOKUP_UP = int(os.environ.get("DFLASH_LOOKUP_UP", "0") or 0)
assert LOOKUP_KX in (0, 2 * K + 1), f"DFLASH_LOOKUP_K: 0 or {2 * K + 1} (two {K + 1}-row slots)"
KQ = LOOKUP_KX or K  # vLLM's draft length (the verify call's width - 1)
# (DFLASH_B1_LOOK16, with DFLASH_LOOKUP_K=15) batch-1 lookup rounds verify all 15 lookup tokens in one 16-row verify
# pass (dflash/runner.py lookup16_pass: host acceptance, the drafter context of all 16 rows) instead of the first 7
B1_LOOK16 = "1" in (os.environ.get("DFLASH_B1_LOOK16", "0"), os.environ.get("DFLASH_B1_K15", "0"))
# (img_b1k) DFLASH_B1_V4=1: batch-1 drafter rounds verify 4 rows ([last, d1 .. d3], the drafter still drafts 8) when
# the row's drafter acceptance EMA (_dema, tokens per round) < DFLASH_B1_V4_T (default 2.5; 99: every drafter round);
# lookup rounds keep 8 rows. A 4-row round that accepts all 3 drafts updates _dema with DFLASH_B1_V4_FULL (default 5).
B1_V4 = os.environ.get("DFLASH_B1_V4", "0") == "1"
B1_V4_T = float(os.environ.get("DFLASH_B1_V4_T", "2.5"))
B1_V4_FULL = float(os.environ.get("DFLASH_B1_V4_FULL", "5"))
# DFLASH_B1_V2=1: batch-1 drafter rounds verify 2 rows ([last, d1]) when the row's first-draft acceptance EMA (_a1ema,
# updated by every drafter round: draft 1 accepted or not) < DFLASH_B1_V2_T (default 0.6); checked before B1_V4
B1_V2 = os.environ.get("DFLASH_B1_V2", "0") == "1"
B1_V2_T = float(os.environ.get("DFLASH_B1_V2_T", "0.6"))
# (img_b1k DFLASH_B1_K15 = DFLASH_B1_LOOK16) which lookup rounds go 16-row: DFLASH_B1_K15_BM (default 0) the shortest
# backward match, DFLASH_B1_K15_PREV=1 only after a lookup round of the row that accepted every draft (8 or 16 rows),
# DFLASH_B1_K15_OR=1: either condition (default both). The rest run the 8-row lookup round with the first 7 tokens.
K15_BM = int(os.environ.get("DFLASH_B1_K15_BM", "0"))
K15_PREV = os.environ.get("DFLASH_B1_K15_PREV", "0") == "1"
K15_OR = os.environ.get("DFLASH_B1_K15_OR", "0") == "1"
L16_ROUNDS = os.environ.get("DFLASH_L16_ROUNDS", "1") == "1"  # (diagnosis) 0: build the 16-row verify, never use it
assert not B1_LOOK16 or LOOKUP_KX == 2 * K + 1, "DFLASH_B1_LOOK16 needs DFLASH_LOOKUP_K=15"
# (diagnosis, host counters) lookup distance buckets: how far back the copied text sits (L - best in _lookup)
DIST_EDGES = (256, 1024, 2048, 4096, 8192, 16384, 65536)
DIST_NAMES = ("<256", "256-1K", "1-2K", "2-4K", "4-8K", "8-16K", "16-64K", ">64K")


def _dbin(d):
    for i, e in enumerate(DIST_EDGES):
        if d < e:
            return i
    return len(DIST_EDGES)


LANE4 = {
    int(x) for x in os.environ.get("DFLASH_LANE4", "").split(",") if x
}  # lanes run with 4-row blocks (3 drafts)  # lookup drafts in batched (lane) rounds too
LOOKUP_GATE = float(os.environ.get("DFLASH_LOOKUP_GATE", "1.0"))
LOOKUP_N = int(os.environ.get("DFLASH_LOOKUP_N", "4"))  # the index's key length
LOOKUP_MIN = int(os.environ.get("DFLASH_LOOKUP_MIN", "8"))  # the shortest suffix match a lookup round takes
LOOKUP_BACK = 64
# a second index on a longer key: a common 4-token key's latest occurrences may all miss the long match further back
LOOKUP_N2 = int(os.environ.get("DFLASH_LOOKUP_N2", "0"))
# one live row on the batch-1 runner: queue the round after the queued-ahead one at once (its inputs are the ones the
# queued-ahead round's verify pass writes on the device), so the device never waits for the host between rounds
CHAIN = os.environ.get("DFLASH_CHAIN", "0") == "1"
# DFLASH_LOOKUP_SHADOW=1 (stats only): every lookup candidate is withheld (drafter rounds only) and the batch-1 round
# that follows scores it against the target (lstat sh, keyed by match length bucket and source), printed in DFLASH_REQ
LOOKUP_SHADOW = os.environ.get("DFLASH_LOOKUP_SHADOW", "0") == "1"
LOOKUP_SURE = int(os.environ.get("DFLASH_LOOKUP_SURE", "16"))  # a match this long takes a lookup round regardless
LOOKUP_EXPLORE = int(os.environ.get("DFLASH_LOOKUP_EXPLORE", "8"))  # gated candidates before a lookup round anyway
ROUND_TIMING = (
    os.environ.get("DFLASH_ROUND_TIMING", "0") == "1"
)  # synchronize each batch-1 round (diagnosis only)  # longest backward match measured


# (DFLASH_L1_FENCE=bytes per bank, _l1_fence_set; default 0 = off) free L1 kept above the prefill ops' l1_end for the
# small resident buffers made after boot (each new prefill shape's CCL global semaphores, 64 B per core)
L1_FENCE = int(os.environ.get("DFLASH_L1_FENCE", "0"))
SWR = os.environ.get("DFLASH_SWR", "0") == "1"  # sliding-window layers: per-request rings + window snapshots
SWR_R = int(os.environ.get("DFLASH_SWR_RING", "8"))  # ring blocks per drafter cache (64 positions each)
SWR_SCR = int(os.environ.get("DFLASH_SWR_SCRATCH", "2050"))  # scratch blocks: a resumed prompt's suffix (<= 128K)
SWR_POOL = int(os.environ.get("DFLASH_SWR_POOL", "2048"))  # snapshot blocks (2 per snapshot: the window before x)
SWR_SNAP = int(os.environ.get("DFLASH_SWR_SNAP", "4096"))  # snapshot spacing (positions)


_PF_SPLIT = (
    os.environ.get("DFLASH_PF_SPLIT", "0") == "1"
)  # fresh prompts: exact fresh bucket + resumed rest (pf_split.py)
DEFIDX = os.environ.get("DFLASH_DEFER_INDEX", "1") == "1"  # build a prompt's lookup index behind its prefill dispatch
PFT = os.environ.get("DFLASH_PF_TRACE", "0") == "1"  # traced resumed prefills (suffix buckets <= PFT_MAX)
PFT_MAX = int(os.environ.get("DFLASH_PF_TRACE_MAX", "4096"))
SWR_RING_SNAP = os.environ.get("DFLASH_SWR_RING_SNAP", "0") == "1"  # snapshots in a prompt's last ring blocks too
SWR_COARSE = int(os.environ.get("DFLASH_SWR_COARSE", "1024"))  # snapshot spacing away from a prompt's end
SWR_TAIL = int(os.environ.get("DFLASH_SWR_TAIL", "4096"))
# (a coarse snapshot that a resume used is probably a prefix several conversations share, e.g. the system prompt and
# tool definitions: it leaves the evicted-first class)
SWR_PROMOTE = (
    os.environ.get("DFLASH_SWR_PROMOTE", "1") == "1"
)  # the last tokens of a prompt that get every-SWR_SNAP snapshots


class _KeyIdx:
    """(DFLASH_NPIDX) prompt-lookup index of one request: a hash of every N-token window, by window end position e,
    in a numpy array. Building it is vectorized (a 100K-token prompt: ~3 ms, vs ~70 ms for the dict it replaces on the
    first decode step); get() scans the array (~40 us at 100K) and returns candidate ends, which the caller verifies
    against the tokens (hash collisions are filtered there)."""

    __slots__ = ("N", "keys", "n")

    def __init__(self, N):
        import numpy as np

        self.N, self.keys, self.n = N, np.empty(4096, dtype=np.uint64), 0

    @staticmethod
    def _hash(win):
        import numpy as np

        h = np.zeros(win.shape[0], dtype=np.uint64)
        for j in range(win.shape[1]):
            h = h * np.uint64(1000003) + win[:, j]
        return h

    def set_from(self, h, done):
        """Index the window ends e in (done, len(h)] (the ones up to done are kept)."""
        import numpy as np

        N, L = self.N, len(h)
        start = max(N, done + 1)
        self.n = min(self.n, max(0, start - N))
        start = self.n + N
        if L < start:
            return
        a = np.asarray(h[start - N : L], dtype=np.uint64)
        k = self._hash(np.lib.stride_tricks.sliding_window_view(a, N))
        need = self.n + k.shape[0]
        if need > self.keys.shape[0]:
            grown = np.empty(max(need, 2 * self.keys.shape[0]), dtype=np.uint64)
            grown[: self.n] = self.keys[: self.n]
            self.keys = grown
        self.keys[self.n : need] = k
        self.n = need

    def get(self, key):
        import numpy as np

        hk = self._hash(np.asarray([key], dtype=np.uint64))[0]
        pos = np.flatnonzero(self.keys[: self.n] == hk)
        if pos.size == 0:
            return None
        return (pos[-16:] + self.N).tolist()


def _b2_l1_walk(v2, v1, share):
    """(r1x) the two-user verify's L1 tensors (attribute paths 3 deep) and the batch-1 verify's tensor at the same path;
    share: point v2 at v1's tensor (same shape, dtype, memory config) and free v2's, for scratch tensors only (both
    passes run on one queue, never at once). Per-round inputs / outputs / predictor state stay v2's own."""
    keep = ("tokens", "pos", "page_table", "swa_page_table", "result", "accept", "pred", "ctx", "cut")
    seen, rows, tot, shared = set(), [], 0, 0

    def walk(a, b, path, depth):
        nonlocal tot, shared
        if id(a) in seen or depth > 3:
            return
        seen.add(id(a))
        items = list(vars(a).items()) if hasattr(a, "__dict__") else []
        for k, x in items:
            pth = path + "." + k
            if isinstance(x, ttnn.Tensor):
                try:
                    if not x.is_allocated() or x.memory_config().buffer_type != ttnn.BufferType.L1:
                        continue
                    nb = int(x.volume()) * int(x.element_size())
                except Exception:
                    continue
                y = getattr(b, k, None) if b is not None else None
                ok = (
                    isinstance(y, ttnn.Tensor)
                    and y is not x
                    and tuple(y.shape) == tuple(x.shape)
                    and y.dtype == x.dtype
                    and y.memory_config() == x.memory_config()
                )
                tot += nb
                act = ""
                if False and share and ok and not any(w in k for w in keep):  # (sharing: not yet safe, see notes)
                    setattr(a, k, y)
                    ttnn.deallocate(x)
                    shared += nb
                    act = " shared"
                rows.append(f"{pth} {tuple(x.shape)} {nb}B{' twin' if ok else ''}{act}")
            elif isinstance(x, (list, tuple)) and any(isinstance(z, ttnn.Tensor) for z in x):
                rows.append(f"{pth} list of {len(x)} incl. tensors")
            elif hasattr(x, "__dict__") and type(x).__module__.startswith("models"):
                walk(x, getattr(b, k, None) if b is not None else None, pth, depth + 1)

    walk(v2, v1, "v2", 0)
    logger.info(
        f"gpt-oss batched DFlash: B2 L1 tensors {len(rows)}, {tot} B (device 0 buffer bytes), shared {shared} B"
    )
    for r_ in rows:
        logger.info(f"  B2 L1 {r_}")


class _SlidingRings:
    """The sliding-window layers' KV blocks (DFLASH_SWR). A sliding layer attends only the last `window` (128)
    positions, so its cache holds, per drafter cache p (a request's ring follows its drafter cache across slot remaps),
    a ring of R blocks (logical block b at 1 + p R + b mod R), a scratch region (a resumed prompt's suffix: the
    resumed prefill's attention reads its own rows from the cache) and a pool of window snapshots: the 2 blocks before
    each multiple x of SNAP inside a prompt, keyed by a hash of the prompt's first x tokens. A prompt resumes (prefix
    cache hit) at the largest snapshot x <= vLLM's cached length: its window before x is read from the snapshot.
    Block 0 takes every write no one reads (vLLM's null block, padding rows, positions outside any window)."""

    def __init__(self, mesh, phys, width, bs=64):
        import collections

        self.mesh, self.phys, self.W, self.bs = mesh, phys, width, bs
        self.ring0 = 1
        self.scr0 = 1 + phys * SWR_R
        self.pool0 = self.scr0 + SWR_SCR
        self.blocks = self.pool0 + SWR_POOL
        b = torch.arange(width)
        self.rows = torch.stack([1 + p * SWR_R + b % SWR_R for p in range(phys)]).int()  # [phys, W]
        self.snaps = collections.OrderedDict()  # key -> pair index j (blocks pool0 + 2 j, + 1)
        self.coarse = collections.OrderedDict()  # the snapshots away from a prompt's end (evicted before the tail ones)
        self.free = list(range(SWR_POOL // 2))
        self.ctx = None
        self.pft = None  # (traced resumed prefill: its persistent tables, returned by prefill_tables)
        self._zeros = {}
        self.stats = dict(hit=0, miss=0, made=0, dup=0, evict=0)

    @staticmethod
    def chain(toks, n):
        """Hash of toks[:x] for every multiple x of SNAP up to n (chained per SNAP tokens)."""
        import hashlib

        import numpy as np

        a = np.asarray(toks[:n], dtype=np.int32)
        out, h = {}, b""
        for x in range(SWR_SNAP, n + 1, SWR_SNAP):
            h = hashlib.blake2b(h + a[x - SWR_SNAP : x].tobytes(), digest_size=16).digest()
            out[x] = h
        return out

    def pick(self, keys, v, n, top):
        """The resume position for a prompt of n tokens whose cache hit allows v: the largest snapshot x <= v."""
        x = v // SWR_SNAP * SWR_SNAP
        while x > 0:
            k = keys.get(x)
            if k in self.snaps and x + (1 << max(7, (n - x - 1).bit_length())) <= top:
                self.snaps.move_to_end(k)
                if SWR_PROMOTE:
                    self.coarse.pop(k, None)
                self.stats["hit"] += 1
                return x
            x -= SWR_SNAP
        self.stats["miss"] += 1 if v > 0 else 0
        return 0

    def has(self, keys, x):
        """Whether a snapshot of the window before position x (a multiple of SWR_SNAP) is held; marks it recently used."""
        k = keys.get(x)
        if k in self.snaps:
            self.snaps.move_to_end(k)
            if k in self.coarse:
                if SWR_PROMOTE:
                    del self.coarse[k]
                else:
                    self.coarse.move_to_end(k)
            return True
        return False

    def plan(self, p, n, S0, keys):
        """A request's prefill context: drafter cache p, prompt length n, resumed at S0 (a snapshot or 0)."""
        bs = self.bs
        win = None
        if S0 > 0:
            j = self.snaps[keys[S0]]
            win = (self.pool0 + 2 * j, self.pool0 + 2 * j + 1)
        nv = -(-n // bs)
        snap_blocks, snap3 = {}, {}
        ring_lo = n - SWR_R * bs
        for x in range(SWR_SNAP, n + 1, SWR_SNAP):
            if x - 128 < S0 or (x > ring_lo and not SWR_RING_SNAP):
                continue
            if (
                x % SWR_COARSE and x < n - SWR_TAIL
            ):  # (fine snapshots only near the prompt's end: a later turn resumes there)
                continue
            k = keys[x]
            if k in self.snaps:
                self.snaps.move_to_end(k)
                self.stats["dup"] += 1
                continue
            if not self.free:
                if self.coarse:  # (a later turn resumes near a prompt's end: keep those snapshots longest)
                    old, _ = self.coarse.popitem(last=False)
                    j_ = self.snaps.pop(old)
                else:
                    old, j_ = self.snaps.popitem(last=False)
                self.free.append(j_)
                self.stats["evict"] += 1
            j = self.free.pop()
            self.snaps[k] = j
            if x < n - SWR_TAIL:
                self.coarse[k] = True
            self.stats["made"] += 1
            for b_, d_ in ((x // bs - 2, self.pool0 + 2 * j), (x // bs - 1, self.pool0 + 2 * j + 1)):
                # (a block the prefill writes into the request's ring: a third fill copies it into the snapshot)
                (snap3 if b_ >= nv - SWR_R else snap_blocks)[b_] = d_
        return dict(p=p, n=n, nv=nv, S0=S0, win=win, snap=snap_blocks, snap3=snap3, dev={})

    def _dest(self, ctx, b):
        """Where the prefill writes logical block b of the request (fill: ring / snapshot / block 0)."""
        if b >= ctx["nv"]:
            return 0
        if b >= ctx["nv"] - SWR_R:
            return 1 + ctx["p"] * SWR_R + b % SWR_R
        return ctx["snap"].get(b, 0)

    def _put(self, t):
        return ttnn.from_torch(t.reshape(1, -1).int(), dtype=ttnn.int32, device=self.mesh,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip

    def zero_like(self, t):
        key = (tuple(t.shape), t.dtype, t.layout)
        z = self._zeros.get(key)
        if z is None:
            z = self._zeros[key] = ttnn.from_torch(
                torch.zeros(tuple(t.shape), dtype=torch.int32), dtype=t.dtype, layout=t.layout, device=self.mesh,
                memory_config=t.memory_config(), mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
        return z

    def host_tables(self, ctx, S0, seq_len, Wp):
        """The resumed prefill's tables on the host (a traced prefill writes them into its persistent ones): fill1 (the
        suffix into scratch), sdpa (the sliding SDPA's read table), fill2 (ring / snapshot / block 0), fill3 (snapshots of
        ring blocks, else block 0). ctx None (warmup): every write to block 0."""
        bs = self.bs
        nb = -(-int(seq_len) // bs)
        s0b = S0 // bs
        z = torch.zeros(nb, dtype=torch.int32)
        if ctx is None:
            return dict(fill1=z, sdpa=torch.zeros(Wp, dtype=torch.int32), fill2=z, fill3=z)
        sd = torch.full((Wp,), -1, dtype=torch.int32)
        sd[:s0b] = 0
        if S0 == ctx["S0"] and ctx["win"] is not None:
            sd[s0b - 2], sd[s0b - 1] = ctx["win"]
        else:
            for b in (s0b - 2, s0b - 1):
                sd[b] = 1 + ctx["p"] * SWR_R + b % SWR_R
        sd[s0b : s0b + nb] = self.scr0 + torch.arange(nb, dtype=torch.int32)
        s3 = ctx.get("snap3") or {}
        return dict(fill1=self.scr0 + torch.arange(nb, dtype=torch.int32), sdpa=sd,
                    fill2=torch.tensor([self._dest(ctx, s0b + i) for i in range(nb)], dtype=torch.int32),
                    fill3=torch.tensor([s3.get(s0b + i, 0) for i in range(nb)], dtype=torch.int32))  # fmt: skip

    def prefill_tables(self, mesh, chunk, seq_len, batch_size, page_table):
        if self.pft is not None:
            return self.pft
        ctx = self.ctx
        if ctx is None or batch_size != 1:  # (warmups: every sliding write to block 0)
            out = dict(pt=None if page_table is None else self.zero_like(page_table))
            if chunk is not None:
                out["fill1"] = self.zero_like(chunk[0])
                out["sdpa"] = None if chunk[3] is None else self.zero_like(chunk[3])
                if chunk[3] is None and page_table is not None:
                    out["sdpa"] = out["pt"]
            return out
        bs = self.bs
        S0 = int(chunk[1]) if chunk is not None else 0
        key = (S0, int(seq_len))
        got = ctx["dev"].get(key)
        if got is not None:
            return got
        nb = -(-int(seq_len) // bs)
        s0b = S0 // bs
        fill = torch.tensor([self._dest(ctx, s0b + i) for i in range(nb)], dtype=torch.int32)
        s3 = ctx.get("snap3") or {}
        fill3 = None
        if any(s0b <= b < s0b + nb for b in s3):
            fill3 = self._put(torch.tensor([s3.get(s0b + i, 0) for i in range(nb)], dtype=torch.int32))
        if chunk is None:
            got = dict(pt=self._put(fill), user0=True)
        else:
            Wp = max(int(chunk[3].shape[-1]) if chunk[3] is not None else int(page_table.shape[-1]), s0b + nb)
            sd = torch.full((Wp,), -1, dtype=torch.int32)
            sd[:s0b] = 0
            if S0 == ctx["S0"] and ctx["win"] is not None:
                sd[s0b - 2], sd[s0b - 1] = ctx["win"]
            else:  # (a later chunk of the same prompt: the previous chunk wrote the ring)
                for b in (s0b - 2, s0b - 1):
                    sd[b] = 1 + ctx["p"] * SWR_R + b % SWR_R
            sd[s0b : s0b + nb] = self.scr0 + torch.arange(nb, dtype=torch.int32)
            assert nb <= SWR_SCR, (nb, SWR_SCR)
            got = dict(pt=page_table, fill1=self._put(self.scr0 + torch.arange(nb, dtype=torch.int32)),
                       sdpa=self._put(sd), fill2=self._put(fill))  # fmt: skip
        if fill3 is not None:
            got["fill3"] = fill3
        ctx["dev"][key] = got
        return got

    def release(self, ctx):
        for d in ctx["dev"].values():
            for k, t in d.items():
                if isinstance(t, ttnn.Tensor) and k != "pt" or (k == "pt" and d.get("user0")):
                    t.deallocate(True)
        ctx["dev"] = {}


class GptOssBatchedDFlashForCausalLM(GptOssDFlashForCausalLM):
    model_capabilities = {
        **GptOssDFlashForCausalLM.model_capabilities,
        # DFLASH_SAMPLE: a round's verify ids are the device's temperature / top-k / top-p draws, so the plugin drafts
        # for requests with a temperature too. Without it they are argmaxes: the plugin offers a sampled request no
        # drafts and the plain decode samples it (#67200)
        "spec_ids_are_sampled": SAMPLE,
        # DFLASH_APC=1: vLLM prefix caching; a hit resumes the prefill at most at the drafter window's start (the
        # window's target features are recomputed and tapped), floored to APC_ALIGN (the chunked SDPA's chunks)
        "supports_prefix_caching": os.environ.get("DFLASH_APC", "0") == "1",
        "resumed_prefill_token_alignment": int(os.environ.get("DFLASH_APC_ALIGN", "1024")),
        # DFLASH_CPF=1: vLLM chunked prefill (a long prompt in max_num_batched_tokens pieces, decode steps between them
        # by the plugin's decode interleave policy); a later piece resumes like a prefix-cache hit
        "supports_chunked_prefill": os.environ.get("DFLASH_CPF", "0") == "1",
    }

    @classmethod
    def get_max_tokens_all_users(cls, *args, **kwargs):
        return max(super().get_max_tokens_all_users(*args, **kwargs), KV_TOKENS)

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        if SWR:
            from ..attention import prefill as _pf

            m = self.model[0]
            width = -(-(int(self.model_args[0].max_seq_len) + KQ) // 64) + int(os.environ.get("DFLASH_PT_PAD", "0"))
            _pf.SWR = self._swr = _SlidingRings(m.mesh_device, USERS + 1, width)
            specs = []
            for i, (shape, dtype, idx) in enumerate(per_layer_specs):
                if m.layers[i].self_attn.config.sliding_window:
                    shape = (self._swr.blocks,) + tuple(shape[1:])
                specs.append((shape, dtype, idx))
            logger.info(f"gpt-oss batched DFlash: sliding-window rings: sliding layers' caches {self._swr.blocks} "
                        f"blocks (ring {SWR_R} x {USERS + 1}, scratch {SWR_SCR}, pool {SWR_POOL}), full layers "
                        f"{per_layer_specs[0][0]}")  # fmt: skip
            per_layer_specs = specs
        return super().allocate_kv_cache_per_layer(per_layer_specs)

    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, *args, **kwargs):
        # the batched verify runs on the batch-32 decode model (dense decode MoE) whatever --max-num-seqs is (16 with the
        # batch-1 runner): the class answers every decode step from its rounds, the plain decode runs only in warmup
        return super().initialize_vllm_model(hf_config, mesh_device, max(int(max_batch_size), USERS), *args, **kwargs)

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        if not 1 < int(max_num_seqs) <= MAX_USERS:
            return SpecReject(reason=f"gpt-oss batched DFlash serves 2 to {MAX_USERS} sequences (DFLASH_LANES "
                                     f"{','.join(map(str, LANES))}, batch-1 runner {'on' if B1 else 'off'})",
                              supported_k=())  # fmt: skip
        if int(requested_k) < KQ:
            return SpecReject(
                reason=f"gpt-oss DFlash drafts {KQ} tokens per round (num_speculative_tokens {KQ})", supported_k=(KQ,)
            )
        extra = {}
        # A round queued on device before the host collects the current one (LANE_EARLY / EARLY / EARLY_B2)
        # writes one more anchor plus KQ drafts past the KQ + 1 the plugin reserves by default.
        if (LANE_EARLY or EARLY or EARLY_B2) and "drafter_write_extent_tokens" in getattr(
            SpecPlan, "__dataclass_fields__", {}
        ):
            extra["drafter_write_extent_tokens"] = 2 * (KQ + 1)
        return SpecPlan(
            effective_k=KQ,
            lanes_per_request=1,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=("argmax_ids",),
            drafter_state="internal",
            supports_narrow_decode=True,
            **extra,
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pft = {} if PFT else None
        self._idx_pending = (
            {}
        )  # (DEFIDX) slot -> prompt length whose lookup index is still to build  # (DFLASH_PF_TRACE) suffix bucket -> traced resumed prefill state
        self._pft_capturing = self._pft_on = False
        self._phys = list(range(USERS))  # state slot -> drafter cache
        self._props = [None] * USERS  # state slot -> RetainedProposal
        # state slot -> the plugin verifies none of its drafts (a request with penalties): it commits one token a step
        self._withheld = [False] * USERS
        self._plain_step = False  # the latest decode step ran the plain decode: its propose offers no drafts
        self._pt = None  # [USERS, W] the target page table rows of the latest step (row = slot)
        self._uploaded = {}  # lane -> (target, drafter) page tables last copied to its device tensors
        self._kcap_up = {}  # (LANE_EARLY) lane -> per-row KV caps last uploaded
        self._limit_live = {}  # (LANE_EARLY) lane -> live rows its limit was last uploaded for
        self._last_launch = None  # (LANE_EARLY) the latest round queued by _launch / _lane_early
        self._le_block = (
            False  # (LANE_EARLY) a lookup candidate at the early round's anchors: next round the host's way
        )
        self._dlh = None  # (DFLASH_DEV_LOOK) the host's view of the device lookup state (devlook.DevLookHost)
        self._pf_n = 0  # (LANE_EARLY) prefill calls so far
        self._lanes = {}  # users per pass -> BatchedDFlashRunner (the 32-user one owns the drafter)
        self._prefill_queue = None  # (slot, prompt length) per single-user prefill of the current prefill call
        # a round queued right after the previous one, from each row's expected next (token, position): dict(rows,
        # alloc, host, event); stale once the rows move (slot_remap) or a prefill runs
        self._ahead = None
        self._stale = False
        self._fresh = set()  # slots prefilled since the round queued ahead was launched
        self._bootp = {}  # (lv SHIFT) slot -> this step's bootstrap / folded round result (the latest round for it)
        self._b1 = None  # the batch-1 runner (B1)
        self._b2 = None  # the two-user runner on the batch-1 runner (B2)
        self._b2_tables = None  # (target rows, drafter rings) last uploaded to it
        self._b1_dt = None  # the drafter cache the batch-1 drafter's page table points at
        self._b1_pt = None  # the target page table row last copied into the batch-1 verify pass
        # (row, token, position) the batch-1 runner's last queued round wrote on the device as its next round's inputs,
        # once that round is collected (None: unknown); a round from exactly there needs no host writes of its inputs
        self._b1_dev = None
        self._b1_seq = 0  # batch-1 rounds launched (the collect of the latest one sets _b1_dev)
        self._bstats = dict(rounds=0, bootstrap_rounds=0, ahead_used=0, ahead_dropped=0, tokens=0, partial_rows=0,
                            steps=0, t_decode=0.0, t_propose=0.0, t_wait=0.0, t_gap=0.0, t_prefill=0.0,
                            prefills=0)  # fmt: skip
        self._t_last = None  # end of the latest decode / propose / prefill call (host time between calls: t_gap)
        self._hist = [None] * USERS  # state slot -> the request's tokens (prompt + output, through the anchor)
        self._lidx = [None] * USERS  # state slot -> [dict key -> end indices, indexed length]
        self._lstat = dict(lr=0, la=0, dr=0, da=0, h=[0] * 9)
        self._plen = [0] * USERS  # state slot -> prompt length
        # per slot: running acceptance of its drafter rounds and of its lookup rounds (by source: prompt, output), and
        # lookup candidates skipped since the last lookup round
        self._dema = [3.0] * USERS
        self._lema = [[4.0, 4.0] for _ in range(USERS)]
        self._lskip = [0] * USERS
        self._post = [False] * USERS  # (diagnosis) the request committed an end token (<|return|> / <|call|>)
        # DFLASH_PREEND (log only): per slot [prompt len, first token time, end token time, end token position,
        # last committed position, last commit time]
        self._pe = [None] * USERS
        self._rq = [
            [0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] for _ in range(USERS)
        ]  # per slot: lookup rounds, their tokens, drafter rounds, tokens

    # -- construction ------------------------------------------------------------------------------------------------
    def _build_dflash(self, kv_cache):
        from .batched import BatchedDFlashRunner, hold_prefill_l1

        model = self.model[0]
        args = self.model_args[0]
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        block_size = int(kv[0][0].shape[2])
        self._lv_kv = kv  # (lv RELSNAP) per layer [k cache, v cache]
        # (the + KQ: a round anchored at max_seq_len - 1 writes K / V KQ positions past it; those entries are the null
        # block, so the write reads no entry past the row)
        # (DFLASH_PT_PAD: spare page-table columns (null block 0): a verify block at the length limit writes up to 7
        # positions past max_seq_len; without them its block index runs past its row into the next row / buffer)
        self._kv_block_size = block_size  # vLLM's KV block (page table entries), not the drafter's block
        pad = int(os.environ.get("DFLASH_PT_PAD", "0"))
        self._dflash_pt_width = -(-(int(args.max_seq_len) + KQ) // block_size) + pad
        self._pt = torch.zeros(USERS, self._dflash_pt_width, dtype=torch.int32)
        # (block 0 is vLLM's null block: rows no request owns write their K / V there)
        r = BatchedDFlashRunner(self, model, self._pt.clone(), kv, users=USERS, window=DRAFT_WINDOW, ring=RING,
                                cache_users=USERS + 1 + DRING_POOL)  # fmt: skip
        if DRING:
            import collections as _col

            self._dring = _col.OrderedDict()  # key -> drafter pool cache index j (cache USERS + 1 + j)
            self._dring_free = list(range(DRING_POOL))
            self._dring_res = {}  # slot -> resume position restored from a drafter snapshot (this prefill)
            self._dring_stats = dict(made=0, evict=0, restored=0, dup=0)
            self._dring_eff = (
                {}
            )  # (DRING_PF) slot -> first position whose drafter context this prefill left in the ring
        assert r.block == K + 1 and len(r.lanes) == 1, (r.block, len(r.lanes))
        self._dflash = r
        assert MAX_USERS <= USERS, f"DFLASH_LANES {LANES}: at most {USERS} users"
        # (the 32-user runner owns the drafter and its caches; it runs rounds only as a lane of its own)
        self._lanes = {USERS: r} if USERS in LANES else {}
        low = lambda: model.mesh_device.lowest_occupied_compute_l1_address() or 0
        logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {USERS}-user runner: {low()}")
        for L in sorted(LANE4):
            if L in LANES and (L * 4) % 32 == 0:
                self._lanes[L] = BatchedDFlashRunner(self, model, self._pt[:L].clone(), kv, users=L,
                                                     window=DRAFT_WINDOW, block=4, share=r)  # fmt: skip
                if LOOK2:  # (a row's two slots are adjacent lane users: their cache writes in two programs)
                    ln_ = self._lanes[L]
                    for kw_ in (ln_.verify.kv_write, ln_.draft.kv_write, ln_.draft.kv_write_ctx):
                        kw_.par_split = True
                logger.info(f"gpt-oss batched DFlash: {L}-user lane with 4-row blocks; lowest resident L1 {low()}")
        for L in sorted(set(LANES)):
            if 0 < L < USERS and L not in LANE4:
                assert (L * r.block) % 32 == 0, f"DFLASH_LANES: {L} users x {r.block} rows is not whole 32-row tiles"
                self._lanes[L] = BatchedDFlashRunner(self, model, self._pt[:L].clone(), kv, users=L,
                                                     window=DRAFT_WINDOW, block=r.block, share=r)  # fmt: skip
                if LOOKUP_KX:  # (DFLASH_LOOKUP_K: a row's two 8-row slots are adjacent lane users, as for LOOK2)
                    ln_ = self._lanes[L]
                    for kw_ in (ln_.verify.kv_write, ln_.draft.kv_write, ln_.draft.kv_write_ctx):
                        kw_.par_split = True
                logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {L}-user lane: {low()}")
        if DEV_LOOK:
            self._dev_look_setup(model, args)
        if os.environ.get("DFLASH_FASTADD", "0") == "1":
            _install_fastadd()
        if os.environ.get("DFLASH_TIMEFN"):
            _install_timefn()
        if os.environ.get("DFLASH_SAMPLER"):
            _start_sampler()
        if os.environ.get("DFLASH_BLOCKBENCH"):  # (diagnosis: traced lane round time vs block rows; then exit)
            self._blockbench(model, kv, r)
        self._spare = USERS  # the spare drafter cache (rows that hold no request)
        # the runner's TargetCapture records every prefill: off; the taps run only around a request's prefill
        for L in r.draft.target_layer_ids:
            self._dflash_hooks[L + 1] = lambda t, rows_split=False, L=L: self._tap(L, t, rows_split)
            model.layers[L + 1].capture_input = None
        self._tap_layers = list(r.draft.target_layer_ids)
        self._tap_range = (0, 0)
        self._tap_rows = {}
        # every prompt-context shape before vLLM's warmup traces (dflash/vllm.py: a buffer allocated after a trace's
        # capture can be overwritten when it replays): with the ring, one chunk of ceil((n - first) / 64) blocks
        bs = int(r.draft.block_size)
        for n in [bs * k for k in range(1, DRAFT_WINDOW // bs + 1)] + [DRAFT_WINDOW + bs - 1]:
            f = ttnn.from_torch(torch.zeros(1, 1, n, r.draft.ctx_in), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=model.mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh_device))  # fmt: skip
            r.draft.add_prompt_context(f, user=self._spare, n=n)
            f.deallocate(True)
        if SEL:  # (the long-prompt context: rows from a start past 0, 1024 or 1088 rows)
            r.draft.use_rope_gather()
            E_ = DRING_EXTRA
            for n in (2 * DRAFT_WINDOW + E_, 2 * DRAFT_WINDOW + E_ + 1):
                f = ttnn.from_torch(torch.zeros(1, 1, DRAFT_WINDOW + bs + E_, r.draft.ctx_in), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=model.mesh_device,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh_device))  # fmt: skip
                r.draft.add_prompt_context(f, user=self._spare, n=n, start=(n - DRAFT_WINDOW - E_) // bs * bs, extra=E_)
                f.deallocate(True)
            if DRING:  # (a restored resume: rows from the resume position, 64 .. window + 2 blocks)
                for k_ in range(1, (DRAFT_WINDOW + 2 * bs) // bs + 1):
                    x0_ = 4 * DRAFT_WINDOW
                    f = ttnn.from_torch(torch.zeros(1, 1, DRAFT_WINDOW + bs + E_, r.draft.ctx_in), dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=model.mesh_device,
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh_device))  # fmt: skip
                    r.draft.add_prompt_context(f, user=self._spare, n=x0_ + bs * k_, start=x0_, skip=True, extra=E_)
                    f.deallocate(True)
        self._seed_round_inputs()
        # one eager round per lane (compiles it, allocates its lazily built buffers) whose outputs stay as the
        # traced round's resident outputs: everything a lane keeps is allocated before any trace is captured
        for L, lane in self._lanes.items():
            lane.alloc_round_out()
            logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {L}-user lane's first round: {low()}")
        if B1:
            self._build_b1(model, args, kv)
            logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the batch-1 runner: {low()}")
        ttnn.synchronize_device(model.mesh_device)
        self._l1_fence = None
        if L1_FENCE > 0:
            self._l1_fence_set(model.mesh_device)
        hold_prefill_l1(model)
        if B1:  # (ttnn.rms_norm's full-width circular buffers do not fit below the batch-1 runner's resident L1)
            r.draft.use_small_hidden_norm()
            for norm in [model.norm] + [
                n for l in model.layers for n in (l.input_layernorm, l.post_attention_layernorm)
            ]:
                norm.set_small(True)
        logger.info(
            f"gpt-oss batched DFlash: drafter loaded and compiled ({USERS} users, K={K}, window {DRAFT_WINDOW}, ring "
            f"{RING} blocks, page table width {self._dflash_pt_width}, lanes {sorted(self._lanes)})"
        )
        if KVX:
            self._kvx_retarget(model)

    def _kvx_retarget(self, model):
        """(DFLASH_KVX) every layer's routed prefill experts (dense TP mode) read the batch-1 model's gate|up stream and
        the batch-1 verify's balanced down copy (prefill_routed.py retarget_b1_kwargs); with DFLASH_KVX_CHECK each
        layer's MoE output on a random input is first bit-compared against the dense weights (loaded for the check)."""
        from ..experts.prefill_routed import decode_stream_kinds

        assert self._b1 is not None, "DFLASH_KVX needs the batch-1 runner (DFLASH_B1=1): prefill reads its weights"
        m1, v1 = self._b1_model, self._b1.verify
        mesh = model.mesh_device
        bad = 0
        for li, L in enumerate(model.layers):
            rp = L.mlp.routed_prefill
            dw = L.mlp.experts.dense_decode_weights
            dw1 = m1.layers[li].mlp.experts.decode_weights
            kinds = decode_stream_kinds(li)
            assert rp is not None and rp.tp_dense and kinds is not None and dw1 is not None, li
            kw = rp.retarget_b1_kwargs(dw1.gate_up_stream, kinds[0], dw1.intermediate_padded, v1.down_bal[li],
                                       v1.w_split[li], v1._bal_plan)  # fmt: skip
            if KVX_CHECK:
                ws = [w.load() if hasattr(w, "load") else w for w in (dw.gate, dw.up, dw.down)]
                g = torch.Generator().manual_seed(1234 + li)
                S, H = 1024, model.hf_config.hidden_size
                x = ttnn.from_torch(torch.randn(1, 1, S, H, generator=g), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
                idx, w = L.mlp.routed_router(x, True, 1)
                outs = []
                own = rp._table_kwargs
                for k_ in (rp.dense_kwargs(*ws), kw):
                    rp._table_kwargs = k_
                    o = rp(x, idx, w, batch_size=1)
                    outs.append(torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(o)]))
                    ttnn.deallocate(o)
                rp._table_kwargs = own
                ttnn.deallocate(idx)
                ttnn.deallocate(w)
                ttnn.deallocate(x)
                for w_, d_ in zip(ws, (dw.gate, dw.up, dw.down)):
                    if w_ is not d_:
                        w_.deallocate(True)
                same = torch.equal(outs[0], outs[1])
                bad += not same
                logger.info(f"DFLASH_KVX_CHECK layer {li}: dense vs batch-1 weights {'IDENTICAL' if same else 'DIFFER'} "
                            f"(max abs diff {(outs[0] - outs[1]).abs().max().item():.3g}, mean abs {outs[0].abs().mean().item():.3g}, "
                            f"split {v1.w_split[li]}, gate|up {kinds[0]})")  # fmt: skip
            old_pages = rp._table_kwargs["weight_pages"]
            rp._table_kwargs = kw
            rp.weight_pages = kw["weight_pages"]
            rp._dense_sources = None
            ttnn.deallocate(old_pages)
        ttnn.synchronize_device(mesh)
        logger.info(f"gpt-oss batched DFlash: DFLASH_KVX: the batch-32 routed prefill reads the batch-1 weights "
                    f"({len(model.layers)} layers{f', check: {bad} layers differ' if KVX_CHECK else ''})")  # fmt: skip
        if KVX_CHECK and bad and os.environ.get("DFLASH_KVX_CHECK_STRICT", "1") == "1":
            raise RuntimeError(f"DFLASH_KVX_CHECK: {bad} layers differ")

    def _l1_fence_set(self, mesh):
        """(DFLASH_L1_FENCE=X) X bytes per bank of free L1 right under the resident buffers, kept apart from the free L1
        below by a pinned 64 B fence buffer, which becomes the lowest resident address (the prefill ops' l1_end).

        Each prefill shape's CCL ops allocate global semaphores (64 B per core) that stay with their cached programmes.
        An L1 allocation takes the highest free range it fits, so without the fence a semaphore built while a large
        prefill transient sits right under the resident buffers lands under that transient and stays there after it is
        freed, below l1_end (DFLASH_APC's resumed prefills with DFLASH_B1_DEAD: 4 semaphores 62 KB under it, and the
        routed-expert MoE's static circular buffers clash with them at boot). With the fence the semaphores fill the
        free range above it instead (the agent profile's boot uses ~15 KB of it) and l1_end stays put."""
        grid = mesh.compute_with_storage_grid_size()
        nb = int(grid.x) * int(grid.y)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        top = mesh.lowest_occupied_compute_l1_address() or 0

        def l1(nbytes):  # (one row-major page of nbytes per L1 bank)
            return ttnn.from_torch(
                torch.zeros(1, 1, nb, nbytes // 2, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=rep,
            )

        # (free ranges above the resident floor, holes left by freed or relocated buffers, are taken first: a piece
        # placed there stays allocated; it holds nothing and does not move l1_end)
        held = []
        arena = None
        for _ in range(256):
            t = l1(L1_FENCE)
            if t.buffer_address() + L1_FENCE == top:
                arena = t
                break
            held.append(t)
        assert arena is not None, f"DFLASH_L1_FENCE: no {L1_FENCE} B range right under the resident floor {top}"
        a0 = arena.buffer_address()
        fence = None
        for _ in range(8192):
            t = l1(64)
            if t.buffer_address() + 64 == a0:
                fence = t
                break
            held.append(t)
        assert fence is not None, f"DFLASH_L1_FENCE: no fence range right under {a0}"
        f0 = fence.buffer_address()
        arena.deallocate(True)
        ttnn.synchronize_device(mesh)
        self._l1_fence = fence
        self._l1_fence_held = held
        self._l1_fence_low = f0
        assert (mesh.lowest_occupied_compute_l1_address() or 0) == f0, (f0, a0, top)
        logger.info(f"gpt-oss batched DFlash: DFLASH_L1_FENCE {L1_FENCE}: free L1 [{a0}, {top}) above a fence at {f0}; "
                    f"{len(held)} pieces filled free ranges above the resident floor; lowest resident L1 {top} -> {f0}")  # fmt: skip

    def _l1_fence_check(self):
        """(DFLASH_L1_FENCE) before a prefill: resident L1 below the fence (its free range overflowed) lowers l1_end."""
        if getattr(self, "_l1_fence", None) is None:
            return
        m_ = self.model[0]
        lo_ = m_.mesh_device.lowest_occupied_compute_l1_address() or 0
        if lo_ and lo_ < self._l1_fence_low:
            from .batched import hold_prefill_l1

            logger.warning(f"gpt-oss batched DFlash: DFLASH_L1_FENCE range full: resident L1 at {lo_} below the fence "
                           f"{self._l1_fence_low}; prefill l1_end lowered to it (a larger DFLASH_L1_FENCE avoids this)")  # fmt: skip
            self._l1_fence_low = lo_
            hold_prefill_l1(m_)

    def _blockbench(self, model, kv, r):
        """DFLASH_BLOCKBENCH=POS[,POS2..]: per (block, users) a fresh lane (the drafter shared), traced, its round timed
        (each round synchronized) at context position POS; logs DFLASH_BLOCKBENCH lines, then raises SystemExit."""
        import time as _t

        from .batched import BatchedDFlashRunner

        mesh = model.mesh_device
        poss = [int(x) for x in os.environ["DFLASH_BLOCKBENCH"].split(",")]
        cases = [(8, 4), (8, 8), (4, 8), (8, 16), (4, 16), (8, 32), (4, 32)]
        cmp_ = os.environ.get("DFLASH_BLOCKBENCH_CMP", "0") == "1"
        if cmp_:
            cases = [(8, 32), (4, 32)]
        res_ = {}
        from . import batched as _bmod

        abls_ = [x for x in os.environ.get("DFLASH_BLOCKBENCH_ABL", "").split(",")]  # e.g. ",ar,ba,moe,ar+ba"
        if os.environ.get("DFLASH_BLOCKBENCH_CASES"):
            cases = [tuple(int(v) for v in c.split("x")) for c in os.environ["DFLASH_BLOCKBENCH_CASES"].split(",")]
        cases = [(B, L, ab) for (B, L) in cases for ab in abls_]
        for B, L, ab_ in cases:
            _bmod._ABL = set(x for x in ab_.split("+") if x and x not in ("dyn", "tq2", "pipe", "ba3"))
            # (pseudo ablation "dyn": the block-attention pool split for this case only, on the same KV as the others)
            os.environ["DFLASH_BA_DYN"] = "1" if "dyn" in ab_.split("+") else "0"
            # (img_ba3: pseudo ablations for this case only: "pipe" = BA_FIXM + BA_LMM + BA_PIPE; "tq2" = BA_LMM +
            # DFLASH_BA_TQ2; "ba3" = tq2 + DFLASH_BA3 (ba_compute_ba3.cpp, BA3_G as launched, default 8); none of them:
            # the serve's block attention (all four off))
            toks_ = ab_.split("+")
            on_ = set()
            if "pipe" in toks_:
                on_ |= {"BA_FIXM", "BA_LMM", "BA_PIPE"}
            if "tq2" in toks_ or "ba3" in toks_:
                on_ |= {"BA_LMM", "DFLASH_BA_TQ2"}
            if "ba3" in toks_:
                on_.add("DFLASH_BA3")
            for k_ in ("BA_FIXM", "BA_LMM", "BA_PIPE", "DFLASH_BA_TQ2", "DFLASH_BA3"):
                if k_ in on_:
                    os.environ[k_] = "1"
                else:
                    os.environ.pop(k_, None)
            pt = self._pt[:L].clone()
            if os.environ.get("DFLASH_BLOCKBENCH_PT", "0") == "1":  # distinct KV pages per user (spread over DRAM)
                nb = int(kv[0][0].shape[0]) - 1
                for u in range(L):
                    pt[u] = 1 + (u * 997 + torch.arange(pt.shape[1])) % nb
            lane = BatchedDFlashRunner(self, model, pt, kv, users=L, window=DRAFT_WINDOW, block=B,
                                       share=r)  # fmt: skip
            for l in lane.lanes:
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(torch.full((1, 1, 1, L), 1.0e6), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), l.limit)  # fmt: skip
            for P in poss:
                if os.environ.get("DFLASH_BLOCKBENCH_SPREAD", "0") == "1":  # uneven contexts: 0.4 P .. 1.2 P
                    ps_ = [int(P * (0.4 + 0.8 * ((u * 5) % L) / max(1, L - 1))) // 8 * 8 + u for u in range(L)]
                else:
                    ps_ = [P + 97 * u for u in range(L)]
                lane._set_inputs(ps_, [1000 + u for u in range(L)])
                if os.environ.get("DFLASH_BLOCKBENCH_LOOK", "0") == "1":  # varied verify tokens: realistic MoE routing
                    g = torch.Generator().manual_seed(P + L + B)
                    lane.set_look(torch.randint(1000, 150000, (1, 1, lane.rows, 1), generator=g).float())
                lane.capture_traces()
                for _ in range(3):
                    ttnn.execute_trace(mesh, lane.traces[0], cq_id=0, blocking=True)
                ttnn.synchronize_device(mesh)
                n = 30
                if (
                    os.environ.get("DFLASH_BB_PROF", "0") == "1"
                ):  # (device profile of 2 rounds only: flush the warmup's markers first)
                    ttnn.ReadDeviceProfiler(mesh)
                    for _ in range(2):
                        ttnn.execute_trace(mesh, lane.traces[0], cq_id=0, blocking=True)
                    ttnn.ReadDeviceProfiler(mesh)
                    logger.info("DFLASH_BB_PROF read")
                t = _t.perf_counter()
                for _ in range(n):
                    ttnn.execute_trace(mesh, lane.traces[0], cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh)
                ms = (_t.perf_counter() - t) / n * 1e3
                t = _t.perf_counter()
                for _ in range(n):  # one round at a time, as the server runs them
                    ttnn.execute_trace(mesh, lane.traces[0], cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                ms1 = (_t.perf_counter() - t) / n * 1e3
                logger.info(
                    f"DFLASH_BLOCKBENCH abl {ab_ or 'none'} block {B} users {L} rows {B * L} pos {P}: {ms:.2f} ms/round "
                    f"(one at a time {ms1:.2f})"
                )
                if os.environ.get("DFLASH_BLOCKBENCH_DUMP"):  # the round's drafts and posteriors, for an A/B compare
                    import json as _json

                    rd_ = [
                        ttnn.to_torch(ttnn.get_device_tensors(t_)[0]).reshape(-1).long().tolist()
                        for t_ in lane.lanes[0].round_out[:2]
                    ]
                    with open(os.environ["DFLASH_BLOCKBENCH_DUMP"], "a") as f_:
                        f_.write(_json.dumps(dict(B=B, L=L, P=P, abl=ab_, ms=ms, out=rd_)) + "\n")
                if cmp_:
                    rd_ = [
                        ttnn.to_torch(ttnn.get_device_tensors(t_)[0]).reshape(-1).long().tolist()
                        for t_ in lane.lanes[0].round_out[:2]
                    ]
                    res_[(B, P)] = rd_
                    if B == 4 and (8, P) in res_:
                        d8, p8 = res_[(8, P)]
                        d4, p4 = rd_
                        n0 = nall = nrow = 0
                        for u in range(L):
                            a8 = [p8[i * L + u] for i in range(8)]
                            a4 = [p4[i * L + u] for i in range(4)]
                            q8 = [d8[i * L + u] for i in range(8)]
                            q4 = [d4[i * L + u] for i in range(4)]
                            n0 += a8[0] == a4[0]
                            k_ = 1  # rows whose drafts so far agree: the posterior there must agree
                            while k_ < 4 and q8[k_] == q4[k_]:
                                k_ += 1
                            nrow += k_
                            nall += sum(a8[i] == a4[i] for i in range(k_))
                            if u < 3:
                                logger.info(f"DFLASH_BBCMP u{u} drafts8 {q8} drafts4 {q4} post8 {a8} post4 {a4}")
                        logger.info(
                            f"DFLASH_BBCMP pos {P}: posterior row 0 equal {n0}/{L}; comparable rows equal {nall}/{nrow}"
                        )
                lane.release_traces()
            del lane
        raise SystemExit("DFLASH_BLOCKBENCH done")

    def _build_b1(self, model, args, kv):
        from ..common import create_tt_model
        from .draft import DFlashDraft
        from .runner import DFlashRunner

        # the batch-1 verify runs the fused decode layers (fused_decode/: streamed decode weights, the decode terminal),
        # which a model builds only for one token per device: a second, batch-1 model of the same weights (its own
        # decode-only weight copies; prefill and the KV cache stay with the 32-user model)
        low = lambda tag: logger.info(f"gpt-oss batched DFlash: lowest resident L1 after {tag}: "
                                      f"{model.mesh_device.lowest_occupied_compute_l1_address() or 0}")  # fmt: skip
        from .. import model as _model_mod

        share = os.environ.get("DFLASH_B1_SHARE", "1") == "1"  # one embedding table, no unused batch-1 copies
        _model_mod.SHARED_EMBEDDING = model.embedding_weight if share else None
        try:
            _, m1, _, _ = create_tt_model(mesh_device=model.mesh_device, max_batch_size=1,
                                          max_seq_len=int(args.max_seq_len), dtype=ttnn.bfloat8_b, state_dict=None,
                                          create_kv_cache=False)  # fmt: skip
        finally:
            _model_mod.SHARED_EMBEDDING = None
        assert m1.fused_decode, "the batch-1 model did not build the fused decode layers"
        self._b1_model = m1
        low("the batch-1 model")
        d = DFlashDraft(model.mesh_device, m1, max_positions=int(args.max_seq_len))
        low("the batch-1 drafter")
        bd = self._dflash.draft
        assert bd.ring == RING and d.block_size == bd.block_size, (bd.ring, d.block_size, bd.block_size)
        assert [tuple(c.shape)[1:] for c in d.caches[0]] == [tuple(c.shape)[1:] for c in bd.caches[0]]
        # the batch-1 drafter works in the batched drafter's caches (its page table: a request's ring), its own freed
        own, d.caches = d.caches, bd.caches
        for pair in own:
            for c in pair:
                c.deallocate(True)
        # (DFLASH_B1_DEAD, default off) the batch-1 runner's (and two-user runner's) L1-sharded buffers go to dead space
        # of the resident buffers before them (deadspace.py, as DFLASH_B2_R8), so they do not lower the resident L1
        # floor that the prefill ops' circular buffers must end below (the routed experts' K-blocks, SDPA chunks).
        # Prefill then gets more L1 (wider expert K blocks): its numerics change.
        self._b1_dead = None
        if os.environ.get("DFLASH_B1_DEAD", "0") == "1":
            from .deadspace import DeadSpace

            self._b1_dead = DeadSpace(model.mesh_device)
            self._b1_dead_before = self._b1_dead.live()
            self._b1_dead_low0 = model.mesh_device.lowest_occupied_compute_l1_address() or 0
            self._b1_dead_cm = self._b1_dead.capture("b1 runner")
            self._b1_dead_cm.__enter__()
        self._b1 = DFlashRunner(self, m1, torch.zeros(1, self._dflash_pt_width, dtype=torch.int32), kv, d)
        low("the batch-1 runner (fused verify, fused draft)")
        if share:  # the fused verify reads its balanced down copy (down_bal); the batch-1 model never prefills
            freed = 0
            for L in m1.layers:
                dw = L.mlp.experts.decode_weights
                ts = [dw.down_stream] if dw is not None else []
                rp = L.mlp.routed_prefill
                if rp is not None:
                    for name in ("down_biases", "up_biases", "gate_biases"):
                        x = getattr(rp, name, None)
                        ts += (
                            list(x.values() if isinstance(x, dict) else x) if isinstance(x, (list, tuple, dict)) else []
                        )
                for t in ts:
                    if isinstance(t, ttnn.Tensor) and t.is_allocated():
                        freed += 1
                        t.deallocate(True)
            ttnn.synchronize_device(model.mesh_device)
            logger.info(
                f"gpt-oss batched DFlash: freed {freed} unused batch-1 model tensors (down streams, prefill biases)"
            )
        self._b1.set_draft_window(DRAFT_WINDOW)
        if B1TAB:  # (before any capture: a later allocation could sit where a trace's intermediates replay)
            self._b1tab_alloc()
        self._b1stage = None
        if B1STAGE:
            assert B1TAB, "DFLASH_B1STAGE needs DFLASH_B1TAB"
            self._b1stage_alloc()
        for L in d.target_layer_ids:  # (its TargetCapture hooks: the batch-1 model never prefills)
            m1.layers[L + 1].capture_input = None
        self._seed_b1()
        self._b1.compile()
        ttnn.synchronize_device(model.mesh_device)
        low("the batch-1 compile pass")
        if B2:
            from .two_user import TwoUserRunner

            self._b2 = TwoUserRunner(self._b1)
            low("the two-user verify (constructed)")
            _b2_l1_walk(self._b2.v2, self._b1.verify, os.environ.get("DFLASH_B2_SHARE", "0") == "1")
            low("the two-user verify (after sharing)")
            self._seed_b2()
            self._b2.round_pass()  # (compiles it, allocates its lazily built buffers before any capture)
            if B2_R8:  # (DFLASH_B2_R8: the 16-row two-user round too, all its L1 in dead space)
                self._b2.build_r8()
                self._seed_b2()
                self._b2.first_pass_r8()
                low("the 16-row two-user verify (dead space)")
            ttnn.synchronize_device(model.mesh_device)
            low("the two-user runner")
        if self._b1_dead is not None:
            from .deadspace import leftover

            self._b1_dead_cm.__exit__(None, None, None)
            ttnn.synchronize_device(model.mesh_device)
            new = set(self._b1_dead.live()) - set(self._b1_dead_before)
            n_tree = self._b1_dead.relocate_tree([self], new, "b1 (tree)")
            ttnn.synchronize_device(model.mesh_device)
            logger.info(f"gpt-oss batched DFlash: DFLASH_B1_DEAD moved {self._b1_dead.moved} ({n_tree} by tree), "
                        f"kept {self._b1_dead.kept[:12]}, owners {self._b1_dead.check()}, lowest resident L1 "
                        f"{self._b1_dead_low0} -> {model.mesh_device.lowest_occupied_compute_l1_address() or 0}; "
                        f"left: {leftover(self._b1_dead, self._b1_dead_before)}")  # fmt: skip

    def _seed_b2(self):
        """Two-user round inputs at position 0 on vLLM's null KV block, both users on the spare drafter cache."""
        zero = torch.zeros(self._dflash_pt_width, dtype=torch.int32)
        self._b2_tables = None
        self._b2_dev = None
        self._b2.set_target_tables([zero, zero])
        self._b2.set_draft_tables([self._spare, self._spare])
        mask = int(self._b1.draft.mask_token_id)
        self._b2.set_round([mask, mask], [0, 0])
        if self._b2.v8 is not None:  # (DFLASH_B2_R8: position 0 on the null KV block, the null sliding ring rows)
            v8 = self._b2.v8
            self._b2r8_tables = None
            self._b2.set_target_tables_r8([zero, zero])
            if v8.swa_page_table is not v8.page_table:
                host = ttnn.from_torch(torch.zeros(v8.M, self._dflash_pt_width, dtype=torch.int32), dtype=ttnn.int32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(v8.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, v8.swa_page_table)
            self._b2.set_round_r8([mask, mask], [0, 0])
        self._b1_dev = None

    def _seed_b1(self):
        """Batch-1 round inputs at position 0 on vLLM's null KV block (an eager pass then writes nothing live)."""
        self._b1_dev = None
        self._b1_page_table(torch.zeros(self._dflash_pt_width, dtype=torch.int32))
        self._b1_draft_table(self._spare)
        self._b1.draft.set_draft_inputs(int(self._b1.draft.mask_token_id), 0)
        self._b1.verify.set_positions(0)
        if getattr(self._b1, "verify16", None) is not None:  # (DFLASH_B1_LOOK16)
            self._b1.verify16.set_positions(0)
        if SWR:  # (the sliding layers too: an eager or capture pass otherwise writes into the last request's ring)
            v = self._b1.verify
            host = ttnn.from_torch(torch.zeros(v.M, self._dflash_pt_width, dtype=torch.int32), dtype=ttnn.int32,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, v.swa_page_table)
            v16 = getattr(self._b1, "verify16", None)
            if v16 is not None:  # (DFLASH_B1_LOOK16)
                host = ttnn.from_torch(torch.zeros(v16.M, self._dflash_pt_width, dtype=torch.int32), dtype=ttnn.int32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(v16.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, v16.swa_page_table)
            self._b1_swp = None
        self._v16_pt = self._v16_sw = None  # (DFLASH_B1_K15: _v16_tables rewrites them)

    def _b1tab_alloc(self):
        v, d = self._b1.verify, self._b1.draft
        rep_ = lambda m: ttnn.ReplicateTensorToMesh(m)
        dev = lambda x, like, m: ttnn.from_torch(x.contiguous(), dtype=ttnn.int32, layout=like.layout, device=m,
                                                 memory_config=like.memory_config(), mesh_mapper=rep_(m))  # fmt: skip
        assert tuple(v.page_table.shape)[-2:] == (v.M, self._dflash_pt_width), (v.page_table.shape, v.M)
        zero = torch.zeros(v.M, self._dflash_pt_width, dtype=torch.int32)
        self._b1tab_pt = [dev(zero, v.page_table, v.mesh) for _ in range(USERS)]
        self._b1tab_ptm = [None] * USERS
        nr = int(d.page_table.shape[0])
        self._b1tab_dt = [dev((p * RING + torch.arange(d.num_blocks) % RING).int()[None].repeat(nr, 1), d.page_table,
                              d.mesh_device) for p in range(USERS + 1)]  # fmt: skip
        self._b1tab_sw = None
        if SWR and getattr(self, "_swr", None) is not None:
            self._b1tab_sw = [dev(self._swr.rows[p].reshape(1, -1).repeat(v.M, 1).int(), v.swa_page_table, v.mesh)
                              for p in range(int(self._swr.rows.shape[0]))]  # fmt: skip
        ttnn.synchronize_device(v.mesh)
        logger.info(
            f"gpt-oss batched DFlash: DFLASH_B1TAB {USERS} verify tables {tuple(v.page_table.shape)}, "
            f"{USERS + 1} drafter tables {tuple(d.page_table.shape)}, "
            f"{0 if self._b1tab_sw is None else len(self._b1tab_sw)} sliding tables"
        )

    def _tabstat(self, k, t):
        z = self._lstat.setdefault(k, [0, 0.0])
        z[0] += 1
        z[1] += (time.perf_counter() - t) * 1e3

    def _b1_swa(self, p):
        if not SWR or getattr(self, "_b1_swp", None) == p:
            return
        v = self._b1.verify
        t_ = time.perf_counter()
        if B1TAB and getattr(self, "_b1tab_sw", None) is not None and p < len(self._b1tab_sw):
            ttnn.copy(self._b1tab_sw[p], v.swa_page_table)
            self._b1_swp = p
            self._tabstat("tab_swc", t_)
            return
        host = ttnn.from_torch(self._swr.rows[p].reshape(1, -1).repeat(v.M, 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, v.swa_page_table)
        self._b1_swp = p
        if TABSTAT:
            self._tabstat("tab_sw", t_)

    def _k15_gate(self, u):
        """(DFLASH_B1_K15) whether row u's lookup round (its candidate just found by _lookup) goes 16-row."""
        if not K15_BM and not K15_PREV:
            return True
        bm_ok = K15_BM > 0 and getattr(self, "_lkd", None) is not None and u in self._lkd and self._lkd[u][1] >= K15_BM
        prev_ok = K15_PREV and getattr(self, "_lfull", None) is not None and self._lfull.get(u, False)
        if K15_OR:
            return bm_ok or prev_ok
        return (bm_ok or not K15_BM) and (prev_ok or not K15_PREV)

    def _v16_tables(self, u):
        """(DFLASH_B1_K15) the 16-row verify's page table (row u's, 16 rows) and sliding ring rows, host-written when they
        differ from what it holds (the 8-row verify's B1TAB device copies do not reach it)."""
        v16 = self._b1.verify16
        row = self._pt[u]
        if getattr(self, "_v16_pt", None) is None or not torch.equal(row, self._v16_pt):
            host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v16.M, 1), dtype=ttnn.int32,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(v16.mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, v16.page_table)
            self._v16_pt = row.clone()
            self._lstat["l16_ptw"] = self._lstat.get("l16_ptw", 0) + 1
        if SWR and getattr(self, "_swr", None) is not None:
            p = self._phys[u]
            if getattr(self, "_v16_sw", None) != p:
                host = ttnn.from_torch(self._swr.rows[p].reshape(1, -1).repeat(v16.M, 1).int(), dtype=ttnn.int32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(v16.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, v16.swa_page_table)
                self._v16_sw = p
                self._lstat["l16_sww"] = self._lstat.get("l16_sww", 0) + 1

    def _b1_page_table(self, row, u=None):
        if self._b1_pt is not None and torch.equal(row, self._b1_pt):
            return
        v = self._b1.verify
        self._b1_pt = row.clone()
        t_ = time.perf_counter()
        if B1TAB and u is not None and getattr(self, "_b1tab_pt", None) is not None and u < len(self._b1tab_pt):
            m_ = self._b1tab_ptm[u]
            if m_ is None or not torch.equal(row, m_):  # (the row's own table: rewritten when vLLM adds a block)
                host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, self._b1tab_pt[u])
                self._b1tab_ptm[u] = row.clone()
                self._tabstat("tab_ptw", t_)
                t_ = time.perf_counter()
            ttnn.copy(self._b1tab_pt[u], v.page_table)
            self._tabstat("tab_ptc", t_)
            return
        host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, v.page_table)
        if TABSTAT:
            self._tabstat("tab_pt", t_)

    def _b1_draft_table(self, phys):
        """Point the batch-1 drafter at drafter cache phys: logical block b at physical phys * RING + b % RING."""
        if self._b1_dt == phys:
            return
        d = self._b1.draft
        self._b1_dt = phys
        t_ = time.perf_counter()
        if B1TAB and getattr(self, "_b1tab_dt", None) is not None and phys < len(self._b1tab_dt):
            ttnn.copy(self._b1tab_dt[phys], d.page_table)
            self._tabstat("tab_dtc", t_)
            return
        row = (phys * RING + torch.arange(d.num_blocks) % RING).int()
        host = ttnn.from_torch(row[None].repeat(int(d.page_table.shape[0]), 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(d.mesh_device))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, d.page_table)
        if TABSTAT:
            self._tabstat("tab_dt", t_)

    def _dev_look_setup(self, model, args):
        """(DFLASH_DEV_LOOK) the device histories / gate state and each eligible lane's lookup tensors (before any lane
        round runs: the eager rounds and the traces include the lookup programs)."""
        from .batched import SAMPLE as _samp_

        why = [n for n, c in (("DFLASH_LOOKUP", LOOKUP), ("DFLASH_LANE_LOOK", LANE_LOOK), ("no DFLASH_LOOKUP_K", not LOOKUP_KX),
                              ("no DFLASH_LOOK2", not LOOK2), ("no DFLASH_LOOKUP_N2", not LOOKUP_N2),
                              ("no DFLASH_LOOKUP_SHADOW", not LOOKUP_SHADOW), ("no DFLASH_LOOKUP_EXP", not os.environ.get("DFLASH_LOOKUP_EXP")),
                              ("DFLASH_LOOKUP_N 4", LOOKUP_N == 4)) if not c]  # fmt: skip
        lanes = {L: ln for L, ln in self._lanes.items()
                 if (ln.block == K + 1 and getattr(ln.lane, "tail_ok", False))
                 or (_samp_ and not getattr(ln.lane, "tail_ok", False) and 1 < ln.block <= K + 1
                     and (ln.block == K + 1 or LANE4_LOOK))}  # fmt: skip
        if why or not lanes:
            logger.warning(f"gpt-oss batched DFlash: DFLASH_DEV_LOOK off (needs {why or 'an eligible lane'})")
            return
        assert LOOKUP_MIN == _dl.LOOKUP_MIN and LOOKUP_SURE == _dl.LOOKUP_SURE and LOOKUP_EXPLORE == _dl.LOOKUP_EXPLORE
        shared = _dl.DevLookShared(model.mesh_device, USERS, int(args.max_seq_len) + 16)
        for ln in lanes.values():
            _dl.lane_enable(ln, shared)
        self._dlh = _dl.DevLookHost(shared)
        self._lstat["dlk"] = self._dlh.stats  # (printed with the lookup stats)
        logger.info(
            f"gpt-oss batched DFlash: DFLASH_DEV_LOOK on lanes {sorted(lanes)}: {USERS} histories of "
            f"{shared.hmax} positions, patch {_dl.PW} words/row, scan {_dl.SCAN or 'all'}"
        )

    def _dl_b1(self, us):
        """(DFLASH_DEV_LOOK) rows run batch-1 / two-user rounds: their host gate state moves on without the device's."""
        if self._dlh is not None:
            self._dlh.st_stale.update(self._phys[u] for u in us)

    def _seed_round_inputs(self):
        """Every row a padding row (position 0, the null KV block, the spare drafter cache), in every lane."""
        for L, lane in self._lanes.items():
            self._upload_tables([False] * L, lane)
            lane._set_inputs([0] * L, [int(lane.draft.mask_token_id)] * L)
        if self._b1 is not None:
            self._seed_b1()
        if self._b2 is not None:
            self._seed_b2()

    def _capture(self):
        for lane in self._lanes.values():
            lane.capture_traces()
        if self._b1 is not None:
            self._b1.capture_traces()
            self._b1_dev = None  # (the capture's eager passes moved the inputs)
        if self._b2 is not None:
            self._seed_b2()
            self._b2.capture()
            self._b1_dev = None

    def _warm_nopad(self, kv_cache):
        """DFLASH_PF_NOPAD: a fresh prompt runs its SDPA (full and sliding) and routed MoE on its real length rounded up
        to DFLASH_PF_NOPAD_GRID rows, shapes the bucket warmup never builds. Run one fresh prefill per such row count
        (a prompt ending just below it, in the bucket it pads to) inside the warmup, so no request pays the build."""
        from ..attention import prefill as _apf_nw

        if not _apf_nw.NOPAD or kv_cache is None or kv_cache[0] is None:
            return
        import time as _tw

        G = _apf_nw.NOPAD_GRID
        top = int(os.environ.get("DFLASH_PF_NOPAD_WARM_MAX", str(int(self.model_args[0].max_seq_len))))
        bs = self._paged_prefill_block_size(kv_cache[0])
        t0, n = _tw.perf_counter(), 0
        for lp in range(G, top + 1, G):
            L = lp - 16  # (get_last_token + 32 = lp)
            P = int(self.model_args[0].get_padded_prefill_len(L))
            if P <= lp or P > top:
                continue
            t1 = _tw.perf_counter()
            self.prefill_forward_text(
                tokens=torch.zeros(1, L, dtype=torch.long),
                prompt_lens=torch.tensor([L], dtype=torch.long),
                empty_slots=[0],
                page_table=torch.zeros(1, -(-L // bs), dtype=torch.int32),
                start_pos=[0],
                kv_cache=kv_cache,
                enable_trace=False,
                model_id_warmup=0,
                sampling_params=None,
            )
            n += 1
            logger.info(
                f"DFLASH_PF_NOPAD warm: {lp} rows (prompt {L}, bucket {P}) {(_tw.perf_counter() - t1) * 1e3:.0f} ms"
            )
        logger.info(f"DFLASH_PF_NOPAD warm: {n} shapes (grid {G}, up to {top}) in {_tw.perf_counter() - t0:.1f} s")

    def _warmup_prefill_resumed_sweep(self, kv_cache):
        """Prefix caching (DFLASH_APC): compile the eager resumed prefill of every suffix bucket a cache hit can take
        (2048 .. 65536: prefill_forward resumes at least DRAFT_WINDOW + 2 blocks before the end) inside the warmup's
        compile-before-record window, so no programme is first built after a trace is recorded."""
        self._warm_nopad(kv_cache)
        super()._warmup_prefill_resumed_sweep(kv_cache)
        if os.environ.get("DFLASH_APC", "0") != "1" or kv_cache is None or kv_cache[0] is None:
            return
        al = int(os.environ.get("DFLASH_APC_ALIGN", "1024"))
        top = int(os.environ.get("DFLASH_APC_TOP", "131072"))
        bs = self._paged_prefill_block_size(kv_cache[0])
        for b in [
            int(x) for x in os.environ.get("DFLASH_APC_WARM", "2048,4096,8192,16384,32768,65536").split(",") if x
        ]:
            cached = al
            total = cached + b - 64
            if total > top - 64:
                continue
            nb = -(-total // bs)
            logger.info(f"gpt-oss batched DFlash: warming the resumed prefill, suffix bucket {b} (cached {cached})")
            self.prefill_forward_text(
                tokens=torch.zeros(1, total, dtype=torch.long),
                prompt_lens=torch.tensor([total], dtype=torch.long),
                empty_slots=[0],
                page_table=torch.zeros(1, nb, dtype=torch.int32),
                start_pos=[cached],
                kv_cache=kv_cache,
                enable_trace=False,
                model_id_warmup=0,
                sampling_params=None,
            )
        if os.environ.get("DFLASH_APC_WARM_RESET", "1") == "1":
            # (the persistent resumed-prefill tensors are rebuilt on the first cache hit: built here, the hits read wrong)
            for m in self.model:
                for name in ("_rope_rm", "_chunk_start_t"):
                    t = getattr(m, name, None)
                    if t is not None:
                        for x in t if isinstance(t, tuple) else (t,):
                            x.deallocate(True)
                        setattr(m, name, None)

    def warmup_model_decode(self, *args, enable_trace=True, **kwargs):
        held = []  # (DFLASH_KVX: dense weights loaded for the plain decode, dropped after the round traces)
        if MAX_USERS < USERS:
            # vLLM's decode batch (--max-num-seqs) is narrower than the batch-32 model's: the plain decode cannot run,
            # and is never used (every decode step is answered from the rounds); only the round traces are captured
            out = None
        else:
            held = self._kvx_hold_dense() if KVX else []
            out = GptOssForCausalLM.warmup_model_decode(self, *args, enable_trace=enable_trace, **kwargs)
        if enable_trace and self._dflash is not None:
            if SWR and RELSNAP:  # (compile the release snapshot's copy before any trace is recorded: block 0 to 0)
                self._swr_copy((0, 0), (0, 0))
                if DRING:
                    sp_ = self._spare * RING
                    nb_ = DRAFT_WINDOW // 64 + 1
                    self._dring_copy([sp_ + i for i in range(nb_)], [sp_ + i for i in range(nb_)])
                ttnn.synchronize_device(self._dflash.mesh)
                logger.info("gpt-oss batched DFlash: release snapshot copy compiled")
            self._seed_round_inputs()
            self._capture()
            logger.info(f"gpt-oss batched DFlash: round traces captured (lanes {sorted(self._lanes)})")
            if PFT and getattr(self, "_pft", None):
                self._pft_record()
        for dw, name, ph in held:  # (DFLASH_KVX: back to the cache)
            getattr(dw, name).deallocate(True)
            object.__setattr__(dw, name, ph)
        if held:
            ttnn.synchronize_device(self.model[0].mesh_device)
        return out

    def _kvx_hold_dense(self):
        """(DFLASH_KVX) the plain batched decode (warmup only) reads the dense down (and gate / up without the grouped
        MoE's relaid gate|up): load them from the tensor cache for it. Returns [(weights, field, placeholder)]."""
        held = []
        for L in self.model[0].layers:
            e = L.mlp.experts
            dw = e.dense_decode_weights
            if dw is None:
                continue
            names = ("down",) if getattr(e, "gu_relaid", None) is not None else ("gate", "up", "down")
            for name in names:
                ph = getattr(dw, name)
                if hasattr(ph, "load"):
                    object.__setattr__(dw, name, ph.load())
                    held.append((dw, name, ph))
        return held

    # -- rounds ------------------------------------------------------------------------------------------------------
    def _upload_tables(self, live, r, order=None):
        """Lane r's device page tables for one round. live[u]: whether row u is live; a live row reads its target page
        table row and its slot's drafter cache, any other row the null block and the spare drafter cache. order: the
        slot of each lane row (compacted lanes), else row u is slot u."""
        U = r.users
        sl = order if order is not None else list(range(U))
        tgt = torch.zeros(U, self._dflash_pt_width, dtype=torch.int32)
        drf = r.draft.user_tables[[self._phys[sl[u]] if live[u] else self._spare for u in range(U)]].contiguous()
        for u in range(U):
            if live[u]:
                tgt[u] = self._pt[sl[u]]
        old = self._uploaded.get(U, (None, None, None))
        todo = [(tgt, old[0], r.page_table), (drf, old[1], r.draft.page_table)]
        swa = None
        if SWR:
            swa = torch.zeros(U, self._dflash_pt_width, dtype=torch.int32)
            for u in range(U):
                if live[u]:
                    swa[u] = self._swr.rows[self._phys[sl[u]]]
            todo.append((swa, old[2], r.swa_page_table))
        for new, prev, dst in todo:
            if prev is None or not torch.equal(new, prev):
                host = ttnn.from_torch(new, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))
                ttnn.copy_host_to_device_tensor(host, dst)
        self._uploaded[U] = (tgt, drf, swa)
        if SAMPLE and getattr(getattr(r, "lane", None), "samp", None) is not None:
            # (DFLASH_SAMPLE) each lane row's user's sampling parameters, written when they change
            from .batched import _LaneSample

            samp = getattr(self, "_samp", None) or [(0, 0.0, 1, 1.0)] * USERS
            words = _LaneSample.param_words([samp[sl[u]] if live[u] else (0, 0.0, 1, 1.0) for u in range(U)])
            if r.lane.samp_w != words:
                host = ttnn.from_torch(torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), dtype=ttnn.uint32,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, r.lane.samp)
                r.lane.samp_w = words
                self._lstat["samp_w"] = self._lstat.get("samp_w", 0) + 1
        kcap = None
        if LANE_EARLY and getattr(r.lane, "kcap", None) is not None:
            # each live row's last allocated KV position (dead rows: no cap); the limit: live rows uncapped, dead 0
            bs = int(self._dflash.draft.block_size)
            nb = (tgt != 0).int().cumprod(-1).sum(-1).tolist()
            kcap = [int(nb[u]) * bs - 1 if live[u] else 10**7 for u in range(U)]
            if self._kcap_up.get(U) != kcap:
                t = torch.tensor(kcap, dtype=torch.float32).reshape(1, 1, 1, U)
                host = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, r.lane.kcap)
                self._kcap_up[U] = kcap
            if self._limit_live.get(U) != tuple(live):
                t = torch.tensor([1.0e7 if x else 0.0 for x in live], dtype=torch.float32).reshape(1, 1, 1, U)
                host = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
                ttnn.copy_host_to_device_tensor(host, r.lane.limit)
                self._limit_live[U] = tuple(live)
        return kcap

    def _launch(self, rows):
        if not RT:
            out = self._launch_impl(rows)
            self._last_launch = out
            return out
        t_ = time.perf_counter()
        tc_ = getattr(self, "_t_coll", None)
        out = self._launch_impl(rows)
        t1_ = time.perf_counter()
        s_ = self._bstats
        s_["t_launch"] = s_.get("t_launch", 0.0) + t1_ - t_
        if tc_ is not None and 0 < t1_ - tc_ < 0.2 and getattr(self, "_t_idle_ref", None) != tc_:
            # (host time from the latest collect, when the device had finished, to this enqueue: device idle)
            s_["t_idle"] = s_.get("t_idle", 0.0) + t1_ - tc_
            s_["n_idle"] = s_.get("n_idle", 0) + 1
            self._t_idle_ref = tc_
        self._last_launch = out
        return out

    def _launch_impl(self, rows):
        """Queue one traced round and non-blocking reads of its ids. rows: {row: (anchor token, anchor position)} of
        the live rows (the inputs are written from the host: the round does not depend on the device's own next
        inputs, so any other round may run in between)."""
        self._lkpre = None
        self._b2_devk, self._b2_dev = getattr(self, "_b2_dev", None), None
        if self._b2 is not None and len(rows) == 2:
            if not (B2_GATE and LOOKUP and self._b1.lookup_trace is not None and self._b2_any_lookup(rows)):
                return self._launch_b2(rows)
            if B2_LOOK and self._b2.tlook and self._lkpre is not None:
                look = {u: v[1] for u, v in self._lkpre.items() if v[1] is not None}
                self._lkpre, self._shadow = None, None
                return self._launch_b2(rows, look=look)
            self._lstat["b2skip"] = self._lstat.get("b2skip", 0) + 1
        if (
            B2_3
            and self._b2 is not None
            and self._b2.trace is not None
            and len(rows) == 3
            and self._b1.round_trace is not None
        ):
            pair = self._b2_pair(rows)
            if pair is not None:
                b2d = self._launch_b2({u: rows[u] for u in pair})
                subs = [self._launch_b1(u, *rows[u]) for u in sorted(rows) if u not in pair]
                self._lstat["b23"] = self._lstat.get("b23", 0) + 1
                return dict(
                    rows=dict(rows), subs=subs, b2sub=b2d, event=subs[-1][2], users=1, b1=True, t0=time.perf_counter()
                )
            self._lstat["b23skip"] = self._lstat.get("b23skip", 0) + 1
        if self._b1 is not None and len(rows) <= B1_ROWS:
            if self._b1stage is not None and len(rows) > 1 and self._b1.round_trace is not None:
                subs = self._launch_b1_staged(rows)
            elif (
                SUBT
            ):  # (r1x diagnosis) host time of each sub launch by its index in the step (a write behind a running trace blocks)
                subs = []
                for i_, u in enumerate(sorted(rows)):
                    t_ = time.perf_counter()
                    subs.append(self._launch_b1(u, *rows[u]))
                    z_ = self._lstat.setdefault("subt", [[0, 0.0] for _ in range(4)])[min(i_, 3)]
                    z_[0] += 1
                    z_[1] += (time.perf_counter() - t_) * 1e3
            else:
                subs = [self._launch_b1(u, *rows[u]) for u in sorted(rows)]
            return dict(rows=dict(rows), subs=subs, event=subs[-1][2], users=1, b1=True, t0=time.perf_counter())
        lk_all, col2, l2 = None, {}, {}
        dl_lo = dl_seq = None
        isk_order = None
        _rt0 = time.perf_counter() if RT else 0.0
        if COMPACT:  # lane row j runs slot order[j]: the smallest lane holding as many rows as are live
            # (DFLASH_BA_SORT: longest context first, so each block-attention program's users have similar
            # histories: a program takes as long as its longest user)
            order = sorted(rows, key=lambda u: (-rows[u][1], u)) if BA_SORT else sorted(rows)
            if LOOKUP_KX and LOOKUP and LANE_LOOK and not LOOK2:
                lk_all = {}
                for u in order:
                    if self._hist[u] is None:
                        continue
                    c = self._lookup(u, int(rows[u][0]), int(rows[u][1]))
                    self._shadow = None
                    if c is not None:
                        lk_all[u] = (c, self._lsrc)
                n1 = len(order)
                # (rows whose 16 block positions all have KV blocks; the best lookup record first)
                dbl = [
                    u
                    for u in order
                    if u in lk_all
                    and len(lk_all[u][0]) >= LOOKUP_KX
                    and self._allocated_drafts(u, int(rows[u][1])) >= LOOKUP_KX
                ]
                dbl.sort(key=lambda u: -max(self._lema[u]))
                l8 = sorted(L for L in self._lanes if self._lanes[L].block == K + 1)
                U = min(L for L in self._lanes if L >= n1)
                if self._lanes[U].block == K + 1:
                    if LOOKUP_UP and len(dbl) > U - n1:
                        up = [L for L in l8 if L > U]
                        if up and min(len(dbl), up[0] - n1) >= LOOKUP_UP and min(len(dbl), up[0] - n1) > U - n1:
                            U = up[0]
                            self._lstat["lk_up"] = self._lstat.get("lk_up", 0) + 1
                    dbl = set(dbl[: U - n1])
                else:
                    dbl = set()
                r = self._lanes[U]
                slots = [(u, k) for u in order for k in ((0, 1) if u in dbl else (0,))]
                if dbl:
                    self._lstat["lk_dbl"] = self._lstat.get("lk_dbl", 0) + len(dbl)
            elif LOOK2 and LOOKUP and LANE_LOOK:
                lk_all = {}
                for u in order:
                    if self._hist[u] is None:
                        continue
                    c = self._lookup(u, int(rows[u][0]), int(rows[u][1]))
                    self._shadow = None
                    if c is not None:
                        lk_all[u] = (c, self._lsrc)
                dbl = [u for u in order if u in lk_all and self._allocated_drafts(u, int(rows[u][1])) >= K]
                n1 = len(order)
                l4 = [L for L in self._lanes if self._lanes[L].block == 4 and L >= n1]
                if l4:  # (the most slots a 4-row lane holds: the rows with the best lookup record keep two)
                    room = max(l4) - n1
                    if len(dbl) > room:
                        keep_ = set(sorted(dbl, key=lambda u: -max(self._lema[u]))[:room])
                        dbl = [u for u in dbl if u in keep_]
                cand = [(L * 4, 0, L) for L in l4 if L >= n1 + len(dbl)]
                cand += [(L * self._lanes[L].block, 1, L) for L in self._lanes if self._lanes[L].block != 4 and L >= n1]
                U = min(cand)[2]
                r = self._lanes[U]
                slots = [(u, 0) for u in order]
                if r.block == 4:
                    dbl_ = set(dbl)
                    slots = [(u, k) for u in order for k in ((0, 1) if u in dbl_ else (0,))]
            else:
                U = min(L for L in self._lanes if L >= len(order))
                r = self._lanes[U]
                isk_order = self._inskip_order(rows, U) if INSKIP and LANE_EARLY else None
                if isk_order is not None:
                    order = isk_order
                slots = [(u, 0) for u in order]
            live = [j < len(slots) for j in range(U)]
            mask = int(r.draft.mask_token_id)
            B_ = r.block
            starts = [rows[slots[j][0]][1] + B_ * slots[j][1] if live[j] else 0 for j in range(U)]
            lasts = [(rows[slots[j][0]][0] if slots[j][1] == 0 else lk_all[slots[j][0]][0][B_ - 1]) if live[j] else mask
                     for j in range(U)]  # fmt: skip
            _rt1 = time.perf_counter() if RT else 0.0
            kcap_ = self._upload_tables(live, r, [u for u, _ in slots] + [0] * (U - len(slots)))
            if RT:
                _rt2 = time.perf_counter()
                self._bstats["t_l_look"] = self._bstats.get("t_l_look", 0.0) + _rt1 - _rt0
                self._bstats["t_l_tab"] = self._bstats.get("t_l_tab", 0.0) + _rt2 - _rt1
            col = {u: j for j, (u, k) in enumerate(slots) if k == 0}
            col2 = {u: j for j, (u, k) in enumerate(slots) if k == 1}
            l2 = {u: lk_all[u][0][B_ - 1] for u in col2}
        else:
            top = max(rows) + 1
            U = min(L for L in self._lanes if L >= top)  # the smallest lane holding every live row
            r = self._lanes[U]
            live = [u in rows for u in range(U)]
            mask = int(r.draft.mask_token_id)
            starts = [rows[u][1] if live[u] else 0 for u in range(U)]
            lasts = [rows[u][0] if live[u] else mask for u in range(U)]
            kcap_ = self._upload_tables(live, r)
            col = {u: u for u in rows}
        _rt3 = time.perf_counter() if RT else 0.0
        if COMPACT and lk_all is None and isk_order is not None:
            self._bstats["inskip"] = self._bstats.get("inskip", 0) + 1  # (the device wrote these inputs)
            if INSKIP_CHECK:
                self._inskip_check(r, starts, lasts)
        else:
            r._set_inputs(starts, lasts)
        if RT:
            self._bstats["t_l_inp"] = self._bstats.get("t_l_inp", 0.0) + time.perf_counter() - _rt3
            _rt3 = time.perf_counter()
        looks = {}
        if COMPACT and lk_all is not None:  # (DFLASH_LOOK2: the lookups made above)
            lk = None
            if r.block == K + 1 or (LANE4_LOOK and r.block > 1) or col2:
                for u, (c, src) in lk_all.items():
                    if lk is None:
                        lk = torch.full((1, 1, r.rows, 1), -1.0)
                    for i in range(1, r.block):
                        lk[0, 0, i * U + col[u], 0] = float(c[i - 1])
                        if u in col2:
                            lk[0, 0, i * U + col2[u], 0] = float(c[r.block - 1 + i])
                    looks[u] = 1 + src
            r.set_look(lk)
        elif self._dlh is not None and getattr(r.lane, "dl", None) is not None:
            # (DFLASH_DEV_LOOK: the round looks up on the device; the host uploads the lane's row -> history map and
            # what the device histories lack)
            sl_ = (
                ([u for u, _ in slots] + [None] * (U - len(slots)))
                if COMPACT
                else [u if live[u] else None for u in range(U)]
            )
            dl_lo, dl_seq = self._dlh.prepare(self, r, sl_, rows)
        elif LOOKUP and LANE_LOOK and (r.block == K + 1 or (LANE4_LOOK and r.block > 1)):
            lk = None
            for u in rows:
                if self._hist[u] is None:
                    continue
                c = self._lookup(u, int(rows[u][0]), int(rows[u][1]))
                self._shadow = None
                if c is None:
                    continue
                if lk is None:
                    lk = torch.full((1, 1, r.rows, 1), -1.0)
                for i in range(1, r.block):  # (a 4-row lane takes the first 3 lookup drafts)
                    lk[0, 0, i * U + col[u], 0] = float(c[i - 1])
                looks[u] = 1 + self._lsrc
            r.set_look(lk)
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(U, 0)
        self._bstats["lane_rounds"][U] += 1
        _dpn = int(os.environ.get("DFLASH_DEVPROF", "0"))
        if _dpn and r.traces is not None:  # (diagnosis, with TT_METAL_DEVICE_PROFILER=1: flush the device profiler)
            self._dp_n = getattr(self, "_dp_n", 0) + 1
            if self._dp_n % _dpn == 0 and self._dp_n <= 40 * _dpn:
                ttnn.synchronize_device(r.mesh)
                t_ = time.perf_counter()
                ttnn.ReadDeviceProfiler(r.mesh)
                logger.info(
                    f"DFLASH_DEVPROF read {self._dp_n} lane {U} live {len(rows)} "
                    f"({(time.perf_counter() - t_) * 1e3:.0f} ms)"
                )
        _lpn = int(os.environ.get("DFLASH_LANE_PROF", "0"))
        if _lpn and r.traces is not None:
            self._lp_n = getattr(self, "_lp_n", 0) + 1
            if self._lp_n % _lpn == 0:  # (diagnosis: this round once more, eagerly, per stage; then its inputs again)
                from . import batched as _bm

                ttnn.synchronize_device(r.mesh)
                _opl = os.environ.get("DFLASH_LANE_OPPROF", "0") == "1"  # (per-op device times of the eager round)
                _bm.LP = None if _opl else {}
                if _opl:
                    from .. import opprof as _opprof

                    _opt_ = _opprof.start(r.mesh, 1000000 + 1000 * U + len(rows))
                t_ = time.perf_counter()
                try:
                    for t__ in r._round_pass():
                        t__.deallocate(True)
                    ttnn.synchronize_device(r.mesh)
                    tot_ = (time.perf_counter() - t_) * 1e3
                    lp_ = _bm.LP or {}
                finally:
                    _bm.LP = None
                    if _opl:
                        _opprof.stop(_opt_)
                r._set_inputs(starts, lasts)
                mp_ = sum(int(rows[u][1]) for u in rows) // max(1, len(rows))
                logger.info(
                    f"DFLASH_LPROF lane {U} live {len(rows)} mean pos {mp_} looks {len(looks)}: eager total "
                    f"{tot_:.1f} ms; " + " ".join(f"{k} {x:.2f}" for k, x in sorted(lp_.items(), key=lambda kv: -kv[1]))
                )
        if RT:
            self._bstats["t_l_slook"] = self._bstats.get("t_l_slook", 0.0) + time.perf_counter() - _rt3
            _rt3 = time.perf_counter()
        self._lseq = getattr(self, "_lseq", 0) + 1  # (DFLASH_INSKIP: lane rounds enqueued)
        if r.traces is not None:
            host, event = r._enqueue_round()
        else:  # (before the warmup's capture)
            host, event = [t.cpu() for t in r._round_pass()], None
        if RT:
            self._bstats["t_l_enq"] = self._bstats.get("t_l_enq", 0.0) + time.perf_counter() - _rt3
            self._bstats["n_lane"] = self._bstats.get("n_lane", 0) + 1
        out_ = dict(
            rows=dict(rows),
            host=host,
            event=event,
            users=U,
            looks=looks,
            col=col,
            t_enq=time.perf_counter(),
            block=r.block,
            col2=col2,
            l2=l2,
            kcap=kcap_,
            pf=self._pf_n,
            lseq=self._lseq,
        )
        if dl_lo is not None:
            out_.update(dl=True, dl_lo=dl_lo, dl_seq=dl_seq)
        return out_

    def _b1stage_alloc(self):
        """(r1x B1STAGE) B1_ROWS - 1 staging sets of the batch-1 round's host-written inputs (same specs as the inputs);
        one eager copy of each into its input compiles the copies (the seed pass rewrites the inputs after)."""
        r = self._b1
        v, d = r.verify, r.draft
        rep_ = ttnn.ReplicateTensorToMesh(v.mesh)
        live = dict(toks=d.t_toks, dpos=d.t_pos, rot=d.t_rot, bound=d.t_bound, vpos=v.pos, tok=v.tokens)

        def like(t):
            return ttnn.from_torch(
                torch.zeros(tuple(t.shape), dtype=torch.int32),
                dtype=t.dtype,
                layout=t.layout,
                device=v.mesh,
                memory_config=t.memory_config(),
                mesh_mapper=rep_,
            )

        self._b1stage_live = live
        self._b1stage = [{k: like(t) for k, t in live.items()} for _ in range(max(1, B1_ROWS - 1))]
        for k, t in live.items():
            ttnn.copy(self._b1stage[0][k], t)
        ttnn.synchronize_device(v.mesh)
        logger.info(
            f"gpt-oss batched DFlash: DFLASH_B1STAGE {len(self._b1stage)} staging sets "
            f"{ {k: tuple(t.shape) for k, t in live.items()} }"
        )

    def _b1tab_refresh(self, u):
        """(r1x B1STAGE) row u's device page table rewritten now if vLLM changed it (the round's copy comes later)."""
        row = self._pt[u]
        m_ = self._b1tab_ptm[u]
        if m_ is None or not torch.equal(row, m_):
            v = self._b1.verify
            t_ = time.perf_counter()
            host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, self._b1tab_pt[u])
            self._b1tab_ptm[u] = row.clone()
            self._tabstat("tab_ptw", t_)

    def _launch_b1_staged(self, rows):
        """(r1x B1STAGE) the batch-1 rounds of 2+ live rows: all host work and writes first (the device is idle after the
        collect), then per round: table copies, staging copies (rounds 2..), the trace. Same inputs as _launch_b1."""
        from .draft import ROWS as DR_

        r = self._b1
        v, d = r.verify, r.draft
        dv = self._b1_dev
        first = None
        self._dl_b1(rows)
        if (
            B1_DEVIN
            and dv is not None
            and dv[0] in rows
            and (int(rows[dv[0]][0]), int(rows[dv[0]][1])) == tuple(dv[1:])
        ):
            first = dv[0]  # (the device already holds its inputs: no writes)
        us = ([first] if first is not None else []) + [u for u in sorted(rows) if u != first]
        rep_ = ttnn.ReplicateTensorToMesh(v.mesh)
        plans = []
        for k, u in enumerate(us):
            anchor, pos = int(rows[u][0]), int(rows[u][1])
            self._b1tab_refresh(u)
            self._shadow = None
            look = self._lookup(u, anchor, pos) if LOOKUP and r.lookup_trace is not None else None
            if LOOKUP_KX and look is not None:
                look = look[:K]
            pl = dict(u=u, anchor=anchor, pos=pos, look=look, lsrc=self._lsrc, shadow=self._shadow, k=k)
            self._shadow = None
            if k > 0:
                st = self._b1stage[k - 1]
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        torch.arange(pos, pos + v.M, dtype=torch.int32), dtype=ttnn.int32, mesh_mapper=rep_
                    ),
                    st["vpos"],
                )
                if look is not None:
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(
                            torch.tensor([anchor] + list(look), dtype=torch.int32).reshape(1, -1),
                            dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=rep_,
                        ),
                        st["tok"],
                    )
                else:
                    B = d.block
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([anchor] + [d.mask_token_id] * (DR_ - 1), ttnn.uint32, (1, DR_)), st["toks"]
                    )
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([pos + i for i in range(B)] + [-1] * (DR_ - B), ttnn.int32), st["dpos"]
                    )
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([pos + i for i in range(B)] + [0] * (DR_ - B), ttnn.uint32, (1, DR_)), st["rot"]
                    )
                    ttnn.copy_host_to_device_tensor(
                        d._host_rows([pos + B - 1] * B + [-1] * (DR_ - B), ttnn.int32), st["bound"]
                    )
            plans.append(pl)
        subs = []
        mesh = v.mesh
        live = self._b1stage_live
        for pl in plans:
            u, anchor, pos, look, k = pl["u"], pl["anchor"], pl["pos"], pl["look"], pl["k"]
            self._b1_page_table(self._pt[u], u)
            self._b1_draft_table(self._phys[u])
            self._b1_swa(self._phys[u])
            self._samp_b1(u)
            own = k == 0 and B1_DEVIN and self._b1_dev == (u, anchor, pos)
            self._b1_dev = None
            self._b1_seq += 1
            self._bstats["rounds"] += 1
            t_l = time.perf_counter()
            if getattr(self, "_t_coll", None) is not None:
                kk_ = "crit_l" if look is not None else "crit_d"
                if t_l - self._t_coll < 0.02:
                    self._lstat[kk_] = self._lstat.get(kk_, 0.0) + (t_l - self._t_coll) * 1e3
                    self._lstat[kk_ + "n"] = self._lstat.get(kk_ + "n", 0) + 1
                self._t_coll = None
            if look is not None:
                if k == 0:
                    if not own:
                        v.set_positions(pos)
                    host, event = r._enqueue_lookup([anchor] + list(look))
                else:
                    st = self._b1stage[k - 1]
                    ttnn.copy(st["vpos"], live["vpos"])
                    ttnn.copy(st["tok"], live["tok"])
                    ttnn.execute_trace(mesh, r.lookup_trace, cq_id=0, blocking=False)
                    host, event = r._read_result(), ttnn.record_event(mesh, 0)
                subs.append((u, host, event, self._b1_seq, 1 + pl["lsrc"]))
                continue
            if k == 0:
                if not own:
                    d.set_draft_inputs(anchor, pos)
                    v.set_positions(pos)
            else:
                st = self._b1stage[k - 1]
                for nm in ("toks", "dpos", "rot", "bound", "vpos"):
                    ttnn.copy(st[nm], live[nm])
            sh = pl["shadow"]
            if sh is not None and sh[0] == u:
                self._shseq = (self._b1_seq, sh)
            self._bstats.setdefault("lane_rounds", {}).setdefault(1, 0)
            self._bstats["lane_rounds"][1] += 1
            host, event = r._enqueue_round()
            subs.append((u, host, event, self._b1_seq, False))
        self._lstat["stage"] = self._lstat.get("stage", 0) + 1
        return subs

    def _collect_b2(self, pending):
        """{row: RetainedProposal} of a two-user round (its event already waited for)."""
        from .two_user import R8_ROWS
        from .two_user import R as R2

        r8 = bool(pending.get("r8"))  # (DFLASH_B2_R8: [16 block tokens, 16 argmaxes], 8 rows per user)
        if r8:
            R2 = R8_ROWS
        res = ttnn.to_torch(ttnn.get_device_tensors(pending["host"])[0]).reshape(-1).long().tolist()
        out = {}
        for s_, u in enumerate(pending["b2"]):
            anchor, pos = pending["rows"][u]
            assert res[R2 * s_] == anchor, f"two-user DFlash round anchor {res[R2 * s_]} != {anchor} (row {u})"
            post = res[2 * R2 + R2 * s_ : 2 * R2 + R2 * s_ + R2]
            # R2 - 1 drafts, then valid ids that cannot match (acceptance stops at R2 - 1)
            drafts = res[R2 * s_ + 1 : R2 * s_ + R2] + [(post[-1] + 1) % 200000] * (K + 1 - R2)
            post = post + [post[-1]] * (K + 1 - R2)
            out[u] = RetainedProposal(anchor, pos, drafts, post)
            a = out[u].accepted() + 1
            self._lstat["b2r"] = self._lstat.get("b2r", 0) + 1
            self._lstat["b2a"] = self._lstat.get("b2a", 0) + a
            if u in (pending.get("look") or ()):  # (DFLASH_B2_LOOK) a lookup row's tokens
                self._lstat["b2la"] = self._lstat.get("b2la", 0) + a
            if r8:
                self._lstat["b2r8a"] = self._lstat.get("b2r8a", 0) + a
                self._lstat.setdefault("b2r8h", [0] * 9)[min(a, 8)] += 1
            if r8 and u in (pending.get("look") or ()):
                self._lstat["b2r8la"] = self._lstat.get("b2r8la", 0) + a
            if B2_R8 and not (
                r8 and u in (pending.get("look") or ())
            ):  # (the adaptive switch's signal; a 4-row round that accepts every draft counts B1_V4_FULL)
                self._dema[u] += 0.1 * ((B1_V4_FULL if (a >= R2 and not r8) else a) - self._dema[u])
        if B2_DEVIN and not r8 and pending.get("seq2") is not None and pending["seq2"] == getattr(self, "_b2_seq", -1):
            self._b2_dev = tuple((u, *(int(x) for x in out[u].device_next())) for u in pending["b2"])
        return out

    def _b2_any_lookup(self, rows):
        """(r1x B2_GATE) each row's lookup for this round (kept for its batch-1 round); True if any row has one."""
        pre, anyl = {}, False
        for u in sorted(rows):
            a_, p_ = int(rows[u][0]), int(rows[u][1])
            self._shadow, self._lsrc = None, 0
            lk = self._lookup(u, a_, p_)
            pre[u] = ((a_, p_), lk, self._lsrc, self._shadow)
            anyl = anyl or lk is not None
        self._shadow = None
        self._lkpre = pre if anyl else None
        return anyl

    def _b2_pair(self, rows):
        """(r1x B2_3) two rows without a lookup draft this round (each row's lookup kept for its batch-1 round), or
        None."""
        pre, free = {}, []
        for u in sorted(rows):
            a_, p_ = int(rows[u][0]), int(rows[u][1])
            self._shadow, self._lsrc = None, 0
            lk = self._lookup(u, a_, p_) if LOOKUP and self._b1.lookup_trace is not None else None
            pre[u] = ((a_, p_), lk, self._lsrc, self._shadow)
            if lk is None:
                free.append(u)
        self._shadow = None
        self._lkpre = pre
        return tuple(free[:2]) if len(free) >= 2 else None

    def _lookup_pre(self, u, anchor, pos):
        """_lookup, or this step's precomputed result for row u (B2_GATE)."""
        pre = getattr(self, "_lkpre", None)
        if pre is not None and u in pre and pre[u][0] == (anchor, pos):
            _, lk, self._lsrc, self._shadow = pre.pop(u)
            return lk
        return self._lookup(u, anchor, pos)

    def _launch_b2(self, rows, look=None):
        """Queue one two-user round of the 2 live rows (inputs from the host). look: (DFLASH_B2_LOOK) {row: lookup
        tokens} of the rows that verify lookup tokens this round."""
        b2 = self._b2
        us = sorted(rows)
        self._dl_b1(us)
        tables = ([self._pt[u].clone() for u in us], [self._phys[u] for u in us])
        old = self._b2_tables
        # (DFLASH_B2_R8) the 16-row round when both rows accept well and have all 8 positions' KV allocated
        lk8 = {u: [int(t) for t in look.get(u, [])] for u in us} if look else {}
        r8l = (
            B2_R8_LOOK
            and b2.v8 is not None
            and bool(getattr(b2, "tlook8", None))
            and any(lk8.values())
            and all(lk8.get(u) or self._dema[u] >= B2_R8_LT for u in us)
        )
        r8 = (r8l or (not look and B2_R8 and b2.v8 is not None and all(self._dema[u] >= B2_R8_T for u in us))) and all(
            self._allocated_drafts(u, int(rows[u][1])) >= K for u in us
        )
        if not r8 and (old is None or old[0] is None or any(not torch.equal(a, b) for a, b in zip(tables[0], old[0]))):
            b2.set_target_tables(tables[0])
        if old is None or tables[1] != old[1]:
            b2.set_draft_tables(tables[1])
            if SWR:  # (r1x) the sliding layers' ring rows: verify rows 4 u .. 4 u + 3 read user u's ring
                from .two_user import R as R2_

                v2_ = b2.v2
                sw_ = torch.stack([self._swr.rows[tables[1][r_ // R2_]].reshape(-1).int() for r_ in range(v2_.M)])
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(sw_, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v2_.mesh)),
                    v2_.swa_page_table,
                )
        if r8:  # (the 8-row verify's target rows stay as last written: None forces their write next time)
            self._b2_tables = (old[0] if old is not None else None, tables[1])
            return self._launch_b2r8(rows, us, tables, look=lk8 if r8l else None)
        self._b2_tables = tables
        if SAMPLE:
            self._samp_apply(b2.v2, us)
        key_ = tuple((u, int(rows[u][0]), int(rows[u][1])) for u in us)
        dk_, self._b2_devk = getattr(self, "_b2_devk", None), None
        if B2_DEVIN and b2.trace is not None and dk_ is not None and dk_ == key_:
            self._lstat["b2devin"] = self._lstat.get("b2devin", 0) + 1
        else:
            b2.set_round([int(rows[u][0]) for u in us], [int(rows[u][1]) for u in us])
        self._b2_seq = getattr(self, "_b2_seq", 0) + 1
        self._b1_dev = None
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(2, 0)
        self._bstats["lane_rounds"][2] += 1
        mesh = self._b1.model.mesh_device
        if look:
            from .two_user import R as R2_

            blk, mask = [], []
            for u in us:
                lk = [int(t) for t in look.get(u, [])]
                if lk:
                    lk = (lk + [lk[-1]] * R2_)[: R2_ - 1]
                    blk += [int(rows[u][0])] + lk
                else:
                    blk += [int(rows[u][0])] * R2_
                mask.append(bool(lk))
            b2.set_look_tokens(blk)
            self._lstat["b2l"] = self._lstat.get("b2l", 0) + 1
            self._lstat["b2lu"] = self._lstat.get("b2lu", 0) + sum(mask)
            ttnn.execute_trace(mesh, b2.tlook[tuple(mask)], cq_id=0, blocking=False)
            host, event = b2.v2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
            return dict(
                rows=dict(rows),
                host=host,
                event=event,
                users=2,
                b2=us,
                t2=time.perf_counter(),
                seq2=self._b2_seq,
                look=[u for u, m in zip(us, mask) if m],
            )
        if b2.trace is not None:
            ttnn.execute_trace(mesh, b2.trace, cq_id=0, blocking=False)
            host, event = b2.v2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
        else:  # (before the warmup's capture)
            b2.round_pass()
            host, event = b2.v2.result.cpu(), None
        return dict(rows=dict(rows), host=host, event=event, users=2, b2=us, t2=time.perf_counter(), seq2=self._b2_seq)

    def _launch_b2r8(self, rows, us, tables, look=None):
        """(DFLASH_B2_R8) queue one 16-row two-user round of the 2 live rows: every input from the host (the 16-row
        merge has no device acceptance), the drafter rings already pointed at the rows' (_launch_b2)."""
        b2 = self._b2
        v8 = b2.v8
        old8 = getattr(self, "_b2r8_tables", None)
        if old8 is None or any(not torch.equal(a, b) for a, b in zip(tables[0], old8[0])):
            b2.set_target_tables_r8(tables[0])
        if SWR and v8.swa_page_table is not v8.page_table and (old8 is None or tables[1] != old8[1]):
            # verify rows 8 u .. 8 u + 7 read user u's sliding ring
            sw_ = torch.stack([self._swr.rows[tables[1][r_ // 8]].reshape(-1).int() for r_ in range(v8.M)])
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(sw_, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(v8.mesh)),
                v8.swa_page_table,
            )
        self._b2r8_tables = tables
        b2.set_round_r8([int(rows[u][0]) for u in us], [int(rows[u][1]) for u in us])
        self._b2_seq = getattr(self, "_b2_seq", 0) + 1
        self._b2_devk = None  # (no device-written next inputs)
        self._b1_dev = None
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(2, 0)
        self._bstats["lane_rounds"][2] += 1
        self._lstat["b2r8"] = self._lstat.get("b2r8", 0) + 1
        mesh = self._b1.model.mesh_device
        if look:  # (DFLASH_B2_R8_LOOK)
            from .two_user import R8_ROWS as R8_

            blk, mask = [], []
            for u in us:
                lk = look.get(u) or []
                if lk:
                    lk = (lk + [lk[-1]] * R8_)[: R8_ - 1]
                    blk += [int(rows[u][0])] + lk
                else:
                    blk += [int(rows[u][0])] * R8_
                mask.append(bool(lk))
            b2.set_look_tokens_r8(blk)
            self._lstat["b2r8l"] = self._lstat.get("b2r8l", 0) + 1
            ttnn.execute_trace(mesh, b2.tlook8[tuple(mask)], cq_id=0, blocking=False)
            host, event = v8.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
            return dict(
                rows=dict(rows),
                host=host,
                event=event,
                users=2,
                b2=us,
                t2=time.perf_counter(),
                seq2=self._b2_seq,
                r8=True,
                look=[u for u, m in zip(us, mask) if m],
            )
        if b2.trace8 is not None:
            ttnn.execute_trace(mesh, b2.trace8, cq_id=0, blocking=False)
            host, event = v8.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
        else:  # (before the warmup's capture)
            b2.round_pass_r8()
            host, event = v8.result.cpu(), None
        return dict(
            rows=dict(rows), host=host, event=event, users=2, b2=us, t2=time.perf_counter(), seq2=self._b2_seq, r8=True
        )

    # -- DFLASH_SAMPLE ------------------------------------------------------------------------------------------------
    def _samp_rseed(self):
        if getattr(self, "_rseed", None) is None:
            import random as _rnd

            self._rseed = [_rnd.getrandbits(31) for _ in range(USERS)]
        return self._rseed

    def _samp_update(self, sampling, live):
        """Each live row's (seed, temperature, top_k, top_p) from the step's sampling parameters (None: greedy)."""
        if getattr(self, "_samp", None) is None:
            self._samp = [(0, 0.0, 1, 1.0)] * USERS
        rs = self._samp_rseed()
        for u in live:
            if sampling is None:
                self._samp[u] = (rs[u], 0.0, 1, 1.0)
                continue
            seed = self._value(getattr(sampling, "seed", None), u, None)
            seed = rs[u] if seed is None or int(seed) == 0 else int(seed) & 0x7FFFFFFF
            self._samp[u] = (
                seed,
                float(self._value(sampling.temperature, u, 0.0)),
                int(self._value(sampling.top_k, u, 0)),
                float(self._value(sampling.top_p, u, 1.0)),
            )
            self._samp_last = self._samp[u][1:]

    def _samp_prefill(self, sampling, slots):
        """A new request's parameters before its first decode step (DFLASH_PRE_BOOT runs its first round at the end of
        the prefill): the prefill's sampling parameters when it has them (device-sampled prefill), else the last ones a
        decode step gave (one workload's requests share them), else DFLASH_SAMPLE_INIT ("temperature,top_k,top_p",
        default "1.0,32,1.0"); the next decode step replaces them."""
        if getattr(self, "_samp", None) is None:
            self._samp = [(0, 0.0, 1, 1.0)] * USERS
        rs = self._samp_rseed()
        init = getattr(self, "_samp_last", None)
        if init is None:
            t_, k_, p_ = os.environ.get("DFLASH_SAMPLE_INIT", "1.0,32,1.0").split(",")
            init = (float(t_), int(k_), float(p_))
        for i_, s_ in enumerate(slots):
            u = int(s_)
            if u >= USERS:
                continue
            if sampling is not None:
                seed = self._value(getattr(sampling, "seed", None), i_, None)
                seed = rs[u] if seed is None or int(seed) == 0 else int(seed) & 0x7FFFFFFF
                self._samp[u] = (
                    seed,
                    float(self._value(sampling.temperature, i_, 0.0)),
                    int(self._value(sampling.top_k, i_, 0)),
                    float(self._value(sampling.top_p, i_, 1.0)),
                )
            else:
                self._samp[u] = (rs[u],) + tuple(init)

    def _samp_apply(self, verify, us):
        """Load users us' parameters into verify's merge (written when they differ from what it holds)."""
        ag = getattr(verify, "argmax_gather", None) if verify is not None else None
        if ag is None or not getattr(ag, "sample", False):
            return
        samp = getattr(self, "_samp", None) or [(0, 0.0, 1, 1.0)] * USERS
        words = ag.param_words([samp[u] for u in us])
        if getattr(verify, "_samp_w", None) == words:
            return
        host = ttnn.from_torch(torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 8), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(verify.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, ag.params)
        verify._samp_w = words
        self._lstat["samp_w"] = self._lstat.get("samp_w", 0) + 1

    def _samp_b1(self, u):
        if SAMPLE and self._b1 is not None:
            self._samp_apply(self._b1.verify, [u])
            self._samp_apply(getattr(self._b1, "verify4", None), [u])
            self._samp_apply(getattr(self._b1, "verify2", None), [u])

    def _a1ema_get(self, u):
        """(DFLASH_B1_V2) row u's first-draft acceptance EMA (a new row starts at 1: full rounds first)."""
        e = getattr(self, "_a1ema", None)
        if e is None:
            e = self._a1ema = [1.0] * USERS
        return e[u]

    def _a1ema_set(self, u, ok):
        e = getattr(self, "_a1ema", None)
        if e is None:
            e = self._a1ema = [1.0] * USERS
        e[u] += 0.1 * ((1.0 if ok else 0.0) - e[u])

    def _launch_b1(self, u, anchor, pos):
        """Queue row u's round on the batch-1 runner. Returns (row, host result, event)."""
        r = self._b1
        self._dl_b1((u,))
        self._b1_page_table(self._pt[u], u)
        self._b1_draft_table(self._phys[u])
        self._b1_swa(self._phys[u])
        self._samp_b1(u)
        if GAPT and getattr(self, "_gt", None) is not None:
            self._gt["b1"] = time.perf_counter()
        look = self._lookup_pre(u, int(anchor), int(pos)) if LOOKUP and r.lookup_trace is not None else None
        if (
            B1_LOOK16
            and L16_ROUNDS
            and look is not None
            and getattr(r, "verify16", None) is not None
            and len(look) >= LOOKUP_KX
            and self._k15_gate(u)
            and self._allocated_drafts(u, int(pos)) >= LOOKUP_KX
        ):
            # (DFLASH_B1_K15 / DFLASH_B1_LOOK16) all 15 lookup tokens in one 16-row round; no device-written next inputs
            self._v16_tables(u)
            self._probe = None
            self._b1_dev = None
            self._b1_seq += 1
            self._bstats["rounds"] += 1
            self._t_coll = None
            self._gt = None
            if getattr(self, "_l16", None) is None:
                self._l16 = set()
            self._l16.add(self._b1_seq)
            self._lstat["l16"] = self._lstat.get("l16", 0) + 1
            t_e16 = time.perf_counter()
            host, event = r._enqueue_lookup16([int(anchor)] + look[:LOOKUP_KX], int(pos))
            z_ = self._lstat.setdefault("l16_enq", [0.0, 0])  # (host ms of the 16-row round's enqueue)
            z_[0] += (time.perf_counter() - t_e16) * 1e3
            z_[1] += 1
            return u, host, event, self._b1_seq, 1 + self._lsrc
        if LOOKUP_KX and look is not None:  # (the batch-1 runner's 8-row verify: the first 7 lookup tokens)
            look = look[:K]
        if GAPT and getattr(self, "_gt", None) is not None:
            self._gt["lk"] = time.perf_counter()
        if look is not None:
            probe = None
            if os.environ.get("DFLASH_LOOKUP_CHECK", "0") == "1":
                # causality probe first (its K / V rows are overwritten by the real round): rows 0, 1 the same inputs,
                # rows 2 .. 7 junk; rows 0 and 1 argmaxes must match the real round
                r.verify.set_positions(int(pos))
                h, ev = r._enqueue_lookup([int(anchor), look[0]] + [1234] * (K - 1))
                ttnn.event_synchronize(ev)
                probe = ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1).long().tolist()
                self._b1_dev = None
            if probe is not None or not B1_DEVIN or self._b1_dev != (u, int(anchor), int(pos)):
                r.verify.set_positions(int(pos))
            self._probe = probe
            self._b1_dev = None
            self._b1_seq += 1
            self._bstats["rounds"] += 1
            t_l = time.perf_counter()
            if getattr(self, "_t_coll", None) is not None:
                if t_l - self._t_coll < 0.02:
                    self._lstat["crit_l"] = self._lstat.get("crit_l", 0.0) + (t_l - self._t_coll) * 1e3
                    self._lstat["crit_ln"] = self._lstat.get("crit_ln", 0) + 1
                self._t_coll = None
            if GAPT and getattr(self, "_gt", None) is not None:
                g = self._gt
                g["enq"] = time.perf_counter()
                self._gt = None
                ks = ["res", "coll", "qn", "launch", "b1", "lk", "enq"]
                if all(k in g for k in ks) and g["enq"] - g["res"] < 0.02:
                    acc = self._lstat.setdefault("gapt", [0.0] * (len(ks) - 1) + [0])
                    for i in range(len(ks) - 1):
                        acc[i] += (g[ks[i + 1]] - g[ks[i]]) * 1e3
                    acc[-1] += 1
            t_e8 = time.perf_counter()
            host, event = r._enqueue_lookup([int(anchor)] + look)
            z_ = self._lstat.setdefault("l8_enq", [0.0, 0])  # (host ms of the 8-row lookup round's enqueue)
            z_[0] += (time.perf_counter() - t_e8) * 1e3
            z_[1] += 1
            if GAPT:
                self._lstat["gapt_enq"] = self._lstat.get("gapt_enq", 0.0) + (time.perf_counter() - t_l) * 1e3
            if ROUND_TIMING:
                t_e = time.perf_counter()
                ttnn.event_synchronize(event)
                self._lstat["t_look_launch"] = self._lstat.get("t_look_launch", 0.0) + (t_e - t_l) * 1e3
                self._lstat["t_look"] = self._lstat.get("t_look", 0.0) + (time.perf_counter() - t_l) * 1e3
            return u, host, event, self._b1_seq, 1 + self._lsrc
        if not B1_DEVIN or self._b1_dev != (u, int(anchor), int(pos)) or r.round_trace is None:
            # (else the previous round's verify pass wrote these inputs on the device: host writes of them would
            # queue behind the running round and hold the host until it ends)
            r.draft.set_draft_inputs(int(anchor), int(pos))
            r.verify.set_positions(int(pos))
        self._b1_dev = None
        self._b1_seq += 1
        sh = getattr(self, "_shadow", None)
        if sh is not None and sh[0] == u:
            self._shseq = (self._b1_seq, sh)
        self._shadow = None
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(1, 0)
        self._bstats["lane_rounds"][1] += 1
        if B1_OPPROF and r.round_trace is not None and int(pos) >= B1_OPPROF:
            # (every B1_OPPROF_EVERY-th drafter round, B1_OPPROF_N times: this round runs eagerly, profiled per op, and
            # its result is read as the traced round's would be (same programs, so the text stays valid))
            self._b1p_k = getattr(self, "_b1p_k", -1) + 1
            n_ = getattr(self, "_b1p_n", 0)
            if (
                n_ < int(os.environ.get("DFLASH_B1_OPPROF_N", "1"))
                and self._b1p_k % int(os.environ.get("DFLASH_B1_OPPROF_EVERY", "7")) == 0
            ):
                self._b1p_n = n_ + 1
                from .b1_devprof import run as _b1p_run

                if (
                    os.environ.get("DFLASH_B1_OPPROF_LOOK", "0") == "1"
                    and (getattr(r, "verify16", None) is not None or getattr(r, "verify4", None) is not None)
                    and self._hist[u] is not None
                    and len(self._hist[u]) >= 16
                ):
                    # (img_b1k) the 8- and 16-row lookup rounds profiled first (on the row's last 16 tokens), then this
                    # round's inputs restored from the host
                    from .b1_devprof import run_look as _b1l_run

                    _b1l_run(r, f"pos{int(pos)}#{n_}", [int(t) for t in self._hist[u][-16:]], int(pos))
                    r.draft.set_draft_inputs(int(anchor), int(pos))
                    r.verify.set_positions(int(pos))
                    self._b1_dev = None
                _b1p_run(r, f"pos{int(pos)}#{n_}", replay=False)
                return u, r._read_result(), ttnn.record_event(r.model.mesh_device, 0), self._b1_seq, False
        if r.round_trace is not None:
            t_l = time.perf_counter()
            if getattr(self, "_t_coll", None) is not None:
                if t_l - self._t_coll < 0.02:
                    self._lstat["crit_d"] = self._lstat.get("crit_d", 0.0) + (t_l - self._t_coll) * 1e3
                    self._lstat["crit_dn"] = self._lstat.get("crit_dn", 0) + 1
                self._t_coll = None
            a1_ = self._a1ema_get(u)
            if B1_V2 and getattr(r, "round2_trace", None) is not None and a1_ < B1_V2_T:
                if getattr(self, "_v2seq", None) is None:
                    self._v2seq = set()
                self._v2seq.add(self._b1_seq)
                self._lstat["v2"] = self._lstat.get("v2", 0) + 1
                host, event = r._enqueue_round2()
            elif B1_V4 and getattr(r, "round4_trace", None) is not None and self._dema[u] < B1_V4_T:
                if getattr(self, "_v4seq", None) is None:
                    self._v4seq = set()
                self._v4seq.add(self._b1_seq)
                self._lstat["v4"] = self._lstat.get("v4", 0) + 1
                host, event = r._enqueue_round4()
            else:
                host, event = r._enqueue_round()
            if ROUND_TIMING:
                t_e = time.perf_counter()
                ttnn.event_synchronize(event)
                self._lstat["t_draft_launch"] = self._lstat.get("t_draft_launch", 0.0) + (t_e - t_l) * 1e3
                self._lstat["t_draft"] = self._lstat.get("t_draft", 0.0) + (time.perf_counter() - t_l) * 1e3
        else:  # (before the warmup's capture)
            r.compile()
            host, event = r.verify.result.cpu(), None
        return u, host, event, self._b1_seq, False

    def _collect(self, pending, cb=None):
        """{row: RetainedProposal} of a launched round. cb (batch-1 rounds only): called with (row, proposal) as each
        row's own round is read (each waited for on its own event)."""
        t = time.perf_counter()
        if cb is not None and not pending.get("b1"):
            cb = None
        if pending["event"] is not None and cb is None:
            ttnn.event_synchronize(pending["event"])
        self._t_coll = time.perf_counter()  # (the device is idle from here until the next round is enqueued)
        self._t_prev_ready, self._t_ready = getattr(self, "_t_ready", 0.0), self._t_coll
        self._bstats["t_wait"] += self._t_coll - t
        if (
            pending.get("t0") is not None
            and self._t_coll - t > 1e-4
            and len(pending["subs"]) == 1
            and pending.get("b2sub") is None
        ):
            # (diagnosis) launch -> done wall of a pipelined batch-1 round the host waited for: d = drafter, l = lookup
            k_ = "wl" if pending["subs"][0][4] else "wd"
            w_ = self._lstat.setdefault(k_, [0.0, 0, 0.0])
            w_[0] += (self._t_coll - pending["t0"]) * 1e3
            w_[1] += 1
            w_[2] += (self._t_coll - t) * 1e3
        if pending.get("b2"):
            if pending.get("t2") is not None and self._t_coll - t > 1e-4:
                w_ = self._lstat.setdefault("w2", [0.0, 0, 0.0])
                w_[0] += (self._t_coll - pending["t2"]) * 1e3
                w_[1] += 1
                w_[2] += (self._t_coll - t) * 1e3
            return self._collect_b2(pending)
        if False:
            from .two_user import R as R2

            res = ttnn.to_torch(ttnn.get_device_tensors(pending["host"])[0]).reshape(-1).long().tolist()
            out = {}
            for s_, u in enumerate(pending["b2"]):
                anchor, pos = pending["rows"][u]
                assert res[R2 * s_] == anchor, f"two-user DFlash round anchor {res[R2 * s_]} != {anchor} (row {u})"
                post = res[2 * R2 + R2 * s_ : 2 * R2 + R2 * s_ + R2]
                # R2 - 1 drafts, then valid ids that cannot match (acceptance stops at R2 - 1)
                drafts = res[R2 * s_ + 1 : R2 * s_ + R2] + [(post[-1] + 1) % 200000] * (K + 1 - R2)
                post = post + [post[-1]] * (K + 1 - R2)
                out[u] = RetainedProposal(anchor, pos, drafts, post)
                a = out[u].accepted() + 1
                self._lstat["b2r"] = self._lstat.get("b2r", 0) + 1
                self._lstat["b2a"] = self._lstat.get("b2a", 0) + a
            return out
        if pending.get("b1"):
            M, out = self._b1.verify.M, {}
            if pending.get("b2sub") is not None:  # (r1x B2_3: the step's two-user round, queued first)
                b2p = pending["b2sub"]
                if cb is not None and b2p["event"] is not None:
                    ttnn.event_synchronize(b2p["event"])
                for u_, p_ in self._collect_b2(b2p).items():
                    out[u_] = p_
                    if cb is not None:
                        cb(u_, p_)
            pa = int(os.environ.get("DFLASH_PROFILE_AT", "0"))
            np_ = getattr(self, "_profiled", 0)
            if pa and np_ < 2 and self._bstats["rounds"] >= pa + 4 * np_:
                self._profiled = np_ + 1
                ttnn.synchronize_device(self._b1.model.mesh_device)
                t = time.perf_counter()
                ttnn.ReadDeviceProfiler(self._b1.model.mesh_device)
                try:
                    data = ttnn._ttnn.profiler.get_latest_programs_perf_data()

                    def ser(o, d=0):
                        if d > 6:
                            return repr(o)
                        if isinstance(o, (int, float, str, bool)) or o is None:
                            return o
                        if isinstance(o, dict):
                            return {str(k): ser(v, d + 1) for k, v in o.items()}
                        if isinstance(o, (list, tuple, set)):
                            return [ser(v, d + 1) for v in o]
                        out = {}
                        for k in dir(o):
                            if k.startswith("_"):
                                continue
                            try:
                                v = getattr(o, k)
                            except Exception:
                                continue
                            if callable(v):
                                continue
                            out[k] = ser(v, d + 1)
                        return out or repr(o)

                    import json as _json

                    with open(f"/opt/tt-metal/models/prof_read{np_ + 1}.json", "w") as f:
                        _json.dump(ser(data), f)
                except Exception as e:
                    logger.info(f"DFLASH_PROFILE dump failed: {e!r}")
                logger.info(
                    f"DFLASH_PROFILE: device profiler read {np_ + 1} after {self._bstats['rounds']} rounds "
                    f"at {time.time():.3f} ({(time.perf_counter() - t) * 1e3:.0f} ms)"
                )
            for u, host, ev_, seq, look in pending["subs"]:
                if cb is not None and ev_ is not None:
                    t_w = time.perf_counter()
                    ttnn.event_synchronize(ev_)
                    self._t_coll = time.perf_counter()
                    self._bstats["t_wait"] += self._t_coll - t_w
                res = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
                if GAPT:
                    self._gt = {"res": time.perf_counter()}
                l16 = getattr(self, "_l16", None)
                if l16 and seq in l16:  # (DFLASH_B1_LOOK16) [16 block tokens, 16 target argmaxes], host acceptance
                    l16.discard(seq)
                    anchor, pos = pending["rows"][u]
                    assert res[0] == anchor, f"batch-1 16-row lookup round anchor {res[0]} != {anchor} (row {u})"
                    out[u] = RetainedProposal(anchor, pos, res[1:16], res[16:32])
                    a = out[u].accepted() + 1
                    self._dtaken(u, a)
                    self._lstat["lr"] += 1
                    self._lstat["la"] += a
                    self._lstat["l16a"] = self._lstat.get("l16a", 0) + a
                    if getattr(self, "_lfull", None) is None:
                        self._lfull = {}
                    self._lfull[u] = a >= 16  # (DFLASH_B1_K15_PREV)
                    h16_ = self._lstat.setdefault("l16h", [0] * 17)  # (tokens per 16-row round, 1 .. 16)
                    h16_[min(a, 16)] += 1
                    e = self._lema[u]
                    e[look - 1] += 0.25 * (a - e[look - 1])
                    self._rq[u][0] += 1
                    self._rq[u][1] += a
                    self._rq[u][4], self._rq[u][9] = time.perf_counter(), 1
                    if seq == self._b1_seq:
                        self._b1_dev = None  # (no device-written next inputs)
                    continue
                v2s_ = getattr(self, "_v2seq", None)
                if v2s_ and seq in v2s_:  # (DFLASH_B1_V2) [2 block tokens, 2 target argmaxes]
                    v2s_.discard(seq)
                    anchor, pos = pending["rows"][u]
                    assert res[0] == anchor, f"batch-1 2-row round anchor {res[0]} != {anchor} (row {u})"
                    out[u] = RetainedProposal(anchor, pos, res[1:2], res[2:4])
                    a = out[u].accepted() + 1
                    self._lstat.setdefault("h2", [0] * 3)[min(a, 2)] += 1
                    self._lstat["dr"] += 1
                    self._lstat["da"] += a
                    self._lstat["h"][min(a, 8)] += 1
                    self._a1ema_set(u, a >= 2)
                    self._rq[u][2] += 1
                    self._rq[u][3] += a
                    self._shseq = None
                    if seq == self._b1_seq:
                        self._b1_dev = (u, *(int(x) for x in out[u].device_next()))
                    if cb is not None:
                        cb(u, out[u])
                    continue
                v4s_ = getattr(self, "_v4seq", None)
                v4_ = bool(v4s_) and seq in v4s_
                if v4_:  # (DFLASH_B1_V4) [4 block tokens, 4 target argmaxes]
                    v4s_.discard(seq)
                    anchor, pos = pending["rows"][u]
                    assert res[0] == anchor, f"batch-1 4-row round anchor {res[0]} != {anchor} (row {u})"
                    # (DFLASH_TREE: the merged tree output marks unused rows INV; as the two-user rounds, valid ids that
                    # cannot match there: acceptance stops at the first)
                    p4_ = [0 if x == 0xFFFFFFFF else x for x in res[4:8]]  # (unused rows: past the accepted count)
                    d4_ = [(p4_[i] + 1) % 200000 if res[1 + i] == 0xFFFFFFFF else res[1 + i] for i in range(3)]
                    out[u] = RetainedProposal(anchor, pos, d4_, p4_)
                    a = out[u].accepted() + 1
                    self._lstat.setdefault("h4", [0] * 5)[min(a, 4)] += 1
                    self._lstat["dr"] += 1
                    self._lstat["da"] += a
                    self._lstat["h"][min(a, 8)] += 1
                    self._dema[u] += 0.1 * ((B1_V4_FULL if a >= 4 else a) - self._dema[u])
                    self._a1ema_set(u, a >= 2)
                    self._rq[u][2] += 1
                    self._rq[u][3] += a
                    self._shseq = None
                    if seq == self._b1_seq:
                        self._b1_dev = (u, *(int(x) for x in out[u].device_next()))
                    if cb is not None:
                        cb(u, out[u])
                    continue
                cc_ = 8
                for i_ in range(1, K + 1):
                    if res[i_] == 4294967295:  # (DFLASH_CUT) the drafter's cut row: a token that cannot match
                        cc_ = i_
                        res[i_] = (res[M + i_ - 1] + 1) % 200000
                if not look:
                    self._lstat.setdefault("cut", [0] * 9)[cc_] += 1
                anchor, pos = pending["rows"][u]
                assert res[0] == anchor, f"batch-1 DFlash round anchor {res[0]} != {anchor} (row {u})"
                out[u] = RetainedProposal(anchor, pos, res[1 : K + 1], res[M : M + K + 1])
                a = out[u].accepted() + 1
                if B1_V4 and not look:
                    self._lstat.setdefault("h8d", [0] * 9)[min(a, 8)] += 1
                if not look:
                    self._a1ema_set(u, a >= 2)
                pr = getattr(self, "_probe", None) if look else None
                if pr is not None:
                    self._probe = None
                    st = self._lstat
                    st["chk"] = st.get("chk", 0) + 1
                    if pr[M] != res[M]:
                        st["chk_row0"] = st.get("chk_row0", 0) + 1
                    if pr[M + 1] != res[M + 1]:
                        st["chk_row1"] = st.get("chk_row1", 0) + 1
                    if pr[M] != res[M] and st.get("chk_row0", 0) < 6:
                        logger.info(
                            f"DFLASH_LOOKUP_CHECK row0 differs: probe {pr[M:M + 3]} real {res[M:M + 3]} block {res[:M]}"
                        )
                q_ = self._rq[u]
                pk_ = ("l" if look else "d") + ("post" if self._post[u] else "pre")
                pv_ = self._lstat.setdefault(pk_, [0, 0])
                pv_[0] += 1
                pv_[1] += a
                t_now = time.perf_counter()
                if (
                    q_[4] and t_now - q_[4] < 0.05
                ):  # wall time between this row's consecutive results, by the previous round's kind
                    if q_[9]:
                        q_[7] += t_now - q_[4]
                        q_[8] += 1
                    else:
                        q_[5] += t_now - q_[4]
                        q_[6] += 1
                q_[4], q_[9] = t_now, 1 if look else 0
                if look:
                    self._dtaken(u, a)
                    self._lstat["lr"] += 1
                    self._lstat["la"] += a
                    if B1_LOOK16:  # (DFLASH_B1_K15_PREV: this 8-row lookup round accepted every draft)
                        if getattr(self, "_lfull", None) is None:
                            self._lfull = {}
                        self._lfull[u] = a >= K + 1
                        h8_ = self._lstat.setdefault("l8h", [0] * (K + 2))  # (tokens per 8-row lookup round)
                        h8_[min(a, K + 1)] += 1
                    e = self._lema[u]
                    e[look - 1] += 0.25 * (a - e[look - 1])
                    self._rq[u][0] += 1
                    self._rq[u][1] += a
                else:
                    self._lstat["dr"] += 1
                    self._lstat["da"] += a
                    self._lstat["h"][min(a, 8)] += 1
                    # (img_b1k) drafter-round tokens by the row's pre-round dema bucket (dh: [<1.5, <2, .., >=4]) and by
                    # its previous drafter round's tokens (ph): data for the 4-row verify policy (DFLASH_B1_V4)
                    db_ = min(6, max(0, int((self._dema[u] - 1.0) * 2)))
                    self._lstat.setdefault("dh", [[0] * 9 for _ in range(7)])[db_][min(a, 8)] += 1
                    pv_ = getattr(self, "_dprev", None)
                    if pv_ is None:
                        pv_ = self._dprev = [0] * USERS
                    self._lstat.setdefault("ph", [[0] * 9 for _ in range(9)])[min(pv_[u], 8)][min(a, 8)] += 1
                    pv_[u] = a
                    ss = getattr(self, "_shseq", None)
                    if ss is not None and ss[0] == seq:
                        self._shseq = None
                        cand, tg = ss[1][2], res[M : M + a]  # (the target's true next tokens: a of them are valid)
                        c = 1
                        while c <= len(tg) and c - 1 < len(cand) and cand[c - 1] == tg[c - 1]:
                            c += 1
                        c = min(c, a + 1 if c > a else c)  # (c == a + 1: every valid one matched, a lower bound)
                        b = self._lstat.setdefault("sh", {}).setdefault(ss[1][1], [0, 0, 0, 0, 0])
                        b[0] += 1
                        b[1] += a
                        b[2] += c
                        b[3] += 1 if c > a else 0
                        b[4] += 1 if a == 1 else 0
                        if (
                            len(ss[1]) > 3
                        ):  # (per distance bucket: [skipped candidates checked, drafter tokens, candidate tokens])
                            b = self._lstat.setdefault("dsk_eval", [[0, 0, 0] for _ in DIST_NAMES])[_dbin(ss[1][3])]
                            b[0] += 1
                            b[1] += a
                            b[2] += c
                    self._dema[u] += 0.1 * (a - self._dema[u])
                    self._rq[u][2] += 1
                    self._rq[u][3] += a
                    o_ = (
                        int(pos) - self._plen[u]
                    )  # drafter acceptance by output position bucket (0-128, -512, -1024, more)
                    bk = 0 if o_ < 128 else 1 if o_ < 512 else 2 if o_ < 1024 else 3
                    self._rq[u][10 + 2 * bk] += a
                    self._rq[u][11 + 2 * bk] += 1
                if seq == self._b1_seq:  # (the latest batch-1 round: the device holds its next inputs)
                    self._b1_dev = (u, *(int(x) for x in out[u].device_next()))
                if cb is not None:
                    cb(u, out[u])
            if GAPT and getattr(self, "_gt", None) is not None:
                self._gt["coll"] = time.perf_counter()
            return out
        dr, post = (
            ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1).long().tolist() for h in pending["host"][:2]
        )
        U, rows = pending["users"], pending["rows"]
        col = pending.get("col") or {u: u for u in rows}
        if pending.get("t_enq") is not None:
            t_r = self._t_coll
            t_s = max(pending["t_enq"], self._t_prev_ready)
            if t_r - t - 1e-4 > 0 and t_r - t_s < 0.2:
                st_ = self._lstat.setdefault(f"L{U}", [0, 0.0, 0, 0])
                st_[0] += 1
                st_[1] += (t_r - t_s) * 1e3
                st_[2] += len(rows)
                st_[3] += sum(int(rows[u][1]) for u in rows) // max(1, len(rows))
                if LTRACE:  # per round: lane, live rows, sum of positions, device ms, rows with lookup drafts
                    if getattr(self, "_ltf", None) is None:
                        import socket as _sk  # (the container's host name: PIDs repeat across containers)

                        self._ltf = open(
                            f"/opt/tt-metal/models/ltrace_{os.environ.get('DFLASH_LTRACE_TAG') or _sk.gethostname()}_{os.getpid()}.txt",
                            "a",
                        )
                    self._ltf.write(
                        f"{U} {len(rows)} {sum(int(rows[u][1]) for u in rows)} {(t_r - t_s) * 1e3:.3f} "
                        f"{len(pending.get('looks') or {})}\n"
                    )
        B_ = pending.get("block", K + 1)
        col2, l2 = pending.get("col2") or {}, pending.get("l2") or {}
        out = {}
        for u in rows:
            d_ = [dr[i * U + col[u]] for i in range(1, B_)]
            p_ = [post[i * U + col[u]] for i in range(B_)]
            if u in col2:  # (DFLASH_LOOK2: slot 2 continues slot 1's block: its last token is the 4th lookup token)
                d_ += [l2[u]] + [dr[i * U + col2[u]] for i in range(1, B_)]
                p_ += [post[i * U + col2[u]] for i in range(B_)]
            out[u] = RetainedProposal(rows[u][0], rows[u][1], d_, p_)
        dl_looks = None
        if (
            pending.get("dl") and self._dlh is not None
        ):  # (DFLASH_DEV_LOOK: the device's lookup choices, history writes)
            from .batched import LANE_KCAP as _lk_

            dl_looks = self._dlh.collect(self, pending, out, dr, col, U, B_, _lk_ and pending.get("kcap") is not None)
        if INSKIP and LANE_EARLY:
            self._inskip_note(pending, out, U, col, B_, col2)
        if LOOKUP and LANE_LOOK:
            looks = dl_looks if dl_looks is not None else (pending.get("looks") or {})
            for u, p in out.items():
                a = p.accepted() + 1
                look = looks.get(u)
                if look:
                    self._dtaken(u, a)
                    self._lstat["llr"] = self._lstat.get("llr", 0) + 1
                    self._lstat["lla"] = self._lstat.get("lla", 0) + a
                    if u in col2:  # (DFLASH_LOOK2: tokens per two-slot round, 1 .. 8; DFLASH_LOOKUP_K: 1 .. 16)
                        h2_ = self._lstat.setdefault("l2h", [0] * (KQ + 2))
                        h2_[min(a, KQ + 1)] += 1
                    e = self._lema[u]
                    if LOOKUP_KX:  # (the gate compares lookup and drafter rounds of one 8-row block)
                        a = min(a, K + 1)
                    e[look - 1] += 0.25 * (a - e[look - 1])
                else:
                    self._lstat["ldr"] = self._lstat.get("ldr", 0) + 1
                    self._lstat["lda"] = self._lstat.get("lda", 0) + a
                    self._dema[u] += 0.1 * (a - self._dema[u])
        return out

    def _inskip_note(self, pending, out, U, col, B_, col2):
        """(DFLASH_INSKIP) after a lane round's collect: each row's (token, position) its acceptance wrote on the device
        as the lane's next inputs, if every lane row was live and no row's acceptance hit its KV cap (as _early_finish
        checks); else nothing."""
        self._inskip = None
        kc = pending.get("kcap")
        if (
            kc is None
            or B_ != K + 1
            or col2
            or len(out) != U
            or pending.get("lseq") is None
            or pending.get("lseq") != getattr(self, "_lseq", None)
        ):
            return
        nxt = {}
        for u, p in out.items():
            k = p.accepted()
            if k != min(k, kc[col[u]] - int(p.anchor_position)):
                return
            tok, pos = p.device_next()
            nxt[u] = (int(tok), int(pos))
        self._inskip = dict(U=U, col=dict(col), nxt=nxt, lseq=pending["lseq"], pf=pending.get("pf"))

    def _inskip_check(self, r, starts, lasts):
        """(DFLASH_INSKIP_CHECK) the lane's device inputs vs what _set_inputs would write (blocking reads)."""
        U, B = r.users, r.block
        lane = r.lane
        toks = torch.full((1, r.rows), int(r.draft.mask_token_id), dtype=torch.int32)
        toks[0, :U] = torch.tensor(lasts, dtype=torch.int32)
        st = torch.tensor(starts, dtype=torch.int32)
        steps = st[None] + torch.arange(B)[:, None]
        vi = torch.cat([steps.reshape(-1), steps.T.reshape(-1), st + B - 1]).to(torch.int64)
        vu = torch.cat([toks.reshape(-1), steps.reshape(-1)]).to(torch.int64)
        di = ttnn.to_torch(ttnn.get_device_tensors(lane.in_i)[0]).reshape(-1)[: vi.numel()].to(torch.int64)
        du = ttnn.to_torch(ttnn.get_device_tensors(lane.in_u)[0]).reshape(-1)[: vu.numel()].to(torch.int64) & 0xFFFFFFFF
        s = self._bstats
        s["inskip_chk"] = s.get("inskip_chk", 0) + 1
        if not (torch.equal(di, vi) and torch.equal(du, vu & 0xFFFFFFFF)):
            s["inskip_bad"] = s.get("inskip_bad", 0) + 1
            if s["inskip_bad"] <= 5:
                bi = (di != vi).nonzero().reshape(-1)[:6].tolist()
                bu = (du != (vu & 0xFFFFFFFF)).nonzero().reshape(-1)[:6].tolist()
                logger.info(
                    f"DFLASH_INSKIP_CHECK mismatch lane {U}: in_i idx {bi} dev {[int(di[i]) for i in bi]} "
                    f"host {[int(vi[i]) for i in bi]}; in_u idx {bu} dev {[int(du[i]) for i in bu]} "
                    f"host {[int(vu[i]) for i in bu]}"
                )
        if s["inskip_chk"] % 500 == 0:
            logger.info(f"DFLASH_INSKIP_CHECK {s['inskip_chk']} checked, {s.get('inskip_bad', 0)} mismatched")

    def _inskip_order(self, rows, U):
        """(DFLASH_INSKIP) the lane order of the noted round when lane U's device-written inputs are exactly rows'
        (token, position) and no lane round or prefill ran since, else None."""
        d = getattr(self, "_inskip", None)
        if (
            d is None
            or d["U"] != U
            or d["lseq"] != getattr(self, "_lseq", None)
            or d["pf"] != self._pf_n
            or len(rows) != U
            or set(rows) != set(d["col"])
            or self._lanes[U].block != K + 1
        ):
            return None
        for u, rp in rows.items():
            if (int(rp[0]), int(rp[1])) != d["nxt"][u]:
                return None
        order = [None] * U
        for u, j in d["col"].items():
            order[j] = u
        return order

    def _index_now(self, u):
        import gc

        n = self._idx_pending.pop(u)
        if self._hist[u] is None:
            return
        g = gc.isenabled()
        gc.disable()  # (a 100K-position index makes ~200K tuples: collections mid-build cost up to ~150 ms)
        try:
            self._hist_set(u, n, [])
        finally:
            if g:
                gc.enable()

    def _hist_set(self, u, p0, toks):
        """Row u's tokens from position p0 on are toks (drops what followed); index the new end positions."""
        h = self._hist[u]
        if self._dlh is not None:
            self._dlh.touch(self._phys[u], p0)
        if p0 > len(h):  # (a gap: positions the host never saw; stop looking up for this request)
            self._hist[u] = self._lidx[u] = None
            return
        del h[p0:]
        h.extend(int(t) for t in toks)
        if p0 >= self._plen[u] and any(int(t) in (200002, 200012) for t in toks):
            self._post[u] = True
        idx = self._lidx[u]
        d, done = idx[0], min(idx[1], p0)
        if isinstance(d, _KeyIdx):
            for x in (idx[0], idx[2]):
                if x is not None:
                    x.set_from(h, done)
            idx[1] = len(h)
            return
        for N, d in ((LOOKUP_N, d), (LOOKUP_N2, idx[2] if len(idx) > 2 else None)):
            if not N or d is None:
                continue
            for e in range(max(N, done + 1), len(h) + 1):
                key = tuple(h[e - N : e])
                lst = d.get(key)
                if lst is None:
                    d[key] = [e]
                elif lst[-1] != e:
                    lst.append(e)
                    if len(lst) > 16:
                        del lst[:8]
        idx[1] = len(h)

    def _cand(self, h, best, L):
        out, per = [], L - best
        for i in range(K):
            j = best + i
            while j >= L:
                j -= per
            out.append(h[j])
        return out

    def _lookup(self, u, anchor, pos):
        """7 tokens after the latest earlier occurrence of row u's longest suffix (>= LOOKUP_MIN tokens), or None."""
        h = self._hist[u]
        exp = os.environ.get("DFLASH_LOOKUP_EXP")
        if exp and h is not None and len(h) > 16:
            self._lsrc = 1
            return [anchor] * K if exp == "same" else [int(t) for t in h[-K - 1 : -1]]
        if h is None:
            self._lstat["why_none"] = self._lstat.get("why_none", 0) + 1
            return None
        if len(h) != pos + 1 or h[pos] != anchor:
            self._lstat["why_len"] = self._lstat.get("why_len", 0) + 1
            if self._lstat["why_len"] < 6:
                logger.info(f"DFLASH_LOOKUP len {len(h)} pos {pos} last {h[-3:]} anchor {anchor}")
            return None
        L, N = len(h), LOOKUP_N
        if L <= N:
            return None
        self._shadow = None
        lst = self._lidx[u][0].get(tuple(h[L - N : L]))
        if not lst:
            self._lstat["why_nokey"] = self._lstat.get("why_nokey", 0) + 1
            return None
        best, bm = None, 0
        cands = [(N, lst)]
        if LOOKUP_N2 and L > LOOKUP_N2 and len(self._lidx[u]) > 2:
            l2 = self._lidx[u][2].get(tuple(h[L - LOOKUP_N2 : L]))
            if l2:
                cands.insert(0, (LOOKUP_N2, l2))
        for Nk, lk in cands:
            for e in reversed(lk[-8:]):
                if e >= L or h[e - Nk : e] != h[L - Nk : L]:
                    continue
                m = Nk
                while m < LOOKUP_BACK and e - m - 1 >= 0 and h[e - m - 1] == h[L - m - 1]:
                    m += 1
                if m > bm:
                    best, bm = e, m
            if bm >= LOOKUP_MIN and Nk == LOOKUP_N2:
                self._lstat["n2_hit"] = self._lstat.get("n2_hit", 0) + 1
                break
        if best is None or bm < LOOKUP_MIN:
            self._lstat["why_short"] = self._lstat.get("why_short", 0) + 1
            if best is not None:
                self._dskip("short", L - best, bm)
                self._shadow = (
                    u,
                    f"m{min(bm, 9)}s{1 if best - N >= self._plen[u] else 0}",
                    self._cand(h, best, L),
                    L - best,
                )
            return None
        src = 1 if best - N >= self._plen[u] else 0  # (the earlier occurrence: in the prompt or in the output)
        if LOOKUP_SHADOW:
            bk_ = 64 if bm >= 64 else 32 if bm >= 32 else 16 if bm >= 16 else 8
            # (key: match bucket, source 0 prompt / 1 output, p: after the request's end token, c: period < a block)
            self._shadow = (
                u,
                f"b{bk_}s{src}{'p' if self._post[u] else ''}{'c' if L - best < K else ''}",
                self._cand(h, best, L),
            )
            return None
        if bm < LOOKUP_SURE and self._lema[u][src] < LOOKUP_GATE * self._dema[u] and self._lskip[u] < LOOKUP_EXPLORE:
            self._lskip[u] += 1
            self._lstat["why_gate"] = self._lstat.get("why_gate", 0) + 1
            self._dskip("gate", L - best, bm)
            self._shadow = (u, f"g{min(bm, 16)}s{src}", self._cand(h, best, L), L - best)
            return None
        self._lskip[u] = 0
        self._lsrc = src
        if getattr(self, "_lkd", None) is None:
            self._lkd = {}
        self._lkd[u] = (L - best, bm, src)  # (lstat "dist" at the round's result)
        out, per = [], L - best
        for i in range(KQ):
            j = best + i
            while j >= L:
                j -= per
            out.append(h[j])
        return out

    def _dskip(self, kind, d, bm):
        """(diagnosis) a lookup candidate not taken (kind short: match < LOOKUP_MIN; gate: the acceptance gate):
        per distance bucket [candidates, sum of match lengths]."""
        b = self._lstat.setdefault("dsk_" + kind, [[0, 0] for _ in DIST_NAMES])[_dbin(d)]
        b[0] += 1
        b[1] += bm

    def _dtaken(self, u, a):
        """(diagnosis) a lookup round's result: per distance bucket [rounds, tokens committed, sum of match lengths,
        rounds copying from the output (else the prompt)]."""
        info = (getattr(self, "_lkd", None) or {}).pop(u, None)
        if info is None:
            return
        d, bm, src = info
        b = self._lstat.setdefault("dist", [[0, 0, 0, 0] for _ in DIST_NAMES])[_dbin(d)]
        b[0] += 1
        b[1] += a
        b[2] += bm
        b[3] += src

    def _round(self, rows):
        """One round now. Returns {row: RetainedProposal}."""
        return self._collect(self._launch(rows))

    def _drop_ahead(self, why="other"):
        if self._ahead is not None and self._ahead.get("dl") and self._dlh is not None:
            self._dlh.dropped(self, self._ahead)  # (DFLASH_DEV_LOOK: its history writes are unknown to the host)
        if self._ahead is not None:
            k_ = f"drop_{why}_{'b1' if self._ahead.get('b1') else 'L%d' % len(self._ahead.get('rows') or ())}"
            self._lstat[k_] = self._lstat.get(k_, 0) + 1
            ch = self._ahead.get("chain")
            ev = ch["event"] if ch is not None else self._ahead["event"]
            if ev is not None:
                ttnn.event_synchronize(ev)
            self._ahead = None
            self._bstats["ahead_dropped"] += 1

    def _launch_b1_chain(self, u):
        """Queue row u's next batch-1 round behind the queued one, from the inputs that round writes on the device."""
        self._b1_dev = None
        self._b1_seq += 1
        self._bstats["rounds"] += 1
        host, event = self._b1._enqueue_round()
        return dict(u=u, host=host, event=event, seq=self._b1_seq)

    def _allocated_drafts(self, row, position):
        """How many of the round's drafts at `position` have their KV slots allocated: the anchor (position) and the
        accepted drafts (position + 1 ..) must land in real blocks; block 0 is vLLM's null block. Blocks of vLLM's
        KV block size (the page table's), not the drafter's."""
        bs = int(self._kv_block_size)
        pt = self._pt[row]
        n = -1
        for p in range(position, position + KQ + 1):
            b = p // bs
            if b >= pt.numel() or int(pt[b]) == 0:
                break
            n += 1
        return n  # -1: the anchor itself is unallocated

    # -- prefill -----------------------------------------------------------------------------------------------------
    def prefill_forward(self, *args, page_tables_per_layer=None, **kwargs):
        self._pf_n = getattr(self, "_pf_n", 0) + 1
        if self._dflash is None:
            return GptOssForCausalLM.prefill_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        prompt_lens = kwargs.get("prompt_lens")
        slots = kwargs.get("empty_slots")
        start_pos = kwargs.get("start_pos")
        if DRING:
            self._dring_res = {}
        if start_pos is not None and any(int(s) for s in start_pos):
            if os.environ.get("DFLASH_APC", "0") != "1":
                raise RuntimeError("gpt-oss batched DFlash: cached prefixes are not supported")
            bs_ = int(self._dflash.draft.block_size)
            al = int(os.environ.get("DFLASH_APC_ALIGN", "1024"))
            new = []
            slots_ = kwargs.get("empty_slots")
            for i_, (s_, n_) in enumerate(zip(start_pos, prompt_lens)):
                cap = max(0, int(n_) - DRAFT_WINDOW - 2 * bs_)
                dring_ = DRING and SWR and SEL and TAP_DEFER and not PFT and slots_ is not None
                v_ = ((int(s_) if dring_ else min(int(s_), cap)) // al) * al
                top_ = int(os.environ.get("DFLASH_APC_TOP", "131072"))  # (the padded suffix must end inside the table)
                while v_ > 0 and v_ + (1 << max(7, (int(n_) - v_ - 1).bit_length())) > top_:
                    v_ -= al
                if os.environ.get("DFLASH_APC_BUCKET_ALIGN", "1") == "1":
                    # (the resumed prefill's chunked SDPA needs the resume position on a multiple of its q and k chunks,
                    # which depend on the padded suffix bucket: attention_configs prefill_chunk_regimes, 256 below
                    # 4096, 512 below 16384, else 1024. A misaligned start emits garbage)
                    keys_ = _SlidingRings.chain(kwargs["tokens"][i_], int(n_)) if SWR else None
                    x_ = v_
                    v_ = 0
                    while x_ > 0:
                        b_ = 1 << max(7, (int(n_) - x_ - 1).bit_length())
                        if b_ > int(os.environ.get("DFLASH_APC_MAX_SUFFIX", "32768")):
                            # (a resumed suffix padded past this hit L1 clashes (ttnn.move, rms_norm) under the
                            # batch-1 runner's resident buffers and killed the ring: a full prefill instead)
                            break
                        need_ = 256 if b_ < 4096 else 512 if b_ < 16384 else 1024
                        if os.environ.get("DFLASH_RESUME_SDPA"):
                            need_ = max([need_] + [int(x) for x in os.environ["DFLASH_RESUME_SDPA"].split(",")])
                        # (DFLASH_NOCAP=1, diagnosis: resume past the cap with no drafter restore; the drafter's window
                        # before x is stale (acceptance only), the target's text must not change)
                        ok_ = (
                            x_ <= cap
                            or (dring_ and keys_.get(x_) in self._dring)
                            or os.environ.get("DFLASH_NOCAP", "0") == "1"
                        )
                        if ok_ and x_ % need_ == 0 and x_ + b_ <= top_ and (not SWR or self._swr.has(keys_, x_)):
                            v_ = x_
                            if x_ > cap and dring_ and keys_.get(x_) in self._dring:
                                self._dring_restore(int(slots_[i_]), x_, keys_[x_])
                                self._dring_res[int(slots_[i_])] = x_
                            break
                        x_ -= al
                    if SWR:
                        self._swr.stats["hit" if v_ > 0 else "miss"] += 1
                elif SWR and v_ > 0:  # (the sliding layers' window before the resume position: a snapshot)
                    keys_ = _SlidingRings.chain(kwargs["tokens"][i_], int(n_))
                    v_ = self._swr.pick(keys_, v_, int(n_), top_)
                new.append(v_)
            logger.info(
                f"gpt-oss batched DFlash: prefix cache hit {[int(x) for x in start_pos]} of "
                f"{[int(x) for x in prompt_lens]} tokens: resuming at {new}"
                + (f" (sliding-window snapshots {self._swr.stats}, {len(self._swr.snaps)} held)" if SWR else "")
                + (
                    f" (drafter snapshots {self._dring_stats}, {len(self._dring)} held, restored here {self._dring_res})"
                    if DRING
                    else ""
                )
            )
            if isinstance(start_pos, torch.Tensor):
                kwargs["start_pos"] = torch.tensor(new, dtype=start_pos.dtype)
            elif hasattr(start_pos, "dtype"):  # numpy
                import numpy as _np

                kwargs["start_pos"] = _np.array(new, dtype=start_pos.dtype)
            else:
                kwargs["start_pos"] = list(new)
        if _PF_SPLIT and not getattr(self, "_pf_split_in", False):
            # (after the APC branch: a prompt it resumes at 0, e.g. vLLM's 64-token hit on the shared chat header,
            # is a fresh prompt here)
            sp_ = self._pf_split_plan(kwargs)
            if sp_ is not None:
                return self._pf_split_run(args, kwargs, page_tables_per_layer, sp_)
        if slots is None:
            slots = list(range(len(prompt_lens)))
        for i_, (s_, n_) in enumerate(zip(slots, prompt_lens)):
            if int(s_) < USERS:
                self._pe[int(s_)] = [int(n_), None, None, None, int(n_), None]
                if getattr(self, "_a1ema", None) is not None:  # (DFLASH_B1_V2) a new request starts with full rounds
                    self._a1ema[int(s_)] = 1.0
                if SAMPLE:  # (a new request: its own random stream unless it brings a seed)
                    import random as _rnd

                    if PSEED and kwargs.get("tokens") is not None:
                        # (DFLASH_SAMPLE_PSEED, measurement only) the stream from a hash of the prompt: the same
                        # request draws the same stream in every run, so A/B arms of an exact change write the same text
                        import zlib as _zl

                        import numpy as _npz

                        t_ = kwargs["tokens"][i_]
                        t_ = t_.reshape(-1)[: int(n_)] if hasattr(t_, "reshape") else list(t_)[: int(n_)]
                        b_ = (
                            t_.to(torch.int64).numpy().tobytes()
                            if hasattr(t_, "numpy")
                            else _npz.asarray(t_, dtype=_npz.int64).tobytes()
                        )
                        self._samp_rseed()[int(s_)] = (_zl.crc32(b_) & 0x7FFFFFFF) or 1
                    else:
                        self._samp_rseed()[int(s_)] = _rnd.getrandbits(31)
        if SAMPLE:
            self._samp_prefill(kwargs.get("sampling_params"), slots)
        if SWR:
            sp_ = kwargs.get("start_pos")
            self._swr_ctx = {}
            for i_, (s_, n_) in enumerate(zip(slots, prompt_lens)):
                if int(s_) >= USERS:
                    continue
                S0_ = int(sp_[i_]) if sp_ is not None else 0
                keys_ = _SlidingRings.chain(kwargs["tokens"][i_], int(n_))
                self._swr_ctx[int(s_)] = self._swr.plan(self._phys[int(s_)], int(n_), S0_, keys_)
        mesh = self._dflash.mesh
        t_pf = time.perf_counter()
        self._gap(t_pf)
        n0 = mesh.num_program_cache_entries()
        # eager (the taps are Python hooks); the generator's per-user or batched prefill passes take the prompts in
        # request order (prefill_forward_single_user_text)
        kwargs["enable_trace"] = False
        self._prefill_queue = [(int(s), int(n)) for s, n in zip(slots, prompt_lens)]
        if LOOKUP and kwargs.get("tokens") is not None and not getattr(self, "_pf_split_in", False):
            toks = kwargs["tokens"]
            for i, (s, n) in enumerate(zip(slots, prompt_lens)):
                if int(s) < USERS:
                    self._hist[int(s)] = toks[i, : int(n)].tolist()
                    self._lidx[int(s)] = (
                        [_KeyIdx(LOOKUP_N), 0, _KeyIdx(LOOKUP_N2) if LOOKUP_N2 else None] if NPIDX else [{}, 0, {}]
                    )
                    self._plen[int(s)] = int(n)
                    self._dema[int(s)], self._lema[int(s)], self._lskip[int(s)] = 3.0, [4.0, 4.0], 0
                    if getattr(self, "_lfull", None) is not None:
                        self._lfull.pop(int(s), None)
                    self._rq[int(s)] = [0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    self._post[int(s)] = False
                    if DEFIDX:  # (indexed right after this prompt's prefill is dispatched, while the device runs it)
                        self._idx_pending[int(s)] = int(n)
                    else:
                        self._hist_set(int(s), int(n), [])  # (index the prompt now, in the prefill)
        try:
            if DRING_PF:
                self._dring_eff = {}
            out = GptOssForCausalLM.prefill_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
            if getattr(self, "_b1_dead", None) is not None and os.environ.get("DFLASH_DEAD_CHECK", "1") == "1":
                try:  # (the dead-space owners must outlive their views: a freed owner's range goes to prefill buffers)
                    self._b1_dead.check()
                except AssertionError as e_:
                    if not getattr(self, "_dead_bad", False):
                        logger.warning(f"L1MAP DEADCHECK after prefill {self._pf_n}: {e_}")
                    self._dead_bad = True
            if DRING_PF and kwargs.get("tokens") is not None:
                for i_, (s_, n_) in enumerate(zip(slots, prompt_lens)):
                    s_, n_ = int(s_), int(n_)
                    e_ = self._dring_eff.get(s_)
                    x_ = n_ // SWR_SNAP * SWR_SNAP
                    if e_ is None or s_ >= USERS or x_ < DRAFT_WINDOW + 128 or x_ - DRAFT_WINDOW - 64 < e_:
                        continue
                    try:
                        self._dring_snap(s_, x_, _SlidingRings.chain(kwargs["tokens"][i_], x_)[x_])
                    except Exception as e:  # (never fail a prefill over the optimisation)
                        logger.warning(f"gpt-oss batched DFlash: drafter snapshot skipped: {e!r}")
        finally:
            left, self._prefill_queue = self._prefill_queue, None
            for s_ in list(self._idx_pending):  # (any prompt whose index was not built behind its prefill)
                self._index_now(s_)
        if left:
            raise RuntimeError(f"gpt-oss batched DFlash: prefill left prompts without a drafter context: {left}")
        if PREFILL_LOG:
            ttnn.synchronize_device(mesh)
            logger.info(f"gpt-oss batched DFlash: prefill of {len(slots)} prompt(s) {[int(n) for n in prompt_lens]} "
                        f"tokens: {(time.perf_counter() - t_pf) * 1e3:.1f} ms (taps deferred: {TAP_DEFER})")  # fmt: skip
        for s in slots:
            self._props[int(s)] = None
            self._withheld[int(s)] = False
            self._fresh.add(int(s))  # (a round queued ahead holds nothing for the new prompt)
        traced = self._traced()
        if traced and mesh.num_program_cache_entries() != n0:
            self._drop_ahead("compile")
            logger.warning("gpt-oss batched DFlash: the prefill compiled new programs; re-capturing the round trace")
            self._seed_round_inputs()
            self._capture()
        if os.environ.get("DFLASH_PRE_BOOT", "0") == "1" and not getattr(self, "_pf_split_in", False):
            try:
                self._pre_boot(out, slots, prompt_lens, kwargs.get("page_table"))
            except Exception as e:  # (diagnosis: never fail a prefill over the optimisation)
                logger.warning(f"gpt-oss batched DFlash: pre-boot skipped: {e!r}")
        self._t_last = time.perf_counter()
        self._bstats["t_prefill"] += self._t_last - t_pf
        self._bstats["prefills"] += 1
        return out

    def _pf_split_plan(self, kwargs):
        """DFLASH_PF_SPLIT (pf_split.py): (B, S0, modelled s unsplit, split) for a single fresh prompt that a fresh
        prefill of the exact bucket B plus a resumed prefill from S0 runs faster than its padded bucket, else None."""
        pl, sp, sl = kwargs.get("prompt_lens"), kwargs.get("start_pos"), kwargs.get("empty_slots")
        if pl is None or len(pl) != 1 or kwargs.get("tokens") is None or os.environ.get("DFLASH_APC", "0") != "1":
            return None
        if int(kwargs["tokens"].shape[0]) != 1 or not self._traced():  # (serving only: not vLLM's warmup sweep)
            return None
        if (sp is not None and any(int(x) for x in sp)) or (sl is not None and int(sl[0]) >= USERS):
            return None
        a_ = self.model_args[0]
        pad = getattr(a_, "get_padded_prefill_len", None)
        if not callable(pad):
            return None
        pad_r = (lambda n: pad(n, resumed=True)) if getattr(a_, "pads_resumed_suffix", False) else pad
        return _pfs.plan(
            int(pl[0]),
            pad,
            pad_r,
            DRAFT_WINDOW,
            int(self._dflash.draft.block_size),
            SWR,
            ring_rows=SWR_R * 64,
            snap=SWR_SNAP if SWR else 1,
        )

    def _pf_split_run(self, args, kwargs, page_tables_per_layer, plan):
        """The split prefill: a fresh prefill of the prompt's first B tokens (no padding rows; its lookup index and
        pre-boot are skipped, its drafter context and sliding-window snapshots are made as for any prompt), then this
        prompt as a prefix-cache hit of B tokens: prefill_forward's APC branch resumes it at the snapshot S0 <= B
        (plan() picks B so that S0 lands where the branch's checks put it) and prefills the rest in a resumed bucket."""
        B, S0, t_a, t_b = plan
        L = int(kwargs["prompt_lens"][0])

        def like(v, x):  # [x] in v's container type
            if isinstance(v, torch.Tensor):
                return torch.tensor([x], dtype=v.dtype)
            if hasattr(v, "dtype"):
                import numpy as _np

                return _np.array([x], dtype=v.dtype)
            return [x]

        k1 = dict(kwargs)
        k1["tokens"] = kwargs["tokens"][:, :B].clone()
        k1["prompt_lens"] = like(kwargs["prompt_lens"], B)
        if kwargs.get("start_pos") is not None:
            k1["start_pos"] = like(kwargs["start_pos"], 0)
        t_ = time.perf_counter()
        self._pf_split_in = True
        try:
            self.prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **k1)
        finally:
            self._pf_split_in = False
        t1_ = time.perf_counter()
        if SWR and not self._swr.has(_SlidingRings.chain(kwargs["tokens"][0], L), S0):
            logger.warning(f"DFLASH_PF_SPLIT prompt {L}: no sliding-window snapshot at {S0} after the fresh {B}; "
                           f"the resumed prefill backs off further")  # fmt: skip
        k2 = dict(kwargs)
        sp = kwargs.get("start_pos")
        k2["start_pos"] = like(sp if sp is not None else [], B)
        out = self.prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **k2)
        self._bstats["pf_split"] = self._bstats.get("pf_split", 0) + 1
        if self._bstats["pf_split"] <= 20 or self._bstats["pf_split"] % 50 == 0:
            logger.info(f"DFLASH_PF_SPLIT prompt {L} (bucket {self.model_args[0].get_padded_prefill_len(L)}): fresh {B} "
                        f"+ resumed from {S0}; modelled {t_a * 1e3:.0f} -> {t_b * 1e3:.0f} ms; host {(t1_ - t_) * 1e3:.0f} "
                        f"+ {(time.perf_counter() - t1_) * 1e3:.0f} ms (split #{self._bstats['pf_split']})")  # fmt: skip
        return out

    def _pre_boot(self, out, slots, prompt_lens, pt):
        if len(slots) != 1 or pt is None or self._b1 is None or self._b1.round_trace is None:
            return
        s_, n_ = int(slots[0]), int(prompt_lens[0])
        if s_ >= USERS:
            return
        if self._ahead is not None:
            if set(self._ahead["rows"]) <= {s_}:
                self._drop_ahead("preboot")  # (the previous request's rounds)
            else:
                return
        if any(self._props[x] is not None and not self._props[x].consumed for x in range(USERS) if x != s_):
            return
        t = out[0] if isinstance(out, (tuple, list)) else out
        if not isinstance(t, torch.Tensor):
            return
        if SAMPLE and t.is_floating_point():
            # (DFLASH_SAMPLE) vLLM's host sampler draws a sampled request's first token from these logits: its argmax
            # is no anchor for the pre-boot round
            sp_ = (getattr(self, "_samp", None) or [(0, 0.0, 1, 1.0)] * USERS)[s_]
            if not (sp_[1] <= 0.0 or sp_[2] == 1):
                self._bstats["pre_boot_samp_skip"] = self._bstats.get("pre_boot_samp_skip", 0) + 1
                return
        tok = int(t.reshape(-1)[0]) if not t.is_floating_point() else int(t.reshape(-1, t.shape[-1])[0].argmax())
        w = min(pt.shape[-1], self._dflash_pt_width)
        self._pt[s_].zero_()
        self._pt[s_, :w] = pt[0, :w].int()
        if self._allocated_drafts(s_, n_) < K:
            return
        pr = self._round({s_: (tok, n_)})[s_]
        self._props[s_] = pr
        self._withheld[s_] = True  # (the first decode step commits only the target's first argmax)
        self._queue_next({s_: pr}, int(self.model_args[0].max_seq_len))
        self._withheld[s_] = False
        self._fresh.discard(s_)
        self._bstats["pre_boot"] = self._bstats.get("pre_boot", 0) + 1
        if self._bstats["pre_boot"] <= 3:
            logger.info(
                f"gpt-oss batched DFlash: pre-boot slot {s_} prompt {n_} first token {tok} ({type(t).__name__} "
                f"{tuple(t.shape)} {t.dtype}), ahead {self._ahead is not None}"
            )

    def prefill_forward_single_user_text(self, tokens, page_table, user_id, last_token_idx, *args, **kwargs):
        if L1_FENCE > 0:
            self._l1_fence_check()
        self._b2_dev = None  # (r1x B2_DEVIN: a prefill invalidates the two-user round's device-written inputs)
        self._pf_n = getattr(self, "_pf_n", 0) + 1
        last = last_token_idx if isinstance(last_token_idx, (list, tuple)) else [last_token_idx]
        if (
            not self._prefill_queue
            and self._dflash is not None
            and not self._traced()
            and (
                all(get_padded_prefill_len(int(x) + 1) <= DRAFT_WINDOW for x in last)
                or (SEL and TAP_DEFER and sum(get_padded_prefill_len(int(x) + 1) for x in last) <= SEL_WARM)
            )
        ):
            # vLLM's prefill warmup (before any trace capture) of the padded lengths a short prompt takes (128 and
            # 1024 rows: one context shape each, see specs below), and with SEL of the longer ones up to SEL_WARM rows
            # in all: tap it into the spare drafter cache, so those programs exist before the round traces are
            # captured. (Not the larger warmups: with the taps' tensors held, the layer's ttnn.move of a > 32K-row
            # residual picks a programme whose circular buffers clash with the resident L1 floor.)
            self._prefill_queue = [(None, int(x) + 1) for x in last]
            try:
                return self.prefill_forward_single_user_text(tokens, page_table, user_id, last_token_idx, *args,
                                                             **kwargs)  # fmt: skip
            finally:
                self._prefill_queue = None
        if not self._prefill_queue:
            return super(GptOssDFlashForCausalLM, self).prefill_forward_single_user_text(
                tokens, page_table, user_id, last_token_idx, *args, **kwargs
            )
        r = self._dflash
        model = r.model
        bs = int(r.draft.block_size)
        batched = isinstance(user_id, (list, tuple))
        if batched:  # one forward for several prompts: prompt i at device row user_id[i] of tokens' padded rows
            reqs = [self._prefill_queue.pop(0) for _ in user_id]
            rows_of = list(user_id)
        else:
            reqs = [self._prefill_queue.pop(0)]
        # per prompt: (slot, context length, first position the drafter needs). A prompt padded to at most the window
        # (get_padded_prefill_len: 128 or 1024 rows) gets the context of all its padded rows: the taps and
        # the context then take one shape per padded length, not one per prompt length (every new programme makes the
        # round traces re-capture, ~1 s). The rows past the prompt hold the padding's features; a round writes each
        # position's context before the drafter reads it.
        specs = []
        S_tok = int(tokens.shape[-1])  # (the prompt's padded rows: vLLM pads to get_padded_prefill_len)
        sel = {}  # prompt index -> the first position of its gathered window (SEL)
        for i, (s, L) in enumerate(reqs):
            P = S_tok
            if L <= P <= DRAFT_WINDOW:
                specs.append((s, P, 0))
            elif SEL and TAP_DEFER:
                sel[i] = max(
                    0, (L - DRAFT_WINDOW - DRING_EXTRA) // bs * bs
                )  # (add_prompt_context's first ring position)
                if DRING and s is not None and s in self._dring_res:  # (the window before it restored from a snapshot)
                    sel[i] = max(sel[i], self._dring_res[s])
                specs.append((s, L, sel[i]))
            else:
                specs.append((s, L, max(0, ((L - DRAFT_WINDOW - bs) // bs) * bs)))
        old = [i for i in range(len(specs)) if i not in sel or FEAT_CHECK]  # (prompts the slice taps record)
        self._sel_users = [(i, rows_of[i] if batched else 0, first) for i, first in sel.items()]
        self._sel_acc, self._sel_idx, self._sel_S = {i: {} for i in sel}, {}, S_tok
        n_cached = int(kwargs.get("num_cached_tokens", 0) or 0)  # (a resumed prompt: the rows start at this position)
        self._sel_off = dict.fromkeys(self._tap_layers, n_cached)
        if batched:
            S = int(tokens.shape[-1])
            self._tap_users = [(i, rows_of[i], lo, L, S) for i, (_, L, lo) in enumerate(specs) if i in old]
            self._tap_pieces = {i: {} for i in range(len(specs))}
            tap = self._tap_multi
        else:
            _, L, lo = specs[0]
            self._tap_range, self._tap_rows = (lo, L), {}
            self._tap_off = dict.fromkeys(self._tap_layers, n_cached)
            tap = self._tap
        # (layer i's input is target layer i - 1's output)
        hooks = {
            i: (lambda t, rows_split=False, L=i - 1: self._tap_hook(tap if old else None, L, t, rows_split, batched))
            for i in self._dflash_hooks
        }
        for i, hook in hooks.items():
            model.layers[i].capture_input = hook
        _pfd = int(os.environ.get("DFLASH_PF_DUMMY", "0"))  # (diagnosis: device-only prefill time, see _pf_dummy)
        _pfd_on = False
        if _pfd and PREFILL_LOG:
            self._pfd_n = getattr(self, "_pfd_n", 0) + 1
            _pfd_on = self._pfd_n % 2 == 0
            if _pfd_on:
                self._pf_block_patch()
                ttnn.synchronize_device(r.mesh)
                _pfd_t = self._pf_dummy(_pfd)
                self._pfb = []
        t0 = time.perf_counter()
        _pc0 = r.mesh.num_program_cache_entries()
        if SWR:
            if batched:
                raise RuntimeError("gpt-oss batched DFlash: DFLASH_SWR needs DFLASH_NO_BATCHED_PREFILL=1")
            self._swr.ctx = (getattr(self, "_swr_ctx", None) or {}).get(reqs[0][0])
        try:
            if (
                PFT
                and SWR
                and not batched
                and n_cached > 0
                and 0 in sel
                and not FEAT_CHECK
                and S_tok <= PFT_MAX
                and getattr(self, "_pft", None) is not None
                and (S_tok in self._pft or not self._traced())
            ):
                out = self._pft_call(tokens, page_table, last[0], n_cached, sel[0], kwargs.get("kv_cache"))
            else:
                out = super(GptOssDFlashForCausalLM, self).prefill_forward_single_user_text(
                    tokens, page_table, user_id, last_token_idx, *args, **kwargs
                )
        finally:
            for i in hooks:
                model.layers[i].capture_input = None
            if SWR and self._swr.ctx is not None:
                self._swr.release(self._swr.ctx)
                self._swr.ctx = None
        for s_, _L, _lo in specs:  # (DEFIDX: the prompt's lookup index, while the device runs the prefill)
            if s_ is not None and s_ in self._idx_pending:
                self._index_now(s_)
        if PREFILL_LOG:
            t1 = time.perf_counter()
            ttnn.synchronize_device(r.mesh)
            t2 = time.perf_counter()
            if _pfd_on:
                logger.info(f"DFLASH_PF_BLOCK {self._pfb}")
                self._pfb = None
                logger.info(f"DFLASH_PF_DUMMY tokens {tuple(tokens.shape)} cached {n_cached}: with {_pfd_t * 1e3:.1f} ms of "
                            f"device work queued ahead: host dispatch {(t1 - t0) * 1e3:.1f} ms, total {(t2 - t0) * 1e3:.1f} "
                            f"ms, device-only prefill ~{(t2 - t0) * 1e3 - _pfd_t * 1e3:.1f} ms")  # fmt: skip
        t_feat = t_ctx = 0.0
        _pc1 = r.mesh.num_program_cache_entries()
        for i, (slot, L, lo) in enumerate(specs):
            if batched:
                self._tap_range, self._tap_rows = (lo, L), self._tap_pieces[i]
            ta = time.perf_counter()
            if i in sel:
                feats = self._sel_features(i)
            else:
                feats = self._tap_features_device(bs, keep=FEAT_CHECK) if TAP_DEFER else None
            if FEAT_CHECK and feats is not None:
                ref = self._tap_features().to(torch.bfloat16).float()
                got = ttnn.to_torch(ttnn.get_device_tensors(feats)[0]).float()[0, 0]
                n = ref.shape[0]
                logger.info(f"DFLASH_FEAT_CHECK slot {slot} [{lo}, {L}): max diff {(got[:n] - ref).abs().max():.3g}, "
                            f"padding max {got[n:].abs().max() if got.shape[0] > n else 0:.3g}")  # fmt: skip
            if feats is None:
                if TAP_DEFER:
                    logger.warning(f"gpt-oss batched DFlash: the device taps do not cover positions [{lo}, {L}) "
                                   f"(slot {slot}); building the features on the host")  # fmt: skip
                feats = self._tap_features()
            tb = time.perf_counter()
            _pc2 = r.mesh.num_program_cache_entries()
            self._add_context(slot, L, lo, feats)
            _pc3 = r.mesh.num_program_cache_entries()
            if _pc3 != _pc0:
                logger.info(
                    f"DFLASH_PC tokens {tuple(tokens.shape)} cached {n_cached} L {L} lo {lo} sel {i in sel}: "
                    f"target +{_pc1 - _pc0}, features +{_pc2 - _pc1}, context +{_pc3 - _pc2}"
                )
            t_feat, t_ctx = t_feat + tb - ta, t_ctx + time.perf_counter() - tb
        for v in self._sel_idx.values():
            for x in v or ():
                x.deallocate(True)
        self._sel_idx, self._sel_users = {}, []
        if PREFILL_LOG:
            ttnn.synchronize_device(r.mesh)
            logger.info(f"gpt-oss batched DFlash: prefill forward {[L for _, L, _ in specs]}: host dispatch "
                        f"{(t1 - t0) * 1e3:.1f} ms, device tail {(t2 - t1) * 1e3:.1f} ms, features {t_feat * 1e3:.1f} ms, "
                        f"drafter context {(time.perf_counter() - tb) * 1e3 if specs else 0:.1f} ms (enqueue "
                        f"{t_ctx * 1e3:.1f})")  # fmt: skip
        return out

    def _pf_block_patch(self):
        """(diagnosis, DFLASH_PF_DUMMY) wrap the ttnn calls that can wait on the device; while self._pfb is a list, every
        call that takes > 2 ms is recorded with its caller (the prefill dispatched behind the dummy work: a blocking
        call waits for it)."""
        import sys

        if getattr(self, "_pfb_patched", False):
            return
        self._pfb_patched, self._pfb = True, None
        me = self

        def wrap(name):
            f = getattr(ttnn, name)

            def g(*a, **k):
                if me._pfb is None:
                    return f(*a, **k)
                t = time.perf_counter()
                out = f(*a, **k)
                dt = time.perf_counter() - t
                if dt > 0.002:
                    fr = sys._getframe(1)
                    where = []
                    for _ in range(3):
                        if fr is None:
                            break
                        where.append(f"{fr.f_code.co_filename.split('/')[-1]}:{fr.f_lineno}")
                        fr = fr.f_back
                    me._pfb.append((name, round(dt * 1e3, 1), "<".join(where)))
                return out

            setattr(ttnn, name, g)

        for name in (
            "to_torch",
            "from_torch",
            "copy_host_to_device_tensor",
            "to_device",
            "synchronize_device",
            "event_synchronize",
            "deallocate",
            "execute_trace",
        ):
            wrap(name)

    def _pf_dummy(self, n):
        """(diagnosis, DFLASH_PF_DUMMY=n) queue n 2048x2048 matmuls on the device and return their device time (measured
        once). The prefill dispatched right after runs with the device never waiting on the host, so total - this is
        the prefill's device-only time."""
        mesh = self._dflash.mesh
        if getattr(self, "_pfd_x", None) is None:
            self._pfd_x = ttnn.from_torch(
                torch.randn(1, 1, 2048, 2048),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            for _ in range(2):
                ttnn.synchronize_device(mesh)
                t = time.perf_counter()
                self._pf_dummy_run(n)
                ttnn.synchronize_device(mesh)
                self._pfd_t = time.perf_counter() - t
        t = time.perf_counter()
        self._pf_dummy_run(n)
        return self._pfd_t

    def _pf_dummy_run(self, n):
        y = self._pfd_x
        for _ in range(n):
            z = ttnn.matmul(y, self._pfd_x)
            if y is not self._pfd_x:
                y.deallocate(True)
            y = z
        if y is not self._pfd_x:
            y.deallocate(True)

    def _traced(self):
        return any(lane.traces is not None for lane in self._lanes.values())

    def _tap_hook(self, tap, L, t, rows_split, batched):
        if tap is not None:
            tap(L, t, rows_split)
        if self._sel_users:
            self._tap_sel(L, t, rows_split, batched)

    def _tap_sel(self, L, t, rows_split, batched):
        """SEL: rows first .. first + DRAFT_WINDOW + a block of each long prompt from target layer L's output t, gathered
        by index on each device (rows a device does not hold are zeroed by a mask), then combined across the devices
        (rows_split: all-gather + adds of fixed slices; a TP-sharded hidden: all-gather of the hidden) into
        [1, 1, R, hidden] BF16, added into the prompt's accumulator (a chunked prefill calls this once per chunk)."""
        hidden = self._dflash.capture.hidden
        mesh = self._dflash.mesh
        ndev = len(ttnn.get_device_tensors(t))
        R = DRAFT_WINDOW + int(self._dflash.draft.block_size) + DRING_EXTRA
        S_d, W = int(t.shape[-2]), int(t.shape[-1])
        if batched:  # (one call: device d holds positions d * S / TP onward of each prompt, stacked by prompt)
            off, S_l = 0, (self._sel_S // ndev if rows_split else self._sel_S)
        else:
            off, S_l = self._sel_off[L], S_d
            self._sel_off[L] = off + S_d * (ndev if rows_split else 1)
        pft = getattr(self, "_sel_pft", None)
        for key, b, first in self._sel_users:
            if pft is not None:  # (traced prefill: persistent index / mask per call shape, written before each run)
                combo = (b, rows_split, S_d, S_l, ndev, R, off - self._pft_cur[0])
                if combo not in pft["sel"]:
                    assert not self._pft_capturing, f"traced prefill: a tap shape {combo} not seen in the compile pass"
                    idx, msk = self._sel_host(first, off, b, S_l, ndev, rows_split, R)
                    pft["sel"][combo] = (
                        ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                        ttnn.from_torch(msk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                    )  # fmt: skip
                it, mt = pft["sel"][combo]
            else:
                it = mt = None
            ck = (key, off, rows_split, S_d)
            if it is None and ck not in self._sel_idx:
                g = torch.arange(first, first + R)
                idx = torch.zeros(ndev, R, dtype=torch.int32)
                msk = torch.zeros(ndev, 1, R, 1)
                for d in range(ndev):
                    j = g - (off + (d * S_l if rows_split else 0))
                    ok = (j >= 0) & (j < S_l)
                    idx[d] = torch.where(ok, b * S_l + j, b * S_l).int()
                    msk[d, 0, :, 0] = ok.float()
                self._sel_idx[ck] = None if not msk.any() else (
                    ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                    ttnn.from_torch(msk, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)),
                )  # fmt: skip
            if it is None:
                got = self._sel_idx[ck]
                if got is None:
                    continue
                it, mt = got
            e = ttnn.embedding(it, t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            e2 = ttnn.reshape(e, [1, 1, R, W])
            y = ttnn.multiply(e2, mt)
            e2.deallocate(True)
            e.deallocate(True)
            if rows_split:
                g = ttnn.all_gather(y, dim=2, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
                y.deallocate(True)
                y = ttnn.slice(g, [0, 0, 0, 0], [1, 1, R, W])
                for d in range(1, ndev):
                    p = ttnn.slice(g, [0, 0, d * R, 0], [1, 1, (d + 1) * R, W])
                    y2 = ttnn.add(y, p)
                    p.deallocate(True)
                    y.deallocate(True)
                    y = y2
                g.deallocate(True)
            elif W != hidden:
                g = ttnn.all_gather(y, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
                y.deallocate(True)
                y = g
            acc = self._sel_acc[key]
            if L in acc:
                s2 = ttnn.add(acc[L], y)
                acc[L].deallocate(True)
                y.deallocate(True)
                y = s2
            acc[L] = y

    @staticmethod
    def _sel_host(first, off, b, S_l, ndev, rows_split, R):
        g = torch.arange(first, first + R)
        idx = torch.zeros(ndev, R, dtype=torch.int32)
        msk = torch.zeros(ndev, 1, R, 1)
        for d in range(ndev):
            j = g - (off + (d * S_l if rows_split else 0))
            ok = (j >= 0) & (j < S_l)
            idx[d] = torch.where(ok, b * S_l + j, b * S_l).int()
            msk[d, 0, :, 0] = ok.float()
        return idx, msk

    # -- traced resumed prefill (DFLASH_PF_TRACE) ---------------------------------------------------------------------
    def _pft_write(self, st, tokens, page_table, last_abs, n_cached, first):
        """Write one resumed prefill's inputs into bucket st's persistent device tensors (host -> device copies)."""
        m, mesh, S, bs, W = self.model[0], self._dflash.mesh, st["S"], self._swr.bs, st["W"]
        rep_ = ttnn.ReplicateTensorToMesh(mesh)

        def put(t, dev, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mapper=rep_):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper), dev)

        tok = tokens.reshape(1, -1)[:, :S].to(torch.int32)
        put(tok.reshape(1, 1, 1, S), st["tok"], ttnn.uint32)
        need = -(-(S + n_cached) // bs)
        pt = torch.full((1, W), -1, dtype=torch.int32)
        w = min(int(page_table.shape[-1]), need, W)
        pt[0, :w] = page_table.reshape(1, -1)[0, :w].to(torch.int32)
        put(pt, st["pt"], ttnn.int32)
        s0b = n_cached // bs
        put(pt[:, s0b : s0b + S // bs].contiguous(), st["cpt"], ttnn.int32)
        top = m.rope_setup.cos_matrix_prefill.shape[2]
        put(
            torch.clamp(torch.arange(n_cached, n_cached + S, dtype=torch.int32), max=top - 1)[None],
            st["idx"],
            ttnn.uint32,
        )
        put(torch.tensor([n_cached], dtype=torch.int32), st["start"], ttnn.int32)
        for k, t in self._swr.host_tables(self._swr.ctx, n_cached, S, W).items():
            put(t.reshape(1, -1), st["swr"][k], ttnn.int32)
        self._pft_cur = (n_cached,)
        for (b, rows_split, S_d, S_l, ndev, R, doff), (it, mt) in st["sel"].items():
            idx, msk = self._sel_host(first, n_cached + doff, b, S_l, ndev, rows_split, R)
            sh = ttnn.ShardTensorToMesh(mesh, dim=0)
            put(idx, it, ttnn.uint32, mapper=sh)
            put(msk, mt, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mapper=sh)
        m.set_prefill_trace_last_token(int(last_abs) - n_cached)
        m._trace_tile_select(S, 1)

    def _pft_alloc(self, S):
        """Bucket S's persistent inputs (allocated in the warmup, before any trace is recorded)."""
        m, mesh, bs = self.model[0], self._dflash.mesh, self._swr.bs
        W = int(os.environ.get("DFLASH_APC_PT_BLOCKS", "2048"))
        rep_ = ttnn.ReplicateTensorToMesh(mesh)

        def dev(shape, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
            return ttnn.from_torch(torch.zeros(shape, dtype=torch.float32 if dtype == ttnn.bfloat16 else torch.int32),
                                   dtype=dtype, layout=layout, device=mesh, mesh_mapper=rep_)  # fmt: skip

        nb = -(-S // bs)
        if getattr(self, "_pft_rg", None) is None:
            self._pft_rg = tuple(
                ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for t in (m.rope_setup.cos_matrix_prefill, m.rope_setup.sin_matrix_prefill)
            )
        st = dict(S=S, W=W, tid=None, out=None, acc=None, sel={},
                  tok=dev((1, 1, 1, S), ttnn.uint32), pt=dev((1, W), ttnn.int32), cpt=dev((1, S // bs), ttnn.int32),
                  idx=dev((1, S), ttnn.uint32), start=dev((1,), ttnn.int32),
                  swr=dict(fill1=dev((1, nb), ttnn.int32), sdpa=dev((1, W), ttnn.int32), fill2=dev((1, nb), ttnn.int32),
                           fill3=dev((1, nb), ttnn.int32)))  # fmt: skip
        st["swr"]["pt"] = st["pt"]
        return st

    def _pft_forward(self, st, kv_cache):
        """The resumed prefill on bucket st's persistent inputs: no host writes, so it can be recorded."""
        m = self.model[0]
        self._swr.pft = st["swr"]
        self._sel_pft = st
        m._pft_in = dict(idx=st["idx"], start=st["start"], rg=self._pft_rg)
        m._trace_tile_seq = st["S"]
        try:
            x = m.transform_and_embed_prefill_inputs_device(st["tok"], None, None)[0]
            return m.ttnn_prefill_forward(x, user_id=0, page_table=st["pt"], chunk_page_table=st["cpt"],
                                          chunk_start_idx=max(1, self._pft_cur[0]), get_last_token=-1,
                                          kv_cache=kv_cache, batch_size=1)  # fmt: skip
        finally:
            self._swr.pft = None
            self._sel_pft = None
            m._pft_in = None

    def _pft_call(self, tokens, page_table, last_abs, n_cached, first, kv_cache):
        """A resumed prefill of a traced bucket: replay (or, in the warmup, compile it and keep its inputs for the
        recording). Returns the logits tile; the gathered drafter window is in self._sel_acc[0]."""
        S = int(tokens.shape[-1])
        st = self._pft.get(S)
        if st is None:
            st = self._pft[S] = self._pft_alloc(S)
        self._pft_write(st, tokens, page_table, last_abs, n_cached, first)
        self._pft_on = True
        if st["tid"] is not None:
            ttnn.execute_trace(self._dflash.mesh, st["tid"], cq_id=0, blocking=False)
            self._sel_acc = {0: dict(st["acc"])}
            self._bstats["pft_replays"] = self._bstats.get("pft_replays", 0) + 1
            return st["out"]
        out = self._pft_forward(st, kv_cache)  # (the compile pass: eager)
        st["kv"] = kv_cache
        return out

    def _pft_record(self):
        """Record every compiled bucket's traced prefill (after the round traces, whose inputs exist by then)."""
        mesh = self._dflash.mesh
        for S, st in sorted(self._pft.items()):
            if st["tid"] is not None or st.get("kv") is None:
                continue
            n0 = mesh.num_program_cache_entries()
            self._sel_users = [(0, 0, 0)]
            self._sel_acc, self._sel_S = {0: {}}, S
            self._sel_off = dict.fromkeys(self._tap_layers, self._pft_cur[0] if hasattr(self, "_pft_cur") else 256)
            self._pft_cur = (self._sel_off[self._tap_layers[0]],)
            r = self._dflash
            hooks = {
                i: (lambda t, rows_split=False, L=i - 1: self._tap_hook(None, L, t, rows_split, False))
                for i in self._dflash_hooks
            }
            for i, h in hooks.items():
                r.model.layers[i].capture_input = h
            self._pft_capturing = True
            try:
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                out = self._pft_forward(st, st["kv"])
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
            finally:
                self._pft_capturing = False
                for i in hooks:
                    r.model.layers[i].capture_input = None
            st["tid"], st["out"], st["acc"] = tid, out, dict(self._sel_acc.get(0, {}))
            self._sel_acc, self._sel_users = {}, []
            assert mesh.num_program_cache_entries() == n0, f"traced prefill {S}: the recording compiled programs"
            logger.info(
                f"gpt-oss batched DFlash: resumed prefill of suffix bucket {S} traced "
                f"({len(st['sel'])} tap shapes, {len(st['acc'])} tap layers)"
            )

    def _sel_features(self, key):
        """[1, 1, R, len(layers) * hidden] BF16 of prompt `key`'s gathered window (SEL); None if a layer was missed."""
        acc = self._sel_acc.pop(key, {})
        if any(L not in acc for L in self._tap_layers):
            for x in acc.values():
                x.deallocate(True)
            return None
        parts = [acc[L] for L in self._tap_layers]
        if getattr(self, "_pft_on", False):  # (a traced prefill's outputs: the trace owns them)
            self._pft_on = False
            return ttnn.concat(parts, dim=-1) if len(parts) > 1 else ttnn.clone(parts[0])
        f = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=-1)
        if len(parts) > 1:
            for x in parts:
                x.deallocate(True)
        return f

    def _tap_multi(self, L, t, rows_split=False):
        """Target layer L's output in a batched prefill forward: each prompt's rows within its [lo, hi) positions, on
        the host (per prompt: dflash/vllm.py _tap on its rows). rows_split: device d holds positions d * S / TP onward
        of every prompt, stacked by device row ([B * S / TP] rows); else every device holds all B * S rows."""
        hidden = self._dflash.capture.hidden
        ndev = len(ttnn.get_device_tensors(t))
        for key, b, lo, hi, S in self._tap_users:
            pieces = self._tap_pieces[key].setdefault(L, [])
            if rows_split:
                S_l = S // ndev
                base = b * S_l
                ranges = {d: (max(lo - d * S_l, 0), min(hi - d * S_l, S_l)) for d in range(ndev)}
            else:
                S_l, base = S, b * S
                ranges = dict.fromkeys(range(ndev), (max(lo, 0), min(hi, S)))
            ranges = {d: x for d, x in ranges.items() if x[0] < x[1]}
            if not ranges:
                continue
            a32 = (min(a for a, _ in ranges.values()) // 32) * 32
            b32 = min(-(-max(e for _, e in ranges.values()) // 32) * 32, S_l)
            if TAP_DEFER:  # (gathered on the device; the features are built there too)
                pieces.extend(
                    _gather_tap(
                        t,
                        ranges,
                        a32,
                        b32,
                        rows_split,
                        hidden,
                        (lambda d, S_l=S_l: d * S_l) if rows_split else (lambda d: 0),
                        row_off=base,
                    )
                )
                continue
            whole = (base + a32, base + b32) == (0, t.shape[2])
            part = t if whole else ttnn.slice(t, [0, 0, base + a32, 0], [1, 1, base + b32, t.shape[-1]],
                                              memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            host = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(part)]
            if not whole:
                part.deallocate(True)
            if rows_split:
                for d, (x, y) in ranges.items():
                    pieces.append((d * S_l + x, host[d][0, 0, x - a32 : y - a32].float()))
            else:
                h = torch.cat(host, dim=-1) if t.shape[-1] != hidden else host[0]
                x, y = next(iter(ranges.values()))
                pieces.append((x, h[0, 0, x - a32 : y - a32].float()))

    def _add_context(self, slot, L, lo, feats):
        """The drafter's prompt context of the request at `slot` from its target features of positions [lo, L)."""
        r = self._dflash
        if isinstance(feats, torch.Tensor):  # (host-built: padded to whole blocks and uploaded)
            bs = int(r.draft.block_size)
            rows = -(-feats.shape[0] // bs) * bs
            f = torch.zeros(1, 1, rows, feats.shape[1])
            f[0, 0, : feats.shape[0]] = feats
            dev = ttnn.from_torch(f, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=r.mesh,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
        else:
            dev = feats
        skip_ = DRING and slot is not None and self._dring_res.get(slot) == lo
        r.draft.add_prompt_context(dev, user=self._spare if slot is None else self._phys[slot], n=L, start=lo,
                                   skip=skip_, extra=DRING_EXTRA)  # fmt: skip
        if DRING_PF and slot is not None:  # (the first position whose drafter context the ring now holds)
            bs_ = int(r.draft.block_size)
            self._dring_eff[slot] = (
                (lo - DRAFT_WINDOW - bs_) if skip_ else max(0, (L - DRAFT_WINDOW - DRING_EXTRA) // bs_ * bs_)
            )
        if skip_:
            del self._dring_res[slot]
        dev.deallocate(True)

    # -- decode / verify ---------------------------------------------------------------------------------------------
    def _note_step(self, kwargs, rows):
        remap = kwargs.get("slot_remap")
        if remap is not None:
            # row i now holds the state of slot remap[i]: the drafter caches and proposals follow
            remap = [int(x) for x in torch.as_tensor(remap).reshape(-1).tolist()][:USERS]
            if sorted(remap) != list(range(len(remap))):
                raise RuntimeError(f"gpt-oss batched DFlash: slot_remap {remap} is not a permutation of its rows")
            if remap != list(range(len(remap))):
                self._phys = [self._phys[s] for s in remap] + self._phys[len(remap) :]
                self._props = [self._props[s] for s in remap] + self._props[len(remap) :]
                self._withheld = [self._withheld[s] for s in remap] + self._withheld[len(remap) :]
                self._hist = [self._hist[s] for s in remap] + self._hist[len(remap) :]
                self._lidx = [self._lidx[s] for s in remap] + self._lidx[len(remap) :]
                for name in ("_plen", "_dema", "_lema", "_lskip", "_rq", "_post", "_pe"):
                    v = getattr(self, name)
                    setattr(self, name, [v[s] for s in remap] + v[len(remap) :])
                inv = {o: i for i, o in enumerate(remap)}
                ah = self._ahead
                lane_ok_ = (
                    ah is not None
                    and not ah.get("b1")
                    and not ah.get("b2")
                    and os.environ.get("DFLASH_AHEAD_REMAP_LANE", "0") == "1"
                )
                if (
                    ah is not None
                    and (ah.get("b1") or lane_ok_)
                    and ah.get("chain") is None
                    and all(u in inv for u in ah["rows"])
                    and os.environ.get("DFLASH_AHEAD_REMAP", "1") == "1"
                ):
                    # (a round's result for a row depends only on that row's own inputs, and the remap moves no
                    # device data: rename its rows; a lane round's columns follow through its col map)
                    ah["rows"] = {inv[u]: v for u, v in ah["rows"].items()}
                    if "alloc" in ah:
                        ah["alloc"] = {inv[u]: v for u, v in ah["alloc"].items()}
                    if "subs" in ah:
                        ah["subs"] = [(inv[sb[0]],) + tuple(sb[1:]) for sb in ah["subs"]]
                    if ah.get("b2sub") is not None:  # (r1x B2_3)
                        b_ = ah["b2sub"]
                        b_["rows"] = {inv[u]: v for u, v in b_["rows"].items()}
                        b_["b2"] = [inv[u] for u in b_["b2"]]
                    if ah.get("col"):
                        ah["col"] = {inv[u]: v for u, v in ah["col"].items()}
                    for k_ in ("col2", "l2", "dl_lo", "dl_looks"):
                        if ah.get(k_):
                            ah[k_] = {inv[u]: v for u, v in ah[k_].items()}
                    if ah.get("looks"):
                        ah["looks"] = {inv[u]: v for u, v in ah["looks"].items() if u in inv}
                    if ah.get("fold"):
                        ah["fold"] = {inv[u] for u in ah["fold"] if u in inv}
                    if ah.get("got"):
                        ah["got"] = {inv[u]: v for u, v in ah["got"].items() if u in inv}
                    if lane_ok_:
                        self._bstats["ahead_remapped_lane"] = self._bstats.get("ahead_remapped_lane", 0) + 1
                        ah["remapped"] = True
                    if self._b1_dev is not None and self._b1_dev[0] in inv:
                        self._b1_dev = (inv[self._b1_dev[0]],) + tuple(self._b1_dev[1:])
                    self._fresh = {inv.get(u, u) for u in self._fresh}
                    self._bstats["ahead_remapped"] = self._bstats.get("ahead_remapped", 0) + 1
                else:
                    self._stale = True  # (a round queued ahead used the old rows)
        pt = kwargs.get("page_table")
        if pt is not None:
            n = min(pt.shape[-1], self._dflash_pt_width)
            self._pt.zero_()
            self._pt[: min(rows, USERS), :n] = pt[: min(rows, USERS), :n].int()

    def decode_forward(self, *args, page_tables_per_layer=None, **kwargs):
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid = kwargs.pop("num_valid_drafts", None)
        kwargs.pop("accepted_counts", None)
        kwargs.pop("draft_token_ids", None)
        if self._dflash is None:
            return GptOssForCausalLM.decode_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

        t0 = time.perf_counter()
        s = self._bstats
        if os.environ.get("DFLASH_STALL", "0") == "1":
            ps = getattr(self, "_pstep", None)
            if ps is not None and 0.010 < t0 - ps[0] < 2.0:
                logger.info(
                    f"DFLASH_STALL {(t0 - ps[0]) * 1e3:.1f} ms since the previous step start; that step: "
                    f"decode {ps[1] * 1e3:.1f} ms, propose {(self._t_last or t0) - ps[2]:.4f} s after decode start, "
                    f"between calls {(t0 - (self._t_last or t0)) * 1e3:.1f} ms, prefills {s['prefills']}, flags {ps[3]}"
                )
            self._pstep = [t0, 0.0, t0, None]
        self._gap(t0)
        s["steps"] += 1
        if s["steps"] % 500 == 0:
            n = 500
            logger.info(
                f"gpt-oss batched DFlash: last {n} steps: decode {s['t_decode'] / n * 1e3:.2f} ms, propose "
                f"{s['t_propose'] / n * 1e3:.2f} ms (device wait {s['t_wait'] / n * 1e3:.2f}); rounds {s['rounds']} "
                f"(bootstrap {s['bootstrap_rounds']}, ahead used {s['ahead_used']} (partly {s.get('ahead_partial', 0)}), "
                f"dropped {s['ahead_dropped']}), "
                f"{s['tokens']} tokens committed via proposals, {s['partial_rows']} partial rows, rounds per lane "
                f"{dict(sorted(s.get('lane_rounds', {}).items()))}; host between calls {s['t_gap'] / n * 1e3:.2f} ms "
                f"per step, {s['prefills']} prefill calls {s['t_prefill']:.2f} s; lookup rounds {self._lstat['lr']} "
                f"({self._lstat['la'] / max(1, self._lstat['lr']):.2f} tokens/round), drafter rounds {self._lstat['dr']} "
                f"({self._lstat['da'] / max(1, self._lstat['dr']):.2f}) {self._lstat} chain used {s.get('chain_used', 0)} "
                f"dropped {s.get('chain_dropped', 0)}; lane early launched {s.get('early_launched', 0)} used "
                f"{s.get('early_used', 0)} dropped {s.get('early_dropped', 0)} skip_look {s.get('early_skip_look', 0)} "
                f"look_block {s.get('early_look_block', 0)} inskip {s.get('inskip', 0)} "
                f"inskip_chk {s.get('inskip_chk', 0)} inskip_bad {s.get('inskip_bad', 0)}"
            )
            if RT:
                logger.info(
                    f"DFLASH_RT last {n} steps per step: gap {s['t_gap'] / n * 1e3:.2f} decode {s['t_decode'] / n * 1e3:.2f} "
                    f"propose {s['t_propose'] / n * 1e3:.2f} wait {s['t_wait'] / n * 1e3:.2f} launch "
                    f"{s.get('t_launch', 0.0) / n * 1e3:.2f} ms; device idle collect->enqueue "
                    f"{s.get('t_idle', 0.0) / n * 1e3:.2f} ms/step ({s.get('n_idle', 0)} rounds); sync rounds "
                    f"{s.get('sync_rounds', 0)} shift rows {s.get('shift_rows', 0)} fold rows {s.get('fold_rows', 0)} "
                    f"fold used {s.get('fold_used', 0)} rounds {s['rounds']} relsnap {s.get('relsnap', 0)} prefill "
                    f"{s['t_prefill']:.2f} s; lane launches {s.get('n_lane', 0)} ms total: lookups+order "
                    f"{s.get('t_l_look', 0.0) * 1e3:.1f} tables {s.get('t_l_tab', 0.0) * 1e3:.1f} inputs "
                    f"{s.get('t_l_inp', 0.0) * 1e3:.1f} look upload {s.get('t_l_slook', 0.0) * 1e3:.1f} enqueue "
                    f"{s.get('t_l_enq', 0.0) * 1e3:.1f}"
                )
                for key in (
                    "t_launch",
                    "t_idle",
                    "n_idle",
                    "sync_rounds",
                    "shift_rows",
                    "fold_rows",
                    "fold_used",
                    "t_l_look",
                    "t_l_tab",
                    "t_l_inp",
                    "t_l_slook",
                    "t_l_enq",
                    "n_lane",
                ):
                    s[key] = 0
                s["rounds"] = 0
            for key in ("t_decode", "t_propose", "t_wait", "t_gap", "t_prefill"):
                s[key] = 0.0
            s["prefills"] = 0
        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        live = [u for u in self._live_rows(start_pos, rows) if u < USERS]
        if SAMPLE:
            self._samp_update(kwargs.get("sampling_params"), live)
        self._note_step(kwargs, rows)
        width = KQ + 1
        valid = num_valid.reshape(-1).tolist() if num_valid is not None else [0] * rows
        answers = {}
        need = {}
        for u in live:
            block = self._row(tokens, rows, u)
            pos = self._row(start_pos, rows, u)[0]
            pe_ = self._pe[u]
            if pe_ is not None and pe_[1] is None:
                pe_[1] = pe_[5] = time.perf_counter()
                if int(block[0]) in (200002, 200012):
                    pe_[2], pe_[3] = pe_[1], int(pos)
            if LOOKUP and self._hist[u] is not None and len(self._hist[u]) >= pos:
                self._hist_set(
                    u, pos, [block[0]]
                )  # (the step input token: the first one after prefill is in no commit)
            n = int(valid[u]) if spec_mode is not None and u < len(valid) else 0
            p = self._props[u]
            ok = p is not None and not p.consumed and p.anchor_token == block[0] and p.anchor_position == pos
            if n > 0 and not (ok and block[1 : 1 + n] == p.drafts[:n]):
                raise RuntimeError(
                    f"gpt-oss batched DFlash: row {u}'s verify block {block[: 1 + n]} at {pos} does not match its "
                    f"proposal {None if p is None else (p.anchor_token, p.anchor_position, p.drafts)}"
                )
            if ok:
                answers[u] = p
                if n > 0:
                    self._withheld[u] = False
                elif getattr(p, "offered", 0) > 0:
                    self._withheld[u] = True
            else:
                need[u] = (block[0], pos)
        self._plain_step = False
        sampling_ = kwargs.get("sampling_params")
        plain_ = sorted(u for u in live if self._round_reject(sampling_, u, kwargs) is not None)
        unalloc_ = sorted(u for u, (_, pos_) in need.items() if self._allocated_drafts(u, int(pos_)) < 0)
        if plain_ or unalloc_:
            return self._plain_answer(
                args, kwargs, page_tables_per_layer, spec_mode, valid, live, answers, plain_, unalloc_, t0
            )
        ah_ = self._ahead
        if need and FOLD and ah_ is not None and ah_.get("fold") and not self._stale:
            # (lv FOLD) rows that offered no drafts last step and joined the queued round: their answer is in it
            fr_ = [
                u for u, rp in need.items() if u in ah_["fold"] and u not in self._fresh and ah_["rows"].get(u) == rp
            ]
            if fr_:
                if ah_.get("got") is None:
                    ah_["got"] = self._collect(ah_)
                for u in fr_:
                    p_ = ah_["got"][u]
                    answers[u] = p_
                    self._props[u] = p_
                    del need[u]
                self._bstats["fold_used"] = self._bstats.get("fold_used", 0) + len(fr_)
        if need:  # rows without a proposal (first step after prefill): a round with only them live
            self._bstats["bootstrap_rounds"] += 1
            if RT:
                self._bstats["sync_rounds"] = self._bstats.get("sync_rounds", 0) + 1
            answers.update(self._round(need))
            if SHIFT:
                for u in need:
                    self._props[u] = answers[u]
                    self._bootp[u] = answers[u]
            if (
                os.environ.get("DFLASH_BOOT_AHEAD", "1") == "1"
                and self._ahead is None
                and len(need) == 1
                and len(live) == 1
            ):
                (u_,) = need
                wh_ = self._withheld[u_]
                self._withheld[u_] = True  # (this step commits only the target's first argmax)
                self._queue_next({u_: answers[u_]}, int(self.model_args[0].max_seq_len))
                self._withheld[u_] = wh_
                self._fresh.discard(u_)
                self._stale = False  # (queued after the slot remap of this step)
                self._bstats["boot_ahead"] = self._bstats.get("boot_ahead", 0) + 1
        if getattr(self, "_pstep", None) is not None:
            self._pstep[3] = dict(need=len(need), n=[int(valid[u]) for u in live], wh=[self._withheld[u] for u in live])
        for p in answers.values():
            p.consumed = True
        # the device sampler did not run: apply the step's sampling commands (slot remap, parameters, seeds) so a later
        # plain decode samples from current state (penalty histories come only with penalty rows, which run plain)
        self._prepare_sampling_state(kwargs, start_pos, rows)
        if spec_mode is None:
            out = torch.zeros(rows, dtype=torch.int32)
            for u, p in answers.items():
                out[u] = int(p.posterior[0])
        else:
            ids = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for u, p in answers.items():
                pp_ = p.posterior[:width]
                ids[u, : len(pp_)] = torch.tensor(pp_, dtype=torch.int32)
            out = VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)
        self._t_last = time.perf_counter()
        s["t_decode"] += self._t_last - t0
        if getattr(self, "_pstep", None) is not None:
            self._pstep[1] = self._t_last - t0
        return out

    def _round_reject(self, sampling, row, kwargs):
        """Why a round cannot answer this row (None: it can): GptOssDFlashForCausalLM._not_greedy; with DFLASH_SAMPLE
        the rounds draw temperature / top-k / top-p samples, so only a penalty, logprobs, a grammar or a host-sampled
        step rule the row out."""
        why = self._not_greedy(sampling, row, kwargs)
        if why is None or not (SAMPLE and why.startswith("temperature=")):
            return why
        for name, neutral in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)):
            v = float(self._value(getattr(sampling, name, None), row, neutral))
            if v != neutral:
                return f"{name}={v}"
        return None

    def _plain_answer(self, args, kwargs, page_tables_per_layer, spec_mode, valid, live, answers, plain, unalloc, t0):
        """A step with rows no round answers (plain: sampled rows, unalloc: rows without a proposal whose anchor has no
        KV block, where a bootstrap round would write the row into the null block) runs the plain decode for every row
        (one batched pass; it also runs the device sampler). A verify step's rows with drafts keep their proposals'
        argmaxes; the other rows get the plain decode of column 0. vLLM offers the next step no drafts (no round at the
        following propose)."""
        from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        drafted = [u for u in live if spec_mode is not None and u < len(valid) and int(valid[u]) > 0]
        if (unalloc and drafted) or set(plain) & set(drafted):
            raise RuntimeError(
                f"gpt-oss batched DFlash: rows {unalloc} have no KV block at their anchor / rows {plain} are not "
                f"served by rounds, and the step verifies drafts of rows {drafted}: the plain decode cannot verify them"
            )
        self._drop_ahead("plain")
        self._b1_dev = None
        self._plain_step = True
        for u in live:
            if u not in drafted:
                self._props[u] = None
        for u in drafted:
            answers[u].consumed = True
        if spec_mode is None:
            out = self._plain(args, kwargs, page_tables_per_layer)
        else:
            first = self._plain_first_column(args, kwargs, page_tables_per_layer, tokens, start_pos, rows)
            out = torch.full((rows, KQ + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for u in live:
                if u in drafted:
                    pp_ = answers[u].posterior[: KQ + 1]
                    out[u, : len(pp_)] = torch.tensor(pp_, dtype=torch.int32)
                else:
                    out[u, 0] = int(first[u])
            out = VerifyOutput(spec_mode="argmax_ids", argmax_ids=out, hidden=None)
        self._bstats["plain_steps"] = self._bstats.get("plain_steps", 0) + 1
        self._t_last = time.perf_counter()
        self._bstats["t_decode"] += self._t_last - t0
        return out

    # -- propose -----------------------------------------------------------------------------------------------------
    def propose_draft_tokens(self, num_drafts, committed, positions, counts, hidden=None):
        from vllm_tt_plugin.spec_decode import DraftOutput

        del hidden
        t0 = time.perf_counter()
        self._gap(t0)
        k = int(num_drafts)
        rows = int(committed.shape[0]) if committed.dim() > 1 else 1
        out = torch.zeros((rows, k), dtype=torch.int32)
        valid = torch.zeros(rows, dtype=torch.int32)
        max_len = int(self.model_args[0].max_seq_len)
        round_rows, offer = {}, {}
        for u in self._live_rows(positions, rows):
            if u >= USERS:
                continue
            block = self._row(committed, rows, u)
            c = max(1, min(int(counts.reshape(-1)[u]) if counts is not None else 1, len(block)))
            anchor = block[c - 1]
            pos = self._row(positions, rows, u)[c - 1]
            pe_ = self._pe[u]
            if pe_ is not None and pe_[1] is not None:
                p0_, t_ = int(self._row(positions, rows, u)[0]), time.perf_counter()
                if pe_[2] is None:
                    for i_, x_ in enumerate(block[:c]):
                        if int(x_) in (200002, 200012):
                            pe_[2], pe_[3] = t_, p0_ + i_
                            break
                pe_[4], pe_[5] = max(pe_[4], p0_ + c - 1), t_
            if LOOKUP and self._hist[u] is not None:
                p0 = self._row(positions, rows, u)[0]
                self._hist_set(u, p0, block[:c])
            self._bstats["tokens"] += c
            # (after a plain-decode step vLLM's next step offers no drafts either: no round)
            n = 0 if self._plain_step else min(k, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n < k:
                self._bstats["partial_rows"] += 1
            if n <= 0:
                self._props[u] = None
                continue
            round_rows[u], offer[u] = (anchor, pos), n
        ahead, self._ahead = self._ahead, None
        if not round_rows:
            self._ahead = ahead
            self._drop_ahead("norows")
            self._t_last = time.perf_counter()
            self._bstats["t_propose"] += self._t_last - t0
            return DraftOutput(draft_token_ids=out, num_valid=valid)
        # rows whose (token, position) the round queued after the previous proposal guessed right take its result
        # (each row's result depends only on its own inputs); the others (a different commit, a new or re-prefilled
        # request) get a round of their own, with only them live
        keep = set()
        if ahead is not None and not self._stale:
            keep = {u for u, rp in round_rows.items() if ahead["rows"].get(u) == rp and u not in self._fresh}
        fold = {}
        early = None
        learly = None
        if keep:
            got = ahead.get("got")
            if LANE_EARLY and got is None and keep == set(round_rows) and not SHIFT and not FOLD:
                learly = self._lane_early(ahead, keep)
            if (
                EARLY
                and got is None
                and ahead.get("b1")
                and not ahead.get("chain")
                and not ahead.get("fold")
                and keep == set(round_rows)
                and self._b1 is not None
                and self._b1.round_trace is not None
            ):
                early = dict(rows={}, alloc={}, subs=[])

                def cb_(u, p, early=early, max_len=max_len):
                    tok, pos = (p.posterior[0], p.anchor_position + 1) if self._withheld[u] else p.device_next()
                    if LOOKUP and self._hist[u] is not None:
                        k_ = 0 if self._withheld[u] else p.accepted()
                        self._hist_set(u, p.anchor_position, [p.anchor_token] + list(p.drafts[:k_]) + [tok])
                    n_ = min(K, self._allocated_drafts(u, pos), max_len - 1 - pos)
                    b2p_ = ahead.get("b2sub")
                    if EARLY_B2 and b2p_ is not None and u in b2p_["rows"]:
                        b2w = early.setdefault("b2w", {})
                        if n_ > 0:
                            b2w[u] = (tok, pos, n_)
                        early["b2n"] = early.get("b2n", 0) + 1
                        if early["b2n"] == len(b2p_["rows"]) and b2w:
                            res_ = self._launch({v: (t_, p_) for v, (t_, p_, _) in b2w.items()})
                            if res_.get("b2") is not None and not res_.get("b1"):
                                early["b2sub"] = res_
                                self._lstat["early_b2"] = self._lstat.get("early_b2", 0) + 1
                            else:
                                early["subs"].extend(res_["subs"])
                                self._lstat["early_b2split"] = self._lstat.get("early_b2split", 0) + 1
                            for v, (t_, p_, m_) in b2w.items():
                                early["rows"][v], early["alloc"][v] = (t_, p_), m_
                        return
                    if n_ <= 0:
                        return
                    early["subs"].append(self._launch_b1(u, tok, pos))
                    early["rows"][u], early["alloc"][u] = (tok, pos), n_

                got = self._collect(ahead, cb=cb_)
                self._bstats["early"] = self._bstats.get("early", 0) + 1
            elif got is None:
                got = self._collect(ahead)
            self._chain_pending = ahead.get("chain")
            props = {u: got[u] for u in keep}
            if os.environ.get("DFLASH_REMAP_CHECK", "0") == "1" and not ahead.get("b1") and not ahead.get("b2"):
                # (diagnosis: recompute the kept rows in a fresh round; compare the target argmaxes)
                ref_ = self._round({u: round_rows[u] for u in keep})
                kk_ = "rchk_remap" if ahead.get("remapped") else "rchk_plain"
                st_ = self._lstat.setdefault(
                    kk_, [0, 0, 0]
                )  # rows, rows whose posterior differs, rows whose drafts differ
                for u in keep:
                    st_[0] += 1
                    n_ = min(len(ref_[u].posterior), len(props[u].posterior))
                    if list(ref_[u].posterior[:n_]) != list(props[u].posterior[:n_]):
                        st_[1] += 1
                    if list(ref_[u].drafts) != list(props[u].drafts):
                        st_[2] += 1
                    self._ahead = None
            for u in keep:
                offer[u] = min(offer[u], ahead["alloc"][u])
            rest = {u: rp for u, rp in round_rows.items() if u not in keep}
            if rest and SHIFT:
                sh_ = self._shift_rows(rest, ahead, got)
                props.update(sh_)
                rest = {u: rp for u, rp in rest.items() if u not in sh_}
            if rest and FOLD:
                # (lv FOLD) no synchronous round: these rows offer no drafts this step and join the queued round
                fold = dict(rest)
                self._bstats["fold_rows"] = self._bstats.get("fold_rows", 0) + len(fold)
                rest = {}
            if rest:
                if RT:
                    self._bstats["sync_rounds"] = self._bstats.get("sync_rounds", 0) + 1
                props.update(self._round(rest))
                self._bstats["ahead_partial"] = self._bstats.get("ahead_partial", 0) + 1
            self._bstats["ahead_used"] += 1
        else:
            got = None
            if SHIFT and ahead is not None and not self._stale:
                got = ahead.get("got")
                if got is None:
                    got = self._collect(ahead)
            self._ahead = ahead
            self._drop_ahead(
                "stale" if self._stale else ("fresh" if any(u in self._fresh for u in round_rows) else "miss")
            )
            props = self._shift_rows(round_rows, ahead, got) if SHIFT else {}
            rest = {u: rp for u, rp in round_rows.items() if u not in props}
            if rest:
                if RT:
                    self._bstats["sync_rounds"] = self._bstats.get("sync_rounds", 0) + 1
                props.update(self._round(rest))
        self._stale = False
        self._fresh.clear()
        self._bootp = {}
        for u in fold:
            self._props[u] = None
        for u, p in props.items():
            self._props[u] = p
            offer[u] = min(offer[u], len(p.drafts))
            p.offered = offer[u]
            out[u, : offer[u]] = torch.tensor(p.drafts[: offer[u]], dtype=torch.int32)
            valid[u] = offer[u]
        if GAPT and getattr(self, "_gt", None) is not None:
            self._gt["qn"] = time.perf_counter()
        if early is not None:  # (already queued row by row inside the collect)
            self._chain_pending = None
            if early["subs"]:
                self._ahead = dict(
                    rows=early["rows"],
                    subs=early["subs"],
                    event=early["subs"][-1][2],
                    users=1,
                    b1=True,
                    t0=time.perf_counter(),
                    alloc=early["alloc"],
                )
                if early.get("b2sub") is not None:
                    self._ahead["b2sub"] = early["b2sub"]
            elif early.get("b2sub") is not None:
                self._ahead = early["b2sub"]
                self._ahead["alloc"] = {v: early["alloc"][v] for v in self._ahead["rows"]}
        elif learly is not None and self._early_finish(learly, ahead, props, max_len):
            pass
        else:
            if learly is not None:  # (queued on the device already: wait it out before the host's own round)
                self._ahead = learly
                self._drop_ahead("early")
                self._bstats["early_dropped"] = self._bstats.get("early_dropped", 0) + 1
            self._queue_next(props, max_len, extra={u: (fold[u], offer[u]) for u in fold} if fold else None)
        self._t_last = time.perf_counter()
        self._bstats["t_propose"] += self._t_last - t0
        return DraftOutput(draft_token_ids=out, num_valid=valid)

    def _shift_rows(self, rows, ahead, got):
        """(lv SHIFT) {row: RetainedProposal} for the rows whose (anchor, position) lies inside the accepted run of the
        latest round that wrote their positions: that round's drafts after it are verified (its posterior), and the
        round after it starts where that round's own next round would (no position it wrote is rewritten before)."""
        out = {}
        stale = self._stale and ahead is not None
        for u, (anchor, pos) in rows.items():
            srcs = []
            if u in self._fresh:
                if u in self._bootp:  # (this step's bootstrap round: after the prefill, the latest round for the row)
                    srcs.append(self._bootp[u])
            elif not stale:
                ar = ahead["rows"].get(u) if ahead is not None else None
                if ar is not None and got is not None and u in got:
                    srcs.append(got[u])  # (the queued round: the latest writer of the row's positions)
                p0 = self._props[u]
                if p0 is not None and (ar is None or int(ar[1]) >= int(p0.device_next()[1])):
                    srcs.append(p0)  # (the queued round, if any, wrote only past this one's next start)
            for src in srcs:
                c = int(pos) - int(src.anchor_position)
                if c < 1 or c > len(src.drafts):
                    continue
                if any(src.drafts[i] != src.posterior[i] for i in range(c)) or int(src.posterior[c - 1]) != int(anchor):
                    continue
                out[u] = RetainedProposal(int(anchor), int(pos), list(src.drafts[c:]), list(src.posterior[c:]))
                break
        if out:
            self._bstats["shift_rows"] = self._bstats.get("shift_rows", 0) + len(out)
        return out

    def _gap(self, t):
        if self._t_last is not None:
            self._bstats["t_gap"] += t - self._t_last

    def _lane_early(self, ahead, keep):
        """(LANE_EARLY) Wait for `ahead` (a lane round, the latest queued) and queue the round after it from the inputs
        its acceptance wrote on the device, for the rows `keep` (every live row), without lookup drafts. None when it
        cannot."""
        s = self._bstats
        if (
            ahead.get("b1")
            or ahead.get("b2")
            or ahead.get("kcap") is None
            or ahead is not self._last_launch
            or ahead.get("col2")
            or ahead.get("chain") is not None
            or ahead.get("fold")
            or ahead.get("pf") != self._pf_n
        ):
            return None
        if ahead.get("looks"):  # (the host's way keeps the lookup drafts going)
            s["early_skip_look"] = s.get("early_skip_look", 0) + 1
            return None
        if self._le_block:
            self._le_block = False
            s["early_skip_look"] = s.get("early_skip_look", 0) + 1
            return None
        if self._stale or self._fresh or any(self._withheld[u] for u in keep):
            return None
        U = ahead["users"]
        r = self._lanes.get(U)
        if r is None or r.traces is None or ahead.get("block", K + 1) != r.block:
            return None
        col = ahead.get("col") or {u: u for u in ahead["rows"]}
        if set(col) != set(keep) or len(set(col.values())) != len(col) or max(col.values()) >= U:
            return None
        order = [None] * U
        for u, j in col.items():
            order[j] = u
        live = [x is not None for x in order]
        order = [x if x is not None else 0 for x in order]
        t = time.perf_counter()
        if ahead["event"] is not None:
            ttnn.event_synchronize(ahead["event"])
        s["t_wait"] += time.perf_counter() - t
        kcap = self._upload_tables(live, r, order)
        if kcap is None:
            return None
        self._b2_dev = None  # (as _launch_impl: any other launch invalidates the two-user round's device inputs)
        r.set_look(None)
        dl_ = (
            self._dlh.early(ahead)
            if self._dlh is not None and getattr(r.lane, "dl", None) is not None and ahead.get("dl")
            else None
        )  # (DFLASH_DEV_LOOK: the early round looks up on the device too)
        self._lseq = getattr(self, "_lseq", 0) + 1  # (DFLASH_INSKIP: lane rounds enqueued)
        host, event = r._enqueue_round()
        s["rounds"] += 1
        s.setdefault("lane_rounds", {}).setdefault(U, 0)
        s["lane_rounds"][U] += 1
        s["early_launched"] = s.get("early_launched", 0) + 1
        pending = dict(
            rows=None,
            host=host,
            event=event,
            users=U,
            looks={},
            col=dict(col),
            t_enq=time.perf_counter(),
            block=r.block,
            col2={},
            l2={},
            kcap=kcap,
            pf=self._pf_n,
            early=True,
            lseq=self._lseq,
        )
        if dl_ is not None:
            pending.update(dl=True, dl_lo=dl_[0], dl_seq=dl_[1])
        self._last_launch = pending
        return pending

    def _early_finish(self, early, ahead, props, max_len):
        """(LANE_EARLY) Make the early round the round queued ahead if each row's next (token, position) the host
        derives (as _queue_next would) equals the device's (accepted drafts capped at the row's KV cap of `ahead`) and
        every next anchor is allocated."""
        rows = set(early["col"])
        if set(props) != rows:
            return False
        col, kc = early["col"], ahead["kcap"]
        nxt, alloc = {}, {}
        for u in sorted(rows):
            p = props[u]
            if self._withheld[u]:
                return False
            k = p.accepted()
            if k != min(k, kc[col[u]] - int(p.anchor_position)):
                return False
            tok, pos = p.device_next()
            if LOOKUP and self._hist[u] is not None:
                self._hist_set(u, p.anchor_position, [p.anchor_token] + list(p.drafts[:k]) + [tok])
            n = min(KQ, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n <= 0:
                return False
            nxt[u], alloc[u] = (tok, pos), n
        early["rows"], early["alloc"] = nxt, alloc
        self._ahead = early
        s = self._bstats
        s["early_used"] = s.get("early_used", 0) + 1
        r = self._lanes[early["users"]]
        if (
            LOOKUP
            and LANE_LOOK
            and (r.block == K + 1 or (LANE4_LOOK and r.block > 1))
            and getattr(r.lane, "dl", None) is None
        ):  # (DFLASH_DEV_LOOK: the device looks up for the early round)
            # (would the host's round have had lookup drafts? then the next round goes the host's way; the probe
            # leaves the lookup gate's state as it was)
            for u, (tok, pos) in nxt.items():
                if self._hist[u] is None:
                    continue
                sk_, lkd_ = self._lskip[u], dict(getattr(self, "_lkd", None) or {})
                sh_, src_ = getattr(self, "_shadow", None), getattr(self, "_lsrc", 0)
                c = self._lookup(u, int(tok), int(pos))
                self._lskip[u], self._lkd, self._shadow, self._lsrc = sk_, lkd_, sh_, src_
                if c is not None:
                    self._le_block = True
                    s["early_look_block"] = s.get("early_look_block", 0) + 1
                    break
        return True

    def _queue_next(self, props, max_len, extra=None):
        """Queue the round after this one now, from each row's next (token, position) if the host accepts what the
        device's greedy walk accepts, so the device runs it while the host finishes this step. Skipped when a row's
        next anchor has no KV block yet."""
        nxt, alloc = {}, {}
        chain, self._chain_pending = getattr(self, "_chain_pending", None), None
        for u, p in props.items():
            # (a withheld row commits only the target's first argmax)
            tok, pos = (p.posterior[0], p.anchor_position + 1) if self._withheld[u] else p.device_next()
            if LOOKUP and self._hist[u] is not None:
                k = 0 if self._withheld[u] else p.accepted()
                self._hist_set(u, p.anchor_position, [p.anchor_token] + list(p.drafts[:k]) + [tok])
            n = min(KQ, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n <= 0:
                if chain is not None:
                    ttnn.event_synchronize(chain["event"])
                    self._bstats["chain_dropped"] = self._bstats.get("chain_dropped", 0) + 1
                return
            nxt[u], alloc[u] = (tok, pos), n
        for u, (rp, n) in (extra or {}).items():  # (lv FOLD) rows that join from their current (anchor, position)
            nxt[u], alloc[u] = rp, n
        if chain is not None and len(nxt) == 1 and chain["u"] in nxt and not self._withheld[chain["u"]]:
            # (the chained round started from the queued round's device-written next inputs: exactly nxt)
            u = chain["u"]
            pending = dict(rows=dict(nxt), subs=[(u, chain["host"], chain["event"], chain["seq"], False)],
                           event=chain["event"], users=1, b1=True)  # fmt: skip
            self._bstats["chain_used"] = self._bstats.get("chain_used", 0) + 1
        else:
            if chain is not None:
                ttnn.event_synchronize(chain["event"])
                self._bstats["chain_dropped"] = self._bstats.get("chain_dropped", 0) + 1
            if GAPT and getattr(self, "_gt", None) is not None:
                self._gt["launch"] = time.perf_counter()
            pending = self._launch(nxt)
        pending["alloc"] = alloc
        if extra:
            pending["fold"] = set(extra)
        if (
            CHAIN
            and B1_DEVIN
            and pending.get("b1")
            and len(nxt) == 1
            and self._b1.round_trace is not None
            and not any(sb[4] for sb in pending["subs"])
        ):  # (after a lookup round the next may be a lookup too)
            ((u, (tok, pos)),) = nxt.items()
            if not self._withheld[u] and pos + 2 * K + 2 < max_len and self._allocated_drafts(u, pos + K + 1) >= K:
                pending["chain"] = self._launch_b1_chain(u)
        self._ahead = pending

    def _swr_copy(self, src, dst):
        """(lv RELSNAP) copy the sliding layers' K / V blocks src (2 block ids) to dst (2 block ids), on device."""
        m = self.model[0]
        mesh = self._dflash.mesh
        pt = ttnn.from_torch(torch.tensor([list(dst)], dtype=torch.int32), dtype=ttnn.int32, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        for i, layer in enumerate(m.layers):
            if not layer.self_attn.config.sliding_window:
                continue
            for cache in self._lv_kv[i][:2]:
                sh = list(cache.shape)
                parts = [ttnn.slice(cache, [b, 0, 0, 0], [b + 1, sh[1], sh[2], sh[3]]) for b in src]
                x = ttnn.concat(parts, dim=2)
                for t in parts:
                    t.deallocate(True)
                ttnn.experimental.paged_fill_cache(cache, x, pt, batch_idx=0)
                x.deallocate(True)
        pt.deallocate(True)

    def _dring_copy(self, src, dst):
        """(lv DRING) copy drafter cache blocks src -> dst (lists of physical block ids, same length), every layer's
        K and V, on device."""
        mesh = self._dflash.mesh
        pt = ttnn.from_torch(torch.tensor([list(dst)], dtype=torch.int32), dtype=ttnn.int32, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        for kc, vc in self._dflash.draft.caches:
            for cache in (kc, vc):
                sh = list(cache.shape)
                parts = [ttnn.slice(cache, [b, 0, 0, 0], [b + 1, sh[1], sh[2], sh[3]]) for b in src]
                x = ttnn.concat(parts, dim=2)
                for t in parts:
                    t.deallocate(True)
                ttnn.experimental.paged_fill_cache(cache, x, pt, batch_idx=0)
                x.deallocate(True)
        pt.deallocate(True)

    def _dring_blocks(self, x):
        """Logical drafter blocks of the window before position x (x - window - a block .. x)."""
        bs = int(self._dflash.draft.block_size)
        return list(range((x - DRAFT_WINDOW - bs) // bs, x // bs))

    def _dring_snap(self, slot, x, k):
        if k in self._dring:
            self._dring.move_to_end(k)
            self._dring_stats["dup"] += 1
            return
        if not self._dring_free:
            _, j_ = self._dring.popitem(last=False)
            self._dring_free.append(j_)
            self._dring_stats["evict"] += 1
        j = self._dring_free.pop()
        p, base = self._phys[slot], USERS + 1 + j
        lbs = self._dring_blocks(x)
        self._dring_copy([p * RING + b % RING for b in lbs], [base * RING + b % RING for b in lbs])
        self._dring[k] = j
        self._dring_stats["made"] += 1

    def _dring_restore(self, slot, x, k):
        j = self._dring[k]
        self._dring.move_to_end(k)
        p, base = self._phys[slot], USERS + 1 + j
        lbs = self._dring_blocks(x)
        self._dring_copy([base * RING + b % RING for b in lbs], [p * RING + b % RING for b in lbs])
        self._dring_stats["restored"] += 1

    def _relsnap(self, slot):
        """(lv RELSNAP) the window before the last SNAP-aligned position x of the request's tokens (hist: prompt +
        output; positions below len - 2 hold KV of exactly those tokens) from its ring into the snapshot pool, keyed by
        the hash of hist[:x], so the next turn (whose prompt starts with them) resumes at x, not at this prompt's end.
        """
        h = self._hist[slot]
        sw = self._swr
        if h is None:
            return
        # (DRING: a few positions further back, so the drafter's context of every position before x is written)
        x = (len(h) - (2 + 2 * (K + 1) if DRING else 2)) // SWR_SNAP * SWR_SNAP
        if x <= self._plen[slot] or x < 2 * sw.bs:
            return
        k = _SlidingRings.chain(h, x)[x]
        if DRING and not DRING_PF and x >= DRAFT_WINDOW + 2 * sw.bs:
            self._dring_snap(slot, x, k)
        if k in sw.snaps:
            sw.snaps.move_to_end(k)
            return
        if not sw.free:
            if sw.coarse:
                old, _ = sw.coarse.popitem(last=False)
                j_ = sw.snaps.pop(old)
            else:
                old, j_ = sw.snaps.popitem(last=False)
            sw.free.append(j_)
            sw.stats["evict"] += 1
        j = sw.free.pop()
        sw.snaps[k] = j
        p = self._phys[slot]
        src = tuple(1 + p * SWR_R + b % SWR_R for b in (x // sw.bs - 2, x // sw.bs - 1))
        self._swr_copy(src, (sw.pool0 + 2 * j, sw.pool0 + 2 * j + 1))
        sw.stats["rel"] = sw.stats.get("rel", 0) + 1
        self._bstats["relsnap"] = self._bstats.get("relsnap", 0) + 1

    def release_request(self, slot):
        slot = int(slot)
        pe_ = self._pe[slot] if 0 <= slot < USERS else None
        if pe_ is not None and pe_[1] is not None:
            n_, t0_, te_, pe_pos, last_, tl_ = pe_
            total_ = last_ - n_ + 1  # (output tokens: positions n .. the last committed)
            pre_ = total_ if te_ is None else pe_pos - n_ + 1  # (through the end token)
            te_ = tl_ if te_ is None else te_
            logger.info(
                f"DFLASH_PREEND prompt {n_} first_tok_t {t0_:.4f} end_tok_t {te_:.4f} pre_end_tokens {pre_} "
                f"total_tokens {total_} pre_end_tsu {(pre_ - 1) / (te_ - t0_) if te_ > t0_ else 0.0:.2f}"
            )
        if 0 <= slot < USERS:
            self._pe[slot] = None
        if 0 <= slot < USERS and SWR and RELSNAP and self._dflash is not None:
            try:
                self._relsnap(slot)
            except Exception as e:  # (never fail a release over the optimisation)
                logger.warning(f"gpt-oss batched DFlash: release snapshot skipped: {e!r}")
        if 0 <= slot < USERS:
            q = self._rq[slot]
            if LOOKUP and q[0] + q[2] > 0:
                logger.info(
                    f"DFLASH_REQ prompt {self._plen[slot]}: lookup rounds {q[0]} ({q[1] / max(1, q[0]):.2f}), "
                    f"drafter rounds {q[2]} ({q[3] / max(1, q[2]):.2f}), dema {self._dema[slot]:.2f}, "
                    f"lema {[round(x, 2) for x in self._lema[slot]]}, wall ms/round after drafter {q[5] * 1e3 / max(1, q[6]):.2f} "
                    f"(n {q[6]}), after lookup {q[7] * 1e3 / max(1, q[8]):.2f} (n {q[8]}), drafter acc by output pos "
                    f"{[(round(q[10 + 2 * k] / q[11 + 2 * k], 2), q[11 + 2 * k]) if q[11 + 2 * k] else None for k in range(4)]}; ring drafter accept hist {self._lstat.get('h')}; b2 {[(k_, self._lstat.get(k_)) for k_ in ('b2r', 'b2a', 'b2la', 'b2r8', 'b2r8a', 'b2r8h', 'b2r8l', 'b2r8la')]}"
                    + (
                        f"; shadow {_json_sh.dumps(self._lstat.get('sh', {}))} dr {self._lstat['dr']}"
                        if LOOKUP_SHADOW
                        else ""
                    )
                )
            if os.environ.get("DFLASH_DUMP") and self._hist[slot] is not None:
                import json as _json

                with open(os.environ["DFLASH_DUMP"], "a") as f:
                    f.write(
                        _json.dumps(
                            {
                                "plen": self._plen[slot],
                                "rq": q[:4],
                                "wall": q[5:9],
                                "bk": q[10:18],
                                "out": self._hist[slot][self._plen[slot] :],
                            }
                        )
                        + "\n"
                    )
            self._rq[slot] = [0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            self._props[slot] = None
        # the generator's per-slot state (the request's sampling seed); not the batch-1 class's session handling
        GptOssForCausalLM.release_request(self, slot)
