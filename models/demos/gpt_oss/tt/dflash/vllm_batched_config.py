# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (vllm_batched.py) settings: the DFLASH_* environment variables every vllm_batched_* module reads,
read once at import, and the plugin / vLLM patches some of them install at import (DFLASH_FASTBT, DFLASH_TOPK_ONLY,
DFLASH_LOOKAHEAD, DFLASH_PREFILL_HOLD_MS)."""

import os
import time

import torch
from loguru import logger

from . import devlook as _dl
from .vllm import DRAFT_WINDOW, K

USERS = 32  # the runner's users per pass (8-row blocks, 256-row passes)
# lanes: runners of 4 / 8 / 16 / 32 users (8-row blocks: 32- to 256-row passes) sharing the 32-user runner's drafter
# (weights, per-user caches) and MoE weights, one trace each; a round runs on the smallest lane holding its live rows
# (vLLM packs the running requests into rows 0 ..), so a few users do not pay for a 256-row pass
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
LANES = tuple(int(x) for x in os.environ.get("DFLASH_LANES", "4,8,12,16,32").split(","))
MAX_USERS = max(LANES)
B1_ROWS = int(os.environ.get("DFLASH_B1_ROWS", "3"))  # most live rows whose rounds run on the batch-1 runner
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
B2 = os.environ.get("DFLASH_B2", "1") == "1"
# (r1x, with DFLASH_B2) a 2-row step runs the two-user round only when neither row has a lookup draft this round (the
# two-user round has no lookup path); otherwise the batch-1 rounds (each row's lookup result is reused, not recomputed)
B2_GATE = os.environ.get("DFLASH_B2_GATE", "1") == "1"
# (r1x, with DFLASH_B2) a 3-row step: one two-user round of 2 rows without a lookup draft, then the third row's
# batch-1 round, instead of three batch-1 rounds
B2_3 = os.environ.get("DFLASH_B2_3", "1") == "1"
# (with DFLASH_B2 and DFLASH_LOOKUP) a 2-row step where a row has a lookup draft still runs the two-user round: that
# row verifies [anchor, its first 3 lookup tokens] and skips its draft pass (dflash/two_user.py round_pass_look),
# instead of two batch-1 rounds. Greedy-verified like every lookup round. Off by default
B2_LOOK = os.environ.get("DFLASH_B2_LOOK", "1") == "1"
# (r1x, with DFLASH_B2) a two-user round whose users and (token, position) are the previous two-user round's
# device-written next inputs (its verify pass's accept wrote them into the users' drafter inputs and its positions)
# skips the 9 host writes of set_round. Invalidated by any other launch, a prefill, a reseed, a dropped round
B2_DEVIN = os.environ.get("DFLASH_B2_DEVIN", "1") == "1"
# lane rounds: when the round queued ahead ends, queue the round after it at once from the inputs its acceptance
# wrote on the device (each user's accepted drafts capped at its last allocated KV position, batched.py LANE_KCAP,
# as the host's commit is), then read and decode the result; the host checks the guess afterwards. The early round
# has no lookup drafts (they need the accepted tokens): not after a round with lookup drafts, and not after the
# host finds a lookup candidate for the early round's anchors (the next round then goes the host's way)
LANE_EARLY = os.environ.get("DFLASH_LANE_EARLY", "1") == "1"
# (DFLASH_INSKIP, with LANE_EARLY) a host-path lane round (lookup drafts) skips the input upload when the lane's previous
# round, the last one enqueued on any lane since no prefill, had every row live and wrote on the device exactly the
# (token, position) each row starts from now (as the early round would use them; rows keep that round's lane order)
INSKIP = os.environ.get("DFLASH_INSKIP", "1") == "1"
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
# 2.75 GB per device.
KVX = os.environ.get("DFLASH_KVX", "0") == "1"
# prompt lookup for batch-1 rounds: when the request's tokens (prompt + output) end in a suffix seen earlier, at least
# LOOKUP_MIN tokens long, the round verifies the 7 tokens after that earlier occurrence instead of the drafter's
LOOKUP = os.environ.get("DFLASH_LOOKUP", "1") == "1"
# (lv) DFLASH_B1TAB: device-resident batch-1 tables per request (verify page table per row, drafter and sliding
# tables per drafter cache): switching the batch-1 runner to another row is a device copy instead of host writes,
# which queue behind a running round and hold the host (the batch-1 table writes are counted / timed).
B1TAB = os.environ.get("DFLASH_B1TAB", "1") == "1"
# DFLASH_SAMPLE: temperature / top-k / top-p DFlash. Each request's (seed, temperature, top_k, top_p) (the step's
# sampling_params; seed: the request's, else a random one drawn at its prefill) is loaded into the batch-1 / two-user
# verify's merge parameters before its round (dflash/argmax.py sample; kernels/argmax_merge.cpp SAMPLE)
SAMPLE = os.environ.get("DFLASH_SAMPLE", "1") == "1"
PSEED = os.environ.get("DFLASH_SAMPLE_PSEED", "1") == "1"  # (measurement) per-request seed = hash of the prompt
# (r1x) DFLASH_B1STAGE: a step with 2+ batch-1 rounds writes every round's host inputs (drafter inputs, verify positions,
# lookup tokens, changed page tables) before the first round is queued (staging tensors for rounds 2..), then queues
# per round device copies staging -> inputs and the trace: no host write waits behind a running round
B1STAGE = os.environ.get("DFLASH_B1STAGE", "0") == "1"
TABSTAT = B1TAB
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

# (lv) DFLASH_SHIFT: a row whose commit differs from the round queued for it takes the rest of the latest round that
# wrote its positions (drafts past the commit, already verified there) instead of a synchronous round of its own.
# DFLASH_FOLD: a row that still has no round offers no drafts this step and joins the queued round (its verify answer
# is read from that round in the next decode step).
SHIFT = os.environ.get("DFLASH_SHIFT", "0") == "1"
FOLD = os.environ.get("DFLASH_FOLD", "0") == "1"
# (lv) DFLASH_SWR_RELSNAP: at release, snapshot the sliding layers' window before the last 256-aligned position of the
# request's tokens (prompt + output) from its ring into the pool, so the next turn resumes near the output's end
RELSNAP = os.environ.get("DFLASH_SWR_RELSNAP", "0") == "1"
# (lv EARLY) batch-1 rows: collect the queued round row by row and queue each row's next round as soon as its own
# result is read (inputs from the host, as _queue_next would write them), while the other rows' rounds still run
EARLY = os.environ.get("DFLASH_EARLY", "1") == "1"
EARLY_B2 = os.environ.get("DFLASH_EARLY_B2", "1") == "1"  # (EARLY) relaunch a finished two-user pair as a pair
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
BA_SORT = os.environ.get("DFLASH_BA_SORT", "1") == "1"  # compacted lane rows by position, longest first
COMPACT = os.environ.get("DFLASH_COMPACT", "1") == "1"  # batched rounds pack the live rows into the smallest lane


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
LANE4_LOOK = os.environ.get("DFLASH_LANE4_LOOK", "1") == "1"  # lookup drafts in the 4-row-block lanes too
KQ = K  # vLLM's draft length (the verify call's width - 1)
# (img_b1k) DFLASH_B1_V4=1: batch-1 drafter rounds verify 4 rows ([last, d1 .. d3], the drafter still drafts 8) when
# the row's drafter acceptance EMA (_dema, tokens per round) < DFLASH_B1_V4_T (default 2.5; 99: every drafter round);
# lookup rounds keep 8 rows. A 4-row round that accepts all 3 drafts updates _dema with DFLASH_B1_V4_FULL (default 5).
B1_V4 = os.environ.get("DFLASH_B1_V4", "1") == "1"
B1_V4_T = float(os.environ.get("DFLASH_B1_V4_T", "99"))
B1_V4_FULL = float(os.environ.get("DFLASH_B1_V4_FULL", "5"))
# (diagnosis, host counters) lookup distance buckets: how far back the copied text sits (L - best in _lookup)
DIST_EDGES = (256, 1024, 2048, 4096, 8192, 16384, 65536)
DIST_NAMES = ("<256", "256-1K", "1-2K", "2-4K", "4-8K", "8-16K", "16-64K", ">64K")


def _dbin(d):
    for i, e in enumerate(DIST_EDGES):
        if d < e:
            return i
    return len(DIST_EDGES)


LANE4 = {
    int(x) for x in os.environ.get("DFLASH_LANE4", "32").split(",") if x
}  # lanes run with 4-row blocks (3 drafts)  # lookup drafts in batched (lane) rounds too
LOOKUP_GATE = float(os.environ.get("DFLASH_LOOKUP_GATE", "1.0"))
LOOKUP_N = int(os.environ.get("DFLASH_LOOKUP_N", "4"))  # the index's key length
LOOKUP_MIN = int(os.environ.get("DFLASH_LOOKUP_MIN", "5"))  # the shortest suffix match a lookup round takes
LOOKUP_BACK = 64
LOOKUP_SURE = int(os.environ.get("DFLASH_LOOKUP_SURE", "16"))  # a match this long takes a lookup round regardless
LOOKUP_EXPLORE = int(os.environ.get("DFLASH_LOOKUP_EXPLORE", "8"))  # gated candidates before a lookup round anyway


# (DFLASH_L1_FENCE=bytes per bank, _l1_fence_set; default 0 = off) free L1 kept above the prefill ops' l1_end for the
# small resident buffers made after boot (each new prefill shape's CCL global semaphores, 64 B per core)
L1_FENCE = int(os.environ.get("DFLASH_L1_FENCE", "32768"))
SWR = os.environ.get("DFLASH_SWR", "1") == "1"  # sliding-window layers: per-request rings + window snapshots
SWR_R = int(os.environ.get("DFLASH_SWR_RING", "8"))  # ring blocks per drafter cache (64 positions each)
SWR_SCR = int(os.environ.get("DFLASH_SWR_SCRATCH", "2050"))  # scratch blocks: a resumed prompt's suffix (<= 128K)
SWR_POOL = int(os.environ.get("DFLASH_SWR_POOL", "8192"))  # snapshot blocks (2 per snapshot: the window before x)
SWR_SNAP = int(os.environ.get("DFLASH_SWR_SNAP", "256"))  # snapshot spacing (positions)


_PF_SPLIT = (
    os.environ.get("DFLASH_PF_SPLIT", "0") == "1"
)  # fresh prompts: exact fresh bucket + resumed rest (pf_split.py)
DEFIDX = os.environ.get("DFLASH_DEFER_INDEX", "1") == "1"  # build a prompt's lookup index behind its prefill dispatch
PFT = os.environ.get("DFLASH_PF_TRACE", "0") == "1"  # traced resumed prefills (suffix buckets <= PFT_MAX)
PFT_MAX = int(os.environ.get("DFLASH_PF_TRACE_MAX", "4096"))
SWR_RING_SNAP = os.environ.get("DFLASH_SWR_RING_SNAP", "1") == "1"  # snapshots in a prompt's last ring blocks too
SWR_COARSE = int(os.environ.get("DFLASH_SWR_COARSE", "8192"))  # snapshot spacing away from a prompt's end
SWR_TAIL = int(os.environ.get("DFLASH_SWR_TAIL", "4096"))
# (a coarse snapshot that a resume used is probably a prefix several conversations share, e.g. the system prompt and
# tool definitions: it leaves the evicted-first class)
SWR_PROMOTE = (
    os.environ.get("DFLASH_SWR_PROMOTE", "1") == "1"
)  # the last tokens of a prompt that get every-SWR_SNAP snapshots
