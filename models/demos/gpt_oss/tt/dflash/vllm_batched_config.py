# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (vllm_batched.py) settings: the constants (and the few deployment environment variables) every
vllm_batched_* module reads,
and the vLLM InputBatch patch _install_fastadd installs."""

import os

from loguru import logger

from .vllm import DRAFT_WINDOW, K

USERS = 32  # the runner's users per pass (8-row blocks, 256-row passes)
# lanes: runners of 4 / 8 / 16 / 32 users (8-row blocks: 32- to 256-row passes) sharing the 32-user runner's drafter
# (weights, per-user caches) and MoE weights, one trace each; a round runs on the smallest lane holding its live rows
# (vLLM packs the running requests into rows 0 ..), so a few users do not pay for a 256-row pass
RING = DRAFT_WINDOW // 64 + 8  # (24 at window 1024) each user's drafter cache: a ring of 24 blocks of 64 (the window's
# 1024 positions + a block)
# up to B1_ROWS live requests: their rounds run one after another on the batch-1 runner (dflash/runner.py DFlashRunner:
# an 8-row fused verify, about a third of the 4-user lane's round time). Its drafter reads and writes the batched
# drafter's caches (its page table maps a request's logical blocks onto that request's ring), so a request switches
# between the two runners without moving data. Its resident L1 (a batch-1 model's fused decode buffers, the fused verify)
# leaves the prefill ops ~913 KB of L1: the prefill norms then stream their rows (RMSNorm.set_small) and prefill SDPA
# takes smaller chunks.
B1 = True
LANES = (4, 8, 12, 16, 32)
MAX_USERS = max(LANES)
B1_ROWS = 3  # most live rows whose rounds run on the batch-1 runner
# A prompt longer than the window: its drafter window (DRAFT_WINDOW + a block of positions from the window's first
# block) is gathered from each tapped layer's output by row index (ttnn.embedding: exact, one program per tensor
# shape, the rows picked are data) and the drafter's RoPE rows likewise, so the prompt adds no programme that depends
# on its length or position (a new programme after capture re-captures every round trace, ~1 s). The prefill warmup
# taps the padded lengths up to SEL_WARM, so their programmes exist before the traces are captured.
SEL = True
SEL_WARM = 16384
# batch-1 rounds from the inputs the previous round's verify pass wrote on the device skip the host writes of them
B1_DEVIN = True
# exactly 2 live requests: one round advances both (dflash/two_user.py: both users' drafts, then one 8-row verify pass of
# their [last, 3 drafts] blocks) instead of alternating them on the batch-1 runner
B2 = True
# (with B2) a 2-row step runs the two-user round only when neither row has a lookup draft this round (the
# two-user round has no lookup path); otherwise the batch-1 rounds (each row's lookup result is reused, not recomputed)
B2_GATE = True
# (with B2) a 3-row step: one two-user round of 2 rows without a lookup draft, then the third row's
# batch-1 round, instead of three batch-1 rounds
B2_3 = True
# (with B2 and LOOKUP) a 2-row step where a row has a lookup draft still runs the two-user round: that
# row verifies [anchor, its first 3 lookup tokens] and skips its draft pass (dflash/two_user.py round_pass_look),
# instead of two batch-1 rounds. Greedy-verified like every lookup round
B2_LOOK = True
# (with B2) a two-user round whose users and (token, position) are the previous two-user round's
# device-written next inputs (its verify pass's accept wrote them into the users' drafter inputs and its positions)
# skips the 9 host writes of set_round. Invalidated by any other launch, a prefill, a reseed, a dropped round
B2_DEVIN = True
# lane rounds: when the round queued ahead ends, queue the round after it at once from the inputs its acceptance
# wrote on the device (each user's accepted drafts capped at its last allocated KV position, batched.py LANE_KCAP,
# as the host's commit is), then read and decode the result; the host checks the guess afterwards. The early round
# has no lookup drafts (they need the accepted tokens): not after a round with lookup drafts, and not after the
# host finds a lookup candidate for the early round's anchors (the next round then goes the host's way)
LANE_EARLY = True
# (INSKIP, with LANE_EARLY) a host-path lane round (lookup drafts) skips the input upload when the lane's previous
# round, the last one enqueued on any lane since no prefill, had every row live and wrote on the device exactly the
# (token, position) each row starts from now (as the early round would use them; rows keep that round's lane order)
INSKIP = True
# prefix caching (vLLM's): a hit resumes the prefill at most at the drafter window's start (the window's target
# features are recomputed and tapped), floored to APC_ALIGN (the chunked SDPA's chunks); the padded suffix must end
# inside APC_TOP; APC_BUCKET_ALIGN puts the resume position on a multiple of the suffix bucket's SDPA chunks; a suffix
# padded past APC_MAX_SUFFIX takes a full prefill; APC_WARM: the suffix buckets the warmup compiles
APC = True
APC_ALIGN = 256
APC_TOP = 131072
APC_BUCKET_ALIGN = True
APC_MAX_SUFFIX = 32768
APC_WARM = (1280, 1792, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384, 20480, 24576,
            28672, 32768, 65536)  # fmt: skip
APC_WARM_RESET = True  # the persistent resumed-prefill tensors rebuilt on the first cache hit after the warmup
# spare page-table columns (null block 0): a verify block at the length limit writes up to 7 positions past max_seq_len
PT_PAD = 16
# PRE_BOOT: a new request's first round runs at the end of its prefill; BOOT_AHEAD: a lone booting request's next round
# is queued ahead
PRE_BOOT = True
BOOT_AHEAD = True
# the KV cache's token budget over all users (the plugin's default is one 131K user, ~14 users at 8K + 1K: the rest
# queue for blocks and wait seconds for their first token)
KV_TOKENS = int(os.environ.get("DFLASH_KV_TOKENS", "0"))
# DFLASH_KVX=1: the batch-32 model holds no dense decode expert gate / up / down (experts/weights.py DeferredDense):
# its routed prefill reads the batch-1 model's GPTQ weights instead (the same tile values), so the KV cache gets their
# 2.75 GB per device.
KVX = os.environ.get("DFLASH_KVX", "0") == "1"
# prompt lookup for batch-1 rounds: when the request's tokens (prompt + output) end in a suffix seen earlier, at least
# LOOKUP_MIN tokens long, the round verifies the 7 tokens after that earlier occurrence instead of the drafter's
LOOKUP = True
# B1TAB: device-resident batch-1 tables per request (verify page table per row, drafter and sliding
# tables per drafter cache): switching the batch-1 runner to another row is a device copy instead of host writes,
# which queue behind a running round and hold the host (the batch-1 table writes are counted / timed).
B1TAB = True
# SAMPLE: temperature / top-k / top-p DFlash. Each request's (seed, temperature, top_k, top_p) (the step's
# sampling_params; seed: the request's, else a random one drawn at its prefill) is loaded into the batch-1 / two-user
# verify's merge parameters before its round (dflash/argmax.py sample; kernels/argmax_merge.cpp SAMPLE)
SAMPLE = True
PSEED = True  # per-request seed = hash of the prompt
TABSTAT = B1TAB
# EARLY: batch-1 rows: collect the queued round row by row and queue each row's next round as soon as its own
# result is read (inputs from the host, as _queue_next would write them), while the other rows' rounds still run
EARLY = True
EARLY_B2 = True  # (EARLY) relaunch a finished two-user pair as a pair
# lookup rounds skip the draft (~4.9 vs ~5.7 ms): take one when its tokens per round beat GATE x the drafter's
BA_SORT = True  # compacted lane rows by position, longest first
# Penalties and token masks (structured output) are part of every device-sampled (DFLASH_SAMPLE) launch; a step whose
# rows use neither runs exactly as without them (the unpenalised traces, no masked re-runs). They need the rounds' ids
# to be the device's draws (the plugin speculates penalised / masked requests only then: spec_ids_are_sampled).
CTL = SAMPLE
# Penalties: requests with presence / frequency / repetition penalties run DFlash rounds with the
# penalties applied on device (dflash/penalty.py): on the lanes to every verify and drafter row before sampling, and
# for non-negative penalties (presence, frequency >= 0, repetition >= 1) on batch-1 rounds in the verify merge, on the
# rescored candidates (kernels/argmax_merge.cpp B1_PEN). A batch-1 round whose penalised greedy argmax may lie outside
# the candidates (flagged in its result) re-runs on the penalised lanes (a split round). Sampled rows draw from the
# penalised scores of the candidates (the Leviathan test min(1, p / q) stays exact for any proposal q).
# Token masks (structured output: response_format, allowed_token_ids, bad_words, min_tokens): masked rows run
# ordinary (unmasked) rounds and the step's mask checks the target tokens they commit. Greedy rows: all allowed means
# the unmasked argmaxes are the masked ones (a mask only removes tokens), exact. Sampled rows: a rejection sampler
# (every committed token is an exact draw from the target given its prefix; one the mask allows is an exact draw from
# the masked distribution). A step whose committed tokens break the mask re-runs masked from the first forbidden row r
# (rows before it kept for sampled rows; at r an independent draw, the row's seed salted with MASK_SALT): on the
# batch-1 runner (an 8-row lookup round whose rescore chooses each row's candidates under the mask,
# kernels/lm_rescore_reader.cpp RS_MASK, and whose merge applies it, kernels/argmax_merge.cpp B1_MASK / B1_PREMASK) when
# the row runs batch-1 rounds or at most B1_MASK_WIDE rows re-run beside a lanes round queued ahead; else as a split
# round on the lanes (the head, the draft, queued when the drafts are proposed; the tail, the verify under the step's
# mask, when the plugin samples the deferred verify). A lanes round queued ahead keeps every other row's result. A
# sampled row's first step runs the ordinary bootstrap round and only a forbidden token re-runs masked.
MASK_SALT = 0x5BD1E995
B1_PEN = CTL  # (the batch-1 merges' penalty and mask parts share the merge's params words)
B1_MASK = B1_PEN
B1_MASK_WIDE = 2
COMPACT = True  # batched rounds pack the live rows into the smallest lane


def _install_fastadd():
    """vLLM's InputBatch.add_request copies the whole prompt (a Python list, ~60K ids at AgentX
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
    logger.info("gpt-oss batched DFlash: fast InputBatch.add_request installed")


LANE_LOOK = True  # lookup drafts in batched (lane) rounds too
LANE4_LOOK = True  # lookup drafts in the 4-row-block lanes too
KQ = K  # vLLM's draft length (the verify call's width - 1)
# B1_V4: batch-1 drafter rounds verify 4 rows ([last, d1 .. d3], the drafter still drafts 8) when the row's drafter
# acceptance EMA (_dema, tokens per round) < B1_V4_T (99: every drafter round); lookup rounds keep 8 rows. A 4-row round
# that accepts all 3 drafts updates _dema with B1_V4_FULL.
B1_V4 = True
B1_V4_T = 99.0
B1_V4_FULL = 5.0
# (diagnosis, host counters) lookup distance buckets: how far back the copied text sits (L - best in _lookup)
DIST_EDGES = (256, 1024, 2048, 4096, 8192, 16384, 65536)
DIST_NAMES = ("<256", "256-1K", "1-2K", "2-4K", "4-8K", "8-16K", "16-64K", ">64K")


def _dbin(d):
    for i, e in enumerate(DIST_EDGES):
        if d < e:
            return i
    return len(DIST_EDGES)


LANE4 = {32}  # lanes run with 4-row blocks (3 drafts)
LOOKUP_GATE = 1.0  # a lookup round when its tokens per round beat GATE x the drafter's
LOOKUP_N = 4  # the index's key length
LOOKUP_MIN = 5  # the shortest suffix match a lookup round takes
LOOKUP_BACK = 64
LOOKUP_SURE = 16  # a match this long takes a lookup round regardless
LOOKUP_EXPLORE = 8  # gated candidates before a lookup round anyway


# (bytes per bank, _l1_fence_set; 0 = off) free L1 kept above the prefill ops' l1_end for the small resident buffers
# made after boot (each new prefill shape's CCL global semaphores, 64 B per core)
L1_FENCE = 32768
SWR = True  # sliding-window layers: per-request rings + window snapshots
SWR_R = 8  # ring blocks per drafter cache (64 positions each)
SWR_SCR = 2050  # scratch blocks: a resumed prompt's suffix (<= 128K)
SWR_POOL = 8192  # snapshot blocks (2 per snapshot: the window before x)
SWR_SNAP = 256  # snapshot spacing (positions)


DEFIDX = True  # build a prompt's lookup index behind its prefill dispatch
SWR_RING_SNAP = True  # snapshots in a prompt's last ring blocks too
SWR_COARSE = 8192  # snapshot spacing away from a prompt's end
SWR_TAIL = 4096  # the last tokens of a prompt that get every-SWR_SNAP snapshots
# a coarse snapshot that a resume used is probably a prefix several conversations share, e.g. the system prompt and
# tool definitions: it leaves the evicted-first class
SWR_PROMOTE = True
