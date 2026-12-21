# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash on the persistent-stack port (models/autoports/zai_org_glm_5_3_flash/tt: ``StackBackend`` under
``Glm53Generator``) for the TT vLLM plugin: the head's device sampler inside the decode trace (DEVICE_TOP_K candidates:
greedy and sampled rows on device; GLM53_STACK_DEVICE_SAMPLING=0: greedy on device, sampled rows on the host sampler
over full logits), the resident-input chain under vLLM's async scheduling (ASYNC_DECODE; GLM53_STACK_ASYNC_DECODE=0:
every decode reloads its inputs). GLM53_STACK_PREFIX=1 (opt-in) adds vLLM's automatic
prefix caching from the stack's device snapshot pool (``StackPrefixCache``). Image input:
``GLM53StackForConditionalGeneration`` at the bottom of this module (the same adapter + vLLM's ``SupportsMultiModal``
and the upstream GLM-5.3-Flash processor). Speculative decode (opt-in GLM53_STACK_VLLM_SPEC=1 with GLM53_SPEC_K;
--no-async-scheduling, or async scheduling with GLM53_STACK_VLLM_SPEC_ASYNC=1: spec_async_enabled): the backend's MTP
step for the lone live greedy request (section "Stage 17: speculation").

Selected with ``TT_MODEL_CLASS_OVERRIDES="Glm5NextForCausalLM=<ADAPTER_TARGET>,Glm5NextForConditionalGeneration=
<ADAPTER_TARGET>"``. The plugin opens the mesh BEFORE ``initialize_vllm_model`` (worker.py:274-281) with
``trace_region_size`` / ``worker_l1_size`` / ``l1_small_size`` from the launch's ``tt`` config (worker.py:1026-1041)
and the fabric from ``model_capabilities["fabric_config"]`` (worker.py:994-1010), so the validated 8x4 launch needs
``trace_region_size = galaxy_defaults.trace_mb(max_model_len) << 20``, ``worker_l1_size 1280896``, ``l1_small_size
32768`` and ``--block-size 64`` on the command line; ``galaxy_defaults.apply`` sets the remaining GLM53_* knobs at
model construction (its GLM53_MODEL_TRACE_MB is dead here: the device is already open).

Slot aliasing: the plugin's ``empty_slots`` / ``slot_remap`` name PLUGIN slots, which the adapter maps onto the
generator's slots (``_CacheBinding.slots``) through a bijection it keeps (``_alias``). The plugin's decode gather
(model_runner.py:1366-1421: a full permutation of every slot after it condenses the rows) is absorbed into the alias
instead of moving state: row ``i`` decodes in the generator slot its request was admitted to
(``Glm53Generator.decode_forward(slots=...)``), so no ``remap_slots`` copies run and a gather that is a cycle over a
full batch (every slot live: the generator's "cyclic slot_remap needs a free scratch slot" refusal) is fine. A new
request takes the lowest free generator slot. GLM53_STACK_BUILD_B (``stack_build_b``) builds the generator wider than
max_num_seqs: the plugin's slots are the alias's first max_num_seqs entries, the rest spare generator slots (a
speculating user's group base may be one). The plugin references in this module (``worker.py:...``,
``model_runner.py:...``, ``async_decode.py:...``) are to vllm-tt-plugin main at 042a948 (2026-11-09). vLLM's logical blocks travel
``pt_shadow -> OwnerBlockMap -> per-chip local tables`` inside the generator / backend once the cache is allocated
with ``null_block=0``.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import gc
import hashlib
import importlib
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from loguru import logger

from models.autoports.zai_org_glm_5_3_flash.tt.generator import (
    BLOCK_SIZE,
    MAX_DECODE_SLOTS,
    DecodeOutput,
    PendingTokens,
)
from models.autoports.zai_org_glm_5_3_flash.tt.sampling import SamplingParams

HF_ARCHITECTURES = ("Glm5NextForConditionalGeneration", "Glm5NextForCausalLM")
ADAPTER_TARGET = "models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForCausalLM"
MM_ADAPTER_TARGET = "models.demos.glm53_flash.tt.generator_vllm_stack:GLM53StackForConditionalGeneration"
MM_ENV = "GLM53_STACK_MM"  # "1": the stack's embedding table carries the image rows (mk_head.mm_extra_rows)
MM_ENCODER_ENV = "GLM53_STACK_MM_ENCODER"  # the multimodal class's image encoder: device (default) | hf_cpu | none
MM_CACHE_ENV = "GLM53_STACK_MM_CACHE_MB"  # the image / video feature cache's bound: MB of feature rows (default 1024)
MM_ALIAS_CAP = 4096  # vLLM item identifiers remembered as aliases of a content key
LATENT_DIM = 512  # kv_lora_rank: the latent page row, the only "KV" vLLM accounts for (generator_vllm.LATENT_DIM)
# GLM53_STACK_BUILD_B (default: max_num_seqs): the device build's width -- the StackBackend, the generator's slots, the
# KV cache and the prefix pool are built this many rows wide while vLLM schedules at most max_num_seqs rows (plugin slots
# 0 .. max_num_seqs - 1, mapped onto any generator slot by the slot alias). The served 16-row build keeps its multi-user
# speculative steps (8 users x (1 + 1) verify rows: spec_mtp.py's G (K + 1) <= max_batch) under an inference server
# that defaults to max_num_seqs 8. Must be >= max_num_seqs (stack_build_b)
BUILD_B_ENV = "GLM53_STACK_BUILD_B"


def stack_build_b(max_num_seqs: int, env=os.environ) -> int:
    """the device build width of a launch of ``max_num_seqs`` rows: GLM53_STACK_BUILD_B, default max_num_seqs. Raises
    ValueError for a value below max_num_seqs (vLLM could schedule a row the build has no slot for), above the stack's
    MAX_DECODE_SLOTS, or not an integer."""
    n = int(max_num_seqs)
    raw = (env.get(BUILD_B_ENV, "") or "").strip()
    if not raw:
        return n
    try:
        b = int(raw)
    except ValueError:
        raise ValueError(f"{BUILD_B_ENV}={raw!r}: an integer (the device build width)") from None
    if b < n:
        raise ValueError(
            f"{BUILD_B_ENV}={b} < max_num_seqs {n}: the device build must hold every row vLLM schedules (raise "
            f"{BUILD_B_ENV} or lower --max-num-seqs)"
        )
    if b > MAX_DECODE_SLOTS:
        raise ValueError(f"{BUILD_B_ENV}={b} > {MAX_DECODE_SLOTS} (the stack's decode slots)")
    return b


def _mesh_shape_from_env() -> tuple[int, int]:
    """The mesh the plugin will open (``generator_vllm._mesh_shape_from_env``): ``GLM53_MESH_SHAPE`` (rows,cols) if
    set, else the plugin's ``MESH_DEVICE`` presets this model runs on or a ``(r, c)`` tuple."""
    spec = os.environ.get("GLM53_MESH_SHAPE")
    if spec:
        r, c = (int(v) for v in spec.split(","))
        return r, c
    md = os.environ.get("MESH_DEVICE", "")
    if md.startswith("("):
        r, c = (int(v) for v in md.strip("() ").split(","))
        return r, c
    return {"BH-Galaxy": (8, 4), "TG": (8, 4), "P150x8": (1, 8), "P150x4": (1, 4)}.get(md, (8, 4))


def _device_top_k() -> int:
    """The head's device sampler bound (kernels/head/topk_select.cpp, StackBackend(topk=K, sample=True)): temperature /
    top-k / top-p rows are drawn from the K best candidates inside the traced decode step; the plugin samples a whole
    step on its host sampler (and without speculation) when any sampled row's top-k is unset (GLM's generation config
    sets none) or above K, so a serving profile sets a bounded default (--override-generation-config '{"top_k": 10}':
    tt-inference-server's GLM profiles). K is the
    largest the head's in-program candidate gather carries: every chip's K candidates x 6 bf16 fields in lane 0's
    64 tiles (mk_head.MkHead), 10 on the 32-chip 8x4, 32 (the sampler's cap) on 8 chips.
    GLM53_STACK_DEVICE_SAMPLING=0: greedy on device only, sampled rows on the host sampler over the full logits."""
    if os.environ.get("GLM53_STACK_DEVICE_SAMPLING", "1") != "1":
        return 1
    rows, cols = _mesh_shape_from_env()
    return max(1, min(32, (64 * 32) // (6 * rows * cols)))


DEVICE_TOP_K = _device_top_k()
# the resident-input chain (DECODE_RELOAD_CONTRACT.md): a steady device-sampled decode keeps its tokens and positions on
# device (reload_inputs=False), so vLLM's async scheduling builds step N + 1 while step N runs -- the server's host
# input work (~3-5 ms per step at ISL 128, py-spy 2026-11-10) overlaps the device step instead of adding to it.
# GLM53_STACK_ASYNC_DECODE=0: every decode reloads its inputs (no async scheduling)
ASYNC_DECODE = DEVICE_TOP_K > 1 and os.environ.get("GLM53_STACK_ASYNC_DECODE", "1") == "1"
# GLM53_DEVICE_GRAMMAR (default 0; tt/mk_head.device_grammar): a structured-output row is sampled on device under
# vLLM's grammar bitmask (vllm-tt-plugin DEVICE_GRAMMAR_CONTRACT.md): decode_forward(defer_device_sampling=True) holds
# the step, sample_deferred_decode writes the mask into the sampling head (kernels/mk/topk.hpp MK_TOPK_MASK) and runs
# it. Needs the device sampler (top-K > 1).
DEVICE_GRAMMAR = DEVICE_TOP_K > 1 and os.environ.get("GLM53_DEVICE_GRAMMAR", "0") == "1"


class _DeferredDecode:
    """a held decode_forward(defer_device_sampling=True): its rows (tokens, start_pos) and reload commands; spec: a
    held argmax_ids verify (GLM53_SPEC_DEVICE_MASK), its kw also carry the verify's own keywords"""

    __slots__ = ("args", "kw", "spec")

    def __init__(self, args: tuple, kw: dict, spec: bool = False):
        self.args, self.kw, self.spec = args, kw, bool(spec)


# GLM53_STACK_PREFIX=1 (default off): vLLM's automatic prefix caching served from the stack's device snapshot pool
# (StackPrefixCache) -- the adapter declares supports_prefix_caching and confirms_prefix_cache_hits (the plugin's
# scheduler trims vLLM's block-hash hit to a position the device holds a snapshot of). Read at import: the plugin
# reads the capabilities from the class.
PREFIX_CACHE = os.environ.get("GLM53_STACK_PREFIX", "0") == "1"
# GLM53_STACK_PREFIX_HEAD (tokens, default 16,384 = two 8,192 chunks): snapshots at or below it are kept (a shared system /
# tool prompt serves every conversation); above it each request keeps only its LATEST snapshot -- its previous one is
# evicted when the next commits -- so one long prompt holds head + 1 pool entries instead of one per chunk (AgentX
# 2026-11-12: a 400 K prompt rotated all 32 entries and every next turn re-prefilled from 0, hit rate 0.7 %)
PREFIX_HEAD = int(os.environ.get("GLM53_STACK_PREFIX_HEAD", "16384"))
# GLM53_STACK_PREFIX_EXACT=1 (opt-in): a prompt's LAST chunk (it ends off the snapshot grid: vLLM cuts every other
# chunk on it) is split at its last 128-aligned position P -- [start, P) head-less with the snapshot at P, then
# [P, end) -- so the conversation's next turn resumes within 128 tokens of the previous prompt's end instead of at
# its last 8,192 boundary (AgentX re-prefilled ~4 K tokens per turn there). Only when P gains at least
# GLM53_STACK_PREFIX_EXACT_MIN tokens over the grid snapshot (the tail costs one more, small-bucket replay). A hit
# then resumes off the chunk grid, so its text can move at a near-tie vs a cold prefill (chunk boundaries differ).
# Default 1,024: a turn whose tail gains 1,024 tokens or more snapshots at its end, so the next turn does not
# re-prefill that tail. The minimum weighs the split's extra replay (the < 128-row remainder, in the smallest bucket)
# against the tail the next turn then skips; the tail-split cost table (generator._PF_SPLIT_COSTS_DEFAULT) prices both.
PREFIX_EXACT = os.environ.get("GLM53_STACK_PREFIX_EXACT", "0") == "1"
# GLM53_STACK_PREFIX_CUT=1 (with GLM53_STACK_PREFIX_EXACT and the TP prefill's GLM53_PF_KDA_SNAPSHOT=1): the
# exact split's snapshot at P is taken INSIDE the last chunk's own pass -- the chunk [start, end) runs as the generator
# plans it, and the replay of the piece that carries P also writes the state at P (the bounded cut scan's KDA state and
# conv history, the pooled keys of the units below P) into the snapshot entry (Glm53Generator snapshot_cut) -- instead
# of the head-less inner call [start, P) plus a separate replay of [P, end) (< 128 rows in a 1,024-row bucket). With
# no tail replay to weigh against the next turn's saving, a snapshot at any 128 boundary past the start pays, so
# GLM53_STACK_PREFIX_EXACT_MIN defaults to 128 under it (1,024 without): every turn end with a 128 boundary past its
# start keeps a snapshot. An explicit GLM53_STACK_PREFIX_EXACT_MIN wins either way. Default on for the 8x4 served
# stack's exact split, off elsewhere (prefix_cut_default; the launch sets the stack modules' side: prefix_cut_env); an
# explicit value wins and GLM53_STACK_PREFIX_CUT=0 keeps the split. Exact in math, not bitwise: the last chunk runs as
# one pass instead of [start, P) + [P, end), and the tail's replay pieces differ, so a near-tie id can move.


def _pmk_kda_attention(env=os.environ) -> bool:
    """The PMK prefill chain runs the KDA layers' attention, whose program writes no cut state (PmkStack.attach then
    refuses GLM53_PF_KDA_SNAPSHOT=1): StackBackend.prepare_prefill builds the chain on GLM53_PF_MODE=pmk or
    GLM53_PMK_LAYERS > 0, and its attn slot is on the PMK unless GLM53_PMK_SLOTS leaves it out
    (pmk_stack.slot_modes_from_env: "auto", the default, puts every slot there)."""
    if env.get("GLM53_PF_MODE", "op") != "pmk" and int(env.get("GLM53_PMK_LAYERS", "0") or 0) <= 0:
        return False
    from models.autoports.zai_org_glm_5_3_flash.tt.pmk_stack import slot_modes_from_env  # noqa: PLC0415

    return slot_modes_from_env(env).get("attn") == "pmk"


def prefix_cut_default() -> bool:
    """GLM53_STACK_PREFIX_CUT's default, read at import like the other prefix knobs: on where the exact split runs on
    the 8x4 Galaxy's TP prefill -- the mesh (_mesh_shape_from_env) is 8x4, GLM53_STACK_PREFIX=1 and
    GLM53_STACK_PREFIX_EXACT=1 (the served glm53_flash_1m profile) -- unless an explicit value refuses the in-pass cut
    state (StackPrefixCache, PmkStack.attach): GLM53_PF_KDA_SNAPSHOT other than 1, GLM53_PF_KDA_SCAN other than op,
    GLM53_STACK_PREFILL other than tp (the 8x4's galaxy default), or the PMK chain on the KDA attention
    (_pmk_kda_attention)"""
    env = os.environ
    return (
        _mesh_shape_from_env() == (8, 4)
        and PREFIX_CACHE
        and PREFIX_EXACT
        and env.get("GLM53_PF_KDA_SNAPSHOT", "1") == "1"
        and env.get("GLM53_PF_KDA_SCAN", "op") == "op"
        and env.get("GLM53_STACK_PREFILL", "tp") == "tp"
        and not _pmk_kda_attention(env)
    )


PREFIX_CUT = os.environ.get("GLM53_STACK_PREFIX_CUT", "1" if prefix_cut_default() else "0") == "1"
PREFIX_EXACT_MIN = int(os.environ.get("GLM53_STACK_PREFIX_EXACT_MIN", "128" if PREFIX_CUT else "1024"))
# GLM53_STACK_PREFIX_EXACT_UNCUT (default 1; F44 C3 fix): the exact split's gain is measured over the last position
# the request actually holds a snapshot of before its last chunk -- the chunk's start. The plugin's scheduler cuts only
# a PARTIAL chunk on the snapshot grid (vllm_tt_plugin scheduler._align_prefill_chunk_end leaves the chunk that
# finishes the prompt whole) and plan() snapshots chunk ends only, so a last chunk that starts below a grid boundary and
# ends past it leaves no snapshot at that boundary. =0: the pre-F44 rule (gain over that boundary): such a turn kept no
# snapshot at all and its next turn re-prefilled from the chunk's start (AgentX c16 2026-11-15: 110 requests, ~2.9 K
# tokens each).
PREFIX_EXACT_UNCUT = os.environ.get("GLM53_STACK_PREFIX_EXACT_UNCUT", "1") == "1"
# GLM53_STACK_PREFIX_KEEP_PREV=1 (default off; F44 B): above the head a request's superseded snapshot (the entry it
# attached, or its own previous chunk-end snapshot) is KEPT as its chain's one previous snapshot instead of being
# dominated / evicted, so a turn that rewrites the tail of the previous prompt (AgentX: a short side call, then the
# main thread resends the shared prefix with another tail) resumes there instead of at the head (c16: 10 requests
# re-prefilled 80-320 K tokens each). StackPrefixCache's docstring has the policy; GLM53_STACK_PREFIX_KEEP_PREV_MIN
# (default 262,144 tokens): a kept snapshot evicted from the device pool is spilled to the host tier from that many
# tokens on, dropped below it -- an export costs ~0.9-1.7 s on the worker thread and most kept snapshots are never read
# (F44 CPU replay of AgentX c8 / c16: kept-hits 27 / 18 an hour; vs 65,536: 0.10 / 0.24 pt less hit rate with 46 / 52 %
# fewer exports; device-only keeping (no spill) gains nothing: the pool evicts the kept snapshots before they are read).
PREFIX_KEEP_PREV = os.environ.get("GLM53_STACK_PREFIX_KEEP_PREV", "0") == "1"
PREFIX_KEEP_PREV_MIN = int(os.environ.get("GLM53_STACK_PREFIX_KEEP_PREV_MIN", "262144"))
# GLM53_PREFIX_ASYNC_EXPORT=1 (default off; F46): a host-tier spill leaves its device -> host transfer in flight
# (Glm53Generator.export_snapshot_async: the blocking export's staging rounds with non-blocking reads, in queue order)
# and one background thread assembles the blob; the pool entry serves the snapshot that evicted it at once, a restore of
# the spilled entry waits for its blob. The blocking export held the engine thread 0.3-1.9 s per spill (AgentX c16
# 2026-11-15: 136 spills, 59 restores). Opt-in until a served hash gate with host-tier restores passed on device
PREFIX_ASYNC_EXPORT = os.environ.get("GLM53_PREFIX_ASYNC_EXPORT", "0") == "1"
# GLM53_PREFIX_EXPORT_INFLIGHT (default 4): at most this many async exports in flight -- each holds its staging rounds'
# raw host copies (every chip's) from the enqueue until the thread assembles it (~0.9-1.7 s each), while a cold long
# prefill spills one snapshot per 8,192-token chunk (~2 s apart, up to ~1 GB at 1 M). A spill past the cap is refused
# (the store drops the entry, as without a host tier). Unbounded, the release sweep's 1 M x 8 cold point queued ~244 GiB
# of spills in 32 min and the kernel OOM-killed the EngineCore at 539 GB RSS (2026-11-19, the tier accounted 64 GiB)
EXPORT_INFLIGHT = int(os.environ.get("GLM53_PREFIX_EXPORT_INFLIGHT", "4"))
SPEC_ENV = "GLM53_STACK_VLLM_SPEC"
SPEC_MAX_ROWS = 4  # tt/spec_mtp.py: the speculative step runs at the B <= 4 chunk width (B 4 validated, chain_mk201)
# GLM53_SPEC_MULTI=1 (default off; design doc/perf/mtp_multi_user_design.md): every live user speculates on a build of
# up to GLM53_SPEC_MULTI_W rows (default 16; the build: GLM53_STACK_BUILD_B) with generator.spec_multi_plan's row groups. The backend's multi-user step
# (``spec_multi_capable``: batch 2's fixed G = GLM53_SPEC_MULTI_USERS) verifies exactly G greedy requests on the group
# bases; any other step keeps DraftOutput.num_valid = 0 (plain decode), exactly as the single-user plan's multi-row steps
SPEC_MULTI_ENV = "GLM53_SPEC_MULTI"
# GLM53_SPEC_THROUGH_PREFILL (default 1; GLM53_SPEC_MULTI with the backend's partial groups, GLM53_SPEC_PARTIAL): the
# decoding users keep speculating while another request is mid-prefill (vLLM's chunked prefill: one 8,192-token chunk
# per prefill step, then up to 8 interleaved decode steps). The prefilling request holds a live generator slot but no
# decode row: it stays OUT of the step as an idle group base (Glm53Generator.spec_enter idle=: its group inactive --
# positions -1, KDA masks 0, record c -1 -- so none of its KDA / MLA / DSA / MTP state is written) and joins at its
# prefill end (the seed or the next proposal re-enters with it). 0: a live slot without a decode row declines every
# step for every user (F46: every interleaved decode of a multi-chunk prefill was a plain 1-token step).
SPEC_THRU_PF_ENV = "GLM53_SPEC_THROUGH_PREFILL"


def spec_enabled(env=os.environ) -> bool:
    """Stage 17 single-user speculation through the plugin's contract (SPEC_DECODE_CONTRACT.md, method custom_class
    with the model-owned drafter): GLM53_STACK_VLLM_SPEC=1 (default off) with GLM53_SPEC_K = K > 0 (the backend builds
    the MTP speculative step: tt/spec_mtp.py; GLM53_SPEC_ON_SHARD=1 on the 8x4 shard)."""
    return env.get(SPEC_ENV, "0") == "1" and int(env.get("GLM53_SPEC_K", "0") or 0) > 0


SPEC = spec_enabled()
# GLM53_SPEC_SAMPLED=1 (default off; needs the device sampler, DEVICE_TOP_K > 1): the verify answers with the device
# sampler's draw per candidate column under each row's own temperature / top-k / top-p / seed, so the plugin's id walk is
# exact rejection sampling against the MTP layer's greedy drafts and SAMPLED requests speculate too
# (SPEC_DECODE_CONTRACT.md: spec_ids_are_sampled; penalised rows stay plain, the plugin's rule). The served AgentX traffic
# is sampled (vLLM takes temperature 1.0 / top_p 0.95 from the checkpoint's generation_config): greedy-only speculation
# never engages there (MTP AgentX 2026-11-12: 87 fused verifies vs 76,364 declines). It needs the backend's sampled verify
# head (Glm53Generator.spec_samples(); tt/spec_mtp.py head_clone is top-1 today): the adapter refuses to start with the
# knob on and a greedy verify head -- it would answer sampled rows with the target argmax.
SPEC_SAMPLED = SPEC and DEVICE_TOP_K > 1 and os.environ.get("GLM53_SPEC_SAMPLED", "0") == "1"
# GLM53_SPEC_DEVICE_MASK=1 (default off; vllm-tt-plugin #380: SPEC_DECODE_CONTRACT.md 4j, supports_spec_device_mask): a
# verify whose rows carry a token control (structured output, allowed_token_ids, bad_words, a pending min_tokens) stays an
# argmax_ids verify. decode_forward(spec_mode="argmax_ids", defer_device_sampling=True) holds it; sample_deferred_decode
# maps each constrained row's per-column mask onto the verify head's rows (user u's column j = verify row u (K + 1) + j:
# tt/spec_mtp.py head_clone(mask=True), kernels/mk/topk.hpp MK_TOPK_MASK) and runs ONE device step (never a
# GLM53_SPEC_STEPS_PER_CALL chain), the verify head's flags cleared behind it: every column draws from the masked target
# (a greedy row: the masked argmax), the MTP drafts stay unmasked. Needs the sampled verify (GLM53_SPEC_SAMPLED: the plugin
# requires spec_ids_are_sampled) and the decode head's mask (GLM53_DEVICE_GRAMMAR: a held verify that cannot run as the
# fused step falls back to the ordinary decode of column 0, masked there).
SPEC_DEVICE_MASK_ENV = "GLM53_SPEC_DEVICE_MASK"


def spec_device_mask_enabled(env=os.environ) -> bool:
    """supports_spec_device_mask: GLM53_SPEC_DEVICE_MASK=1 on a speculating launch with the sampled verify
    (GLM53_SPEC_SAMPLED=1) and the device grammar's head mask (GLM53_DEVICE_GRAMMAR=1), on the device sampler. The
    knobs come from ``env``; the sampler bound is DEVICE_TOP_K, fixed at import (the mesh shape and
    GLM53_STACK_DEVICE_SAMPLING), as SPEC_SAMPLED and DEVICE_GRAMMAR read it"""
    return (
        spec_enabled(env)
        and DEVICE_TOP_K > 1
        and env.get("GLM53_SPEC_SAMPLED", "0") == "1"
        and env.get("GLM53_DEVICE_GRAMMAR", "0") == "1"
        and env.get(SPEC_DEVICE_MASK_ENV, "0") == "1"
    )


SPEC_DEVICE_MASK = spec_device_mask_enabled()


def spec_multi_gate(live, bases, speculable: dict, no_spec, room: bool, *, partial: bool = False, idle=()):
    """GLM53_SPEC_MULTI's step gate -> the group bases that speculate this step (sorted), or None (a plain decode).
    v1 (``partial`` False: batch 2's fixed G): the live generator slots are exactly the G group bases. ``partial`` (the
    backend's Glm53Generator.spec_partial_groups(): an inactive group's verify rows skipped on device, a joining group
    seeded alone): any non-empty subset of the bases. Either way every speculating slot is speculable (greedy, or
    sampled under spec_ids_are_sampled) and allowed (not in ``no_spec``: a prefix-attached (without MTP snapshots) / failed image request), and every
    user's next step fits (``room``: GLM53_SPEC_MAX_CTX); a live slot off the bases declines the step for everyone (one
    launch serves every live row). ``idle`` (partial only, GLM53_SPEC_THROUGH_PREFILL): live slots that do not decode
    (a request mid-prefill) -- they stay out of the speculation, each on a base (its group inactive), and the others
    speculate; v1 declines with any"""
    live, bases = sorted(int(v) for v in live), sorted(int(v) for v in bases)
    idle = {int(v) for v in idle} & set(live)
    act = [s for s in live if s not in idle]
    if not bases or not act or not room:
        return None
    if partial:
        if not set(live) <= set(bases):  # (an idle slot too: off the bases it would sit on a group's candidate row)
            return None
    elif idle or live != bases:
        return None
    if any(not speculable.get(s, False) or s in no_spec for s in act):
        return None
    return act


SPEC_ASYNC_ENV = "GLM53_STACK_VLLM_SPEC_ASYNC"


def spec_async_enabled(env=os.environ, async_decode: bool | None = None) -> bool:
    """``supports_async_spec_decode`` (SPEC_DECODE_CONTRACT.md 4c): GLM53_STACK_VLLM_SPEC_ASYNC=1 (default off) on a
    speculating launch that also declares the ordinary async decode (``supports_async_decode``: the resident-input
    chain) -- the profile may then keep vLLM's async scheduling. A verify submitted with ``read_from_device=False``
    returns ``SpecReadback`` (the step replayed, its record's copy enqueued behind it): ``read_decode_output`` hands
    the record's event to the plugin, ``process_decode_output_host`` completes it into the ``[B, 1+K]`` argmax ids at
    the plugin's finalize, before the accept walk; every speculation entry point completes an outstanding one first."""
    a = ASYNC_DECODE if async_decode is None else bool(async_decode)
    return spec_enabled(env) and a and env.get(SPEC_ASYNC_ENV, "0") == "1"


SPEC_ASYNC = spec_async_enabled()

# GLM53_SPEC_STEPS_PER_CALL = M (default 1: unchanged): a served verify runs up to M device speculative steps back to back
# (Glm53Generator.spec_step_chain: each ONE trace replay, verify + accept + draft on the device, step j + 1 verifying the
# bonus and drafts step j left there -- no host input between them) and answers with every step's committed tokens at
# once, in the contract's fused_sample mode (the device accepted already). The plugin's effective_k becomes
# M (K + 1) - 1, so its verify block and the scheduler's lookahead (effective_k + 1 = M (K + 1) KV slots past the step's
# own tokens) cover the M steps' positions; the drafter still proposes the device's K drafts. One vLLM step (scheduler +
# accept walk + input build + record wait: F24 measured +4.4 ms per served spec step at 1M) per M device steps, the same
# tokens as M separate steps (vLLM truncates a commit at a stop token / max_tokens). Synchronous scheduling only.
STEPS_ENV = "GLM53_SPEC_STEPS_PER_CALL"


def spec_steps_per_call(env=os.environ) -> int:
    """GLM53_SPEC_STEPS_PER_CALL (default 1): the device speculative steps one served verify may chain"""
    m = int(env.get(STEPS_ENV, "1") or 1)
    if m < 1:
        raise ValueError(f"{STEPS_ENV}={m}: at least 1")
    return m


def spec_plugin_k(K: int, m: int) -> int:
    """the plugin's effective_k for K drafts per device step and m steps per call: m (K + 1) - 1 (m = 1: K)"""
    return int(m) * (int(K) + 1) - 1


def mtp_fill_ids(row, end: int, *, final: bool, next_token=None, vocab: int | None = None) -> torch.Tensor:
    """the ids one prefill row's MTP-cache fill is armed with (StackBackend.arm_mtp_prefill; pure): the row's history
    through its chunk end `end`, plus -- for a chunk that does not end the prompt -- the NEXT chunk's first token. MTP
    position p takes the token at p + 1 (generator.mtp_prefill_span fills [s, min(e, L - 1)) of an L-id history), so
    the chunk's last row e - 1 is filled only when token e is known; armed with ``row[:e]`` alone the in-trace fill
    wrote that row with token 0 into a real page (mtp_fill_inputs) and no later chunk rewrote it: a wrong MTP row every
    8,192 positions of a chunked prompt, and in every snapshot taken at a chunk end. The token is ``next_token`` (the
    plugin's ``next_token_ids`` entry, model_capabilities ``prefill_next_token_ids``: >= 0 for an intermediate chunk,
    -1 for a final one), else the row's own history past `end` when the call carries it (an exact split's head-less
    inner call, a shorter row of a multi-row step) and the chunk is not known to be final (``final``: a device-sampled
    call holds final chunks only). A final chunk stops at `end`: its last row L - 1 is the seed's. A token outside the
    vocabulary is never embedded (the history stops at `end`)."""
    row = torch.as_tensor(row).reshape(-1).to(torch.int64)
    e = int(end)
    if next_token is not None:
        nt = int(next_token)
    elif not final and e < int(row.numel()):
        nt = int(row[e])
    else:
        nt = -1
    if nt < 0 or (vocab is not None and nt >= int(vocab)):
        return row[:e]
    return torch.cat([row[:e], torch.tensor([nt], dtype=torch.int64)])


def fused_sample_block(recs: list, r, B: int, W: int, pad: int) -> tuple:
    """a chain's records (Glm53Generator.spec_step_chain, step order) -> the fused_sample verify's
    ``accepted_token_ids [B, W]`` (a speculating row: every step's committed tokens a[0..n] in order, then ``pad``;
    any other row: 0 then ``pad``, count 1 -- the argmax_ids answer's padding row), ``accepted_counts [B]`` and the
    committed count per user (r = {plugin row: group base} with records {base: record} -> {base: count}; r = the
    lone plugin row -> its count). Pure."""
    ids = torch.full((int(B), int(W)), int(pad), dtype=torch.int32)
    ids[:, 0] = 0
    counts = torch.ones(int(B), dtype=torch.int32)
    rows = list(r.items()) if isinstance(r, dict) else [(r, None)]
    total = {}
    for i, g in rows:
        toks = []
        for rec in recs:
            x = rec if g is None else rec[g]
            toks += [int(v) for v in x["a"][: int(x["n"]) + 1]]
        if not toks or len(toks) > int(W):
            raise ValueError(f"plugin row {i}: {len(toks)} committed tokens for a {W}-column fused_sample block")
        ids[i, : len(toks)] = torch.tensor(toks, dtype=torch.int32)
        counts[i] = len(toks)
        total[g] = len(toks)
    return ids, counts, (total if isinstance(r, dict) else total[None])


# GLM53_STACK_SPEC_TIMING=1 (default off): the served step's host decomposition. Every decode_forward (a verify or an
# ordinary decode) and prefill_forward of the adapter is timed, and the gap between the adapter's consecutive calls
# (= vLLM's scheduler + the plugin's accept walk / output processing / input build, i.e. everything outside the model)
# is charged to the call that follows it; the fused step is split into the backend's submit (replay enqueue + record
# copy) and collect (device wait + record parse). Every 256 (GLM53_STACK_SPEC_TIMING_EVERY) decode calls: "GLM53 stack spec timing: ..." per-step means,
# then "GLM53 stack prefill phases: ..." -- each prefill call's pieces (F28): the scheduler's hit confirmation (in the
# outside), the attach plan (prefix keys + entry pick), the host-tier restore, the page-table rows, the MTP-fill arm,
# the TP chunk = [attach copy (the snapshot's DSA pools into the slot), inputs, MTP-fill inputs, launch, snapshot copy,
# device wait + reads], the snapshot commit, the MTP seed (and, split out of the plan and of the rest, the host-tier
# spills and the adapter's speculation leave / slot admission / speculation admit); every prefill call that attaches a
# snapshot (a warm turn) also logs its own "GLM53 stack warm prefill: ..." line. GLM53_STACK_SPEC_TIMING=2: the same,
# and the attach copy is synchronized (its device time, not only its enqueue; one extra device sync per attached row).
SPEC_TIMING = os.environ.get("GLM53_STACK_SPEC_TIMING", "0") in ("1", "2")
SPEC_TIMING_SYNC = os.environ.get("GLM53_STACK_SPEC_TIMING", "0") == "2"
# GLM53_STACK_SPEC_TIMING_EVERY (default 256): decode calls per "GLM53 stack spec timing" window (a short window splits a
# served bench by its legs: each window line carries its wall-clock timestamp)
SPEC_TIMING_EVERY = max(1, int(os.environ.get("GLM53_STACK_SPEC_TIMING_EVERY", "256") or 256))


class _SpecTiming:
    """the per-window accumulators of GLM53_STACK_SPEC_TIMING (one adapter; the engine thread drives every call)"""

    KEYS = ("outside", "adapter", "submit", "collect", "prefill", "seed", "lead", "pages", "rest", "deferred")
    # the prefill call's pieces (seconds while an outermost prefill_forward runs; "confirm" = the scheduler's, outside)
    PHASES = (
        "confirm",
        "plan",
        "restore",
        "page_rows",
        "mtp_arm",
        "chunk",
        "copy_in",
        "inputs",
        "mtp_write",
        "launch",
        "copy_out",
        "commit",
        "seed",
        "spill",
        "spill_r",
        "spec_stop",
        "admit",
        "spec_admit",
    )

    def __init__(self):
        self.last_exit = None
        self.depth, self.stage, self.call, self.confirm_since = 0, "pre", None, 0.0
        self.restoring = False  # (a host-tier restore runs: its own reserve's spills are part of it)
        self.reset()

    def reset(self):
        self.sum = {k: 0.0 for k in self.KEYS}
        self.n = {"decode": 0, "fused": 0, "fallback": 0, "prefill": 0, "seed": 0, "outside_pf": 0, "steps": 0,
                  "chains": 0, "refreshes": 0, "deferrals": 0}  # fmt: skip
        self.pf_outside = 0.0
        self.ph = {k: 0.0 for k in self.PHASES}
        self.pf_rows = self.pf_attaches = 0

    def add(self, label: str, dt: float) -> None:
        """a prefill piece's seconds -> the window's sums and the running call's record"""
        self.ph[label] += dt
        if self.call is not None:
            self.call[label] = self.call.get(label, 0.0) + dt

    @staticmethod
    def split(ph: dict, total: float, n: int) -> str:
        """one prefill call's (or a window's per-call mean) pieces, ms"""
        n = max(1, n)
        ms = lambda k: 1e3 * ph.get(k, 0.0) / n  # noqa: E731
        inner = ("copy_in", "inputs", "mtp_write", "launch", "copy_out")
        dev = ph.get("chunk", 0.0) - sum(ph.get(k, 0.0) for k in inner)
        other = total - sum(ph.get(k, 0.0) for k in ("plan", "page_rows", "mtp_arm", "chunk", "commit", "seed"))
        return (
            f"attach plan {1e3 * (ph.get('plan', 0.0) - ph.get('restore', 0.0) - ph.get('spill', 0.0)) / n:.1f} "
            f"(host-tier restore {ms('restore'):.1f}, of it spills {ms('spill_r'):.1f}) + spills {ms('spill'):.1f} + page "
            f"rows {ms('page_rows'):.1f} + MTP arm {ms('mtp_arm'):.1f} + chunk "
            f"{ms('chunk'):.1f} [attach copy {ms('copy_in'):.1f} ({'device, synced' if SPEC_TIMING_SYNC else 'enqueue'}), "
            f"inputs {ms('inputs'):.1f}, MTP fill inputs {ms('mtp_write'):.1f}, launch {ms('launch'):.1f}, snapshot copy "
            f"{ms('copy_out'):.1f}, device wait + reads {1e3 * dev / n:.1f}] + commit {ms('commit'):.1f} + seed "
            f"{ms('seed'):.1f} + other {1e3 * other / n:.1f} ms [spec stop {ms('spec_stop'):.1f}, admit "
            f"{ms('admit'):.1f}, spec admit {ms('spec_admit'):.1f}]"
        )

    def gap(self, now, prefill=False):
        if self.last_exit is not None:
            g = now - self.last_exit
            if prefill:
                self.pf_outside += g
                self.n["outside_pf"] += 1
            else:
                self.sum["outside"] += g

    def report(self, stats):
        n = max(1, self.n["decode"])
        ms = lambda k, d=n: 1e3 * self.sum[k] / max(1, d)  # noqa: E731
        steps = max(1, self.n["steps"])  # (device spec steps: GLM53_SPEC_STEPS_PER_CALL chains several per fused call)
        logger.info(
            f"GLM53 stack spec timing ({self.n['decode']} decode calls: {self.n['fused']} fused, {self.n['fallback']} "
            f"fallback / ordinary; {self.n['steps']} device spec steps): per decode call outside (vLLM + plugin) "
            f"{ms('outside'):.2f} ms, adapter {ms('adapter'):.2f} ms, submit {ms('submit', steps):.2f} ms, collect "
            f"(device wait + read) {ms('collect', steps):.2f} ms per device spec step; prefill calls {self.n['prefill']} "
            f"mean {ms('prefill', max(1, self.n['prefill'])):.1f} ms (+ {1e3 * self.pf_outside / max(1, self.n['outside_pf']):.2f} "
            f"ms outside before each); seeds {self.n['seed']} mean {ms('seed', max(1, self.n['seed'])):.1f} ms; "
            f"spec {stats}"
        )  # fmt: skip
        if self.n["chains"]:  # (GLM53_SPEC_STEPS_PER_CALL: Glm53Generator.spec_step_chain's marks)
            c = self.n["chains"]
            logger.info(
                f"GLM53 stack spec chain lead-in ({c} chains, {self.n['refreshes']} page-table refreshes): before the "
                f"first replay {1e3 * self.sum['lead'] / c:.2f} ms per chain (device idle; page-row write "
                f"{1e3 * self.sum['pages'] / c:.2f} ms), after it {1e3 * self.sum['rest'] / c:.2f} ms per chain (the "
                f"other replays + record copies, overlapping the device; page-row writes deferred behind the first "
                f"replay {self.n['deferrals']}, {1e3 * self.sum['deferred'] / max(1, self.n['deferrals']):.2f} ms each)"
            )
        if self.n["prefill"]:
            n = self.n["prefill"]
            logger.info(
                f"GLM53 stack prefill phases ({n} prefill calls, {self.pf_rows} rows, {self.pf_attaches} snapshot "
                f"attaches; per call): total {1e3 * self.sum['prefill'] / n:.1f} ms = "
                f"{self.split(self.ph, self.sum['prefill'], n)}; scheduler hit confirmation "
                f"{1e3 * self.ph['confirm'] / n:.1f} ms (inside the outside)"
            )
        self.reset()


def _install_spec_timing(cls):
    """wrap the adapter's entry points (GLM53_STACK_SPEC_TIMING=1); the generator's spec_step_submit / collect are
    wrapped per instance at the first timed verify"""
    pc = time.perf_counter

    def timer(self):
        t = getattr(self, "_spec_timing", None)
        if t is None:
            t = self._spec_timing = _SpecTiming()
        return t

    def wrap_gen(self, t):
        g = self.gen
        if getattr(g, "_spec_timing_wrapped", False):
            return
        sub, col = g.spec_step_submit, g.spec_step_collect

        def submit(*a, **k):
            t0 = pc()
            try:
                return sub(*a, **k)
            finally:
                t.sum["submit"] += pc() - t0

        def collect(*a, **k):
            t0 = pc()
            try:
                return col(*a, **k)
            finally:
                t.sum["collect"] += pc() - t0

        g.spec_step_submit, g.spec_step_collect = submit, collect
        chain = getattr(g, "spec_step_chain", None)
        if chain is not None:  # (GLM53_SPEC_STEPS_PER_CALL: the replays + record copies = submit, its collects counted)

            def chained(*a, **k):
                t0, c0 = pc(), t.sum["collect"]
                r0 = int(g.counters.get("page_table_refresh", 0))
                try:
                    return chain(*a, **k)
                finally:
                    t.sum["submit"] += (pc() - t0) - (t.sum["collect"] - c0)
                    mk = getattr(g, "chain_marks", None)  # (t0, page-row seconds, first replay enqueued, submitted)
                    if mk is not None and mk[0] >= t0:
                        t.n["chains"] += 1
                        t.n["refreshes"] += int(g.counters.get("page_table_refresh", 0)) - r0
                        t.sum["lead"] += mk[2] - mk[0]
                        t.sum["pages"] += mk[1]
                        t.sum["rest"] += mk[3] - mk[2]
                        if len(mk) > 4 and mk[4] > 0:  # (GLM53_SPEC_PT_DEFER: the write behind the first replay)
                            t.n["deferrals"] += 1
                            t.sum["deferred"] += mk[4]

            g.spec_step_chain = chained
        g._spec_timing_wrapped = True

    def wrap_prefill(self, t):
        """the prefill path's pieces, per instance and once (the objects exist at the first prefill call): their host
        seconds accumulate while an outermost prefill_forward runs (t.depth > 0; the decode paths share some of them)"""
        if getattr(self, "_pf_timing_wrapped", False):
            return
        self._pf_timing_wrapped = True
        be = getattr(getattr(self, "gen", None), "backend", None)
        tpp = getattr(be, "tpp", None)

        def wrap(obj, name, label, stage=None):
            f = getattr(obj, name, None) if obj is not None else None
            if not callable(f):
                return

            def w(*a, **k):
                if t.depth <= 0:
                    return f(*a, **k)
                if stage is not None:
                    t.stage = stage
                t0 = pc()
                try:
                    return f(*a, **k)
                finally:
                    if label is not None:
                        t.add(label, pc() - t0)

            setattr(obj, name, w)

        wrap(getattr(self, "prefix", None), "plan", "plan")
        wrap(getattr(self, "prefix", None), "commit", "commit")
        pfx = getattr(self, "prefix", None)
        rst = getattr(pfx, "_restore", None)
        if callable(rst):  # (inside the attach plan; a spill its own reserve triggers counts as the restore's)

            def restore_t(*a, **k):
                if t.depth <= 0:
                    return rst(*a, **k)
                t0, t.restoring = pc(), True
                try:
                    return rst(*a, **k)
                finally:
                    t.restoring = False
                    t.add("restore", pc() - t0)

            pfx._restore = restore_t
        st = getattr(pfx, "store", None)
        sf = getattr(st, "spill_fn", None)
        if callable(sf):  # (the store calls the hook it was given: StackPrefixCache._host_tier's self._spill)

            def spill_t(*a, **k):
                if t.depth <= 0:
                    return sf(*a, **k)
                t0 = pc()
                try:
                    return sf(*a, **k)
                finally:
                    t.add("spill_r" if t.restoring else "spill", pc() - t0)

            st.spill_fn = spill_t
        wrap(self, "_spec_stop", "spec_stop")
        wrap(self, "_admit", "admit")
        wrap(self, "_spec_admit", "spec_admit")
        wrap(getattr(self, "gen", None), "_write_page_rows", "page_rows")
        wrap(be, "arm_mtp_prefill", "mtp_arm")
        wrap(be, "_prefill_chunk_tp", "chunk", stage="pre")
        wrap(tpp, "prefill", None, stage="pre")
        wrap(tpp, "write_inputs", "inputs")
        wrap(tpp, "_mtp_write", "mtp_write")
        wrap(tpp, "replay", "launch", stage="post")
        so = getattr(be, "slot_ops", None)
        run = getattr(so, "run", None)
        if callable(run):  # the TP chunk's DSA pool copies: before the replay = the attach, after = the snapshot

            def run_t(*a, **k):
                if t.depth <= 0:
                    return run(*a, **k)
                t0 = pc()
                try:
                    out = run(*a, **k)
                    if SPEC_TIMING_SYNC and t.stage == "pre" and tpp is not None:
                        import ttnn

                        ttnn.synchronize_device(tpp.mesh)
                    return out
                finally:
                    t.add("copy_in" if t.stage == "pre" else "copy_out", pc() - t0)

            so.run = run_t

    def _rows_of(a, k) -> tuple:
        """(rows, (min, max) start, (min, max) end) of a prefill call's arguments (best effort)"""
        try:
            tok = a[0] if a else k.get("tokens")
            rows = int(tok.shape[0]) if tok.dim() > 1 else 1
        except Exception:  # noqa: BLE001
            return 0, None, None

        def span(v):
            if v is None:
                return None
            v = [int(x) for x in torch.as_tensor(v).reshape(-1).tolist()]
            return (min(v), max(v)) if v else None

        return rows, span(k.get("start_pos")), span(k.get("prompt_lens"))

    dec, pf, seed = cls.decode_forward, cls.prefill_forward, cls._spec_seed
    conf = cls.confirm_prefix_cache_hit

    def decode_forward(self, *a, **k):
        t = timer(self)
        t0 = pc()
        t.gap(t0)
        if getattr(self, "spec", False) and getattr(self, "gen", None) is not None:
            wrap_gen(self, t)
        f0, s0, c0 = self.spec_stats["fused"], t.sum["submit"], t.sum["collect"]
        try:
            return dec(self, *a, **k)
        finally:
            t1 = pc()
            fused = self.spec_stats["fused"] > f0
            t.n["steps"] += self.spec_stats["fused"] - f0
            t.n["decode"] += 1
            t.n["fused" if fused else "fallback"] += 1
            t.sum["adapter"] += (t1 - t0) - (t.sum["submit"] - s0) - (t.sum["collect"] - c0)
            t.last_exit, t.confirm_since = t1, 0.0
            if t.n["decode"] >= SPEC_TIMING_EVERY:
                t.report(dict(self.spec_stats))

    def prefill_forward(self, *a, **k):
        t = timer(self)
        t0 = pc()
        if t.depth > 0:  # the exact split's inner call (GLM53_STACK_PREFIX_EXACT): part of its outer call
            t.depth += 1
            try:
                return pf(self, *a, **k)
            finally:
                t.depth -= 1
        gap = 0.0 if t.last_exit is None else t0 - t.last_exit
        conf_before = t.confirm_since
        t.gap(t0, prefill=True)
        wrap_prefill(self, t)
        pfx = getattr(self, "prefix", None)
        att0 = int(pfx.stats.get("attaches", 0)) if pfx is not None else 0
        t.call, t.stage, t.depth = {}, "pre", 1
        try:
            return pf(self, *a, **k)
        finally:
            t.depth = 0
            t1 = pc()
            t.n["prefill"] += 1
            t.sum["prefill"] += t1 - t0
            t.last_exit, t.confirm_since = t1, 0.0
            rows, st, en = _rows_of(a, k)
            att = int(pfx.stats.get("attaches", 0)) - att0 if pfx is not None else 0
            t.pf_rows += rows
            t.pf_attaches += att
            if att > 0:  # a warm turn (a snapshot attach): its own line
                logger.info(
                    f"GLM53 stack warm prefill (rows {rows}, snapshot attaches {att}, starts {st}, ends {en}): total "
                    f"{1e3 * (t1 - t0):.1f} ms = {t.split(t.call, t1 - t0, 1)}; before it: outside "
                    f"{1e3 * gap:.1f} ms (scheduler hit confirmation {1e3 * conf_before:.1f} ms)"
                )
            t.call = None

    def _spec_seed(self, *a, **k):
        t = timer(self)
        t0 = pc()
        try:
            return seed(self, *a, **k)
        finally:
            dt = pc() - t0
            t.n["seed"] += 1
            t.sum["seed"] += dt
            if t.depth > 0:
                t.add("seed", dt)

    def confirm_prefix_cache_hit(self, *a, **k):
        t = timer(self)
        t0 = pc()
        try:
            return conf(self, *a, **k)
        finally:
            dt = pc() - t0
            t.ph["confirm"] += dt
            t.confirm_since += dt

    cls.decode_forward, cls.prefill_forward, cls._spec_seed = decode_forward, prefill_forward, _spec_seed
    cls.confirm_prefix_cache_hit = confirm_prefix_cache_hit
    return cls


@dataclasses.dataclass
class SpecReadback:
    """A deferred verify's answer (``VerifyOutput.argmax_ids`` of a ``read_from_device=False`` fused step): the
    generator's ``SpecPending`` plus the plugin row it answers; ``ids`` once completed (``_spec_collect``)."""

    handle: object
    row: int
    B: int
    W: int
    ids: torch.Tensor | None = None


def spec_plan_for(max_num_seqs: int, requested_k: int, types: dict, env=os.environ):
    """The plugin's ``SpecPlan`` / ``SpecReject`` for one launch point (``GLM53StackForCausalLM.spec_plan``; pure): the
    backend's step drafts exactly K = GLM53_SPEC_K (num_speculative_tokens must be >= K; effective_k = K) for ONE live
    user in generator slot 0 of a build of width in [K + 1, 4] (GLM53_STACK_BUILD_B, default max_num_seqs:
    stack_build_b); ``k_by_rows`` ((1, K), (max_num_seqs, 1)) and
    ``DraftOutput.num_valid`` = 0 whenever more than one row is live keep every other step an ordinary decode;
    ``argmax_ids`` only (greedy: sampled rows decode plainly through ``supports_narrow_decode``), the drafter's state
    on device (no hidden feed: the step reads the head's h itself). GLM53_SPEC_STEPS_PER_CALL = M > 1: effective_k =
    M (K + 1) - 1 (num_speculative_tokens must reach it), every k_by_rows cap k -> M (k + 1) - 1, ``fused_sample``
    (the verify chains up to M device steps and returns their committed tokens; synchronous scheduling), and with
    GLM53_SPEC_DEVICE_MASK (spec_device_mask_enabled) ``argmax_ids`` beside it: the plugin asks for ``fused_sample``
    where it is offered and for one token-masked ``argmax_ids`` verify (one device step) on a step whose rows carry a
    token mask.
    GLM53_SPEC_MULTI: the multi-user caps of the BUILD's rows (spec_multi_k_by_rows(K, max_num_seqs, full=build): 8
    live users x 1 draft on the 16-row build under max_num_seqs 8); refused when the primary step's G (K + 1) or
    GLM53_SPEC_MULTI_ALT's G' (K' + 1) verify rows exceed the build, or the build exceeds GLM53_SPEC_MULTI_W (16)."""
    if not spec_enabled(env):
        return types["SpecReject"](reason=f"{SPEC_ENV}=1 with GLM53_SPEC_K > 0 enables the stack's speculative step")
    K = int(env.get("GLM53_SPEC_K"))
    B, req = int(max_num_seqs), int(requested_k)
    try:
        Bb = stack_build_b(B, env)  # the device build width (GLM53_STACK_BUILD_B, default max_num_seqs)
    except ValueError as e:
        return types["SpecReject"](reason=str(e))
    M = spec_steps_per_call(env)
    Kp, modes = spec_plugin_k(K, M), (("fused_sample",) if M > 1 else ("argmax_ids",))
    if M > 1 and spec_device_mask_enabled(env):  # (a token-masked verify: one argmax_ids step, never a chain)
        modes = ("fused_sample", "argmax_ids")
    if M > 1 and env.get(SPEC_ASYNC_ENV, "0") == "1":
        return types["SpecReject"](reason=f"{STEPS_ENV}={M} chains device steps in a synchronous verify only "
                                   f"({SPEC_ASYNC_ENV}=1 defers one step's readback)")  # fmt: skip
    if req < Kp:
        return types["SpecReject"](
            reason=f"the stack's speculative step drafts exactly K = {K} (GLM53_SPEC_K)"
            + (f", {M} steps per verify ({STEPS_ENV}): effective_k {Kp}" if M > 1 else "")
            + f"; num_speculative_tokens {req}",
            supported_k=(Kp,),
        )
    if env.get(SPEC_MULTI_ENV, "0") == "1":
        from models.autoports.zai_org_glm_5_3_flash.tt.generator import (
            spec_multi_alt,
            spec_multi_groups,
            spec_multi_k_by_rows,
        )

        W = int(env.get("GLM53_SPEC_MULTI_W", "16") or 16)  # the widest build the multi-user steps serve
        if not K + 1 <= Bb <= W:
            return types["SpecReject"](
                reason=f"{SPEC_MULTI_ENV}=1: build width {Bb} (max_num_seqs {B}, {BUILD_B_ENV}) outside [K + 1, {W}] "
                "(the multi-user steps' verify width)",
                supported_k=tuple(k for k in (1, 2, 3) if k + 1 <= Bb) if Bb <= W else (),
            )
        try:  # (the backend's own checks of these knobs, here as a refusal: spec_plan never raises)
            G, alt = spec_multi_groups(env), spec_multi_alt(env)
        except (AssertionError, ValueError) as e:
            return types["SpecReject"](reason=f"{SPEC_MULTI_ENV}=1: {e}")
        # the steps' verify rows must be rows of the build (spec_mtp.py: G (K + 1) <= max_batch)
        over = [f"GLM53_SPEC_MULTI_USERS {G} x (K {K} + 1) = {G * (K + 1)}"] if G * (K + 1) > Bb else []
        alt_over = alt is not None and alt[0] * (alt[1] + 1) > Bb
        if alt_over:
            over.append(
                f"GLM53_SPEC_MULTI_ALT {alt[0]}:{alt[1]} -> {alt[0]} x ({alt[1]} + 1) = {alt[0] * (alt[1] + 1)}"
            )
        if over:
            return types["SpecReject"](
                reason=f"{SPEC_MULTI_ENV}=1: {'; '.join(over)} verify rows > the {Bb}-row build ({BUILD_B_ENV}, "
                f"default max_num_seqs {B})",
                supported_k=() if alt_over else tuple(k for k in (1, 2, 3) if G * (k + 1) <= Bb),
            )
        return types["SpecPlan"](
            effective_k=Kp,
            lanes_per_request=1,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=modes,
            drafter_state="internal",
            supports_narrow_decode=True,
            k_by_rows=tuple((rows, spec_plugin_k(k, M)) for rows, k in spec_multi_k_by_rows(K, B, Bb)),
        )
    if not K + 1 <= Bb <= SPEC_MAX_ROWS:
        ok = tuple(k for k in (1, 2, 3) if k + 1 <= Bb) if Bb <= SPEC_MAX_ROWS else ()
        return types["SpecReject"](
            reason=f"max_num_seqs {B} (build width {Bb}): the speculative step verifies K + 1 = {K + 1} rows on a build "
            f"<= {SPEC_MAX_ROWS} rows",
            supported_k=ok,
        )
    return types["SpecPlan"](
        effective_k=Kp,
        lanes_per_request=1,
        extra_bytes_per_seq=0,
        extra_bytes_per_token=0,
        accept_modes=modes,
        drafter_state="internal",
        supports_narrow_decode=True,
        k_by_rows=((1, Kp), (B, 1)) if B > 1 else (),
    )


def _fabric_capability() -> dict | None:
    """``model_capabilities["fabric_config"]`` (MODEL_CAPABILITIES.md:126; merged into ``ttnn.set_fabric_config(**kw)``
    by worker.py:994-1010): ``config`` from ``stack_model.serving_fabric_config`` (FABRIC_1D, the fabric every stack
    row was validated with -- the EP all-to-all and the sharded pool's streams, GLM53_FABRIC=1d) plus the relaxed-init
    ``reliability_mode`` and the maximum-payload ``router_config`` of ``tt/mesh.py::mesh_device_params`` (what the e2e
    test's device fixture set), the keys ``generator_vllm._fabric_capability`` declares. Built only in a process that
    already imported ttnn (the plugin does before it resolves the model class): importing this module stays ttnn-free.
    """
    if "ttnn" not in sys.modules:
        if "vllm" not in sys.modules:  # a host process (the host test keeps this module ttnn-free)
            return None
        import ttnn  # noqa: F401  (a vLLM process: the validated fabric must reach the plugin before it opens the mesh)
    # no fallback: a failure here must stop the launch (the plugin's hardware default on a Blackhole Galaxy is the 2D
    # torus, a fabric the stack was never validated on), so the exception propagates
    from models.autoports.zai_org_glm_5_3_flash.tt.stack_model import serving_fabric_config
    from models.demos.glm53_flash.tt.mesh import mesh_device_params

    out = dict(serving_fabric_config())
    params = mesh_device_params(*_mesh_shape_from_env())
    if "reliability_mode" in params:
        out["reliability_mode"] = params["reliability_mode"]
    if "fabric_router_config" in params:
        out["router_config"] = params["fabric_router_config"]
    return out


def cache_defaults(env=os.environ) -> dict:
    """The stack's caches under the serving launcher's per-model cache dir (tt-inference-server exports
    ``TT_CACHE_PATH``): the reference-format tile cache ``glm53_tile_cache_v3`` (built on the first boot, read
    afterwards: mk_sources.MkTileCacheSource) and the permuted expert copies ``glm53_fused_experts_cache``
    (ep_experts under GLM53_EP_KEEP_PERMUTED) -- unless the environment names other locations; nothing without
    TT_CACHE_PATH (the e2e test names its caches itself)."""
    root = env.get("TT_CACHE_PATH")
    if not root:
        return {}
    want = {
        "GLM53_MK_TILE_CACHE_V3": str(Path(root) / "glm53_tile_cache_v3"),
        "GLM53_FUSED_EXPERTS_CACHE": str(Path(root) / "glm53_fused_experts_cache"),
    }
    return {k: v for k, v in want.items() if not env.get(k)}


def prefix_cut_active() -> bool:
    """The in-pass prefix snapshot takes cuts: the prefix cache with its exact split (GLM53_STACK_PREFIX_EXACT,
    StackPrefixCache.exact_splits: the only source of cuts) and PREFIX_CUT (resolved at import: prefix_cut_default).
    PREFIX_CUT without the exact split is idle: nothing is set, nothing refused."""
    return bool(PREFIX_CACHE and PREFIX_EXACT and PREFIX_CUT)


def prefix_cut_env(env=os.environ) -> dict:
    """The in-pass prefix snapshot's settings the stack modules read from the environment when the backend is built:
    while it takes cuts (prefix_cut_active), GLM53_STACK_PREFIX_CUT=1 (the TP prefill's DSA rings at the cut,
    TPPrefill.ring_cut) and GLM53_PF_KDA_SNAPSHOT=1 (its KDA state at the cut) -- the keys the environment does not
    name (an explicit value wins; GLM53_PF_KDA_SNAPSHOT=0 under GLM53_STACK_PREFIX_CUT=1 is refused at launch).
    Nothing otherwise: without a cut the cut scan would run in every prefill replay for no snapshot."""
    if not prefix_cut_active():
        return {}
    want = {"GLM53_STACK_PREFIX_CUT": "1", "GLM53_PF_KDA_SNAPSHOT": "1"}
    return {k: v for k, v in want.items() if not env.get(k)}


def _snapshot_dir(hf_config, default_snapshot_dir) -> Path:
    """The checkpoint directory: the HF config's ``_name_or_path`` when it is a snapshot, else the default."""
    name = getattr(hf_config, "_name_or_path", "") or ""
    p = Path(name)
    if name and p.is_dir() and (p / "config.json").exists():
        return p
    return default_snapshot_dir()


def trim_page_rows(table) -> torch.Tensor:
    """The plugin's block table ``[B, blocks]`` (input_batch.py:789-808: zero past each row's live blocks; 0 is vLLM's
    null block, never allocated) -> the generator's negative-terminated rows: every column from the first zero at
    column >= 1 on becomes -1. ``Glm53Generator._write_page_rows`` cuts a row at its first negative entry; a zero
    there would be the null block in a covered column (``allocate_kv_cache(null_block=0)`` refuses it) and would also
    defeat the unchanged-row fast path (``_rows_unchanged`` wants a negative right after the coverage). Column 0 is
    kept as given: a live row never holds the null block there, and a dead row (``start_pos`` -1) is never read."""
    t = torch.as_tensor(table).to(torch.int64).clone()
    if t.dim() == 1:
        t = t[None]
    if t.shape[1] > 1:
        pad = (t[:, 1:] == 0).cumsum(dim=1) > 0
        t[:, 1:] = torch.where(pad, torch.full_like(t[:, 1:], -1), t[:, 1:])
    return t


def _full_blocks(row, start: int, end: int) -> list:
    """the physical blocks of a page-table ``row`` that lie wholly inside [start, end): the ones vLLM registers in its
    prefix cache as computed once a chunk reaches ``end``"""
    return [int(b) for b in row[-(-int(start) // BLOCK_SIZE) : int(end) // BLOCK_SIZE].tolist() if int(b) >= 0]


def row_params(sampling_params, r: int) -> SamplingParams:
    """Row ``r`` of the plugin's per-row lists (``TTSamplingParams``, model_input.py:69-84; on device-sampling calls
    the fields are lists, a None seed = vLLM gave none) -> the generator's ``SamplingParams``: temperature 0 or top_k 1
    is greedy (``is_greedy``: the head's argmax, the only device route of this adapter); vLLM's "no top-k" (0 / -1)
    becomes None. Every field is a per-row list on the plugin's object and only ``seed`` carries None (vLLM gave no
    seed), so a missing field or a short list is a contract break and raises (AttributeError / IndexError)."""
    t = float(sampling_params.temperature[r])
    k = int(sampling_params.top_k[r])
    p = float(sampling_params.top_p[r])
    seed = sampling_params.seed[r]
    # top_p <= 0 keeps only the most likely token (the plugin's sampling suite sends 0.0): a greedy row, never an
    # exception -- a ValueError here is raised inside the EngineCore and kills the engine for every request
    if p <= 0.0:
        t, p = 0.0, 1.0
    return SamplingParams(
        temperature=t,
        top_k=None if k <= 0 else k,
        top_p=min(p, 1.0),
        seed=None if seed is None or int(seed) < 0 else int(seed),
    )


def _is_host_output(out) -> bool:
    """async_decode.py:126-133 ``_is_host_decode_output``: a tensor or a tuple of tensors / None needs no read."""
    return isinstance(out, torch.Tensor) or (
        isinstance(out, tuple) and all(t is None or isinstance(t, torch.Tensor) for t in out)
    )


def resident_blocks(obm, blocks) -> bool:
    """Whether the logical blocks ``blocks`` (a page-table row's first columns, in column order) hold device content.
    The sequence-sharded pool (``Glm53Generator.dsa_shard_map``: tt/owner_blocks.py's OwnerBlockMap) keeps a cached
    block mapped to a physical block of its column's owner chip and evicts the least recently released ones when a chip
    runs dry: an evicted block has no mapping. On the replicated pool (None) vLLM's cached blocks are always resident.
    A null / missing entry (<= 0) never is."""
    for j, b in enumerate(int(v) for v in blocks):
        if b <= 0:
            return False
        if obm is not None:
            g = obm.physical(b)
            if g is None or g % obm.C != obm.owner(j):
                return False
    return True


HOST_BYTES_ENV_NAME = "GLM53_PREFIX_HOST_BYTES"


def _blob_bytes(blob) -> int:
    """bytes of a host-tier blob (export_snapshot's nested dicts / lists of tensors)"""
    if isinstance(blob, torch.Tensor):
        return int(blob.numel()) * int(blob.element_size())
    if isinstance(blob, dict):
        return sum(_blob_bytes(v) for v in blob.values())
    if isinstance(blob, (list, tuple)):
        return sum(_blob_bytes(v) for v in blob)
    return 0


class _PendingExport:
    """a host-tier blob still being assembled off the engine thread (GLM53_PREFIX_ASYNC_EXPORT): ``future`` -> the
    blob; ``bytes``: the admission bound it was registered with (StackPrefixCache._land swaps in the blob, its size);
    ``run``: the assembly itself (serialized), which a restore runs in place when the export is still queued"""

    __slots__ = ("future", "bytes", "run", "stale")

    def __init__(self, future, nbytes: int, run=None):
        self.future, self.bytes, self.run = future, int(nbytes), run
        # its entry left the host tier (evicted / replaced) before it landed: the thread skips the assembly
        # (finish.discard: wait for the reads, drop the copies) -- nobody reads the blob
        self.stale = False


class StackPrefixCache:
    """GLM53_STACK_PREFIX=1: the adapter's prefix cache -- tt/prefix_cache.py's ``PrefixStore`` bookkeeping over the
    backend's device snapshot pool (``GLM53_PREFIX_DEVICE_ENTRIES`` entries, the virtual slots max_batch + k). vLLM
    shares a cached prefix's latent pages (its block pool; ``Glm53Generator.shared_pages``); the KDA state and the DSA
    pooled keys / ring are per slot, so a hit needs a snapshot taken exactly at its position:
      snapshot  a prefill chunk that ends on the grid (the backend's prefill chunk, 8,192 tokens with the TP prefill:
                vLLM cuts long prompts there, ``prefill_chunk_alignment``) also writes the slot's state into a reserved
                pool entry inside its prefill trace (``snapshot_after``), registered under the chained hash of tokens
                [0, end) once the call returned; a prefix registered already is not snapshotted again; the store
                reuses its least recently used unread entry when the pool is full; above ``PREFIX_HEAD`` tokens a
                request keeps only its latest snapshot (the next turn of a conversation extends its whole prompt):
                its previous one is evicted when the next commits, unless a slot reads it or a prefill call holds it;
      confirm   (the plugin's scheduler, before it commits vLLM's hit) the longest registered position <= vLLM's
                proposal whose pages are still resident, else 0. Pure: the scheduler asks at every attempt to admit a
                waiting request, with no request identity and no abort notice, so an answer holds nothing -- a request
                deferred or aborted after it leaves the store as it was;
      hold      the prefill call that serves a hit holds its entry from the call's start to its return (``holding``):
                vLLM admits a request and runs its first chunk in one engine step, every eviction is a prefill call's
                (its reservations, restores, commits), and the engine thread (the uniproc executor, the only one the
                plugin admits a confirmer with) runs no other prefill call between the confirmation that admits the
                request and this one; inside the call, no other row's snapshot, host restore or exact-split call
                evicts the held entry;
      attach    a NEW request admitted at start > 0 (vLLM's num_computed_tokens = the confirmed position) starts from
                the entry (``prefix_attach``) on vLLM's cached blocks; without an entry at exactly that position or with
                a block of [0, start) evicted meanwhile it is prefilled from position 0 instead (the plugin passes the
                whole history; vLLM's accounting is unaffected);
      release   the request's slot detaches from its entry.
    Eviction (the pool is full): a DOMINATED entry first -- a conversation turn's snapshot once the request that attached
    it snapshotted further (its next turn resumes from the longer one; entries at or below ``PREFIX_HEAD``, the shared
    system / tool prefixes, never become dominated) -- else the least recently used unread entry. Host tier
    (``GLM53_PREFIX_HOST_BYTES`` > 0, opt-in): that LRU entry is exported to host RAM (``export_snapshot``, through the
    backend's state-export staging, allocated here before any capture) instead of dropped, when it covers at least
    ``GLM53_PREFIX_SPILL_MIN`` tokens (default 16,384; dominated entries are never spilled); ``confirm`` also answers
    with a host entry whose pages are resident, and ``plan`` imports it into a free device entry (``import_snapshot``)
    before the attach -- an idle conversation then resumes at its last snapshot instead of re-prefilling from 0.
    Image requests (GLM53StackForConditionalGeneration): the token-id key carries no pixels (every image row is the same
    ``<|image|>`` id), so an image request's key at n is also salted with each image item that starts below n
    (``prefix_cache.mm_key``: vLLM's item identifier -- the content hash, or the client's uuid, that vLLM's own block
    hashes carry -- and the placeholder range) -- ``confirm`` looks up an image prompt under those keys, ``plan``
    attaches and snapshots the rows its caller names in ``mm`` under them; ``resume_point`` finds a new image request's
    longest snapshot below an off-grid start (after its first chunk waited whole). A prefix that ends before the first image keeps its token-id key (text
    and image requests share it). ``plan`` neither attaches nor snapshots the rows its caller names in ``skip`` (image
    requests whose items cannot be keyed, failed image requests).
    Exact split (GLM53_STACK_PREFIX_EXACT): a prompt's last chunk is split at its last 128 boundary P when P gains
    ``exact_min`` tokens over the chunk's start -- the last snapshot the request holds: the scheduler never cuts that
    chunk on the grid, so a grid boundary inside it has no snapshot (GLM53_STACK_PREFIX_EXACT_UNCUT=0: the pre-F44
    gain over that boundary, which left such a turn with no snapshot). GLM53_STACK_PREFIX_CUT=1 (``cut``): no split --
    ``plan`` reserves the snapshot at P for the whole chunk (``cuts``) and the generator writes it inside the pass
    that carries P (``snapshot_cut``); the entry is registered at P exactly as the inner call's.
    Keep-prev (GLM53_STACK_PREFIX_KEEP_PREV=1, opt-in): when a request's snapshot above the head supersedes another of
    its chain (the entry it attached, or its own previous chunk-end snapshot), the superseded one is not dominated /
    evicted but KEPT (``Entry.kept_prev``): a next turn that rewrites the previous prompt's tail shares a prefix
    ending between the two and resumes at the kept one. Bounds: one kept snapshot per chain -- keeping a newer one
    releases (dominates) the one kept before it (``prev_of``: snapshot -> the snapshot kept for it); a kept snapshot a
    new turn attaches is an ordinary entry again (that request's base; kept anew once it supersedes it); the device pool
    is not grown (GLM53_PREFIX_DEVICE_ENTRIES): a kept entry is the next device victim after the dominated ones, so
    it never displaces a latest snapshot, and it leaves the device to the host tier (spilled from
    GLM53_STACK_PREFIX_KEEP_PREV_MIN tokens, else dropped; the host tier's own LRU bounds the bytes).
    Keys (F46): ``plan`` keys a request's chunk ends through its generator slot's running key (prefix_cache.KeyChain:
    each chunk hashes only its new tokens, a 1 M prompt's ids once); ``confirm`` memoizes a prompt's block hashes per
    token list (vLLM confirms a waiting request again at every step it retries it) -- both exactly the store's keys.
    ``confirm`` runs on vLLM's scheduler thread, the rest on the worker's: one lock around the store."""

    def __init__(self, gen, kv, max_batch: int):
        from models.autoports.zai_org_glm_5_3_flash.tt.prefix_cache import (
            BOUNDARY,
            HOST_BYTES_ENV,
            PrefixStore,
            mm_hashes,
            mm_key,
            mm_key_items,
            signature,
        )

        # (the keys of image requests: the token-id key salted with the image items below its position)
        self.mm_key, self.mm_hashes, self.mm_key_items = mm_key, mm_hashes, mm_key_items
        entries = int(getattr(gen.backend, "snapshot_entries", 0) or 0)
        if entries <= 0:
            raise ValueError("GLM53_STACK_PREFIX=1 needs the device snapshot pool (GLM53_PREFIX_DEVICE_ENTRIES > 0)")
        self.gen, self.kv = gen, kv
        self.store = PrefixStore(
            max_batch=max_batch,
            device_entries=entries,
            boundary=BOUNDARY,
            sig=signature(model="GLM-5.3-Flash", adapter="stack", max_batch=max_batch),
        )
        self.lock = threading.Lock()
        # the current prefill call's holds (``holding``): plugin slot -> (start, key, running key, entry or None)
        self._held: dict = {}
        self._pending: list = []  # the current prefill call's reserved snapshots: (key, n_tokens, pages, entry, slot)
        self.head = PREFIX_HEAD  # snapshots at or below it are kept; above it one (the latest) per request
        self.tail: dict = {}  # generator slot -> the key of its request's latest snapshot above the head
        self.exact, self.exact_min = PREFIX_EXACT, PREFIX_EXACT_MIN  # GLM53_STACK_PREFIX_EXACT(_MIN)
        self.exact_uncut = PREFIX_EXACT_UNCUT  # GLM53_STACK_PREFIX_EXACT_UNCUT: the split gain over the chunk start
        self.cut = PREFIX_CUT  # GLM53_STACK_PREFIX_CUT: the exact split's snapshot inside the last pass
        if self.cut and self.exact and not getattr(gen.backend, "kda_checkpoint_in_replay", False):
            raise ValueError(
                "GLM53_STACK_PREFIX_CUT=1 needs the TP prefill's in-replay cut state (GLM53_STACK_PREFILL=tp, "
                "GLM53_PF_KDA_SNAPSHOT=1, GLM53_PF_KDA_SCAN=op, no PMK KDA attention)"
            )
        self.keep_prev = PREFIX_KEEP_PREV  # GLM53_STACK_PREFIX_KEEP_PREV: one kept superseded snapshot per chain
        self.prev_of: dict = {}  # keep-prev: a snapshot's key -> the key of the superseded snapshot kept for it
        self._first: set = set()  # the new paths' first-use log lines, once each
        self.stats = {
            k: 0
            for k in ("confirmed", "confirmed_tokens", "not_resident", "attaches", "fallbacks", "snapshots",
                      "snapshots_skipped", "mm_excluded", "tail_superseded", "exact_splits", "dominated",
                      "confirmed_host", "spills", "restores", "restore_failed", "exact_uncut_splits",
                      "keep_prev_kept", "keep_prev_released", "keep_prev_hits", "confirm_memo_hits",
                      "confirm_memo_misses", "spills_async", "spills_async_sync", "exports_landed", "export_failed",
                      "export_waits", "export_jumps", "spills_refused_inflight", "exports_discarded",
                      "confirmed_mm", "mm_attaches", "mm_snapshots")  # fmt: skip
        }
        self.stats.update(spill_s=0.0, restore_s=0.0, export_wait_s=0.0)
        self.base: dict = {}  # generator slot -> the key of the entry its request attached (dominated past it)
        # F46: generator slot -> its request's running key (prefix_cache.KeyChain, plan's keys); the scheduler's
        # confirmations memoized per prompt list: id -> (key scheme, a copy of the list, block hashes)
        self.chains: dict = {}
        self._memo: OrderedDict = OrderedDict()
        self._mm_memo: OrderedDict = OrderedDict()  # (id(block hashes), items) -> (those hashes, their mm_hashes)
        self._memo_lock = threading.Lock()
        self.memo_cap = max(8, int(max_batch))
        self.async_export = False  # GLM53_PREFIX_ASYNC_EXPORT (wired by _host_tier)
        self._exports: dict = {}  # key -> its _PendingExport until it lands (_land)
        self._export_pool = None  # the one background thread that assembles them, in spill order
        self._export_run_lock = threading.Lock()  # one assembly at a time (the thread, or a restore that jumped it)
        self.host = self._host_tier(int(os.environ.get(HOST_BYTES_ENV, "0") or 0))
        self.store.keep_prev_min = PREFIX_KEEP_PREV_MIN  # (only kept entries read it)
        logger.info(
            f"GLM53 stack prefix: policy head {self.head}, exact split {'on' if self.exact else 'off'} (min gain "
            f"{self.exact_min}, uncut-grid rule {'on' if self.exact_uncut else 'off'}), keep-prev "
            f"{'on' if self.keep_prev else 'off'} (host spill from {PREFIX_KEEP_PREV_MIN} tokens)"
            + (
                "; GLM53_STACK_PREFIX_CUT active: the exact split's snapshot inside the last pass"
                if self.cut and self.exact
                else ""
            )
        )

    @property
    def grid(self) -> int:
        """the snapshot grid: the backend's prefill chunk (the TP prefill's largest bucket: known after the warm-up)"""
        return int(self.gen.backend.prefill_chunk_tokens)

    def _once(self, what: str, msg: str) -> None:
        """a new path's first use: one grep-able log line per process (a knob absent from a tree logs nothing)"""
        if what not in self._first:
            self._first.add(what)
            logger.info(msg)

    def _keep_prev(self, old: str, new: str) -> None:
        """GLM53_STACK_PREFIX_KEEP_PREV (self.lock held): ``old``, superseded by ``new`` of the same chain, stays
        registered as the chain's kept previous snapshot; the snapshot kept for ``old`` itself (two back) is released
        -- dominated: the first device victim, dropped -- unless another chain keeps it too"""
        e = self.store.entries.get(old)
        if e is None:
            return
        e.kept_prev = True
        self.prev_of[new] = old
        self.stats["keep_prev_kept"] += 1
        self._once(
            "keep_prev",
            f"GLM53 stack prefix: keep-prev: kept the superseded snapshot [0, {e.n_tokens}) for a rewritten-tail turn "
            "(first use)",
        )
        older = self.prev_of.pop(old, None)
        if older is not None and older != old and older not in self.prev_of.values():
            if self.store.entries.get(older) is not None and self.store.dominate(older):
                self.stats["keep_prev_released"] += 1
        if len(self.prev_of) > 8 * max(self.store.device_entries, 1):  # links whose entries are gone
            live = self.store.entries
            self.prev_of = {k: v for k, v in self.prev_of.items() if k in live and v in live}

    # ---- the host tier (GLM53_PREFIX_HOST_BYTES)
    def _host_tier(self, nbytes: int) -> bool:
        """wire the store's spill hook when the backend can export / import a pool entry; the export staging must
        exist before the first trace capture (here: allocate_kv_cache, before the warm-up)"""
        if nbytes <= 0:
            return False
        be = self.gen.backend
        ok, why = False, "the backend cannot stage a snapshot export (no ensure_state_export)"
        ensure = getattr(be, "ensure_state_export", None)  # (every ModelBackend has export / import_snapshot stubs)
        if callable(ensure):
            try:
                ok = bool(ensure(self.kv))
                why = "no KDA export staging (GLM53_KDA_EXPORT_STAGE_LAYERS=0)"
            except RuntimeError as exc:  # (a capture ran already: too late to allocate the staging)
                why = str(exc)
        if not ok:
            logger.warning(f"GLM53 stack prefix: {HOST_BYTES_ENV_NAME}={nbytes} ignored -- {why}; no host tier")
            return False
        self.store.host_bytes = int(nbytes)
        self.store.spill_min = int(os.environ.get("GLM53_PREFIX_SPILL_MIN", "16384"))
        self.store.spill_fn = self._spill
        logger.info(
            f"GLM53 stack prefix: host tier of {nbytes / 2**30:.1f} GiB (entries of >= {self.store.spill_min} tokens)"
        )
        if PREFIX_ASYNC_EXPORT:
            self.async_export = callable(getattr(self.gen, "export_snapshot_async", None))
            logger.info(
                "GLM53 stack prefix: host-tier exports "
                + ("finish off the engine thread (GLM53_PREFIX_ASYNC_EXPORT)" if self.async_export
                   else "stay blocking: the generator has no export_snapshot_async")  # fmt: skip
            )
        return True

    def _pool(self):
        """the background thread that assembles the in-flight exports' blobs (FIFO: one at a time, in spill order)"""
        if self._export_pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._export_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="glm53-prefix-export")
        return self._export_pool

    def _land(self, key: str, p) -> bool:
        """(self.lock held) an in-flight export's result -> its entry: the blob replaces the _PendingExport, its size
        the admission bound -- waiting for it when it still runs (a restore needs it). False: the export failed (the
        entry is dropped: its next hit prefills from 0, as after a failed blocking export) or the entry is gone /
        replaced"""
        e = self.store.entries.get(key)
        try:
            if p.run is not None and p.future.cancel():
                # still queued behind other exports (served AgentX c16: restores waited up to 110 s, 488 s in an
                # hour, the device idle): assemble it here, after at most the one assembly already running
                self.stats["export_jumps"] += 1
                blob = p.run()
            else:
                blob = p.future.result()
        except Exception as exc:  # noqa: BLE001  (an export failure must not fail a request)
            self.stats["export_failed"] += 1
            logger.warning(f"GLM53 stack prefix: an in-flight host-tier export failed, its entry is dropped: {exc}")
            if e is not None and e.host_blob is p:
                self.store.evict(key)
            return False
        if e is None or e.host_blob is not p:  # evicted / replaced meanwhile: nobody reads this blob
            return False
        nb = _blob_bytes(blob)
        self.store.host_used += nb - e.bytes
        e.host_blob, e.bytes = blob, nb
        self.stats["exports_landed"] += 1
        return True

    def _settle_exports(self) -> None:
        """(self.lock held) land every in-flight export that finished (no wait); mark the ones whose entry left the host
        tier stale (the thread then discards instead of assembling them)"""
        for key, p in list(self._exports.items()):
            e = self.store.entries.get(key)
            if e is None or e.host_blob is not p:
                p.stale = True
            if p.future.done():
                del self._exports[key]
                self._land(key, p)

    def _spill(self, e):
        """PrefixStore.spill_fn (the caller holds self.lock, worker thread): device entry e -> (host blob, bytes).
        GLM53_PREFIX_ASYNC_EXPORT: the transfer is left in flight -> (a _PendingExport the background thread completes,
        its admission bound); the entry serves the snapshot that evicted it as soon as this returns (queue order)"""
        t0 = time.perf_counter()
        if self.async_export:
            self._settle_exports()
            if sum(1 for p in self._exports.values() if not p.future.done()) >= EXPORT_INFLIGHT:
                self.stats["spills_refused_inflight"] += 1  # (the store drops the entry: host RAM stays bounded)
                return None
            res = self.gen.export_snapshot_async(self.kv, int(e.device_entry), n_tokens=int(e.n_tokens))
            if res is not None:
                finish, nbytes = res
                box: dict = {}

                def run(finish=finish, box=box):
                    with self._export_run_lock:
                        p_, discard = box.get("p"), getattr(finish, "discard", None)
                        if p_ is not None and p_.stale and discard is not None:
                            self.stats["exports_discarded"] += 1
                            return discard()
                        return finish()

                p = box["p"] = _PendingExport(self._pool().submit(run), int(nbytes), run)
                self._exports[e.key] = p
                dt = time.perf_counter() - t0
                self.stats["spills"] += 1
                self.stats["spills_async"] += 1
                self.stats["spill_s"] += dt
                logger.info(
                    f"GLM53 stack prefix: spilling [0, {e.n_tokens}) from entry {e.device_entry} to the host tier off "
                    f"the engine thread (<= {nbytes / 2**20:.0f} MiB, {dt:.3f} s on the engine thread; host "
                    f"{(self.store.host_used + nbytes) / 2**30:.1f} of {self.store.host_bytes / 2**30:.1f} GiB)"
                )
                return p, int(nbytes)
            self.stats["spills_async_sync"] += 1
        self._exports.pop(e.key, None)  # (a stale in-flight export of this key: its blob is not this one)
        blob = self.gen.export_snapshot(self.kv, int(e.device_entry), n_tokens=int(e.n_tokens))
        nbytes = _blob_bytes(blob)
        dt = time.perf_counter() - t0
        self.stats["spills"] += 1
        self.stats["spill_s"] += dt
        logger.info(
            f"GLM53 stack prefix: spilled [0, {e.n_tokens}) from entry {e.device_entry} to the host tier "
            f"({nbytes / 2**20:.0f} MiB in {dt:.2f} s; host {(self.store.host_used + nbytes) / 2**30:.1f} of "
            f"{self.store.host_bytes / 2**30:.1f} GiB)"
        )
        return blob, nbytes

    def _restore(self, key: str, e):
        """a confirmed hit on the host tier (worker thread, self.lock held): import its blob into a free device entry ->
        the entry, now on the device; None (the request is prefilled from 0) when no device entry is free or the import
        fails. A reader guards the entry meanwhile: the spill a reserve may trigger never evicts it from the host. An
        export still in flight (GLM53_PREFIX_ASYNC_EXPORT) lands first: the import reads its blob."""
        p = self._exports.pop(key, None)
        if p is not None and e.host_blob is p:
            t0 = time.perf_counter()
            ok = self._land(key, p)
            self.stats["export_waits"] += 1
            self.stats["export_wait_s"] += time.perf_counter() - t0
            if not ok:
                self.stats["restore_failed"] += 1
                return None
        e.readers += 1
        try:
            ent = self.store.reserve_device()
            if ent is None:
                self.stats["restore_failed"] += 1
                return None
            t0 = time.perf_counter()
            try:
                self.gen.import_snapshot(self.kv, int(ent), e.host_blob)
            except Exception as exc:  # noqa: BLE001  (a failed import must not fail the request: prefill from 0)
                self.store.unreserve(ent)
                self.stats["restore_failed"] += 1
                logger.warning(f"GLM53 stack prefix: host-tier restore of [0, {e.n_tokens}) failed: {exc}")
                return None
            self.store.promote(key, int(ent))
            dt = time.perf_counter() - t0
            self.stats["restores"] += 1
            self.stats["restore_s"] += dt
            logger.info(
                f"GLM53 stack prefix: restored [0, {e.n_tokens}) from the host tier into entry {ent} in {dt:.2f} s"
            )
            return e
        finally:
            e.readers -= 1

    # ---- holds: the prefill call that serves a hit keeps its entry until the call returns
    @contextlib.contextmanager
    def holding(self, rows: dict):
        """an outer prefill call (worker thread) holds the entry of every row it admits at a hit -- ``rows``: plugin
        slot -> (start, the row's ids from position 0, its image items: ``mm_key_items``, () for text, None when they
        cannot be keyed), the NEW requests at start > 0 -- from before its first reservation (an exact-split call, a
        host restore, any row's chunk-end snapshot) until it returns, so no row of the call evicts another's hit.
        Nothing else holds a hit between its confirmation and this call: confirm is pure, and every eviction is a
        prefill call's. Each hold's key (``mm_key`` for an image request) and running key serve ``plan`` (the prefix is
        hashed once). An entry that is gone by now is not held: ``plan`` prefills its request from 0."""
        held = {}
        with self.lock:
            for pslot, (s0, ids, items) in rows.items():
                if s0 <= 0 or s0 % self.store.boundary or items is None:
                    continue
                key, chain = self.store.chain_key(None, ids, s0)
                key = self.mm_key(key, items, s0) if items else key
                held[int(pslot)] = (int(s0), key, chain, self.store.entries.get(key))
            for _s0, _key, _chain, e in held.values():  # (after every key: a refused one leaves no reader behind)
                if e is not None:
                    e.readers += 1
            self._held = held
        try:
            yield
        finally:
            with self.lock:
                for _s0, _key, _chain, e in held.values():
                    if e is not None and e.readers > 0:  # (the Entry itself: a re-registered key is another one)
                        e.readers -= 1
                self._held = {}

    # ---- the plugin's hit confirmation (scheduler thread)
    def confirm(self, prompt_token_ids, mm_items, num_computed_tokens: int) -> int:
        """the cached tokens the device serves for vLLM's proposed hit of ``num_computed_tokens`` (0: none). Pure
        (vllm-tt-plugin MODEL_CAPABILITIES.md ``confirms_prefix_cache_hits``): it reads the store and holds nothing,
        so a request confirmed and then deferred or aborted owes no release; the prefill call that admits it holds
        its entry (``holding``). ``mm_items``: the request's ``(identifier, offset, length, modality)`` per item; an
        image or video prompt is looked up under its ``mm_key`` keys (vLLM's identifier hashes the item with its
        modality), and an item of another modality or one that cannot be keyed confirms nothing."""
        if int(num_computed_tokens) <= 0:
            return 0
        items = ()
        if mm_items:
            items = self.mm_key_items(mm_items)
            if items is None or any(len(m) > 3 and m[3] not in ("image", "video") for m in mm_items):
                return 0
        n_ids, hs = self._prompt_keys(prompt_token_ids)
        if items:
            hs = self._mm_prompt_keys(hs, items)
        obm = self.gen.dsa_shard_map(self.kv)
        with self.lock:
            cap = int(num_computed_tokens)
            rmax = self.resume_max
            if rmax is not None and cap > rmax:  # F27: a hit past it leaves a continuation no bucket can plan
                cap = rmax
                self.stats["confirm_capped"] = self.stats.get("confirm_capped", 0) + 1
            while cap >= self.store.boundary:
                pos, e = self.store.longest_in(hs, min(cap, n_ids - 1))
                if e is None:
                    break
                if e.tier in ("device", "host") and resident_blocks(obm, e.pages[: -(-pos // BLOCK_SIZE)]):
                    # (a host entry is imported into the device pool by plan, before its attach)
                    self.stats["confirmed"] += 1
                    self.stats["confirmed_tokens"] += pos
                    self.stats["confirmed_host"] += int(e.tier == "host")
                    self.stats["confirmed_mm"] += int(bool(items))
                    return pos
                self.stats["not_resident"] += 1
                cap = pos - 1  # a shorter registered prefix may still be resident
        return 0

    def resume_point(self, ids, start: int, items: tuple) -> int:
        """the longest registered snapshot at or below ``start`` (and below ``resume_max``) of the prompt ``ids`` with
        its image ``items`` (``mm_key`` keys), 0 for none: where a NEW image request that arrives at an off-grid
        start resumes (its first chunk after a hit waited whole, so vLLM counts tokens past the hit computed). Pure;
        ``plan`` checks the entry's tier and pages when it attaches."""
        b = self.store.boundary
        n = min(int(start), int(len(ids))) // b * b
        rmax = self.resume_max
        n = n if rmax is None else min(n, rmax)
        if n <= 0:
            return 0
        hs = self.store.hashes(self._ids(torch.as_tensor(ids[:n]).reshape(-1)))  # (hashed outside the lock)
        hs = self.mm_hashes(hs, items, b) if items else hs
        with self.lock:
            pos, e = self.store.longest_in(hs, n)
        return int(pos) if e is not None else 0

    def _prompt_keys(self, prompt_token_ids) -> tuple:
        """(length, block hashes) of a prompt the scheduler confirms: the store key of every complete boundary block
        (store.hashes). Memoized per token list: vLLM confirms a waiting request again at
        every step it retries it, with the same list (Request.all_token_ids, a read-only view) -- a repeat costs a
        list == list pass over a copy taken with the hashes (0.6 ms at 1 M ids: the same int objects) instead of the
        conversion + chain (48 ms at 1 M under the fast scheme, 165 ms under the text one; F46 l2-34 CPU). Exact: the
        copy's content is what the hashes were computed from, whatever object brings it (the id only finds it)."""
        raw = prompt_token_ids
        if not isinstance(raw, list):
            x = getattr(raw, "_x", None)  # vLLM's ConstantList keeps its list here: compared without a copy
            raw = x if isinstance(x, list) else raw.tolist() if hasattr(raw, "tolist") else list(raw)
        scheme, mk = self.store.scheme(), id(prompt_token_ids)
        with self._memo_lock:
            m = self._memo.get(mk)
            if m is not None and m[0] == scheme and len(m[1]) == len(raw) and m[1] == raw:
                self._memo.move_to_end(mk)
                self.stats["confirm_memo_hits"] += 1
                return len(raw), m[2]
        hs = self.store.hashes(raw)
        with self._memo_lock:
            self._memo[mk] = (scheme, list(raw), hs)
            self._memo.move_to_end(mk)
            while len(self._memo) > self.memo_cap:
                _, old = self._memo.popitem(last=False)
                for k in [k for k, v in self._mm_memo.items() if v[0] is old[2]]:
                    del self._mm_memo[k]  # (its salted lists: no hashes outlive their _memo entry)
            self.stats["confirm_memo_misses"] += 1
        return len(raw), hs

    def _mm_prompt_keys(self, hs: list, items: tuple) -> list:
        """an image prompt's lookup keys: its block hashes ``hs`` (_prompt_keys) salted with its items (``mm_hashes``),
        memoized like them (a waiting request is confirmed again at every step it retries; the entry keeps ``hs``, so
        its id names the same list while it is cached)"""
        mk = (id(hs), items)
        with self._memo_lock:
            m = self._mm_memo.get(mk)
            if m is not None and m[0] is hs:
                self._mm_memo.move_to_end(mk)
                return m[1]
        out = self.mm_hashes(hs, items, self.store.boundary)
        with self._memo_lock:
            self._mm_memo[mk] = (hs, out)
            self._mm_memo.move_to_end(mk)
            while len(self._mm_memo) > self.memo_cap:
                self._mm_memo.popitem(last=False)
        return out

    def _ids(self, row: torch.Tensor):
        """a token row for a store key: the tensor itself under GLM53_PREFIX_FAST_HASH (its int32 bytes are hashed),
        else its list (the decimal-text scheme)"""
        return row if self.store.fast else row.tolist()

    def _key(self, tokens: torch.Tensor, i: int, g: int, n: int, items: tuple = ()) -> str:
        """(self.lock held) row i's store key of its first n tokens through generator slot g's running key: only the
        tokens past the slot's last key are hashed (PrefixStore.chain_key: exactly store.key(tokens[i], n)), salted
        with the row's image ``items`` below n (``mm_key``; the running key stays the token-id chain)"""
        key, self.chains[int(g)] = self.store.chain_key(self.chains.get(int(g)), tokens[i], n)
        return self.mm_key(key, items, n) if items else key

    # ---- one prefill call (worker thread)
    def plan(self, tokens: torch.Tensor, rows: torch.Tensor, gslots: list, starts: list, ends: list, skip=(),
             pslots=None, cuts=None, mm=None, unwritten=None, noshot=()):  # fmt: skip
        """-> (the rows' starts: 0 for a hit that cannot attach; the generator keywords ``prefix_attach`` /
        ``snapshot_after`` / ``snapshot_cut``). A row at start > 0 in a generator slot that holds no live request is a
        NEW request vLLM admitted with its first ``start`` tokens cached (a continuation's slot is live). ``tokens`` =
        every row's history from position 0, ``rows`` = the trimmed page-table rows. ``mm``: {row: its image items}
        (``mm_key_items``) -- such a row attaches and snapshots under ``mm_key`` keys. Rows in ``skip`` (image requests
        whose items cannot be keyed, failed ones) neither attach (one admitted at start > 0 is prefilled from 0) nor
        snapshot. ``pslots``: the rows' plugin slots, under which the call's holds are found (``holding``). ``cuts``
        (GLM53_STACK_PREFIX_CUT: exact_splits' {row: P}): those rows snapshot at P inside their chunk (``snapshot_cut``
        = (entry, P)) instead of at its end; the entry is reserved, keyed and registered exactly as an end at P.
        ``unwritten``: physical blocks vLLM counts computed whose KV is not written yet (an image request's held tail):
        a hit whose blocks include one is prefilled from 0. ``noshot``: rows that may attach (under their ``mm`` keys)
        but never snapshot (a failed image request at a hit: its chunk runs as text)."""
        starts = [int(v) for v in starts]
        mm = mm or {}
        attach, snap = {}, {}
        obm = self.gen.dsa_shard_map(self.kv)
        live = set(self.gen.live_slots(self.kv))
        with self.lock:
            self._pending = []
            self._settle_exports()
            for i, (g, s0) in enumerate(zip(gslots, starts)):
                if s0 <= 0 or g not in live or i in skip:  # a request new in g (or an image row): its own running key
                    self.chains.pop(int(g), None)
            for i, (g, s0) in enumerate(zip(gslots, starts)):
                if s0 <= 0 or g in live:
                    continue
                if i in skip:  # an image row the caller keeps out: no item keys, or its image input failed
                    starts[i] = 0
                    self.stats["fallbacks"] += 1
                    logger.warning(
                        f"GLM53 stack prefix: generator slot {g}'s hit at {s0}: an image request without item keys or "
                        "with failed image input, not attached"
                    )
                    continue
                held = self._held.get(int(pslots[i])) if pslots is not None else None
                if held is not None and held[0] == s0:  # (holding: the key and running key at s0, hashed once)
                    key, self.chains[int(g)] = held[1], held[2]
                else:
                    key = self._key(tokens, i, g, s0, mm.get(i, ())) if s0 % self.store.boundary == 0 else None
                e = self.store.entries.get(key) if key is not None else None
                blocks = rows[i, : -(-s0 // BLOCK_SIZE)].tolist()
                pending = bool(unwritten) and not unwritten.isdisjoint(blocks)  # vLLM shares a block not written yet
                if pending:
                    e = None
                    self.stats["unwritten_refused"] = self.stats.get("unwritten_refused", 0) + 1
                host = e is not None and e.tier == "host"
                if host and e.n_tokens == s0 and resident_blocks(obm, blocks):
                    self._restore(key, e)  # (held by this call: the host tier keeps it meanwhile)
                if e is not None and e.tier == "device" and e.n_tokens == s0 and resident_blocks(obm, blocks):
                    self.store.attach(key, g)
                    attach[i] = int(e.device_entry)
                    if e.n_tokens > self.head:  # a conversation's own snapshot: dominated once this request passes it
                        self.base[g] = key
                    self.stats["attaches"] += 1
                    if mm.get(i):
                        self.stats["mm_attaches"] += 1
                        self._once("mm_attach", f"GLM53 stack prefix: an image request attaches a snapshot at {s0} "
                                   "(image-keyed, first use)")  # fmt: skip
                    if e.kept_prev:  # GLM53_STACK_PREFIX_KEEP_PREV: a superseded snapshot serves this turn
                        self.stats["keep_prev_hits"] += 1
                        self._once(
                            "keep_prev_hit",
                            f"GLM53 stack prefix: keep-prev hit: generator slot {g} resumes at the kept superseded "
                            f"snapshot {s0} (first use)",
                        )
                        # it is this request's base now, no longer a kept previous: an ordinary LRU entry (not the next
                        # device victim, spilled like any other: PrefixStore._device_victim / _spill_victim) and no
                        # chain's kept link (the chain it was kept for moving on must not release it); superseded
                        # again by this request's next snapshot, commit keeps it anew (_keep_prev)
                        e.kept_prev = False
                        self.prev_of = {k: v for k, v in self.prev_of.items() if v != key}
                    logger.info(
                        f"GLM53 stack prefix: generator slot {g} attaches snapshot entry {e.device_entry} at {s0}"
                        + (" (restored from the host tier)" if host else "")
                    )
                else:
                    starts[i] = 0
                    self.stats["fallbacks"] += 1
                    why = (
                        "it shares a block whose KV is not written yet (an image request's held tail)"
                        if pending
                        else "no snapshot at that position"
                        if e is None
                        else "its host-tier snapshot could not be restored"
                        if e.tier == "host"
                        else "a cached block was evicted"
                    )
                    logger.warning(f"GLM53 stack prefix: generator slot {g}'s hit at {s0}: {why}, prefilled from 0")
            planned = set()
            rmax = self.resume_max
            cut_at = {int(i): int(p) for i, p in (cuts or {}).items()}
            cut = {}  # GLM53_STACK_PREFIX_CUT: row -> (entry, P)
            for i, (s0, end) in enumerate(zip(starts, ends)):
                end = int(end)
                if i in cut_at:  # the row's snapshot at its exact-split position, inside this chunk
                    end = cut_at[i]
                if end % self.store.boundary or end <= s0 or (end % self.grid and not self.exact):
                    continue
                if rmax is not None and end > rmax:  # F27: never resumable (confirm caps hits at rmax): no pool entry
                    self.stats["snapshots_unresumable"] = self.stats.get("snapshots_unresumable", 0) + 1
                    continue
                if i in skip or i in noshot:  # an image row without item keys or with failed image input: no key
                    self.stats["mm_excluded"] += 1  # names its state
                    continue
                key = self._key(tokens, i, gslots[i], end, mm.get(i, ()))
                if key in self.store.entries or key in planned:
                    self.stats["snapshots_skipped"] += 1
                    continue
                ent = self.store.reserve_device()  # the least recently used unread entry when the pool is full
                if ent is None:
                    self.stats["snapshots_skipped"] += 1
                    continue
                planned.add(key)
                self.stats["mm_snapshots"] += int(bool(mm.get(i)))
                if i in cut_at:
                    cut[i] = (int(ent), end)
                    self.stats["exact_cuts"] = self.stats.get("exact_cuts", 0) + 1
                    self._once("exact_cut", f"GLM53 stack prefix: snapshot at {end} inside the chunk [{s0}, "
                               f"{int(ends[i])}) (GLM53_STACK_PREFIX_CUT, first use)")  # fmt: skip
                else:
                    snap[i] = int(ent)
                self._pending.append((key, end, rows[i, : -(-end // BLOCK_SIZE)].tolist(), int(ent), int(gslots[i])))
        extra = {}
        if attach:
            extra["prefix_attach"] = attach
        if snap:
            extra["snapshot_after"] = snap
        if cut:
            extra["snapshot_cut"] = cut
        return starts, extra

    @property
    def resume_max(self):
        """the largest position a request may resume (or a prompt's tail may start) from: the backend's last plannable
        prefill start (StackBackend.prefill_resume_max, F27) on the snapshot boundary grid; None = unbounded"""
        fn = getattr(self.gen.backend, "prefill_resume_max", None)
        r = fn() if fn is not None else None
        return (
            int(r) // self.store.boundary * self.store.boundary if isinstance(r, int) else None
        )  # (a mock: unbounded)

    def exact_splits(self, starts: list, ends: list, skip=()) -> dict:
        """GLM53_STACK_PREFIX_EXACT: {row: P} for the rows to split -- a chunk that ends off the snapshot grid (a
        prompt's last: vLLM cuts every other chunk on the grid) and not on the 128 boundary, whose last boundary P
        gains >= exact_min tokens over the last snapshot the request holds: the chunk's start s0 -- the scheduler
        never cuts this chunk on the grid and plan() snapshots chunk ends only, so a grid boundary inside it has no
        snapshot (a last chunk after earlier ones starts on the grid: s0 is that grid snapshot). exact_uncut False
        (GLM53_STACK_PREFIX_EXACT_UNCUT=0): the pre-F44 gain over max(the grid boundary, s0). Rows in ``skip``
        (the image rows that cannot take the in-pass cut) are never split."""
        if not self.exact:
            return {}
        b, g, out = self.store.boundary, self.grid, {}
        rmax = self.resume_max
        for i, (s0, end) in enumerate(zip(starts, ends)):
            s0, end = int(s0), int(end)
            if i in skip or end % g == 0 or end % b == 0:
                continue  # a grid / boundary end snapshots without a split (plan)
            pos = end // b * b
            if rmax is not None and pos > rmax:  # F27: the tail [pos, end) would start where no bucket has a key
                pos = rmax
                self.stats["exact_capped"] = self.stats.get("exact_capped", 0) + 1
            grid = end // g * g  # a grid boundary inside the chunk (> s0) holds no snapshot: the chunk is uncut
            if pos > s0 and pos - (s0 if self.exact_uncut else max(grid, s0)) >= self.exact_min:
                out[i] = pos
                if pos - max(grid, s0) < self.exact_min:  # a split only the F44 rule makes
                    self.stats["exact_uncut_splits"] += 1
                    self._once(
                        "exact_uncut",
                        f"GLM53 stack prefix: exact split at {pos} of the uncut last chunk [{s0}, {end}) across the "
                        f"grid boundary {grid} (F44 uncut-grid rule, first use)",
                    )
        if out:
            self.stats["exact_splits"] += len(out)
        return out

    def cancel(self, extra: dict, i: int) -> None:
        """drop row i's snapshot from the current call's ``plan`` (its generator keywords ``extra``): the row will
        not compute the state its key names (its image input failed after the plan)"""
        ent = extra.get("snapshot_after", {}).pop(i, None)
        cut = extra.get("snapshot_cut", {}).pop(i, None)
        ent = cut[0] if cut is not None else ent
        for k in ("snapshot_after", "snapshot_cut"):
            if k in extra and not extra[k]:
                del extra[k]
        if ent is None:
            return
        with self.lock:
            self._pending = [p for p in self._pending if p[3] != int(ent)]
            self.store.unreserve(int(ent))

    def commit(self) -> None:
        """the prefill call returned: its snapshots exist on the device"""
        with self.lock:
            for key, n, pages, ent, g in self._pending:
                self.store.register(key, n_tokens=n, pages=pages, kind="P", device_entry=ent)
                self.stats["snapshots"] += 1
                base = self.base.get(g)  # the snapshot this request attached: its next turn resumes from this one
                if base is not None and base != key and self.store.entries.get(base) is not None:
                    if self.store.entries[base].n_tokens < n:
                        if self.keep_prev:  # kept for a rewritten-tail turn instead of dominated
                            self._keep_prev(base, key)
                        elif self.store.dominate(base):
                            self.stats["dominated"] += 1
                    self.base.pop(g, None)
                if n > self.head:  # the request's previous tail snapshot is superseded (free unless read / held)
                    prev = self.tail.get(g)
                    old = self.store.entries.get(prev) if prev is not None and prev != key else None
                    if old is not None and old.readers == 0 and old.n_tokens > self.head:
                        if self.keep_prev:  # kept for a rewritten-tail turn instead of evicted
                            self._keep_prev(prev, key)
                        else:
                            self.store.evict(prev)
                            self.stats["tail_superseded"] += 1
                    self.tail[g] = key
                logger.info(
                    f"GLM53 stack prefix: snapshot of tokens [0, {n}) in entry {ent} "
                    f"({len(self.store.entries)} of {self.store.device_entries} entries registered)"
                )
            self._pending = []

    def abort(self) -> None:
        """the prefill call raised: its reserved entries were never written"""
        with self.lock:
            for _key, _n, _pages, ent, _g in self._pending:
                self.store.unreserve(ent)
            self._pending = []

    def release(self, gslot: int) -> None:
        with self.lock:
            self.store.release_slot(int(gslot))
            self.tail.pop(int(gslot), None)  # a later request in the slot starts its own chain
            self.base.pop(int(gslot), None)
            self.chains.pop(int(gslot), None)  # (its running key ends with the request)

    def report(self) -> dict:
        with self.lock:
            return {**self.store.report(), "exports_pending": len(self._exports), **self.stats}


class GLM53StackForCausalLM:
    """GLM-5.3-Flash text generation on the persistent stack (one Blackhole Galaxy mesh) for the TT vLLM plugin."""

    # DECODE_RELOAD_CONTRACT.md / async_decode.py:1398-1412: the four explicit reload commands are accepted
    decode_input_update_contract = 1

    model_capabilities = {
        # MODEL_CAPABILITIES.md:56-59 scheduling flags: a prompt split across engine steps resumes through the
        # generator's continuation chunks (64-aligned; 128 with the TP prefill: its SDPA q tile and, with sparse_dsa, the
        # pooled-key page: ``continuation_align``)
        "supports_chunked_prefill": True,
        # GLM53_STACK_PREFIX=1: vLLM's prefix cache, its hits confirmed against the device snapshots (StackPrefixCache)
        "supports_prefix_caching": PREFIX_CACHE,
        "confirms_prefix_cache_hits": PREFIX_CACHE,
        # MODEL_CAPABILITIES.md:85-91 sampling / async flags: the head's device sampler (``StackBackend(topk=DEVICE_TOP_K,
        # sample=DEVICE_TOP_K > 1)``: _device_top_k) draws greedy and sampled rows inside the decode trace (top-k bounded
        # by max_device_top_k; GLM53_STACK_DEVICE_SAMPLING=0: greedy on device, every other sampled row on the host
        # sampler over full logits); the resident-input chain (ASYNC_DECODE) lets vLLM's async scheduling build the
        # next step while one runs
        "supports_sample_on_device": True,
        "max_device_top_k": DEVICE_TOP_K,
        "supports_device_penalties": False,
        "supports_device_grammar": DEVICE_GRAMMAR,
        "supports_async_decode": ASYNC_DECODE,
        "supports_async_spec_decode": SPEC_ASYNC,
        "supports_compact_host_logits": False,
        "supports_selective_host_readback": False,
        # MODEL_CAPABILITIES.md:126 device setup: worker.py:274-281 reads the class attribute before it opens the mesh
        "fabric_config": _fabric_capability(),
        # SPEC_DECODE_CONTRACT.md: the stack's speculative step serves one live user in generator slot 0 (GLM53_STACK_VLLM_SPEC,
        # default off): the model-owned drafter (custom_class) proposes on device; its state stays on device (no hidden
        # feed); synchronous scheduling (--no-async-scheduling) unless GLM53_STACK_VLLM_SPEC_ASYNC=1 declares the
        # deferred verify readback (supports_async_spec_decode above: spec_async_enabled)
        "supports_spec_decode": SPEC,
        "spec_requirements": ["device_propose"] if SPEC else [],
        # GLM53_SPEC_SAMPLED: the verify's ids are the device sampler's per-column draws (sampled requests speculate)
        "spec_ids_are_sampled": SPEC_SAMPLED,
        # GLM53_SPEC_DEVICE_MASK: an argmax_ids verify defers its sampling and draws under the plugin's token mask
        # (decode_forward(defer_device_sampling=True) + sample_deferred_decode; SPEC_DECODE_CONTRACT.md 4j)
        "supports_spec_device_mask": SPEC_DEVICE_MASK,
        # MODEL_CAPABILITIES.md: prefill_forward takes next_token_ids (an intermediate chunk's next prompt token) -- the
        # MTP fill of the chunk's last row (mtp_fill_ids); the multimodal class declares it always (_mm_plan: an image
        # prompt's intermediate chunks are known and held on the grid)
        "prefill_next_token_ids": SPEC,
    }

    # model_runner.py:2301-2320: the one decode width the plugin pads to (fixed user slots, no smaller bucket) --
    # max_num_seqs (the build may be wider: GLM53_STACK_BUILD_B); set by ``warmup_model_decode(enable_trace=True)``,
    # cleared by ``release_persistent_capture``
    tt_supported_decode_batch_sizes: tuple[int, ...] = ()
    _HYBRID_KV_CACHE_GROUPS_ENABLED = False  # worker.py:799-807: one logical KV group
    supports_multimodal = False  # vLLM's ``SupportsMultiModal`` flag: text only

    def __init__(self, generator, max_batch_size: int, max_seq_len: int, *, source=None, spec: bool | None = None,
                 spec_async: bool | None = None, max_num_seqs: int | None = None,
                 spec_device_mask: bool | None = None, **vllm_kwargs):  # fmt: skip
        # ``**vllm_kwargs`` (``vllm_config`` / ``prefix``) is never used: the plugin constructs the adapter through
        # ``initialize_vllm_model``; vLLM >= 0.30's ``is_vllm_model`` wants the keyword accepted (see the shims below)
        self.gen = generator
        # max_batch_size: the generator's slots (the device build width, GLM53_STACK_BUILD_B); max_num_seqs: the plugin's
        # slots / rows (default the build width) -- plugin slot i is the alias's entry i, the entries past max_num_seqs
        # are spare generator slots
        self.max_batch = int(max_batch_size)
        self.max_num_seqs = self.max_batch if max_num_seqs is None else int(max_num_seqs)
        if not 1 <= self.max_num_seqs <= self.max_batch:
            raise ValueError(
                f"max_num_seqs {self.max_num_seqs} outside [1, {self.max_batch}] (the build width: {BUILD_B_ENV})"
            )
        self.max_seq_len = int(max_seq_len)
        self.source = source
        self.vocab_size = int(generator.vocab_size)
        self.kv_cache = None
        self._alias = list(range(self.max_batch))  # plugin slot -> generator slot (identity until the first gather)
        self._chain = []  # generator slots of the last reload step's decode rows: the resident chain's batch
        self.prefix = None  # GLM53_STACK_PREFIX: the StackPrefixCache of the allocated cache
        # Stage 17 (SPEC): the speculative step of the lone live greedy request in generator slot 0 behind the plugin's
        # verify / propose calls; the greedy flag of every generator slot (the last params the plugin sent for it)
        self.spec = SPEC if spec is None else bool(spec)
        self._greedy: dict = {}
        self._spec_n = None  # the last fused verify's accepted drafts (its proposal must continue exactly that)
        self._no_spec: set = set()  # generator slots whose request never speculates (_spec_admit)
        self.spec_async = self.spec and (SPEC_ASYNC if spec_async is None else bool(spec_async))
        self._spec_pending = None  # the outstanding deferred verify (SpecReadback) until _spec_collect
        self._spec_lock = threading.Lock()  # (the plugin may finalize a verify off the engine thread)
        self.spec_stats = dict(fused=0, fallback=0, committed=0, enters=0, proposals=0, declines=0, seeds=0,
                               deferred=0, calls=0)  # fmt: skip
        # GLM53_SPEC_STEPS_PER_CALL: the device steps a verify chains (fused_sample; spec_stats fused counts device
        # steps, calls the verifies that ran them)
        self.spec_steps_per_call = spec_steps_per_call() if self.spec else 1
        if self.spec_steps_per_call > 1 and self.spec_async:
            raise ValueError(
                f"{STEPS_ENV}={self.spec_steps_per_call} needs a synchronous verify (not {SPEC_ASYNC_ENV})"
            )
        # GLM53_SPEC_SAMPLED: sampled rows speculate on a sampled verify head only (spec_ids_are_sampled is a class
        # declaration: refuse the launch rather than answer sampled rows with the target argmax)
        self.spec_sampled = self.spec and SPEC_SAMPLED
        if self.spec_sampled and not self.gen.spec_samples():
            raise RuntimeError(
                "GLM53_SPEC_SAMPLED=1 declares spec_ids_are_sampled, but the backend's verify head is greedy "
                "(Glm53Generator.spec_samples() False: the sampled verify needs GLM53_SPEC_K > 0, the MTP drafter and "
                "the device sampler's head with top-k > 1)"
            )
        # GLM53_SPEC_DEVICE_MASK (supports_spec_device_mask, a class declaration): the token-masked verify needs the
        # sampled verify, a verify head with its own vocab mask (the step the backend builds: Glm53Generator
        # .spec_token_masks) and the decode head's mask (the fallback's ordinary decode) -- refused here otherwise
        want = self.spec and (SPEC_DEVICE_MASK if spec_device_mask is None else bool(spec_device_mask))
        if want and not self.spec_sampled:
            raise RuntimeError(
                "GLM53_SPEC_DEVICE_MASK=1 declares supports_spec_device_mask, which needs the sampled verify "
                "(GLM53_SPEC_SAMPLED=1: spec_ids_are_sampled)"
            )
        if want and not (self.gen.spec_token_masks() and bool(getattr(self.gen.backend, "supports_token_mask", False))):
            raise RuntimeError(
                "GLM53_SPEC_DEVICE_MASK=1 declares supports_spec_device_mask, but the backend's verify head or decode head "
                "carries no vocab mask (GLM53_DEVICE_GRAMMAR=1 with the device sampler, GLM53_SPEC_SAMPLED=1)"
            )
        self.spec_device_mask = want
        self._spec_active = None  # GLM53_SPEC_MULTI: the group bases of the running speculation (the gate at its entry)
        # GLM53_SPEC_THROUGH_PREFILL: the decoding users speculate past a request mid-prefill (its slot an idle base);
        # _pf_open = the generator slots whose prefill may still be running (a chunk ran and no decode row has carried
        # them since: a device-sampled prefill call holds final chunks only, any other may be intermediate)
        self.spec_thru_pf = self.spec and os.environ.get(SPEC_THRU_PF_ENV, "1") == "1"
        self._pf_open: set = set()
        self.spec_stats["thru_pf"] = 0  # (speculations entered with a request mid-prefill kept out)

    # ================================================================================= construction
    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config,
        mesh_device,
        max_batch_size: int,
        max_seq_len: int,
        n_layers: int | None = None,
        tt_data_parallel: int = 1,
        optimizations: str | None = None,
    ):
        """loader.py:38-45: ``initialize_vllm_model(hf_config, device, max_batch_size, max_seq_len=max_model_len,
        tt_data_parallel=..., optimizations=...)`` on the already-open mesh. The backend's construction ``max_batch``
        is the build width GLM53_STACK_BUILD_B (default ``max_num_seqs``, never below it; <= 32; the trace sizes, sparse
        ladder and buckets are construction-time: another ``max_model_len`` is a rebuild); vLLM schedules at most
        ``max_num_seqs`` rows on it. ``tt_data_parallel`` must be 1 (one engine per mesh). The validated 8x4
        knobs come from ``galaxy_defaults.apply`` (an explicit environment value always wins), the weights from
        ``mk_sources.install_weight_source`` (GLM53_MK_TILE_CACHE_V3, built on a cold cache), the backend as the e2e
        test builds it (topk DEVICE_TOP_K with the device sampler, EP experts, native_t above 4 rows).
        ``optimizations`` is ignored."""
        if int(tt_data_parallel) != 1:
            raise ValueError("GLM53StackForCausalLM runs one engine per mesh (tt_data_parallel must be 1)")
        B, seq = int(max_batch_size), int(max_seq_len)
        if not 1 <= B <= MAX_DECODE_SLOTS:
            raise ValueError(f"max_num_seqs {B} outside [1, {MAX_DECODE_SLOTS}] (the stack's decode slots)")
        Bb = stack_build_b(B)  # GLM53_STACK_BUILD_B: refused before the mesh / any stack module is touched
        cut_env = prefix_cut_env()
        os.environ.update(cut_env)  # the in-pass prefix snapshot's stack-side knobs, before the backend reads them
        if prefix_cut_active() and os.environ.get("GLM53_PF_KDA_SNAPSHOT", "0") != "1":
            # (StackPrefixCache refuses it too, after the build: here before the ~11 min boot)
            raise ValueError(
                "GLM53_STACK_PREFIX_CUT=1 needs GLM53_PF_KDA_SNAPSHOT=1 (the TP prefill's in-replay cut state)"
            )
        caches = cache_defaults()
        os.environ.update(caches)  # before the stack modules are imported (their own defaults read the environment)
        from models.autoports.zai_org_glm_5_3_flash.tt import galaxy_defaults as GD
        from models.autoports.zai_org_glm_5_3_flash.tt.config import load_hf_text_config
        from models.autoports.zai_org_glm_5_3_flash.tt.generator import Glm53Generator
        from models.autoports.zai_org_glm_5_3_flash.tt.mk_sources import MkTileCacheSource, install_weight_source
        from models.autoports.zai_org_glm_5_3_flash.tt.stack_model import StackBackend
        from models.autoports.zai_org_glm_5_3_flash.tt.tokenizer_chat import load_tokenizer
        from models.demos.glm53_flash.reference.checkpoint import default_snapshot_dir

        snapshot = _snapshot_dir(hf_config, default_snapshot_dir)
        shape = tuple(int(v) for v in list(mesh_device.shape))
        applied = GD.apply(shape, seq=seq)  # (its prefill buckets are the ones that fit `seq`)
        logger.info(
            f"GLM53 stack vLLM: mesh {shape}, max_num_seqs {B}, build width {Bb}"
            f"{f' ({BUILD_B_ENV})' if Bb != B else ''}, max_model_len {seq}, galaxy defaults {applied}, "
            f"caches {caches or 'from the environment'}, in-pass prefix snapshot "
            f"{'on' if prefix_cut_active() else 'off'} (set {cut_env or 'nothing'})"
        )
        cfg = load_hf_text_config(str(snapshot))
        source = install_weight_source(snapshot, cfg)
        layers = list(range(int(n_layers) if n_layers else int(cfg.num_hidden_layers)))
        # the narrow widths (GLM53_STACK_NARROW_WIDTHS) reuse the cached layer weights: an empty dict this build fills
        narrow = os.environ.get("GLM53_STACK_NARROW_WIDTHS", "none") not in ("", "none")
        t0 = time.perf_counter()
        backend = StackBackend(
            mesh_device,
            max_batch=Bb,
            layers=layers,
            hf_config=cfg,
            topk=DEVICE_TOP_K,
            sample=DEVICE_TOP_K > 1,
            ep_weights=True,
            native_t=Bb > 4,
            weight_cache={} if narrow else None,
        )
        if isinstance(source, MkTileCacheSource) and not source.ready:
            source.complete()  # built by this construction: a later boot reads every tensor from the cache
        logger.info(f"GLM53 stack vLLM: StackBackend built in {time.perf_counter() - t0:.0f} s ({len(layers)} layers)")
        gen = Glm53Generator(backend, tokenizer=load_tokenizer(snapshot), max_batch=Bb, max_seq_len=seq)
        return cls(gen, Bb, seq, source=source, max_num_seqs=B)

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs: int, requested_k: int):
        """SPEC_DECODE_CONTRACT.md section 2 (config time, before any instance; never raises): ``spec_plan_for``"""
        from models.demos.glm53_flash.tt.vllm_spec import contract_types

        return spec_plan_for(int(max_num_seqs), int(requested_k), contract_types())

    # ================================================================================= KV cache
    @classmethod
    def get_max_tokens_all_users(
        cls,
        model_name: str = "",
        num_devices: int = 1,
        tt_data_parallel: int = 1,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        **kwargs,
    ) -> int:
        """worker.py:737-785: the all-user token budget vLLM sizes its block pool from (plus one block per user on
        top): every slot may hold ``max_model_len`` latent pages, so ``max_num_seqs x max_model_len``."""
        if max_model_len is None or max_num_seqs is None:
            raise ValueError("get_max_tokens_all_users needs max_model_len and max_num_seqs")
        return int(max_num_seqs) * int(max_model_len)

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        """worker.py:349-416 / 630-652: one logical full-attention group of latent pages, ``[64, 1, 512]`` bf16 per
        block, so vLLM's admission accounting counts what the stack pages; the device cache is model-owned. The block
        size must be the stack's 64-token page (``--block-size 64``)."""
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        block_size = int(vllm_config.cache_config.block_size)
        if block_size != BLOCK_SIZE:
            raise ValueError(f"--block-size {block_size} must be {BLOCK_SIZE}: the stack's latent page is 64 tokens")
        return {
            "glm53_latent": FullAttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=LATENT_DIM, dtype=torch.bfloat16
            )
        }

    def allocate_kv_cache(self, shape, dtype, num_layers: int):
        """model_runner.py:786-816: ``allocate_kv_cache(shape=(num_blocks, heads, block_size, head), dtype,
        num_layers)``; the return value comes back as ``kv_cache=`` on every hook (model_runner.py:750). The
        generator binds the cache by identity (``_binding``: ``id(kv)``), so the ``StackCache`` itself is returned;
        ``num_blocks`` sizes the page pool, block 0 is vLLM's null block (the tail of every page-table row)."""
        num_blocks, _, block_size, _ = (int(v) for v in shape)
        if block_size != BLOCK_SIZE:
            raise ValueError(f"vLLM block size {block_size} != the stack's {BLOCK_SIZE}")
        self.kv_cache = self.gen.allocate_kv_cache(
            self.max_batch, self.max_seq_len, num_blocks=num_blocks, null_block=0
        )
        if (
            self.spec_sampled and not self.gen.spec_samples()
        ):  # (init checked the build-time capability: the built step)
            raise RuntimeError(
                "GLM53_SPEC_SAMPLED=1: the speculative step built with the cache has a greedy verify head"
            )
        if self.spec_device_mask and not self.gen.spec_token_masks():
            raise RuntimeError(
                "GLM53_SPEC_DEVICE_MASK=1: the speculative step built with the cache has no masked verify head"
            )
        self._alias = list(range(self.max_batch))  # a fresh cache: every generator slot is free
        self._chain = []
        self._pf_open = set()
        # physical blocks vLLM counts computed (and registers in its prefix cache) whose KV no call wrote yet: an image
        # request's held tail or waited chunk (_mm_plan). No new request attaches over them (StackPrefixCache.plan);
        # a block leaves the set when a call computes over it.
        self._unwritten: set = set()
        # the generator slots of requests whose failed image chunk was dropped (_prefill_forward), until they run again
        # or are released: a new request keeps the slot _admit gave it (reserved: no other admission takes it, and the
        # decode gathers move it with its plugin slot); _mask_dead_rows makes their decode rows idle
        self._dead_g: set = set()
        self.prefix = None
        if PREFIX_CACHE:  # live requests may share the fully computed pages of a cached prefix (read-only)
            self.prefix = StackPrefixCache(self.gen, self.kv_cache, self.max_batch)
            self.gen.shared_pages = True
        return self.kv_cache

    def _kv(self, kv_cache):
        kv = kv_cache if kv_cache is not None else self.kv_cache
        if kv is None:
            raise RuntimeError("allocate_kv_cache must run before this hook")
        return kv

    # ================================================================================= warm-up
    def warmup_model_prefill(self, kv_cache=None, enable_trace: bool = True, can_sample_on_device: bool = False, **kw):
        """model_runner.py:4770-4799 phase 1 (``enable_trace=False``) -> ``warmup_serving(phase="prepare")``: every
        prefill bucket and the decode compiled eagerly, the idle state restored; phase 2 (``enable_trace=True``, before
        the decode hook's) -> ``phase="capture"``: the full-width decode trace and, behind it, the TP prefill traces
        (``StackBackend.capture_decode``). Both phases are idempotent in the generator, so the decode hook's calls are
        no-ops after these."""
        self.gen.warmup_serving(self._kv(kv_cache), phase="capture" if enable_trace else "prepare")

    def warmup_model_decode(
        self,
        kv_cache=None,
        enable_trace: bool = True,
        max_batch_size: int | None = None,
        num_blocks: int | None = None,
        can_sample_on_device: bool = False,
        **kw,
    ):
        """model_runner.py:4770-4799: the same two phases (prepared / captured already by ``warmup_model_prefill`` when
        the plugin traces prefill too; ``trace_mode=decode_only`` captures here). After the capture the one decode
        width is declared (model_runner.py:2301-2320: every decode is padded to ``max_num_seqs`` rows). The plugin's
        ``max_batch_size`` (its max_num_seqs) may be below the build width (GLM53_STACK_BUILD_B), never above it."""
        if max_batch_size is not None and not 1 <= int(max_batch_size) <= self.max_batch:
            raise ValueError(
                f"warmup_model_decode max_batch_size {max_batch_size} outside [1, {self.max_batch}] (the construction's "
                f"build width; max_num_seqs {self.max_num_seqs})"
            )
        self.gen.warmup_serving(self._kv(kv_cache), phase="capture" if enable_trace else "prepare")
        if enable_trace:
            self.tt_supported_decode_batch_sizes = (self.max_num_seqs,)

    # ================================================================================= prefill
    def prefill_forward(
        self,
        tokens: torch.Tensor,
        page_table=None,
        kv_cache=None,
        enable_trace: bool = True,
        prompt_lens=None,
        start_pos=None,
        empty_slots=None,
        sampling_params=None,
        **kwargs,
    ):
        """the plugin's prefill (``_prefill_forward``). GLM53_STACK_PREFIX: the call holds the snapshot entry of every
        new request it admits at a hit until it returns (``StackPrefixCache.holding``; the exact split's inner call is
        part of its outer call)"""
        if self._device_grammar_failed:  # DEVICE_GRAMMAR_CONTRACT.md 2b.5
            raise RuntimeError("a deferred decode failed earlier on this adapter: no further decode or prefill")
        if self._deferred is not None:
            raise RuntimeError("prefill_forward while a deferred decode is pending: sample_deferred_decode it first")
        hold = contextlib.nullcontext()
        if self.prefix is not None and start_pos is not None and not kwargs.get("_exact_inner", False):
            hold = self.prefix.holding(self._hit_rows(tokens, start_pos, empty_slots, kv_cache, kwargs))
        with hold:
            return self._prefill_forward(tokens, page_table, kv_cache, enable_trace, prompt_lens, start_pos, empty_slots,
                                         sampling_params, **kwargs)  # fmt: skip

    @staticmethod
    def _image_rows(tokens: torch.Tensor, ends: list, kwargs: dict) -> set:
        """the rows of a prefill call that belong to an image request: image (or video frame) tokens in the history
        through the chunk end, or image / video items from the plugin (an image prompt's text-only leading chunks)"""
        from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID

        out = set()
        for i in range(int(tokens.shape[0])):
            if bool((tokens[i, : int(ends[i])] == IMAGE_TOKEN_ID).any()):
                out.add(i)
                continue
            for key in ("pixel_values", "pixel_values_videos"):
                v = kwargs.get(key)
                r = v[i] if isinstance(v, (list, tuple)) and i < len(v) else None
                if r is not None and not (isinstance(r, (list, tuple)) and all(x is None for x in r)):
                    out.add(i)
                    break
        return out

    def _mask_dead_rows(self, start_pos, slot_remap):
        """the decode positions with the rows of requests whose chunk never ran made idle (-1): none on the text
        class (the multimodal class drops failed image chunks)"""
        return start_pos

    @staticmethod
    def _mm_keys(kwargs: dict, i: int):
        """row i's multimodal items as the prefix keys carry them (``prefix_cache.mm_key_items`` over the plugin's
        ``mm_identifiers`` / ``mm_placeholder_offsets`` / ``mm_placeholder_lengths``, which survive vLLM's payload
        stripping): () for a row without items, None when an item cannot be keyed"""
        from models.autoports.zai_org_glm_5_3_flash.tt.prefix_cache import mm_key_items

        def row(k):
            v = kwargs.get(k)
            r = v[i] if isinstance(v, (list, tuple)) and i < len(v) else None
            return [] if r is None else list(r) if isinstance(r, (list, tuple)) else [r]

        offs, lens, ids = row("mm_placeholder_offsets"), row("mm_placeholder_lengths"), row("mm_identifiers")
        n = max(len(offs), len(lens), len(ids))
        if n == 0:
            return ()
        if not len(offs) == len(lens) == len(ids) == n:
            return None
        return mm_key_items(list(zip(ids, offs, lens)))

    def _prefill_idle(self, plan: dict, tokens, page_table, kv_cache, enable_trace, prompt_lens, starts, slots,
                      next_ids, cuts=None, kwargs=None):  # fmt: skip
        """_mm_plan's idle rows (an image request's whole intermediate chunk held: nothing on the grid past the slot's
        length) stay out of the call: the other rows run as a call of their own with their part of the plan and of the
        prefix cache's cuts (GLM53_STACK_PREFIX_CUT); the idle rows' heads are zeros (an intermediate chunk's head is
        discarded: such a call is host-sampled)"""
        B = int(tokens.shape[0])
        keep = [i for i in range(B) if i not in plan["idle"]]
        out = None
        if keep:
            m = {i: k for k, i in enumerate(keep)}
            part = dict(starts=[plan["starts"][i] for i in keep], ends=[plan["ends"][i] for i in keep],
                        held={m[i]: t for i, t in plan["held"].items() if i in m},
                        hold_ends={m[i]: e for i, e in plan["hold_ends"].items() if i in m},
                        rows={m[i]: r for i, r in plan["rows"].items() if i in m},
                        failed={m[i] for i in plan["failed"] if i in m},
                        vision={m[i] for i in plan["vision"] if i in m}, idle=set(),
                        keys={m[i]: k for i, k in plan["keys"].items() if i in m},
                        fkeys={m[i]: k for i, k in plan["fkeys"].items() if i in m})  # fmt: skip
            out = self._prefill_forward(
                tokens[keep],
                torch.as_tensor(page_table)[keep],
                kv_cache,
                enable_trace,
                [prompt_lens[i] for i in keep],
                [starts[i] for i in keep],
                [slots[i] for i in keep],
                None,
                _mm_plan_given=part,
                _cuts_given={m[i]: c for i, c in (cuts or {}).items() if i in m},
                **({} if next_ids is None else {"next_token_ids": [next_ids[i] for i in keep]}),
                # (the kept rows' image lists: a hit that cannot attach is staged again from them, _mm_restage)
                **{
                    k: [v[i] for i in keep]
                    for k, v in (kwargs or {}).items()
                    if isinstance(v, (list, tuple)) and len(v) == B
                },
            )
        if out is None:
            return torch.zeros(B, 1, int(self.vocab_size))
        full = torch.zeros(B, 1, int(out.shape[-1]), dtype=out.dtype, device=out.device)
        full[keep] = out
        return full

    def _hit_rows(self, tokens, start_pos, empty_slots, kv_cache, kwargs=None) -> dict:
        """a prefill call's NEW requests admitted at start > 0 (``_admit``'s rule: a plugin slot whose generator slot
        holds no live request; a continuation's is live) -> {plugin slot: (start, the row's ids from position 0, its
        image items as the keys carry them: ``_mm_keys``)}"""
        tokens = torch.as_tensor(tokens)
        tokens = tokens[None] if tokens.dim() == 1 else tokens
        starts = [int(v) for v in torch.as_tensor(start_pos).reshape(-1).tolist()]
        slots = list(range(len(starts))) if empty_slots is None else [int(s) for s in empty_slots]
        live = set(self.gen.live_slots(self._kv(kv_cache)))
        return {
            s: (st, tokens[i], self._mm_keys(kwargs or {}, i))
            for i, (s, st) in enumerate(zip(slots, starts))
            if st > 0 and i < tokens.shape[0] and 0 <= s < len(self._alias) and self._alias[s] not in live
        }

    def _prefill_forward(
        self,
        tokens: torch.Tensor,
        page_table=None,
        kv_cache=None,
        enable_trace: bool = True,
        prompt_lens=None,
        start_pos=None,
        empty_slots=None,
        sampling_params=None,
        **kwargs,
    ):
        """model_runner.py:4009-4063 / MODEL_EXECUTION.md:37-61: row ``i`` of ``tokens [B, T]`` (history from position
        0) is the chunk ``tokens[i, start_pos[i]:prompt_lens[i]]`` of the request in plugin slot ``empty_slots[i]``
        (allocated by the plugin: model_runner.py:1299-1364; a first chunk takes the lowest free generator slot, a
        continuation keeps its slot: ``_admit``). The generator takes chunk-local tokens with their length and the
        absolute start (a continuation at the slot's cached length, 64 / 128-aligned), page-table rows trimmed to the
        live blocks. Returns ``(ids [B, 1], None)`` with ``sampling_params`` (device greedy: the first token
        sampled inside the prefill trace; every row must be greedy, which the plugin guarantees for
        ``max_device_top_k=1``) or ``logits [B, 1, V]`` fp32 for host sampling, which the plugin also selects when a
        row is an intermediate chunk (its head output is discarded)."""
        # (prefill_next_token_ids: row i's next chunk's first token, -1 for a final chunk -- the MTP fill's last row)
        next_ids = kwargs.pop("next_token_ids", None)
        mm = [k for k in kwargs if k.startswith(("pixel_values", "image_", "video_", "audio_", "mm_"))]
        if mm and not self.supports_multimodal:
            raise NotImplementedError(f"multimodal prompt on the text-only stack adapter ({mm[0]})")
        kv = self._kv(kv_cache)
        self._spec_settle()
        tokens = torch.as_tensor(tokens)
        if tokens.dim() == 1:
            tokens = tokens[None]
        B = int(tokens.shape[0])
        if prompt_lens is None:
            raise ValueError("prefill_forward needs prompt_lens (the exclusive end of every row's chunk)")
        ends = [int(v) for v in prompt_lens]
        starts = [0] * B if start_pos is None else [int(v) for v in torch.as_tensor(start_pos).reshape(-1).tolist()]
        slots = list(range(B)) if empty_slots is None else [int(s) for s in empty_slots]
        if len(ends) != B or len(starts) != B or len(slots) != B:  # one entry per row (MODEL_EXECUTION.md "Prefill")
            raise ValueError(f"prefill rows {B} vs prompt_lens {len(ends)} start_pos {len(starts)} slots {len(slots)}")
        if next_ids is not None:
            next_ids = [int(v) for v in torch.as_tensor(next_ids).reshape(-1).tolist()]
            if len(next_ids) != B:
                raise ValueError(f"prefill rows {B} vs next_token_ids {len(next_ids)}")
        lens = [e - s for s, e in zip(starts, ends)]
        if any(n < 1 for n in lens) or any(e > int(tokens.shape[1]) for e in ends):
            raise ValueError(
                f"prefill chunks [start, end) {list(zip(starts, ends))} outside tokens [{B}, {tokens.shape[1]}]"
            )
        # GLM53_STACK_PREFIX_EXACT: split a prompt's last chunk at its last 128-aligned position P (head-less
        # [start, P) with the snapshot at P, an inner call of this method), then continue the rows below at P;
        # GLM53_STACK_PREFIX_CUT: no split -- the chunk runs whole and its pass writes the snapshot at P (plan's cuts)
        inner = bool(kwargs.pop("_exact_inner", False))
        given = kwargs.pop("_mm_plan_given", None)  # (_prefill_idle's call for the rows that run: the plan is made)
        cuts = kwargs.pop("_cuts_given", None) or {}  # (and the outer call's prefix-cache cuts for those rows)
        if self.prefix is not None and self.prefix.exact and not inner and given is None:
            # (the multimodal class: every call carries the image kwargs -- a text batch arrives with pixel_values=[None]
            # * B -- so only image requests' rows can skip the split. An image row takes it only as a cut (the snapshot
            # inside the pass that stages its images; the split's inner head-less call carries no image input), only on
            # its final chunk (_mm_plan holds an intermediate one on the grid) and only with item keys)
            skip = ()
            if mm:
                skip = {
                    i
                    for i in self._image_rows(tokens, ends, kwargs)
                    if not self.prefix.cut or next_ids is None or next_ids[i] >= 0 or not self._mm_keys(kwargs, i)
                }
            split = self.prefix.exact_splits(starts, ends, skip=skip) if page_table is not None else {}
            if split and self.prefix.cut:
                cuts = split
            elif split:
                rws = sorted(split)
                self.prefill_forward(tokens[rws], page_table=torch.as_tensor(page_table)[rws], kv_cache=kv_cache,
                                     enable_trace=enable_trace, prompt_lens=[split[i] for i in rws],
                                     start_pos=[starts[i] for i in rws], empty_slots=[slots[i] for i in rws],
                                     sampling_params=None, _exact_inner=True)  # fmt: skip
                for i in rws:
                    starts[i] = split[i]
        # GLM53StackForConditionalGeneration (``_mm_plan``): the rows' image feature rows, an image request's chunk ends
        # kept on the grid (an intermediate chunk's off-grid tail held for its next chunk, which resumes at the slot's
        # length), an off-grid continuation otherwise re-run from position 0, the rows of failed image requests; the
        # text class never gets here with one
        plan = (
            given
            if given is not None
            else (
                self._mm_plan(tokens, starts, ends, slots, kwargs, next_ids, host=sampling_params is None)
                if mm
                else None
            )
        )
        if plan is not None and (plan["hold_ends"] or plan["idle"]) and page_table is not None:
            pt = trim_page_rows(page_table)  # (the blocks of the held tails and of the waiting rows: not written now)
            for i, e in plan["hold_ends"].items():
                self._unwritten.update(_full_blocks(pt[i], plan["ends"][i], e))
            for i in plan["idle"]:
                self._unwritten.update(_full_blocks(pt[i], plan["starts"][i], ends[i]))
        if plan is not None and plan["idle"]:
            return self._prefill_idle(plan, tokens, page_table, kv_cache, enable_trace, ends, starts, slots, next_ids,
                                      cuts, kwargs)  # fmt: skip
        gen_starts = starts if plan is None else plan["starts"]
        if plan is not None and plan["held"]:  # (the held rows' chunk ends and MTP-fill next tokens)
            ends = list(plan["ends"])
            next_ids = list(next_ids)
            for i, t in plan["held"].items():
                next_ids[i] = t
        lens = [e - s for s, e in zip(gen_starts, ends)]
        chunk = torch.zeros(B, max(lens), dtype=torch.int64)
        for i in range(B):
            chunk[i, : lens[i]] = tokens[i, gen_starts[i] : ends[i]].to(torch.int64)
        if page_table is None:
            raise ValueError("prefill_forward needs the rows' page table")
        rows = trim_page_rows(page_table)
        if len(rows) < B:
            raise ValueError(f"prefill page_table has {len(rows)} rows for {B} prompts")
        rows = rows[:B]
        params = None
        if sampling_params is not None:
            params = [row_params(sampling_params, i) for i in range(B)]
            bad = [] if DEVICE_TOP_K > 1 else [i for i, p in enumerate(params) if not p.is_greedy]
            if bad:
                raise ValueError(
                    f"prefill rows {bad} are sampled (temperature > 0 without top_k 1): the stack samples greedily on "
                    "device only; the plugin routes such rows to host sampling under max_device_top_k=1"
                )
        if self.spec:  # Stage 17: another slot's prefill would overwrite the step's candidate KDA rows -> leave first
            self._spec_stop(kv)
        live0 = set(self.gen.live_slots(kv)) if plan is not None else set()  # (before _admit: who is new)
        gslots = self._admit(kv, slots, starts)  # (a re-run continuation keeps its slot: admitted at its own start)
        if plan is not None:  # _mm_plan's held chunks: the end vLLM gave each, under the generator slot _admit chose
            for i, e in plan["hold_ends"].items():
                self._held[gslots[i]] = int(e)
        extra = {"mm_rows": plan["rows"]} if plan is not None and plan["rows"] else {}
        if self.prefix is not None:  # GLM53_STACK_PREFIX: attach confirmed hits, snapshot the on-grid chunk ends
            # (image requests with item keys attach and snapshot under mm_key keys; the other vision rows do neither)
            keys = plan["keys"] if plan is not None else {}
            # (a failed image request admitted at a hit still attaches its snapshot when it can -- its chunk then runs
            # as text in its own blocks, the slot consistent for a decode vLLM may still run -- and never snapshots)
            fhit = {} if plan is None else {
                i: k for i, k in plan["fkeys"].items() if int(starts[i]) > 0 and gslots[i] not in live0
            }  # fmt: skip
            skip = {i for i in plan["vision"] if i not in keys and i not in fhit} if plan is not None else ()
            planned = list(gen_starts)
            gen_starts, pfx = self.prefix.plan(tokens, rows, gslots, gen_starts, ends, skip=skip, pslots=slots,
                                               mm={**keys, **fhit}, unwritten=self._unwritten, noshot=set(fhit),
                                               **({"cuts": cuts} if cuts else {}))  # fmt: skip
            extra.update(pfx)
            for i in [i for i in keys if gen_starts[i] != planned[i]]:  # an image hit that could not attach: from 0
                self._mm_restage(plan, extra, i, tokens, gen_starts[i], ends[i], kwargs,
                                 None if next_ids is None else next_ids[i])  # fmt: skip
            lens = [e - s for s, e in zip(gen_starts, ends)]
            chunk = torch.zeros(B, max(lens), dtype=torch.int64)
            for i in range(B):
                chunk[i, : lens[i]] = tokens[i, gen_starts[i] : ends[i]].to(torch.int64)
        # a failed image request runs as text: from its attached hit or its own position (its own blocks), or from 0
        # when no image lies below vLLM's start (the same KV again). Otherwise -- a run from 0 as text would write
        # placeholder KV over image positions of its prefix, whose blocks vLLM may share -- it does not run: its head
        # is the stop token (the request ends at its final chunk), the chunk vLLM counts computed stays unwritten (no
        # attach reads it, _unwritten), and a decode vLLM still runs for it sees an idle row (_mask_dead_rows)
        drop = set()
        if plan is not None and self.prefix is not None and plan["failed"]:
            from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID

            drop = {
                i
                for i in plan["failed"]
                if gslots[i] in self._dead_g  # (its slot is behind vLLM's position: it can never run again)
                or (gen_starts[i] == 0 < int(starts[i]) and bool((tokens[i, : int(starts[i])] == IMAGE_TOKEN_ID).any()))
            }
        for i in sorted(drop):
            self._dead_g.add(gslots[i])
            self.prefix.cancel(extra, i)
            self._held.pop(gslots[i], None)
            self._unwritten.update(_full_blocks(rows[i], starts[i], plan["hold_ends"].get(i, ends[i])))
            logger.warning(f"GLM53 stack MM: plugin slot {slots[i]}: the failed image request's chunk [{starts[i]}, "
                           f"{ends[i]}) does not run")  # fmt: skip
        if self.spec:  # (before the dropped rows' compaction below: _spec_admit reads the call's own row indices)
            self._spec_admit(gslots, gen_starts, extra.get("prefix_attach", {}), plan["failed"] if plan else ())
        keep = [i for i in range(B) if i not in drop]
        if drop:
            m = {i: k for k, i in enumerate(keep)}
            for key in ("prefix_attach", "snapshot_after", "snapshot_cut", "mm_rows"):
                if key in extra:
                    extra[key] = {m[i]: v for i, v in extra[key].items() if i in m}
                    if not extra[key]:
                        del extra[key]
        # Stage 17: a chunk of generator slot 0 (the slot that can speculate) also fills the MTP layer's cache (the
        # TP prefill's in-trace fill, StackBackend.arm_mtp_prefill) from its history; a chunk's last row takes the next
        # chunk's first token (mtp_fill_ids: the plugin's next_token_ids, else the call's own history past the end), the
        # prompt's last one is the seed's (below). A prefix attach / snapshot of this call happens inside it, after the
        # _spec_stop above; a request that attached (without MTP snapshots) or whose image input failed never speculates
        # (_spec_admit) and is not armed. An image request is armed: the generator points its MTP fill's image positions
        # at the staged feature rows (Glm53Generator._mm_stage, StackBackend.mtp_armed_ids)
        armed = False

        def fill_ids(i):
            return mtp_fill_ids(tokens[i], ends[i], final=params is not None,
                                next_token=None if next_ids is None else next_ids[i], vocab=self.vocab_size)  # fmt: skip

        if self.spec and self.spec_multi_capable and callable(getattr(self.gen.backend, "arm_mtp_prefill", None)):
            # GLM53_SPEC_MULTI: every group base of the call fills its user's MTP cache (every step's bases)
            bases = set(self.gen.spec_all_slots())
            for i, g in enumerate(gslots):
                if g in bases and g not in self._no_spec:
                    armed = bool(self.gen.backend.arm_mtp_prefill(g, fill_ids(i))) or armed
        elif (self.spec and 0 in gslots and 0 not in self._no_spec
                and callable(getattr(self.gen.backend, "arm_mtp_prefill", None))):  # fmt: skip
            i0 = gslots.index(0)
            armed = bool(self.gen.backend.arm_mtp_prefill(0, fill_ids(i0)))
        try:
            out = None
            if keep:
                kp = keep if drop else slice(None)
                out = self.gen.prefill_forward(
                    chunk[kp],
                    page_table=rows[kp],
                    kv_cache=kv,
                    prompt_lens=[lens[i] for i in keep],
                    empty_slots=[gslots[i] for i in keep],
                    start_pos=[gen_starts[i] for i in keep],
                    sampling_params=None if params is None else [params[i] for i in keep],
                    **({"head_rows": [False] * len(keep)} if inner else {}),
                    **extra,
                )
        except Exception:
            if self.prefix is not None:
                self.prefix.abort()
            raise
        finally:
            if armed:
                self.gen.backend.disarm_mtp_prefill()
        if self.prefix is not None:
            self.prefix.commit()
        for i in keep if self._dead_g else ():  # (a request that ran again is no longer dead)
            self._dead_g.discard(gslots[i])
        if self.prefix is not None and plan is not None:  # the blocks this call wrote: every row's [start, end) -- a
            for i in keep:  # failed image request's text KV under vLLM's image hashes stays out of every attach
                b = _full_blocks(rows[i], gen_starts[i], ends[i])
                (self._unwritten.update if i in plan["failed"] else self._unwritten.difference_update)(b)
        elif self._unwritten:
            for i in keep:
                self._unwritten.difference_update(_full_blocks(rows[i], gen_starts[i], ends[i]))
        if drop:  # (the dropped rows' heads: zeros here, the stop token below)
            dev = None if out is None else out.device
            if params is not None:
                full = torch.zeros(B, 1, dtype=torch.int32, device=dev)
                if out is not None:
                    full[keep] = out.reshape(len(keep), 1).to(torch.int32)
            else:
                full = torch.zeros(B, 1, int(out.shape[-1]) if out is not None else int(self.vocab_size), device=dev)
                if out is not None:
                    full[keep] = out.reshape(len(keep), 1, -1).float()
            out = full
        if self.spec:
            for i in keep:
                g = gslots[i]
                self._greedy[g] = params is not None and params[i].is_greedy
                # (GLM53_SPEC_THROUGH_PREFILL: a device-sampled call holds final chunks only -- an intermediate row makes
                # the plugin sample the whole call on the host; any other row may be mid-prefill until a decode carries
                # it)
                (self._pf_open.discard if params is not None else self._pf_open.add)(int(g))
            if params is not None:
                self._spec_seed(kv)
        if plan is not None and plan["failed"]:  # (a dropped NEW row was never admitted: its slot is not marked)
            return self._mm_failed_rows(out, plan["failed"],
                                        [gslots[i] for i in plan["failed"] if i not in drop or gslots[i] in live0],
                                        params is not None)  # fmt: skip
        if params is not None:
            return out.reshape(B, 1).to(torch.int32), None
        return out.reshape(B, 1, -1).float()

    # ================================================================================= decode
    def decode_forward(
        self,
        tokens: torch.Tensor,
        start_pos: torch.Tensor,
        page_table=None,
        kv_cache=None,
        enable_trace: bool = True,
        read_from_device: bool = True,
        sampling_params=None,
        slot_remap=None,
        *,
        reload_inputs: bool = True,
        reload_page_table: bool = False,
        reload_sampling_params: bool = False,
        reset_sampling_state: bool = False,
        **kwargs,
    ):
        """async_decode.py:1335-1440: one decode step of ``tokens [B_pad, 1]`` / ``start_pos [B_pad]`` (-1 on padding
        rows, ``B_pad`` = the declared width) where row ``i`` is plugin slot ``i`` once ``slot_remap`` (row ``i`` reads
        plugin slot ``remap[i]``, a full permutation: model_runner.py:1366-1421) is applied -- absorbed into the slot
        alias (``_permuted``): every row decodes in the generator slot its request lives in (``slots=``), nothing is
        copied, and the alias advances only once the generator accepted the step (the plugin commits its own map then:
        ``note_decode_state_slots_settled``). ``reload_inputs=True`` restages tokens / positions / page rows from the host
        (the generator writes only what changed); ``reload_inputs=False`` (``supports_async_decode``: ASYNC_DECODE,
        async_decode.py:423-481) is a resident chain step (``_chain_decode``). Device route (``sampling_params``
        given): ``read_from_device=False`` returns the generator's ``DecodeOutput`` handle (DP=1 always sends it:
        model_runner.py:4106-4108), ``True`` the ids ``[B_pad, 1]``. Host route (no ``sampling_params``): the logits
        are read back regardless (the generator needs ``read_from_device=True`` without a sampler) and returned as
        ``(logits [B_pad, 1, V] fp32, None)``, which the plugin reads as ``tt_out[rows, -1, :]``
        (model_runner.py:4239-4245)."""
        if "reset_batch" in kwargs:
            raise TypeError("legacy reset_batch keyword: this adapter declares decode_input_update_contract = 1")
        start_pos = self._mask_dead_rows(start_pos, slot_remap)
        if self._device_grammar_failed:  # DEVICE_GRAMMAR_CONTRACT.md 2b.5: a failed deferred step poisons the adapter
            raise RuntimeError("a deferred decode failed earlier on this adapter: no further decode or prefill")
        if kwargs.pop("defer_device_sampling", False):
            if kwargs.get("spec_mode") is not None or kwargs.get("num_valid_drafts") is not None:
                return self._defer_verify(
                    (tokens, start_pos),
                    dict(page_table=page_table, kv_cache=kv_cache, enable_trace=enable_trace, slot_remap=slot_remap,
                         reload_inputs=reload_inputs, reload_page_table=reload_page_table,
                         reload_sampling_params=reload_sampling_params, reset_sampling_state=reset_sampling_state,
                         read_from_device=read_from_device),
                    sampling_params, kwargs,
                )  # fmt: skip
            return self._defer_decode(
                (tokens, start_pos),
                dict(page_table=page_table, kv_cache=kv_cache, enable_trace=enable_trace, slot_remap=slot_remap,
                     reload_inputs=reload_inputs, reload_page_table=reload_page_table,
                     reload_sampling_params=reload_sampling_params, reset_sampling_state=reset_sampling_state),
                sampling_params, kwargs,
            )  # fmt: skip
        if self._deferred is not None:
            raise RuntimeError("decode_forward while a deferred decode is pending: sample_deferred_decode it first")
        self._spec_settle()
        if kwargs.get("spec_mode") is not None or kwargs.get("num_valid_drafts") is not None:
            if not self.spec:
                raise NotImplementedError(
                    f"speculative decode is not enabled on the stack adapter ({SPEC_ENV}=1 with GLM53_SPEC_K)"
                )
            if not reload_inputs:
                raise ValueError("a verify reloads its inputs (DECODE_RELOAD_CONTRACT.md: its block is new every step)")
            return self._verify(
                tokens, start_pos, num_valid_drafts=kwargs.get("num_valid_drafts"), spec_mode=kwargs.get("spec_mode"),
                page_table=page_table, kv_cache=kv_cache, enable_trace=enable_trace, sampling_params=sampling_params,
                slot_remap=slot_remap, reload_page_table=reload_page_table,
                reload_sampling_params=reload_sampling_params, reset_sampling_state=reset_sampling_state,
                read_from_device=read_from_device, token_masks=kwargs.get("_verify_masks"),
                walk_drafts=kwargs.get("_walk_drafts"),
            )  # fmt: skip
        if self.spec:  # an ordinary decode continues every row from its committed state: no speculation under it
            self._spec_stop(self._kv(kv_cache))
        if not reload_inputs:
            if not ASYNC_DECODE:
                raise ValueError(
                    "reload_inputs=False: the stack adapter declares no resident-input chain (supports_async_decode is "
                    "False), every decode reloads its inputs"
                )
            if slot_remap is not None or reload_sampling_params or reset_sampling_state or sampling_params is None:
                raise ValueError(
                    "a resident chain step (reload_inputs=False) carries no slot remap and no sampling reload / reset, "
                    "and is device-sampled (DECODE_RELOAD_CONTRACT.md: those come with reload_inputs)"
                )
            return self._chain_decode(
                self._kv(kv_cache),
                int(torch.as_tensor(tokens).numel()),
                page_table if reload_page_table else None,
                enable_trace,
                read_from_device,
                token_mask=kwargs.get("token_mask"),
            )
        return self._reload_decode(
            self._kv(kv_cache), tokens, start_pos, page_table, enable_trace, read_from_device, sampling_params,
            slot_remap, reload_page_table, reload_sampling_params, reset_sampling_state,
            token_mask=kwargs.get("token_mask"),
        )  # fmt: skip

    def _reload_decode(self, kv, tokens, start_pos, page_table, enable_trace, read_from_device, sampling_params,
                       slot_remap, reload_page_table, reload_sampling_params, reset_sampling_state,
                       token_mask=None):  # fmt: skip
        """decode_forward's reload step (every input restaged from the host): see decode_forward"""
        tokens = torch.as_tensor(tokens).reshape(-1).to(torch.int64)
        positions = torch.as_tensor(start_pos).reshape(-1).to(torch.int64)
        B = int(tokens.numel())
        if int(positions.numel()) != B:
            raise ValueError(f"tokens {B} rows vs start_pos {int(positions.numel())}")
        if B > self.max_num_seqs:
            raise ValueError(f"{B} decode rows exceed the {self.max_num_seqs} plugin slots")
        rows = None
        if page_table is not None:
            rows = trim_page_rows(page_table)
            if int(rows.shape[0]) < B:
                raise ValueError(f"page_table {int(rows.shape[0])} rows < {B} decode rows")
            rows = rows[:B]
        alias = self._permuted(slot_remap)
        common = dict(
            page_table=rows,
            kv_cache=kv,
            slots=alias[:B],
            enable_trace=enable_trace,
            reload_inputs=True,
            reload_page_table=reload_page_table,
            reload_sampling_params=reload_sampling_params,
            reset_sampling_state=reset_sampling_state,
        )
        if token_mask:  # GLM53_DEVICE_GRAMMAR: {plugin row: packed words}, constrained for this step only
            common["token_mask"] = token_mask
        if sampling_params is None:
            logits = self.gen.decode_forward(tokens, positions, sampling_params=None, read_from_device=True, **common)
            self._alias = alias
            self._chain = [alias[i] for i in range(B) if int(positions[i]) >= 0]
            self._pf_open.difference_update(self._chain)
            return logits.reshape(B, 1, -1).float(), None
        params = [row_params(sampling_params, i) for i in range(B)]
        bad = (
            [] if DEVICE_TOP_K > 1 else [i for i, p in enumerate(params) if not p.is_greedy and int(positions[i]) >= 0]
        )
        if bad:
            raise ValueError(
                f"decode rows {bad} are sampled (temperature > 0 without top_k 1): the stack samples greedily on device "
                "only; the plugin routes such rows to host sampling under max_device_top_k=1"
            )
        out = self.gen.decode_forward(
            tokens, positions, sampling_params=params, read_from_device=read_from_device, **common
        )
        self._alias = alias
        self._chain = [alias[i] for i in range(B) if int(positions[i]) >= 0]
        self._pf_open.difference_update(self._chain)
        if self.spec:
            for i in range(B):
                if int(positions[i]) >= 0:
                    self._greedy[alias[i]] = params[i].is_greedy
        if isinstance(out, DecodeOutput):
            return out
        return self.gen.process_decode_output_host(out, is_tokens=True).to(torch.int32)

    def _chain_decode(self, kv, B: int, page_table, enable_trace: bool, read_from_device: bool, token_mask=None):
        """A resident chain step: the last reload step's decode slots (``_chain``; a request mid-prefill holds an active
        generator slot but is not in the plugin's decode batch until a reload adds it) that are still live decode from
        their device-resident token and position (``Glm53Generator.decode_forward(reload_inputs=False, slots=...)``), in
        the generator's slot order. The plugin reads its
        rows in its own order, so the output rows are the alias (plugin row ``i`` = generator slot ``alias[i]``; the
        layout is the last reload step's: a chain step carries no remap); a page-table refresh
        (``reload_page_table``) is reordered from plugin rows to the live slots the same way, and so is a
        ``token_mask`` (GLM53_DEVICE_GRAMMAR: plugin row -> its slot's index among the live slots)."""
        b = self.gen._binding(kv)
        live = [s for s in self._chain if b.slots[s].active and not b.slots[s].finished]
        if not live:
            raise ValueError("a resident chain step (reload_inputs=False) without a live decode row from a reload step")
        live.sort()
        tm = None
        if token_mask:
            idx = {s: j for j, s in enumerate(live)}
            dead = [int(i) for i in token_mask if self._alias[int(i)] not in idx]
            if dead:
                raise ValueError(f"token_mask rows {dead} are not live decode rows of this chain step")
            tm = {idx[self._alias[int(i)]]: w for i, w in token_mask.items()}
        pt = None
        if page_table is not None:
            rows = trim_page_rows(page_table)
            row_of = {self._alias[i]: i for i in range(min(B, int(rows.shape[0])))}
            missing = [s for s in live if s not in row_of]
            if missing:
                raise ValueError(f"page-table refresh without rows for the live generator slots {missing}")
            pt = torch.stack([rows[row_of[s]] for s in live]) if live else None
        empty = torch.zeros(0, dtype=torch.int64)
        out = self.gen.decode_forward(
            empty,
            empty,
            page_table=pt,
            kv_cache=kv,
            slots=live,
            enable_trace=enable_trace,
            sampling_params=[],
            read_from_device=read_from_device,
            reload_inputs=False,
            reload_page_table=pt is not None,
            reload_sampling_params=False,
            reset_sampling_state=False,
            **({"token_mask": tm} if tm else {}),
        )
        order = self._alias[:B]
        if isinstance(out, DecodeOutput):
            return dataclasses.replace(out, rows=order)
        by_slot = dict(zip(live, torch.as_tensor(out).reshape(-1).tolist()))
        ids = torch.tensor([by_slot.get(s, 0) for s in order], dtype=torch.int32)
        return ids.reshape(B, 1)

    # ================================================================================= Stage 17: speculation
    # SPEC_DECODE_CONTRACT.md with the model-owned drafter: the backend's speculative step (tt/spec_mtp.py: the verify
    # of [b, d1..dK], the accept on device, the MTP drafts of the next step -- ONE trace replay) serves the lone live
    # greedy request in generator slot 0. propose_draft_tokens enters it (the bootstrap drafts) or hands out the drafts
    # the last fused step made; a verify of exactly those drafts runs the step (its K + 1 argmax ids: the plugin's walk
    # accepts what the device accepted); any other verify (more live rows, a truncated / foreign block) leaves the
    # speculation and answers column 0 with an ordinary decode (a one-column argmax: one token per row committed).
    # With the prefix cache / image input (both opt-in): every prefill leaves the speculation before its prefix attach /
    # snapshot (the generator refuses a prefill while slot 0 speculates), and a request that attached a prefix-cache
    # entry (without MTP snapshots) or whose image input failed never speculates (_spec_admit: its MTP cache would lack
    # rows) -- its steps decline. An image request speculates: its MTP fill embeds the staged feature rows.
    def _spec_stop(self, kv) -> None:
        """leave the speculation (plain decode inputs restored from the device's committed state), if any"""
        if getattr(self.gen._binding(kv), "spec", None) is not None:
            self.gen.spec_leave(kv)
        self._spec_n = None
        self._spec_active = None

    def _speculable(self, g: int) -> bool:
        """generator slot g's request may be answered by a verify: greedy, or sampled when the verify samples on device
        (GLM53_SPEC_SAMPLED; penalised requests the plugin keeps plain itself)"""
        return bool(self._greedy.get(g, False)) or self.spec_sampled

    def _spec_lone(self, kv) -> bool:
        """generator slot 0 holds the only live request, a greedy one that may speculate, and the next step fits the
        context"""
        b = self.gen._binding(kv)
        live = [s for s in range(b.max_batch) if b.slots[s].active and not b.slots[s].finished]
        return (live == [0] and self._speculable(0) and 0 not in self._no_spec
                and self.gen.spec_room(kv))  # fmt: skip

    @property
    def spec_multi_capable(self) -> bool:
        """GLM53_SPEC_MULTI with the backend's multi-user step (tt/spec_mtp.py groups: G = GLM53_SPEC_MULTI_USERS users
        on the group bases, one step) -- the opt-in plan's multi-row verifies run on it"""
        return bool(self.spec) and self.gen.spec_groups() > 0

    def _spec_partial(self) -> bool:
        """the backend's multi-user step serves any non-empty subset of its groups (Glm53Generator.spec_partial_groups)"""
        return self.spec_multi_capable and self.gen.spec_partial_groups()

    def _spec_multi_pick(self, kv, idle=()):
        """spec_multi_gate over the binding's live slots, per multi-user step in preference order (Glm53Generator
        .spec_steps: the primary, then GLM53_SPEC_MULTI_ALT's alternate) -> (step index, the speculating group bases) of
        the first step whose bases hold every live user, or None. idle (GLM53_SPEC_THROUGH_PREFILL, partial groups): the
        live slots without a decode row (a request mid-prefill) -- kept out of the speculation on idle bases"""
        b = self.gen._binding(kv)
        live = [s for s in range(b.max_batch) if b.slots[s].active and not b.slots[s].finished]
        idle = sorted({int(s) for s in idle} & set(live)) if self.spec_thru_pf else []
        act_live = [s for s in live if s not in idle]
        spec_ok = {s: self._speculable(s) for s in act_live}
        room = {"slots": act_live} if idle else {}  # (the speculating users' room; an idle slot is not one)
        steps = self.gen.spec_steps() or [(self.gen.spec_k(), self.gen.spec_groups(), tuple(self.gen.spec_slots()))]
        for i, (_k, _g, bases) in enumerate(steps):
            act = spec_multi_gate(live, list(bases), spec_ok, self._no_spec,
                                  bool(bases) and bool(act_live) and self.gen.spec_room(kv, step=i, **room),
                                  partial=self._spec_partial(), idle=idle)  # fmt: skip
            if act is not None:
                return i, act
        return None

    def _spec_multi_active(self, kv, idle=()):
        """_spec_multi_pick's speculating group bases, or None"""
        p = self._spec_multi_pick(kv, idle)
        return None if p is None else p[1]

    def _spec_multi_ok(self, kv, idle=()) -> bool:
        """GLM53_SPEC_MULTI gate (spec_multi_gate): v1 = the live requests are exactly the G group bases; with the
        backend's partial groups any non-empty subset of them (idle: live slots kept out, on bases too); every
        speculating one speculable and allowed, every next step fitting"""
        return self._spec_multi_active(kv, idle) is not None

    def _spec_gate(self, kv, idle=()) -> bool:
        return self._spec_multi_ok(kv, idle) if self.spec_multi_capable else self._spec_lone(kv)

    def _enter_idle(self, kv, act) -> dict:
        """spec_enter's idle keyword for the live slots outside the entering bases `act` (none: no keyword)"""
        b = self.gen._binding(kv)
        idle = [s for s in range(b.max_batch) if b.slots[s].active and not b.slots[s].finished and s not in act]
        return {"idle": idle} if idle else {}

    def _spec_admit(self, gslots, starts, attach, failed) -> None:
        """the speculation verdict of the requests one prefill call admits or continues: a request whose MTP cache
        would lack rows never speculates (its steps decline: plain decode) --
          a prefix-cache attach (GLM53_STACK_PREFIX: ``prefix_attach``) -- its [0, start) came from a snapshot entry
            and vLLM's shared blocks; the MTP cache (private to generator slot 0) never saw those positions for it;
          a failed image request (``failed``: _mm_plan's rows whose image input failed) -- its chunks ran as text and
            its head returns the stop token (_mm_failed_rows): it never decodes;
        a fresh request (generator start 0) clears its slot's verdict, a continuation keeps it. An image request
        speculates: the generator points its MTP fill's image positions at the staged feature rows (_mm_stage)."""
        # GLM53_SPEC_SNAPSHOT_MTP (StackBackend.snapshot_has_mtp, F20): the snapshots carry the MTP layer's state, so an
        # attach is a fresh start for the MTP history too (every warm turn of an agentic loop attaches)
        mtp_snap = bool(getattr(self.gen.backend, "snapshot_has_mtp", lambda: False)())
        for i, g in enumerate(gslots):
            if i in failed or (i in attach and not mtp_snap):
                self._no_spec.add(int(g))
            elif int(starts[i]) == 0 or i in attach:
                self._no_spec.discard(int(g))

    def _spec_seed(self, kv) -> None:
        """right after a lone greedy request's prefill (its first token sampled, the head's h = the last prompt row's):
        one bootstrap fills the MTP cache's row L - 1 (the first token after the prompt: the prefill's in-trace fill
        stops at L - 2) and is left again (GLM53_STACK_VLLM_SPEC_SEED=0: off) -- the plugin's first decode is an
        ordinary one, after which the speculation enters at L"""
        # (GLM53_SPEC_THROUGH_PREFILL: a request still mid-prefill stays out, on an idle base)
        idle = sorted(self._pf_open) if self.spec_multi_capable else ()
        if os.environ.get("GLM53_STACK_VLLM_SPEC_SEED", "1") != "1" or not self._spec_gate(kv, idle):
            return
        try:
            if self.spec_multi_capable:  # GLM53_SPEC_MULTI: the live users' own step and bases -- with partial groups
                # a subset (a joining user while others run: spec_enter's default, every base, refused it -- smtp3a
                # 2026-11-13: "no MTP seed" on 20 of 52 entries); the step selected first (no speculation runs here)
                i, act = self._spec_multi_pick(kv, idle)
                self.gen.spec_select(i)
                kw = self._enter_idle(kv, act)
                self.gen.spec_enter(kv, slots=act, **kw)
                self.spec_stats["thru_pf"] += int(bool(kw))
            else:
                self.gen.spec_enter(kv)
        except ValueError as e:  # (page coverage / context: no seed; the speculation simply starts without it)
            logger.warning(f"GLM53 stack spec: no MTP seed ({e})")
            return
        self.gen.spec_leave(kv)
        self.spec_stats["seeds"] += 1

    def _verify(self, tokens, start_pos, *, num_valid_drafts, spec_mode, page_table, kv_cache, enable_trace,
                sampling_params, slot_remap, reload_page_table, reload_sampling_params, reset_sampling_state,
                read_from_device=True, token_masks=None, walk_drafts=None):  # fmt: skip
        """SPEC_DECODE_CONTRACT.md 4a: ``tokens`` / ``start_pos`` ``[B, 1+K]`` (column 0 the committed token, 1..K the
        drafts), ``num_valid_drafts [B]`` -> ``VerifyOutput(argmax_ids)``: the fused step's ``[B, 1+K]`` (return
        column j = the model's choice after column j; the lone row's K + 1 verify argmax ids, padding rows 0) when the
        block is exactly the speculating request's (its bonus at its cache length, the K drafts the device made, no
        other live row); else ``[B, 1]`` from an ordinary decode of column 0 (the plugin commits one token per row:
        model_runner trims the drafts to the answered width). ``read_from_device=False`` on a ``spec_async`` adapter
        (the plugin's async verify): the fused step's ids come back as a ``SpecReadback`` (read_decode_output /
        process_decode_output_host complete it); the fallback's ids are host ids (no read event).
        GLM53_SPEC_DEVICE_MASK (a held verify sampled by _sample_deferred_verify): token_masks = {plugin row: {column j:
        packed words}} draws those columns from the masked target -- the fused step runs ONE device step with them on the
        verify head (Glm53Generator.spec_step(token_mask=): user u's column j = verify row u (K + 1) + j), the fallback
        masks its column 0 on the decode head; walk_drafts [B] = the walk's draft counts (at most the block's
        num_valid_drafts): a speculating row whose walk stops before its K drafts stays fused only when its mask at that
        column forbids the next device draft (the device walk then stops there too: _mask_stops), else the fallback."""
        from models.demos.glm53_flash.tt.vllm_spec import contract_types

        if spec_mode not in ("argmax_ids", "fused_sample"):
            raise NotImplementedError(
                f"spec_mode {spec_mode!r}: the stack adapter verifies in argmax_ids / fused_sample"
            )
        if (token_masks or walk_drafts is not None) and spec_mode != "argmax_ids":
            raise ValueError("a token-masked verify is one device step: argmax_ids, never a fused_sample chain")
        kv = self._kv(kv_cache)
        tok = torch.as_tensor(tokens).to(torch.int64)
        pos = torch.as_tensor(start_pos).to(torch.int64)
        if tok.dim() != 2 or tuple(pos.shape) != tuple(tok.shape):
            raise ValueError(
                f"a verify block is [B, 1+K] tokens and positions, got {tuple(tok.shape)} / {tuple(pos.shape)}"
            )
        B, W = (int(v) for v in tok.shape)
        nv = torch.as_tensor(num_valid_drafts).reshape(-1).to(torch.int64)
        if int(nv.numel()) != B:
            raise ValueError(f"num_valid_drafts {int(nv.numel())} rows vs the block's {B}")
        VerifyOutput = contract_types()["VerifyOutput"]
        alias = self._permuted(slot_remap)
        self._pf_open.difference_update(alias[i] for i in range(B) if int(pos[i, 0]) >= 0)  # (decode rows)
        fused = self._fused_rows if self.spec_multi_capable else self._fused_row  # (GLM53_SPEC_MULTI: every user's row)
        walk = None if walk_drafts is None else torch.as_tensor(walk_drafts).reshape(-1).to(torch.int64)
        stops = None if walk is None else (lambda i, drafts, v: self._mask_stops(token_masks, i, drafts, v))
        r = fused(kv, alias, tok, pos, nv, walk=walk, stops=stops)
        tm = None  # (the fused step's masks by group base)
        if r is not None and token_masks:
            base = r if isinstance(r, dict) else {r: 0}
            off = sorted(set(token_masks) - set(base))
            if off:  # (a padding row never carries a mask: _verify_masks keeps the live rows only)
                raise ValueError(f"token-masked rows {off} are not the speculating rows {sorted(base)}")
            tm = {base[i]: cols for i, cols in token_masks.items()}
        if r is not None:
            rows = trim_page_rows(page_table)[:B] if page_table is not None else None
            if isinstance(r, dict):  # GLM53_SPEC_MULTI: {plugin row: group base} -> the users' rows
                row = None if rows is None else {g: rows[i] for i, g in r.items()}
            else:
                row = None if rows is None else rows[r]
            self._alias, self._chain = alias, []
            if (
                spec_mode == "fused_sample"
            ):  # GLM53_SPEC_STEPS_PER_CALL: up to M device steps, as many as the block holds
                m = max(1, min(self.spec_steps_per_call, W // (self.gen.spec_k() + 1)))
                return self._fused_sample_out(self.gen.spec_step_chain(kv, m, page_row=row), r, B, W)
            mk = {}
            if tm:  # GLM53_SPEC_DEVICE_MASK: ONE device step under the rows' masks (the verify head's flags cleared)
                mk = dict(token_mask=tm)
                self.spec_stats["masked"] = self.spec_stats.get("masked", 0) + 1
            if (
                self.spec_async and not read_from_device
            ):  # the deferred readback: the record's copy rides behind the step
                self._spec_pending = rb = SpecReadback(self.gen.spec_step_submit(kv, page_row=row, **mk), r, B, W)
                return VerifyOutput(spec_mode="argmax_ids", argmax_ids=rb)
            return VerifyOutput(spec_mode="argmax_ids", argmax_ids=self._spec_ids(
                self.gen.spec_step(kv, page_row=row, **mk), r, B, W))  # fmt: skip
        # not the speculating request's block: the ordinary decode of column 0, one committed token per row
        # (GLM53_SPEC_DEVICE_MASK: each constrained row's column-0 mask on the decode head's sampling)
        tm0 = {i: cols[0] for i, cols in (token_masks or {}).items() if 0 in cols}
        if token_masks:
            self.spec_stats["masked_fallback"] = self.spec_stats.get("masked_fallback", 0) + 1
        self._spec_stop(kv)
        self.spec_stats["fallback"] += 1
        out = self._reload_decode(kv, tok[:, 0], pos[:, 0], page_table, enable_trace, True, sampling_params, slot_remap,
                                  reload_page_table, reload_sampling_params, reset_sampling_state,
                                  token_mask=tm0 or None)  # fmt: skip
        if isinstance(out, tuple):  # host route: (logits [B, 1, V], None) -> the greedy rows' argmax
            ids = out[0][:, 0, : self.vocab_size].argmax(dim=-1).to(torch.int32)
        else:
            ids = torch.as_tensor(out).to(torch.int32)
        if spec_mode == "fused_sample":  # (one committed token per row: column 0's, count 1)
            return VerifyOutput(spec_mode="fused_sample", accepted_token_ids=ids.reshape(B, 1),
                                accepted_counts=torch.ones(B, dtype=torch.int32))  # fmt: skip
        return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids.reshape(B, 1))

    def _note_w8(self, n: int) -> None:
        """GLM53_SPEC_W8_VERIFY: n device steps of the current step counted under spec_stats "w8_<G>x<K>" when it
        verifies 8 rows of a wider build (the pair / 4 x 1 steps; the key appears with its first step, so the default
        stats are unchanged)"""
        steps = self.gen.spec_steps()
        if not steps:
            return
        K, G, _b = steps[self.gen.spec_current()]
        if int(G) * (int(K) + 1) == 8 < int(self.max_batch) and int(G) > 1:
            k = f"w8_{int(G)}x{int(K)}"
            self.spec_stats[k] = self.spec_stats.get(k, 0) + int(n)

    def _fused_sample_out(self, recs: list, r, B: int, W: int):
        """a chain's records -> ``VerifyOutput(fused_sample)`` (fused_sample_block) + the adapter's bookkeeping: the
        committed count its proposal must continue (_spec_n: total - 1), the stats (fused per device step)"""
        from models.demos.glm53_flash.tt.vllm_spec import PLACEHOLDER_TOKEN_ID, contract_types

        ids, counts, total = fused_sample_block(recs, r, B, W, PLACEHOLDER_TOKEN_ID)
        multi = isinstance(r, dict)
        self._spec_n = {g: t - 1 for g, t in total.items()} if multi else total - 1
        st = self.spec_stats
        f0 = st["fused"]
        st["fused"] += len(recs)
        self._note_w8(len(recs))
        st["calls"] += 1
        st["committed"] += sum(total.values()) if multi else total
        if st["fused"] // 256 > f0 // 256:
            per = st["fused"] * (len(r) if multi else 1)
            logger.info(f"GLM53 stack spec{' (multi)' if multi else ''}: {st} (tau per user per device step "
                        f"{st['committed'] / max(1, per):.2f}, {st['fused'] / max(1, st['calls']):.2f} steps per "
                        "verify)")  # fmt: skip
        return contract_types()["VerifyOutput"](
            spec_mode="fused_sample", accepted_token_ids=ids, accepted_counts=counts
        )

    @staticmethod
    def _walks_fused(i: int, drafts: list, K: int, nv, walk, stops) -> int | None:
        """the block columns 1..v of plugin row i that must hold the device's drafts (v = its num_valid_drafts), or
        None when the fused step cannot answer the row: all K drafts, with a walk over all of them (walk None: the
        block's counts); GLM53_SPEC_DEVICE_MASK: a walk of w < K drafts (the scheduler cut a structured row's drafts at
        its grammar, or the plugin walks it with fewer) when the row's mask at column w forbids device draft w + 1
        (stops(i, drafts, w)) -- the device's walk, over all K drafts, then stops at or before w as the plugin's does"""
        v = int(nv[i])
        w = v if walk is None else int(walk[i])
        if not 0 <= w <= v <= K:
            return None
        if w == K or (stops is not None and w < len(drafts) and stops(i, drafts, w)):
            return v
        return None

    def _fused_row(self, kv, alias, tok, pos, nv, walk=None, stops=None):
        """the plugin row of the speculating request when the verify block is exactly its next step (else None): one
        live row, in generator slot 0, column 0 = the step's bonus at the slot's cache length, the K consecutive
        positions after it, and all K of the drafts the device made (GLM53_SPEC_DEVICE_MASK: the first v of them, the
        rest padding, when the row's mask stops the walk -- _walks_fused)"""
        b = self.gen._binding(kv)
        sp = getattr(b, "spec", None)
        K = self.gen.spec_k()
        B, W = (int(v) for v in tok.shape)
        live = [i for i in range(B) if int(pos[i, 0]) >= 0]
        if sp is None or len(live) != 1 or W < K + 1:  # (GLM53_SPEC_STEPS_PER_CALL: the block is M (K + 1) wide)
            return None
        r = live[0]
        p0 = int(pos[r, 0])
        if alias[r] != 0 or p0 != int(b.slots[0].seq_len) or int(tok[r, 0]) != int(sp["bonus"]):
            return None
        v = self._walks_fused(r, [int(x) for x in sp["drafts"]], K, nv, walk, stops)
        if v is None:
            return None
        if [int(x) for x in tok[r, 1 : v + 1].tolist()] != [int(x) for x in sp["drafts"]][:v]:
            return None
        if [int(x) for x in pos[r, : v + 1].tolist()] != list(range(p0, p0 + v + 1)):
            return None
        if any(int(x) >= 0 for x in pos[r, v + 1 :].tolist()):  # (a padded column carries position -1)
            return None
        return r

    def _fused_rows(self, kv, alias, tok, pos, nv, walk=None, stops=None):
        """GLM53_SPEC_MULTI: {plugin row: group base} when the verify block is exactly the G users' next step (every
        live row a group base's request, all G of them, each _fused_row's conditions against its own bonus / drafts /
        cache length, the drafts as _walks_fused), else None"""
        b = self.gen._binding(kv)
        sp = getattr(b, "spec", None)
        K = self.gen.spec_k()  # (the CURRENT step's: GLM53_SPEC_MULTI_ALT's alternate drafts fewer than the block's
        # effective_k -- its rows' columns past K are the plugin's padding, position -1)
        B, W = (int(v) for v in tok.shape)
        live = [i for i in range(B) if int(pos[i, 0]) >= 0]
        bases = list(self._spec_active or self.gen.spec_slots())  # (partial groups: the entered subset)
        if sp is None or "groups" not in sp or W < K + 1 or sorted(alias[i] for i in live) != bases:
            return None
        out = {}
        for i in live:
            g, p0 = alias[i], int(pos[i, 0])
            mine = sp["groups"][g]
            if p0 != int(b.slots[g].seq_len) or int(tok[i, 0]) != int(mine["bonus"]):
                return None
            d = [int(x) for x in mine["drafts"]][:K]
            v = self._walks_fused(i, d, K, nv, walk, stops)
            if v is None:
                return None
            if [int(x) for x in tok[i, 1 : v + 1].tolist()] != d[:v]:
                return None
            if [int(x) for x in pos[i, : v + 1].tolist()] != list(range(p0, p0 + v + 1)):
                return None
            if any(int(x) >= 0 for x in pos[i, v + 1 :].tolist()):  # (a padded column carries position -1)
                return None
            out[i] = g
        return out

    def _spec_ids(self, rec: dict, r, B: int, W: int) -> torch.Tensor:
        """a fused step's record -> the verify's ``[B, W]`` argmax ids (row r: the K + 1 verify argmax, padding rows 0)
        + the adapter's bookkeeping (the accepted count its proposal must continue, the stats). GLM53_SPEC_MULTI: r =
        {plugin row: group base}, rec = {group base: record}"""
        if isinstance(r, dict):
            ids = torch.zeros(B, W, dtype=torch.int32)
            self._spec_n = {}
            for i, g in r.items():  # (the step's K + 1 verify ids; columns past them -- a smaller K -- padding 0)
                a = [int(v) for v in rec[g]["a"][:W]]
                ids[i, : len(a)] = torch.tensor(a, dtype=torch.int32)
                self._spec_n[g] = int(rec[g]["n"])
                self.spec_stats["committed"] += int(rec[g]["n"]) + 1
            self.spec_stats["fused"] += 1
            self._note_w8(1)
            if self.spec_stats["fused"] % 256 == 0:
                st = self.spec_stats
                logger.info(f"GLM53 stack spec (multi): {st} (tau per user "
                            f"{st['committed'] / max(1, st['fused'] * len(r)):.2f})")  # fmt: skip
            return ids
        ids = torch.zeros(B, W, dtype=torch.int32)
        # the step's K + 1 verify ids; a wider block (argmax_ids on a GLM53_SPEC_STEPS_PER_CALL plan) is 0 past them
        a = [int(v) for v in rec["a"][:W]]
        ids[r, : len(a)] = torch.tensor(a, dtype=torch.int32)
        self._spec_n = int(rec["n"])
        self.spec_stats["fused"] += 1
        self.spec_stats["committed"] += int(rec["n"]) + 1
        if self.spec_stats["fused"] % 256 == 0:
            st = self.spec_stats
            logger.info(f"GLM53 stack spec: {st} (tau {st['committed'] / max(1, st['fused']):.2f})")
        return ids

    def _spec_collect(self, rb: SpecReadback) -> torch.Tensor:
        """complete a deferred verify (once; later calls return its ids)"""
        with self._spec_lock:
            if rb.ids is None:
                rb.ids = self._spec_ids(self.gen.spec_step_collect(rb.handle), rb.row, rb.B, rb.W)
                self.spec_stats["deferred"] += 1
            if self._spec_pending is rb:
                self._spec_pending = None
            return rb.ids

    def _spec_settle(self) -> None:
        """every entry point that reads or moves slot state first completes an outstanding deferred verify (the plugin
        completes it at its finalize; this covers a caller that never did)"""
        if self._spec_pending is not None:
            self._spec_collect(self._spec_pending)

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        """SPEC_DECODE_CONTRACT.md 4b (after every commit): ``DraftOutput([B, K] ids, num_valid [B])`` -- K drafts for
        the lone live greedy request in generator slot 0 (the bootstrap's when it is not speculating yet, else the ones
        the last fused step made, which continue exactly its committed block), 0 for every row otherwise (declining
        leaves the speculation: the next step is an ordinary decode, or the plugin's one verify that resolves a
        multi-token commit, answered by column 0). A held step (decode_forward(defer_device_sampling=True)) is
        sampled first: a proposal before it raises."""
        from models.demos.glm53_flash.tt.vllm_spec import PLACEHOLDER_TOKEN_ID, contract_types

        if self._deferred is not None:
            raise RuntimeError(
                "propose_draft_tokens while a deferred decode is pending: sample_deferred_decode it first"
            )
        DraftOutput = contract_types()["DraftOutput"]
        K = int(num_drafts)
        ct = torch.as_tensor(committed_tokens).to(torch.int64)
        cp = torch.as_tensor(committed_positions).to(torch.int64)
        ac = torch.as_tensor(accepted_counts).reshape(-1).to(torch.int64)
        B = int(ct.shape[0])
        drafts = torch.full((B, K), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        nvalid = torch.zeros(B, dtype=torch.int32)
        if not self.spec or self.kv_cache is None:
            return DraftOutput(draft_token_ids=drafts, num_valid=nvalid)
        self._spec_settle()
        kv = self.kv_cache
        b = self.gen._binding(kv)
        live = [i for i in range(B) if int(cp[i, 0]) >= 0]
        if self.spec_multi_capable:
            return self._propose_multi(K, ct, cp, ac, b, kv, live, drafts, nvalid, DraftOutput)
        r = live[0] if len(live) == 1 else None
        Kp = spec_plugin_k(self.gen.spec_k(), self.spec_steps_per_call)  # (the plugin's effective_k)
        ok = r is not None and self._alias[r] == 0 and K == Kp and self._spec_lone(kv)
        if ok:
            last = int(ac[r]) - 1
            # the block's last committed token sits at the slot's cache length (the next input: model_runner
            # _committed_positions -- column j at the verify input's position + 1 + j)
            ok = int(cp[r, last]) == int(b.slots[0].seq_len)
        sp = getattr(b, "spec", None)
        if ok and sp is not None:  # (_spec_n None: entered, no step yet -- a repeated proposal of the same state)
            if (self._spec_n is not None and last != self._spec_n) or int(ct[r, last]) != int(sp["bonus"]):
                raise RuntimeError(
                    f"proposal after a fused verify: the plugin committed {last + 1} tokens ending {int(ct[r, last])}, "
                    f"the device {self._spec_n + 1 if self._spec_n is not None else None} ending {sp['bonus']}"
                )
            d = list(sp["drafts"])
        elif ok:
            try:
                d = self.gen.spec_enter(kv)
            except ValueError as e:  # (a refusal of the generator's: page coverage / context -> decline this step)
                logger.warning(f"GLM53 stack spec: no bootstrap ({e})")
                ok = False
            else:
                self._spec_n = None
                self.spec_stats["enters"] += 1
        if not ok:
            self._spec_stop(kv)
            self.spec_stats["declines"] += 1
            return DraftOutput(draft_token_ids=drafts, num_valid=nvalid)
        # (the device's K drafts: fewer than the block's effective_k with GLM53_SPEC_STEPS_PER_CALL)
        kk = min(K, len(d))
        drafts[r, :kk] = torch.tensor([int(v) for v in d[:kk]], dtype=torch.int32)
        nvalid[r] = kk
        self.spec_stats["proposals"] += 1
        return DraftOutput(draft_token_ids=drafts, num_valid=nvalid)

    def _propose_multi(self, K, ct, cp, ac, b, kv, live, drafts, nvalid, DraftOutput):
        """propose_draft_tokens of GLM53_SPEC_MULTI: K drafts for every live row when the live requests are exactly the
        G greedy users on the group bases (_spec_multi_ok) and each row's committed block ends at its slot's cache
        length -- the bootstrap's drafts (entering) or the last fused step's, which continue exactly its committed
        block per user; else every row declines (the speculation is left: the next step decodes plainly)"""
        rows = {i: self._alias[i] for i in live}
        Kp = spec_plugin_k(self.gen.spec_k_max(), self.spec_steps_per_call)  # (K: the plugin's effective_k)
        # GLM53_SPEC_THROUGH_PREFILL: a live generator slot without a row in this step (a request mid-prefill) is idle
        idle = [s for s in range(b.max_batch) if b.slots[s].active and not b.slots[s].finished
                and s not in rows.values()]  # fmt: skip
        pick = self._spec_multi_pick(kv, idle) if K == Kp else None
        active = pick[1] if pick is not None else None
        ok = active is not None and sorted(rows.values()) == active
        if ok and ((self._spec_active is not None and active != self._spec_active)
                   or pick[0] != self.gen.spec_current()):  # fmt: skip
            # (partial groups: a user joined / left; GLM53_SPEC_MULTI_ALT: the users moved to the other step) -> leave,
            # enter the new set below
            self._spec_stop(kv)
        last = {i: int(ac[i]) - 1 for i in live}
        if ok:
            ok = all(int(cp[i, last[i]]) == int(b.slots[g].seq_len) for i, g in rows.items())
        sp = getattr(b, "spec", None)
        d = None
        if ok and sp is not None:  # (_spec_n None: entered, no step yet -- a repeated proposal of the same state)
            for i, g in rows.items():
                n = self._spec_n.get(g) if isinstance(self._spec_n, dict) else None
                if (n is not None and last[i] != n) or int(ct[i, last[i]]) != int(sp["groups"][g]["bonus"]):
                    raise RuntimeError(
                        f"proposal after a fused verify (slot {g}): the plugin committed {last[i] + 1} tokens ending "
                        f"{int(ct[i, last[i]])}, the device {None if n is None else n + 1} ending {sp['groups'][g]['bonus']}"
                    )
            d = {g: list(sp["groups"][g]["drafts"]) for g in rows.values()}
        elif ok:
            try:
                self.gen.spec_select(pick[0])  # (no speculation runs: _spec_stop above / never entered)
                kw = self._enter_idle(kv, active) if self._spec_partial() else None
                d = self.gen.spec_enter(kv, slots=active, **kw) if kw is not None else self.gen.spec_enter(kv)
            except ValueError as e:  # (a refusal of the generator's: page coverage / context -> decline this step)
                logger.warning(f"GLM53 stack spec: no multi-user bootstrap ({e})")
                ok = False
            else:
                self._spec_n = None
                self._spec_active = active
                self.spec_stats["enters"] += 1
                self.spec_stats["thru_pf"] += int(bool(kw))
        if not ok:
            self._spec_stop(kv)
            self.spec_stats["declines"] += 1
            return DraftOutput(draft_token_ids=drafts, num_valid=nvalid)
        for i, g in rows.items():
            kk = min(K, len(d[g]))  # (the current step's drafts: GLM53_SPEC_MULTI_ALT's alternate makes fewer)
            drafts[i, :kk] = torch.tensor([int(v) for v in d[g][:kk]], dtype=torch.int32)
            nvalid[i] = kk
        self.spec_stats["proposals"] += 1
        return DraftOutput(draft_token_ids=drafts, num_valid=nvalid)

    # ================================================================================= slot aliasing
    def _permuted(self, slot_remap) -> list:
        """The alias after the plugin's gather ``slot_remap`` (row ``i`` reads plugin slot ``remap[i]``: the one
        encoding the plugin sends, a full-width int tensor that permutes every slot, model_runner.py:1366-1421), the
        current alias without one. Row ``i`` keeps the generator slot its request already decodes in, so no state
        moves. The remap permutes the plugin's max_num_seqs slots; the alias entries past them (GLM53_STACK_BUILD_B's
        spare generator slots) stay."""
        n = self.max_num_seqs
        if slot_remap is None:
            return self._alias
        remap = [int(x) for x in torch.as_tensor(slot_remap).reshape(-1).tolist()]
        if len(remap) != n or sorted(remap) != list(range(n)):
            raise ValueError(f"slot_remap {remap} is not a full-width permutation of the {n} slots")
        return [self._alias[s] for s in remap] + self._alias[n:]

    def _admit(self, kv, slots: list, starts: list) -> list:
        """The generator slots of a prefill batch's plugin slots. A new request (chunk start 0 in a plugin slot whose
        generator slot holds none) takes the lowest free generator slot: its alias entry is swapped with the free
        plugin slot that held that generator slot, invisible to the plugin, so the live generator slots stay as low as
        the plugin's rows (the generator's decode width covers slots 0..max live). A continuation keeps its slot.
        Plugin slots < max_num_seqs; the free generator slots range over the build (GLM53_STACK_BUILD_B: a spare
        entry of the alias then takes the new request's previous generator slot)."""
        n = self.max_batch
        if any(not 0 <= s < self.max_num_seqs for s in slots):
            raise ValueError(f"empty_slots {slots} outside [0, {self.max_num_seqs})")
        live = set(self.gen.live_slots(kv))
        alias, taken = list(self._alias), set(live) | self._dead_g
        for s, start in zip(slots, starts):
            g = alias[s]
            if g in self._dead_g:  # a request whose failed chunk was dropped: its reserved slot (_prefill_forward)
                continue
            # a continuation: its request already holds this generator slot (its first chunk made it live); with the
            # prefix cache a start > 0 in a slot without a live request is a NEW request vLLM admitted with its first
            # `start` tokens cached (StackPrefixCache.plan attaches it), admitted like a first chunk below
            if start > 0 and (self.prefix is None or g in live):
                if g not in live:
                    raise RuntimeError(
                        f"prefill continuation at {start} in plugin slot {s}: generator slot {g} holds no live request "
                        f"(alias {alias}, live {sorted(live)})"
                    )
                taken.add(g)
                continue
            if (
                g in live
            ):  # the plugin never hands a fresh request a held slot (model_runner._alloc_prefill_state_slots)
                raise RuntimeError(
                    f"new request in plugin slot {s}: generator slot {g} still holds a live request (alias {alias}, "
                    f"live {sorted(live)}): the plugin's ownership map and the alias diverged"
                )
            free = [x for x in range(n) if x not in taken]
            if self.spec and self.spec_multi_capable:  # GLM53_SPEC_MULTI: the free group bases first (the users that
                # can speculate sit there: no slot moves) -- the primary step's, then GLM53_SPEC_MULTI_ALT's others
                order = {x: i for i, x in enumerate(self.gen.spec_all_slots())}
                free.sort(key=lambda x: (order.get(x, len(order)), x))
            if not free:
                raise RuntimeError(f"no free generator slot for the prefill batch {slots} (live {sorted(live)})")
            lowest = free[0]
            if lowest != g:
                j = alias.index(lowest)
                alias[s], alias[j] = lowest, g
            taken.add(lowest)
        self._alias = alias
        return [alias[s] for s in slots]

    # ================================================================================= device grammar
    # vllm-tt-plugin DEVICE_GRAMMAR_CONTRACT.md: the plugin builds the grammar bitmask after execute_model submitted the
    # step. The stack's sampling is fused into the decode trace's head program, so instead of the contract's forward-now
    # / sample-later split (section 2a.1) decode_forward(defer_device_sampling=True) holds the whole step and
    # sample_deferred_decode runs it with the mask in the head's top-K scan. The plugin submits no other decode before it
    # consumes the held step, so holding it moves only the step's start, behind the host's mask fill.
    device_grammar_enabled = False
    _deferred = None
    _device_grammar_failed = False

    def enable_device_grammar(self) -> None:
        """called once at load when supports_device_grammar is declared: enabled when GLM53_DEVICE_GRAMMAR=1 and the
        backend's sampling head carries the vocab mask, else left disabled (the plugin then keeps host sampling)"""
        self.device_grammar_enabled = DEVICE_GRAMMAR and bool(getattr(self.gen.backend, "supports_token_mask", False))

    def _defer_decode(self, args: tuple, kw: dict, sampling_params, extra: dict) -> "_DeferredDecode":
        """decode_forward(defer_device_sampling=True): validate and hold the step (nothing reaches the device, no seed /
        remap / sampler state changes) until sample_deferred_decode brings the sampling params and the mask. A reload
        step and a resident chain step (reload_inputs=False, the plugin's plan when the decode layout is unchanged) are
        both held and run as they were submitted."""
        if not self.device_grammar_enabled:
            raise RuntimeError("defer_device_sampling without enable_device_grammar")
        if self._device_grammar_failed:
            raise RuntimeError("a deferred decode failed earlier on this adapter; device grammar is disabled")
        if self._deferred is not None:
            raise RuntimeError("a second deferred decode while one is pending")
        if sampling_params is not None:
            raise ValueError("a deferred decode takes its sampling params at sample_deferred_decode")
        if extra.get("spec_mode") is not None or extra.get("num_valid_drafts") is not None:
            raise ValueError("a deferred decode is an ordinary decode (no verify)")
        self._deferred = _DeferredDecode(args, kw)
        return self._deferred

    def _defer_verify(self, args: tuple, kw: dict, sampling_params, extra: dict) -> "_DeferredDecode":
        """decode_forward(spec_mode="argmax_ids", defer_device_sampling=True) (supports_spec_device_mask,
        SPEC_DECODE_CONTRACT.md 4j): validate and hold the verify -- nothing reaches the device, no alias / slot /
        speculation state changes -- until sample_deferred_decode brings the step's sampling params, its token mask and
        the walk's draft counts. At most one held step (a verify or an ordinary decode); a prefill or another decode
        before it is sampled raises (prefill_forward / decode_forward)."""
        if not self.spec_device_mask:
            raise RuntimeError(
                "defer_device_sampling on a verify: the adapter declares no supports_spec_device_mask "
                f"({SPEC_DEVICE_MASK_ENV}=1)"
            )
        if self._deferred is not None:
            raise RuntimeError("a second deferred decode while one is pending")
        if sampling_params is not None:
            raise ValueError("a token-masked verify takes its sampling params at sample_deferred_decode")
        if extra.get("spec_mode") != "argmax_ids":
            raise ValueError(
                f"a token-masked verify is an argmax_ids verify (one device step), not spec_mode "
                f"{extra.get('spec_mode')!r}"
            )
        if not kw["reload_inputs"]:
            raise ValueError("a verify reloads its inputs (DECODE_RELOAD_CONTRACT.md: its block is new every step)")
        tok, pos = (torch.as_tensor(v) for v in args)
        if tok.dim() != 2 or tuple(pos.shape) != tuple(tok.shape) or int(tok.shape[1]) < 2:
            raise ValueError(
                f"a verify block is [B, 1+K] tokens and positions, got {tuple(tok.shape)} / {tuple(pos.shape)}"
            )
        nv = extra.get("num_valid_drafts")
        nv = None if nv is None else torch.as_tensor(nv).reshape(-1).to(torch.int64).clone()
        if nv is None or int(nv.numel()) != int(tok.shape[0]) or bool(((nv < 0) | (nv > int(tok.shape[1]) - 1)).any()):
            raise ValueError(
                f"a verify's num_valid_drafts: one count in [0, {int(tok.shape[1]) - 1}] per block row, got "
                f"{None if nv is None else nv.tolist()}"
            )
        held = dict(kw, spec_mode="argmax_ids", num_valid_drafts=nv)
        if extra.get("accepted_counts") is not None:
            held["accepted_counts"] = extra["accepted_counts"]
        self._deferred = _DeferredDecode(args, held, spec=True)
        return self._deferred

    def _verify_masks(self, grammar_bitmask, pos: torch.Tensor, walk: torch.Tensor) -> dict:
        """a held verify's token mask (int32 [rows, 1+K, ceil(V / 32)] over the block's rows and columns, xgrammar's
        packing: bit t % 32 of word t // 32 allows token t; a column of -1 words constrains nothing; None: no row
        constrained) -> {plugin row: {column j: words}} for the constrained columns a live row can commit (j <= its
        walk's draft count; a later column is never read and stays unconstrained). Another dtype / shape / width, or
        such a column that allows no token, raises."""
        if grammar_bitmask is None:
            return {}
        B, W = (int(v) for v in pos.shape)
        V = int(self.gen.backend.vocab_size)
        nw = -(-V // 32)
        bm = torch.as_tensor(grammar_bitmask)
        if bm.dtype != torch.int32 or tuple(bm.shape) != (B, W, nw):
            raise ValueError(
                f"grammar_bitmask must be int32 [{B}, {W}, {nw}] (the verify block's rows and columns, ceil(V / 32) "
                f"words), got {bm.dtype} {tuple(bm.shape)}"
            )
        bm = bm.to(torch.int64) & 0xFFFFFFFF
        last = (1 << (V % 32)) - 1 if V % 32 else 0xFFFFFFFF  # (the last word's bits past the vocabulary)
        out, empty = {}, []
        for i in range(B):
            if int(pos[i, 0]) < 0:  # (a padding row commits nothing)
                continue
            for j in range(min(int(walk[i]), W - 1) + 1):
                col = bm[i, j]
                if bool((col == 0xFFFFFFFF).all()):
                    continue
                if not (bool(col[:-1].any()) or int(col[-1]) & last):
                    empty.append([i, j])
                    continue
                out.setdefault(i, {})[j] = col
        if empty:
            raise ValueError(f"grammar_bitmask allows no token at (row, column) {empty}")
        return out

    @staticmethod
    def _mask_stops(token_masks, i: int, drafts: list, w: int) -> bool:
        """plugin row i's mask at column w forbids device draft w + 1 (drafts[w]): its masked draw there never equals
        it, so the device's walk stops at or before column w"""
        words = (token_masks or {}).get(i, {}).get(w)
        if words is None:
            return False
        d = int(drafts[w])
        return 0 <= d < 32 * int(words.numel()) and not (int(words[d // 32]) >> (d % 32)) & 1

    def _sample_deferred_verify(self, payload, sampling_params, grammar_bitmask, num_valid_drafts):
        """sample_deferred_decode of a held verify (SPEC_DECODE_CONTRACT.md 4j): validated before anything runs -- the
        step's sampling params, the walk's draft counts (num_valid_drafts [rows], at most the submitted ones), the mask
        (_verify_masks); a refusal latches the adapter as the ordinary deferred decode's does -- then the verify runs
        as decode_forward(spec_mode="argmax_ids") with the constrained columns: the same answer as an immediate verify
        (a SpecReadback under GLM53_STACK_VLLM_SPEC_ASYNC with read_from_device=False, else the host ids). Every failure
        latches (_device_grammar_failed: no further decode or prefill)."""
        self._deferred = None
        tokens, start_pos = payload.args
        kw = dict(payload.kw)
        try:
            if sampling_params is None:
                raise ValueError(
                    "a token-masked verify samples on the device: sample_deferred_decode needs sampling_params"
                )
            sub = kw["num_valid_drafts"]
            walk = sub
            if num_valid_drafts is not None:
                walk = torch.as_tensor(num_valid_drafts).reshape(-1).to(torch.int64)
                if int(walk.numel()) != int(sub.numel()) or bool(((walk < 0) | (walk > sub)).any()):
                    raise ValueError(
                        f"num_valid_drafts {walk.tolist()} at sampling: one count per row in [0, the submitted "
                        f"{sub.tolist()}]"
                    )
            masks = self._verify_masks(grammar_bitmask, torch.as_tensor(start_pos).to(torch.int64), walk)
            return self.decode_forward(tokens, start_pos, sampling_params=sampling_params, _verify_masks=masks,
                                       _walk_drafts=walk, **kw)  # fmt: skip
        except BaseException:
            self._device_grammar_failed = True
            raise

    def _grammar_rows(self, grammar_bitmask, rows: int) -> dict:
        """vLLM's packed grammar bitmask (int32 [rows, ceil(V / 32)], the padded batch in post-remap order; an
        unconstrained row is all -1) -> {row: words} for the constrained rows; another dtype or width, or a row that
        allows no token, raises"""
        if grammar_bitmask is None:
            return {}
        bm = torch.as_tensor(grammar_bitmask)
        nw = -(-int(self.gen.backend.vocab_size) // 32)
        if bm.dtype != torch.int32 or bm.dim() != 2 or int(bm.shape[1]) != nw:
            raise ValueError(f"grammar_bitmask must be int32 [rows, {nw}], got {bm.dtype} {tuple(bm.shape)}")
        bm = bm.to(torch.int64) & 0xFFFFFFFF
        out = {}
        for r in range(min(rows, int(bm.shape[0]))):
            row = bm[r]
            if bool((row == 0xFFFFFFFF).all()):
                continue
            if not bool(row.any()):
                raise ValueError(f"grammar_bitmask row {r} allows no token")
            out[r] = row
        return out

    def sample_deferred_decode(self, payload, sampling_params=None, grammar_bitmask=None, num_valid_drafts=None,
                               **kw):  # fmt: skip
        """the held step with its sampling params and grammar mask: returns what decode_forward(sampling_params=...,
        read_from_device=False) returns (device tokens; read_decode_output / process_decode_output_host read them).
        A held verify (GLM53_SPEC_DEVICE_MASK): grammar_bitmask int32 [rows, 1+K, ceil(V / 32)] or None,
        num_valid_drafts [rows] (at most the submitted counts) -> the verify's unread VerifyOutput
        (_sample_deferred_verify)"""
        if payload is None or payload is not self._deferred:
            raise ValueError("sample_deferred_decode: not the pending deferred decode")
        if payload.spec:
            return self._sample_deferred_verify(payload, sampling_params, grammar_bitmask, num_valid_drafts)
        if sampling_params is None:
            self._device_grammar_failed = True
            raise ValueError("sample_deferred_decode needs sampling_params")
        self._deferred = None
        tokens, start_pos = payload.args
        try:
            token_mask = self._grammar_rows(grammar_bitmask, int(torch.as_tensor(tokens).numel()))
            return self.decode_forward(tokens, start_pos, sampling_params=sampling_params, read_from_device=False,
                                       token_mask=token_mask or None, **payload.kw)  # fmt: skip
        except BaseException:
            self._device_grammar_failed = True
            raise

    def read_decode_output(self, tt_out, async_read: bool = False, sample_rows=None):
        """async_decode.py:1474-1486 (the async read of a ``read_from_device=False`` submission): the generator
        enqueues the copy of the sampled rows behind the step and returns ``(PendingTokens, events)``; the plugin waits
        on the events, then ``process_decode_output_host`` yields the ids. A host output passes through. Selective
        readback (``sample_rows``) is not declared."""
        if sample_rows is not None:
            raise NotImplementedError("selective host readback is not declared by the stack adapter")
        if isinstance(tt_out, SpecReadback):  # a deferred verify: the record's event, completed at the finalize
            if async_read:
                return tt_out, ([] if tt_out.ids is not None else list(tt_out.handle.events))
            return self._spec_collect(tt_out)
        if _is_host_output(tt_out):
            return (tt_out, []) if async_read else tt_out
        if not isinstance(tt_out, DecodeOutput):
            raise TypeError(f"read_decode_output expects a DecodeOutput, got {type(tt_out).__name__}")
        return self.gen.read_decode_output(tt_out, async_read=async_read)

    def process_decode_output_host(self, tt_out, is_tokens: bool = False, sample_rows=None):
        """async_decode.py:1651-1666: the ids ``[B_pad, 1]`` int32 of a device-sampled step (padding rows 0). The
        synchronous path hands ``decode_forward``'s raw ``DecodeOutput`` here, so it is read first
        (``Glm53Generator.process_decode_output_host`` takes ``PendingTokens`` or a tensor); a host output passes
        through. Compact host logits (``sample_rows``) are not declared."""
        if sample_rows is not None:
            raise NotImplementedError("compact host logits are not declared by the stack adapter")
        if isinstance(tt_out, SpecReadback):  # a deferred verify -> its [B, 1+K] argmax ids (before the accept walk)
            return self._spec_collect(tt_out)
        if _is_host_output(tt_out):
            return tt_out
        if isinstance(tt_out, DecodeOutput):
            tt_out = self.gen.read_decode_output(tt_out)
        if not isinstance(tt_out, (PendingTokens, torch.Tensor)):
            raise TypeError(
                f"process_decode_output_host expects a DecodeOutput / PendingTokens, got {type(tt_out).__name__}"
            )
        return self.gen.process_decode_output_host(tt_out, is_tokens=True).to(torch.int32)

    # ================================================================================= request lifecycle
    def release_request(self, slot: int) -> None:
        """model_runner.py:965-983 / 2880: the request in plugin ``slot`` (its CURRENT slot, after every gather)
        finished or was preempted -> ``Glm53Generator.release_slot`` on its generator slot: the slot stops decoding,
        its page coverage and (sharded pool) physical blocks are released, the backend's release hook runs once. A
        held step (decode_forward(defer_device_sampling=True)) is sampled first: a release before it raises."""
        if self._deferred is not None:
            raise RuntimeError("release_request while a deferred decode is pending: sample_deferred_decode it first")
        if self.kv_cache is None:
            raise RuntimeError("release_request before allocate_kv_cache")
        if not 0 <= int(slot) < self.max_num_seqs:
            raise ValueError(f"release_request({slot}) outside the {self.max_num_seqs} slots")
        g = self._alias[int(slot)]
        self._spec_settle()
        if (self.spec and self.spec_multi_capable and g in self.gen.spec_all_slots()
                and getattr(self.gen._binding(self.kv_cache), "spec", None) is not None):  # fmt: skip
            # GLM53_SPEC_MULTI: the other users' committed KDA rows sit in their candidate rows -> leave (every user's
            # row to its base), not abort; this request's own copy is dead state
            self._spec_stop(self.kv_cache)
        elif self.spec and g == 0 and getattr(self.gen._binding(self.kv_cache), "spec", None) is not None:
            self.gen.spec_abort(self.kv_cache)  # the speculating request ended: its candidate rows are dead state
            self._spec_n = None
        if self.spec and g == 0:  # (the served smoke's evidence: tau = committed tokens per fused step so far)
            st = self.spec_stats
            logger.info(f"GLM53 stack spec: {st} (tau {st['committed'] / max(1, st['fused']):.2f})")
        self._greedy.pop(g, None)
        self._no_spec.discard(g)
        self._pf_open.discard(g)
        self.gen.release_slot(self.kv_cache, g)
        if self.prefix is not None:  # its prefix-cache entry loses a reader
            self.prefix.release(g)

    def confirm_prefix_cache_hit(self, prompt_token_ids, mm_items=(), num_computed_tokens: int = 0) -> int:
        """vllm-tt-plugin's hit confirmation (``confirms_prefix_cache_hits``; scheduler.py ``_confirmed_computed_blocks``,
        called on vLLM's scheduler thread before the hit is committed): the cached tokens the device serves for vLLM's
        proposed hit of ``num_computed_tokens`` -- the longest snapshot position at or below it whose pages are still
        resident (``StackPrefixCache.confirm``) -- or 0 (no prefix cache, an item that is not an image or cannot be keyed, nothing resident).
        """
        if self.prefix is None:
            return 0
        return self.prefix.confirm(prompt_token_ids, mm_items, num_computed_tokens)

    def note_state_slots_moved(self, moves) -> None:
        """model_runner.py:282 / MODEL_CAPABILITIES.md:73-75: the plugin's ``old -> new`` notification of the gather
        ``decode_forward`` already absorbed into the slot alias -- nothing to do (no state moved)."""
        return None

    def release_persistent_capture(self) -> None:
        """model_runner.py:525-540 (teardown, before the mesh closes): every captured trace is released
        (``Glm53Generator.release_traces``) and the decode width declaration withdrawn."""
        self.gen.release_traces()
        self.tt_supported_decode_batch_sizes = ()

    # ================================================================================= vLLM protocol shims
    # vLLM >= 0.30 admits the generate runner only for classes passing ``is_vllm_model`` (an ``__init__`` accepting
    # ``vllm_config``, ``embed_input_ids``, ``forward(input_ids, positions)``, ``compute_logits``); never called.
    def embed_input_ids(self, input_ids):  # pragma: no cover - protocol shim
        raise NotImplementedError("TT models do not expose embed_input_ids")

    def forward(self, input_ids, positions, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("TT models run through prefill_forward / decode_forward")

    def compute_logits(self, hidden_states, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("TT models return logits from decode_forward")


# ===================================================================================== image input
class HostVisionEncoder:
    """The image encoder of ``GLM53StackForConditionalGeneration`` until the stack carries its own tower: HF's
    ``Glm5NextVisionModel`` in fp32 on the host CPU with the checkpoint's ``model.visual.*`` weights (the construction
    of ``reference/hf_multimodal_reference.build_hf_vision``: the features the HF greedy reference consumed) -> per
    image or video item ``[n_tokens, 4096]`` rows rounded to bf16 (a video's grid flattened to one ``(1, h, w)``
    window per temporal group, as HF ``get_video_features``) (``Glm5NextModel.forward`` casts them). Built on first use
    (``build()`` at model construction); ~2 s of CPU per 448 x 448 image, the weights ~2.3 GB of host memory."""

    def __init__(self, snapshot: Path, dtype: torch.dtype = torch.float32):
        self.snapshot, self.dtype, self.model = Path(snapshot), dtype, None

    def build(self) -> "HostVisionEncoder":
        if self.model is None:
            from models.demos.glm53_flash.reference.hf_multimodal_reference import build_hf_vision
            from models.demos.glm53_flash.tt.vision import load_vision_weights

            t0 = time.perf_counter()
            self.model = build_hf_vision(self.snapshot, load_vision_weights(self.snapshot), self.dtype)
            logger.info(f"GLM53 stack vLLM: host vision tower ({self.dtype}) built in {time.perf_counter() - t0:.1f} s")
        return self

    @torch.no_grad()
    def __call__(self, items: list) -> list[torch.Tensor]:
        from models.demos.glm53_flash.tt.mm_inputs import flatten_grid

        self.build()
        out = []
        for it in items:
            f = self.model(it.pixel_values.to(self.dtype), grid_thw=flatten_grid(it.grid_thw)).pooler_output
            out.append(f.float().to(torch.bfloat16))
        return out


TOWER_TRACE_MIB_PER_BUCKET = 10  # a tower trace's command buffer per chip (7.4 MiB per bucket measured on the 8x4)


class DeviceVisionEncoder:
    """The image encoder on the stack's own mesh (GLM53_STACK_MM_ENCODER=device): ``multimodal.VisionRuntime`` -- the
    resident ``tt/vision.py`` tower, weights replicated on every chip (~1.1 GB each) -- with the L1-bounded programs the
    stack's worker L1 needs (``TtVisionTower(mm_l1_budget=, sdpa_chunks=, split_swiglu=True)``: GLM53_STACK_MM_TOWER_MM_KB
    per-core matmul CBs, default 512; GLM53_STACK_MM_TOWER_SDPA "q,k", default "32,1024"). Construction registers
    ``attach`` as a pre-capture hook of the backend (``StackBackend.pre_capture_hooks``): the tower is built and every
    patch bucket's programs (1024 .. GLM53_STACK_MM_TOWER_PATCHES, default 4096, in steps of 1024) are compiled and run
    once right before the first trace capture, after every other allocation, so neither the tower's weights nor its
    programs sit in a trace's transients and the text programs and buffers are the text build's. A call (after the
    captures) settles the device, then runs the tower with a host sync before every op launch
    (GLM53_STACK_MM_TOWER_FENCE=1: a trace replay can leave the dispatcher's expected worker count short of the
    device's, so eager programs right after replays could otherwise overlap; ``TPPrefill.quiesce``) and with program-cache misses forbidden (GLM53_STACK_MM_TOWER_SEAL=1: a
    tower program first built after the captures would put its binaries under live traces -- the call fails naming the
    op instead) -> per item ``[n_tokens, 4096]`` bf16 rows (chip 0's; HF's cast).
    GLM53_STACK_MM_TOWER_TRACE=1 (default): the tower runs as trace replays instead (``multimodal.TowerTraces``: one
    per patch bucket, one image window per chip, the same features; no host sync between ops). The hook also compiles
    their programs; ``capture`` (the adapter calls it after the warm-up's captures) captures them after the backend's
    captures, so their transients lie in memory no buffer held then uses. The traces' own inputs and outputs are
    allocated then too and may lie in a text trace's transients: a call writes every input right before its replay
    and reads the output right after it (``TowerTraces.run``). What keeps a replay from writing over a live buffer is
    the stack's rule that nothing allocated after the captures outlives a call. ``_mem`` only checks it coarsely: a
    call replays while the mesh's DRAM / L1 hold no more bytes per bank and no smaller largest free block than right
    after the tower capture, otherwise (or before the capture) it runs eager as above; a buffer freed since and
    another of the same or smaller size allocated outside the largest free block pass this check. The counts of
    replayed and eager calls are in the adapter's encoder log lines and mm_stats; ``release_traces`` frees the traces
    (teardown). The four buckets took 72 MiB of DRAM and 29 MiB of trace region per chip on the 1M profile (the
    capture's log line), after the text build's plan: a capture without that trace room is skipped, and one that
    fails is released; the tower then runs eager."""

    def __init__(self, backend, snapshot: Path, env=os.environ):
        self.backend, self.mesh, self.snapshot = backend, backend.mesh, Path(snapshot)
        self.max_patches = int(env.get("GLM53_STACK_MM_TOWER_PATCHES", "4096"))
        q, k = (int(v) for v in env.get("GLM53_STACK_MM_TOWER_SDPA", "32,1024").split(","))
        self.tower_kw = dict(mm_l1_budget=int(env.get("GLM53_STACK_MM_TOWER_MM_KB", "512")) * 1024, sdpa_chunks=(q, k),
                             split_swiglu=True)  # fmt: skip
        self.fence = env.get("GLM53_STACK_MM_TOWER_FENCE", "1") == "1"
        self.seal = env.get("GLM53_STACK_MM_TOWER_SEAL", "1") == "1"
        self.trace = env.get("GLM53_STACK_MM_TOWER_TRACE", "1") == "1"
        self.runtime, self.warm_s, self.calls, self.encode_s, self.fenced = None, None, 0, 0.0, 0
        self.mem0 = None  # _mem() right after the tower captures
        self.replay_calls, self.eager_calls, self.unsafe_calls, self._unsafe_seen = 0, 0, 0, None
        self.last_ms = None  # the last call's (settle, guard, tower, sync, gc) ms
        self.last_run_ms = None  # its last replay's TowerTraces.last_ms (None: an eager call)
        backend.pre_capture_hooks.append(self.attach)

    def _mem(self) -> tuple:
        """(DRAM, L1) x (bytes allocated per bank, largest free block per bank): the allocator statistics, read on
        every call (``ttnn.get_memory_view`` also builds the block table, whose cost grows with the number of
        allocations)"""
        import ttnn

        dram, l1 = (ttnn.get_allocator_statistics(self.mesh, bt) for bt in (ttnn.BufferType.DRAM, ttnn.BufferType.L1))
        return (int(dram.total_allocated_bytes), int(l1.total_allocated_bytes), int(dram.largest_free_block_bytes),
                int(l1.largest_free_block_bytes))  # fmt: skip

    def _mem_safe(self, now: tuple) -> bool:
        """no more bytes allocated and no smaller largest free block than right after the tower capture"""
        return all(a <= b for a, b in zip(now[:2], self.mem0[:2])) and all(
            a >= b for a, b in zip(now[2:], self.mem0[2:])
        )

    def release_traces(self) -> None:
        """free the tower traces and their inputs / outputs (teardown; the tower runs eager afterwards)"""
        if self.runtime is not None and self.runtime.traces is not None:
            self.runtime.traces.release()
        self.mem0 = None

    def _l1(self) -> dict:
        import ttnn

        try:
            v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1)
            return dict(alloc_per_bank=int(v.total_bytes_allocated_per_bank),
                        largest_free_per_bank=int(v.largest_contiguous_bytes_free_per_bank))  # fmt: skip
        except Exception as e:  # noqa: BLE001  (a diagnostic never stops the build)
            return dict(error=str(e)[:120])

    def attach(self) -> None:
        """the pre-capture hook: build the resident tower and warm every patch bucket (eager; before any capture)"""
        if self.runtime is not None:
            return
        import ttnn
        from models.demos.glm53_flash.tt.multimodal import VisionRuntime

        t0 = time.perf_counter()
        self.runtime = VisionRuntime(self.mesh, self.snapshot, resident=True, max_patches=self.max_patches,
                                     tower_kw=self.tower_kw)  # fmt: skip
        built = time.perf_counter() - t0
        l1 = self._l1()
        self.warm_s = self.runtime.warmup()
        prep = self.runtime.prepare_traces() if self.trace else None
        if int(getattr(self.backend, "mm_extra_rows", 0) or 0) > 0:  # the image warm-up's staging half: M1's host write
            self.backend.stage_mm_rows(
                torch.zeros(1, 4096, dtype=torch.bfloat16)
            )  # + SlotOps copy, before the captures
        ttnn.synchronize_device(self.mesh)
        gc.collect()
        self.programs = int(self.mesh.num_program_cache_entries())
        plans = getattr(self.runtime.tower.mm, "plans", {}) if self.runtime.tower is not None else {}
        logger.info(
            f"GLM53 stack vision: tower built in {built:.1f} s, every patch bucket up to {self.max_patches} warmed in "
            f"{self.warm_s:.1f} s before the first capture ({self.tower_kw}); L1 {l1}; matmul plans "
            f"{len(plans)}, largest {max([p_['l1_bytes'] for p_ in plans.values()] or [0])} B per core; "
            f"{self.programs} programs cached; "
            + (
                f"trace programs compiled in {prep:.1f} s"
                if prep is not None
                else "eager only (GLM53_STACK_MM_TOWER_TRACE=0)"
            )
        )

    def capture(self) -> None:
        """After the backend's trace captures (the adapter's warm-up): capture the tower's replays (``TowerTraces``),
        again when anything was allocated since the last capture. A capture that fails (no trace or DRAM room) is
        released and the encoder stays eager."""
        tr = self.runtime.traces if self.runtime is not None else None
        if not self.trace or tr is None or (tr.captured and self._mem() == self.mem0):
            return
        import ttnn
        from models.autoports.zai_org_glm_5_3_flash.tt.prefill_tp import trace_view
        from models.demos.glm53_flash.tt.multimodal import TowerCaptureLeftOpen

        before = trace_view(self.mesh)
        if "TRACE" in before:  # (region mode: GLM53_TRACE_REGION; the dynamic mode puts trace buffers in DRAM)
            alloc, largest, banks = before["TRACE"]
            need = TOWER_TRACE_MIB_PER_BUCKET * len(tr.rows) * 2**20
            if largest * banks < need:
                logger.error(f"GLM53 stack vision: the trace region has {largest * banks / 2**20:.0f} MiB free per chip "
                             f"in one block, the tower traces need ~{need / 2**20:.0f} MiB: the tower runs eager")  # fmt: skip
                return
        try:
            with self._sealed():
                dt = self.runtime.capture_traces()
        except TowerCaptureLeftOpen:
            raise  # (the command queue may still be capturing: no eager fallback)
        except Exception as e:  # noqa: BLE001  (the encoder stays eager; the server serves)
            try:
                tr.release()
            except Exception as e2:  # noqa: BLE001
                logger.error(f"GLM53 stack vision: releasing the failed tower traces: {type(e2).__name__}: {e2}")
            self.mem0 = None
            logger.error(
                f"GLM53 stack vision: tower trace capture failed ({type(e).__name__}: {e}); the tower runs eager"
            )
            return
        ttnn.synchronize_device(self.mesh)
        self.mem0 = self._mem()
        after = trace_view(self.mesh)
        grow = {k: round((after[k][0] - before.get(k, after[k])[0]) * after[k][2] / 2**20, 1) for k in after}
        logger.info(
            f"GLM53 stack vision: tower traces at {tr.rows} rows ({tr.n_dev} windows per replay) captured in {dt:.2f} s "
            f"after the backend's captures; MiB per chip {grow}; DRAM / L1 per bank {self.mem0}"
        )

    @contextlib.contextmanager
    def _fenced(self):
        """a host sync before every ttnn op launch (prefill_tp.install_launch_fence's mechanism, scoped to the call)"""
        if not self.fence:
            yield
            return
        import ttnn.decorators as D

        import ttnn

        call, gop, busy = D.FastOperation.__call__, ttnn.generic_op, [False]

        def sync():
            if not busy[0]:
                busy[0] = True
                try:
                    ttnn.synchronize_device(self.mesh)
                    self.fenced += 1
                finally:
                    busy[0] = False

        def fast_call(op, *a, **k):
            sync()
            return call(op, *a, **k)

        def generic_op(*a, **k):
            sync()
            return gop(*a, **k)

        D.FastOperation.__call__ = fast_call
        if not isinstance(gop, D.FastOperation):
            ttnn.generic_op = generic_op
        try:
            yield
        finally:
            D.FastOperation.__call__ = call
            ttnn.generic_op = gop

    @contextlib.contextmanager
    def _sealed(self):
        if not self.seal:
            yield
            return
        self.mesh.set_program_cache_misses_allowed(False)
        try:
            yield
        finally:
            self.mesh.set_program_cache_misses_allowed(True)

    def __call__(self, items: list) -> list[torch.Tensor]:
        if self.runtime is None:
            raise RuntimeError("the device vision tower is built by the backend's pre-capture hook (warm-up capture)")
        import ttnn

        t0 = time.perf_counter()
        ttnn.synchronize_device(self.mesh)  # an in-flight step (a head-less prefill, an async decode) settles first
        t1 = time.perf_counter()
        before = None if self.seal else int(self.mesh.num_program_cache_entries())  # (sealed: a build raises instead)
        traced = self.mem0 is not None and self.runtime.traces is not None and self.runtime.traces.captured
        if traced:
            now = self._mem()
            if not self._mem_safe(now):
                traced = False
                self.unsafe_calls += 1
                if now != self._unsafe_seen:  # (once per memory state)
                    self._unsafe_seen = now
                    logger.warning(
                        f"GLM53 stack vision: the mesh's memory differs from the tower capture's (DRAM / L1: bytes per "
                        f"bank, largest free block {now} vs {self.mem0}): eager tower calls ({self.unsafe_calls} so far)"
                    )
        t2 = time.perf_counter()
        with contextlib.nullcontext() if traced else self._fenced(), self._sealed():
            feats = self.runtime.encode(items, traced=traced)
        t3 = time.perf_counter()
        if traced:
            self.replay_calls += 1
        else:
            self.eager_calls += 1
        self.last_run_ms = self.runtime.traces.last_ms if traced else None
        ttnn.synchronize_device(self.mesh)
        if before is not None:
            after = int(self.mesh.num_program_cache_entries())
            if after != before:
                logger.error(f"GLM53 stack vision: {after - before} tower program(s) built after the captures")
        t4 = time.perf_counter()
        if not traced:
            gc.collect()  # (the eager tower's device temporaries; a replay leaves none)
        t5 = time.perf_counter()
        self.last_ms = tuple(round(1e3 * d, 1) for d in (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4))
        self.calls += 1
        self.encode_s += t5 - t0
        return [torch.as_tensor(f).float().to(torch.bfloat16) for f in feats]


def make_mm_encoder(snapshot: Path, env=os.environ, backend=None):
    """``GLM53_STACK_MM_ENCODER``: ``device`` (the default on a mesh backend) = ``DeviceVisionEncoder`` (built by the
    backend's pre-capture hook), ``hf_cpu`` (the default without a backend) = ``HostVisionEncoder`` (weights loaded
    now), ``none`` = no encoder (an image request is refused)"""
    kind = env.get(MM_ENCODER_ENV) or ("device" if backend is not None else "hf_cpu")
    if kind == "none":
        return None
    if kind == "device":
        if backend is None:
            raise ValueError(f"{MM_ENCODER_ENV}=device needs the stack backend (its mesh and pre-capture hooks)")
        return DeviceVisionEncoder(backend, snapshot, env)
    if kind != "hf_cpu":
        raise ValueError(f"{MM_ENCODER_ENV}={kind!r}: device | hf_cpu | none")
    return HostVisionEncoder(snapshot).build()


# where vLLM keeps the upstream GLM-5.3-Flash processor: glm5next.common.multimodal (0.31), .nvidia.multimodal (0.30)
GLM5NEXT_PROCESSOR_MODULES = ("vllm.models.glm5next.common.multimodal", "vllm.models.glm5next.nvidia.multimodal")


def mm_content_key(item) -> str:
    """An image or video item's feature-cache key: blake2b-128 over its kind, its processed pixels (dtype, shape, raw bytes) and
    its grid -- equal for identical images under the same processing, whatever identifier vLLM gave the item (a
    per-request uuid without vLLM's processor cache)."""
    pv = item.pixel_values.detach().cpu().contiguous()
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{item.kind}|{pv.dtype}|{tuple(pv.shape)}|{item.grid_thw.reshape(-1).tolist()}".encode())
    h.update(pv.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _vllm_multimodal_api():
    """vLLM's multimodal declaration pieces in a vLLM process -- ``SupportsMultiModal`` and the registration of
    upstream's ``Glm5NextMultiModalProcessor`` / ``Glm5NextProcessingInfo`` with the Glm4v dummy-inputs builder
    (exactly what upstream's ``Glm5NextForConditionalGeneration`` registers; the module per vLLM version:
    ``GLM5NEXT_PROCESSOR_MODULES``) -- or None: a host process (vLLM not imported: importing it would run its platform
    plugins; the plugin imports vLLM before it resolves the model class) or a vLLM without them."""
    if "vllm" not in sys.modules:
        return None
    try:
        from vllm.model_executor.models.glm4_1v import Glm4vDummyInputsBuilder
        from vllm.model_executor.models.interfaces import SupportsMultiModal
        from vllm.multimodal import MULTIMODAL_REGISTRY
    except ImportError as exc:
        logger.warning(f"GLM53 stack vLLM: multimodal class declared without vLLM's multimodal API ({exc})")
        return None
    errors = []
    for name in GLM5NEXT_PROCESSOR_MODULES:
        try:
            mod = importlib.import_module(name)
            proc, info = mod.Glm5NextMultiModalProcessor, mod.Glm5NextProcessingInfo
        except (ImportError, AttributeError) as exc:
            errors.append(f"{name}: {exc}")
            continue
        return SimpleNamespace(
            SupportsMultiModal=SupportsMultiModal,
            register_processor=MULTIMODAL_REGISTRY.register_processor(
                proc, info=info, dummy_inputs=Glm4vDummyInputsBuilder
            ),
            processor_module=name,
        )
    logger.warning(f"GLM53 stack vLLM: no GLM-5.3-Flash multimodal processor in this vLLM ({'; '.join(errors)})")
    return None


def declare_multimodal_class(api=None):
    """``GLM53StackForConditionalGeneration``: the stack adapter served with image input. A separate class (as
    ``generator_vllm.GLM53FlashForConditionalGeneration``): the text class stays text-only, bit for bit (without
    ``SupportsMultiModal`` vLLM puts no processor in front of it and sends it no pixel lists). Selected with
    ``TT_MODEL_CLASS_OVERRIDES="Glm5NextForConditionalGeneration=<MM_ADAPTER_TARGET>"``.

    Per prefill row with image / video items (the plugin's per-row ``pixel_values`` / ``image_grid_thw`` and
    ``pixel_values_videos`` / ``video_grid_thw`` lists + placeholder
    ranges + identifiers, ``tt/mm_inputs.py``; ``_mm_plan``): the items' prompt rows (``feature_rows`` on the row's
    prefix), the items whose rows meet this chunk encoded once each (``mm_encoder``: ``DeviceVisionEncoder``; the
    features cached by vLLM's identifier across the request's chunks and identical images), the chunk's rows handed to
    the generator as ``mm_rows`` -> the stack's extra embedding rows (``Glm53Generator._mm_stage``, GLM53_STACK_MM=1, set
    by this class's construction). The plugin leaves an image prompt's chunk ends where vLLM put them: an intermediate
    chunk (the plugin's ``next_token_ids``) runs to the backend's chunk grid and holds its off-grid tail for the
    request's next chunk, which resumes at the slot's length; any other off-grid continuation re-runs the request from
    position 0 in its slot (``_mm_plan``). A video is one item of frame groups (one tower window per 2-frame group).
    vLLM may cut an item across chunks (``supports_chunked_multimodal_input``): each chunk stages the item's rows
    inside it, the features from the feature cache after the first. A request whose image input fails (an encoder
    error, inconsistent items) ends on a stop token while the engine and the other rows go on. With the prefix cache
    (GLM53_STACK_PREFIX), image and video requests attach and snapshot under keys salted with their items
    (``StackPrefixCache``, ``_mm_keys``): the next turn of such a conversation resumes at its last snapshot.

    ``api``: ``_vllm_multimodal_api()`` (the class gains ``SupportsMultiModal`` and the processor registration, which
    is what makes ``vllm serve`` accept ``image_url`` content) or None (the same flags on a plain subclass)."""
    bases = (GLM53StackForCausalLM,) + ((api.SupportsMultiModal,) if api is not None else ())

    class GLM53StackForConditionalGeneration(*bases):
        """GLM-5.3-Flash text + image generation on the persistent stack (one Blackhole Galaxy mesh)."""

        supports_multimodal = True  # the SupportsMultiModal ClassVar, restated for the vLLM-less declaration
        supports_multimodal_raw_input_only = False
        supports_encoder_tp_data = False
        supports_mm_device_do_normalize = False
        requires_raw_input_tokens = False
        mm_encoder = None  # the image encoder (initialize_vllm_model: make_mm_encoder)
        # (the plugin's next_token_ids mark an intermediate chunk: _mm_plan holds an image prompt's on the grid; vLLM may
        # cut an item across chunks -- a video longer than one step -- since each chunk stages the item's rows inside
        # it, the rest from the feature cache: supports_chunked_multimodal_input)
        model_capabilities = {
            **GLM53StackForCausalLM.model_capabilities,
            "prefill_next_token_ids": True,
            "supports_chunked_multimodal_input": True,
        }

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            # image features by content (``mm_content_key``: the processed pixels + grid): one encoder call per
            # distinct image for every chunk of its request and every request showing it; vLLM's item identifier is
            # an alias of the key (a request's later chunks skip the hash); least recently used out past
            # GLM53_STACK_MM_CACHE_MB of feature rows (default 1024 MB: 4 videos of the processor's 30,000-row limit, or
            # ~130 images of 972 rows; 8 KiB per row), the newest kept
            self._feat_cache: collections.OrderedDict = collections.OrderedDict()  # content key -> [n, 4096] bf16
            self._feat_alias: collections.OrderedDict = collections.OrderedDict()  # identifier -> content key
            self._feat_bytes = 0
            mb = float(os.environ.get(MM_CACHE_ENV, "1024"))
            if mb < 0:
                raise ValueError(f"{MM_CACHE_ENV}={mb}: the feature cache bound must be >= 0 MB")
            self._feat_bytes_cap = int(mb * 2**20)
            self._mm_failed: set = set()  # generator slots of image requests that failed (their chunks run as text)
            # generator slot -> the end vLLM gave its held chunk (the next chunk's start): _mm_plan resumes there only
            self._held: dict = {}
            # the current call's NEW image requests at an off-grid start (their first chunk after a hit waited whole):
            # plugin slot -> (that start, the start their longest snapshot gives) (_hit_rows: held by the call;
            # _mm_plan resumes there)
            self._resume_at: dict = {}
            # the current _mm_plan's batched encode (_mm_prefetch): content key -> features not yet asked for, and
            # identifier -> content key of the call's items (cleared when _mm_plan returns)
            self._batch: dict = {}
            self._call_keys: dict = {}
            self.mm_stats = dict(items_encoded=0, cache_hits=0, content_hits=0, evicted=0, rows_staged=0, restarts=0,
                                 held=0, idle=0, resumes=0, failed=0, encode_s=0.0)  # fmt: skip

        def allocate_kv_cache(self, shape, dtype, num_layers: int):
            self._mm_failed, self._held, self._resume_at = set(), {}, {}
            return super().allocate_kv_cache(shape, dtype, num_layers)

        def release_request(self, slot: int) -> None:
            g = self._alias[int(slot)] if self.kv_cache is not None and 0 <= int(slot) < self.max_num_seqs else None
            super().release_request(slot)  # (raises before any change while a step is held)
            if g is not None:
                self._mm_failed.discard(g)
                self._held.pop(g, None)
                self._dead_g.discard(g)

        @classmethod
        def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size: int, max_seq_len: int, *a, **kw):
            """The text construction with GLM53_STACK_MM=1 (the table's extra rows; an explicit 0 is refused: this
            class serves images) + the image encoder (``GLM53_STACK_MM_ENCODER``: the device tower by default, built
            by the backend's pre-capture hook during the warm-up's capture phase)."""
            os.environ.setdefault(MM_ENV, "1")
            if os.environ[MM_ENV] != "1":
                raise ValueError(f"{cls.__name__} serves images: {MM_ENV}={os.environ[MM_ENV]!r} (needs 1)")
            from models.demos.glm53_flash.reference.checkpoint import default_snapshot_dir

            model = super().initialize_vllm_model(hf_config, mesh_device, max_batch_size, max_seq_len, *a, **kw)
            if int(getattr(model.gen.backend, "mm_extra_rows", 0) or 0) <= 0:
                raise RuntimeError(f"{cls.__name__}: the backend was built without the extra embedding rows")
            model.mm_encoder = make_mm_encoder(
                _snapshot_dir(hf_config, default_snapshot_dir), backend=model.gen.backend
            )
            return model

        def warmup_model_prefill(self, kv_cache=None, enable_trace: bool = True, *a, **kw):
            """+ the extra rows' check (``_mm_check_rows``) and the image encoder's trace capture after the backend's
            (``DeviceVisionEncoder.capture``)"""
            out = super().warmup_model_prefill(kv_cache, enable_trace, *a, **kw)
            self._mm_check_rows()
            self._mm_capture(enable_trace)
            return out

        def warmup_model_decode(self, kv_cache=None, enable_trace: bool = True, *a, **kw):
            """+ the extra rows' check (``_mm_check_rows``) and the image encoder's trace capture after the backend's
            (``DeviceVisionEncoder.capture``)"""
            out = super().warmup_model_decode(kv_cache, enable_trace, *a, **kw)
            self._mm_check_rows()
            self._mm_capture(enable_trace)
            return out

        def release_persistent_capture(self) -> None:
            """+ the image encoder's tower traces (before the text ones, which are released even when that fails)"""
            try:
                if isinstance(self.mm_encoder, DeviceVisionEncoder):
                    self.mm_encoder.release_traces()
            finally:
                super().release_persistent_capture()

        def _mm_check_rows(self) -> None:
            """after the warm-up's preparation, before any request: one extra embedding row per prefill chunk token at
            least (GLM53_STACK_MM_ROWS; the default build has exactly that). The chunk is final only here: the backend's
            prefill_chunk_tokens is PREFILL_CHUNK until the preparation attaches the TP prefill's buckets (8,192 on the 1M
            profile). With fewer rows, a chunk of image or video rows would fail its stage inside an engine step."""
            rows = int(getattr(self.gen.backend, "mm_extra_rows", 0) or 0)
            chunk = int(getattr(self.gen.backend, "prefill_chunk_tokens", 0) or 0)
            if rows < chunk:
                raise RuntimeError(
                    f"{type(self).__name__}: {rows} extra embedding rows < the {chunk}-token prefill chunk "
                    "(GLM53_STACK_MM_ROWS: at least one row per chunk token)"
                )

        def _mm_capture(self, enable_trace: bool) -> None:
            if enable_trace and isinstance(self.mm_encoder, DeviceVisionEncoder):
                self.mm_encoder.capture()

        def _mask_dead_rows(self, start_pos, slot_remap):
            """the decode rows of requests whose failed image chunk was dropped (``_dead_g``) -> -1, idle rows: vLLM
            still decodes such a request when it ignores the stop token (ignore_eos, min_tokens), but its slot never ran
            that chunk (a new request's is not even live). Its tokens are garbage for a request that failed; every other
            row decodes, and any other inconsistent row still raises in the generator. Pure: the row's generator slot
            comes from the gathered alias (``_permuted``), so a deferred step's second pass gives the same rows."""
            if not self._dead_g or start_pos is None or self.kv_cache is None:
                return start_pos
            alias = self._permuted(slot_remap)
            pos = torch.as_tensor(start_pos)
            flat = pos.reshape(-1)
            b = self.gen._binding(self.kv_cache)
            dead = []
            for i in range(min(int(flat.numel()), self.max_num_seqs)):
                p, g = int(flat[i]), alias[i]
                if p >= 0 and g in self._dead_g and (not b.slots[g].active or p != int(b.slots[g].seq_len)):
                    dead.append(i)
            if not dead:
                return start_pos
            self.mm_stats["dead_rows"] = self.mm_stats.get("dead_rows", 0) + len(dead)
            logger.warning(f"GLM53 stack MM: decode rows {dead}: failed image requests whose chunk did not run, idle "
                           "(their tokens are not the model's)")  # fmt: skip
            out = flat.clone()
            out[dead] = -1
            return out.reshape(pos.shape)

        def _hit_rows(self, tokens, start_pos, empty_slots, kv_cache, kwargs=None) -> dict:
            """+ a NEW image request at an off-grid start (its first chunk after a hit waited whole: _mm_plan) is
            reported at its longest snapshot below that start (``StackPrefixCache.resume_point``), so the call holds
            that entry until it attaches; ``_mm_plan`` resumes the row there (``_resume_at``)"""
            rows = super()._hit_rows(tokens, start_pos, empty_slots, kv_cache, kwargs)
            align = int(getattr(self.gen.backend, "continuation_align", 1) or 1)
            self._resume_at = {}
            for p, (st, ids, items) in list(rows.items()):
                if st % align and items:
                    at = self.prefix.resume_point(ids, st, items)
                    if at > 0:
                        self._resume_at[p] = (st, at)
                        rows[p] = (at, ids, items)
            return rows

        def _mm_plan(self, tokens: torch.Tensor, starts: list, ends: list, slots: list, kwargs: dict,
                     next_ids=None, host: bool = True) -> dict:  # fmt: skip
            """The multimodal side of one prefill call (``tokens [B, T]`` = every row's history from 0, row i's chunk
            [starts[i], ends[i])): {"starts" / "ends": the generator's chunk starts / ends, "held": {row: the next
            token} of the rows whose end was moved, "idle": rows that run nothing this call (_prefill_idle), "rows":
            {row: (positions [m] absolute, rows [m, 4096] bf16)}, "failed": rows whose request failed, "vision": the
            image requests' rows (``_image_rows``, + the failed ones), "keys": {row: its image items as the prefix keys
            carry them (``_mm_keys``)} of the vision rows that can be keyed and did not fail -- the prefix cache
            attaches and snapshots those under ``mm_key`` keys and neither attaches nor snapshots the other vision
            rows}. The plugin leaves an image prompt's chunk ends where vLLM put them (at the token budget: 8,256 on the
            1M profile, also inside an item: supports_chunked_multimodal_input), and the slot's state resumes only at a
            multiple of the backend's
            continuation_align (128 with the TP prefill: its SDPA q tile and, with sparse_dsa, the pooled-key page):
            - An image request's intermediate chunk (``next_ids[i]`` >= 0: the plugin's prefill_next_token_ids, which
              this class declares) runs to its last position on the backend's chunk grid (prefill_chunk_tokens, the TP
              prefill's largest bucket: 8,192 on the 1M profile, as the plugin's alignment gives a text prompt) when
              that lies past its start, else to its last continuation_align position, never past the backend's
              prefill_resume_max: the tail is held (vLLM counts it computed; nothing reads it before this request's next
              chunk) and runs at the head of the next chunk, which resumes at the slot's length (``_held``: only a
              chunk starting at the held one's end resumes). A host-sampled call's chunk with no such position past its
              start (a short chunk after a resume, or a new request's first chunk after its hit) is held whole: the row
              is idle this call. A new request's next chunk then starts off the grid: it resumes at its longest
              snapshot below that start (``_hit_rows`` -> ``StackPrefixCache.resume_point``: found by its tokens and
              image items, whatever plugin slot it is in), where the prefix cache attaches it.
            - Another off-grid continuation cannot resume the slot's state: the row re-runs [0, end) from position 0 in
              its own slot (the history is in ``tokens``; the earlier images come from the feature cache), wherever the
              cut lies, an image item included -- e.g. a short first chunk below the grid (a few tokens again).
            - GLM53_STACK_PREFIX: a NEW image request admitted at start > 0 (a hit ``confirm`` found under its
              ``mm_key`` keys) keeps its start: the prefix cache attaches the snapshot, and only the image rows from the
              start on are staged (vLLM strips the pixels of an item inside the cached prefix). A hit that cannot attach
              runs from 0 and is staged again from 0 (``_mm_restage``). One without item keys re-runs [0, end) from 0.
            - Image rows: every image item whose prompt rows (``feature_rows`` on the row's prefix) meet the chunk is
              encoded once per item (``_mm_features``: cached) and its rows inside the chunk staged (M1), plus the row
              at the chunk's end when it is an image row (the MTP fill's last row reads it: Glm53Generator._mm_stage).
            - A row whose image input fails (an encoder error, no encoder, no extra rows, inconsistent items)
              fails ITS request, not the engine: the chunk runs as text (its slot stays consistent) and the head
              returns a stop token (``_mm_failed_rows``); its later chunks do the same until the request is released."""
            from models.demos.glm53_flash.tt.mm_inputs import feature_rows, items_in_range, mm_items

            align = int(getattr(self.gen.backend, "continuation_align", 1) or 1)
            grid = int(getattr(self.gen.backend, "prefill_chunk_tokens", 0) or 0)  # (the largest prefill bucket)
            rfn = getattr(self.gen.backend, "prefill_resume_max", None)
            rmax = rfn() if callable(rfn) else None  # (F27: the last start a prefill chunk can take)
            rcap = int(rmax) // align * align if isinstance(rmax, int) else None
            alive = set(self.gen.live_slots(self.kv_cache))
            live = alive if self.prefix is not None else None
            b = self.gen._binding(self.kv_cache)
            vision = self._image_rows(tokens, ends, kwargs)  # (a text batch arrives with pixel_values=[None] * B)
            keys = {i: self._mm_keys(kwargs, i) or None for i in vision}  # (an image row without items: no keys)
            gen_starts, gen_ends, held, idle, hold_ends = list(starts), list(ends), {}, set(), {}
            out, failed, todo = {}, set(), []  # todo: (row, start, end, next token) of the image rows to stage
            for i in range(int(tokens.shape[0])):
                s, e = starts[i], ends[i]
                g = self._alias[slots[i]]
                was = self._held.pop(g, None) if g in alive else None
                hit = self._resume_at.get(slots[i]) if g not in alive and keys.get(i) is not None else None
                if s > 0 and was == s:
                    gen_starts[i] = int(b.slots[g].seq_len)  # the held tail runs first
                    self.mm_stats["resumes"] += 1
                elif s > 0 and hit is not None and hit[0] == s:  # a new request off the grid (its first chunk waited)
                    gen_starts[i] = int(hit[1])  # from its longest snapshot (the prefix cache attaches there)
                    self.mm_stats["resumes"] += 1
                elif s > 0 and s % align:
                    gen_starts[i] = 0
                    self.mm_stats["restarts"] += 1
                    logger.info(
                        f"GLM53 stack MM: plugin slot {slots[i]}: chunk [{s}, {e}) starts off the {align}-token grid: "
                        "re-run from 0"
                    )
                elif s > 0 and i in vision and live is not None and g not in live and keys[i] is None:
                    gen_starts[i] = 0
                    self.mm_stats["restarts"] += 1
                    logger.info(
                        f"GLM53 stack MM: plugin slot {slots[i]}: a new image request admitted with [0, {s}) cached "
                        "and no item keys: prefilled from 0"
                    )
                if i in vision and next_ids is not None and int(next_ids[i]) >= 0:  # an intermediate chunk
                    cut = e - e % grid if grid > align and e - e % grid > gen_starts[i] else e - e % align
                    cut = cut if rcap is None else min(cut, rcap)
                    if gen_starts[i] < cut < e:
                        gen_ends[i], held[i], e = cut, int(tokens[i, cut]), cut  # the tail [cut, end) runs next
                        hold_ends[i] = ends[i]  # (recorded after _admit: a new request's generator slot)
                        self.mm_stats["held"] += 1
                    elif cut < e and gen_starts[i] > 0 and host:  # nothing on the grid past the start: wait whole
                        idle.add(i)
                        if g in alive:  # a continuation: _admit keeps its generator slot (a new request at a hit,
                            self._held[g] = ends[i]  # not admitted yet, is found again by resume_point)
                        self.mm_stats["idle"] += 1
                        continue
                if s > 0 and g in self._mm_failed:
                    failed.add(i)
                    continue
                if i not in vision:
                    continue
                todo.append((i, gen_starts[i], e, held.get(i, None if next_ids is None else int(next_ids[i]))))
            fns = (feature_rows, items_in_range, mm_items)
            try:
                self._mm_prefetch(tokens, todo, kwargs, fns)
                for i, s_i, e, nxt in todo:
                    try:
                        rows_i = self._mm_row(tokens, i, s_i, e, kwargs, fns, nxt=nxt)
                    except Exception as exc:  # noqa: BLE001  (this request fails; the engine and the other rows go on)
                        failed.add(i)
                        self.mm_stats["failed"] += 1
                        logger.error(
                            f"GLM53 stack MM: plugin slot {slots[i]}, chunk [{starts[i]}, {e}): image input failed "
                            f"({type(exc).__name__}: {exc}); the request ends with a stop token"
                        )
                        continue
                    if rows_i is not None:
                        out[i] = rows_i
                        self.mm_stats["rows_staged"] += int(rows_i[0].numel())
            finally:
                self._batch, self._call_keys = {}, {}
            return dict(starts=gen_starts, ends=gen_ends, held=held, hold_ends=hold_ends, idle=idle, rows=out,
                        failed=failed, vision=vision | failed,
                        keys={i: k for i, k in keys.items() if k is not None and i not in failed},
                        fkeys={i: k for i, k in keys.items() if k is not None and i in failed})  # fmt: skip

        def _mm_restage(self, plan: dict, extra: dict, i: int, tokens, start: int, end: int, kwargs: dict,
                        nxt=None) -> None:  # fmt: skip
            """row i's image rows again from ``start``: a new image request's hit could not attach (the prefix cache
            runs it from 0), so the image rows before the hit are staged too -- an item inside the cached prefix (no
            pixels) from the feature cache. A row that cannot be staged fails its request (the chunk runs as text): its
            reserved snapshot is dropped, as its state will not be the one its key names."""
            from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID, feature_rows, items_in_range, mm_items

            rows = extra.setdefault("mm_rows", {})
            rows.pop(i, None)
            self.mm_stats["restarts"] += 1
            try:
                r = self._mm_row(tokens, i, start, end, kwargs, (feature_rows, items_in_range, mm_items), nxt=nxt)
                if r is None and bool((tokens[i, int(start) : int(end)] == IMAGE_TOKEN_ID).any()):
                    raise ValueError(f"no image input for the image rows of [{start}, {end})")
            except Exception as exc:  # noqa: BLE001  (this request fails; the engine and the other rows go on)
                plan["failed"].add(i)
                plan["keys"].pop(i, None)
                self.prefix.cancel(extra, i)
                self.mm_stats["failed"] += 1
                logger.error(
                    f"GLM53 stack MM: row {i}: a hit that could not attach runs from {start}, and its image input "
                    f"failed ({type(exc).__name__}: {exc}); the request ends with a stop token"
                )
                return
            if r is not None:
                rows[i] = r
            if not rows:
                extra.pop("mm_rows")

        def _mm_row(self, tokens, i: int, start: int, end: int, kwargs: dict, fns, nxt=None) -> tuple | None:
            """row i's (positions, rows) inside [start, end], or None (no image row there): the row at ``end`` (the
            next chunk's first position: in the history, or ``nxt``, the plugin's next token) for the MTP fill's last
            row. An item that arrived without pixels (inside the request's cached prefix: ``mm_stripped``) and that
            this range still needs -- the request's hit could not attach -- takes its rows from the feature cache
            (vLLM's identifier) or fails the request."""
            feature_rows, items_in_range, mm_items = fns
            from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID, mm_stripped

            items = mm_items(kwargs, i)
            pos, vals = [], []
            for off, length, ident in mm_stripped(kwargs, i):
                if off >= int(end) + 1 or off + length <= int(start):
                    key = self._feat_alias.get(str(ident)) if ident else None
                    if key in self._feat_cache:  # (not needed now; a restart of this request would need it)
                        self._feat_alias.move_to_end(str(ident))
                        self._feat_cache.move_to_end(key)
                    continue
                r = torch.nonzero(tokens[i, off : off + length] == IMAGE_TOKEN_ID).reshape(-1) + off
                key = self._feat_alias.get(str(ident)) if ident else None
                feats = self._feat_cache.get(key) if key is not None else None
                if feats is not None:
                    self._feat_alias.move_to_end(str(ident))
                    self._feat_cache.move_to_end(key)
                if feats is None or int(feats.shape[0]) != int(r.numel()):
                    raise ValueError(
                        f"the item at [{off}, {off + length}) arrived without pixels (inside the cached prefix) "
                        f"and its features are not cached: the chunk [{start}, {end}) cannot stage it"
                    )
                sel = (r >= int(start)) & (r <= int(end))
                pos.append(r[sel])
                vals.append(feats[sel])
                self.mm_stats["cache_hits"] += 1
            if not items and not pos:
                return None
            if int(getattr(self.gen.backend, "mm_extra_rows", 0) or 0) <= 0:
                raise NotImplementedError(f"image input needs the stack's extra embedding rows ({MM_ENV}=1)")
            hist = self._mm_hist(tokens, i, end, nxt)
            hi = int(hist.numel())
            rows = feature_rows(hist, items) if items else []
            need = items_in_range(rows, start, hi)
            if not need and not pos:
                return None
            if need and self.mm_encoder is None:
                raise NotImplementedError(f"an image prompt without an image encoder ({MM_ENCODER_ENV}=none)")
            for k in need:
                feats = self._mm_features(items[k], items[k].identifier)
                r = rows[k]
                f = feats[: int(r.numel())]  # an item the prefix cuts: its rows so far
                sel = (r >= start) & (r < hi)
                pos.append(r[sel])
                vals.append(f[sel])
            p_, v_ = torch.cat(pos).to(torch.int64), torch.cat(vals).to(torch.bfloat16)
            order = torch.argsort(p_)
            return p_[order], v_[order]

        def _mm_hist(self, tokens, i: int, end: int, nxt):
            """row i's history up to the row at ``end``: the plugin's next token ``nxt`` when it gives one (-1: a final
            chunk, no row at ``end``), else the call's own tokens. Past a row's chunk end the call's tokens are the
            plugin's token table (the next prompt token, or stale data after a final chunk) or padding, so the plugin's
            next token decides"""
            if nxt is None:
                return tokens[i, : int(end) + 1]
            hist = tokens[i, : int(end)]
            if int(nxt) >= 0:
                hist = torch.cat([hist, torch.tensor([int(nxt)], dtype=hist.dtype, device=hist.device)])
            return hist

        def _mm_prefetch(self, tokens, todo: list, kwargs: dict, fns) -> None:
            """The image items that ``_mm_row`` would encode for this call's rows (``todo``), in ONE encoder call (the
            traced device tower runs one image per chip in a replay). The features wait in ``_batch`` (by content key)
            until each row's own pass asks ``_mm_features`` for them, which caches them as a single call would: the
            feature cache's order, evictions, aliases and counts stay the per-row pass's. Distinct items not in the
            cache only; ``_call_keys`` keeps each identifier's content key for the call (one hash per item). A row whose
            items cannot be listed, or a batch the encoder refuses, is left to the row's own pass, which encodes alone
            and fails only its own request. ``_mm_plan`` clears both maps when it returns."""
            feature_rows, items_in_range, mm_items = fns
            self._batch, self._call_keys = {}, {}
            if self.mm_encoder is None:
                return
            cand = []  # (item, alias) not found by its identifier
            for i, start, end, nxt in todo:
                try:
                    items = mm_items(kwargs, i)
                    if not items:
                        continue
                    hist = self._mm_hist(tokens, i, end, nxt)
                    need = items_in_range(feature_rows(hist, items), start, int(hist.numel()))
                except Exception:  # noqa: BLE001  (the row's own pass reports it)
                    continue
                for k in need:
                    it = items[k]
                    alias = str(it.identifier) if it.identifier else None
                    hit = self._feat_cache.get(self._feat_alias.get(alias)) if alias is not None else None
                    if hit is None or int(hit.shape[0]) != it.n_tokens:
                        cand.append((it, alias))
            if len(cand) < 2:  # one item: the row's own pass makes the same single call (and the only hash)
                return
            batch, keys, mixed = [], [], set()
            for it, alias in cand:
                key = mm_content_key(it)
                if alias is not None:
                    if self._call_keys.setdefault(alias, key) != key:
                        mixed.add(alias)  # (one identifier, two contents: each row hashes its own item)
                if key not in self._feat_cache and key not in keys:
                    batch.append(it)
                    keys.append(key)
            for alias in mixed:
                self._call_keys.pop(alias)
            if len(batch) < 2:
                return
            t0 = time.perf_counter()
            try:
                feats = self.mm_encoder(batch)
                if len(feats) != len(batch):
                    raise ValueError(f"{len(feats)} feature tensors for {len(batch)} items")
                out = {}
                for it, key, f in zip(batch, keys, feats):
                    f = torch.as_tensor(f).to(torch.bfloat16)
                    if f.dim() == 2 and int(f.shape[0]) == it.n_tokens:  # (else the row's pass encodes it again)
                        out[key] = f
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"GLM53 stack MM: one encoder call for {len(batch)} image items failed "
                               f"({type(exc).__name__}: {exc}); each row encodes its own")  # fmt: skip
                return
            dt = time.perf_counter() - t0
            self._batch = out
            self.mm_stats["encode_s"] += dt
            self.mm_stats["batched_calls"] = self.mm_stats.get("batched_calls", 0) + 1
            logger.info(
                f"GLM53 stack MM: {len(batch)} image items (grids {[it.grid_thw.reshape(-1).tolist() for it in batch]}) "
                f"encoded in ONE call, {dt * 1e3:.0f} ms ({self._enc_desc()})"
            )

        def _enc_desc(self) -> str:
            """the encoder for the log lines; a device encoder's replay / eager call counts also go to mm_stats"""
            enc = self.mm_encoder
            if isinstance(enc, DeviceVisionEncoder):
                self.mm_stats["encoder_replay_calls"], self.mm_stats["encoder_eager_calls"] = (
                    enc.replay_calls,
                    enc.eager_calls,
                )
                run = f"; last replay host / upload / replay / read ms {enc.last_run_ms}" if enc.last_run_ms else ""
                return (f"DeviceVisionEncoder, {enc.replay_calls} replay / {enc.eager_calls} eager calls; settle / guard / "
                        f"tower / sync / gc ms {enc.last_ms}{run}")  # fmt: skip
            return type(enc).__name__

        def _mm_features(self, item, identifier) -> torch.Tensor:
            """one image item's [n_tokens, 4096] bf16 rows: from the feature cache, else ONE encoder call. The cache
            is keyed by content (``mm_content_key``), so identical images of different requests encode once; vLLM's
            identifier only aliases that key (a request's later chunks find the item without re-hashing it)."""
            alias = str(identifier) if identifier else None
            key = self._feat_alias.get(alias) if alias is not None else None
            hit = self._feat_cache.get(key) if key is not None else None
            if hit is not None and int(hit.shape[0]) == item.n_tokens:
                self._feat_alias.move_to_end(alias)
                self._feat_cache.move_to_end(key)
                self.mm_stats["cache_hits"] += 1
                return hit
            key = (self._call_keys.get(alias) if alias is not None else None) or mm_content_key(item)
            if alias is not None:
                self._feat_alias[alias] = key
                self._feat_alias.move_to_end(alias)
                while len(self._feat_alias) > MM_ALIAS_CAP:
                    self._feat_alias.popitem(last=False)
            hit = self._feat_cache.get(key)
            grid = item.grid_thw.reshape(-1).tolist()
            if hit is not None:
                self._feat_cache.move_to_end(key)
                self.mm_stats["cache_hits"] += 1
                self.mm_stats["content_hits"] += 1
                logger.info(
                    f"GLM53 stack MM: {item.kind} item grid {grid} -> {item.n_tokens} rows from the feature cache (the pixels "
                    f"of an earlier item, {key[:12]})"
                )
                return hit
            feats = self._batch.pop(key, None)
            if feats is not None:  # encoded by this call's batch (_mm_prefetch: its time is counted there)
                logger.info(f"GLM53 stack MM: {item.kind} item grid {grid} -> {item.n_tokens} rows from this call's batched "
                            f"encoder call ({key[:12]})")  # fmt: skip
            else:
                t0 = time.perf_counter()
                (feats,) = self.mm_encoder([item])
                dt = time.perf_counter() - t0
                feats = torch.as_tensor(feats).to(torch.bfloat16)
                if feats.dim() != 2 or int(feats.shape[0]) != item.n_tokens:
                    raise ValueError(f"{tuple(feats.shape)} features for an item of {item.n_tokens} tokens")
                self.mm_stats["encode_s"] += dt
                logger.info(
                    f"GLM53 stack MM: {item.kind} item grid {grid} -> {item.n_tokens} rows encoded in {dt * 1e3:.0f} ms "
                    f"({self._enc_desc()}, {key[:12]})"
                )
            self.mm_stats["items_encoded"] += 1
            self._feat_put(key, feats)
            return feats

        def _feat_put(self, key: str, feats: torch.Tensor) -> None:
            """cache a new item's rows, then drop the least recently used past GLM53_STACK_MM_CACHE_MB (never the
            newest: one item larger than the bound is kept until the next one arrives)"""
            self._feat_cache[key] = feats
            self._feat_bytes += _nbytes(feats)
            while len(self._feat_cache) > 1 and self._feat_bytes > self._feat_bytes_cap:
                _, old = self._feat_cache.popitem(last=False)
                self._feat_bytes -= _nbytes(old)
                self.mm_stats["evicted"] += 1

        def _stop_id(self) -> int:
            stops = sorted(int(t) for t in (getattr(self.gen, "stop_token_ids", ()) or ()))
            if not stops:
                raise RuntimeError("a failed image request needs a stop token to end on (the tokenizer has none)")
            return stops[0]

        def _mm_failed_rows(self, out, rows: set, gen_slots: list, sampled: bool):
            """the call's output with every failed row's head on the stop token (vLLM finishes the request there); the
            generator slots are remembered so the request's later chunks fail too (until release_request)"""
            self._mm_failed.update(int(g) for g in gen_slots)
            stop, idx = self._stop_id(), sorted(rows)
            if sampled:
                ids = out.reshape(-1, 1).to(torch.int32).clone()
                ids[idx, 0] = stop
                return ids, None
            logits = out.reshape(int(out.shape[0]), 1, -1).float().clone()
            logits[idx] = -1e9
            logits[idx, 0, stop] = 0.0
            return logits

        @classmethod
        def get_placeholder_str(cls, modality: str, i: int) -> str | None:
            """The chat template's image / video marker (upstream ``Glm4vForConditionalGeneration``): the processor
            expands ``<|image|>`` to the image tokens, ``<|video|>`` to the frame groups with their timestamps"""
            if modality.startswith("image"):
                return "<|begin_of_image|><|image|><|end_of_image|>"
            if modality.startswith("video"):
                return "<|begin_of_video|><|video|><|end_of_video|>"
            raise ValueError("Only image or video modality is supported")

        # vLLM nn.Module multimodal protocol shims (the TT runner hands the raw items to prefill_forward instead)
        def embed_multimodal(self, **kwargs):  # pragma: no cover - protocol shim
            raise NotImplementedError("TT models encode multimodal items inside prefill_forward")

        def get_language_model(self):  # pragma: no cover - protocol shim
            raise NotImplementedError("TT models expose no nn.Module language model")

    GLM53StackForConditionalGeneration.__qualname__ = GLM53StackForConditionalGeneration.__name__
    GLM53StackForConditionalGeneration.__module__ = __name__
    if api is not None:
        GLM53StackForConditionalGeneration = api.register_processor(GLM53StackForConditionalGeneration)
    return GLM53StackForConditionalGeneration


GLM53StackForConditionalGeneration = declare_multimodal_class(_vllm_multimodal_api())


if SPEC_TIMING:  # (GLM53_STACK_SPEC_TIMING=1: the served step's host decomposition; off = the classes unchanged)
    _install_spec_timing(GLM53StackForCausalLM)
