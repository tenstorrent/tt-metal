# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (tt/dflash/batched.py BatchedDFlashRunner, 32 users) served through vllm-tt-plugin's
speculative-decoding contract. The rounds commit the target's argmax (SAMPLE: temperature / top-k / top-p
draws); a step with a row they cannot serve (a sampled row without SAMPLE, a penalty, logprobs, a grammar, a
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

import os
import time

import torch
from loguru import logger

import ttnn
from models.ttt_compat.tt.common import get_padded_prefill_len
from models.ttt_compat.tt.generator_vllm import GptOssForCausalLM

from .vllm import DRAFT_WINDOW, TAP_DEFER, GptOssDFlashForCausalLM, K
from .vllm_batched_b1 import _B1Mixin
from .vllm_batched_build import _BuildMixin
from .vllm_batched_config import (
    BOOT_AHEAD,
    APC,
    APC_ALIGN,
    APC_BUCKET_ALIGN,
    APC_MAX_SUFFIX,
    APC_TOP,
    B1,
    B1_MASK,
    B1_MASK_WIDE,
    B1_ROWS,
    DEFIDX,
    EARLY,
    EARLY_B2,
    KQ,
    PRE_BOOT,
    PT_PAD,
    KV_TOKENS,
    KVX,
    L1_FENCE,
    LANE_EARLY,
    LANES,
    LOOKUP,
    LOOKUP_N,
    MASK,
    MAX_USERS,
    PEN,
    PSEED,
    SAMPLE,
    SEL,
    SEL_WARM,
    SWR,
    SWR_POOL,
    SWR_R,
    SWR_SCR,
    USERS,
)
from .vllm_batched_lookup import _LookupMixin
from .vllm_batched_prefill import _PrefillMixin
from .vllm_batched_rounds import _RoundsMixin
from .vllm_batched_steps import _StepMixin
from .vllm_batched_swr import _SlidingRings


class GptOssBatchedDFlashForCausalLM(
    _BuildMixin,
    _B1Mixin,
    _RoundsMixin,
    _StepMixin,
    _LookupMixin,
    _PrefillMixin,
    GptOssDFlashForCausalLM,
):
    model_capabilities = {
        **GptOssDFlashForCausalLM.model_capabilities,
        # SAMPLE: a round's verify ids are the device's temperature / top-k / top-p draws, so the plugin drafts
        # for requests with a temperature too. Without it they are argmaxes: the plugin offers a sampled request no
        # drafts and the plain decode samples it (#67200)
        "spec_ids_are_sampled": SAMPLE,
        # vLLM prefix caching (vllm_batched_config.APC)
        "supports_prefix_caching": APC,
        "resumed_prefill_token_alignment": APC_ALIGN,
        "supports_chunked_prefill": False,
        # DFLASH_PEN=1: the argmax / sampled ids already carry the request's penalties, so penalised requests speculate
        "spec_ids_carry_penalties": PEN,
        # DFLASH_MASK=1: the verify's draws under the plugin's token mask (sample_deferred_decode), every step
        "supports_spec_device_mask": MASK,
        "spec_mask_every_step": MASK,
        # every decode step answers with ids from the rounds (no logits to host-sample)
        "decode_returns_ids_only": True,
    }

    @classmethod
    def get_max_tokens_all_users(cls, *args, **kwargs):
        return max(super().get_max_tokens_all_users(*args, **kwargs), KV_TOKENS)

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        if SWR:
            from ..attention import prefill as _pf

            m = self.model[0]
            width = -(-(int(self.model_args[0].max_seq_len) + KQ) // 64) + PT_PAD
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
            return SpecReject(reason=f"gpt-oss batched DFlash serves 2 to {MAX_USERS} sequences (LANES "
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
        self._idx_pending = (
            {}
        )  # (DEFIDX) slot -> prompt length whose lookup index is still to build
        self._phys = list(range(USERS))  # state slot -> drafter cache
        self._props = [None] * USERS  # state slot -> RetainedProposal
        # state slot -> the plugin verifies none of its drafts (a request with penalties): it commits one token a step
        self._withheld = [False] * USERS
        self._plain_step = False  # the latest decode step ran the plain decode: its propose offers no drafts
        self._pen = None  # (DFLASH_PEN) dflash.penalty.LanePenalties, attached to the lanes at warmup
        self._mmode = [False] * USERS  # (DFLASH_MASK) slot -> its rounds are split (a mask constrained its last verify)
        self._msub = {}  # (sampled masked rows) row -> the first committed row its step re-runs from (this step)
        self._mboot = set()  # (sampled masked rows) rows of this step whose bootstrap round the mask checks
        self._mpay = None  # (DFLASH_MASK) the deferred verify not sampled yet
        self._mstep = None  # (DFLASH_MASK) the step being sampled: its token mask
        self._mhead = None  # (DFLASH_MASK) the head queued behind the latest tail (the next drafts)
        self._pen_warned = False
        self._b1_pen = False  # (B1_PEN) the batch-1 verify merges apply penalties
        self._pt = None  # [USERS, W] the target page table rows of the latest step (row = slot)
        self._uploaded = {}  # lane -> (target, drafter) page tables last copied to its device tensors
        self._kcap_up = {}  # (LANE_EARLY) lane -> per-row KV caps last uploaded
        self._limit_live = {}  # (LANE_EARLY) lane -> live rows its limit was last uploaded for
        self._last_launch = None  # (LANE_EARLY) the latest round queued by _launch / _lane_early
        self._le_block = (
            False  # (LANE_EARLY) a lookup candidate at the early round's anchors: next round the host's way
        )
        self._pf_n = 0  # (LANE_EARLY) prefill calls so far
        self._lanes = {}  # users per pass -> BatchedDFlashRunner (the 32-user one owns the drafter)
        self._prefill_queue = None  # (slot, prompt length) per single-user prefill of the current prefill call
        # a round queued right after the previous one, from each row's expected next (token, position): dict(rows,
        # alloc, host, event); stale once the rows move (slot_remap) or a prefill runs
        self._ahead = None
        self._stale = False
        self._fresh = set()  # slots prefilled since the round queued ahead was launched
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
            self._seed_round_inputs()
            self._capture()
            logger.info(f"gpt-oss batched DFlash: round traces captured (lanes {sorted(self._lanes)})")
        for dw, name, ph in held:  # (DFLASH_KVX: back to the cache)
            getattr(dw, name).deallocate(True)
            object.__setattr__(dw, name, ph)
        if held:
            ttnn.synchronize_device(self.model[0].mesh_device)
        return out

    # -- prefill -----------------------------------------------------------------------------------------------------
    def prefill_forward(self, *args, page_tables_per_layer=None, **kwargs):
        if self._mpay is not None:
            raise RuntimeError("gpt-oss batched DFlash: a prefill before the deferred verify was sampled")
        self._pf_n = getattr(self, "_pf_n", 0) + 1
        if self._dflash is None:
            return GptOssForCausalLM.prefill_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        prompt_lens = kwargs.get("prompt_lens")
        slots = kwargs.get("empty_slots")
        start_pos = kwargs.get("start_pos")
        if start_pos is not None and any(int(s) for s in start_pos):
            bs_ = int(self._dflash.draft.block_size)
            al = APC_ALIGN
            new = []
            for i_, (s_, n_) in enumerate(zip(start_pos, prompt_lens)):
                cap = max(0, int(n_) - DRAFT_WINDOW - 2 * bs_)
                v_ = (min(int(s_), cap) // al) * al
                top_ = APC_TOP  # (the padded suffix must end inside the table)
                while v_ > 0 and v_ + (1 << max(7, (int(n_) - v_ - 1).bit_length())) > top_:
                    v_ -= al
                if APC_BUCKET_ALIGN:
                    # (the resumed prefill's chunked SDPA needs the resume position on a multiple of its q and k chunks,
                    # which depend on the padded suffix bucket: attention_configs prefill_chunk_regimes, 256 below
                    # 4096, 512 below 16384, else 1024. A misaligned start emits garbage)
                    keys_ = _SlidingRings.chain(kwargs["tokens"][i_], int(n_)) if SWR else None
                    x_ = v_
                    v_ = 0
                    while x_ > 0:
                        b_ = 1 << max(7, (int(n_) - x_ - 1).bit_length())
                        if b_ > APC_MAX_SUFFIX:
                            # (a resumed suffix padded past this hit L1 clashes (ttnn.move, rms_norm) under the
                            # batch-1 runner's resident buffers and killed the ring: a full prefill instead)
                            break
                        need_ = 256 if b_ < 4096 else 512 if b_ < 16384 else 1024
                        if os.environ.get("DFLASH_RESUME_SDPA"):
                            need_ = max([need_] + [int(x) for x in os.environ["DFLASH_RESUME_SDPA"].split(",")])
                        if x_ <= cap and x_ % need_ == 0 and x_ + b_ <= top_ and (not SWR or self._swr.has(keys_, x_)):
                            v_ = x_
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
            )
            if isinstance(start_pos, torch.Tensor):
                kwargs["start_pos"] = torch.tensor(new, dtype=start_pos.dtype)
            elif hasattr(start_pos, "dtype"):  # numpy
                import numpy as _np

                kwargs["start_pos"] = _np.array(new, dtype=start_pos.dtype)
            else:
                kwargs["start_pos"] = list(new)
        if slots is None:
            slots = list(range(len(prompt_lens)))
        for i_, (s_, n_) in enumerate(zip(slots, prompt_lens)):
            if int(s_) < USERS:
                self._pe[int(s_)] = [int(n_), None, None, None, int(n_), None]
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
        if LOOKUP and kwargs.get("tokens") is not None:
            toks = kwargs["tokens"]
            for i, (s, n) in enumerate(zip(slots, prompt_lens)):
                if int(s) < USERS:
                    self._hist[int(s)] = toks[i, : int(n)].tolist()
                    self._lidx[int(s)] = [{}, 0]
                    self._plen[int(s)] = int(n)
                    self._dema[int(s)], self._lema[int(s)], self._lskip[int(s)] = 3.0, [4.0, 4.0], 0
                    self._rq[int(s)] = [0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    self._post[int(s)] = False
                    if DEFIDX:  # (indexed right after this prompt's prefill is dispatched, while the device runs it)
                        self._idx_pending[int(s)] = int(n)
                    else:
                        self._hist_set(int(s), int(n), [])  # (index the prompt now, in the prefill)
        try:
            out = GptOssForCausalLM.prefill_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        finally:
            left, self._prefill_queue = self._prefill_queue, None
            for s_ in list(self._idx_pending):  # (any prompt whose index was not built behind its prefill)
                self._index_now(s_)
        if left:
            raise RuntimeError(f"gpt-oss batched DFlash: prefill left prompts without a drafter context: {left}")
        for s in slots:
            self._props[int(s)] = None
            self._withheld[int(s)] = False
            if self._pen is not None and int(s) < USERS:
                self._pen.release(int(s))
            if int(s) < USERS:
                self._mmode[int(s)] = False
            self._fresh.add(int(s))  # (a round queued ahead holds nothing for the new prompt)
        traced = self._traced()
        if traced and mesh.num_program_cache_entries() != n0:
            self._drop_ahead("compile")
            logger.warning("gpt-oss batched DFlash: the prefill compiled new programs; re-capturing the round trace")
            self._seed_round_inputs()
            self._capture()
        if PRE_BOOT:
            try:
                self._pre_boot(out, slots, prompt_lens, kwargs.get("page_table"))
            except Exception as e:  # (diagnosis: never fail a prefill over the optimisation)
                logger.warning(f"gpt-oss batched DFlash: pre-boot skipped: {e!r}")
        self._t_last = time.perf_counter()
        self._bstats["t_prefill"] += self._t_last - t_pf
        self._bstats["prefills"] += 1
        return out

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
                sel[i] = max(0, (L - DRAFT_WINDOW) // bs * bs)  # (add_prompt_context's first ring position)
                specs.append((s, L, sel[i]))
            else:
                specs.append((s, L, max(0, ((L - DRAFT_WINDOW - bs) // bs) * bs)))
        old = [i for i in range(len(specs)) if i not in sel]  # (prompts the slice taps record)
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
        _pc0 = r.mesh.num_program_cache_entries()
        if SWR:
            if batched:
                raise RuntimeError("gpt-oss batched DFlash: SWR needs DFLASH_NO_BATCHED_PREFILL=1")
            self._swr.ctx = (getattr(self, "_swr_ctx", None) or {}).get(reqs[0][0])
        try:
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
        t_feat = t_ctx = 0.0
        _pc1 = r.mesh.num_program_cache_entries()
        for i, (slot, L, lo) in enumerate(specs):
            if batched:
                self._tap_range, self._tap_rows = (lo, L), self._tap_pieces[i]
            ta = time.perf_counter()
            if i in sel:
                feats = self._sel_features(i)
            else:
                feats = self._tap_features_device(bs) if TAP_DEFER else None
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
        return out

    def decode_forward(self, *args, page_tables_per_layer=None, **kwargs):
        if kwargs.pop("defer_device_sampling", False):  # (DFLASH_MASK: the verify waits for the step's token mask)
            kwargs.pop("read_from_device", None)
            if self._dflash is None or not MASK:
                raise RuntimeError("gpt-oss batched DFlash: a deferred verify without DFLASH_MASK")
            if self._mpay is not None:
                raise RuntimeError("gpt-oss batched DFlash: a second deferred verify before the first was sampled")
            self._mpay = dict(args=args, kwargs=dict(kwargs, page_tables_per_layer=page_tables_per_layer))
            return self._mpay
        kwargs.pop("read_from_device", None)
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid = kwargs.pop("num_valid_drafts", None)
        kwargs.pop("accepted_counts", None)
        kwargs.pop("draft_token_ids", None)
        if self._dflash is None:
            return GptOssForCausalLM.decode_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

        t0 = time.perf_counter()
        s = self._bstats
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
                f"({self._lstat['da'] / max(1, self._lstat['dr']):.2f}) {self._lstat}; lane early launched {s.get('early_launched', 0)} used "
                f"{s.get('early_used', 0)} dropped {s.get('early_dropped', 0)} skip_look {s.get('early_skip_look', 0)} "
                f"look_block {s.get('early_look_block', 0)} inskip {s.get('inskip', 0)} "
                f"inskip_chk {s.get('inskip_chk', 0)} inskip_bad {s.get('inskip_bad', 0)}"
            )
            for key in ("t_decode", "t_propose", "t_wait", "t_gap", "t_prefill"):
                s[key] = 0.0
            s["prefills"] = 0
        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        live = [u for u in self._live_rows(start_pos, rows) if u < USERS]
        if SAMPLE:
            self._samp_update(kwargs.get("sampling_params"), live)
        self._note_step(kwargs, rows)
        reseed = (
            self._pen_update(
                kwargs,
                live,
                {u: (int(self._row(start_pos, rows, u)[0]), int(self._row(tokens, rows, u)[0])) for u in live},
            )
            if self._pen is not None
            else ()
        )
        width = KQ + 1
        valid = num_valid.reshape(-1).tolist() if num_valid is not None else [0] * rows
        answers = {}
        need = {}
        mrows = self._m_rows(live, valid, spec_mode, tokens, start_pos, rows, reseed, kwargs) if MASK else set()
        for u in live:
            block = self._row(tokens, rows, u)
            if u in mrows:  # (DFLASH_MASK: answered by a masked tail below)
                if LOOKUP and self._hist[u] is not None and len(self._hist[u]) >= self._row(start_pos, rows, u)[0]:
                    self._hist_set(u, self._row(start_pos, rows, u)[0], [block[0]])
                continue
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
            if u in reseed and n == 0:  # (DFLASH_PEN: a proposal made before the row's penalty state was written)
                ok = False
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
        if need:  # rows without a proposal (first step after prefill): a round with only them live
            self._bstats["bootstrap_rounds"] += 1
            answers.update(self._round(need))
            fl_ = {u for u in need if getattr(answers.get(u), "pen_flag", None) is not None} if MASK else set()
            if fl_:  # (B1_PEN: an uncertain penalised round: the lanes answer these rows)
                self._lstat["pb1_miss"] = self._lstat.get("pb1_miss", 0) + len(fl_)
                answers.update(self._m_verify(fl_, tokens, start_pos, rows, valid, spec_mode))
            mb_ = [u for u in need if u in self._mboot] if MASK else []
            if mb_:  # (sampled rows: the bootstrap token under the step's mask; a forbidden one re-runs masked)
                gmb_ = self._mstep["mask"].numpy()
                bad_ = set()
                for u in mb_:
                    t_ = int(answers[u].posterior[0])
                    if not (int(gmb_[u, 0, t_ // 32]) >> (t_ % 32)) & 1:
                        bad_.add(u)
                        if not self._m_greedy(u):
                            self._msub[u] = 0  # (an independent draw at the rejected position: salted)
                        self._props[u] = None
                self._lstat["m_boot"] = self._lstat.get("m_boot", 0) + len(mb_)
                if bad_:
                    self._lstat["m_boot_miss"] = self._lstat.get("m_boot_miss", 0) + len(bad_)
                    answers.update(self._m_verify(bad_, tokens, start_pos, rows, valid, spec_mode))
                    need = {u: rp for u, rp in need.items() if u not in bad_}
            if BOOT_AHEAD and self._ahead is None and len(need) == 1 and len(live) == 1:
                (u_,) = need
                wh_ = self._withheld[u_]
                self._withheld[u_] = True  # (this step commits only the target's first argmax)
                self._queue_next({u_: answers[u_]}, int(self.model_args[0].max_seq_len))
                self._withheld[u_] = wh_
                self._fresh.discard(u_)
                self._stale = False  # (queued after the slot remap of this step)
                self._bstats["boot_ahead"] = self._bstats.get("boot_ahead", 0) + 1
        ah0_ = self._ahead
        wide_ = (
            B1_MASK_WIDE > 0
            and len(live) > B1_ROWS
            and 0 < len(mrows) <= B1_MASK_WIDE
            and not self._stale
            and (ah0_ is None or not (ah0_.get("b1") or ah0_.get("b2") or ah0_.get("b2sub")))
        )
        if mrows and B1_MASK and (len(live) <= B1_ROWS or wide_):  # (B1_MASK: masked re-runs as batch-1 rounds)
            mb_ = set()
            if wide_:
                self._lstat["mb1_wide"] = self._lstat.get("mb1_wide", 0) + 1
            for u in sorted(mrows):
                p_ = self._m_b1(u, tokens, start_pos, rows, valid, spec_mode, wide=wide_)
                if p_ is not None:
                    answers[u] = p_
                    mrows = mrows - {u}
                    mb_.add(u)
            if len(live) == 1 and mb_ and not mrows and not need:
                # (the row's next round queued now from the masked round's walk, as a boot round's: no synchronous
                # round at the next propose; a wrong guess (fewer drafts committed) is dropped there as a miss)
                (u_,) = mb_
                if int(valid[u_]) > 0 and getattr(answers[u_], "pen_flag", None) is None:
                    self._drop_ahead("stale")
                    self._withheld[u_] = False
                    self._queue_next({u_: answers[u_]}, int(self.model_args[0].max_seq_len))
                    self._fresh.discard(u_)
                    self._stale = False
                    self._lstat["mb1_ahead"] = self._lstat.get("mb1_ahead", 0) + 1
        if mrows:
            answers.update(self._m_verify(mrows, tokens, start_pos, rows, valid, spec_mode))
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
        mr_ = dict(round_rows) if MASK and any(self._mmode[u] for u in round_rows) else {}
        if (
            mr_
        ):  # (every row: no other round may run on a lane between a head and its tail)  # (DFLASH_MASK: these rows' drafts from a head; their tail runs under the next step's mask)
            for u in mr_:
                del round_rows[u]
            for u, p in self._m_propose(mr_).items():
                self._props[u] = p
                offer[u] = min(offer[u], len(p.drafts))
                p.offered = offer[u]
                out[u, : offer[u]] = torch.tensor(p.drafts[: offer[u]], dtype=torch.int32)
                valid[u] = offer[u]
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
        early = None
        learly = None
        if keep:
            got = ahead.get("got")
            if LANE_EARLY and got is None and keep == set(round_rows):
                learly = self._lane_early(ahead, keep)
            if (
                EARLY
                and got is None
                and ahead.get("b1")
                and keep == set(round_rows)
                and self._b1 is not None
                and self._b1.round_trace is not None
            ):
                early = dict(rows={}, alloc={}, subs=[])

                def cb_(u, p, early=early, max_len=max_len):
                    if getattr(p, "pen_flag", None) is not None:  # (B1_PEN: its next anchor is uncertain)
                        return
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
            props = {u: got[u] for u in keep}
            for u in keep:
                offer[u] = min(offer[u], ahead["alloc"][u])
            rest = {u: rp for u, rp in round_rows.items() if u not in keep}
            if rest:
                props.update(self._round(rest))
                self._bstats["ahead_partial"] = self._bstats.get("ahead_partial", 0) + 1
            self._bstats["ahead_used"] += 1
        else:
            self._ahead = ahead
            self._drop_ahead(
                "stale" if self._stale else ("fresh" if any(u in self._fresh for u in round_rows) else "miss")
            )
            props = self._round(dict(round_rows))
        self._stale = False
        self._fresh.clear()
        for u, p in props.items():
            self._props[u] = p
            offer[u] = min(offer[u], len(p.drafts))
            p.offered = offer[u]
            out[u, : offer[u]] = torch.tensor(p.drafts[: offer[u]], dtype=torch.int32)
            valid[u] = offer[u]
        if early is not None:  # (already queued row by row inside the collect)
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
            self._queue_next(props, max_len)
        self._t_last = time.perf_counter()
        self._bstats["t_propose"] += self._t_last - t0
        return DraftOutput(draft_token_ids=out, num_valid=valid)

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
        if 0 <= slot < USERS:
            q = self._rq[slot]
            if LOOKUP and q[0] + q[2] > 0:
                logger.info(
                    f"DFLASH_REQ prompt {self._plen[slot]}: lookup rounds {q[0]} ({q[1] / max(1, q[0]):.2f}), "
                    f"drafter rounds {q[2]} ({q[3] / max(1, q[2]):.2f}), dema {self._dema[slot]:.2f}, "
                    f"lema {[round(x, 2) for x in self._lema[slot]]}, wall ms/round after drafter {q[5] * 1e3 / max(1, q[6]):.2f} "
                    f"(n {q[6]}), after lookup {q[7] * 1e3 / max(1, q[8]):.2f} (n {q[8]}), drafter acc by output pos "
                    f"{[(round(q[10 + 2 * k] / q[11 + 2 * k], 2), q[11 + 2 * k]) if q[11 + 2 * k] else None for k in range(4)]}; ring drafter accept hist {self._lstat.get('h')}; b2 {[(k_, self._lstat.get(k_)) for k_ in ('b2r', 'b2a', 'b2la')]}"
                    + (  # (B1_PEN: the request's penalties and temperature, the batch-1 penalty counters)
                        f"; pen {self._pen.params[slot]} temp {float((getattr(self, '_samp', None) or [(0, 0.0)] * USERS)[slot][1])}"
                        f" pb1 {[(k_, self._lstat.get(k_)) for k_ in ('pb1', 'pb1t', 'pb1f', 'pb1s', 'pb1m', 'pb1_miss')]}"
                        if self._b1_pen
                        else ""
                    )
                )
            self._rq[slot] = [0, 0, 0, 0, 0.0, 0.0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            self._props[slot] = None
        # the generator's per-slot state (the request's sampling seed); not the batch-1 class's session handling
        GptOssForCausalLM.release_request(self, slot)
