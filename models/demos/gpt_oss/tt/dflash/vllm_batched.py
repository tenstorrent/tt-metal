# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (tt/dflash/batched.py BatchedDFlashRunner, 32 users) served through vllm-tt-plugin's
speculative-decoding contract. Every request is served greedily (the target's argmax), whatever its sampling
parameters.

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
import ttnn
from loguru import logger

from models.ttt_compat.tt.common import get_padded_prefill_len
from models.ttt_compat.tt.generator_vllm import GptOssForCausalLM

from .vllm import DRAFT_WINDOW, TAP_DEFER, GptOssDFlashForCausalLM, K, RetainedProposal, _gather_tap

USERS = 32  # the runner's users per pass (8-row blocks, 256-row passes)
# lanes: runners of 4 / 8 / 16 / 32 users (8-row blocks: 32- to 256-row passes) sharing the 32-user runner's drafter
# (weights, per-user caches) and MoE weights, one trace each; a round runs on the smallest lane holding its live rows
# (vLLM packs the running requests into rows 0 ..), so a few users do not pay for a 256-row pass
PREFILL_LOG = os.environ.get("DFLASH_PREFILL_LOG", "0") == "1"  # log each prefill call's time (synchronizes)
# compare the on-device prompt features with the host-built ones (reads them back; slow, for checking only)
FEAT_CHECK = os.environ.get("DFLASH_FEAT_CHECK", "0") == "1"
RING = 24  # each user's drafter cache: a ring of 24 blocks of 64 (the window's 1024 positions + a block)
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
# their [last, 3 drafts] blocks) instead of alternating them on the batch-1 runner. Off by default (not yet validated)
B2 = os.environ.get("DFLASH_B2", "0") == "1"
# the KV cache's token budget over all users (the plugin's default is one 131K user, ~14 users at 8K + 1K: the rest
# queue for blocks and wait seconds for their first token)
KV_TOKENS = int(os.environ.get("DFLASH_KV_TOKENS", "0"))


class GptOssBatchedDFlashForCausalLM(GptOssDFlashForCausalLM):
    model_capabilities = {
        **GptOssDFlashForCausalLM.model_capabilities,
        # every request is served greedily: its verify argmax ids stand for its device sampler's draws, so the plugin
        # drafts for requests with a temperature too (they get the greedy continuation)
        "spec_ids_are_sampled": True,
    }

    @classmethod
    def get_max_tokens_all_users(cls, *args, **kwargs):
        return max(super().get_max_tokens_all_users(*args, **kwargs), KV_TOKENS)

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
        if int(requested_k) < K:
            return SpecReject(
                reason=f"gpt-oss DFlash drafts {K} tokens per round (num_speculative_tokens {K})", supported_k=(K,)
            )
        return SpecPlan(
            effective_k=K,
            lanes_per_request=1,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=("argmax_ids",),
            drafter_state="internal",
            supports_narrow_decode=True,
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._phys = list(range(USERS))  # state slot -> drafter cache
        self._props = [None] * USERS  # state slot -> RetainedProposal
        # state slot -> the plugin verifies none of its drafts (a request with penalties): it commits one token a step
        self._withheld = [False] * USERS
        self._pt = None  # [USERS, W] the target page table rows of the latest step (row = slot)
        self._uploaded = {}  # lane -> (target, drafter) page tables last copied to its device tensors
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

    # -- construction ------------------------------------------------------------------------------------------------
    def _build_dflash(self, kv_cache):
        from .batched import BatchedDFlashRunner, hold_prefill_l1

        model = self.model[0]
        args = self.model_args[0]
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        block_size = int(kv[0][0].shape[2])
        self._dflash_pt_width = -(-int(args.max_seq_len) // block_size)
        self._pt = torch.zeros(USERS, self._dflash_pt_width, dtype=torch.int32)
        # (block 0 is vLLM's null block: rows no request owns write their K / V there)
        r = BatchedDFlashRunner(self, model, self._pt.clone(), kv, users=USERS, window=DRAFT_WINDOW, ring=RING,
                                cache_users=USERS + 1)  # fmt: skip
        assert r.block == K + 1 and len(r.lanes) == 1, (r.block, len(r.lanes))
        self._dflash = r
        assert MAX_USERS <= USERS, f"DFLASH_LANES {LANES}: at most {USERS} users"
        # (the 32-user runner owns the drafter and its caches; it runs rounds only as a lane of its own)
        self._lanes = {USERS: r} if USERS in LANES else {}
        low = lambda: model.mesh_device.lowest_occupied_compute_l1_address() or 0
        logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {USERS}-user runner: {low()}")
        for L in sorted(set(LANES)):
            if 0 < L < USERS:
                assert (L * r.block) % 32 == 0, f"DFLASH_LANES: {L} users x {r.block} rows is not whole 32-row tiles"
                self._lanes[L] = BatchedDFlashRunner(self, model, self._pt[:L].clone(), kv, users=L,
                                                     window=DRAFT_WINDOW, block=r.block, share=r)  # fmt: skip
                logger.info(f"gpt-oss batched DFlash: lowest resident L1 after the {L}-user lane: {low()}")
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
            for n in (2 * DRAFT_WINDOW, 2 * DRAFT_WINDOW + 1):
                f = ttnn.from_torch(torch.zeros(1, 1, DRAFT_WINDOW + bs, r.draft.ctx_in), dtype=ttnn.bfloat16,
                                    layout=ttnn.TILE_LAYOUT, device=model.mesh_device,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(model.mesh_device))  # fmt: skip
                r.draft.add_prompt_context(f, user=self._spare, n=n, start=(n - DRAFT_WINDOW) // bs * bs)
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
        hold_prefill_l1(model)
        if B1:  # (ttnn.rms_norm's full-width circular buffers do not fit below the batch-1 runner's resident L1)
            r.draft.use_small_hidden_norm()
            for norm in [model.norm] + [n for l in model.layers for n in (l.input_layernorm, l.post_attention_layernorm)]:
                norm.set_small(True)
        logger.info(
            f"gpt-oss batched DFlash: drafter loaded and compiled ({USERS} users, K={K}, window {DRAFT_WINDOW}, ring "
            f"{RING} blocks, page table width {self._dflash_pt_width}, lanes {sorted(self._lanes)})"
        )

    def _build_b1(self, model, args, kv):
        from ..common import create_tt_model
        from .draft import DFlashDraft
        from .runner import DFlashRunner

        # the batch-1 verify runs the fused decode layers (fused_decode/: streamed decode weights, the decode terminal),
        # which a model builds only for one token per device: a second, batch-1 model of the same weights (its own
        # decode-only weight copies; prefill and the KV cache stay with the 32-user model)
        low = lambda tag: logger.info(f"gpt-oss batched DFlash: lowest resident L1 after {tag}: "
                                      f"{model.mesh_device.lowest_occupied_compute_l1_address() or 0}")  # fmt: skip
        _, m1, _, _ = create_tt_model(mesh_device=model.mesh_device, max_batch_size=1, max_seq_len=int(args.max_seq_len),
                                      dtype=ttnn.bfloat8_b, state_dict=None, create_kv_cache=False)  # fmt: skip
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
        self._b1 = DFlashRunner(self, m1, torch.zeros(1, self._dflash_pt_width, dtype=torch.int32), kv, d)
        low("the batch-1 runner (fused verify, fused draft)")
        self._b1.set_draft_window(DRAFT_WINDOW)
        for L in d.target_layer_ids:  # (its TargetCapture hooks: the batch-1 model never prefills)
            m1.layers[L + 1].capture_input = None
        self._seed_b1()
        self._b1.compile()
        ttnn.synchronize_device(model.mesh_device)
        low("the batch-1 compile pass")
        if B2:
            from .two_user import TwoUserRunner

            self._b2 = TwoUserRunner(self._b1)
            self._seed_b2()
            self._b2.round_pass()  # (compiles it, allocates its lazily built buffers before any capture)
            ttnn.synchronize_device(model.mesh_device)
            low("the two-user runner")

    def _seed_b2(self):
        """Two-user round inputs at position 0 on vLLM's null KV block and the spare drafter cache."""
        zero = torch.zeros(self._dflash_pt_width, dtype=torch.int32)
        self._b2_tables = None
        self._b2.set_target_tables([zero, zero])
        self._b2.set_draft_tables([self._spare, self._spare])
        mask = int(self._b1.draft.mask_token_id)
        self._b2.set_round([mask, mask], [0, 0])

    def _seed_b1(self):
        """Batch-1 round inputs at position 0 on vLLM's null KV block (an eager pass then writes nothing live)."""
        self._b1_dev = None
        self._b1_page_table(torch.zeros(self._dflash_pt_width, dtype=torch.int32))
        self._b1_draft_table(self._spare)
        self._b1.draft.set_draft_inputs(int(self._b1.draft.mask_token_id), 0)
        self._b1.verify.set_positions(0)

    def _b1_page_table(self, row):
        if self._b1_pt is not None and torch.equal(row, self._b1_pt):
            return
        v = self._b1.verify
        self._b1_pt = row.clone()
        host = ttnn.from_torch(row.reshape(1, -1).int().repeat(v.M, 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, v.page_table)

    def _b1_draft_table(self, phys):
        """Point the batch-1 drafter at drafter cache phys: logical block b at physical phys * RING + b % RING."""
        if self._b1_dt == phys:
            return
        d = self._b1.draft
        self._b1_dt = phys
        row = (phys * RING + torch.arange(d.num_blocks) % RING).int()
        host = ttnn.from_torch(row[None].repeat(int(d.page_table.shape[0]), 1), dtype=ttnn.int32,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(d.mesh_device))  # fmt: skip
        ttnn.copy_host_to_device_tensor(host, d.page_table)

    def _seed_round_inputs(self):
        """Every row a padding row (position 0, the null KV block, the spare drafter cache), in every lane."""
        for L, lane in self._lanes.items():
            self._upload_tables([False] * L, lane)
            lane._set_inputs([0] * L, [int(lane.draft.mask_token_id)] * L)
        if self._b1 is not None:
            self._seed_b1()

    def _capture(self):
        for lane in self._lanes.values():
            lane.capture_traces()
        if self._b1 is not None:
            self._b1.capture_traces()
            self._b1_dev = None  # (the capture's eager passes moved the inputs)
        if self._b2 is not None:
            self._seed_b2()
            self._b2.capture()

    def warmup_model_decode(self, *args, enable_trace=True, **kwargs):
        if MAX_USERS < USERS:
            # vLLM's decode batch (--max-num-seqs) is narrower than the batch-32 model's: the plain decode cannot run,
            # and is never used (every decode step is answered from the rounds); only the round traces are captured
            out = None
        else:
            out = GptOssForCausalLM.warmup_model_decode(self, *args, enable_trace=enable_trace, **kwargs)
        if enable_trace and self._dflash is not None:
            self._seed_round_inputs()
            self._capture()
            logger.info(f"gpt-oss batched DFlash: round traces captured (lanes {sorted(self._lanes)})")
        return out

    # -- rounds ------------------------------------------------------------------------------------------------------
    def _upload_tables(self, live, r):
        """Lane r's device page tables for one round. live[u]: whether row u is live; a live row reads its target page
        table row and its slot's drafter cache, any other row the null block and the spare drafter cache."""
        U = r.users
        tgt = torch.zeros(U, self._dflash_pt_width, dtype=torch.int32)
        drf = r.draft.user_tables[[self._phys[u] if live[u] else self._spare for u in range(U)]].contiguous()
        for u in range(U):
            if live[u]:
                tgt[u] = self._pt[u]
        old = self._uploaded.get(U, (None, None))
        for new, prev, dst in ((tgt, old[0], r.page_table), (drf, old[1], r.draft.page_table)):
            if prev is None or not torch.equal(new, prev):
                host = ttnn.from_torch(new, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))
                ttnn.copy_host_to_device_tensor(host, dst)
        self._uploaded[U] = (tgt, drf)

    def _launch(self, rows):
        """Queue one traced round and non-blocking reads of its ids. rows: {row: (anchor token, anchor position)} of
        the live rows (the inputs are written from the host: the round does not depend on the device's own next
        inputs, so any other round may run in between)."""
        if self._b2 is not None and len(rows) == 2:
            return self._launch_b2(rows)
        if self._b1 is not None and len(rows) <= B1_ROWS:
            subs = [self._launch_b1(u, *rows[u]) for u in sorted(rows)]
            return dict(rows=dict(rows), subs=subs, event=subs[-1][2], users=1, b1=True)
        top = max(rows) + 1
        U = min(L for L in self._lanes if L >= top)  # the smallest lane holding every live row
        r = self._lanes[U]
        live = [u in rows for u in range(U)]
        mask = int(r.draft.mask_token_id)
        starts = [rows[u][1] if live[u] else 0 for u in range(U)]
        lasts = [rows[u][0] if live[u] else mask for u in range(U)]
        self._upload_tables(live, r)
        r._set_inputs(starts, lasts)
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(U, 0)
        self._bstats["lane_rounds"][U] += 1
        if r.traces is not None:
            host, event = r._enqueue_round()
        else:  # (before the warmup's capture)
            host, event = [t.cpu() for t in r._round_pass()], None
        return dict(rows=dict(rows), host=host, event=event, users=U)

    def _launch_b1(self, u, anchor, pos):
        """Queue row u's round on the batch-1 runner. Returns (row, host result, event)."""
        r = self._b1
        self._b1_page_table(self._pt[u])
        self._b1_draft_table(self._phys[u])
        if not B1_DEVIN or self._b1_dev != (u, int(anchor), int(pos)) or r.round_trace is None:
            # (else the previous round's verify pass wrote these inputs on the device: host writes of them would
            # queue behind the running round and hold the host until it ends)
            r.draft.set_draft_inputs(int(anchor), int(pos))
            r.verify.set_positions(int(pos))
        self._b1_dev = None
        self._b1_seq += 1
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(1, 0)
        self._bstats["lane_rounds"][1] += 1
        if r.round_trace is not None:
            host, event = r._enqueue_round()
        else:  # (before the warmup's capture)
            r.compile()
            host, event = r.verify.result.cpu(), None
        return u, host, event, self._b1_seq

    def _launch_b2(self, rows):
        """Queue one two-user round of the 2 live rows (inputs from the host)."""
        b2 = self._b2
        us = sorted(rows)
        tables = ([self._pt[u].clone() for u in us], [self._phys[u] for u in us])
        old = self._b2_tables
        if old is None or any(not torch.equal(a, b) for a, b in zip(tables[0], old[0])):
            b2.set_target_tables(tables[0])
        if old is None or tables[1] != old[1]:
            b2.set_draft_tables(tables[1])
        self._b2_tables = tables
        b2.set_round([int(rows[u][0]) for u in us], [int(rows[u][1]) for u in us])
        self._b1_dev = None
        self._bstats["rounds"] += 1
        self._bstats.setdefault("lane_rounds", {}).setdefault(2, 0)
        self._bstats["lane_rounds"][2] += 1
        mesh = self._b1.model.mesh_device
        if b2.trace is not None:
            ttnn.execute_trace(mesh, b2.trace, cq_id=0, blocking=False)
            host, event = b2.v2.result.cpu(blocking=False), ttnn.record_event(mesh, 0)
        else:  # (before the warmup's capture)
            b2.round_pass()
            host, event = b2.v2.result.cpu(), None
        return dict(rows=dict(rows), host=host, event=event, users=2, b2=us)

    def _collect(self, pending):
        """{row: RetainedProposal} of a launched round."""
        t = time.perf_counter()
        if pending["event"] is not None:
            ttnn.event_synchronize(pending["event"])
        self._bstats["t_wait"] += time.perf_counter() - t
        if pending.get("b2"):
            from .two_user import R

            res = ttnn.to_torch(ttnn.get_device_tensors(pending["host"])[0]).reshape(-1).long().tolist()
            out = {}
            for s, u in enumerate(pending["b2"]):
                anchor, pos = pending["rows"][u]
                assert res[R * s] == anchor, f"two-user DFlash round anchor {res[R * s]} != {anchor} (row {u})"
                # R - 1 drafts, padded to K with values no posterior matches (acceptance stops at R - 1)
                drafts = res[R * s + 1 : R * s + R] + [-1] * (K + 1 - R)
                post = res[2 * R + R * s : 2 * R + R * s + R] + [-2] * (K + 1 - R)
                out[u] = RetainedProposal(anchor, pos, drafts, post)
            return out
        if pending.get("b1"):
            M, out = self._b1.verify.M, {}
            for u, host, _, seq in pending["subs"]:
                res = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
                anchor, pos = pending["rows"][u]
                assert res[0] == anchor, f"batch-1 DFlash round anchor {res[0]} != {anchor} (row {u})"
                out[u] = RetainedProposal(anchor, pos, res[1 : K + 1], res[M : M + K + 1])
                if seq == self._b1_seq:  # (the latest batch-1 round: the device holds its next inputs)
                    self._b1_dev = (u, *(int(x) for x in out[u].device_next()))
            return out
        dr, post = (
            ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1).long().tolist() for h in pending["host"][:2]
        )
        U, rows = pending["users"], pending["rows"]
        return {
            u: RetainedProposal(
                rows[u][0],
                rows[u][1],
                [dr[i * U + u] for i in range(1, K + 1)],
                [post[i * U + u] for i in range(K + 1)],
            )
            for u in rows
        }

    def _round(self, rows):
        """One round now. Returns {row: RetainedProposal}."""
        return self._collect(self._launch(rows))

    def _drop_ahead(self):
        if self._ahead is not None:
            if self._ahead["event"] is not None:
                ttnn.event_synchronize(self._ahead["event"])
            self._ahead = None
            self._bstats["ahead_dropped"] += 1

    def _allocated_drafts(self, row, position):
        """How many of the round's drafts at `position` have their KV slots allocated: the anchor (position) and the
        accepted drafts (position + 1 ..) must land in real blocks; block 0 is vLLM's null block."""
        bs = int(self._dflash.draft.block_size)
        pt = self._pt[row]
        n = -1
        for p in range(position, position + K + 1):
            b = p // bs
            if b >= pt.numel() or int(pt[b]) == 0:
                break
            n += 1
        return n  # -1: the anchor itself is unallocated

    # -- prefill -----------------------------------------------------------------------------------------------------
    def prefill_forward(self, *args, page_tables_per_layer=None, **kwargs):
        if self._dflash is None:
            return GptOssForCausalLM.prefill_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        prompt_lens = kwargs.get("prompt_lens")
        slots = kwargs.get("empty_slots")
        start_pos = kwargs.get("start_pos")
        if start_pos is not None and any(int(s) for s in start_pos):
            raise RuntimeError("gpt-oss batched DFlash: cached prefixes are not supported")
        if slots is None:
            slots = list(range(len(prompt_lens)))
        mesh = self._dflash.mesh
        t_pf = time.perf_counter()
        self._gap(t_pf)
        n0 = mesh.num_program_cache_entries()
        # eager (the taps are Python hooks); the generator's per-user or batched prefill passes take the prompts in
        # request order (prefill_forward_single_user_text)
        kwargs["enable_trace"] = False
        self._prefill_queue = [(int(s), int(n)) for s, n in zip(slots, prompt_lens)]
        try:
            out = GptOssForCausalLM.prefill_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        finally:
            left, self._prefill_queue = self._prefill_queue, None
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
            self._drop_ahead()
            logger.warning("gpt-oss batched DFlash: the prefill compiled new programs; re-capturing the round trace")
            self._seed_round_inputs()
            self._capture()
        self._t_last = time.perf_counter()
        self._bstats["t_prefill"] += self._t_last - t_pf
        self._bstats["prefills"] += 1
        return out

    def prefill_forward_single_user_text(self, tokens, page_table, user_id, last_token_idx, *args, **kwargs):
        last = last_token_idx if isinstance(last_token_idx, (list, tuple)) else [last_token_idx]
        if (not self._prefill_queue and self._dflash is not None and not self._traced()
                and (all(get_padded_prefill_len(int(x) + 1) <= DRAFT_WINDOW for x in last)
                     or (SEL and TAP_DEFER and sum(get_padded_prefill_len(int(x) + 1) for x in last) <= SEL_WARM))):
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
        old = [i for i in range(len(specs)) if i not in sel or FEAT_CHECK]  # (prompts the slice taps record)
        self._sel_users = [(i, rows_of[i] if batched else 0, first) for i, first in sel.items()]
        self._sel_acc, self._sel_idx, self._sel_S = {i: {} for i in sel}, {}, S_tok
        self._sel_off = dict.fromkeys(self._tap_layers, 0)
        if batched:
            S = int(tokens.shape[-1])
            self._tap_users = [(i, rows_of[i], lo, L, S) for i, (_, L, lo) in enumerate(specs) if i in old]
            self._tap_pieces = {i: {} for i in range(len(specs))}
            tap = self._tap_multi
        else:
            _, L, lo = specs[0]
            self._tap_range, self._tap_rows = (lo, L), {}
            self._tap_off = dict.fromkeys(self._tap_layers, 0)
            tap = self._tap
        # (layer i's input is target layer i - 1's output)
        hooks = {
            i: (lambda t, rows_split=False, L=i - 1: self._tap_hook(tap if old else None, L, t, rows_split, batched))
            for i in self._dflash_hooks
        }
        for i, hook in hooks.items():
            model.layers[i].capture_input = hook
        t0 = time.perf_counter()
        try:
            out = super(GptOssDFlashForCausalLM, self).prefill_forward_single_user_text(
                tokens, page_table, user_id, last_token_idx, *args, **kwargs
            )
        finally:
            for i in hooks:
                model.layers[i].capture_input = None
        if PREFILL_LOG:
            t1 = time.perf_counter()
            ttnn.synchronize_device(r.mesh)
            t2 = time.perf_counter()
        t_feat = t_ctx = 0.0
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
            self._add_context(slot, L, lo, feats)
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
        R = DRAFT_WINDOW + int(self._dflash.draft.block_size)
        S_d, W = int(t.shape[-2]), int(t.shape[-1])
        if batched:  # (one call: device d holds positions d * S / TP onward of each prompt, stacked by prompt)
            off, S_l = 0, (self._sel_S // ndev if rows_split else self._sel_S)
        else:
            off, S_l = self._sel_off[L], S_d
            self._sel_off[L] = off + S_d * (ndev if rows_split else 1)
        for key, b, first in self._sel_users:
            ck = (key, off, rows_split, S_d)
            if ck not in self._sel_idx:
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

    def _sel_features(self, key):
        """[1, 1, R, len(layers) * hidden] BF16 of prompt `key`'s gathered window (SEL); None if a layer was missed."""
        acc = self._sel_acc.pop(key, {})
        if any(L not in acc for L in self._tap_layers):
            for x in acc.values():
                x.deallocate(True)
            return None
        parts = [acc[L] for L in self._tap_layers]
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
                pieces.extend(_gather_tap(t, ranges, a32, b32, rows_split, hidden,
                                          (lambda d, S_l=S_l: d * S_l) if rows_split else (lambda d: 0), row_off=base))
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
        r.draft.add_prompt_context(dev, user=self._spare if slot is None else self._phys[slot], n=L, start=lo)
        dev.deallocate(True)

    # -- decode / verify ---------------------------------------------------------------------------------------------
    def _note_step(self, kwargs, rows):
        remap = kwargs.get("slot_remap")
        if remap is not None:
            # row i now holds the state of slot remap[i]: the drafter caches and proposals follow
            remap = [int(x) for x in torch.as_tensor(remap).reshape(-1).tolist()][:USERS]
            if remap != list(range(len(remap))):
                self._phys = [self._phys[s] for s in remap] + self._phys[len(remap) :]
                self._props = [self._props[s] for s in remap] + self._props[len(remap) :]
                self._withheld = [self._withheld[s] for s in remap] + self._withheld[len(remap) :]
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
                f"per step, {s['prefills']} prefill calls {s['t_prefill']:.2f} s"
            )
            for key in ("t_decode", "t_propose", "t_wait", "t_gap", "t_prefill"):
                s[key] = 0.0
            s["prefills"] = 0
        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        live = [u for u in self._live_rows(start_pos, rows) if u < USERS]
        self._note_step(kwargs, rows)
        width = K + 1
        valid = num_valid.reshape(-1).tolist() if num_valid is not None else [0] * rows
        answers = {}
        need = {}
        for u in live:
            block = self._row(tokens, rows, u)
            pos = self._row(start_pos, rows, u)[0]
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
        if need:  # rows without a proposal (first step after prefill): a round with only them live
            self._bstats["bootstrap_rounds"] += 1
            answers.update(self._round(need))
        for p in answers.values():
            p.consumed = True
        # (no _prepare_sampling_state: every token comes from the rounds, the device sampler never runs after warmup,
        # and keeping its penalty history costs a host upload of every row's tokens per step)
        if spec_mode is None:
            out = torch.zeros(rows, dtype=torch.int32)
            for u, p in answers.items():
                out[u] = int(p.posterior[0])
        else:
            ids = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for u, p in answers.items():
                ids[u] = torch.tensor(p.posterior[:width], dtype=torch.int32)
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
            self._bstats["tokens"] += c
            n = min(k, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n < k:
                self._bstats["partial_rows"] += 1
            if n <= 0:
                self._props[u] = None
                continue
            round_rows[u], offer[u] = (anchor, pos), n
        ahead, self._ahead = self._ahead, None
        if not round_rows:
            self._ahead = ahead
            self._drop_ahead()
            self._t_last = time.perf_counter()
            self._bstats["t_propose"] += self._t_last - t0
            return DraftOutput(draft_token_ids=out, num_valid=valid)
        # rows whose (token, position) the round queued after the previous proposal guessed right take its result
        # (each row's result depends only on its own inputs); the others (a different commit, a new or re-prefilled
        # request) get a round of their own, with only them live
        keep = set()
        if ahead is not None and not self._stale:
            keep = {u for u, rp in round_rows.items() if ahead["rows"].get(u) == rp and u not in self._fresh}
        if keep:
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
            self._drop_ahead()
            props = self._round(round_rows)
        self._stale = False
        self._fresh.clear()
        for u, p in props.items():
            self._props[u] = p
            p.offered = offer[u]
            out[u, : offer[u]] = torch.tensor(p.drafts[: offer[u]], dtype=torch.int32)
            valid[u] = offer[u]
        self._queue_next(props, max_len)
        self._t_last = time.perf_counter()
        self._bstats["t_propose"] += self._t_last - t0
        return DraftOutput(draft_token_ids=out, num_valid=valid)

    def _gap(self, t):
        if self._t_last is not None:
            self._bstats["t_gap"] += t - self._t_last

    def _queue_next(self, props, max_len):
        """Queue the round after this one now, from each row's next (token, position) if the host accepts what the
        device's greedy walk accepts, so the device runs it while the host finishes this step. Skipped when a row's
        next anchor has no KV block yet."""
        nxt, alloc = {}, {}
        for u, p in props.items():
            # (a withheld row commits only the target's first argmax)
            tok, pos = (p.posterior[0], p.anchor_position + 1) if self._withheld[u] else p.device_next()
            n = min(K, self._allocated_drafts(u, pos), max_len - 1 - pos)
            if n <= 0:
                return
            nxt[u], alloc[u] = (tok, pos), n
        pending = self._launch(nxt)
        pending["alloc"] = alloc
        self._ahead = pending

    def release_request(self, slot):
        slot = int(slot)
        if 0 <= slot < USERS:
            self._props[slot] = None
