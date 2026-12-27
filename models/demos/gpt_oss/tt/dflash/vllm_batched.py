# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (tt/dflash/batched.py BatchedDFlashRunner, 32 users) served through vllm-tt-plugin's
speculative-decoding contract. Greedy rows are served from the rounds (the target's argmax); a step with any row the
rounds cannot answer (temperature > 0, penalties, logprobs, host sampling) runs the plain decode for every row, and
vLLM offers such a request no drafts.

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

import time

import torch
from loguru import logger

import ttnn
from models.ttt_compat.tt.generator_vllm import GptOssForCausalLM

from .vllm import DRAFT_WINDOW, GptOssDFlashForCausalLM, K, RetainedProposal, allocated_drafts

USERS = 32  # the runner's users per pass (8-row blocks, 256-row passes)
RING = 24  # each user's drafter cache: a ring of 24 blocks of 64 (the window's 1024 positions + a block)


class GptOssBatchedDFlashForCausalLM(GptOssDFlashForCausalLM):
    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        if int(max_num_seqs) != USERS:
            # the rounds verify on the batched dense-decode model, which only a batch-32 build has (fused_decode/config.py
            # dense_moe_decode_supported: the decode batch is --max-num-seqs); fewer requests run as padding rows
            return SpecReject(
                reason=f"gpt-oss batched DFlash requires --max-num-seqs {USERS} (it serves up to {USERS} sequences)",
                supported_k=(),
            )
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
        self._uploaded = (None, None)  # (target, drafter) page tables last copied to the device
        self._prefill_queue = None  # (slot, prompt length) per single-user prefill of the current prefill call
        # a round queued right after the previous one, from each row's expected next (token, position): dict(rows,
        # alloc, host, event); stale once the rows move (slot_remap) or a prefill runs
        self._ahead = None
        self._stale = False
        self._sampled = False  # the latest step had a row the rounds cannot answer: no proposals until one without
        self._bstats = dict(rounds=0, bootstrap_rounds=0, ahead_used=0, ahead_dropped=0, tokens=0, partial_rows=0,
                            steps=0, plain_steps=0, t_decode=0.0, t_propose=0.0, t_wait=0.0)  # fmt: skip

    # -- construction ------------------------------------------------------------------------------------------------
    def _build_dflash(self, kv_cache):
        from .batched import BatchedDFlashRunner, hold_prefill_l1

        model = self.model[0]
        args = self.model_args[0]
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        block_size = int(kv[0][0].shape[2])
        self._kv_block_size = block_size  # vLLM's KV block (page table entries), not the drafter's block
        # wide enough for a whole round anchored at the last position (max_seq_len - 1 + K): a row near the end offers
        # only the drafts before max_seq_len (propose_draft_tokens), and the round's rows past it read entries vLLM never
        # fills (0, its null block), where they write their K / V
        self._dflash_pt_width = -(-(int(args.max_seq_len) + K) // block_size)
        self._pt = torch.zeros(USERS, self._dflash_pt_width, dtype=torch.int32)
        # (block 0 is vLLM's null block: rows no request owns write their K / V there)
        r = BatchedDFlashRunner(self, model, self._pt.clone(), kv, users=USERS, window=DRAFT_WINDOW, ring=RING,
                                cache_users=USERS + 1)  # fmt: skip
        assert r.block == K + 1 and len(r.lanes) == 1, (r.block, len(r.lanes))
        self._dflash = r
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
        self._seed_round_inputs()
        for t in r._round_pass():
            t.deallocate(True)
        ttnn.synchronize_device(model.mesh_device)
        hold_prefill_l1(model)
        logger.info(
            f"gpt-oss batched DFlash: drafter loaded and compiled ({USERS} users, K={K}, window {DRAFT_WINDOW}, ring "
            f"{RING} blocks, page table width {self._dflash_pt_width})"
        )

    def _seed_round_inputs(self):
        """Every row a padding row (position 0, the null KV block, the spare drafter cache)."""
        self._upload_tables([None] * USERS)
        self._dflash._set_inputs([0] * USERS, [int(self._dflash.draft.mask_token_id)] * USERS)

    def warmup_model_decode(self, *args, enable_trace=True, **kwargs):
        out = GptOssForCausalLM.warmup_model_decode(self, *args, enable_trace=enable_trace, **kwargs)
        if enable_trace and self._dflash is not None:
            self._seed_round_inputs()
            self._dflash.capture_traces()
            logger.info("gpt-oss batched DFlash: round trace captured")
        return out

    # -- rounds ------------------------------------------------------------------------------------------------------
    def _upload_tables(self, live):
        """Device page tables for one round. live[u]: whether row u is live; a live row reads its target page table row
        and its slot's drafter cache, any other row the null block and the spare drafter cache."""
        r = self._dflash
        tgt = torch.zeros(USERS, self._dflash_pt_width, dtype=torch.int32)
        drf = r.draft.user_tables[[self._phys[u] if live[u] else self._spare for u in range(USERS)]].contiguous()
        for u in range(USERS):
            if live[u]:
                tgt[u] = self._pt[u]
        mesh = r.mesh
        for new, old, dst in ((tgt, self._uploaded[0], r.page_table), (drf, self._uploaded[1], r.draft.page_table)):
            if old is None or not torch.equal(new, old):
                host = ttnn.from_torch(new, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                ttnn.copy_host_to_device_tensor(host, dst)
        self._uploaded = (tgt, drf)

    def _launch(self, rows):
        """Queue one traced round and non-blocking reads of its ids. rows: {row: (anchor token, anchor position)} of
        the live rows (the inputs are written from the host: the round does not depend on the device's own next
        inputs, so any other round may run in between)."""
        r = self._dflash
        live = [u in rows for u in range(USERS)]
        mask = int(r.draft.mask_token_id)
        starts = [rows[u][1] if live[u] else 0 for u in range(USERS)]
        lasts = [rows[u][0] if live[u] else mask for u in range(USERS)]
        self._upload_tables(live)
        r._set_inputs(starts, lasts)
        self._bstats["rounds"] += 1
        if r.traces is not None:
            host, event = r._enqueue_round()
        else:  # (before the warmup's capture)
            host, event = [t.cpu() for t in r._round_pass()], None
        return dict(rows=dict(rows), host=host, event=event)

    def _collect(self, pending):
        """{row: RetainedProposal} of a launched round."""
        t = time.perf_counter()
        if pending["event"] is not None:
            ttnn.event_synchronize(pending["event"])
        self._bstats["t_wait"] += time.perf_counter() - t
        dr, post = (
            ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1).long().tolist() for h in pending["host"][:2]
        )
        U, rows = USERS, pending["rows"]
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
        accepted drafts (position + 1 ..) must land in real blocks; block 0 is vLLM's null block. -1: the anchor itself
        is unallocated."""
        return allocated_drafts(self._pt[row], self._kv_block_size, position)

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
        for s in slots:
            self._props[int(s)] = None
            self._withheld[int(s)] = False
        self._stale = True
        if self._dflash.traces is not None and mesh.num_program_cache_entries() != n0:
            self._drop_ahead()
            logger.warning("gpt-oss batched DFlash: the prefill compiled new programs; re-capturing the round trace")
            self._seed_round_inputs()
            self._dflash.capture_traces()
        return out

    def prefill_forward_single_user_text(self, tokens, page_table, user_id, last_token_idx, *args, **kwargs):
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
        # per prompt: (slot, prompt length, first position the drafter needs)
        specs = [(s, L, max(0, ((L - DRAFT_WINDOW - bs) // bs) * bs)) for s, L in reqs]
        if batched:
            S = int(tokens.shape[-1])
            self._tap_users = [(i, rows_of[i], lo, L, S) for i, (_, L, lo) in enumerate(specs)]
            self._tap_pieces = {i: {} for i in range(len(specs))}
            # (layer i's input is target layer i - 1's output)
            hooks = {
                i: (lambda t, rows_split=False, L=i - 1: self._tap_multi(L, t, rows_split)) for i in self._dflash_hooks
            }
        else:
            _, L, lo = specs[0]
            self._tap_range, self._tap_rows = (lo, L), {}
            self._tap_off = dict.fromkeys(self._tap_layers, 0)
            hooks = self._dflash_hooks
        for i, hook in hooks.items():
            model.layers[i].capture_input = hook
        try:
            out = super(GptOssDFlashForCausalLM, self).prefill_forward_single_user_text(
                tokens, page_table, user_id, last_token_idx, *args, **kwargs
            )
        finally:
            for i in hooks:
                model.layers[i].capture_input = None
        for i, (slot, L, lo) in enumerate(specs):
            if batched:
                self._tap_range, self._tap_rows = (lo, L), self._tap_pieces[i]
            self._add_context(slot, L, lo, self._tap_features())
        return out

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
            part = ttnn.slice(t, [0, 0, base + a32, 0], [1, 1, base + b32, t.shape[-1]])
            devs = ttnn.get_device_tensors(part)
            if rows_split:
                for d in ranges:
                    pieces.append((d * S_l + a32, ttnn.to_torch(devs[d]).float().reshape(b32 - a32, -1)))
            else:
                use = devs if t.shape[-1] != hidden else devs[:1]
                pieces.append((a32, torch.cat([ttnn.to_torch(dv).float().reshape(b32 - a32, -1) for dv in use], -1)))
            part.deallocate(True)

    def _add_context(self, slot, L, lo, feats):
        """The drafter's prompt context of the request at `slot` from its target features of positions [lo, L)."""
        r = self._dflash
        bs = int(r.draft.block_size)
        rows = -(-feats.shape[0] // bs) * bs
        f = torch.zeros(1, 1, rows, feats.shape[1])
        f[0, 0, : feats.shape[0]] = feats
        dev = ttnn.from_torch(f, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=r.mesh,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(r.mesh))  # fmt: skip
        r.draft.add_prompt_context(dev, user=self._phys[slot], n=L, start=lo)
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
        s["steps"] += 1
        if s["steps"] % 500 == 0:
            n = 500
            logger.info(
                f"gpt-oss batched DFlash: last {n} steps: decode {s['t_decode'] / n * 1e3:.2f} ms, propose "
                f"{s['t_propose'] / n * 1e3:.2f} ms (device wait {s['t_wait'] / n * 1e3:.2f}); rounds {s['rounds']} "
                f"(bootstrap {s['bootstrap_rounds']}, ahead used {s['ahead_used']}, dropped {s['ahead_dropped']}), "
                f"{s['tokens']} tokens committed via proposals, {s['partial_rows']} partial rows, {s['plain_steps']} plain "
                f"steps"
            )
            for key in ("t_decode", "t_propose", "t_wait"):
                s[key] = 0.0
        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        live = [u for u in self._live_rows(start_pos, rows) if u < USERS]
        self._note_step(kwargs, rows)
        sampling = kwargs.get("sampling_params")
        sampled = {u: why for u in live if (why := self._not_greedy(sampling, u, kwargs)) is not None}
        self._sampled = bool(sampled)
        if sampled:
            # vLLM sends a step with such a row as an ordinary decode (it offers that request no drafts, and drops the
            # other rows' drafts): the plain decode samples every row with its own parameters
            if spec_mode is not None:
                raise RuntimeError(f"gpt-oss batched DFlash: a verify with rows the rounds cannot answer: {sampled}")
            self._drop_ahead()
            self._props = [None] * USERS
            self._stale = True
            s["plain_steps"] += 1
            out = GptOssForCausalLM.decode_forward(self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs)
            s["t_decode"] += time.perf_counter() - t0
            return out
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
        unallocated = [u for u, (_, pos) in need.items() if self._allocated_drafts(u, pos) < 0]
        if unallocated:
            # a row's anchor has no KV block in this step's page table (vLLM allocates it before the step): a round
            # would write that row into the null block and answer from a history without it, so the plain decode
            # answers the step (dflash/vllm.py does the same when its row's anchor has no block)
            if any(int(valid[u]) > 0 for u in live if spec_mode is not None and u < len(valid)):
                raise RuntimeError(
                    f"gpt-oss batched DFlash: rows {unallocated} have no KV block at their anchor in a verify step "
                    "with drafts"
                )
            self._drop_ahead()
            self._props = [None] * USERS
            self._stale = True
            s["plain_steps"] += 1
            if spec_mode is None:
                out = GptOssForCausalLM.decode_forward(
                    self, *args, page_tables_per_layer=page_tables_per_layer, **kwargs
                )
            else:
                first = self._plain_first_column(args, kwargs, page_tables_per_layer, tokens, start_pos, rows)
                ids = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
                for u in live:
                    ids[u, 0] = int(first[u])
                out = VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)
            s["t_decode"] += time.perf_counter() - t0
            return out
        if need:  # rows without a proposal (first step after prefill): a round with only them live
            self._bstats["bootstrap_rounds"] += 1
            answers.update(self._round(need))
        for p in answers.values():
            p.consumed = True
        # the device sampler did not run: apply this step's commands (slot remap, parameter reloads, penalty-state
        # resets) so that it is current for the next plain decode
        self._prepare_sampling_state(kwargs, start_pos, rows)
        if spec_mode is None:
            out = torch.zeros(rows, dtype=torch.int32)
            for u, p in answers.items():
                out[u] = int(p.posterior[0])
        else:
            ids = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for u, p in answers.items():
                ids[u] = torch.tensor(p.posterior[:width], dtype=torch.int32)
            out = VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)
        s["t_decode"] += time.perf_counter() - t0
        return out

    # -- propose -----------------------------------------------------------------------------------------------------
    def propose_draft_tokens(self, num_drafts, committed, positions, counts, hidden=None):
        from vllm_tt_plugin.spec_decode import DraftOutput

        del hidden
        t0 = time.perf_counter()
        k = int(num_drafts)
        rows = int(committed.shape[0]) if committed.dim() > 1 else 1
        out = torch.zeros((rows, k), dtype=torch.int32)
        valid = torch.zeros(rows, dtype=torch.int32)
        max_len = int(self.model_args[0].max_seq_len)
        round_rows, offer = {}, {}
        if self._sampled:  # the next step is a plain decode (vLLM drafts for none of its rows): no round
            self._drop_ahead()
            self._bstats["t_propose"] += time.perf_counter() - t0
            return DraftOutput(draft_token_ids=out, num_valid=valid)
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
            self._bstats["t_propose"] += time.perf_counter() - t0
            return DraftOutput(draft_token_ids=out, num_valid=valid)
        if ahead is not None and not self._stale and ahead["rows"] == round_rows:
            # the round queued after the previous proposal has exactly this step's inputs
            props = self._collect(ahead)
            for u in offer:
                offer[u] = min(offer[u], ahead["alloc"][u])
            self._bstats["ahead_used"] += 1
        else:
            self._ahead = ahead
            self._drop_ahead()
            props = self._round(round_rows)
        self._stale = False
        for u, p in props.items():
            self._props[u] = p
            p.offered = offer[u]
            out[u, : offer[u]] = torch.tensor(p.drafts[: offer[u]], dtype=torch.int32)
            valid[u] = offer[u]
        self._queue_next(props, max_len)
        self._bstats["t_propose"] += time.perf_counter() - t0
        return DraftOutput(draft_token_ids=out, num_valid=valid)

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
        # the generator's per-slot state (the request's sampling seed); not the batch-1 class's session handling
        GptOssForCausalLM.release_request(self, slot)
