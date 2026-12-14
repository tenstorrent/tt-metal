# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy batch-1 DFlash (tt/dflash/runner.py) served through vllm-tt-plugin's speculative-decoding contract.

Select it with
    TT_MODEL_CLASS_OVERRIDES="TTGptOssForCausalLM=models.demos.gpt_oss.tt.dflash.vllm:GptOssDFlashForCausalLM"
    --speculative-config '{"method": "custom_class", "model": "vllm_tt_plugin.model_owned_drafter",
                           "num_speculative_tokens": 7}'
    --max-num-seqs 1 --no-async-scheduling   additional_config tt.worker_l1_size = 1461120 - 48 KB
It runs with the release accuracy settings on (the QuietBox 2 default) or off: the DFlash verify pass reads both
layouts of the decode experts (tt/dflash/verify.py).

One round of the runner (draft, verify, context: one trace) answers one step of the contract:

1. prefill_forward runs the prompt eagerly with the drafter's target-layer taps on and writes the drafter's prompt
   context (the session is pending for that request).
2. The first decode step after it is an ordinary [B, 1] step. For one live greedy row with a pending session it
   bootstraps the round inputs from the step's token and position, replays one round, keeps the round's drafts and
   target argmaxes (RetainedProposal) and returns the first argmax as the step's token. Every other ordinary step
   is the plain decode.
3. propose_draft_tokens resynchronises the round inputs with the runner's commit when they differ (the device
   accepted more than the runner committed: the first step, a stop), refreshes the verify page table, replays one
   round and returns its 7 drafts: only those whose KV positions vLLM has allocated, none (and no round) when the
   anchor's block is not allocated yet; the next step then runs the round from its own token.
4. The next decode step is a [B, 8] verify of exactly those drafts (spec_mode "argmax_ids"): it is answered from the
   retained argmaxes without another forward pass. The runner's greedy accept walk then reproduces the device's.

Greedy only: the round's acceptance compares drafts with the target's argmax. Rows with temperature > 0, penalties,
logprobs or a grammar are served by the plain decode (narrow decode) and never draft.
"""

import os
from dataclasses import dataclass

import torch
from loguru import logger

import ttnn
from models.ttt_compat.tt.generator_vllm import GptOssForCausalLM

K = 7  # drafts per round: the drafter's block (8) minus the last committed token
DRAFT_WINDOW = int(os.environ.get("GPT_OSS_DFLASH_WINDOW", "1024"))  # the drafter's attention window (demo default)
WORKER_L1_SIZE = 1461120 - 48 * 1024  # dflash_demo.py: the fused DFlash programs need a larger kernel-config ring
FABRIC_PAYLOAD = 15232


def _fabric_router_config():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = FABRIC_PAYLOAD
    return cfg


def allocated_drafts(page_table_row, kv_block_size, position):
    """How many of the K drafts of a round anchored at `position` have a KV slot in `page_table_row` (vLLM's blocks of
    `kv_block_size` positions; entry 0 is the null block, an unallocated entry): the count of positions position + 1
    .. position + K before the first unallocated one; -1 when the anchor's own position has none."""
    n = -1
    for p in range(position, position + K + 1):
        b = p // kv_block_size
        if b >= page_table_row.numel() or int(page_table_row[b]) == 0:
            break
        n += 1
    return n


@dataclass
class RetainedProposal:
    """One replayed round, kept for the step that verifies its drafts."""

    anchor_token: int
    anchor_position: int
    drafts: list  # the round's K drafts (block[1:])
    posterior: list  # the target's argmax after each of the 1 + K block tokens
    consumed: bool = False

    def accepted(self):
        """Drafts the round accepted on device (the argmax merge's walk)."""
        k = 0
        while k < len(self.drafts) and self.drafts[k] == self.posterior[k]:
            k += 1
        return k

    def device_next(self):
        """(token, position) the round wrote as the next round's anchor."""
        k = self.accepted()
        return self.posterior[k], self.anchor_position + k + 1


# the prefill taps' rows stay on the device until the forward ends (one host read per tap after it, instead of a
# blocking read inside the forward per tapped layer: each stalled the device while the host caught up)
TAP_DEFER = os.environ.get("DFLASH_TAP_DEFER", "1") != "0"


class _TapSegment:
    """n tapped rows on the device: rows row0 .. row0 + n - 1 of the gathered tap g ([1, 1, R, hidden], the same on
    every device); read to the host only by the host path (resolve)."""

    def __init__(self, g, row0, n):
        self.g, self.row0, self.n, self.host = g, row0, n, None

    def resolve(self):
        if self.host is None:
            x = ttnn.to_torch(ttnn.get_device_tensors(self.g)[0]).float()
            self.host = x.reshape(-1, x.shape[-1])[self.row0 : self.row0 + self.n]
        return self.host

    def release(self):
        if self.g is not None and self.g.is_allocated():
            self.g.deallocate(True)
        self.g = None


def _gather_tap(t, ranges, a32, b32, rows_split, hidden, base, row_off=0):
    """Rows [a32, b32) of every device's part of t, gathered to every device; returns [(global position, segment)]
    of the rows within each device's range (x, y). rows_split: device d's local row j is global base(d) + j (the
    rows gathered along dim 2, device-major); else every device holds every row (base(0) + j), the hidden TP-sharded
    (gathered along dim 3) or whole. row_off: the rows' offset in t (a batched prefill's prompt)."""
    # (a slice of every row is t itself: never free it, the model still holds it)
    whole = (row_off + a32, row_off + b32) == (0, t.shape[2])
    part = t if whole else ttnn.slice(t, [0, 0, row_off + a32, 0], [1, 1, row_off + b32, t.shape[-1]],
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    m = b32 - a32
    if rows_split:
        g = ttnn.all_gather(part, dim=2, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        if not whole:
            part.deallocate(True)
        return [(base(d) + x, _TapSegment(g, d * m + x - a32, y - x)) for d, (x, y) in ranges.items()]
    if t.shape[-1] != hidden:
        g = ttnn.all_gather(part, dim=3, cluster_axis=1, num_links=1, topology=ttnn.Topology.Linear,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        if not whole:
            part.deallocate(True)
    else:
        g = ttnn.clone(t, memory_config=ttnn.DRAM_MEMORY_CONFIG) if whole else part
    (x, y) = next(iter(ranges.values()))
    return [(base(0) + x, _TapSegment(g, x - a32, y - x))]


class GptOssDFlashForCausalLM(GptOssForCausalLM):
    model_capabilities = {
        **GptOssForCausalLM.model_capabilities,
        # the plain decode's resident token / position go stale on every drafter-served step: reload them each step
        "supports_async_decode": False,
        "supports_async_spec_decode": False,
        "supports_spec_decode": True,
        "spec_requirements": ("device_propose",),
        "spec_hidden_handoff": ("on_device",),
        "output_tokens_per_step": 1,
        # verify outputs are host tensors; keep decode readback whole
        "supports_compact_host_logits": False,
        "supports_selective_host_readback": False,
        "fabric_config": {"router_config": _fabric_router_config()},
    }

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        if int(max_num_seqs) != 1:
            return SpecReject(reason="gpt-oss DFlash serves one sequence (--max-num-seqs 1)", supported_k=())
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
        self._dflash = None  # DFlashRunner, built with the KV cache
        self._dflash_hooks = {}  # layer index -> capture hook (installed only around a request's prefill)
        self._dflash_pt_width = 0
        self._pending = None  # (slot) of the request whose prompt context the drafter holds
        self._session = None  # slot of the request the round inputs belong to
        self._retained = None
        self._page_table = None  # the live row's page table, from the latest step
        self._uploaded_pt = None  # the page table row last copied into the verify pass
        self._ahead = None  # a round queued before its propose: (anchor, position, host result, event)
        self._stats = [0, 0]  # rounds, tokens committed through verify steps
        self._steps = {"ordinary": 0, "plain": 0, "verify": 0, "proposed": 0, "declined": 0}

    # -- construction ------------------------------------------------------------------------------------------------
    # the plugin calls allocate_kv_cache_per_layer when the model has it (gpt-oss: HybridAttentionForCausalLM)
    def allocate_kv_cache_per_layer(self, *args, **kwargs):
        kv_cache = super().allocate_kv_cache_per_layer(*args, **kwargs)
        self._build_dflash(kv_cache)
        return kv_cache

    def allocate_kv_cache(self, *args, **kwargs):
        kv_cache = super().allocate_kv_cache(*args, **kwargs)
        self._build_dflash(kv_cache)
        return kv_cache

    def _build_dflash(self, kv_cache):
        from .draft import DFlashDraft
        from .runner import DFlashRunner

        model = self.model[0]
        args = self.model_args[0]
        kv = kv_cache[0] if isinstance(kv_cache[0][0], list) else kv_cache
        block_size = int(kv[0][0].shape[2])
        self._kv_block_size = block_size  # vLLM's KV block (page table entries), not the drafter's block
        self._dflash_pt_width = -(-int(args.max_seq_len) // block_size)
        # a placeholder page table (block 0 is vLLM's null block); each request's row is copied in before its rounds
        page_table = torch.zeros(1, self._dflash_pt_width, dtype=torch.int32)
        draft = DFlashDraft(model.mesh_device, model, max_positions=int(args.max_seq_len))
        self._dflash = DFlashRunner(self, model, page_table, kv, draft)
        if DRAFT_WINDOW:
            self._dflash.set_draft_window(DRAFT_WINDOW)
        # the target-layer taps: off outside a request's prefill; during one they keep only the prompt's tail rows (the
        # drafter attends to its last DRAFT_WINDOW positions), not all of TargetCapture's [L, 5 * hidden] FP32 record
        for L in draft.target_layer_ids:
            self._dflash_hooks[L + 1] = lambda t, rows_split=False, L=L: self._tap(L, t, rows_split)
            model.layers[L + 1].capture_input = None
        self._tap_layers = list(draft.target_layer_ids)
        self._tap_range = (0, 0)
        self._tap_rows = {}
        # One eager pass now, before vLLM's warmup captures its prefill and decode traces: the passes allocate their
        # persistent buffers (program-cache buffers, lazily built tensors) on first use, and a buffer allocated after a
        # trace's capture can be overwritten when that trace replays (the plain decode serving a non-greedy request
        # corrupted the drafter's state when the first pass ran after the decode trace's capture).
        from .runner import PROMPT_CHUNK

        bs = int(draft.block_size)
        for rows in range(bs, PROMPT_CHUNK + 1, bs):  # every chunk shape a prompt's context can use
            draft.add_prompt_context(torch.zeros(rows, draft.ctx_in), chunk=PROMPT_CHUNK, start=0)
        self._seed_round_inputs()
        self._dflash.compile()
        ttnn.synchronize_device(model.mesh_device)
        logger.info(
            f"gpt-oss DFlash: drafter loaded and compiled (K={K}, window {DRAFT_WINDOW}, page table width "
            f"{self._dflash_pt_width})"
        )

    def _tap(self, L, t, rows_split=False):
        """Record target layer L's output rows within self._tap_range (global prompt positions) on the host. The rows
        are sliced on the mesh tensor (one local range for every device: the union of the devices' ranges, tile
        aligned), and only the devices holding tail rows are read back."""
        lo, hi = self._tap_range
        off = self._tap_off[L]
        hidden = self._dflash.capture.hidden
        pieces = self._tap_rows.setdefault(L, [])
        ndev = len(ttnn.get_device_tensors(t))
        S_d = t.shape[-2]  # rows per device
        if rows_split:  # sequence-parallel prefill: device d holds rows off + d * S_d onward, the whole hidden
            ranges = {d: (max(lo - off - d * S_d, 0), min(hi - off - d * S_d, S_d)) for d in range(ndev)}
            self._tap_off[L] = off + S_d * ndev
        else:  # every device holds every row (the hidden split over the devices when it is TP-sharded)
            ranges = dict.fromkeys(range(ndev), (max(lo - off, 0), min(hi - off, S_d)))
            self._tap_off[L] = off + S_d
        ranges = {d: r for d, r in ranges.items() if r[0] < r[1]}
        if not ranges:
            return
        a32 = (min(a for a, _ in ranges.values()) // 32) * 32
        b32 = min(-(-max(b for _, b in ranges.values()) // 32) * 32, S_d)
        if TAP_DEFER:  # (gathered on the device now; the features are built there after the forward)
            pieces.extend(_gather_tap(t, ranges, a32, b32, rows_split, hidden, lambda d: off + d * S_d))
            return
        part = t if (a32, b32) == (0, S_d) else ttnn.slice(t, [0, 0, a32, 0], [1, 1, b32, t.shape[-1]])
        devs = ttnn.get_device_tensors(part)
        if rows_split:
            for d in ranges:
                pieces.append((off + d * S_d + a32, ttnn.to_torch(devs[d]).float().reshape(b32 - a32, -1)))
        else:
            use = devs if t.shape[-1] != hidden else devs[:1]
            x = torch.cat([ttnn.to_torch(dv).float().reshape(b32 - a32, -1) for dv in use], dim=-1)
            pieces.append((off + a32, x))
        if part is not t:
            part.deallocate(True)

    def _tap_features(self):
        """[hi - lo, len(layers) * hidden] for prompt positions [lo, hi), from the recorded pieces; clears them."""
        lo, hi = self._tap_range
        hidden = self._dflash.capture.hidden
        out = []
        for L in self._tap_layers:
            f = torch.zeros(hi - lo, hidden)
            for g0, x in self._tap_rows.get(L, []):
                x = x.resolve() if isinstance(x, _TapSegment) else x
                a, b = max(g0, lo), min(g0 + x.shape[0], hi)
                if a < b:
                    f[a - lo : b - lo] = x[a - g0 : b - g0, :hidden]
            out.append(f)
        self._release_taps()
        return torch.cat(out, dim=-1)

    def _release_taps(self):
        for pieces in self._tap_rows.values():
            for _, x in pieces:
                if isinstance(x, _TapSegment):
                    x.release()
        self._tap_rows = {}

    def _tap_features_device(self, block, keep=False):
        """The tapped features of prompt positions [lo, hi) built on the device: [1, 1, R, len(layers) * hidden] BF16
        replicated, R = hi - lo rounded up to `block` (zero rows after hi), from the gathered segments (TAP_DEFER).
        None when a layer's segments do not cover [lo, hi) (the host path then fills the gaps with zeros). keep: leave
        the segments for a later _tap_features (the check)."""
        lo, hi = self._tap_range
        hidden = self._dflash.capture.hidden
        per_layer, made = [], []
        rm = {}
        for L in self._tap_layers:
            segs = sorted((g0, x) for g0, x in self._tap_rows.get(L, []) if isinstance(x, _TapSegment))
            parts, at = [], lo
            for g0, x in segs:
                a, b = max(g0, at), min(g0 + x.n, hi)
                if a >= b:
                    continue
                if a != at:
                    break
                if id(x.g) not in rm:
                    rm[id(x.g)] = ttnn.to_layout(x.g, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    made.append(rm[id(x.g)])
                r0 = x.row0 + a - g0
                parts.append(ttnn.slice(rm[id(x.g)], [0, 0, r0, 0], [1, 1, r0 + b - a, hidden]))
                made.append(parts[-1])
                at = b
            if at != hi:
                for t in made:
                    t.deallocate(True)
                return None
            per_layer.append(parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2))
            if len(parts) > 1:
                made.append(per_layer[-1])
        f = per_layer[0] if len(per_layer) == 1 else ttnn.concat(per_layer, dim=-1)
        rows = -(-(hi - lo) // block) * block
        if rows != hi - lo:
            f = ttnn.pad(f, [(0, 0), (0, 0), (0, rows - (hi - lo)), (0, 0)], value=0.0)
        out = ttnn.typecast(ttnn.to_layout(f, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG), ttnn.bfloat16)
        for t in made:
            if t.is_allocated():
                t.deallocate(True)
        if not keep:
            self._release_taps()
        return out

    def _seed_round_inputs(self):
        """Valid round inputs (anchor at position 0) for the passes before any request: the inputs start at position -1,
        and the verify and draft kernels turn a -1 position into an invalid address (the demo captures after a real
        prefill). The verify page table is all block 0, vLLM's null block. Every request reseeds them."""
        self._dflash.draft.set_draft_inputs(int(self._dflash.draft.mask_token_id), 0)
        self._dflash.verify.set_positions(0)

    def _recapture_round_trace(self, feats, lo):
        """Re-capture the round trace after a prompt that compiled new programs. The capture runs real rounds (its
        compile pass) at position 0: the verify page table is pointed at vLLM's null block for them, so the target K / V
        they write lands there and not in the previous request's blocks (which the new prompt may have been given), and
        the drafter context they write over the prompt's first positions is rewritten from the prompt's features."""
        self._upload_verify_page_table(torch.zeros(self._dflash_pt_width, dtype=torch.int32))
        self._seed_round_inputs()
        self._dflash.capture_traces()
        from .runner import PROMPT_CHUNK

        self._dflash.draft.add_prompt_context(feats, chunk=PROMPT_CHUNK, start=lo)

    def warmup_model_decode(self, *args, enable_trace=True, **kwargs):
        out = super().warmup_model_decode(*args, enable_trace=enable_trace, **kwargs)
        if enable_trace and self._dflash is not None:
            # last warmup step: every program is compiled, so the round trace is laid out around their buffers
            self._seed_round_inputs()
            self._dflash.capture_traces()
            logger.info("gpt-oss DFlash: round trace captured")
        return out

    # -- helpers -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _inputs(args, kwargs):
        tokens = kwargs.get("tokens", args[0] if args else None)
        start_pos = kwargs.get("start_pos", args[1] if len(args) > 1 else None)
        return tokens, start_pos

    @staticmethod
    def _rows(tokens):
        return int(tokens.shape[0]) if tokens.dim() > 1 else int(tokens.numel())

    @staticmethod
    def _live_rows(positions, rows):
        if positions is None:
            return list(range(rows))
        first = positions.reshape(rows, -1)[:, 0]
        return [int(r) for r in torch.nonzero(first >= 0).reshape(-1).tolist()]

    @staticmethod
    def _row(values, rows, row):
        return [int(x) for x in torch.as_tensor(values).reshape(rows, -1)[row].tolist()]

    @staticmethod
    def _slot(row, kwargs):
        slots = kwargs.get("slot_remap")
        return row if slots is None else row  # max_num_seqs 1: the one row is the one slot

    @staticmethod
    def _value(field, row, neutral):
        if field is None:
            return neutral
        if isinstance(field, (list, tuple)):
            return field[row] if row < len(field) and field[row] is not None else neutral
        if isinstance(field, torch.Tensor):
            f = field.reshape(-1)
            return f[row].item() if f.numel() > row else (f[0].item() if f.numel() else neutral)
        return field

    @classmethod
    def _not_greedy(cls, sampling, row, kwargs):
        """Why target argmax ids cannot answer this row (None: they can): temperature 0, no penalty, no logprobs, no
        grammar."""
        if sampling is None:
            return "host-sampled step (no device sampling parameters)"
        if kwargs.get("grammar_bitmask") is not None:
            return "grammar bitmask"
        if bool(cls._value(getattr(sampling, "enable_log_probs", None), row, False)):
            return "logprobs requested"
        for name, neutral in (
            ("temperature", 0.0),
            ("presence_penalty", 0.0),
            ("frequency_penalty", 0.0),
            ("repetition_penalty", 1.0),
        ):
            v = float(cls._value(getattr(sampling, name, None), row, neutral))
            if v != neutral:
                return f"{name}={v}"
        return None

    def _prepare_sampling_state(self, kwargs, start_pos, rows):
        """The device sampler did not run on a drafter-served step: apply its commands once (Gemma4 DFlash)."""
        sampling = kwargs.get("sampling_params")
        if sampling is None:
            self._apply_sampling_slot_remap(kwargs.get("slot_remap"))
            return
        positions = (
            torch.chunk(start_pos.reshape(rows, -1)[:, 0], self.data_parallel, 0) if start_pos is not None else None
        )
        self._prepare_decode_sampling_state(
            sampling,
            start_pos=positions,
            prompt_tokens=kwargs.get("prompt_tokens"),
            output_tokens=kwargs.get("output_tokens"),
            slot_remap=kwargs.get("slot_remap"),
            reload_inputs=kwargs["reload_inputs"],
            reload_sampling_params=kwargs["reload_sampling_params"],
            reset_sampling_state=kwargs["reset_sampling_state"],
        )

    def _note_page_table(self, kwargs, row=0):
        pt = kwargs.get("page_table")
        if pt is not None:
            self._page_table = pt[row].reshape(-1).clone()

    def _pt_row(self):
        row = torch.zeros(self._dflash_pt_width, dtype=torch.int32)
        if self._page_table is not None:
            n = min(self._dflash_pt_width, self._page_table.numel())
            row[:n] = self._page_table[:n].int()
        return row

    def _allocated_drafts(self, position):
        """How many of a round's drafts at `position` have a KV slot in the page table: the round writes the K / V rows
        of the anchor (position) and its K drafts (position + 1 ..). Block 0 is vLLM's null block (an unallocated
        entry), so a row there would be lost. -1: the anchor itself has no slot."""
        return allocated_drafts(self._pt_row(), self._kv_block_size, position)

    def _refresh_verify_page_table(self):
        if self._page_table is None:
            return
        self._upload_verify_page_table(self._pt_row())

    def _upload_verify_page_table(self, row):
        """Copy `row` into every row of the verify pass's page table (skipped when it is already there)."""
        v = self._dflash.verify
        if self._uploaded_pt is not None and torch.equal(row, self._uploaded_pt):
            return
        self._uploaded_pt = row
        host = ttnn.from_torch(
            row.reshape(1, -1).repeat(v.M, 1),
            dtype=ttnn.int32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(v.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, v.page_table)

    def _drop_ahead(self):
        """Wait for and discard a round queued ahead (its K / V rows sit past the commit and are rewritten later)."""
        if self._ahead is not None:
            ttnn.synchronize_device(self._dflash.model.mesh_device)
            self._ahead = None

    def _end_session(self, reason):
        self._drop_ahead()
        if self._session is not None or self._pending is not None:
            logger.info(f"gpt-oss DFlash: session ends ({reason})")
        self._session = self._pending = self._retained = None

    def _enqueue(self, anchor, position, resync):
        """Queue one round from (anchor, position) and a non-blocking read of its result. The caller checks the anchor's
        KV slot (_allocated_drafts >= 0) and offers only the drafts that have one: the round's K / V rows past the
        page table's allocated blocks go to the null block, and are rewritten by a later round before any step
        reads them."""
        r = self._dflash
        if self._allocated_drafts(int(position)) < 0:
            raise RuntimeError(f"gpt-oss DFlash: a round at {position}, whose anchor has no KV block")
        if resync:
            r.draft.set_draft_inputs(int(anchor), int(position))
            r.verify.set_positions(int(position))
        self._refresh_verify_page_table()
        mesh = r.model.mesh_device
        if r.round_trace is not None:
            ttnn.execute_trace(mesh, r.round_trace, cq_id=0, blocking=False)
        else:
            r.fused.forward()
            r.verify.forward()
            r.fused.context()
        host = r.verify.result.cpu(blocking=False)
        return (int(anchor), int(position), host, ttnn.record_event(mesh, 0))

    def _collect(self, queued):
        anchor, position, host, event = queued
        ttnn.event_synchronize(event)
        res = ttnn.to_torch(ttnn.get_device_tensors(host)[0]).reshape(-1).long().tolist()
        M = self._dflash.verify.M
        block, post = res[:M], res[M:]
        assert block[0] == anchor, f"DFlash round anchor {block[0]} != {anchor}"
        self._stats[0] += 1
        return RetainedProposal(anchor, position, list(block[1 : K + 1]), list(post[: K + 1]))

    def _replay(self, anchor, position, resync):
        """One round from (anchor, position), synchronously; returns the RetainedProposal."""
        self._drop_ahead()
        return self._collect(self._enqueue(anchor, position, resync))

    def _queue_next(self):
        """Queue the round after the retained one now, so the device runs it while the host finishes this step: the
        round's acceptance already wrote its inputs on device, and the greedy runner commits exactly that acceptance.
        Skipped when the round would reach a KV block vLLM has not allocated yet, or max_seq_len."""
        anchor, position = self._retained.device_next()
        if (
            self._ahead is None
            and position + K < int(self.model_args[0].max_seq_len)
            and self._allocated_drafts(position) == K
        ):
            self._ahead = self._enqueue(anchor, position, resync=False)

    # -- prefill -----------------------------------------------------------------------------------------------------
    def prefill_forward(self, *args, page_tables_per_layer=None, **kwargs):
        if self._dflash is None:
            return super().prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        tokens = kwargs.get("tokens", args[0] if args else None)
        prompt_lens = kwargs.get("prompt_lens")
        start_pos = kwargs.get("start_pos")
        slots = kwargs.get("empty_slots")
        one = tokens is not None and tokens.shape[0] == 1 and prompt_lens is not None and len(prompt_lens) == 1
        cached = start_pos is not None and any(int(s) for s in start_pos)
        self._end_session("new prefill")  # (drops a round queued ahead)
        if not one or cached:
            return super().prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        mesh = self._dflash.model.mesh_device
        n0 = mesh.num_program_cache_entries()
        model = self._dflash.model
        L = int(prompt_lens[0])
        bs = int(self._dflash.draft.block_size)
        lo = max(0, ((L - DRAFT_WINDOW - bs) // bs) * bs) if DRAFT_WINDOW else 0
        self._tap_range, self._tap_rows = (lo, L), {}
        self._tap_off = dict.fromkeys(self._tap_layers, 0)
        for i, hook in self._dflash_hooks.items():
            model.layers[i].capture_input = hook
        try:
            kwargs["enable_trace"] = False  # the taps are Python hooks: a replayed trace would not call them
            out = super().prefill_forward(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        finally:
            for i in self._dflash_hooks:
                model.layers[i].capture_input = None
        from .runner import PROMPT_CHUNK

        feats = self._tap_features()
        self._dflash.draft.add_prompt_context(feats, chunk=PROMPT_CHUNK, start=lo)
        if self._dflash.round_trace is not None and mesh.num_program_cache_entries() != n0:
            # new programs' persistent buffers can sit where the round trace's intermediates were
            logger.warning(f"gpt-oss DFlash: prompt length {L} compiled new programs; re-capturing the round trace")
            self._recapture_round_trace(feats, lo)
        self._note_page_table(kwargs)
        self._pending = int(slots[0]) if slots is not None else 0
        return out

    # -- decode / verify ---------------------------------------------------------------------------------------------
    def decode_forward(self, *args, page_tables_per_layer=None, **kwargs):
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid = kwargs.pop("num_valid_drafts", None)
        kwargs.pop("accepted_counts", None)
        kwargs.pop("draft_token_ids", None)
        if self._dflash is None:
            return super().decode_forward(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)
        tokens, start_pos = self._inputs(args, kwargs)
        rows = self._rows(tokens)
        live = self._live_rows(start_pos, rows)
        self._steps["verify" if spec_mode is not None else "ordinary"] += 1
        if spec_mode is None:
            return self._ordinary_step(args, kwargs, page_tables_per_layer, tokens, start_pos, rows, live)
        return self._verify_step(args, kwargs, page_tables_per_layer, tokens, start_pos, rows, live, num_valid)

    def _plain(self, args, kwargs, page_tables_per_layer):
        self._steps["plain"] += 1
        return super().decode_forward(*args, page_tables_per_layer=page_tables_per_layer, **kwargs)

    def _plain_first_column(self, args, kwargs, page_tables_per_layer, tokens, start_pos, rows):
        """The plain decode of a verify step's first column (each row's committed token at its position), as an ordinary
        step's inputs: tokens [rows, 1], start_pos [rows]. Returns its [rows] token ids."""
        first_tokens = torch.as_tensor(tokens).reshape(rows, -1)[:, :1].contiguous()
        first_pos = torch.as_tensor(start_pos).reshape(rows, -1)[:, 0].contiguous()
        args = list(args)
        kwargs = dict(kwargs)
        for i, (name, value) in enumerate((("tokens", first_tokens), ("start_pos", first_pos))):
            if name in kwargs or len(args) <= i:
                kwargs[name] = value
            else:
                args[i] = value
        return self._plain(tuple(args), kwargs, page_tables_per_layer).reshape(-1)

    def _ordinary_step(self, args, kwargs, page_tables_per_layer, tokens, start_pos, rows, live):
        if len(live) != 1:
            self._end_session("several live rows")
            return self._plain(args, kwargs, page_tables_per_layer)
        row = live[0]
        why = self._not_greedy(kwargs.get("sampling_params"), row, kwargs)
        if why is not None:
            self._end_session(f"not a greedy row: {why}")
            return self._plain(args, kwargs, page_tables_per_layer)
        anchor = self._row(tokens, rows, row)[0]
        position = self._row(start_pos, rows, row)[0]
        self._note_page_table(kwargs, row)
        token = self._step_token(anchor, position, row)
        if token is None:
            return self._plain(args, kwargs, page_tables_per_layer)
        self._prepare_sampling_state(kwargs, start_pos, rows)
        out = torch.zeros(rows, dtype=torch.int32)
        out[row] = int(token)
        return out

    def _step_token(self, anchor, position, row):
        """The target's next token after (anchor, position) for a step that verifies no drafts, from the retained round
        or a new one; None (end the session or keep it, and serve the step with the plain decode) when there is none."""
        ret = self._retained
        if self._session is not None and ret is not None and not ret.consumed:
            if ret.anchor_token == anchor and ret.anchor_position == position:
                # the scheduler sent no drafts for this proposal: its first argmax is still the answer
                ret.consumed = True
                return ret.posterior[0]
            self._end_session("retained proposal does not match the step")
            return None
        if self._pending is not None and row == 0:
            # bootstrap: the round's block starts at this step's token (the prefill's output)
            self._session, self._pending = self._pending, None
        elif self._session is None:
            self._end_session("no session for this row")
            return None
        # (bootstrap, or the last proposal offered no drafts): one round from this step's token
        if position + K >= int(self.model_args[0].max_seq_len) or self._allocated_drafts(position) < 0:
            self._retained = None  # the next proposal resyncs the round inputs
            return None
        self._retained = self._replay(anchor, position, resync=True)
        self._retained.consumed = True
        return self._retained.posterior[0]

    def _verify_step(self, args, kwargs, page_tables_per_layer, tokens, start_pos, rows, live, num_valid):
        from vllm_tt_plugin.spec_decode import PLACEHOLDER_TOKEN_ID, VerifyOutput

        width = K + 1
        valid = num_valid.reshape(-1).tolist() if num_valid is not None else [0] * rows
        if len(live) != 1:
            raise RuntimeError(f"gpt-oss DFlash: verify with live rows {live} (one expected)")
        row = live[0]
        n = int(valid[row]) if row < len(valid) else 0
        block = self._row(tokens, rows, row)
        pos = self._row(start_pos, rows, row)[0]
        self._note_page_table(kwargs, row)
        if n == 0:
            # a verify without drafts (it resolves the previous step's multi-token commit): one token, column 0
            token = self._step_token(block[0], pos, row)
            ids = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            if token is None:
                # no round answers it (e.g. the session ended because a round would pass max_seq_len): the plain decode
                # of column 0 (it also runs the device sampler, so the sampling state is current)
                ids[row, 0] = int(
                    self._plain_first_column(args, kwargs, page_tables_per_layer, tokens, start_pos, rows)[row]
                )
                return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)
            ids[row, 0] = int(token)
            self._prepare_sampling_state(kwargs, start_pos, rows)
            return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)
        ret = self._retained
        if (
            ret is None
            or ret.consumed
            or block[0] != ret.anchor_token
            or pos != ret.anchor_position
            or block[1 : 1 + n] != ret.drafts[:n]
        ):
            raise RuntimeError(
                "gpt-oss DFlash: the verify block does not match the retained proposal "
                f"(block {block[: 1 + n]} at {pos}, retained {None if ret is None else (ret.anchor_token, ret.anchor_position, ret.drafts)})"
            )
        ret.consumed = True
        ids = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        ids[row, :width] = torch.tensor(ret.posterior[:width], dtype=torch.int32)
        self._prepare_sampling_state(kwargs, start_pos, rows)
        return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids, hidden=None)

    # -- propose -----------------------------------------------------------------------------------------------------
    def propose_draft_tokens(self, num_drafts, committed, positions, counts, hidden=None):
        from vllm_tt_plugin.spec_decode import DraftOutput

        del hidden
        k = int(num_drafts)
        rows = int(committed.shape[0]) if committed.dim() > 1 else 1
        live = self._live_rows(positions, rows)
        out = torch.zeros((rows, k), dtype=torch.int32)
        valid = torch.zeros(rows, dtype=torch.int32)
        if self._session is None or len(live) != 1 or (self._retained is not None and not self._retained.consumed):
            if self._session is not None and len(live) != 1:
                self._end_session("several live rows at proposal")
            self._steps["declined"] += 1
            if self._session is not None:
                logger.debug(f"gpt-oss DFlash: no drafts (live {live}, retained {self._retained})")
            return DraftOutput(draft_token_ids=out, num_valid=valid)
        row = live[0]
        block = self._row(committed, rows, row)
        c = max(1, min(int(counts.reshape(-1)[row]) if counts is not None else 1, len(block)))
        anchor = block[c - 1]
        position = self._row(positions, rows, row)[c - 1]
        self._stats[1] += c
        if position + K >= int(self.model_args[0].max_seq_len):
            self._end_session("the next round would pass max_seq_len")
            return DraftOutput(draft_token_ids=out, num_valid=valid)
        offer = min(k, self._allocated_drafts(position))
        if offer <= 0:
            # vLLM has not allocated the KV block of the anchor (or of the first draft) yet: no round; the next step
            # runs one from its own token (_step_token)
            self._drop_ahead()
            self._retained = None
            self._steps["declined"] += 1
            return DraftOutput(draft_token_ids=out, num_valid=valid)
        ahead, self._ahead = self._ahead, None
        if ahead is not None and ahead[:2] == (anchor, position):
            self._retained = self._collect(ahead)  # queued during the previous step
        else:
            if ahead is not None:
                self._ahead = ahead  # dropped by _replay: it ran, so its acceptance moved the inputs a round further
            resync = ahead is not None or self._retained is None or self._retained.device_next() != (anchor, position)
            self._retained = self._replay(anchor, position, resync=resync)
        self._queue_next()
        drafts = self._retained.drafts[:offer]
        out[row, : len(drafts)] = torch.tensor(drafts, dtype=torch.int32)
        valid[row] = len(drafts)
        self._steps["proposed"] += 1
        return DraftOutput(draft_token_ids=out, num_valid=valid)

    def release_request(self, slot):
        if slot in (self._session, self._pending):
            rounds, toks = self._stats
            if rounds:
                logger.info(
                    f"gpt-oss DFlash: request done, {rounds} rounds, {toks / rounds:.2f} tokens per round, steps {self._steps}"
                )
            self._stats = [0, 0]
            self._steps = dict.fromkeys(self._steps, 0)
            self._end_session("request released")
        super().release_request(slot)  # the generator's per-slot state (the request's sampling seed)
