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
- decode_forward: every slot with start_pos >= 0 takes one step at its own position; -1 marks an empty slot. With
  enable_trace (vllm-tt-plugin's trace_mode "all" or "decode_only") the step replays a captured trace
  (tt/slot_trace.py): warmup_model_decode captures the one of short contexts, and a wider QSA width is captured the
  first time a context reaches it. The traces stay valid across requests; a prefill of a shape that never ran releases
  them (Qwen38FlashNextModel.ensure_warm) and the next step captures again.

The model keeps its own per-chip KV caches and GDN / PLE state, so the paged KV cache and page tables vLLM passes in
are accepted but unused, as in qwen36_vllm. The model owns its RoPE (text only, no M-RoPE deltas), up to the
positions of the served RoPE: 1,048,576 with the YaRN --hf-overrides of the serving spec (262,144 without them);
vLLM's hf_config (overrides applied) goes to the model args.

Serve on MESH_DEVICE="(8,4)" with the FABRIC_2D_TORUS_XY fabric, --data_parallel_size 8 and --max_num_seqs 1..4 (per
lane); a traced decode needs the trace region of slot_trace.TRACE_REGION_SIZE (override_tt_config trace_region_size,
the plugin's default of 50 MB is too small).
"""

import os

import torch
from loguru import logger

from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, PREFILL_CHUNK_TOKENS, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import DEFAULT_HF_MODEL, Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.rope import RopeConfig
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace

MESH_SHAPE = (8, 4)
LANES, MAX_PER_LANE = MESH_SHAPE  # one lane per mesh row, one slot per chip of the row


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


class Qwen38FlashNextForCausalLM:
    """vLLM-compatible wrapper for Qwen3.8-Flash-Next (text only), one request per chip."""

    # Lane DP (one lane per mesh row) and the model's own RoPE (text only: no M-RoPE deltas, so prefill returns
    # logits only and decode gets no deltas). Nothing else yet: no vLLM chunked prefill (the model chunks a prompt
    # itself, from position 0), no async decode or prefix caching (GDN state), host sampling.
    model_capabilities = {
        "supports_tt_lane_dp": True,
        "supports_chunked_prefill": False,
        "supports_async_decode": False,
        "supports_prefix_caching": False,
        "supports_sample_on_device": False,
        "supports_topk_logprobs": False,
        "supports_model_owned_rope_deltas": True,
        # prefill_forward takes occupied_slots (the slots other live requests hold) and uses the row split when none is.
        "accepts_prefill_occupied_slots": True,
    }

    def __init__(self, model, per_lane, **kwargs):
        # **kwargs: vLLM's protocol check wants an __init__ that takes vllm_config (see the shim below).
        self.model = model
        self.per_lane = per_lane
        self._decode_trace = None  # SlotDecodeTrace, from the traced warmup
        self.decode_mode = None  # "traced" or "op by op": how the last decode_forward ran (logged when it changes)
        # Row-split prefill (concurrency 1) for prompts longer than this; QWEN38_ROW_SPLIT=0 turns it off.
        self.split_min_tokens = int(os.environ.get("QWEN38_SPLIT_MIN_TOKENS", str(PREFILL_CHUNK_TOKENS)))
        self.row_split = os.environ.get("QWEN38_ROW_SPLIT", "1") != "0"

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len, max_num_seqs=None, **kwargs):
        """vLLM's paged KV pool (per lane) only has to cover the lane's requests; the model keeps its own state."""
        return int(max_model_len) * int(max_num_seqs or 1)

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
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
            mesh_device, args, args.checkpoint(), cache_dir=args.weight_cache_path(), slot_users=True
        )
        return cls(model, max_batch_size // tt_data_parallel)

    def _free_released_slots(self, occupied_slots):
        """Mark free every model slot vLLM no longer holds (occupied_slots: the slots other live requests hold). The
        model is not told when a request finishes, so its slot table would still show it live, and the row split
        refuses to run while another slot is live."""
        held = {self._chip_slot(s) for s in occupied_slots}
        table = self.model.slots
        for s in range(table.n_slots):
            if s not in held:
                table.free(s)

    def _chip_slot(self, slot):
        """vLLM's global slot (lane * per_lane + i) -> the model's slot of chip (lane, i)."""
        lane, i = divmod(int(slot), self.per_lane)
        return lane * self.model.cols + i

    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """The model holds its own KV / GDN / PLE state per chip; nothing to allocate."""
        return []

    def use_row_split(self, lengths, occupied_slots):
        """Whether a prefill of prompts of these lengths takes the row split: one new request, longer than
        split_min_tokens and within the split's padded length, and no other slot in use (occupied_slots: the vLLM
        slots other live requests hold; None: unknown, so no split)."""
        return (
            self.row_split
            and occupied_slots is not None
            and len(list(occupied_slots)) == 0
            and len(lengths) == 1
            and lengths[0] > self.split_min_tokens
            and self.model.split_fits(lengths[0])
        )

    def prefill_forward(
        self,
        tokens,
        page_table,
        kv_cache,
        prompt_lens,
        start_pos=None,
        empty_slots=None,
        occupied_slots=None,
        **kwargs,
    ):
        """New requests: tokens [k, T] (row i's first prompt_lens[i] tokens are its prompt), empty_slots their vLLM
        slots, occupied_slots the slots other live requests hold (None: not known) -> [k, 1, vocab] logits of each
        prompt's last token, in call order."""
        k = tokens.shape[0]
        if start_pos is not None and int(torch.as_tensor(start_pos).abs().sum()) != 0:
            raise ValueError("prefill must start at position 0: chunked prefill and prefix caching are not supported")
        slots = list(range(k)) if empty_slots is None else [int(s) for s in empty_slots]
        assert len(slots) == k, f"{k} prompts for {len(slots)} slots"
        lengths = [int(n) for n in prompt_lens] if prompt_lens is not None else [tokens.shape[1]] * k
        chip_slots = [self._chip_slot(s) for s in slots]
        prompts = {cs: tokens[i, : lengths[i]].to(torch.long) for i, cs in enumerate(chip_slots)}
        if occupied_slots is not None:
            self._free_released_slots(occupied_slots)
        if self.use_row_split(lengths, occupied_slots):
            (cs,) = chip_slots
            logits = {cs: self.model.prefill_slot_split(cs, prompts[cs])}
            how = "on all mesh rows (row split)"
        else:
            logits = self.model.prefill_slots(prompts)
            how = "into slots"
        logger.info(f"Prefilled {k} request(s) of {min(lengths)}..{max(lengths)} tokens {how} {slots}")
        return torch.stack([logits[cs] for cs in chip_slots])[:, None]

    def decode_forward(self, tokens, start_pos, page_table=None, kv_cache=None, enable_trace=False, **kwargs):
        """One step of every slot: tokens [N] or [N, 1], start_pos [N] (-1: empty slot), N = lanes x per_lane in
        vLLM's slot order -> [N, 1, vocab] logits in that order. enable_trace: replay the captured decode trace
        (op by op otherwise, for debugging)."""
        tokens = torch.as_tensor(tokens).reshape(-1)
        start_pos = torch.as_tensor(start_pos).reshape(-1)
        model, rows, cols = self.model, self.model.rows, self.model.cols
        grid_tokens = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        for slot in (start_pos >= 0).nonzero().flatten().tolist():
            r, c = divmod(self._chip_slot(slot), cols)
            position = int(model.slots.position[r, c])
            if position != int(start_pos[slot]):
                raise RuntimeError(f"vLLM slot {slot} at position {int(start_pos[slot])}, the model at {position}")
            grid_tokens[r, c] = int(tokens[slot])
            active[r, c] = True
        self._note_decode_mode(enable_trace)
        if enable_trace:
            if self._decode_trace is None:
                self._decode_trace = SlotDecodeTrace(model)
            logits = self._decode_trace.decode(grid_tokens, active)  # [rows, cols, vocab]
        else:
            logits = model.decode_slots(grid_tokens, active)
        out = torch.zeros(start_pos.shape[0], logits.shape[-1])
        for slot in range(start_pos.shape[0]):
            r, c = divmod(self._chip_slot(slot), cols)
            out[slot] = logits[r, c]
        return out[:, None]

    def _note_decode_mode(self, enable_trace):
        """Log how decode runs whenever that changes. enable_trace comes from vllm-tt-plugin (its trace_mode "all" or
        "decode_only"); a step without it after the traced warmup runs op by op, which is several times slower."""
        mode = "traced" if enable_trace else "op by op"
        if mode == self.decode_mode:
            return
        self.decode_mode = mode
        if enable_trace:
            logger.info("Qwen3.8-Flash-Next decode: replaying the captured decode trace")
        elif self._decode_trace is not None:
            logger.warning(
                "Qwen3.8-Flash-Next decode: running op by op (enable_trace=False) although a decode trace was captured"
            )
        else:
            logger.info("Qwen3.8-Flash-Next decode: running op by op (enable_trace=False)")

    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, **kwargs):
        """Compile prefill at every pass length (PREFILL_CHUNK .. the model's prefill_chunk) and decode once, with pad
        prompts in slot 0 (no tracing yet), then free it. A pass length first run while a decode trace exists would
        release the traces (Qwen38FlashNextModel.ensure_warm) and cost a capture in the middle of serving."""
        if enable_trace or getattr(self, "already_warmed_up_prefill", False):
            return
        self.already_warmed_up_prefill = True
        model = self.model
        # One prompt per pass length n (a prompt of n - PREFILL_CHUNK + 1 .. n tokens pads to a pass of n), as long as
        # the prompt fits (shorter than max_seq_len); never empty, since max_seq_len is at least PREFILL_CHUNK.
        longest = model.args.max_seq_len - 1
        lengths = [
            min(n, longest)
            for n in range(PREFILL_CHUNK, model.prefill_chunk + 1, PREFILL_CHUNK)
            if n - PREFILL_CHUNK < longest
        ]
        logger.info(f"Qwen3.8-Flash-Next warmup: prefill of {lengths} tokens and one decode step")
        for n in lengths[:-1]:
            model.prefill_slots({0: torch.zeros(n, dtype=torch.long)})
            model.slots.free(0)
        token = model.prefill_slots({0: torch.zeros(lengths[-1], dtype=torch.long)})[0].argmax()
        active = torch.zeros(self.model.rows, self.model.cols, dtype=torch.bool)
        active[0, 0] = True
        tokens = torch.zeros(self.model.rows, self.model.cols, dtype=torch.long)
        tokens[0, 0] = token
        self.model.decode_slots(tokens, active)
        self.model.slots.free(0)

    def warmup_model_decode(self, *args, enable_trace=False, **kwargs):
        """Decode is compiled by warmup_model_prefill; with enable_trace, capture the decode trace of short contexts
        (wider QSA widths are captured on first use)."""
        if not enable_trace:
            return
        if self._decode_trace is None:
            self._decode_trace = SlotDecodeTrace(self.model)
        logger.info("Qwen3.8-Flash-Next warmup: capturing the decode trace")
        self._decode_trace.warm_up()

    # vLLM ``VllmModelForTextGeneration`` protocol shim, as in gemma4's generator_vllm: vLLM has no upstream
    # qwen4_exp model, so its ``runner_type == "generate"`` check inspects this class and looks for these methods.
    # The TT runner only calls prefill_forward / decode_forward, so they are never invoked.
    def embed_input_ids(self, input_ids):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")

    def compute_logits(self, hidden_states, **kwargs):  # pragma: no cover - protocol shim
        raise NotImplementedError("Qwen38FlashNextForCausalLM is a TT bridge: use prefill_forward / decode_forward")
