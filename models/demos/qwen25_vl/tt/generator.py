# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import collections
import math

import torch
from loguru import logger

import ttnn
from models.common.model_capabilities import ModelCapabilitiesMixin
from models.common.warmup import WarmupForwardMixin
from models.demos.qwen25_vl.tt.common import (
    get_block_size,
    get_max_prefill_chunk_size,
    get_padded_prefill_len,
    num_blocks_in_seq,
)
from models.tt_transformers.tt.common import copy_host_to_device
from models.tt_transformers.tt.generator import MAX_BATCHED_PREFILL_SEQ_LEN
from models.tt_transformers.tt.generator import Generator as TTTGenerator


def _power_of_two_prefill_chunks(group_size: int, max_chunk_size: int) -> list[int]:
    """Split prefill into warmed power-of-two batch shapes."""
    chunks: list[int] = []
    remaining = group_size
    max_chunk_size = max(1, max_chunk_size)
    while remaining > 0:
        chunk = min(remaining, max_chunk_size)
        chunk = 1 << (chunk.bit_length() - 1)
        chunks.append(chunk)
        remaining -= chunk
    return chunks


class Generator(ModelCapabilitiesMixin, WarmupForwardMixin):
    def __init__(self, model, model_args, mesh_device, processor=None, tokenizer=None):
        """
        Creating a Qwen2_5_Vision wrapper requires only a mesh_device and model_args.
        With model_args you have the checkpoint location, can specify max batch size
        and max seqlen, and other model specific parameters.

        Supports data parallelism: pass lists of models/model_args for DP > 1.
        """
        if not isinstance(model, list):
            model = [model]
        if not isinstance(model_args, list):
            model_args = [model_args]
        self._ttt_generator = TTTGenerator(model, model_args, mesh_device, processor=processor, tokenizer=tokenizer)

        # Trace infrastructure for prefill
        # Keyed by "{padded_len}_{model_id}" (e.g., "4096_0")
        self.trace_id_prefill = collections.defaultdict(lambda: None)
        # Persistent buffers allocated after a trace is recorded may overlap that trace's scratch
        # addresses (see tt_transformers Generator), so prefill traces are only captured while no
        # decode trace exists (warmup, or the first prompts of a demo); later lengths run eagerly.
        self._prefill_trace_capture_frozen = False
        self.trace_inputs_prefill = {}
        self.trace_output_prefill = {}
        self.trace_mesh_prefill = {}

    @property
    def data_parallel(self):
        return self._ttt_generator.data_parallel

    @property
    def model(self):
        return self._ttt_generator.model[0]

    @property
    def model_args(self):
        return self._ttt_generator.model_args[0]

    @property
    def mesh_device(self):
        return self._ttt_generator.mesh_device

    @property
    def tokenizer(self):
        return self._ttt_generator.tokenizer

    @property
    def processor(self):
        return self._ttt_generator.processor

    def _get_model_mesh_device(self, model_id=0):
        """Get the mesh device for a specific model instance (submesh for DP>1)."""
        return self._ttt_generator.model[model_id].mesh_device

    def _capture_trace_prefill(self, tokens_embd, rot_mats_user, page_table_user, kv_cache, model_id=0):
        """Capture a prefill trace for a given sequence length on a specific model's submesh."""
        model_inst = self._ttt_generator.model[model_id]
        model_mesh = model_inst.mesh_device

        host_inputs = model_inst.prepare_prefill_inputs_trace(
            tokens_embd, rot_mats=rot_mats_user, page_table=page_table_user
        )

        device_inputs = copy_host_to_device(host_inputs, mesh_device=model_mesh)
        device_tokens, device_cos, device_sin, device_page_table = device_inputs

        work_tokens = ttnn.to_memory_config(device_tokens, ttnn.DRAM_MEMORY_CONFIG)
        work_cos = ttnn.to_memory_config(device_cos, ttnn.DRAM_MEMORY_CONFIG)
        work_sin = ttnn.to_memory_config(device_sin, ttnn.DRAM_MEMORY_CONFIG)

        tt_out = model_inst.ttnn_prefill_forward(
            x=work_tokens,
            rot_mats_global=[work_cos, work_sin],
            user_id=0,
            page_table=device_page_table,
            get_last_token=-1,
            kv_cache=kv_cache,
        )
        logger.info(f"Done compiling prefill model for trace (model_id={model_id})")

        device_inputs = copy_host_to_device(host_inputs, mesh_device=model_mesh)
        device_tokens, device_cos, device_sin, device_page_table = device_inputs

        trace_id = ttnn.begin_trace_capture(model_mesh, cq_id=0)
        work_tokens = ttnn.to_memory_config(device_tokens, ttnn.DRAM_MEMORY_CONFIG)
        work_cos = ttnn.to_memory_config(device_cos, ttnn.DRAM_MEMORY_CONFIG)
        work_sin = ttnn.to_memory_config(device_sin, ttnn.DRAM_MEMORY_CONFIG)
        tt_out = model_inst.ttnn_prefill_forward(
            x=work_tokens,
            rot_mats_global=[work_cos, work_sin],
            user_id=0,
            page_table=device_page_table,
            get_last_token=-1,
            kv_cache=kv_cache,
        )
        ttnn.end_trace_capture(model_mesh, trace_id, cq_id=0)
        logger.info(f"Done capturing prefill trace (model_id={model_id})")

        return trace_id, tt_out, device_inputs

    def _trace_inputs_match(self, trace_key, tokens_embd, rot_mats_user, page_table_user, model_id=0):
        """Check if new host inputs have the same shapes as the stored device inputs."""
        device_inputs = self.trace_inputs_prefill.get(trace_key)
        if device_inputs is None:
            return False
        model_inst = self._ttt_generator.model[model_id]
        host_inputs = model_inst.prepare_prefill_inputs_trace(
            tokens_embd, rot_mats=rot_mats_user, page_table=page_table_user
        )
        for h, d in zip(host_inputs, device_inputs):
            if (h is None) != (d is None):
                return False
            if h is not None and h.shape != d.shape:
                return False
        return True

    def _release_trace_prefill(self, trace_key):
        """Release a previously captured prefill trace."""
        mesh = self.trace_mesh_prefill.get(trace_key)
        trace_id = self.trace_id_prefill.get(trace_key)
        if mesh is not None and trace_id is not None:
            ttnn.release_trace(mesh, trace_id)
        self.trace_id_prefill[trace_key] = None
        self.trace_inputs_prefill.pop(trace_key, None)
        self.trace_output_prefill.pop(trace_key, None)
        self.trace_mesh_prefill.pop(trace_key, None)

    def _prefill_trace_usable(self, padded_len, model_id=0) -> bool:
        """True when a prefill trace for this bucket exists or may still be captured safely."""
        if self.trace_id_prefill[f"{padded_len}_{model_id}"] is not None:
            return True
        if self._prefill_trace_capture_frozen:
            return False
        decode_traces = getattr(self._ttt_generator, "trace_ids_decode", None) or {}
        if any(decode_traces.values()):
            self._prefill_trace_capture_frozen = True
            logger.info("Decode trace is live; new prefill sequence lengths run without trace capture from now on")
            return False
        return True

    def _easy_trace_prefill(self, tokens_embd, rot_mats_user, page_table_user, kv_cache, padded_len, model_id=0):
        """Capture trace on first call per (padded_len, model_id), replay on subsequent calls."""
        trace_key = f"{padded_len}_{model_id}"

        if self.trace_id_prefill[trace_key] is not None:
            if not self._trace_inputs_match(trace_key, tokens_embd, rot_mats_user, page_table_user, model_id):
                logger.warning(f"Prefill trace shape mismatch for key={trace_key}, recapturing")
                self._release_trace_prefill(trace_key)

        if self.trace_id_prefill[trace_key] is None:
            trace_id, tt_out, device_inputs = self._capture_trace_prefill(
                tokens_embd, rot_mats_user, page_table_user, kv_cache, model_id=model_id
            )
            self.trace_id_prefill[trace_key] = trace_id
            self.trace_inputs_prefill[trace_key] = device_inputs
            self.trace_output_prefill[trace_key] = tt_out
            self.trace_mesh_prefill[trace_key] = self._ttt_generator.model[model_id].mesh_device

        return self._prefill_forward_trace(
            self.trace_id_prefill[trace_key],
            self.trace_inputs_prefill[trace_key],
            self.trace_output_prefill[trace_key],
            tokens_embd,
            rot_mats_user,
            page_table_user,
            model_id=model_id,
        )

    def _prefill_forward_trace(
        self, trace_id, device_inputs, tt_out, tokens_embd, rot_mats_user, page_table_user, model_id=0
    ):
        """Copy new user data to pre-allocated device tensors and execute the trace."""
        model_inst = self._ttt_generator.model[model_id]
        model_mesh = model_inst.mesh_device
        host_inputs = model_inst.prepare_prefill_inputs_trace(
            tokens_embd, rot_mats=rot_mats_user, page_table=page_table_user
        )
        copy_host_to_device(host_inputs, device_tensors=device_inputs, mesh_device=model_mesh)
        ttnn.execute_trace(model_mesh, trace_id, cq_id=0, blocking=False)
        return tt_out

    def _unwrap_kv_cache(self, kv_cache):
        """Unwrap single-element kv_cache list for DP=1 (e.g. T3K)."""
        is_dp = self.data_parallel > 1 and isinstance(kv_cache, list)
        if not is_dp and isinstance(kv_cache, list) and len(kv_cache) == 1:
            kv_cache = kv_cache[0]
        return kv_cache, is_dp

    def prefill_forward_text(
        self,
        tokens: torch.Tensor,
        rot_mats,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        enable_trace=True,
        empty_slots=None,
        start_pos=None,  # per-user cached prefix lengths (vLLM automatic prefix caching); None/zeros = full prefill
        min_start_pos=None,  # per-user lowest admissible resumed offset (end of an image whose pixels were stripped)
    ):
        batch, batch_seq_len = tokens.shape[:2]
        output_logits = torch.zeros(batch, 1, self.model_args.vocab_size)
        prompt_lens = prompt_lens if prompt_lens is not None else torch.tensor([batch_seq_len] * batch)
        if not isinstance(prompt_lens, list):
            prompt_lens = prompt_lens.tolist()
        num_cached_per_user = self._normalize_start_pos(start_pos, batch)
        any_cached = any(n > 0 for n in num_cached_per_user)
        max_batch_size_per_model = self.model_args.max_batch_size

        if empty_slots is None:
            empty_slots = list(range(batch))

        if page_table is not None:
            assert isinstance(
                page_table, torch.Tensor
            ), "page_table must be a torch.Tensor when passing into prefill_forward"

        kv_cache, is_dp_kv_cache = self._unwrap_kv_cache(kv_cache)
        first_kv_cache = kv_cache[0] if is_dp_kv_cache else kv_cache

        max_batch = getattr(self.model_args, "max_batched_prefill_size", 32)
        users_per_group = max_batch_size_per_model if self.data_parallel > 1 else batch
        use_batched_prefill = (
            batch > 1
            and not any_cached  # a resumed prefill runs per user from its own cached offset
            and batch_seq_len * min(users_per_group, max_batch) <= MAX_BATCHED_PREFILL_SEQ_LEN
            and not getattr(self.model_args, "disable_batched_prefill", False)
            and page_table is not None
            and first_kv_cache is not None
        )
        if any_cached:
            assert page_table is not None and first_kv_cache is not None, "a cached prefix needs paged attention"
            num_cached_per_user = self._align_cached_prefix_offsets(
                num_cached_per_user, prompt_lens, first_kv_cache, min_offsets=min_start_pos
            )

        if use_batched_prefill:
            total_tokens = batch_seq_len * batch
            logger.info(
                f"Using batched prefill: {batch} users × {batch_seq_len} tokens"
                f" = {total_tokens} total tokens (DP={self.data_parallel})"
            )
            num_dp = max(self.data_parallel, 1)
            # A request's KV cache (and therefore its DP lane) is decided by the physical slot vLLM
            # assigned to it, not by its position in this batch: slots can be sparse or reused, so
            # group the batch rows by ``empty_slots[row] // max_batch_size_per_model`` exactly like
            # the sequential path below does per user.
            lane_rows = {}
            for row, slot in enumerate(empty_slots):
                lane = int(slot) // max_batch_size_per_model if self.data_parallel > 1 else 0
                assert lane < num_dp, f"slot {slot} is outside the {num_dp} data-parallel lane(s)"
                lane_rows.setdefault(lane, []).append(row)
            lane_chunks = []
            for dp_group in sorted(lane_rows):
                rows = lane_rows[dp_group]
                group_kv_cache = kv_cache[dp_group] if is_dp_kv_cache else kv_cache
                group_size = len(rows)
                chunk_size = min(group_size, max_batch)

                # Cap per-chunk total tokens to avoid attention OOM on smaller
                # device counts.  MAX_BATCHED_PREFILL_SEQ_LEN is sized for T3K
                # (8 devices); scale down proportionally for fewer devices.
                num_devices = self.model_args.num_devices
                if num_devices < 8:
                    max_chunk_tokens = MAX_BATCHED_PREFILL_SEQ_LEN * num_devices // 8
                else:
                    max_chunk_tokens = MAX_BATCHED_PREFILL_SEQ_LEN
                max_chunk_tokens = min(max_chunk_tokens, self._max_batched_prefill_tokens())
                chunk_size = min(chunk_size, max(1, max_chunk_tokens // batch_seq_len))

                # Both the attention and MLP reshape the fused batch sequence
                # dimension for large matmuls:
                #   attention: [1, seq//1024, 1024, -1]    when seq > 1024
                #   MLP:       [1, seq//cutoff, cutoff, -1] when seq >= cutoff
                # Both require total_seq to be divisible by their tile size.
                cutoff = self.model_args.prefill_len_cutoff
                if batch_seq_len < 1024:
                    total = chunk_size * batch_seq_len
                    if total > 1024:
                        align = 1024 // math.gcd(batch_seq_len, 1024)
                        chunk_size = (chunk_size // align) * align
                        if chunk_size == 0:
                            chunk_size = 1024 // batch_seq_len
                    total = chunk_size * batch_seq_len
                    if total >= cutoff and total % cutoff != 0:
                        align = cutoff // math.gcd(batch_seq_len, cutoff)
                        chunk_size = (chunk_size // align) * align
                        if chunk_size == 0:
                            chunk_size = 1

                group_chunks = []
                chunk_start = 0
                for current_chunk_size in _power_of_two_prefill_chunks(group_size, chunk_size):
                    group_chunks.append(rows[chunk_start : chunk_start + current_chunk_size])
                    chunk_start += current_chunk_size
                lane_chunks.append((dp_group, group_kv_cache, group_chunks))

            # Round-robin over DP lanes: enqueue one chunk on every lane, then read the lanes back,
            # so each lane's host readback overlaps with the other lanes' device compute.
            for round_idx in range(max((len(chunks) for _, _, chunks in lane_chunks), default=0)):
                pending = []
                for dp_group, group_kv_cache, chunks in lane_chunks:
                    if round_idx >= len(chunks):
                        continue
                    chunk_rows = chunks[round_idx]
                    pending.append(
                        (
                            chunk_rows,
                            self.__dispatch_batched_prefill(
                                tokens=tokens[chunk_rows],
                                rot_mats=(rot_mats[0][chunk_rows], rot_mats[1][chunk_rows]),
                                page_table=page_table[chunk_rows],
                                kv_cache=group_kv_cache,
                                prompt_lens=[prompt_lens[r] for r in chunk_rows],
                                prefill_seq_len=batch_seq_len,
                                model_id=dp_group,
                            ),
                        )
                    )
                for chunk_rows, lane_pending in pending:
                    output_logits[chunk_rows] = self.__finish_batched_prefill(lane_pending)
        else:
            use_trace = (
                enable_trace
                and getattr(self.model_args, "trace_prefill", True)
                and page_table is not None
                and batch_seq_len <= self.model_args.max_prefill_chunk_size
            )
            total_tokens = batch_seq_len * batch
            if batch > 1:
                logger.info(
                    f"Using {'traced ' if use_trace else ''}sequential prefill: {batch} users × {batch_seq_len} tokens"
                    f" = {total_tokens} total tokens (DP={self.data_parallel})"
                )

            block_size = get_block_size(first_kv_cache) if first_kv_cache is not None else None
            num_blocks_padded = num_blocks_in_seq(batch_seq_len, block_size) if block_size is not None else None
            out_list = []

            for idx, user_id in enumerate(empty_slots):
                model_id = user_id // max_batch_size_per_model if self.data_parallel > 1 else 0
                group_user_id = user_id % max_batch_size_per_model if page_table is None else 0
                model_kv_cache = kv_cache[model_id] if is_dp_kv_cache else kv_cache

                logger.info(
                    f"Prefilling User {user_id + 1} slot={user_id}"
                    f" (DP group {model_id}, local user {group_user_id})"
                )
                seq_len = int(prompt_lens[idx])
                last_token_idx = seq_len - 1

                user_rot_mats = (
                    rot_mats[0][idx : idx + 1],
                    rot_mats[1][idx : idx + 1],
                )

                num_cached = num_cached_per_user[idx]
                if num_cached > 0:
                    output_logits[idx] = self.__prefill_forward_resumed_user_text(
                        tokens[idx : idx + 1],
                        page_table[idx : idx + 1],
                        num_cached,
                        seq_len,
                        rot_mats=user_rot_mats,
                        kv_cache=model_kv_cache,
                        model_id=model_id,
                    )
                    continue

                if use_trace and self._prefill_trace_usable(batch_seq_len, model_id):
                    pt_user = page_table[idx : idx + 1, :num_blocks_padded]
                    trace_rot_mats = (
                        user_rot_mats[0][:, :, :batch_seq_len, :],
                        user_rot_mats[1][:, :, :batch_seq_len, :],
                    )
                    tt_hidden = self._easy_trace_prefill(
                        tokens[idx : idx + 1],
                        trace_rot_mats,
                        pt_user,
                        model_kv_cache,
                        batch_seq_len,
                        model_id=model_id,
                    )
                    model_inst = self._ttt_generator.model[model_id]
                    logits = model_inst.process_logits_after_prefill_trace(tt_hidden, last_token_idx)
                    out_list.append((logits.cpu(blocking=False), model_id))
                else:
                    if page_table is not None:
                        page_table_user = self._ttt_generator._get_prefill_user_page_table(
                            page_table[idx : idx + 1], model_kv_cache, seq_len
                        )
                    else:
                        page_table_user = None

                    logits = self.__prefill_forward_single_user_text(
                        tokens[idx : idx + 1],
                        page_table=page_table_user,
                        user_id=group_user_id,
                        last_token_idx=last_token_idx,
                        rot_mats=user_rot_mats,
                        kv_cache=model_kv_cache,
                        model_id=model_id,
                    )
                    output_logits[idx] = logits

            if out_list:
                used_model_ids = set(mid for _, mid in out_list)
                for mid in used_model_ids:
                    ttnn.synchronize_device(self._ttt_generator.model[mid].mesh_device)
                for idx, (out, mid) in enumerate(out_list):
                    seq_len = int(prompt_lens[idx])
                    last_token_idx = seq_len - 1
                    model_inst = self._ttt_generator.model[mid]
                    output_logits[idx] = model_inst.process_output_prefill(out, last_token_idx=(last_token_idx % 32))

        logger.info(f"Finished prefill for all users up to {batch_seq_len} tokens, Starting decode...")
        return output_logits

    def _max_batched_prefill_tokens(self) -> int:
        """Total tokens one batched prefill may fuse: never more than the largest single-user prefill chunk the
        model is configured for, so the batched MLP/attention working set stays within what the per-model
        chunk size already budgets for (e.g. 32B on 1x8: 64k tokens, not the 128k T3K default)."""
        return int(getattr(self.model_args, "max_prefill_chunk_size", MAX_BATCHED_PREFILL_SEQ_LEN))

    def __prefill_forward_batched_text(
        self,
        tokens,
        rot_mats,
        page_table,
        kv_cache,
        prompt_lens,
        prefill_seq_len,
        model_id=0,
    ):
        pending = self.__dispatch_batched_prefill(
            tokens, rot_mats, page_table, kv_cache, prompt_lens, prefill_seq_len, model_id
        )
        return self.__finish_batched_prefill(pending)

    def __dispatch_batched_prefill(
        self,
        tokens,
        rot_mats,
        page_table,
        kv_cache,
        prompt_lens,
        prefill_seq_len,
        model_id=0,
    ):
        """Enqueue a batched prefill forward on one DP lane without waiting for it."""
        model_inst = self._ttt_generator.model[model_id]
        batch_size = tokens.shape[0]
        last_token_idx = [int(pl) - 1 for pl in prompt_lens]
        batch_user_ids = list(range(batch_size))

        page_table_user = self._ttt_generator._get_prefill_user_page_table(
            page_table,
            kv_cache,
            prefill_seq_len,
            trace_enabled=False,
            prefill_seq_len=prefill_seq_len,
            use_batched_prefill=True,
            user_id=batch_user_ids,
        )

        prefill_input, rot_mats_prefill, page_table_tt, _ = model_inst.prepare_inputs_prefill(
            tokens,
            rot_mats=rot_mats,
            page_table=page_table_user,
            batch_size=batch_size,
        )

        forward_user_id = batch_user_ids if batch_size > 1 else 0
        tt_out = model_inst.ttnn_prefill_forward(
            prefill_input,
            rot_mats_global=rot_mats_prefill,
            user_id=forward_user_id,
            page_table=page_table_tt,
            get_last_token=-1,
            kv_cache=kv_cache,
            batch_size=batch_size,
        )

        hidden_dim = tt_out.shape[-1]
        tt_out = ttnn.reshape(tt_out, [batch_size, 1, prefill_seq_len, hidden_dim])
        return model_id, tt_out, prefill_input, page_table_tt, last_token_idx, batch_size, prefill_seq_len

    def __finish_batched_prefill(self, pending):
        """Read back the last-token logits of a dispatched batched prefill (blocks on that lane only)."""
        model_id, tt_out, prefill_input, page_table_tt, last_token_idx, batch_size, prefill_seq_len = pending
        model_inst = self._ttt_generator.model[model_id]
        user_hidden = model_inst.extract_last_tokens_batched_prefill(
            tt_out, last_token_idx, batch_size, prefill_seq_len
        )
        batched_logits = model_inst._apply_norm_and_lm_head(user_hidden)

        output_logits = torch.zeros(batch_size, 1, self.model_args.vocab_size)
        batched_logits_cpu = ttnn.to_torch(
            batched_logits,
            mesh_composer=ttnn.ConcatMeshToTensor(model_inst.mesh_device, dim=-1),
        )
        output_logits[:, 0, :] = batched_logits_cpu[0, 0, :batch_size, : self.model_args.vocab_size]

        ttnn.deallocate(tt_out)
        ttnn.deallocate(prefill_input)
        if page_table_tt is not None:
            ttnn.deallocate(page_table_tt)

        return output_logits

    def update_cos_sin(self, cos_matrix_pt=None, sin_matrix_pt=None):
        for model_inst in self._ttt_generator.model:
            model_inst.rope_setup.update_cos_sin(cos_matrix_pt=cos_matrix_pt, sin_matrix_pt=sin_matrix_pt)

    def update_cos_sin_rows(self, rot_mats_seq_ids):
        batch_per_dp = len(rot_mats_seq_ids) // self.data_parallel
        for dp_id in range(self.data_parallel):
            model_inst = self._ttt_generator.model[dp_id]
            for i in range(batch_per_dp):
                global_idx = dp_id * batch_per_dp + i
                cos, sin = rot_mats_seq_ids[global_idx]
                model_inst.rope_setup.cos_matrix_pt[i] = cos[0]
                model_inst.rope_setup.sin_matrix_pt[i] = sin[0]
            model_inst.rope_setup.update_cos_sin()

    def update_rope_deltas(self, rope_deltas_list: list):
        batch_per_dp = len(rope_deltas_list) // self.data_parallel
        for dp_id in range(self.data_parallel):
            model_inst = self._ttt_generator.model[dp_id]
            dp_deltas = rope_deltas_list[dp_id * batch_per_dp : (dp_id + 1) * batch_per_dp]
            dp_deltas = dp_deltas + [0] * (model_inst.rope_setup.batch_size - len(dp_deltas))
            model_inst.rope_setup.rope_deltas = torch.tensor(dp_deltas)

    def remap_rope_deltas(self, slot_remap):
        """Move persistent per-slot RoPE state after vLLM condenses a batch.

        slot_remap is global across DP lanes; each lane only remaps within its own slot range.
        """
        global_remap = torch.as_tensor(slot_remap, dtype=torch.long).reshape(-1)
        if global_remap.numel() % self.data_parallel != 0:
            raise ValueError(
                f"slot_remap has {global_remap.numel()} entries, which cannot be "
                f"split across {self.data_parallel} data-parallel lanes"
            )
        lane_stride = global_remap.numel() // self.data_parallel
        for dp_id in range(self.data_parallel):
            rope_setup = self._ttt_generator.model[dp_id].rope_setup
            batch_size = rope_setup.batch_size
            lane_base = dp_id * lane_stride
            indices = global_remap[lane_base : lane_base + lane_stride] - lane_base
            if indices.numel() < batch_size:
                raise ValueError(f"slot_remap lane {dp_id} has {indices.numel()} entries, expected {batch_size}")
            indices = indices[:batch_size]
            if torch.any(indices < 0) or torch.any(indices >= batch_size):
                raise ValueError(f"slot_remap lane {dp_id} entries must be in [{lane_base}, {lane_base + batch_size})")
            rope_setup.rope_deltas = rope_setup.rope_deltas.index_select(0, indices).clone()

    def warmup_model_decode(self, kv_cache, *args, **kwargs):
        # The shared generator stages both decode variants before it captures either.
        if not isinstance(kv_cache, list):
            kv_cache = [kv_cache]
        return self._ttt_generator.warmup_model_decode(kv_cache, *args, **kwargs)

    def decode_forward(
        self,
        tokens,
        start_pos,
        page_table=None,
        kv_cache=None,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        prompt_tokens=None,
        output_tokens=None,
        slot_remap=None,
        *,
        reload_inputs: bool,
        reload_page_table: bool,
        reload_sampling_params: bool,
        reset_sampling_state: bool,
    ):
        if not isinstance(kv_cache, list):
            kv_cache = [kv_cache]
        return self._ttt_generator.decode_forward(
            tokens=tokens,
            start_pos=start_pos,
            page_table=page_table,
            kv_cache=kv_cache,
            enable_trace=enable_trace,
            read_from_device=read_from_device,
            sampling_params=sampling_params,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            slot_remap=slot_remap,
            reload_inputs=reload_inputs,
            reload_page_table=reload_page_table,
            reload_sampling_params=reload_sampling_params,
            reset_sampling_state=reset_sampling_state,
        )

    @staticmethod
    def _normalize_start_pos(start_pos, batch):
        """Per-user cached prefix lengths as ints (vLLM passes a tensor of positions, demos pass nothing)."""
        if start_pos is None:
            return [0] * batch
        if isinstance(start_pos, torch.Tensor):
            start_pos = start_pos.reshape(-1).tolist()
        start_pos = [int(x) for x in start_pos]
        assert len(start_pos) == batch, f"start_pos has {len(start_pos)} entries for a batch of {batch}"
        assert all(x >= 0 for x in start_pos), f"negative cached prefix length in start_pos={start_pos}"
        return start_pos

    def _align_cached_prefix_offsets(self, num_cached_per_user, prompt_lens, kv_cache, min_offsets=None):
        """Floor each cached prefix length to the KV block size.

        vLLM caches whole KV blocks, so an offset is normally already a multiple of the block size;
        flooring recomputes at most ``block_size - 1`` tokens, whose K/V is rewritten identically into
        the same block. No further alignment is applied: this resumed path is not traced, and the
        chunked SDPA derives its q-chunk from ``chunk_start_idx`` itself (any multiple of 32 is valid),
        so the offset never moves below what vLLM reported. That matters for cached images: vLLM
        strips the pixels of an image that ends at or before the cached length, and the wrapper feeds
        zero placeholders for its rows, which must therefore stay inside the cached prefix.
        ``min_offsets`` (per user, or None) is the lowest offset a user tolerates for that reason; an
        offset that would floor below it is an error rather than a silent wrong prefix.
        """
        block_size = get_block_size(kv_cache)
        aligned = []
        for i, (num_cached, seq_len) in enumerate(zip(num_cached_per_user, prompt_lens)):
            num_cached, seq_len = int(num_cached), int(seq_len)
            if num_cached <= 0:
                aligned.append(0)
                continue
            assert (
                num_cached < seq_len
            ), f"user {i}: cached prefix {num_cached} must be shorter than the prompt {seq_len}"
            floored = (num_cached // block_size) * block_size
            min_offset = int(min_offsets[i]) if min_offsets is not None and min_offsets[i] is not None else 0
            if floored < min_offset:
                raise ValueError(
                    f"user {i}: cached prefix {num_cached} floors to {floored} (block size {block_size}), below "
                    f"the end ({min_offset}) of an image whose pixels were stripped as cached; those rows cannot "
                    "be recomputed from placeholders"
                )
            if floored != num_cached:
                logger.debug(f"Cached prefix alignment: user {i} start_pos {num_cached} -> {floored}")
            aligned.append(floored)
        return aligned

    def __prefill_forward_resumed_user_text(
        self, tokens, page_table, num_cached, seq_len, rot_mats, kv_cache, model_id=0
    ):
        """Prefill one user whose first ``num_cached`` tokens are already in the paged KV cache.

        The uncached suffix is padded to a prefill bucket and run as chunk(s) starting at the
        (aligned) cached offset: ``prepare_inputs_prefill(start_pos=...)`` selects the suffix's
        rotary rows and ``chunk_start_idx`` makes the chunked SDPA attend over the cached prefix
        through the user's page table. ``tokens`` are the user's embeddings padded to the full
        prompt bucket; ``rot_mats`` cover the whole sequence. Not traced: the suffix bucket and
        offset vary per request.
        """
        model_inst = self._ttt_generator.model[model_id]
        model_args_inst = self._ttt_generator.model_args[model_id]
        block_size = get_block_size(kv_cache)
        assert num_cached % block_size == 0, f"cached prefix {num_cached} is not block aligned ({block_size})"
        padded_suffix = get_padded_prefill_len(seq_len - num_cached)
        end = num_cached + padded_suffix
        if tokens.shape[1] < end:  # suffix bucket runs past the prompt bucket: extend with the pad rows
            pad = tokens[:, -1:, :].expand(-1, end - tokens.shape[1], -1)
            tokens = torch.cat([tokens, pad], dim=1)
        cos, sin = rot_mats
        if cos.shape[2] < end:
            # The per-user rotary tables are sized to the prompt's power-of-two bucket; a short
            # suffix after a long cached prefix pads past it. The extra rows feed padding tokens
            # only, so repeat the last row rather than recompute.
            pad_rows = end - cos.shape[2]
            cos = torch.cat([cos, cos[:, :, -1:, :].expand(-1, -1, pad_rows, -1)], dim=2)
            sin = torch.cat([sin, sin[:, :, -1:, :].expand(-1, -1, pad_rows, -1)], dim=2)
            rot_mats = (cos, sin)
        num_blocks = num_blocks_in_seq(end, block_size)
        # Only the blocks the prompt owns may be written: a scheduler row can retain a previous
        # request's block IDs past the prompt, and the padded suffix must not land in them. The fill
        # table pads with -1, which paged_fill_cache treats as "skip" (same rule as the shared
        # generator's _get_prefill_user_page_table).
        owned_blocks = num_blocks_in_seq(seq_len, block_size)
        page_table_user = page_table[0:1, :owned_blocks]
        sdpa_page_table_user = page_table_user
        if page_table_user.shape[1] < num_blocks:
            tail = num_blocks - page_table_user.shape[1]
            page_table_user = torch.cat(
                [page_table_user, torch.full((1, tail), -1, dtype=page_table_user.dtype)], dim=-1
            )
            # The chunked SDPA reads whole K/V chunks up to the end of the q-chunk that holds the last
            # real token, which can run into the padded tail. Those rows are masked for every real
            # query, but a -1 there is read as block 0xFFFFFFFF and fetches arbitrary DRAM; on some
            # devices that is non-finite and poisons the chunk. Point the tail at the prompt's last
            # block instead: its contents are finite and never attended by a real query.
            sdpa_page_table_user = torch.cat(
                [sdpa_page_table_user, sdpa_page_table_user[:, -1:].expand(-1, tail)], dim=-1
            )
        chunk_size = (
            padded_suffix
            if padded_suffix <= model_args_inst.max_prefill_chunk_size
            else get_max_prefill_chunk_size(padded_suffix, model_args_inst.max_prefill_chunk_size)
        )
        last_token_idx = seq_len - 1
        logger.info(
            f"Resumed prefill: {num_cached} cached + {seq_len - num_cached} new tokens"
            f" (suffix bucket {padded_suffix}, chunk {chunk_size}, DP group {model_id})"
        )
        CHUNK_USER_ID = 0
        for chunk_start in range(num_cached, end, chunk_size):
            chunk_end = chunk_start + chunk_size
            chunk_tokens = tokens[:, chunk_start:chunk_end]
            chunk_page_table = page_table_user[:, chunk_start // block_size : num_blocks_in_seq(chunk_end, block_size)]
            chunk_prefill_input, chunk_rot_mats, page_table_tt, chunk_page_table_tt = model_inst.prepare_inputs_prefill(
                chunk_tokens,
                rot_mats=rot_mats,
                start_pos=chunk_start,
                page_table=sdpa_page_table_user,
                chunk_page_table=chunk_page_table,
            )
            holds_last = chunk_start <= last_token_idx < chunk_end
            last_in_chunk = (last_token_idx - chunk_start) if holds_last else 0
            tt_logits = model_inst.ttnn_prefill_forward(
                chunk_prefill_input,
                rot_mats_global=[rm[0:1, ...] for rm in chunk_rot_mats],
                user_id=CHUNK_USER_ID,
                page_table=page_table_tt,
                chunk_page_table=chunk_page_table_tt,
                chunk_start_idx=chunk_start,
                get_last_token=(last_in_chunk // 32) * 32,
                kv_cache=kv_cache,
            )
            if holds_last:
                logits = model_inst.process_output_prefill(tt_logits.cpu(), last_token_idx=(last_in_chunk % 32))
                ttnn.deallocate(tt_logits)
                return logits
            del tt_logits
        raise RuntimeError(
            f"resumed prefill never reached the last token {last_token_idx} (cached {num_cached}, end {end})"
        )

    def __prefill_forward_single_user_text(
        self, tokens, page_table, user_id, last_token_idx, rot_mats, kv_cache=None, model_id=0
    ):
        model_inst = self._ttt_generator.model[model_id]
        model_args_inst = self._ttt_generator.model_args[model_id]
        seq_len = tokens.shape[1]
        use_chunked_prefill = seq_len > model_args_inst.max_prefill_chunk_size
        if use_chunked_prefill:
            """
            Chunked prefill requires paged attention. There are some strange constraints which we must meet:
             - page_table, which is used in SDPA, must match batch size of inputs, which is 1. This is because SDPA
             checks that page table batch dim matches input batch dim. Therefore we must slice the page table for the current user.
             - page_table must also have enough entries in each chunk, so it will be padded with zeros if necessary.
             - chunked_page_table is the slice of the page table for the current chunk. This is used by paged_fill_cache
             to keep it otherwise unaware that it is operating on a chunk.
             - due to the above point, we must always set user_id to 0 for chunked prefill.
            """
            assert page_table is not None, "page_table must be provided for chunked prefill"
            assert kv_cache is not None, "kv_cache must be provided for chunked prefill"
            assert (
                last_token_idx is not None and last_token_idx < seq_len
            ), "last_token_idx must be provided and less than seq_len"
            chunk_size = get_max_prefill_chunk_size(seq_len, model_args_inst.max_prefill_chunk_size)
            block_size = get_block_size(kv_cache)
            last_token_idx_in_chunk = last_token_idx % chunk_size
            last_chunk_start = (last_token_idx // chunk_size) * chunk_size
            page_table_user = page_table[user_id : user_id + 1, :]
            num_padding_blocks = num_blocks_in_seq(seq_len, block_size) - page_table_user.shape[1]
            page_table_user_padded = torch.cat(
                [page_table_user, torch.zeros(1, num_padding_blocks, dtype=torch.int32)], dim=-1
            )
            CHUNK_USER_ID = 0

            for chunk_start in range(0, seq_len, chunk_size):
                chunk_end = chunk_start + chunk_size
                assert (
                    chunk_end <= seq_len
                ), f"Chunk end should be less than seq_len, got chunk_end={chunk_end} and seq_len={seq_len}"
                chunk_tokens = tokens[:, chunk_start:chunk_end]
                chunk_page_table = page_table_user[:, chunk_start // block_size : chunk_end // block_size]

                (
                    chunk_prefill_input,
                    chunk_rot_mats_prefill,
                    page_table_tt,
                    chunk_page_table_tt,
                ) = model_inst.prepare_inputs_prefill(
                    chunk_tokens,
                    rot_mats=rot_mats,
                    start_pos=chunk_start,
                    page_table=page_table_user_padded,
                    chunk_page_table=chunk_page_table,
                )
                tt_logits = model_inst.ttnn_prefill_forward(
                    chunk_prefill_input,
                    rot_mats_global=[rm[0:1, ...] for rm in chunk_rot_mats_prefill],
                    user_id=CHUNK_USER_ID,
                    page_table=page_table_tt,
                    chunk_page_table=chunk_page_table_tt,
                    chunk_start_idx=chunk_start,
                    get_last_token=(last_token_idx_in_chunk // 32) * 32,
                    kv_cache=kv_cache,
                )

                if chunk_start == last_chunk_start:
                    logits = model_inst.process_output_prefill(
                        tt_logits.cpu(), last_token_idx=(last_token_idx_in_chunk % 32)
                    )
                    return logits
                else:
                    del tt_logits
        else:
            prefill_input, rot_mats_prefill, page_table_tt, _ = model_inst.prepare_inputs_prefill(
                tokens,
                rot_mats=rot_mats,
                page_table=page_table,
            )

            tt_logits = model_inst.ttnn_prefill_forward(
                prefill_input,
                rot_mats_global=[rm[0:1, ...] for rm in rot_mats_prefill],
                user_id=user_id,
                page_table=page_table_tt,
                get_last_token=(last_token_idx // 32) * 32,
                kv_cache=kv_cache,
            )

            logits = model_inst.process_output_prefill(tt_logits.cpu(), last_token_idx=(last_token_idx % 32))

            ttnn.deallocate(tt_logits)
            ttnn.deallocate(prefill_input)
            if page_table is not None:
                ttnn.deallocate(page_table_tt)

            return logits

    # [INFO] this is called by vLLM
    def read_decode_output(self, tt_out, async_read=False):
        return self._ttt_generator.read_decode_output(tt_out, async_read=async_read)

    # [INFO] this is called by vLLM
    def process_decode_output_host(self, tt_out, is_tokens=False):
        result = self._ttt_generator.process_decode_output_host(tt_out, is_tokens=is_tokens)
        if is_tokens:
            # Device sampling produces UInt32 token IDs; PyTorch CPU lacks
            # kernel support for UInt32 indexing, so cast to int32 here
            # before any downstream reordering.
            def _safe_cast(t):
                if (
                    isinstance(t, torch.Tensor)
                    and not t.is_floating_point()
                    and t.dtype not in (torch.int32, torch.int64)
                ):
                    return t.to(torch.int32)
                return t

            if isinstance(result, tuple):
                result = tuple(_safe_cast(t) for t in result)
            else:
                result = _safe_cast(result)
        return result

    def warmup_model_prefill(self, kv_cache, enable_trace, can_sample_on_device, greedy_only: bool = False) -> None:
        """
        Pre-compile programs for expected power-of-2 prefill sequence lengths.
        Uses dummy embeddings and rotation matrices to avoid depending on real data.
        Warms up all DP model instances.
        """

        warmup_seq_lens = [128, 1024, 2048, 4096, 8192, 16384]
        max_warmup = min(self.model_args.max_prefill_chunk_size, self.model_args.max_seq_len)
        warmup_seq_lens = [s for s in warmup_seq_lens if s <= max_warmup]

        if not warmup_seq_lens:
            logger.warning("No valid warmup sequence lengths for Qwen2.5-VL prefill")
            return

        logger.info(f"Warming up Qwen2.5-VL prefill for sequence lengths: {warmup_seq_lens} (DP={self.data_parallel})")
        hidden_dim = self.model_args.dim
        head_dim = self.model_args.head_dim

        kv_cache, is_dp_kv_cache = self._unwrap_kv_cache(kv_cache)
        for model_id in range(self.data_parallel):
            model_kv_cache = kv_cache[model_id] if is_dp_kv_cache else kv_cache
            logger.info(f"  Warming up DP group {model_id}")
            for seq_len in warmup_seq_lens:
                dummy_tokens = torch.zeros(1, seq_len, hidden_dim, dtype=torch.bfloat16)
                dummy_cos = torch.ones(1, 1, seq_len, head_dim, dtype=torch.bfloat16)
                dummy_sin = torch.zeros(1, 1, seq_len, head_dim, dtype=torch.bfloat16)
                dummy_rot_mats = (dummy_cos, dummy_sin)

                if model_kv_cache is not None:
                    block_size = get_block_size(model_kv_cache)
                    num_blocks = num_blocks_in_seq(seq_len, block_size)
                    dummy_page_table = torch.zeros(1, num_blocks, dtype=torch.int32)
                else:
                    dummy_page_table = None

                logger.info(f"    Compiling prefill for seq_len={seq_len}")
                self.__prefill_forward_single_user_text(
                    dummy_tokens,
                    page_table=dummy_page_table,
                    user_id=0,
                    last_token_idx=seq_len - 1,
                    rot_mats=dummy_rot_mats,
                    kv_cache=model_kv_cache,
                    model_id=model_id,
                )

            if getattr(self.model_args, "disable_batched_prefill", False):
                continue

            max_batch = min(
                getattr(self.model_args, "max_batched_prefill_size", 32),
                self.model_args.max_batch_size,
            )
            if max_batch <= 1:
                continue

            num_devices = self.model_args.num_devices
            max_chunk_tokens = (
                MAX_BATCHED_PREFILL_SEQ_LEN * num_devices // 8 if num_devices < 8 else MAX_BATCHED_PREFILL_SEQ_LEN
            )
            max_chunk_tokens = min(max_chunk_tokens, self._max_batched_prefill_tokens())
            for seq_len in warmup_seq_lens:
                max_batch_for_seq = min(max_batch, max(1, max_chunk_tokens // seq_len))
                batch_sizes = [1 << i for i in range(max_batch_for_seq.bit_length())]
                for batch_size in batch_sizes:
                    if batch_size > max_batch_for_seq:
                        continue
                    logger.info(f"    Compiling batched prefill for seq_len={seq_len}, batch={batch_size}")
                    dummy_tokens = torch.zeros(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16)
                    dummy_cos = torch.ones(batch_size, 1, seq_len, head_dim, dtype=torch.bfloat16)
                    dummy_sin = torch.zeros(batch_size, 1, seq_len, head_dim, dtype=torch.bfloat16)

                    if model_kv_cache is not None:
                        block_size = get_block_size(model_kv_cache)
                        num_blocks = num_blocks_in_seq(seq_len, block_size)
                        dummy_page_table = torch.zeros(batch_size, num_blocks, dtype=torch.int32)
                    else:
                        dummy_page_table = None

                    if dummy_page_table is None:
                        continue

                    self.__prefill_forward_batched_text(
                        tokens=dummy_tokens,
                        rot_mats=(dummy_cos, dummy_sin),
                        page_table=dummy_page_table,
                        kv_cache=model_kv_cache,
                        prompt_lens=[seq_len] * batch_size,
                        prefill_seq_len=seq_len,
                        model_id=model_id,
                    )

        logger.info("Qwen2.5-VL prefill warmup complete")

    ## Destructor (used to delete ttnn trace if exists)

    def release_persistent_capture(self) -> None:
        """Release the Qwen prefill traces and the wrapped generator's traces while the mesh is open."""
        for trace_key in list(self.trace_id_prefill.keys()):
            try:
                self._release_trace_prefill(trace_key)
            except Exception:
                pass  # the mesh may already be closed
        self._ttt_generator.release_persistent_capture()

    def __del__(self):
        # A destructor may run after the mesh closed; release_persistent_capture() tolerates that.
        if hasattr(self, "trace_id_prefill"):
            self.release_persistent_capture()

        if hasattr(self, "trace_id"):
            ttnn.release_trace(self.mesh_device, self.trace_id)

        if hasattr(self, "trace_id_text"):
            ttnn.release_trace(self.mesh_device, self.trace_id_text)

        self._ttt_generator.__del__()
