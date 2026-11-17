# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next text model on Blackhole Galaxy (mesh (8, 4)).

Reference: HF Qwen4ExpForCausalLM (Qwen4ExpTextModel + lm_head):

  x = embed_tokens(ids)                                    [N, H]
  h = x repeated over the hc_count (4) streams             [N, 4H]
  h = layer_i(h) for the n_layers decoder layers           (layer 1 adds the PLE term)
  x = hyper_connection_mixer(h)                            [N, H]  (its hc_norm is the model's final norm)
  logits = lm_head(x)                                      [N, vocab]

HF has no separate final RMSNorm: the mixer's zero-centred per-stream norm plays that role, and the checkpoint
has no norm.weight.

Layout (data parallel over the 8 mesh rows, TP 4 over the columns):
- each mesh row serves one user (its own tokens); activations are replicated over the row's 4 columns,
- the embedding table is sharded over the columns on the hidden dim (an all-gather over the row rebuilds the
  full hidden vector), lm_head on the vocab dim (each column returns a quarter of the logits, composed on the
  host),
- the decoder layers are the Task 13 Qwen38FlashNextDecoderLayer, the final mixer a HyperConnection without
  injection.

Prefill is chunked: the prompt goes through the layers prefill_chunk tokens at a time, each chunk continuing the
GDN, attention and PLE state of the previous one, so its memory per pass does not grow with the prompt. The attention
layers run QSA sparse attention (each query attends to at most indexer_budget + 3 tokens; the indexer scores a chunk's
queries against every earlier block in bounded groups).

Bring-up limits: every row prefills the same number of tokens (a multiple of the GDN chunk, 128, of which the
first valid_len are real and the rest right padding) and then decodes in lockstep, so all rows share one position.
Each mesh row keeps its own full-length caches (max_seq_len positions).
"""

import time
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.tp_common import tp_mapper
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.device_memory import dram_line, dram_per_chip
from models.demos.qwen38_flash_next.tt.gdn import gdn_state_dtype
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection, expand_streams
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding
from models.demos.qwen38_flash_next.tt.prefix_cache import PrefixSnapshotIndex, plan_resume
from models.demos.qwen38_flash_next.tt.row_split import (
    ROW_ALIGN,
    RowSplitMesh,
    RowSplitStep,
    budget_fits_rows,
    plan_row_split,
    row_split_fits,
)
from models.demos.qwen38_flash_next.tt.run_config import RunConfig, check_async_tp_reduce
from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk, decode_width
from models.demos.qwen38_flash_next.tt.slots import (
    DecodeKeep,
    SlotDecodeInputs,
    SlotPass,
    SlotTable,
    per_chip,
    per_chip_local,
    per_chip_positions,
)
from models.demos.qwen38_flash_next.tt.tp_async_reduce import TPAsyncReducer
from models.demos.qwen38_flash_next.tt.weight_mapping import check_weight_coverage
from models.tt_transformers.tt.ccl import TT_CCL

# GDN prefill runs in chunks of this many tokens.
PREFILL_CHUNK = 128
# A prompt goes through the layers in chunks of at most this many tokens (chunked prefill): the whole-prompt pass runs
# out of L1 in the GDN conv1d above ~3K tokens, and the MoE's per-call DRAM grows with the tokens.
PREFILL_CHUNK_TOKENS = 2048
# One user per chip: prompt tokens per user and prefill pass (a mesh row carries its 4 users' chunks side by side).
SLOT_PREFILL_CHUNK_TOKENS = 1024


def prefill_passes(total, prefill_chunk):
    """The passes of a one-user-per-chip prefill whose longest prompt has `total` tokens: [(start, n)], n tokens per
    user from position start (prefill_chunk, fewer at the end, a multiple of PREFILL_CHUNK)."""
    return [
        (start, min(prefill_chunk, -(-(total - start) // PREFILL_CHUNK) * PREFILL_CHUNK))
        for start in range(0, total, prefill_chunk)
    ]


def serving_passes(prefill_chunk, max_seq_len):
    """Every pass (start, n) of prefill_passes for a prompt shorter than max_seq_len: the starts are multiples of
    prefill_chunk, and a pass of n tokens can be the last one of a prompt that ends inside it."""
    return [
        (start, n)
        for start in range(0, max_seq_len - 1, prefill_chunk)
        for n in range(PREFILL_CHUNK, prefill_chunk + 1, PREFILL_CHUNK)
        if start + n - PREFILL_CHUNK < max_seq_len - 1
    ]


def warm_prefill_lengths(prefill_chunk, max_seq_len):
    """One prompt length per pass length n (a prompt of n - PREFILL_CHUNK + 1 .. n tokens pads to a pass of n), as
    long as the prompt fits (shorter than max_seq_len); never empty, since max_seq_len is at least PREFILL_CHUNK."""
    longest = max_seq_len - 1
    return [
        min(n, longest) for n in range(PREFILL_CHUNK, prefill_chunk + 1, PREFILL_CHUNK) if n - PREFILL_CHUNK < longest
    ]


def warm_prefill_calls(rows, cols, prefill_chunk, max_seq_len):
    """prefill_slots calls ({slot: prompt length}, one pass each) that together run every per-user program variant a
    serving prefill can (Qwen38FlashNextModel._prefill_programs): for each pass length, every column once with all its
    rows' users taking part and once with only row 0's (the other rows wait), and the columns without a user."""
    half = max(1, cols // 2)
    calls = []
    for length in warm_prefill_lengths(prefill_chunk, max_seq_len):
        for full in (range(half), range(half, cols)):
            calls.append({r * cols + c: length for c in range(cols) for r in (range(rows) if c in full else (0,))})
        calls.append({0: length})  # columns 1 .. cols - 1 without a user
    return calls


# lm_head: bfp8 weights, fp32 accumulation over the hidden dim.
COMPUTE_LM_HEAD = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=PACKER_L1_ACC
)

# One-hot row selection (the last prompt token of each user): exact.
COMPUTE_EXACT = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)


def _free_prefill_caches(attention):
    """Free what the QSA indexers of the attention layers keep from a prefill: the tail rows they share
    (IndexerConfig.tails) and each one's RoPE rows (_rope). Kept past the prefill, a tensor made after a decode trace
    was captured may sit where the trace writes its intermediates and be overwritten by the next replay (a later
    prefill of the same chunk or length would then read garbage). ensure_warm does not cover these: a prefill of a
    warm shape still makes a new tails entry for each new prompt length."""
    if not attention:
        return
    store = attention[0].indexer.cfg.tails
    while store:
        ttnn.deallocate(store.popitem()[1])
    for a in attention:
        cached = a.indexer._rope
        while cached:
            for t in cached.popitem()[1]:
                ttnn.deallocate(t)


class Qwen38FlashNextModel:
    def __init__(
        self,
        mesh,
        args,
        checkpoint,
        n_layers=None,
        cache_dir=None,
        text_config=None,
        indexer_cfg=None,
        prefill_chunk=None,
        multicore_router=None,
        gdn_decode_fused=None,
        slot_users=False,
        enable_async_tp_reduce=None,
        prefix_snapshots=0,
    ):
        """checkpoint: Qwen4ExpCheckpoint (lazy safetensors) or StateDictCheckpoint (tests), read through
        .layer(i), .globals() and .ngram_table(). n_layers: the first n decoder layers (all when None).
        cache_dir: device-weight cache root (args.weight_cache_path()), None to always convert from the
        checkpoint (random-weight tests). text_config: HF text config for the n-gram hashing (default: the
        checkpoint's; tests pass their shrunk n-gram vocabulary). indexer_cfg: QSA indexer config of the attention
        layers (default: the model's; tests lower the budget). prefill_chunk: tokens per prefill pass and user (a
        multiple of PREFILL_CHUNK; default PREFILL_CHUNK_TOKENS, SLOT_PREFILL_CHUNK_TOKENS with slot_users).
        slot_users: one user per chip (prefill_slots / decode_slots, tt/slots.py) instead of one per mesh row.
        gdn_decode_fused: GDN decode through the fused gdn_decode op (Qwen38FlashNextDecoderLayer).
        multicore_router, gdn_decode_fused, enable_async_tp_reduce: None takes the switch of args.run_config
        (tt/run_config.py, which sets args.moe_multicore_router and args.gdn_decode_fused); log_active_config reports
        what the built model runs.
        prefix_snapshots: with slot_users, prefix caching (tt/prefix_cache.py) with a pool of this many GDN / PLE state
        snapshots per chip; 0: none."""
        run_config = getattr(args, "run_config", None) or RunConfig.from_env()
        if enable_async_tp_reduce is None:
            enable_async_tp_reduce = run_config.async_tp_reduce
        enable_async_tp_reduce = check_async_tp_reduce(slot_users, enable_async_tp_reduce)
        # The row-split prefill's most tokens per row and step: prefill_chunk when given, else PREFILL_CHUNK_TOKENS in
        # both layouts (its time follows the number of steps, so the one-user-per-chip default of 1024 would cost more).
        self.split_chunk = PREFILL_CHUNK_TOKENS if prefill_chunk is None else prefill_chunk
        # The row-split prefill's scan needs the fp32 GDN state; with bf16 (QWEN35_GDN_STATE_BF16) split_fits is False.
        self.split_state_fp32 = gdn_state_dtype() == ttnn.float32
        if prefill_chunk is None:
            prefill_chunk = SLOT_PREFILL_CHUNK_TOKENS if slot_users else PREFILL_CHUNK_TOKENS
        assert prefill_chunk > 0 and prefill_chunk % PREFILL_CHUNK == 0, f"prefill_chunk {prefill_chunk}"
        self.mesh = mesh
        self.args = args
        self.prefill_chunk = prefill_chunk
        self.rows, self.cols = mesh.shape
        self.n_layers = checkpoint.num_layers if n_layers is None else n_layers
        assert (
            0 < self.n_layers <= checkpoint.num_layers
        ), f"n_layers {n_layers}, checkpoint has {checkpoint.num_layers}"
        layers = range(self.n_layers)
        check_weight_coverage(checkpoint, layers)
        cache_dir = None if cache_dir is None else Path(cache_dir)
        self.tt_ccl = TT_CCL(mesh)
        self.async_tp_reducer = TPAsyncReducer(mesh, args.dim, tp_axis=args.tp_axis, enabled=enable_async_tp_reduce)
        g = checkpoint.globals()

        def cache(name):
            return None if cache_dir is None else str(cache_dir / name)

        # Embedding [1, 1, vocab, H/cols] per chip (row-major for ttnn.embedding).
        self.embedding = ttnn.as_tensor(
            g["tok_embeddings.weight"].to(torch.bfloat16)[None, None],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=tp_mapper(mesh, 3),
            cache_file_name=cache("tok_embeddings.weight.hshard"),
        )

        text_cfg = args.hf_config.get_text_config() if text_config is None else text_config
        self.layers = []
        for i in layers:
            ngram = None
            if i in args.ple_layer_ids:
                ngram_cfg = NGramConfig.from_args(text_cfg, ple_layer_index=args.ple_layer_ids.index(i))
                ngram = Qwen38NGramEmbedding(mesh, ngram_cfg, checkpoint)
            self.layers.append(
                Qwen38FlashNextDecoderLayer(
                    mesh,
                    args,
                    checkpoint.layer(i).sub(f"layers.{i}."),
                    i,
                    self.tt_ccl,
                    ngram=ngram,
                    cache_dir=None if cache_dir is None else cache_dir / f"layers.{i}",
                    indexer_cfg=indexer_cfg,
                    multicore_router=multicore_router,
                    gdn_decode_fused=gdn_decode_fused,
                    slot_users=self.cols if slot_users else None,
                    async_tp_reducer=self.async_tp_reducer,
                )
            )
        self.has_attention = any(not layer.is_linear for layer in self.layers)

        self.mixer = HyperConnection(
            mesh,
            args.dim,
            args.hc_count,
            args.hc_lowrank,
            g.sub("hyper_connection_mixer."),
            eps=args.norm_eps,
            combine=False,
            cache_dir=None if cache_dir is None else cache_dir / "hyper_connection_mixer",
        )

        # lm_head [1, 1, H, vocab/cols] per chip.
        self.vocab = g["output.weight"].shape[0]
        assert self.vocab % (self.cols * ttnn.TILE_SIZE) == 0, f"vocab {self.vocab} does not split into tiles"
        self.lm_head = ttnn.as_tensor(
            g["output.weight"].to(torch.bfloat16).T.contiguous()[None, None],
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=tp_mapper(mesh, 3),
            cache_file_name=cache("output.weight.vshard"),
        )
        self.position = 0
        # TEN-39: overlap host N-gram lookup with preceding decoder layers.
        # Set False for synchronous baseline measurements and debugging.
        self.enable_ngram_overlap = True
        self.slots = SlotTable(self.rows, self.cols) if slot_users else None
        # Traced decode (tt/slot_trace.py): the program variants run so far (ensure_warm), and the decode traces, while
        # which no variant that has never run may run.
        self.decode_trace = None
        self._warm_shapes = set()
        self._row_split = None  # RowSplitMesh, built on the first prefill_row_split
        # Prefix caching: the snapshot pool is allocated here, before any decode trace is captured.
        self.prefix_cache = None
        if prefix_snapshots:
            assert slot_users, "prefix caching needs slot_users=True"
            before = dram_per_chip(self.mesh)
            for layer in self.layers:
                layer.init_snapshots(prefix_snapshots)
            self.prefix_cache = PrefixSnapshotIndex(self.rows, self.cols, prefix_snapshots, align=self.prefill_chunk)
            per_entry = sum(layer.snapshot_bytes() for layer in self.layers) * self.cols
            after = dram_per_chip(self.mesh)
            # The estimate next to what the allocator reports (the pool is allocated eagerly, here).
            measured = f", allocated {(after[0] - before[0]) / 2**20:.0f} MiB" if before and after else ""
            logger.info(
                f"Prefix cache: {prefix_snapshots} state snapshots per user, estimated "
                f"{prefix_snapshots * per_entry / 2**20:.0f} MiB of DRAM per chip{measured}; {dram_line(self.mesh)}"
            )

    def reset_state(self):
        """New sequences on every row: clear the GDN / attention / PLE state of every layer."""
        for layer in self.layers:
            layer.reset_state()
        self.position = 0
        if self.prefix_cache is not None:
            self.prefix_cache.clear()

    def _check_tokens(self, tokens, what):
        """Host ids must be integers inside the embedding table: ttnn.embedding does not bound-check them."""
        assert not tokens.is_floating_point() and not tokens.is_complex(), f"{what}: token ids are {tokens.dtype}"
        vocab = self.embedding.shape[-2]
        if tokens.numel() and (tokens.min() < 0 or tokens.max() >= vocab):
            raise ValueError(f"{what}: token ids must be in [0, {vocab}), got [{tokens.min()}, {tokens.max()}]")

    def _token_ids(self, tokens):
        """Host token ids [rows, N] -> device uint32 [1, N] per mesh row (row r's ids on mesh row r)."""
        return ttnn.from_torch(
            tokens.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
        )

    def _embed(self, tokens, ids=None):
        """Host token ids [rows, N] -> initial residual [1, 1, N, 4H], row r's tokens on mesh row r. ids: the same ids
        already on device (_token_ids; a traced decode's fixed buffer, which the caller keeps)."""
        n = tokens.shape[1]
        owned = ids is None
        if owned:
            ids = self._token_ids(tokens)
        x = ttnn.embedding(ids, self.embedding, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if owned:
            ttnn.deallocate(ids)
        x = ttnn.reshape(x, (1, 1, n, x.shape[-1]))
        full = ttnn.all_gather(x, dim=3, cluster_axis=self.args.tp_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x)
        h = expand_streams(full, self.args.hc_count)
        ttnn.deallocate(full)
        return h

    def _logits(self, h):
        """Residual [1, 1, N, 4H] -> host logits [rows, N, vocab] (fp32)."""
        logits = self._logits_device(h)
        out = self._logits_host(logits)
        ttnn.deallocate(logits)
        return out

    def _logits_device(self, h):
        """Residual [1, 1, N, 4H] -> device logits (vocab sharded over each row's columns), fp32."""
        x = self.mixer.mix(h)
        logits = ttnn.linear(x, self.lm_head, dtype=ttnn.float32, compute_kernel_config=COMPUTE_LM_HEAD)
        ttnn.deallocate(x)
        return logits

    def _logits_host(self, logits):
        """Device logits (_logits_device) -> host [rows, N, vocab] (fp32). The caller keeps the device tensor."""
        out = ttnn.to_torch(
            logits, mesh_composer=ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 3))
        )
        return out.reshape(self.rows, -1, self.vocab).float()

    def _run_layers(
        self,
        h,
        mode,
        tokens,
        position=None,
        valid_len=None,
        start=0,
        runtime_kv_positions=None,
        runtime_indexer_key_positions=None,
        runtime_indexer_block_positions=None,
        **rope,
    ):
        """Run decoder layers while overlapping N-gram lookup with device execution."""
        pending = {}

        try:
            for i, layer in enumerate(self.layers):
                # Schedule lookup for the following PLE layer.
                if self.enable_ngram_overlap and i + 1 < len(self.layers):
                    next_layer = self.layers[i + 1]

                    if next_layer.ple is not None and next_layer.ngram is not None:
                        pending[i + 1] = next_layer.ngram.start_lookup(
                            tokens,
                            previous_context=next_layer.ple_state.token_context,
                        )

                ple_ids = tokens if layer.ple is not None else None

                kwargs = dict(
                    mode=mode,
                    position=position,
                    ple_input_ids=ple_ids,
                    chunk_size=PREFILL_CHUNK,
                    valid_len=valid_len,
                    start=start,
                    runtime_kv_positions=runtime_kv_positions,
                    runtime_indexer_key_positions=runtime_indexer_key_positions,
                    runtime_indexer_block_positions=runtime_indexer_block_positions,
                    **rope,
                )

                future = pending.pop(i, None)
                if future is not None:
                    kwargs["pending_ngram"] = future

                out = layer.forward(h, **kwargs)

                if out is not h:
                    ttnn.deallocate(h)

                h = out

            return h

        except BaseException:
            for future in pending.values():
                future.cancel()
            raise

    def prefill_with_controller(
        self,
        tokens,
        controller,
        inputs,
        cache_capacity,
        valid_tokens=None,
    ):
        """Execute chunked prefill using the controller.

        This is an opt-in experimental entry point. It returns a list
        of chunk results, rather than promising the public prefill()
        output contract.

        The existing prefill() implementation remains unchanged.
        """
        import torch

        if controller.model is not self:
            raise ValueError("controller belongs to a different model")
        if inputs.model is not self:
            raise ValueError("persistent inputs belong to a different model")
        if inputs.chunk_size != controller.chunk_size:
            raise ValueError("persistent inputs and controller disagree")

        tokens = torch.as_tensor(tokens, dtype=torch.long)

        if tokens.ndim != 2 or tokens.shape[0] != self.rows:
            raise ValueError(f"expected token shape [{self.rows}, sequence_length], " f"got {tuple(tokens.shape)}")

        if controller.position_tracker.position != 0:
            raise RuntimeError("controller must be reset before prefill")

        # Validate the complete execution plan before touching model state.
        controller.execution_plan(
            total_tokens=tokens.shape[1],
            cache_capacity=cache_capacity,
            valid_tokens=valid_tokens,
        )

        self.reset_state()

        try:
            return controller.run_sequence(
                tokens,
                inputs,
                cache_capacity=cache_capacity,
                valid_tokens=valid_tokens,
            )
        except Exception:
            # Device caches may have been partially modified.
            # Invalidate the controller and reset model state.
            controller.release()
            self.reset_state()
            raise

    def prefill(self, tokens, last_only=True, valid_len=None):
        """Prefill a new sequence on every row. tokens [rows, T] host ids, T a multiple of PREFILL_CHUNK
        -> host logits [rows, vocab] of the last real token, or [rows, T, vocab] with last_only=False.
        valid_len: the prompt is tokens[:, :valid_len], right-padded to T (None: all T are real). The padding stays
        out of the real tokens' outputs and of the decode state, and decode continues at position valid_len.
        The prompt goes through the layers in chunks of prefill_chunk tokens, each continuing the state the previous
        one left (GDN recurrent / conv state, attention KV and indexer key caches, PLE n-gram context)."""
        tokens = torch.as_tensor(tokens)
        assert tokens.dim() == 2, f"prefill tokens must be [rows, T], got shape {tuple(tokens.shape)}"
        assert tokens.shape[0] == self.rows, f"one prompt per mesh row: {tokens.shape[0]} != {self.rows}"
        self._check_tokens(tokens, "prefill")
        t = tokens.shape[1]
        n = t if valid_len is None else int(valid_len)
        assert t % PREFILL_CHUNK == 0, f"prefill length {t} is not a multiple of {PREFILL_CHUNK}"
        assert t - PREFILL_CHUNK < n <= t, f"valid_len {n} of a {t}-token prefill: pad by less than a chunk"
        assert t <= self.args.max_seq_len, f"prefill length {t} > max_seq_len {self.args.max_seq_len}"
        assert n < self.args.max_seq_len, f"prompt length {n} >= max_seq_len {self.args.max_seq_len}"
        # Clears every layer and sets position 0: until the last chunk completes, decode refuses to run.
        self.reset_state()
        logits = []
        for start in range(0, t, self.prefill_chunk):
            end = min(start + self.prefill_chunk, t)
            # Only the last chunk holds padding; GDN takes its trace-safe full-chunk path when nothing is padded.
            chunk_valid = n - start if end == t and n < t else None
            h = self._prefill_chunk(tokens[:, start:end], start, chunk_valid)
            if last_only and end < t:
                ttnn.deallocate(h)
                continue
            if last_only:
                last = ttnn.slice(h, (0, 0, n - start - 1, 0), (1, 1, n - start, h.shape[-1]))
                ttnn.deallocate(h)
                h = last
            logits.append(self._logits(h))
            ttnn.deallocate(h)
        self.position = n
        return logits[-1][:, -1] if last_only else torch.cat(logits, dim=1)

    def _prefill_chunk(
        self,
        tokens,
        start,
        valid_len=None,
        token_ids=None,
        runtime_kv_positions=None,
        runtime_indexer_key_positions=None,
        runtime_indexer_block_positions=None,
        precomputed_rope=None,
    ):
        """The tokens [rows, N] at positions start .. start + N - 1 through every layer -> residual [1, 1, N, 4H].
        valid_len: the first valid_len of the N tokens are real, the rest right padding (the last chunk only)."""
        rope = {}
        owns_rope = precomputed_rope is None

        if precomputed_rope is not None:
            rope = precomputed_rope
        elif self.has_attention:
            rope["cos"], rope["sin"] = self.args.rope_tables.prefill(self.mesh, tokens.shape[1], start=start)

        try:
            print("TRACE_DEBUG: before embedding/layers", flush=True)
            return self._run_layers(
                self._embed(tokens, ids=token_ids),
                "prefill",
                tokens,
                valid_len=valid_len,
                start=start,
                runtime_kv_positions=runtime_kv_positions,
                runtime_indexer_key_positions=runtime_indexer_key_positions,
                runtime_indexer_block_positions=runtime_indexer_block_positions,
                **rope,
            )
        finally:
            if owns_rope:
                for r in rope.values():
                    ttnn.deallocate(r)

    def prefill_chunk_persistent(self, tokens, start, inputs, valid_len=None):
        """Execute a chunk eagerly using persistent device token IDs.

        reference path for validating trace input buffers.
        The caller owns the returned residual.
        """
        tokens = torch.as_tensor(tokens, dtype=torch.long)

        if inputs.model is not self:
            raise ValueError("prefill inputs belong to another model")

        if tuple(tokens.shape) != (self.rows, inputs.chunk_size):
            raise ValueError(f"expected [{self.rows}, {inputs.chunk_size}], " f"got {tuple(tokens.shape)}")

        inputs.update(tokens, start, valid_len)
        inputs.update_runtime_indexer_positions(start)
        inputs.update_runtime_kv_positions(start)

        return self._prefill_chunk(
            tokens,
            start,
            valid_len=valid_len,
            token_ids=inputs.token_ids,
            runtime_kv_positions=inputs.runtime_kv_positions,
            runtime_indexer_key_positions=inputs.runtime_indexer_key_positions,
            runtime_indexer_block_positions=inputs.runtime_indexer_block_positions,
        )

    def prefill_one_prompt(self, tokens, min_split_tokens=None):
        """Prefill ONE prompt on all mesh rows by the faster path -> host logits [vocab] of its last token; every row
        then holds the prompt's state (decode the same token on every row).
        - prompts longer than min_split_tokens: prefill_row_split (each row computes 1/rows of the tokens);
        - shorter ones: prefill_copied (every row computes the whole prompt).
        min_split_tokens: default prefill_chunk. Up to one prefill chunk the copied prefill is a single pass, and
        untraced it is faster than the split's one step with its cross-row work (48 layers, Galaxy, 2026-11-06: 1K
        tokens 1.8 s copied vs 2.3 s row-split); from two chunks on the split wins (4K: 1.5x, 8K: 3.0x, 32K: 6.0x)."""
        # Both paths reset every user's state: reject the slot layout before either of them runs.
        self._require_row_layout("prefill_one_prompt")
        tokens = torch.as_tensor(tokens).reshape(-1)
        threshold = self.prefill_chunk if min_split_tokens is None else min_split_tokens
        if tokens.numel() > threshold and self.split_fits(tokens.numel()):
            return self.prefill_row_split(tokens)
        return self.prefill_copied(tokens)

    def _require_row_layout(self, what):
        """The one-prompt prefills (copied and row-split) need the one-user-per-row layout: in the slot layout they
        would reset the other users' state before failing."""
        if self.slots is not None:
            raise ValueError(f"{what} needs the one-user-per-row layout (slot_users=False); use prefill_slots")

    def _qsa_budget(self):
        """The QSA budget of the attention layers (None: no attention layer)."""
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        return attention[0].indexer.cfg.budget if attention else None

    def row_split_unsupported(self):
        """Why the row-split prefill can never run on this model, whatever the prompt: 'bf16_gdn_state' (its scan needs
        the fp32 GDN state) or 'qsa_budget' (the budget is not a multiple of rows * 128 tokens); None when it can, for a
        prompt that fits (split_fits)."""
        if not self.split_state_fp32:
            return "bf16_gdn_state"
        budget = self._qsa_budget()
        if budget is not None and not budget_fits_rows(budget, self.rows):
            return "qsa_budget"
        return None

    def split_fits(self, n):
        """Whether an n-token prompt can take the row-split prefill (row_split.row_split_fits): the GDN state is fp32,
        the QSA budget is a multiple of rows * 128 tokens, and the last step, padded to rows * 128-token chunks, ends
        inside max_seq_len. Otherwise prefill_one_prompt takes the copied prefill, and the vLLM class prefill_slots."""
        return self.split_state_fp32 and row_split_fits(
            n, self.rows, self.split_chunk, self.args.max_seq_len, dense_limit=self._qsa_budget()
        )

    def _row_split_plan(self, n):
        """The row-split steps of an n-token prompt (row_split.plan_row_split with this model's QSA budget)."""
        return plan_row_split(n, self.rows, self.split_chunk, dense_limit=self._qsa_budget())

    def prefill_copied(self, tokens):
        """Prefill ONE prompt with a copy on every mesh row (prefill(), right-padded to a multiple of PREFILL_CHUNK)
        -> host logits [vocab] of its last token."""
        self._require_row_layout("prefill_copied")
        tokens = torch.as_tensor(tokens).reshape(-1)
        self._check_tokens(tokens, "prefill_copied")
        n = tokens.numel()
        t = -(-n // PREFILL_CHUNK) * PREFILL_CHUNK
        padded = torch.zeros(t, dtype=torch.long)
        padded[:n] = tokens
        rows = padded[None].expand(self.rows, t).contiguous()
        return self.prefill(rows, valid_len=n if n < t else None)[0]

    def prefill_row_split(self, tokens):
        """Prefill ONE prompt on all mesh rows together (tt/row_split.py): each row computes 1/rows of the tokens, and
        every row ends with the whole prompt's state, as after prefill() with the prompt copied to every row. Decode
        then continues as usual (the same token on every row).
        tokens: host ids [n] (or [1, n]) -> host logits [vocab] of the prompt's last token."""
        self._require_row_layout("prefill_row_split")
        tokens = torch.as_tensor(tokens).reshape(-1)
        self._check_tokens(tokens, "prefill_row_split")
        n = tokens.numel()
        budget = self._qsa_budget()
        if budget is not None and not budget_fits_rows(budget, self.rows):
            raise ValueError(
                f"prefill_row_split: QSA budget {budget} is not a multiple of {self.rows} rows x 128 tokens "
                "(prefill_one_prompt takes the copied prefill)"
            )
        steps = self._row_split_plan(n)
        end = steps[-1].end
        assert (
            end <= self.args.max_seq_len
        ), f"row-split prefill to {end} positions > max_seq_len {self.args.max_seq_len}"
        assert n < self.args.max_seq_len, f"prompt length {n} >= max_seq_len {self.args.max_seq_len}"
        self.reset_state()
        logits = self._run_row_split(tokens, steps)
        self.position = n
        return logits

    def prefill_slot_split(self, slot, tokens):
        """Prefill ONE new user into `slot` (one user per chip, tt/slots.py) with the row split: every mesh row
        computes 1/rows of the prompt (as prefill_row_split), and the user's state ends in its slot (the KV and QSA
        caches of its chip, its GDN state, PLE conv history and n-gram context), so decode_slots continues it.
        tokens: host ids [n] -> host logits [vocab] of the prompt's last token.

        The split runs on every chip: it overwrites every chip's attention caches and the GDN / PLE state of the user's
        column on every mesh row. So no other slot may be in use: a live user in another slot is refused (ValueError,
        before any state changes); free the slots of finished users first (Qwen38FlashNextForCausalLM frees the slots
        vLLM no longer holds). A live user in `slot` itself is replaced."""
        table = self.slots
        assert table is not None, "prefill_slot_split needs slot_users=True"
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        self._check_tokens(tokens, f"prefill_slot_split slot {slot}")
        n = tokens.numel()
        assert 0 < n < self.args.max_seq_len, f"slot {slot}: prompt of {n} tokens"
        # Before any state changes: a prompt the split cannot take must leave every slot as it was.
        if not self.split_fits(n):
            raise ValueError(
                f"slot {slot}: a {n}-token prompt cannot take the row split (split_fits); use prefill_slots"
            )
        in_use = [s for s in range(table.n_slots) if s != slot and bool(table.live[table.chip(s)])]
        if in_use:
            raise ValueError(
                f"slot {slot}: the row split overwrites every chip's state, but slots {in_use} hold live users; free "
                f"them first"
            )
        steps = self._row_split_plan(n)
        r, c = table.chip(slot)
        # Before anything of the prefill runs (begin_slot_split included).
        keys = self.ensure_warm(self._split_programs(steps, n, c))
        programs = self._program_count()
        index = getattr(self, "prefix_cache", None)
        if index is not None:
            # From here the split writes every chip's attention caches (a failed split too): no chip's KV holds what the
            # index recorded, and a snapshot restored over it would resume on the wrong KV.
            index.overwritten()
        table.start([slot])
        begun = []
        try:
            for layer in self.layers:
                begun.append(layer)
                layer.begin_slot_split(c)
            logits = self._run_row_split(tokens, steps)
        except BaseException:
            # The original error is the one raised; a cleanup failure is only logged. The slot never holds a user.
            for err in self._end_slot_split(begun, c, completed=False):
                logger.error(f"prefill_slot_split slot {slot}: cleanup after the failed split also failed: {err!r}")
            table.free(slot)
            raise
        errors = self._end_slot_split(begun, c, completed=True)
        if errors:
            table.free(slot)
            raise errors[0]
        table.position[r, c] = n
        if index is not None:  # the user's chip holds its prompt (no snapshots: the split saves none)
            index.commit((r, c), tokens)
            index.record(0, n)
        self._mark_warm(keys)
        self._check_no_new_programs(programs, "prefill_slot_split")
        return logits

    @staticmethod
    def _end_slot_split(layers, c, completed):
        """end_slot_split on every layer, each on its own (one failing does not stop the others) -> their errors."""
        errors = []
        for layer in layers:
            try:
                layer.end_slot_split(c, completed=completed)
            except Exception as err:  # noqa: BLE001 - collected, raised or logged by the caller
                errors.append(err)
        return errors

    def _split_programs(self, steps, n, c):
        """Warm keys (ensure_warm) of a prefill_slot_split: the slot hooks differ by the column; a step's ops by its
        tokens per row, whether it is the first or the last, and its QSA indexer shape (dense, or sparse over a power of
        two of block columns: SlotQSAIndexer.split_shape). Not by where the step starts (the KV rows are written at a
        device position) nor where the prompt ends (the last token's row, GDN conv window and PLE history are picked by
        one-hot inputs), so a prompt of a length never seen runs no new program."""
        return {("split_slot", c)} | {key for key, _ in self._split_step_keys(steps)}

    def _split_step_keys(self, steps):
        """[(warm key, step index)] of the steps of a row-split plan (_split_programs)."""
        indexer = self._indexer()
        out = []
        for i, plan in enumerate(steps):
            qsa = indexer.split_shape(plan) if indexer is not None else None
            out.append((("split", plan.chunk, i == 0, i == len(steps) - 1, qsa), i))
        return out

    def serving_split_keys(self):
        """The warm keys of every prefill_slot_split serving can make -> {key: (prompt length, step index)}, one prompt
        whose plan has a step of that key (its last step padded: the padded step runs a superset of the ops). A plan
        only changes where the prompt crosses a multiple of rows * ROW_ALIGN tokens, so one length per such span covers
        every plan. Empty when the split does not fit this model (split_fits)."""
        span = self.rows * ROW_ALIGN
        keys = {}
        for n in range(1, self.args.max_seq_len, span):
            if not self.split_fits(n):
                continue
            for key, i in self._split_step_keys(self._row_split_plan(n)):
                keys.setdefault(key, (n, i))
        return keys

    def _run_row_split(self, tokens, steps):
        """The steps of a row-split prefill of tokens [n] from a fresh state -> host logits [vocab] of the last token."""
        n = tokens.numel()
        if self._row_split is None:
            self._row_split = RowSplitMesh(self.mesh)
        logits = None
        try:
            for i, plan in enumerate(steps):
                step = RowSplitStep(
                    self._row_split, plan, n, is_first=i == 0, is_last=i == len(steps) - 1, tokens=tokens
                )
                try:
                    h = self._prefill_split_step(step)
                    if step.is_last:
                        last = self._split_last_token(h, step)
                        ttnn.deallocate(h)
                        logits = self._logits(last)[step.last_row, -1]  # [rows, 1, vocab] -> the last token's row
                        ttnn.deallocate(last)
                    else:
                        ttnn.deallocate(h)
                finally:
                    step.close()
        finally:
            # As prefill_slots: a decode trace replayed after the split may overwrite what the indexers keep.
            _free_prefill_caches([layer.attention for layer in self.layers if not layer.is_linear])
        return logits

    @staticmethod
    def _split_last_token(h, step):
        """The residual row of each mesh row's token last_valid - 1 (on the row holding it, the prompt's last token):
        h [1, 1, C, 4H] -> [1, 1, 1, 4H], picked by a one-hot input rather than slice bounds, so the program is the same
        wherever the prompt ends."""
        sel = step.window_select(1, h.shape[-2], step.last_valid - 1)
        return RowSplitMesh.select_rows(sel, h)

    def _prefill_split_step(self, step, n_layers=None):
        """One row-split step through every layer (the first n_layers: warm-up) -> residual [1, 1, C, 4H] (row r: its
        chunk)."""
        row_ids = step.row_ids()
        rope = {}
        if self.has_attention:
            cos, sin = self.args.rope_tables.host(step.positions().reshape(-1))
            shape = (self.rows, 1, step.chunk, self.args.rope_tables.dim)
            rope["cos"] = self._row_split.put_rows(cos.reshape(shape), ttnn.bfloat16)
            rope["sin"] = self._row_split.put_rows(sin.reshape(shape), ttnn.bfloat16)
        try:
            h = self._embed(row_ids)
            for layer in self.layers[:n_layers]:
                out = layer.forward(
                    h,
                    mode="prefill",
                    ple_input_ids=row_ids if layer.ple is not None else None,
                    chunk_size=PREFILL_CHUNK,
                    split=step,
                    **rope,
                )
                ttnn.deallocate(h)
                h = out
            return h
        finally:
            for r in rope.values():
                ttnn.deallocate(r)

    def decode(self, tokens):
        """One decode step on every row. tokens [rows] host ids (the token at self.position)
        -> host logits [rows, vocab]."""
        tokens = torch.as_tensor(tokens)
        shape = tuple(tokens.shape)
        assert shape in ((self.rows,), (self.rows, 1)), f"decode tokens must be [{self.rows}], got shape {shape}"
        self._check_tokens(tokens, "decode")
        tokens = tokens.reshape(self.rows, 1)
        position = self.position
        assert position > 0, "decode needs a prefill first (none yet, or the last prefill / decode failed)"
        assert position < self.args.max_seq_len, f"position {position} reached max_seq_len"
        # The layers update their GDN / attention / PLE state in place: invalidate the sequence until the step
        # completes, so a failure part way requires a new prefill (which resets every layer).
        self.position = 0
        rope = {}
        if self.has_attention:
            pos = torch.tensor([position], dtype=torch.int32)
            rope["cos"], rope["sin"] = self.args.rope_tables.decode(self.mesh, pos)
            rope["position_tensor"] = ttnn.from_torch(
                pos, dtype=ttnn.int32, device=self.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
            )
        try:
            h = self._run_layers(self._embed(tokens), "decode", tokens, position=position, **rope)
        finally:
            for r in rope.values():
                ttnn.deallocate(r)
        logits = self._logits(h)
        ttnn.deallocate(h)
        self.position = position + 1
        return logits[:, -1]

    # ------------------------------------------------------------------------------------- one user per chip
    def prefill_slots(self, prompts, all_logits=False, start=0, save_at=None):
        """New users {slot: token ids [L]} (tt/slots.py: slot cols * r + c is chip (r, c)), prefilled together from
        position `start`; every other slot keeps its state. -> {slot: logits [vocab] of its last prompt token}, or with
        all_logits {slot: logits [L - start, vocab] of every prompt token it computes} (tests: ~1 MB of host logits per
        token and user). Their prompts go through the layers in passes of at most prefill_chunk tokens per user (a
        multiple of PREFILL_CHUNK, ending at multiples of prefill_chunk), user c's tokens in segment c of its mesh row;
        a user drops out after its last token.

        Prefix caching (prefix_cache, plan_prefix_resume): start > 0 resumes every prompt at that position from the
        chip's snapshot there (its KV holds the tokens before it); save_at {slot: {position: kinds}} (ResumePlan.saves;
        an iterable of positions also does) snapshots a user's state at those positions (passes also end there)."""
        table = self.slots
        assert table is not None, "prefill_slots needs slot_users=True"
        assert prompts, "no prompts"
        index = getattr(self, "prefix_cache", None)
        save_at = {
            s: {int(q): set(ps[q]) if isinstance(ps, dict) else set() for q in ps}
            for s, ps in (save_at or {}).items()
            if ps
        }
        assert index is not None or (start == 0 and not save_at), "resume / snapshot without prefix_snapshots"
        align = self.prefill_chunk  # the index's alignment: resumed passes are the passes of a prefill from 0
        assert start % align == 0, f"resume at {start}, not a multiple of {align}"
        prompts = {s: torch.as_tensor(p, dtype=torch.long).flatten() for s, p in prompts.items()}
        for s, p in prompts.items():
            self._check_tokens(p[None], f"prefill slot {s}")
            assert start < p.numel() < self.args.max_seq_len, f"slot {s}: prompt of {p.numel()} tokens from {start}"
            for q in save_at.get(s, ()):
                assert start < q <= p.numel() and q % align == 0, f"slot {s}: snapshot at {q}"
        lengths = table.grid({s: p.numel() for s, p in prompts.items()}, 0)
        new = table.grid({s: 1 for s in prompts}, 0).bool()
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        ratio = attention[0].indexer.cfg.compress_ratio if attention else 4  # the QSA block size
        total = int(lengths.max())
        logits = {}
        every = {s: [] for s in prompts}
        passes = self._slot_passes(start, total)
        # Resumed users take their state from the chip's snapshot at start (entry per slot); the others start over.
        resume = {}
        if start:
            for s, p in prompts.items():
                chip = table.chip(s)
                assert index.held(chip, p) >= start, f"slot {s}: the chip's KV does not hold the first {start} tokens"
                resume[s] = index.find(chip, start)
                assert resume[s] is not None, f"slot {s}: no snapshot at {start}"
        # Before anything of the prefill runs (restart_users included).
        keys = self.ensure_warm(
            self._prefill_programs(passes, lengths, new, all_logits, resumed=bool(resume), saves=save_at)
        )
        programs = self._program_count()
        table.start(prompts)
        if index is not None:
            for s, p in prompts.items():
                index.begin(table.chip(s), p)
        if resume:
            for s in resume:
                index.use(table.chip(s), start)
            self._restore_snapshots(resume, {s: p[start - self._ngram_context() : start] for s, p in prompts.items()})
        else:
            for layer in self.layers:
                layer.restart_users(new)
        try:
            for begin, n in passes:
                valid = (lengths - begin).clamp(0, n) * new
                ends = new & (lengths > begin) & (lengths <= begin + n)
                ids = torch.zeros(self.rows, self.cols, n, dtype=torch.long)
                for s, p in prompts.items():
                    r, c = table.chip(s)
                    v = int(valid[r, c])
                    ids[r, c, :v] = p[begin : begin + v]
                chunk = PrefillChunk.build(self.mesh, begin, n, valid, ends, ratio)
                cos, sin = self.args.rope_tables.prefill(self.mesh, n, start=begin)
                step = SlotPass("prefill", ids, valid, cos=cos, sin=sin, chunk=chunk)
                try:
                    h = self._run_slot_layers(step)
                finally:
                    chunk.free()
                    ttnn.deallocate(cos)
                    ttnn.deallocate(sin)
                if all_logits:
                    self._collect_all_logits(h, valid, n, every)
                elif ends.any():
                    # The last prompt token of every user that ends here: row c * n + valid - 1 of its mesh row.
                    sel = torch.zeros(self.rows, 1, self.cols, self.cols * n)
                    for r, c in ends.nonzero().tolist():
                        sel[r, 0, c, c * n + int(valid[r, c]) - 1] = 1.0
                    last = self._pick_rows(h, sel)
                    out = self._logits(last)  # [rows, cols, vocab]
                    ttnn.deallocate(last)
                    for r, c in ends.nonzero().tolist():
                        logits[r * self.cols + c] = out[r, c]
                ttnn.deallocate(h)
                self._save_snapshots({s: (begin + n, qs[begin + n]) for s, qs in save_at.items() if begin + n in qs})
        finally:
            _free_prefill_caches(attention)
        table.position[new] = lengths[new]
        self._mark_warm(keys)
        if index is not None:
            for s, p in prompts.items():
                index.commit(table.chip(s), p)
                index.record(start, p.numel() - start)
        self._check_no_new_programs(programs, "prefill_slots")
        if all_logits:
            return {s: torch.cat(parts) for s, parts in every.items()}
        return logits

    def _slot_passes(self, start, total):
        """(begin, n) of every prefill pass from `start` (a multiple of prefill_chunk) to `total` tokens: the passes of
        a prefill from 0 (prefill_passes) from start on, so a resume runs no program variant a prefill from 0 does not.
        A snapshot position (a multiple of prefill_chunk, or the end) is where a pass ends."""
        assert start % self.prefill_chunk == 0, f"pass start {start}, not a multiple of {self.prefill_chunk}"
        return [(begin, n) for begin, n in prefill_passes(total, self.prefill_chunk) if begin >= start]

    def plan_prefix_resume(self, slot, tokens, cached):
        """Prefix caching: where the prompt `tokens` of the new user in `slot` resumes, of which vLLM has `cached`
        tokens, and the positions its prefill snapshots (prefix_cache.ResumePlan). Without prefix_snapshots: from 0."""
        return plan_resume(self.prefix_cache, self.slots.chip(slot), tokens, cached)

    def _ngram_context(self):
        """Tokens of a PLE n-gram context (ngram_size - 1); 0 without PLE layers."""
        for layer in self.layers:
            if layer.ple is not None:
                return layer.ngram.cfg.ngram_size - 1
        return 0

    def _by_entry(self, entries):
        """{slot: pool entry} -> {(column, entry): bool [rows]}: one masked copy per group."""
        groups = {}
        for s, e in entries.items():
            r, c = self.slots.chip(s)
            groups.setdefault((c, e), torch.zeros(self.rows, dtype=torch.bool))[r] = True
        return groups

    def _restore_snapshots(self, entries, contexts):
        """Resumed users {slot: pool entry}: their GDN / PLE state from the snapshot, their n-gram context from the
        prompt (contexts {slot: the tokens before the resume position})."""
        for (c, e), rows in self._by_entry(entries).items():
            for layer in self.layers:
                layer.restore_snapshot(c, rows, e)
        for c in range(self.cols):
            ctx = {}
            for s, t in contexts.items():
                r, col = self.slots.chip(s)
                if col == c:
                    ctx[r] = t
            if ctx:
                for layer in self.layers:
                    layer.resume_ngram(c, ctx)

    def _save_snapshots(self, at):
        """Snapshot the users {slot: (position, kinds)} whose prefill just reached that position (an entry of the
        chip's pool each, prefix_cache)."""
        if not at:
            return
        index = self.prefix_cache
        chips = {s: self.slots.chip(s) for s in at}
        entries = {s: index.reserve(chips[s], q) for s, (q, _) in at.items()}
        for (c, e), rows in self._by_entry(entries).items():
            for layer in self.layers:
                layer.save_snapshot(c, rows, e)
        for s, (q, kinds) in at.items():  # valid only once every layer wrote its state (an exception leaves none)
            index.complete(chips[s], entries[s], q, kinds)

    def _prefill_programs(self, passes, lengths, new, all_logits, resumed=False, saves=None):
        """Warm keys (ensure_warm) of every program variant a prefill_slots call runs. The per-user ops of the GDN and
        the PLE (state slices and writes of user c, the per-row masks of a chunk of n tokens, the waiting rows' conv
        window) differ by column, chunk length and whether a row of the column waits; the attention, MoE and
        hyper-connections only by n; the QSA indexer by the start too (SlotQSAIndexer.prefill_shape); the logits by n and
        whether a prompt ends in the pass. A resume restores the users' snapshots instead of restarting them; saves
        {slot: positions}: the snapshot copies."""
        columns = [c for c in range(self.cols) if new[:, c].any()]
        if resumed:
            keys = {("snapshot_restore", c) for c in columns}
        else:
            # Restarting a column's PLE clears its users' conv history, which exists only after the column's first
            # prefill (one tensor per row when the row's users are batched): the first restart runs other programs.
            keys = {("restart", c, self._ple_history_kept(c)) for c in columns}
        keys |= {("snapshot_save", self.slots.chip(s)[1]) for s, qs in (saves or {}).items() if qs}
        indexer = self._indexer()
        for start, n in passes:
            valid = (lengths - start).clamp(0, n) * new
            ends = new & (lengths > start) & (lengths <= start + n)
            keys.add(("prefill", n))
            if indexer is not None:
                keys.add(indexer.prefill_shape(start, n))
            for c in range(self.cols):
                if valid[:, c].any():
                    keys.add(("prefill_user", c, n, bool((valid[:, c] == 0).any())))
                    if all_logits:
                        keys.add(("all_logits", c, n))
                else:  # its segments are filled with zeros (decoder_layer _join)
                    keys.add(("idle_user", n))
            if ends.any() and not all_logits:
                keys.add(("last_logits", n))
        return keys

    def _ple_history_kept(self, c):
        """Whether column c's PLE conv history exists (restart_users then clears the new users' rows of it)."""
        for layer in self.layers:
            if layer.ple is not None:
                if getattr(layer, "ple_history", None) is not None:
                    return True
                return layer.ple_states[c].conv_history is not None
        return False

    def _program_count(self):
        """Programs in the device's program cache (None if the device does not report it)."""
        count = getattr(self.mesh, "num_program_cache_entries", None)
        return None if count is None else count()

    def _check_no_new_programs(self, before, what):
        """Safety net for ensure_warm: a call that compiled programs while a decode trace exists missed a variant in
        its warm keys (the next replay could wedge the device's fetch queue). Fails loudly."""
        after = self._program_count()
        if before is None or after is None or after == before:
            return
        if self.decode_trace is not None and self.decode_trace.traces:
            raise AssertionError(
                f"{what} compiled {after - before} new program(s) while a decode trace existed: a warm key is "
                "missing (Qwen38FlashNextModel.ensure_warm)"
            )

    def _collect_all_logits(self, h, valid, n, every):
        """The logits of every valid token of the pass: segment c of each mesh row, column by column."""
        for c in range(self.cols):
            if not valid[:, c].any():
                continue
            sel = torch.zeros(self.rows, 1, n, self.cols * n)
            sel[:, 0, torch.arange(n), c * n + torch.arange(n)] = 1.0
            seg = self._pick_rows(h, sel)
            out = self._logits(seg)  # [rows, n, vocab]
            ttnn.deallocate(seg)
            for r in range(self.rows):
                v, s = int(valid[r, c]), r * self.cols + c
                if v and s in every:
                    every[s].append(out[r, :v])

    def warm_prefix_snapshots(self):
        """Run the snapshot save / restore programs of every column (prefix caching) with no row selected: no state
        changes. Part of warm_up_prefill: a variant first run while the decode traces exist fails (ensure_warm)."""
        if self.prefix_cache is None:
            return
        none = torch.zeros(self.rows, dtype=torch.bool)
        for c in range(self.cols):
            for layer in self.layers:
                layer.save_snapshot(c, none, 0)
                layer.restore_snapshot(c, none, 0)
        self._mark_warm({(k, c) for c in range(self.cols) for k in ("snapshot_save", "snapshot_restore")})

    def ensure_warm(self, shapes):
        """Before running ops of these program variants (prefill_slots: _prefill_programs; decode: {("decode",
        width)}): none of them may be new while a decode trace exists. Compiling and running new programs between trace
        replays wedges the device's fetch queue (the hang upstream Gemma-4 avoids by warming its prefill buckets before
        any decode trace, GH #49083), and the traces are never released while serving, so every variant runs before the
        first capture (warm_up_prefill, SlotDecodeTrace.capture_all); a variant they miss fails here, before it runs.
        The keys must cover every Python branch that picks different ops or shapes; _check_no_new_programs reports
        one that does not. Only checks: the caller marks the keys warm (_mark_warm) once its ops have run, so a call
        that fails part way leaves them unwarmed and a retry (of the warm-up too) runs them again. -> the keys."""
        shapes = set(shapes)
        new = shapes - self._warm_shapes
        if new and self.decode_trace is not None and self.decode_trace.traces:
            raise RuntimeError(
                f"{len(new)} program variant(s) never ran before the decode traces were captured, e.g. "
                f"{sorted(map(repr, new))[:3]}: the warm-up (Qwen38FlashNextModel.warm_up_prefill before "
                "SlotDecodeTrace.capture_all) misses them"
            )
        return shapes

    def _mark_warm(self, shapes):
        """These program variants have run (after the call that ensure_warm checked them for succeeded)."""
        self._warm_shapes |= set(shapes)

    def _indexer(self):
        """The QSA indexer of the first attention layer, its caches allocated (its prefill_shape and the decode widths
        are the same for every attention layer), or None without attention layers."""
        for layer in self.layers:
            if not layer.is_linear:
                layer.attention.reset_state()  # allocates the caches on first use
                return layer.attention.indexer
        return None

    def serving_prefill_keys(self):
        """The warm keys (_prefill_programs) of every prefill_slots call serving can make: any prompts shorter than
        max_seq_len in any slots, once every column has had a user (all_logits, a test-only option, is not served);
        and of every prefill_slot_split (serving_split_keys, the slot hooks of every column)."""
        lengths = sorted(
            {
                -(-n // PREFILL_CHUNK) * PREFILL_CHUNK
                for n in warm_prefill_lengths(self.prefill_chunk, self.args.max_seq_len)
            }
        )
        waits = (False, True) if self.rows > 1 else (False,)
        keys = {("restart", c, True) for c in range(self.cols)}
        for n in lengths:
            keys |= {("prefill", n), ("last_logits", n)}
            keys |= {("prefill_user", c, n, w) for c in range(self.cols) for w in waits}
            if self.cols > 1:
                keys.add(("idle_user", n))
        indexer = self._indexer()
        if indexer is not None:
            keys |= {indexer.prefill_shape(s, n) for s, n in serving_passes(self.prefill_chunk, self.args.max_seq_len)}
        split = self.serving_split_keys()
        if split:  # the row split of a single request (Qwen38FlashNextForCausalLM.use_row_split), into any column
            keys |= set(split) | {("split_slot", c) for c in range(self.cols)}
        if getattr(self, "prefix_cache", None) is not None:  # prefix caching: a resume restores, a prefill saves
            keys |= {(k, c) for c in range(self.cols) for k in ("snapshot_restore", "snapshot_save")}
        return keys

    def warm_up_prefill(self):
        """Run every program variant a serving prefill can (serving_prefill_keys) before any decode trace is captured,
        so that no prefill in between replays compiles a program (ensure_warm). Per-user variants: dummy prefills of
        one pass per length (warm_prefill_calls); the QSA indexer's variants of the later chunks of long prompts: one
        pass of the layers up to the first attention layer per variant (_warm_qsa_pass) instead of the whole prompt.
        Row split (prefill_slot_split, a single request): a one-step split into every column (the slot hooks), then one
        pass per step variant (_warm_split_step). Prefix caching: the snapshot save / restore of every column
        (warm_prefix_snapshots; a resume runs the passes of a prefill from 0, already warm). Runs before any user (it
        prefills slots and frees them again). -> {"prefill_calls", "qsa_passes", "split_passes", "seconds"}"""
        table = self.slots
        assert table is not None, "warm_up_prefill needs slot_users=True"
        assert not table.live.any(), "warm_up_prefill runs before any user: it prefills dummy prompts into the slots"
        assert self.decode_trace is None or not self.decode_trace.traces, "warm_up_prefill runs before any capture"
        t0 = time.perf_counter()
        calls = warm_prefill_calls(self.rows, self.cols, self.prefill_chunk, self.args.max_seq_len)
        qsa = {}  # QSA variant -> the first pass that runs it
        indexer = self._indexer()
        if indexer is not None:
            for start, n in serving_passes(self.prefill_chunk, self.args.max_seq_len):
                qsa.setdefault(indexer.prefill_shape(start, n), (start, n))
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        runs = split_runs = 0
        try:
            for prompts in calls:
                self.prefill_slots({s: torch.zeros(n, dtype=torch.long) for s, n in prompts.items()})
                table.live[:] = False
            for key, (start, n) in qsa.items():
                if key in self._warm_shapes:
                    continue
                self.ensure_warm({key})
                try:
                    self._warm_qsa_pass(start, n)
                finally:
                    _free_prefill_caches(attention)
                self._mark_warm({key})  # only once its pass has run: a failed pass runs again on a retry
                runs += 1
            split = self.serving_split_keys()
            if split:
                for c in range(self.cols):  # the slot hooks of every column, with a whole one-step split
                    if ("split_slot", c) not in self._warm_shapes:
                        self.prefill_slot_split(c, torch.zeros(1, dtype=torch.long))
                        table.live[:] = False
                        split_runs += 1
            for key, (n, i) in split.items():
                if key in self._warm_shapes:
                    continue
                self.ensure_warm({key})
                self._warm_split_step(n, i)
                self._mark_warm({key})
                split_runs += 1
        finally:
            table.live[:] = False  # the dummy users, also when a pass fails
        if getattr(self, "prefix_cache", None) is not None:
            self.warm_prefix_snapshots()
            self.prefix_cache.clear()  # the dummy prompts are no prefix of any request
        missing = self.serving_prefill_keys() - self._warm_shapes
        if missing:
            raise AssertionError(
                f"warm_up_prefill missed {len(missing)} variant(s), e.g. {sorted(map(repr, missing))[:3]}"
            )
        out = {
            "prefill_calls": len(calls),
            "qsa_passes": runs,
            "split_passes": split_runs,
            "seconds": time.perf_counter() - t0,
        }
        logger.info(
            f"prefill warm-up: {out['prefill_calls']} prefills, {runs} QSA chunk variants, {split_runs} row-split "
            f"variants, {out['seconds']:.1f} s; {dram_line(getattr(self, 'mesh', None))}"
        )
        return out

    def _warm_layer_count(self):
        """The first layers that hold every kind of layer (GDN or attention, with or without PLE): the layers share
        their programs by kind, so a warm-up pass runs only these."""
        firsts = {}
        for i, layer in enumerate(self.layers):
            firsts.setdefault((layer.is_linear, layer.ple is not None), i)
        return max(firsts.values()) + 1

    def _warm_split_step(self, n, i):
        """Step i of the row-split plan of an n-token prompt (serving_split_keys) on the first layers that hold every
        layer kind (_warm_layer_count), after the plan's first step (which sets the carries a later step continues
        from) instead of every step before it; the last step's last-token pick and logits too. Pad tokens, column 0:
        it writes that column's state and every chip's caches, warm-up only."""
        steps = self._row_split_plan(n)
        if self._row_split is None:
            self._row_split = RowSplitMesh(self.mesh)
        layers = self.layers[: self._warm_layer_count()]
        tokens = torch.zeros(n, dtype=torch.long)
        begun = []
        try:
            for layer in layers:
                begun.append(layer)
                layer.begin_slot_split(0)
            for j in sorted({0, i}):
                plan = steps[j]
                for layer in layers:  # the indexers continue from the step's start (the steps between are skipped)
                    if not layer.is_linear:
                        layer.attention.indexer._pos = plan.start
                step = RowSplitStep(
                    self._row_split, plan, n, is_first=j == 0, is_last=j == len(steps) - 1, tokens=tokens
                )
                try:
                    h = self._prefill_split_step(step, len(layers))
                    if step.is_last:
                        last = self._split_last_token(h, step)
                        ttnn.deallocate(h)
                        self._logits(last)
                        h = last
                    ttnn.deallocate(h)
                finally:
                    step.close()
        finally:
            for err in self._end_slot_split(begun, 0, completed=False):
                logger.error(f"row-split warm-up: cleanup failed: {err!r}")
            _free_prefill_caches([layer.attention for layer in self.layers if not layer.is_linear])

    def _warm_qsa_pass(self, start, n):
        """The layers up to the first attention layer on a pass of n tokens from start, with one user (slot 0) taking
        part: runs the QSA indexer's program variant of that chunk (SlotQSAIndexer.prefill_shape) without a prefill of
        everything before it. Every other op of the pass is one of the per-user variants warm_prefill_calls runs. It
        writes slot 0's state: warm-up only."""
        last = next(i for i, layer in enumerate(self.layers) if not layer.is_linear)
        ratio = self.layers[last].attention.indexer.cfg.compress_ratio
        valid = torch.zeros(self.rows, self.cols, dtype=torch.long)
        valid[0, 0] = n
        ids = torch.zeros(self.rows, self.cols, n, dtype=torch.long)
        chunk = PrefillChunk.build(self.mesh, start, n, valid, torch.zeros_like(valid, dtype=torch.bool), ratio)
        cos, sin = self.args.rope_tables.prefill(self.mesh, n, start=start)
        try:
            h = self._run_slot_layers(SlotPass("prefill", ids, valid, cos=cos, sin=sin, chunk=chunk), last + 1)
            ttnn.deallocate(h)
        finally:
            chunk.free()
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)

    def decode_widths(self):
        """Every QSA width (decode_width) a decode step can take up to max_seq_len, narrowest first: one decode trace
        each. [0] without attention layers."""
        indexer = self._indexer()
        if indexer is None:
            return [0]
        c = indexer.cfg
        longest = self.args.max_seq_len // c.compress_ratio  # complete blocks at position max_seq_len - 1
        counts = {0, longest} | {1 << k for k in range(longest.bit_length()) if 1 << k <= longest}
        return sorted({decode_width(n, c.block_topk, indexer._block_cache.shape[-2]) for n in counts})

    def decode_slots(self, tokens, active):
        """One decode step of every active slot at its own position. tokens int [rows, cols] (each slot's token at
        its position), active bool [rows, cols] (live slots taking a step; the others compute but write nothing)
        -> logits [rows, cols, vocab] (inactive slots: unused)."""
        width = self.decode_width(active)
        keys = self.ensure_warm({("decode", width)})
        programs = self._program_count()
        inputs = self.decode_inputs(tokens, active, width=width)
        try:
            logits = self.decode_slots_device(inputs)
        finally:
            inputs.free()
        self._mark_warm(keys)
        self._check_no_new_programs(programs, "decode_slots")
        out = self._logits_host(logits)  # [rows, cols, vocab]
        ttnn.deallocate(logits)
        self.slots.position[inputs.active] += 1
        return out

    def decode_width(self, active):
        """Block columns the QSA indexer scores in the next decode step of the active slots (slot_attention
        decode_width); a traced decode keeps one trace per width. 0 without attention layers."""
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        if not attention:
            return 0
        attention[0].reset_state()  # allocates the caches on first use
        indexer = attention[0].indexer
        positions = torch.where(torch.as_tensor(active, dtype=torch.bool), self.slots.position, 0)
        n = int(((positions + 1) // indexer.cfg.compress_ratio).max())
        return decode_width(n, indexer.cfg.block_topk, indexer._block_cache.shape[-2])

    def decode_inputs(self, tokens, active, inputs=None, width=None):
        """The host part of a decode step -> SlotDecodeInputs on device: the token ids, each chip's RoPE and KV row,
        the QSA indexer inputs (shared by the attention layers), which users take the step (DecodeKeep) and every
        user's PLE n-gram embeddings (this advances the active users' n-gram contexts). inputs: write into these (a
        traced decode's fixed tensors) instead of new ones; width: the QSA block columns (default: decode_width)."""
        table = self.slots
        assert table is not None, "decode_slots needs slot_users=True"
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(self.rows, self.cols)
        active = torch.as_tensor(active, dtype=torch.bool).reshape(self.rows, self.cols)
        assert not (active & ~table.live).any(), "decode of a slot without a user"
        self._check_tokens(tokens, "decode")
        positions = table.position.clone()
        assert not active.any() or int(positions[active].max()) < self.args.max_seq_len, "a slot reached max_seq_len"
        if inputs is None:
            inputs = SlotDecodeInputs()
        inputs.tokens, inputs.positions, inputs.active = tokens, positions, active
        inputs.put("ids", lambda: self._token_ids(tokens))
        inputs.put("rows", lambda: per_chip_positions(self.mesh, table.decode_positions(active)))
        cos_h, sin_h = self.args.rope_tables.host(torch.where(active, positions, 0).flatten())
        shape = (self.rows, self.cols, 1, cos_h.shape[-1])
        inputs.put("cos", lambda: per_chip(self.mesh, cos_h.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT))
        inputs.put("sin", lambda: per_chip(self.mesh, sin_h.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT))
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        if attention:
            attention[0].reset_state()
            w = self.decode_width(active) if width is None else width
            inputs.qsa = attention[0].indexer.decode_inputs(positions, active, inputs=inputs.qsa, width=w)
        for name, (values, dtype) in DecodeKeep.host(active).items():
            inputs.put(f"keep.{name}", lambda: per_chip_local(self.mesh, values, dtype))
        for layer in self.layers:
            if layer.ple is not None:
                inputs.put(f"ngram.{layer.layer_idx}", lambda: layer.decode_ngram(tokens, active))
        return inputs

    def decode_slots_device(self, inputs):
        """One decode step on device from its inputs (decode_inputs) -> device logits [1, 1, cols, vocab / cols] per
        mesh row. The same ops every step for one QSA width: a decode trace captures this. Positions are not
        advanced (the caller does, after the step)."""
        ngram = {int(name.split(".")[1]): t for name, t in inputs.tensors.items() if name.startswith("ngram.")}
        keep = DecodeKeep(**{name: inputs.tensors[f"keep.{name}"] for name in DecodeKeep.NAMES})
        step = SlotPass(
            "decode",
            inputs.tokens[..., None],
            inputs.active.long(),
            cos=inputs.cos,
            sin=inputs.sin,
            rows=inputs.rows,
            positions=inputs.positions,
            active=inputs.active,
            qsa=inputs.qsa,
            ids_device=inputs.ids,
            ngram=ngram or None,
            keep=keep,
        )
        h = self._run_slot_layers(step)
        logits = self._logits_device(h)
        ttnn.deallocate(h)
        return logits

    def _run_slot_layers(self, step, n_layers=None):
        """The row residual of the pass (after the first n_layers layers, default all): user c's tokens in segment c,
        [1, 1, cols * N, 4H]."""
        h = self._embed(step.ids.reshape(self.rows, -1), ids=step.ids_device)
        for layer in self.layers[:n_layers]:
            out = layer.forward(h, mode=step.mode, slots=step)
            ttnn.deallocate(h)
            h = out
        return h

    def _pick_rows(self, h, sel):
        """Rows of the row residual h [1, 1, M, 4H]: sel [rows, 1, k, M] one-hot per mesh row -> [1, 1, k, 4H]."""
        sel_t = per_chip(
            self.mesh,
            sel[:, None].expand(self.rows, self.cols, *sel.shape[1:]).reshape(self.rows, self.cols, *sel.shape[2:]),
            ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
        )
        out = ttnn.matmul(sel_t, h, compute_kernel_config=COMPUTE_EXACT)
        ttnn.deallocate(sel_t)
        return out
