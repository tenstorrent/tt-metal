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

import os
import time
from collections.abc import Mapping
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.tp_common import tp_mapper
from models.demos.qwen38_flash_next.sim import PACKER_L1_ACC
from models.demos.qwen38_flash_next.tt.accept_device import AcceptLayout
from models.demos.qwen38_flash_next.tt.accept_device import TtnnOps as AcceptOps
from models.demos.qwen38_flash_next.tt.accept_device import accept_device, accept_state
from models.demos.qwen38_flash_next.tt.attention import full_head_tables
from models.demos.qwen38_flash_next.tt.decode_pack_device import (
    STATE_WIDTH,
    PackLayout,
    TtnnOps,
    build_pack_device,
    build_pack_from_bits,
    state_row_ints,
    state_rows,
)
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.device_memory import dram_line, dram_per_chip
from models.demos.qwen38_flash_next.tt.device_sampling import DeviceSampler, NoiseBases, step_key
from models.demos.qwen38_flash_next.tt.fused.gdn_verify import SEL_WIDTH
from models.demos.qwen38_flash_next.tt.gdn import gdn_state_dtype, verify_keep_rows
from models.demos.qwen38_flash_next.tt.gdn_slots import GdnSlotSelection, selection_after_commit
from models.demos.qwen38_flash_next.tt.hyper_connection import HyperConnection, expand_streams
from models.demos.qwen38_flash_next.tt.lm_head_topk import FACE, LMCandidatesOp
from models.demos.qwen38_flash_next.tt.moe import MoEConfig
from models.demos.qwen38_flash_next.tt.ngram_embedding import NGramConfig, Qwen38NGramEmbedding
from models.demos.qwen38_flash_next.tt.ple_slots import slot_masks
from models.demos.qwen38_flash_next.tt.prefix_cache import PrefixSnapshotIndex, plan_resume
from models.demos.qwen38_flash_next.tt.row_split import (
    ROW_ALIGN,
    RowSplitMesh,
    RowSplitStep,
    budget_fits_rows,
    plan_row_split,
    row_split_fits,
)
from models.demos.qwen38_flash_next.tt.run_config import (
    SLOT_PREFILL_TRACE_LENGTHS,
    SPEC_ACCEPT_ON_DEVICE_ENV,
    RunConfig,
    check_async_tp_reduce,
)
from models.demos.qwen38_flash_next.tt.sampling import CANDIDATES_PER_CHIP
from models.demos.qwen38_flash_next.tt.slot_attention import (
    PrefillChunk,
    QSADecodeInputs,
    decode_width,
    verify_attention_rows,
)
from models.demos.qwen38_flash_next.tt.slot_prefill_inputs import PersistentSlotPrefillInputs
from models.demos.qwen38_flash_next.tt.slots import (
    DECODE_CQ,
    DecodeKeep,
    DecodePack,
    SlotDecodeInputs,
    SlotPass,
    SlotTable,
    VerifyChipRowLayout,
    VerifyInputs,
    fill_chip_rows,
    pack_verify_sets,
    packed_host_tensor,
    per_chip,
    row_host_tensor,
)
from models.demos.qwen38_flash_next.tt.sparse_moe import Fabric2dBuffers
from models.demos.qwen38_flash_next.tt.spec_verify import VerifyPass
from models.demos.qwen38_flash_next.tt.split_trace import (
    DECODE_TRACE_DRAM_BYTES,
    SplitStepTrace,
    decode_trace_reserve,
    trace_memory,
    trace_split_enabled,
)
from models.demos.qwen38_flash_next.tt.tp_async_reduce import TPAsyncReducer
from models.demos.qwen38_flash_next.tt.weight_mapping import check_weight_coverage
from models.tt_transformers.tt.ccl import TT_CCL

# ensure_warm key of the sampling-candidate programs (one shape: a decode step's logits).
CANDIDATES_WARM_KEY = ("candidates",)
# ensure_warm key of the device draw's programs (tt/device_sampling.py; one shape: a step's candidates).
DEVICE_SAMPLING_WARM_KEY = ("device sampling",)

from .slot_gdn_inputs import PersistentSlotGDNInputs
from .slot_ple_inputs import PersistentSlotPLEInputs

# GDN prefill runs in chunks of this many tokens.
PREFILL_CHUNK = 128
# A prompt goes through the layers in chunks of at most this many tokens (chunked prefill): the whole-prompt pass runs
# out of L1 in the GDN conv1d above ~3K tokens, and the MoE's per-call DRAM grows with the tokens.
PREFILL_CHUNK_TOKENS = 2048
# One user per chip: prompt tokens per user and prefill pass (a mesh row carries its 4 users' chunks side by side).
SLOT_PREFILL_CHUNK_TOKENS = 1024


def slot_prefill_capture_plan(
    rows,
    cols,
    max_seq_len,
    enable_c32=False,
    c32_lengths=SLOT_PREFILL_TRACE_LENGTHS,
):
    """Return bounded startup capture configurations.

    Keep the isolated single-user fast path and optionally add
    full-mesh prefill traces without enumerating arbitrary slot masks.
    """
    plan = [((0,), n) for n in SLOT_PREFILL_TRACE_LENGTHS if n < max_seq_len]
    if enable_c32 and rows * cols == 32:
        plan.extend((tuple(range(rows * cols)), n) for n in c32_lengths if n < max_seq_len)
    return tuple(plan)


def prefill_sparse_capacity(prefill_chunk, max_seq_len, users_per_row, slot_users):
    """Maximum physical Fabric-2D capacity across eager and cached prefills.

    Cached prefills may exceed the eager chunk size, but routed experts
    split larger requests into bounded physical dispatch passes.
    """
    from models.demos.qwen38_flash_next.tt.sparse_moe import fabric2d_pass_tokens

    max_length = prefill_chunk

    if slot_users:
        max_length = max(
            prefill_chunk,
            max(
                (n for n in SLOT_PREFILL_TRACE_LENGTHS if n < max_seq_len),
                default=0,
            ),
        )

    return fabric2d_pass_tokens(max_length * (users_per_row if slot_users else 1))


def _on_queue(cq_id):
    """ttnn.to_torch's keyword for a read on command queue cq_id; none for the default queue (test fakes of to_torch
    take no cq_id)."""
    return {} if cq_id is None else {"cq_id": cq_id}


# The largest row (page) a ROW_MAJOR all_gather may move: below the fabric's packet (8704 B on the Galaxy's
# FABRIC_2D_TORUS_XY). 2026-11-29: the verify n-gram gather of [1, 1, 1, 2560] uint32 rows (10240 B pages, the real
# PLE width, one input set) hung on the Galaxy (triage: the all_gather RUNNING on all 32 chips, an erisc's NOC counters
# mismatched), right after "Fabric packet size 8704 B is suboptimal for transporting 10240 B pages"; the same test's
# 2048 / 4096 B gathers ran.
MAX_GATHER_ROW_WORDS = 2048  # 8192 B of uint32


def gather_pieces(words):
    """Rows of `words` uint32 per gathered row: the fewest equal pieces each at most MAX_GATHER_ROW_WORDS -> pieces
    (1: the row fits)."""
    for pieces in range(1, words + 1):
        if words % pieces == 0 and words // pieces <= MAX_GATHER_ROW_WORDS:
            return pieces
    raise ValueError(words)


def slot_prefill_trace_shape(passes):
    """Return the supported trace length for a single-pass slot prefill.

    None means the request is not eligible for cached prefill.
    """
    if len(passes) != 1:
        return None
    start, n = passes[0]
    if start != 0 or n not in SLOT_PREFILL_TRACE_LENGTHS:
        return None
    return n


def slot_cached_prefill_passes(total, max_seq_len):
    """Select the smallest supported physical trace for a position-zero prefill.

    Cached prefill is independent of the eager chunk size. Actual prompt
    lengths remain in the runtime valid-token inputs. An empty plan means
    that the request must use the existing eager prefill path.
    """
    if not 0 < total < max_seq_len:
        return []

    for n in SLOT_PREFILL_TRACE_LENGTHS:
        if total <= n < max_seq_len:
            return [(0, n)]

    return []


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


def _region_line(region):
    """'<used> / <total> MiB' of a trace_memory report ('not reported' without one)."""
    if not region:
        return "not reported"
    return f"{region['allocated'] / 2**20:.0f} / {region['total'] / 2**20:.0f} MiB"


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


# fp32 represents every integer below 2**24 exactly, so a global vocabulary id below it survives the device merge's fp32
# rebase (greedy_merge_device_emulation).
FP32_EXACT_INTEGERS = 1 << 24


# Columns each chip's greedy candidate is padded to before the row's all_gather in the device merge
# (_resolve_greedy_device): one DRAM-aligned row-major page of fp32 (64 B, Blackhole's DRAM alignment,
# tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h NOC_DRAM_READ_ALIGNMENT_BYTES, / 4 B). With aligned
# pages ttnn.all_gather moves the bytes as they are; a 4 B page takes its composite path (all_gather.cpp
# use_composite_all_gather), whose concat transposes the unaligned fp32 rows through a compute kernel that loses their
# low mantissa bits, so values one fp32 ulp apart on different chips compared equal (Galaxy, 2026-11-18).
GREEDY_GATHER_COLS = 16


class VerifySetRows(Mapping):
    """One verify input set's PLE n-gram embeddings as a SlotPass.ngram ({PLE layer index: bf16 TILE [1, 1, users, E]})
    taken from every set's rows at once (Qwen38FlashNextModel.verify_ngram_rows: [1, 1, n * users, E], token-major):
    set t's rows are sliced out on first use only (a verify pass whose PLE runs over all rows reads the stacked rows,
    VerifyPass.ple_rows, and makes no slice). Slices go into owned."""

    def __init__(self, stacked, t, users, owned):
        self.stacked, self.t, self.users, self.owned = stacked, t, users, owned
        self._rows = {}

    def __getitem__(self, layer):
        if layer not in self._rows:
            x, lo = self.stacked[layer], self.t * self.users
            self._rows[layer] = ttnn.slice(x, (0, 0, lo, 0), (1, 1, lo + self.users, x.shape[-1]))
            self.owned.append(self._rows[layer])
        return self._rows[layer]

    def __iter__(self):
        return iter(self.stacked)

    def __len__(self):
        return len(self.stacked)


def greedy_part_starts(cols, part):
    """The rebase row of the device merge: fp32 [1, 1, 1, cols * GREEDY_GATHER_COLS], chip c's block of
    GREEDY_GATHER_COLS columns holding c * part (its first vocabulary id)."""
    starts = torch.arange(cols, dtype=torch.float32).repeat_interleave(GREEDY_GATHER_COLS) * part
    return starts.reshape(1, 1, 1, cols * GREEDY_GATHER_COLS)


def token_pack_of(model, with_ids):
    """The token DecodePack of a model: the ids of the chip's mesh row (with_ids) and each PLE layer's n-gram
    embeddings of the row's users (Qwen38FlashNextModel.token_pack / verify_token_pack)."""
    widths = {"ids": model.cols} if with_ids else {}
    for layer in model._ple_layers():
        assert layer.ngram.dtype in (None, ttnn.bfloat16), "packed n-gram embeddings are bf16"
        widths[f"ngram.{layer.layer_idx}"] = model.cols * layer.ngram.cfg.embed_dim
    return DecodePack(widths)


def greedy_merge_host(idx, val, part):
    """The greedy merge Qwen38FlashNextModel._greedy_host runs on the read-back candidates: idx (index in the chip's
    vocab part) and val (fp32 value) [rows, users, chips], chip c of a row holding vocabulary ids [c * part, (c + 1) *
    part) -> greedy ids [rows, users] (long): per user the highest value over the row's chips, the lowest global id
    among equal maxima, so the same ids as torch.argmax of the full logits."""
    chips = idx.shape[-1]
    ids = idx.long() + torch.arange(chips) * part  # global vocabulary index
    best = val.max(dim=-1, keepdim=True).values
    return torch.where(val == best, ids, torch.iinfo(torch.long).max).min(dim=-1).values


def greedy_merge_device_emulation(idx, val, part):
    """A torch emulation of the device greedy merge (Qwen38FlashNextModel._resolve_greedy_device), op for op: the same
    inputs as greedy_merge_host -> greedy ids [rows, users] (long). Each chip's candidate is padded to
    GREEDY_GATHER_COLS columns (value -inf, index 0) and the row's padded candidates are concatenated in chip order (the
    all_gather, bit exact on aligned pages); the owner column is the argmax of the row (ttnn.argmax on fp32 compares
    the bit patterns as integers: exact; the first maximum, so the lowest chip, whose part has the lowest ids, as
    greedy_merge_host's lowest id; each chip's own argmax already took the lowest index of its part); the indices are
    rebased to global ids in fp32 (idx + c * part, exact below FP32_EXACT_INTEGERS) and the owner's id is gathered (a
    copy: exact) and cast to an integer id."""
    chips = idx.shape[-1]
    assert chips * part <= FP32_EXACT_INTEGERS, f"vocab {chips * part} not exact in fp32"
    pad = GREEDY_GATHER_COLS - 1
    values = torch.nn.functional.pad(val.float()[..., None], (0, pad), value=float("-inf")).flatten(-2)
    index = torch.nn.functional.pad(idx.long()[..., None], (0, pad), value=0).flatten(-2)
    owner = torch.argmax(values, dim=-1, keepdim=True)  # the first index of the maximum, as ttnn.argmax
    rebased = index.float() + greedy_part_starts(chips, part).reshape(-1)
    return rebased.gather(-1, owner)[..., 0].to(torch.int32).long()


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
        gdn_decode_fused: GDN decode through the fused gdn_decode op (Qwen38FlashNextDecoderLayer); on by default,
        False runs the ttnn op chain instead.
        multicore_router, gdn_decode_fused, enable_async_tp_reduce: None takes the switch of args.run_config
        (tt/run_config.py, which sets args.moe_multicore_router and args.gdn_decode_fused); log_active_config reports
        what the built model runs.
        prefix_snapshots: with slot_users, prefix caching (tt/prefix_cache.py) with a pool of this many GDN / PLE state
        snapshots per chip; 0: none."""
        run_config = getattr(args, "run_config", None) or RunConfig.from_env()
        self.slot_prefill_cache_enabled = run_config.slot_prefill_cache
        self.slot_prefill_cache_c32 = run_config.slot_prefill_cache_c32
        self.slot_prefill_cache_c32_lengths = run_config.slot_prefill_cache_c32_lengths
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

        # Both eager and cached prefills use the model's shared sparse buffers.
        max_tokens_per_row = prefill_sparse_capacity(
            prefill_chunk,
            args.max_seq_len,
            self.cols,
            slot_users,
        )
        # One set of fabric-2D dispatch / combine buffers for every MoE layer (None unless they take that path). It lives
        # as long as the model and is never freed before the mesh closes, so no captured trace can outlive it
        # (Fabric2dBuffers.deallocate states the order for anyone who frees a set).
        has_moe = any(args.is_moe_layer(i) for i in layers)
        self.fabric2d_buffers = (
            Fabric2dBuffers.for_config(mesh, MoEConfig.from_args(args, sparse_max_tokens=max_tokens_per_row))
            if has_moe
            else None
        )

        text_cfg = args.hf_config.get_text_config() if text_config is None else text_config
        self.layers = []
        # The n-gram table read into the page cache in the background (weight_mapping.NgramPreload; decode reads ~500
        # random rows a step), None when the switch is off or the table is in memory already. Started is not ready:
        # wait_for_ngram_preload waits for the reads to finish.
        self.ngram_preload = None
        for i in layers:
            ngram = None
            if i in args.ple_layer_ids:
                ngram_cfg = NGramConfig.from_args(text_cfg, ple_layer_index=args.ple_layer_ids.index(i))
                ngram = Qwen38NGramEmbedding(mesh, ngram_cfg, checkpoint)
                # Every PLE layer looks up the same checkpoint table (checkpoint.ngram_table()): read it in once.
                if getattr(args, "ngram_preload", False) and self.ngram_preload is None:
                    self.ngram_preload = ngram.preload()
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
                    max_tokens_per_row=max_tokens_per_row,
                    fabric2d_buffers=self.fabric2d_buffers,
                )
            )
        self.has_attention = any(not layer.is_linear for layer in self.layers)
        # Every attention layer is built with the same AttentionOpts; the model builds their RoPE tables.
        # (The one-user-per-chip attention, Qwen38SlotAttention, keeps the partial RoPE: full_head_rope is off in its
        # opts, so no full-head tables are built for it.)
        self.attention_opts = next(
            (getattr(layer.attention, "opts", None) for layer in self.layers if not layer.is_linear), None
        )

        self.mixer = HyperConnection(
            mesh,
            args.dim,
            args.hc_count,
            args.hc_lowrank,
            g.sub("hyper_connection_mixer."),
            eps=args.norm_eps,
            combine=False,
            cache_dir=None if cache_dir is None else cache_dir / "hyper_connection_mixer",
            read_v2=getattr(args, "hc_read_v2", False),
        )

        self.mtp = None  # the MTP head (load_mtp): drafts for speculative decoding
        self._mtp_last_h = {}  # slot -> its last prompt residual [4H] (host), for mtp_first_draft
        self.mtp_chains = {}  # k -> tt/mtp.py MtpChain: chained drafts 2..k (prepare_mtp_chain)
        # n -> tt/gumbel_coupling.py CoupledRows: the coupled draws of a verify step of n rows per user (coupled_rows)
        self.coupled_rows_by_n = {}
        self.mtp_chain_residual = None  # [1, 1, cols, 4H]: the chain's input residual, shared by every k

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
        # TEN-115 2A: sampling candidates from the LM-head candidate programs (run_config.RunConfig.fused_candidates);
        # the op is built on its first use (the decode traces' warm-up, warm_sampling_candidates) and allocates per call.
        self.fused_candidates = getattr(args, "fused_candidates", run_config.fused_candidates)
        self._candidate_op = None
        # The candidate programs of the sampled verify steps (_verify_candidates_device), one per row count n * cols.
        self._verify_candidate_ops = {}
        self.position = 0
        # TEN-39: overlap host N-gram lookup with preceding decoder layers.
        # Set False for synchronous baseline measurements and debugging.
        self.enable_ngram_overlap = True
        # A prefill's n-gram lookups started one pass (slot prefill) or one step (row split) ahead, on a thread
        # (_slot_pass_inputs, _ngram_ahead_split). False (the default, run_config.NGRAM_LOOKUP_AHEAD_ENV): every lookup
        # when its layer asks for it.
        self.ngram_lookup_ahead = getattr(args, "ngram_lookup_ahead", False)
        self.slots = SlotTable(self.rows, self.cols) if slot_users else None
        # Traced decode (tt/slot_trace.py): the program variants run so far (ensure_warm), and the decode traces, while
        # which no variant that has never run may run.
        self.decode_trace = None
        self.verify_traces = []  # spec_trace.SlotVerifyTrace of each k: the speculative verify steps' traces
        self.gdn_selection = None  # GdnSlotSelection with the GDN prefix scan (prepare_gdn_scan)
        self._warm_shapes = set()
        # A decode step looks its RoPE rows up in this table on device (decode_slots_device). Allocated here: a tensor
        # allocated after a trace capture may sit where the trace keeps its temporaries.
        self._rope_table = args.rope_tables.device_table(mesh) if slot_users else None
        # The first vocabulary id of each column's part, fp32 TILE [1, 1, 1, cols] on every chip: the device greedy
        # merge rebases the row's candidates by it (_resolve_greedy_device). Allocated here, before any decode trace,
        # with one user per chip whatever device_token_feedback says (a test switches it on a built model).
        self._greedy_part_starts = (
            ttnn.from_torch(
                greedy_part_starts(self.cols, self.vocab // self.cols),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            if slot_users
            else None
        )
        # The decode token ids in their own device tensor (SlotDecodeInputs.token_ids, shared by every QSA width's
        # trace), written only when they change; off: inside token_pack (run_config.RunConfig.device_token_feedback).
        self.device_token_feedback = run_config.device_token_feedback
        # A traced speculative step merges its picks and drafts on device and feeds the MTP head and its chain there
        # (tt/spec_trace.py): needs the device greedy merge and token ids of the feedback.
        self.spec_device_feedback = run_config.spec_device_feedback and self.device_token_feedback
        self.mtp_depth_ids = []  # per chain depth 2.., the depth's drafts on device (ensure_mtp_depth_slots)
        self._mtp_settle_trace = None  # the MTP head's block-sum settle, captured (capture_mtp_settle)
        # The chained drafts' per-depth position state on device (row d - 2: depth d's, tt/decode_pack_device.py; a chain
        # trace builds its pack from row 0 and shifts the rows up), allocated with the depth slots; the pack builder.
        self.mtp_chain_state = None
        self.mtp_drafts_stack = None  # [depths, cols] uint32 per chip: every chain depth's drafts, newest last
        # A verify step's position packs built on device from a 64-value state per input set (tt/decode_pack_device.py)
        # instead of written by the host (~2.4 ms per set of host fields + mesh host tensor at 32 users, 11-26 [M]).
        self.verify_device_positions = True
        # Row-replicated id reads from one chip per mesh row (_row_chips_host): one row per mesh row on the host instead
        # of 32 checked for agreement; row_read_mesh (RunConfig): all of them in one read of the mesh tensor.
        self.row_reads_one_chip = True
        self.row_read_mesh = run_config.row_read_mesh
        self.plain_read_cq = run_config.plain_read_cq  # tt/slot_trace.py: a traced plain step's id read on READ_CQ
        # With the MTP head loaded (one user per chip), each row-split prefill step also runs the head over its tokens
        # (_prefill_split_step, Qwen38MtpHead.prefill_split), so a row-split user's chip holds the head's KV and QSA
        # state over its prompt, as a slot prefill's MTP pass leaves it; without it the head drafts that request with
        # another request's (or no) prompt context, which lowers its acceptance on every step. On by default (one more
        # attention layer of the 48 per split step); off: the split runs the main layers only (the head's prompt
        # context missing), for comparing acceptance on the Galaxy. Fixed once a split step is captured (split_trace.py).
        self.mtp_split_prompt = True
        # A sampled verify step's MTP trace also keeps the head's candidates of every verify row (mtp_verify_device
        # candidates=True; tt/spec_trace.py _capture_sampled, verify_slots), so a sampled user's next draft 1 is drawn
        # from the head's own distribution (the request's temperature / top-k / top-p) and verified with the general
        # rejection rule (tt/spec_sampling.py SampledDrafts, sampled_draft_accept): exact, and more drafts accepted
        # than with the head's argmax (CPU estimate: 2.48 -> 2.64 tokens per k = 3 step at the generation_config's
        # T 1.0 / top-k 20 / top-p 0.95). On by default; off keeps point-mass drafts (one candidate program and read
        # less per sampled step), for the tokens-per-step A/B on the Galaxy. Greedy steps never use it. Fixed once the
        # sampled verify traces are captured.
        self.spec_sampled_drafts = True
        self.verify_draft_candidates = None  # the last eager sampled verify step's (verify_slots), else None
        self.last_coupled_fixed = []  # the last coupled step's rows re-drawn from the full logits (coverage)
        # A traced speculative step accepts on device (tt/accept_device.py): the GDN slot selection, the chain's select,
        # position state and first tokens come from the picks and drafts in an accept trace replayed after the MTP
        # trace, and the chain is enqueued before the host reads anything (tt/spec_trace.py). Galaxy 2026-11-27: 48L e2e
        # identical 32/32, select_ms 1.4 -> 0.04. On since the state row's positions go in as integers (typecast, exact
        # below 2^24; a fp32 bitcast kept 19 bits): Galaxy 2026-11-27 pm, test_galaxy_accept_device bitwise 12/12 at
        # k = 1 / 2 / 3 with positions up to 2^20, 48L e2e identical 32/32 at k = 1 / 2 / 3. QWEN38_SPEC_ACCEPT_ON_DEVICE=0
        # turns it off (the host accepts and writes the selection, the chain state and its first tokens).
        self.spec_accept_on_device = os.getenv(SPEC_ACCEPT_ON_DEVICE_ENV, "1") == "1"
        # With the accept on device, a traced speculative step enqueues the accept and the chain before it reads the
        # picks and drafts, and reads them on a second command queue (run_config.SPEC_READ_CQ_ENV; used only when the
        # mesh has that queue: tt/spec_trace.py checks).
        self.spec_read_cq = run_config.spec_read_cq
        # A verify step's token rows (ids + n-gram embeddings, the same on every chip of a mesh row) packed once per row
        # and mapped to the row's chips (slots.row_host_tensor, 8 conversions instead of 32), in their own tensor next
        # to the per-chip position rows. On by default: Galaxy 2026-11-27, test_galaxy_verify_inputs bitwise and 48L
        # e2e identical 32/32, inputs_host_tensor_ms 3.0 -> 0.9. QWEN38_VERIFY_ROW_TOKENS=0: one row per chip.
        self.verify_row_tokens = os.getenv("QWEN38_VERIFY_ROW_TOKENS", "1") == "1"
        # With row token rows, the n-gram embeddings in their own bf16 row and the token row with the ids only
        # (run_config.VERIFY_NGRAM_BF16_ENV): Galaxy 2026-11-28, test_galaxy_verify_inputs bitwise and 48L e2e identical
        # 32/32, inputs_host_tensor_ms 1.04 -> 0.43 per verify step (fp32 bit patterns, 160 KiB per chip -> 80 KiB).
        self.verify_ngram_bf16 = run_config.verify_ngram_bf16
        # TEN-150: a verify step's inputs in ONE per-chip row (slots.VerifyChipRowLayout): every set's state row, the
        # row's ids, and only the chip's own user's n-gram embeddings (the device gathers them along the mesh row, once
        # for all sets: verify_ngram_rows), filled in place in a persistent host buffer whose borrowed host tensor needs
        # no construction per step (slots.PersistentChipRows). One write instead of two (the write's cost is per write),
        # ~41 KiB per chip instead of ~161 KiB, no fp32 conversion of the embeddings and no host tensor build. The
        # unpacked inputs are bitwise the row-token path's (tests/test_speculative.py emulation; Galaxy:
        # test_galaxy_verify_inputs chip-rows). On by default (run_config.VERIFY_CHIP_ROWS_ENV); needs the device-built
        # position packs (verify_device_positions), else the rows above are used.
        self.verify_chip_rows = run_config.verify_chip_rows
        # TEN-152, the cost of one chain depth (fixed when the traces are captured):
        # - The device position packs (chain depths and verify sets) by decode_pack_device.build_pack_lean: 46 device
        #   ops per build instead of 64, the same bits (host emulation equals the reference build and the host pack,
        #   tests/test_decode_pack_device.py). QWEN38_PACK_BUILD_LEAN=0: the reference build.
        self.pack_build_lean = os.getenv("QWEN38_PACK_BUILD_LEAN", "1") == "1"
        # - A chain fed on device starts with a prologue (chain_prologue_device, its own trace): the packs of every
        #   depth built in one pass from the chain state (mtp_chain_packs) and the depth-2 input residual selected once
        #   into the chain residual. Each depth then takes its pack row (a slice), shifts the packs up one and reads the
        #   chain residual as its input: no pack build, no concat + select matmul and no select switch per depth (the
        #   one-hot select of depth >= 3 picks the residual itself). The same drafts: the build is row-independent and
        #   the select is the same op on the same inputs (it is an identity from depth 3 on). QWEN38_CHAIN_PROLOGUE=0:
        #   every depth builds its pack and selects its residual (CHAIN_DEPTH.md §1 rows 1, 3, 11).
        self.chain_prologue = os.getenv("QWEN38_CHAIN_PROLOGUE", "1") == "1"
        # - The chain's greedy ids from tt/shard_argmax.py (per-chip argmax on the TILE logits, one all_gather of one
        #   tile, one pick) instead of untilize / argmax / gather and the two-all_gather row merge
        #   (_greedy_device + _resolve_greedy_device, 0.24 ms per depth [measured on the Galaxy]). On by default: on the
        #   Galaxy (2026-11-29) its ids equal the merged greedy ids and the chained MTP drafts are identical with it
        #   on (k = 3, 23 steps); 0.035 ms per call traced. QWEN38_CHAIN_SHARD_ARGMAX=0: the previous path.
        self.chain_shard_argmax = os.getenv("QWEN38_CHAIN_SHARD_ARGMAX", "1") == "1"
        # - The MTP fuse's fc_embedding / fc_hidden on a 1D program config at one tile row (matmul_configs
        #   DECODE_CONFIGS["mtp_fc"]) instead of the default program (64 us per call [measured on the Galaxy], 4 calls per
        #   k = 3 chain). Off: the config is not swept, and its time was not measured in a bench (the 2026-11-29 Galaxy
        #   chain test with it on kept the drafts identical over 23 steps; a different K blocking can change the fp32
        #   sums' rounding). QWEN38_MTP_FC_CONFIG=1: on. Read when the head is built (load_mtp).
        self.mtp_fc_config = os.getenv("QWEN38_MTP_FC_CONFIG", "0") == "1"
        self._shard_argmax = None
        self._accept_ops = None
        self._chain_state_zero = None
        # The chain's position packs of every depth (row d - 2: depth d's; uint32 ROW_MAJOR [1, 1, depths, pack width]
        # per chip), built by the chain prologue (chain_prologue); the pack of a zero state row, shifted in last.
        self.mtp_chain_packs = None
        self._chain_pack_zero = None
        self._pack_ops = None
        self._pack_layout = None
        # Sampled tokens drawn on device from the candidates (tt/device_sampling.py): needs the device token
        # feedback (it combines the draw with the merged greedy ids and feeds the result back). Its persistent inputs
        # are allocated here, before any decode trace, whatever the switches say (a test switches them on a built
        # model).
        self.device_sampling = run_config.device_sampling and self.device_token_feedback
        # Every sampler's request seed bases (the plain decode's draw and the speculative step's coupled draws: one
        # noise stream per seeded request, keyed by the absolute token index; tt/gumbel_coupling.py).
        self.noise_bases = NoiseBases()
        self.device_sampler = (
            DeviceSampler(mesh, self.rows, self.cols, self.vocab // self.cols, args.tp_axis, bases=self.noise_bases)
            if slot_users
            else None
        )
        # Sampled speculative steps as the greedy step with shared Gumbel noise (tt/gumbel_coupling.py; run_config
        # QWEN38_SPEC_GUMBEL, on by default: see RunConfig.spec_gumbel). Needs the speculative device feedback (the
        # picks and drafts merged on device); fixed once the verify traces are captured.
        self.spec_gumbel = run_config.spec_gumbel and self.device_token_feedback
        # The coupled sampled heads' candidates per chip (RunConfig.spec_candidates_32); the other paths keep
        # CANDIDATES_PER_CHIP.
        self.spec_candidates = 32 if self.spec_gumbel and run_config.spec_candidates_32 else CANDIDATES_PER_CHIP
        self._decode_pack = None  # DecodePack of the decode inputs (decode_pack)
        self._token_pack = None  # DecodePack of the decode inputs that depend on the tokens (token_pack)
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
        # Traced row-split steps of prefill_slot_split (tt/split_trace.py): on unless TT_QWEN38_TRACE_SPLIT=0.
        self.trace_split = trace_split_enabled()
        self.split_trace = None  # SplitStepTrace, built on the first traced split
        # Which prompts serving splits (the wrappers read the same run_config): capture_split_traces captures their keys.
        self.serving_row_split = run_config.row_split
        self.serving_split_min_tokens = run_config.split_min_tokens
        # The largest free DRAM block per chip the start-up split capture leaves for serving (capture_split_traces).
        self.serving_dram_headroom = run_config.serving_dram_headroom_mb << 20

    def reset_state(self):
        """New sequences on every row: clear the GDN / attention / PLE state of every layer. Split-step traces are
        released first: a layer reset may reallocate state they read (split_trace.py)."""
        for t in self._trace_sets()[1:]:  # the prefill traces (split steps)
            if t is not None:
                t.release()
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

    def _token_ids(self, tokens, on_device=True):
        """Host token ids [rows, N] -> device uint32 [1, N] per mesh row (row r's ids on mesh row r); on_device=False:
        the same tensor left on the host (to write into an existing device tensor)."""
        return ttnn.from_torch(
            tokens.to(torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh if on_device else None,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
        )

    def _embed(self, tokens, ids=None):
        """Host token ids [rows, N] -> initial residual [1, 1, N, 4H], row r's tokens on mesh row r. ids: the same ids
        already on device (_token_ids; a traced decode's fixed buffer, which the caller keeps)."""
        full = self.embed_tokens(tokens, ids)
        h = expand_streams(full, self.args.hc_count)
        ttnn.deallocate(full)
        return h

    def load_mtp(self, checkpoint, cache_dir=None):
        """Build the MTP head (tt/mtp.py) from checkpoint.mtp(); its decoder layer rolls back with the main layers
        (spec_verify.rollback_states)."""
        from models.demos.qwen38_flash_next.tt.mtp import Qwen38MtpHead

        self.mtp = Qwen38MtpHead(self, checkpoint.mtp(), cache_dir=cache_dir)
        return self.mtp

    # ------------------------------------------------- GDN prefix slots of verify steps (QWEN38_SPEC_GDN_SCAN)
    def _gdn_mixers(self):
        """Every GDN of the model, the MTP head's included."""
        layers = list(self.layers) + ([self.mtp.layer] if self.mtp is not None else [])
        return [layer.attention for layer in layers if layer.is_linear]

    def prepare_gdn_scan(self, k):
        """Prefix slots for verify steps of up to k drafts in every GDN with the scan switched on (tt/gdn_slots.py) and
        every PLE layer's history with it (tt/ple_slots.py); nothing when it is off. Grows the slots only before any
        trace exists (the traces read them where they are); runs the settle program once so it is compiled before any
        capture."""
        mixers = [m for m in self._gdn_mixers() if m.prefix_scan and m.decode_fused]
        # ple_prefix_scan exists only on one-user-per-chip layers (slot_users), which the slots check below implies.
        ple_layers = [layer for layer in self._ple_layers() if getattr(layer, "ple_prefix_scan", False)]
        attention_layers = self._block_sum_scan_layers()
        if not (mixers or ple_layers or attention_layers) or self.slots is None:
            return
        if self.gdn_selection is None:
            conv_taps = self.args.gdn_conv_kernel_size  # every GDN layer's conv kernel (the select's shape)
            self.gdn_selection = GdnSlotSelection(self.mesh, self.rows, self.cols, conv_taps)
        grows = self.gdn_selection.slots < k + 1
        unready = (
            any(m._row_ahead is None for m in mixers)
            or any(not layer.ple_scan_ready for layer in ple_layers)
            or any(not layer.attention_scan_ready for layer in attention_layers)
        )
        if grows or unready:
            assert not self.traces_exist(), f"GDN prefix slots for k={k} after a trace was captured: prepare first"
            self.settle_gdn_slots()
            ahead_blocks = max(k, self.gdn_selection.slots - 1)
            for m in mixers:
                m.enable_prefix_slots(self.gdn_selection, ahead_blocks)
            for layer in self._ple_layers():
                layer.enable_ple_prefix_slots(self.gdn_selection, ahead_blocks)
            for layer in attention_layers:
                layer.enable_attention_prefix_slots(self.gdn_selection, ahead_blocks)
            self.gdn_selection.slots = max(k + 1, self.gdn_selection.slots)
            self.gdn_selection.write(self.gdn_selection.values)  # sel = 0 (settled): conv_select at the new width
            self._settle_all(mixers)  # compiles it (sel = 0: the identity into the live slot)
            logger.info(
                f"GDN prefix slots: {self.gdn_selection.slots} per user, "
                f"{sum(m.prefix_slot_bytes() for m in mixers) / 2**20:.0f} MiB per chip, PLE "
                f"{sum(layer.ple_slot_bytes() for layer in self._ple_layers()) / 2**20:.1f} MiB, QSA block sums "
                f"{sum(layer.attention.indexer.prefix_slot_bytes() for layer in attention_layers) / 2**10:.0f} KiB"
            )

    def _attention_scan_layers(self):
        """The main model's attention layers whose verify passes run the whole block over all rows (P4, the switch on)."""
        return [
            layer for layer in self.layers if not layer.is_linear and getattr(layer, "attention_verify_rows", False)
        ]

    def _mtp_scan_layers(self):
        """The MTP head's decoder layer when its verify passes keep the block sum in prefix slots too (P4, the same
        switch): [layer] or []. Its draft chain reads the live sum right after the step, so mtp_chain_drafts settles
        the head's selected slot into it first (settle_mtp_block_sum). Until 2026-11-27 the head stayed on snapshots
        + commit (P3), and that snapshot alone made every step replay the commit trace (3.5 ms per step, 48 layers,
        e2e48_lookup vs e2e48_scan [M])."""
        head = getattr(getattr(self, "mtp", None), "layer", None)
        return [head] if head is not None and getattr(head, "attention_verify_rows", False) else []

    def _block_sum_scan_layers(self):
        """Every attention layer whose QSA block sum lives in prefix slots: the main model's and the MTP head's."""
        return self._attention_scan_layers() + self._mtp_scan_layers()

    def settle_mtp_block_sum(self):
        """The MTP head's block sum from its selected slot into the live sum (before its draft chain reads it); a
        replay of the captured settle once capture_mtp_settle ran, else eager. Nothing when the head keeps no slots."""
        if not self._mtp_scan_layers():
            return
        if self._mtp_settle_trace is not None:
            ttnn.execute_trace(self.mesh, self._mtp_settle_trace, cq_id=DECODE_CQ, blocking=False)
        else:
            self.mtp.layer.attention.indexer.settle_slots()

    def capture_mtp_settle(self):
        """Capture settle_mtp_block_sum (once; prepare_gdn_scan's settle ran it eagerly first, so it compiles nothing
        new): a step's chain then replays it instead of dispatching its ops."""
        if self._mtp_settle_trace is not None or not self._mtp_scan_layers():
            return
        self._mtp_settle_trace = ttnn.begin_trace_capture(self.mesh, cq_id=DECODE_CQ)
        try:
            self.mtp.layer.attention.indexer.settle_slots()
        finally:
            ttnn.end_trace_capture(self.mesh, self._mtp_settle_trace, cq_id=DECODE_CQ)

    def release_mtp_settle(self):
        if self._mtp_settle_trace is not None:
            ttnn.release_trace(self.mesh, self._mtp_settle_trace)
            self._mtp_settle_trace = None

    def select_gdn_slots(self, kept, active):
        """After a verify step with the prefix scan: kept int [rows, cols] (1 .. k + 1 inputs kept), active bool [rows,
        cols] (the users that took the step) -> each active user's next pass starts from slot kept - 1, a held user's
        from slot 0 (gdn_slots.selection_after_commit). Nothing without the scan."""
        if self.gdn_selection is not None:
            self.gdn_selection.write(selection_after_commit(kept, active))

    def settle_gdn_slots(self):
        """Every user's GDN state back into the live slot (before plain decode, prefill or the prefix cache read it);
        nothing when every user's state is there already."""
        if self.gdn_selection is not None and self.gdn_selection.pending:
            self._settle_all([m for m in self._gdn_mixers() if m.scan_ready])

    # ------------------------------------------------- chained MTP drafts (plan S5, tt/mtp.py MtpChain)
    def prepare_mtp_chain(self, k):
        """The chain tensors for verify steps of k drafts (drafts 2..k chained on the MTP head); None without the head
        or for k = 1. Allocated before any trace (the traces read them where they are)."""
        if self.mtp is None or k < 2 or self.slots is None:
            return None
        if k not in self.mtp_chains:
            from models.demos.qwen38_flash_next.tt.mtp import MtpChain

            # The chain saves the head's QSA block sum, which its attention allocates on first use (review2 finding 2).
            self.mtp.layer.attention.reset_state()
            assert not self.traces_exist(), f"MTP chain tensors for k={k} after a trace was captured: prepare first"
            if self.mtp_chain_residual is None:
                H4 = self.args.dim * self.args.hc_count
                self.mtp_chain_residual = ttnn.from_torch(
                    torch.zeros(1, 1, self.cols, H4),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=self.mesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
            self.mtp_chains[k] = MtpChain(self, k, self.mtp_chain_residual)
        return self.mtp_chains[k]

    def mtp_chain_device(self, inputs, chain, feedback=False, device_positions=False, coupled=None):
        """Device ops only (a chain trace captures them): one depth of a draft chain on the MTP head alone, a decode
        pass of its inputs (decode_position_inputs / decode_token_inputs: the users that run the depth, at their
        position + depth - 2, the previous depth's drafts as tokens): the input residual picked by chain.select from
        [chain.rows; chain.residual] (an exact one-hot matmul), the head, its greedy candidates (idx, val); the head's
        decoder-layer output goes into chain.residual for the next depth. feedback (spec_device_feedback): the
        candidates are merged on device (_resolve_greedy_device) and copied into inputs.token_ids, which the next
        depth embeds -> (idx, val, ids). device_positions: the depth's position pack is built here from row 0 of
        mtp_chain_state (write_chain_state, once per chain) instead of written by the host per depth; after the depth
        the state's rows shift up one and the select switches to the chain residual (chain.select_residual), so the
        next depth needs no host write either. With device_positions and chain_prologue (TEN-152) the chain prologue
        (chain_prologue_device) has built every depth's pack and selected depth 2's residual: the depth unpacks row 0
        of mtp_chain_packs, shifts the packs, and takes chain.residual as its input as it is. With feedback and
        chain_shard_argmax the ids come from tt/shard_argmax.py, and idx / val are None. coupled (a Gumbel-coupled
        chain, tt/gumbel_coupling.py: CoupledRows.chain, a DeviceSampler of cols users; needs feedback): each sampled
        user's draft is the coupled draw over the head's candidates with the keys the host wrote for this depth (a
        greedy user's stays the merged argmax; a coupled chain takes the candidate program's greedy ids, not
        shard_argmax), and the drawn ids are what the next depth embeds and the stack keeps -> (idx, val, drawn ids,
        greedy ids)."""
        assert coupled is None or feedback, "a coupled chain feeds its drafts on device"
        owned = []
        candidates = ()
        prologue = device_positions and getattr(self, "chain_prologue", False)
        packed = None  # the pass unpacks inputs.packed
        if prologue:
            packs = self.mtp_chain_packs
            packed = ttnn.slice(packs, (0, 0, 0, 0), (1, 1, 1, packs.shape[-1]))
            if packed.buffer_address() != packs.buffer_address():  # one depth: the whole-range slice is packs itself
                owned.append(packed)
        elif device_positions:
            state = self.mtp_chain_state
            row = ttnn.slice(state, (0, 0, 0, 0), (1, 1, 1, STATE_WIDTH))
            build_pack_device(self.pack_ops(), row, self.pack_layout(), inputs.packed)
            if row.buffer_address() != state.buffer_address():  # one depth: the whole-range slice is the state itself
                ttnn.deallocate(row)
        shard_argmax = feedback and coupled is None and getattr(self, "chain_shard_argmax", False)
        idx = val = ids = None
        try:
            # The head has no PLE layer: no n-gram field unpacked (the chain's n-gram row is the zero row anyway).
            step = self._decode_pass(inputs, owned, packed=packed, ngram=False)
            if prologue:
                h = chain.residual  # read by the fuse before the layer output overwrites it (residual_out)
            else:
                source = ttnn.concat([chain.rows, chain.residual], dim=2)
                h = ttnn.matmul(chain.select, source, compute_kernel_config=COMPUTE_EXACT)
                ttnn.deallocate(source)
            shape_only = torch.zeros(self.rows, self.cols, dtype=torch.long)  # embed_tokens takes the ids from device
            logits = self.mtp.logits(h, shape_only, step, ids=step.ids_device, residual_out=chain.residual)
            if not prologue:
                ttnn.deallocate(h)
            if shard_argmax:
                ids = self.shard_argmax_ids(logits)
            else:
                idx, val, rm = self._greedy_device(logits)
                if coupled is not None:  # each chip's candidates per user (the plain decode's program shape)
                    candidates = self._verify_candidates_device(logits, rm)
                ttnn.deallocate(rm)
            ttnn.deallocate(logits)
        finally:
            for t in owned:
                ttnn.deallocate(t)
        if prologue:
            self._advance_chain_packs()
        elif device_positions:
            self._advance_chain_state()
            ttnn.copy(chain.select_residual, chain.select)
        if not feedback:
            return idx, val
        if ids is None:
            ids = self._resolve_greedy_device(idx, val)
        greedy = None
        if coupled is not None:
            if coupled.key_blocks > 1:  # this depth's keys from the stack written before the chain
                coupled.next_keys()
            greedy, (ids, readback) = ids, coupled.sample(*candidates, ids)
            for t in (*candidates, readback):  # the chain's drafts need no coverage check: they only move acceptance
                ttnn.deallocate(t)
        ttnn.copy(ids, inputs.token_ids.tensor)  # the next depth's input tokens: this depth's drafts
        if device_positions and self.mtp_drafts_stack is not None:  # this depth's drafts onto the stack (read once)
            self._push_drafts(ids)
        return (idx, val, ids) if greedy is None else (idx, val, ids, greedy)

    def shard_argmax_ids(self, logits):
        """Device logits (_logits_device: fp32 TILE [1, 1, cols, vocab / cols] per chip) -> the row's greedy ids, uint32
        ROW_MAJOR [1, cols] on every chip of the row (_resolve_greedy_device's layout and ids) by tt/shard_argmax.py.
        Device ops only; the caller owns the result."""
        if self._shard_argmax is None:
            from models.demos.qwen38_flash_next.tt.shard_argmax import ShardArgmax

            self._shard_argmax = ShardArgmax(self.mesh, self.vocab, self.cols, cluster_axis=self.args.tp_axis)
        return self._shard_argmax(logits)

    def ensure_mtp_depth_slots(self, n):
        """At least n persistent per-depth draft tensors (mtp_depth_ids, _token_ids' layout: uint32 [1, cols] per mesh
        row), allocated before any trace (spec_trace.DeviceChain copies each depth's drafts into its slot)."""
        while len(self.mtp_depth_ids) < n:
            assert not self.traces_exist(), f"MTP depth slots for {n} depths after a trace was captured: prepare first"
            self.mtp_depth_ids.append(self._token_ids(torch.zeros(self.rows, self.cols, dtype=torch.long)))
        depths = max(n, 1)
        if self.mtp_chain_state is None or self.mtp_chain_state.shape[-2] < depths:
            assert not self.traces_exist(), f"MTP chain state for {n} depths after a trace was captured: prepare first"
            for t in (self.mtp_chain_state, self._chain_state_zero):
                if t is not None:
                    ttnn.deallocate(t)
            self.mtp_chain_state = ttnn.to_device(
                self._chain_state_host(torch.zeros(self.rows, self.cols, depths, STATE_WIDTH)),
                self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._chain_state_zero = ttnn.to_device(
                self._chain_state_host(torch.zeros(self.rows, self.cols, 1, STATE_WIDTH)),
                self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self._allocate_chain_packs(depths)
        if self.mtp_drafts_stack is None or self.mtp_drafts_stack.shape[0] < depths:
            if self.mtp_drafts_stack is not None:
                ttnn.deallocate(self.mtp_drafts_stack)
            self.mtp_drafts_stack = self._drafts_stack_zeros(depths)
        self.pack_ops()  # the builder's constants, before any capture

    def _allocate_chain_packs(self, depths):
        """mtp_chain_packs for `depths` depths (zeros until a chain prologue builds them) and _chain_pack_zero (the pack
        of _chain_state_zero, built on device here, before any capture)."""
        for t in (self.mtp_chain_packs, self._chain_pack_zero):
            if t is not None:
                ttnn.deallocate(t)
        layout = self.pack_layout()
        self.mtp_chain_packs = ttnn.to_device(
            ttnn.from_torch(
                torch.zeros(1, 1, depths, layout.width, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            ),
            self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self._chain_pack_zero = build_pack_from_bits(self.pack_ops(), self._chain_state_zero, layout)

    def chain_prologue_device(self, chain):
        """Device ops only (a SlotVerifyTrace captures them as its chain prologue, replayed before a chain's depths,
        after the chain state, the select and the first tokens are written): every depth's position pack from the
        chain state in one build (into mtp_chain_packs), and the depth-2 input residual, chain.select over [chain.rows;
        chain.residual] (the exact one-hot matmul a depth ran before chain_prologue), into chain.residual."""
        packs = build_pack_from_bits(self.pack_ops(), self.mtp_chain_state, self.pack_layout())
        ttnn.copy(packs, self.mtp_chain_packs)
        ttnn.deallocate(packs)
        source = ttnn.concat([chain.rows, chain.residual], dim=2)
        h = ttnn.matmul(chain.select, source, compute_kernel_config=COMPUTE_EXACT)
        ttnn.deallocate(source)
        ttnn.copy(h, chain.residual)
        ttnn.deallocate(h)

    def _advance_chain_packs(self):
        """Device: the chain packs' rows up one (row 0: the next depth's), the zero state's pack last."""
        packs = self.mtp_chain_packs
        depths = packs.shape[-2]
        if depths < 2:
            return
        rest = ttnn.slice(packs, (0, 0, 1, 0), (1, 1, depths, packs.shape[-1]))
        shifted = ttnn.concat([rest, self._chain_pack_zero], dim=2)
        ttnn.deallocate(rest)
        ttnn.copy(shifted, packs)
        ttnn.deallocate(shifted)

    def _drafts_stack_zeros(self, depths):
        """uint32 ROW_MAJOR [depths, cols] per chip (every chip of a mesh row the row's ids), zeros, on device."""
        host = torch.zeros(self.rows * depths, self.cols * self.cols, dtype=torch.int32)  # chip (r, c): its block
        return ttnn.to_device(
            ttnn.from_torch(
                host,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
            ),
            self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def chain_drafts_host(self, depths):
        """After a chain: the drafts of its last `depths` depths, one read of mtp_drafts_stack -> [int64 [rows, cols]]
        oldest first (the chips of a row must agree)."""
        stack = self.mtp_drafts_stack
        d_all = stack.shape[0]
        one = self._row_chips_host(stack)
        if one is not None:
            rows = one.reshape(self.rows, d_all, self.cols).long()
            return [rows[:, d] for d in range(d_all - depths, d_all)]
        compose = ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1))
        host = ttnn.to_torch(stack, mesh_composer=compose).reshape(self.rows, d_all, self.cols, self.cols).long()
        if not torch.equal(host, host[:, :, :1].expand_as(host)):
            raise RuntimeError(f"the chips of a mesh row disagree: {host.tolist()}")
        rows = host[:, :, 0]  # [rows, d_all, cols]
        return [rows[:, d] for d in range(d_all - depths, d_all)]

    def pack_layout(self):
        if self._pack_layout is None:
            self._pack_layout = PackLayout.of(self)
        return self._pack_layout

    def pack_ops(self):
        """The device pack builder (tt/decode_pack_device.py TtnnOps) with its column constants made."""
        if self._pack_ops is None:
            self._pack_ops = TtnnOps(self.mesh, lean=getattr(self, "pack_build_lean", True))
            self._pack_ops.prepare(self.pack_layout())
        return self._pack_ops

    def _chain_state_host(self, state):
        """fp32 [rows, cols, depths, STATE_WIDTH] (state rows) -> the host tensor of the chain state (chip (r, c): [1, 1,
        depths, STATE_WIDTH] uint32 ROW_MAJOR, the rows' integers: state_row_ints; the pack builder typecasts them)."""
        return ttnn.from_torch(
            state_row_ints(state).contiguous(),  # sharded on (rows, cols): chip (r, c) gets [1, 1, depths, STATE_WIDTH]
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
        )

    def write_chain_state(self, positions, takes):
        """A chain's per-depth positions and takes (int / bool [depths, rows, cols], depth 2 first) -> the device chain
        state, one write on DECODE_CQ (queued behind the step's replays). Rows past the given depths are zero."""
        layout = self.pack_layout()
        depths = self.mtp_chain_state.shape[-2]
        assert positions.shape[0] <= depths, f"{positions.shape[0]} chain depths, state for {depths}"
        if takes.any():  # decode_fields' bound checks: ttnn.embedding does not check the RoPE rows
            top = int(positions[takes].max())
            assert top < self.args.max_seq_len, "a chain depth past max_seq_len"
            assert top + layout.rope_offset < self._rope_table.shape[-2], f"chain position {top} outside the RoPE table"
        state = torch.zeros(self.rows, self.cols, depths, STATE_WIDTH)
        for d in range(positions.shape[0]):
            state[:, :, d] = state_rows(positions[d], takes[d])
        ttnn.copy_host_to_device_tensor(self._chain_state_host(state), self.mtp_chain_state, cq_id=DECODE_CQ)

    def accept_layout(self, k):
        """The AcceptLayout of a verify step of k drafts on this model (its GDN selection's conv taps / slots, the chain
        state's rows)."""
        sel = self.gdn_selection
        # The chain state's rows: the widest captured k's depths (ensure_mtp_depth_slots allocates them only when a k
        # >= 2 compiles; a k = 1 step compiled before that must not get another layout, whose constants and programs
        # would then be made inside its accept capture: "Writes are not supported during trace capture", 2026-11-27).
        widest = max((t.k for t in getattr(self, "verify_traces", ())), default=k)
        rows = max(widest - 1, 1)
        if self.mtp_chain_state is not None:
            rows = max(rows, self.mtp_chain_state.shape[-2])
        return AcceptLayout(
            cols=self.cols, k=k, taps=sel.conv_taps, slots=sel.slots, sel_width=SEL_WIDTH, chain_rows=rows
        )

    def accept_ops(self, k):
        """The device accept's ops (tt/accept_device.py TtnnOps) with the constants of k's layout made (before any
        capture)."""
        if self._accept_ops is None:
            self._accept_ops = AcceptOps(self.mesh, COMPUTE_EXACT)
        self._accept_ops.prepare(self.accept_layout(k))
        return self._accept_ops

    def accept_verify_device(self, inputs, ids, picks, drafts, k, chain=None, chain_token_ids=None, key_sel=None):
        """Device ops only (an accept trace captures them): a verify step's accept from its input ids, picks and MTP
        drafts (uint32 [1, n * cols] per chip, token-major) and set 0's state row in the verify row (verify_inputs with
        spec_accept_on_device) -> the GDN slot selection's four tensors written in place (as GdnSlotSelection.write's
        unpack), and with a chain its select, position state (mtp_chain_state) and first tokens (chain_token_ids)
        -> the intermediates (the caller frees them, or keeps them for a trace). key_sel (a Gumbel-coupled chain's
        DeviceSampler input, fp32 TILE [1, 1, cols, 1] per chip): each user's kept - 1 written there too, the block of
        the chain's key window its draws take (tt/gumbel_coupling.py chain_window)."""
        sel = self.gdn_selection
        assert sel is not None, "accept on device needs the GDN prefix scan's selection"
        lay = self.accept_layout(k)
        ops = self.accept_ops(k)
        position_at = inputs.state_at(0)  # set 0's state row: chip rows or the written row's layout
        state_bits = ttnn.slice(inputs.tensor, (0, 0, 0, position_at), (1, 1, 1, position_at + STATE_WIDTH))
        ops.owned.append(state_bits)
        out = accept_device(ops, ids, picks, drafts, state_bits, lay)
        temps, ops.owned = ops.owned, []

        def own(t):
            temps.append(t)
            return t

        def into(src, dst):
            shaped = ttnn.reshape(src, tuple(dst.shape))
            if shaped.buffer_address() != src.buffer_address():
                temps.append(shaped)
            ttnn.copy(shaped, dst)

        into(out["sel_u32"], sel.tensor)
        into(out["own_sel"], sel.own_sel)
        into(out["sel"], sel.ple_sel)
        into(own(ttnn.typecast(out["conv"], ttnn.bfloat16)), sel.conv_select)
        if chain is not None:
            into(own(ttnn.typecast(out["chain_select"], ttnn.bfloat16)), chain.select)
            # the chain state's integers (uint32, as _chain_state_host writes them): typecast, then row-major
            chain_ints = own(ttnn.typecast(out["chain_state"], ttnn.uint32))
            into(own(ttnn.to_layout(chain_ints, ttnn.ROW_MAJOR_LAYOUT)), self.mtp_chain_state)
            into(out["firsts_u32"], chain_token_ids.tensor)
        if key_sel is not None:  # the row's users' sel as a column (exact: a transpose moves the fp32 values)
            into(own(ttnn.transpose(out["sel"], -2, -1)), key_sel)
        return temps

    def verify_device_sets(self, inputs, owned):
        """Device: a verify step's input sets (VerifyInputs.device_sets) with their position packs built on device
        from the row's state rows (verify_device_positions) -> [SlotDecodeInputs]; tensors made go into owned."""
        build = None
        if self.verify_device_positions:
            ops, layout = self.pack_ops(), self.pack_layout()

            def build(states):  # every set's state row in one build ([1, 1, n, STATE_WIDTH]), then one pack row each
                stacked = states[0] if len(states) == 1 else ttnn.concat(states, dim=2)
                packs = build_pack_from_bits(ops, stacked, layout)
                if stacked is not states[0]:
                    ttnn.deallocate(stacked)
                if len(states) == 1:
                    return [packs]
                rows = [ttnn.slice(packs, (0, 0, t, 0), (1, 1, t + 1, layout.width)) for t in range(len(states))]
                ttnn.deallocate(packs)
                return rows

        sets = inputs.device_sets(owned, build_positions=build)
        layout = getattr(inputs, "chip_layout", None)
        if layout is not None and layout.embed_dims:
            stacked = self.verify_ngram_rows(inputs.tensor, layout, owned)
            for t, one in enumerate(sets):
                one.ngram_values = VerifySetRows(stacked, t, self.cols, owned)
            inputs.ngram_stacked = stacked  # the pass's PLE layers take all rows at once (_verify_pass)
        return sets

    def verify_ngram_rows(self, row, layout, owned):
        """Device: the chip rows' n-gram embeddings (slots.VerifyChipRowLayout: each chip its own user's) -> {PLE layer
        index: bf16 TILE [1, 1, n * users, E], token-major (row t * users + u: user u's input t)}, every set at once.
        One all_gather along the mesh row on the last dim ([1, 1, L * n, E] per chip -> [1, 1, L * n, users * E]: row
        (l, t) holds the row's users' chunks side by side, user-major, as the old token row's n-gram field), then per
        layer its n rows reshaped to n * users rows of E and converted as _unpack_decode converts one set (tilize,
        bitcast, typecast: exact, the values are bf16). The gather moves whole aligned pages (E * 4 bytes) as they are.
        Tensors made go into owned."""
        TILE, n, e = ttnn.TILE_LAYOUT, layout.n, layout.embed_dim
        dram, users, chunks = ttnn.DRAM_MEMORY_CONFIG, self.cols, len(layout.embed_dims) * layout.n

        def own_new(out, source):  # out made from source: owned unless it shares source's buffer (freed with it)
            if out.buffer_address() != source.buffer_address():
                owned.append(out)
            return out

        start = layout.ngram_start
        part = own_new(ttnn.slice(row, (0, 0, 0, start), (1, 1, 1, start + chunks * e)), row)
        pieces = gather_pieces(e)
        if pieces == 1:
            mine = own_new(ttnn.reshape(part, (1, 1, chunks, e)), part)
            gathered = ttnn.all_gather(mine, dim=3, cluster_axis=self.args.tp_axis, memory_config=dram)
            owned.append(gathered)
        else:  # rows wider than a fabric packet: each chunk as `pieces` rows, gathered on dim 2 (see gather_pieces)
            mine = own_new(ttnn.reshape(part, (1, chunks, pieces, e // pieces)), part)
            joined = ttnn.all_gather(mine, dim=2, cluster_axis=self.args.tp_axis, memory_config=dram)
            owned.append(joined)  # [1, chunks, users * pieces, e / pieces]: per chunk the users' rows in chip order
            gathered = own_new(ttnn.reshape(joined, (1, 1, chunks, users * e)), joined)
        out = {}
        for li, (layer, _) in enumerate(layout.embed_dims):
            if chunks == n:  # one PLE layer: every gathered row is its
                rows = gathered
            else:
                rows = own_new(ttnn.slice(gathered, (0, 0, li * n, 0), (1, 1, (li + 1) * n, users * e)), gathered)
            bits = own_new(ttnn.reshape(rows, (1, 1, n * users, e)), rows)
            tiled = own_new(ttnn.to_layout(bits, TILE), bits)
            values = own_new(ttnn.bitcast(tiled, ttnn.float32), tiled)
            out[layer] = own_new(ttnn.typecast(values, ttnn.bfloat16), values)  # exact: the values are bf16
        return out

    def _check_rope_rows(self, positions, takes):
        """decode_fields' bound check for a state the device turns into a pack: ttnn.embedding does not check the RoPE
        rows it reads."""
        if takes.any():
            top = int(positions[takes].max())
            assert (
                top + self.pack_layout().rope_offset < self._rope_table.shape[-2]
            ), f"position {top} past the RoPE table"

    def _push_drafts(self, ids):
        """Device: the drafts stack's rows up one, these ids ([1, cols] per chip) last."""
        stack = self.mtp_drafts_stack
        d_all = stack.shape[0]
        row = ttnn.reshape(ids, (1, self.cols))
        if d_all == 1:
            ttnn.copy(row, stack)
            return
        rest = ttnn.slice(stack, (1, 0), (d_all, self.cols))
        shifted = ttnn.concat([rest, row], dim=0)
        ttnn.deallocate(rest)
        ttnn.copy(shifted, stack)
        ttnn.deallocate(shifted)

    def _advance_chain_state(self):
        """Device: the chain state's rows up one (row 0: the next depth's), a zero row last."""
        state = self.mtp_chain_state
        depths = state.shape[-2]
        if depths < 2:
            return
        rest = ttnn.slice(state, (0, 0, 1, 0), (1, 1, depths, STATE_WIDTH))
        shifted = ttnn.concat([rest, self._chain_state_zero], dim=2)
        ttnn.deallocate(rest)
        ttnn.copy(shifted, state)
        ttnn.deallocate(shifted)

    def mtp_chain_drafts(
        self, first, kept, active, limits, k, from_verify=True, depth_runner=None, depth=None, deferred=None
    ):
        """Drafts 1..k of every user (tt/mtp.py run_chain): first int [rows, cols] (draft 1: the head's draft after the
        user's last kept input, or mtp_first_draft's), kept int [rows, cols] (the inputs each user kept in the verify
        step that made draft 1; any with from_verify=False: after mtp_first_draft), active bool [rows, cols], limits
        int [rows, cols] (the most drafts each user's next step may take). depth_runner(chain, tokens, takes,
        positions) -> drafts [rows, cols] runs one depth (default: eager, _chain_depth_eager; a SlotVerifyTrace's
        replays a chain trace). k: the width of the verify step that made draft 1 (its rows are the chain's source);
        depth: the drafts to make (default k; the next step's width when a step policy changes it, tt/spec_policy.py:
        every depth replays the same chain program). deferred: a runner that feeds the depths on device and reads the
        drafts once (spec_trace.DeviceChain: start(chain, first, takes), enqueue(chain, depth, takes, positions),
        collect(depths)) instead of depth_runner's read per depth (mtp.run_chain_deferred). The head's running block
        sum is put back afterwards. -> int64 [rows, cols, depth]."""
        depth = k if depth is None else depth
        from models.demos.qwen38_flash_next.tt.mtp import (
            chain_activity,
            chain_source_rows,
            run_chain,
            run_chain_deferred,
        )

        chain = self.mtp_chains[k]
        runner = depth_runner or self._chain_depth_eager
        active = torch.as_tensor(active, dtype=torch.bool)
        kept = torch.where(active, torch.as_tensor(kept, dtype=torch.long), 1)  # any valid row for the others
        base = self.slots.position.clone()  # depth 2's position: right after draft 1's
        chain.write_select(chain_source_rows(kept, self.cols, k, from_verify))

        def depth_step(d, tokens, takes):
            if d == 3 and from_verify:  # from depth 3 on, every user's input is the previous depth's residual
                chain.write_select(chain_source_rows(kept, self.cols, k, from_verify=False))
            return runner(chain, tokens, takes, torch.where(takes, base + d - 2, base))

        # With the head's block sum in prefix slots, the sum after each user's last kept input is in its selected
        # slot: into the live sum first, which the chain's passes read; saved and put back around them as before. The
        # next verify pass starts from the selected slot again (the same value: the chain writes only the live sum).
        self.settle_mtp_block_sum()
        chain.save_block_sum()
        try:
            if deferred is None:
                return run_chain(first, active, limits, depth, depth_step)

            def enqueue(d, takes):
                # as depth_step: from depth 3 on, the previous depth's residual (with device positions the chain
                # trace switches the select itself)
                if d == 3 and from_verify and not getattr(deferred, "device_positions", False):
                    chain.write_select(chain_source_rows(kept, self.cols, k, from_verify=False))
                deferred.enqueue(chain, d, takes, torch.where(takes, base + d - 2, base))

            if getattr(deferred, "device_positions", False) and depth > 1:  # every depth's positions, one write
                takes = chain_activity(active, limits, depth)  # as run_chain_deferred's
                positions = torch.stack([torch.where(takes[d - 2], base + d - 2, base) for d in range(2, depth + 1)])
                self.write_chain_state(positions, takes)
            deferred.start(chain, torch.as_tensor(first, dtype=torch.long), active)
            return run_chain_deferred(first, active, limits, depth, enqueue, deferred.collect)
        finally:
            chain.restore_block_sum()

    def _chain_depth_eager(self, chain, tokens, takes, positions):
        inputs = SlotDecodeInputs()
        try:
            self.decode_position_inputs(takes, inputs=inputs, positions=positions)
            self.decode_token_inputs(tokens, takes, inputs, ngram=self._zero_ngram())
            idx, val = self.mtp_chain_device(inputs, chain)
            drafts = self._greedy_host(idx, val)
            ttnn.deallocate(idx)
            ttnn.deallocate(val)
        finally:
            inputs.free()
        return drafts

    def _settle_all(self, mixers):
        for m in mixers:
            m.settle_slots()
        for layer in self._ple_layers():
            layer.settle_ple_slots()
        for layer in self._block_sum_scan_layers():
            layer.attention.indexer.settle_slots()
        self.gdn_selection.write(torch.zeros(self.rows, self.cols, dtype=torch.long))

    def embed_tokens(self, tokens, ids=None):
        """Host token ids [rows, N] -> their embeddings [1, 1, N, H] (row r's on mesh row r, full width on every chip
        of the row); ids: the same ids already on device (the caller keeps them). The MTP head's token input."""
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
        return full

    def lm_head_logits(self, x):
        """Mixed hidden state [1, 1, N, H] -> device logits (vocab sharded over each row's columns), fp32: the LM
        head alone (the main model's mixer comes before it in _logits_device; the MTP head brings its own)."""
        return ttnn.linear(x, self.lm_head, dtype=ttnn.float32, compute_kernel_config=COMPUTE_LM_HEAD)

    def _logits(self, h):
        """Residual [1, 1, N, 4H] -> host logits [rows, N, vocab] (fp32)."""
        logits = self._logits_device(h)
        out = self._logits_host(logits)
        ttnn.deallocate(logits)
        return out

    def _logits_device(self, h):
        """Residual [1, 1, N, 4H] -> device logits (vocab sharded over each row's columns), fp32."""
        x = self.mixer.mix(h)
        logits = self.lm_head_logits(x)
        ttnn.deallocate(x)
        return logits

    def _greedy_device(self, logits):
        """Device logits (_logits_device) -> each chip's best candidate per user of its row, over its vocab part:
        (index in the part [1, 1, cols, 1] uint32, value [1, 1, cols, 1] fp32, both ROW_MAJOR), and the logits
        ROW_MAJOR [1, 1, cols, vocab / cols] (_logits_row_major, which the full read-back reads). Device ops only (a
        decode trace captures them); _greedy_host picks among the row's chips. The caller keeps logits and owns the
        outputs. On the ROW_MAJOR logits, because there both ops split the users' rows over the cores: on the TILE
        logits argmax runs on one core (~5.6 ms per step) and gather scans the whole part per tile row (~31 ms)."""
        rm = self._logits_row_major(logits)
        idx = ttnn.argmax(rm, dim=-1, keepdim=True)  # first index of the part's maximum
        # The logit at that index, gathered (a copy, so the exact fp32 value: a max reduction rounds its inputs).
        val = ttnn.gather(rm, dim=-1, index=idx)
        return idx, val, rm

    def _greedy_host(self, idx, val):
        """_greedy_device's candidates -> greedy token ids [rows, M] (long; M = the residual's rows per mesh row: cols
        in a decode step, its users' inputs in a verify step): per row the highest value over its mesh row's chips, the
        lowest vocabulary index among equal maxima, so the same ids as torch.argmax of the full logits. Reads back 2
        values per row and chip instead of the vocabulary."""
        cols = self.cols
        compose = ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 3))
        # [rows, 1, M, chips]: row m of mesh row r, the candidate of the row's chip c (vocab part c)
        idx_h = ttnn.to_torch(idx, mesh_composer=compose).reshape(self.rows, -1, cols).long()
        val_h = ttnn.to_torch(val, mesh_composer=compose).reshape(self.rows, -1, cols).float()
        return greedy_merge_host(idx_h, val_h, self.vocab // cols)

    def _resolve_greedy_device(self, idx, val, users=None):
        """_greedy_device's candidates -> the row's greedy token ids on device, uint32 ROW_MAJOR [1, cols] on every
        chip of the row (the layout of _token_ids: the embedding of the next step takes it as it is), the same ids as
        _greedy_host (op for op: greedy_merge_device_emulation). Device ops only (a decode trace captures them); the
        caller owns the result. As upstream Flash-Next's resolve_greedy_lanes_on_device, without its tie-break
        epsilon (an exact tie goes to the first maximum, the lowest chip): each chip's [1, 1, users, 1] candidate
        columns are padded to GREEDY_GATHER_COLS (value -inf, index 0: one aligned page, so the all_gather copies the
        fp32 bits exactly; see GREEDY_GATHER_COLS) and gathered along the row ([1, 1, users, chips * 16]); argmax over
        the row picks the owner column (ROW_MAJOR fp32: its kernel compares the bit patterns as integers, exact; a TILE
        reduction would see the tile padding); the indices are rebased to global ids by _greedy_part_starts in fp32 on
        TILE (an exact SFPU add below FP32_EXACT_INTEGERS, broadcast over the users) and the owner's id is gathered (a
        copy) on ROW_MAJOR; the [1, 1, users, 1] id column becomes the [1, cols] id row, cast to uint32 on TILE."""
        TILE, RM, dram = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
        # users: the rows per mesh row, cols in a decode step (default), n * cols in a verify pass (tt/spec_trace.py).
        axis, users = self.args.tp_axis, self.cols if users is None else users
        owned = []

        def own(t):
            owned.append(t)
            return t

        def own_new(out, source):  # out made from source: owned unless it shares source's buffer (freed with it)
            if out.buffer_address() != source.buffer_address():
                owned.append(out)
            return out

        def reshape(t, shape):  # a view of t (no copy) is freed with t, a copy is owned
            return own_new(ttnn.reshape(t, shape), t)

        try:
            pad = ((0, 0), (0, 0), (0, 0), (0, GREEDY_GATHER_COLS - 1))
            padded = own_new(ttnn.pad(val, pad, value=float("-inf")), val)  # fp32 [1, 1, users, 16]: an aligned page
            values = own(ttnn.all_gather(padded, dim=3, cluster_axis=axis, memory_config=dram))  # [.., chips * 16]
            owner = own(ttnn.argmax(values, dim=-1, keepdim=True))  # uint32 [1, 1, users, 1]: the first maximum
            padded = own_new(ttnn.pad(idx, pad, value=0), idx)
            index = own(ttnn.all_gather(padded, dim=3, cluster_axis=axis, memory_config=dram))  # uint32, the same
            index_f32 = own(ttnn.typecast(own(ttnn.to_layout(index, TILE, memory_config=dram)), ttnn.float32))
            rebased = own(ttnn.add(index_f32, self._greedy_part_starts, memory_config=dram))  # global ids, fp32 TILE
            picked = own(ttnn.gather(own(ttnn.to_layout(rebased, RM, memory_config=dram)), dim=-1, index=owner))
            row = reshape(picked, (1, 1, 1, users))  # the id column as a row
            ids = own(ttnn.typecast(own(ttnn.to_layout(row, TILE, memory_config=dram)), ttnn.uint32))
            ids = own(ttnn.to_layout(ids, RM, memory_config=dram))
            out = ttnn.reshape(ids, (1, users))
            if out.buffer_address() == ids.buffer_address():  # a view: ids' buffer is the result's
                # By identity: list.remove compares with ==, which ttnn maps to an on-device ttnn.eq.
                owned[:] = [t for t in owned if t is not ids]
        finally:
            for t in owned:
                ttnn.deallocate(t)
        return out

    def _row_chips_host(self, t, cq_id=None):
        """A tensor every chip of a mesh row holds the same (merged ids) -> host [rows, *chip shape], each row from its
        column-0 chip when row_reads_one_chip, else None (the caller reads every chip and checks that a row's chips
        agree). row_read_mesh: one read of the whole mesh tensor (ttnn.from_device), the rows picked on the host; else
        one blocking read per mesh row (8 reads, ~0.55-0.6 ms each [M 2026-11-27]). cq_id: the command queue of the
        read(s) (default 0)."""
        if not getattr(self, "row_reads_one_chip", False):
            return None
        if getattr(self, "row_read_mesh", False):  # one read of the whole mesh tensor, then column 0 on the host
            host = ttnn.from_device(t, **({} if cq_id is None else {"queue_id": cq_id}))
            chips = ttnn.get_device_tensors(host)
            return torch.stack([ttnn.to_torch(chips[r * self.cols]) for r in range(self.rows)])
        chips = ttnn.get_device_tensors(t)  # mesh order: chip (r, c) at r * cols + c
        return torch.stack([ttnn.to_torch(chips[r * self.cols], **_on_queue(cq_id)) for r in range(self.rows)])

    def _row_ids_host(self, ids):
        """_resolve_greedy_device's ids of any number of rows M (uint32 [1, M] per chip, the same on every chip of a
        mesh row) -> host [rows, M] (long). One read; the chips of a row must agree."""
        m = ids.shape[-1]
        one = self._row_chips_host(ids)
        if one is not None:
            return one.reshape(self.rows, m).long()
        compose = ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 1))
        host = ttnn.to_torch(ids, mesh_composer=compose).reshape(self.rows, self.cols, m).long()
        if not torch.equal(host, host[:, :1].expand_as(host)):
            raise RuntimeError(f"the chips of a mesh row disagree: {host.tolist()}")
        return host[:, 0]

    def _greedy_ids_host(self, ids, cq_id=None):
        """_resolve_greedy_device's ids -> host [rows, cols] (long). Reads the 4 ids of every chip; the chips of a row
        must agree (each merged the same gathered candidates). cq_id: the command queue of the read (default 0)."""
        return self._row_values_host(ids, 1, cq_id=cq_id)[0]

    def _row_values_host(self, t, fields, cq_id=None):
        """A per-row uint32 tensor of `fields` values per user ([1, fields * cols] per chip, field-major), the same on
        every chip of a row -> `fields` host tensors [rows, cols] (long). One read (on command queue cq_id: default
        0); the chips of a row must agree."""
        one = self._row_chips_host(t, **_on_queue(cq_id))
        if one is not None:
            return one.reshape(self.rows, fields, self.cols).long().unbind(dim=1)
        compose = ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 1))
        host = ttnn.to_torch(t, mesh_composer=compose, **_on_queue(cq_id))
        host = host.reshape(self.rows, self.cols, fields * self.cols).long()
        if not torch.equal(host, host[:, :1].expand_as(host)):
            raise RuntimeError(f"the chips of a mesh row disagree: {host.tolist()}")
        return host[:, 0].reshape(self.rows, fields, self.cols).unbind(dim=1)

    def _candidates_device(self, logits, logits_rm, fused=None):
        """Device logits (_logits_device) and their ROW_MAJOR copy (_greedy_device) -> each chip's CANDIDATES_PER_CHIP
        best logits per user of its row, over its vocab part (tt/sampling.py): (index in the part [1, 1, cols, K]
        uint32, exact fp32 value [1, 1, cols, K], both ROW_MAJOR). ttnn.topk takes bf16 only, so it picks the positions
        (stable: lowest index among equal values) on a bf16 copy padded with -inf to a power of two, and the fp32
        logits are gathered there, from the ROW_MAJOR copy (on TILE, gather reads the whole part per tile row). Device ops only (a decode trace
        captures them). The caller keeps logits and owns the outputs. With fused_candidates: _candidates_program.
        fused: override fused_candidates (False: the top-k chain, any row count; _verify_candidates_device)."""
        if self.fused_candidates if fused is None else fused:
            return self._candidates_program(logits)
        x = ttnn.typecast(logits, ttnn.bfloat16)
        width = x.shape[-1]
        padded = 1 << (width - 1).bit_length()
        if padded != width:
            xp = ttnn.pad(x, ((0, 0), (0, 0), (0, 0), (0, padded - width)), value=float("-inf"))
            ttnn.deallocate(x)
            x = xp
        top_val, idx = ttnn.topk(x, CANDIDATES_PER_CHIP, dim=-1, largest=True, sorted=True, stable=True)
        ttnn.deallocate(x)
        ttnn.deallocate(top_val)
        if idx.dtype != ttnn.uint32:
            idx32 = ttnn.typecast(idx, ttnn.uint32)
            ttnn.deallocate(idx)
            idx = idx32
        idx_rm = ttnn.to_layout(idx, ttnn.ROW_MAJOR_LAYOUT)
        if idx_rm is not idx:
            ttnn.deallocate(idx)
        val = ttnn.gather(logits_rm, dim=-1, index=idx_rm)
        return idx_rm, val

    def sampling_candidates(self, logits, logits_rm):
        """A decode step's sampling candidates, computed on demand from its device logits (outside the decode trace,
        so greedy-only steps do not pay the top-k) -> _candidates_host's (global ids, fp32 values). Their programs
        are compiled in the decode traces' warm-up (warm_sampling_candidates), so this never compiles between trace
        replays; in an eager session the first call compiles them (with traces captured and no warm-up, ensure_warm
        raises)."""
        idx, val = self.candidates_device(logits, logits_rm)
        try:
            return self._candidates_host(idx, val)
        finally:
            ttnn.deallocate(idx)
            ttnn.deallocate(val)

    def candidates_device(self, logits, logits_rm):
        """_candidates_device with the warm check of sampling_candidates -> the device candidates (idx, val), which
        the caller frees."""
        keys = self.ensure_warm({CANDIDATES_WARM_KEY})
        programs = self._program_count()
        out = self._candidates_device(logits, logits_rm)
        self._check_no_new_programs(programs, "sampling candidates")
        self._mark_warm(keys)
        return out

    def device_sample(self, idx, val, greedy_ids):
        """DeviceSampler.sample with the warm check of sampling_candidates -> (the step's tokens on device ([1, cols]
        uint32 per chip), the read-back tensor ([1, 2 * cols] uint32 per chip: the tokens, then the users whose
        candidates failed the coverage check)), which the caller frees."""
        keys = self.ensure_warm({DEVICE_SAMPLING_WARM_KEY})
        programs = self._program_count()
        out = self.device_sampler.sample(idx, val, greedy_ids)
        self._check_no_new_programs(programs, "device sampling")
        self._mark_warm(keys)
        return out

    def warm_sampling_candidates(self, logits, logits_rm, greedy_ids=None):
        """Compile the sampling-candidate programs on these logits (a decode trace's warm-up, before its capture), and
        with device_sampling the device draw's on them and the step's merged greedy ids."""
        shapes = {CANDIDATES_WARM_KEY} | ({DEVICE_SAMPLING_WARM_KEY} if self.device_sampling else set())
        keys = self.ensure_warm(shapes)
        idx, val = self._candidates_device(logits, logits_rm)
        if self.device_sampling and greedy_ids is not None:
            for t in self.device_sampler.sample(idx, val, greedy_ids):
                ttnn.deallocate(t)
        for t in (idx, val):
            ttnn.deallocate(t)
        self._mark_warm(keys)

    def _candidates_host(self, idx, val):
        """_candidates_device's outputs -> (global vocabulary ids [rows, M, chips, K] long, fp32 values [rows, M,
        chips, K]): row m of mesh row r (M = cols users in a decode step, n * cols token-major rows in a sampled verify
        step), the K candidates of each chip of row r. Reads 2 x K values per row and chip."""
        cols = self.cols
        idx_h = self._per_chip_rows(idx).long()
        val_h = self._per_chip_rows(val).float()
        ids = idx_h + (torch.arange(cols) * (self.vocab // cols)).reshape(1, 1, cols, 1)
        return ids, val_h

    def _per_chip_rows(self, t):
        """A per-chip [1, 1, M, K] device tensor -> host [rows, M, cols, K] (row r, user / token row m, chip column c):
        the same tensor as ConcatMesh2dToTensor dims=(0, 3) reshaped, read chip by chip and stacked with torch. The mesh
        composer took several ms for these small parts (as for the logits, _logits_compose: ~120 vs ~10 ms), and a
        sampled verify step reads four such tensors (its candidates and the MTP head's)."""
        parts = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]  # mesh coordinates in row-major order
        assert len(parts) == self.rows * self.cols, (len(parts), self.rows, self.cols)
        stacked = torch.stack([p.reshape(p.shape[-2], p.shape[-1]) for p in parts])  # [rows * cols, M, K]
        return stacked.reshape(self.rows, self.cols, *stacked.shape[1:]).permute(0, 2, 1, 3)

    def _candidates_program(self, logits):
        """_candidates_device's outputs (index in the part uint32, fp32 value, ROW_MAJOR [1, 1, cols, K] per chip) from the
        LM-head candidate programs (tt/lm_head_topk.py LMCandidatesOp, TEN-115 2A) on the fp32 TILE logits: each chip's
        K best per user by exact fp32 order, ties to the lower index, best first. The greedy pair the programs also
        produce is freed: the step's greedy pair comes from its trace (_greedy_device). The caller owns the outputs."""
        if self._candidate_op is None:
            self._candidate_op = LMCandidatesOp(self.mesh, self.cols, self.vocab // self.cols, CANDIDATES_PER_CHIP)
        idx, val, greedy_idx, greedy_val = self._candidate_op(logits)
        ttnn.deallocate(greedy_idx)
        ttnn.deallocate(greedy_val)
        return idx, val

    def _logits_host(self, logits):
        """Device logits (_logits_device) -> host [rows, N, vocab] (fp32). The caller keeps the device tensor."""
        return self._logits_compose(self._logits_read(logits))

    def _logits_read(self, logits):
        """The read-back half of _logits_host: device logits -> the per-chip host tensors (waits for the device)."""
        return ttnn.from_device(logits)

    def decode_logits_read(self, logits_rm):
        """A decode step's ROW_MAJOR logits (decode_slots_device, untilized in the step) -> the per-chip host tensors.
        Only the users' rows are read back, not the tile padding (~15 -> ~1.6 ms per step), and the host does not
        untilize them. The untilize copies the values, so they are bit-equal to the TILE logits'. The read is enqueued
        on DECODE_CQ behind the step and blocks until the copy is on the host, so a later replay, which overwrites the
        trace's outputs, cannot change what it returns; the composition then works on the host copy only. TILE logits
        (a sampled verify head's with the candidate program, read only for a coverage fallback) read as well: the
        host untilizes them in to_torch (slower, and rare)."""
        return ttnn.from_device(logits_rm, queue_id=DECODE_CQ)

    def _logits_row_major(self, logits):
        """Device logits (TILE, the users' rows padded to a tile) -> ROW_MAJOR with only the users' rows."""
        return ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _logits_compose(self, logits):
        """The host half of _logits_host (and of a decode step's read-back, decode_logits_read): per-chip host logits
        -> [rows, N, vocab] fp32 torch. Each chip's [1, 1, N, vocab / cols] part is converted alone and the parts are
        concatenated with torch (row r: its chips' parts along the vocabulary): the same tensor as ConcatMesh2dToTensor
        dims=(0, 3), which took ~120 ms for a decode step's 32 x 1 MB parts against ~10 ms (most of it the per-chip
        to_torch)."""
        parts = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(logits)]  # mesh coordinates in row-major order
        assert len(parts) == self.rows * self.cols, (len(parts), self.rows, self.cols)
        cols = self.cols
        # Each mesh row's parts concatenated straight into its slice of one buffer: one copy, no row intermediates.
        out = torch.empty(self.rows, 1, parts[0].shape[-2], self.vocab, dtype=parts[0].dtype)
        for r in range(self.rows):
            torch.cat(parts[r * cols : (r + 1) * cols], dim=3, out=out[r : r + 1])
        return out.reshape(self.rows, -1, self.vocab).float()  # .float(): no copy for the fp32 logits

    def _full_head_tables(self, rope, decode=False):
        """The attention layers' full-head RoPE tables, built once per step for all of them (AttentionOpts.full_head_rope)
        -> {"cos_full", "sin_full"}, or {} when the attention keeps the partial RoPE."""
        if self.attention_opts is None or not self.attention_opts.full_head_rope:
            return {}
        heads = self.args.n_local_heads if decode else None
        cos_full, sin_full = full_head_tables(
            self.mesh, rope["cos"], rope["sin"], self.args.head_dim, decode_heads=heads
        )
        return {"cos_full": cos_full, "sin_full": sin_full}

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

    def prefill_residuals(self, tokens):
        """A teacher-forced prefill that returns every position's final residual (the four-stream hidden state after
        the last layer, before the hyper-connection mixer: the MTP head's hidden input) -> host fp32 [rows, T, 4H].
        tokens [rows, T] host ids, T a multiple of PREFILL_CHUNK (row layout, as prefill). Leaves the sequence
        prefilled, as prefill does."""
        tokens = torch.as_tensor(tokens)
        assert tokens.dim() == 2 and tokens.shape[0] == self.rows, f"tokens {tuple(tokens.shape)}: one row per mesh row"
        t = tokens.shape[1]
        assert t % PREFILL_CHUNK == 0 and t <= self.args.max_seq_len, f"prefill length {t}"
        self._check_tokens(tokens, "prefill")
        self.reset_state()
        out = []
        for start in range(0, t, self.prefill_chunk):
            h = self._prefill_chunk(tokens[:, start : start + self.prefill_chunk], start)
            chips = ttnn.get_device_tensors(h)  # the residual is replicated over each mesh row: column 0's
            out.append(torch.stack([ttnn.to_torch(chips[r * self.cols]).float()[0, 0] for r in range(self.rows)]))
            ttnn.deallocate(h)
        self.position = t
        return torch.cat(out, dim=1)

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
            rope.update(self._full_head_tables(rope))
        try:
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
        """The row-split steps of an n-token prompt (row_split.plan_row_split with this model's QSA budget). The last
        step's chunk is on the coarse grid (row_split.coarse_chunk) where it still fits max_seq_len: fewer step keys,
        so fewer traces to capture at start-up (capture_split_traces)."""
        return plan_row_split(
            n,
            self.rows,
            self.split_chunk,
            dense_limit=self._qsa_budget(),
            coarse_last=True,
            max_end=self.args.max_seq_len,
        )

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

        With the MTP head loaded, the head runs over the prompt in every step too (_split_runs_mtp): the user's chip
        then holds the head's KV and QSA state over the prompt, its last position paired with a pad token (that pair's
        next token is the first output token, not known during the split). No last prompt residual is kept, so there is
        no first draft (mtp_first_draft); the first verify step of the user brings no drafts, its later steps draft.

        The split runs on every chip: it overwrites every chip's attention caches and the GDN / PLE state of the user's
        column on every mesh row. So no other slot may be in use: a live user in another slot is refused (ValueError,
        before any state changes); free the slots of finished users first (Qwen38FlashNextForCausalLM frees the slots
        vLLM no longer holds). A live user in `slot` itself is replaced."""
        table = self.slots
        assert table is not None, "prefill_slot_split needs slot_users=True"
        self.settle_gdn_slots()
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
        all_warm = keys <= self._warm_shapes
        programs = self._program_count()
        index = getattr(self, "prefix_cache", None)
        if index is not None:
            # From here the split writes every chip's attention caches (a failed split too): no chip's KV holds what the
            # index recorded, and a snapshot restored over it would resume on the wrong KV.
            index.overwritten()
        tracer = self._split_tracer() if self.trace_split else None
        table.start([slot])
        begun = []
        try:
            for layer in self.layers:
                begun.append(layer)
                layer.begin_slot_split(c)
            logits = self._run_row_split(tokens, steps, tracer)
            if tracer is not None and all_warm:
                # Capture the untraced step keys now (the split state is still the fixed split buffers): only when
                # every program of this prompt had run before, so that no program compiles after a capture
                # (split_trace.py). The next prompt with the same step keys replays them.
                self._check_no_new_programs(programs, "prefill_slot_split")
                tracer.capture(self._split_steps(tokens, steps, capturing=True))
        except BaseException:
            # The original error is the one raised; a cleanup failure is only logged. The slot never holds a user.
            for err in self._end_slot_split(begun, c, completed=False):
                logger.error(f"prefill_slot_split slot {slot}: cleanup after the failed split also failed: {err!r}")
            table.free(slot)
            try:
                self._free_split_inputs()
            except Exception as err:  # noqa: BLE001 - the split's own error is the one raised
                logger.error(
                    f"prefill_slot_split slot {slot}: freeing the split inputs after the failure failed: {err!r}"
                )
            raise
        errors = self._end_slot_split(begun, c, completed=True)
        self._free_split_inputs()
        if errors:
            table.free(slot)
            raise errors[0]
        table.position[r, c] = n
        if (
            index is not None
        ):  # the user's chip holds its prompt (no snapshots: the split saves none; see snapshot_slot)
            index.commit((r, c), tokens)
            index.record(0, n)
        self._mark_warm(keys)
        self._check_no_new_programs(programs, "prefill_slot_split")
        return logits

    def _free_split_inputs(self):
        """Free the row split's persistent step inputs that no live split trace reads (every one without a trace): an
        eager step allocates its inputs again on its next run (and writes them before every use, so a buffer made
        while traces exist is safe), while inputs kept per step shape pile up in serving DRAM: the warm-up's split
        variants (62 at the 1M context) and every shape served eagerly after (TEN-162)."""
        if self._row_split is None:
            return
        if self.split_trace is not None:
            self.split_trace.retain_inputs()
        else:
            self._row_split.free_inputs()

    def log_serving_dram(self):
        """After every start-up trace (row-split, decode, verify): log the DRAM serving starts with (the largest free
        block per chip against serving_dram_headroom, which capture_split_traces kept) -> (allocated, total, largest
        free block) bytes per chip, or None when the device does not report DRAM."""
        dram = dram_per_chip(getattr(self, "mesh", None))
        if dram is None:
            return None
        split = getattr(self, "split_trace", None)
        live = len(split.traces) if split is not None else 0
        logger.info(
            f"serving DRAM after start-up: {dram_line(self.mesh)} (headroom {self.serving_dram_headroom / 2**20:.0f} "
            f"MiB; {live} row-split trace(s) live)"
        )
        return dram

    def _kv_caches(self):
        """Every attention layer's KV caches (the MTP head's too)."""
        layers = list(self.layers)
        mtp = getattr(self, "mtp", None)
        if mtp is not None and getattr(mtp, "layer", None) is not None:
            layers.append(mtp.layer)
        return [cache for layer in layers if not layer.is_linear for cache in getattr(layer.attention, "kv_caches", ())]

    def pin_kv_pads(self):
        """Serving start-up, after every trace and with no capture after it (the split traces frozen or off, no slot
        prefill traces): the KV caches' zero query heads made so far stay; free_served_kv_pads frees later ones. ->
        whether pinned (not when a later capture could read a pad made while serving)."""
        split = getattr(self, "split_trace", None)
        if getattr(self, "slot_prefill_cache_enabled", False) or (split is not None and not split.frozen):
            return False
        if split is None and getattr(self, "trace_split", False) and self.captures_split_at_startup():
            return False  # split traces would be captured on first use
        for cache in self._kv_caches():
            cache.pin_pads()
        return True

    def free_served_kv_pads(self):
        """After a served prefill: free the zero query heads its new shapes made in the KV caches (pin_kv_pads; a
        no-op before) -> how many were freed."""
        return sum(cache.free_unpinned_pads() for cache in self._kv_caches())

    def _split_tracer(self):
        if self.split_trace is None:
            self.split_trace = SplitStepTrace(self)
        return self.split_trace

    def _split_variant(self, plan):
        """The QSA shape of a row-split step (SlotQSAIndexer.split_shape; None without attention layers): with its
        chunk and first / last it selects the step's ops, its warm key and its trace key (RowSplitStep.key)."""
        indexer = self._indexer()
        return indexer.split_shape(plan) if indexer is not None else None

    def _split_steps(self, tokens, steps, capturing=False):
        n = tokens.numel()
        last = len(steps) - 1
        return [
            RowSplitStep(
                self._row_split,
                plan,
                n,
                is_first=i == 0,
                is_last=i == last,
                tokens=tokens,
                capturing=capturing,
                variant=self._split_variant(plan),
            )
            for i, plan in enumerate(steps)
        ]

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
        return [
            (("split", plan.chunk, i == 0, i == len(steps) - 1, self._split_variant(plan)), i)
            for i, plan in enumerate(steps)
        ]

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

    def _split_runs_mtp(self):
        """Whether a row-split step also runs the MTP head over its tokens: the head loaded, one user per chip and
        mtp_split_prompt."""
        on = getattr(self, "mtp_split_prompt", False)  # (stand-ins built without __init__ have none: off)
        return on and getattr(self, "mtp", None) is not None and getattr(self, "slots", None) is not None

    def _split_layers(self):
        """The decoder layers a row-split step runs: the main layers, then the MTP head's when it runs too
        (_split_runs_mtp). Their host effects are a trace replay's (split_trace.py)."""
        return [*self.layers, self.mtp.layer] if self._split_runs_mtp() else list(self.layers)

    def _split_attention(self):
        """The attention of the attention layers a row-split step runs (their prefill caches are freed after it)."""
        return [layer.attention for layer in self._split_layers() if not layer.is_linear]

    def _row_split_mesh(self):
        """The row split's mesh helpers, built once with their constants (row weights, the GDN layers' identity
        states) up front, so that no step allocates them -> RowSplitMesh."""
        if self._row_split is None:
            gdn_shapes = {(layer.attention.Nv, layer.attention.Dk) for layer in self.layers if layer.is_linear}
            self._row_split = RowSplitMesh(self.mesh).prepare(identity_shapes=sorted(gdn_shapes))
        return self._row_split

    def _run_row_split(self, tokens, steps, tracer=None):
        """The steps of a row-split prefill of tokens [n] from a fresh state -> host logits [vocab] of the last token.
        tracer: SplitStepTrace (prefill_slot_split with trace_split): a step whose key has a trace replays it."""
        self._row_split_mesh()
        logits = None
        ngram_before = self._ngram_stats()
        try:
            split_steps = self._split_steps(tokens, steps)
            for i, step in enumerate(split_steps):
                # The n-gram lookups of the next step while this one runs (the first step's before its other inputs).
                for upcoming in ([step] if i == 0 else []) + split_steps[i + 1 : i + 2]:
                    self._ngram_ahead_split(upcoming)
                try:
                    traced = tracer is not None and tracer.has(step.key)
                    h = tracer.replay(step) if traced else self._prefill_split_step(step)
                    if step.is_last:
                        last = self._split_last_token(h, step)
                        logits = self._logits(last)[step.last_row, -1]  # [rows, 1, vocab] -> the last token's row
                        ttnn.deallocate(last)
                    if not traced:  # a trace's output stays (the next replay of its key writes it again)
                        ttnn.deallocate(h)
                finally:
                    step.close()
        finally:
            # As prefill_slots: a decode trace replayed after the split may overwrite what the indexers keep (a split
            # step's own tails and RoPE are its persistent step inputs, not these caches).
            _free_prefill_caches(self._split_attention())
            self._end_ngram_prefill("row-split prefill", ngram_before)
        return logits

    def _split_last_token(self, h, step):
        """The residual [1, 1, 1, 4H] of the prompt's last token in each row's chunk (the last row's is the one used):
        a one-hot pick at last_valid - 1 (a step input; exact for bf16), so the ops do not depend on where the prompt
        ends; the slice at the host value otherwise."""
        if h.dtype != ttnn.bfloat16:
            v = step.last_valid
            return ttnn.slice(h, (0, 0, v - 1, 0), (1, 1, v, h.shape[-1]))

        def select(s):
            m = torch.zeros(s.rows, 1, 1, s.chunk)
            m[..., s.last_valid - 1] = 1.0
            return m

        sel = step.input("last_token_select", select, ttnn.bfloat16)
        return ttnn.matmul(sel, h, compute_kernel_config=COMPUTE_EXACT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _prefill_split_step(self, step, n_layers=None):
        """One row-split step through every layer (the first n_layers: warm-up) -> residual [1, 1, C, 4H] (row r: its
        chunk). With _split_runs_mtp the MTP head then runs on that residual and the next tokens (its pairs at the
        step's positions; the prompt's last position pairs with a pad token, its next token is not known yet), writing
        only its own caches; the warm-up runs it too, so its programs exist before any capture."""
        # The step's inputs go into persistent buffers (RowSplitStep.input; not freed here).
        row_ids = step.row_ids()
        ids = step.input("token_ids", lambda s: s.row_ids().to(torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        rope, full = {}, {}
        if self.has_attention:
            tables = self.args.rope_tables

            def rope_rows(s, i):  # (cos, sin)[i] at every row's positions, [rows, 1, chunk, dim]
                return tables.host(s.positions().reshape(-1))[i].reshape(s.rows, 1, s.chunk, tables.dim)

            rope["cos"] = step.input("rope_cos", lambda s: rope_rows(s, 0), ttnn.bfloat16)
            rope["sin"] = step.input("rope_sin", lambda s: rope_rows(s, 1), ttnn.bfloat16)
            # Full-head tables: device ops on the step's cos / sin, once per step for every attention layer.
            full = self._full_head_tables(rope)
            rope.update(full)
        try:
            h = self._embed(row_ids, ids=ids)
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
            if self._split_runs_mtp():  # the head over the step's tokens: its KV and QSA state over the prompt
                mtp_ids = step.input(
                    "mtp_token_ids",
                    lambda s: s.mtp_row_ids().to(torch.int32),
                    ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                self.mtp.prefill_split(h, step.mtp_row_ids(), mtp_ids, step, PREFILL_CHUNK, rope)
            return h
        finally:
            for t in full.values():  # the step inputs (cos, sin) stay: persistent buffers
                ttnn.deallocate(t)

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
            rope.update(self._full_head_tables(rope, decode=True))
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

    def release_slot_prefill_trace_cache(self):
        """Release cached prefill traces before mesh shutdown."""
        cache = getattr(self, "_slot_prefill_trace_cache", None)
        if cache is not None:
            cache.release()
            self._slot_prefill_trace_cache = None

    def reset_slot_prefill_cache_stats(self):
        """Reset serving statistics without changing resident traces."""
        self._slot_prefill_stats = {}

    def slot_prefill_cache_stats(self):
        """Return a snapshot of completed slot-prefill statistics."""
        return {key: dict(value) for key, value in getattr(self, "_slot_prefill_stats", {}).items()}

    def _record_slot_prefill(self, prompts, outcome):
        """Record completed serving calls, excluding startup work."""
        if getattr(self, "_slot_prefill_warming", False) or getattr(self, "_slot_prefill_capture_allowed", False):
            return

        if not hasattr(self, "_slot_prefill_stats"):
            self.reset_slot_prefill_cache_stats()

        users = len(prompts)
        key = f"c{users}:{outcome}"
        entry = self._slot_prefill_stats.setdefault(key, {"calls": 0, "requests": 0})
        entry["calls"] += 1
        entry["requests"] += users

    def _prefill_slots_counted_eager(self, prompts, reason, all_logits=False, start=0, save_at=None):
        result = self._prefill_slots_eager(
            prompts,
            all_logits=all_logits,
            start=start,
            save_at=save_at,
        )
        self._record_slot_prefill(prompts, reason)
        return result

    def prefill_slots(self, prompts, all_logits=False, start=0, save_at=None):
        """Dispatch slot prefill to prefill trace cache or prefix-aware eager prefill."""
        # vLLM passes per-slot save plans even when no snapshots are
        # requested. Only non-empty plans require eager execution.
        has_snapshot_requests = any(bool(plan) for plan in (save_at or {}).values())
        # Cached prefill does not preserve the last prompt residuals
        # required by the MTP head.
        needs_mtp_prompt_state = getattr(self, "mtp", None) is not None

        if not self.slot_prefill_cache_enabled:
            reason = "disabled"
        elif start != 0:
            reason = "prefix_resume"
        elif has_snapshot_requests:
            reason = "snapshot_write"
        elif needs_mtp_prompt_state:
            reason = "mtp"
        else:
            return self._prefill_slots_cached(prompts, all_logits=all_logits, save_at=save_at)

        return self._prefill_slots_counted_eager(
            prompts,
            reason,
            all_logits=all_logits,
            start=start,
            save_at=save_at,
        )

    def _prefill_slots_eager(self, prompts, all_logits=False, start=0, save_at=None):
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
        self.settle_gdn_slots()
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
        # The host's part of the prefill: until the layers of every pass are enqueued (the logits readback waits for
        # the device). Close to the whole prefill time when the host issuing ops is the limit (perf/bench.py prints it).
        issue_s = 0.0
        ngram_before = self._ngram_stats()
        pass_inputs = self._slot_pass_inputs(prompts, lengths, new, passes)
        try:
            for begin, n in passes:
                issue_t0 = time.perf_counter()
                ids, valid = next(pass_inputs)  # (with lookups ahead: the next pass's start here)
                ends = new & (lengths > begin) & (lengths <= begin + n)
                chunk = PrefillChunk.build(self.mesh, begin, n, valid, ends, ratio)
                cos, sin = self.args.rope_tables.prefill(self.mesh, n, start=begin)
                step = SlotPass("prefill", ids, valid, cos=cos, sin=sin, chunk=chunk)
                try:
                    h = self._run_slot_layers(step)
                    if self.mtp is not None:
                        self._mtp_prefill_pass(h, prompts, lengths, new, begin, n, cos, sin, ratio)
                    issue_s += time.perf_counter() - issue_t0  # the MTP head's prompt pass is the prefill's work too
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
                    if self.mtp is not None:  # the last prompt residuals: the MTP head's first pair (mtp_first_draft)
                        chips = ttnn.get_device_tensors(last)
                        for r, c in ends.nonzero().tolist():
                            self._mtp_last_h[r * self.cols + c] = ttnn.to_torch(chips[r * self.cols]).float()[0, 0, c]
                    out = self._logits(last)  # [rows, cols, vocab]
                    ttnn.deallocate(last)
                    for r, c in ends.nonzero().tolist():
                        logits[r * self.cols + c] = out[r, c]
                ttnn.deallocate(h)
                self._save_snapshots({s: (begin + n, qs[begin + n]) for s, qs in save_at.items() if begin + n in qs})
        finally:
            _free_prefill_caches(attention)
            self.last_prefill_issue_s = issue_s
            self._end_ngram_prefill("prefill_slots", ngram_before)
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

    def _mtp_prefill_pass(self, h, prompts, lengths, new, begin, n, cos, sin, ratio):
        """The MTP head on a prefill pass (h: the main layers' output rows): pairs (h_t, prompt token t + 1) at the
        pass's positions, filling the head's KV cache and QSA state. A user's last prompt position is left out (its
        next token is the first output token, mtp_first_draft runs that pair)."""
        table = self.slots
        mtp_len = (lengths - 1).clamp(min=0) * new
        valid = (mtp_len - begin).clamp(0, n) * new
        if not valid.any():
            return
        ends = new & (mtp_len > begin) & (mtp_len <= begin + n)
        ids = torch.zeros(self.rows, self.cols, n, dtype=torch.long)
        for s, p in prompts.items():
            r, c = table.chip(s)
            v = int(valid[r, c])
            ids[r, c, :v] = p[begin + 1 : begin + 1 + v]
        chunk = PrefillChunk.build(self.mesh, begin, n, valid, ends, ratio)
        try:
            step = SlotPass("prefill", ids, valid, cos=cos, sin=sin, chunk=chunk)
            out = self.mtp.forward(h, ids.reshape(self.rows, -1), step)
            ttnn.deallocate(out)
        finally:
            chunk.free()

    def mtp_first_draft(self, tokens, active):
        """After prefill_slots (MTP head loaded): the head's pair (last prompt residual, first output token) of every
        active slot at its last prompt position, which also completes the head's KV and QSA state there. tokens int
        [rows, cols] (each slot's first output token) -> drafts int64 [rows, cols] (the token after it)."""
        assert self.mtp is not None, "mtp_first_draft needs load_mtp"
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(self.rows, self.cols)
        active = torch.as_tensor(active, dtype=torch.bool).reshape(self.rows, self.cols)
        H4 = self.args.dim * self.args.hc_count
        last = torch.zeros(self.rows, 1, self.cols, H4)
        for r, c in active.nonzero().tolist():
            last[r, 0, c] = self._mtp_last_h[r * self.cols + c]
        h = ttnn.from_torch(
            last,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, dims=(0, None), mesh_shape=tuple(self.mesh.shape)),
        )  # [1, 1, cols, 4H] per chip: mesh row r's users
        positions = torch.where(active, self.slots.position - 1, self.slots.position)
        inputs = SlotDecodeInputs()
        owned = []
        try:
            self.decode_position_inputs(active, inputs=inputs, positions=positions)
            self.decode_token_inputs(tokens, active, inputs, ngram=self._zero_ngram())
            step = self._decode_pass(inputs, owned)
            # The chain residual takes the head's output: a chain after the first draft starts there (mtp_chain_drafts).
            logits = self.mtp.logits(h, tokens, step, ids=step.ids_device, residual_out=self.mtp_chain_residual)
            idx, val, rm = self._greedy_device(logits)
            drafts = self._greedy_host(idx, val)
            for t in (logits, idx, val, rm):
                ttnn.deallocate(t)
        finally:
            ttnn.deallocate(h)
            for t in owned:
                ttnn.deallocate(t)
            inputs.free()
        return drafts

    def _zero_ngram(self):
        """PLE n-gram embeddings of zeros for every PLE layer ({layer index: bf16 [rows, users, E]}): token inputs of a
        pass only the MTP head runs (its layer has no PLE), so no n-gram context advances."""
        return {
            layer.layer_idx: torch.zeros(self.rows, self.cols, layer.ngram.cfg.embed_dim, dtype=torch.bfloat16)
            for layer in self._ple_layers()
        }

    def _decode_pass(self, inputs, owned, packed=None, ngram=True):
        """The decode SlotPass of a step's inputs (_unpack_decode; the unpacked tensors go into owned). packed: the
        position pack to unpack instead of inputs.packed (a chain depth's row of mtp_chain_packs); ngram: unpack the
        PLE layers' n-gram fields (False for a pass of the MTP head alone, which has no PLE layer)."""
        ids, rows, cos, sin, qsa, keep, ngram = self._unpack_decode(inputs, owned, packed=packed, ngram=ngram)
        return SlotPass(
            "decode",
            inputs.tokens[..., None],
            inputs.active.long(),
            cos=cos,
            sin=sin,
            rows=rows,
            positions=inputs.positions,
            active=inputs.active,
            qsa=qsa,
            ids_device=ids,
            ngram=ngram or None,
            keep=keep,
        )

    def _slot_pass_tokens(self, prompts, lengths, new, begin, n):
        """The tokens of the slot prefill pass (begin, n) -> (ids int64 [rows, cols, n], 0 past a user's tokens;
        valid [rows, cols]: each new user's tokens in the pass)."""
        valid = (lengths - begin).clamp(0, n) * new
        ids = torch.zeros(self.rows, self.cols, n, dtype=torch.long)
        for s, p in prompts.items():
            r, c = self.slots.chip(s)
            v = int(valid[r, c])
            ids[r, c, :v] = p[begin : begin + v]
        return ids, valid

    def _slot_pass_inputs(self, prompts, lengths, new, passes):
        """The tokens of the slot prefill passes, one pass per next() -> (ids, valid) as _slot_pass_tokens, each
        pass's built once. With ngram_lookup_ahead, handing out a pass first starts the n-gram lookups of the pass
        after it (_ngram_ahead; before the first pass its own too), so they run while the pass handed out is issued.
        Without it nothing is built or started ahead."""
        if not self.ngram_lookup_ahead:
            for begin, n in passes:
                yield self._slot_pass_tokens(prompts, lengths, new, begin, n)
            return
        tokens = contexts = None
        for k, (begin, n) in enumerate(passes):
            if k == 0:
                tokens = self._slot_pass_tokens(prompts, lengths, new, begin, n)
                contexts = self._ngram_ahead(*tokens)
            upcoming = None
            if k + 1 < len(passes):
                upcoming = self._slot_pass_tokens(prompts, lengths, new, *passes[k + 1])
                contexts = self._ngram_ahead(*upcoming, contexts)
            yield tokens
            tokens = upcoming

    def _ngram_ahead(self, ids, valid, contexts=None):
        """Start the PLE n-gram lookups of a slot prefill pass on the lookup thread (Qwen38NGramEmbedding.prefetch),
        with the inputs its layers will ask for: per PLE layer, the ids [rows, n] of every column with a valid row,
        after the column's contexts. contexts: {(layer index, column): [rows, ngram_size - 1]}, what the last call
        returned (default: the layers' contexts now, for the first pass) -> the contexts after this pass, each row
        after its valid tokens (PLEUserState.ngram_forward_rows). A pass whose inputs turn out different looks its
        rows up as without this: the result of a lookup is only taken for equal ids and contexts."""
        after = {}
        for layer in self._ple_layers():
            prefetch = getattr(layer.ngram, "prefetch", None)
            if prefetch is None:
                continue
            for c, state in enumerate(layer.ple_states):
                key = (layer.layer_idx, c)
                before = contexts[key] if contexts and key in contexts else state.token_context.clone()
                if bool(valid[:, c].any()):
                    prefetch(ids[:, c], before)
                    width = before.shape[1]
                    before = torch.stack(
                        [torch.cat([before[r], ids[r, c, : int(valid[r, c])]])[-width:] for r in range(ids.shape[0])]
                    )
                after[key] = before
        return after

    def _ngram_ahead_split(self, step):
        """_ngram_ahead for a row-split step: its rows' ids after the tokens before each row's chunk (_ple_split)."""
        if not self.ngram_lookup_ahead:
            return
        for layer in self._ple_layers():
            prefetch = getattr(layer.ngram, "prefetch", None)
            if prefetch is not None:
                cfg = layer.ngram.cfg
                prefetch(step.row_ids(), step.row_context(cfg.ngram_size - 1, cfg.eos_token_id))

    def _ngram_stats(self):
        """The PLE layers' n-gram host times so far, summed (Qwen38NGramEmbedding.stats). The uploads include the
        row split's writes of its n-gram step inputs (MeshInputs.write; eager steps and trace replays)."""
        total = {}
        for layer in self._ple_layers():
            stats = getattr(layer.ngram, "stats", None)
            for name, value in (stats() if stats is not None else {}).items():
                total[name] = total.get(name, 0) + value
        split = getattr(self, "_row_split", None)
        written = getattr(getattr(split, "inputs", None), "written", {})
        for layer in self._ple_layers():
            writes, seconds = written.get(("ngram", layer.layer_idx), (0, 0.0))
            total["uploads"] = total.get("uploads", 0) + writes
            total["upload_s"] = total.get("upload_s", 0.0) + seconds
        return total

    def _end_ngram_prefill(self, what, before):
        """The end of a prefill: forget the lookups started ahead that nobody took, and log the host time its n-gram
        lookups and uploads took (before: _ngram_stats at its start)."""
        for layer in self._ple_layers():
            drop = getattr(layer.ngram, "drop_prefetched", None)
            if drop is not None:
                drop()
        now = self._ngram_stats()
        d = {name: value - before.get(name, 0) for name, value in now.items()}
        if d.get("lookups"):
            logger.info(
                f"{what}: n-gram lookups {d['lookups']} ({d['ahead']} started ahead), {1e3 * d['lookup_s']:.1f} ms "
                f"waited; uploads {d['uploads']}, {1e3 * d['upload_s']:.1f} ms"
            )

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

    def _prefill_other_live_users(self, prompts):
        """Return the live slots not participating in this prefill."""
        table = self.slots
        other_live = table.live.clone()

        for slot in prompts:
            other_live[table.chip(slot)] = False

        return other_live

    def _prefill_slots_cached(self, prompts, all_logits=False, save_at=None):
        """New users {slot: token ids [L]} (tt/slots.py: slot cols * r + c is chip (r, c)), prefilled together from
        position 0; every other slot keeps its state. -> {slot: logits [vocab] of its last prompt token}, or with
        all_logits {slot: logits [L, vocab] of every prompt token} (tests: ~1 MB of host logits per token and user).
        Their prompts go through the layers in passes of prefill_chunk tokens per user (fewer at the end, a multiple
        of PREFILL_CHUNK), user c's tokens in segment c of its mesh row; a user drops out after its last token."""

        assert save_at is None or all(
            not plan for plan in save_at.values()
        ), "snapshot-writing prefills must not reach the cache path"

        if not self.slot_prefill_cache_enabled:
            return self._prefill_slots_counted_eager(prompts, "disabled", all_logits=all_logits)

        from .slot_prefill_trace import SlotPrefillTraceCache

        # Capture is permitted only during explicit startup warm-up.
        # Serving may replay a compatible trace but must never capture a new
        # one after decode tracing (Gemma-4 GH #49083).
        if getattr(self, "_slot_prefill_warming", False):
            return self._prefill_slots_counted_eager(prompts, "warming", all_logits=all_logits)

        capture_allowed = getattr(self, "_slot_prefill_capture_allowed", False)
        if capture_allowed:
            if self.decode_trace is not None and self.decode_trace.traces:
                raise RuntimeError("Prefill trace capture must precede decode trace capture")
        else:
            from .slot_prefill_trace import signature

            cache = getattr(self, "_slot_prefill_trace_cache", None)
            table = self.slots
            if not prompts or table is None:
                return self._prefill_slots_counted_eager(prompts, "invalid_input", all_logits=all_logits)

            # Match the signature before mutating slot or recurrent state.
            lengths = table.grid(
                {slot: torch.as_tensor(tokens).numel() for slot, tokens in prompts.items()},
                0,
            )
            total = int(lengths.max())
            passes = slot_cached_prefill_passes(total, self.args.max_seq_len)

            trace_length = slot_prefill_trace_shape(passes)
            if trace_length is None:
                return self._prefill_slots_counted_eager(prompts, "unsupported_shape", all_logits=all_logits)

            new = table.grid({slot: 1 for slot in prompts}, 0).bool()
            valid = lengths.clamp(0, trace_length) * new
            ends = new & (lengths > 0) & (lengths <= trace_length)
            sig = signature(0, trace_length, valid, ends)

            if cache is None or cache.get(sig) is None:
                return self._prefill_slots_counted_eager(prompts, "signature_miss", all_logits=all_logits)

        if getattr(self, "_slot_prefill_trace_cache", None) is None:
            self._slot_prefill_trace_cache = SlotPrefillTraceCache(
                self.mesh,
                max_entries=max(
                    1,
                    len(
                        slot_prefill_capture_plan(
                            self.rows,
                            self.cols,
                            self.args.max_seq_len,
                            self.slot_prefill_cache_c32,
                            self.slot_prefill_cache_c32_lengths,
                        )
                    ),
                ),
            )

        table = self.slots
        assert table is not None, "prefill_slots needs slot_users=True"
        assert prompts, "no prompts"

        # cached prefill is currently restricted to isolated
        # requests. Preserve existing users through the eager path.
        # This must run before table.start() and restart_users().
        if self.slot_prefill_cache_enabled:
            other_live = self._prefill_other_live_users(prompts)

            if bool(other_live.any()):
                return self._prefill_slots_counted_eager(prompts, "other_live_users", all_logits=all_logits)

        prompts = {s: torch.as_tensor(p, dtype=torch.long).flatten() for s, p in prompts.items()}
        for s, p in prompts.items():
            self._check_tokens(p[None], f"prefill slot {s}")
            assert 0 < p.numel() < self.args.max_seq_len, f"slot {s}: prompt of {p.numel()} tokens"
        lengths = table.grid({s: p.numel() for s, p in prompts.items()}, 0)
        new = table.grid({s: 1 for s in prompts}, 0).bool()
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        ratio = attention[0].indexer.cfg.compress_ratio if attention else 4  # the QSA block size
        total = int(lengths.max())
        logits = {}
        every = {s: [] for s in prompts}
        passes = slot_cached_prefill_passes(total, self.args.max_seq_len)
        trace_length = slot_prefill_trace_shape(passes)
        if trace_length is None:
            return self._prefill_slots_counted_eager(prompts, "unsupported_shape", all_logits=all_logits)
        # Before anything of the prefill runs (restart_users included).
        keys = self.ensure_warm(self._prefill_programs(passes, lengths, new, all_logits))
        programs = self._program_count()
        created_prefill_trace = False
        serving_cache_hit = False
        # Serving eligibility and cache signature were already checked
        # before state mutation. No second lookup is required here.

        table.start(prompts)
        for layer in self.layers:
            layer.restart_users(new)
        persistent_inputs = {}
        persistent_chunks = {}
        persistent_gdn = {}
        persistent_ple = {}
        ngram_before = self._ngram_stats()
        pass_inputs = self._slot_pass_inputs(prompts, lengths, new, passes)
        try:
            for start, n in passes:
                ids, valid = next(pass_inputs)  # (with lookups ahead: the next pass's start here)
                ends = new & (lengths > start) & (lengths <= start + n)
                # Persistent inputs are reused across compatible chunk shapes.
                # Host-to-device copies happen before layer execution.
                ids_host = ids.reshape(self.rows, self.cols * n)
                ids_device = self._token_ids(ids_host)
                cos, sin = self.args.rope_tables.prefill(self.mesh, n, start=start)

                persistent = persistent_inputs.get(n)
                if persistent is None:
                    persistent = PersistentSlotPrefillInputs(ids_device, cos, sin)
                    persistent_inputs[n] = persistent
                else:
                    try:
                        persistent.update(ids_device, cos, sin)
                    finally:
                        ttnn.deallocate(ids_device)
                        ttnn.deallocate(cos)
                        ttnn.deallocate(sin)

                chunk = persistent_chunks.get(n)
                if chunk is None:
                    chunk = PrefillChunk.build(self.mesh, start, n, valid, ends, ratio)
                    persistent_chunks[n] = chunk
                else:
                    chunk.update(self.mesh, start, valid, ends, ratio)
                gdn_batched = self.slot_prefill_cache_c32 and self.rows * self.cols == 32 and bool((valid > 0).all())

                gdn_inputs = {}
                for layer in self.layers:
                    if not layer.is_linear:
                        continue
                    layer_inputs = {}
                    if gdn_batched:
                        layer_inputs["batched"] = layer.attention.prepare_prefill_users(valid, n)
                    else:
                        for c in range(self.cols):
                            if bool(valid[:, c].any()):
                                layer_inputs[c] = layer.attention.prepare_prefill_rows(valid[:, c], n)
                    gdn_inputs[layer.layer_idx] = layer_inputs

                gdn_key = (
                    n,
                    tuple(c for c in range(self.cols) if bool(valid[:, c].any())),
                    "batched" if gdn_batched else "per_column",
                )
                prepared_gdn = persistent_gdn.get(gdn_key)
                if prepared_gdn is None:
                    prepared_gdn = PersistentSlotGDNInputs(gdn_inputs)
                    persistent_gdn[gdn_key] = prepared_gdn
                else:
                    try:
                        prepared_gdn.update(gdn_inputs)
                    finally:
                        for users in gdn_inputs.values():
                            for tensors in users.values():
                                for tensor in tensors.values():
                                    ttnn.deallocate(tensor)

                # prepare PLE inputs before executing layers.
                # N-gram hashing and device uploads must not occur
                # inside TTNN trace capture.
                ple_embeddings = {}
                ple_selectors = {}

                active_columns = tuple(c for c in range(self.cols) if bool(valid[:, c].any()))

                for layer in self.layers:
                    if layer.ple is None:
                        continue

                    layer_embeddings = {}
                    layer_selectors = {}
                    hist = layer.ple.cfg.history_len

                    for c in active_columns:
                        state = layer.ple_states[c]
                        column_ids = ids[:, c]
                        column_valid = valid[:, c]

                        # Updates token_context exactly once per chunk.
                        embedding = state.ngram_forward_rows(
                            layer.ngram,
                            column_ids,
                            column_valid,
                        )
                        layer_embeddings[c] = embedding

                        # Same selection logic as _ple_slots().
                        sel = torch.zeros(
                            column_valid.shape[0],
                            hist,
                            hist + n,
                        )
                        offsets = torch.arange(hist)

                        for r, v in enumerate(column_valid.tolist()):
                            sel[r, offsets, v + offsets] = 1.0

                        layer_selectors[c] = layer._row_values(
                            sel,
                            ttnn.bfloat16,
                        )

                    ple_embeddings[layer.layer_idx] = layer_embeddings
                    ple_selectors[layer.layer_idx] = layer_selectors

                ple_key = (n, active_columns)
                prepared_ple = persistent_ple.get(ple_key)

                if prepared_ple is None:
                    prepared_ple = PersistentSlotPLEInputs(
                        ple_embeddings,
                        ple_selectors,
                    )
                    persistent_ple[ple_key] = prepared_ple
                else:
                    try:
                        prepared_ple.update(
                            ple_embeddings,
                            ple_selectors,
                        )
                    finally:
                        for collection in (
                            ple_embeddings,
                            ple_selectors,
                        ):
                            for layer_inputs in collection.values():
                                for tensor in layer_inputs.values():
                                    ttnn.deallocate(tensor)

                step = SlotPass(
                    "prefill",
                    ids,
                    valid,
                    cos=persistent.cos,
                    sin=persistent.sin,
                    chunk=chunk,
                    ids_device=persistent.ids_device,
                    ple_inputs=prepared_ple.embeddings,
                    ple_selectors=prepared_ple.selectors,
                    gdn_inputs=prepared_gdn.inputs,
                    force_prepared_gdn=(self.slot_prefill_cache_enabled and trace_length == n and start == 0),
                )
                # experimental, single-chunk production cache. Off by default.
                # Only one pass is supported: per-call buffer dictionaries can otherwise
                # alias different passes and invalidate captured device addresses.

                use_prefill_trace_cache = self.slot_prefill_cache_enabled and trace_length == n and start == 0
                h_owned_by_trace = False
                if use_prefill_trace_cache:
                    from .slot_prefill_trace import signature

                    sig = signature(start, n, valid, ends)
                    cache = self._slot_prefill_trace_cache

                    def release_request_inputs():
                        """Free only request-owned buffers, not capture-owned buffers."""
                        for collection in (persistent_ple, persistent_gdn, persistent_chunks, persistent_inputs):
                            for key, obj in list(collection.items()):
                                obj.free()
                                del collection[key]

                    entry = cache.get(sig)
                    if entry is not None:
                        # Fresh per-request tensors are temporary sources. Refresh
                        # captured addresses before replay; the finally block frees
                        # only these sources, never the cached owner.
                        try:
                            entry.buffers.refresh(
                                persistent_inputs,
                                persistent_chunks,
                                persistent_gdn,
                                persistent_ple,
                                mesh=self.mesh,
                                ratio=ratio,
                            )
                            ttnn.synchronize_device(self.mesh)
                            release_request_inputs()
                            replayed = entry.controller.replay(sig)
                            h = replayed
                            h_owned_by_trace = True
                            ttnn.synchronize_device(self.mesh)
                        except BaseException:
                            # A failed refresh or replay may leave persistent
                            # buffers or trace state inconsistent.
                            cache.invalidate(sig)
                            raise
                        serving_cache_hit = True
                        logger.debug(f"PREFILL CACHE HIT trace_id={entry.controller.trace.trace_id}")
                    else:
                        if not capture_allowed:
                            raise RuntimeError("Late prefill trace capture blocked: cache miss during serving")
                        # Only startup warm-up may create a captured graph.
                        prepare_only = getattr(self, "_slot_prefill_prepare_only", False)
                        entry = cache.entries.get(sig)
                        already_prepared = entry is not None

                        if prepare_only and already_prepared:
                            raise RuntimeError("Duplicate prefill trace preparation")

                        if not prepare_only and not already_prepared:
                            raise RuntimeError("Prefill trace inputs must be prepared before capture")

                        if entry is None:
                            entry = cache.create(sig)

                        try:
                            if not already_prepared:
                                for layer in self.layers:
                                    if layer.is_linear:
                                        continue
                                    indexer = layer.attention.indexer
                                    rope_key = indexer.prepare_trace_block_rope(start, n)
                                    entry.prepared_rope_keys.append((indexer, rope_key))

                            if not already_prepared:
                                entry.buffers.register(
                                    persistent_inputs,
                                    persistent_chunks,
                                    persistent_gdn,
                                    persistent_ple,
                                )

                                # Ownership now belongs to the cache. Clear the
                                # caller's mappings so its finally block cannot
                                # release buffers still referenced by the trace.
                                persistent_inputs = {}
                                persistent_chunks = {}
                                persistent_gdn = {}
                                persistent_ple = {}

                            else:
                                entry.buffers.refresh(
                                    persistent_inputs,
                                    persistent_chunks,
                                    persistent_gdn,
                                    persistent_ple,
                                    mesh=self.mesh,
                                    ratio=ratio,
                                )
                                ttnn.synchronize_device(self.mesh)
                                release_request_inputs()

                                step.ids_device = entry.buffers.inputs[n].ids_device
                                step.cos = entry.buffers.inputs[n].cos
                                step.sin = entry.buffers.inputs[n].sin
                                step.chunk = entry.buffers.chunks[n]
                                step.gdn_inputs = entry.buffers.gdn[gdn_key].inputs
                                step.ple_inputs = entry.buffers.ple[ple_key].embeddings
                                step.ple_selectors = entry.buffers.ple[ple_key].selectors

                            if not already_prepared:
                                # warm up production prefill before trace capture.
                                from .slot_prefill_trace import SlotPrefillStateSnapshot

                                snapshot = SlotPrefillStateSnapshot(self)
                                warm = None
                                try:
                                    warm = self._run_slot_layers(step)
                                    ttnn.synchronize_device(self.mesh)

                                    # Retain an output allocated before any
                                    # native trace becomes active.
                                    entry.buffers.register_output(warm)
                                    warm = None

                                    # Compile the output copy before capture.
                                    entry.buffers.run_into_output(lambda: ttnn.clone(entry.buffers.output))
                                    ttnn.synchronize_device(self.mesh)
                                finally:
                                    try:
                                        # Restore state even when warmup fails.
                                        ttnn.synchronize_device(self.mesh)
                                        snapshot.restore()
                                        ttnn.synchronize_device(self.mesh)
                                    finally:
                                        if warm is not None:
                                            ttnn.deallocate(warm)
                                        snapshot.release()

                            # Capture is supported only when no unrelated
                            # slots are live.
                            other_live = self._prefill_other_live_users(prompts)
                            if bool(other_live.any()):
                                raise RuntimeError("Cached prefill trace capture requires isolated slots")

                            # warm persistent-buffer refresh operations
                            # before the first replay. These operations run
                            # outside trace capture and preserve destination
                            # addresses referenced by the captured graph.
                            entry.buffers.refresh(
                                entry.buffers.inputs,
                                entry.buffers.chunks,
                                entry.buffers.gdn,
                                entry.buffers.ple,
                                mesh=self.mesh,
                                ratio=ratio,
                            )
                            ttnn.synchronize_device(self.mesh)

                            # Eager warm-up has compiled the required kernels.
                            # Capture and replay must not introduce new programs.
                            if prepare_only:
                                # Warm last-token extraction for cached shapes
                                # beyond the ordinary eager prefill chunk size.
                                if ends.any():
                                    sel = torch.zeros(self.rows, 1, self.cols, self.cols * n)
                                    for r, c in ends.nonzero().tolist():
                                        sel[r, 0, c, c * n + int(valid[r, c]) - 1] = 1.0

                                    last = self._pick_rows(entry.buffers.output, sel)
                                    try:
                                        self._logits(last)
                                        ttnn.synchronize_device(self.mesh)
                                    finally:
                                        ttnn.deallocate(last)

                                self._mark_warm(keys)
                                return {}

                            capture_programs = self._program_count()

                            # Trace capture records commands without executing inference.
                            # The following replay advances recurrent state exactly once.
                            entry.controller.capture(
                                sig,
                                lambda: entry.buffers.run_into_output(lambda: self._run_slot_layers(step)),
                            )

                            # execute the captured graph before
                            # consuming its output. Capture alone must not
                            # be treated as a completed inference.
                            replayed = entry.controller.replay(sig)
                            # Replay is blocking on CQ0; no additional
                            # device-wide synchronization is required.
                            ttnn.synchronize_device(self.mesh)
                            self._check_no_new_programs(capture_programs, "slot prefill trace capture/replay")
                            entry.ready = True
                            created_prefill_trace = True
                            h = replayed
                            h_owned_by_trace = True
                            logger.debug(f"PREFILL CACHE CAPTURE trace_id={entry.controller.trace.trace_id}")
                        except BaseException:
                            cache.invalidate()
                            raise
                else:
                    h = self._run_slot_layers(step)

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
                if not h_owned_by_trace:
                    ttnn.deallocate(h)
        finally:
            for prepared in persistent_ple.values():
                prepared.free()
            for prepared in persistent_gdn.values():
                prepared.free()
            for chunk in persistent_chunks.values():
                chunk.free()
            for persistent in persistent_inputs.values():
                persistent.free()
            _free_prefill_caches(attention)
            self._end_ngram_prefill("prefill_slots (cached)", ngram_before)
        table.position[new] = lengths[new]
        self._mark_warm(keys)

        if created_prefill_trace:
            # The initial trace construction may compile
            # previously unseen programs. Capture/replay has its
            # own program-count check; subsequent requests retain
            # the normal ensure_warm safety check.
            programs = self._program_count()

        self._check_no_new_programs(programs, "prefill_slots")
        result = {s: torch.cat(parts) for s, parts in every.items()} if all_logits else logits
        if serving_cache_hit:
            self._record_slot_prefill(prompts, "hit")
        return result

    def snapshot_slot(self, slot, kinds=("end",)):
        """Prefix caching: snapshot the state of the user in `slot` at its position now (a multiple of prefill_chunk
        the chip's KV holds) -> that position. For a row-split user: the split saves no snapshots while it runs (the
        user's state is spread over the rows), but once prefill_slot_split returns the state is in the slot
        (end_slot_split), as between slot passes, so it can be saved there; a prefill_slots resume from it then
        finishes the prompt (Qwen38FlashNextForCausalLM splits a conversation turn that way)."""
        index = self.prefix_cache
        assert index is not None, "snapshot_slot needs prefix_snapshots"
        table = self.slots
        chip = table.chip(slot)
        q = int(table.position[chip])
        assert bool(table.live[chip]), f"slot {slot}: no live user"
        assert (
            q > 0 and q % self.prefill_chunk == 0
        ), f"slot {slot}: snapshot at {q}, not a multiple of {self.prefill_chunk}"
        held = index.tokens.get(chip)
        assert held is not None and held.numel() >= q, f"slot {slot}: the chip's KV does not hold {q} tokens"
        keys = self.ensure_warm({("snapshot_save", chip[1])})
        programs = self._program_count()
        self._save_snapshots({slot: (q, set(kinds))})
        self._mark_warm(keys)
        self._check_no_new_programs(programs, "snapshot_slot")
        return q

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

    def _has_slot_prefill_trace(self):
        """Whether a captured prefill trace exists."""
        cache = getattr(self, "_slot_prefill_trace_cache", None)
        if cache is None:
            return False
        return any(entry.controller.trace.trace_id is not None for entry in cache.entries.values())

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
        if self._traces_exist():
            self._release_traces()  # fail with no trace left to replay against programs compiled after its capture
            raise AssertionError(
                f"{what} compiled {after - before} new program(s) while a trace existed: a warm key is "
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

    def wait_for_ngram_preload(self, timeout_s=None):
        """Before decode is served or timed: wait up to timeout_s seconds (default args.ngram_preload_wait_s, the
        QWEN38_NGRAM_PRELOAD_WAIT_S setting; 0: do not wait) for the n-gram table preload to finish, and log how long
        it waited and what the preload read. -> 'ready', 'loading' (the timeout passed first), 'failed', or 'off'
        without a preload. Decode works in every state; while loading, rows not read yet come from the disk."""
        preload = getattr(self, "ngram_preload", None)
        if preload is None:
            return "off"
        if timeout_s is None:
            timeout_s = getattr(self.args, "ngram_preload_wait_s", 0)
        t0 = time.perf_counter()
        preload.wait(timeout_s)
        waited = time.perf_counter() - t0
        state = preload.state()
        if state == "ready":
            logger.info(f"n-gram table preload ready, waited {waited:.1f} s for it: {preload.describe()}")
        elif state == "loading":
            logger.warning(
                f"n-gram table preload still loading after waiting {waited:.1f} s (limit {timeout_s} s): "
                f"{preload.describe()}; the first decode steps may read n-gram rows from disk"
            )
        else:
            logger.warning(f"n-gram table preload failed: {preload.describe()}; decode reads n-gram rows from disk")
        return state

    def ngram_preload_report(self):
        """The n-gram table preload for a result file: {state, bytes_read, total_bytes, seconds}, None without one."""
        preload = getattr(self, "ngram_preload", None)
        if preload is None:
            return None
        return {
            "state": preload.state(),
            "bytes_read": preload.bytes_read,
            "total_bytes": preload.total_bytes,
            "seconds": preload.seconds,
        }

    def ensure_warm(self, shapes):
        """Before running ops of these program variants (prefill_slots: _prefill_programs; decode: {("decode",
        width)}): none of them may be new while a trace exists (decode, split step or slot prefill). Compiling and
        running new programs between trace replays wedges the device's fetch queue (the hang upstream Gemma-4 avoids by
        warming its prefill buckets before any decode trace, GH #49083), and the traces are never released while
        serving, so every variant runs before the first capture (warm_up_prefill, SlotDecodeTrace.capture_all); a
        variant they miss fails here, before it runs. The keys must cover every Python branch that picks different ops
        or shapes; _check_no_new_programs reports one that does not. Only checks: the caller marks the keys warm
        (_mark_warm) once its ops have run, so a call that fails part way leaves them unwarmed and a retry (of the
        warm-up too) runs them again. -> the keys."""
        shapes = set(shapes)
        new = shapes - self._warm_shapes
        if new and self._traces_exist():
            raise RuntimeError(
                f"{len(new)} program variant(s) never ran before the traces were captured, e.g. "
                f"{sorted(map(repr, new))[:3]}: the warm-up (Qwen38FlashNextModel.warm_up_prefill before "
                "SlotDecodeTrace.capture_all) misses them"
            )
        return shapes

    def _traces_exist(self):
        """Whether any captured trace exists (decode: slot_trace.py; split steps: split_trace.py; slot prefill passes:
        slot_prefill_trace.py)."""
        # The verify traces (spec_trace.SlotVerifyTrace) are kept apart from _trace_sets: those are decode then the
        # prefill traces, and callers release the prefill ones by slicing it.
        traced = (*self._trace_sets(), *getattr(self, "verify_traces", ()))
        return any(t is not None and t.traces for t in traced) or self._has_slot_prefill_trace()

    def _trace_sets(self):
        return tuple(getattr(self, name, None) for name in ("decode_trace", "split_trace"))

    def _release_traces(self):
        """Release every captured trace (decode, split steps, slot prefill passes)."""
        for t in (*self._trace_sets(), *tuple(getattr(self, "verify_traces", ()))):
            if t is not None:
                t.release()
        self.release_slot_prefill_trace_cache()

    def traces_exist(self):
        """Whether any trace is captured (decode, split step, slot prefill, speculative verify): from then on no new
        program variant may run (ensure_warm)."""
        return self._traces_exist()

    def _mark_warm(self, shapes):
        """Record program variants after successful execution."""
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
        assert not self._traces_exist(), "warm_up_prefill runs before any capture"
        t0 = time.perf_counter()
        calls = warm_prefill_calls(self.rows, self.cols, self.prefill_chunk, self.args.max_seq_len)
        self._slot_prefill_warming = True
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
            self._slot_prefill_warming = False
            table.live[:] = False  # the dummy users, also when a pass fails
            # The split variants' persistent inputs (one set per step shape: 62 variants at the 1M context): no trace
            # reads them yet, and capture_split_traces runs every step it captures eagerly first.
            self._free_split_inputs()
        if getattr(self, "prefix_cache", None) is not None:
            self.warm_prefix_snapshots()
            self.prefix_cache.clear()  # the dummy prompts are no prefix of any request
        missing = self.serving_prefill_keys() - self._warm_shapes
        if missing:
            raise AssertionError(
                f"warm_up_prefill missed {len(missing)} variant(s), e.g. {sorted(map(repr, missing))[:3]}"
            )
        # Capture only after all program variants are warm and before decode.
        if self.slot_prefill_cache_enabled:
            if self.decode_trace is not None and self.decode_trace.traces:
                raise RuntimeError("Prefill warm-up capture attempted after decode tracing")

            # Prepare every supported topology before creating native
            # traces. Unsupported serving topologies retain eager fallback.
            capture_plan = slot_prefill_capture_plan(
                self.rows,
                self.cols,
                self.args.max_seq_len,
                self.slot_prefill_cache_c32,
                self.slot_prefill_cache_c32_lengths,
            )

            def capture_prefill(slots, n):
                try:
                    self.prefill_slots({slot: torch.zeros(n, dtype=torch.long) for slot in slots})
                finally:
                    for slot in slots:
                        if bool(table.live[table.chip(slot)]):
                            table.free(slot)

            self._slot_prefill_capture_allowed = True
            try:
                self._slot_prefill_prepare_only = True
                for slots, n in capture_plan:
                    capture_prefill(slots, n)

                self._slot_prefill_prepare_only = False
                cache = getattr(self, "_slot_prefill_trace_cache", None)

                if capture_plan:
                    if cache is None or len(cache.entries) != len(capture_plan):
                        raise AssertionError("Startup prefill trace preparation incomplete")

                    for entry in cache.entries.values():
                        if entry.ready or entry.controller.trace.trace_id is not None:
                            raise AssertionError("Prefill trace captured during preparation phase")

                for slots, n in capture_plan:
                    capture_prefill(slots, n)

            except BaseException:
                self.release_slot_prefill_trace_cache()
                raise
            finally:
                self._slot_prefill_prepare_only = False
                self._slot_prefill_capture_allowed = False

            cache = getattr(self, "_slot_prefill_trace_cache", None)
            if capture_plan:
                if cache is None or len(cache.entries) != len(capture_plan):
                    raise AssertionError("Startup prefill trace capture incomplete")
                if not all(entry.ready for entry in cache.entries.values()):
                    raise AssertionError("Startup prefill trace entry is not ready")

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

    def captures_split_at_startup(self):
        """Whether the serving start-up captures row-split step traces (capture_split_traces): traced split steps on,
        the server splits prompts, and the model can take the row split. The serving entry points (generator warm_up,
        the vLLM warmup_model_prefill) then compile the decode widths before (SlotDecodeTrace.warm_up_programs), so
        that no program compiles once a trace exists, and call capture_split_traces after warm_up_prefill."""
        return bool(self.trace_split and self.serving_row_split and self.row_split_unsupported() is None)

    def startup_split_keys(self):
        """The row-split trace keys (RowSplitStep.key) serving can take, in start-up capture order -> [(trace key,
        (prompt length, step index))]: a step of the shortest prompt that needs it first (a short prompt has few steps,
        so one eager step is a large part of its TTFT), and of those its earliest step. Only prompts longer than the
        server's split_min_tokens take the split (row_split.takes_row_split)."""
        lo = self.serving_split_min_tokens + 1
        span = self.rows * ROW_ALIGN
        keys = {}
        # As serving_split_keys: a plan only changes where the prompt crosses a multiple of span, so the first length
        # of each span (and lo itself) covers every plan.
        for n in sorted({lo} | set(range(-(-lo // span) * span + 1, self.args.max_seq_len, span))):
            if n >= self.args.max_seq_len or not self.split_fits(n):
                continue
            for (_, *key), i in self._split_step_keys(self._row_split_plan(n)):
                keys.setdefault(tuple(key), (n, i))
        return sorted(keys.items(), key=lambda kv: kv[1])

    def capture_split_traces(self):
        """Capture the row-split step traces serving can replay (startup_split_keys, in that order), at start-up after
        warm_up_prefill (every program variant ran, the decode widths included: captures_split_at_startup) and before
        any decode trace: at most split_trace.max_traces of them, and only while the trace region keeps the decode
        traces' reserve (split_trace.decode_trace_reserve, with speculative serving the verify traces' too) free. Then the set is frozen: serving never captures a split
        trace (a capture on first use cost that request 14-16 s), and a key without a trace runs eagerly. Logs which
        keys are traced and which are not. -> {"traced", "eager", "trace_bytes", "seconds"}, or None when the server
        does not split (captures_split_at_startup)."""
        if not self.captures_split_at_startup():
            return None
        decode = getattr(self, "decode_trace", None)
        if decode is not None and decode.traces:
            raise RuntimeError("row-split trace capture attempted after decode tracing")
        unwarmed = {("decode", w) for w in self.decode_widths()} - self._warm_shapes
        if unwarmed:
            raise RuntimeError(
                f"row-split trace capture before the decode widths compiled ({sorted(unwarmed)[:3]}): run "
                "SlotDecodeTrace.warm_up_programs first"
            )
        order = self.startup_split_keys()
        if not order:
            return None
        t0 = time.perf_counter()
        tracer = self._split_tracer()
        tracer.frozen = False  # a retried warm-up (its traces released) captures again
        tracer.over_budget.clear()
        region = trace_memory(self.mesh)
        # the decode traces' room, and the verify traces' with speculative serving (their SlotVerifyTrace objects exist
        # and compiled before this capture: the vLLM warmup_model_prefill)
        reserve = decode_trace_reserve(len(self.decode_widths()), len(getattr(self, "verify_traces", ())))
        limit = region["total"] - reserve if region else None
        programs = self._program_count()
        untried = "max_traces"
        # DRAM: a capture's eager runs leave buffers that releasing the trace later does not give back (TEN-162: 8 keys
        # took 2.1 GiB per chip at the 1M context, and released they freed none of it), so the keys are captured only
        # while the largest free block stays above what serving needs (serving_dram_headroom) plus what the decode /
        # verify capture takes after, counting the most DRAM one capture took so far.
        mesh = getattr(self, "mesh", None)
        headroom = getattr(self, "serving_dram_headroom", 0)
        dram_floor = headroom + DECODE_TRACE_DRAM_BYTES if headroom else 0
        per_key = 0
        for key, (n, i) in order:
            if len(tracer.traces) >= tracer.max_traces:
                break
            before = dram_per_chip(mesh) if dram_floor else None
            if before is not None and before[2] - per_key < dram_floor:
                untried = "dram_headroom"
                break
            self._capture_split_key(tracer, key, n, i, limit)
            after = dram_per_chip(mesh) if before is not None else None
            if after is not None:
                per_key = max(per_key, before[2] - after[2])
            if key in tracer.over_budget or key in tracer.unfit:
                # the room left for the decode traces (or the region) is used up: the later keys stay eager
                untried = "after_over_budget" if key in tracer.over_budget else "after_unfit"
                break
        self._check_no_new_programs(programs, "capture_split_traces")
        tracer.freeze()
        keys = [k for k, _ in order]
        summary = tracer.summary(keys, untried)
        trace_bytes = sum((tracer.capture_stats[k]["trace_bytes"] or 0) for k in summary["traced"])
        out = {
            "traced": summary["traced"],
            "eager": summary["eager"],
            "trace_bytes": trace_bytes,
            "seconds": time.perf_counter() - t0,
        }
        need = dict(order)
        region = trace_memory(self.mesh)
        logger.info(
            f"row-split traces at start-up: {len(out['traced'])} of {len(keys)} keys traced, {trace_bytes / 2**20:.0f} "
            f"MiB, {out['seconds']:.1f} s (trace region {_region_line(region)}, {reserve / 2**20:.0f} MiB kept for the "
            f"decode traces); serving captures no split trace; {dram_line(getattr(self, 'mesh', None))}"
        )
        for k in out["traced"]:
            logger.info(f"row-split key {k} (from {need[k][0]} tokens, step {need[k][1]}): traced")
        for k, why in out["eager"].items():
            logger.info(f"row-split key {k} (from {need[k][0]} tokens, step {need[k][1]}): eager ({why})")
        return out

    def capture_decode_traces(self, decode_trace):
        """decode_trace.capture_all (SlotDecodeTrace), after the start-up split traces: when it fails while split traces
        are live (their reserve, decode_trace_reserve, was too small), the split traces are released (their steps run
        eagerly; the set stays frozen) and the decode traces are captured again, so the server still starts. A failed
        capture_all leaves no decode trace (it rolls back)."""
        try:
            return decode_trace.capture_all()
        except RuntimeError as err:
            split = getattr(self, "split_trace", None)
            if split is None or not split.traces:
                raise
            logger.warning(
                f"decode trace capture failed with {len(split.traces)} row-split trace(s) live ({err}); releasing "
                f"them (row-split steps run eagerly) and capturing the decode traces again. Raise "
                f"QWEN38_DECODE_TRACE_RESERVE_MB or the trace region."
            )
            split.release()
            return decode_trace.capture_all()

    def _capture_split_key(self, tracer, key, n, i, limit):
        """Capture the trace of step i of an n-token pad prompt's row split (its key: key) -> whether it was captured.
        As _warm_split_step, on every layer: the plan's first step and step i run eagerly (step i continues from the
        first step's carries; the steps between are skipped), which allocates the step's persistent inputs and every
        lazily made buffer, then step i is captured (SplitStepTrace.capture). Column 0; warm-up only."""
        steps = self._row_split_plan(n)
        self._row_split_mesh()
        tokens = torch.zeros(n, dtype=torch.long)
        # the split's attention, the MTP head's too when the split runs it (_split_attention): every indexer the skipped
        # steps would have advanced is set to the captured step's start, and every prefill cache is freed after
        attention = self._split_attention()

        def make(j, capturing=False):
            for a in attention:  # the indexers continue from the step's start (the steps between are skipped)
                a.indexer._pos = steps[j].start
            return RowSplitStep(
                self._row_split,
                steps[j],
                n,
                is_first=j == 0,
                is_last=j == len(steps) - 1,
                tokens=tokens,
                capturing=capturing,
                variant=self._split_variant(steps[j]),
            )

        begun = []
        try:
            for layer in self.layers:
                begun.append(layer)
                layer.begin_slot_split(0)
            for j in sorted({0, i}):
                step = make(j)
                try:
                    ttnn.deallocate(self._prefill_split_step(step))
                finally:
                    step.close()
            step = make(i, capturing=True)
            assert step.key == key, (step.key, key)
            try:
                return tracer.capture([step], limit=limit) and tracer.has(key)
            finally:
                step.close()
        finally:
            for err in self._end_slot_split(begun, 0, completed=False):
                logger.error(f"row-split trace capture: cleanup failed: {err!r}")
            _free_prefill_caches(attention)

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
        self._row_split_mesh()
        layers = self.layers[: self._warm_layer_count()]
        tokens = torch.zeros(n, dtype=torch.long)
        begun = []
        try:
            for layer in layers:
                begun.append(layer)
                layer.begin_slot_split(0)
            head = [self.mtp.layer] if self._split_runs_mtp() else []  # _prefill_split_step runs it too
            for j in sorted({0, i}):
                plan = steps[j]
                for layer in (*layers, *head):  # the indexers continue from the step's start (the steps between skip)
                    if not layer.is_linear:
                        layer.attention.indexer._pos = plan.start
                step = RowSplitStep(
                    self._row_split,
                    plan,
                    n,
                    is_first=j == 0,
                    is_last=j == len(steps) - 1,
                    tokens=tokens,
                    variant=self._split_variant(plan),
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
            _free_prefill_caches(self._split_attention())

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

    def decode_slots(self, tokens, active, greedy=False):
        """One decode step of every active slot at its own position. tokens int [rows, cols] (each slot's token at
        its position), active bool [rows, cols] (live slots taking a step; the others compute but write nothing)
        -> logits [rows, cols, vocab] (inactive slots: unused); greedy: the greedy token ids [rows, cols] instead,
        picked on device (_greedy_device), without reading the logits back."""
        outputs = self.decode_slots_outputs(tokens, active)
        try:
            return outputs.greedy() if greedy else outputs.logits()
        finally:
            outputs.close()

    def decode_slots_outputs(self, tokens, active):
        """As decode_slots -> DecodeStepOutputs: the step's device outputs, read back on demand (greedy ids,
        sampling candidates and / or the full logits). The caller closes it."""
        self.settle_gdn_slots()  # compiled by prepare_gdn_scan: outside the new-program check either way
        width = self.decode_width(active)
        keys = self.ensure_warm({("decode", width)})
        programs = self._program_count()
        inputs = self.decode_inputs(tokens, active, width=width)
        try:
            outputs = self.decode_slots_device(inputs)
        finally:
            inputs.free()
        self._mark_warm(keys)
        self._check_no_new_programs(programs, "decode_slots")
        self.slots.position[inputs.active] += 1
        return DecodeStepOutputs(self, outputs, owned=True)

    def decode_width(self, active, positions=None):
        """Block columns the QSA indexer scores in the next decode step of the active slots (slot_attention
        decode_width); a traced decode keeps one trace per width. 0 without attention layers. positions: the slots'
        positions at that step (default: now)."""
        attention = [layer.attention for layer in self.layers if not layer.is_linear]
        if not attention:
            return 0
        attention[0].reset_state()  # allocates the caches on first use
        indexer = attention[0].indexer
        at = self.slots.position if positions is None else positions
        positions = torch.where(torch.as_tensor(active, dtype=torch.bool), at, 0)
        n = int(((positions + 1) // indexer.cfg.compress_ratio).max())
        return decode_width(n, indexer.cfg.block_topk, indexer._block_cache.shape[-2])

    def _ple_layers(self):
        return [layer for layer in self.layers if layer.ple is not None]

    def decode_pack(self):
        """The DecodePack of a decode step's per-chip inputs that depend only on the positions and on which users take
        the step: the KV row to write (rows, SKIP: inactive), the RoPE table row of the attention (rope_pos), the
        row's users that take the step (flags, fp32 0 / 1: DecodeKeep) and the QSA indexer inputs (qsa.*,
        SlotQSAIndexer.decode_fields). The token ids and the n-gram embeddings are packed apart (token_pack), or the
        token ids are in their own tensor (device_token_feedback)."""
        if self._decode_pack is None:
            widths = {"rows": 1, "rope_pos": 1, "flags": self.cols}
            indexer = self._indexer()
            if indexer is not None:
                assert indexer.cfg.rope is self.args.rope_tables, "the QSA indexer's RoPE must be the model's table"
                widths.update({f"qsa.{name}": w for name, w in indexer.decode_field_widths().items()})
            self._decode_pack = DecodePack(widths)
        return self._decode_pack

    def token_pack(self):
        """The DecodePack of a decode step's per-chip inputs that depend on its tokens: the token ids of the chip's mesh
        row (ids; not with device_token_feedback, where they have their own tensor, SlotDecodeInputs.token_ids) and the
        PLE n-gram embeddings of the row's users (ngram.<layer>, bf16 values as fp32 bits, user-major). May have no
        field (device_token_feedback without PLE layers): then there is no token_packed tensor."""
        if self._token_pack is None:
            self._token_pack = token_pack_of(self, with_ids=not self.device_token_feedback)
        return self._token_pack

    def verify_token_pack(self):
        """The token pack of every input set of a verify step (verify_inputs): token_pack's fields plus the ids, also
        with device_token_feedback: a verify step's k + 1 input sets each need their own ids, and the decode step's
        shared token_ids tensor holds one set (_unpack_decode reads them from here for inputs marked
        ids_in_token_pack, VerifyInputs.device_sets)."""
        if getattr(self, "_verify_token_pack", None) is None:
            self._verify_token_pack = token_pack_of(self, with_ids=True)
        return self._verify_token_pack

    def verify_ngram_in_own_row(self):
        """Whether verify_inputs writes the sets' n-gram embeddings in their own bf16 row (verify_ngram_bf16, with the
        row token rows) and the token rows hold the ids only (verify_id_pack)."""
        return getattr(self, "verify_ngram_bf16", False) and getattr(self, "verify_row_tokens", False)

    def verify_id_pack(self):
        """The token pack of a verify input set whose n-gram embeddings come separately: the ids of the set's mesh
        row only (their own bf16 row, verify_ngram_in_own_row; or, with chip rows, verify_ngram_rows)."""
        if getattr(self, "_verify_id_pack", None) is None:
            self._verify_id_pack = DecodePack({"ids": self.cols})
        return self._verify_id_pack

    def verify_ngram_layout(self):
        """{PLE layer index: (offset, width)} of one input set's bf16 n-gram row (every PLE layer's embeddings of the
        mesh row's users, user-major, in layer order) and the set's width -> (layout, width)."""
        layout, offset = {}, 0
        for layer in self._ple_layers():
            width = self.cols * layer.ngram.cfg.embed_dim
            layout[layer.layer_idx] = (offset, width)
            offset += width
        return layout, offset

    def uses_verify_chip_rows(self):
        """Whether verify_inputs writes chip rows (verify_chip_rows; it needs the device-built position packs)."""
        return getattr(self, "verify_chip_rows", False) and getattr(self, "verify_device_positions", False)

    def verify_chip_layout(self, n):
        """The VerifyChipRowLayout of a verify step of n input sets."""
        dims = tuple((layer.layer_idx, layer.ngram.cfg.embed_dim) for layer in self._ple_layers())
        return VerifyChipRowLayout(n, self.cols, STATE_WIDTH, dims)

    def token_fields(self, tokens, active, ngram=None, with_ids=None):
        """The host values of token_pack: {name: [rows, cols, width]}. Advances the active users' n-gram contexts.
        ngram: {PLE layer index: bf16 [rows, users, E]}, the embeddings already looked up (a verify step's,
        _verify_ngram; the contexts then stay as they are). with_ids: the ids field (default: token_pack's, i.e. not
        with device_token_feedback; a verify step's verify_token_pack always has it)."""
        rows, cols = self.rows, self.cols
        fields = {}
        if (not self.device_token_feedback) if with_ids is None else with_ids:
            fields["ids"] = tokens[:, None, :].expand(rows, cols, cols)  # chip (r, c): the tokens of mesh row r
        for layer in self._ple_layers():  # chip (r, c): the embeddings of mesh row r's users, user-major
            looked_up = ngram[layer.layer_idx] if ngram is not None else layer.decode_ngram_values(tokens, active)
            emb = looked_up.float()  # bf16 values: exact in fp32
            fields[f"ngram.{layer.layer_idx}"] = emb.reshape(rows, 1, -1).expand(rows, cols, -1)
        return fields

    def decode_fields(self, positions, active):
        """The host values of decode_pack at these positions: {name: [rows, cols, width]}."""
        rows, cols = self.rows, self.cols
        fields = {
            "rows": self.slots.decode_positions(active, positions)[..., None],
            "rope_pos": torch.where(active, positions, 0)[..., None],
            "flags": active.float()[:, None, :].expand(rows, cols, cols),  # chip (r, c): the users of mesh row r
        }
        indexer = self._indexer()
        if indexer is not None:
            fields.update({f"qsa.{name}": v for name, v in indexer.decode_fields(positions, active).items()})
        table_rows = self._rope_table.shape[-2]
        for name in ("rope_pos", "qsa.q_pos", "qsa.store_pos"):  # ttnn.embedding does not bound-check them
            if name in fields and int(fields[name].max()) >= table_rows:
                raise ValueError(f"decode {name} {int(fields[name].max())} outside the RoPE table ({table_rows} rows)")
        return fields

    def decode_inputs(self, tokens, active, inputs=None, width=None):
        """The host part of a decode step -> SlotDecodeInputs on device: decode_position_inputs, then
        decode_token_inputs. inputs: write into these (a traced decode's fixed tensors) instead of new ones; width: the
        QSA block columns (default: decode_width)."""
        inputs = self.decode_position_inputs(active, inputs=inputs, width=width)
        return self.decode_token_inputs(tokens, active, inputs)

    def decode_position_inputs(self, active, inputs=None, width=None, positions=None):
        """The inputs of a decode step that depend only on the positions and on which users take the step -> written
        into inputs.packed (decode_pack: KV rows, RoPE rows, the QSA indexer inputs shared by the attention layers,
        which users take the step); one host-to-device write, no device op (the step unpacks them,
        decode_slots_device). positions: the slots' positions at that step (default: now; a traced decode builds the
        next step's while the device runs this one, tt/slot_trace.py)."""
        table = self.slots
        assert table is not None, "decode_slots needs slot_users=True"
        active = torch.as_tensor(active, dtype=torch.bool).reshape(self.rows, self.cols)
        assert not (active & ~table.live).any(), "decode of a slot without a user"
        positions = (table.position if positions is None else torch.as_tensor(positions)).clone()
        assert not active.any() or int(positions[active].max()) < self.args.max_seq_len, "a slot reached max_seq_len"
        if inputs is None:
            inputs = SlotDecodeInputs()
        inputs.positions, inputs.active = positions, active
        inputs.width = self.decode_width(active, positions) if width is None else width
        fields = self.decode_fields(positions, active)
        inputs.write(self.mesh, "packed", self.decode_pack().host_tensor(self.mesh, fields))
        return inputs

    def decode_token_inputs(self, tokens, active, inputs, ngram=None):
        """The inputs of a decode step that depend on its tokens -> written into inputs.token_packed (token_pack: every
        user's PLE n-gram embeddings, and the token ids without device_token_feedback; this advances the active users'
        n-gram contexts, unless ngram brings the embeddings, token_fields) and, with device_token_feedback, the token ids
        into inputs.token_ids when they differ from the ids it holds (feed_token_ids). No device op."""
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(self.rows, self.cols)
        active = torch.as_tensor(active, dtype=torch.bool).reshape(self.rows, self.cols)
        self._check_tokens(tokens, "decode")
        inputs.tokens = tokens
        fields = self.token_fields(tokens, active, ngram=ngram)
        pack = self.token_pack()
        if pack.fields:
            inputs.write(self.mesh, "token_packed", pack.host_tensor(self.mesh, fields))
        if self.device_token_feedback:
            self.feed_token_ids(tokens, inputs.token_ids, active)
        return inputs

    def feed_token_ids(self, tokens, token_ids, active):
        """Host token ids [rows, cols] (long) of the users active [rows, cols] -> the device token-id tensor
        (slots.DecodeTokenIds), written (every lane) only when it does not hold these ids on the active lanes already
        (by its record). -> whether it was written."""
        if token_ids.holds(tokens, active):
            return False
        token_ids.write(self.mesh, self._token_ids(tokens, on_device=False), tokens)
        return True

    def _unpack_decode(self, inputs, owned, packed=None, ngram=True):
        """The step's device inputs from inputs.packed (decode_pack), inputs.token_packed (token_pack) and, with
        device_token_feedback, inputs.token_ids (the ids as the embedding takes them, used in place), as the layers
        take them -> (ids, rows, cos, sin, QSADecodeInputs or None, DecodeKeep, {PLE layer: n-gram embeddings bf16 TILE
        [1, 1, users, E]}). Exact: slices, layout changes, bitcasts of the packed bits, RoPE rows copied from the
        table, 0 / 1 flags cast and complemented. Every tensor made with its own buffer goes into owned (the caller
        frees them after the step); one that shares its source's buffer is not: a reshape that is a view, and a
        field that spans its whole pack (ttnn.slice of the whole tensor returns the tensor itself, slice.cpp no-op
        check; the token pack is one n-gram field with device_token_feedback), whose buffer is the persistent input
        the trace reads. In a trace these ops are replayed with the step. packed: the position pack to unpack (default
        inputs.packed); ngram=False: no n-gram field (an empty dict)."""
        pack = self.decode_pack()
        packed = inputs.packed if packed is None else packed
        TILE, RM, F32 = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.float32

        def own(t):
            owned.append(t)
            return t

        def own_new(out, source):  # out made from source: owned unless it shares source's buffer (freed with it)
            if out.buffer_address() != source.buffer_address():
                owned.append(out)
            return out

        def reshape(t, shape):  # a view of t (no copy) is freed with t, a copy is owned
            return own_new(ttnn.reshape(t, shape), t)

        tiled = own_new(ttnn.to_layout(packed, TILE), packed)  # TILE fields are sliced from here (tile aligned)

        def rm(name):  # uint32 ROW_MAJOR [1, 1, 1, width]
            return own_new(pack.field(packed, name), packed)

        def tile(name, dtype=None):  # TILE [1, 1, 1, width], uint32 or its bits as dtype
            t = own_new(pack.field(tiled, name), tiled)
            return t if dtype is None else own_new(ttnn.bitcast(t, dtype), t)

        # A verify step's input sets carry their own ids in the token row (verify_token_pack), feedback or not; with
        # their n-gram embeddings in their own bf16 row (VerifyInputs.device_sets: "ngram") or with chip rows
        # (ngram_values: the set's embeddings gathered on device, verify_ngram_rows) the row has the ids only.
        ids_in_pack = getattr(inputs, "ids_in_token_pack", False)
        own_ngram = getattr(inputs, "tensors", {}).get("ngram")
        gathered_ngram = getattr(inputs, "ngram_values", None)
        if ids_in_pack:
            ids_only = own_ngram is not None or gathered_ngram is not None
            tokens = self.verify_id_pack() if ids_only else self.verify_token_pack()
        else:
            tokens = self.token_pack()

        def token_rm(name):  # uint32 ROW_MAJOR [1, 1, 1, width] of token_pack
            return own_new(tokens.field(inputs.token_packed, name), inputs.token_packed)

        if self.device_token_feedback and not ids_in_pack:
            ids = inputs.token_ids.tensor  # _token_ids' layout already; not owned: it outlives the step
        else:
            ids = reshape(token_rm("ids"), (1, self.cols))  # _token_ids' layout: [1, cols] per mesh row
        rows = rm("rows")
        dim = self.args.rope_tables.dim

        def rope(name):  # (cos, sin) bf16 TILE [1, 1, 1, dim] at the position in field `name`
            row = own(ttnn.embedding(rm(name), self._rope_table, layout=RM, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            row = reshape(row, (1, 1, 1, 2 * dim))
            return tuple(
                own(ttnn.to_layout(own(ttnn.slice(row, (0, 0, 0, h * dim), (1, 1, 1, (h + 1) * dim))), TILE))
                for h in (0, 1)
            )

        cos, sin = rope("rope_pos")
        flags = tile("flags", F32)  # [1, 1, 1, users]
        users = self.cols
        ple = reshape(flags, (users, 1, 1, 1))
        conv = reshape(own(ttnn.typecast(flags, ttnn.bfloat16)), (1, users, 1))
        keep = DecodeKeep(
            gate=reshape(flags, (users, 1, 1)),
            conv=conv,
            conv_hold=own(ttnn.rsub(conv, 1.0)),
            ple=ple,
            ple_hold=own(ttnn.rsub(ple, 1.0)),
        )
        qsa = None
        if "qsa.keep" in pack.fields:
            qsa = QSADecodeInputs(inputs.width)
            t = qsa.tensors
            for name in ("keep", "hold"):
                t[name] = tile(f"qsa.{name}", F32)
            # the query position: an integer field, typecast (exact below 2^24; a float bitcast keeps 19 bits of it)
            t["query"] = own(ttnn.typecast(tile("qsa.query"), F32))
            t["store_index"] = own(ttnn.to_layout(tile("qsa.store_index", ttnn.int32), RM))
            for name in ("dense", "mask", "inv"):
                t[name] = tile(f"qsa.{name}")
            t["tail"] = rm("qsa.tail")
            t["q_cos"], t["q_sin"] = rope("qsa.q_pos")
            t["store_cos"], t["store_sin"] = rope("qsa.store_pos")
        with_ngram, ngram = ngram, {}
        # Chip rows: converted once for every set (verify_ngram_rows), sliced on first use.
        if with_ngram and gathered_ngram is not None:
            return ids, rows, cos, sin, qsa, keep, gathered_ngram
        # Own bf16 row: the values as the PLE takes them, sliced, shaped and tiled, nothing converted.
        if with_ngram and own_ngram is not None:
            layout, _ = self.verify_ngram_layout()
            for layer in self._ple_layers():
                at, width = layout[layer.layer_idx]
                part = own_new(ttnn.slice(own_ngram, (0, 0, 0, at), (1, 1, 1, at + width)), own_ngram)
                values = reshape(part, (1, 1, users, layer.ngram.cfg.embed_dim))
                ngram[layer.layer_idx] = own_new(ttnn.to_layout(values, TILE), values)
            return ids, rows, cos, sin, qsa, keep, ngram
        for layer in self._ple_layers() if with_ngram else ():
            bits = reshape(token_rm(f"ngram.{layer.layer_idx}"), (1, 1, users, layer.ngram.cfg.embed_dim))
            tiled_bits = own_new(ttnn.to_layout(bits, TILE), bits)
            values = own_new(ttnn.bitcast(tiled_bits, F32), tiled_bits)
            ngram[layer.layer_idx] = own(ttnn.typecast(values, ttnn.bfloat16))  # exact: the values are bf16
        return ids, rows, cos, sin, qsa, keep, ngram

    def decode_slots_device(self, inputs):
        """One decode step on device from its inputs (decode_inputs) -> (device logits [1, 1, cols, vocab / cols] per
        chip, each chip's greedy candidate (index, value) per user and the logits ROW_MAJOR (_greedy_device)), and with
        device_token_feedback the row's greedy ids (_resolve_greedy_device), which the step also copies into
        inputs.token_ids: the next step embeds them unless the host writes other ids (feed_token_ids). The greedy
        reduction is always computed (cheap); the sampling candidates are not (a 64K-wide top-k per user, ~55 ms per
        48-layer step at batch 32): DecodeStepOutputs.candidates computes them from the logits only for steps that
        sample. The same
        ops every step for one QSA width: a decode trace captures this, the unpacking of the inputs included.
        Positions are not advanced (the caller does, after the step)."""
        owned = []
        try:
            ids, rows, cos, sin, qsa, keep, ngram = self._unpack_decode(inputs, owned)
            step = SlotPass(
                "decode",
                inputs.tokens[..., None],
                inputs.active.long(),
                cos=cos,
                sin=sin,
                rows=rows,
                positions=inputs.positions,
                active=inputs.active,
                qsa=qsa,
                ids_device=ids,
                ngram=ngram or None,
                keep=keep,
            )
            h = self._run_slot_layers(step)
            logits = self._logits_device(h)
            ttnn.deallocate(h)
        finally:
            for t in owned:
                ttnn.deallocate(t)
        idx, val, logits_rm = self._greedy_device(logits)
        if not self.device_token_feedback:
            return logits, idx, val, logits_rm
        ids = self._resolve_greedy_device(idx, val)
        ttnn.copy(ids, inputs.token_ids.tensor)  # the device token feedback: the next step's ids
        return logits, idx, val, logits_rm, ids

    def verify_input_activity(self, active, n):
        """Which inputs of a verify step each slot takes: active bool [rows, cols] (all n inputs of an active slot) or
        [rows, cols, n] (per input: a slot with d drafts takes inputs 0..d, so its padding inputs change no state and
        a slot without drafts takes exactly a plain decode step's input, the k = 0 case) -> bool [rows, cols, n]."""
        active = torch.as_tensor(active, dtype=torch.bool)
        if active.dim() == 2:
            active = active.reshape(self.rows, self.cols)[..., None].expand(self.rows, self.cols, n)
        assert tuple(active.shape) == (self.rows, self.cols, n), f"activity {tuple(active.shape)} for {n} inputs"
        takes_a_later_input_only = (active[..., 1:] & ~active[..., :-1]).any()
        assert not takes_a_later_input_only, "a slot's active inputs must be a prefix 0..d of its inputs"
        return active.clone()

    def check_verify_positions(self, inputs_taken):
        """A verify step's inputs taken (verify_input_activity's) from the slots' positions now: every taken input
        inside the context. Only those: a user near its end takes fewer drafts (the generator caps them by the positions
        left, context_room), down to its last token alone; the KV rows its other inputs write land in the cache's
        headroom (slot_attention VERIFY_KV_HEADROOM), and no query reads them."""
        start = self.slots.position
        taken = inputs_taken[..., 0]
        last_taken = start + inputs_taken.sum(dim=-1) - 1
        assert not taken.any() or int(last_taken[taken].max()) < self.args.max_seq_len, "verify past max_seq_len"

    def context_room(self):
        """int64 [rows, cols]: the drafts each slot's next verify step can take inside its context (its inputs sit at
        positions p .. p + drafts, all below max_seq_len); 0 at the last position: its token alone, a plain step;
        negative: the context is full (no next input fits)."""
        return self.args.max_seq_len - 1 - self.slots.position

    def verify_inputs(self, tokens, active, inputs, width=None, limits=None):
        """The host part of a verify step (tt/spec_verify.py): input t of every slot that takes it (tokens int [rows,
        cols, n]; active: verify_input_activity's) at its position p + t, as decode_inputs builds a step's inputs, all
        n sets packed into one row per chip and written once into inputs (tt/slots.py VerifyInputs: new, or a traced
        verify step's fixed one); the n-gram contexts advance through the n inputs in order. width: the QSA block
        columns of every input (a verify trace's; default: each input's own) -> the host n-gram contexts after each
        input but the last (spec_verify.ple_contexts). limits int [rows, cols] (each user's tokens left - 1 before the
        step, as the generator's draft limits): with spec_accept_on_device, set 0's state row carries them and the
        draft counts for the accept trace (accept_device.accept_state; default: no limit)."""
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        n = tokens.shape[-1]
        active = self.verify_input_activity(active, n)
        assert len(inputs) == n, f"{len(inputs)} input sets for {n} inputs per slot"
        assert not (active[..., 0] & ~self.slots.live).any(), "verify of a slot without a user"
        start = self.slots.position
        row_tokens = getattr(self, "verify_row_tokens", False)  # (test fakes have no switch)
        ahead = self._take_positions_ahead(start, active, limits)  # built while the last chain ran, if it still holds
        t0 = time.perf_counter()
        ngram, contexts = self._verify_ngram(tokens, active[..., 0])
        t1 = time.perf_counter()
        position_rows = ahead["rows"] if ahead is not None else self._verify_position_rows(start, active, limits)
        if self.uses_verify_chip_rows():
            self._verify_chip_rows(tokens, active, inputs, width, start, ngram, position_rows, ahead, t0, t1)
            return contexts
        # With the n-gram embeddings in their own bf16 row (verify_ngram_in_own_row) the token rows hold the ids only
        # and each set's embeddings go as they are (bf16, user-major per PLE layer, verify_ngram_layout).
        own_ngram = self.verify_ngram_in_own_row()
        token_pack = self.verify_id_pack() if own_ngram else self.verify_token_pack()
        token_rows, ngram_rows = [], []
        for t, view in enumerate(inputs.sets):
            takes = active[..., t]
            self._check_tokens(tokens[..., t], "verify")
            view.tokens, view.positions, view.active = tokens[..., t], torch.where(takes, start + t, start), takes
            view.width = self.decode_width(takes, view.positions) if width is None else width
            input_ngram = {i: values[:, :, t] for i, values in ngram.items()}
            if own_ngram:  # the row's ids (token_fields' "ids" of the row's first chip) and its bf16 embeddings
                fields = {"ids": tokens[..., t][:, None, :]}
                ngram_rows.append(
                    torch.cat(
                        [
                            input_ngram[layer.layer_idx].to(torch.bfloat16).reshape(self.rows, 1, 1, -1)
                            for layer in self._ple_layers()
                        ],
                        dim=-1,
                    )
                )
            else:
                fields = self.token_fields(tokens[..., t], takes, ngram=input_ngram, with_ids=True)
                if row_tokens:  # every chip of a row holds the same token row: pack it once per row
                    fields = {name: v[:, :1] for name, v in fields.items()}
            token_rows.append(token_pack.host(fields))
        t2 = time.perf_counter()
        token_host = ngram_host = None
        if row_tokens:
            host = ahead["host"] if ahead is not None else None
            if host is None:
                host = packed_host_tensor(self.mesh, torch.cat(position_rows, dim=-1))
            token_host = row_host_tensor(self.mesh, torch.cat(token_rows, dim=-1))
            if own_ngram:
                ngram_host = row_host_tensor(self.mesh, torch.cat(ngram_rows, dim=-1), dtype=ttnn.bfloat16)
        else:
            host = packed_host_tensor(self.mesh, pack_verify_sets(position_rows, token_rows))
        t3 = time.perf_counter()
        position_width = STATE_WIDTH if self.verify_device_positions else self.decode_pack().width
        split = {} if token_host is None else {"token_host": token_host}
        if ngram_host is not None:
            split.update(ngram_host=ngram_host, ngram_width=self.verify_ngram_layout()[1])
        inputs.write(self.mesh, host, position_width, token_pack.width, **split)
        # Where the host time goes (spec_trace split_summary): the n-gram lookups, the position / token fields and
        # their packs, the mesh host tensor (shard per chip), the write.
        inputs.last_times = {
            "inputs_ngram_ms": 1e3 * (t1 - t0),
            "inputs_fields_ms": 1e3 * (t2 - t1),
            "inputs_host_tensor_ms": 1e3 * (t3 - t2),
            "inputs_write_ms": 1e3 * (time.perf_counter() - t3),
            # the position rows (and, with row tokens, their host tensor) built ahead under the chain: their time, not
            # in the step's (inputs_ahead_hit 0: the step's inputs differed from the prediction, built here)
            "inputs_ahead_ms": ahead["ms"] if ahead is not None else 0.0,
            "inputs_ahead_hit": float(ahead is not None),
        }
        return contexts

    def _verify_chip_rows(self, tokens, active, inputs, width, start, ngram, position_rows, ahead, t0, t1):
        """verify_inputs with chip rows (uses_verify_chip_rows): the sets' host views, then every set's state row, ids
        and own-user n-gram embeddings filled in place into the inputs' persistent buffer (fill_chip_rows); one
        write."""
        n = tokens.shape[-1]
        for t, view in enumerate(inputs.sets):
            takes = active[..., t]
            self._check_tokens(tokens[..., t], "verify")
            view.tokens, view.positions, view.active = tokens[..., t], torch.where(takes, start + t, start), takes
            view.width = self.decode_width(takes, view.positions) if width is None else width
        layout = self.verify_chip_layout(n)
        row = inputs.chip_rows(layout, self.rows)
        states = torch.cat(position_rows, dim=2)  # [rows, cols, n, STATE_WIDTH]: set t's state row in [.., t, :]
        t2 = time.perf_counter()
        fill_chip_rows(row, layout, states, tokens, ngram)
        t3 = time.perf_counter()
        inputs.write_chip_rows(self.mesh)
        inputs.last_times = {
            "inputs_ngram_ms": 1e3 * (t1 - t0),
            "inputs_fields_ms": 1e3 * (t2 - t1),
            "inputs_host_tensor_ms": 1e3 * (t3 - t2),  # the fill of the persistent buffer (no host tensor is built)
            "inputs_write_ms": 1e3 * (time.perf_counter() - t3),
            "inputs_ahead_ms": ahead["ms"] if ahead is not None else 0.0,
            "inputs_ahead_hit": float(ahead is not None),
        }

    def _verify_position_rows(self, start, active, limits=None):
        """The position part of a verify step's inputs (verify_inputs): per input set t, every chip's state row (the
        device builds its pack from it) or, without device positions, its host position pack, at p + t of each slot
        that takes input t. With spec_accept_on_device set 0's row also carries the draft counts and limits
        (accept_device.accept_state). Positions and activity only, no tokens: it can be built before the drafts
        exist (verify_positions_ahead) -> [int32 [rows, cols, 1, w]] per set."""
        rows = []
        for t in range(active.shape[-1]):
            takes = active[..., t]
            positions = torch.where(takes, start + t, start)
            assert not takes.any() or int(positions[takes].max()) < self.args.max_seq_len, "verify past max_seq_len"
            if self.verify_device_positions:  # the set's state row; the device builds its pack (_verify_pass)
                self._check_rope_rows(positions, takes)
                state = state_rows(positions, takes)
                if t == 0 and getattr(self, "spec_accept_on_device", False):
                    drafts = torch.where(active[..., 0], active.sum(dim=-1) - 1, -1)
                    no_limit = torch.full_like(drafts, 1 << 20)
                    state = accept_state(state, drafts, no_limit if limits is None else limits)
                rows.append(state_row_ints(state)[:, :, None])  # integers (the device typecasts them)
            else:
                rows.append(self.decode_pack().host(self.decode_fields(positions, takes)))
        return rows

    def verify_positions_ahead(self, active, limits=None):
        """Build the next verify step's position rows now, from what the host already knows (the slots' positions after
        the last commit, the inputs each slot will take: verify_input_activity's, limits as verify_inputs gets them),
        while the device runs the MTP chain whose drafts the token rows still wait for (spec_trace). With row token
        rows (verify_row_tokens) the positions have their own host tensor: built here too. The next verify_inputs uses
        them only if its positions, activity and limits are the ones predicted (_take_positions_ahead); otherwise it
        builds its own, as before."""
        t0 = time.perf_counter()
        start = self.slots.position.clone()
        active = torch.as_tensor(active, dtype=torch.bool).clone()
        rows = self._verify_position_rows(start, active, limits)
        mode = self._verify_row_mode()
        host = packed_host_tensor(self.mesh, torch.cat(rows, dim=-1)) if mode == "row" else None
        limits = None if limits is None else torch.as_tensor(limits).clone()
        self._positions_ahead = {"start": start, "active": active, "limits": limits, "rows": rows, "host": host}
        self._positions_ahead["mode"] = mode
        self._positions_ahead["ms"] = 1e3 * (time.perf_counter() - t0)

    def _verify_row_mode(self):
        """The host layout of a verify step's inputs: "chip" (chip rows), "row" (per-chip positions + row token rows,
        verify_row_tokens) or "one" (one row per chip)."""
        if self.uses_verify_chip_rows():
            return "chip"
        return "row" if getattr(self, "verify_row_tokens", False) else "one"

    def _take_positions_ahead(self, start, active, limits):
        """verify_positions_ahead's rows, if they were built for exactly these positions, inputs and limits (and the
        same row-token layout); cleared either way -> its dict or None."""
        ahead, self._positions_ahead = getattr(self, "_positions_ahead", None), None
        if ahead is None:
            return None
        same_limits = (ahead["limits"] is None and limits is None) or (
            ahead["limits"] is not None
            and limits is not None
            and torch.equal(ahead["limits"], torch.as_tensor(limits).to(ahead["limits"].dtype))
        )
        same_layout = ahead.get("mode") == self._verify_row_mode()
        holds = (
            same_limits
            and same_layout
            and torch.equal(ahead["start"], start)
            and ahead["active"].shape == active.shape
            and torch.equal(ahead["active"], active)
        )
        return ahead if holds else None

    def _verify_ngram(self, tokens, active):
        """The PLE n-gram embeddings of a verify step's n inputs per user, one host lookup per PLE layer for every user
        and all n inputs (as decode_ngram_values; the table gather costs per call, not per row: one call per user
        column cost ~4x, 11-14 ms per step on 48 layers) -> ({PLE layer index: bf16 [rows, users, n, E]}, the n-gram
        contexts after each input but the last, as spec_verify.ple_contexts). The active users' contexts advance by the
        n inputs; a context is the last ngram_size - 1 tokens, so the ones in between need no lookup."""
        rows, cols, n = tokens.shape
        values, contexts = {}, [{} for _ in range(n - 1)]
        stacked = tokens.transpose(0, 1).reshape(cols * rows, n)  # column c's users at [c * rows, (c + 1) * rows)
        for layer in self._ple_layers():
            prev_all = torch.cat([torch.as_tensor(s.token_context, dtype=torch.long) for s in layer.ple_states], dim=0)
            emb, after = layer.ngram.forward_host(stacked, previous_context=prev_all)  # [cols * rows, n, E]
            width = prev_all.shape[1]
            seq = torch.cat([prev_all, stacked], dim=1)  # the context after input t: seq[:, t + 1 : ..]
            for c, state in enumerate(layer.ple_states):
                users = slice(c * rows, (c + 1) * rows)
                prev, on = prev_all[users], active[:, c]
                for t in range(n - 1):
                    contexts[t][(layer.layer_idx, c)] = torch.where(
                        on[:, None], seq[users, t + 1 : t + 1 + width], prev
                    )
                state.token_context[on] = after[users][on].to(torch.long)
            values[layer.layer_idx] = emb.reshape(cols, rows, n, -1).transpose(0, 1).contiguous().to(torch.bfloat16)
        return values, contexts

    def verify_slots_device(self, inputs, keep=False, head=None):
        """A one-pass verify step on device from its inputs (verify_inputs): every slot's n inputs through the layers at
        once (VerifyPass) -> (each chip's greedy candidate index / value per row of its mesh row, rows token-major
        (_greedy_device), the VerifyPass with its state snapshots). Device ops only, the same for a given QSA width: a
        verify trace captures them, the unpacking of the inputs and the snapshots included. keep: the pass's final
        residual and unpacked inputs stay alive for the MTP head (mtp_verify_device) -> (idx, val, vpass, h, owned);
        the caller frees h and owned. head: what the pass reads out of its final residual (default _verify_greedy:
        (idx, val)); with _verify_sampled the step returns its five outputs in place of (idx, val)."""
        owned, h, vpass = [], None, None
        head = self._verify_greedy if head is None else head
        try:
            h, vpass = self._verify_pass(inputs, owned)
            outs = head(h)
        except Exception:
            if vpass is not None:
                vpass.free_snapshots()
            keep = False  # nothing goes back to the caller: free everything
            raise
        finally:
            if not keep:
                if h is not None:
                    ttnn.deallocate(h)
                for t in owned:
                    ttnn.deallocate(t)
        return (*outs, vpass, h, owned) if keep else (*outs, vpass)

    def mtp_verify_device(self, h, vpass, ids, candidates=False):
        """Device ops only (an MTP trace captures them): the MTP head on a verify pass (its final residual h, the
        VerifyPass) with the picks' token ids already on device (ids: uint32 [1, n * cols] per mesh row, token-major,
        _token_ids) -> its greedy candidates (idx, val), read as verify_picks reads the main ones: draft j follows
        pick j. candidates (a sampled step with spec_sampled_drafts): also each chip's CANDIDATES_PER_CHIP candidates
        per row (_verify_candidates_device, as the sampled verify head's) -> (idx, val, cidx, cval)."""
        shape_only = torch.zeros(self.rows, h.shape[-2], dtype=torch.long)  # embed_tokens takes the ids from device
        chain = self.mtp_chains.get(vpass.n_tokens - 1)  # chained drafts start from these rows (mtp_chain_drafts)
        residual_out = None if chain is None else chain.rows
        logits = self.mtp.logits(h, shape_only, vpass, ids=ids, residual_out=residual_out)
        op = self._verify_candidate_op(logits.shape[-2]) if candidates else None
        if op is not None:  # the program's greedy pair (as _verify_sampled): the greedy head is not run twice
            cidx, cval, idx, val = op(logits)
            ttnn.deallocate(logits)
            return idx, val, cidx, cval
        idx, val, rm = self._greedy_device(logits)
        extra = self._verify_candidates_device(logits, rm) if candidates else ()
        ttnn.deallocate(logits)
        ttnn.deallocate(rm)
        return (idx, val, *extra)

    def _verify_pass(self, inputs, owned):
        """The main layers on a verify step's inputs -> (final residual [1, 1, n * cols, 4H] per mesh row, rows
        token-major; the VerifyPass). The unpacked inputs go into owned (the caller frees them after every pass that
        uses the VerifyPass's steps, the MTP head's included)."""
        sets = self.verify_device_sets(inputs, owned)
        steps = [self._decode_pass(step_in, owned) for step_in in sets]
        n = len(sets)
        # Token-major rows: mesh row r's row t * cols + c is user c's input t.
        ids = torch.stack([step_in.tokens for step_in in sets], dim=1).reshape(self.rows, n * self.cols)
        ids_device = self._verify_ids(steps)
        if ids_device is not None:
            owned.append(ids_device)
        vpass = VerifyPass(steps, ids, ids_device=ids_device)
        vpass.ple_rows = getattr(inputs, "ngram_stacked", None)  # every set's n-gram rows at once (chip rows)
        if vpass.ple_rows is not None:
            inputs.ngram_stacked = None  # this pass's tensors (owned): not the next pass's
        if any(layer.attention_scan_ready for layer in self.layers if not layer.is_linear):  # P4: once per pass
            vpass.attention_rows = verify_attention_rows(steps, owned, self.args.max_seq_len)
        self._verify_slot_masks(vpass, owned)
        try:
            return self._run_slot_layers(vpass), vpass
        except Exception:
            vpass.free_snapshots()
            raise

    def _verify_slot_masks(self, vpass, owned):
        """The 0 / 1 slot masks of the prefix-slot selects, once per pass (inside its trace: remade every replay from
        the selection the step wrote) instead of once per layer: they depend on the selection only (ple_slots.
        slot_masks; the same eq ops on the same inputs, so bitwise the per-layer ones). The block sum's (own_sel) go on
        the attention rows, the PLE history's (ple_sel) on the VerifyPass, and with a GDN scan layer the GDN held-user masks
        over the pass's rows on the step's keep (gdn.verify_keep_rows); the masks go into owned."""
        sel = self.gdn_selection
        if sel is None:
            return
        state_dtype = ttnn.float32  # the block sum and the PLE history are fp32 (the selects' live.dtype)
        if vpass.attention_rows is not None:
            vpass.attention_rows.start_masks = slot_masks(ttnn, sel.own_sel, sel.slots, state_dtype)
            owned.extend(vpass.attention_rows.start_masks)
        if any(layer.ple_scan_ready for layer in self.layers):
            vpass.ple_masks = slot_masks(ttnn, sel.ple_sel, sel.slots, state_dtype)
            owned.extend(vpass.ple_masks)
        scans = [m for m in self._gdn_mixers() if m.scan_ready]
        keep = vpass.steps[0].keep if scans else None
        if keep is not None:  # the GDN held-user masks over the pass's rows, for every GDN scan layer
            rows = verify_keep_rows(ttnn, keep, scans[0].K, vpass.n_tokens)
            keep.verify_rows = rows
            owned.extend((rows.conv, rows.conv_hold, rows.gate))

    def _verify_greedy(self, h):
        """The verify pass's logits and greedy candidates (_greedy_device) -> (idx, val)."""
        logits = self._logits_device(h)
        idx, val, rm = self._greedy_device(logits)
        ttnn.deallocate(logits)
        ttnn.deallocate(rm)
        return idx, val

    def _verify_sampled(self, h):
        """The sampled verify head (item 6): the pass's logits -> (greedy idx, val as _verify_greedy; each chip's
        CANDIDATES_PER_CHIP candidates per row (_verify_candidates_device); the logits, kept for the rare row the
        candidates cannot serve: decode_logits_read reads them). With the candidate program (_verify_candidate_op) the
        greedy pair is the program's own (bit-equal to _greedy_device's: tests/test_lm_head_topk.py) and the kept
        logits are the TILE ones: no untilize, argmax and gather of the vocabulary part per row (the greedy head's
        work done twice) and no ROW_MAJOR copy that only the fallback reads. Device ops only (a sampled verify trace
        captures them); the caller owns all."""
        logits = self._logits_device(h)
        op = self._verify_candidate_op(logits.shape[-2])
        if op is not None:
            cidx, cval, idx, val = op(logits)
            return idx, val, cidx, cval, logits
        try:
            idx, val, rm = self._greedy_device(logits)
            cidx, cval = self._verify_candidates_device(logits, rm)
        finally:
            ttnn.deallocate(logits)
        return idx, val, cidx, cval, rm

    def _verify_candidate_op(self, users):
        """The candidate program (LMCandidatesOp) of verify passes of `users` rows per chip when it serves them
        (fused_candidates, the rows in its one tile face: n * cols <= 16), else None (the bf16 top-k chain)."""
        if not (self.fused_candidates and users <= FACE):
            return None
        op = self._verify_candidate_ops.get(users)
        if op is None:
            op = LMCandidatesOp(self.mesh, users, self.vocab // self.cols, self.verify_candidates_k(users))
            self._verify_candidate_ops[users] = op
        return op

    def verify_candidates_k(self, users):
        """Candidates per chip of a verify head of `users` rows: spec_candidates with the candidate program (the
        coupled sampled heads draw from them), CANDIDATES_PER_CHIP on the bf16 top-k chain."""
        return self.spec_candidates if self.fused_candidates and users <= FACE else CANDIDATES_PER_CHIP

    def _verify_candidates_device(self, logits, logits_rm):
        """_candidates_device on a verify pass's n * cols rows: the candidate programs (fused_candidates) when the rows
        fit their one tile face (n * cols <= 16, k <= 3 on the 4-column mesh), else the bf16 top-k chain."""
        op = self._verify_candidate_op(logits.shape[-2])
        if op is not None:
            idx, val, greedy_idx, greedy_val = op(logits)
            ttnn.deallocate(greedy_idx)
            ttnn.deallocate(greedy_val)
            return idx, val
        return self._candidates_device(logits, logits_rm, fused=False)

    def _mtp_verify_drafts(self, h, vpass, picks, candidates=False):
        """The MTP head on a verify pass: pair j of a user is (its residual after input j, its pick j) at input j's
        position, so the head runs on the same VerifyPass with the picks as tokens (and records its own state
        snapshots for the commit) -> drafts int64 [rows, cols, n]: draft j is the token after pick j. candidates: also
        the head's candidates of every row, read now -> (drafts, DraftCandidates)."""
        ids = self._token_ids(picks.permute(0, 2, 1).reshape(self.rows, -1))  # token-major, as the pass's rows
        try:
            outs = self.mtp_verify_device(h, vpass, ids, candidates=candidates)
        finally:
            ttnn.deallocate(ids)
        try:
            drafts = self.verify_picks(*outs[:2])
            if not candidates:
                return drafts
            held = DraftCandidates(self, outs[2:4])
            held.candidates()  # read before the tensors go
            return drafts, held
        finally:
            for t in outs:
                ttnn.deallocate(t)

    def _verify_ids(self, steps):
        """The verify pass's token ids on device, token-major ([1, n * cols] per mesh row as _embed takes them): the
        inputs' device ids side by side."""
        ids = [step.ids_device for step in steps]
        if any(t is None for t in ids):
            return None
        return ttnn.concat(ids, dim=-1)

    def verify_picks_from_ids(self, ids):
        """The device-merged picks of a verify pass (_resolve_greedy_device of its candidates, token-major rows) ->
        picks int64 [rows, cols, n] (pick i follows input i), as verify_picks."""
        picks = self._row_ids_host(ids)  # [rows, n * cols]
        n = picks.shape[1] // self.cols
        return picks.reshape(self.rows, n, self.cols).permute(0, 2, 1).contiguous()

    def verify_picks_and_drafts_from_ids(self, both, cq_id=None):
        """The verify picks' and the MTP drafts' device ids stacked in one tensor (uint32 [2, n * cols] per chip:
        row 0 the picks, row 1 the drafts, token-major; tt/spec_trace.py) -> (picks, drafts), each int64
        [rows, cols, n] as verify_picks_from_ids: one read instead of two (~1.9 ms each on the Galaxy host [M]).
        cq_id: the command queue of the read (default 0; tt/spec_trace.py reads on slots.READ_CQ while the step's accept
        and chain run on DECODE_CQ)."""
        m = both.shape[-1]
        one = self._row_chips_host(both, **_on_queue(cq_id))
        if one is not None:
            host = one.reshape(self.rows, 2, 1, m).long()
            n = m // self.cols
            out = host[:, :, 0].reshape(self.rows, 2, n, self.cols).permute(1, 0, 3, 2).contiguous()
            return out[0], out[1]
        compose = ttnn.ConcatMesh2dToTensor(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, 1))
        host = ttnn.to_torch(both, mesh_composer=compose, **_on_queue(cq_id)).reshape(self.rows, 2, self.cols, m).long()
        if not torch.equal(host, host[:, :, :1].expand_as(host)):
            raise RuntimeError(f"the chips of a mesh row disagree: {host.tolist()}")
        n = m // self.cols
        out = host[:, :, 0].reshape(self.rows, 2, n, self.cols).permute(1, 0, 3, 2).contiguous()
        return out[0], out[1]

    def verify_picks(self, idx, val):
        """verify_slots_device's greedy candidates -> picks int64 [rows, cols, n] (pick i follows input i)."""
        picks = self._greedy_host(idx, val)  # [rows, n * cols], token-major
        n = picks.shape[1] // self.cols
        return picks.reshape(self.rows, n, self.cols).permute(0, 2, 1).contiguous()

    def coupled_rows(self, n):
        """The coupled draws (tt/gumbel_coupling.py CoupledRows) of verify steps of n rows per user, allocated once,
        before any trace (their persistent inputs: a trace reads them where they are)."""
        rows = self.coupled_rows_by_n.get(n)
        if rows is None:
            from models.demos.qwen38_flash_next.tt.gumbel_coupling import CoupledRows

            assert not self.traces_exist(), f"coupled draws of n={n} after a trace was captured: prepare first"
            rows = self.coupled_rows_by_n[n] = CoupledRows(self, n)
        return rows

    def coupled_picks_device(self, outs, rows):
        """Device ops only (a verify trace captures them): the sampled verify head's outputs (_verify_sampled: greedy
        idx / val, candidates cidx / cval, the kept logits) -> (the greedy picks' ids, the coupled picks' ids, both
        uint32 [1, n * cols] token-major per chip; the picks' read-back [1, 2 * n * cols]: the picks, then each row's
        coverage flag). Greedy users' picks are their greedy ids (select 0 in rows.verify). The caller owns all."""
        idx, val, cidx, cval = outs[:4]
        users = rows.n * self.cols
        greedy = self._resolve_greedy_device(idx, val, users=users)
        picks, readback = rows.verify.sample(cidx, cval, greedy)
        return greedy, picks, readback

    def coupled_drafts_device(self, h, vpass, ids, rows):
        """Device ops only (an MTP trace captures them): the MTP head on a verify pass with the picks' ids on device
        (mtp_verify_device with its candidates) -> (midx, mval, mcidx, mcval, the greedy drafts' ids, the coupled
        drafts' ids [1, n * cols], their read-back): a sampled user's draft j = argmax(filtered head logits + G at
        index p + j + 2) (rows.mtp), a greedy user's the head's argmax. The caller owns all."""
        midx, mval, mcidx, mcval = self.mtp_verify_device(h, vpass, ids, candidates=True)
        greedy = self._resolve_greedy_device(midx, mval, users=rows.n * self.cols)
        drafts, readback = rows.mtp.sample(mcidx, mcval, greedy)
        return midx, mval, mcidx, mcval, greedy, drafts, readback

    def _verify_coupled(self, h, vpass, inputs_taken, coupled):
        """The eager coupled step (verify_slots(coupled=...)) after the pass: the same device calls as the traced gumbel
        variant (tt/spec_trace.py), one read, the coverage fallback -> (picks, drafts or None) int64 [rows, cols, n]."""
        from models.demos.qwen38_flash_next.tt.gumbel_coupling import fix_uncovered, read_coupled

        rows, requests, start = coupled
        n = rows.n
        outs = self._verify_sampled(h)
        owned = list(outs)
        try:
            greedy, picks_ids, picks_rb = self.coupled_picks_device(outs, rows)
            owned += [greedy, picks_ids, picks_rb]
            drafts_ids = picks_ids  # without the head: a stand-in in the read (not used)
            if self.mtp is not None:
                ids = self._token_ids(torch.zeros(self.rows, n * self.cols, dtype=torch.long))
                owned.append(ids)
                ttnn.copy(picks_ids, ids)
                mtp_outs = self.coupled_drafts_device(h, vpass, ids, rows)
                owned += list(mtp_outs)
                drafts_ids = mtp_outs[5]
            readback = ttnn.concat([picks_rb, drafts_ids], dim=-1)
            owned.append(readback)
            reads = read_coupled(self, readback, n)
            picks, self.last_coupled_fixed = fix_uncovered(self, rows, reads, requests, inputs_taken, start, outs[4])
        finally:
            for t in owned:
                ttnn.deallocate(t)
        return picks, (reads.drafts if self.mtp is not None else None)

    def verify_slots(self, tokens, active, sample=None, coupled=None):
        """A one-pass speculative verify step, eager: verify_inputs, the main layers, the greedy picks and, with the MTP
        head loaded, its drafts -> (picks int64 [rows, cols, n] (pick i follows input i), the VerifyPass (its
        snapshots: the state after each input but the last), the host n-gram contexts after each input but the last,
        drafts int64 [rows, cols, n] or None (_mtp_verify_drafts)). Every active slot's position advances by n;
        spec_verify.OnePassVerifier.commit rolls back. sample: None (greedy), or a sampled step (item 6): a callable
        VerifySampledOutputs -> the step's targets int64 [rows, cols, n] (tt/spec_sampling.py sample_verify_targets),
        returned in place of the picks; the MTP head then takes the targets as its tokens. coupled: (CoupledRows, the
        sampled users' {(row, col): UserParams}, the positions before the step) for a Gumbel-coupled step
        (tt/gumbel_coupling.py: the picks and drafts drawn on device with shared noise; sample is then None)."""
        tokens = torch.as_tensor(tokens, dtype=torch.long)
        n = tokens.shape[-1]
        active = self.verify_input_activity(active, n)
        if coupled is not None:
            assert sample is None, "a coupled step draws on device: no host sample"
            coupled[0].prepare(coupled[1], coupled[2])
        inputs = VerifyInputs(n)
        owned, drafts = [], None
        try:
            contexts = self.verify_inputs(tokens, active, inputs)
            h, vpass = self._verify_pass(inputs, owned)
            try:
                self.verify_draft_candidates = None  # a sampled step's head candidates (spec_sampled_drafts)
                if coupled is not None:  # the picks and the head's drafts, drawn on device with shared noise
                    picks, drafts = self._verify_coupled(h, vpass, active, coupled)
                elif sample is None:
                    idx, val = self._verify_greedy(h)
                    picks = self.verify_picks(idx, val)
                    ttnn.deallocate(idx)
                    ttnn.deallocate(val)
                else:
                    outs = self._verify_sampled(h)
                    try:
                        picks = sample(VerifySampledOutputs(self, *outs))
                    finally:
                        for t in outs:
                            ttnn.deallocate(t)
                if coupled is not None:
                    pass  # the coupled drafts came with the picks
                elif self.mtp is not None and sample is not None and getattr(self, "spec_sampled_drafts", False):
                    drafts, self.verify_draft_candidates = self._mtp_verify_drafts(h, vpass, picks, candidates=True)
                elif self.mtp is not None:
                    drafts = self._mtp_verify_drafts(h, vpass, picks)
            except Exception:
                vpass.free_snapshots()
                raise
            finally:
                ttnn.deallocate(h)
        finally:
            for t in owned:
                ttnn.deallocate(t)
            inputs.free()
        self.slots.position[active[..., 0]] += n
        return picks, vpass, contexts, drafts

    def _run_slot_layers(self, step, n_layers=None):
        """The row residual of the pass (after the first n_layers layers, default all): user c's tokens in segment c,
        [1, 1, cols * N, 4H]."""
        h = self._embed(step.ids.reshape(self.rows, -1), ids=step.ids_device)

        for i, layer in enumerate(self.layers[:n_layers]):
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


def token_major_rows(x, cols):
    """[rows, n * cols, ...] token-major (row t * cols + c: user c's input t) -> [rows, cols, n, ...]."""
    n = x.shape[1] // cols
    return x.reshape(x.shape[0], n, cols, *x.shape[2:]).transpose(1, 2).contiguous()


class DraftCandidates:
    """The MTP head's candidates of a sampled verify step's rows (mtp_verify_device candidates=True: each chip's
    (idx, val)), read once on demand: candidates() -> (global ids long, fp32 values) [rows, cols, n, chips, K] (row j
    of a user: the head's distribution of the token after its input j's target). A trace's outputs: read them before
    the next sampled replay overwrites them."""

    def __init__(self, model, tensors):
        self.model, self.tensors, self._host = model, tuple(tensors), None

    def candidates(self):
        if self._host is None:
            ids, vals = self.model._candidates_host(*self.tensors)
            cols = self.model.cols
            self._host = (token_major_rows(ids, cols), token_major_rows(vals, cols))
        return self._host


class VerifySampledOutputs:
    """The outputs of a sampled verify step (Qwen38FlashNextModel._verify_sampled: greedy idx / val, candidates idx /
    val, the kept logits (TILE with the candidate program, else ROW_MAJOR); token-major rows), read back on demand by tt/spec_sampling.py sample_verify_targets:
    picks() the greedy picks [rows, cols, n] (verify_picks: the greedy users' targets, bit for bit the greedy step's),
    candidates() (global ids long, fp32 values) [rows, cols, n, chips, K], logits() [rows, cols, n, vocab] (only for a
    row whose candidates may miss a kept logit, or a request beyond MAX_CANDIDATE_TOP_K). Each is read once; read them
    before the next replay overwrites the trace's outputs. picks_ids: the picks merged on device (_resolve_greedy_device
    of idx / val, a traced sampled variant with picks_on_device), read in place of idx / val: the same picks, one small
    read. reads: what was read."""

    def __init__(self, model, idx, val, cidx, cval, rm, picks_ids=None):
        self.model, self.tensors, self.picks_ids = model, (idx, val, cidx, cval, rm), picks_ids
        self._picks = self._candidates = self._logits = None
        self.reads = []

    def _token_major(self, x):
        """[rows, n * cols, ...] token-major -> [rows, cols, n, ...]."""
        return token_major_rows(x, self.model.cols)

    def picks(self):
        if self._picks is None:
            self.reads.append("picks")
            if self.picks_ids is not None:
                self._picks = self.model.verify_picks_from_ids(self.picks_ids)
            else:
                self._picks = self.model.verify_picks(*self.tensors[:2])
        return self._picks

    def candidates(self):
        if self._candidates is None:
            self.reads.append("candidates")
            ids, vals = self.model._candidates_host(*self.tensors[2:4])
            self._candidates = (self._token_major(ids), self._token_major(vals))
        return self._candidates

    def logits(self):
        if self._logits is None:
            self.reads.append("logits")
            model = self.model
            self._logits = self._token_major(model._logits_compose(model.decode_logits_read(self.tensors[4])))
        return self._logits


class DecodeStepOutputs:
    """The device outputs of one decode step (decode_slots_device: logits, greedy index / value, ROW_MAJOR logits, and
    the merged greedy ids with device_token_feedback), read back on demand:
    greedy() the greedy ids, candidates() the sampling candidates (computed from the logits on call), logits() the
    full logits. Read them before the next step of a trace replay overwrites them. owned: close() frees them (an
    eager step); a trace's outputs stay with the trace. token_ids / stamp: the trace's shared token ids and their
    stamp right after this step's replay (DecodeTokenIds.replayed): greedy() records the ids it reads as what the
    tensor holds, so the next step writes none when its tokens are these ids."""

    def __init__(self, model, tensors, owned, token_ids=None, stamp=None):
        self.model = model
        self.tensors = tensors
        self.owned = owned
        self.token_ids, self.stamp = token_ids, stamp
        self._candidates = None  # the device candidates (idx, val), made on the first candidates() / sampled()

    def logits(self):
        """-> [rows, cols, vocab] fp32."""
        return self.model._logits_compose(self.model.decode_logits_read(self.tensors[3]))

    def greedy(self, cq_id=None):
        """-> greedy token ids [rows, cols] (long), the same as torch.argmax of the full logits. With
        device_token_feedback the ids merged on device (one [1, cols] read per chip; on command queue cq_id, default
        0), else the candidates merged on the host (_greedy_host)."""
        if not self.model.device_token_feedback:
            return self.model._greedy_host(self.tensors[1], self.tensors[2])
        ids = self.model._greedy_ids_host(self.tensors[4], **({} if cq_id is None else {"cq_id": cq_id}))
        if self.token_ids is not None:
            self.token_ids.record(ids, self.stamp)
        return ids

    def candidate_tensors(self):
        """The step's device candidates (idx, val; Qwen38FlashNextModel._candidates_device), made once."""
        if self._candidates is None:
            self._candidates = self.model.candidates_device(self.tensors[0], self.tensors[3])
        return self._candidates

    def candidates(self):
        """-> (global ids, fp32 values), each [rows, cols, chips, CANDIDATES_PER_CHIP] (tt/sampling.py)."""
        return self.model._candidates_host(*self.candidate_tensors())

    def sampled(self, requests):
        """The step's tokens drawn on device (tt/device_sampling.py) for requests {(row, col): UserParams} (each
        device_samplable), the merged greedy ids for every other user -> (ids [rows, cols] (long), uncovered [rows,
        cols] (bool): the device users whose candidates may miss a kept logit (sampling.candidates_cover on device);
        their ids are the device draw, which sampling.sample_step replaces by a draw from the full logits). One read.
        The ids are copied into the trace's shared token ids (the next step embeds them) and recorded as what they
        hold, like greedy(). The step's draw input (DeviceSampler.write_step_inputs: the Gumbel noise) is written first
        unless it was written ahead, the next step's right after the draw."""
        model = self.model
        sampler = model.device_sampler
        assert model.device_sampling, "device sampling is off (run_config QWEN38_DEVICE_SAMPLING)"
        sampler.set_requests(requests)
        positions = model.slots.position.clone()  # the tokens before the one drawn (the step moved them on)
        self._draw_positions = positions  # coupled_full_draw's keys
        sampler.write_step_inputs(positions)
        ids, readback = model.device_sample(*self.candidate_tensors(), self.tensors[4])
        try:
            if self.token_ids is not None:
                ttnn.copy(ids, self.token_ids.tensor)  # the device token feedback: the next step's ids
            host, uncovered = model._row_values_host(readback, 2)
        finally:
            ttnn.deallocate(ids)
            ttnn.deallocate(readback)
        if self.token_ids is not None:
            self.token_ids.record(host, self.stamp)
        sampler.write_step_inputs(positions + 1)  # ahead, behind the draw on the queue: the next step of the same users
        return host, uncovered.bool()

    def coupled_full_draw(self, chip, logits, params):
        """A device user's token from its full logits [vocab] by the device draw's own rule (sampling.sample_step's
        fallback for a user the coverage check flags): with the token-keyed draw, gumbel_coupling.full_pick at the
        step's key -> token id; None with another draw (the host sampler draws it)."""
        sampler = getattr(self.model, "device_sampler", None)
        positions = getattr(self, "_draw_positions", None)
        if sampler is None or sampler.draw != "token" or positions is None or tuple(chip) not in sampler.bases:
            return None
        from models.demos.qwen38_flash_next.tt.gumbel_coupling import full_pick

        key = step_key(sampler.bases[tuple(chip)][1], int(positions[chip]))
        return full_pick(logits, params, key)

    def close(self):
        if self._candidates is not None:
            for t in self._candidates:
                ttnn.deallocate(t)
            self._candidates = None
        if self.owned:
            for t in self.tensors:
                ttnn.deallocate(t)
        self.tensors = None
