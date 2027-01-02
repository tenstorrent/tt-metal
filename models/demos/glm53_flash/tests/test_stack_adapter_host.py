# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only (no ttnn, no device, no vLLM) test of the persistent-stack vLLM adapter
(``tt/generator_vllm_stack.py``): the plugin's hooks driven over the real ``Glm53Generator`` on a CPU ``ModelBackend``
mock. This tree carries no ``tests/mock_model.py`` (the reference workspace's), so the mock below mirrors
``StackBackend``'s contract flags -- fused sampling inside the decode trace, one full-width trace, 64-token pages --
on torch tensors with a deterministic model (next token = (token + 1) % V) and a per-slot ledger of the tokens each
slot's state consumed. Covered: the plugin's zero-padded block tables (trimmed to the live blocks, grown block by
block), chunked prefill (intermediate chunk host-routed, the continuation sliced out of the full history), a decode
between two chunks, releases, the condensing slot remaps the plugin builds after a finish -- absorbed into the
adapter's plugin-slot -> generator-slot alias, so no state moves: a 2-cycle through the freed slot, a 3-chain and a
4-cycle over a full batch (every slot live: what the generator's ``remap_slots`` refuses) -- the lowest-free admission,
the host-sampled logits route, the async read, the teardown hooks and the refusals. GLM53_STACK_PREFIX (the prefix
cache, ``StackPrefixCache``) on a mock with the device side of the snapshot pool and the sequence-sharded pool's owner
blocks: snapshots at the on-grid chunk ends, the hit confirmation, the attach of a new request admitted at start > 0
on shared pages, the release, the LRU reuse of unpinned entries, and the fallbacks to a prefill from 0. Image input
(GLM53_STACK_MM): the generator's per-chunk staging + id remap into the mock's extra embedding rows, image prompts kept
out of the batched / packed replays, ``GLM53StackForConditionalGeneration`` (declaration with / without vLLM, the 0.31 /
0.30 processor module, the plugin's per-row image items routed to the generator through a fake encoder: the feature cache (keyed by content, bounded in bytes: identical images of 16 requests encode once), an off-grid continuation re-run from 0, a failed image request ending on a stop token beside served rows, image requests on the prefix cache under keys salted with their items; the device tower's L1 plan and encoder selection) and, with a
vLLM interpreter (``GLM53_VLLM_PYTHON``, a subprocess: this process stays vLLM- and ttnn-free) and the checkpoint, the
real processor the class registers run on the demo image.

    PYTHONPATH=<worktree> <tt-metal>/python_env/bin/pytest --noconftest -p no:cacheprovider -q \\
        models/demos/glm53_flash/tests/test_stack_adapter_host.py
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

from models.autoports.zai_org_glm_5_3_flash.tt.generator import (
    BLOCK_SIZE,
    SEED_SKIP,
    DecodeIO,
    DecodeOutput,
    Glm53Generator,
    ModelBackend,
    PendingTokens,
    blocks_per_seq,
    mtp_fill_inputs,
    mtp_prefill_span,
    spec_mtp_pt_width,
    spec_mtp_sparse_refusals,
    spec_multi_alt,
    spec_multi_groups,
    spec_multi_k_by_rows,
    spec_multi_plan,
    spec_partial,
    spec_pick_step,
    spec_sampled_verify,
    spec_sampler_pages,
    spec_step_caps,
    spec_verify_mask_rows,
    spec_verify_masks,
    spec_verify_row_state,
    spec_widths,
    xoshiro_state,
)
from models.autoports.zai_org_glm_5_3_flash.tt.owner_blocks import OwnerBlockMap
from models.autoports.zai_org_glm_5_3_flash.tt.sampling import SamplingParams
from models.demos.glm53_flash.tt import generator_vllm_stack as gvs
from models.demos.glm53_flash.tt.generator_vllm_stack import (
    LATENT_DIM,
    GLM53StackForCausalLM,
    cache_defaults,
    declare_multimodal_class,
    mtp_fill_ids,
    row_params,
    spec_multi_gate,
    spec_plan_for,
    trim_page_rows,
)
from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID, VIDEO_END_ID, VIDEO_START_ID, MMItem
from models.demos.glm53_flash.tt.vllm_spec import PLACEHOLDER_TOKEN_ID, accept_greedy_walk, contract_types

VOCAB = 64
B = 4  # max_num_seqs = the backend's slots
SEQ = 2048  # max_model_len
BPS = SEQ // BLOCK_SIZE  # the plugin's block-table width: cdiv(max_model_len, block_size)
NUM_BLOCKS = B * SEQ // BLOCK_SIZE + B  # worker.py:737-785: the budget + one block per user; block 0 = the null block


@contextlib.contextmanager
def expect_error(error, message):
    """The root conftest's ``expect_error`` fixture (the CI triager's [EXPECTED_ERROR] markers), local to this module:
    the host test runs with ``--noconftest`` because the root conftest imports ttnn at collection."""
    logger.info(f'[EXPECTED_ERROR BEGIN] {error.__name__} message="{message}"')
    try:
        with pytest.raises(error, match=message) as exc_info:  # allow-pytest.raises: the fixture body, no conftest here
            yield exc_info
    finally:
        logger.info(f'[EXPECTED_ERROR END] {error.__name__} message="{message}"')


def test_module_imports_without_ttnn():
    """The adapter module must be importable on a host without ttnn (every ttnn use is lazy); without ttnn the fabric
    capability is None (the plugin's hardware default) and the other declarations are the first adapter's."""
    assert "models.demos.glm53_flash.tt.generator_vllm_stack" in sys.modules
    assert "ttnn" not in sys.modules, "importing the adapter must not import ttnn"
    caps = GLM53StackForCausalLM.model_capabilities
    assert caps["supports_chunked_prefill"] is True
    assert (
        caps["supports_sample_on_device"] is True and caps["max_device_top_k"] == gvs.DEVICE_TOP_K == 10
    )  # the 8x4 default
    # the adapter declares only max_device_top_k: the plugin host-samples a step with an unset or larger top-k
    assert "device_top_k_unbounded_as" not in caps
    assert caps["supports_device_penalties"] is False and caps["supports_async_decode"] is True
    assert caps["fabric_config"] is None
    for key in (
        "supports_prefix_caching",
        "confirms_prefix_cache_hits",
        "supports_async_spec_decode",
        "supports_spec_decode",
        "supports_spec_device_mask",
        "supports_device_grammar",
        "supports_compact_host_logits",
        "supports_selective_host_readback",
    ):
        assert caps[key] is False, key
    assert GLM53StackForCausalLM.decode_input_update_contract == 1
    assert GLM53StackForCausalLM.tt_supported_decode_batch_sizes == ()


def test_adapter_satisfies_the_vllm_model_protocol():
    """vLLM >= 0.30 admits the generate runner only for classes that pass ``is_vllm_model``: an ``__init__`` accepting
    ``vllm_config`` (``**kwargs`` counts), ``embed_input_ids``, a ``forward`` with ``input_ids`` and ``positions``,
    plus ``compute_logits``. Signature-only check: the plugin never calls these."""

    def accepts(fn, name):
        params = inspect.signature(fn).parameters
        return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    assert accepts(GLM53StackForCausalLM.__init__, "vllm_config")
    assert callable(getattr(GLM53StackForCausalLM, "embed_input_ids", None))
    assert callable(getattr(GLM53StackForCausalLM, "compute_logits", None))
    forward = inspect.signature(GLM53StackForCausalLM.forward).parameters
    assert "input_ids" in forward and "positions" in forward


# ------------------------------------------------------------------------------------------ the CPU backend mock
class _Buf:
    """A DecodeIO field: the host tensor the generator writes / reads (``write`` replaces it whole, as a device copy
    into a same-shaped buffer would)."""

    def __init__(self, t: torch.Tensor):
        self.t = t


@dataclass
class _Cache:
    num_blocks: int
    state: dict = field(default_factory=dict)  # slot -> the tokens its recurrent state consumed, in order
    page_table_host: torch.Tensor | None = None


class _MockStackBackend(ModelBackend):
    """StackBackend's contract on CPU: one full-width decode trace that samples greedily itself (fused sampling,
    every token row rewritten), the TP prefill's 64-token alignment, 128-token chunks (so a 200-token prompt is two
    chunks). Model: next token = (token + 1) % VOCAB; the per-slot ledger asserts positions and page coverage. Image
    input: MM_ROWS extra embedding rows (StackBackend.stage_mm_rows under GLM53_STACK_MM=1); a chunk id VOCAB + j reads
    staged row j, recorded in the ledger as ("img", int(row[0]))."""

    vocab_size = VOCAB
    logits_width = VOCAB
    block_size = BLOCK_SIZE
    prefill_align = 64
    continuation_align = 64
    prefill_chunk_tokens = 128
    supported_context = SEQ
    width_bucketed_decode = False
    samples_in_decode_trace = True
    copy_slot_keeps_sampler_rng = True
    supports_token_mask = True  # (StackBackend: the head built with the vocab mask, GLM53_DEVICE_GRAMMAR)
    layer_kinds = ("dense_kda",)
    mm_extra_rows = 64  # MM_ROWS

    def __init__(self, max_batch: int):
        self.max_batch = max_batch
        self.chunks: list = []  # (slot, chunk_start, n_valid, logits_rows, sampled)
        self.chunk_ids: list = []  # every chunk's valid ids as the backend received them
        self.mm_table: dict = {}  # extra row j -> its staged row
        self.mm_stages: list = []  # (chunks run before the stage, rows staged)
        self.traces: list = []
        self.released: list = []
        self.releases: list = []
        self.decodes = 0
        self.prepared = (False, False)
        self.token_mask: dict = {}  # GLM53_DEVICE_GRAMMAR: slot -> packed words for the next decode only
        self.mask_calls: list = []

    # ---- state ownership
    def allocate_kv_cache(self, *, max_batch, max_seq_len, num_blocks=None):
        nb = num_blocks or max_batch * (max_seq_len // BLOCK_SIZE)
        return _Cache(num_blocks=nb, state={s: [] for s in range(max_batch)})

    def allocate_decode_io(self, kv):
        n = self.max_batch
        return DecodeIO(
            tokens=_Buf(torch.zeros(n, dtype=torch.int32)),
            cur_pos=_Buf(torch.full((n,), -1, dtype=torch.int32)),
            page_table=_Buf(torch.zeros(n, 1, dtype=torch.int32)),
            logits=_Buf(torch.zeros(n, VOCAB)),
            sampled=_Buf(torch.zeros(n, dtype=torch.int32)),
            k=_Buf(torch.ones(n, dtype=torch.int32)),
            p=_Buf(torch.zeros(n)),
            temp=_Buf(torch.ones(n)),
            seeds=_Buf(torch.full((n,), -2, dtype=torch.int64)),
        )

    def write(self, buf, value):
        buf.t = torch.as_tensor(value).clone()

    def read(self, buf):
        return buf.t.clone()

    def set_page_table_host(self, kv, page_table):
        kv.page_table_host = torch.as_tensor(page_table).clone()

    def reset_slot(self, kv, slot):
        kv.state[slot] = []

    def copy_slot(self, kv, src, dst):
        kv.state[dst] = list(kv.state[src])

    def reset_all(self, kv):
        for s in kv.state:
            kv.state[s] = []

    def release_slot(self, kv, slot):
        self.releases.append(slot)

    # ---- GLM53_DEVICE_GRAMMAR (StackBackend.set_token_mask / clear_token_mask): a constrained row draws its argmax among
    # the ids its mask allows (equal logits: the lowest id, as the device top-K's tie break)
    def set_token_mask(self, rows):
        self.token_mask = {int(s): torch.as_tensor(w).clone() for s, w in rows.items()}
        self.mask_calls.append(("set", sorted(self.token_mask)))

    def clear_token_mask(self):
        self.token_mask = {}
        self.mask_calls.append(("clear",))

    def stage_mm_rows(self, rows):
        assert 1 <= int(rows.shape[0]) <= self.mm_extra_rows, tuple(rows.shape)
        self.mm_stages.append((len(self.chunks), rows.clone()))
        for j in range(int(rows.shape[0])):
            self.mm_table[j] = rows[j].clone()
        return VOCAB

    # ---- prefill
    def prepare_prefill(self, kv):
        self.prepared = (True, self.prepared[1])

    def prefill_chunk(self, tokens, *, kv_cache, slot, chunk_start, n_valid, logits_rows, sample=None, io=None, **sio):
        st = kv_cache.state[slot]
        if chunk_start == 0:
            st.clear()
        assert len(st) == chunk_start, f"slot {slot}: state holds {len(st)} tokens, chunk starts at {chunk_start}"
        self.chunk_ids.append(tokens[:n_valid].clone())
        st.extend(
            t if t < VOCAB or t - VOCAB not in self.mm_table else ("img", int(self.mm_table[t - VOCAB][0]))
            for t in tokens[:n_valid].tolist()
        )  # fmt: skip  (a raw image token: a failed image request's text run)
        self.chunks.append((slot, chunk_start, n_valid, logits_rows, sample is not None))
        if logits_rows == "none":
            return None
        nxt = ((st[-1] if isinstance(st[-1], int) else st[-1][1]) + 1) % VOCAB  # an image row: its position
        if sample is not None:
            io.tokens.t[slot] = nxt
            io.sampled.t[slot] = nxt
            return nxt
        if logits_rows == "all":
            logits = torch.zeros(int(tokens.numel()), VOCAB)
            for i, t in enumerate(st[chunk_start:]):
                logits[i, (t + 1) % VOCAB] = 1.0
            return logits
        logits = torch.zeros(1, VOCAB)
        logits[0, nxt] = 1.0
        return logits

    # ---- decode
    def prepare_decode(self, io, kv, widths):
        self.widths = tuple(widths)
        self.prepared = (self.prepared[0], True)

    def decode(self, io, kv, width):
        self.decodes += 1
        pos, tok = io.cur_pos.t, io.tokens.t
        logits = torch.zeros(self.max_batch, VOCAB)
        sampled = torch.zeros(self.max_batch, dtype=torch.int32)
        for s in range(self.max_batch):
            p = int(pos[s])
            if p < 0:
                continue
            st = kv.state[s]
            assert len(st) == p, f"slot {s}: state holds {len(st)} tokens, decode position {p}"
            blk = int(io.page_table.t[s, p // BLOCK_SIZE])
            assert blk > 0, f"slot {s}: position {p} maps to block {blk} (null / unmapped)"
            st.append(int(tok[s]))
            nxt = (int(tok[s]) + 1) % VOCAB
            if s in self.token_mask:
                allowed = [i for i in range(VOCAB) if (int(self.token_mask[s][i // 32]) >> (i % 32)) & 1]
                nxt = nxt if nxt in allowed else allowed[0]
            logits[s, nxt] = 1.0
            sampled[s] = nxt
        io.logits.t = logits
        io.sampled.t = sampled  # the fused sampler writes every row (0 on inactive rows) ...
        io.tokens.t = sampled.clone()  # ... and feeds it back as the next input
        io.cur_pos.t = torch.where(pos >= 0, pos + 1, pos)

    def sample(self, io, mode):
        return None  # fused into the decode step

    def capture_decode(self, io, kv, width):
        trace = ("decode", width, io, kv)
        self.traces.append(trace)
        return trace

    def capture_sampling(self, io, mode):
        raise AssertionError("fused sampling: the generator captures no sampler trace")

    def replay(self, trace):
        assert trace[0] == "decode"
        self.decode(trace[2], trace[3], trace[1])

    def release(self, trace):
        self.released.append(trace)


# ------------------------------------------------------------------------------------------ helpers
def _adapter():
    backend = _MockStackBackend(B)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    # model_runner.py:4770-4799: eager phase for both, then the traced phase (prefill first)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=False, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=False, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.tt_supported_decode_batch_sizes == ()
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.tt_supported_decode_batch_sizes == (B,)
    assert backend.prepared == (True, True) and len(backend.traces) == 1  # one full-width decode trace
    return ad, backend, gen, kv


def _greedy(n: int):
    """The plugin's TTSamplingParams on a device-sampling call: per-row lists, seed None = vLLM gave none."""
    return SimpleNamespace(
        temperature=[0.0] * n,
        top_k=[1] * n,
        top_p=[1.0] * n,
        presence_penalty=[0.0] * n,
        frequency_penalty=[0.0] * n,
        repetition_penalty=[1.0] * n,
        seed=[None] * n,
    )


def _prompt(n: int, base: int) -> list[int]:
    return [(base + i) % VOCAB for i in range(n)]


def _blocks(req: int, n_tokens: int) -> list[int]:
    """vLLM's block ids for request ``req`` holding ``n_tokens`` positions: a fixed pool per request, never block 0."""
    return [1 + req * BPS + j for j in range(-(-n_tokens // BLOCK_SIZE))]


def _table(rows: list[list[int]], n_rows: int) -> torch.Tensor:
    """The plugin's block table (input_batch.py:789-808): ``[n_rows, BPS]`` int32, zero past each row's live blocks,
    all-zero padding rows."""
    t = torch.zeros(n_rows, BPS, dtype=torch.int32)
    for i, blocks in enumerate(rows):
        t[i, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
    return t


def _history(prompts: list[list[int]]) -> torch.Tensor:
    """``tokens [B, T]``: every row's history from position 0 (model_runner.py:4009-4063), zero past its end."""
    t = torch.zeros(len(prompts), max(len(p) for p in prompts), dtype=torch.int32)
    for i, p in enumerate(prompts):
        t[i, : len(p)] = torch.tensor(p, dtype=torch.int32)
    return t


def _decode(ad, kv, tokens: list[int], positions: list[int], rows: list[list[int]], *, remap=None, read=False):
    """One device-sampled decode step as the plugin submits it (async_decode.py:1335-1440): ``B`` padded rows."""
    out = ad.decode_forward(
        torch.tensor(tokens, dtype=torch.int32).reshape(B, 1),
        torch.tensor(positions, dtype=torch.int32),
        page_table=_table(rows, B),
        kv_cache=kv,
        enable_trace=True,
        read_from_device=read,
        sampling_params=_greedy(B),
        slot_remap=None if remap is None else torch.tensor(remap, dtype=torch.int32),
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=remap is not None,
        reset_sampling_state=remap is not None,
    )
    return out


# ------------------------------------------------------------------------------------------ the hooks
def test_page_rows_trim():
    """Zero padding past the live blocks -> negative-terminated rows; column 0 untouched (a dead row stays [0, -1 ...])."""
    t = trim_page_rows(torch.tensor([[5, 6, 0, 0], [7, 0, 0, 0], [0, 0, 0, 0], [1, 2, 3, 4]], dtype=torch.int32))
    assert t.dtype == torch.int64
    assert t.tolist() == [[5, 6, -1, -1], [7, -1, -1, -1], [0, -1, -1, -1], [1, 2, 3, 4]]
    assert trim_page_rows(torch.tensor([9, 0, 0])).tolist() == [[9, -1, -1]]


def test_row_params_conversion():
    """The plugin's per-row lists -> SamplingParams: greedy rows, vLLM's unset top-k (0 / -1), None seeds; top_p 0.0
    (the plugin's sampling suite) is a greedy row and top_p > 1 is 1.0 -- never an exception inside the engine."""
    sp = SimpleNamespace(
        temperature=[0.0, 0.7, 0.9, 1.0, 1.0, 0.8],
        top_k=[1, 1, 0, 40, 0, 0],
        top_p=[1.0, 0.9, 0.95, 1.0, 0.0, 1.5],
        seed=[None, 3, -1, None, 7, None],
    )
    assert row_params(sp, 0) == SamplingParams(top_k=1) and row_params(sp, 0).is_greedy
    assert (
        row_params(sp, 1) == SamplingParams(temperature=0.7, top_k=1, top_p=0.9, seed=3) and row_params(sp, 1).is_greedy
    )
    assert row_params(sp, 2) == SamplingParams(temperature=0.9, top_k=None, top_p=0.95, seed=None)
    assert row_params(sp, 3) == SamplingParams(temperature=1.0, top_k=40, top_p=1.0, seed=None)
    assert (
        row_params(sp, 4) == SamplingParams(temperature=0.0, top_k=None, top_p=1.0, seed=7)
        and row_params(sp, 4).is_greedy
    )
    assert row_params(sp, 5) == SamplingParams(temperature=0.8, top_k=None, top_p=1.0, seed=None)
    with expect_error(AttributeError, "temperature"):  # a missing field is a contract break, not a greedy row
        row_params(SimpleNamespace(), 0)
    with expect_error(IndexError, "out of range"):  # a short list likewise
        row_params(sp, 6)


def test_kv_cache_spec_and_budget(monkeypatch):
    """worker.py:737-785 / 630-652: the token budget and the one latent-page spec; the block size must be 64."""
    spec_calls = []

    class FullAttentionSpec:
        def __init__(self, **kw):
            spec_calls.append(kw)

    for name in ("vllm", "vllm.v1", "vllm.v1.kv_cache_interface"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["vllm.v1.kv_cache_interface"].FullAttentionSpec = FullAttentionSpec
    assert GLM53StackForCausalLM.get_max_tokens_all_users(max_model_len=SEQ, max_num_seqs=B) == B * SEQ
    with expect_error(ValueError, "needs max_model_len"):
        GLM53StackForCausalLM.get_max_tokens_all_users(max_model_len=SEQ)
    cfg = SimpleNamespace(cache_config=SimpleNamespace(block_size=64))
    spec = GLM53StackForCausalLM.get_kv_cache_spec(cfg)
    assert list(spec) == ["glm53_latent"]
    assert spec_calls == [dict(block_size=64, num_kv_heads=1, head_size=LATENT_DIM, dtype=torch.bfloat16)]
    with expect_error(ValueError, "must be 64"):
        GLM53StackForCausalLM.get_kv_cache_spec(SimpleNamespace(cache_config=SimpleNamespace(block_size=32)))


def test_cache_defaults_under_tt_cache_path():
    """The serving launcher's TT_CACHE_PATH places the tile cache and the permuted expert copies; an explicit
    environment value wins; without TT_CACHE_PATH nothing is defaulted."""
    assert cache_defaults({}) == {}
    assert cache_defaults({"TT_CACHE_PATH": "/cache/glm"}) == {
        "GLM53_MK_TILE_CACHE_V3": "/cache/glm/glm53_tile_cache_v3",
        "GLM53_FUSED_EXPERTS_CACHE": "/cache/glm/glm53_fused_experts_cache",
    }
    assert cache_defaults({"TT_CACHE_PATH": "/cache/glm", "GLM53_MK_TILE_CACHE_V3": "/data/v3"}) == {
        "GLM53_FUSED_EXPERTS_CACHE": "/cache/glm/glm53_fused_experts_cache",
    }


def test_initialize_refuses_data_parallel_and_bad_batch():
    """loader.py:38-45: refused before any device / ttnn work."""
    with expect_error(ValueError, "tt_data_parallel must be 1"):
        GLM53StackForCausalLM.initialize_vllm_model(None, None, B, SEQ, tt_data_parallel=2)
    with expect_error(ValueError, "outside"):
        GLM53StackForCausalLM.initialize_vllm_model(None, None, 33, SEQ)
    assert "ttnn" not in sys.modules


def test_allocate_kv_cache_enforces_the_block_size():
    backend = _MockStackBackend(B)
    gen = Glm53Generator(backend, tokenizer=None, max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ)
    with expect_error(ValueError, "block size 32"):
        ad.allocate_kv_cache((NUM_BLOCKS, 1, 32, LATENT_DIM), torch.bfloat16, 45)
    with expect_error(RuntimeError, "allocate_kv_cache must run"):
        ad.warmup_model_prefill(enable_trace=False)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    assert kv is ad.kv_cache and kv.num_blocks == NUM_BLOCKS


def test_serving_flow_prefill_decode_remap_release():
    """The plugin's step sequence end to end: three admissions (one chunked by the mock's 128-token chunks),
    padded decode steps with block-by-block table growth, a chunked prefill with a decode in between its chunks,
    the async read, releases and the condensing remaps absorbed into the slot alias (a 2-cycle through the freed
    slot, a 3-chain, then two admissions into the lowest free generator slots and a 4-cycle over the full batch)."""
    ad, backend, gen, kv = _adapter()
    prompts = [_prompt(100, 5), _prompt(200, 11), _prompt(70, 40)]
    last = [p[-1] for p in prompts]
    # ---- step 1: three fresh prompts, device greedy
    out = ad.prefill_forward(
        _history(prompts),
        page_table=_table([_blocks(i, len(p)) for i, p in enumerate(prompts)], 3),
        kv_cache=kv,
        enable_trace=True,
        prompt_lens=[len(p) for p in prompts],
        start_pos=torch.zeros(3, dtype=torch.int32),
        empty_slots=[0, 1, 2],
        sampling_params=_greedy(3),
    )
    assert isinstance(out, tuple) and out[1] is None
    ids = out[0]
    assert ids.shape == (3, 1) and ids.dtype == torch.int32
    assert ids.reshape(-1).tolist() == [(t + 1) % VOCAB for t in last]
    assert backend.chunks == [
        (0, 0, 100, "last", True),
        (1, 0, 128, "none", False),  # the 200-token prompt: an intermediate chunk without the head ...
        (1, 128, 72, "last", True),  # ... and its last chunk, sampled on device
        (2, 0, 70, "last", True),
    ]
    assert gen.live_slots(kv) == [0, 1, 2]
    assert [len(kv.state[s]) for s in range(B)] == [100, 200, 70, 0]
    # ---- decode steps: rows = slots, padding row 3; the tables grow a block every 64 positions, as vLLM's do
    cur = [int(v) for v in ids.reshape(-1).tolist()]
    pos = [100, 200, 70]
    for step in range(30):
        rows = [_blocks(i, pos[i] + 1) for i in range(3)]
        out = _decode(ad, kv, cur + [0], pos + [-1], rows, read=False)
        assert isinstance(out, DecodeOutput)
        if step % 2:  # the sync path: decode_forward's raw handle straight into process_decode_output_host
            got = ad.process_decode_output_host(out, is_tokens=True)
        else:  # the async path: read_decode_output enqueues the copy, the handle is formatted after the events
            handle, events = ad.read_decode_output(out, async_read=True)
            assert isinstance(handle, PendingTokens) and events == []
            got = ad.process_decode_output_host(handle, is_tokens=True)
        assert got.shape == (B, 1) and got.dtype == torch.int32
        assert got.reshape(-1).tolist() == [(t + 1) % VOCAB for t in cur] + [0]
        cur = got.reshape(-1).tolist()[:3]
        pos = [p + 1 for p in pos]
    assert pos == [130, 230, 100]  # slot 0 crossed its second page boundary (position 128 needed a third block)
    assert [len(kv.state[s]) for s in range(B)] == [130, 230, 100, 0]
    assert backend.decodes == 30 and gen.counters["decode_trace_replays"] == 30
    assert gen.counters["page_rows_unchanged"] > 0  # the unchanged-row fast path saw the trimmed rows
    # ---- a 300-token prompt in two scheduler steps (slot 3): the intermediate chunk is host-routed by the plugin
    long = _prompt(300, 23)
    logits = ad.prefill_forward(
        _history([long[:128]]),
        page_table=_table([_blocks(3, 128)], 1),
        kv_cache=kv,
        prompt_lens=[128],
        start_pos=[0],
        empty_slots=[3],
        sampling_params=None,
    )
    assert isinstance(logits, torch.Tensor) and logits.shape == (1, 1, VOCAB) and logits.dtype == torch.float32
    assert int(logits[0, 0].argmax()) == (long[127] + 1) % VOCAB
    assert backend.chunks[-1] == (3, 0, 128, "last", False)
    # a decode of the other three between the two chunks leaves slot 3 alone
    rows = [_blocks(i, pos[i] + 1) for i in range(3)]
    got = ad.process_decode_output_host(_decode(ad, kv, cur + [0], pos + [-1], rows), is_tokens=True)
    cur, pos = got.reshape(-1).tolist()[:3], [p + 1 for p in pos]
    assert len(kv.state[3]) == 128
    out = ad.prefill_forward(
        _history([long]),  # the whole history: the adapter slices [128, 300)
        page_table=_table([_blocks(3, 300)], 1),
        kv_cache=kv,
        prompt_lens=[300],
        start_pos=[128],
        empty_slots=[3],
        sampling_params=_greedy(1),
    )
    assert out[0].reshape(-1).tolist() == [(long[-1] + 1) % VOCAB]
    assert backend.chunks[-2:] == [(3, 128, 128, "none", False), (3, 256, 44, "last", True)]
    assert kv.state[3] == long and gen.live_slots(kv) == [0, 1, 2, 3]
    cur.append(int(out[0][0, 0]))
    pos.append(300)
    got = ad.process_decode_output_host(
        _decode(ad, kv, cur, pos, [_blocks(i, pos[i] + 1) for i in range(4)]), is_tokens=True
    )
    assert got.reshape(-1).tolist() == [(t + 1) % VOCAB for t in cur]
    cur, pos = got.reshape(-1).tolist(), [p + 1 for p in pos]
    # ---- request 1 finishes: release, then the plugin condenses rows [0, 3, 2] -> remap [0, 3, 2, 1]
    #      (a 2-cycle between plugin slot 3 and the freed slot 1): the alias absorbs it, no state moves
    ad.release_request(1)
    assert backend.releases == [1] and gen.live_slots(kv) == [0, 2, 3]
    state3 = list(kv.state[3])
    tokens = [cur[0], cur[3], cur[2], 0]
    positions = [pos[0], pos[3], pos[2], -1]
    rows = [_blocks(0, pos[0] + 1), _blocks(3, pos[3] + 1), _blocks(2, pos[2] + 1)]
    got = ad.process_decode_output_host(_decode(ad, kv, tokens, positions, rows, remap=[0, 3, 2, 1]), is_tokens=True)
    assert got.reshape(-1).tolist() == [(t + 1) % VOCAB for t in tokens[:3]] + [0]
    assert kv.state[3] == state3 + [tokens[1]]  # plugin row 1 decoded in generator slot 3, where its state is
    assert ad._alias == [0, 3, 2, 1] and gen.live_slots(kv) == [0, 2, 3]
    ad.note_state_slots_moved({3: 1, 1: 3})  # the plugin's notification of the applied gather: a no-op
    cur = [got[0, 0].item(), got[1, 0].item(), got[2, 0].item()]
    pos = [positions[0] + 1, positions[1] + 1, positions[2] + 1]
    # ---- request 0 finishes: rows [plugin 1, plugin 2] -> remap [1, 2, 0, 3] (the 3-chain 1 -> 0, 2 -> 1, 0 freed)
    ad.release_request(0)
    assert backend.releases == [1, 0] and gen.live_slots(kv) == [2, 3]
    state3, state2 = list(kv.state[3]), list(kv.state[2])
    tokens = [cur[1], cur[2], 0, 0]
    positions = [pos[1], pos[2], -1, -1]
    rows = [_blocks(3, pos[1] + 1), _blocks(2, pos[2] + 1)]
    got = ad.process_decode_output_host(_decode(ad, kv, tokens, positions, rows, remap=[1, 2, 0, 3]), is_tokens=True)
    assert got.reshape(-1).tolist() == [(t + 1) % VOCAB for t in tokens[:2]] + [0, 0]
    assert kv.state[3] == state3 + [tokens[0]] and kv.state[2] == state2 + [tokens[1]]
    assert ad._alias == [3, 2, 0, 1] and gen.live_slots(kv) == [2, 3]
    cur, pos = [got[0, 0].item(), got[1, 0].item()], [positions[0] + 1, positions[1] + 1]
    # ---- two admissions fill the batch (plugin slots 2, 3 -> the lowest free generator slots 0, 1), then the
    #      plugin's gather is a 4-cycle over the full batch, remap [1, 2, 3, 0]: with every slot live the generator's
    #      remap_slots refuses it ("cyclic slot_remap needs a free scratch slot": the first 4-user served step); the
    #      alias absorbs it and every state decodes in place
    fresh = [_prompt(40, 50), _prompt(30, 60)]
    out = ad.prefill_forward(
        _history(fresh),
        page_table=_table([_blocks(1, 40), _blocks(0, 30)], 2),  # the freed requests' block pools
        kv_cache=kv,
        prompt_lens=[40, 30],
        start_pos=[0, 0],
        empty_slots=[2, 3],
        sampling_params=_greedy(2),
    )
    assert backend.chunks[-2:] == [(0, 0, 40, "last", True), (1, 0, 30, "last", True)]
    assert ad._alias == [3, 2, 0, 1] and gen.live_slots(kv) == [0, 1, 2, 3]
    cur += [int(out[0][0, 0]), int(out[0][1, 0])]
    pos += [40, 30]
    blocks = [_blocks(3, pos[0] + 1), _blocks(2, pos[1] + 1), _blocks(1, pos[2] + 1), _blocks(0, pos[3] + 1)]
    states = {s: list(kv.state[s]) for s in range(B)}
    remap = [1, 2, 3, 0]
    tokens, positions, rows = [cur[r] for r in remap], [pos[r] for r in remap], [blocks[r] for r in remap]
    got = ad.process_decode_output_host(_decode(ad, kv, tokens, positions, rows, remap=remap), is_tokens=True)
    assert got.reshape(-1).tolist() == [(t + 1) % VOCAB for t in tokens]
    assert ad._alias == [2, 0, 1, 3] and gen.live_slots(kv) == [0, 1, 2, 3]
    for r, g in zip(remap, [2, 0, 1, 3]):
        assert kv.state[g] == states[g] + [cur[r]]
    # ---- teardown
    ad.release_persistent_capture()
    assert backend.released == backend.traces and ad.tt_supported_decode_batch_sizes == ()


def test_admission_takes_the_lowest_free_generator_slot():
    """A first chunk lands in the lowest free generator slot even when its plugin slot is aliased higher: the alias
    entries of the two free plugin slots swap (invisible to the plugin); a continuation keeps its slot."""
    ad, backend, gen, kv = _adapter()
    prompts = [_prompt(20, 3), _prompt(20, 7)]
    ad.prefill_forward(
        _history(prompts),
        page_table=_table([_blocks(i, 20) for i in range(2)], 2),
        kv_cache=kv,
        prompt_lens=[20, 20],
        start_pos=[0, 0],
        empty_slots=[0, 1],
        sampling_params=_greedy(2),
    )
    assert gen.live_slots(kv) == [0, 1] and ad._alias == [0, 1, 2, 3]
    ad._alias = [0, 1, 3, 2]  # a legal alias after gathers: the free plugin slots 2, 3 hold generator slots 3, 2
    long = _prompt(200, 9)
    ad.prefill_forward(
        _history([long[:128]]),
        page_table=_table([_blocks(2, 128)], 1),
        kv_cache=kv,
        prompt_lens=[128],
        start_pos=[0],
        empty_slots=[2],
        sampling_params=None,
    )
    assert backend.chunks[-1] == (2, 0, 128, "last", False)  # generator slot 2, the lowest free one
    assert ad._alias == [0, 1, 2, 3] and gen.live_slots(kv) == [0, 1, 2]
    ad.prefill_forward(  # the continuation stays in generator slot 2
        _history([long]),
        page_table=_table([_blocks(2, 200)], 1),
        kv_cache=kv,
        prompt_lens=[200],
        start_pos=[128],
        empty_slots=[2],
        sampling_params=_greedy(1),
    )
    assert backend.chunks[-1] == (2, 128, 72, "last", True) and kv.state[2] == long
    ad.release_request(2)
    assert backend.releases == [2] and gen.live_slots(kv) == [0, 1]


def test_host_sampled_decode_route():
    """Without ``sampling_params`` the plugin samples on the host from ``(logits [B_pad, 1, V], None)`` (read back even
    though DP=1 submits ``read_from_device=False``) and feeds its token back on the next step."""
    ad, backend, gen, kv = _adapter()
    p = _prompt(50, 3)
    out = ad.prefill_forward(
        _history([p]),
        page_table=_table([_blocks(0, 50)], 1),
        kv_cache=kv,
        prompt_lens=[50],
        start_pos=[0],
        empty_slots=[0],
        sampling_params=_greedy(1),
    )
    tok = int(out[0][0, 0])
    out = ad.decode_forward(
        torch.tensor([[tok], [0], [0], [0]], dtype=torch.int32),
        torch.tensor([50, -1, -1, -1], dtype=torch.int32),
        page_table=_table([_blocks(0, 51)], B),
        kv_cache=kv,
        enable_trace=True,
        read_from_device=False,
        sampling_params=None,
        reload_inputs=True,
    )
    assert isinstance(out, tuple) and out[1] is None
    logits = out[0]
    assert logits.shape == (B, 1, VOCAB) and logits.dtype == torch.float32
    assert int(logits[0, 0].argmax()) == (tok + 1) % VOCAB
    assert ad.process_decode_output_host(out, is_tokens=False) is out  # a host output passes through
    passed, events = ad.read_decode_output(out, async_read=True)
    assert passed is out and events == []
    host_pick = (tok + 7) % VOCAB  # the host sampler chose another token: the next step must consume it
    got = ad.process_decode_output_host(
        _decode(ad, kv, [host_pick, 0, 0, 0], [51, -1, -1, -1], [_blocks(0, 52)]), is_tokens=True
    )
    assert got.reshape(-1).tolist() == [(host_pick + 1) % VOCAB, 0, 0, 0]
    assert kv.state[0] == p + [tok, host_pick]
    assert gen.counters["logits_readback"] == 1 and gen.counters["token_refresh"] >= 1


def test_refusals(monkeypatch):
    """Undeclared routes fail loudly: sampled rows on the device route, selective readback, speculative kwargs, the
    legacy reload keyword, a resident-input chain, multimodal rows."""
    monkeypatch.setattr(gvs, "DEVICE_TOP_K", 1)  # the greedy-only construction (GLM53_STACK_DEVICE_SAMPLING=0)
    monkeypatch.setattr(gvs, "ASYNC_DECODE", False)  # (it follows the device sampler)
    ad, backend, gen, kv = _adapter()
    p = _prompt(10, 1)
    sampled = SimpleNamespace(temperature=[0.8], top_k=[50], top_p=[0.9], seed=[None])
    with expect_error(ValueError, "sampled"):
        ad.prefill_forward(
            _history([p]),
            page_table=_table([_blocks(0, 10)], 1),
            kv_cache=kv,
            prompt_lens=[10],
            start_pos=[0],
            empty_slots=[0],
            sampling_params=sampled,
        )
    with expect_error(NotImplementedError, "multimodal"):
        ad.prefill_forward(
            _history([p]),
            page_table=_table([_blocks(0, 10)], 1),
            kv_cache=kv,
            prompt_lens=[10],
            start_pos=[0],
            empty_slots=[0],
            pixel_values=[None],
        )
    out = ad.prefill_forward(
        _history([p]),
        page_table=_table([_blocks(0, 10)], 1),
        kv_cache=kv,
        prompt_lens=[10],
        start_pos=[0],
        empty_slots=[0],
        sampling_params=_greedy(1),
    )
    tok = int(out[0][0, 0])
    kw = dict(page_table=_table([_blocks(0, 11)], B), kv_cache=kv, enable_trace=True, read_from_device=False)
    tokens, positions = torch.tensor([[tok], [0], [0], [0]], dtype=torch.int32), torch.tensor([10, -1, -1, -1])
    with expect_error(NotImplementedError, "speculative"):
        ad.decode_forward(tokens, positions, sampling_params=_greedy(B), spec_mode="verify", num_valid_drafts=[1], **kw)
    with expect_error(TypeError, "reset_batch"):
        ad.decode_forward(tokens, positions, sampling_params=_greedy(B), reset_batch=True, **kw)
    with expect_error(ValueError, "reload_inputs=False"):
        ad.decode_forward(tokens, positions, sampling_params=_greedy(B), reload_inputs=False, **kw)
    with expect_error(ValueError, "permutation"):
        ad.decode_forward(tokens, positions, sampling_params=_greedy(B), slot_remap=torch.tensor([0, 0, 2, 3]), **kw)
    with expect_error(ValueError, "full-width"):  # the plugin's gather names every slot
        ad.decode_forward(tokens, positions, sampling_params=_greedy(B), slot_remap=torch.tensor([1, 0]), **kw)
    assert ad._alias == [0, 1, 2, 3]  # a refused gather leaves the alias alone
    # the alias and the plugin's ownership map must agree: a fresh request into a live generator slot, a continuation
    # into an idle one, are refused at the boundary
    p2 = _prompt(100, 2)
    with expect_error(RuntimeError, "still holds a live request"):
        ad.prefill_forward(_history([p2]), page_table=_table([_blocks(1, 100)], 1), kv_cache=kv, prompt_lens=[100],
                           start_pos=[0], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    with expect_error(RuntimeError, "holds no live request"):
        ad.prefill_forward(_history([p2]), page_table=_table([_blocks(1, 100)], 1), kv_cache=kv, prompt_lens=[100],
                           start_pos=[64], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    with expect_error(ValueError, "sampled"):
        ad.decode_forward(
            tokens,
            positions,
            sampling_params=SimpleNamespace(temperature=[0.5] * B, top_k=[0] * B, top_p=[1.0] * B, seed=[None] * B),
            **kw,
        )
    out = ad.decode_forward(tokens, positions, sampling_params=_greedy(B), **kw)
    with expect_error(NotImplementedError, "selective"):
        ad.read_decode_output(out, async_read=True, sample_rows=[0])
    with expect_error(NotImplementedError, "compact"):
        ad.process_decode_output_host(out, is_tokens=True, sample_rows=[0])
    with expect_error(TypeError, "expects a DecodeOutput"):
        ad.read_decode_output(object(), async_read=True)
    assert ad.process_decode_output_host(out, is_tokens=True).reshape(-1).tolist() == [(tok + 1) % VOCAB, 0, 0, 0]
    with expect_error(ValueError, "outside"):  # outside the slot range: a contract break, refused
        ad.release_request(7)
    assert backend.releases == []


def test_fabric_capability_uses_set_fabric_config_keywords(monkeypatch):
    """With ttnn present the capability carries ``config`` from ``stack_model.serving_fabric_config`` and the
    ``reliability_mode`` / ``router_config`` of ``tt/mesh.py::mesh_device_params`` (stubbed: both import ttnn)."""
    stack = types.ModuleType("models.autoports.zai_org_glm_5_3_flash.tt.stack_model")
    stack.serving_fabric_config = lambda: {"config": "FABRIC_1D", "router_config": "default-router"}
    mesh = types.ModuleType("models.demos.glm53_flash.tt.mesh")
    seen = []

    def mesh_device_params(rows, cols, **overrides):
        seen.append((rows, cols))
        return {"fabric_config": "TORUS", "reliability_mode": "RELAXED", "fabric_router_config": "max-payload"}

    mesh.mesh_device_params = mesh_device_params
    monkeypatch.setitem(sys.modules, "ttnn", types.ModuleType("ttnn"))
    monkeypatch.setitem(sys.modules, "models.autoports.zai_org_glm_5_3_flash.tt.stack_model", stack)
    monkeypatch.setitem(sys.modules, "models.demos.glm53_flash.tt.mesh", mesh)
    monkeypatch.setenv("GLM53_MESH_SHAPE", "8,4")
    assert gvs._fabric_capability() == {
        "config": "FABRIC_1D",
        "reliability_mode": "RELAXED",
        "router_config": "max-payload",
    }
    assert seen == [(8, 4)]


def test_zz_no_ttnn_was_imported_by_the_suite():
    """Runs last (file order): every adapter path the mock exercised stayed off ttnn."""
    assert "ttnn" not in sys.modules


def test_seeded_chunked_prefill(monkeypatch):
    monkeypatch.setattr(gvs, "DEVICE_TOP_K", 10)
    ad, backend, gen, kv = _adapter()
    prompt = _prompt(160, 1)
    ad.prefill_forward(
        _history([prompt[:128]]),
        page_table=_table([_blocks(0, 128)], 1),
        kv_cache=kv,
        prompt_lens=[128],
        empty_slots=[0],
    )

    prefill_chunk = backend.prefill_chunk

    def check_seed(*args, **kwargs):
        assert kwargs["chunk_start"] == 128 and kwargs["sample"].seed == 5
        assert int(kwargs["io"].seeds.t[kwargs["slot"]]) == 5
        return prefill_chunk(*args, **kwargs)

    monkeypatch.setattr(backend, "prefill_chunk", check_seed)
    sampled = SimpleNamespace(temperature=[0.8], top_k=[5], top_p=[0.95], seed=[5])
    out, _ = ad.prefill_forward(
        _history([prompt]),
        page_table=_table([_blocks(0, len(prompt))], 1),
        kv_cache=kv,
        prompt_lens=[len(prompt)],
        start_pos=[128],
        empty_slots=[0],
        sampling_params=sampled,
    )
    assert out.item() == (prompt[-1] + 1) % VOCAB

    seed_writes = gen.counters["seed_writes"]
    rows = _greedy(B)
    for field in ("temperature", "top_k", "top_p", "seed"):
        getattr(rows, field)[0] = getattr(sampled, field)[0]
    ad.decode_forward(
        torch.tensor([[out.item()]] + [[0]] * (B - 1), dtype=torch.int32),
        torch.tensor([len(prompt)] + [-1] * (B - 1), dtype=torch.int32),
        page_table=_table([_blocks(0, len(prompt) + 1)], B),
        kv_cache=kv,
        sampling_params=rows,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=True,
        reset_sampling_state=True,
    )
    assert gen.counters["seed_writes"] == seed_writes


def test_sampled_rows_take_the_device_route(monkeypatch):
    """With the device sampler (the default construction) a sampled row -- temperature 1.0 / top-p 0.95 and no top-k,
    GLM's generation config -- is passed to the generator on the device route instead of refused. A decode layout
    change (the plugin's reset_sampling_state) re-seeds only a request not seeded yet: a continuing seeded request
    keeps its RNG stream, so its draws do not depend on when other requests join."""
    ad, backend, gen, kv = _adapter()
    p = _prompt(10, 1)
    sampled = SimpleNamespace(temperature=[1.0], top_k=[0], top_p=[0.95], seed=[5])
    out = ad.prefill_forward(
        _history([p]),
        page_table=_table([_blocks(0, 10)], 1),
        kv_cache=kv,
        prompt_lens=[10],
        start_pos=[0],
        empty_slots=[0],
        sampling_params=sampled,
    )
    assert isinstance(out, tuple) and out[0].shape == (1, 1)
    assert gen.live_slots(kv) == [0]
    w0 = gen.counters["seed_writes"]
    assert w0 >= 1 and gen._binding(kv).slots[0].rng_seed == (5,)  # seeded at its prefill
    rows = SimpleNamespace(temperature=[1.0] * B, top_k=[0] * B, top_p=[0.95] * B, seed=[5] + [None] * (B - 1))
    for step in range(2):  # two layout changes: the continuing request is not re-seeded
        ad.decode_forward(torch.tensor([int(out[0][0, 0])] + [0] * (B - 1), dtype=torch.int32).reshape(B, 1),
                          torch.tensor([10 + step] + [-1] * (B - 1), dtype=torch.int32),
                          page_table=_table([_blocks(0, 12)], B), kv_cache=kv, sampling_params=rows,
                          reload_inputs=True, reload_page_table=False, reload_sampling_params=True,
                          reset_sampling_state=True)  # fmt: skip
    assert gen.counters["seed_writes"] == w0
    gen._binding(kv).slots[0].rng_seed = None  # (a request whose seeding was never recorded: seeded at the reset)
    ad.decode_forward(torch.tensor([0] * B, dtype=torch.int32).reshape(B, 1),
                      torch.tensor([12] + [-1] * (B - 1), dtype=torch.int32), page_table=_table([_blocks(0, 13)], B),
                      kv_cache=kv, sampling_params=rows, reload_inputs=True, reload_page_table=False,
                      reload_sampling_params=True, reset_sampling_state=True)  # fmt: skip
    assert gen.counters["seed_writes"] == w0 + 1 and gen._binding(kv).slots[0].rng_seed == (5,)

    # GLM53_DEVICE_GRAMMAR (vllm-tt-plugin DEVICE_GRAMMAR_CONTRACT.md): a structured row's step is held at
    # decode_forward(defer_device_sampling=True) -- nothing reaches the backend -- and sample_deferred_decode runs it with
    # the row's grammar mask in the sampling head, cleared after the step; the next ordinary step is unconstrained
    ad.enable_device_grammar()  # GLM53_DEVICE_GRAMMAR off: left disabled, the plugin keeps host sampling
    assert ad.device_grammar_enabled is False
    # the mask pages' layout (StackBackend.set_token_mask): chip r's page i = bitmask word 152 r + i at TP32 (W 4,864),
    # one column per head row; the TP padding of the vocabulary (words 4,840..4,863) disallowed
    from models.autoports.zai_org_glm_5_3_flash.tt.sampling import mask_pages_host

    words = torch.arange(4840, dtype=torch.int64)  # word i = i: where each word lands is visible
    pages, flags = mask_pages_host({3: words}, 32, 4864)
    assert tuple(pages.shape) == (32 * 152, 32) and flags[0].tolist() == [0, 0, 0, 1] + [0] * 28
    assert int(pages[152 * 5 + 2, 3]) == 152 * 5 + 2 and int(pages[152 * 31 + 7, 3]) == 152 * 31 + 7
    assert int(pages[152 * 31 + 151, 3]) == 0 and int(pages[:, 0].abs().sum()) == 0
    with expect_error(ValueError, "outside"):
        mask_pages_host({32: words}, 32, 4864)
    monkeypatch.setattr(gvs, "DEVICE_GRAMMAR", True)
    ad, backend, gen, kv = _adapter()
    p = _prompt(10, 1)
    out = ad.prefill_forward(_history([p]), page_table=_table([_blocks(0, 10)], 1), kv_cache=kv, prompt_lens=[10],
                             start_pos=[0], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    tok = int(out[0][0, 0])
    kw = dict(page_table=_table([_blocks(0, 14)], B), kv_cache=kv, enable_trace=True, read_from_device=False,
              reload_inputs=True)  # fmt: skip
    toks, pos = torch.tensor([[tok], [0], [0], [0]], dtype=torch.int32), torch.tensor([10, -1, -1, -1])
    with expect_error(RuntimeError, "enable_device_grammar"):
        ad.decode_forward(toks, pos, defer_device_sampling=True, **kw)
    ad.enable_device_grammar()
    assert ad.device_grammar_enabled is True
    decodes = backend.decodes
    held = ad.decode_forward(toks, pos, defer_device_sampling=True, **kw)
    assert backend.decodes == decodes and backend.mask_calls == []  # held: nothing ran
    with expect_error(RuntimeError, "pending"):
        ad.decode_forward(toks, pos, sampling_params=_greedy(B), **kw)
    with expect_error(RuntimeError, "second deferred"):
        ad.decode_forward(toks, pos, defer_device_sampling=True, **kw)
    with expect_error(RuntimeError, "release_request while a deferred decode is pending"):
        ad.release_request(0)
    with expect_error(RuntimeError, "propose_draft_tokens while a deferred decode is pending"):
        ad.propose_draft_tokens(1, torch.zeros(B, 2, dtype=torch.int32), torch.full((B, 2), -1), torch.ones(B))
    assert gen.live_slots(kv) == [0] and backend.decodes == decodes  # (refused: nothing released, nothing ran)
    allowed = (tok + 5) % VOCAB  # the grammar forbids the model's pick (tok + 1)
    bm = torch.full((B, -(-VOCAB // 32)), -1, dtype=torch.int32)  # all -1: an unconstrained row
    bm[0] = 0
    bm[0, allowed // 32] = 1 << (allowed % 32)
    ids = ad.process_decode_output_host(
        ad.sample_deferred_decode(held, sampling_params=_greedy(B), grammar_bitmask=bm), is_tokens=True
    )
    assert ids.reshape(-1).tolist() == [allowed, 0, 0, 0]
    assert backend.decodes == decodes + 1 and backend.mask_calls == [("set", [0]), ("clear",)]
    nxt = ad.process_decode_output_host(_decode(ad, kv, [allowed, 0, 0, 0], [11, -1, -1, -1], [_blocks(0, 14)]),
                                        is_tokens=True)  # fmt: skip
    assert nxt.reshape(-1).tolist()[0] == (allowed + 1) % VOCAB  # unconstrained again
    assert kv.state[0] == p + [tok, allowed]
    # a resident chain step (reload_inputs=False: the decode layout did not change) is held and masked the same way
    allowed2 = (allowed + 9) % VOCAB
    held = ad.decode_forward(torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32),
                             page_table=None, kv_cache=kv, enable_trace=True, read_from_device=False,
                             reload_inputs=False, defer_device_sampling=True)  # fmt: skip
    bm2 = torch.full((B, -(-VOCAB // 32)), -1, dtype=torch.int32)
    bm2[0] = 0
    bm2[0, allowed2 // 32] = 1 << (allowed2 % 32)
    ids = ad.process_decode_output_host(
        ad.sample_deferred_decode(held, sampling_params=_greedy(B), grammar_bitmask=bm2), is_tokens=True
    )
    assert ids.reshape(-1).tolist()[0] == allowed2
    assert backend.mask_calls[-2:] == [("set", [0]), ("clear",)]
    assert kv.state[0] == p + [tok, allowed, (allowed + 1) % VOCAB]
    # a constrained row that allows no token is refused, and the adapter stays failed (the plugin poisons the runner)
    held = ad.decode_forward(torch.tensor([[allowed2], [0], [0], [0]], dtype=torch.int32),
                             torch.tensor([13, -1, -1, -1]), defer_device_sampling=True, **kw)  # fmt: skip
    bm[0] = 0
    with expect_error(ValueError, "allows no token"):
        ad.sample_deferred_decode(held, sampling_params=_greedy(B), grammar_bitmask=bm)
    with expect_error(RuntimeError, "failed earlier"):
        ad.decode_forward(toks, pos, defer_device_sampling=True, **kw)
    with expect_error(RuntimeError, "failed earlier"):  # every later call, not only the deferred route
        ad.decode_forward(toks, pos, sampling_params=_greedy(B), **kw)
    with expect_error(RuntimeError, "failed earlier"):
        ad.prefill_forward(_history([p]), page_table=_table([_blocks(1, 10)], 1), kv_cache=kv, prompt_lens=[10],
                           start_pos=[0], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip

    # the rows' mapping: two live requests under a 2-cycle remap (plugin row 0 -> generator slot 1): each plugin row's
    # mask constrains its own request, on the held reload step and on the resident chain step after it (whose live
    # slots, sorted [0, 1], differ from the plugin's row order [1, 0])
    def bit(x):  # (bit x % 32 of an int32 word)
        return (1 << (x % 32)) - (1 << 32 if x % 32 == 31 else 0)

    ad, backend, gen, kv = _adapter()
    ad.enable_device_grammar()
    pa, pb = _prompt(10, 1), _prompt(20, 30)
    out = ad.prefill_forward(_history([pa, pb]), page_table=_table([_blocks(0, 10), _blocks(1, 20)], 2), kv_cache=kv,
                             prompt_lens=[10, 20], start_pos=[0, 0], empty_slots=[0, 1], sampling_params=_greedy(2))  # fmt: skip
    ta, tb = int(out[0][0, 0]), int(out[0][1, 0])
    held = ad.decode_forward(torch.tensor([[tb], [ta], [0], [0]], dtype=torch.int32), torch.tensor([20, 10, -1, -1]),
                             page_table=_table([_blocks(1, 22), _blocks(0, 12)], B), kv_cache=kv, enable_trace=True,
                             read_from_device=False, slot_remap=torch.tensor([1, 0, 2, 3], dtype=torch.int32),
                             reload_inputs=True, reload_page_table=False, reload_sampling_params=True,
                             reset_sampling_state=True, defer_device_sampling=True)  # fmt: skip
    xa, xb = (ta + 7) % VOCAB, (tb + 11) % VOCAB  # what each request's grammar allows
    bm = torch.full((B, -(-VOCAB // 32)), -1, dtype=torch.int32)
    bm[0], bm[1] = 0, 0
    bm[0, xb // 32], bm[1, xa // 32] = bit(xb), bit(xa)  # plugin row 0 = request b, row 1 = request a
    ids = ad.process_decode_output_host(
        ad.sample_deferred_decode(held, sampling_params=_greedy(B), grammar_bitmask=bm), is_tokens=True
    )
    assert ids.reshape(-1).tolist()[:2] == [xb, xa] and ad._alias[:2] == [1, 0]
    assert kv.state[1] == pb + [tb] and kv.state[0] == pa + [ta]
    ya, yb = (xa + 3) % VOCAB, (xb + 5) % VOCAB
    held = ad.decode_forward(torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32),
                             page_table=None, kv_cache=kv, enable_trace=True, read_from_device=False,
                             reload_inputs=False, defer_device_sampling=True)  # fmt: skip
    bm = torch.full((B, -(-VOCAB // 32)), -1, dtype=torch.int32)
    bm[0], bm[1] = 0, 0
    bm[0, yb // 32], bm[1, ya // 32] = bit(yb), bit(ya)
    ids = ad.process_decode_output_host(
        ad.sample_deferred_decode(held, sampling_params=_greedy(B), grammar_bitmask=bm), is_tokens=True
    )
    assert ids.reshape(-1).tolist()[:2] == [yb, ya]
    assert backend.mask_calls == [("set", [0, 1]), ("clear",), ("set", [0, 1]), ("clear",)]
    # a bitmask of another width (or dtype) than ceil(V / 32) int32 words is refused, not cut or zero-filled
    held = ad.decode_forward(torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1, dtype=torch.int32),
                             page_table=None, kv_cache=kv, enable_trace=True, read_from_device=False,
                             reload_inputs=False, defer_device_sampling=True)  # fmt: skip
    with expect_error(ValueError, "int32"):
        ad.sample_deferred_decode(
            held, sampling_params=_greedy(B), grammar_bitmask=torch.zeros(B, 3, dtype=torch.int32)
        )


def test_device_top_k_follows_the_head_gather(monkeypatch):
    """The bound is the largest top-K the TP head's candidate gather carries (K x 6 fields per chip in 2,048 columns):
    10 on the 32-chip 8x4, 32 on an 8-chip mesh; 1 (greedy only) with GLM53_STACK_DEVICE_SAMPLING=0."""
    monkeypatch.setenv("GLM53_MESH_SHAPE", "8,4")
    assert gvs._device_top_k() == 10
    monkeypatch.setenv("GLM53_MESH_SHAPE", "2,4")
    assert gvs._device_top_k() == 32
    monkeypatch.setenv("GLM53_STACK_DEVICE_SAMPLING", "0")
    assert gvs._device_top_k() == 1


def test_resident_chain_decode_follows_the_reload_steps():
    """The async contract: after a reload step, steady chain steps (reload_inputs=False: nothing staged from the host)
    continue every live slot from its device-resident token, the rows come back in the plugin's order through the slot
    alias, and a page-table-only refresh lets a slot cross a block boundary; a chain step that carries a remap is
    refused."""
    assert gvs.ASYNC_DECODE and GLM53StackForCausalLM.model_capabilities["supports_async_decode"] is True
    ad, backend, gen, kv = _adapter()
    prompts = [_prompt(60, 3), _prompt(62, 9)]
    out = ad.prefill_forward(
        _history(prompts),
        page_table=_table([_blocks(i, len(p)) for i, p in enumerate(prompts)], 2),
        kv_cache=kv,
        prompt_lens=[len(p) for p in prompts],
        start_pos=[0, 0],
        empty_slots=[0, 1],
        sampling_params=_greedy(2),
    )
    cur, pos = [int(v) for v in out[0].reshape(-1).tolist()], [60, 62]
    # the reload step with a 2-cycle gather (plugin rows [1, 0]: the alias absorbs it)
    remap = [1, 0, 2, 3]
    rows = [_blocks(1, pos[1] + 1), _blocks(0, pos[0] + 1)]
    got = ad.process_decode_output_host(
        _decode(ad, kv, [cur[1], cur[0], 0, 0], [pos[1], pos[0], -1, -1], rows, remap=remap), is_tokens=True
    )
    assert got.reshape(-1).tolist()[:2] == [(cur[1] + 1) % VOCAB, (cur[0] + 1) % VOCAB]
    nxt = got.reshape(-1).tolist()[:2]  # plugin row order: [request 1, request 0]
    pos = [pos[0] + 1, pos[1] + 1]

    def chain(page_rows=None):
        kw = dict(
            page_table=None if page_rows is None else _table(page_rows, B),
            kv_cache=kv,
            enable_trace=True,
            read_from_device=False,
            sampling_params=_greedy(B),
            slot_remap=None,
            reload_inputs=False,
            reload_page_table=page_rows is not None,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )
        h = ad.decode_forward(torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1), **kw)
        assert isinstance(h, DecodeOutput) and h.rows == ad._alias[:B]
        return ad.process_decode_output_host(h, is_tokens=True).reshape(-1).tolist()[:2]

    for _ in range(3):  # positions 61..63 / 63..65: request 1 crosses 64 -> its next block arrives by a page refresh
        if pos[1] + 1 > 64:
            res = chain([_blocks(1, pos[1] + 1), _blocks(0, pos[0] + 1)])
        else:
            res = chain()
        assert res == [(t + 1) % VOCAB for t in nxt]
        nxt, pos = res, [pos[0] + 1, pos[1] + 1]
    for row in range(2):  # plugin row r decoded in generator slot alias[r]: its last input = its token before
        assert kv.state[ad._alias[row]][-1] == (nxt[row] - 1) % VOCAB
    # a request mid-prefill (first chunk of a 300-token prompt in plugin slot 2: its generator slot is active) stays out
    # of the chain until a reload step adds it (the served 32 K x 4 crash: the chain decoded it past its page rows)
    long = _prompt(300, 23)
    ad.prefill_forward(
        _history([long[:128]]),
        page_table=_table([_blocks(2, 128)], 1),
        kv_cache=kv,
        prompt_lens=[128],
        start_pos=[0],
        empty_slots=[2],
        sampling_params=None,
    )
    g2 = ad._alias[2]
    assert len(kv.state[g2]) == 128 and g2 not in ad._chain
    res = chain([_blocks(1, pos[1] + 1), _blocks(0, pos[0] + 1)])  # request 0 reaches position 64: its next block
    assert res == [(t + 1) % VOCAB for t in nxt] and len(kv.state[g2]) == 128
    with expect_error(ValueError, "resident chain step"):
        ad.decode_forward(
            torch.zeros(B, 1, dtype=torch.int32),
            torch.full((B,), -1),
            page_table=None,
            kv_cache=kv,
            sampling_params=_greedy(B),
            slot_remap=torch.tensor(remap),
            reload_inputs=False,
        )


# ------------------------------------------------------------------------------------------ the prefix cache
class _MockPrefixBackend(_MockStackBackend):
    """+ the prefix cache's device side: a snapshot pool of ``snapshot_entries`` virtual slots (max_batch + k) read /
    written inside the prefill "trace" (``prefill_state_io``: state_src before the chunk, state_snap after it), the
    sequence-sharded pool's owner-aware blocks (``dsa_shard_owners`` -> the generator's OwnerBlockMap) and page
    contents: every chunk / decode step writes its tokens into the physical pages of its row and first asserts that the
    pages of its context hold exactly the tokens its state consumed (a wrong shared page, an attach from the wrong
    entry or a block evicted under a hit shows)."""

    snapshot_entries = 3
    prefill_state_io = True
    C = 4

    def __init__(self, max_batch: int):
        super().__init__(max_batch)
        self.state_io: list = []  # (slot, chunk_start, state_src, state_snap) of every chunk

    def dsa_shard_owners(self, kv):
        return (self.C, OwnerBlockMap.local_blocks_for(self.C, kv.num_blocks, self.max_batch, 2), 2)

    @staticmethod
    def _page_check(kv, slot: int, n: int):
        row, pages = kv.page_table_host[slot], kv.__dict__.setdefault("pages", {})
        got = [pages.get((int(row[p // BLOCK_SIZE]), p % BLOCK_SIZE)) for p in range(n)]
        assert got == kv.state[slot][:n], f"slot {slot}: its pages do not hold the {n} tokens of its state"

    @staticmethod
    def _page_write(kv, slot: int, start: int, toks):
        row, pages = kv.page_table_host[slot], kv.__dict__.setdefault("pages", {})
        for k, t in enumerate(toks):
            pages[(int(row[(start + k) // BLOCK_SIZE]), (start + k) % BLOCK_SIZE)] = int(t)

    def prefill_chunk(self, tokens, *, kv_cache, slot, chunk_start, n_valid, logits_rows, sample=None, io=None,
                      state_src=None, state_snap=None, **kw):  # fmt: skip
        self.state_io.append((slot, chunk_start, state_src, state_snap))
        if state_src is not None:  # a fresh request attaching at chunk_start: the entry's state starts the chunk
            assert chunk_start > 0
            kv_cache.state[slot] = list(kv_cache.state[self.max_batch + state_src])
        if chunk_start:
            self._page_check(kv_cache, slot, chunk_start)
        out = super().prefill_chunk(tokens, kv_cache=kv_cache, slot=slot, chunk_start=chunk_start, n_valid=n_valid,
                                    logits_rows=logits_rows, sample=sample, io=io)  # fmt: skip
        self._page_write(kv_cache, slot, chunk_start, tokens[:n_valid].tolist())
        if state_snap is not None:
            kv_cache.state[self.max_batch + state_snap] = list(kv_cache.state[slot])
        return out

    def decode(self, io, kv, width):
        for s in range(self.max_batch):
            p = int(io.cur_pos.t[s])
            if p >= 0:
                self._page_check(kv, s, p)
                self._page_write(kv, s, p, [int(io.tokens.t[s])])
        super().decode(io, kv, width)


class _MockPrefix1Backend(_MockPrefixBackend):
    snapshot_entries = 1


class _MockPrefixCutBackend(_MockPrefixBackend):
    """+ the TP prefill's in-replay cut state (GLM53_PF_KDA_SNAPSHOT: ``kda_checkpoint_in_replay``): the chunk that
    carries the cut ``snap_at`` with ``cut_snap`` hands that entry the slot's state AT the cut -- the tokens it consumed
    through snap_at -- in the same replay. ``cut_wrong`` (the negative control): the chunk's END state instead, what a
    snapshot_after on the whole last pass would hold"""

    kda_checkpoint_in_replay = True
    cut_wrong = False

    def __init__(self, max_batch: int):
        super().__init__(max_batch)
        self.cuts: list = []  # (slot, chunk_start, n_valid, snap_at, cut_snap) of every chunk that wrote a cut snapshot

    def prefill_chunk(self, tokens, *, kv_cache, slot, chunk_start, n_valid, logits_rows, sample=None, io=None,
                      snap_at=None, cut_snap=None, **kw):  # fmt: skip
        out = super().prefill_chunk(tokens, kv_cache=kv_cache, slot=slot, chunk_start=chunk_start, n_valid=n_valid,
                                    logits_rows=logits_rows, sample=sample, io=io, **kw)  # fmt: skip
        if cut_snap is not None:
            assert snap_at is not None and chunk_start < snap_at <= chunk_start + n_valid, (snap_at, chunk_start)
            self.cuts.append((slot, chunk_start, n_valid, snap_at, cut_snap))
            st = kv_cache.state[slot]
            kv_cache.state[self.max_batch + cut_snap] = list(st if self.cut_wrong else st[:snap_at])
        return out


def _prefix_adapter(monkeypatch, backend_cls=None):
    """the adapter under GLM53_STACK_PREFIX=1 (read at import: the module flag) on the prefix-capable mock"""
    monkeypatch.setattr(gvs, "PREFIX_CACHE", True)
    backend = (backend_cls or _MockPrefixBackend)(B)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.prefix is not None and gen.shared_pages and gen.dsa_shard_map(kv) is not None
    assert ad.prefix.grid == 128 and ad.prefix.store.device_entries == backend.snapshot_entries
    return ad, backend, gen, kv


def _prefill_steps(ad, kv, prompt: list, row: list, slot: int, ends: list):
    """one prompt through the engine steps that end at ``ends`` (the plugin's chunked prefill: intermediate chunks
    host-routed, the last sampled on device) -> the first token"""
    start = 0
    for end in ends:
        last = end == len(prompt)
        out = ad.prefill_forward(_history([prompt[:end]]), page_table=_table([row[: -(-end // BLOCK_SIZE)]], 1),
                                 kv_cache=kv, prompt_lens=[end], start_pos=[start], empty_slots=[slot],
                                 sampling_params=_greedy(1) if last else None)  # fmt: skip
        start = end
    return int(out[0][0, 0])


def test_prefix_cache_snapshot_confirm_attach_release(monkeypatch):
    """GLM53_STACK_PREFIX: prompt A (a 256-token document + its question) in three engine steps snapshots its state at
    the on-grid chunk ends 128 / 256 (inside the prefill: snapshot_after); after A finished, the scheduler's
    confirmation answers B's proposed hits (B = the document + another question) with the longest resident snapshot
    and holds nothing (pure: the plugin's contract); B's prefill at start 256 in a free plugin slot is admitted as a NEW
    request (the lowest free generator slot), attaches the entry (prefix_attach) on A's cached blocks and prefills only
    its suffix, the call's hold released when it returns; B and the cold B decode alike; B's release detaches; an
    identical resend of A attaches too."""
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    pc = ad.prefix
    doc = _prompt(256, 5)
    a, b = doc + _prompt(40, 50), doc + _prompt(30, 20)
    row_a = _blocks(0, len(a))
    first_a = _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])
    assert backend.state_io == [(0, 0, None, 0), (0, 128, None, 1), (0, 256, None, None)]
    assert pc.stats["snapshots"] == 2 and sorted(e.n_tokens for e in pc.store.entries.values()) == [128, 256]
    key256 = pc.store.key(a, 256)
    e256 = pc.store.entries[key256]
    assert e256.device_entry == 1 and list(e256.pages) == row_a[:4] and kv.state[B + 1] == doc
    ad.release_request(0)  # A finished: its blocks stay mapped (cached), its snapshots stay registered
    assert gen.live_slots(kv) == [] and pc.store.attached == {}
    # ---- the scheduler's confirmation of vLLM's proposed hits for B
    assert ad.confirm_prefix_cache_hit(b, [], 255) == 128  # below 256: the 128 snapshot
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256  # the same prompt confirmed again
    assert e256.readers == 0 and pc.store.entries[pc.store.key(a, 128)].readers == 0  # pure: nothing held
    assert ad.confirm_prefix_cache_hit(b, [], 0) == 0 and ad.confirm_prefix_cache_hit(b, [], 64) == 0
    assert ad.confirm_prefix_cache_hit(b, [("img", 3, 4, "image")], 256) == 0  # an image item at 3 salts every key
    assert ad.confirm_prefix_cache_hit(_prompt(300, 33), [], 256) == 0  # another prefix
    # ---- B: admitted at 256 in plugin slot 2 (vLLM's cached blocks first in its row) -> generator slot 0
    row_b = row_a[:4] + _blocks(1, len(b))[4:]
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    gb = ad._alias[2]
    assert gb == 0 and ad._alias == [2, 1, 0, 3]  # the lowest free generator slot, as a first chunk takes
    assert backend.state_io[-1] == (gb, 256, 1, None)  # the suffix only, from entry 1
    assert kv.state[gb] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB
    assert pc.store.attached == {gb: key256} and e256.readers == 1 and not pc._held and pc.stats["attaches"] == 1
    assert gen.counters["prefix_attaches"] == 1
    # ---- B cold (plugin slot 1, its own blocks), then both decode: the same tokens, each on its own pages
    row_c = _blocks(2, len(b))
    out = ad.prefill_forward(_history([b]), page_table=_table([row_c], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[0], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    gc = ad._alias[1]
    assert int(out[0][0, 0]) == (b[-1] + 1) % VOCAB and kv.state[gc] == b
    cur, pos = [int(out[0][0, 0])] * 2, len(b)
    for _ in range(3):
        got = ad.process_decode_output_host(_decode(ad, kv, [0, cur[0], cur[1], 0], [-1, pos, pos, -1],
                                                    [[], row_c, row_b]), is_tokens=True).reshape(-1).tolist()  # fmt: skip
        assert got[1] == got[2] == (cur[0] + 1) % VOCAB
        cur, pos = [got[1], got[2]], pos + 1
    assert kv.state[gb] == kv.state[gc]
    # ---- B finishes: its slot detaches from the entry
    ad.release_request(2)
    assert pc.store.attached == {} and e256.readers == 0
    # ---- an identical resend of A: vLLM proposes its 4 full cached blocks, the snapshot at 256 serves them
    assert ad.confirm_prefix_cache_hit(a, [], 256) == 256
    free = [p for p in range(B) if ad._alias[p] not in gen.live_slots(kv)][0]
    out = ad.prefill_forward(_history([a]), page_table=_table([row_a[:4] + _blocks(3, len(a))[4:]], 1), kv_cache=kv,
                             prompt_lens=[len(a)], start_pos=[256], empty_slots=[free], sampling_params=_greedy(1))  # fmt: skip
    assert int(out[0][0, 0]) == first_a and backend.state_io[-1][1:3] == (256, 1)
    assert pc.stats["attaches"] == 2 and pc.stats["fallbacks"] == 0
    assert pc.report()["hits"] == 2


def test_prefix_cache_holds_lru_and_eviction_fallbacks(monkeypatch):
    """An entry a slot reads survives the LRU reuse of the pool by another prompt's snapshots; a snapshot whose pages
    lost a block (the owner pool evicted it) is not confirmed -- a shorter resident one is, else none; a block evicted
    between the confirmation and the prefill, or a hit at a position without a snapshot, prefills the request from
    position 0 instead (the plugin passes the whole history). The confirmation holds nothing (vllm-tt-plugin's pure
    confirms_prefix_cache_hits contract): a request confirmed, deferred and aborted before its prefill leaves the
    entry reusable, and the prefill call that admits a hit holds its entry against the call's own reservations."""
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    pc, obm = ad.prefix, gen.dsa_shard_map(kv)
    doc = _prompt(256, 5)
    a, b = doc + _prompt(40, 50), doc + _prompt(30, 20)
    row_a = _blocks(0, len(a))
    _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])
    ad.release_request(0)
    key128, key256 = pc.store.key(a, 128), pc.store.key(a, 256)
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256 and pc.store.entries[key256].readers == 0
    row_b = row_a[:4] + _blocks(2, len(b))[4:]
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[0]
    assert backend.state_io[-1] == (g, 256, 1, None) and kv.state[g] == b
    assert int(out[0][0, 0]) == (b[-1] + 1) % VOCAB
    # ---- prompt C (384 tokens of another document) snapshots at 128 / 256 / 384 with one free entry of three: the
    #      least recently used UNREAD entries are reused (A's 128, then C's own 128); A's 256, read by B's slot, survives
    c = _prompt(384, 9) + _prompt(10, 33)
    row_c = _blocks(1, len(c))
    _prefill_steps(ad, kv, c, row_c, slot=1, ends=[128, 256, 384, len(c)])
    assert [r[3] for r in backend.state_io[-4:]] == [2, 0, 2, None]
    assert key128 not in pc.store.entries and key256 in pc.store.entries and pc.stats["snapshots"] == 5
    ad.release_request(0)
    ad.release_request(1)
    # ---- residency: C's 384 snapshot loses a block of [256, 384) -> the 256 one is confirmed; then nothing
    c2 = c[:384] + _prompt(20, 40)
    assert ad.confirm_prefix_cache_hit(c2, [], 384) == 384
    obm.forget(row_c[5])  # the owner pool evicts a released block (OwnerBlockMap: least recently released first)
    assert ad.confirm_prefix_cache_hit(c2, [], 384) == 256 and pc.stats["not_resident"] == 1
    obm.forget(row_c[0])
    assert ad.confirm_prefix_cache_hit(c2, [], 384) == 0
    # ---- the race: B confirmed while A's blocks are resident, one evicted before its prefill -> from 0, correct
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256
    obm.forget(row_a[1])
    n = len(backend.state_io)
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[2]
    assert [r[1:3] for r in backend.state_io[n:]] == [(0, None), (128, None), (256, None)]  # no attach
    assert kv.state[g] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB and obm.physical(row_a[1]) is not None
    assert pc.stats["fallbacks"] == 1 and pc.store.entries[key256].readers == 0 and not pc._held
    assert pc.store.attached == {}  # nothing to detach at its release
    ad.release_request(2)
    # ---- a hit at a position without a snapshot (192: vLLM's proposal not trimmed by this cache) -> from 0
    n = len(backend.state_io)
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[192], empty_slots=[3], sampling_params=_greedy(1))  # fmt: skip
    assert backend.state_io[n][1:3] == (0, None) and kv.state[ad._alias[3]] == b and pc.stats["fallbacks"] == 2
    ad.release_request(3)
    # ---- above the head (GLM53_STACK_PREFIX_HEAD; 128 here) a request keeps only its latest snapshot: D's 256 is
    #      evicted when its 384 commits, the 384 when its 512 does; the 128 (head) stays; the next turn of D (E)
    #      attaches at 512
    pc.head = 128
    d = _prompt(512, 61) + _prompt(12, 70)
    row_d = _blocks(3, len(d))
    _prefill_steps(ad, kv, d, row_d, slot=3, ends=[128, 256, 384, 512, len(d)])
    assert pc.store.key(d, 256) not in pc.store.entries and pc.store.key(d, 384) not in pc.store.entries
    assert pc.store.key(d, 512) in pc.store.entries and pc.stats["tail_superseded"] == 2
    ad.release_request(3)
    assert not pc.tail  # the slot released: its chain ends
    e = d + _prompt(20, 80)
    assert ad.confirm_prefix_cache_hit(e, [], 512) == 512
    # ---- GLM53_STACK_PREFIX_EXACT (grid 512 here, min gain 128): F's last chunk [512, 700) ends off the grid and off
    #      the 128 boundary -> split at 640: [512, 640) head-less with the snapshot at 640 (superseding F's 512 tail),
    #      then [640, 700) sampled; the next turn (vLLM proposes its full 64-token blocks, 640) attaches at 640
    # the default min gain (GLM53_STACK_PREFIX_EXACT_MIN unset): a last chunk whose last 128 boundary gains 1,023
    # tokens over the chunk's start stays whole, one that gains 1,024 splits there (grid 8,192: no grid boundary inside)
    if "GLM53_STACK_PREFIX_EXACT_MIN" not in os.environ:
        n_splits, pc.exact, backend.prefill_chunk_tokens = pc.stats["exact_splits"], True, 8192
        assert pc.exact_splits([1025], [2100]) == {} and pc.exact_splits([1024], [2100]) == {0: 2048}
        pc.stats["exact_splits"] = n_splits
    backend.prefill_chunk_tokens, pc.exact, pc.exact_min = 512, True, 128
    f = _prompt(700, 91)
    row_f = [1 + 3 * BPS + 12 + j for j in range(-(-len(f) // BLOCK_SIZE))]  # unused blocks of request 3's pool
    n = len(backend.state_io)
    first_f = _prefill_steps(ad, kv, f, row_f, slot=3, ends=[512, len(f)])
    g = ad._alias[3]
    assert [r[0:2] for r in backend.state_io[n:]] == [(g, 0), (g, 512), (g, 640)]
    assert [r[3] is not None for r in backend.state_io[n:]] == [True, True, False]  # snapshots at 512 and 640
    assert kv.state[g] == f and first_f == (f[-1] + 1) % VOCAB and pc.stats["exact_splits"] == 1
    assert pc.store.key(f, 640) in pc.store.entries and pc.store.key(f, 512) not in pc.store.entries
    ad.release_request(3)
    assert ad.confirm_prefix_cache_hit(f + _prompt(30, 95), [], 640) == 640
    # below the minimum gain (a 600-token prompt: 512 -> its boundary 512 already; 640 > 600) nothing splits
    assert pc.exact_splits([512], [600]) == {} and pc.exact_splits([512], [700]) == {0: 640}
    pc.exact_min = 256
    assert pc.exact_splits([512], [700]) == {}  # 640 gains 128 < 256 over the grid snapshot at 512
    # F44 (GLM53_STACK_PREFIX_EXACT_UNCUT, default on): a last chunk the scheduler leaves uncut across the grid
    # ([384, 700) over 512) has no snapshot at 512 -- the gain is measured over its start (640 - 384 = 256: split);
    # the pre-F44 rule (over 512: 128 < 256) left that turn without any snapshot
    assert pc.exact_splits([384], [700]) == {0: 640} and pc.stats["exact_uncut_splits"] == 1
    pc.exact_uncut = False
    assert pc.exact_splits([384], [700]) == {} and pc.stats["exact_uncut_splits"] == 1
    pc.exact_uncut = True
    # ... end to end: G's chunks [0, 384) (snapshot at 384) and the uncut [384, 700) -> split at 640, snapshot there;
    #     G's next turn resumes at 640 (pre-F44: at 384)
    gp = _prompt(700, 37)
    row_g = [1 + 16 + j for j in range(-(-len(gp) // BLOCK_SIZE))]  # unused blocks of request 0's pool
    n = len(backend.state_io)
    first_g = _prefill_steps(ad, kv, gp, row_g, slot=3, ends=[384, len(gp)])
    g = ad._alias[3]
    assert [r[1] for r in backend.state_io[n:]] == [0, 384, 640]
    assert [r[3] is not None for r in backend.state_io[n:]] == [True, True, False]  # snapshots at 384 and 640
    assert kv.state[g] == gp and first_g == (gp[-1] + 1) % VOCAB and pc.stats["exact_uncut_splits"] == 2
    ad.release_request(3)
    assert ad.confirm_prefix_cache_hit(gp + _prompt(30, 95), [], 640) == 640
    # ---- one call, two rows (an exact-split inner call): a new request's fresh column on a full owner chip and a
    #      confirmed hit listing that chip's least recently released cached block. The hit's row maps first (its
    #      blocks referenced), so the fresh column reclaims another cached block; in the call's order the fresh row
    #      evicted the hit's block and the hit's row raised (served AgentX c32 stopped the engine on it)
    o2 = OwnerBlockMap(2, 3, 1)  # 2 chips x 2 usable blocks (local 0 is the null block), column j on chip j % 2
    o2.set_row(0, [10, 11], 2)
    o2.release_slot(0)  # 10 (chip 0) and 11 (chip 1) cached: 10 is chip 0's least recently released
    o2.set_row(2, [12], 1)
    o2.release_slot(2)  # chip 0 is full of cached blocks (10, 12)
    null4 = torch.tensor([o2.null(j) for j in range(4)], dtype=torch.int64)
    bnd = SimpleNamespace(obm=o2, max_batch=4, null_row=null4, phys=null4.expand(4, 4).clone(),
                          slots=[SimpleNamespace(active=False) for _ in range(4)])  # fmt: skip
    tbl = torch.full((4, 4), -1, dtype=torch.int64)
    tbl[1, 0] = 20  # slot 1: a new request, column 0 on chip 0
    tbl[3, :2] = torch.tensor([10, 11])  # slot 3: a hit on slot 0's cached blocks (2 computed columns)
    _phys, done, err = Glm53Generator._physical_rows(bnd, tbl, torch.tensor([0, 1, 0, 2]), [1, 3], keep={3: 2})
    assert err is None and done == [3, 1]
    assert o2.physical(10) is not None and o2.physical(11) is not None and o2.physical(12) is None

    # ---- two keep > 0 rows (a prefill passes keep = start for every row): the first row's NEW column on a full owner
    #      chip must not reclaim a cached block of the later row's computed columns -- every row's computed columns are
    #      pinned for the whole call, so the fresh column reclaims another cached block (in the call's order slot 1's
    #      column 2 evicted 10 and slot 3 raised "no device content")
    def two_hits(nb_local: int, spare: bool):
        o = OwnerBlockMap(2, nb_local, 1)
        o.set_row(0, [10, 11], 2)
        o.release_slot(0)  # 10 (chip 0) and 11 (chip 1) cached: 10 is chip 0's least recently released
        if spare:
            o.set_row(2, [12], 1)
            o.release_slot(2)  # a cached block of no row of the call (chip 0)
        o.set_row(1, [13], 1)  # chip 0 full: 10, (12,) 13
        bd = SimpleNamespace(obm=o, max_batch=4, null_row=null4, phys=null4.expand(4, 4).clone(),
                             slots=[SimpleNamespace(active=False) for _ in range(4)])  # fmt: skip
        tb = torch.full((4, 4), -1, dtype=torch.int64)
        tb[1, :3] = torch.tensor([13, 21, 22])  # slot 1: its live request (1 computed column) + 2 new columns
        tb[3, :2] = torch.tensor([10, 11])  # slot 3: a hit on slot 0's cached blocks (2 computed columns)
        cv = torch.tensor([0, 3, 0, 2])
        return o, Glm53Generator._physical_rows(bd, tb, cv, [1, 3], keep={1: 1, 3: 2})

    o, (ph, done, err) = two_hits(4, spare=True)  # 3 blocks per chip: chip 0 holds 13, 22 and the hit's 10
    assert err is None and done == [1, 3], err
    assert o.physical(12) is None and o.evictions == 1, "the fresh column reclaims the unrelated cached block"
    assert ph[3, :2].tolist() == [o.physical(10), o.physical(11)] and o.rows[3] == [10, 11]
    o, (ph, done, err) = two_hits(3, spare=False)  # 2 blocks per chip: no room for 22 -- slot 1 is refused, the hit's
    assert isinstance(err, RuntimeError) and "no free physical block" in str(err) and done == []  # blocks stay cached
    assert o.physical(10) is not None and o.physical(11) is not None and o.evictions == 0 and o.rows[1] == [13]
    # ---- a failed row leaves the map exactly as it found it, the cached blocks' LRU order included: it reclaims two
    #      cached blocks (31 on chip 1, then 30 on chip 0) before it lists 40 twice; the rollback re-files them in place
    o3 = OwnerBlockMap(2, 3, 1)
    o3.set_row(0, [30, 31, 32, 33], 4)
    o3.release_slot(0)  # chip 0 caches 30, 32 and chip 1 31, 33 (least recently released first); no free block left

    def full(m):
        return (
            dict(m.phys),
            dict(m.refs),
            [list(f) for f in m.free],
            [list(od) for od in m.idle],
            dict(m.rows),
            m.evictions,
        )

    before = full(o3)
    with expect_error(ValueError, "listed twice"):
        o3.set_row(1, [32, 40, 41, 40], 4, keep=1)
    assert full(o3) == before and [list(od) for od in o3.idle] == [[30, 32], [31, 33]]
    o3.set_row(1, [32, 40, 41], 3, keep=1)  # the same row without the repeat: the same two least recently released
    assert o3.evictions == 2 and [list(od) for od in o3.idle] == [[], [33]]  # victims (32 is listed: kept)
    assert o3.physical(30) is None and o3.physical(31) is None and o3.rows[1] == [32, 40, 41]
    # ---- seeded random rows / releases / admits / forgets: after every op each chip's idle list is in release-stamp
    #      (LRU) order, holds exactly the stamped blocks, all unreferenced and mapped on that chip; a failed call leaves
    #      the map as it found it, stamps included
    import random

    for seed in range(40):
        rng = random.Random(seed)
        m = OwnerBlockMap(rng.choice([1, 2, 3]), rng.randint(2, 7), rng.choice([1, 2]))
        lived = {}
        for _ in range(60):
            s, op, before = rng.randrange(5), rng.random(), (full(m), dict(m._stamp))
            try:
                if op < 0.5:
                    base = list(lived.get(rng.randrange(5), []))[: rng.randint(0, 5)]
                    row = base + [x for x in rng.sample(range(1, 40), rng.randint(0, 4)) if x not in base]
                    if row and rng.random() < 0.15:
                        row.append(row[0])  # (listed twice: raises)
                    cov = rng.randint(0, len(row))
                    m.set_row(
                        s, row, cov, keep=rng.randint(0, len(base)), pinned=frozenset(rng.sample(range(1, 40), 2))
                    )
                    lived[s] = row[:cov]
                elif op < 0.75:
                    m.release_slot(s)
                elif op < 0.9:
                    m.admit([(x, rng.randrange(8)) for x in rng.sample(range(1, 40), rng.randint(1, 3))])
                else:
                    m.forget(rng.randrange(1, 40))
            except (RuntimeError, ValueError):
                assert (full(m), dict(m._stamp)) == before, seed
            for r, od in enumerate(m.idle):
                assert [m._stamp[b] for b in od] == sorted(m._stamp[b] for b in od), seed
                assert all(m.phys[b] % m.C == r and not m.refs.get(b) for b in od), seed
            assert set(m._stamp) == {b for od in m.idle for b in od}, seed

    # ---- one device entry: confirm gets no request identity and no abort notice, so nothing it held for a request
    #      deferred and then aborted before its prefill could ever be released, and every later snapshot would be skipped
    ad, backend, gen, kv = _prefix_adapter(monkeypatch, _MockPrefix1Backend)
    pc = ad.prefix
    _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])  # A's 256 takes the entry over its 128
    ad.release_request(0)
    key256 = pc.store.key(a, 256)
    e256 = pc.store.entries[key256]
    assert list(pc.store.entries) == [key256] and e256.device_entry == 0
    # one prefill call admits B at its hit (row 0) and a cold 700-token F (row 1) whose last chunk splits at 640
    # (GLM53_STACK_PREFIX_EXACT, grid 512): the split's inner call runs first and its snapshot at 640 finds the pool
    # full -- the call holds B's entry from its start, so the snapshot is skipped and B attaches after it
    backend.prefill_chunk_tokens, pc.exact, pc.exact_min = 512, True, 128
    f = _prompt(700, 91)
    row_f = _blocks(3, len(f))
    out = ad.prefill_forward(_history([b, f]), page_table=_table([row_b, row_f], 2), kv_cache=kv,
                             prompt_lens=[len(b), len(f)], start_pos=[256, 0], empty_slots=[1, 2],
                             sampling_params=_greedy(2))  # fmt: skip
    gb, gf = ad._alias[1], ad._alias[2]
    assert (gb, 256, 0, None) in backend.state_io and kv.state[gb] == b and kv.state[gf] == f
    assert out[0].reshape(-1).tolist() == [(b[-1] + 1) % VOCAB, (f[-1] + 1) % VOCAB]
    assert pc.stats["exact_splits"] == 1 and pc.stats["snapshots_skipped"] == 1 and pc.stats["attaches"] == 1
    assert e256.readers == 1 and pc.store.attached == {gb: key256} and not pc._held  # B's slot; the hold released
    ad.release_request(1)
    ad.release_request(2)
    # B's next turn is confirmed while it waits (the scheduler asks again at every step it retries it), then deferred
    # and aborted: no call reaches the model, and the entry is free for the next prompt's snapshot
    q = doc + _prompt(50, 70)
    assert [ad.confirm_prefix_cache_hit(q, [], 256) for _ in range(3)] == [256] * 3 and e256.readers == 0
    h = _prompt(140, 44)
    _prefill_steps(ad, kv, h, _blocks(1, len(h)), slot=3, ends=[128, len(h)])
    assert list(pc.store.entries) == [pc.store.key(h, 128)] and pc.stats["snapshots_skipped"] == 1
    assert ad.confirm_prefix_cache_hit(q, [], 256) == 0  # the aborted request's hit is gone: vLLM is told so

    # ---- GLM53_STACK_PREFIX_CUT (+ GLM53_PF_KDA_SNAPSHOT): the exact split's snapshot inside the last pass. F's last
    #      chunk [512, 700) runs as ONE replay (the split above: [512, 640) + [640, 700), 3 replays for F; here 2) whose
    #      pass hands the entry the state at 640 (snapshot_cut); the store registers it at 640 exactly as the split's
    #      (key, pages, the 512 tail superseded). G's uncut [384, 700) cuts at 640 too. F's next turn attaches at 640
    #      and equals its cold prefill (state, first token). Under the knob GLM53_STACK_PREFIX_EXACT_MIN defaults to 128
    monkeypatch.setattr(gvs, "PREFIX_CUT", True)
    ad_x = _prefix_adapter(monkeypatch)[0]  # without the exact split (the cuts' only source) the knob is idle: built
    assert ad_x.prefix.cut and not ad_x.prefix.exact
    monkeypatch.setattr(gvs, "PREFIX_EXACT", True)
    with expect_error(ValueError, "GLM53_STACK_PREFIX_CUT=1 needs the TP prefill"):
        _prefix_adapter(monkeypatch)  # no in-replay cut state on the backend: refused when the cache is built
    monkeypatch.setattr(gvs, "PREFIX_CACHE", True)
    # the launch's stack-side settings (prefix_cut_env): the keys the environment does not name; nothing with the knob
    # off or without the exact split (no cut: the cut scan would run in every replay for no snapshot)
    both = {"GLM53_STACK_PREFIX_CUT": "1", "GLM53_PF_KDA_SNAPSHOT": "1"}
    assert gvs.prefix_cut_env({}) == both and gvs.prefix_cut_env({"GLM53_PF_KDA_SNAPSHOT": "0"}) == {
        "GLM53_STACK_PREFIX_CUT": "1"
    }
    monkeypatch.setattr(gvs, "PREFIX_EXACT", False)
    assert gvs.prefix_cut_env({}) == {} and not gvs.prefix_cut_active()
    monkeypatch.setattr(gvs, "PREFIX_EXACT", True)
    monkeypatch.setattr(gvs, "PREFIX_CUT", False)
    assert gvs.prefix_cut_env({}) == {}
    monkeypatch.setattr(gvs, "PREFIX_CUT", True)
    with expect_error(ValueError, "GLM53_STACK_PREFIX_CUT=1 needs GLM53_PF_KDA_SNAPSHOT=1"):
        monkeypatch.delenv("GLM53_STACK_PREFIX_CUT", raising=False)  # (the launch sets it: removed again below)
        monkeypatch.setenv("GLM53_PF_KDA_SNAPSHOT", "0")  # an explicit 0 under the knob
        GLM53StackForCausalLM.initialize_vllm_model(None, None, B, SEQ)  # ... and before the build on a launch
    assert os.environ.pop("GLM53_STACK_PREFIX_CUT") == "1"  # the launch set the stack-side knob before it refused
    monkeypatch.delenv("GLM53_PF_KDA_SNAPSHOT")
    root = Path(__file__).resolve().parents[4]
    # the import-time defaults per environment: PREFIX_CUT / PREFIX_EXACT_MIN / the keys prefix_cut_env sets. On for the
    # 8x4 served exact split (128); off with an explicit CUT=0 or KDA_SNAPSHOT=0, another mesh, no exact split, a
    # non-op KDA scan, a non-TP prefill or the PMK chain on the KDA attention (GLM53_PF_MODE=pmk / GLM53_PMK_LAYERS > 0,
    # GLM53_PMK_SLOTS naming attn: auto by default) (1,024); an explicit EXACT_MIN or knob value wins; an explicit CUT=1
    # without the exact split sets nothing
    code = (
        "import importlib, os, sys\nfrom models.demos.glm53_flash.tt import generator_vllm_stack as g\n"
        "off = g.PREFIX_EXACT_MIN\nos.environ['GLM53_STACK_PREFIX_CUT'] = '1'\n"
        "print('EXACT_MIN', off, importlib.reload(g).PREFIX_EXACT_MIN, 'ttnn' in sys.modules)\n"
        "def at(**kw):\n"
        "    for k in [k for k in os.environ if k.startswith('GLM53_')]:\n"
        "        del os.environ[k]\n"
        "    os.environ.update({'GLM53_' + k: v for k, v in kw.items()})\n"
        "    m = importlib.reload(g)\n"
        "    return f'{int(m.PREFIX_CUT)}/{m.PREFIX_EXACT_MIN}/{len(m.prefix_cut_env())}'\n"
        "S = dict(MESH_SHAPE='8,4', STACK_PREFIX='1', STACK_PREFIX_EXACT='1')\n"
        "print('DEFAULTS', at(**S), at(**S, STACK_PREFIX_CUT='0'), at(**S, PF_KDA_SNAPSHOT='0'), "
        "at(**S, STACK_PREFIX_EXACT_MIN='2048'), at(**S, STACK_PREFIX_CUT='1', PF_KDA_SNAPSHOT='1'), "
        "at(**S, PF_KDA_SNAPSHOT='1'), at(**{**S, 'MESH_SHAPE': '1,8'}), at(MESH_SHAPE='8,4', STACK_PREFIX='1'), "
        "at(**S, PF_KDA_SCAN='pmk'), at(**S, STACK_PREFILL='decode'), at(**S, PF_MODE='pmk'), "
        "at(**S, PF_MODE='pmk', PMK_SLOTS='ffn'), at(**S, PMK_LAYERS='4'), at(**S, PMK_LAYERS='4', PMK_SLOTS='none'), "
        "at(MESH_SHAPE='8,4', STACK_PREFIX='1', STACK_PREFIX_CUT='1'), 'ttnn' in sys.modules)"
    )
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("GLM53_")}, "PYTHONPATH": str(root)}
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=str(root), env=env, capture_output=True, text=True, timeout=300
    )
    assert "EXACT_MIN 1024 128 False" in r.stdout, (r.stdout[-500:], r.stderr[-2000:])  # knob off: the 1,024 default
    assert (
        "DEFAULTS 1/128/2 0/1024/0 0/1024/0 1/2048/2 1/128/0 1/128/1 0/1024/0 0/1024/0 0/1024/0 0/1024/0 "
        "0/1024/0 1/128/2 0/1024/0 1/128/2 1/128/0 False" in r.stdout
    ), (r.stdout[-500:], r.stderr[-2000:])
    ad, backend, gen, kv = _prefix_adapter(monkeypatch, _MockPrefixCutBackend)
    pc = ad.prefix
    assert pc.cut
    backend.prefill_chunk_tokens, pc.exact, pc.exact_min, pc.head = 512, True, 128, 128
    fc = _prompt(700, 91)
    row_fc = _blocks(3, len(fc))
    n, nc = len(backend.state_io), len(backend.chunks)
    first_fc = _prefill_steps(ad, kv, fc, row_fc, slot=3, ends=[512, len(fc)])
    g = ad._alias[3]
    e640 = pc.store.entries[pc.store.key(fc, 640)]
    assert [c_[:3] for c_ in backend.chunks[nc:]] == [(g, 0, 512), (g, 512, 188)]  # 2 replays: no [640, 700) one
    assert [r[1:] for r in backend.state_io[n:]] == [(0, None, 0), (512, None, None)]  # 512 snapshot_after; 640 cut
    assert backend.cuts == [(g, 512, 188, 640, e640.device_entry)] and kv.state[B + e640.device_entry] == fc[:640]
    assert e640.n_tokens == 640 and list(e640.pages) == row_fc[:10] and pc.store.key(fc, 512) not in pc.store.entries
    assert kv.state[g] == fc and first_fc == (fc[-1] + 1) % VOCAB and pc.tail[g] == pc.store.key(fc, 640)
    assert pc.stats["exact_splits"] == pc.stats["exact_cuts"] == 1 and gen.counters["prefix_cut_snapshots"] == 1
    ad.release_request(3)
    # F's next turn (vLLM proposes its 10 full blocks): attaches the in-pass snapshot at 640; == its cold prefill
    f2 = fc[:640] + _prompt(30, 95)
    assert ad.confirm_prefix_cache_hit(f2, [], 640) == 640
    row_f2 = row_fc[:10] + _blocks(0, len(f2))[10:]
    out = ad.prefill_forward(_history([f2]), page_table=_table([row_f2], 1), kv_cache=kv, prompt_lens=[len(f2)],
                             start_pos=[640], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    g2 = ad._alias[0]
    assert backend.state_io[-1] == (g2, 640, e640.device_entry, None) and pc.stats["attaches"] == 1
    out_c = ad.prefill_forward(_history([f2]), page_table=_table([_blocks(2, len(f2))], 1), kv_cache=kv,
                               prompt_lens=[len(f2)], start_pos=[0], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    assert (
        kv.state[g2] == kv.state[ad._alias[1]] == f2
        and int(out[0][0, 0]) == int(out_c[0][0, 0]) == (f2[-1] + 1) % VOCAB
    )
    assert pc.stats["snapshots_skipped"] >= 1 and len(backend.cuts) == 1  # the cold f2's 640 is registered already
    ad.release_request(0)
    ad.release_request(1)
    # G: [0, 384) (snapshot at 384), then the uncut [384, 700) -> cut at 640 in its one replay
    gq = _prompt(700, 37)
    nc = len(backend.chunks)
    _prefill_steps(ad, kv, gq, [1 + 16 + j for j in range(-(-len(gq) // BLOCK_SIZE))], slot=3, ends=[384, len(gq)])
    g = ad._alias[3]
    assert [c_[1:3] for c_ in backend.chunks[nc:]] == [(0, 384), (384, 316)]
    assert backend.cuts[-1][:4] == (g, 384, 316, 640)
    assert kv.state[B + backend.cuts[-1][4]] == gq[:640] and pc.stats["exact_cuts"] == 2
    ad.release_request(3)
    # the generator's refusals (no state touched): a cut outside its chunk, two snapshots on one row, no cut state
    hist, tbl = _history([gq]), _table([_blocks(1, len(gq))], 1)
    with expect_error(ValueError, "snapshot_cut row 0: the cut 704"):
        gen.prefill_forward(
            hist, page_table=tbl, kv_cache=kv, prompt_lens=[700], empty_slots=[1], snapshot_cut={0: (0, 704)}
        )
    with expect_error(ValueError, "one snapshot per row"):
        gen.prefill_forward(hist, page_table=tbl, kv_cache=kv, prompt_lens=[700], empty_slots=[1],
                            snapshot_cut={0: (0, 640)}, snapshot_after={0: 1})  # fmt: skip
    backend.kda_checkpoint_in_replay = False
    with expect_error(ValueError, "snapshot_cut needs a kda_checkpoint_in_replay backend"):
        gen.prefill_forward(
            hist, page_table=tbl, kv_cache=kv, prompt_lens=[700], empty_slots=[1], snapshot_cut={0: (0, 640)}
        )
    # negative control: an entry that takes the pass's END state (700 tokens) at 640 is caught by the next turn
    ad, backend, gen, kv = _prefix_adapter(monkeypatch, _MockPrefixCutBackend)
    backend.cut_wrong, backend.prefill_chunk_tokens, ad.prefix.exact, ad.prefix.exact_min = True, 512, True, 128
    _prefill_steps(ad, kv, fc, row_fc, slot=3, ends=[512, len(fc)])
    ad.release_request(3)
    assert ad.confirm_prefix_cache_hit(f2, [], 640) == 640
    with expect_error(AssertionError, "state holds 700 tokens, chunk starts at 640"):
        ad.prefill_forward(_history([f2]), page_table=_table([row_f2], 1), kv_cache=kv, prompt_lens=[len(f2)],
                           start_pos=[640], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    # the device side (a stub-ttnn child): the bounded cut scan per KDA rank, kda_prefill_tp's extra scan + conv
    # history into the cut scratch (knob off: the served calls only), TPPrefill.prefill's copy of the cut scratches +
    # the DSA rows below the cut behind the replay, StackBackend.prefill_chunk's pass-through; the DSA rings AT the cut
    # (GLM53_STACK_PREFIX_CUT: the ring-rows rule, the ring cut scratch written by the per-request program and copied
    # instead of the slot's pass-end ring == a prefill ended at P bitwise on torch stand-ins, the forward's arming)
    _stub_child(_CUT_CHILD, "CUT_OK")
    assert "ttnn" not in sys.modules


_CUT_CHILD = r"""
import sys
from types import SimpleNamespace
from unittest import mock

import torch

sys.modules["ttnn"] = mock.MagicMock()  # prefill_tp / stack_model module-level ttnn imports; every op below is a mock
import ttnn  # noqa: E402

from models.autoports.zai_org_glm_5_3_flash.tt import prefill_tp as PT  # noqa: E402
from models.autoports.zai_org_glm_5_3_flash.tt import stack_model as STM  # noqa: E402
from models.autoports.zai_org_glm_5_3_flash.tt.config import DENSE_KDA, SPARSE_DSA  # noqa: E402


def refused(fn, err=ValueError):
    try:
        fn()
    except err:
        return True
    return False


# ---- 1. the bounded cut scan's interval per KDA rank. kda chronology.hpp derive / derive_interval, mirrored: every rank
#         of the mesh's axis 0 holds the WHOLE chunk; under kda_cut_bounds each runs exactly the cut's rows / 32 first
#         chunks of it; the served unbounded scan (start 0) gives every rank its whole chunk; a replicated [0, rows)
#         bound (the negative control) leaves every rank but 0 with no valid row -- its cut state never written
def derive(start, rank, parts, rows):
    return dict(first=(start // rows) % parts, head=rows - start % rows, split=parts > 1 and start % rows != 0,
                valid=rows)


def derive_interval(start, end, rank, parts, rows):
    t, length = derive(start, rank, parts, rows), end - start
    if parts == 1:
        t["valid"] = length
        return t
    step = (rank + parts - t["first"]) % parts
    tail_begin = t["head"] + (parts - 1) * rows
    if step == 0:
        t["valid"] = min(length, t["head"]) + max(0, length - tail_begin)
    else:
        begin = t["head"] + (step - 1) * rows
        t["valid"] = 0 if length <= begin else min(length - begin, rows)
    return t


for c, rows, ranks in ((1024, 32, 8), (1024, 640, 8), (2048, 1280, 8), (8192, 8192, 8), (2048, 640, 1), (1024, 96, 4)):
    starts, ends = PT.kda_cut_bounds(c, rows, ranks)
    assert len(starts) == len(ends) == ranks
    for r in range(ranks):
        t = derive_interval(starts[r], ends[r], r, ranks, c)
        assert t["valid"] == rows and not t["split"] and (ranks == 1 or t["first"] == r), (c, rows, r, t)
        assert derive(0, r, ranks, c)["valid"] == c
    if ranks > 1:
        assert [derive_interval(0, rows, r, ranks, c)["valid"] for r in range(ranks)] == [rows] + [0] * (ranks - 1)
assert all(refused(lambda a=a: PT.kda_cut_bounds(*a)) for a in ((1024, 0, 8), (1024, 48, 8), (1024, 1056, 8)))
assert PT.kda_snap_rows(1664, 1024, 700, 1024) == (True, 640) and PT.kda_snap_rows(None, 1024, 700, 1024) == (False, 32)

# ---- 2. kda_prefill_tp: knob off = the served calls only; snap = ONE more recurrent_chunk_scan with the served call's
#         prepared inputs and entry state, bounded by the per-rank words, and the conv history at the cut's fp32 end
#         (_cut_history), both written into the cut scratch (after the served state into the scratch)
conv_history, cut_history = PT._conv_history, PT._cut_history  # (the real ones: part 2b)
kops = ttnn.experimental.kda
kops.qkv_causal_conv1d_silu.return_value = ("q", "k", "v")
kops.prepare_chunk_recurrence.return_value = ("vb", "kd", "qd", "intra", "kdt", "fd", "tinv")
scans, hist, writes = [], [], []
kops.recurrent_chunk_scan.side_effect = lambda *a, **k: (scans.append((a, k)), ("y%d" % len(scans), "S%d" % len(scans)))[1]
PT.pf_mm = lambda ds, x, **k: mock.MagicMock()
PT._conv_history = lambda qkv, carry, rows, end: (hist.append(end), "carry@" + end)[1]
PT._cut_history = lambda qkv, rows, end: (hist.append("cut@" + end), "carry@" + end)[1]
ttnn.reshape.side_effect = lambda t, shape, *a: t if isinstance(t, str) else mock.MagicMock()
kda = SimpleNamespace(h=2, d=128, width=256, ds_qkv=None, ds_lowrank=None, _pf=lambda *a: "gate", w_gb=None,
                      ckc_fp32="ckc32", _decay=lambda f: mock.MagicMock(), read_slot=lambda st, s: ("carry0", "s0"),
                      row_ids=mock.MagicMock(), taps_prefill=(), conv_program=None, zero_u32="ZERO", ckc_kda=None,
                      o_norm=None, eps=1e-6, ds_o=None, write_slot=lambda st, s, c_, r_: writes.append((st, s, c_, r_)))
x = SimpleNamespace(shape=(1, 1, 64, 4096))
PT.kda_prefill_tp(kda, x, "scratch", "VE", "VEF", scan="op")
assert len(scans) == 1 and "actual_end" not in scans[0][1] and scans[0][1]["actual_start"] == "ZERO"
assert hist == ["VEF"] and writes == [("scratch", 0, "carry@VEF", "S1")], writes
scans.clear(), hist.clear(), writes.clear()
PT.kda_prefill_tp(kda, x, "scratch", "VE", "VEF", scan="op", snap=("SEU", "cut_scratch", "SSU", "SEF"))
assert len(scans) == 2 and scans[1][0] == scans[0][0] and scans[0][0][:7] == ("vb", "kd", "qd", "intra", "kdt",
                                                                             scans[0][0][5], "tinv")
assert "actual_end" not in scans[0][1] and scans[0][1]["actual_start"] == "ZERO"
assert scans[1][1]["actual_start"] == "SSU" and scans[1][1]["actual_end"] == "SEU" and scans[1][1]["groups_per_head"] == 1
assert scans[1][1]["tail_entry_states"] is scans[0][1]["tail_entry_states"]
assert hist == ["VEF", "cut@SEF"] and writes == [("scratch", 0, "carry@VEF", "S1"), ("cut_scratch", 0, "carry@SEF", "S2")]
assert refused(lambda: PT.kda_prefill_tp(kda, x, "scratch", "VE", "VEF", scan="grouped", snap=("a", "b", "c", "d")),
               AssertionError)

# ---- 2b. _cut_history == _conv_history bitwise at every cut (>= 32 rows: no predecessor row), on torch ops standing in
#          for ttnn's (exact 0 / 1 selections, fp32 accumulation, a select); negative control: a 2-row end needs the
#          predecessor carry, which only _conv_history reads
bf = torch.bfloat16
T_ = SimpleNamespace(
    slice=lambda t, a, b: t[tuple(slice(x, y) for x, y in zip(a, b))], reshape=lambda t, sh: t.reshape(sh),
    eq=lambda a, b: (a == b).float(), add=lambda a, b: a + b, lt=lambda a, b: (a < b).float(),
    concat=lambda ts, dim: torch.cat(ts, dim=dim), typecast=lambda t, dt: t.to(bf if dt is PT.BF16 else torch.float32),
    matmul=lambda a, b, **k: (a.float() @ b.float()).to(bf), to_layout=lambda t, lay, **k: t,
    where=lambda c, a, b: torch.where(c != 0, a, b), deallocate=lambda t: None, TILE_LAYOUT=0, ROW_MAJOR_LAYOUT=1)
real_ttnn, PT.ttnn = PT.ttnn, T_
g_ = torch.Generator().manual_seed(7)
qkv, carry0 = torch.randn(1, 1, 64, 12, generator=g_).to(bf), torch.randn(1, 3, 12, generator=g_).to(bf)
rows_f = torch.arange(64, dtype=torch.float32).reshape(1, 1, 64, 1)
for end in (32, 64):
    e_f = torch.full((1, 1, 1, 1), float(end))
    a_, b_ = cut_history(qkv, rows_f, e_f), conv_history(qkv, carry0, rows_f, e_f)
    assert a_.dtype == b_.dtype == bf and torch.equal(a_.view(torch.int16), b_.view(torch.int16)), end
    assert torch.equal(a_.reshape(3, 12), qkv[0, 0, end - 3 : end]), end
e_f = torch.full((1, 1, 1, 1), 2.0)
assert not torch.equal(cut_history(qkv, rows_f, e_f), conv_history(qkv, carry0, rows_f, e_f))
PT.ttnn = real_ttnn

# ---- 3. TPPrefill.prefill: with cut_snap the cut scratches (S pages / conv row of every KDA layer) + the slot's DSA rows
#         of the units below the cut + every prefill indexer's ring cut scratch (GLM53_STACK_PREFIX_CUT: the ring AT the
#         cut, in place of the slot's ring = the pass's end) go to the entry's virtual slot right BEHIND the replay that
#         wrote them; a ring no prefill indexer writes moves from the slot; knob off (no cut): the served write + replay
#         only; a cut its chunk does not carry / no GLM53_PF_KDA_SNAPSHOT / sparse_dsa layers without the ring cut:
#         refused before any device work
order = []


def T(addr, shape):
    return SimpleNamespace(shape=shape, padded_shape=shape, buffer_address=lambda a=addr: a)


lay = [SimpleNamespace(kind=DENSE_KDA, scratch=SimpleNamespace(S=T(0x10, (1, 2, 128, 128)), C=T(0x11, (1, 3, 32, 768))),
                       cut_scratch=SimpleNamespace(S=T(0x20, (1, 2, 128, 128)), C=T(0x21, (1, 3, 32, 768)))),
       SimpleNamespace(kind=SPARSE_DSA, mla=SimpleNamespace(idx=SimpleNamespace(ring=T(0x400, (11, 1, 32, 256)),
                                                                                 ring_cut=T(0x500, (1, 1, 32, 256)))))]
states = [[(T(0x100 + c_, (4, 2, 128, 128)), T(0x200 + c_, (1, 3, 32, 768))), None] for c_ in range(3)]


def dsa_ops(kv, dst, src, upto=None):  # StackBackend._dsa_ops' records: a pooled-key store (64 tiles a slot: the units
    # < upto), the sparse_dsa indexer's ring (0x400) and a ring no prefill indexer writes (0x600)
    m = 64 if upto is None else -(-upto // 128) * 4
    return [(1, 0x300, src * 64, 0x300, dst * 64, m, 2048, 0), (1, 0x400, src * 8, 0x400, dst * 8, 8, 2048, 0),
            (1, 0x600, src * 8, 0x600, dst * 8, 8, 2048, 0)]


tp = object.__new__(PT.TPPrefill)
tp.b = SimpleNamespace(chunk=4, slot_ops=SimpleNamespace(run=lambda ops: order.append(("ops", list(ops)))),
                       _dsa_ops=dsa_ops, snapshot_has_mtp=lambda: False)
tp.kv, tp.layers, tp.start_align, tp.max_batch, tp.slot_rows = SimpleNamespace(states=states, extra={}), lay, 64, 8, 11
tp.kda_snapshot, tp.sio, tp.counters, tp.mtp_mode, tp.nohead, tp.traces_nh = True, object(), dict(slot_ops=0), "", False, {}
tp.dsa, tp.ring_cut, tp._mtp_ix = True, True, None
tp.plan, tp.bucket_for, tp._sparse = (lambda s, n: (1024, 0)), (lambda n, sparse=False: 1024), (lambda s, n: False)
tp._check_window = lambda *a: None
tp.replay = lambda c, t=0, head=True: order.append(("replay", c))


def write_inputs(c, tokens, **k):
    order.append(("write", k.get("snap_at"), k.get("state_snap")))
    return k.get("snap_at") is not None and not PT.ci_carry_missed(k["chunk_start"], k["n_valid"], k["snap_at"])


tp.write_inputs = write_inputs
tok = torch.zeros(1024, dtype=torch.int64)
assert tp.prefill(tok, slot=5, chunk_start=1024, n_valid=700) == 1024
assert order == [("write", None, None), ("replay", 1024)] and tp.kv.extra == {}  # knob off: no cut, no copies
order.clear()
tp.prefill(tok, slot=5, chunk_start=1024, n_valid=700, snap_at=1664, cut_snap=2)  # entry 2 = virtual slot 10
ops = [(1, 0x20, 0, 0x102, 2 * 32, 32, 4096, 0), (2, 0x21, 0, 0x202, 0, 72, 2048, 2),
       (1, 0x300, 5 * 64, 0x300, 10 * 64, 52, 2048, 0),  # the pooled keys of the 13 units below the cut, from the slot
       (1, 0x500, 0, 0x400, 10 * 8, 8, 2048, 0),  # the ring from the ring cut scratch (not slot 5's)
       (1, 0x600, 5 * 8, 0x600, 10 * 8, 8, 2048, 0)]  # a ring no prefill indexer writes: from the slot
assert order == [("write", 1664, None), ("replay", 1024), ("ops", ops)], order
assert tp.kv.extra["kda_snap_at"] == (5, 1664) and tp.counters["kda_cut_snapshots"] == 1
assert tp.state_ops(5, into_scratch=False)[:2] == [(1, 0x10, 0, 0x101, 32, 32, 4096, 0), (2, 0x11, 0, 0x201, 0, 72, 2048, 1)]
assert refused(lambda: tp.state_ops(5, into_scratch=True, cut=True), AssertionError)
tp.prefill(tok, slot=5, chunk_start=2048, n_valid=700)  # the next replay rewrites the cut scratches: the tag goes
assert tp.kv.extra["kda_snap_at"] is None and tp.counters["kda_cut_snapshots"] == 1
# the MTP layer's indexer (GLM53_SPEC_MTP_SPARSE; its ring is the 0x600 record here): when the snapshot moves the MTP
# state (snapshot_has_mtp) _mtp_ring_cut gives it a ring cut scratch and the entry takes the MTP ring from that scratch;
# otherwise it has none and the record keeps the slot as its source
for has in (True, False):
    tp.b.snapshot_has_mtp = lambda h=has: h
    tp._mtp_ix = SimpleNamespace(ring=T(0x600, (11, 1, 32, 256)),
                                 ring_cut=T(0x700, (1, 1, 32, 256)) if tp._mtp_ring_cut() else None)  # fmt: skip
    mtp = (1, 0x700, 0, 0x600, 10 * 8, 8, 2048, 0) if has else (1, 0x600, 5 * 8, 0x600, 10 * 8, 8, 2048, 0)
    got = tp._cut_dsa_ops(10, 5, 1664)
    assert got == ops[2:4] + [mtp], (has, got)
tp.ring_cut, tp.b.snapshot_has_mtp = False, (lambda: True)
assert tp._mtp_ring_cut() is False
tp.ring_cut = True
tp.b.snapshot_has_mtp, tp._mtp_ix = (lambda: False), None
order.clear()
assert refused(lambda: tp.prefill(tok, slot=5, chunk_start=1024, n_valid=700, snap_at=3072, cut_snap=2))
tp.kda_snapshot = False
assert refused(lambda: tp.prefill(tok, slot=5, chunk_start=1024, n_valid=700, snap_at=1664, cut_snap=2))
tp.kda_snapshot, tp.ring_cut = True, False  # sparse_dsa layers without GLM53_STACK_PREFIX_CUT: no ring at the cut
assert refused(lambda: tp.prefill(tok, slot=5, chunk_start=1024, n_valid=700, snap_at=1664, cut_snap=2))
assert order == []

# ---- 4. StackBackend.prefill_chunk -> _prefill_chunk_tp -> TPPrefill.prefill: cut_snap passes through (and only when
#         given: the knob-off call is the served one); the decode-step prefill refuses it
got = []
sb = object.__new__(STM.StackBackend)
kvo = SimpleNamespace(extra={})
sb.tpp = SimpleNamespace(kv=kvo, sio=object(), nohead_ready=lambda s, n: True,
                         prefill=lambda tokens, **k: (got.append(k), 1024)[1])
sb._mtp_prefill_chunk = lambda *a: None
sb.counters = dict(prefill_tokens=0)
kw = dict(kv_cache=kvo, slot=5, chunk_start=1024, n_valid=700, logits_rows="none", io="io")
sb.prefill_chunk(tok, snap_at=1664, cut_snap=2, **kw)
sb.prefill_chunk(tok, **kw)
assert got[0]["cut_snap"] == 2 and got[0]["snap_at"] == 1664 and "cut_snap" not in got[1], got
sb.tpp = None
assert refused(lambda: sb.prefill_chunk(tok, snap_at=1664, cut_snap=2, **kw))

# ---- 5. the DSA ring AT the cut (GLM53_STACK_PREFIX_CUT): the slot's ring is the one the same pass rewrote for its
#         END, so an entry that copied it would differ from a prefill ended at P in every sparse_dsa layer's ring
#   5a. dsa_ring_rows == the chunk-end ring-rows rule written out inline (knob off: the same ring rows); at the cut it
#       selects what a chunk that ended at P writes (positions P-4..P-1), not the pass end's
def ring_rows_inline(chunk_start, n_valid, c):  # the chunk-end ring rows, written out
    end = chunk_start + n_valid
    rr = torch.full((1, 32), c, dtype=torch.int32)
    base = 4 * (end // 4)
    for j in range(4):
        pos = base + j if base + j < end else base - 4 + j
        if 0 <= pos - chunk_start < n_valid:
            rr[0, j] = pos - chunk_start
    return rr


for c in (128, 1024, 2048, 8192):
    for s0 in (0, 128, 32768):
        for n in {1, 2, 3, 4, 5, 127, 128, c // 2 + 3, c - 1, c}:
            assert torch.equal(PT.dsa_ring_rows(s0, s0 + n, n, c), ring_rows_inline(s0, n, c)), (c, s0, n)
cut_rows = PT.dsa_ring_rows(32768, 34304, 34304 - 32768, 2048)  # the gate: A's tail [32768, 34467), P 34304
assert torch.equal(cut_rows, ring_rows_inline(32768, 34304 - 32768, 2048))  # == B_ref's last piece [32768, 34304)
assert cut_rows[0, :4].tolist() == [1532, 1533, 1534, 1535] and bool((cut_rows[0, 4:] == 2048).all())
assert ring_rows_inline(32768, 34467 - 32768, 2048)[0, :4].tolist() == [1696, 1697, 1698, 1695]  # the pass end's


#   5b. the replay's ring writes on torch stand-ins -- the REAL write_ring / _ring_src / _ring_to / _cut_dsa_ops, with
#       page_gather and SlotOps as tile-page copies: A's pass [s, e) carrying the cut P writes the ring cut scratch,
#       _cut_dsa_ops copies it into the entry, which then equals B_ref's slot ring after its chunk [s, P) bitwise; the
#       slot's ring (a copy from the slot, the negative control) does not; a batched program (_ring_cut_now False) and
#       knob off (no scratch / no input) write the served ring only
class Buf:  # a TILE-layout DRAM tensor [rows, 1, 32, 256]: page p = row p // 8, column tile p % 8
    def __init__(self, addr, t):
        self.t, self.addr, self.shape, self.padded_shape = t, addr, tuple(t.shape), tuple(t.shape)

    def buffer_address(self):
        return self.addr

    def page(self, p):
        return self.t[p // 8, 0, :, (p % 8) * 32 : (p % 8 + 1) * 32]


def page_gather(src, table, dst, n_pages, tiles_per_page, ncores=16, scatter=False, **k):
    assert scatter and tiles_per_page == 1 and n_pages == PT.RING_TILES == 8
    for i in range(n_pages):  # scatter: dst page table[i] <- src tile i
        dst.page(int(table[0, i])).copy_(src[0, 0, :, i * 32 : (i + 1) * 32])


T5 = SimpleNamespace(**vars(T_))
T5.pad = lambda t, pads, value: torch.nn.functional.pad(t, (pads[1][0], pads[1][1], pads[0][0], pads[0][1]), value=value)
T5.embedding = lambda idx, table, layout=None, dtype=None: table[idx.long()]
real_pg, PT.page_gather, PT.ttnn = PT.page_gather, page_gather, T5
s, c, P, e = 1024, 512, 1024 + 256, 1024 + 299  # e as 34,467: the pass ends inside a pool, its ring rows wrap
KG = torch.randn(e + 64, 256, generator=g_)  # every position's [k | g] (fp32, as _kg_rm)


def kg_pass(start, n_valid):  # one replay's [k | g] rows: its valid rows' positions, garbage padding rows
    rows = torch.randn(c, 256, generator=g_) * 100
    rows[:n_valid] = KG[start : start + n_valid]
    return rows.reshape(1, 1, c, 256)


ring, scr = Buf(0x400, torch.zeros(11, 1, 32, 256, dtype=bf)), Buf(0x500, torch.zeros(1, 1, 32, 256, dtype=bf))
bufs = {0x400: ring, 0x500: scr}
pages = lambda slot: torch.arange(8).reshape(1, -1) + 8 * slot  # noqa: E731
ix = object.__new__(PT.DsaIndexer)
ix.ring, ix.ring_cut = ring, scr
ix.tpp = SimpleNamespace(_ring_cut_now=True, ring_cut_pages=torch.arange(8).reshape(1, -1))
SA, SR, ENT = 0, 2, 8  # A's slot, B_ref's slot, pool entry 0 (virtual slot 8)
ix.write_ring(kg_pass(s, e - s), SimpleNamespace(ring_rows=PT.dsa_ring_rows(s, e, e - s, c), ring_pages=pages(SA),
                                                  cut_ring_rows=PT.dsa_ring_rows(s, P, P - s, c)), c)  # fmt: skip
tp5 = object.__new__(PT.TPPrefill)
tp5.layers, tp5._mtp_ix, tp5.kv = [SimpleNamespace(kind=SPARSE_DSA, mla=SimpleNamespace(idx=ix))], None, None
tp5.b = SimpleNamespace(_dsa_ops=lambda kv, dst, src, upto=None: [(1, 0x400, src * 8, 0x400, dst * 8, 8, 2048, 0)])


def slot_ops(ops):  # SlotOps kind 1: n pages from (src, page) to (dst, page)
    for kind, sa, so, da, do_, n, nbytes, _ in ops:
        assert kind == 1 and nbytes == 2048
        for k in range(n):
            bufs[da].page(do_ + k).copy_(bufs[sa].page(so + k).clone())


cut_ops = tp5._cut_dsa_ops(ENT, SA, P)
assert cut_ops == [(1, 0x500, 0, 0x400, ENT * 8, 8, 2048, 0)], cut_ops
slot_ops(cut_ops)
# B_ref: a prefill that ENDED at P -- its last chunk [s, P) in the same bucket (other padding rows), no cut
ci_r = SimpleNamespace(ring_rows=PT.dsa_ring_rows(s, P, P - s, c), ring_pages=pages(SR),
                       cut_ring_rows=torch.full((1, 32), c))  # fmt: skip
ix.write_ring(kg_pass(s, P - s), ci_r, c)
i16 = lambda t: t.contiguous().view(torch.int16)  # noqa: E731
ref = ring.t[SR]
assert torch.equal(i16(ring.t[ENT]), i16(ref)), "the in-pass entry's ring != the ring of a prefill ended at P"
assert torch.equal(ref[0, :4], KG[P - 4 : P].to(bf)) and not bool(ref[0, 4:].any())  # rows 0..3 = positions P-4..P-1
assert torch.equal(ring.t[SA][0, :4], KG[[e - 3, e - 2, e - 1, e - 4]].to(bf))  # the slot: the pass end's ring ...
assert not torch.equal(i16(ring.t[SA]), i16(ref))  # ... which a copy from the slot would put into the entry
calls = []
PT.page_gather = lambda src, table, dst, *a, **k: calls.append(dst.addr)
ix.tpp._ring_cut_now = False  # a batched / packed program (never carries a cut)
ix.write_ring(kg_pass(s, P - s), ci_r, c)
ix.tpp._ring_cut_now = True
ix.write_ring(kg_pass(s, P - s), SimpleNamespace(ring_rows=ci_r.ring_rows, ring_pages=ci_r.ring_pages,
                                                  cut_ring_rows=None), c)  # fmt: skip  # knob off: no input
ix.ring_cut = None  # knob off: no scratch
ix.write_ring(kg_pass(s, P - s), ci_r, c)
assert tp5._cut_dsa_ops(ENT, SA, P) == [(1, 0x400, SA * 8, 0x400, ENT * 8, 8, 2048, 0)]  # no scratch: the slot's
ix.ring_cut = scr
ix.write_ring(kg_pass(s, P - s), ci_r, c)  # armed: the served write + the cut's
assert calls == [0x400, 0x400, 0x400, 0x400, 0x500], calls
PT.page_gather, PT.ttnn = real_pg, real_ttnn

# ---- 6. TPPrefill.forward (the per-request program, captured per bucket) arms the ring cut write around its layers and
#         the MTP fill and disarms it before the head; knob off: never armed
seen = []
tf = object.__new__(PT.TPPrefill)
tf.ring_cut, tf._ring_cut_now, tf.sio, tf._probe, tf.persistent, tf.mtp_mode = True, False, None, {}, set(), "trace"
tf.layers = [SimpleNamespace(L=3), SimpleNamespace(L=7)]
tf.chunk_inputs, tf.mode, tf.pad_inputs, tf.embed = (lambda c: "ci"), (lambda c: "sp"), (lambda k, r: None), (lambda ci: "x")
tf.layer = lambda li, x, ci, sp: (seen.append(("layer", li, tf._ring_cut_now)), x)[1]
tf._mtp_fill = lambda x, c, sp, ci: seen.append(("mtp", tf._ring_cut_now))
tf.forward(1024, head=False)
assert seen == [("layer", 0, True), ("layer", 1, True), ("mtp", True)] and tf._ring_cut_now is False, seen
seen.clear()
tf.ring_cut = False
tf.forward(1024, head=False)
assert seen == [("layer", 0, False), ("layer", 1, False), ("mtp", False)] and tf._ring_cut_now is False, seen
print("CUT_OK")
"""


class _MockHostTierBackend(_MockPrefixBackend):
    """+ the host tier's device side: export_snapshot / import_snapshot of a pool entry (virtual slot max_batch + k) as
    a token-list tensor blob, recorded"""

    def __init__(self, max_batch: int):
        super().__init__(max_batch)
        self.exports: list = []
        self.imports: list = []

    def ensure_state_export(self, kv) -> bool:
        return True  # (StackBackend: the KDA pack + DSA row staging, allocated before the first capture)

    def export_snapshot(self, kv, entry: int, n_tokens=None):
        self.exports.append((int(entry), n_tokens))
        return {"state": torch.tensor(list(kv.state[self.max_batch + int(entry)]), dtype=torch.int64)}

    def import_snapshot(self, kv, entry: int, states) -> None:
        self.imports.append(int(entry))
        kv.state[self.max_batch + int(entry)] = [int(t) for t in states["state"].tolist()]


def test_prefix_cache_host_tier_spill_restore_and_dominated(monkeypatch):
    """GLM53_PREFIX_HOST_BYTES: a full pool spills its least recently used entry to the host tier instead of dropping
    it; a hit on a host entry (its pages resident) is confirmed, imported into a free device entry before the prefill
    and attached -- the same first token as a cold prefill; above the head a conversation turn's snapshot becomes
    DOMINATED once its next turn snapshots past it and is then the first victim, dropped (never spilled)."""
    monkeypatch.setattr(gvs, "PREFIX_CACHE", True)
    monkeypatch.setenv("GLM53_PREFIX_HOST_BYTES", str(1 << 30))
    monkeypatch.setenv("GLM53_PREFIX_SPILL_MIN", "0")
    backend = _MockHostTierBackend(B)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    # GLM53_STACK_SPEC_TIMING's wrappers (the module installs them at import with the env set; here on a subclass):
    # every prefill piece's label, to check where the host-tier spills land
    timed = gvs._install_spec_timing(type("TimedStack", (GLM53StackForCausalLM,), {}))
    ad = timed(gen, B, SEQ)
    tm = ad._spec_timing = gvs._SpecTiming()
    labels, add0 = [], tm.add
    tm.add = lambda label, dt: (labels.append(label), add0(label, dt))[1]
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    pc = ad.prefix
    assert pc.host and pc.store.host_bytes == 1 << 30 and pc.store.spill_fn is not None
    doc = _prompt(256, 5)
    a, b = doc + _prompt(40, 50), doc + _prompt(30, 20)
    row_a = _blocks(0, len(a))
    _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])
    ad.release_request(0)
    key128, key256 = pc.store.key(a, 128), pc.store.key(a, 256)
    # ---- C (384 tokens of another document) needs three entries: A's 128 and 256 (LRU) are spilled, not dropped
    c = _prompt(384, 9) + _prompt(10, 33)
    _prefill_steps(ad, kv, c, _blocks(1, len(c)), slot=1, ends=[128, 256, 384, len(c)])
    ad.release_request(1)
    assert pc.store.entries[key128].tier == "host" and pc.store.entries[key256].tier == "host"
    assert [x[0] for x in backend.exports] == [0, 1] and pc.stats["spills"] == 2
    assert labels.count("spill") == 2 and "spill_r" not in labels and "restore" not in labels  # (the attach plan's)
    assert pc.store.host_used == sum(e.bytes for e in pc.store.entries.values() if e.tier == "host") > 0
    # ---- B: vLLM proposes A's 4 cached blocks; the host entry at 256 is confirmed (its pages are resident) ...
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256 and pc.stats["confirmed_host"] == 1
    # ... and restored into a device entry (C's least recently used 128 spills for it) before B's prefill attaches it
    row_b = row_a[:4] + _blocks(2, len(b))[4:]
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[2]
    e256 = pc.store.entries[key256]
    assert e256.tier == "device" and backend.imports == [e256.device_entry] == [2]
    assert backend.state_io[-1] == (g, 256, 2, None)  # the suffix only, from the restored entry
    assert kv.state[g] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB
    assert pc.stats["restores"] == 1 and pc.stats["attaches"] == 1 and pc.stats["fallbacks"] == 0
    assert pc.store.entries[pc.store.key(c, 128)].tier == "host" and pc.stats["spills"] == 3
    # the restore ran inside B's attach plan, and the spill its own reserve triggered counts as the restore's
    assert labels.count("restore") == 1 and labels.count("spill_r") == 1 and labels.count("spill") == 2
    assert labels.index("spill_r") < labels.index("restore") < len(labels) - 1 - labels[::-1].index("plan")
    assert tm.ph["restore"] >= tm.ph["spill_r"]
    ad.release_request(2)
    # ---- dominated: above the head (128 here) a conversation turn's snapshot is superseded by its next turn's
    pc.head = 128
    d1 = _prompt(300, 61)
    row_d = _blocks(3, 520)
    _prefill_steps(ad, kv, d1, row_d, slot=3, ends=[128, 256, len(d1)])
    ad.release_request(3)
    kd256 = pc.store.key(d1, 256)
    assert kd256 in pc.store.entries and not pc.store.entries[kd256].dominated
    d2 = d1 + _prompt(150, 70)  # the next turn: 450 tokens, resumes at 256, snapshots at 384
    assert ad.confirm_prefix_cache_hit(d2, [], 256) == 256
    start = 256
    for end in (384, len(d2)):
        ad.prefill_forward(_history([d2[:end]]), page_table=_table([row_d[: -(-end // BLOCK_SIZE)]], 1), kv_cache=kv,
                           prompt_lens=[end], start_pos=[start], empty_slots=[0],
                           sampling_params=_greedy(1) if end == len(d2) else None)  # fmt: skip
        start = end
    assert pc.store.entries[kd256].dominated and pc.stats["dominated"] == 1
    assert pc.store.key(d2, 384) in pc.store.entries and pc.stats["attaches"] == 2
    ad.release_request(0)
    # the dominated 256 is the first victim -- dropped, no export -- ahead of the older D 128
    n_exp = len(backend.exports)
    ent = pc.store.reserve_device()
    assert ent is not None and kd256 not in pc.store.entries and len(backend.exports) == n_exp
    assert pc.store.stats["dropped_dominated"] == 1 and pc.store.stats["evicted_dominated"] == 1
    assert pc.store.key(d1, 128) in pc.store.entries
    pc.store.unreserve(ent)
    rep = ad.prefix.report()
    assert rep["host_used"] > 0 and rep["spilled"] == pc.stats["spills"] and rep["restores"] == 1
    # ---- GLM53_STACK_PREFIX_KEEP_PREV (F44): E's next turn supersedes the 256 it attached -> KEPT (not dominated);
    #      a turn that rewrites E2's tail (shares 300 < 384 tokens) resumes at the kept 256 instead of the head 128
    pc.keep_prev = True
    e1 = _prompt(300, 101)
    row_e = [1 + 3 * BPS + 12 + j for j in range(8)]  # unused blocks of request 3's pool
    _prefill_steps(ad, kv, e1, row_e, slot=3, ends=[128, 256, len(e1)])
    ad.release_request(3)
    ke256 = pc.store.key(e1, 256)
    e2 = e1 + _prompt(150, 7)
    assert ad.confirm_prefix_cache_hit(e2, [], 256) == 256
    start = 256
    for end in (384, len(e2)):
        ad.prefill_forward(_history([e2[:end]]), page_table=_table([row_e[: -(-end // BLOCK_SIZE)]], 1), kv_cache=kv,
                           prompt_lens=[end], start_pos=[start], empty_slots=[3],
                           sampling_params=_greedy(1) if end == len(e2) else None)  # fmt: skip
        start = end
    ad.release_request(3)
    e256 = pc.store.entries[ke256]
    assert e256.kept_prev and not e256.dominated and pc.stats["keep_prev_kept"] == 1
    assert pc.prev_of == {pc.store.key(e2, 384): ke256}
    e3 = e2[:300] + _prompt(150, 111)  # the rewritten tail: vLLM proposes its 4 shared full blocks (256)
    row_e3 = row_e[:4] + [1 + 3 * BPS + 20 + j for j in range(4)]
    assert ad.confirm_prefix_cache_hit(e3, [], 256) == 256
    n = len(backend.state_io)
    start = 256
    for end in (384, len(e3)):
        out = ad.prefill_forward(_history([e3[:end]]), page_table=_table([row_e3[: -(-end // BLOCK_SIZE)]], 1),
                                 kv_cache=kv, prompt_lens=[end], start_pos=[start], empty_slots=[3],
                                 sampling_params=_greedy(1) if end == len(e3) else None)  # fmt: skip
        start = end
    g = ad._alias[3]
    assert backend.state_io[n][1] == 256 and backend.state_io[n][2] is not None  # attached the kept 256
    assert kv.state[g] == e3 and int(out[0][0, 0]) == (e3[-1] + 1) % VOCAB and pc.stats["keep_prev_hits"] == 1
    ad.release_request(3)
    # one kept snapshot per chain: E3's 384 keeps the 256 again; E2's 384 (the abandoned tail) stays an LRU entry
    assert pc.prev_of[pc.store.key(e3, 384)] == ke256 and pc.stats["keep_prev_kept"] == 2
    # the device victim order: unread dominated, then unread kept, then LRU; a kept one below keep_prev_min is
    # dropped (no export), from it on spilled
    victim = pc.store._device_victim()
    assert victim.dominated or victim.kept_prev
    pc.store.keep_prev_min = 1 << 30
    n_exp, held = len(backend.exports), []
    while ke256 in pc.store.entries and pc.store.entries[ke256].tier == "device":
        held.append(pc.store.reserve_device())
        assert held[-1] is not None
    assert ke256 not in pc.store.entries and pc.store.stats["dropped_kept_prev"] == 1
    assert len(backend.exports) == n_exp  # (dominated victims are dropped too: no export)
    for ent in held:
        pc.store.unreserve(ent)
    # GLM53_STACK_SPEC_TIMING's prefill split: the restore (with the spills its own reserve triggered) and the plan's
    # other spills come out of the attach plan
    line = gvs._SpecTiming.split(dict(plan=0.010, restore=0.004, spill_r=0.001, spill=0.003), 0.010, 1)
    assert line.startswith("attach plan 3.0 (host-tier restore 4.0, of it spills 1.0) + spills 3.0 + page rows 0.0")


def test_prefix_cache_no_host_tier_without_the_env(monkeypatch):
    """GLM53_PREFIX_HOST_BYTES unset (or a backend without export / import): no host tier -- the pool drops its LRU
    entry as before"""
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    assert not ad.prefix.host and ad.prefix.store.host_bytes == 0 and ad.prefix.store.spill_fn is None
    monkeypatch.setenv("GLM53_PREFIX_HOST_BYTES", str(1 << 30))
    pc2 = gvs.StackPrefixCache(gen, kv, B)  # the plain prefix mock cannot stage an export (ensure_state_export)
    assert not pc2.host and pc2.store.spill_fn is None


# ------------------------------------------------------------------------------- image input (GLM53_STACK_MM)
MM_WIDTH = 8  # the mock's feature width (the generator never looks at it)


def _img_rows(positions) -> torch.Tensor:
    """feature rows whose first value names the prompt position they belong to (the mock's ledger shows it)"""
    pos = torch.as_tensor(positions, dtype=torch.int64)
    return pos.to(torch.bfloat16)[:, None].expand(-1, MM_WIDTH).contiguous()


def _mm_prompt(n: int, lo: int, hi: int, base: int) -> list[int]:
    """an n-token text prompt whose positions [lo, hi) are the image placeholder run"""
    return [IMAGE_TOKEN_ID if lo <= i < hi else t for i, t in enumerate(_prompt(n, base))]


def _ledger(prompt: list[int], lo: int, hi: int) -> list:
    """what the mock's slot state holds after the prompt: text ids, ("img", position) on the image rows"""
    return [("img", i) if lo <= i < hi else t for i, t in enumerate(prompt)]


def _mm_generator():
    backend = _MockStackBackend(B)
    return backend, Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)


def test_generator_stages_image_rows_per_planned_chunk():
    """generate_batch(mm=...): an image run straddling the 128-token chunk boundary -- each planned chunk stages ITS
    rows (in order, before its replay) into the extra rows and its image positions take the ids VOCAB + j; text ids are
    untouched. The refusals: positions outside the prompt, a feature row count
    that is not the position count, more image rows in one chunk than extra rows, a backend without extra rows."""
    backend, gen = _mm_generator()
    lo, hi = 100, 160
    p = _mm_prompt(200, lo, hi, 7)
    pos = torch.arange(lo, hi)
    out = gen.generate_batch([p], 1, mm=[(pos, _img_rows(pos))])  # (the mock models no generator-owned decode)
    assert out == [[(p[-1] + 1) % VOCAB]]
    assert [c[1:3] for c in backend.chunks] == [(0, 128), (128, 72)]
    assert [(k, r[:, 0].tolist()) for k, r in backend.mm_stages] == [
        (0, list(range(100, 128))),  # chunk 0's rows, staged before chunk 0 ran
        (1, list(range(128, 160))),  # chunk 1's rows, after chunk 0, before chunk 1
    ]
    want0 = torch.tensor(p[:128])
    want0[100:128] = VOCAB + torch.arange(28)
    want1 = torch.tensor(p[128:200])
    want1[:32] = VOCAB + torch.arange(32)
    assert torch.equal(backend.chunk_ids[0], want0) and torch.equal(backend.chunk_ids[1], want1)
    assert gen._own_binding().kv_cache.state[0][:200] == _ledger(p, lo, hi)
    assert gen.counters["mm_chunks"] == 2 and gen.counters["mm_rows"] == 60
    # refusals
    with expect_error(ValueError, "outside its"):
        gen.generate_batch([p], 1, mm=[(torch.tensor([250]), _img_rows([250]))])
    with expect_error(ValueError, "one \\[hidden\\] row each"):
        gen.generate_batch([p], 1, mm=[(pos, _img_rows(pos)[:10])])
    backend2, gen2 = _mm_generator()
    big = torch.arange(10, 110)  # 100 image rows inside the first 128-token chunk > the mock's 64 extra rows
    with expect_error(ValueError, "64 extra rows"):
        gen2.generate_batch([_mm_prompt(200, 10, 110, 3)], 1, mm=[(big, _img_rows(big))])
    backend3, gen3 = _mm_generator()
    backend3.mm_extra_rows = 0  # the text build (GLM53_STACK_MM off)
    with expect_error(ValueError, "GLM53_STACK_MM=1"):
        gen3.generate_batch([p], 1, mm=[(pos, _img_rows(pos))])
    assert backend3.chunks == []  # refused before any chunk ran


def test_image_prompts_join_packed_replays_not_batched_ones(monkeypatch):
    """A batched admission (generate_batch) takes the text prompts only -- the image prompt runs the per-user path.
    A packed replay (prefill_forward: the packed step, and the fresh packed admission of a backend without head-less
    segments, as StackBackend) takes image prompts too: ONE stage of the group's image rows in segment order before
    the replay, each segment's image positions remapped to its own rows' ids (VOCAB + offset), the call's token
    history untouched; a continuation's image positions are remapped chunk-local, and the row at its end (the MTP
    fill's) is not staged. A group closes at the extra rows (the next image starts the next group); an image whose rows
    exceed the extra rows or whose slot has an MTP-cache fill armed runs the per-user path, and the packed step still
    packs the rows after it."""
    backend, gen = _mm_generator()
    calls = []

    def batch_tp(reqs, *, kv_cache, io, sample=None):
        calls.append(("batch", [int(slot) for _, slot, _ in reqs]))
        firsts = []
        for ids, slot, n in reqs:
            kv_cache.state[slot] = [int(t) for t in ids[:n].tolist()]
            nxt = (int(ids[n - 1]) + 1) % VOCAB
            io.tokens.t[slot], io.sampled.t[slot] = nxt, nxt
            firsts.append(nxt)
        return firsts

    backend.prefill_batch_size = lambda: (128, 2)
    backend.prefill_batch_tp = batch_tp
    lo, hi = 20, 40
    texts = [_prompt(50, 1), _prompt(60, 2)]
    img = _mm_prompt(70, lo, hi, 3)
    pos = torch.arange(lo, hi)
    out = gen.generate_batch([texts[0], img, texts[1]], 1, mm=[None, (pos, _img_rows(pos)), None])
    assert calls == [("batch", [0, 2])]  # the two text prompts in one replay, the image prompt alone
    assert backend.chunks == [(1, 0, 70, "last", True)]
    assert gen._own_binding().kv_cache.state[1] == _ledger(img, lo, hi)
    assert out == [[(texts[0][-1] + 1) % VOCAB], [(img[-1] + 1) % VOCAB], [(texts[1][-1] + 1) % VOCAB]]

    def packed_gen(sizes, caps, armed=()):
        """a generator over a packed-replay backend -> (backend, gen, kv, packed slot groups, packed segment ids)"""
        backend, gen = _mm_generator()
        packed, seg_ids = [], []

        def packed_tp(reqs, *, kv_cache, io, t, sample=None, starts=None, heads=None):
            packed.append([int(slot) for _, slot, _ in reqs])
            seg_ids.append([ids[:n].clone() for ids, _, n in reqs])
            firsts = []
            for j, (ids, slot, n) in enumerate(reqs):
                st = 0 if starts is None else starts[j]
                row = [x if x < VOCAB else ("img", int(backend.mm_table[x - VOCAB][0])) for x in ids[:n].tolist()]
                kv_cache.state[slot] = kv_cache.state[slot][:st] + row
                nxt = ((row[-1] if isinstance(row[-1], int) else row[-1][1]) + 1) % VOCAB
                io.tokens.t[slot], io.sampled.t[slot] = nxt, nxt
                firsts.append(nxt)
            return firsts

        backend.prefill_packed_caps = lambda: caps
        backend.prefill_packed_sizes = lambda: sizes
        backend.prefill_packed_tp = packed_tp
        if armed:
            backend.mtp_armed_ids = lambda s: torch.zeros(8, dtype=torch.int64) if s in armed else None
        kv = gen.allocate_kv_cache(B, SEQ, num_blocks=NUM_BLOCKS, null_block=0)
        gen.warmup(kv, capture=True)
        return backend, gen, kv, packed, seg_ids

    def call(gen, kv, prompts, runs, starts=None, ends=None):
        """prefill_forward of the chunks prompts[i][starts[i]:ends[i]] (row i in slot i; runs = {row: (lo, hi)} image
        runs, every row of a run passed: more than the adapter's rows inside the chunk, the generator drops the others)
        -> first tokens; the call's ids stay untouched"""
        st = starts or [0] * len(prompts)
        en = ends or [len(q) for q in prompts]
        toks = _history([q[s_:e_] for q, s_, e_ in zip(prompts, st, en)])
        hist = toks.clone()
        got = gen.prefill_forward(
            toks,
            page_table=trim_page_rows(_table([_blocks(i, len(q)) for i, q in enumerate(prompts)], len(prompts))),
            kv_cache=kv,
            prompt_lens=[e_ - s_ for s_, e_ in zip(st, en)],
            start_pos=st,
            empty_slots=list(range(len(prompts))),
            sampling_params=[SamplingParams()] * len(prompts),
            mm_rows={i: (torch.arange(a, z), _img_rows(torch.arange(a, z))) for i, (a, z) in runs.items()},
        )
        assert torch.equal(toks, hist)  # (the remap works on copies)
        return got

    def run(prompts, runs, sizes, caps, armed=()):
        """one prefill_forward of whole prompts -> (backend, gen, packed slot groups, packed segment ids); checks the
        first tokens and every slot's ledger"""
        backend, gen, kv, packed, seg_ids = packed_gen(sizes, caps, armed)
        got = call(gen, kv, prompts, runs)
        assert got.tolist() == [(q[-1] + 1) % VOCAB for q in prompts]
        for i, q in enumerate(prompts):
            a, z = runs.get(i, (0, 0))
            assert kv.state[i] == _ledger(q, a, z), i
        return backend, gen, packed, seg_ids

    def remapped(q, a, z, first):
        want = torch.tensor(q, dtype=torch.int64)
        want[a:z] = first + torch.arange(z - a)
        return want

    # the packed step (continuation + head-less segments): the image row joins the text rows' replay
    cont = {"continuation": True, "no_head": True}
    backend, gen, packed, seg_ids = run([texts[0], img, texts[1]], {1: (lo, hi)}, [(256, 4)], cont)
    assert packed == [[0, 1, 2]] and backend.chunks == []
    assert [(k, r[:, 0].tolist()) for k, r in backend.mm_stages] == [(0, list(range(lo, hi)))]
    assert torch.equal(seg_ids[0][1], remapped(img, lo, hi, VOCAB))
    assert gen.counters["mm_packed_segments"] == 1 and gen.counters["mm_rows"] == hi - lo
    # ... in chunks [0, 64) then [64, end): the run [40, 110) crosses the first end; each call stages its chunk's rows
    # only (row 64 is the MTP fill's), remapped chunk-local
    t2, t3, long_img = _prompt(100, 8), _prompt(120, 9), _mm_prompt(150, 40, 110, 7)
    backend, gen, kv, packed, seg_ids = packed_gen([(256, 4)], cont)
    prompts = [t2, long_img, t3]
    call(gen, kv, prompts, {1: (40, 110)}, ends=[64] * 3)
    got = call(gen, kv, prompts, {1: (40, 110)}, starts=[64] * 3)
    assert packed == [[0, 1, 2], [0, 1, 2]] and backend.chunks == []
    assert [(k, r[:, 0].tolist()) for k, r in backend.mm_stages] == [
        (0, list(range(40, 64))),
        (0, list(range(64, 110))),
    ]
    assert torch.equal(seg_ids[0][1], remapped(long_img[:64], 40, 64, VOCAB))
    assert torch.equal(seg_ids[1][1], remapped(long_img[64:], 0, 46, VOCAB))
    assert got.tolist() == [(q[-1] + 1) % VOCAB for q in prompts]
    assert kv.state[1] == _ledger(long_img, 40, 110) and kv.state[0] == t2 and kv.state[2] == t3
    # an image row that cannot pack (an armed MTP fill) is skipped: the text rows after it still pack
    backend, gen, packed, seg_ids = run([img, texts[0], texts[1]], {0: (lo, hi)}, [(256, 4)], cont, armed={0})
    assert packed == [[1, 2]] and backend.chunks == [(0, 0, 70, "last", True)]
    # the fresh packed admission (StackBackend's caps: no head-less segments): two images, ONE stage in segment order
    img_b = _mm_prompt(90, 10, 50, 4)
    fresh = {"fresh": True, "continuation": False, "headless": False}
    backend, gen, packed, seg_ids = run([texts[0], img, img_b, texts[1]], {1: (lo, hi), 2: (10, 50)}, [(512, 4)], fresh)
    assert packed == [[0, 1, 2, 3]] and backend.chunks == []
    assert [r[:, 0].tolist() for _, r in backend.mm_stages] == [list(range(lo, hi)) + list(range(10, 50))]
    assert torch.equal(seg_ids[0][1], remapped(img, lo, hi, VOCAB))
    assert torch.equal(seg_ids[0][2], remapped(img_b, 10, 50, VOCAB + hi - lo))
    assert gen.counters["mm_packed_segments"] == 2 and gen.counters["mm_rows"] == 60
    # 40 + 40 image rows > the 64 extra rows: the second image starts the next group (one stage per replay)
    img_c = _mm_prompt(80, 30, 70, 5)
    backend, gen, packed, seg_ids = run(
        [texts[0], img_b, img_c, texts[1]], {1: (10, 50), 2: (30, 70)}, [(512, 4)], fresh
    )
    assert packed == [[0, 1], [2, 3]] and backend.chunks == []
    assert [(k, r[:, 0].tolist()) for k, r in backend.mm_stages] == [(0, list(range(10, 50))), (0, list(range(30, 70)))]
    assert torch.equal(seg_ids[1][0], remapped(img_c, 30, 70, VOCAB))
    # an MTP-cache fill armed for the image's slot: the per-user path (it points the fill at the staged rows)
    backend, gen, packed, seg_ids = run([texts[0], img, texts[1]], {1: (lo, hi)}, [(256, 4)], fresh, armed={1})
    assert packed == [[0, 2]] and backend.chunks == [(1, 0, 70, "last", True)]
    # 80 image rows > the 64 extra rows: the per-user path, which stages them per planned chunk (38 + 42)
    big = _mm_prompt(230, 90, 170, 6)
    backend, gen, packed, seg_ids = run([texts[0], big, texts[1]], {1: (90, 170)}, [(512, 4)], fresh)
    assert packed == [[0, 2]] and [c[:3] for c in backend.chunks] == [(1, 0, 128), (1, 128, 102)]
    assert [r.shape[0] for _, r in backend.mm_stages] == [38, 42] and "mm_packed_segments" not in gen.counters
    # the packed step past the extra rows (40 + 40 > 64): the second image is skipped, the text row after it joins
    backend, gen, packed, seg_ids = run([img_b, img_c, texts[1]], {0: (10, 50), 1: (30, 70)}, [(512, 4)], cont)
    assert packed == [[0, 2]] and [c[:3] for c in backend.chunks] == [(1, 0, 80)]
    assert [r[:, 0].tolist() for _, r in backend.mm_stages] == [list(range(10, 50)), list(range(30, 70))]


def test_multimodal_class_declaration_with_and_without_vllm(monkeypatch):
    """GLM53StackForConditionalGeneration: the text adapter + SupportsMultiModal + the upstream processor registration
    (a fake vLLM api here); the text class stays text-only. Without vLLM (this host) the module-level class is the plain
    declaration with the same flags, reachable through MM_ADAPTER_TARGET. Its construction refuses a backend with fewer
    extra embedding rows than the prefill chunk (a chunk of image or video rows would fail inside the engine step)."""
    plain = declare_multimodal_class(None)
    assert issubclass(plain, GLM53StackForCausalLM) and plain.supports_multimodal is True
    assert GLM53StackForCausalLM.supports_multimodal is False
    assert plain.__name__ == plain.__qualname__ == "GLM53StackForConditionalGeneration"
    assert plain.get_placeholder_str("image", 0) == "<|begin_of_image|><|image|><|end_of_image|>"
    assert plain.get_placeholder_str("video", 0) == "<|begin_of_video|><|video|><|end_of_video|>"
    with expect_error(ValueError, "Only image or video"):
        plain.get_placeholder_str("audio", 0)
    # the text class's capabilities, with prefill_next_token_ids always on (the plugin marks an image prompt's
    # intermediate chunks: _mm_plan holds them on the grid, with or without speculation)
    assert plain.model_capabilities == {
        **GLM53StackForCausalLM.model_capabilities,
        "prefill_next_token_ids": True,
        "supports_chunked_multimodal_input": True,
    }
    assert plain.decode_input_update_contract == 1 and plain.mm_encoder is None

    class SupportsMultiModal:
        supports_multimodal = True

    seen = {}

    def register_processor(cls):
        seen["cls"] = cls
        cls._processor_factory = "glm5next"
        return cls

    mm = declare_multimodal_class(
        SimpleNamespace(SupportsMultiModal=SupportsMultiModal, register_processor=register_processor)
    )
    assert seen["cls"] is mm and mm._processor_factory == "glm5next"
    assert issubclass(mm, SupportsMultiModal) and issubclass(mm, GLM53StackForCausalLM)
    mod, _, name = gvs.MM_ADAPTER_TARGET.partition(":")
    assert getattr(importlib.import_module(mod), name) is gvs.GLM53StackForConditionalGeneration
    assert gvs.GLM53StackForConditionalGeneration.supports_multimodal is True
    assert "vllm" not in sys.modules  # the host declaration never imported vLLM (its platform plugins import ttnn)

    # the warm-up: one extra embedding row per prefill chunk token at least, checked once the chunk is final (the
    # backend's prefill_chunk_tokens is PREFILL_CHUNK until the preparation attaches the TP prefill's buckets)
    class LateChunk(_MockStackBackend):
        def prepare_prefill(self, kv):
            super().prepare_prefill(kv)
            self.prefill_chunk_tokens = 256

    for rows, ok in ((256, True), (128, False)):
        backend = LateChunk(B)
        backend.mm_extra_rows = rows  # (128: one row per token of the chunk before the preparation)
        if ok:
            _mm_adapter(backend=backend)
        else:
            with expect_error(RuntimeError, "128 extra embedding rows < the 256-token prefill chunk"):
                _mm_adapter(backend=backend)


def test_vllm_multimodal_api_takes_the_031_module_then_the_030_one(monkeypatch):
    """_vllm_multimodal_api in a vLLM process: the processor from vllm.models.glm5next.common.multimodal (0.31), else
    .nvidia.multimodal (0.30), registered with Glm4v's dummy-inputs builder; None without either, and None in a process
    that has not imported vLLM (fake vLLM modules here)."""
    reg = []

    class Registry:
        @staticmethod
        def register_processor(proc, *, info, dummy_inputs):
            reg.append((proc.__module__, info.__module__, dummy_inputs))
            return lambda cls: cls

    def module(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            if isinstance(v, type):
                v.__module__ = name
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    assert gvs._vllm_multimodal_api() is None  # no vLLM in this process
    module("vllm")
    module("vllm.model_executor.models.glm4_1v", Glm4vDummyInputsBuilder="builder")
    module("vllm.model_executor.models.interfaces", SupportsMultiModal=type("SupportsMultiModal", (), {}))
    module("vllm.multimodal", MULTIMODAL_REGISTRY=Registry)
    new, old = gvs.GLM5NEXT_PROCESSOR_MODULES
    assert gvs._vllm_multimodal_api() is None  # neither processor module
    module(old, Glm5NextMultiModalProcessor=type("P", (), {}), Glm5NextProcessingInfo=type("I", (), {}))
    api = gvs._vllm_multimodal_api()
    assert api.processor_module == old and reg[-1] == (old, old, "builder")
    module(new, Glm5NextMultiModalProcessor=type("P", (), {}), Glm5NextProcessingInfo=type("I", (), {}))
    api = gvs._vllm_multimodal_api()
    assert api.processor_module == new == "vllm.models.glm5next.common.multimodal" and reg[-1] == (new, new, "builder")
    cls = declare_multimodal_class(api)
    assert issubclass(cls, sys.modules["vllm.model_executor.models.interfaces"].SupportsMultiModal)


STOP = VOCAB - 1  # the mock tokenizer's stop token (a failed image request ends on it)


def _mm_adapter(encoder=None, backend=None, warm_encoder=None):
    """the multimodal class over the CPU mock (plain declaration: no vLLM here), warmed, with a recording encoder
    (``warm_encoder``: the encoder the warm-up runs with, the class default None otherwise)"""
    cls = declare_multimodal_class(None)
    backend = backend or _MockStackBackend(B)
    if "mm_extra_rows" not in vars(backend):  # (the served build: one extra row per chunk token, mk_head.mm_extra_rows)
        backend.mm_extra_rows = backend.prefill_chunk_tokens
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=(STOP,)), max_batch=B, max_seq_len=SEQ)
    ad = cls(gen, B, SEQ)
    if warm_encoder is not None:
        ad.mm_encoder = warm_encoder
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B)
    encoded = []

    def default_encoder(items):  # row j of an item = its j-th feature row; the first value names it (offset + j)
        encoded.append([it.n_tokens for it in items])
        return [_img_rows(torch.arange(it.offset, it.offset + it.n_tokens)) for it in items]

    ad.mm_encoder = encoder or default_encoder
    return ad, backend, gen, kv, encoded


def _items(lo: int, n_tokens: int, w: int = 16, ident=None, fill: float = 0.0) -> dict:
    """the plugin's per-row lists of ONE row holding one image item of n_tokens tokens at [lo, lo + n_tokens), its
    pixels all ``fill`` (the feature cache's content key tells images apart by them)"""
    h = n_tokens * 4 // w
    out = dict(pixel_values=[[torch.full((h * w, 4), float(fill))]], image_grid_thw=[[torch.tensor([[1, h, w]])]],
               mm_placeholder_offsets=[[lo]], mm_placeholder_lengths=[[n_tokens]])  # fmt: skip
    if ident is not None:
        out["mm_identifiers"] = [[ident]]
    return out


def test_multimodal_adapter_routes_image_items_to_the_generator(monkeypatch):
    """The plugin's per-row image items (pixel_values / image_grid_thw lists + placeholder ranges) on the multimodal
    class: the item's rows found in the row's prefix, the item encoded ONCE (the second chunk reads the feature cache),
    the chunk's rows handed to the generator -- an image straddling the two scheduler chunks of a 200-token prompt is
    staged by both; text rows of the same batch and a text-only batch (pixel_values=[None]) take the text path;
    inconsistent items (video pixels without their grid), a missing encoder and a backend without extra rows fail THAT
    request (the head returns the stop token, the slot stays consistent); a video (one item of frame groups) is encoded
    once and its rows staged in prompt order; the text class still refuses pixels."""
    ad, backend, gen, kv, encoded = _mm_adapter()
    lo, n_img = 112, 32  # grid (1, 8, 16): 128 patches -> 32 image tokens at [112, 144)
    img = _mm_prompt(200, lo, lo + n_img, 9)
    text = _prompt(90, 4)
    grid = torch.tensor([[1, 8, 16]])
    pv = torch.zeros(128, 4)
    kw = dict(pixel_values=[None, [pv]], image_grid_thw=[None, [grid]], mm_placeholder_offsets=[None, [lo]],
              mm_placeholder_lengths=[None, [n_img]])  # fmt: skip
    # step 1: the text prompt whole + the image prompt's first 128 tokens (host-routed intermediate chunk)
    first = ad.prefill_forward(_history([text, img[:128]]), page_table=_table([_blocks(0, 90), _blocks(1, 128)], 2),
                               kv_cache=kv, prompt_lens=[90, 128], start_pos=[0, 0], empty_slots=[0, 1],
                               sampling_params=None, **kw)  # fmt: skip
    assert first.shape == (2, 1, VOCAB) and encoded == [[32]]
    assert [k for k, _ in backend.mm_stages] == [1] and backend.mm_stages[0][1][:, 0].tolist() == list(range(112, 128))
    assert kv.state[0] == text and kv.state[1] == _ledger(img[:128], lo, lo + n_img)
    # step 2: the rest of the image prompt; the plugin sends the item again: its features come from the cache
    out = ad.prefill_forward(_history([img]), page_table=_table([_blocks(1, 200)], 1), kv_cache=kv, prompt_lens=[200],
                             start_pos=[128], empty_slots=[1], sampling_params=_greedy(1),
                             **{k: [v[1]] for k, v in kw.items()})  # fmt: skip
    assert int(out[0][0, 0]) == (img[-1] + 1) % VOCAB and encoded == [[32]]
    assert ad.mm_stats["cache_hits"] == 1 and ad.mm_stats["items_encoded"] == 1 and ad.mm_stats["rows_staged"] == 32
    assert backend.mm_stages[-1][1][:, 0].tolist() == list(range(128, 144))
    assert kv.state[1] == _ledger(img, lo, lo + n_img)
    # a text-only batch on the multimodal class: the text path (no encoder call, no stage)
    ad.prefill_forward(_history([text]), page_table=_table([_blocks(2, 90)], 1), kv_cache=kv, prompt_lens=[90],
                       start_pos=[0], empty_slots=[2], sampling_params=_greedy(1), pixel_values=[None],
                       image_grid_thw=[None], mm_placeholder_offsets=[None], mm_placeholder_lengths=[None])  # fmt: skip
    assert len(encoded) == 1 and len(backend.mm_stages) == 2
    # failures: the request ends on the stop token, its chunk ran as text (raw image token ids), nothing raised
    one = dict(page_table=_table([_blocks(3, 200)], 1), kv_cache=kv, prompt_lens=[200], start_pos=[0], empty_slots=[3],
               sampling_params=_greedy(1))  # fmt: skip
    bad = dict(pixel_values_videos=[[torch.zeros(256, 4)]], video_grid_thw=[[None]])  # (inconsistent items)
    enc = ad.mm_encoder
    for setup, args in (
        (lambda: None, bad),
        (lambda: setattr(ad, "mm_encoder", None), {k: [v[1]] for k, v in kw.items()}),
        (lambda: setattr(backend, "mm_extra_rows", 0), {k: [v[1]] for k, v in kw.items()}),
    ):
        setup()
        ids, _ = ad.prefill_forward(_history([img]), **args, **one)
        assert int(ids[0, 0]) == STOP and kv.state[ad._alias[3]][lo] == IMAGE_TOKEN_ID
        ad.release_request(3)
    assert ad.mm_stats["failed"] == 3 and ad._mm_failed == set()
    # a video: one item of two frame groups (grid (2, 8, 16): 2 x 32 image tokens in its span, a timestamp between),
    # encoded once, its 64 rows staged in prompt order
    ad.mm_encoder, backend.mm_extra_rows = enc, backend.prefill_chunk_tokens
    vid = _prompt(200, 6)
    vid[100], vid[175] = VIDEO_START_ID, VIDEO_END_ID
    frames = list(range(102, 134)) + list(range(139, 171))
    for r in frames:
        vid[r] = IMAGE_TOKEN_ID
    vkw = dict(pixel_values_videos=[[torch.zeros(256, 4)]], video_grid_thw=[[torch.tensor([[2, 8, 16]])]],
               mm_placeholder_offsets=[[100]], mm_placeholder_lengths=[[76]])  # fmt: skip
    n_enc, n_rows = len(encoded), ad.mm_stats["rows_staged"]
    ids, _ = ad.prefill_forward(_history([vid]), **vkw, **one)
    want = list(vid)
    for j, r in enumerate(frames):
        want[r] = ("img", 100 + j)
    assert int(ids[0, 0]) == (vid[-1] + 1) % VOCAB and kv.state[ad._alias[3]] == want
    assert ad.mm_stats["rows_staged"] - n_rows == 64 and ad.mm_stats["failed"] == 3
    ad.release_request(3)
    # the same video cut across two chunks (supports_chunked_multimodal_input: vLLM may end a chunk inside an item):
    # [0, 128) stages the first 26 rows, [128, 200) the other 38 from the feature cache -- one encoder call in all
    hits, vkw = ad.mm_stats["cache_hits"], {**vkw, "pixel_values_videos": [[torch.ones(256, 4)]]}  # (a new video)
    n_st = len(backend.mm_stages)
    ad.prefill_forward(_history([vid[:128]]), page_table=_table([_blocks(3, 128)], 1), kv_cache=kv, prompt_lens=[128],
                       start_pos=[0], empty_slots=[3], sampling_params=None, **vkw)  # fmt: skip
    ids, _ = ad.prefill_forward(_history([vid]), **vkw, **{**one, "start_pos": [128]})
    assert int(ids[0, 0]) == (vid[-1] + 1) % VOCAB and kv.state[ad._alias[3]] == want
    assert len(encoded) == n_enc + 2 and ad.mm_stats["cache_hits"] == hits + 1
    assert [r.shape[0] for _, r in backend.mm_stages[n_st:]] == [26, 38]
    ad.release_request(3)
    # ... cut off the grid inside the video with the plugin's next token (vLLM's budget end): [0, 150) runs to the
    # grid (128) and holds [128, 150) for the next chunk, which resumes at the slot's length -- the same rows
    vkw, n_st = {**vkw, "pixel_values_videos": [[torch.full((256, 4), 2.0)]]}, len(backend.mm_stages)
    held, resumes = ad.mm_stats["held"], ad.mm_stats["resumes"]
    ad.prefill_forward(_history([vid[:150]]), page_table=_table([_blocks(3, 150)], 1), kv_cache=kv, prompt_lens=[150],
                       start_pos=[0], empty_slots=[3], sampling_params=None, next_token_ids=[vid[150]], **vkw)  # fmt: skip
    ids, _ = ad.prefill_forward(_history([vid]), **vkw, **{**one, "start_pos": [150]}, next_token_ids=[-1])
    assert int(ids[0, 0]) == (vid[-1] + 1) % VOCAB and kv.state[ad._alias[3]] == want
    assert ad.mm_stats["held"] == held + 1 and ad.mm_stats["resumes"] == resumes + 1
    assert [r.shape[0] for _, r in backend.mm_stages[n_st:]] == [26, 38]
    ad.release_request(3)
    # a row shorter than the batch's longest: its history row at the chunk end is padding, so the plugin's next token
    # wins (an image item that ends at the next chunk's first token keeps all its rows); -1 (a final chunk): no row
    toks = _history([vid, vid[:150]])
    assert ad._mm_hist(toks, 1, 150, vid[150]).tolist() == vid[:151]
    assert ad._mm_hist(toks, 1, 150, -1).tolist() == vid[:150] and int(toks[1, 150]) == 0
    text_ad, *_ = _adapter()
    with expect_error(NotImplementedError, "text-only"):
        text_ad.prefill_forward(_history([img]), **{k: [v[1]] for k, v in kw.items()}, **one)
    assert "ttnn" not in sys.modules and "vllm" not in sys.modules


def test_off_grid_image_continuation_resumes_or_reruns():
    """vLLM may end an image prompt's chunk anywhere (the plugin aligns text prompts only): a continuation off the
    backend's 64-token grid -- here [96, 260) after [0, 96), the cut inside the image item [80, 112) -- re-runs [0, 260)
    from position 0 in the request's own slot, the image's rows from the feature cache (one encoder call in all);
    the slot's state is the whole prompt with every image row, the head is the prompt's next token.
    With the plugin's next_token_ids (prefill_next_token_ids: the intermediate chunk is known) the first chunk runs to
    the grid [0, 64) and holds its tail [64, 96); the continuation resumes at 64 and runs [64, 260) -- nothing re-runs
    from 0, the slot's state is the same."""
    ad, backend, gen, kv, encoded = _mm_adapter()
    lo, n_img = 80, 32
    img = _mm_prompt(260, lo, lo + n_img, 5)
    kw = _items(lo, n_img)
    ad.prefill_forward(_history([img[:96]]), page_table=_table([_blocks(0, 96)], 1), kv_cache=kv, prompt_lens=[96],
                       start_pos=[0], empty_slots=[0], sampling_params=None, **kw)  # fmt: skip
    g = ad._alias[0]
    assert backend.chunks == [(g, 0, 96, "last", False)] and kv.state[g] == _ledger(img[:96], lo, lo + n_img)
    out = ad.prefill_forward(_history([img]), page_table=_table([_blocks(0, 260)], 1), kv_cache=kv, prompt_lens=[260],
                             start_pos=[96], empty_slots=[0], sampling_params=_greedy(1), **kw)  # fmt: skip
    assert backend.chunks[1:] == [(g, 0, 128, "none", False), (g, 128, 128, "none", False), (g, 256, 4, "last", True)]
    assert kv.state[g] == _ledger(img, lo, lo + n_img) and int(out[0][0, 0]) == (img[-1] + 1) % VOCAB
    assert encoded == [[32]] and ad.mm_stats["restarts"] == 1 and ad.mm_stats["cache_hits"] == 1
    assert gen.live_slots(kv) == [g]
    ad.release_request(0)
    n0 = len(backend.chunks)
    ad.prefill_forward(_history([img[:96]]), page_table=_table([_blocks(1, 96)], 1), kv_cache=kv, prompt_lens=[96],
                       start_pos=[0], empty_slots=[0], sampling_params=None, next_token_ids=torch.tensor([img[96]]),
                       **kw)  # fmt: skip
    g = ad._alias[0]
    assert backend.chunks[n0:] == [(g, 0, 64, "last", False)] and kv.state[g] == img[:64]
    out = ad.prefill_forward(_history([img]), page_table=_table([_blocks(1, 260)], 1), kv_cache=kv, prompt_lens=[260],
                             start_pos=[96], empty_slots=[0], sampling_params=_greedy(1),
                             next_token_ids=torch.tensor([-1]), **kw)  # fmt: skip
    assert backend.chunks[n0 + 1 :] == [(g, 64, 128, "none", False), (g, 192, 68, "last", True)]
    assert kv.state[g] == _ledger(img, lo, lo + n_img) and int(out[0][0, 0]) == (img[-1] + 1) % VOCAB
    assert encoded == [[32]] and ad.mm_stats["restarts"] == 1 and ad.mm_stats["held"] == 1
    assert ad.mm_stats["resumes"] == 1 and gen.live_slots(kv) == [g]
    # the chunk grid first (prefill_chunk_tokens 128 here; 8,192 on the 1M profile, whose engine chunks are 8,256): a
    # 400-token image prompt in engine chunks [0, 150) / [150, 300) / [300, 400), the image [100, 164) across both
    # cuts -- each intermediate call runs one whole chunk ([0, 128), then [128, 256)), the tail (22, then 44 tokens)
    # held; the final call resumes at 256
    ad.release_request(0)
    n0, img2 = len(backend.chunks), _mm_prompt(400, 100, 164, 7)
    kw2 = _items(100, 64, ident="img-g", fill=3.0)
    for s, e in ((0, 150), (150, 300)):
        ad.prefill_forward(_history([img2[:e]]), page_table=_table([_blocks(1, e)], 1), kv_cache=kv, prompt_lens=[e],
                           start_pos=[s], empty_slots=[0], sampling_params=None,
                           next_token_ids=torch.tensor([img2[e]]), **kw2)  # fmt: skip
    g = ad._alias[0]
    out = ad.prefill_forward(_history([img2]), page_table=_table([_blocks(1, 400)], 1), kv_cache=kv, prompt_lens=[400],
                             start_pos=[300], empty_slots=[0], sampling_params=_greedy(1),
                             next_token_ids=torch.tensor([-1]), **kw2)  # fmt: skip
    assert backend.chunks[n0:] == [(g, 0, 128, "last", False), (g, 128, 128, "last", False),
                                   (g, 256, 128, "none", False), (g, 384, 16, "last", True)]  # fmt: skip
    assert kv.state[g] == _ledger(img2, 100, 164) and int(out[0][0, 0]) == (img2[-1] + 1) % VOCAB
    assert ad.mm_stats["held"] == 3 and ad.mm_stats["resumes"] == 3 and ad.mm_stats["restarts"] == 1

    def run(prompt, pairs, kw, row_blocks, slot=0):  # (start, end) engine chunks; the last one final
        outs = []
        for s, e in pairs:
            final = e == len(prompt)
            outs.append(ad.prefill_forward(_history([prompt[: len(prompt) if final else max(e + 1, 0)]]),
                                           page_table=_table([_blocks(row_blocks, e)], 1), kv_cache=kv,
                                           prompt_lens=[e], start_pos=[s], empty_slots=[slot],
                                           sampling_params=_greedy(1) if final else None,
                                           next_token_ids=torch.tensor([-1 if final else prompt[e]]), **kw))  # fmt: skip
        return outs

    # the image after the first engine chunk: the leading chunk holds no image token, but the row carries the request's
    # image item, so the chunk is held on the grid too
    ad.release_request(0)
    n0, img3 = len(backend.chunks), _mm_prompt(400, 200, 232, 3)  # (positions below 256: exact in the bf16 rows)
    run(img3, ((0, 150), (150, 300), (300, 400)), _items(200, 32, ident="img-h", fill=4.0), 2)
    g = ad._alias[0]
    assert backend.chunks[n0:] == [(g, 0, 128, "last", False), (g, 128, 128, "last", False),
                                   (g, 256, 128, "none", False), (g, 384, 16, "last", True)]  # fmt: skip
    assert kv.state[g] == _ledger(img3, 200, 232) and ad.mm_stats["held"] == 5 and ad.mm_stats["resumes"] == 5
    # a short chunk after a resume ([150, 170): no grid position past 128): held whole -- the row stays out of the
    # call (its head is zeros), the next chunk resumes at 128 as recorded
    ad.release_request(0)
    n0 = len(backend.chunks)
    outs = run(img3, ((0, 150), (150, 170), (170, 300), (300, 400)), _items(200, 32, ident="img-h", fill=4.0), 3)
    g = ad._alias[0]
    assert backend.chunks[n0:] == [(g, 0, 128, "last", False), (g, 128, 128, "last", False),
                                   (g, 256, 128, "none", False), (g, 384, 16, "last", True)]  # fmt: skip
    assert not bool(outs[1].any()) and tuple(outs[1].shape) == (1, 1, VOCAB) and ad.mm_stats["idle"] == 1
    assert kv.state[g] == _ledger(img3, 200, 232) and ad.mm_stats["resumes"] == 8 and ad.mm_stats["restarts"] == 1
    # the backend's last resumable start (prefill_resume_max, F27) caps the cut: [0, 300) holds at 192, not 256
    ad.release_request(0)
    backend.prefill_resume_max = lambda: 192
    n0 = len(backend.chunks)
    run(img3, ((0, 300), (300, 400)), _items(200, 32, ident="img-h", fill=4.0), 0)
    g = ad._alias[0]
    assert backend.chunks[n0:] == [(g, 0, 128, "none", False), (g, 128, 64, "last", False),
                                   (g, 192, 128, "none", False), (g, 320, 80, "last", True)]  # fmt: skip
    assert kv.state[g] == _ledger(img3, 200, 232) and ad.mm_stats["resumes"] == 9
    del backend.prefill_resume_max
    ad.release_request(0)
    # a NEW request that _admit moves to another generator slot (the lowest free one): its hold is recorded under the
    # slot it runs in -- the first chunk ends on the 64 grid at 192 (held at 128), so a lost record would continue a
    # slot that holds 128 tokens at 192
    txt = _prompt(60, 21)
    ad.prefill_forward(_history([txt]), page_table=_table([_blocks(1, 60)], 1), kv_cache=kv, prompt_lens=[60],
                       start_pos=[0], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    free = sorted(set(range(B)) - {ad._alias[0]})
    p = next(q for q in range(1, B) if ad._alias[q] != free[0])  # (a plugin slot whose alias is not the free one)
    n0, r0 = len(backend.chunks), ad.mm_stats["restarts"]
    run(img3, ((0, 192), (192, 300), (300, 400)), _items(200, 32, ident="img-h", fill=4.0), 2, slot=p)
    g = ad._alias[p]
    assert g == free[0] and backend.chunks[n0:] == [(g, 0, 128, "last", False), (g, 128, 128, "last", False),
                                                    (g, 256, 128, "none", False), (g, 384, 16, "last", True)]  # fmt: skip
    assert kv.state[g] == _ledger(img3, 200, 232) and ad.mm_stats["resumes"] == 11 and ad.mm_stats["restarts"] == r0
    ad.release_request(p)
    ad.release_request(0)
    # one call of three rows -- a text prompt, an image chunk held whole (idle), an image chunk held at 256: the idle row
    # stays out of the call (its head zeros), the others run with their part of the plan (the held row moves from index
    # 2 to 1 in that call)
    imb, imc = _mm_prompt(400, 100, 164, 5), _mm_prompt(400, 100, 164, 6)
    kb, kc = _items(100, 64, ident="img-b2", fill=5.0), _items(100, 64, ident="img-c2", fill=6.0)
    both = {k: kb[k] + kc[k] for k in kb}
    ad.prefill_forward(_history([imb[:151], imc[:151]]), page_table=_table([_blocks(1, 150), _blocks(2, 150)], 2),
                       kv_cache=kv, prompt_lens=[150, 150], start_pos=[0, 0], empty_slots=[1, 2], sampling_params=None,
                       next_token_ids=torch.tensor([imb[150], imc[150]]), **both)  # fmt: skip
    gb, gc = ad._alias[1], ad._alias[2]
    txt2 = _prompt(60, 22)
    three = {k: [None] + kb[k] + kc[k] for k in kb}
    n0 = len(backend.chunks)
    out = ad.prefill_forward(_history([txt2, imb[:171], imc[:301]]),
                             page_table=_table([_blocks(3, 60), _blocks(1, 170), _blocks(2, 300)], 3), kv_cache=kv,
                             prompt_lens=[60, 170, 300], start_pos=[0, 150, 150], empty_slots=[0, 1, 2],
                             sampling_params=None, next_token_ids=torch.tensor([-1, imb[170], imc[300]]),
                             **three)  # fmt: skip
    ga = ad._alias[0]
    assert backend.chunks[n0:] == [(ga, 0, 60, "last", False), (gc, 128, 128, "last", False)]  # (no chunk of gb)
    assert tuple(out.shape) == (3, 1, VOCAB) and not bool(out[1].any()) and bool(out[0].any()) and bool(out[2].any())
    assert kv.state[gb] == _ledger(imb[:128], 100, 128) and kv.state[gc] == _ledger(imc[:256], 100, 164)
    assert ad._held == {gb: 170, gc: 300} and kv.state[ga] == txt2


def test_failed_image_request_does_not_stop_the_batch_or_the_engine():
    """An encoder error on one row of a batch: that request's head is the stop token (host route: the logits row
    carries it) while the text row beside it is served; its next chunk fails too without another encoder call (the
    failure is kept per generator slot) and release_request clears it -- a fresh image request in the same plugin
    slot is served. Identical images of two requests (vLLM's identifier) are encoded once."""
    calls = []

    def flaky(items):
        calls.append(items[0].grid_thw.reshape(-1).tolist())
        if int(items[0].grid_thw.reshape(-1)[1]) == 4:  # the 4 x 16 grid: the "tower" fails
            raise RuntimeError("tower down")
        return [_img_rows(torch.arange(it.offset, it.offset + it.n_tokens)) for it in items]

    ad, backend, gen, kv, _ = _mm_adapter(flaky)
    bad = _mm_prompt(200, 10, 26, 3)  # 16 image tokens: grid (1, 4, 16)
    text = _prompt(90, 4)
    kw = {k: [v[0], None] for k, v in _items(10, 16).items()}
    out = ad.prefill_forward(_history([bad[:128], text]), page_table=_table([_blocks(0, 128), _blocks(1, 90)], 2),
                             kv_cache=kv, prompt_lens=[128, 90], start_pos=[0, 0], empty_slots=[0, 1],
                             sampling_params=None, **kw)  # fmt: skip
    assert int(out[0, 0].argmax()) == STOP and int(out[1, 0].argmax()) == (text[-1] + 1) % VOCAB
    g = ad._alias[0]
    assert ad._mm_failed == {g} and calls == [[1, 4, 16]] and kv.state[ad._alias[1]] == text
    ids, _ = ad.prefill_forward(_history([bad]), page_table=_table([_blocks(0, 200)], 1), kv_cache=kv,
                                prompt_lens=[200], start_pos=[128], empty_slots=[0], sampling_params=_greedy(1),
                                **_items(10, 16))  # fmt: skip
    assert int(ids[0, 0]) == STOP and calls == [[1, 4, 16]] and len(kv.state[g]) == 200
    ad.release_request(0)
    assert ad._mm_failed == set()
    good = _mm_prompt(120, 20, 52, 7)  # 32 image tokens: grid (1, 8, 16)
    for slot, req in ((0, 0), (2, 2)):  # two requests, the same image (one identifier): one encoder call
        ids, _ = ad.prefill_forward(_history([good]), page_table=_table([_blocks(req, 120)], 1), kv_cache=kv,
                                    prompt_lens=[120], start_pos=[0], empty_slots=[slot], sampling_params=_greedy(1),
                                    **_items(20, 32, ident="img-hash-1"))  # fmt: skip
        assert int(ids[0, 0]) == (good[-1] + 1) % VOCAB and kv.state[ad._alias[slot]] == _ledger(good, 20, 52)
    assert calls == [[1, 4, 16], [1, 8, 16]] and ad.mm_stats["cache_hits"] == 1 and ad.mm_stats["failed"] == 1


def test_identical_images_encode_once_across_requests(monkeypatch):
    """The feature cache is keyed by content (``mm_content_key``: the processed pixels + grid): 16 requests showing the
    same image under 16 identifiers (vLLM's per-request uuids without its processor cache) encode it ONCE; a request's
    later chunk finds the item by its identifier alone (an alias of the key: no re-hash); other pixels encode anew.
    The new images of all rows of one prefill call go to the encoder in ONE call (``_mm_prefetch``: the device tower
    runs one image per chip in a replay), hashed once each and counted as the per-row pass counts them; an encoder that
    refuses the batch leaves each row to encode its own, and an image the encoder cannot take fails only its own
    request."""
    ad, backend, gen, kv, encoded = _mm_adapter()
    hashed = []
    real = gvs.mm_content_key
    monkeypatch.setattr(gvs, "mm_content_key", lambda it: hashed.append(it.offset) or real(it))
    lo, n_img = 112, 32  # straddles the 128-token chunk end
    img = _mm_prompt(200, lo, lo + n_img, 7)
    for k in range(16):
        slot = k % B
        ids, _ = ad.prefill_forward(_history([img]), page_table=_table([_blocks(slot, 200)], 1), kv_cache=kv,
                                    prompt_lens=[200], start_pos=[0], empty_slots=[slot], sampling_params=_greedy(1),
                                    **_items(lo, n_img, ident=f"req{k}-mm-0", fill=0.5))  # fmt: skip
        assert int(ids[0, 0]) == (img[-1] + 1) % VOCAB and kv.state[ad._alias[slot]] == _ledger(img, lo, lo + n_img)
        ad.release_request(slot)
    assert encoded == [[32]] and len(hashed) == 16
    assert ad.mm_stats["items_encoded"] == 1 and ad.mm_stats["content_hits"] == 15 and ad.mm_stats["cache_hits"] == 15
    # a 17th request in two engine steps: its first chunk hashes the item (a content hit), the second reads the alias
    kw = _items(lo, n_img, ident="req16-mm-0", fill=0.5)
    ad.prefill_forward(_history([img[:128]]), page_table=_table([_blocks(0, 128)], 1), kv_cache=kv, prompt_lens=[128],
                       start_pos=[0], empty_slots=[0], sampling_params=None, **kw)  # fmt: skip
    ids, _ = ad.prefill_forward(_history([img]), page_table=_table([_blocks(0, 200)], 1), kv_cache=kv,
                                prompt_lens=[200], start_pos=[128], empty_slots=[0], sampling_params=_greedy(1), **kw)  # fmt: skip
    assert kv.state[ad._alias[0]] == _ledger(img, lo, lo + n_img) and int(ids[0, 0]) == (img[-1] + 1) % VOCAB
    assert encoded == [[32]] and len(hashed) == 17
    assert ad.mm_stats["content_hits"] == 16 and ad.mm_stats["cache_hits"] == 17
    ad.release_request(0)
    # other pixels on the same grid: another image
    ad.prefill_forward(_history([img]), page_table=_table([_blocks(1, 200)], 1), kv_cache=kv, prompt_lens=[200],
                       start_pos=[0], empty_slots=[1], sampling_params=_greedy(1),
                       **_items(lo, n_img, ident="req17-mm-0", fill=0.25))  # fmt: skip
    assert encoded == [[32], [32]] and ad.mm_stats["items_encoded"] == 2 and len(ad._feat_cache) == 2
    # two requests with two new images in ONE prefill call: one encoder call for both, each row stages its own
    a_img, b_img = _mm_prompt(120, 20, 52, 3), _mm_prompt(120, 20, 52, 5)

    def two(fa: float, fb: float, ia: str, ib: str) -> dict:
        x, y = _items(20, 32, ident=ia, fill=fa), _items(20, 32, ident=ib, fill=fb)
        return {k: x[k] + y[k] for k in x}

    hits, h0 = ad.mm_stats["cache_hits"], len(hashed)
    ids, _ = ad.prefill_forward(_history([a_img, b_img]), page_table=_table([_blocks(2, 120), _blocks(3, 120)], 2),
                                kv_cache=kv, prompt_lens=[120, 120], start_pos=[0, 0], empty_slots=[2, 3],
                                sampling_params=_greedy(2), **two(0.75, 0.125, "x0", "x1"))  # fmt: skip
    assert encoded[2:] == [[32, 32]] and ad.mm_stats["batched_calls"] == 1 and ad.mm_stats["items_encoded"] == 4
    assert len(hashed) == h0 + 2 and ad._batch == {} and ad._call_keys == {}  # (the rows reuse the call's keys)
    assert ad.mm_stats["cache_hits"] == hits and len(ad._feat_cache) == 4
    assert [int(t) for t in ids[:, 0]] == [(a_img[-1] + 1) % VOCAB, (b_img[-1] + 1) % VOCAB]
    assert kv.state[ad._alias[2]] == _ledger(a_img, 20, 52) and kv.state[ad._alias[3]] == _ledger(b_img, 20, 52)
    for slot in (2, 3):
        ad.release_request(slot)
    # an encoder that refuses a batch: each row encodes its own item (the batch is only a speed-up)
    sizes = []

    def single_only(items):
        sizes.append(len(items))
        if len(items) > 1:
            raise RuntimeError("one item per call")
        return [_img_rows(torch.arange(it.offset, it.offset + it.n_tokens)) for it in items]

    ad.mm_encoder = single_only
    ids, _ = ad.prefill_forward(_history([a_img, b_img]), page_table=_table([_blocks(2, 120), _blocks(3, 120)], 2),
                                kv_cache=kv, prompt_lens=[120, 120], start_pos=[0, 0], empty_slots=[2, 3],
                                sampling_params=_greedy(2), **two(0.375, 0.625, "y0", "y1"))  # fmt: skip
    assert sizes == [2, 1, 1] and ad.mm_stats["batched_calls"] == 1 and ad.mm_stats["items_encoded"] == 6
    assert ad.mm_stats["failed"] == 0 and ad.mm_stats["cache_hits"] == hits and len(hashed) == h0 + 4
    assert kv.state[ad._alias[2]] == _ledger(a_img, 20, 52) and kv.state[ad._alias[3]] == _ledger(b_img, 20, 52)
    for slot in (2, 3):
        ad.release_request(slot)
    # an image the encoder cannot take, batched with a good one: the batch is refused, the good row is served alone and
    # only the bad row's request fails (its head on the stop token)
    sizes.clear()

    def flaky(items):
        sizes.append(len(items))
        if any(float(it.pixel_values[0, 0]) == 0.875 for it in items):
            raise RuntimeError("bad image")
        return [_img_rows(torch.arange(it.offset, it.offset + it.n_tokens)) for it in items]

    ad.mm_encoder = flaky
    ids, _ = ad.prefill_forward(_history([a_img, b_img]), page_table=_table([_blocks(2, 120), _blocks(3, 120)], 2),
                                kv_cache=kv, prompt_lens=[120, 120], start_pos=[0, 0], empty_slots=[2, 3],
                                sampling_params=_greedy(2), **two(0.875, 0.0625, "z0", "z1"))  # fmt: skip
    assert sizes == [2, 1, 1] and int(ids[0, 0]) == STOP and int(ids[1, 0]) == (b_img[-1] + 1) % VOCAB
    assert ad.mm_stats["failed"] == 1 and ad._mm_failed == {ad._alias[2]} and len(hashed) == h0 + 6
    assert kv.state[ad._alias[3]] == _ledger(b_img, 20, 52)


def test_feature_cache_is_bounded_in_bytes(monkeypatch):
    """GLM53_STACK_MM_CACHE_MB bounds the feature cache: past it the least recently used item goes (a later request
    showing it encodes again, its identifier's alias only misses), the newest stays even when it alone is larger than
    the bound; a negative bound is refused."""
    item_bytes = 32 * MM_WIDTH * 2  # the mock's [32, MM_WIDTH] bf16 rows
    monkeypatch.setenv(gvs.MM_CACHE_ENV, str(2.5 * item_bytes / 2**20))  # two items, not three
    ad, *_, encoded = _mm_adapter()

    def item(fill: float) -> MMItem:
        return MMItem("image", torch.full((128, 4), fill), torch.tensor([[1, 8, 16]]), offset=0, length=32)

    a, b, c = item(1.0), item(2.0), item(3.0)
    for it, ident in ((a, "a"), (b, "b"), (a, "a"), (c, "c")):  # a read again before c arrives: b is the oldest
        ad._mm_features(it, ident)
    assert len(encoded) == 3 and list(ad._feat_cache) == [gvs.mm_content_key(x) for x in (a, c)]
    assert ad._feat_bytes == 2 * item_bytes and ad.mm_stats["evicted"] == 1 and ad.mm_stats["cache_hits"] == 1
    ad._mm_features(item(2.0), "b")  # b's alias names an evicted key: encoded anew, a (now the oldest) goes
    assert len(encoded) == 4 and list(ad._feat_cache) == [gvs.mm_content_key(x) for x in (c, b)]
    assert ad.mm_stats["evicted"] == 2 and ad._feat_bytes == 2 * item_bytes
    monkeypatch.setenv(gvs.MM_CACHE_ENV, "0")
    tiny, _, _, tkv, tiny_encoded = _mm_adapter()
    for _ in range(2):
        tiny._mm_features(a, None)
    assert len(tiny_encoded) == 1 and len(tiny._feat_cache) == 1 and tiny.mm_stats["content_hits"] == 1
    # two new images in one prefill call under the 0 MB bound: ONE encoder call, and each row's features reach the
    # cache when that row asks for them (all put first, the second would evict the first before its row ran)
    pa, pb = _mm_prompt(120, 20, 52, 3), _mm_prompt(120, 20, 52, 5)
    xa, xb = _items(20, 32, ident="ta", fill=0.75), _items(20, 32, ident="tb", fill=0.125)
    tiny.prefill_forward(_history([pa, pb]), page_table=_table([_blocks(0, 120), _blocks(1, 120)], 2), kv_cache=tkv,
                         prompt_lens=[120, 120], start_pos=[0, 0], empty_slots=[0, 1], sampling_params=_greedy(2),
                         **{k: xa[k] + xb[k] for k in xa})  # fmt: skip
    assert tiny_encoded[1:] == [[32, 32]] and tiny.mm_stats["items_encoded"] == 3 and len(tiny._feat_cache) == 1
    assert tkv.state[tiny._alias[0]] == _ledger(pa, 20, 52) and tkv.state[tiny._alias[1]] == _ledger(pb, 20, 52)
    monkeypatch.setenv(gvs.MM_CACHE_ENV, "-1")
    with expect_error(ValueError, "must be >= 0 MB"):
        _mm_adapter()


class _MockMMPrefixBackend(_MockPrefixBackend):
    """the prefix mock whose pages hold what the slot's state recorded (an image row: ("img", position))"""

    @staticmethod
    def _page_write(kv, slot: int, start: int, toks):
        st = kv.state[slot][start : start + len(toks)]
        row, pages = kv.page_table_host[slot], kv.__dict__.setdefault("pages", {})
        for k, t in enumerate(st if len(st) == len(toks) else toks):  # (decode writes before its state grows)
            pages[(int(row[(start + k) // BLOCK_SIZE]), (start + k) % BLOCK_SIZE)] = (
                t if isinstance(t, tuple) else int(t)
            )


class _MockMMPrefixCutBackend(_MockPrefixCutBackend, _MockMMPrefixBackend):
    """the in-replay cut mock whose pages hold the slot's state (image rows included); a larger snapshot pool"""

    snapshot_entries = 8


def test_image_requests_snapshot_and_attach_under_image_keys(monkeypatch):
    """GLM53_STACK_PREFIX on the multimodal class: the token-id key carries no pixels (every image row is the same
    <|image|> id), so an image request's keys are salted with its image items (vLLM's identifier and placeholder
    range: prefix_cache.mm_key). An image prompt snapshots its on-grid chunk ends; its next turn -- the same image,
    whose pixels vLLM strips inside the cached prefix -- is confirmed and attaches with no encoder call; the same text
    with another image, an item without an identifier and an audio item are refused. A hit that cannot attach (its entry was
    evicted after the confirmation) runs from 0 with the image rows from the feature cache, or fails its request (stop
    token, its snapshot dropped) when those features are gone. A prefix that ends before the image keeps its token-id
    key, so a text document's snapshot serves an image question about it. Exact split: an image prompt's last chunk
    takes the snapshot only as the in-pass cut (GLM53_STACK_PREFIX_CUT), never the head-less split or on an
    intermediate chunk; a held chunk end snapshots under the image key too."""
    from models.autoports.zai_org_glm_5_3_flash.tt.prefix_cache import mm_key

    monkeypatch.setattr(gvs, "PREFIX_CACHE", True)
    ad, backend, gen, kv, encoded = _mm_adapter(backend=_MockMMPrefixBackend(B))
    pc = ad.prefix
    assert pc is not None and pc.grid == 128 and gen.shared_pages and not pc.cut
    none = dict(
        pixel_values=[None], image_grid_thw=[None], mm_placeholder_offsets=[None], mm_placeholder_lengths=[None]
    )

    def steps(a, prompt, slot, ends, row, **kw):
        start = 0
        for end in ends:
            out = a.prefill_forward(_history([prompt[:end]]), page_table=_table([row[: -(-end // BLOCK_SIZE)]], 1),
                                    kv_cache=a.kv_cache, prompt_lens=[end], start_pos=[start], empty_slots=[slot],
                                    sampling_params=_greedy(1) if end == len(prompt) else None, **kw)  # fmt: skip
            start = end
        return out

    def stripped(lo, n, ident):  # one row whose one item lies inside the cached prefix: vLLM strips its pixels
        return dict(pixel_values=[[None]], image_grid_thw=[[None]], mm_placeholder_offsets=[[lo]],
                    mm_placeholder_lengths=[[n]], mm_identifiers=[[ident]])  # fmt: skip

    # turn 1: an image prompt in three engine steps snapshots its on-grid chunk ends 128 / 256 under image keys
    lo, n_img = 80, 32
    img = _mm_prompt(300, lo, lo + n_img, 9)
    ia = (("img-a", lo, n_img),)
    k128, k256 = (mm_key(pc.store.key(img, n), ia, n) for n in (128, 256))
    assert len({k128, k256, pc.store.key(img, 128), pc.store.key(img, 256)}) == 4
    hs, late = pc.store.hashes(img), (("img-x", 200, 16),)  # (an item from 200 on: the 128 key stays the token-id key)
    assert pc.mm_hashes(hs, ia, 128) == [k128, k256] == [mm_key(h, ia, (j + 1) * 128) for j, h in enumerate(hs)]
    assert pc.mm_hashes(hs, late, 128) == [hs[0], mm_key(hs[1], late, 256)] and hs[1] != mm_key(hs[1], late, 256)
    n0 = len(backend.state_io)
    steps(ad, img, 0, [128, 256, 300], _blocks(0, 300), **_items(lo, n_img, ident="img-a"))
    assert [io[3] for io in backend.state_io[n0:]] == [0, 1, None] and set(pc.store.entries) == {k128, k256}
    assert kv.state[ad._alias[0]] == _ledger(img, lo, lo + n_img) and kv.state[B + 1] == _ledger(img, lo, lo + 32)[:256]
    assert pc.stats["mm_snapshots"] == 2 and pc.stats["mm_excluded"] == 0 and encoded == [[32]]
    ad.release_request(0)
    # the scheduler's confirmation of the next turn: the same image hits (memoized); another image, an item without an
    # identifier, an audio item and the bare token-id key do not
    a2 = img + _prompt(40, 60)
    calls, mmh = [], pc.mm_hashes
    pc.mm_hashes = lambda *a: calls.append(1) or mmh(*a)  # (the memo: one salted list for both confirmations)
    for _ in range(2):
        assert ad.confirm_prefix_cache_hit(a2, [("img-a", lo, n_img, "image")], 256) == 256
    assert len(calls) == 1
    pc.mm_hashes = mmh
    for bad in ([("img-z", lo, n_img, "image")], [(None, lo, n_img, "image")], [("img-a", lo, n_img, "audio")], []):
        assert ad.confirm_prefix_cache_hit(a2, bad, 256) == 0
    assert pc.stats["confirmed_mm"] == 2 and len(pc._mm_memo) == 2
    # a video item confirms like an image (the keys carry vLLM's identifier, which hashes the item with its modality)
    assert ad.confirm_prefix_cache_hit(a2, [("img-a", lo, n_img, "video")], 256) == 256
    assert pc.stats["confirmed_mm"] == 3
    # the next turn, admitted at 256 with the image's pixels stripped: attaches the 256 snapshot, nothing encoded
    row_a2 = _blocks(0, 300)[:4] + _blocks(1, len(a2))[4:]
    n0 = len(backend.state_io)
    out = ad.prefill_forward(_history([a2]), page_table=_table([row_a2], 1), kv_cache=kv, prompt_lens=[len(a2)],
                             start_pos=[256], empty_slots=[1], sampling_params=_greedy(1),
                             **stripped(lo, n_img, "img-a"))  # fmt: skip
    g1 = ad._alias[1]
    assert backend.state_io[n0:] == [(g1, 256, pc.store.entries[k256].device_entry, None)] and not pc._held
    assert kv.state[g1] == _ledger(a2, lo, lo + n_img) and int(out[0][0, 0]) == (a2[-1] + 1) % VOCAB
    assert encoded == [[32]] and pc.stats["mm_attaches"] == pc.stats["attaches"] == 1
    ad.release_request(1)
    # a turn that adds a second image: A stripped inside the cached prefix (attach at 128), E at [160, 192) encoded
    # once; the snapshot at 256 carries both items
    ae = img[:128] + _mm_prompt(150, 32, 64, 21)
    two = (("img-a", lo, n_img), ("img-e", 160, 32))
    hae = pc.store.hashes(ae)
    assert pc.mm_hashes(hae, two, 128) == [mm_key(h, two, (j + 1) * 128) for j, h in enumerate(hae)]
    assert ad.confirm_prefix_cache_hit(ae, [("img-a", lo, n_img, "image"), ("img-e", 160, 32, "image")], 256) == 128
    kwe = _items(160, 32, ident="img-e", fill=4.0)
    kw2 = dict(pixel_values=[[None, kwe["pixel_values"][0][0]]], image_grid_thw=[[None, kwe["image_grid_thw"][0][0]]],
               mm_placeholder_offsets=[[lo, 160]], mm_placeholder_lengths=[[n_img, 32]],
               mm_identifiers=[["img-a", "img-e"]])  # fmt: skip
    row_ae = _blocks(0, 300)[:2] + _blocks(1, len(ae))[2:]
    n0, e0 = len(backend.state_io), len(encoded)
    ad.prefill_forward(_history([ae[:256]]), page_table=_table([row_ae[:4]], 1), kv_cache=kv, prompt_lens=[256],
                       start_pos=[128], empty_slots=[1], sampling_params=None, **kw2)  # fmt: skip
    ad.prefill_forward(_history([ae]), page_table=_table([row_ae], 1), kv_cache=kv, prompt_lens=[len(ae)],
                       start_pos=[256], empty_slots=[1], sampling_params=_greedy(1), **kw2)  # fmt: skip
    g1 = ad._alias[1]
    kae = pc.store.entries[mm_key(pc.store.key(ae, 256), two, 256)]
    assert backend.state_io[n0] == (g1, 128, pc.store.entries[k128].device_entry, kae.device_entry)
    assert kv.state[g1] == [("img", i) if lo <= i < lo + n_img or 160 <= i < 192 else t for i, t in enumerate(ae)]
    assert encoded[e0:] == [[32]] and pc.stats["mm_attaches"] == 2
    ad.release_request(1)
    # a confirmed hit whose entry is evicted before the prefill: runs from 0, the stripped image from the feature cache
    a3 = img + _prompt(20, 70)
    assert ad.confirm_prefix_cache_hit(a3, [("img-a", lo, n_img, "image")], 256) == 256
    pc.store.evict(k256)
    n0, r0, e0 = len(backend.state_io), ad.mm_stats["restarts"], len(encoded)
    out = ad.prefill_forward(_history([a3]), page_table=_table([_blocks(2, len(a3))], 1), kv_cache=kv,
                             prompt_lens=[len(a3)], start_pos=[256], empty_slots=[2], sampling_params=_greedy(1),
                             **stripped(lo, n_img, "img-a"))  # fmt: skip
    g2 = ad._alias[2]
    assert [io[1:3] for io in backend.state_io[n0:]] == [(0, None), (128, None), (256, None)]  # (128-token pieces)
    assert pc.stats["fallbacks"] == 1
    assert kv.state[g2] == _ledger(a3, lo, lo + n_img) and int(out[0][0, 0]) == (a3[-1] + 1) % VOCAB
    assert len(encoded) == e0 and ad.mm_stats["restarts"] == r0 + 1  # (no encoder call: the feature cache)
    ad.release_request(2)
    # ... and one whose stripped image is in no cache (another identifier): its request fails on the stop token and
    # does not run -- a run from 0 as text would write placeholder KV over the shared blocks of turn 1 (vLLM's hit) --
    # the snapshot planned at its on-grid end (384) is dropped, its own blocks stay unwritten
    a4 = img[:256] + _prompt(128, 77)
    row_a4 = _blocks(0, 300)[:4] + _blocks(3, len(a4))[4:]
    pages0 = dict(kv.pages)  # (every page the mock holds, turn 1's shared ones included)
    n_entries, f0, n_io = len(pc.store.entries), ad.mm_stats["failed"], len(backend.state_io)
    free0, s_mm0 = len(pc.store.free_device), pc.stats["mm_snapshots"]
    ids, _ = ad.prefill_forward(_history([a4]), page_table=_table([row_a4], 1), kv_cache=kv, prompt_lens=[len(a4)],
                                start_pos=[256], empty_slots=[3], sampling_params=_greedy(1),
                                **stripped(lo, n_img, "img-q"))  # fmt: skip
    assert int(ids[0, 0]) == STOP and ad.mm_stats["failed"] == f0 + 1 and len(backend.state_io) == n_io
    assert kv.pages == pages0  # (nothing written: a run from 0 would put placeholder KV in turn 1's pages)
    assert set(row_a4[4:6]) <= ad._unwritten and ad._alias[3] not in ad._mm_failed
    assert len(pc.store.entries) == n_entries and not pc._pending
    assert pc.stats["mm_snapshots"] == s_mm0 + 1 and len(pc.store.free_device) == free0  # (planned, then returned)
    # vLLM still decodes it when it ignores the stop token (ignore_eos): an idle row, the step goes on -- also after a
    # gather moves it (plugin slot 3 -> 2), the mask pure (a deferred step's second pass gives the same rows); its
    # generator slot stays reserved while it lives, and released it is forgotten (the end of this test: an inactive row
    # of no dropped request still raises)
    g_dead = ad._alias[3]
    assert ad._dead_g == {g_dead} and g_dead not in gen.live_slots(kv)
    _decode(ad, kv, [0, 0, 0, STOP], [-1, -1, -1, len(a4)], [[], [], [], row_a4], read=True)
    swap, pos = torch.tensor([0, 1, 3, 2], dtype=torch.int32), torch.tensor([-1, -1, len(a4), -1], dtype=torch.int32)
    assert ad._mask_dead_rows(pos, swap).tolist() == ad._mask_dead_rows(pos, swap).tolist() == [-1] * 4
    _decode(ad, kv, [0, 0, STOP, 0], [-1, -1, len(a4), -1], [[], [], row_a4, []], remap=[0, 1, 3, 2], read=True)
    assert ad.mm_stats["dead_rows"] == 4 and ad._alias[2] == g_dead and ad._dead_g == {g_dead}  # (2 + 2 direct)
    # a dropped failed row ahead of an attaching one in the same call: the speculation verdict reads the call's own row
    # indices (row 1's attach, row 0's failure), not the compacted ones of the generator call -- neither speculates
    a8, a9 = img[:256] + _prompt(64, 81), img[:128] + _prompt(100, 83)
    kw89 = {k: v + v for k, v in stripped(lo, n_img, "img-q2").items()}
    kw89["mm_identifiers"] = [["img-q2"], ["img-a"]]
    att0 = pc.stats["mm_attaches"]
    with monkeypatch.context() as mp:
        mp.setattr(ad, "spec", True)
        mp.setattr(ad, "_spec_stop", lambda kv: None)
        mp.setattr(ad, "_spec_seed", lambda kv: None)
        ids, _ = ad.prefill_forward(_history([a8, a9]), page_table=_table([_blocks(0, 300)[:4] + _blocks(1, len(a8))[4:],
                                    _blocks(0, 300)[:2] + _blocks(2, len(a9))[2:]], 2), kv_cache=kv,
                                    prompt_lens=[len(a8), len(a9)], start_pos=[256, 128], empty_slots=[0, 1],
                                    sampling_params=_greedy(2), **kw89)  # fmt: skip
    assert int(ids[0, 0]) == STOP and {ad._alias[0], ad._alias[1]} <= ad._no_spec
    assert pc.stats["mm_attaches"] == att0 + 1  # (row 1 attached the 128 snapshot)
    ad.release_request(0)
    ad.release_request(1)
    # a failed image request at a hit whose snapshot is there (an inconsistent item after the hit) attaches it and
    # runs its own chunk as text: the slot stays consistent, its decode is an ordinary row
    a7 = img[:128] + _prompt(100, 79)
    kw7 = dict(pixel_values=[[None, None]], image_grid_thw=[[None, None]],
               pixel_values_videos=[[None, torch.zeros(256, 4)]], video_grid_thw=[[None, None]],
               mm_placeholder_offsets=[[lo, 160]], mm_placeholder_lengths=[[n_img, 32]],
               mm_identifiers=[["img-a", "vid-1"]])  # fmt: skip
    row_a7 = _blocks(0, 300)[:2] + _blocks(3, len(a7))[2:]
    n0, s_mm0 = len(backend.state_io), pc.stats["mm_snapshots"]
    ids, _ = ad.prefill_forward(_history([a7]), page_table=_table([row_a7], 1), kv_cache=kv, prompt_lens=[len(a7)],
                                start_pos=[128], empty_slots=[3], sampling_params=_greedy(1), **kw7)  # fmt: skip
    g7 = ad._alias[3]
    assert int(ids[0, 0]) == STOP and backend.state_io[n0][:3] == (g7, 128, pc.store.entries[k128].device_entry)
    assert kv.state[g7][128:] == a7[128:] and pc.stats["mm_snapshots"] == s_mm0 and g7 in ad._mm_failed
    assert g7 != g_dead and ad._alias[2] == g_dead  # (the dead request's slot is reserved)
    d0 = ad.mm_stats["dead_rows"]
    _decode(ad, kv, [0, 0, STOP, STOP], [-1, -1, len(a4), len(a7)], [[], [], row_a4, row_a7], read=True)
    assert ad.mm_stats["dead_rows"] == d0 + 1  # (the dead row only; a7 decodes as an ordinary row)
    ad.release_request(2)
    assert not ad._dead_g
    ad.release_request(3)
    # the same failure on an intermediate chunk [256, 384): dropped (its head is discarded), so the request's next chunk
    # arrives as a new request at 384 -- it fails again while the image is in no cache (stop token, nothing written),
    # and runs from 0 (its image restaged) once the feature cache holds it
    a5 = img[:256] + _prompt(256, 78)
    for slot, cached in ((3, False), (2, True)):
        row_a5 = _blocks(0, 300)[:4] + _blocks(slot, len(a5))[4:]
        n_io = len(backend.state_io)
        ad.prefill_forward(_history([a5[:384]]), page_table=_table([row_a5[:6]], 1), kv_cache=kv, prompt_lens=[384],
                           start_pos=[256], empty_slots=[slot], sampling_params=None, next_token_ids=[a5[384]],
                           **stripped(lo, n_img, "img-r"))  # fmt: skip
        assert len(backend.state_io) == n_io and set(row_a5[4:6]) <= ad._unwritten
        assert ad._alias[slot] not in gen.live_slots(kv) and ad._alias[slot] not in ad._mm_failed
        if cached:  # (the image reaches the feature cache, e.g. through another request)
            ad._mm_features(MMItem("image", torch.full((128, 4), 8.0), torch.tensor([[1, 8, 16]]), lo, n_img), "img-r")
        ids, _ = ad.prefill_forward(_history([a5]), page_table=_table([row_a5], 1), kv_cache=kv, prompt_lens=[len(a5)],
                                    start_pos=[384], empty_slots=[slot], sampling_params=_greedy(1),
                                    next_token_ids=[-1], **stripped(lo, n_img, "img-r"))  # fmt: skip
        g5 = ad._alias[slot]
        if cached:
            assert backend.state_io[n_io][1] == 0 and kv.state[g5] == _ledger(a5, lo, lo + n_img)
            assert int(ids[0, 0]) == (a5[-1] + 1) % VOCAB and not set(row_a5) & ad._unwritten
        else:
            assert int(ids[0, 0]) == STOP and len(backend.state_io) == n_io and set(row_a5[4:8]) <= ad._unwritten
        ad.release_request(slot)
    # a text document's snapshot at 128 (the token-id key) serves an image question about it: the image starts at 136
    doc = _prompt(128, 5)
    t1 = doc + _prompt(40, 50)
    row1 = _blocks(1, len(t1))
    steps(ad, t1, 1, [128, len(t1)], row1, **none)
    e128 = pc.store.entries[pc.store.key(t1, 128)]
    ad.release_request(1)
    t2 = doc + _prompt(30, 20)  # a text request on the multimodal class attaches as on the text class
    assert ad.confirm_prefix_cache_hit(t2, [], 128) == 128
    ad.prefill_forward(_history([t2]), page_table=_table([row1[:2] + _blocks(3, len(t2))[2:]], 1), kv_cache=kv,
                       prompt_lens=[len(t2)], start_pos=[128], empty_slots=[3], sampling_params=_greedy(1), **none)  # fmt: skip
    assert backend.state_io[-1] == (ad._alias[3], 128, e128.device_entry, None) and kv.state[ad._alias[3]] == t2
    ad.release_request(3)
    i2 = doc + _mm_prompt(64, 8, 40, 7)  # the image at [136, 168) (positions below 256: exact in the mock's bf16 rows)
    att0 = pc.stats["mm_attaches"]
    assert ad.confirm_prefix_cache_hit(i2, [("img-b", 136, 32, "image")], 128) == 128
    n0 = len(backend.state_io)
    ids, _ = ad.prefill_forward(_history([i2]), page_table=_table([row1[:2] + _blocks(2, len(i2))[2:]], 1),
                                kv_cache=kv, prompt_lens=[len(i2)], start_pos=[128], empty_slots=[2],
                                sampling_params=_greedy(1), **_items(136, 32, ident="img-b", fill=1.0))  # fmt: skip
    g = ad._alias[2]
    assert backend.state_io[n0:] == [(g, 128, e128.device_entry, None)] and kv.state[g] == _ledger(i2, 136, 168)
    assert int(ids[0, 0]) == (i2[-1] + 1) % VOCAB and encoded[-1] == [32] and pc.stats["mm_attaches"] == att0 + 1
    ad.release_request(2)
    # a failed image request at the text document's hit whose snapshot is gone: no image lies below its start, so it
    # runs from 0 as text (the same KV for the document's shared blocks)
    pc.store.evict(pc.store.key(t1, 128))
    kw8 = dict(pixel_values=[[None]], image_grid_thw=[[None]], pixel_values_videos=[[torch.zeros(128, 4)]],
               video_grid_thw=[[None]], mm_placeholder_offsets=[[136]],
               mm_placeholder_lengths=[[32]], mm_identifiers=[["vid-2"]])  # fmt: skip
    n0 = len(backend.state_io)
    ids, _ = ad.prefill_forward(_history([i2]), page_table=_table([row1[:2] + _blocks(2, len(i2))[2:]], 1),
                                kv_cache=kv, prompt_lens=[len(i2)], start_pos=[128], empty_slots=[2],
                                sampling_params=_greedy(1), **kw8)  # fmt: skip
    assert int(ids[0, 0]) == STOP and [io[1:3] for io in backend.state_io[n0:]] == [(0, None), (128, None)]
    assert kv.state[ad._alias[2]] == i2  # (as text: raw image ids)
    ad.release_request(2)
    # an image request without item keys (no identifiers from the plugin): neither snapshots nor attaches; admitted at
    # 256 all the same, it re-runs from 0 with its image staged
    n0, x0, r0, n_entries = (
        len(backend.state_io),
        pc.stats["mm_excluded"],
        ad.mm_stats["restarts"],
        len(pc.store.entries),
    )
    steps(ad, img, 2, [128, 256, 300], _blocks(2, 300), **_items(lo, n_img, fill=5.0))
    assert [io[3] for io in backend.state_io[n0:]] == [None] * 3 and pc.stats["mm_excluded"] == x0 + 2
    assert len(pc.store.entries) == n_entries and kv.state[ad._alias[2]] == _ledger(img, lo, lo + n_img)
    ad.release_request(2)
    n0 = len(backend.state_io)
    ad.prefill_forward(_history([img]), page_table=_table([_blocks(3, 300)], 1), kv_cache=kv, prompt_lens=[300],
                       start_pos=[256], empty_slots=[3], sampling_params=_greedy(1), **_items(lo, n_img, fill=5.0))  # fmt: skip
    assert [io[1:3] for io in backend.state_io[n0:]] == [(0, None), (128, None), (256, None)]
    assert ad.mm_stats["restarts"] == r0 + 1 and kv.state[ad._alias[3]] == _ledger(img, lo, lo + n_img)
    ad.release_request(3)
    bad_rows = dict(mm_placeholder_offsets=[[1, 9]], mm_placeholder_lengths=[[4, 4]], mm_identifiers=[["x"]])
    assert ad._mm_keys(bad_rows, 0) is None and ad._mm_keys(none, 0) == ()
    assert ad._mm_keys(_items(lo, n_img, ident="img-a"), 0) == ia
    # GLM53_STACK_PREFIX_EXACT without the cut: a text prompt's last chunk is split at its last 128 boundary and
    # snapshotted there, as on the text class (the 1M profile's warm turns attach at that snapshot); an image prompt's
    # is not split (the head-less inner call carries no image input)
    pc.exact, pc.exact_min = True, 64
    s0 = pc.stats["exact_splits"]
    t3 = _prompt(200, 33)
    steps(ad, t3, 2, [200], _blocks(0, 200), **none)
    assert (
        pc.stats["exact_splits"] == s0 + 1
        and pc.store.key(t3, 128) in pc.store.entries
        and kv.state[ad._alias[2]] == t3
    )
    i3, s_mm0 = _mm_prompt(200, 20, 52, 11), pc.stats["mm_snapshots"]
    steps(ad, i3, 3, [200], _blocks(3, 200), **_items(20, 32, ident="img-c", fill=2.0))
    assert pc.stats["exact_splits"] == s0 + 1 and kv.state[ad._alias[3]] == _ledger(i3, 20, 52)
    assert (
        pc.stats["mm_snapshots"] == s_mm0
        and mm_key(pc.store.key(i3, 128), (("img-c", 20, 32),), 128) not in pc.store.entries
    )
    ad.release_request(2)
    ad.release_request(3)
    # vLLM registers a held tail's full blocks as computed before any call writes them: C's snapshot at 256, then H (the
    # same prompt) holds [128, 200), its block [128, 192) unwritten; B's hit at 256 shares that block (vLLM keeps the
    # first registered copy) -- B is prefilled from 0 instead of attaching over it; H's next chunk resumes as before
    hp = _mm_prompt(300, 20, 52, 81)
    kwh = _items(20, 32, ident="img-h", fill=7.0)
    row_c = _blocks(0, 300)
    steps(ad, hp, 0, [128, 256, 300], row_c, **kwh)
    ad.release_request(0)
    row_h, u0 = _blocks(2, 300), set(ad._unwritten)
    ad.prefill_forward(_history([hp[:200]]), page_table=_table([row_h[:4]], 1), kv_cache=kv, prompt_lens=[200],
                       start_pos=[0], empty_slots=[2], sampling_params=None, next_token_ids=[hp[200]], **kwh)  # fmt: skip
    gh = ad._alias[2]
    assert ad._held == {gh: 200} and ad._unwritten - u0 == {row_h[2]}
    hb = hp + _prompt(30, 83)
    row_b = row_c[:2] + [row_h[2]] + row_c[3:4] + _blocks(3, len(hb))[4:]
    assert ad.confirm_prefix_cache_hit(hb, [("img-h", 20, 32, "image")], 256) == 256
    n0, u0 = len(backend.state_io), pc.stats.get("unwritten_refused", 0)
    ad.prefill_forward(_history([hb]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(hb)],
                       start_pos=[256], empty_slots=[3], sampling_params=_greedy(1), **stripped(20, 32, "img-h"))  # fmt: skip
    assert backend.state_io[n0][1:3] == (0, None) and pc.stats["unwritten_refused"] == u0 + 1
    assert kv.state[ad._alias[3]] == _ledger(hb, 20, 52) and row_h[2] not in ad._unwritten  # (B wrote it)
    ad.prefill_forward(_history([hp]), page_table=_table([row_h], 1), kv_cache=kv, prompt_lens=[300], start_pos=[200],
                       empty_slots=[2], sampling_params=_greedy(1), **kwh)  # fmt: skip
    assert kv.state[gh] == _ledger(hp, 20, 52) and not set(row_h[:4]) & ad._unwritten
    # a failed image request (an inconsistent item) runs as text from 0: its blocks hold text KV under vLLM's image
    # hashes, so they join the unwritten set
    vid = _mm_prompt(256, 20, 52, 85)
    row_v = _blocks(1, 256)
    ids, _ = ad.prefill_forward(_history([vid]), page_table=_table([row_v], 1), kv_cache=kv, prompt_lens=[256],
                                start_pos=[0], empty_slots=[1], sampling_params=_greedy(1),
                                pixel_values_videos=[[torch.zeros(256, 4)]], video_grid_thw=[[None]])  # fmt: skip
    assert int(ids[0, 0]) == STOP and set(row_v[:4]) <= ad._unwritten
    # with GLM53_STACK_PREFIX_CUT: an image prompt's intermediate chunk is held on the grid and snapshots its end (128)
    # under its image key, no cut; its final chunk takes the in-pass cut at 256; the next turn attaches the cut
    monkeypatch.setattr(gvs, "PREFIX_CUT", True)
    ad, backend, gen, kv, encoded = _mm_adapter(backend=_MockMMPrefixCutBackend(B))
    pc = ad.prefix
    assert pc.cut
    pc.exact, pc.exact_min = True, 32
    i4 = _mm_prompt(300, 20, 52, 13)
    i4k = (("img-d", 20, 32),)
    kw = _items(20, 32, ident="img-d", fill=3.0)
    ad.prefill_forward(_history([i4[:200]]), page_table=_table([_blocks(0, 200)], 1), kv_cache=kv, prompt_lens=[200],
                       start_pos=[0], empty_slots=[0], sampling_params=None, next_token_ids=[i4[200]], **kw)  # fmt: skip
    g = ad._alias[0]
    k4 = mm_key(pc.store.key(i4, 128), i4k, 128)
    assert pc.stats["exact_splits"] == 0 and not backend.cuts and kv.state[g] == _ledger(i4[:128], 20, 52)
    assert set(pc.store.entries) == {k4} and ad._held == {g: 200}
    ad.prefill_forward(_history([i4]), page_table=_table([_blocks(0, 300)], 1), kv_cache=kv, prompt_lens=[300],
                       start_pos=[200], empty_slots=[0], sampling_params=_greedy(1), next_token_ids=[-1], **kw)  # fmt: skip
    k256 = mm_key(pc.store.key(i4, 256), i4k, 256)
    e256 = pc.store.entries[k256]
    assert backend.cuts == [(g, 128, 128, 256, e256.device_entry)]  # (the piece [128, 256) carries the cut)
    assert kv.state[B + e256.device_entry] == _ledger(i4, 20, 52)[:256]
    assert kv.state[g] == _ledger(i4, 20, 52) and pc.stats["exact_cuts"] == 1
    ad.release_request(0)
    i5 = i4 + _prompt(30, 40)
    assert ad.confirm_prefix_cache_hit(i5, [("img-d", 20, 32, "image")], 256) == 256
    ad.prefill_forward(_history([i5]), page_table=_table([_blocks(0, 300)[:4] + _blocks(1, len(i5))[4:]], 1),
                       kv_cache=kv, prompt_lens=[len(i5)], start_pos=[256], empty_slots=[1], sampling_params=_greedy(1),
                       next_token_ids=[-1], **stripped(20, 32, "img-d"))  # fmt: skip
    assert backend.state_io[-1][:3] == (ad._alias[1], 256, e256.device_entry) and kv.state[ad._alias[1]] == _ledger(
        i5, 20, 52
    )
    assert encoded == [[32]] and pc.stats["mm_attaches"] == 1
    ad.release_request(1)
    # a hit that cannot attach and whose stripped image is in no cache, with the cut at 256 planned: the request fails,
    # the cut is never written and its device entry is returned
    i4q = i4[:256] + _prompt(44, 43)
    free0, c0, n_io = len(pc.store.free_device), len(backend.cuts), len(backend.state_io)
    ids, _ = ad.prefill_forward(_history([i4q]), page_table=_table([_blocks(2, 300)], 1), kv_cache=kv, prompt_lens=[300],
                                start_pos=[128], empty_slots=[2], sampling_params=_greedy(1), next_token_ids=[-1],
                                **stripped(20, 32, "img-q"))  # fmt: skip
    assert int(ids[0, 0]) == STOP and len(backend.cuts) == c0 and len(pc.store.free_device) == free0 and not pc._pending
    assert len(backend.state_io) == n_io  # (the failed hit did not run)
    ad.release_request(2)
    # an image request admitted at the hit with an intermediate chunk: attaches 256 and holds its tail at 384 (the
    # snapshot there under its image key)
    i6 = i4[:256] + _prompt(250, 41)
    row6 = _blocks(0, 300)[:4] + _blocks(1, len(i6))[4:]
    assert ad.confirm_prefix_cache_hit(i6, [("img-d", 20, 32, "image")], 256) == 256
    n0 = len(backend.state_io)
    ad.prefill_forward(_history([i6[:400]]), page_table=_table([row6[:7]], 1), kv_cache=kv, prompt_lens=[400],
                       start_pos=[256], empty_slots=[1], sampling_params=None, next_token_ids=[i6[400]],
                       **stripped(20, 32, "img-d"))  # fmt: skip
    g6 = ad._alias[1]
    e384 = pc.store.entries[mm_key(pc.store.key(i6, 384), i4k, 384)]
    assert backend.state_io[n0] == (g6, 256, e256.device_entry, e384.device_entry) and ad._held == {g6: 400}
    assert kv.state[g6] == _ledger(i6[:384], 20, 52)
    # its next intermediate chunk [400, 430) has no grid position past 384: idle, beside a new image prompt whose
    # snapshot at 256 is keyed by ITS item (the idle call's remapped rows)
    i7 = _mm_prompt(256, 30, 62, 17)
    kwf = _items(30, 32, ident="img-f", fill=6.0)
    kw2 = dict(pixel_values=[[None], kwf["pixel_values"][0]], image_grid_thw=[[None], kwf["image_grid_thw"][0]],
               mm_placeholder_offsets=[[20], [30]], mm_placeholder_lengths=[[32], [32]],
               mm_identifiers=[["img-d"], ["img-f"]])  # fmt: skip
    out = ad.prefill_forward(_history([i6[:430], i7]), page_table=_table([row6[:7], _blocks(2, 256)], 2), kv_cache=kv,
                             prompt_lens=[430, 256], start_pos=[400, 0], empty_slots=[1, 2], sampling_params=None,
                             next_token_ids=[i6[430], -1], **kw2)  # fmt: skip
    assert ad._held[g6] == 430 and kv.state[g6] == _ledger(i6[:384], 20, 52) and float(out[0].abs().sum()) == 0.0
    kf = mm_key(pc.store.key(i7, 256), (("img-f", 30, 32),), 256)
    assert kf in pc.store.entries and kv.state[ad._alias[2]] == _ledger(i7, 30, 62)
    ad.release_request(2)
    # a new request at the hit whose first chunk [256, 290) has no aligned position past 256 waits whole (idle, not
    # admitted); its next chunk -- arriving in another plugin slot (the plugin's slots move) -- starts off the grid and
    # resumes at its longest snapshot (256: found by its tokens and image), held by the call, and holds its tail at 384
    i9 = i4[:256] + _prompt(200, 61)
    row9 = _blocks(0, 300)[:4] + _blocks(3, len(i9))[4:]
    out = ad.prefill_forward(_history([i9[:290]]), page_table=_table([row9[:5]], 1), kv_cache=kv, prompt_lens=[290],
                             start_pos=[256], empty_slots=[3], sampling_params=None, next_token_ids=[i9[290]],
                             **stripped(20, 32, "img-d"))  # fmt: skip
    assert float(out.abs().sum()) == 0.0 and ad.mm_stats["idle"] >= 1 and ad._alias[3] not in gen.live_slots(kv)
    assert pc.resume_point(torch.tensor(i9), 290, i4k) == 256 and pc.resume_point(torch.tensor(i9), 290, ()) == 0
    n0, held_seen = len(backend.state_io), []
    hold = pc.holding
    pc.holding = lambda rows: held_seen.append(dict(rows)) or hold(rows)
    ad.prefill_forward(_history([i9[:400]]), page_table=_table([row9[:7]], 1), kv_cache=kv, prompt_lens=[400],
                       start_pos=[290], empty_slots=[2], sampling_params=None, next_token_ids=[i9[400]],
                       **stripped(20, 32, "img-d"))  # fmt: skip
    pc.holding = hold
    g9 = ad._alias[2]
    assert [{p: r[0] for p, r in h.items()} for h in held_seen] == [{2: 256}] and ad._resume_at == {2: (290, 256)}
    assert backend.state_io[n0][:3] == (g9, 256, e256.device_entry) and ad._held == {g6: 430, g9: 400}
    assert kv.state[g9] == _ledger(i9[:384], 20, 52)
    ad.release_request(2)
    # an idle call (A waits again) beside a new image hit that cannot attach (its entry evicted): the inner call of the
    # idle split gets the kept row's image lists, so the row runs from 0 with its stripped image from the feature cache
    i10 = i7 + _prompt(40, 66)
    pc.store.evict(kf)
    kw3 = dict(pixel_values=[[None], [None]], image_grid_thw=[[None], [None]], mm_placeholder_offsets=[[20], [30]],
               mm_placeholder_lengths=[[32], [32]], mm_identifiers=[["img-d"], ["img-f"]])  # fmt: skip
    r0 = ad.mm_stats["restarts"]
    ad.prefill_forward(_history([i6[:440], i10]), page_table=_table([row6[:7], _blocks(2, len(i10))], 2), kv_cache=kv,
                       prompt_lens=[440, len(i10)], start_pos=[430, 256], empty_slots=[1, 2], sampling_params=None,
                       next_token_ids=[i6[440], -1], **kw3)  # fmt: skip
    assert ad._held[g6] == 440 and ad.mm_stats["restarts"] == r0 + 1
    assert kv.state[ad._alias[2]] == _ledger(i10, 30, 62)
    # a waited request whose hit entry (256) is evicted during the wait resumes at its longest snapshot below (128)
    i11 = i4[:256] + _prompt(120, 71)
    row11 = _blocks(0, 300)[:4] + _blocks(3, len(i11))[4:]
    ad.prefill_forward(_history([i11[:300]]), page_table=_table([row11[:5]], 1), kv_cache=kv, prompt_lens=[300],
                       start_pos=[256], empty_slots=[3], sampling_params=None, next_token_ids=[i11[300]],
                       **stripped(20, 32, "img-d"))  # fmt: skip
    pc.store.evict(k256)
    assert pc.resume_point(torch.tensor(i11), 300, i4k) == 128 and k4 in pc.store.entries
    n0, held_seen = len(backend.state_io), []
    pc.holding = lambda rows: held_seen.append(dict(rows)) or hold(rows)
    ad.prefill_forward(_history([i11]), page_table=_table([row11], 1), kv_cache=kv, prompt_lens=[len(i11)],
                       start_pos=[300], empty_slots=[0], sampling_params=_greedy(1), next_token_ids=[-1],
                       **stripped(20, 32, "img-d"))  # fmt: skip
    pc.holding = hold
    g11 = ad._alias[0]
    assert [{p: r[0] for p, r in h.items()} for h in held_seen] == [{0: 128}]
    assert backend.state_io[n0][:3] == (g11, 128, pc.store.entries[k4].device_entry)
    assert kv.state[g11] == _ledger(i11, 20, 52)
    # the decode guard is only for dropped requests: a decode row of an inactive slot no drop recorded still raises
    assert not ad._dead_g and ad._alias[3] not in gen.live_slots(kv)
    with expect_error(ValueError, "slot"):
        _decode(ad, kv, [0, 0, 0, 1], [-1, -1, -1, 70], [[], [], [], _blocks(3, 128)], read=True)


# the HF reference prompt of demo/sample_prompts/shapes_hello.png + the question (doc/vision/multimodal.md: 286 tokens,
# the 256 image tokens at rows 11..266, </think> appended)
DEMO_IMAGE = Path(__file__).resolve().parents[1] / "demo" / "sample_prompts" / "shapes_hello.png"
DEMO_QUESTION = "What shapes and what word are in this image? Answer in one sentence."
DEMO_HEAD = [154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 154830]
DEMO_TAIL = [154831, 3838, 20770, 323, 1128, 3409, 525, 304, 419, 2168, 30, 21754, 304, 825, 11646, 13, 154828, 154841,
             154842]  # fmt: skip
_PROCESSOR_PROBE = r"""
import json, os, sys
from pathlib import Path
from models.demos.glm53_flash.tt import generator_vllm_stack as gvs  # before vLLM: the module's fabric probe stays off
import vllm  # noqa: F401
from PIL import Image
from transformers import AutoTokenizer
from vllm.config import ModelConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.processing import ProcessorInputs
from vllm.multimodal.processing.context import TimingContext

snap, image, question = sys.argv[1:4]
api = gvs._vllm_multimodal_api()
cls = gvs.declare_multimodal_class(api)  # what the module declares when the plugin imports it inside vLLM
mc = ModelConfig(model=snap, tokenizer=snap, dtype="bfloat16", max_model_len=4096)
MULTIMODAL_REGISTRY._get_model_cls = lambda model_config: cls  # the plugin's override resolves the arch to the adapter
proc = MULTIMODAL_REGISTRY.create_processor(mc)
tk = AutoTokenizer.from_pretrained(snap)
msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
text = tk.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + "</think>"
img = Image.open(image).convert("RGB")
out = proc.apply(ProcessorInputs(tk.encode(text, add_special_tokens=False), proc.info.parse_mm_data({"image": [img]})),
                 TimingContext(enabled=False))
data = out["mm_kwargs"].get_data()
ph = out["mm_placeholders"]["image"][0]
print("PROBE " + json.dumps(dict(module=api.processor_module, mm=bool(cls.supports_multimodal),
      bases=[c.__name__ for c in cls.__mro__], processor=type(proc).__name__, ids=list(out["prompt_token_ids"]),
      grid=data["image_grid_thw"].reshape(-1).tolist(), pixels=list(data["pixel_values"].shape),
      placeholder=[ph.offset, ph.length], ttnn="ttnn" in sys.modules)))
"""


def test_registered_processor_encodes_the_demo_image():
    """The processor GLM53StackForConditionalGeneration registers in a real vLLM (0.31: vllm.models.glm5next.common;
    0.30: .nvidia) on the demo image + question: the HF reference's 286 ids (256 image tokens at rows 11..266), grid
    (1, 32, 32), 1024 patches, placeholder [11, 256) -- the plugin's mm_placeholder_offsets / _lengths. Runs in a
    subprocess of GLM53_VLLM_PYTHON (a python with vLLM; VLLM_PLUGINS="" so no TT platform plugin imports ttnn) over
    the checkpoint (MODEL_WEIGHTS_DIR / the HF cache); skipped without them."""
    from models.demos.glm53_flash.reference.checkpoint import default_snapshot_dir

    py = os.environ.get("GLM53_VLLM_PYTHON", "")
    if not py or not Path(py).exists():
        pytest.skip("GLM53_VLLM_PYTHON (a python with vLLM) not set")
    try:
        snap = default_snapshot_dir()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no GLM-5.3-Flash checkpoint ({exc})")
    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ, VLLM_PLUGINS="", PYTHONPATH=str(root), OMP_NUM_THREADS="8")
    res = subprocess.run([py, "-c", _PROCESSOR_PROBE, str(snap), str(DEMO_IMAGE), DEMO_QUESTION], env=env, cwd=root,
                         capture_output=True, text=True, timeout=600)  # fmt: skip
    line = [ln for ln in res.stdout.splitlines() if ln.startswith("PROBE ")]
    assert res.returncode == 0 and line, f"processor probe failed ({res.returncode}):\n{res.stderr[-4000:]}"
    got = json.loads(line[-1][len("PROBE ") :])
    assert got["module"] in gvs.GLM5NEXT_PROCESSOR_MODULES and got["mm"] is True
    assert "SupportsMultiModal" in got["bases"] and got["processor"] == "Glm5NextMultiModalProcessor"
    assert got["ids"] == DEMO_HEAD + [IMAGE_TOKEN_ID] * 256 + DEMO_TAIL
    assert got["grid"] == [1, 32, 32] and got["pixels"] == [1024, 1176] and got["placeholder"] == [11, 256]
    assert got["ttnn"] is False


# ------------------------------------------------------------------------------- the device tower (GLM53_STACK_MM_ENCODER)
def test_device_tower_l1_plan_fits_beside_the_stack():
    """The stack's device tower (DeviceVisionEncoder's TtVisionTower kwargs) at every patch bucket of a tower call
    (VisionRuntime: 1024 .. 4096 patches + the 32-row pad window): every linear has an explicit 2D-multicast plan
    within the 512 KiB per-core budget on the 8x4's 12 x 10 grid (and 13 / 11 x 10) whose blocks satisfy the matmul
    factory's divisibility rules and core counts, ending below the stack's CB end ruling; the SDPA with the 32-row Q
    chunk ends below it too, while the default tower's 64-row chunk would cross the stack's binding L1 floor."""
    from models.demos.glm53_flash.tt import memory_plan as MP

    assert MP.STACK_CB_BASE == 291_968 and MP.STACK_CB_END == 1_330_000
    budget = 512 * 1024
    for gx, gy in ((12, 10), (13, 10), (11, 10)):
        for patches in (1024, 2048, 3072, 4096):
            rows = patches + 32
            for name, m, k, n, in0, in1, out, bias in MP.tower_matmul_shapes(rows):
                p = MP.tower_mm_plan(gx, gy, m, k, n, in0=in0, in1=in1, out=out, bias=bias, budget=budget)
                pm, pn, oh, ow, bw = (p[f] for f in ("per_core_M", "per_core_N", "out_block_h", "out_block_w",
                                                     "in0_block_w"))  # fmt: skip
                sh, sw = p["out_subblock_h"], p["out_subblock_w"]
                assert pm % oh == 0 and pn % ow == 0 and oh % sh == 0 and ow % sw == 0 and sh * sw <= 4, (name, p)
                assert (
                    k % bw == 0 and -(-m // pm) <= gy and -(-n // pn) <= gx and p["cores"] == (-(-n // pn), -(-m // pm))
                )
                assert p["l1_bytes"] == MP.tower_mm_bytes(oh, ow, bw, in0, in1, out, bias) <= budget, (name, p)
                assert MP.STACK_CB_BASE + p["l1_bytes"] < MP.STACK_CB_END
            sdpa = MP.tower_sdpa_cb_bytes(32, 1024, rows, cores=gx * gy)
            assert MP.STACK_CB_BASE + sdpa < MP.STACK_CB_END, (rows, sdpa)
    assert MP.tower_sdpa_cb_bytes(32, 1024, 1056) == 833_568  # the 448 x 448 call
    assert MP.STACK_CB_BASE + MP.tower_sdpa_cb_bytes(64, 1024, 1056) > 1_334_720  # the validated default-L1 chunk
    with expect_error(ValueError, "no tower matmul plan"):  # the merger's gate | up as ONE weight does not fit
        MP.tower_mm_plan(12, 10, 9, 128, 640, in0=4096, in1=2048, out=4096, bias=0, budget=budget)


def test_mm_encoder_selection(monkeypatch):
    """GLM53_STACK_MM_ENCODER: device (the default with a backend) registers the tower's build + warm-up as the
    backend's pre-capture hook and refuses a call before it ran; hf_cpu is the default without one; none disables
    image input; another value is refused; the host encoder runs a video as one (1, h, w) window per 2-frame group
    (HF get_video_features). The device encoder's tower kwargs follow the GLM53_STACK_MM_TOWER_* knobs
    (TRACE: its replays, on by default). The multimodal class captures the device encoder's traces after every traced
    warm-up call (never after an untraced one) and releases them at teardown. The encoder (a child with a stub ttnn):
    a call replays only while the mesh holds no more memory per bank and no smaller largest free block than after the
    capture, else eager; the capture runs again only when the memory changed, is skipped without trace room, and a
    failed one is released (eager) -- except one left open, which is raised; TowerTraces.capture ends and releases a
    capture whose forward or end fails."""
    host, grids = gvs.HostVisionEncoder(Path("/nonexistent")), []
    host.model = lambda pv, grid_thw: grids.append(grid_thw.tolist()) or SimpleNamespace(
        pooler_output=torch.zeros(int(pv.shape[0]) // 4, 4)
    )
    out = host([MMItem("video", torch.zeros(256, 4), torch.tensor([[2, 8, 16]]))])
    assert grids == [[[1, 8, 16], [1, 8, 16]]] and tuple(out[0].shape) == (64, 4)
    backend = SimpleNamespace(mesh=object(), pre_capture_hooks=[])
    enc = gvs.make_mm_encoder(Path("/nonexistent"), env={}, backend=backend)
    assert isinstance(enc, gvs.DeviceVisionEncoder) and backend.pre_capture_hooks == [enc.attach]
    assert enc.tower_kw == dict(mm_l1_budget=512 * 1024, sdpa_chunks=(32, 1024), split_swiglu=True)
    assert enc.max_patches == 4096 and enc.fence and enc.seal and enc.runtime is None
    with expect_error(RuntimeError, "pre-capture hook"):
        enc([])
    env = {"GLM53_STACK_MM_TOWER_MM_KB": "384", "GLM53_STACK_MM_TOWER_SDPA": "32,512", "GLM53_STACK_MM_TOWER_PATCHES": "1024",
           "GLM53_STACK_MM_TOWER_FENCE": "0", "GLM53_STACK_MM_TOWER_SEAL": "0"}  # fmt: skip
    enc2 = gvs.make_mm_encoder(Path("/nonexistent"), env=dict(env, GLM53_STACK_MM_ENCODER="device"), backend=backend)
    assert enc2.tower_kw["mm_l1_budget"] == 384 * 1024 and enc2.tower_kw["sdpa_chunks"] == (32, 512)
    assert enc2.max_patches == 1024 and not enc2.fence and not enc2.seal and len(backend.pre_capture_hooks) == 2
    assert gvs.make_mm_encoder(Path("/nonexistent"), env={"GLM53_STACK_MM_ENCODER": "none"}, backend=backend) is None
    with expect_error(ValueError, "needs the stack backend"):
        gvs.make_mm_encoder(Path("/nonexistent"), env={"GLM53_STACK_MM_ENCODER": "device"})
    with expect_error(ValueError, "device \\| hf_cpu \\| none"):
        gvs.make_mm_encoder(Path("/nonexistent"), env={"GLM53_STACK_MM_ENCODER": "gpu"}, backend=backend)
    no_trace = gvs.make_mm_encoder(Path("/nonexistent"), env={"GLM53_STACK_MM_TOWER_TRACE": "0"}, backend=backend)
    assert enc.trace and not no_trace.trace and enc.mem0 is None
    calls = []
    monkeypatch.setattr(gvs.DeviceVisionEncoder, "capture", lambda self: calls.append(("capture", self)))
    monkeypatch.setattr(gvs.DeviceVisionEncoder, "release_traces", lambda self: calls.append(("release", self)))
    dev = object.__new__(gvs.DeviceVisionEncoder)
    ad, _, _, kv, _ = _mm_adapter(warm_encoder=dev)  # (its warm-up: prefill then decode, both traced)
    assert calls == [("capture", dev)] * 2
    ad.mm_encoder = dev
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=False)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=False, max_batch_size=B)
    assert len(calls) == 2
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B)
    ad.release_persistent_capture()
    assert calls[2:] == [("capture", dev), ("release", dev)]
    monkeypatch.undo()
    _stub_child_fn(_vision_encoder_child, "VISION_ENCODER_OK")
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------------------------------ Stage 17 M0: the spec loop
# Glm53Generator.generate_batch(spec_k=K) over a CPU stand-in of the backend's speculative step (tt/spec_mtp.py SpecMTP's
# host contract: set_page_table / enter / step / read / leave + StackBackend.arm_mtp_prefill / disarm_mtp_prefill).
class _VerifyHeadMask:
    """the verify head's own vocab mask on a spec mock (tt/spec_mtp.py SpecMTP.set_token_mask / clear_token_mask,
    GLM53_SPEC_DEVICE_MASK; built only where token_masks is True): verify row r (user u's column j = u (K + 1) + j)
    takes the model's pick when its mask allows it, else the lowest id the mask allows (the device top-K's tie break
    over the mock's equal logits)"""

    token_masks = False

    def set_token_mask(self, rows) -> None:
        assert self.token_masks, "set_token_mask on a verify head built without the vocab mask"
        self.vmask = {int(r): torch.as_tensor(w).clone() for r, w in rows.items()}
        self.__dict__.setdefault("vmask_calls", []).append(("set", sorted(self.vmask)))

    def clear_token_mask(self) -> None:
        self.vmask = {}
        self.__dict__.setdefault("vmask_calls", []).append(("clear",))

    def _vpick(self, row: int, nxt: int) -> int:
        w = getattr(self, "vmask", {}).get(int(row))
        if w is None:
            return nxt
        allowed = [t for t in range(VOCAB) if (int(w[t // 32]) >> (t % 32)) & 1]
        return nxt if nxt in allowed else allowed[0]


class _MockSpec(_VerifyHeadMask):
    """The speculative step of the lone user in slot 0 on the mock: the bootstrap drafts K tokens after the next input;
    a step "verifies" [bonus, d1..dK] with the mock model (a_j = (row j + 1) % V, kernels/spec/spec_ctl.cpp ACCEPT: n =
    the longest prefix with a_(j-1) == d_j), the slot's state ledger takes the committed rows b, d1..dn, the bonus a_n
    goes to token row 0 and the next K drafts follow -- right for the first good(step) of them, then wrong."""

    def __init__(self, be, K: int, good):
        self.be, self.K, self.good = be, K, good
        self.pos_cap, self.mtp, self.mw_cu = None, object(), K + 1
        self.counters = dict(enters=0, steps=0, leaves=0)
        self.rows, self._rec, self._drafts = None, None, []

    def _make_drafts(self, bonus: int, step: int) -> list:
        out, t = [], int(bonus)
        for i in range(self.K):
            t = (t + 1) % VOCAB
            out.append(t if i < self.good(step) else (t + 5) % VOCAB)
        return out

    def set_page_table(self, row):
        self.rows = torch.as_tensor(row).clone()

    def enter(self, row):
        io = self.be.io
        b, c = int(io.tokens.t[0]), int(io.cur_pos.t[0]) - 1  # BOOT: c = the plain position - 1
        self._drafts = self._make_drafts(b, 0)
        self._rec = dict(n=0, c=c, a=[b] * (self.K + 1), committed=[b], drafts=list(self._drafts), steps=0)
        self.counters["enters"] += 1

    def step(self, blocking: bool = False):
        io, st = self.be.io, self.be.kv.state[0]
        c = self._rec["c"] + self._rec["n"] + 1  # pos_v row 0
        rows = [int(io.tokens.t[0])] + self._drafts
        assert len(st) == c, f"verify at {c}: the slot's state holds {len(st)} tokens"
        # the step addresses positions c .. c + 2K (verify + the next drafts): mapped in the published device table (the
        # null block 0 marks the row's uncovered tail; GLM53_SPEC_PT_DEFER publishes a grown row behind the first step)
        pt = getattr(getattr(io, "page_table", None), "t", None)
        if pt is not None and pt.dim() == 2 and int(pt.shape[1]) > (c + 2 * self.K) // BLOCK_SIZE:
            assert int(pt[0, (c + 2 * self.K) // BLOCK_SIZE]) != 0, f"step at {c}: position {c + 2 * self.K} unmapped"
        a = [self._vpick(j, (r + 1) % VOCAB) for j, r in enumerate(rows)]
        n = 0
        for j in range(1, self.K + 1):
            if a[j - 1] != rows[j]:
                break
            n = j
        st.extend(rows[: n + 1])
        io.tokens.t[0] = a[n]
        self.counters["steps"] += 1
        self._drafts = self._make_drafts(a[n], self.counters["steps"])
        self._rec = dict(n=n, c=c, a=a, committed=a[: n + 1], drafts=list(self._drafts), steps=self.counters["steps"])

    def read(self) -> dict:
        return dict(self._rec)

    def abort(self) -> None:
        self.counters["aborts"] = self.counters.get("aborts", 0) + 1

    def leave(self) -> dict:
        rec = self.read()
        pos = self.be.io.cur_pos.t.clone()
        pos[0] = rec["c"] + rec["n"] + 1
        self.be.io.cur_pos.t = pos
        self.counters["leaves"] += 1
        return rec


class _MockSpecBackend(_MockStackBackend):
    """the mock + a speculative step (K drafts, `good(step)` of them right) + the MTP-cache prefill bookkeeping"""

    def __init__(self, max_batch: int, K: int, good=lambda step: 0):
        super().__init__(max_batch)
        self.K, self.good = K, good
        self.spec, self.armed, self.mtp_spans = None, None, []

    def allocate_kv_cache(self, *, max_batch, max_seq_len, num_blocks=None):
        self.kv = super().allocate_kv_cache(max_batch=max_batch, max_seq_len=max_seq_len, num_blocks=num_blocks)
        return self.kv

    def allocate_decode_io(self, kv):
        self.io = super().allocate_decode_io(kv)
        self.spec = _MockSpec(self, self.K, self.good)  # (StackBackend: SpecMTP built with the decode IO)
        return self.io

    def set_page_table_host(self, kv, page_table):
        super().set_page_table_host(kv, page_table)
        if getattr(self, "io", None) is not None:  # (the generator-owned cache: StackBackend writes the device table)
            self.io.page_table.t = torch.as_tensor(page_table).clone()

    def arm_mtp_prefill(self, slot, prompt) -> bool:
        self.armed = dict(slot=int(slot), ids=torch.as_tensor(prompt).reshape(-1).clone(), rows=0)
        return True

    def disarm_mtp_prefill(self) -> int:
        a, self.armed = self.armed, None
        return int(a["rows"]) if a else 0

    def mtp_armed_ids(self, slot):  # (StackBackend.mtp_armed_ids: the armed fill's ids, mutable)
        a = self.armed
        return a["ids"] if a is not None and a["slot"] == int(slot) else None

    def prefill_chunk(self, tokens, *, kv_cache, slot, chunk_start, n_valid, logits_rows, sample=None, io=None, **sio):
        out = super().prefill_chunk(tokens, kv_cache=kv_cache, slot=slot, chunk_start=chunk_start, n_valid=n_valid,
                                    logits_rows=logits_rows, sample=sample, io=io, **sio)  # fmt: skip
        a = self.armed
        if a is not None and a["slot"] == slot:  # (StackBackend._mtp_prefill_chunk: the ids as the replay reads them)
            p0, n = mtp_prefill_span(chunk_start, n_valid, int(a["ids"].numel()))
            if n:
                self.mtp_spans.append((p0, n, a["ids"][p0 + 1 : p0 + 1 + n].tolist()))
                a["rows"] += n
        return out


def _spec_gen(K: int, good=lambda step: 0, seq: int = SEQ):
    backend = _MockSpecBackend(B, K, good)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=seq)
    return backend, gen


def test_spec_widths_rules(monkeypatch):
    """generator.spec_widths: the 8x4 shard defaults (GLM53_SPEC_ON_SHARD=1) run every spec launch at the B = 4 chunk
    (verify width = the lone plain width, MTP rows at it: the sparse_dsa layers need no extra fabric row count);
    elsewhere the TP8 design (verify at K + 1, catch-up K + 1, chain 1) is unchanged"""
    for k in ("GLM53_SPEC_ON_SHARD", "GLM53_SPEC_VERIFY_W", "GLM53_SPEC_MTP_W"):
        monkeypatch.delenv(k, raising=False)
    assert spec_widths(1, 4) == dict(w=2, lone=4, wv=2, cu=2, ch=1, mode="k1", ts=(1, 2))
    assert spec_widths(3, 4) == dict(w=4, lone=4, wv=4, cu=4, ch=1, mode="k1", ts=(1, 4))
    monkeypatch.setenv("GLM53_SPEC_ON_SHARD", "1")
    for K in (1, 2, 3):
        assert spec_widths(K, 4) == dict(w=K + 1, lone=4, wv=4, cu=4, ch=4, mode="verify", ts=(4,)), K
    # a native B = 8 backend's lone width 8 > 4: the MTP rows stay on the TP8 design (stacked residual only <= 4)
    assert spec_widths(1, 8, (8,)) == dict(w=2, lone=8, wv=8, cu=2, ch=1, mode="k1", ts=(1, 2))
    monkeypatch.setenv("GLM53_SPEC_VERIFY_W", "")
    assert spec_widths(1, 4)["wv"] == 2 and spec_widths(1, 4)["ts"] == (2,)
    monkeypatch.setenv("GLM53_SPEC_MTP_W", "k1")
    assert spec_widths(1, 4)["ts"] == (1, 2)
    monkeypatch.setenv("GLM53_SPEC_VERIFY_W", "3")
    with expect_error(AssertionError, "must equal the lone speculative plain width"):
        spec_widths(1, 4)
    monkeypatch.setenv("GLM53_SPEC_VERIFY_W", "plain")
    monkeypatch.setenv("GLM53_SPEC_MTP_W", "verify")
    with expect_error(AssertionError, "verify width <= 4"):
        spec_widths(1, 8, (8,))
    # GLM53_SPEC_MULTI's planner on the B 16 1 M build (narrow 1 / 2 / 4, native 8, full 16), K 3: one user = today's
    # lone narrow step (4 rows); 2 users -> the native 8; 4 users -> all 16 rows; 5..8 users -> K 1 (2 rows each: a
    # group is whole row pairs); 9+ users -> plain decode
    ws = (1, 2, 4, 8)
    assert spec_multi_plan(3, 1, ws) == dict(g=4, k=3, slots=(0,), rows=4, wv=4, cu=4, ch=1)
    assert spec_multi_plan(3, 2, ws) == dict(g=4, k=3, slots=(0, 4), rows=8, wv=8, cu=8, ch=2)
    assert spec_multi_plan(3, 4, ws) == dict(g=4, k=3, slots=(0, 4, 8, 12), rows=16, wv=16, cu=16, ch=4)
    assert spec_multi_plan(3, 5, ws) == dict(g=2, k=1, slots=(0, 2, 4, 6, 8), rows=10, wv=16, cu=16, ch=8)
    assert spec_multi_plan(2, 1, ws)["g"] == 3 and spec_multi_plan(2, 2, ws)["g"] == 2  # (one user: any K + 1)
    assert spec_multi_plan(3, 8, ws)["k"] == 1 and spec_multi_plan(3, 8, ws)["slots"] == (0, 2, 4, 6, 8, 10, 12, 14)
    assert spec_multi_plan(3, 9, ws)["k"] == 0 and spec_multi_plan(3, 16, ws)["wv"] is None
    for live in range(1, 17):  # every group fits the full width, the users sit on distinct group bases
        p = spec_multi_plan(3, live, ws)
        assert p["rows"] <= 16 and len(set(p["slots"])) == live and all(s + p["g"] <= 16 for s in p["slots"])
    assert spec_multi_k_by_rows(3, 16) == ((4, 3), (8, 1), (16, 1))
    assert spec_multi_k_by_rows(1, 16) == ((8, 1), (16, 1)) and spec_multi_k_by_rows(3, 4) == ((4, 3),)
    # batch 2's fixed-G step (spec_widths groups=G, GLM53_SPEC_MULTI_USERS): G (K + 1) rows on a build width, every MTP
    # catch-up row with it (cu = wv), the chained rows at the smallest width >= G (K 1: none -- ch = w); the knobs of the
    # single-user rules
    # are not read; the sparse_dsa layers' extra fabric row counts only <= 4 (wider runs on the full width's phases)
    monkeypatch.setenv("GLM53_SPEC_VERIFY_W", "3")
    monkeypatch.setenv("GLM53_STACK_NATIVE_FAB", "pad")  # (an 8-row step below the 16-row full width: packed phases)
    assert spec_widths(3, 16, ws, groups=4) == dict(w=16, lone=16, wv=16, cu=16, ch=4, mode="multi", ts=(4,))
    assert spec_widths(3, 16, ws, groups=2) == dict(w=8, lone=8, wv=8, cu=8, ch=2, mode="multi", ts=(2,))
    assert spec_widths(1, 16, ws, groups=2) == dict(w=4, lone=4, wv=4, cu=4, ch=4, mode="multi", ts=(4,))
    assert spec_widths(1, 16, ws, groups=8) == dict(w=16, lone=16, wv=16, cu=16, ch=16, mode="multi", ts=())
    assert spec_widths(1, 8, (), groups=4)["ch"] == 8 and spec_widths(1, 4, (), groups=2)["wv"] == 4
    # GLM53_SPEC_MTP_PT_CAP: the multi-user private MTP tables at one user's cap blocks (16-entry rows), else full width
    assert spec_mtp_pt_width(16384, 512, 8, True, {}) == 512 and spec_mtp_pt_width(16384, 4096, 4, True, {}) == 4096
    assert spec_mtp_pt_width(16384, 1563, 8, True, {}) == 1568 and spec_mtp_pt_width(2048, 4096, 8, True, {}) == 2048
    assert spec_mtp_pt_width(16384, 512, 0, True, {}) == 16384 and spec_mtp_pt_width(16384, 512, 8, False, {}) == 16384
    assert spec_mtp_pt_width(16384, 512, 8, True, {"GLM53_SPEC_MTP_PT_CAP": "0"}) == 16384
    with expect_error(AssertionError, "must be a decode width of the build"):
        spec_widths(3, 16, ws, groups=3)
    with expect_error(AssertionError, "K \\+ 1 even"):
        spec_widths(2, 16, ws, groups=2)
    assert spec_multi_plan(3, 4, ws)["slots"] == (0, 4, 8, 12) and spec_multi_plan(3, 2, ws)["slots"] == (0, 4)
    assert spec_multi_groups({}) == 0 and spec_multi_groups({"GLM53_SPEC_MULTI_USERS": "4"}) == 0
    assert spec_multi_groups({"GLM53_SPEC_MULTI": "1"}) == 4
    assert spec_multi_groups({"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MULTI_USERS": "2"}) == 2
    with expect_error(AssertionError, ">= 2 users"):
        spec_multi_groups({"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MULTI_USERS": "1"})


def test_spec_multi_lone_step():
    """GLM53_SPEC_MULTI_LONE (F20): a (K, G 1) multi-user step built under GLM53_SPEC_LONE_BUILD only (G 1 stays refused
    elsewhere), K + 1 rows on a build width (narrow 4 for K 3), listed FIRST so the step pick prefers it for a lone
    user on slot 0 and falls through to the primary / alternate for anything else"""
    from models.autoports.zai_org_glm_5_3_flash.tt.generator import spec_multi_lone

    lone_env = {"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MULTI_USERS": "1", "GLM53_SPEC_LONE_BUILD": "1"}
    assert spec_multi_groups(lone_env) == 1
    with expect_error(AssertionError, ">= 2 users"):
        spec_multi_groups({**lone_env, "GLM53_SPEC_LONE_BUILD": "0"})
    assert spec_widths(3, 16, (4,), groups=1) == dict(w=4, lone=4, wv=4, cu=4, ch=4, mode="multi", ts=(4,))
    with expect_error(AssertionError, "must be a decode width of the build"):
        spec_widths(3, 16, (), groups=1)  # (no narrow 4: the lone step has no 4-row programs)
    on = {"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MTP_SPARSE": "1", "GLM53_SPEC_MULTI_LONE": "1"}
    assert spec_multi_lone(on) is True and spec_multi_lone({}) is False
    with expect_error(ValueError, "GLM53_SPEC_MULTI_LONE"):
        spec_multi_lone({"GLM53_SPEC_MULTI_LONE": "1", "GLM53_SPEC_MULTI": "1"})
    steps = [(3, 1, (0,)), (3, 4, (0, 4, 8, 12)), (1, 8, (0, 2, 4, 6, 8, 10, 12, 14))]
    assert spec_pick_step(steps, [0]) == (0, [0])  # the lone user on slot 0: the 4-row step
    assert spec_pick_step(steps, [4]) == (1, [4])  # a lone user elsewhere: the primary (partial)
    assert spec_pick_step(steps, [0, 4]) == (1, [0, 4]) and spec_pick_step(steps, [0, 2]) == (2, [0, 2])
    assert spec_pick_step(steps, [0], room=lambda i: i != 0) == (1, [0])  # no room on the lone step: the next one


def _spec_switch_gen(steps, cur: int = 0, partial: bool = False):
    """a Glm53Generator over a backend whose spec is a _MockSpecSwitch of steps [(K, G, bases)] (spec_steps / spec_all_slots
    / spec_select read only K / groups / slots / partial of each step)"""
    sw = _MockSpecSwitch([SimpleNamespace(K=k, groups=g, slots=tuple(b), partial=partial) for k, g, b in steps])
    sw.select(cur)
    gen = Glm53Generator.__new__(Glm53Generator)
    gen.backend, gen._bindings, gen.counters = SimpleNamespace(spec=sw), {}, {}
    return gen


def test_spec_multi_sub_steps_and_w8_verify():
    """GLM53_SPEC_MULTI_SUB (row sparsity) / GLM53_SPEC_W8_VERIFY: SUBSET steps of the built steps (G' < G users on a
    step's first bases, its K), each listed before its step -- the pair step (2 x 3 on 0 / 4) verifies 8 rows on the
    native width 8 where the 4 x 3 primary verifies 16, the 4 x 1 step (0 / 2 / 4 / 6) 8 where the 8 x 1 alternate
    verifies 16; GLM53_SPEC_MULTI_LONE is the 1-user case; a subset equal to a built step is refused. The pick takes the
    narrowest step that holds every live user; the placement order (spec_all_slots) stays 0, 4, 8, 12, 2, 6, 10, 14 --
    the 4 x 1 step lists after the primary, so a 3rd / 4th user keeps the 4 x 3 step's bases; the knob adds width 8 on
    the packed phases (an 8-row step below the 16-row full width refuses any other GLM53_STACK_NATIVE_FAB)"""
    from models.autoports.zai_org_glm_5_3_flash.tt.generator import (
        spec_multi_layout,
        spec_multi_subs,
        spec_w8_env,
        spec_w8_verify,
    )

    on = {"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MTP_SPARSE": "1", "GLM53_SPEC_MULTI_USERS": "4", "GLM53_SPEC_K": "3"}
    srv = {**on, "GLM53_SPEC_MULTI_ALT": "8:1", "GLM53_SPEC_MULTI_LONE": "1"}  # (the served B 16 steps)
    assert spec_multi_subs(on) == () and spec_multi_subs({}) == () and spec_multi_layout({}) == []
    assert spec_multi_subs({**on, "GLM53_SPEC_MULTI_SUB": "2"}) == ((2, 3),)
    assert spec_multi_subs({**on, "GLM53_SPEC_MULTI_SUB": "2", "GLM53_SPEC_MULTI_LONE": "1"}) == ((1, 3), (2, 3))
    assert spec_multi_subs({**on, "GLM53_SPEC_MULTI_SUB": "2,1"}) == ((1, 3), (2, 3))
    assert spec_multi_subs({**srv, "GLM53_SPEC_MULTI_SUB": "2:3,4:1"}) == ((1, 3), (2, 3), (4, 1))
    with expect_error(ValueError, "not 1 <= G' < G"):
        spec_multi_subs({**on, "GLM53_SPEC_MULTI_SUB": "4"})  # (not a subset: the primary itself)
    with expect_error(ValueError, "not 1 <= G' < G"):
        spec_multi_subs({**on, "GLM53_SPEC_MULTI_SUB": "4:1"})  # (no step with K 1: no alternate)
    with expect_error(ValueError, "GLM53_SPEC_MULTI_SUB"):
        spec_multi_subs({"GLM53_SPEC_MULTI_SUB": "2", "GLM53_SPEC_MULTI": "1"})  # (no sparse MTP: no shared state)
    with expect_error(ValueError, "comma-separated"):
        spec_multi_subs({**on, "GLM53_SPEC_MULTI_SUB": "two"})
    # a subset equal to a built step: refused up front (it would be built twice) -- the 4 x 1 primary under the 8 x 1
    # alternate, the 2 x 3 primary under a 4 x 3 alternate, by GLM53_SPEC_MULTI_SUB or as the knob's half
    p41 = {**on, "GLM53_SPEC_K": "1", "GLM53_SPEC_MULTI_ALT": "8:1"}
    p23 = {**on, "GLM53_SPEC_MULTI_USERS": "2", "GLM53_SPEC_MULTI_ALT": "4:3"}
    with expect_error(ValueError, "built steps already"):
        spec_multi_subs({**p41, "GLM53_SPEC_MULTI_SUB": "4:1"})
    with expect_error(ValueError, "built steps already"):
        spec_multi_subs({**p23, "GLM53_SPEC_MULTI_SUB": "2"})
    with expect_error(ValueError, "halves \\[\\(4, 1\\)\\] are built steps already"):
        spec_multi_subs({**p41, "GLM53_SPEC_W8_VERIFY": "1"})
    with expect_error(ValueError, "halves \\[\\(2, 3\\)\\] are built steps already"):
        spec_multi_subs({**p23, "GLM53_SPEC_W8_VERIFY": "1"})
    assert spec_multi_subs({**p41, "GLM53_SPEC_MULTI_SUB": "2:1"}) == (
        (2, 1),
    )  # (a true subset of both: the primary's)
    assert spec_multi_layout({**p41, "GLM53_SPEC_MULTI_SUB": "2:1"}) == [(2, 1), (4, 1), (8, 1)]
    # the served layout, unchanged without the knob; with it the two 8-row halves, each before its step
    assert spec_multi_layout(srv) == [(1, 3), (4, 3), (8, 1)]
    w8 = {**srv, "GLM53_SPEC_W8_VERIFY": "1"}
    assert spec_w8_verify(w8) and not spec_w8_verify(srv)
    assert spec_multi_subs(w8) == ((1, 3), (2, 3), (4, 1))
    assert spec_multi_layout(w8) == [(1, 3), (2, 3), (4, 3), (4, 1), (8, 1)]
    with expect_error(ValueError, "GLM53_SPEC_W8_VERIFY"):
        spec_w8_verify({"GLM53_SPEC_W8_VERIFY": "1", "GLM53_SPEC_MULTI": "1"})
    with expect_error(ValueError, "no 16-row multi-user step"):
        spec_multi_subs({**on, "GLM53_SPEC_MULTI_USERS": "2", "GLM53_SPEC_W8_VERIFY": "1"})  # (2 x 3 = 8 rows only)
    # the width: 8 joins the native widths, the packed phases by default; None (off) without the knob or K; B 16 only
    env = dict(w8)
    assert spec_w8_env(env) == {"GLM53_STACK_NATIVE_WIDTHS": "8", "GLM53_STACK_NATIVE_FAB": "pad"}
    assert env["GLM53_STACK_NATIVE_WIDTHS"] == "8" and spec_w8_env(env) == {}  # (idempotent: on, nothing left to set)
    assert spec_w8_env({**w8, "GLM53_STACK_NATIVE_WIDTHS": "12"})["GLM53_STACK_NATIVE_WIDTHS"] == "8,12"
    assert spec_w8_env(dict(srv)) is None and spec_w8_env({**w8, "GLM53_SPEC_K": "0"}) is None
    with expect_error(ValueError, "the B 16 build"):
        spec_w8_env(dict(w8), max_batch=32)
    # the rows: the pair 2 x 4 = 8 on the native width 8 (its chained rows at narrow 4), the 4 x 1 step 4 x 2 = 8 (no
    # chained launch at K 1); refused without width 8, and below the 16-row full width on anything but the packed
    # phases -- the same 8-row step through GLM53_SPEC_MULTI_SUB=2 (GLM53_STACK_NATIVE_FAB defaults to "own")
    pad = {"GLM53_STACK_NATIVE_FAB": "pad"}
    assert spec_widths(3, 16, (4, 8), groups=2, env=pad) == dict(w=8, lone=8, wv=8, cu=8, ch=4, mode="multi", ts=(4,))
    assert spec_widths(1, 16, (4, 8), groups=4, env=pad) == dict(w=8, lone=8, wv=8, cu=8, ch=8, mode="multi", ts=())
    with expect_error(AssertionError, "must be a decode width of the build"):
        spec_widths(3, 16, (4,), groups=2, env=pad)
    sub = {**srv, "GLM53_SPEC_MULTI_SUB": "2", "GLM53_STACK_NATIVE_WIDTHS": "8"}
    for fab in ({}, {"GLM53_STACK_NATIVE_FAB": "own"}):
        with expect_error(ValueError, "packed phases"):
            for g, k in spec_multi_subs({**sub, **fab}):
                spec_widths(k, 16, (4, 8), groups=g, env={**sub, **fab})
    assert [spec_widths(k, 16, (4, 8), groups=g, env={**sub, **pad})["w"] for g, k in spec_multi_subs(sub)] == [4, 8]
    assert spec_widths(3, 32, (4, 8), groups=2, env={})["w"] == 8  # (a 32-row full width: its whole-tile phase serves)
    # the pick over the layout's steps (K, G, bases)
    steps = [(3, 1, (0,)), (3, 2, (0, 4)), (3, 4, (0, 4, 8, 12)), (1, 4, (0, 2, 4, 6)), (1, 8, tuple(range(0, 16, 2)))]
    assert spec_pick_step(steps, [0]) == (0, [0])  # 1 user on 0: the lone 4-row step
    assert spec_pick_step(steps, [0, 4]) == (1, [0, 4])  # 2 users on 0 / 4: the pair's 8 rows
    assert spec_pick_step(steps, [4]) == (1, [4])  # 1 user on 4 (partial pair): 8 rows
    assert spec_pick_step(steps, [0, 4, 8]) == (2, [0, 4, 8])  # 3 users on the primary's bases: the 4 x 3 step
    assert spec_pick_step(steps, [0, 2]) == (3, [0, 2])  # on 0..7 off the primary's bases: the 4 x 1 step's 8 rows
    assert spec_pick_step(steps, [0, 2, 4, 6]) == (3, [0, 2, 4, 6])
    assert spec_pick_step(steps, [0, 2, 8]) == (4, [0, 2, 8])  # a user past slot 7: the 8 x 1 step's 16 rows
    assert spec_pick_step(steps, [0, 4], room=lambda i: i != 1) == (2, [0, 4])  # no room on the pair: the primary
    gen = _spec_switch_gen(steps, cur=2)  # (the served placement order: Glm53Generator.spec_all_slots itself)
    assert gen.spec_all_slots() == (0, 4, 8, 12, 2, 6, 10, 14)
    assert gen.spec_steps() == [(k, g, tuple(b)) for k, g, b in steps]


def test_generate_batch_explicit_slots_pick_the_first_step_that_holds_them():
    """generate_batch(spec_k, slots=...) on a multi-step backend (_MockSpecSwitch of the pair 2 x 3 on 0 / 4 and the 4 x 1
    step on 0 / 2 / 4 / 6, GLM53_SPEC_PARTIAL) picks the step as the served adapter does (spec_pick_step over spec_steps'
    preference order), whatever step is current: [0, 4] -> the pair even with the 4 x 1 step current, [0, 2, 4, 6] ->
    the 4 x 1 step; the outputs equal plain greedy. A bad slots argument is refused before any step is selected."""
    mb, K0 = 8, 3

    class _B(_MockSpecMultiPartialBackend):
        def allocate_decode_io(self, kv):
            io = super().allocate_decode_io(kv)
            self.spec = _MockSpecSwitch([self.spec, _MockSpecMultiPartial(self, 1, 4, self.good)])
            return io

    be = _B(mb, K0, 2, lambda step: K0)
    gen = Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=SEQ)
    p4 = [_prompt(200 - 30 * u, 3 + 7 * u) for u in range(4)]  # (past slot 0's first block: its null-block row)
    p2 = p4[:2]
    plain2, plain4 = gen.generate_batch(p2, 8, enable_trace=True), gen.generate_batch(p4, 8, enable_trace=True)
    assert gen.spec_steps() == [(3, 2, (0, 4)), (1, 4, (0, 2, 4, 6))] and gen.spec_partial_groups()
    gen.spec_select(1)
    assert gen.generate_batch(p2, 8, enable_trace=True, spec_k=K0, slots=[0, 4]) == plain2
    assert gen.spec_current() == 0 and gen.last_batch_timing["spec_step"] == (3, 2)
    assert gen.generate_batch(p4, 8, enable_trace=True, spec_k=K0, slots=[0, 2, 4, 6]) == plain4
    assert gen.spec_current() == 1 and gen.last_batch_timing["spec_step"] == (1, 4)
    for bad in ([0, 0], [0, 40], [0]):  # (duplicate, out of range, wrong count): refused, the current step kept
        with expect_error(ValueError, "distinct slots"):
            gen.generate_batch(p2, 8, enable_trace=True, spec_k=K0, slots=bad)
        assert gen.spec_current() == 1
    # (the selection helper alone, on step tuples: the first holder in preference order, the current step ignored)
    g2 = _spec_switch_gen([(3, 2, (0, 4)), (1, 4, (0, 2, 4, 6))], cur=1, partial=True)
    b = SimpleNamespace(max_batch=mb)
    assert g2._spec_batch_slots(b, 2, [4, 0]) == [4, 0] and g2.spec_current() == 0
    assert g2._spec_batch_slots(b, 3, [0, 2, 6]) == [0, 2, 6] and g2.spec_current() == 1
    assert g2._spec_batch_slots(b, 2, None) == [0, 4] and g2.spec_current() == 0


def test_spec_admit_keeps_speculation_on_attach_with_mtp_snapshots():
    """GLM53_SPEC_SNAPSHOT_MTP (F20): a prefix attach keeps the request speculable when the backend's snapshots carry the
    MTP layer's state (StackBackend.snapshot_has_mtp); without it the attach declines (the MTP history is missing); a
    failed image request always declines; a fresh start clears an earlier verdict"""
    import types

    def admit(has_mtp, no_spec, starts, attach, failed):
        obj = types.SimpleNamespace(gen=types.SimpleNamespace(backend=types.SimpleNamespace(
            snapshot_has_mtp=lambda: has_mtp)), _no_spec=set(no_spec))  # fmt: skip
        gvs.GLM53StackForCausalLM._spec_admit(obj, [0, 4, 8], starts, attach, failed)
        return obj._no_spec

    assert admit(False, set(), [0, 32768, 0], {1: 3}, ()) == {4}  # attach without MTP state: declines
    assert admit(True, {4}, [0, 32768, 0], {1: 3}, ()) == set()  # attach with MTP state: speculable (verdict cleared)
    assert admit(True, set(), [0, 0, 0], {}, (2,)) == {8}  # a failed image request: never
    assert admit(True, {0}, [0, 0, 0], {}, ()) == set()  # a fresh start clears it
    assert admit(False, {0}, [128, 0, 0], {}, ()) == {0}  # a continuation keeps it


def test_mtp_prefill_span_covers_the_prompt():
    """the MTP-cache rows of a chunked prompt: every position 0 .. L - 2 exactly once (L - 1 is the bootstrap's)"""
    L, got = 300, []
    for s in range(0, L, 128):
        p0, n = mtp_prefill_span(s, min(128, L - s), L)
        got += list(range(p0, p0 + n))
    assert got == list(range(L - 1))
    assert mtp_prefill_span(256, 44, 300) == (256, 43) and mtp_prefill_span(0, 1, 1) == (0, 0)


def test_mtp_fill_inputs_chunks():
    """the in-trace MTP fill's per-chunk inputs (TPPrefill._mtp_write): over a 300-token prompt in 128-row chunks (the
    last one in a 128 bucket with 44 valid rows) every MTP position 0 .. L - 2 gets the prompt token after it exactly
    once, at the slot's page of that position; pages without a valid row of the chunk -- and rows past the row's
    coverage -- go to scratch pages (an unarmed or padded page never lands on a request's)"""
    L, c, blk = 300, 128, 64
    ids = torch.arange(1000, 1000 + L)
    row = torch.arange(40, 40 + 5)  # the slot's 5 pages (positions 0 .. 319)
    scratch = torch.tensor([900, 901])
    filled = {}
    for s0 in range(0, L, c):
        nv = min(c, L - s0)
        tok, pages, n = mtp_fill_inputs(s0, nv, c, blk, ids, row, scratch)
        assert n == mtp_prefill_span(s0, nv, L)[1]
        for i in range(n):
            filled[s0 + i] = (int(tok[i]), int(pages[i // blk]))
        assert bool((tok[n:] == 0).all())
    assert sorted(filled) == list(range(L - 1))
    assert all(t == 1000 + p + 1 and pg == 40 + p // blk for p, (t, pg) in filled.items())
    _, pages, _ = mtp_fill_inputs(256, 44, 128, blk, ids, row, scratch)  # positions 256..299: page 4 valid, 5 padding
    assert pages.tolist() == [44, 901]
    _, pages, n = mtp_fill_inputs(256, 44, 128, blk, ids, row[:4], scratch)  # a row short of the chunk: scratch
    assert pages.tolist() == [900, 901] and n == 43


@pytest.mark.parametrize("K", [1, 3])
@pytest.mark.parametrize("pattern", ["none", "all", "alternate"])
def test_spec_generate_equals_plain_greedy(K, pattern):
    """generate_batch(spec_k=K): the same ids as plain greedy whatever the drafts' quality (none / all / every other
    step right), the steps' bookkeeping (each commits n + 1, the slot's state ledger and the device positions agree --
    the mock asserts both), tau = committed / steps, the MTP-cache prefill rows = L - 1 over both chunks"""
    good = {"none": lambda s: 0, "all": lambda s: K, "alternate": lambda s: K if s % 2 else 1}[pattern]
    prompt, osl = _prompt(200, 3), 40
    _, plain_gen = _spec_gen(K)
    plain = plain_gen.generate_batch([prompt], osl, enable_trace=True)[0]
    backend, gen = _spec_gen(K, good)
    out = gen.generate_batch([prompt], osl, enable_trace=True, spec_k=K)[0]
    assert out == plain and len(out) == osl
    t = gen.last_batch_timing
    acc = t["spec_accepts"]
    assert t["spec_steps"] == sum(acc) == backend.spec.counters["steps"] > 0
    assert t["spec_committed"] == sum((n + 1) * c for n, c in enumerate(acc))
    assert t["spec_emitted"] == osl - 1 and t["decode_steps"] == osl - 1  # (the prefill's token is not a step's)
    assert t["spec_committed"] >= t["spec_emitted"]  # (the last step may commit past max_new_tokens)
    if pattern == "none":
        assert acc == [t["spec_steps"]] + [0] * K
    if pattern == "all":
        assert acc[K] >= t["spec_steps"] - 1 and t["spec_committed"] / t["spec_steps"] > K
    assert backend.spec.counters["enters"] == backend.spec.counters["leaves"] == 1
    assert t["spec_mtp_prefill_rows"] == len(prompt) - 1
    assert [s[:2] for s in backend.mtp_spans] == [(0, 128), (128, 71)]
    assert backend.mtp_spans[0][2] == prompt[1:129] and backend.mtp_spans[1][2] == prompt[129:200]
    # the speculation left plain decode consistent: a plain request on the same generator decodes from scratch
    assert gen.generate_batch([prompt], 8, enable_trace=True)[0] == plain[:8]


def test_spec_stop_token_inside_a_committed_block():
    """a stop token among a step's committed tokens ends the request there (the rest of the block is dropped), as in
    plain decode"""
    K, prompt = 3, _prompt(70, 10)  # (decode positions past block 0: the mock's null block)
    stop = (prompt[-1] + 7) % VOCAB  # the 7th generated token
    _, plain_gen = _spec_gen(K)
    plain = plain_gen.generate_batch([prompt], 30, stop_token_ids=[stop])[0]
    backend, gen = _spec_gen(K, lambda s: K)
    out = gen.generate_batch([prompt], 30, stop_token_ids=[stop], spec_k=K)[0]
    assert out == plain and out[-1] == stop and len(out) == 7
    assert gen.last_batch_timing["spec_emitted"] == 6 < gen.last_batch_timing["spec_committed"]


def test_spec_falls_back_to_plain_without_room():
    """near the end of the context a step no longer fits (positions up to L + 2 K): the loop leaves and plain decode
    finishes the request with the same ids"""
    K, prompt, seq, osl = 3, _prompt(70, 5), 192, 120  # the request ends at position 189: steps stop past 185
    _, plain_gen = _spec_gen(K, seq=seq)
    plain = plain_gen.generate_batch([prompt], osl, enable_trace=True)[0]
    backend, gen = _spec_gen(K, lambda s: 1, seq=seq)
    out = gen.generate_batch([prompt], osl, enable_trace=True, spec_k=K)[0]
    t = gen.last_batch_timing
    assert out == plain and len(out) == osl
    assert 0 < t["spec_emitted"] < osl - 1 and backend.decodes > 0  # the tail decoded plainly
    assert backend.spec.counters["leaves"] == 1


def test_spec_refusals():
    """generate_batch(spec_k=...) serves one greedy text prompt in slot 0 on a backend built with the same K"""
    backend, gen = _spec_gen(3)
    with expect_error(ValueError, "the backend's speculative step with K = 2"):
        gen.generate_batch([_prompt(10, 1)], 4, spec_k=2)
    with expect_error(ValueError, "one prompt in slot 0"):
        gen.generate_batch([_prompt(10, 1), _prompt(10, 2)], 4, spec_k=3)
    with expect_error(ValueError, "greedy sampling"):
        gen.generate_batch([_prompt(10, 1)], 4, spec_k=3, sampling=[SamplingParams(temperature=1.0, seed=1)])
    img_pos = torch.arange(2, 6)
    with expect_error(ValueError, "a text prompt"):  # (spec_k on generate_batch: text prompts only)
        gen.generate_batch([_mm_prompt(10, 2, 6, 1)], 4, spec_k=3, mm=[(img_pos, _img_rows(img_pos))])
    plain_gen = Glm53Generator(
        _MockStackBackend(B), tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ
    )  # (no GLM53_SPEC_K build: no speculative step)
    with expect_error(ValueError, "the backend's speculative step with K = 3"):
        plain_gen.generate_batch([_prompt(10, 1)], 4, spec_k=3)
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- GLM53_SPEC_MULTI: the multi-user step (batch 2)
class _MockSpecMulti(_VerifyHeadMask):
    """tt/spec_mtp.py SpecMTP with groups = G (the fixed-G step, doc/perf/mtp_multi_user_design.md section 6) on the
    mock: user u lives in slot u (K + 1) (its group base); the bootstrap / step / leave of _MockSpec per group (spec_ctl
    SPEC_GROUPS: c_u from the base row's position, the bonus to the base token row, one record per user, group order),
    the drafts right for the first good(step + u) of them; set_page_tables takes the users' rows (group order)."""

    def __init__(self, be, K: int, G: int, good):
        self.be, self.K, self.groups, self.good = be, K, G, good
        self.slots = tuple(u * (K + 1) for u in range(G))
        self.pos_cap, self.mtp, self.mw_cu = None, object(), G * (K + 1)
        self.counters = dict(enters=0, steps=0, leaves=0)
        self.rows, self._recs, self._drafts = None, None, {}

    def group_of(self, slot):
        s = int(slot)
        return s // (self.K + 1) if s % (self.K + 1) == 0 and s // (self.K + 1) < self.groups else None

    def _make_drafts(self, bonus: int, step: int, u: int) -> list:
        out, t = [], int(bonus)
        for i in range(self.K):
            t = (t + 1) % VOCAB
            out.append(t if i < self.good(step + u) else (t + 5) % VOCAB)
        return out

    def set_page_tables(self, rows):
        assert len(rows) == self.groups
        self.rows = [torch.as_tensor(r).clone() for r in rows]

    def enter(self, rows):
        self.set_page_tables(rows)
        io, self._recs = self.be.io, []
        for u, s in enumerate(self.slots):
            b, c = int(io.tokens.t[s]), int(io.cur_pos.t[s]) - 1  # BOOT: c_u = the base row's plain position - 1
            self._drafts[s] = self._make_drafts(b, 0, u)
            self._recs.append(
                dict(n=0, c=c, a=[b] * (self.K + 1), committed=[b], drafts=list(self._drafts[s]), steps=0)
            )
        self.counters["enters"] += 1

    def step(self, blocking: bool = False):
        io, recs = self.be.io, []
        self.counters["steps"] += 1
        for u, s in enumerate(self.slots):
            prev, st = self._recs[u], self.be.kv.state[s]
            c = prev["c"] + prev["n"] + 1
            rows = [int(io.tokens.t[s])] + self._drafts[s]
            assert len(st) == c, f"user {u}: verify at {c}, its state holds {len(st)} tokens"
            a = [self._vpick(u * (self.K + 1) + j, (r + 1) % VOCAB) for j, r in enumerate(rows)]
            n = 0
            for j in range(1, self.K + 1):
                if a[j - 1] != rows[j]:
                    break
                n = j
            st.extend(rows[: n + 1])
            io.tokens.t[s] = a[n]
            self._drafts[s] = self._make_drafts(a[n], self.counters["steps"], u)
            recs.append(dict(n=n, c=c, a=a, committed=a[: n + 1], drafts=list(self._drafts[s]),
                             steps=self.counters["steps"]))  # fmt: skip
        self._recs = recs

    def read(self) -> list:
        return [dict(r) for r in self._recs]

    def abort(self) -> None:
        self.counters["aborts"] = self.counters.get("aborts", 0) + 1

    def leave(self) -> list:
        recs = self.read()
        pos = self.be.io.cur_pos.t.clone()
        for s, rec in zip(self.slots, recs):
            pos[s] = rec["c"] + rec["n"] + 1
        self.be.io.cur_pos.t = pos
        self.counters["leaves"] += 1
        return recs


class _MockSpecSwitch:
    """tt/spec_mtp.py SpecSwitch on the mock (GLM53_SPEC_MULTI_ALT): the primary and the alternate multi-user steps, one
    current; every attribute the current step's, group_of any step's"""

    def __init__(self, steps):
        self.__dict__.update(steps=list(steps), cur=0)

    def __getattr__(self, name):
        return getattr(self.__dict__["steps"][self.__dict__["cur"]], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["steps"][self.__dict__["cur"]], name, value)

    def select(self, i: int) -> None:
        self.__dict__["cur"] = int(i)

    def group_of(self, slot):
        return next((u for u in (x.group_of(slot) for x in self.steps) if u is not None), None)


class _MockSpecMultiBackend(_MockSpecBackend):
    """the spec mock with the multi-user step (G users) and one armed MTP-cache prefill per group base"""

    def __init__(self, max_batch: int, K: int, G: int, good=lambda step: 0):
        super().__init__(max_batch, K, good)
        self.G = G

    def allocate_kv_cache(self, *, max_batch, max_seq_len, num_blocks=None):  # (every slot's full identity row)
        nb = num_blocks or max_batch * blocks_per_seq(max_seq_len)
        return super().allocate_kv_cache(max_batch=max_batch, max_seq_len=max_seq_len, num_blocks=nb)

    def allocate_decode_io(self, kv):
        self.io = _MockStackBackend.allocate_decode_io(self, kv)
        self.spec = _MockSpecMulti(self, self.K, self.G, self.good)
        return self.io

    def arm_mtp_prefill(self, slot, prompt) -> bool:  # (StackBackend: GLM53_SPEC_MULTI arms every group base)
        if self.spec.group_of(slot) is None:
            return False
        self.armed = dict(self.armed or {})
        self.armed[int(slot)] = dict(slot=int(slot), ids=torch.as_tensor(prompt).reshape(-1).clone(), rows=0)
        return True

    def disarm_mtp_prefill(self) -> int:
        a, self.armed = self.armed, None
        return sum(int(r["rows"]) for r in a.values()) if a else 0

    def prefill_chunk(self, tokens, *, kv_cache, slot, chunk_start, n_valid, logits_rows, sample=None, io=None, **sio):
        out = _MockStackBackend.prefill_chunk(self, tokens, kv_cache=kv_cache, slot=slot, chunk_start=chunk_start,
                                              n_valid=n_valid, logits_rows=logits_rows, sample=sample, io=io, **sio)  # fmt: skip
        a = (self.armed or {}).get(int(slot))
        if a is not None:
            p0, n = mtp_prefill_span(chunk_start, n_valid, int(a["ids"].numel()))
            if n:
                self.mtp_spans.append((int(slot), p0, n))
                a["rows"] += n
        return out


class _SampledVerifyPages:
    """the sampled verify head (GLM53_SPEC_SAMPLED) on a spec mock: set_sampling records the verify rows' pages as
    tt/spec_mtp.py SpecMTP.set_sampling builds them (spec_sampler_pages) from the params rows the generator last wrote
    (k, p x 1000, temperature x 1000) and the backend's per-slot RNG rows"""

    samples = True

    def set_sampling(self, Ls: dict) -> None:
        io, n = self.be.io, self.be.max_batch
        par = torch.zeros(32, 4, dtype=torch.int64)
        par[:n, 0] = io.k.t.reshape(-1)[:n].to(torch.int64)
        par[:n, 1] = (io.p.t.reshape(-1)[:n] * 1000).round().to(torch.int64)
        par[:n, 2] = (io.temp.t.reshape(-1)[:n] * 1000).round().to(torch.int64)
        groups, slots = int(getattr(self, "groups", 0)), tuple(getattr(self, "slots", (0,)))
        pages = spec_sampler_pages(self.K, groups, slots, par, self.be.rng_rows(), Ls)
        self.__dict__.setdefault("pages", []).append((*pages, dict(Ls)))


class _SampledRng:
    """the device sampler's RNG page on a mock backend: a request boundary's seeds row re-seeds each slot's row with
    xoshiro_state(seed) (SEED_UNSEEDED: a fresh state per slot; SEED_SKIP keeps the row)"""

    def rng_rows(self) -> torch.Tensor:
        return self.__dict__.setdefault("_rng", torch.zeros(32, 4, dtype=torch.int64))

    def write(self, buf, value):
        super().write(buf, value)
        io = getattr(self, "io", None)
        if io is not None and buf is io.seeds:
            for s, v in enumerate(torch.as_tensor(value).reshape(-1).tolist()):
                if v != SEED_SKIP:
                    self.rng_rows()[s] = torch.tensor(xoshiro_state(v if v >= 0 else (1 << 40) + s))


class _MockSpecSampled(_SampledVerifyPages, _MockSpec):
    pass


class _MockSpecMultiSampled(_SampledVerifyPages, _MockSpecMulti):
    pass


class _MockSpecSampledBackend(_SampledRng, _MockSpecBackend):
    def allocate_decode_io(self, kv):
        io = super().allocate_decode_io(kv)
        self.spec = _MockSpecSampled(self, self.K, self.good)
        return io


class _MockSpecMultiSampledBackend(_SampledRng, _MockSpecMultiBackend):
    def allocate_decode_io(self, kv):
        io = super().allocate_decode_io(kv)
        self.spec = _MockSpecMultiSampled(self, self.K, self.G, self.good)
        return io


def _spec_multi_gen(K: int, G: int, mb: int, good=lambda step: 0, seq: int = SEQ):
    backend = _MockSpecMultiBackend(mb, K, G, good)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=seq)
    return backend, gen


@pytest.mark.parametrize("K,G,mb", [(1, 2, 4), (3, 2, 8), (1, 4, 8)])
@pytest.mark.parametrize("pattern", ["none", "all", "alternate"])
def test_spec_multi_generate_equals_plain_greedy(K, G, mb, pattern):
    """GLM53_SPEC_MULTI: generate_batch(spec_k=K) of G prompts on the backend's G-user step places them on the group
    bases u (K + 1), arms each prefill for its user's MTP cache, and every user's ids equal plain greedy whatever the
    drafts' quality; per-user stats (tau per user); a user reaching its token budget first ends the speculation for
    all (v1) and the plain loop decodes the rest; plain decode afterwards is consistent"""
    good = {"none": lambda s: 0, "all": lambda s: K, "alternate": lambda s: K if s % 2 else 1}[pattern]
    prompts = [_prompt(200 - 30 * u, 3 + 7 * u) for u in range(G)]
    mnt = [40 - 9 * u for u in range(G)]  # (the last user's budget ends first)
    plain_gen = Glm53Generator(
        _MockSpecBackend(mb, K), tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=SEQ
    )  # fmt: skip  (the spec mock: its decode IO holds the page table)
    plain = plain_gen.generate_batch(prompts, mnt, enable_trace=True)
    backend, gen = _spec_multi_gen(K, G, mb, good)
    out = gen.generate_batch(prompts, mnt, enable_trace=True, spec_k=K)  # (the step exists after the warm-up)
    assert gen.spec_groups() == G and gen.spec_slots() == tuple(u * (K + 1) for u in range(G))
    assert out == plain and [len(o) for o in out] == mnt
    assert sorted({c[0] for c in backend.chunks}) == list(gen.spec_slots())  # the users sat on the group bases
    t = gen.last_batch_timing
    assert t["spec_users"] == G and t["spec_steps"] == backend.spec.counters["steps"] > 0
    assert sum(t["spec_accepts"]) == G * t["spec_steps"] and t["spec_committed"] == sum(t["spec_committed_u"])
    assert all(sum(a) == t["spec_steps"] for a in t["spec_accepts_u"])
    assert t["spec_emitted"] == sum(t["spec_emitted_u"]) and t["spec_emitted_u"][-1] == mnt[-1] - 1
    if pattern == "none":
        assert t["spec_accepts"] == [G * t["spec_steps"]] + [0] * K
    if pattern == "all":
        assert all(c / t["spec_steps"] > K for c in t["spec_committed_u"])
    assert backend.spec.counters["enters"] == backend.spec.counters["leaves"] == 1
    assert t["spec_mtp_prefill_rows"] == sum(len(p) - 1 for p in prompts)  # every user's MTP cache filled
    assert sorted({s for s, *_ in backend.mtp_spans}) == list(gen.spec_slots())
    # the speculation left plain decode consistent: plain requests on the same generator decode from scratch
    assert gen.generate_batch(prompts, 8, enable_trace=True) == [p[:8] for p in plain]


def test_spec_multi_refusals_and_room(monkeypatch):
    """GLM53_SPEC_MULTI's generate_batch(spec_k=K): exactly G greedy prompts on the group bases; near the context end a
    step no longer fits for some user: the speculation ends, the plain loop finishes every user with the same ids"""
    K, G, mb = 1, 2, 4
    backend, gen = _spec_multi_gen(K, G, mb, lambda s: 1)
    with expect_error(ValueError, r"2 prompts on the group bases \[0, 2\]"):
        gen.generate_batch([_prompt(10, 1)], 4, spec_k=K)
    with expect_error(ValueError, r"2 prompts on the group bases \[0, 2\]"):
        gen.generate_batch([_prompt(10, 1), _prompt(10, 2)], 4, spec_k=K, slots=[0, 1])
    with expect_error(ValueError, "greedy sampling"):
        gen.generate_batch([_prompt(10, 1), _prompt(10, 2)], 4, spec_k=K,
                           sampling=[SamplingParams(temperature=1.0, seed=1)] * 2)  # fmt: skip
    backend, gen = _spec_multi_gen(K, G, mb, lambda s: 1)
    _, plain_gen = _spec_gen(K)
    prompts, osl = [_prompt(1928, 5), _prompt(1900, 11)], 120  # user 0 ends at position 2047: its steps stop past 2045
    plain = plain_gen.generate_batch(prompts, osl, enable_trace=True)
    out = gen.generate_batch(prompts, osl, enable_trace=True, spec_k=K)
    t = gen.last_batch_timing
    assert out == plain and [len(o) for o in out] == [osl, osl]
    assert 0 < t["spec_emitted_u"][0] < osl - 1 and backend.decodes > 0 and backend.spec.counters["leaves"] == 1
    # GLM53_SPEC_MTP_SPARSE v2: multi-user at any K (the chained rows' slot stride), only G (K + 1) <= 16 refused
    sh = dict(shard=True, paged=False, window=False, prefill="trace")
    assert spec_mtp_sparse_refusals(3, 4, "mtp", **sh) == [] and spec_mtp_sparse_refusals(1, 8, "mtp", **sh) == []
    assert any("> 16 rows" in w for w in spec_mtp_sparse_refusals(3, 8, "mtp", **sh))
    # GLM53_SPEC_MULTI_ALT: the alternate step "G:K" next to the primary; the step pick by where the live users sit
    e = {"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MTP_SPARSE": "1", "GLM53_SPEC_MULTI_USERS": "4", "GLM53_SPEC_K": "3"}
    assert spec_multi_alt(e) is None and spec_multi_alt({**e, "GLM53_SPEC_MULTI_ALT": "8:1"}) == (8, 1)
    for bad in ("2:3", "4:3", "8:2", "8", "16:1"):  # (narrower, the primary itself, K + 1 odd, no K, > 16 rows)
        with expect_error(ValueError, "GLM53_SPEC_MULTI_ALT"):
            spec_multi_alt({**e, "GLM53_SPEC_MULTI_ALT": bad})
    with expect_error(ValueError, "GLM53_SPEC_MTP_SPARSE=1"):
        spec_multi_alt({**e, "GLM53_SPEC_MTP_SPARSE": "0", "GLM53_SPEC_MULTI_ALT": "8:1"})
    steps = [(3, 4, (0, 4, 8, 12)), (1, 8, tuple(range(0, 16, 2)))]
    assert spec_pick_step(steps, [4, 0]) == (0, [0, 4]) and spec_pick_step(steps, [0, 2]) == (1, [0, 2])
    assert spec_pick_step(steps, [0, 4, 8, 12, 2, 6]) == (1, [0, 2, 4, 6, 8, 12])
    assert spec_pick_step(steps, [1]) is None and spec_pick_step(steps, []) is None
    assert spec_pick_step(steps, [0, 4], room=lambda i: i == 1) == (1, [0, 4])  # (no room on the primary: K 3)
    assert spec_pick_step(steps, [0, 4], partial=False) is None and spec_pick_step(
        steps[:1], [0, 4, 8, 12], partial=False
    ) == (0, [0, 4, 8, 12])
    # the served step's gate (spec_multi_gate): v1 = exactly the G bases; partial groups = any non-empty subset of them;
    # every live slot speculable and allowed, every next step fitting; a live slot off the bases declines for everyone
    sp = {0: True, 2: True}
    assert spec_multi_gate([2, 0], [0, 2], sp, set(), True) == [0, 2]
    assert spec_multi_gate([0], [0, 2], sp, set(), True) is None
    assert spec_multi_gate([0], [0, 2], sp, set(), True, partial=True) == [0]
    assert spec_multi_gate([0, 1], [0, 2], {**sp, 1: True}, set(), True, partial=True) is None
    assert spec_multi_gate([0, 2], [0, 2], {0: True, 2: False}, set(), True) is None
    assert spec_multi_gate([0, 2], [0, 2], sp, {2}, True) is None
    assert spec_multi_gate([0, 2], [0, 2], sp, set(), False) is None
    assert spec_multi_gate([], [0, 2], sp, set(), True, partial=True) is None
    # GLM53_SPEC_THROUGH_PREFILL: an idle live slot (a request mid-prefill) on another base stays out and the others
    # speculate (its own verdicts unread); v1 declines with one; an idle slot off the bases (a candidate row) declines;
    # idle slots alone leave nobody to speculate
    assert spec_multi_gate([0, 2, 4], [0, 2, 4, 6], sp, set(), True, partial=True, idle=[4]) == [0, 2]
    assert spec_multi_gate([0, 2], [0, 2], {0: True}, {2}, True, partial=True, idle=[2]) == [0]
    assert spec_multi_gate([0, 2], [0, 2], sp, set(), True, idle=[2]) is None
    assert spec_multi_gate([0, 1], [0, 2], sp, set(), True, partial=True, idle=[1]) is None
    assert spec_multi_gate([2], [0, 2], sp, set(), True, partial=True, idle=[2]) is None
    assert spec_multi_gate([0, 2], [0, 2], sp, set(), True, partial=True, idle=[6]) == [0, 2]  # (not live: ignored)
    # GLM53_SPEC_SAMPLED over a greedy verify head (spec_samples() False) refuses the launch
    import models.demos.glm53_flash.tt.generator_vllm_stack as gvs

    assert gen.spec_samples() is False and gen.spec_partial_groups() is False
    monkeypatch.setattr(gvs, "SPEC_SAMPLED", True)
    with expect_error(RuntimeError, "GLM53_SPEC_SAMPLED=1 declares spec_ids_are_sampled"):
        gvs.GLM53StackForCausalLM(gen, mb, 4096, spec=True)
    # the SERVED init order (chain_smtp_2 srv a refused to boot): the adapter's init checks spec_samples() before vLLM's
    # allocate_kv_cache builds the step (backend.spec None) -> the capability of the step the backend WILL build
    # (spec_build_caps = spec_step_caps, SpecMTP's own flags); once the cache built it, the built step's flags
    env = {"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_MULTI_USERS": "2", "GLM53_SPEC_SAMPLED": "1", "GLM53_SPEC_PARTIAL": "1"}
    assert spec_step_caps(1, "mtp", True, 10, env) == dict(groups=2, samples=True, partial=True, token_masks=False)
    # (no step)
    assert spec_step_caps(0, "mtp", True, 10, env) == dict(groups=0, samples=False, partial=False, token_masks=False)
    assert not any(spec_step_caps(1, d, s, k, env)["samples"] for d, s, k in (("none", True, 10), ("mtp", False, 10),
                                                                              ("mtp", True, 1)))  # fmt: skip
    assert spec_step_caps(3, "mtp", True, 10, {**env, "GLM53_SPEC_MULTI": "0"}) == dict(groups=0, samples=True,
                                                                                     partial=False,
                                                                                     token_masks=False)  # fmt: skip
    # GLM53_SPEC_DEVICE_MASK: the verify head's own vocab mask -- only a sampled verify over a masked decode head
    # (GLM53_DEVICE_GRAMMAR's MkHead(mask=True): head_mask)
    menv = {**env, "GLM53_SPEC_DEVICE_MASK": "1"}
    assert spec_step_caps(1, "mtp", True, 10, menv, head_mask=True)["token_masks"] is True
    assert not any(spec_step_caps(1, d, sm, k, e, head_mask=hm)["token_masks"]
                   for d, sm, k, e, hm in (("mtp", True, 10, menv, False), ("mtp", True, 10, env, True),
                                           ("mtp", False, 10, menv, True), ("none", True, 10, menv, True),
                                           ("mtp", True, 10, {**menv, "GLM53_SPEC_SAMPLED": "0"}, True)))  # fmt: skip
    assert spec_step_caps(0, "mtp", True, 10, menv, head_mask=True)["token_masks"] is False
    # the verify head's rows of a step's mask: user u (slots[u]) column j = verify row u (K + 1) + j
    w = torch.arange(2)
    assert sorted(spec_verify_mask_rows(1, (0, 2), {2: {0: w, 1: w}, 0: {1: w}})) == [1, 2, 3]
    assert sorted(spec_verify_mask_rows(3, (0,), {0: {0: w, 3: w}})) == [0, 3]
    with expect_error(ValueError, "not a speculating user's base"):
        spec_verify_mask_rows(1, (0, 2), {1: {0: w}})
    with expect_error(ValueError, "outside the verify's columns"):
        spec_verify_mask_rows(1, (0, 2), {0: {2: w}})
    nb = mb * SEQ // BLOCK_SIZE + mb
    for built_greedy in (False, True):
        be2 = (_MockSpecMultiBackend if built_greedy else _MockSpecMultiSampledBackend)(mb, K, G)
        gen2 = Glm53Generator(be2, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=SEQ)
        assert be2.spec is None and gen2.spec_samples() is False  # (a backend declaring nothing: greedy)
        be2.spec_build_caps = lambda: spec_step_caps(K, "mtp", True, 10, env)
        assert gen2.spec_samples() is True and gen2.spec_partial_groups() is True
        ad2 = gvs.GLM53StackForCausalLM(gen2, mb, SEQ, spec=True)  # boots: the step it will build samples
        if built_greedy:  # a build that disagrees with its declaration: the allocation refuses
            with expect_error(RuntimeError, "built with the cache has a greedy verify head"):
                ad2.allocate_kv_cache((nb, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
            continue
        ad2.allocate_kv_cache((nb, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
        assert be2.spec is not None and gen2.spec_samples() is True and gen2.spec_partial_groups() is False
    # ---- the sampled verify (GLM53_SPEC_SAMPLED) and partial groups (GLM53_SPEC_PARTIAL): their pure pieces
    assert spec_sampled_verify({}) is False and spec_sampled_verify({"GLM53_SPEC_SAMPLED": "1"}) is True
    assert spec_partial({"GLM53_SPEC_PARTIAL": "1"}) is False  # (multi-user only)
    assert spec_partial({"GLM53_SPEC_MULTI": "1", "GLM53_SPEC_PARTIAL": "1"}) is True
    assert spec_partial({"GLM53_SPEC_MULTI": "1"}) is False
    # a stream per column, per entry length, per user state; deterministic; never the all-zero xoshiro state
    base = [0x12345678, 0x9ABCDEF0, 0x0F0F0F0F, 0xF0F0F0F0]
    st = {(j, L): tuple(spec_verify_row_state(base, j, L)) for j in range(4) for L in (100, 101, 4096)}
    assert len(set(st.values())) == len(st) and all(any(v) for v in st.values())
    assert tuple(spec_verify_row_state(base, 2, 101)) == st[(2, 101)]
    assert tuple(spec_verify_row_state([1, 0, 0, 0], 0, 100)) != st[(0, 100)]
    # the pages: G 2, K 1 on the bases (0, 2), group 0 inactive -> rows 0, 1 greedy (zeros), rows 2, 3 = slot 2's
    # params and two distinct streams; the single-user step: rows 0..K of slot 0
    par_rows = torch.arange(32 * 4, dtype=torch.int64).reshape(32, 4)
    rng_rows = torch.arange(1000, 1000 + 32 * 4, dtype=torch.int64).reshape(32, 4)
    par, rng = spec_sampler_pages(1, 2, (0, 2), par_rows, rng_rows, {2: 77})
    assert par[:2].abs().sum() == 0 and rng[:2].abs().sum() == 0 and par[4:].abs().sum() == 0
    assert torch.equal(par[2], par_rows[2]) and torch.equal(par[3], par_rows[2])
    assert rng[2].tolist() == spec_verify_row_state(rng_rows[2].tolist(), 0, 77) != rng[3].tolist()
    par, rng = spec_sampler_pages(3, 0, (0,), par_rows, rng_rows, {0: 5})
    assert all(torch.equal(par[j], par_rows[0]) for j in range(4)) and par[4:].abs().sum() == 0
    assert len({tuple(rng[j].tolist()) for j in range(4)}) == 4
    # the verify KDA masks of a subset: G 4, K 1 (8 rows), groups 1 and 3 live
    assert spec_verify_masks(1, 4, 8, [1, 3]).reshape(-1).tolist() == [0, 0, 1, 1, 0, 0, 1, 1]
    # EXACTNESS of the sampled walk against greedy drafts: a toy target p(. | last token) over V tokens, K = 2 drafts
    # from another table's argmax; per step the columns draw independently from p(. | prefix, d_1..d_j) and the walk
    # emits a_0 .. a_n (+ the stop draw); the first two emitted tokens' joint law equals the plain sampled decode's
    V, N, gen_t = 5, 60000, torch.Generator().manual_seed(7)
    tgt = torch.softmax(torch.randn(V, V, generator=gen_t) * 1.5, dim=-1)  # p(next | last)
    drf = torch.randn(V, V, generator=gen_t).argmax(dim=-1)  # the drafter's greedy next token
    start = 3

    def draw(row):
        return int(torch.multinomial(row, 1, generator=gen_t))

    spec_pairs, plain_pairs = torch.zeros(V, V), torch.zeros(V, V)
    for _ in range(N):
        d1 = int(drf[start])
        d2 = int(drf[d1])
        cols = [draw(tgt[start]), draw(tgt[d1]), draw(tgt[d2])]  # column j conditions on prefix + d_1..d_j
        out = [cols[0]]
        if cols[0] == d1:
            out.append(cols[1])  # d1 accepted: column 1 is the draw after it (accepted or the stop draw)
        else:
            out.append(draw(tgt[cols[0]]))  # the walk stopped at a_0: the next step samples after it
        spec_pairs[out[0], out[1]] += 1
        a = draw(tgt[start])
        plain_pairs[a, draw(tgt[a])] += 1
    tv = 0.5 * float((spec_pairs / N - plain_pairs / N).abs().sum())
    assert tv < 0.02, tv
    # a greedy (argmax) verify answering sampled rows would NOT be exact: its first token is a point mass
    assert float(tgt[start].max()) < 0.99
    # ---- the generator's record mapping under a subset: G 2, K 1, bases (0, 2), only slot 2 entered
    backend.spec.partial = True
    b = SimpleNamespace(
        slots=[SimpleNamespace(seq_len=0, active=False, finished=False) for _ in range(mb)],
        tok_val=[-1] * mb, dev_ok=torch.zeros(mb, dtype=torch.bool), pos_shadow=torch.zeros(mb, dtype=torch.int64),
        step=0, spec=dict(groups={2: dict(drafts=[9], bonus=4)}),
    )  # fmt: skip
    b.slots[2].seq_len = 10
    recs = [dict(n=0, c=-1, a=[0, 0], committed=[0], drafts=[0], steps=1),  # group 0: inactive (spec_ctl c -1)
            dict(n=1, c=10, a=[5, 6], committed=[5, 6], drafts=[7], steps=1)]  # fmt: skip
    out = gen._spec_apply_groups(b, {2: 10}, recs)
    assert list(out) == [2] and b.slots[2].seq_len == 12 and b.tok_val[2] == 6 and b.slots[0].seq_len == 0
    assert b.spec == dict(groups={2: dict(drafts=[7], bonus=6)})
    with expect_error(RuntimeError, "1 records for the 2 groups"):
        gen._spec_apply_groups(b, {2: 12}, recs[1:])
    # ---- the sampled verify's pages carry EACH user's own params and RNG stream, single-user and G users (device
    # 11-13, chain_smtp_2: the enter read the params rows before anything had written them after the prefill -- users
    # 1..G-1 sat on never-written greedy rows and decoded greedy; user 0 inherited the plain run's slot-0 row)
    for K, G, mb in ((1, 4, 8), (3, 0, B)):
        backend = _MockSpecMultiSampledBackend(mb, K, G) if G else _MockSpecSampledBackend(mb, K)
        gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=SEQ)
        n = max(1, G)
        sps = [SamplingParams(temperature=0.5 + 0.25 * u, top_k=3 + u, top_p=0.9 - 0.05 * u, seed=100 + u)
               for u in range(n)]  # fmt: skip
        out = gen.generate_batch([_prompt(60 + 7 * u, 3 + u) for u in range(n)], 16, sampling=sps, stop_on_eos=False,
                                 enable_trace=True, spec_k=K)  # fmt: skip
        assert gen.spec_samples() and [len(o) for o in out] == [16] * n
        assert 1 <= backend.spec.counters["enters"] == len(backend.spec.pages)
        par, rng, Ls = backend.spec.pages[0]
        bases = list(gen.spec_slots()) if G else [0]
        assert sorted(Ls) == bases
        rows = set()
        for u, s in enumerate(bases):
            k, p, t = sps[u].device_values()
            for j in range(K + 1):
                r = u * (K + 1) + j
                assert par[r, :3].tolist() == [k, round(p * 1000), round(t * 1000)], (G, u, j, par[r].tolist())
                assert rng[r].tolist() == spec_verify_row_state(xoshiro_state(100 + u), j, Ls[s]), (G, u, j)
                rows.add(tuple(rng[r].tolist()))
        assert len(rows) == n * (K + 1) and par[n * (K + 1) :].abs().sum() == 0  # distinct streams; the rest zeros
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- Stage 17: the served single-user speculation
def test_spec_plan_for_the_lone_user():
    """spec_plan: off unless GLM53_STACK_VLLM_SPEC=1 with GLM53_SPEC_K; effective_k = K (num_speculative_tokens >= K),
    B in [K + 1, 4]; argmax_ids, narrow decode kept, k_by_rows reaching max_num_seqs (multi-row steps decline through
    DraftOutput.num_valid anyway)"""
    T = contract_types()
    env = {"GLM53_STACK_VLLM_SPEC": "1", "GLM53_SPEC_K": "3"}
    p = spec_plan_for(4, 3, T, env)
    assert isinstance(p, T["SpecPlan"]) and p.effective_k == 3 and p.accept_modes == ("argmax_ids",)
    assert p.supports_narrow_decode and p.k_by_rows == ((1, 3), (4, 1)) and p.drafter_state == "internal"
    assert isinstance(spec_plan_for(4, 5, T, env), T["SpecPlan"])  # more asked: K served
    r = spec_plan_for(4, 2, T, env)
    assert isinstance(r, T["SpecReject"]) and r.supported_k == (3,)
    r = spec_plan_for(3, 3, T, env)
    assert isinstance(r, T["SpecReject"]) and r.supported_k == (1, 2)
    assert isinstance(spec_plan_for(8, 3, T, env), T["SpecReject"])
    assert isinstance(spec_plan_for(4, 3, T, {"GLM53_SPEC_K": "3"}), T["SpecReject"])
    # GLM53_SPEC_MULTI=1: a B 16 launch is planned with the multi-user caps (k_by_rows from spec_multi_k_by_rows);
    # the single-user plan is unchanged with the knob off
    menv = dict(env, GLM53_SPEC_MULTI="1")
    p = spec_plan_for(16, 3, T, menv)
    assert isinstance(p, T["SpecPlan"]) and p.effective_k == 3 and p.k_by_rows == ((4, 3), (8, 1), (16, 1))
    # the multi-user caps come from the BUILD (GLM53_STACK_BUILD_B, default max_num_seqs): the G 4 x (K 3 + 1) = 16
    # verify rows do not fit a 4-row build; on a 16-row build 4 users take K 3
    assert isinstance(spec_plan_for(4, 3, T, menv), T["SpecReject"])
    assert spec_plan_for(4, 3, T, dict(menv, GLM53_STACK_BUILD_B="16")).k_by_rows == ((4, 3),)
    assert isinstance(spec_plan_for(32, 3, T, menv), T["SpecReject"])
    assert spec_plan_for(4, 3, T, env).k_by_rows == ((1, 3), (4, 1))
    # GLM53_SPEC_STEPS_PER_CALL = M: effective_k M (K + 1) - 1 (num_speculative_tokens must reach it), fused_sample
    # only, every draft cap k -> M (k + 1) - 1; refused with the deferred (async) verify
    e4 = dict(env, GLM53_SPEC_STEPS_PER_CALL="4")
    p = spec_plan_for(4, 15, T, e4)
    assert p.effective_k == 15 and p.accept_modes == ("fused_sample",) and p.k_by_rows == ((1, 15), (4, 1))
    r = spec_plan_for(4, 3, T, e4)
    assert isinstance(r, T["SpecReject"]) and r.supported_k == (15,)
    p = spec_plan_for(16, 15, T, dict(menv, GLM53_SPEC_STEPS_PER_CALL="4"))
    assert p.effective_k == 15 and p.accept_modes == ("fused_sample",) and p.k_by_rows == ((4, 15), (8, 7), (16, 7))
    assert spec_plan_for(16, 15, T, dict(menv, GLM53_SPEC_STEPS_PER_CALL="2")).effective_k == 7
    assert isinstance(spec_plan_for(4, 15, T, dict(e4, GLM53_STACK_VLLM_SPEC_ASYNC="1")), T["SpecReject"])
    assert spec_plan_for(4, 3, T, dict(env, GLM53_SPEC_STEPS_PER_CALL="1")).accept_modes == ("argmax_ids",)
    # GLM53_SPEC_DEVICE_MASK (supports_spec_device_mask; needs GLM53_SPEC_SAMPLED and GLM53_DEVICE_GRAMMAR): with M > 1
    # argmax_ids beside fused_sample (the plugin's token-masked verify: one argmax_ids device step); M 1: argmax_ids
    mk = dict(e4, GLM53_SPEC_SAMPLED="1", GLM53_DEVICE_GRAMMAR="1", GLM53_SPEC_DEVICE_MASK="1")
    assert gvs.spec_device_mask_enabled(mk) and not gvs.spec_device_mask_enabled(dict(mk, GLM53_STACK_VLLM_SPEC="0"))
    assert spec_plan_for(4, 15, T, mk).accept_modes == ("fused_sample", "argmax_ids")
    assert spec_plan_for(16, 15, T, dict(mk, GLM53_SPEC_MULTI="1")).accept_modes == ("fused_sample", "argmax_ids")
    assert spec_plan_for(4, 3, T, dict(mk, GLM53_SPEC_STEPS_PER_CALL="1")).accept_modes == ("argmax_ids",)
    for k in ("GLM53_SPEC_SAMPLED", "GLM53_DEVICE_GRAMMAR", "GLM53_SPEC_DEVICE_MASK"):
        assert spec_plan_for(4, 15, T, dict(mk, **{k: "0"})).accept_modes == ("fused_sample",), k
    assert GLM53StackForCausalLM.model_capabilities["supports_spec_device_mask"] is gvs.SPEC_DEVICE_MASK is False
    assert gvs.spec_plugin_k(3, 1) == 3 and gvs.spec_plugin_k(1, 4) == 7
    ids, counts, n = gvs.fused_sample_block([dict(n=1, a=[5, 6, 9]), dict(n=0, a=[7, 1, 1])], 2, 4, 8, -1)
    assert n == 3 and counts.tolist() == [1, 1, 3, 1] and ids[2].tolist() == [5, 6, 7] + [-1] * 5
    assert ids[0].tolist() == [0] + [-1] * 7
    ids, counts, n = gvs.fused_sample_block([{0: dict(n=0, a=[3, 4]), 2: dict(n=1, a=[5, 6])}], {1: 2, 0: 0}, 4, 4, -1)
    assert n == {2: 2, 0: 1} and counts.tolist() == [1, 2, 1, 1] and ids[1].tolist() == [5, 6, -1, -1]
    with expect_error(ValueError, "committed tokens for a 2-column"):
        gvs.fused_sample_block([dict(n=1, a=[5, 6]), dict(n=0, a=[7, 1])], 0, 4, 2, -1)


def _spec_adapter(K: int = 3, good=lambda step: 3, backend_cls=None, **kw):
    backend = (backend_cls or _MockSpecBackend)(B, K, good)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True, **kw)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    return ad, backend, gen, kv


def _verify(ad, kv, K, rows: dict, table):
    """the plugin's verify block (rows: plugin row -> (committed token, its position, drafts)) -> the walk's
    (committed [B, 1+K], counts [B]) as the runner computes them (model_runner trims the drafts to the answer's width)
    """
    tok = torch.zeros(B, 1 + K, dtype=torch.int32)
    pos = torch.full((B, 1 + K), -1, dtype=torch.int32)
    nv = torch.zeros(B, dtype=torch.int32)
    dr = torch.full((B, K), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
    for i, (t, p, d) in rows.items():
        tok[i, 0], pos[i, 0] = t, p
        for j, x in enumerate(d):
            tok[i, 1 + j], pos[i, 1 + j], dr[i, j] = x, p + 1 + j, x
        nv[i] = len(d)
    out = ad.decode_forward(tok, pos, page_table=table, kv_cache=kv, sampling_params=_greedy(B), num_valid_drafts=nv,
                            accepted_counts=torch.ones(B, dtype=torch.int32), spec_mode="argmax_ids")  # fmt: skip
    ids = out.argmax_ids
    return ids, accept_greedy_walk(ids, dr[:, : int(ids.shape[1]) - 1], nv)


def _block(rows: dict, K: int):
    """the plugin's committed block for propose_draft_tokens (rows: plugin row -> (committed outputs, position of the
    first)): the walk's committed tokens, column j at its position (model_runner._committed_positions), padding -1"""
    ct = torch.full((B, 1 + K), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
    cp = torch.full((B, 1 + K), -1, dtype=torch.int32)
    ac = torch.ones(B, dtype=torch.int32)
    for i, (toks, p) in rows.items():
        ct[i, : len(toks)] = torch.tensor(toks, dtype=torch.int32)
        cp[i, :] = torch.arange(p, p + 1 + K)
        ac[i] = len(toks)
    return ct, cp, ac


def _fused_verify(ad, kv, Kp: int, rows: dict, table):
    """the plugin's fused_sample verify (GLM53_SPEC_STEPS_PER_CALL): a [B, 1 + Kp] block (rows: plugin row ->
    (committed token, its position, the K drafts); the columns past them padded, position -1) -> the model's
    (accepted_token_ids, accepted_counts), checked as the runner checks them (each row's prefix ends at its count)"""
    W = 1 + Kp
    tok = torch.zeros(B, W, dtype=torch.int32)
    pos = torch.full((B, W), -1, dtype=torch.int32)
    nv = torch.zeros(B, dtype=torch.int32)
    for i, (t, p, d) in rows.items():
        tok[i, 0], pos[i, 0] = t, p
        for j, x in enumerate(d):
            tok[i, 1 + j], pos[i, 1 + j] = x, p + 1 + j
        nv[i] = len(d)
    out = ad.decode_forward(tok, pos, page_table=table, kv_cache=kv, sampling_params=_greedy(B), num_valid_drafts=nv,
                            accepted_counts=torch.ones(B, dtype=torch.int32), spec_mode="fused_sample")  # fmt: skip
    assert out.spec_mode == "fused_sample"
    ids, counts = out.accepted_token_ids, out.accepted_counts
    for i in range(B):
        c = int(counts[i])
        assert PLACEHOLDER_TOKEN_ID not in ids[i, :c].tolist()
        assert all(int(v) == PLACEHOLDER_TOKEN_ID for v in ids[i, c:].tolist())
    return ids, counts


def _served_chain_lone(monkeypatch, sharded: bool = False):
    """GLM53_SPEC_STEPS_PER_CALL = 3 on the lone-user served path: effective_k 3 (K + 1) - 1 = 11; propose hands the
    device's K drafts in the 11-wide block, the verify (fused_sample) chains 3 device steps -- every record collected
    after the last replay -- and commits all their tokens at once; the stream equals plain greedy and each proposal
    continues the chain's last step (the plugin's count = the 3 steps' total); a second live row: the ordinary decode
    answers one token per row (count 1). The block table grows as vLLM's does (the block's positions allocated per
    verify): the rows that only gained blocks are written behind the first replay (GLM53_SPEC_PT_DEFER, default on) and
    the mock step asserts every position it addresses is mapped in the published table. Never deferred (written before
    the first replay, which reads the new row): a first step that reaches past the published coverage (the first
    verify at 122 over 2 published blocks) and a row that CHANGES a covered entry (column 0 on another block).
    sharded: the owner-aware pool (_MockSpecPrefixBackend; no changed entry: a computed column's block must keep its
    content) -- a deferred publish leaves the covered physical entries the first replay reads as they were"""
    monkeypatch.setenv("GLM53_SPEC_STEPS_PER_CALL", "3")
    if sharded:
        monkeypatch.setenv("GLM53_SPEC_ON_SHARD", "1")  # (the prefix mock's sequence-sharded pool)
    K, M = 3, 3
    Kp = gvs.spec_plugin_k(K, M)
    ad, backend, gen, kv = _spec_adapter(K, good=lambda step: step % (K + 1),
                                         backend_cls=_MockSpecPrefixBackend if sharded else None)  # fmt: skip
    assert ad.spec_steps_per_call == M and Kp == 11
    prompt = _prompt(121, 7)
    table = _table([_blocks(0, 122)], B)
    out, _ = ad.prefill_forward(_history([prompt]), page_table=table, kv_cache=kv, prompt_lens=[121], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    stream, pos = [int(out[0, 0])], 121
    ids = ad.decode_forward(torch.tensor([[stream[-1]], [0], [0], [0]]), torch.tensor([pos, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    stream.append(int(ids[0, 0]))
    pos += 1
    ct, cp, ac = _block({0: ([stream[-1]], pos)}, Kp)
    s0, r0 = backend.spec.counters["steps"], gen.counters["page_table_refresh"]
    b, ev, step0, write0 = gen._binding(kv), [], backend.spec.step, gen._write_page_rows

    def step(*a, **kw):  # (each replay with the published table it reads)
        ev.append(("step", backend.io.page_table.t[0].clone()))
        return step0(*a, **kw)

    def write(*a, **kw):
        ev.append(("write", None))
        return write0(*a, **kw)

    monkeypatch.setattr(backend.spec, "step", step)
    monkeypatch.setattr(gen, "_write_page_rows", write)
    swap = None
    for case in ("past", "grow", "grow", "grow") if sharded else ("past", "change", "grow", "grow"):
        do = ad.propose_draft_tokens(Kp, ct, cp, ac)
        assert do.num_valid.tolist() == [K, 0, 0, 0] and tuple(do.draft_token_ids.shape) == (B, Kp)
        drafts = [int(v) for v in do.draft_token_ids[0, :K].tolist()]
        row = _blocks(0, pos + 2 * (Kp + 1))  # (vLLM: the block's positions + lookahead allocated)
        swap = _blocks(3, 1)[0] if case == "change" else swap
        row[0] = row[0] if swap is None else swap
        table = _table([row], B)
        L0, cov0, pub0, n0 = int(b.slots[0].seq_len), int(b.coverage[0]), backend.io.page_table.t[0].clone(), len(ev)
        d0, ph0 = gen.counters.get("page_rows_deferred", 0), b.phys.clone() if sharded else None
        acc, counts = _fused_verify(ad, kv, Kp, {0: (stream[-1], pos, drafts)}, table)
        kinds, seen = [k for k, _t in ev[n0:]], next(t for k, t in ev[n0:] if k == "step")
        assert (L0 + 2 * K + 1 > cov0 * BLOCK_SIZE) == (case == "past"), (case, L0, cov0)
        if case == "grow":  # behind the first replay, which reads the published table
            assert kinds[:2] == ["step", "write"] and gen.counters["page_rows_deferred"] == d0 + 1, (case, kinds)
            assert torch.equal(seen, pub0)
            if sharded:
                assert torch.equal(b.phys[:, :cov0], ph0[:, :cov0]), "a deferred publish moved a covered entry"
        else:  # before the first replay, which reads the call's row
            assert kinds[:2] == ["write", "step"] and gen.counters.get("page_rows_deferred", 0) == d0, (case, kinds)
            assert torch.equal(seen.to(torch.int64), (b.phys if sharded else b.pt_shadow)[0].to(torch.int64))
            assert sharded or seen[: len(row)].tolist() == row
        new = [int(v) for v in acc[0, : int(counts[0])].tolist()]
        assert M <= len(new) <= M * (K + 1) and counts[1:].tolist() == [1, 1, 1]
        ct, cp, ac = _block({0: (new, pos + 1)}, Kp)
        stream += new
        pos += len(new)
    assert backend.spec.counters["steps"] - s0 == 4 * M == ad.spec_stats["fused"] and ad.spec_stats["calls"] == 4
    assert gen.counters["spec_chains"] == 4 and ad.spec_stats["committed"] == len(stream) - 2
    assert ad.spec_stats["committed"] > 4 * M  # (drafts accepted inside the chain)
    assert stream == [(prompt[-1] + 1 + i) % VOCAB for i in range(len(stream))]  # = plain greedy (next = t + 1)
    assert gen.counters["page_table_refresh"] > r0 and gen.counters.get("page_rows_deferred", 0) >= 1
    do = ad.propose_draft_tokens(Kp, ct, cp, ac)
    drafts = [int(v) for v in do.draft_token_ids[0, :K].tolist()]
    p2 = _prompt(80, 30)
    table2 = _table([_blocks(0, 400), _blocks(1, 300)], B)
    out2, _ = ad.prefill_forward(_history([p2]), page_table=table2[1:2], kv_cache=kv, prompt_lens=[80], start_pos=[0],
                                 empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    tok2 = int(out2[0, 0])
    acc, counts = _fused_verify(ad, kv, Kp, {0: (stream[-1], pos, drafts), 1: (tok2, 80, [])}, table2)
    assert tuple(acc.shape) == (B, 1) and counts.tolist() == [1, 1, 1, 1] and ad.spec_stats["fallback"] == 1
    assert int(acc[0, 0]) == (stream[-1] + 1) % VOCAB and int(acc[1, 0]) == (tok2 + 1) % VOCAB
    ad.release_request(1)
    ad.release_request(0)


def _served_chain_multi(monkeypatch):
    """GLM53_SPEC_STEPS_PER_CALL = 4 with GLM53_SPEC_MULTI (G 2, K 1: effective_k 7): a verify of both users' blocks
    chains 4 multi-user device steps and commits each user's 4 steps' tokens; both streams equal plain greedy"""
    monkeypatch.setenv("GLM53_SPEC_STEPS_PER_CALL", "4")
    K, G, M = 1, 2, 4
    Kp = gvs.spec_plugin_k(K, M)
    backend = _MockSpecMultiBackend(B, K, G, lambda step: K if step % 3 else 0)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.spec_multi_capable and ad.spec_steps_per_call == M
    pa, pb = _prompt(100, 7), _prompt(90, 20)
    table = _table([_blocks(0, 400), _blocks(1, 400)], B)
    out, _ = ad.prefill_forward(_history([pa]), page_table=table[0:1], kv_cache=kv, prompt_lens=[100], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    sa = [int(out[0, 0])]
    out, _ = ad.prefill_forward(_history([pb]), page_table=table[1:2], kv_cache=kv, prompt_lens=[90], start_pos=[0],
                                empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    sb = [int(out[0, 0])]
    want = lambda p, s: [(p[-1] + 1 + i) % VOCAB for i in range(len(s))]  # noqa: E731
    ids = ad.decode_forward(torch.tensor([[sa[-1]], [sb[-1]], [0], [0]]), torch.tensor([100, 90, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    sa.append(int(ids[0, 0]))
    sb.append(int(ids[1, 0]))
    pa_, pb_ = 101, 91
    ct, cp, ac = _block({0: ([sa[-1]], pa_), 1: ([sb[-1]], pb_)}, Kp)
    for _ in range(3):
        do = ad.propose_draft_tokens(Kp, ct, cp, ac)
        assert do.num_valid.tolist() == [K, K, 0, 0]
        da, db = ([int(v) for v in do.draft_token_ids[i, :K].tolist()] for i in (0, 1))
        acc, counts = _fused_verify(ad, kv, Kp, {0: (sa[-1], pa_, da), 1: (sb[-1], pb_, db)}, table)
        na, nb = ([int(v) for v in acc[i, : int(counts[i])].tolist()] for i in (0, 1))
        assert M <= len(na) <= M * (K + 1) and M <= len(nb) <= M * (K + 1)
        ct, cp, ac = _block({0: (na, pa_ + 1), 1: (nb, pb_ + 1)}, Kp)
        sa += na
        sb += nb
        pa_, pb_ = pa_ + len(na), pb_ + len(nb)
    assert ad.spec_stats["fused"] == 3 * M == backend.spec.counters["steps"] and ad.spec_stats["calls"] == 3
    assert sa == want(pa, sa) and sb == want(pb, sb)


def test_served_spec_lone_user_flow(monkeypatch):
    """the plugin's calls for one greedy request (SPEC_DECODE_CONTRACT.md section 5): prefill (+ the MTP seed: enter /
    leave), an ordinary decode, propose (the bootstrap: K drafts), verify (the fused step: K + 1 argmax ids, the walk
    accepts what the device accepted), propose (the step's drafts) ... -- the committed stream equals plain greedy, the
    slot state ledger stays consistent (the mock asserts it); then a second request arrives: the speculation is left
    before its prefill, the outstanding drafts' verify is answered by an ordinary decode (one column: one token per row),
    the proposals decline (two live rows); after it is released, the lone request speculates again"""
    K = 3
    ad, backend, gen, kv = _spec_adapter(K)
    prompt = _prompt(100, 7)
    table = _table([_blocks(0, 400)], B)
    out, _ = ad.prefill_forward(_history([prompt]), page_table=table, kv_cache=kv, prompt_lens=[100], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    stream, pos = [int(out[0, 0])], 100  # pos: where the last committed token sits (the next input's position)
    assert ad.spec_stats["seeds"] == 1 and backend.spec.counters["enters"] == backend.spec.counters["leaves"] == 1
    assert [sp[:2] for sp in backend.mtp_spans] == [(0, 99)] and backend.mtp_spans[0][2] == prompt[1:]  # the MTP fill
    ids = ad.decode_forward(torch.tensor([[stream[-1]], [0], [0], [0]]), torch.tensor([pos, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    stream.append(int(ids[0, 0]))
    pos += 1
    ct, cp, ac = _block({0: ([stream[-1]], pos)}, K)
    for _ in range(6):
        do = ad.propose_draft_tokens(K, ct, cp, ac)
        assert do.num_valid.tolist() == [K, 0, 0, 0]
        drafts = [int(v) for v in do.draft_token_ids[0].tolist()]
        ids, (committed, counts) = _verify(ad, kv, K, {0: (stream[-1], pos, drafts)}, table)
        assert tuple(ids.shape) == (B, 1 + K)
        new = [int(v) for v in committed[0, : int(counts[0])].tolist()]
        ct, cp, ac = _block({0: (new, pos + 1)}, K)
        stream += new
        pos += len(new)
    assert ad.spec_stats["fused"] == 6 and ad.spec_stats["enters"] == 1 and ad.spec_stats["committed"] == 6 * (K + 1)
    assert stream == [(prompt[-1] + 1 + i) % VOCAB for i in range(len(stream))]  # = plain greedy (next = t + 1)
    do = ad.propose_draft_tokens(K, ct, cp, ac)  # the drafts the last step made, outstanding
    drafts = [int(v) for v in do.draft_token_ids[0].tolist()]
    # a second request arrives: the speculation is left before its prefill (its slot's state rows are not touched)
    p2 = _prompt(80, 30)
    table2 = _table([_blocks(0, 400), _blocks(1, 300)], B)
    out2, _ = ad.prefill_forward(_history([p2]), page_table=table2[1:2], kv_cache=kv, prompt_lens=[80], start_pos=[0],
                                 empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    assert getattr(gen._binding(kv), "spec", None) is None and backend.spec.counters["leaves"] == 2
    assert len(backend.mtp_spans) == 1  # (slot 1's prefill: not armed -- only slot 0 can speculate)
    # the plugin still verifies the first request's outstanding drafts beside the new row: an ordinary decode answers
    tok2 = int(out2[0, 0])
    ids, (committed, counts) = _verify(ad, kv, K, {0: (stream[-1], pos, drafts), 1: (tok2, 80, [])}, table2)
    assert tuple(ids.shape) == (B, 1) and counts.tolist() == [1, 1, 1, 1] and ad.spec_stats["fallback"] == 1
    assert int(ids[0, 0]) == (stream[-1] + 1) % VOCAB and int(ids[1, 0]) == (tok2 + 1) % VOCAB
    stream.append(int(ids[0, 0]))
    pos += 1
    ct, cp, ac = _block({0: ([stream[-1]], pos), 1: ([int(ids[1, 0])], 81)}, K)
    do = ad.propose_draft_tokens(K, ct, cp, ac)
    assert do.num_valid.tolist() == [0, 0, 0, 0] and ad.spec_stats["declines"] >= 1  # two live rows: no drafts
    ad.release_request(1)  # the second request ends: the first one is alone again
    ids = ad.decode_forward(torch.tensor([[stream[-1]], [0], [0], [0]]), torch.tensor([pos, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    stream.append(int(ids[0, 0]))
    pos += 1
    do = ad.propose_draft_tokens(K, *_block({0: ([stream[-1]], pos)}, K))
    assert do.num_valid.tolist() == [K, 0, 0, 0] and ad.spec_stats["enters"] == 2
    ids, (committed, counts) = _verify(ad, kv, K, {0: (stream[-1], pos, [int(v) for v in do.draft_token_ids[0]])},
                                       table)  # fmt: skip
    assert int(counts[0]) == K + 1 and ad.spec_stats["fused"] == 7
    stream += [int(v) for v in committed[0].tolist()]
    assert stream == [(prompt[-1] + 1 + i) % VOCAB for i in range(len(stream))]
    ad.release_request(0)  # released while speculating: abort, no leave
    assert backend.spec.counters.get("aborts") == 1 and getattr(gen._binding(kv), "spec", None) is None
    _served_masked_lone(monkeypatch)
    _served_chain_lone(monkeypatch)
    _served_chain_lone(monkeypatch, sharded=True)
    assert "ttnn" not in sys.modules


def test_served_spec_declines_sampled_rows():
    """a lone sampled request is never speculated (argmax_ids certifies greedy rows only): proposals decline"""
    K = 3
    ad, backend, gen, kv = _spec_adapter(K)
    table = _table([_blocks(0, 300)], B)
    sampled = SimpleNamespace(temperature=[1.0] * B, top_k=[0] * B, top_p=[0.95] * B, seed=[None] * B)
    out, _ = ad.prefill_forward(_history([_prompt(60, 2)]), page_table=table, kv_cache=kv, prompt_lens=[60],
                                start_pos=[0], empty_slots=[0], sampling_params=sampled)  # fmt: skip
    assert ad.spec_stats["seeds"] == 0
    do = ad.propose_draft_tokens(K, *_block({0: ([int(out[0, 0])], 60)}, K))
    assert do.num_valid.tolist() == [0, 0, 0, 0] and backend.spec.counters["enters"] == 0


def test_served_spec_multi_user_flow(monkeypatch):
    """GLM53_SPEC_MULTI on the served path (the fixed-G v1, G = 2, K = 1 on the 4-slot mock: group bases 0 / 2): a new
    request takes the lowest free group base (the second one lands in generator slot 2, invisible to the plugin), each
    prefill fills its user's MTP cache, the MTP seed runs once both users are live; propose hands K drafts to BOTH rows
    (the bootstrap's, then the last fused step's), a verify of exactly both users' blocks runs ONE fused step (both
    rows' K + 1 argmax ids) -- every stream equals plain greedy; a third live request leaves the speculation (its
    verify answered by an ordinary decode, the proposals decline), after its release the two users speculate again; a
    user released while speculating LEAVES (the other user's committed state moves to its base row), never aborts"""
    K, G = 1, 2
    backend = _MockSpecMultiBackend(B, K, G, lambda step: K if step % 3 else 0)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.spec_multi_capable and gen.spec_slots() == (0, 2)
    pa, pb, pc = _prompt(100, 7), _prompt(90, 20), _prompt(80, 30)
    table = _table([_blocks(0, 400), _blocks(1, 400), _blocks(2, 300)], B)
    out, _ = ad.prefill_forward(_history([pa]), page_table=table[0:1], kv_cache=kv, prompt_lens=[100], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    sa = [int(out[0, 0])]
    assert ad.spec_stats["seeds"] == 0  # (one of the G users: no step)
    out, _ = ad.prefill_forward(_history([pb]), page_table=table[1:2], kv_cache=kv, prompt_lens=[90], start_pos=[0],
                                empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    sb = [int(out[0, 0])]
    assert ad._alias[:2] == [0, 2] and ad.spec_stats["seeds"] == 1  # the second group base; both live: the seed
    assert sorted({s for s, *_ in backend.mtp_spans}) == [0, 2]  # (each user's MTP cache filled by its prefill)
    want = lambda p, s: [(p[-1] + 1 + i) % VOCAB for i in range(len(s))]  # noqa: E731  (plain greedy: next = t + 1)
    ids = ad.decode_forward(torch.tensor([[sa[-1]], [sb[-1]], [0], [0]]), torch.tensor([100, 90, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    sa.append(int(ids[0, 0]))
    sb.append(int(ids[1, 0]))
    pa_, pb_ = 101, 91  # the next inputs' positions
    ct, cp, ac = _block({0: ([sa[-1]], pa_), 1: ([sb[-1]], pb_)}, K)

    def fused_steps(n_steps, ct, cp, ac):
        nonlocal pa_, pb_
        for _ in range(n_steps):
            do = ad.propose_draft_tokens(K, ct, cp, ac)
            assert do.num_valid.tolist() == [K, K, 0, 0]
            da, db = ([int(v) for v in do.draft_token_ids[i].tolist()] for i in (0, 1))
            ids, (committed, counts) = _verify(ad, kv, K, {0: (sa[-1], pa_, da), 1: (sb[-1], pb_, db)}, table)
            assert tuple(ids.shape) == (B, 1 + K)
            na, nb = ([int(v) for v in committed[i, : int(counts[i])].tolist()] for i in (0, 1))
            ct, cp, ac = _block({0: (na, pa_ + 1), 1: (nb, pb_ + 1)}, K)
            sa.extend(na)
            sb.extend(nb)
            pa_, pb_ = pa_ + len(na), pb_ + len(nb)
        return ct, cp, ac

    ct, cp, ac = fused_steps(6, ct, cp, ac)
    assert ad.spec_stats["fused"] == 6 and ad.spec_stats["enters"] == 1 and backend.spec.counters["steps"] == 6
    assert ad.spec_stats["committed"] > 12 and sa == want(pa, sa) and sb == want(pb, sb)
    do = ad.propose_draft_tokens(K, ct, cp, ac)  # the drafts the last step made, outstanding
    da, db = ([int(v) for v in do.draft_token_ids[i].tolist()] for i in (0, 1))
    # a third request: the speculation is left before its prefill; it takes a free non-base slot
    out, _ = ad.prefill_forward(_history([pc]), page_table=table[2:3], kv_cache=kv, prompt_lens=[80], start_pos=[0],
                                empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    sc = [int(out[0, 0])]
    assert getattr(gen._binding(kv), "spec", None) is None and ad._alias[2] == 1
    ids, (committed, counts) = _verify(ad, kv, K, {0: (sa[-1], pa_, da), 1: (sb[-1], pb_, db), 2: (sc[-1], 80, [])},
                                       table)  # fmt: skip
    assert tuple(ids.shape) == (B, 1) and ad.spec_stats["fallback"] == 1
    sa.append(int(ids[0, 0]))
    sb.append(int(ids[1, 0]))
    pa_, pb_ = pa_ + 1, pb_ + 1
    do = ad.propose_draft_tokens(K, *_block({0: ([sa[-1]], pa_), 1: ([sb[-1]], pb_), 2: ([int(ids[2, 0])], 81)}, K))
    assert do.num_valid.tolist() == [0, 0, 0, 0]  # three live rows: no drafts
    ad.release_request(2)
    ids = ad.decode_forward(torch.tensor([[sa[-1]], [sb[-1]], [0], [0]]), torch.tensor([pa_, pb_, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    sa.append(int(ids[0, 0]))
    sb.append(int(ids[1, 0]))
    pa_, pb_ = pa_ + 1, pb_ + 1
    ct, cp, ac = fused_steps(3, *_block({0: ([sa[-1]], pa_), 1: ([sb[-1]], pb_)}, K))
    assert ad.spec_stats["enters"] == 2 and sa == want(pa, sa) and sb == want(pb, sb)
    # user A ends while both speculate: leave (B's committed row to its base), no abort; B decodes on plainly
    ad.release_request(0)
    assert backend.spec.counters.get("aborts") is None and getattr(gen._binding(kv), "spec", None) is None
    do = ad.propose_draft_tokens(K, *_block({1: ([sb[-1]], pb_)}, K))
    assert do.num_valid.tolist() == [0, 0, 0, 0]  # (one user of G: no step)
    for _ in range(3):
        ids = ad.decode_forward(torch.tensor([[0], [sb[-1]], [0], [0]]), torch.tensor([-1, pb_, -1, -1]),
                                page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
        sb.append(int(ids[1, 0]))
        pb_ += 1
    assert sb == want(pb, sb)
    _served_alt_flow()
    _served_masked_multi(monkeypatch)
    _served_chain_multi(monkeypatch)
    assert "ttnn" not in sys.modules


def _served_alt_flow():
    """GLM53_SPEC_MULTI_ALT on the served path (tt/spec_mtp.py SpecSwitch, 8-slot mock): the primary 2 x 3 step (bases
    0 / 4) and the alternate 4 x 1 step (bases 0 / 2 / 4 / 6). New requests take the primary's bases, then the
    alternate's; two users speculate on the primary (3 drafts), the third and fourth move everyone to the alternate (the
    seed selects it; 1 draft per row in the plugin's K = 3 block, columns 2..3 padded -1), after two releases the two
    left speculate on the primary again -- every stream equals plain greedy"""
    mb, K0 = 8, 3

    class _AltBackend(_MockSpecMultiBackend):
        def allocate_decode_io(self, kv):
            io = super().allocate_decode_io(kv)
            self.spec = _MockSpecSwitch([self.spec, _MockSpecMulti(self, 1, 4, self.good)])
            return io

    be = _AltBackend(mb, K0, 2, lambda step: K0)
    gen = Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, mb, SEQ, spec=True)
    kv = ad.allocate_kv_cache((mb * SEQ // BLOCK_SIZE + mb, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=mb, num_blocks=BPS, can_sample_on_device=True)
    assert gen.spec_steps() == [(3, 2, (0, 4)), (1, 4, (0, 2, 4, 6))] and gen.spec_all_slots() == (0, 4, 2, 6)
    assert gen.spec_k_max() == 3 and gen.spec_current() == 0
    ps = [_prompt(100 - 7 * i, 5 + 11 * i) for i in range(4)]
    tab = torch.zeros(mb, BPS, dtype=torch.int32)
    for i in range(4):
        bl = _blocks(i, 400)
        tab[i, : len(bl)] = torch.tensor(bl, dtype=torch.int32)
    st, nxt = {}, {}
    want = lambda p, s: [(p[-1] + 1 + i) % VOCAB for i in range(len(s))]  # noqa: E731

    def pre(i):
        out, _ = ad.prefill_forward(_history([ps[i]]), page_table=tab[i : i + 1], kv_cache=kv, prompt_lens=[len(ps[i])],
                                    start_pos=[0], empty_slots=[i], sampling_params=_greedy(1))  # fmt: skip
        st[i], nxt[i] = [int(out[0, 0])], len(ps[i])

    def plain(users):
        tok, pos = torch.zeros(mb, 1, dtype=torch.int64), torch.full((mb,), -1, dtype=torch.int64)
        for i in users:
            tok[i, 0], pos[i] = st[i][-1], nxt[i]
        ids = ad.decode_forward(tok, pos, page_table=tab, kv_cache=kv, sampling_params=_greedy(mb))
        for i in users:
            st[i].append(int(ids[i, 0]))
            nxt[i] += 1

    def blk(rows):
        ct = torch.full((mb, 1 + K0), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        cp = torch.full((mb, 1 + K0), -1, dtype=torch.int32)
        ac = torch.ones(mb, dtype=torch.int32)
        for i, (toks, p) in rows.items():
            ct[i, : len(toks)] = torch.tensor(toks, dtype=torch.int32)
            cp[i, :] = torch.arange(p, p + 1 + K0)
            ac[i] = len(toks)
        return ct, cp, ac

    def rounds(n, users, k):
        ct, cp, ac = blk({i: ([st[i][-1]], nxt[i]) for i in users})
        for _ in range(n):
            do = ad.propose_draft_tokens(K0, ct, cp, ac)
            assert do.num_valid.tolist() == [k if i in users else 0 for i in range(mb)], do.num_valid.tolist()
            tok = torch.zeros(mb, 1 + K0, dtype=torch.int32)
            pos = torch.full((mb, 1 + K0), -1, dtype=torch.int32)
            nv = torch.zeros(mb, dtype=torch.int32)
            dr = torch.full((mb, K0), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for i in users:  # (the runner's block: K0 columns, the row's k real drafts, the rest padded -1)
                tok[i, 0], pos[i, 0], nv[i] = st[i][-1], nxt[i], k
                for j in range(k):
                    x = int(do.draft_token_ids[i, j])
                    tok[i, 1 + j], pos[i, 1 + j], dr[i, j] = x, nxt[i] + 1 + j, x
            out = ad.decode_forward(tok, pos, page_table=tab, kv_cache=kv, sampling_params=_greedy(mb),
                                    num_valid_drafts=nv, accepted_counts=torch.ones(mb, dtype=torch.int32),
                                    spec_mode="argmax_ids")  # fmt: skip
            ids = out.argmax_ids
            assert tuple(ids.shape) == (mb, 1 + K0), tuple(ids.shape)
            committed, counts = accept_greedy_walk(ids, dr[:, : int(ids.shape[1]) - 1], nv)
            new = {i: [int(v) for v in committed[i, : int(counts[i])].tolist()] for i in users}
            ct, cp, ac = blk({i: (new[i], nxt[i] + 1) for i in users})
            for i in users:
                assert 1 <= len(new[i]) <= k + 1, (i, new[i], k)
                st[i].extend(new[i])
                nxt[i] += len(new[i])

    pre(0)
    pre(1)
    assert ad._alias[:2] == [0, 4] and ad.spec_stats["seeds"] == 1  # (the primary's second base; both live: seeded)
    plain([0, 1])
    rounds(4, [0, 1], 3)  # the primary: 3 drafts each, all right (good = K)
    assert be.spec.steps[0].counters["steps"] == 4 and ad.spec_stats["fused"] == 4
    pre(2)  # -> generator slot 2 (the alternate's first other base); 3 live: no step's exact bases -> no seed
    assert ad._alias[2] == 2 and ad.spec_stats["seeds"] == 1 and getattr(gen._binding(kv), "spec", None) is None
    pre(3)  # -> slot 6: the 4 live users are the alternate's bases -> the seed selects it
    assert ad._alias[3] == 6 and ad.spec_stats["seeds"] == 2 and gen.spec_current() == 1
    plain([0, 1, 2, 3])
    rounds(3, [0, 1, 2, 3], 1)  # the alternate: 1 draft per row in the K0 block
    assert be.spec.steps[1].counters["steps"] == 3 and ad.spec_stats["fused"] == 7
    ad.release_request(3)  # (speculating: leave, not abort)
    ad.release_request(2)
    assert getattr(gen._binding(kv), "spec", None) is None
    plain([0, 1])
    rounds(2, [0, 1], 3)  # back on the primary (the proposal selects it)
    assert gen.spec_current() == 0 and be.spec.steps[0].counters["steps"] == 6 and gen.counters["spec_selects"] == 2
    assert ad.spec_stats["fallback"] == 0
    for i in range(4):
        assert st[i] == want(ps[i], st[i]), (i, st[i][:12])


class _MockSpecMultiPartial(_MockSpecMulti):
    """_MockSpecMulti with GLM53_SPEC_PARTIAL (kernels/spec/spec_ctl.cpp SPEC_PARTIAL): a group whose base's plain
    position is < 0 at the bootstrap is inactive for the whole speculation -- record c -1, no token, state or position
    written for its base -- while, as on the device (the chained KDA verify writes every row of a group: an inactive
    group's rows take its base's state), its CANDIDATE rows are clobbered: a live request there would be corrupted"""

    partial = True

    def __init__(self, be, K: int, G: int, good):
        super().__init__(be, K, G, good)
        self.active, self.inactive = None, []  # (set_active's groups; (step, base) of every inactive group stepped)

    def set_active(self, groups) -> None:
        self.active = tuple(sorted(int(u) for u in groups))

    def _idle_rec(self) -> dict:
        return dict(n=0, c=-1, a=[0] * (self.K + 1), committed=[0], drafts=[0] * self.K, steps=self.counters["steps"])

    def enter(self, rows):
        self.set_page_tables(rows)
        io, self._recs = self.be.io, []
        for u, s in enumerate(self.slots):
            p = int(io.cur_pos.t[s])
            if p < 0:  # BOOT: an inactive group
                self._recs.append(self._idle_rec())
                continue
            b = int(io.tokens.t[s])
            self._drafts[s] = self._make_drafts(b, 0, u)
            self._recs.append(dict(n=0, c=p - 1, a=[b] * (self.K + 1), committed=[b], drafts=list(self._drafts[s]),
                                   steps=0))  # fmt: skip
        assert self.active == tuple(u for u, r in enumerate(self._recs) if r["c"] >= 0), (self.active, self._recs)
        self.counters["enters"] += 1

    def step(self, blocking: bool = False):
        io, recs = self.be.io, []
        self.counters["steps"] += 1
        for u, s in enumerate(self.slots):
            prev = self._recs[u]
            if prev["c"] < 0:  # an inactive group: its base untouched, its candidate rows take the base's state
                for j in range(1, self.K + 1):
                    self.be.kv.state[s + j] = list(self.be.kv.state[s])
                self.inactive.append((self.counters["steps"], s))
                recs.append(self._idle_rec())
                continue
            st, c = self.be.kv.state[s], prev["c"] + prev["n"] + 1
            rows = [int(io.tokens.t[s])] + self._drafts[s]
            assert len(st) == c, f"user {u}: verify at {c}, its state holds {len(st)} tokens"
            a = [(r + 1) % VOCAB for r in rows]
            n = 0
            for j in range(1, self.K + 1):
                if a[j - 1] != rows[j]:
                    break
                n = j
            st.extend(rows[: n + 1])
            io.tokens.t[s] = a[n]
            self._drafts[s] = self._make_drafts(a[n], self.counters["steps"], u)
            recs.append(dict(n=n, c=c, a=a, committed=a[: n + 1], drafts=list(self._drafts[s]),
                             steps=self.counters["steps"]))  # fmt: skip
        self._recs = recs

    def leave(self) -> list:
        recs = self.read()
        pos = self.be.io.cur_pos.t.clone()
        for s, rec in zip(self.slots, recs):
            if rec["c"] >= 0:  # (an inactive group: nothing committed, no position)
                pos[s] = rec["c"] + rec["n"] + 1
        self.be.io.cur_pos.t = pos
        self.counters["leaves"] += 1
        return recs


class _MockSpecMultiPartialBackend(_MockSpecMultiBackend):
    def allocate_decode_io(self, kv):
        io = super().allocate_decode_io(kv)
        self.spec = _MockSpecMultiPartial(self, self.K, self.G, self.good)
        return io


def _partial_adapter(mb: int, K: int, G: int, good):
    be = _MockSpecMultiPartialBackend(mb, K, G, good)
    gen = Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=mb, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, mb, SEQ, spec=True)
    kv = ad.allocate_kv_cache((mb * SEQ // BLOCK_SIZE + mb, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=mb, num_blocks=BPS, can_sample_on_device=True)
    assert ad._spec_partial()
    return ad, be, gen, kv


@pytest.mark.parametrize("thru", ["1", "0"])
def test_served_spec_through_a_partial_prefill(monkeypatch, thru):
    """GLM53_SPEC_THROUGH_PREFILL (F46: while a request was partway through a multi-chunk prefill every interleaved
    decode step ran plain for every user -- the binding's live slots included the prefilling one, which the plugin's
    decode rows never do, so every proposal declined): on the partial-groups step (G 4, K 1 on the 8-slot mock: bases
    0 / 2 / 4 / 6) users A and B keep speculating while C prefills in three engine steps (its intermediate chunks
    host-routed, as the plugin sends them). C's generator slot (base 4) is an idle group of every entry: never active,
    its state untouched (each continuation chunk finds exactly its prefix: the mock asserts it), no proposal declines.
    C's last chunk seeds A, B and C together and all three speculate. Every stream equals plain greedy.
    GLM53_SPEC_THROUGH_PREFILL=0 keeps the old gate: every proposal declines while C is mid-prefill. Either way a request
    mid-prefill on a CANDIDATE row (G 2 on 4 slots: base 0's row 1) declines every proposal -- the chained verify would
    write its state -- and the generator refuses such an idle slot."""
    monkeypatch.setenv("GLM53_SPEC_THROUGH_PREFILL", thru)
    mb, K = 8, 1
    ad, be, gen, kv = _partial_adapter(mb, K, 4, lambda step: K if step % 3 else 0)
    assert gen.spec_slots() == (0, 2, 4, 6) and ad.spec_thru_pf == (thru == "1")
    ps = [_prompt(100, 7), _prompt(90, 20), _prompt(300, 33)]
    tab = torch.zeros(mb, BPS, dtype=torch.int32)
    for i in range(3):
        bl = _blocks(i, 400)
        tab[i, : len(bl)] = torch.tensor(bl, dtype=torch.int32)
    st, nxt = {}, {}
    want = lambda p, s: [(p[-1] + 1 + i) % VOCAB for i in range(len(s))]  # noqa: E731  (plain greedy: next = t + 1)

    def chunk(i, start, end):  # one engine step of prompt i: intermediate chunks host-routed, the last device-sampled
        last = end == len(ps[i])
        out = ad.prefill_forward(_history([ps[i][:end]]), page_table=tab[i : i + 1], kv_cache=kv, prompt_lens=[end],
                                 start_pos=[start], empty_slots=[i], sampling_params=_greedy(1) if last else None)  # fmt: skip
        if last:
            st[i], nxt[i] = [int(out[0][0, 0])], end

    def plain(users):
        tok, pos = torch.zeros(mb, 1, dtype=torch.int64), torch.full((mb,), -1, dtype=torch.int64)
        for i in users:
            tok[i, 0], pos[i] = st[i][-1], nxt[i]
        ids = ad.decode_forward(tok, pos, page_table=tab, kv_cache=kv, sampling_params=_greedy(mb))
        for i in users:
            st[i].append(int(ids[i, 0]))
            nxt[i] += 1

    def blk(users):  # the committed block (users: plugin row -> its committed tokens, the last at nxt - 1 + 1)
        ct = torch.full((mb, 1 + K), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        cp = torch.full((mb, 1 + K), -1, dtype=torch.int32)
        ac = torch.ones(mb, dtype=torch.int32)
        for i, toks in users.items():
            first = nxt[i] - len(toks) + 1
            ct[i, : len(toks)] = torch.tensor(toks, dtype=torch.int32)
            cp[i, :] = torch.arange(first, first + 1 + K)
            ac[i] = len(toks)
        return ct, cp, ac

    def rounds(n, users, k):  # propose -> verify (a declined proposal: the plugin's ordinary decode)
        ct, cp, ac = blk({i: [st[i][-1]] for i in users})
        for _ in range(n):
            do = ad.propose_draft_tokens(K, ct, cp, ac)
            assert do.num_valid.tolist() == [k if i in users else 0 for i in range(mb)], do.num_valid.tolist()
            if not k:
                plain(users)
                ct, cp, ac = blk({i: [st[i][-1]] for i in users})
                continue
            tok = torch.zeros(mb, 1 + K, dtype=torch.int32)
            pos = torch.full((mb, 1 + K), -1, dtype=torch.int32)
            nv = torch.zeros(mb, dtype=torch.int32)
            dr = torch.full((mb, K), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            for i in users:
                tok[i, 0], pos[i, 0], nv[i] = st[i][-1], nxt[i], k
                for j in range(k):
                    x = int(do.draft_token_ids[i, j])
                    tok[i, 1 + j], pos[i, 1 + j], dr[i, j] = x, nxt[i] + 1 + j, x
            out = ad.decode_forward(tok, pos, page_table=tab, kv_cache=kv, sampling_params=_greedy(mb),
                                    num_valid_drafts=nv, accepted_counts=torch.ones(mb, dtype=torch.int32),
                                    spec_mode="argmax_ids")  # fmt: skip
            ids = out.argmax_ids
            assert tuple(ids.shape) == (mb, 1 + K), tuple(ids.shape)
            committed, counts = accept_greedy_walk(ids, dr[:, : int(ids.shape[1]) - 1], nv)
            new = {i: [int(v) for v in committed[i, : int(counts[i])].tolist()] for i in users}
            for i in users:
                st[i].extend(new[i])
                nxt[i] += len(new[i])
            ct, cp, ac = blk(new)

    chunk(0, 0, 100)
    chunk(1, 0, 90)
    assert ad._alias[:2] == [0, 2] and ad.spec_stats["seeds"] == 2 and ad._pf_open == set()
    plain([0, 1])
    rounds(3, [0, 1], K)
    f0, d0, e0 = ad.spec_stats["fused"], ad.spec_stats["declines"], ad.spec_stats["enters"]
    chunk(2, 0, 128)  # C: generator slot 4 (the third base), mid-prefill
    assert ad._alias[2] == 4 and ad._pf_open == {4} and getattr(gen._binding(kv), "spec", None) is None
    for start, end in ((128, 256), (256, 300)):
        plain([0, 1])  # (the step after a prefill: the outstanding verify's ordinary answer)
        rounds(3, [0, 1], K if thru == "1" else 0)
        assert be.kv.state[4] == ps[2][:start]  # (C's state: exactly its prefix)
        chunk(2, start, end)
    assert ad._pf_open == set() and ad.spec_stats["seeds"] == 3  # (C's last chunk seeds A, B and C together)
    if thru == "1":
        assert ad.spec_stats["fused"] == f0 + 6 and ad.spec_stats["declines"] == d0
        assert ad.spec_stats["enters"] == e0 + 2 and ad.spec_stats["thru_pf"] == 2
        assert {s for _, s in be.spec.inactive} == {4, 6}  # (C's base and the empty one: never active while idle)
    else:
        assert ad.spec_stats["fused"] == f0 and ad.spec_stats["declines"] == d0 + 6 and ad.spec_stats["thru_pf"] == 0
    plain([0, 1, 2])
    rounds(4, [0, 1, 2], K)
    for i in range(3):
        assert st[i] == want(ps[i], st[i]), (i, st[i][:12])
    assert be.kv.state[4][: len(ps[2])] == ps[2]
    # ---- a request mid-prefill on a CANDIDATE row: G 2, K 1 on 4 slots (bases 0 / 2), C lands on base 0's row 1
    ad, be, gen, kv = _partial_adapter(B, K, 2, lambda step: K)
    mb, tab = B, tab[:B].clone()
    chunk(0, 0, 100)
    chunk(1, 0, 90)
    plain([0, 1])
    rounds(2, [0, 1], K)
    chunk(2, 0, 128)
    assert ad._alias[:3] == [0, 2, 1] and ad._pf_open == {1}
    plain([0, 1])
    rounds(2, [0, 1], 0)  # (live 0 / 1 / 2: slot 1 is no base -- every proposal declines)
    assert be.kv.state[1] == ps[2][:128]
    with expect_error(ValueError, "must sit on other group bases"):
        gen.spec_enter(kv, slots=[0, 2], idle=[1])
    chunk(2, 128, 256)  # (its state intact: the continuation finds its prefix)
    for i in range(2):
        assert st[i] == want(ps[i], st[i]), (i, st[i][:12])
    assert "ttnn" not in sys.modules


def test_spec_enter_idle_needs_partial_groups():
    """Glm53Generator.spec_enter(idle=): only the partial-groups step keeps a live slot out (the fixed-G v1 step runs
    every group: an idle request's rows would be verified), only on another group base of the step, and never on the
    single-user step; spec_room(slots=) checks the speculating users only (not an idle one near the context end)"""
    backend, gen = _spec_multi_gen(1, 2, 4)
    kv = gen.allocate_kv_cache(4, SEQ)
    b = gen._binding(kv)
    for s in (0, 1, 2):
        b.slots[s].active, b.slots[s].seq_len = True, 10
    with expect_error(ValueError, "must sit on other group bases"):
        gen.spec_enter(kv, slots=[0, 2], idle=[1])  # (no partial groups, and slot 1 is base 0's candidate row)
    with expect_error(ValueError, "must be exactly the live slots"):
        gen.spec_enter(kv, slots=[0, 2])
    assert backend.spec.counters["enters"] == 0
    b.slots[2].seq_len = SEQ - 2
    assert not gen.spec_room(kv, step=0) and gen.spec_room(kv, step=0, slots=[0])
    assert not gen.spec_room(kv, step=0, slots=[0, 2])
    _, gen1 = _spec_gen(1)
    kv1 = gen1.allocate_kv_cache(B, SEQ)
    with expect_error(ValueError, "need the multi-user step's partial groups"):
        gen1.spec_enter(kv1, idle=[1])
    assert "ttnn" not in sys.modules


def test_served_mtp_fill_takes_the_next_chunk_token():
    """The MTP-cache fill of a chunked prompt (the review's F-ACC): MTP position p takes the token at p + 1, so a
    chunk's last row needs the NEXT chunk's first token. Armed with the chunk's own history only (the plugin's tokens
    stop at the chunk end) the fill skipped that row's token -- mtp_fill_inputs wrote it with token 0 into a real page
    and no later chunk rewrote it: rows 127 / 255 of a 300-token prompt in 128-token chunks. With the plugin's
    next_token_ids (model_capabilities prefill_next_token_ids) every row of an intermediate chunk is filled with its
    true next token, the final chunk stops at L - 2 (L - 1 is the seed's); a call whose history reaches past a row's
    end (an exact split's inner call, a shorter row of a multi-row step) supplies it too. mtp_fill_ids: pure"""
    assert GLM53StackForCausalLM.model_capabilities["prefill_next_token_ids"] == gvs.SPEC
    row = torch.arange(10, 20)
    assert mtp_fill_ids(row, 4, final=False, next_token=77).tolist() == [10, 11, 12, 13, 77]
    assert mtp_fill_ids(row, 4, final=False, next_token=-1).tolist() == [10, 11, 12, 13]  # (the plugin: final)
    assert mtp_fill_ids(row, 4, final=False).tolist() == [10, 11, 12, 13, 14]  # (the call's own history)
    assert mtp_fill_ids(row, 4, final=True).tolist() == [10, 11, 12, 13]  # (a device-sampled call: final rows)
    assert mtp_fill_ids(row, 10, final=False).tolist() == list(range(10, 20))  # (nothing past the end)
    assert mtp_fill_ids(row, 4, final=False, next_token=64, vocab=64).tolist() == [10, 11, 12, 13]  # (no such token)
    prompt, ends = _prompt(300, 9), [128, 256, 300]

    def fill(pass_next: bool, width=None):
        ad, backend, _gen, kv = _spec_adapter(K=3)
        row = _blocks(0, 400)
        start = 0
        for end in ends:
            last = end == len(prompt)
            kw = {"next_token_ids": torch.tensor([-1 if last else prompt[end]])} if pass_next else {}
            hist = prompt[: end if width is None or last else min(len(prompt), end + width)]
            ad.prefill_forward(_history([hist]), page_table=_table([row[: -(-end // BLOCK_SIZE)]], 1), kv_cache=kv,
                               prompt_lens=[end], start_pos=[start], empty_slots=[0],
                               sampling_params=_greedy(1) if last else None, **kw)  # fmt: skip
            start = end
        assert ad.spec_stats["seeds"] == 1
        return backend.mtp_spans

    # the plugin without prefill_next_token_ids: the chunk-end rows 127 / 255 stay unfilled (the old behavior)
    assert [s[:2] for s in fill(False)] == [(0, 127), (128, 127), (256, 43)]
    spans = fill(True)
    assert [s[:2] for s in spans] == [(0, 128), (128, 128), (256, 43)]
    assert spans[0][2] == prompt[1:129] and spans[1][2] == prompt[129:257] and spans[2][2] == prompt[257:300]
    assert fill(False, width=64) == spans  # (the history reaches past each intermediate end)
    assert "ttnn" not in sys.modules


class _MockSpecPrefixBackend(_MockPrefixBackend, _MockSpecBackend):
    """the prefix cache's device side (snapshot pool, sharded pool, page contents) + the speculative step, whose
    committed rows also land in the slot's pages (the verify writes their latents)"""

    def __init__(self, max_batch: int, K: int, good=lambda step: 0):
        _MockSpecBackend.__init__(self, max_batch, K, good)
        self.state_io = []

    def allocate_decode_io(self, kv):
        io = super().allocate_decode_io(kv)
        step = self.spec.step

        def paged_step(blocking: bool = False):
            n0 = len(self.kv.state[0])
            step(blocking)
            self._page_write(self.kv, 0, n0, self.kv.state[0][n0:])

        self.spec.step = paged_step
        return io


def test_served_spec_with_the_prefix_cache(monkeypatch):
    """GLM53_STACK_PREFIX + GLM53_STACK_VLLM_SPEC: a prefix-cache attach / snapshot never meets a speculating slot 0 --
    the generator refuses a prefill (its pool copies) and a pool restore while slot 0 speculates, and the adapter leaves
    the speculation before every prefill, so a new request's snapshot (snapshot_after) follows spec_leave; a request
    that ATTACHED a snapshot entry never speculates (the MTP cache never saw its [0, start)): no MTP fill, no seed, its
    proposals decline and it decodes plainly; a fresh request in the same generator slot speculates again"""
    monkeypatch.setattr(gvs, "PREFIX_CACHE", True)
    monkeypatch.setenv("GLM53_SPEC_ON_SHARD", "1")  # (the prefix mock's sequence-sharded pool)
    K = 3
    backend = _MockSpecPrefixBackend(B, K, good=lambda step: K)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    pc, sc = ad.prefix, backend.spec.counters
    doc = _prompt(256, 5)
    a, b = doc + _prompt(40, 50), doc + _prompt(30, 20)
    row_a = _blocks(0, 400)
    # ---- A: three engine steps (snapshots at 128 / 256), the MTP fill of every chunk, the seed
    stream = [_prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])]
    assert backend.state_io == [(0, 0, None, 0), (0, 128, None, 1), (0, 256, None, None)]
    assert [s[:2] for s in backend.mtp_spans] == [(0, 127), (128, 127), (256, len(a) - 257)]
    assert ad.spec_stats["seeds"] == 1 and ad._no_spec == set()
    table, pos = _table([row_a], B), len(a)
    ids = ad.decode_forward(torch.tensor([[stream[-1]], [0], [0], [0]]), torch.tensor([pos, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    stream.append(int(ids[0, 0]))
    pos += 1
    do = ad.propose_draft_tokens(K, *_block({0: ([stream[-1]], pos)}, K))
    assert do.num_valid.tolist() == [K, 0, 0, 0] and gen._binding(kv).spec is not None
    # ---- while slot 0 speculates the generator writes no slot state: no prefill (attach / snapshot), no pool restore
    with expect_error(RuntimeError, "prefill_forward while slot 0 speculates"):
        gen.prefill_forward(torch.tensor([[1]]), page_table=_table([_blocks(2, 64)], 1), kv_cache=kv, prompt_lens=[1],
                            empty_slots=[1], snapshot_after={0: 2})  # fmt: skip
    with expect_error(RuntimeError, "restore_slot while slot 0 speculates"):
        gen.restore_slot(kv, 0, 2)
    ids, (committed, counts) = _verify(ad, kv, K, {0: (stream[-1], pos, [int(v) for v in do.draft_token_ids[0]])},
                                       table)  # fmt: skip
    assert int(counts[0]) == K + 1 and ad.spec_stats["fused"] == 1
    new = [int(v) for v in committed[0].tolist()]
    do = ad.propose_draft_tokens(K, *_block({0: (new, pos + 1)}, K))
    stream += new
    pos += len(new)
    drafts = [int(v) for v in do.draft_token_ids[0].tolist()]
    assert do.num_valid.tolist() == [K, 0, 0, 0]
    # ---- C arrives while A speculates: its first chunk ends on the grid (a snapshot) -- the speculation is left first
    leaves = sc["leaves"]
    c = _prompt(128, 40) + _prompt(20, 3)
    ad.prefill_forward(_history([c[:128]]), page_table=_table([_blocks(2, 128)], 1), kv_cache=kv, prompt_lens=[128],
                       start_pos=[0], empty_slots=[1], sampling_params=None)  # fmt: skip
    assert sc["leaves"] == leaves + 1 and gen._binding(kv).spec is None
    assert backend.state_io[-1] == (ad._alias[1], 0, None, 2) and pc.stats["snapshots"] == 3
    ids, (committed, counts) = _verify(ad, kv, K, {0: (stream[-1], pos, drafts)}, table)  # answered by a plain decode
    assert tuple(ids.shape) == (B, 1) and ad.spec_stats["fallback"] == 1
    stream.append(int(ids[0, 0]))
    pos += 1
    do = ad.propose_draft_tokens(K, *_block({0: ([stream[-1]], pos)}, K))
    assert do.num_valid.tolist() == [0] * B  # C is live (mid-prefill): A is not alone
    assert stream == [(a[-1] + 1 + i) % VOCAB for i in range(len(stream))]
    ad.release_request(1)
    ad.release_request(0)
    # ---- B attaches A's snapshot at 256 in generator slot 0: never speculates (no MTP fill, no seed, declines)
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256
    n_spans, seeds = len(backend.mtp_spans), ad.spec_stats["seeds"]
    row_b = row_a[:4] + _blocks(1, 400)[4:]
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    assert ad._alias[2] == 0 and backend.state_io[-1] == (0, 256, 1, None) and ad._no_spec == {0}
    assert len(backend.mtp_spans) == n_spans and ad.spec_stats["seeds"] == seeds
    tb, s_b, pos_b = _table([[], [], row_b], B), [int(out[0][0, 0])], len(b)
    for _ in range(3):
        do = ad.propose_draft_tokens(K, *_block({2: ([s_b[-1]], pos_b)}, K))
        assert do.num_valid.tolist() == [0] * B
        ids = ad.decode_forward(torch.tensor([[0], [0], [s_b[-1]], [0]]), torch.tensor([-1, -1, pos_b, -1]),
                                page_table=tb, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
        s_b.append(int(ids[2, 0]))
        pos_b += 1
    assert s_b == [(b[-1] + 1 + i) % VOCAB for i in range(len(s_b))] and gen._binding(kv).spec is None
    enters = ad.spec_stats["enters"]
    ad.release_request(2)
    assert ad._no_spec == set()
    # ---- a fresh text request in generator slot 0 speculates again
    d = _prompt(100, 9)
    out = ad.prefill_forward(_history([d]), page_table=_table([_blocks(3, 400)], 1), kv_cache=kv, prompt_lens=[100],
                             start_pos=[0], empty_slots=[3], sampling_params=_greedy(1))  # fmt: skip
    assert ad._alias[3] == 0 and backend.mtp_spans[-1][:2] == (0, 99) and ad.spec_stats["seeds"] == seeds + 1
    ids = ad.decode_forward(torch.tensor([[0], [0], [0], [int(out[0][0, 0])]]), torch.tensor([-1, -1, -1, 100]),
                            page_table=_table([[], [], [], _blocks(3, 400)], B), kv_cache=kv,
                            sampling_params=_greedy(B))  # fmt: skip
    do = ad.propose_draft_tokens(K, *_block({3: ([int(ids[3, 0])], 101)}, K))
    assert do.num_valid.tolist() == [0, 0, 0, K] and ad.spec_stats["enters"] == enters + 1
    ad.release_request(3)
    assert sc.get("aborts") == 1 and "ttnn" not in sys.modules


def _mm_backend_child():
    """(runs in a child with a stub ttnn: ``_stub_child_fn``; imports what it uses) StackBackend.mtp_armed_ids per
    fill mode, and the continuation grid prepare_prefill sets (the pooled-key page with sparse_dsa)"""
    import os
    import sys
    from types import SimpleNamespace
    from unittest import mock

    import torch

    sys.modules["ttnn"] = mock.MagicMock()  # stack_model / prefill_tp import ttnn at module level; unused below
    from models.autoports.zai_org_glm_5_3_flash.tt import prefill_tp as PT
    from models.autoports.zai_org_glm_5_3_flash.tt import stack_model as SM

    # StackBackend.mtp_armed_ids: the armed fill's own (mutable) ids per mode
    be = object.__new__(SM.StackBackend)
    t0, t4, t2 = torch.arange(5), torch.arange(6), torch.arange(7)
    be.tpp, be._mtp_pf = (
        SimpleNamespace(mtp_req=dict(slots={0: dict(slot=0, ids=t0, rows=0), 4: dict(slot=4, ids=t4, rows=0)})),
        None,
    )
    assert be.mtp_armed_ids(0) is t0 and be.mtp_armed_ids(4) is t4 and be.mtp_armed_ids(2) is None  # GLM53_SPEC_MULTI
    be.mtp_armed_ids(4)[1] = 99
    assert int(be.tpp.mtp_req["slots"][4]["ids"][1]) == 99  # (a write through the returned tensor reaches the fill)
    be.tpp.mtp_req = dict(slot=0, ids=t0, rows=0)  # one armed request (trace mode)
    assert be.mtp_armed_ids(0) is t0 and be.mtp_armed_ids(1) is None
    be.tpp.mtp_req, be._mtp_pf = None, dict(slot=2, ids=t2, rows=0)  # GLM53_SPEC_MTP_PREFILL=launch (M0)
    assert be.mtp_armed_ids(2) is t2 and be.mtp_armed_ids(0) is None
    del be.tpp
    be._mtp_pf = None
    assert be.mtp_armed_ids(0) is None  # (no TP prefill, nothing armed)

    # StackBackend.prepare_prefill's continuation grid: the TP prefill's start alignment (its SDPA q tile), and the
    # pooled-key page (128) with sparse_dsa layers -- a 64-aligned start would fail TPPrefill.write_inputs
    assert PT.KPOOL * PT.POOL_PAGE == 128
    os.environ["GLM53_STACK_PREFILL"] = "tp"
    for dsa, q, want in ((True, 64, 128), (False, 64, 64), (True, 256, 256)):
        fake = mock.MagicMock(start_align=q, sio=None, layers=[])
        fake.has_dsa.return_value = dsa
        be = object.__new__(SM.StackBackend)
        be.tpp, be.counters = None, {}  # (kda_checkpoint_in_replay: a property on the env knob, off here)
        be._prep_dram = lambda stage: None
        be._compile_groups = lambda: None
        with mock.patch.object(PT, "TPPrefill", lambda backend, kv, buckets: fake):
            be.prepare_prefill(SimpleNamespace())
        assert be.continuation_align == want, (dsa, q, be.continuation_align)
    print("MM_BACKEND_OK")


def test_served_spec_image_requests_speculate():
    """an image request (the multimodal class) speculates: its MTP-cache fill is armed and the generator points the
    fill's image positions at the staged feature rows (Glm53Generator._mm_stage through mtp_armed_ids) -- MTP position
    p embeds the token at p + 1, so positions lo - 1 .. hi - 2 read the staged ids VOCAB + j, never the placeholder;
    seeded, its proposals verify. An image straddling the 128-token chunk boundary: the first chunk's last fill row
    reads the next chunk's first image row, staged behind the chunk's own rows (9 = 8 + 1), the next chunk stages its
    24 rows. A text request on the class afterwards speculates as before."""
    K = 3
    backend = _MockSpecBackend(B, K, good=lambda step: K)
    backend.mm_extra_rows = backend.prefill_chunk_tokens  # (the served build: one extra row per chunk token)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=(STOP,)), max_batch=B, max_seq_len=SEQ)
    ad = declare_multimodal_class(None)(gen, B, SEQ, spec=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    ad.mm_encoder = lambda items: [_img_rows(torch.arange(it.offset, it.offset + it.n_tokens)) for it in items]
    lo, n_img = 16, 32
    img = _mm_prompt(100, lo, lo + n_img, 9)
    table = _table([_blocks(0, 400)], B)
    out, _ = ad.prefill_forward(_history([img]), page_table=table[:1], kv_cache=kv, prompt_lens=[100], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1), **_items(lo, n_img))  # fmt: skip
    assert kv.state[0] == _ledger(img, lo, lo + n_img) and ad.mm_stats["rows_staged"] == n_img
    want = list(img[1:100])
    want[lo - 1 : lo - 1 + n_img] = [VOCAB + j for j in range(n_img)]
    assert ad._no_spec == set() and backend.mtp_spans == [(0, 99, want)] and ad.spec_stats["seeds"] == 1
    ids = ad.decode_forward(torch.tensor([[int(out[0, 0])], [0], [0], [0]]), torch.tensor([100, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    do = ad.propose_draft_tokens(K, *_block({0: ([int(ids[0, 0])], 101)}, K))
    assert do.num_valid.tolist() == [K, 0, 0, 0] and ad.spec_stats["enters"] == 1
    ad.release_request(0)
    # the image straddles the planned chunks [0, 128) / [128, 200)
    lo, n_img = 120, 32
    img = _mm_prompt(200, lo, lo + n_img, 9)
    table = _table([_blocks(1, 400)], B)
    stages, spans = len(backend.mm_stages), len(backend.mtp_spans)
    out, _ = ad.prefill_forward(_history([img]), page_table=table[:1], kv_cache=kv, prompt_lens=[200], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1), **_items(lo, n_img, fill=1.0))  # fmt: skip
    assert kv.state[0] == _ledger(img, lo, lo + n_img) and ad._no_spec == set()
    assert [int(r.shape[0]) for _, r in backend.mm_stages[stages:]] == [9, 24]
    assert [int(r[0, 0]) for _, r in backend.mm_stages[stages:]] == [lo, 128]  # (row j names its prompt position)
    a0, a1 = list(img[1:129]), list(img[129:200])
    a0[lo - 1 : 128] = [VOCAB + j for j in range(9)]  # positions 119 .. 127 read rows 120 .. 128 (128: the extra row)
    a1[: lo + n_img - 129] = [VOCAB + j for j in range(1, 24)]  # positions 128 .. 150 read rows 129 .. 151
    assert backend.mtp_spans[spans:] == [(0, 128, a0), (128, 71, a1)] and ad.spec_stats["seeds"] == 2
    ad.release_request(0)
    # the same prompt in two engine chunks [0, 150) / [150, 200) (next_token_ids): the first call holds at 128, inside
    # the image -- its last fill row reads the row at 128 (passed with the call, staged behind the chunk's), and the
    # resumed call [128, 200) fills from 128 on: the same fill ids as one call
    table = _table([_blocks(1, 400)], B)
    stages, spans = len(backend.mm_stages), len(backend.mtp_spans)
    vocab, ad.vocab_size = ad.vocab_size, IMAGE_TOKEN_ID + 1  # (the model's vocabulary holds the placeholder id: the
    # held next token, an image row, is embedded -- the mock's VOCAB would drop it in mtp_fill_ids)
    ad.prefill_forward(_history([img[:151]]), page_table=table[:1], kv_cache=kv, prompt_lens=[150], start_pos=[0],
                       empty_slots=[0], sampling_params=None, next_token_ids=torch.tensor([img[150]]),
                       **_items(lo, n_img, fill=1.0))  # fmt: skip
    out, _ = ad.prefill_forward(_history([img]), page_table=table[:1], kv_cache=kv, prompt_lens=[200], start_pos=[150],
                                empty_slots=[0], sampling_params=_greedy(1), next_token_ids=torch.tensor([-1]),
                                **_items(lo, n_img, fill=1.0))  # fmt: skip
    assert kv.state[ad._alias[0]] == _ledger(img, lo, lo + n_img) and ad._no_spec == set()
    assert [int(r.shape[0]) for _, r in backend.mm_stages[stages:]] == [9, 24]
    assert backend.mtp_spans[spans:] == [(0, 128, a0), (128, 71, a1)] and ad.mm_stats["held"] == 1
    ad.vocab_size = vocab
    ad.release_request(0)
    # a text request on the multimodal class (pixel_values=[None]): armed, seeded, speculates
    text = _prompt(100, 4)
    table = _table([_blocks(2, 400)], B)
    out, _ = ad.prefill_forward(_history([text]), page_table=table[:1], kv_cache=kv, prompt_lens=[100], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1), pixel_values=[None], image_grid_thw=[None],
                                mm_placeholder_offsets=[None], mm_placeholder_lengths=[None])  # fmt: skip
    assert ad._no_spec == set() and backend.mtp_spans[-1] == (0, 99, list(text[1:100])) and ad.spec_stats["seeds"] == 4
    ids = ad.decode_forward(torch.tensor([[int(out[0, 0])], [0], [0], [0]]), torch.tensor([100, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    do = ad.propose_draft_tokens(K, *_block({0: ([int(ids[0, 0])], 101)}, K))
    assert do.num_valid.tolist() == [K, 0, 0, 0] and ad.spec_stats["enters"] == 2
    ad.release_request(0)
    # the real backend's side (a child with a stub ttnn): StackBackend.mtp_armed_ids per fill mode, and the continuation
    # grid prepare_prefill sets (the pooled-key page with sparse_dsa)
    _stub_child_fn(_mm_backend_child, "MM_BACKEND_OK")
    assert "ttnn" not in sys.modules
    assert "ttnn" not in sys.modules and "vllm" not in sys.modules


# ------------------------------------------------- Stage 17: the deferred verify readback (supports_async_spec_decode)
class _MockSpecDeferred(_MockSpec):
    """+ SpecMTP's deferred record read: read_async copies the record at the enqueue point (no event on the CPU
    stand-in), finish_read hands it back -- the generator must go through both"""

    def read_async(self):
        self.counters["async_reads"] = self.counters.get("async_reads", 0) + 1
        return ("rec", dict(self._rec)), []

    def finish_read(self, pending) -> dict:
        assert pending[0] == "rec"
        return pending[1]


class _MockSpecAsyncBackend(_MockSpecBackend):
    def allocate_decode_io(self, kv):
        io = super().allocate_decode_io(kv)
        self.spec = _MockSpecDeferred(self, self.K, self.good)
        return io


def _drain(ad, out):
    """the plugin's async readback of one submission: read_decode_output(async_read=True) at the submission, then
    process_decode_output_host at its finalize -> host ids"""
    h, events = ad.read_decode_output(out, async_read=True)
    assert events == []
    return ad.process_decode_output_host(h, is_tokens=True)


# ------------------------------------------------------------------- GLM53_SPEC_DEVICE_MASK: the token-masked verify
class _MockSpecMaskedDeferred(_SampledVerifyPages, _MockSpecDeferred):
    pass


class _MaskedBuild:
    """GLM53_SPEC_DEVICE_MASK on a sampled spec mock backend: the step built with the decode IO has the verify head's
    own vocab mask (token_masks), the deferred record read with ``deferred`` (GLM53_STACK_VLLM_SPEC_ASYNC), and the
    build-time caps the adapter's init reads (StackBackend.spec_build_caps)"""

    deferred = False

    def allocate_decode_io(self, kv):
        io = super().allocate_decode_io(kv)
        if self.deferred:
            self.spec = _MockSpecMaskedDeferred(self, self.K, self.good)
        self.spec.token_masks = True
        return io

    def spec_build_caps(self) -> dict:
        return dict(samples=True, partial=False, token_masks=True)


class _MockSpecMaskedBackend(_MaskedBuild, _MockSpecSampledBackend):
    pass


class _MockSpecMaskedAsyncBackend(_MaskedBuild, _MockSpecSampledBackend):
    deferred = True


class _MockSpecMultiMaskedBackend(_MaskedBuild, _MockSpecMultiSampledBackend):
    pass


def _words(allowed) -> torch.Tensor:
    """one column of a packed token mask (vLLM's int32 bitmask words) allowing exactly the ids `allowed`"""
    w = torch.zeros(-(-VOCAB // 32), dtype=torch.int64)
    for t in allowed:
        w[int(t) // 32] |= 1 << (int(t) % 32)
    return (((w & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000).to(torch.int32)


def _masked_verify(ad, kv, rows: dict, table, K: int, *, W: int | None = None, walk=None, between=None):
    """one token-masked verify as the plugin drives it (SPEC_DECODE_CONTRACT.md 4j): rows = plugin row -> (committed
    token, its position, the submitted drafts, {column: allowed ids}); decode_forward(spec_mode="argmax_ids",
    defer_device_sampling=True, read_from_device=False) holds it (nothing runs), ``between(held, tok, pos, nv)`` runs
    while it is held, sample_deferred_decode(the sampling params, the mask -- None when no column is constrained -- and
    the walk's counts ``walk``, default the submitted ones) runs it -> (the verify's ids, the walk's (committed, counts)).
    A row's drafts past its count: position -1 (the plugin's padding); W: the block's width (default 1 + K)"""
    W = 1 + K if W is None else W
    tok = torch.zeros(B, W, dtype=torch.int32)
    pos = torch.full((B, W), -1, dtype=torch.int32)
    nv = torch.zeros(B, dtype=torch.int32)
    dr = torch.full((B, W - 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
    bm = torch.full((B, W, -(-VOCAB // 32)), -1, dtype=torch.int32)
    for i, (t, p, d, cols) in rows.items():
        tok[i, 0], pos[i, 0] = t, p
        for j, x in enumerate(d):
            tok[i, 1 + j], pos[i, 1 + j], dr[i, j] = x, p + 1 + j, x
        nv[i] = len(d)
        for j, allowed in cols.items():
            bm[i, j] = _words(allowed)
    held = ad.decode_forward(tok, pos, page_table=table, kv_cache=kv, enable_trace=True, read_from_device=False,
                             num_valid_drafts=nv, accepted_counts=torch.ones(B, dtype=torch.int32),
                             spec_mode="argmax_ids", reload_inputs=True, defer_device_sampling=True)  # fmt: skip
    assert ad._deferred is held
    if between is not None:
        between(held, tok, pos, nv)
    nvw = nv if walk is None else torch.as_tensor(walk, dtype=torch.int32)
    vo = ad.sample_deferred_decode(held, sampling_params=_greedy(B), num_valid_drafts=nvw,
                                   grammar_bitmask=bm if any(c for *_r, c in rows.values()) else None)  # fmt: skip
    assert ad._deferred is None and vo.spec_mode == "argmax_ids"
    ids = vo.argmax_ids
    if isinstance(ids, gvs.SpecReadback):  # (GLM53_STACK_VLLM_SPEC_ASYNC: the unread verify, as an immediate one's)
        ids = _drain(ad, ids)
    return ids, accept_greedy_walk(ids, dr[:, : int(ids.shape[1]) - 1], nvw)


def _masked_start(ad, kv, K: int, Kp: int | None = None):
    """a lone greedy request prefilled, one ordinary decode, the bootstrap's proposal -> (prompt, table, stream, the
    next input's position, the K drafts)"""
    prompt, table = _prompt(100, 7), _table([_blocks(0, 400)], B)
    out, _ = ad.prefill_forward(_history([prompt]), page_table=table, kv_cache=kv, prompt_lens=[100], start_pos=[0],
                                empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    stream = [int(out[0, 0])]
    ids = ad.decode_forward(torch.tensor([[stream[-1]], [0], [0], [0]]), torch.tensor([100, -1, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    stream.append(int(ids[0, 0]))
    Kp = K if Kp is None else Kp
    do = ad.propose_draft_tokens(Kp, *_block({0: ([stream[-1]], 101)}, Kp))
    assert do.num_valid.tolist() == [K, 0, 0, 0]
    return prompt, table, stream, 101, [int(v) for v in do.draft_token_ids[0, :K].tolist()]


def _served_masked_lone(monkeypatch):
    """GLM53_SPEC_DEVICE_MASK on the lone-user served path (vllm-tt-plugin #380, SPEC_DECODE_CONTRACT.md 4j; the mock's
    pick at a constrained column: its model token if allowed, else the lowest allowed id). The held verify runs nothing
    and refuses another decode / verify / prefill; sampled, it runs ONE device step with each constrained column on
    verify row j (the head's mask set ahead, cleared behind), the walk accepts what the device accepted:
      A  column 0 allows its draft, column 1 a token other than draft 2 -> the step commits [d1, x];
      B  the plugin walks the row with no draft (num_valid_drafts 0 at sampling) and column 0 forbids draft 1 -> still
         the fused step (the device's walk stops at 0 too), a column past the walk that allows nothing is never read;
      C  walked with no draft but column 0 allows draft 1 -> the ordinary decode of column 0 under its mask (the decode
         head's), the speculation left; the next proposal re-enters;
      D  the scheduler cut the drafts to 1 at the grammar (columns 2.. padding) and column 1 forbids draft 2 -> fused;
      E  no column constrained (grammar_bitmask None) -> the plain fused step, no mask written.
    Every stream token is the model's next token except the forced ones; the slot ledger holds exactly the committed
    stream. Then: the init / hold refusals, the latching ones (each on its own adapter), the async readback and a
    GLM53_SPEC_STEPS_PER_CALL = 3 launch: its masked verify is one device step (no chain), fused_sample chains after"""
    monkeypatch.setenv("GLM53_SPEC_STEPS_PER_CALL", "1")
    sampled0, K = gvs.SPEC_SAMPLED, 3
    ad0, *_ = _spec_adapter(K)  # (no GLM53_SPEC_DEVICE_MASK)
    tz, pz = torch.zeros(B, 1 + K, dtype=torch.int32), torch.full((B, 1 + K), -1, dtype=torch.int32)
    with expect_error(RuntimeError, "declares no supports_spec_device_mask"):
        ad0.decode_forward(tz, pz, num_valid_drafts=torch.zeros(B, dtype=torch.int32), spec_mode="argmax_ids",
                           defer_device_sampling=True, read_from_device=False)  # fmt: skip
    with expect_error(RuntimeError, "needs the sampled verify"):  # (GLM53_SPEC_SAMPLED off)
        _spec_adapter(K, backend_cls=_MockSpecMaskedBackend, spec_device_mask=True)
    monkeypatch.setattr(gvs, "SPEC_SAMPLED", True)
    be = _MockSpecSampledBackend(B, K)
    be.spec_build_caps = lambda: dict(samples=True, partial=False, token_masks=False)
    with expect_error(RuntimeError, "carries no vocab mask"):  # (a verify head built without it)
        GLM53StackForCausalLM(Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B,
                                             max_seq_len=SEQ), B, SEQ, spec=True, spec_device_mask=True)  # fmt: skip
    be.spec_build_caps = lambda: dict(samples=True, partial=False, token_masks=True)  # (declared, then built without)
    ad1 = GLM53StackForCausalLM(Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B,
                                               max_seq_len=SEQ), B, SEQ, spec=True, spec_device_mask=True)  # fmt: skip
    with expect_error(RuntimeError, "no masked verify head"):
        ad1.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)

    ad, backend, gen, kv = _spec_adapter(K, backend_cls=_MockSpecMaskedBackend, spec_device_mask=True)
    sp, b = backend.spec, gen._binding(kv)
    assert ad.spec_device_mask and gen.spec_token_masks() and sp.samples
    prompt, table, stream, pos, d = _masked_start(ad, kv, K)

    def step(cols, *, drafts=None, walk=None, between=None):
        """one masked verify of the lone row -> (its ids, the committed tokens, the block for the next proposal)"""
        nonlocal pos
        ids, (committed, counts) = _masked_verify(ad, kv, {0: (stream[-1], pos, d if drafts is None else drafts, cols)},
                                                  table, K, walk=walk, between=between)  # fmt: skip
        new = [int(v) for v in committed[0, : int(counts[0])].tolist()]
        blk = _block({0: (new, pos + 1)}, K)  # (the first committed token sits after the verified one)
        stream.extend(new)
        pos += len(new)
        return ids, new, blk

    def held_refusals(held, tok, pos_, nv):
        s0 = sp.counters["steps"]
        with expect_error(RuntimeError, "pending"):
            ad.decode_forward(tok, pos_, page_table=table, kv_cache=kv, sampling_params=_greedy(B), num_valid_drafts=nv,
                              spec_mode="argmax_ids")  # fmt: skip
        with expect_error(RuntimeError, "second deferred"):
            ad.decode_forward(tok, pos_, page_table=table, kv_cache=kv, num_valid_drafts=nv, spec_mode="argmax_ids",
                              defer_device_sampling=True, read_from_device=False)  # fmt: skip
        with expect_error(RuntimeError, "pending"):
            ad.prefill_forward(_history([_prompt(10, 3)]), page_table=_table([_blocks(1, 10)], 1), kv_cache=kv,
                               prompt_lens=[10], start_pos=[0], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
        with expect_error(ValueError, "not the pending"):  # (a stale payload: the held one stays, nothing latches)
            ad.sample_deferred_decode(object(), sampling_params=_greedy(B))
        with expect_error(RuntimeError, "propose_draft_tokens while a deferred decode is pending"):
            ad.propose_draft_tokens(K, *_block({0: ([int(tok[0, 0])], int(pos_[0, 0]))}, K))
        with expect_error(RuntimeError, "release_request while a deferred decode is pending"):
            ad.release_request(0)
        assert gen.live_slots(kv) == [0] and getattr(b, "spec", None) is not None  # (refused: nothing released / left)
        assert sp.counters["steps"] == s0 and ad._deferred is held and not ad._device_grammar_failed

    # refusals at the hold: nothing held, nothing latched
    kw = dict(page_table=table, kv_cache=kv, num_valid_drafts=torch.zeros(B, dtype=torch.int32),
              read_from_device=False, defer_device_sampling=True)  # fmt: skip
    with expect_error(ValueError, "argmax_ids verify"):
        ad.decode_forward(tz, pz, spec_mode="fused_sample", **kw)
    with expect_error(ValueError, "reloads its inputs"):
        ad.decode_forward(tz, pz, spec_mode="argmax_ids", reload_inputs=False, **kw)
    with expect_error(ValueError, "at sample_deferred_decode"):
        ad.decode_forward(tz, pz, spec_mode="argmax_ids", sampling_params=_greedy(B), **kw)
    assert ad._deferred is None and not ad._device_grammar_failed
    steps0, f0 = sp.counters["steps"], ad.spec_stats["fused"]
    # A: draft 1 accepted under its mask, column 1 forced off draft 2
    x = (d[1] + 9) % VOCAB
    ids, new, blk = step({0: [d[0]], 1: [x]}, between=held_refusals)
    assert ids[0].tolist() == [d[0], x, d[2], (d[2] + 1) % VOCAB] and new == [d[0], x] and ad._spec_n == 1
    assert sp.vmask_calls == [("set", [0, 1]), ("clear",)] and sp.vmask == {}
    assert sp.counters["steps"] == steps0 + 1 and ad.spec_stats["fused"] == f0 + 1 and ad.spec_stats["masked"] == 1
    d = [int(v) for v in ad.propose_draft_tokens(K, *blk).draft_token_ids[0].tolist()]
    assert d == [(x + 1 + j) % VOCAB for j in range(K)]  # (the device's drafts after the forced token)
    # B: walked with no draft, column 0 forbids draft 1 (column 2 allows nothing: past the walk, never read)
    y = (stream[-1] + 20) % VOCAB
    ids, new, blk = step({0: [y], 2: []}, walk=[0, 0, 0, 0])
    assert new == [y] and ad._spec_n == 0 and ad.spec_stats["fallback"] == 0 and ad.spec_stats["masked"] == 2
    assert sp.vmask_calls[2:] == [("set", [0]), ("clear",)]
    d = [int(v) for v in ad.propose_draft_tokens(K, *blk).draft_token_ids[0].tolist()]
    # C: walked with no draft, column 0 allows draft 1 -> the ordinary decode of column 0, masked on the decode head
    m0 = len(backend.mask_calls)
    ids, new, blk = step({0: [d[0], (d[0] + 30) % VOCAB]}, walk=[0, 0, 0, 0])
    assert tuple(ids.shape) == (B, 1) and new == [d[0]] and getattr(b, "spec", None) is None
    assert backend.mask_calls[m0:] == [("set", [0]), ("clear",)] and len(sp.vmask_calls) == 4
    assert ad.spec_stats["fallback"] == 1 and ad.spec_stats["masked_fallback"] == 1
    do = ad.propose_draft_tokens(K, *blk)  # (re-entered: the bootstrap's drafts)
    d = [int(v) for v in do.draft_token_ids[0].tolist()]
    assert do.num_valid.tolist() == [K, 0, 0, 0] and ad.spec_stats["enters"] == 2
    # D: the scheduler cut the drafts to 1 at the grammar, column 1 forbids draft 2 -> fused
    z = (d[1] + 3) % VOCAB
    ids, new, blk = step({1: [z]}, drafts=d[:1])
    assert new == [d[0], z] and ad._spec_n == 1 and ad.spec_stats["masked"] == 3 and ad.spec_stats["fallback"] == 1
    assert sp.vmask_calls[4:] == [("set", [1]), ("clear",)]
    d = [int(v) for v in ad.propose_draft_tokens(K, *blk).draft_token_ids[0].tolist()]
    # E: no column constrained -> the plain fused step, all K accepted (the mock's drafts are right), no mask written
    ids, new, blk = step({})
    assert new == d + [(d[-1] + 1) % VOCAB] and len(sp.vmask_calls) == 6 and ad.spec_stats["masked"] == 3
    assert gen.counters["spec_masked_steps"] == 3
    assert kv.state[0] == prompt + stream[:-1]  # the slot consumed exactly the committed stream
    forced = {x, y, z}
    assert all(t == (u + 1) % VOCAB or t in forced for u, t in zip(stream, stream[1:]))

    # refusals at the sampling: each latches its adapter (no further decode or prefill)
    def latched(cols, walk=None, **sample_kw):
        a, be2, g2, kv2 = _spec_adapter(K, backend_cls=_MockSpecMaskedBackend, spec_device_mask=True)
        _p, t2, st2, p2, d2 = _masked_start(a, kv2, K)
        tok2, pos2 = torch.zeros(B, 1 + K, dtype=torch.int32), torch.full((B, 1 + K), -1, dtype=torch.int32)
        tok2[0] = torch.tensor([st2[-1]] + d2, dtype=torch.int32)
        pos2[0] = torch.arange(p2, p2 + 1 + K)
        nv2 = torch.tensor([K, 0, 0, 0], dtype=torch.int32)
        held = a.decode_forward(tok2, pos2, page_table=t2, kv_cache=kv2, num_valid_drafts=nv2, spec_mode="argmax_ids",
                                read_from_device=False, defer_device_sampling=True)  # fmt: skip
        bm = torch.full((B, 1 + K, -(-VOCAB // 32)), -1, dtype=torch.int32)
        for j, allowed in cols.items():
            bm[0, j] = _words(allowed)
        kw2 = dict(sampling_params=_greedy(B), grammar_bitmask=bm, num_valid_drafts=nv2 if walk is None else walk)
        kw2.update(sample_kw)
        s0 = be2.spec.counters["steps"]
        a.sample_deferred_decode(held, **kw2)  # (raises)
        return a, be2, s0

    for cols, walk, extra, err in (
        ({1: []}, None, {}, r"allows no token at \(row, column\) \[\[0, 1\]\]"),
        ({}, torch.tensor([K + 1, 0, 0, 0]), {}, "num_valid_drafts"),
        ({}, None, dict(grammar_bitmask=torch.zeros(B, 1 + K, 3, dtype=torch.int32)), r"int32 \[4, 4, 2\]"),
        ({}, None, dict(grammar_bitmask=torch.zeros(B, 1 + K, 2, dtype=torch.int64)), "int32"),
        ({}, None, dict(sampling_params=None), "needs sampling_params"),
    ):
        box = {}
        with expect_error(ValueError, err):
            box["r"] = latched(cols, walk, **extra)
        assert "r" not in box
    # (the adapter of the last refusal) -- rebuilt to look at it: the refusal ran nothing and every later call fails
    a, be2, g2, kv2 = _spec_adapter(K, backend_cls=_MockSpecMaskedBackend, spec_device_mask=True)
    _p, t2, st2, p2, d2 = _masked_start(a, kv2, K)
    s0 = be2.spec.counters["steps"]
    with expect_error(ValueError, "allows no token"):
        _masked_verify(a, kv2, {0: (st2[-1], p2, d2, {0: []})}, t2, K)
    assert be2.spec.counters["steps"] == s0 and a._device_grammar_failed and a._deferred is None
    with expect_error(RuntimeError, "failed earlier"):
        a.decode_forward(torch.tensor([[st2[-1]], [0], [0], [0]]), torch.tensor([p2, -1, -1, -1]), page_table=t2,
                         kv_cache=kv2, sampling_params=_greedy(B))  # fmt: skip
    with expect_error(RuntimeError, "failed earlier"):
        a.prefill_forward(_history([_prompt(10, 3)]), page_table=_table([_blocks(1, 10)], 1), kv_cache=kv2,
                          prompt_lens=[10], start_pos=[0], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip

    # GLM53_STACK_VLLM_SPEC_ASYNC: the sampled verify is unread (a SpecReadback), drained as an immediate one's
    backend = _MockSpecMaskedAsyncBackend(B, K, lambda step: 3)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True, spec_async=True, spec_device_mask=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    _p, table, stream, pos, d = _masked_start(ad, kv, K)
    x = (d[0] + 7) % VOCAB
    ids, (committed, counts) = _masked_verify(ad, kv, {0: (stream[-1], pos, d, {0: [x]})}, table, K)
    assert ids[0, 0] == x and int(counts[0]) == 1 and ad.spec_stats["deferred"] == 1
    assert backend.spec.counters["async_reads"] == 1 and backend.spec.vmask_calls == [("set", [0]), ("clear",)]

    # GLM53_SPEC_STEPS_PER_CALL = 3 (effective_k 11): the masked argmax_ids verify is one device step (no chain), the
    # unmasked fused_sample verifies chain as before
    monkeypatch.setenv("GLM53_SPEC_STEPS_PER_CALL", "3")
    Kp = gvs.spec_plugin_k(K, 3)
    ad, backend, gen, kv = _spec_adapter(K, backend_cls=_MockSpecMaskedBackend, spec_device_mask=True)
    _p, table, stream, pos, d = _masked_start(ad, kv, K, Kp)
    s0, c0 = backend.spec.counters["steps"], gen.counters.get("spec_chains", 0)
    x = (d[1] + 9) % VOCAB
    ids, (committed, counts) = _masked_verify(ad, kv, {0: (stream[-1], pos, d, {0: [d[0]], 1: [x]})}, table, K,
                                              W=1 + Kp)  # fmt: skip
    assert tuple(ids.shape) == (B, 1 + Kp) and committed[0, :2].tolist() == [d[0], x] and int(counts[0]) == 2
    assert backend.spec.counters["steps"] == s0 + 1 and gen.counters.get("spec_chains", 0) == c0
    do = ad.propose_draft_tokens(Kp, *_block({0: ([d[0], x], pos + 1)}, Kp))
    stream += [d[0], x]
    pos += 2
    d = [int(v) for v in do.draft_token_ids[0, :K].tolist()]
    acc, counts = _fused_verify(ad, kv, Kp, {0: (stream[-1], pos, d)}, _table([_blocks(0, 400)], B))
    assert backend.spec.counters["steps"] == s0 + 4 and gen.counters["spec_chains"] == c0 + 1
    monkeypatch.setenv("GLM53_SPEC_STEPS_PER_CALL", "1")
    monkeypatch.setattr(gvs, "SPEC_SAMPLED", sampled0)  # (the flows after this one: greedy verify heads)


def _served_masked_multi(monkeypatch):
    """GLM53_SPEC_DEVICE_MASK with GLM53_SPEC_MULTI (G 2, K 1: bases 0 / 2): plugin row i's column j lands on verify
    row u (K + 1) + j of its user u -- user A's column 1 (row 1) and user B's column 0 (row 2) forced; A accepts its
    draft and commits the forced bonus, B rejects its draft at the forced column; an unmasked verify after it. Then the
    walk cut on one user (the lone user's B and C): A walked with no draft while B walks its K --
      a  A's column 0 forbids its draft -> still the fused step (A's device walk stops at 0), only A's row masked;
      b  A's column 0 allows its draft -> the ordinary decode of column 0, both live rows under their column-0 masks on
         the decode head (generator slots 0 and 2); the next proposal re-enters both users"""
    sampled0 = gvs.SPEC_SAMPLED
    monkeypatch.setattr(gvs, "SPEC_SAMPLED", True)
    K, G = 1, 2
    backend = _MockSpecMultiMaskedBackend(B, K, G, lambda step: K)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True, spec_device_mask=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.spec_multi_capable and gen.spec_slots() == (0, 2) and gen.spec_token_masks()
    pa, pb = _prompt(100, 7), _prompt(90, 20)
    table = _table([_blocks(0, 400), _blocks(1, 400)], B)
    sa, sb = [], []
    for i, (p, s_) in enumerate(((pa, sa), (pb, sb))):
        out, _ = ad.prefill_forward(_history([p]), page_table=table[i : i + 1], kv_cache=kv, prompt_lens=[len(p)],
                                    start_pos=[0], empty_slots=[i], sampling_params=_greedy(1))  # fmt: skip
        s_.append(int(out[0, 0]))
    ids = ad.decode_forward(torch.tensor([[sa[-1]], [sb[-1]], [0], [0]]), torch.tensor([100, 90, -1, -1]),
                            page_table=table, kv_cache=kv, sampling_params=_greedy(B))  # fmt: skip
    sa.append(int(ids[0, 0]))
    sb.append(int(ids[1, 0]))
    pa_, pb_ = 101, 91
    do = ad.propose_draft_tokens(K, *_block({0: ([sa[-1]], pa_), 1: ([sb[-1]], pb_)}, K))
    da, db = ([int(v) for v in do.draft_token_ids[i].tolist()] for i in (0, 1))
    xa, xb = (da[0] + 11) % VOCAB, (db[0] + 13) % VOCAB
    ids, (committed, counts) = _masked_verify(ad, kv, {0: (sa[-1], pa_, da, {1: [xa]}), 1: (sb[-1], pb_, db, {0: [xb]})},
                                              table, K)  # fmt: skip
    assert backend.spec.vmask_calls == [("set", [1, 2]), ("clear",)] and ad.spec_stats["masked"] == 1
    na, nb = ([int(v) for v in committed[i, : int(counts[i])].tolist()] for i in (0, 1))
    assert na == [da[0], xa] and nb == [xb] and ad._spec_n == {0: 1, 2: 0}
    do = ad.propose_draft_tokens(K, *_block({0: (na, pa_ + 1), 1: (nb, pb_ + 1)}, K))
    sa += na
    sb += nb
    pa_, pb_ = pa_ + len(na), pb_ + len(nb)
    da, db = ([int(v) for v in do.draft_token_ids[i].tolist()] for i in (0, 1))
    ids, (committed, counts) = _verify(ad, kv, K, {0: (sa[-1], pa_, da), 1: (sb[-1], pb_, db)}, table)
    assert counts[:2].tolist() == [K + 1, K + 1] and len(backend.spec.vmask_calls) == 2  # (unmasked: nothing written)

    def commit(committed, counts):
        """both users' committed tokens into their streams -> the next proposal's drafts (A's, B's)"""
        nonlocal pa_, pb_
        na, nb = ([int(v) for v in committed[i, : int(counts[i])].tolist()] for i in (0, 1))
        do = ad.propose_draft_tokens(K, *_block({0: (na, pa_ + 1), 1: (nb, pb_ + 1)}, K))
        assert do.num_valid.tolist() == [K, K, 0, 0]
        sa.extend(na)
        sb.extend(nb)
        pa_, pb_ = pa_ + len(na), pb_ + len(nb)
        return ([int(v) for v in do.draft_token_ids[i].tolist()] for i in (0, 1))

    da, db = commit(committed, counts)
    # a: A walked with no draft and its column 0 forbids its draft, B walks its K -> fused
    f0, fb0, xa = ad.spec_stats["fused"], ad.spec_stats["fallback"], (da[0] + 17) % VOCAB
    ids, (committed, counts) = _masked_verify(ad, kv, {0: (sa[-1], pa_, da, {0: [xa]}), 1: (sb[-1], pb_, db, {})},
                                              table, K, walk=[0, K, 0, 0])  # fmt: skip
    assert ad.spec_stats["fused"] == f0 + 1 and ad.spec_stats["fallback"] == fb0 and ad.spec_stats["masked"] == 2
    assert backend.spec.vmask_calls[2:] == [("set", [0]), ("clear",)] and ad._spec_n == {0: 0, 2: K}
    assert counts[:2].tolist() == [1, K + 1] and int(committed[0, 0]) == xa and int(committed[1, 0]) == db[0]
    da, db = commit(committed, counts)
    # b: A walked with no draft and its column 0 allows its draft -> the ordinary decode of column 0, both rows masked
    yb, m0 = (db[0] + 21) % VOCAB, len(backend.mask_calls)
    ids, (committed, counts) = _masked_verify(ad, kv, {0: (sa[-1], pa_, da, {0: [da[0], (da[0] + 30) % VOCAB]}),
                                                       1: (sb[-1], pb_, db, {0: [yb]})}, table, K, walk=[0, K, 0, 0])  # fmt: skip
    assert tuple(ids.shape) == (B, 1) and ids[:2, 0].tolist() == [da[0], yb]
    assert backend.mask_calls[m0:] == [("set", [0, 2]), ("clear",)] and len(backend.spec.vmask_calls) == 4
    assert ad.spec_stats["fallback"] == fb0 + 1 and ad.spec_stats["masked_fallback"] == 1
    assert getattr(gen._binding(kv), "spec", None) is None and ad.spec_stats["enters"] == 1
    commit(committed, counts)  # (the proposal re-enters both users: K drafts each)
    assert ad.spec_stats["enters"] == 2
    assert kv.state[0] == pa + sa[:-1] and kv.state[2] == pb + sb[:-1]  # (each slot consumed its committed stream)
    monkeypatch.setattr(gvs, "SPEC_SAMPLED", sampled0)


def test_spec_async_capability_knob():
    """supports_async_spec_decode = GLM53_STACK_VLLM_SPEC_ASYNC=1 on a speculating launch that declares the ordinary
    async decode (the resident-input chain); off by default"""
    on = {"GLM53_STACK_VLLM_SPEC": "1", "GLM53_SPEC_K": "3", "GLM53_STACK_VLLM_SPEC_ASYNC": "1"}
    assert gvs.spec_async_enabled(on, async_decode=True)
    assert not gvs.spec_async_enabled(on, async_decode=False)
    assert not gvs.spec_async_enabled(dict(on, GLM53_STACK_VLLM_SPEC_ASYNC="0"), async_decode=True)
    assert not gvs.spec_async_enabled(dict(on, GLM53_STACK_VLLM_SPEC="0"), async_decode=True)
    assert GLM53StackForCausalLM.model_capabilities["supports_async_spec_decode"] is gvs.SPEC_ASYNC is False


def test_served_spec_async_readback():
    """SPEC_DECODE_CONTRACT.md 4c with the deferred readback: the plugin's async verify (read_from_device=False)
    returns a SpecReadback -- the step ran, slot 0's bookkeeping waits -- read_decode_output(async_read=True) hands it
    back with its events and process_decode_output_host completes it into the [B, 1+K] argmax ids before the walk; the
    committed stream equals plain greedy. Ordinary decodes overlap as in a non-speculating launch: a proposal at the
    drain of a step whose successor is already in flight declines (the block's position is behind the slot's), the
    next drain's enters. An entry point that reads slot state completes an outstanding verify itself."""
    K = 3
    backend = _MockSpecAsyncBackend(B, K, good=lambda step: (step % K) + 1)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ, spec=True, spec_async=True)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    prompt, table = _prompt(100, 7), _table([_blocks(0, 400)], B)
    out, _ = ad.prefill_forward(_history([prompt]), page_table=table[:1], kv_cache=kv, prompt_lens=[100],
                                start_pos=[0], empty_slots=[0], sampling_params=_greedy(1))  # fmt: skip
    stream, pos = [int(out[0, 0])], 100
    e0 = backend.spec.counters["enters"]
    assert ad.spec_stats["seeds"] == 1 == e0  # (the MTP seed: enter + leave right after the prefill)
    # ---- two ordinary decodes in flight (a reload step, then a resident chain step submitted before its drain)
    kw = dict(page_table=table, kv_cache=kv, enable_trace=True, sampling_params=_greedy(B), read_from_device=False)
    h1 = ad.decode_forward(torch.tensor([[stream[-1]], [0], [0], [0]]), torch.tensor([pos, -1, -1, -1]), **kw)
    p1 = ad.read_decode_output(h1, async_read=True)
    h2 = ad.decode_forward(torch.zeros(B, 1, dtype=torch.int32), torch.full((B,), -1), reload_inputs=False,
                           reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False,
                           **kw)  # fmt: skip
    p2 = ad.read_decode_output(h2, async_read=True)
    stream.append(int(ad.process_decode_output_host(p1[0], is_tokens=True)[0, 0]))
    do = ad.propose_draft_tokens(K, *_block({0: ([stream[-1]], pos + 1)}, K))  # step 1's drain: step 2 in flight
    assert do.num_valid.tolist() == [0] * B and backend.spec.counters["enters"] == e0
    stream.append(int(ad.process_decode_output_host(p2[0], is_tokens=True)[0, 0]))
    pos += 2
    do = ad.propose_draft_tokens(K, *_block({0: ([stream[-1]], pos)}, K))  # step 2's drain: nothing in flight
    assert do.num_valid.tolist() == [K, 0, 0, 0] and backend.spec.counters["enters"] == e0 + 1
    # ---- deferred verifies
    b = gen._binding(kv)
    for i in range(5):
        drafts = [int(v) for v in do.draft_token_ids[0].tolist()]
        tok = torch.zeros(B, 1 + K, dtype=torch.int32)
        p = torch.full((B, 1 + K), -1, dtype=torch.int32)
        tok[0] = torch.tensor([stream[-1]] + drafts, dtype=torch.int32)
        p[0] = torch.arange(pos, pos + 1 + K)
        nv = torch.tensor([K, 0, 0, 0], dtype=torch.int32)
        vo = ad.decode_forward(tok, p, num_valid_drafts=nv, accepted_counts=torch.ones(B, dtype=torch.int32),
                               spec_mode="argmax_ids", reload_inputs=True, **kw)  # fmt: skip
        rb = vo.argmax_ids
        assert isinstance(rb, gvs.SpecReadback) and ad._spec_pending is rb and rb.ids is None
        assert int(b.slots[0].seq_len) == pos and b.spec_pending is rb.handle  # bookkeeping deferred
        if i == 2:  # a caller that never completes it: the next entry point does (here the proposal)
            ids = None
        else:
            ids = _drain(ad, rb)
            assert tuple(ids.shape) == (B, 1 + K) and ids is rb.ids and ad._spec_pending is None
        nvd = torch.tensor([K, 0, 0, 0])
        if ids is None:
            n_acc = None
        else:
            committed, counts = accept_greedy_walk(ids, tok[:, 1:].clone(), nvd)
            n_acc = int(counts[0])
            new = [int(v) for v in committed[0, :n_acc].tolist()]
        if ids is None:  # (what the walk would have committed: the device's record)
            rec = backend.spec.read()
            new = [int(v) for v in rec["committed"]]
        do = ad.propose_draft_tokens(K, *_block({0: (new, pos + 1)}, K))
        assert do.num_valid.tolist() == [K, 0, 0, 0] and ad._spec_pending is None and b.spec_pending is None
        assert n_acc is None or n_acc == len(new) == ad._spec_n + 1
        stream += new
        pos += len(new)
        assert int(b.slots[0].seq_len) == pos
    assert ad.spec_stats["fused"] == ad.spec_stats["deferred"] == 5 and backend.spec.counters["async_reads"] == 5
    assert stream == [(prompt[-1] + 1 + i) % VOCAB for i in range(len(stream))]  # = plain greedy
    # ---- released with a verify outstanding: completed, then aborted
    drafts = [int(v) for v in do.draft_token_ids[0].tolist()]
    tok = torch.zeros(B, 1 + K, dtype=torch.int32)
    tok[0] = torch.tensor([stream[-1]] + drafts, dtype=torch.int32)
    p = torch.full((B, 1 + K), -1, dtype=torch.int32)
    p[0] = torch.arange(pos, pos + 1 + K)
    vo = ad.decode_forward(tok, p, num_valid_drafts=torch.tensor([K, 0, 0, 0]), spec_mode="argmax_ids",
                           accepted_counts=torch.ones(B, dtype=torch.int32), reload_inputs=True, **kw)  # fmt: skip
    assert isinstance(vo.argmax_ids, gvs.SpecReadback)
    ad.release_request(0)
    assert vo.argmax_ids.ids is not None and backend.spec.counters.get("aborts") == 1 and b.spec_pending is None
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- GLM53_STACK_BUILD_B: a build wider than max_num_seqs
def test_stack_build_b_knob_warmup_and_spec_plan(monkeypatch):
    """GLM53_STACK_BUILD_B: the device build (backend, generator slots, KV cache, prefix pool) 16 rows wide while vLLM
    schedules at most max_num_seqs 8 rows -- the knob (default max_num_seqs; refused below it, past the decode slots or
    not an integer, before any device work), the warm-up accepting the plugin's max_batch_size 8 <= 16 and declaring the
    8-row decode width the plugin pads to, plugin slots < 8 (prefill, decode rows, an 8-wide slot_remap, release), and
    the spec plan: 8 live users x 1 draft on the 16 rows (refused on the default 8-row build); without the knob nothing
    changes (max_num_seqs = the build width)"""
    NB, N = 16, 8
    assert gvs.stack_build_b(N, {}) == N and gvs.stack_build_b(N, {"GLM53_STACK_BUILD_B": "16"}) == NB
    assert (
        gvs.stack_build_b(N, {"GLM53_STACK_BUILD_B": " "}) == N
        and gvs.stack_build_b(N, {"GLM53_STACK_BUILD_B": "8"}) == N
    )
    with expect_error(ValueError, "GLM53_STACK_BUILD_B=4 < max_num_seqs 8"):
        gvs.stack_build_b(N, {"GLM53_STACK_BUILD_B": "4"})
    with expect_error(ValueError, "GLM53_STACK_BUILD_B=33 > 32"):
        gvs.stack_build_b(N, {"GLM53_STACK_BUILD_B": "33"})
    with expect_error(ValueError, "an integer"):
        gvs.stack_build_b(N, {"GLM53_STACK_BUILD_B": "wide"})
    monkeypatch.setenv("GLM53_STACK_BUILD_B", "4")
    with expect_error(ValueError, "< max_num_seqs 8"):  # (before the mesh or any stack module is touched)
        GLM53StackForCausalLM.initialize_vllm_model(None, None, N, SEQ)
    monkeypatch.delenv("GLM53_STACK_BUILD_B")
    with expect_error(ValueError, "max_num_seqs 17 outside"):
        GLM53StackForCausalLM(Glm53Generator(_MockStackBackend(NB), tokenizer=None, max_batch=NB, max_seq_len=SEQ),
                              NB, SEQ, max_num_seqs=17)  # fmt: skip
    # ---- the default: max_num_seqs = the build width, the declared decode width the build's
    ad0, *_ = _adapter()
    assert ad0.max_batch == ad0.max_num_seqs == B and ad0.tt_supported_decode_batch_sizes == (B,)
    # ---- the 16-row build under max_num_seqs 8 (vLLM's block budget for 8 users)
    backend = _MockStackBackend(NB)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=NB, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, NB, SEQ, max_num_seqs=N)
    assert ad.max_batch == NB and ad.max_num_seqs == N
    kv = ad.allocate_kv_cache((N * BPS + N, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    assert ad._alias == list(range(NB)) and gen._binding(kv).max_batch == NB
    for trace in (False, True):  # model_runner.py:4770-4799: the plugin's max_batch_size is its max_num_seqs
        ad.warmup_model_prefill(kv_cache=kv, enable_trace=trace, can_sample_on_device=True)
        ad.warmup_model_decode(kv_cache=kv, enable_trace=trace, max_batch_size=N, num_blocks=BPS,
                               can_sample_on_device=True)  # fmt: skip
    assert ad.tt_supported_decode_batch_sizes == (N,)  # the plugin pads every decode to its 8 rows
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=NB)  # (<= the build: accepted)
    with expect_error(ValueError, "max_batch_size 17 outside"):
        ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=NB + 1)
    assert ad.tt_supported_decode_batch_sizes == (N,)
    # plugin slots 0..7: a request in plugin slot 7, decoded in an 8-row step; slot 8 does not exist for the plugin
    p = _prompt(70, 3)
    row = [1 + j for j in range(-(-200 // BLOCK_SIZE))]
    tab = torch.zeros(N, BPS, dtype=torch.int32)
    tab[7, : len(row)] = torch.tensor(row, dtype=torch.int32)
    out, _ = ad.prefill_forward(_history([p]), page_table=tab[7:8], kv_cache=kv, prompt_lens=[70], start_pos=[0],
                                empty_slots=[7], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[7]
    assert g == 0 and kv.state[g] == p and int(out[0, 0]) == (p[-1] + 1) % VOCAB
    with expect_error(ValueError, r"empty_slots \[8\] outside \[0, 8\)"):
        ad.prefill_forward(_history([p]), page_table=tab[7:8], kv_cache=kv, prompt_lens=[70], start_pos=[0],
                           empty_slots=[8], sampling_params=_greedy(1))  # fmt: skip
    tok, pos = torch.zeros(N, 1, dtype=torch.int32), torch.full((N,), -1, dtype=torch.int32)
    tok[0, 0], pos[0] = int(out[0, 0]), 70
    tab2 = torch.zeros(N, BPS, dtype=torch.int32)
    tab2[0] = tab[7]
    remap = torch.tensor([7, 1, 2, 3, 4, 5, 6, 0], dtype=torch.int32)  # the plugin condenses its row to row 0
    ids = ad.decode_forward(tok, pos, page_table=tab2, kv_cache=kv, sampling_params=_greedy(N), slot_remap=remap,
                            reload_sampling_params=True, reset_sampling_state=True)  # fmt: skip
    assert int(ids[0, 0]) == (int(out[0, 0]) + 1) % VOCAB and ad._alias[0] == g and ad._alias[N:] == list(range(N, NB))
    with expect_error(ValueError, "full-width permutation of the 8 slots"):
        ad.decode_forward(tok, pos, page_table=tab2, kv_cache=kv, sampling_params=_greedy(N),
                          slot_remap=torch.arange(NB, dtype=torch.int32))  # fmt: skip
    with expect_error(ValueError, "16 decode rows exceed the 8 plugin slots"):
        ad.decode_forward(torch.zeros(NB, 1, dtype=torch.int32), torch.full((NB,), -1, dtype=torch.int32),
                          kv_cache=kv, sampling_params=_greedy(NB))  # fmt: skip
    with expect_error(ValueError, r"release_request\(8\) outside the 8 slots"):
        ad.release_request(8)
    ad.release_request(0)
    assert gen.live_slots(kv) == []
    # ---- the spec plan sizes the multi-user caps from the build: 8 live users x 1 draft on the 16 rows
    T = contract_types()
    menv = {"GLM53_STACK_VLLM_SPEC": "1", "GLM53_SPEC_K": "3", "GLM53_SPEC_MULTI": "1"}
    p16 = spec_plan_for(N, 3, T, dict(menv, GLM53_STACK_BUILD_B="16"))
    assert isinstance(p16, T["SpecPlan"]) and p16.k_by_rows == ((4, 3), (8, 1))  # 8 x (1 + 1) = 16 rows
    alt = dict(menv, GLM53_STACK_BUILD_B="16", GLM53_SPEC_MTP_SPARSE="1", GLM53_SPEC_MULTI_ALT="8:1")
    assert spec_plan_for(N, 3, T, alt).k_by_rows == ((4, 3), (8, 1))  # (the served 4 x 3 + 8:1 pair)
    r = spec_plan_for(N, 3, T, menv)  # the default 8-row build: the primary 4 x (3 + 1) = 16 rows do not fit
    assert isinstance(r, T["SpecReject"]) and "16 verify rows > the 8-row build" in r.reason and r.supported_k == (1,)
    small = dict(menv, GLM53_SPEC_MULTI_USERS="2", GLM53_SPEC_MTP_SPARSE="1", GLM53_SPEC_MULTI_ALT="8:1")
    r = spec_plan_for(N, 3, T, small)  # the primary 2 x 4 fits 8 rows, the alternate 8 x 2 does not
    assert isinstance(r, T["SpecReject"]) and "GLM53_SPEC_MULTI_ALT 8:1" in r.reason and r.supported_k == ()
    assert spec_plan_for(N, 3, T, dict(small, GLM53_STACK_BUILD_B="16")).k_by_rows == ((4, 3), (8, 1))
    r = spec_plan_for(N, 3, T, dict(menv, GLM53_STACK_BUILD_B="4"))  # (spec_plan never raises: a refusal)
    assert isinstance(r, T["SpecReject"]) and "< max_num_seqs 8" in r.reason
    assert isinstance(spec_plan_for(N, 3, T, dict(menv, GLM53_STACK_BUILD_B="32")), T["SpecReject"])  # > the 16 W
    lone = {"GLM53_STACK_VLLM_SPEC": "1", "GLM53_SPEC_K": "3"}  # the single-user step: a build of <= 4 rows
    assert spec_plan_for(1, 3, T, dict(lone, GLM53_STACK_BUILD_B="4")).k_by_rows == ()
    assert isinstance(spec_plan_for(1, 3, T, lone), T["SpecReject"])  # (K + 1 = 4 verify rows on a 1-row build)
    assert isinstance(spec_plan_for(4, 3, T, dict(lone, GLM53_STACK_BUILD_B="8")), T["SpecReject"])
    assert "ttnn" not in sys.modules


def test_stack_build_b_served_multi_user_spec_on_spare_slots():
    """GLM53_STACK_BUILD_B = 8 under max_num_seqs 4 (the served 16 under 8, halved): the multi-user step G 4 x K 1
    verifies 8 rows of the 8-row build -- its group bases 0 / 2 / 4 / 6, two of them generator slots past the plugin's 4.
    The 4 requests of plugin slots 0..3 are admitted onto the bases (the alias's spare entries take the generator slots
    they leave), their MTP caches fill, the seed runs once all 4 are live, every verify of the 4 users' blocks runs ONE
    fused step and every stream equals plain greedy; an ordinary decode with the plugin's 4-wide slot_remap moves the
    plugin entries only; a fifth plugin slot does not exist"""
    K, G, NB = 1, 4, 8
    backend = _MockSpecMultiBackend(NB, K, G, lambda step: K if step % 3 else 0)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=NB, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, NB, SEQ, spec=True, max_num_seqs=B)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    assert ad.spec_multi_capable and gen.spec_slots() == (0, 2, 4, 6) and ad.tt_supported_decode_batch_sizes == (B,)
    prompts = [_prompt(100 - 5 * i, 7 + 13 * i) for i in range(G)]
    table = _table([_blocks(i, 400) for i in range(G)], B)
    s = []
    for i, p in enumerate(prompts):
        out, _ = ad.prefill_forward(_history([p]), page_table=table[i : i + 1], kv_cache=kv, prompt_lens=[len(p)],
                                    start_pos=[0], empty_slots=[i], sampling_params=_greedy(1))  # fmt: skip
        s.append([int(out[0, 0])])
    assert ad._alias[:B] == [0, 2, 4, 6] and sorted(ad._alias) == list(range(NB))  # users on the bases 4 / 6 too
    assert sorted({sl for sl, *_ in backend.mtp_spans}) == [0, 2, 4, 6] and ad.spec_stats["seeds"] == 1
    pos = [len(p) for p in prompts]
    ids = ad.decode_forward(torch.tensor([[x[-1]] for x in s]), torch.tensor(pos), page_table=table, kv_cache=kv,
                            sampling_params=_greedy(B))  # fmt: skip
    for i in range(G):
        s[i].append(int(ids[i, 0]))
        pos[i] += 1
    ct, cp, ac = _block({i: ([s[i][-1]], pos[i]) for i in range(G)}, K)
    for _ in range(5):
        do = ad.propose_draft_tokens(K, ct, cp, ac)
        assert do.num_valid.tolist() == [K] * G
        d = {i: [int(v) for v in do.draft_token_ids[i].tolist()] for i in range(G)}
        ids, (committed, counts) = _verify(ad, kv, K, {i: (s[i][-1], pos[i], d[i]) for i in range(G)}, table)
        assert tuple(ids.shape) == (B, 1 + K)
        new = {i: [int(v) for v in committed[i, : int(counts[i])].tolist()] for i in range(G)}
        ct, cp, ac = _block({i: (new[i], pos[i] + 1) for i in range(G)}, K)
        for i in range(G):
            s[i] += new[i]
            pos[i] += len(new[i])
    assert ad.spec_stats["fused"] == 5 == backend.spec.counters["steps"] and ad.spec_stats["enters"] == 1
    want = lambda p, x: [(p[-1] + 1 + j) % VOCAB for j in range(len(x))]  # noqa: E731  (plain greedy: t + 1)
    assert all(s[i] == want(prompts[i], s[i]) for i in range(G))
    # an ordinary decode with the plugin's gather: rows 0 / 1 swapped (a 4-wide permutation of its slots)
    spare = ad._alias[B:]
    order = [1, 0, 2, 3]
    ids = ad.decode_forward(torch.tensor([[s[i][-1]] for i in order]), torch.tensor([pos[i] for i in order]),
                            page_table=table[order], kv_cache=kv, sampling_params=_greedy(B),
                            slot_remap=torch.tensor(order, dtype=torch.int32), reload_sampling_params=True,
                            reset_sampling_state=True)  # fmt: skip
    assert ad._alias[:B] == [2, 0, 4, 6] and ad._alias[B:] == spare
    for r, i in enumerate(order):
        s[i].append(int(ids[r, 0]))
    assert all(s[i] == want(prompts[i], s[i]) for i in range(G))
    with expect_error(ValueError, r"empty_slots \[4\] outside \[0, 4\)"):
        ad.prefill_forward(_history([prompts[0]]), page_table=table[0:1], kv_cache=kv, prompt_lens=[95],
                           start_pos=[0], empty_slots=[4], sampling_params=_greedy(1))  # fmt: skip
    for i in range(B):
        ad.release_request(i)
    assert gen.live_slots(kv) == [] and backend.spec.counters.get("aborts") is None
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- F27: no prefill piece past the last resumable start
_F27_CHILD = r"""
import sys
from types import SimpleNamespace
from unittest import mock

sys.modules["ttnn"] = mock.MagicMock()  # prefill_tp's module-level ttnn import only: nothing below calls it
from models.autoports.zai_org_glm_5_3_flash.tt import galaxy_defaults as GD
from models.autoports.zai_org_glm_5_3_flash.tt import prefill_tp as PT
from models.autoports.zai_org_glm_5_3_flash.tt.config import SPARSE_DSA

SEQ = 1 << 20
tp = object.__new__(PT.TPPrefill)  # the served 8x4 TP prefill's PLANNING state only (no device, no trace)
tp.buckets, tp.max_seq, tp.ndev = (2048, 8192), SEQ, 32  # galaxy_defaults: GLM53_PREFILL_BUCKETS 2048,8192
tp.sparse_ts = tuple(int(v) for v in GD.sparse_t(SEQ).split(","))  # the captured sparse windows
tp.dsa, tp.layers, tp.shard = True, [SimpleNamespace(kind=SPARSE_DSA)], object()  # the sharded sparse_dsa pool
tp.start_align, tp.slice_rule, tp.mla_form = 128, True, "mla"
assert max(tp.sparse_ts) == SEQ


def covers(start, n, pieces):
    s = start
    for c in pieces:
        assert tp._plan_ok(s, c), ("a piece without a captured key", s, c, pieces)
        s += c
    assert s == start + n, ("the pieces do not cover the chunk", start, n, pieces)


# the engine kill's replay: 7,999 tokens at 1,040,512 -- the greedy full-bucket walk alone (2,048 x 3) leaves 1,855 rows
# at 1,046,656, past the last start with a key; tail first: the tail at the latest start that plans, the head before it
pieces = tp.clamp_lengths(1040512, 7999)
assert pieces == [2048, 2048, 1920, 1983], pieces
covers(1040512, 7999, pieces)
lens, branch = tp.slice_plan(1040512, 7999, 128)  # (the generator's per-chunk rule: the clamp, then each piece's)
assert lens == pieces and branch == "clamp", (lens, branch)
# slice_plan's guard: the slice rule's [front, rest] split of a chunk whose last row sits on a chip slice boundary would
# start its rest where no key holds it -- the chunk stays whole (it plans); away from the top the split is kept
lens, branch = tp.slice_plan(1040384, 2305, 128)
assert (lens, branch) == ([2305], "unavoidable"), (lens, branch)
covers(1040384, 2305, lens)
lens, branch = tp.slice_plan(65536, 2305, 128)
assert (lens, branch) == ([128, 2177], "split"), (lens, branch)
covers(65536, 2305, lens)
# the last resumable start: the top window - the smallest sequence-parallel bucket (the adapter keeps every start there)
assert tp.resume_max() == SEQ - 2048 == 1046528
assert tp._plan_ok(1046528, 2048) and not tp._plan_ok(1046656, 1)
assert not tp._plan_ok(1046912, 87)  # the served exact split's 87-row tail: no bucket has a key there
print("F27_OK")
"""


def _stub_child(code: str, ok: str):
    """run `code` in a child python with a stub ttnn (MagicMock: the module-level imports only; this process stays
    ttnn-free) from the repository root; assert it printed `ok`"""
    root = Path(__file__).resolve().parents[4]
    env = dict(os.environ, PYTHONPATH=str(root))
    for k in [k for k in env if k.startswith("GLM53_")]:
        env.pop(k)
    r = subprocess.run([sys.executable, "-c", code], cwd=str(root), env=env, capture_output=True, text=True,
                       timeout=300)  # fmt: skip
    assert r.returncode == 0 and ok in r.stdout, (r.returncode, r.stdout[-2000:], r.stderr[-4000:])
    return r


def _vision_encoder_child():
    """(runs in a child with a stub ttnn: ``_stub_child_fn``) DeviceVisionEncoder's replay guard, its capture rules and
    fallbacks, and TowerTraces' capture error path"""
    import importlib.abc
    import importlib.machinery
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest import mock

    import torch

    from models.demos.glm53_flash.tt import generator_vllm_stack as gvs  # (ttnn-free, as in the parent)

    class StubTtnn(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        """ttnn and every ttnn.* module as a mock package (multimodal's imports reach several)"""

        def find_spec(self, name, path, target=None):
            if name == "ttnn" or name.startswith("ttnn."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)

        def create_module(self, spec):
            m = mock.MagicMock()
            m.__path__, m.__spec__, m.__name__ = [], spec, spec.name
            return m

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, StubTtnn())
    import ttnn as tt
    from models.demos.glm53_flash.tt import multimodal as mm

    room = SimpleNamespace(
        total_bytes_allocated_per_bank=0, largest_contiguous_bytes_free_per_bank=1 << 40, num_banks=1
    )
    tt.get_memory_view.return_value = room
    mesh = mock.MagicMock()
    mesh.num_program_cache_entries.return_value = 0
    backend = SimpleNamespace(mesh=mesh, pre_capture_hooks=[])
    enc = gvs.DeviceVisionEncoder(backend, Path("/nonexistent"), env={"GLM53_STACK_MM_TOWER_FENCE": "0"})
    traces = SimpleNamespace(captured=False, rows=[1056, 2080], n_dev=32, last_ms=(1.0, 2.0, 50.0, 1.0))
    log = []
    traces.release = lambda: log.append("release")

    def capture_traces():
        log.append("capture")
        traces.captured = True
        return 0.1

    def encode(items, traced=True):
        log.append(("encode", traced))
        return [torch.zeros(2, 4) for _ in items]

    enc.runtime = SimpleNamespace(traces=traces, encode=encode, capture_traces=capture_traces)
    mem = [(100, 10, 500, 50)]  # (DRAM, L1) bytes allocated per bank, (DRAM, L1) largest free block
    enc._mem = lambda: mem[0]
    item = SimpleNamespace(kind="image")
    enc([item])  # before any capture: eager
    enc.capture()  # once after the backend's captures; again only when the memory changed since
    enc.capture()
    mem[0] = (120, 10, 500, 50)
    enc.capture()
    assert log == [("encode", False), "capture", "capture"] and enc.mem0 == (120, 10, 500, 50), log
    # the guard: no more bytes allocated and no smaller largest free block than right after the capture
    enc.mem0, log[:] = (100, 10, 500, 50), []
    for now, ok in (((100, 10, 500, 50), True), ((90, 10, 600, 60), True), ((101, 10, 500, 50), False),
                    ((100, 11, 500, 50), False), ((100, 10, 499, 50), False), ((100, 10, 500, 49), False)):  # fmt: skip
        mem[0] = now
        enc([item])
    assert log == [("encode", ok) for ok in (True, True, False, False, False, False)], log
    assert enc.unsafe_calls == 4 and enc.replay_calls == 2 and enc.eager_calls == 5
    assert enc.last_run_ms is None  # (the last call ran eager: no replay timing)
    mem[0] = (100, 10, 500, 50)
    enc([item])
    assert enc.last_run_ms == (1.0, 2.0, 50.0, 1.0)
    # no trace room: no capture (eager); a capture that fails: released, eager; one left open: raised
    tt.get_memory_view.return_value = SimpleNamespace(total_bytes_allocated_per_bank=0, num_banks=1,
                                                      largest_contiguous_bytes_free_per_bank=8 << 20)  # fmt: skip
    traces.captured, log[:] = False, []
    mem[0] = (130, 10, 500, 50)
    enc.capture()
    assert log == [] and not traces.captured
    tt.get_memory_view.return_value = room

    def fails():
        raise RuntimeError("no DRAM room")

    enc.runtime.capture_traces = fails
    enc.capture()
    assert log == ["release"] and enc.mem0 is None

    def left_open():
        raise mm.TowerCaptureLeftOpen("the 1056-row tower trace capture could not be ended")

    enc.runtime.capture_traces = left_open
    try:
        enc.capture()
        raise AssertionError("TowerCaptureLeftOpen was swallowed")
    except mm.TowerCaptureLeftOpen:
        pass
    # TowerTraces.capture: a forward error ends and releases the open capture, then raises it
    tr = object.__new__(mm.TowerTraces)
    tr.device, tr.rows, tr.inputs, tr.out, tr.tid = mesh, [1056], {}, {}, {}
    tr._alloc = lambda S: {}
    tr._forward = mock.MagicMock(side_effect=RuntimeError("op failed"))
    tt.begin_trace_capture.return_value = 7
    try:
        tr.capture()
        raise AssertionError("the forward's error was swallowed")
    except RuntimeError as e:
        assert "op failed" in str(e)
    tt.end_trace_capture.assert_called_with(mesh, 7, cq_id=0)
    tt.release_trace.assert_called_with(mesh, 7)
    assert tr.tid == {} and not tr.captured
    # an end that fails but whose trace is released: raised as is (the encoder falls back); not released: left open
    tr._forward = lambda dev, S: mock.MagicMock()
    tt.end_trace_capture.side_effect = RuntimeError("trace region full")
    try:
        tr.capture()
        raise AssertionError("the end's error was swallowed")
    except mm.TowerCaptureLeftOpen:
        raise AssertionError("a released capture reported as left open")
    except RuntimeError as e:
        assert "trace region full" in str(e)
    tt.release_trace.side_effect = RuntimeError("busy")
    try:
        tr.capture()
        raise AssertionError("the end's error was swallowed")
    except mm.TowerCaptureLeftOpen:
        pass
    print("VISION_ENCODER_OK")


def _stub_child_fn(fn, ok: str):
    """``_stub_child`` of a module-level function's source (checked code, not a string): the child runs its body, which
    imports what it uses"""
    return _stub_child(textwrap.dedent(inspect.getsource(fn)) + f"\n{fn.__name__}()\n", ok)


def test_f27_prefill_planning_never_starts_a_piece_past_resume_max():
    """F27 (2026-11-14, the served 1 M engine kill: 'chunk [1046912, 1048960) past the captured sparse windows'):
    TPPrefill's planning on the served 8x4 state (buckets 2,048 / 8,192, the 1 M window ladder, 32 chips) -- the
    replay of 7,999 tokens at 1,040,512 is planned tail-first into pieces that all have a captured key and cover the
    chunk exactly; slice_plan keeps a chunk whole when its slice-rule split would start the rest without a key;
    resume_max = the top window - the smallest sequence-parallel bucket. prefill_tp imports ttnn at module level: a
    child with a stub ttnn runs it"""
    _stub_child(_F27_CHILD, "F27_OK")
    assert "ttnn" not in sys.modules


class _MockPrefixResumeBackend(_MockPrefixBackend):
    """+ StackBackend.prefill_resume_max (TPPrefill.resume_max, F27): the last plannable prefill chunk start"""

    def prefill_resume_max(self):
        return 300


def test_prefix_cache_caps_at_the_last_resumable_start(monkeypatch):
    """F27, the adapter's caps (generator_vllm_stack.StackPrefixCache): with the backend's prefill_resume_max (300 ->
    256 on the snapshot grid) no snapshot is taken past it (snapshots_unresumable: a hit there would leave a
    continuation no bucket plans), a confirmed hit is capped at it (confirm_capped: vLLM's 384 -> the entry at 256,
    then attached), an exact split's tail starts at it (exact_capped: 256, not 384); below it nothing changes"""
    ad, backend, gen, kv = _prefix_adapter(monkeypatch, _MockPrefixResumeBackend)
    pc = ad.prefix
    assert pc.resume_max == 256
    a = _prompt(450, 11)
    row_a = _blocks(0, len(a))
    assert _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, 384, len(a)]) == (a[-1] + 1) % VOCAB
    assert sorted(e.n_tokens for e in pc.store.entries.values()) == [128, 256]  # nothing at 384 (> 256)
    assert pc.stats["snapshots_unresumable"] == 1 and pc.stats["snapshots"] == 2
    ad.release_request(0)
    b = a[:400] + _prompt(30, 40)
    assert ad.confirm_prefix_cache_hit(b, [], 384) == 256 and pc.stats["confirm_capped"] == 1
    assert ad.confirm_prefix_cache_hit(b, [], 255) == 128 and pc.stats["confirm_capped"] == 1  # (below: as before)
    assert ad.confirm_prefix_cache_hit(b, [], 384) == 256
    row_b = row_a[:4] + _blocks(1, len(b))[4:]
    n = len(backend.state_io)
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[1], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[1]
    assert backend.state_io[n][1:3] == (256, pc.store.entries[pc.store.key(a, 256)].device_entry)  # attached at 256
    assert kv.state[g] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB and pc.stats["attaches"] == 1
    ad.release_request(1)
    pc.exact, pc.exact_min = True, 64
    assert pc.exact_splits([128], [450]) == {0: 256} and pc.stats["exact_capped"] == 1  # (the tail [256, 450))
    assert pc.exact_splits([0], [200]) == {0: 128} and pc.stats["exact_capped"] == 1
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- keep-prev (GLM53_STACK_PREFIX_KEEP_PREV)
def test_prefix_keep_prev_attach_makes_the_kept_snapshot_ordinary(monkeypatch):
    """GLM53_STACK_PREFIX_KEEP_PREV: a kept (superseded) snapshot that a new turn attaches is that turn's base, no
    longer a kept previous -- kept_prev cleared, its chain link dropped -- so after the turn it is an LRU entry: not the
    next device victim ahead of an older entry (the eviction order: dominated, kept, then least recently used)"""
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    pc = ad.prefix
    pc.head, pc.keep_prev = 128, True
    e1 = _prompt(300, 101)
    row_e = [1 + 3 * BPS + j for j in range(8)]
    _prefill_steps(ad, kv, e1, row_e, slot=3, ends=[128, 256, len(e1)])
    ad.release_request(3)
    k128, k256 = pc.store.key(e1, 128), pc.store.key(e1, 256)
    e2 = e1 + _prompt(150, 7)  # its next turn: attaches 256, snapshots 384 -> the 256 is KEPT
    assert ad.confirm_prefix_cache_hit(e2, [], 256) == 256
    start = 256
    for end in (384, len(e2)):
        ad.prefill_forward(_history([e2[:end]]), page_table=_table([row_e[: -(-end // BLOCK_SIZE)]], 1), kv_cache=kv,
                           prompt_lens=[end], start_pos=[start], empty_slots=[3],
                           sampling_params=_greedy(1) if end == len(e2) else None)  # fmt: skip
        start = end
    ad.release_request(3)
    e256 = pc.store.entries[k256]
    assert e256.kept_prev and pc.prev_of == {pc.store.key(e2, 384): k256}
    # a turn that rewrites e2's tail (shares 300 < 384 tokens) resumes at the kept 256 and ends below the next grid
    # boundary (no snapshot of its own): the 256 is its base now
    e3 = e2[:300] + _prompt(60, 111)
    row_e3 = row_e[:4] + [1 + 3 * BPS + 20 + j for j in range(4)]
    assert ad.confirm_prefix_cache_hit(e3, [], 256) == 256
    out = ad.prefill_forward(_history([e3]), page_table=_table([row_e3[: -(-len(e3) // BLOCK_SIZE)]], 1), kv_cache=kv,
                             prompt_lens=[len(e3)], start_pos=[256], empty_slots=[3], sampling_params=_greedy(1))  # fmt: skip
    assert int(out[0][0, 0]) == (e3[-1] + 1) % VOCAB and pc.stats["keep_prev_hits"] == 1
    assert not e256.kept_prev and k256 not in pc.prev_of.values()
    ad.release_request(3)
    # the pool (3 entries: 128, 384, 256) is full: the next victim is the least recently used (the head's 128), not the
    # 256 the last turn read
    victim = pc.store._device_victim()
    assert victim.key == k128 and not any(e.kept_prev or e.dominated for e in pc.store.entries.values())
    ent = pc.store.reserve_device()
    assert ent is not None and k128 not in pc.store.entries and k256 in pc.store.entries
    pc.store.unreserve(ent)
    assert "ttnn" not in sys.modules


class _MockPrefix5Backend(_MockPrefixBackend):
    snapshot_entries = 5


def test_prefix_keep_prev_tail_path_releases_two_back(monkeypatch):
    """GLM53_STACK_PREFIX_KEEP_PREV on the TAIL path (one long prompt's own chunk-end snapshots above the head): each
    commit keeps the snapshot it supersedes (not evicted: tail_superseded 0) and releases the one kept two back
    (dominated: keep_prev_released) -- the chain holds ONE prev_of link; the victim order is the released one first,
    then the kept one"""
    ad, backend, gen, kv = _prefix_adapter(monkeypatch, _MockPrefix5Backend)
    pc = ad.prefix
    pc.head, pc.keep_prev = 128, True
    d = _prompt(512, 61) + _prompt(12, 70)
    _prefill_steps(ad, kv, d, _blocks(0, len(d)), slot=0, ends=[128, 256, 384, 512, len(d)])
    k = {n: pc.store.key(d, n) for n in (128, 256, 384, 512)}
    ent = pc.store.entries
    assert all(k[n] in ent for n in k) and pc.stats["snapshots"] == 4
    assert pc.stats["keep_prev_kept"] == 2 and pc.stats["keep_prev_released"] == 1 and pc.stats["tail_superseded"] == 0
    assert pc.prev_of == {k[512]: k[384]}  # one link: 384 kept for 512; the 256 kept for 384 was released
    assert ent[k[384]].kept_prev and not ent[k[384]].dominated
    assert ent[k[256]].dominated and not ent[k[128]].kept_prev and not ent[k[128]].dominated
    assert pc.tail == {ad._alias[0]: k[512]}
    ad.release_request(0)
    assert pc.store._device_victim().key == k[256]  # the released (dominated) one, then the kept one
    pc.store.evict(k[256])
    assert pc.store._device_victim().key == k[384]
    assert "ttnn" not in sys.modules


def test_prefix_cache_fast_hash_round_trip(monkeypatch):
    """GLM53_PREFIX_FAST_HASH: confirm hashes an int64 copy of the plugin's prompt list, plan / commit hash the int32
    rows of the prefill's token tensor (_ids: the row view) -- the same int32 bytes, the same keys: the snapshot /
    confirm / attach round trip hits exactly as under the text keys (and the two schemes' keys differ)"""
    monkeypatch.setenv("GLM53_PREFIX_FAST_HASH", "1")
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    pc = ad.prefix
    assert pc.store.fast
    doc = _prompt(256, 5)
    a, b = doc + _prompt(40, 50), doc + _prompt(30, 20)
    t32 = _history([a])[0]
    assert t32.dtype == torch.int32 and pc._ids(t32[:256]) is not None
    k32 = pc.store.key(pc._ids(t32[:256]), 256)
    assert k32 == pc.store.key(torch.tensor(a, dtype=torch.int64)[:256], 256) == pc.store.key(a, 256)
    from models.autoports.zai_org_glm_5_3_flash.tt.prefix_cache import prefix_key

    assert k32 != prefix_key(a, 256, pc.store.sig, pc.store.boundary, fast=False)
    row_a = _blocks(0, len(a))
    _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])
    assert pc.stats["snapshots"] == 2 and k32 in pc.store.entries
    ad.release_request(0)
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256 and ad.confirm_prefix_cache_hit(b, [], 200) == 128
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256
    row_b = row_a[:4] + _blocks(1, len(b))[4:]
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[2]
    assert backend.state_io[-1] == (g, 256, pc.store.entries[k32].device_entry, None)  # attached, the suffix only
    assert kv.state[g] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB
    assert pc.stats["attaches"] == 1 and pc.stats["fallbacks"] == 0 and pc.report()["hits"] == 1
    assert "ttnn" not in sys.modules


@pytest.mark.parametrize("fast", [False, True])
def test_prefix_cache_running_keys_equal_the_confirm_keys(monkeypatch, fast):
    """F46 running keys (prefix_cache.KeyChain via StackPrefixCache._key): plan keys each chunk end by extending the
    generator slot's chain -- every token hashed once (store stats chain_tokens: 384, not 128 + 256 + 384) -- and
    the keys equal store.key over the whole prefix and the scheduler's confirm-side keys of the plugin's Python list
    (under the fast scheme the int32 history, an int64 copy and the list give the same bytes), across an attach (the
    chain starts at the attach key) and on random chunkings; a chain that is not the row's sequence (another prompt's,
    or ahead of the key) restarts from the seed; an id int32 cannot hold is refused on both sides"""
    import random

    from models.autoports.zai_org_glm_5_3_flash.tt.prefix_cache import prefix_key

    monkeypatch.setenv("GLM53_PREFIX_FAST_HASH", "1" if fast else "0")
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    pc = ad.prefix
    assert pc.store.fast is fast
    a = _prompt(600, 3)
    row_a = _blocks(0, len(a))
    _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, 384, len(a)])
    g = ad._alias[0]
    keys = {e.n_tokens: k for k, e in pc.store.entries.items()}
    assert sorted(keys) == [128, 256, 384]
    n_ids, hs = pc._prompt_keys(list(a))
    for n, k in keys.items():
        assert k == pc.store.key(a, n) == hs[n // 128 - 1] == pc.store.key(torch.tensor(a, dtype=torch.int64), n)
    assert pc.store.stats["chain_tokens"] == 384 and pc.chains[g].n == 384 and "chain_restarts" not in pc.store.stats
    ad.release_request(0)
    assert g not in pc.chains
    # ---- B attaches A's 256 and continues: its chain starts at the attach key, its snapshots key B's own prefix
    b = a[:300] + _prompt(300, 41)
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256
    row_b = row_a[:4] + _blocks(1, len(b))[4:]
    start = 256
    for end in (384, 512, len(b)):
        out = ad.prefill_forward(_history([b[:end]]), page_table=_table([row_b[: -(-end // BLOCK_SIZE)]], 1),
                                 kv_cache=kv, prompt_lens=[end], start_pos=[start], empty_slots=[1],
                                 sampling_params=_greedy(1) if end == len(b) else None)  # fmt: skip
        start = end
    gb = ad._alias[1]
    assert kv.state[gb] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB and pc.stats["attaches"] == 1
    hb = pc._prompt_keys(list(b))[1]
    for n in (384, 512):
        assert pc.store.key(b, n) in pc.store.entries and pc.store.key(b, n) == hb[n // 128 - 1]
    assert pc.store.stats["chain_tokens"] == 384 + 512  # B: its attach key (256) once, then 128 per chunk end
    ad.release_request(1)
    # ---- random chunkings of one prompt: every running key is the whole-prefix key
    rng = random.Random(7)
    p = [rng.randrange(VOCAB) for _ in range(3000)]
    for _ in range(10):
        ch = None
        for e in sorted(rng.sample(range(1, 3000 // 128 + 1), 5)):
            k, ch = pc.store.chain_key(ch, torch.tensor(p, dtype=torch.int32), e * 128)
            assert k == pc.store.key(p, e * 128) == prefix_key(p, e * 128, pc.store.sig, 128, fast)
    # ---- a chain that is not this sequence's restarts: the key is still the row's own
    c = _prompt(300, 17)
    _k, ch = pc.store.chain_key(None, torch.tensor(b, dtype=torch.int32), 256)
    k2, ch2 = pc.store.chain_key(ch, torch.tensor(c, dtype=torch.int32), 256)
    assert k2 == pc.store.key(c, 256) and pc.store.stats["chain_restarts"] == 1
    k3, _ch = pc.store.chain_key(ch2, torch.tensor(c, dtype=torch.int32), 128)  # behind the chain
    assert k3 == pc.store.key(c, 128) and pc.store.stats["chain_restarts"] == 2
    if fast:
        bad = list(a)
        bad[5] = 2**31
        with expect_error(ValueError, "outside"):
            pc.store.chain_key(None, torch.tensor(bad, dtype=torch.int64), 128)
        with expect_error(ValueError, "outside"):
            ad.confirm_prefix_cache_hit(bad, [], 128)
    assert "ttnn" not in sys.modules


def test_prefix_cache_confirm_memoizes_per_token_list(monkeypatch):
    """F46: the scheduler confirms a waiting request again at every step with the same token list -- its block hashes
    are memoized per list and reused only while its content is unchanged (a copy compared exactly): the retries answer
    as the first confirmation; an in-place change of the list (same length) recomputes and answers for the new ids;
    vLLM's ConstantList (the list in _x) is compared through its list"""
    from collections.abc import Sequence

    class _ConstantList(Sequence):
        """vllm.v1.utils.ConstantList: a read-only view of a request's token list (kept in _x)"""

        def __init__(self, x):
            self._x = x

        def __getitem__(self, i):
            return self._x[i]

        def __len__(self):
            return len(self._x)

    monkeypatch.setenv("GLM53_PREFIX_FAST_HASH", "1")
    ad, backend, gen, kv = _prefix_adapter(monkeypatch)
    pc = ad.prefix
    a = _prompt(300, 5)
    _prefill_steps(ad, kv, a, _blocks(0, len(a)), slot=0, ends=[128, 256, len(a)])
    ad.release_request(0)
    q = a[:260] + _prompt(20, 9)
    assert ad.confirm_prefix_cache_hit(q, [], 256) == 256
    assert pc.stats["confirm_memo_misses"] == 1 and pc.stats["confirm_memo_hits"] == 0
    for _ in range(3):  # the scheduler's retries of the waiting request
        assert ad.confirm_prefix_cache_hit(q, [], 256) == 256
    assert pc.stats["confirm_memo_hits"] == 3
    assert all(e.readers == 0 for e in pc.store.entries.values())  # the retries hold nothing either
    q[200] = (q[200] + 1) % VOCAB  # changed in place, same length: [128, 256) no longer matches A
    assert ad.confirm_prefix_cache_hit(q, [], 256) == 128 and pc.stats["confirm_memo_misses"] == 2
    cl = _ConstantList(a[:260] + _prompt(20, 9))
    assert ad.confirm_prefix_cache_hit(cl, [], 256) == 256 and ad.confirm_prefix_cache_hit(cl, [], 200) == 128
    assert pc.stats["confirm_memo_hits"] == 4 and pc.stats["confirm_memo_misses"] == 3
    assert "ttnn" not in sys.modules


class _MockAsyncHostTierBackend(_MockHostTierBackend):
    """+ export_snapshot_async: the entry's state is taken when the export is enqueued (StackBackend's queue-ordered
    staging reads), the blob assembled by finish() -- which waits for ``gate`` (the test holds it shut) and fails when
    ``fail`` was set at the enqueue; the admission bound is above the blob's bytes"""

    BOUND = 1 << 16

    def __init__(self, max_batch: int):
        super().__init__(max_batch)
        self.gate = threading.Event()
        self.fail = False
        self.async_exports: list = []
        self.discards: list = []

    def export_snapshot_async(self, kv, entry: int, n_tokens=None):
        self.async_exports.append((int(entry), n_tokens))
        state, fail = list(kv.state[self.max_batch + int(entry)]), self.fail

        def finish():
            assert self.gate.wait(30)
            if fail:
                raise RuntimeError("mock: the staging read failed")
            return {"state": torch.tensor(state, dtype=torch.int64)}

        def discard():  # (StackBackend: wait for the reads' event, drop the copies)
            self.discards.append(int(entry))

        finish.discard = discard
        return finish, self.BOUND


_ASYNC_EXPORT_CHILD = r"""
import sys
from types import SimpleNamespace
from unittest import mock

import torch

sys.modules["ttnn"] = mock.MagicMock()  # stack_model's module-level ttnn import; the device reads are faked below
import ttnn  # noqa: E402

from models.autoports.zai_org_glm_5_3_flash.tt import stack_model as STM  # noqa: E402

assert not STM.MOCK  # (the real staging reads: the fake device below, not the mock stub's zeros)
MEM = {}  # buffer address -> the fake device buffer's tiles [chips, tiles, 32, 32]


class Copy:  # ttnn.from_device(blocking=False): the staging's tiles when the read is enqueued (queue order)
    def __init__(self, data):
        self.data = data.clone()


def buf(chips, tiles, dt, gen=None):
    a = 0x1000 * (len(MEM) + 1)
    MEM[a] = torch.zeros(chips, tiles, 32, 32, dtype=dt) if gen is None else torch.randn(
        chips, tiles, 32, 32, generator=gen).to(dt)
    return SimpleNamespace(padded_shape=(tiles, 1, 32, 32), dtype=ttnn.float32 if dt == torch.float32 else
                           ttnn.bfloat16, buffer_address=lambda a=a: a)


STAGED = {}  # destination buffer address -> the tiles the tile copies moved into it (on every chip)


def run(ops):  # SlotOps: kind 1 = tile copy, kind 2 = conv row (src row << 16 | dst row) of every tile
    for kind, sa, s0, da, d0, n, _nb, rows in ops:
        if kind == 1:
            MEM[da][:, d0 : d0 + n] = MEM[sa][:, s0 : s0 + n]
            STAGED[da] = STAGED.get(da, 0) + n
        else:
            MEM[da][:, :n, rows & 0xFFFF, :] = MEM[sa][:, :n, rows >> 16, :]


ttnn.from_device = lambda t, blocking=True: Copy(MEM[t.buffer_address()])
ttnn.from_torch = lambda x, **k: SimpleNamespace(data=x)  # (_stage_write's host tiles, [chips or 1 x tiles, 1, 32, 32])


def h2d(h, t):  # ttnn.copy_host_to_device_tensor: the staging's tiles (a [1, ...] host copy on every chip)
    d = MEM[t.buffer_address()]
    d[:] = h.data.reshape(-1, d.shape[1], 32, 32).to(d.dtype)


ttnn.copy_host_to_device_tensor = h2d
ttnn.to_torch = lambda t, mesh_composer=None: (t.data if isinstance(t, Copy) else MEM[t.buffer_address()]).clone()
CHUNK, MB, ENTRIES, CH, N_S = 4, 4, 4, 2, 2  # 2 chips; the entries are virtual slots 4..7 (state chunk 1)
SEQ = [dict(L=0, sparse=None), dict(L=1, sparse="dsa"), dict(L=2, sparse=None), dict(L=3, sparse=None),
       dict(L=4, sparse="dsa")]


def rig(shard, rep, paged, seed):
    gen = torch.Generator().manual_seed(seed)
    MEM.clear()
    states = [[None if e["sparse"] else (buf(CH, CHUNK * N_S, torch.float32, gen), buf(CH, 3, torch.bfloat16, gen))
               for e in SEQ] for _c in range(2)]
    dsa = {i: dict(pools=buf(CH, 2 * MB * 8, torch.bfloat16, gen), ring=buf(CH, 2 * MB * 2, torch.bfloat16, gen),
                   slots=2 * MB, paged=paged) for i, e in enumerate(SEQ) if e["sparse"]}
    if rep:  # every chip holds the same DSA rows
        for st in dsa.values():
            for t in (st["pools"], st["ring"]):
                MEM[t.buffer_address()][1:] = MEM[t.buffer_address()][:1]
    extra = dict(snapshot_entries=ENTRIES, dsa=dsa, kda_stage_s=buf(CH, 2 * N_S, torch.float32),
                 kda_stage_c=buf(CH, 3, torch.bfloat16), dsa_stage=buf(CH, 6, torch.bfloat16))
    if shard:
        extra["dsa_shard"] = (CH, 10**6, 2)
    kv = SimpleNamespace(extra=extra, states=states, max_batch=MB)
    be = STM.StackBackend.__new__(STM.StackBackend)
    be.mesh, be.tp, be.chunk, be.seq, be.counters = SimpleNamespace(), CH, CHUNK, SEQ, {"slot_ops": 0}
    be.slot_ops = SimpleNamespace(run=run)
    return be, kv


def same(a, b, where="blob"):
    assert type(a) is type(b), (where, type(a), type(b))
    if isinstance(a, dict):
        assert a.keys() == b.keys(), (where, a.keys(), b.keys())
        for k in a:
            same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), (where, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b), (where, a.shape, b.shape)
    else:
        assert a == b, (where, a, b)


KEYS = ("dsa_exports", "dsa_export_bytes", "dsa_export_replicated", "kda_pack_exports", "slot_ops")
n_cases = 0
for shard in (False, True):
    for rep in (False, True):
        for paged in (False, True):
            for n_tokens in (130, 300, None):  # (130: 2 units, one LOCAL unit per chip of the 2-chip shard)
                be, kv = rig(shard, rep, paged, seed=n_cases)
                c0 = {k: be.counters.get(k, 0) for k in KEYS}
                STAGED.clear()
                blob = be.export_snapshot(kv, 2, n_tokens=n_tokens)
                staged = STAGED.get(kv.extra["dsa_stage"].buffer_address(), 0)
                c1 = {k: be.counters.get(k, 0) for k in KEYS}
                finish, bound = be.export_snapshot_async(kv, 2, n_tokens=n_tokens)
                for t in MEM.values():  # a later prefill / import rewrites the entry and the staging: the reads
                    t.add_(1)  # were taken in queue order at the enqueue
                got = finish()
                c2 = {k: be.counters.get(k, 0) for k in KEYS}
                same(blob, got)
                assert [k for d in blob for k in d] == ["kda", "dsa"]
                dsa = blob[1]["dsa"]
                assert dsa["layout"] == ("unit" if shard else "chip") and dsa["pools"] == (not paged)
                assert dsa["units"] == (0 if paged else None if n_tokens is None else -(-n_tokens // 128))
                assert dsa["replicated"] == rep, (shard, rep, paged, dsa["replicated"])
                # the export staged exactly the moved tiles: a unit-paged tensor's first units (on the shard, the
                # chip-LOCAL units that hold them: ceil(units / C) per chip), every other tensor's whole slot
                units, moved = dsa["units"], 0
                for _key, t, rows_, unit_paged in be._dsa_tensors(kv):
                    per = MEM[t.buffer_address()].shape[1] // rows_
                    moved += per if not unit_paged or units is None else min(per, 4 * -(-units // (CH if shard else 1)))
                assert staged == moved, (shard, rep, paged, n_tokens, staged, moved)
                assert all(c2[k] - c1[k] == c1[k] - c0[k] for k in KEYS), (c0, c1, c2)
                assert c1["dsa_export_bytes"] - c0["dsa_export_bytes"] == sum(
                    v.numel() * v.element_size() for v in dsa["tensors"].values()) > 0
                kda = blob[0]["kda"]
                assert bound >= sum(v.numel() * v.element_size() for v in (kda["S"], kda["C"])) + c1[
                    "dsa_export_bytes"] - c0["dsa_export_bytes"], "the admission bound covers the blob"
                # the blob into entry 3 (a fresh rig of the same seed: entry 2 as exported) restores entry 2's moved
                # rows: the KDA pages / conv rows, the ring, and the pooled keys' first units -- on the shard, the
                # chip-LOCAL units that hold them (ceil(units / C) per chip). (A non-shard cache imports a replicated
                # blob only: its per-chip rows need the shard's C.)
                be, kv = rig(shard, rep, paged, seed=n_cases)
                kv.extra.update(snap_s=buf(CH, 3 * N_S, torch.float32), snap_c=buf(CH, 3, torch.bfloat16),
                                snap_d=buf(CH, 64, torch.bfloat16))  # fmt: skip
                STAGED.clear()
                plan = be.snapshot_state(kv, MB + 2, n_tokens)  # (the page-DMA's checkpoint: the same blob)
                assert STAGED.get(kv.extra["snap_d"].buffer_address(), 0) == moved, (shard, rep, paged, n_tokens)
                snap = [kv.extra[k] for k in ("snap_s", "snap_c", "snap_d")]
                same(blob, STM.StackBackend.collect_snapshot(plan, lambda i: MEM[snap[i].buffer_address()].clone()))
                if not (shard or rep):
                    n_cases += 1
                    continue
                be.import_snapshot(kv, 3, blob)
                src, dst = MB + 2, MB + 3
                for S, C in (st for st in kv.states[src // CHUNK] if st is not None):
                    sa, ca = MEM[S.buffer_address()], MEM[C.buffer_address()]
                    rs, rd = src % CHUNK, dst % CHUNK
                    assert torch.equal(sa[:, rd * N_S : (rd + 1) * N_S], sa[:, rs * N_S : (rs + 1) * N_S])
                    assert torch.equal(ca[:, :, rd, :], ca[:, :, rs, :])
                for key, t, rows_, unit_paged in be._dsa_tensors(kv):
                    per = MEM[t.buffer_address()].shape[1] // rows_
                    n = be._dsa_move_tiles(kv, per, unit_paged, units)
                    if unit_paged and units == 2:
                        assert n == (4 if shard else 8), (shard, n)  # (shard: 1 local unit; else 2 = the slot)
                    m = MEM[t.buffer_address()]
                    for c in range(CH):  # (a unit-paged store: chip c's local units of the global units < units)
                        own = n if units is None else 4 * max(0, -(-(units - c) // (CH if shard else 1)))
                        k = min(n, own) if unit_paged else n
                        assert torch.equal(m[c, dst * per : dst * per + k], m[c, src * per : src * per + k]), (key, c)
                n_cases += 1
assert n_cases == 24
print("ASYNC_EXPORT_OK")
"""


def test_prefix_cache_async_export_ordering(monkeypatch):
    """GLM53_PREFIX_ASYNC_EXPORT: a full pool's LRU entry is spilled with its transfer in flight -- the snapshot that
    evicted it reuses the device entry at once, yet the blob holds the evicted state (taken in queue order at the
    enqueue, assembled later off the engine thread); the host tier admits it at the backend's bound and takes the
    blob's size when it lands; a restore of the entry waits for its blob before the import and serves the cold
    prefill's first token; a failed in-flight export drops its entry; nothing blocks on the export otherwise"""
    from concurrent.futures import wait

    monkeypatch.setattr(gvs, "PREFIX_CACHE", True)
    monkeypatch.setattr(gvs, "PREFIX_ASYNC_EXPORT", True)
    monkeypatch.setenv("GLM53_PREFIX_HOST_BYTES", str(1 << 30))
    monkeypatch.setenv("GLM53_PREFIX_SPILL_MIN", "0")
    backend = _MockAsyncHostTierBackend(B)
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
    ad = GLM53StackForCausalLM(gen, B, SEQ)
    kv = ad.allocate_kv_cache((NUM_BLOCKS, 1, BLOCK_SIZE, LATENT_DIM), torch.bfloat16, 45)
    ad.warmup_model_prefill(kv_cache=kv, enable_trace=True, can_sample_on_device=True)
    ad.warmup_model_decode(kv_cache=kv, enable_trace=True, max_batch_size=B, num_blocks=BPS, can_sample_on_device=True)
    pc = ad.prefix
    assert pc.host and pc.async_export
    doc = _prompt(256, 5)
    a, b = doc + _prompt(40, 50), doc + _prompt(30, 20)
    row_a = _blocks(0, len(a))
    _prefill_steps(ad, kv, a, row_a, slot=0, ends=[128, 256, len(a)])
    ad.release_request(0)
    key128, key256 = pc.store.key(a, 128), pc.store.key(a, 256)
    # ---- C needs three entries: A's 128 and 256 are spilled in flight (the gate holds their blobs back) and their
    #      device entries take C's 256 / 384 snapshots at once
    c = _prompt(384, 9) + _prompt(10, 33)
    _prefill_steps(ad, kv, c, _blocks(1, len(c)), slot=1, ends=[128, 256, 384, len(c)])
    ad.release_request(1)
    assert [x[0] for x in backend.async_exports] == [0, 1] and backend.exports == []  # no blocking export
    assert pc.stats["spills_async"] == 2 and len(pc._exports) == 2
    e128, e256 = pc.store.entries[key128], pc.store.entries[key256]
    assert e128.tier == e256.tier == "host" and isinstance(e256.host_blob, gvs._PendingExport)
    assert kv.state[B + 0] == c[:256] and kv.state[B + 1] == c[:384]  # the entries hold C's snapshots now
    assert pc.store.host_used == 2 * backend.BOUND  # admitted at the bound until they land
    # ---- B's hit on the in-flight 256 is confirmed (its pages are resident); its restore waits for the blob (the
    #      gate opens 0.2 s into B's prefill) and imports A's state -- not C's 384, which took A's device entry
    assert ad.confirm_prefix_cache_hit(b, [], 256) == 256
    threading.Timer(0.2, backend.gate.set).start()
    row_b = row_a[:4] + _blocks(2, len(b))[4:]
    out = ad.prefill_forward(_history([b]), page_table=_table([row_b], 1), kv_cache=kv, prompt_lens=[len(b)],
                             start_pos=[256], empty_slots=[2], sampling_params=_greedy(1))  # fmt: skip
    g = ad._alias[2]
    e256 = pc.store.entries[key256]
    assert pc.stats["export_waits"] == 1 and pc.stats["export_wait_s"] >= 0.1
    # (256's export was still queued behind 128's, which held the one thread at the gate: the restore took it out of
    # the queue and assembled it in place once 128's assembly finished, instead of waiting for the thread to reach it)
    assert pc.stats["export_jumps"] == 1
    assert e256.tier == "device" and backend.imports == [e256.device_entry] and kv.state[B + e256.device_entry] == doc
    assert kv.state[g] == b and int(out[0][0, 0]) == (b[-1] + 1) % VOCAB
    assert pc.stats["restores"] == 1 and pc.stats["attaches"] == 1 and pc.stats["fallbacks"] == 0
    ad.release_request(2)
    # ---- the rest land: the evicted states, their real sizes in the host accounting
    wait([p.future for p in pc._exports.values()], timeout=30)
    with pc.lock:
        pc._settle_exports()
    assert not pc._exports and pc.stats["exports_landed"] == pc.stats["spills_async"] == 3
    assert torch.equal(pc.store.entries[key128].host_blob["state"], torch.tensor(doc[:128]))
    assert pc.store.entries[key128].bytes == 128 * 8
    assert pc.store.host_used == sum(e.bytes for e in pc.store.entries.values() if e.tier == "host")
    # ---- failed in-flight exports drop their entries (their next hits prefill from 0, as after a blocking failure)
    backend.fail = True
    before = {k for k, e in pc.store.entries.items() if e.tier == "device"}
    d = _prompt(256, 21) + _prompt(10, 1)
    _prefill_steps(ad, kv, d, _blocks(3, len(d)), slot=3, ends=[128, 256, len(d)])
    ad.release_request(3)
    assert pc.stats["spills_async"] == 5  # D's two snapshots spilled two device entries
    wait([p.future for p in pc._exports.values()], timeout=30)
    with pc.lock:
        pc._settle_exports()
    gone = before - set(pc.store.entries)
    assert pc.stats["export_failed"] == 2 and len(gone) == 2 and not pc._exports
    assert pc.store.host_used == sum(e.bytes for e in pc.store.entries.values() if e.tier == "host")
    assert backend.exports == [] and "ttnn" not in sys.modules
    # ---- GLM53_PREFIX_EXPORT_INFLIGHT: with the export thread held, at most the cap is in flight -- a spill past it is
    #      refused (the store drops the entry; host RAM stays bounded when exports fall behind a cold long prefill);
    #      an export whose entry left the host tier before it ran is discarded (finish.discard), not assembled
    backend.fail = False
    backend.gate.clear()
    monkeypatch.setattr(gvs, "EXPORT_INFLIGHT", 2)
    seen, spill0 = [], pc._spill

    def spill(e):
        res = spill0(e)
        seen.append(sum(1 for p in pc._exports.values() if not p.future.done()))
        return res

    monkeypatch.setattr(pc, "_spill", spill)
    pc.store.spill_fn = spill
    n_async, n_ref = pc.stats["spills_async"], pc.stats["spills_refused_inflight"]
    f = _prompt(256, 61) + _prompt(128, 3) + _prompt(10, 7)
    _prefill_steps(ad, kv, f, _blocks(2, len(f)), slot=2, ends=[128, 256, 384, len(f)])
    ad.release_request(2)
    assert seen and max(seen) <= 2 and pc.stats["spills_async"] - n_async == 2  # the cap: 2 in flight
    assert pc.stats["spills_refused_inflight"] - n_ref == len(seen) - 2 >= 1  # every later spill refused (dropped)
    with pc.lock:
        queued = [k for k, p in pc._exports.items() if not p.future.running() and not p.future.done()]
        assert len(queued) == 1  # the thread holds the first at the gate; the second waits behind it
        pc.store.evict(queued[0])  # its entry leaves the host tier before the thread reaches it
        pc._settle_exports()
    backend.gate.set()
    wait([p.future for p in pc._exports.values()], timeout=30)
    with pc.lock:
        pc._settle_exports()
    assert pc.stats["exports_discarded"] == 1 and len(backend.discards) == 1 and not pc._exports
    assert pc.store.host_used == sum(e.bytes for e in pc.store.entries.values() if e.tier == "host")
    # ---- the device side (StackBackend over a fake device, a stub-ttnn child): export_snapshot_async's finish() returns
    #      export_snapshot's blob -- keys, shapes, bytes, units, layout, replicated flag; shard / non-shard, replicated
    #      or not, per-slot or paged pools, a cut or the whole slot -- and moves the same counters (dsa_export_bytes /
    #      dsa_export_replicated included); its reads are the staging at the enqueue, and its bound covers the blob
    _stub_child(_ASYNC_EXPORT_CHILD, "ASYNC_EXPORT_OK")
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- GLM53_PF_TAIL_SPLIT (Glm53Generator._tail_split)
def test_prefill_tail_split_pieces(monkeypatch):
    """GLM53_PF_TAIL_SPLIT on the TP prefill's buckets 2,048 / 8,192: "auto" splits a 4,150-token chunk at 64 K into
    2,048-row pieces (cheaper than one 8,192 replay there by the cost table) and keeps it whole at 1 M (the pieces cost
    more); a k cap splits the LAST chunk only; the F27 guard keeps a chunk whole when a piece would start past the
    backend's prefill_resume_max; every split covers its chunk exactly (starts, offsets, lengths, padded lengths). The
    knobs are checked when the generator is built"""
    from models.autoports.zai_org_glm_5_3_flash.tt.generator import ChunkPlan, round_up

    backend = _MockStackBackend(B)
    backend.tpp = SimpleNamespace(buckets=(2048, 8192))
    rmax = [1046528]  # (TPPrefill.resume_max at 1 M: the top window - 2,048)
    backend.prefill_resume_max = lambda: rmax[0]
    gen = Glm53Generator(backend, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)

    def chunk(start, n, off=7):
        return ChunkPlan(start=start, offset=off, n_valid=n, physical=round_up(n, backend.prefill_align))

    def covers(c, pieces):
        assert (
            pieces[0].start == c.start and pieces[0].offset == c.offset and sum(p.n_valid for p in pieces) == c.n_valid
        )
        for p, q in zip(pieces, pieces[1:]):
            assert q.start == p.start + p.n_valid and q.offset == p.offset + p.n_valid and p.n_valid == 2048
        assert all(p.physical == round_up(p.n_valid, backend.prefill_align) for p in pieces)

    monkeypatch.setenv("GLM53_PF_TAIL_SPLIT", "auto")
    c64 = chunk(65536, 4150)
    out = gen._tail_split([c64])
    assert [p.n_valid for p in out] == [2048, 2048, 54] and gen.counters["prefill_tail_splits"] == 1
    covers(c64, out)
    assert gen.counters["prefill_split_ms_saved"] > 0
    c1m = chunk(1040384, 4150)  # 3 x 2,048 at ~1 M lose to one 8,192 replay (_PF_SPLIT_COSTS_DEFAULT)
    assert gen._tail_split([c1m]) == [c1m] and gen.counters["prefill_tail_splits"] == 1
    assert gen._tail_split([chunk(65536, 2000)]) == [chunk(65536, 2000)]  # (fits the smallest bucket: whole)
    out = gen._tail_split([c64, chunk(69686, 4150, off=4157)])  # auto: every chunk of the call
    assert [p.n_valid for p in out] == [2048, 2048, 54] * 2
    covers(c64, out[:3])
    monkeypatch.setenv("GLM53_PF_TAIL_SPLIT", "2")  # a k cap: the LAST chunk only, at most k pieces
    tail = chunk(65536, 2100)
    out = gen._tail_split([c64, tail])
    assert out[0] == c64 and [p.n_valid for p in out[1:]] == [2048, 52]
    covers(tail, out[1:])
    assert gen._tail_split([c64]) == [c64]  # (3 pieces > k 2)
    # the F27 guard: a 2,100-token tail resumed at 1,046,400 -- its second piece would start at 1,048,448, past
    # resume_max (no bucket has a key there): kept whole (TPPrefill.clamp_lengths plans it tail-first)
    near = chunk(1046400, 2100)
    assert gen._tail_split([near]) == [near]
    rmax[0] = None  # (a backend without the bound: split)
    assert [p.n_valid for p in gen._tail_split([near])] == [2048, 52]
    monkeypatch.setenv("GLM53_PF_TAIL_SPLIT", "0")
    assert gen._tail_split([c64]) == [c64]
    # the knobs are validated at construction (a typo stops the launch, not its first long prefill)
    for knob, bad in (("GLM53_PF_TAIL_SPLIT", "on"), ("GLM53_PF_TAIL_SPLIT", "-2"),
                      ("GLM53_PF_SPLIT_COSTS", "2048:0=x"), ("GLM53_PF_SPLIT_COSTS", "2048:0")):  # fmt: skip
        monkeypatch.setenv(knob, bad)
        with expect_error(ValueError, knob):
            Glm53Generator(_MockStackBackend(B), tokenizer=None, max_batch=B, max_seq_len=SEQ)
        monkeypatch.delenv(knob)
    monkeypatch.setenv("GLM53_PF_SPLIT_COSTS", "2048:0=10,1000000=20;8192:0=15")
    g2 = Glm53Generator(_MockStackBackend(B), tokenizer=None, max_batch=B, max_seq_len=SEQ)
    assert g2._split_cost_ms(2048, 500000) == 15.0 and g2._split_cost_ms(1024, 0) is None
    # a 1,024 bucket (GLM53_PREFILL_BUCKETS=1024,2048,8192), default cost table: auto takes the cheapest MIX of replay
    # sizes -- an exact-snapshot chunk of 2,176 tokens at ~80 K replays 1,024 + 2,048 rows instead of 2 x 2,048, a
    # 4,150-token chunk keeps two 2,048 replays (five 1,024 pieces cost more), ~1 M still prefers one 8,192 replay
    monkeypatch.delenv("GLM53_PF_SPLIT_COSTS")
    monkeypatch.setenv("GLM53_PF_TAIL_SPLIT", "auto")
    b3 = _MockStackBackend(B)
    b3.tpp = SimpleNamespace(buckets=(1024, 2048, 8192))
    b3.prefill_resume_max = lambda: 1046528
    g3 = Glm53Generator(b3, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)

    def replays(pieces):  # (the bucket each piece replays in)
        return sorted(next(c for c in (1024, 2048, 8192) if c >= p.n_valid) for p in pieces)

    snap = chunk(81920, 2176)
    out = g3._tail_split([snap])
    assert replays(out) == [1024, 2048] and out[1].start == 81920 + out[0].n_valid and out[0].n_valid % 1024 == 0
    assert sum(p.n_valid for p in out) == 2176 and out[1].offset == snap.offset + out[0].n_valid
    assert g3.counters["prefill_tail_rows_saved"] == 8192 - 1024 - 2048 and g3.counters["prefill_split_ms_saved"] > 0
    out = g3._tail_split([c64])
    assert replays(out) == [1024, 2048, 2048] and sum(p.n_valid for p in out) == 4150
    assert g3._tail_split([chunk(65536, 1000)]) == [chunk(65536, 1000)]  # (fits the smallest bucket: whole)
    assert g3._tail_split([c1m]) == [c1m]
    # a full 8,192-token chunk stays one 8,192 replay at every window: cold / continuation chunks at 0, 64 K and 120 K
    for s in (0, 65536, 122880):
        assert g3._tail_split([chunk(s, 8192)]) == [chunk(s, 8192)]
        assert g3._split_cost_ms(8192, s) < 4 * g3._split_cost_ms(2048, s)
    assert "ttnn" not in sys.modules


# ------------------------------------------------------------------- AllocPool / SpecSwitch (stub-ttnn children)
_POOL_SPEC_CHILD = r"""
import sys
from types import SimpleNamespace
from unittest import mock

sys.modules["ttnn"] = mock.MagicMock()  # mk_stack / spec_mtp / stack_model module-level ttnn imports only
from models.autoports.zai_org_glm_5_3_flash.tt import mk_stack as MS
from models.autoports.zai_org_glm_5_3_flash.tt import spec_mtp as SM
from models.autoports.zai_org_glm_5_3_flash.tt import stack_model as STM

# ---- AllocPool: frozen after the first capture -- a later build of the same programs allocates nothing; a program
#      first built after it allocates (not refused), logged once and counted
pool = MS.AllocPool()
made = []
pool.orig = lambda shape, *a, **kw: made.append(tuple(shape)) or SimpleNamespace(shape=tuple(shape))
with pool:
    x, y = pool((1, 1, 32, 64), "bf16", "tile"), pool((1, 1, 32, 64), "bf16", "tile")
child = pool.child()
assert len(made) == 2 and not pool.frozen and not child.frozen
pool.freeze()
assert pool.frozen and child.frozen and pool.post_capture_allocs == 0
with pool:
    assert pool((1, 1, 32, 64), "bf16", "tile") is x and pool((1, 1, 32, 64), "bf16", "tile") is y
assert len(made) == 2 and pool.post_capture_allocs == 0 and not MS._POST_CAPTURE_LOGGED
with pool:
    pool((1, 1, 32, 128), "bf16", "tile")
    pool((1, 1, 32, 256), "bf16", "tile")
assert len(made) == 4 and pool.post_capture_allocs == 2 and MS._POST_CAPTURE_LOGGED == [True]
p2 = MS.AllocPool()
p2.freeze()
assert p2.child().frozen  # (a child made after the freeze)


# ---- SpecSwitch: every step captured, all or nothing
class Step:
    def __init__(self, fail=False):
        self.groups, self.traces, self.fail, self.released = 4, {}, fail, 0

    def capture(self):
        if self.fail:
            raise RuntimeError("trace region full")
        self.traces = {"step": ("mock", lambda: None), "boot": ("mock", lambda: None)}
        return self.traces

    def release(self):
        self.released += 1
        self.traces = {}


a, b = Step(), Step(fail=True)
sw = SM.SpecSwitch([a, b])
try:
    sw.capture()
    raise AssertionError("SpecSwitch.capture swallowed a step's failure")
except RuntimeError:
    pass
assert a.traces == {} and a.released == 1 and b.released == 1 and not sw.captured()
b.fail = False
assert sw.capture() is a.traces and sw.captured()
# StackBackend._capture_spec: a switch whose CURRENT step is captured but another is not -> captures the rest
a2, b2 = Step(), Step()
a2.capture()
sw2 = SM.SpecSwitch([a2, b2])
assert sw2.traces and not sw2.captured()
STM.StackBackend._capture_spec(SimpleNamespace(spec=sw2, mesh=None))
assert b2.traces and sw2.captured()
STM.StackBackend._capture_spec(SimpleNamespace(spec=sw2, mesh=None))  # (captured: nothing)
assert a2.released == b2.released == 0
# SpecMTP._replay before any capture: a LAZY capture -- counted, warned once (no assert)
fake = SimpleNamespace(traces={}, counters={}, K=3, groups=4, ran=[])
fake.capture = lambda: fake.traces.setdefault("step", ("mock", lambda: fake.ran.append(1))) and fake.traces
SM.SpecMTP._replay(fake, "step")
SM.SpecMTP._replay(fake, "step")
assert fake.counters == {"lazy_captures": 1} and fake.ran == [1, 1] and SM._LAZY_CAPTURE_LOGGED == [True]
print("POOL_SPEC_OK")
"""


def test_alloc_pool_frozen_and_spec_switch_capture():
    """mk_stack.AllocPool.freeze (StackBackend._capture): after the first trace capture a pool tensor allocated by a
    program first built then is logged once and counted (not refused: unvalidated on device). spec_mtp.SpecSwitch:
    capture is all or nothing (a step's failure releases every step and re-raises), captured() needs EVERY step, and
    StackBackend._capture_spec captures a switch whose current step alone holds traces; SpecMTP._replay before any
    capture counts / warns a lazy capture. The modules import ttnn at module level: a child with a stub ttnn"""
    _stub_child(_POOL_SPEC_CHILD, "POOL_SPEC_OK")
    assert "ttnn" not in sys.modules


# ==================================== page-table refresh (GLM53_PT_CHANGED_ROWS, GLM53_SPEC_PT_LAZY)
def test_page_rows_changed_only(monkeypatch):
    """GLM53_PT_CHANGED_ROWS (default 1): _write_page_rows' full path over the rows that changed only -- with every
    live row passed while some grew (the served verify / decode), a new request's row replaced and a row cut at a
    repeated block, the published logical / physical tables, the coverage and the owner-block map equal the full path's
    over every passed row (=0)"""

    def run(flag):
        monkeypatch.setenv("GLM53_PT_CHANGED_ROWS", flag)
        be = _MockPrefixBackend(B)
        gen = Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=B, max_seq_len=SEQ)
        kv = gen.allocate_kv_cache(B, SEQ, num_blocks=NUM_BLOCKS, null_block=0)
        gen.shared_pages = True
        b = gen._binding(kv)
        n = {0: 5, 1: 9, 2: 3, 3: 12}

        def row(s, blocks=None):
            r = torch.full((BPS,), -1, dtype=torch.int64)
            bl = blocks if blocks is not None else _blocks(s, n[s] * BLOCK_SIZE)
            r[: len(bl)] = torch.tensor(bl, dtype=torch.int64)
            return r

        used = lambda: {s: (n[s] - 1) * BLOCK_SIZE + 1 for s in n}  # noqa: E731
        gen._write_page_rows(b, {s: row(s) for s in n}, used())
        snaps = []
        for grow in ([1], [0, 3], [], [2]):
            for s in grow:
                n[s] += 1
            gen._write_page_rows(b, {s: row(s) for s in n}, used())
            snaps.append((b.pt_shadow.clone(), b.phys.clone(), b.coverage.clone()))
        n[2] = 4  # a new request in slot 2: another pool's blocks (the old row's released by its owner first)
        gen.release_slot(kv, 2)
        new2 = [1 + 3 * BPS + 20 + j for j in range(4)]
        gen._write_page_rows(b, {0: row(0), 1: row(1), 2: row(2, new2), 3: row(3)}, used())
        snaps.append((b.pt_shadow.clone(), b.phys.clone(), b.coverage.clone()))
        rep = _blocks(1, n[1] * BLOCK_SIZE)
        gen._write_page_rows(b, {0: row(0), 1: row(1, rep + [rep[2]]), 2: row(2, new2), 3: row(3)}, used())
        snaps.append((b.pt_shadow.clone(), b.phys.clone(), b.coverage.clone()))
        o = b.obm
        return snaps, (dict(o.rows), dict(o.phys), dict(o.refs)), b.io.page_table.t.clone(), dict(gen.counters)

    s0, m0, t0, c0 = run("0")
    s1, m1, t1, c1 = run("1")
    assert len(s0) == len(s1) == 6
    for a, b_ in zip(s0, s1):
        assert all(torch.equal(x, y) for x, y in zip(a, b_))
    assert m0 == m1 and torch.equal(t0, t1)
    assert c0.get("page_rows_skipped", 0) == 0 and c1["page_rows_skipped"] == 3 + 2 + 3 + 3 + 3
    assert c0["page_rows_unchanged"] == c1["page_rows_unchanged"] == 1  # (the round where nothing grew)
    assert "ttnn" not in sys.modules


_PT_LAZY_CHILD = r"""
import os
import random
import sys
from types import SimpleNamespace
from unittest import mock

import torch

# (the host test module and the generator first, ttnn-free; then the stub for spec_mtp / stack_model's module-level
# ttnn imports only)
import models.demos.glm53_flash.tests.test_stack_adapter_host as T
from models.autoports.zai_org_glm_5_3_flash.tt import dsa_shard as DSH
from models.autoports.zai_org_glm_5_3_flash.tt.generator import Glm53Generator

assert "ttnn" not in sys.modules
sys.modules["ttnn"] = mock.MagicMock()
import ttnn  # noqa: E402

from models.autoports.zai_org_glm_5_3_flash.tt import spec_mtp as SM  # noqa: E402
from models.autoports.zai_org_glm_5_3_flash.tt import stack_model as STM  # noqa: E402

BPU, BS, MB, CHUNK = 2, 64, 16, 4
SERVED = (("lone", 1, 3), ("primary", 4, 3), ("alt", 8, 1))  # the served 1 M steps (name, G users, K drafts)


class Dev:
    # a device buffer: data = the last host tensor copied in (every copy logged by name)
    def __init__(self, rig, name, rows):
        self.rig, self.name, self.shape, self.data = rig, name, (rows, rig.bl), None
        rig.devs[name] = self


def _copy(host, dev):
    dev.rig.log.append(dev.name)
    dev.data = host.clone()


ttnn.from_torch = lambda t, **kw: t.clone()
ttnn.copy_host_to_device_tensor = _copy
CALLS, RIG = [], [None]


def _prepare(self):  # (the eager compile runs read the step's tables: they must be the published ones)
    CALLS.append(("prepare", self.name, RIG[0].holds(self)))


def _capture(self):
    CALLS.append(("capture", self.name, RIG[0].holds(self)))
    return self.traces


SM.SpecMTP.prepare, SM.SpecMTP.capture = _prepare, _capture


class Rig:
    # the real StackBackend.write of the page table on the sharded pool (C owner chips) + real SpecMTP / SpecSwitch
    # tables, every device buffer a Dev
    def __init__(self, C, bps, steps=SERVED, switch=True, pool=False):
        self.C, self.bps, self.log, self.devs, self.value = C, bps, [], {}, None
        self.bl = DSH.ShardMap(C, BS).local_cap(bps * BS) // BS
        be = self.be = STM.StackBackend.__new__(STM.StackBackend)
        be.mesh, be.tp, be.chunk = SimpleNamespace(get_num_devices=lambda: C), C, CHUNK
        self.io = SimpleNamespace(page_table=SimpleNamespace(name="page_table", t=Dev(self, "pt", MB)))
        be._kv = SimpleNamespace(extra={"dsa_shard": (C, 10**6, BPU), "bps_local": self.bl, "io": self.io,
                                        "pt_c": [Dev(self, f"pt_c{c}", CHUNK) for c in range(MB // CHUNK)]})
        self.steps = [self.step(n, G, K, pool) for n, G, K in steps]
        be.spec = SM.SpecSwitch(self.steps) if switch else self.steps[0]
        RIG[0] = self

    def step(self, name, G, K, pool):
        x = SM.SpecMTP.__new__(SM.SpecMTP)
        x.__dict__.update(name=name, groups=G, K=K, slots=tuple(u * (K + 1) for u in range(max(1, G))),
                          shard=(self.C, 10**6, BPU), be=self.be, mesh=self.be.mesh, mtp_private=False,
                          mtp_sparse=not pool, drafter="mtp", _pt_rows=None, traces={})
        x.pt_v = Dev(self, name + ".pt_v", 32)
        x.pt_vc = Dev(self, name + ".pt_vc", 32) if G and K >= 2 and not pool else None
        x.pt_m = Dev(self, name + ".pt_m", 32) if pool else x.pt_v  # (GLM53_SPEC_MTP_CACHE=pool: global rows)
        x.pt_mc = Dev(self, name + ".pt_mc", 32) if pool and G else x.pt_m
        return x

    def publish(self, value):  # (Glm53Generator._publish_page_table's two backend calls)
        value = torch.as_tensor(value).to(torch.int32)
        STM.StackBackend.write(self.be, self.io.page_table, value)
        STM.StackBackend.set_page_table_host(self.be, self.be._kv, value)
        self.value = value.clone()

    def cur(self):
        sp = self.be.spec
        return sp.steps[sp.cur] if isinstance(sp, SM.SpecSwitch) else sp

    def ref(self, x):
        # the bytes the old code (every step written, localized on its own) leaves in x's tables: built here from
        # dsa_shard.local_rows directly
        G, g = max(1, x.groups), x.K + 1
        rows = self.value[list(x.slots)].to(torch.int64)
        loc = torch.stack(DSH.local_rows(rows, G, self.C, BPU, self.bl))
        by_row = [min(r // g, G - 1) for r in range(32)] if x.groups else [0] * 32
        by_user = [min(r, G - 1) for r in range(32)]
        out = {x.pt_v.name: loc[:, by_row].reshape(-1, self.bl)}
        if x.pt_vc is not None:
            out[x.pt_vc.name] = loc[:, by_user].reshape(-1, self.bl)
        if x.pt_m is not x.pt_v:
            out[x.pt_m.name] = rows[by_row]
            if x.groups:
                out[x.pt_mc.name] = rows[by_user]
        return out

    def holds(self, x):
        return all(self.devs[k].data is not None and torch.equal(self.devs[k].data.to(torch.int64), v.to(torch.int64))
                   for k, v in self.ref(x).items())

    def main_ok(self):
        loc = DSH.local_rows(self.value.to(torch.int64), MB, self.C, BPU, self.bl)
        assert torch.equal(self.devs["pt"].data, torch.cat(loc))
        for c in range(MB // CHUNK):
            assert torch.equal(self.devs[f"pt_c{c}"].data, torch.cat([lt[c * CHUNK : (c + 1) * CHUNK] for lt in loc]))

    def snap(self):  # (what the next replay reads: the main tables + the current step's)
        x = self.cur()
        names = ["pt"] + [f"pt_c{c}" for c in range(MB // CHUNK)] + list(self.ref(x))
        return {k: self.devs[k].data.clone() for k in names}


def script(C, bps, n, seed, nsteps):
    # a random op sequence over physical tables (column j on owner (j // BPU) % C, physical block owner + C x id, id 0 =
    # the owner's null block): block crossings, releases, new requests, slot remaps, prefix attaches (shared blocks),
    # same-table publishes, step switches, entries (the current step's rows set directly), prepare, capture
    rng, ids, nxt = random.Random(seed), {}, [1]
    own = (torch.arange(bps) // BPU) % C

    def fresh(k):
        nxt[0] += k
        return list(range(nxt[0] - k, nxt[0]))

    def table():
        v = own.expand(MB, -1).clone()
        for s, i in ids.items():
            v[s, : len(i)] = own[: len(i)] + C * torch.tensor(i, dtype=torch.int64)
        return v

    for s in (0, 2, 4):
        ids[s] = fresh(rng.randint(2, bps // 2))
    ev = [("publish", table())]
    kinds = ["grow"] * 6 + ["release", "new", "new", "remap", "attach", "same", "select", "select", "enter",
                            "prepare", "capture"]  # fmt: skip
    for _ in range(n):
        k = rng.choice(kinds)
        if k in ("grow", "release", "remap", "attach") and not ids:
            k = "new"
        if k == "grow":
            s = rng.choice(sorted(ids))
            if len(ids[s]) < bps:
                ids[s].append(fresh(1)[0])
        elif k == "release":
            del ids[rng.choice(sorted(ids))]
        elif k == "new":
            ids[rng.randrange(MB)] = fresh(rng.randint(1, bps // 2))
        elif k == "remap":  # (the adapter's slot remap: two slots trade rows)
            a, b = rng.sample(range(MB), 2)
            ra, rb = ids.pop(a, None), ids.pop(b, None)
            if ra is not None:
                ids[b] = ra
            if rb is not None:
                ids[a] = rb
        elif k == "attach":  # (a prefix hit: another live row's first blocks, then fresh ones)
            t = rng.choice(sorted(ids))
            h = rng.randint(1, len(ids[t]))
            ids[rng.randrange(MB)] = ids[t][:h] + fresh(rng.randint(0, bps - h))
        if k in ("select",):
            ev.append(("select", rng.randrange(nsteps)))
        elif k in ("enter", "prepare", "capture"):
            ev.append((k,))
        else:
            ev.append(("publish", table()))
    return ev + [("prepare",), ("capture",)]


def run(rig, ev, lazy):
    os.environ["GLM53_SPEC_PT_LAZY"] = lazy
    snaps, stale = [], 0
    CALLS.clear()
    for e in ev:
        sp = rig.be.spec
        if e[0] == "publish":
            rig.publish(e[1])
        elif e[0] == "select":
            if isinstance(sp, SM.SpecSwitch):
                sp.select(e[1])
        elif e[0] == "enter":  # (SpecMTP.enter: the current step's users' rows, set directly, then the boot replay)
            x = rig.cur()
            if x.groups:
                sp.set_page_tables([rig.value[s] for s in x.slots])
            else:
                sp.set_page_table(rig.value[0])
        elif e[0] == "prepare":
            sp.prepare()
        else:
            sp.capture()
        rig.main_ok()
        assert rig.holds(rig.cur()), (lazy, e[0], rig.cur().name)  # (what the next replay of the current step reads)
        stale += sum(not rig.holds(x) for x in rig.steps)
        snaps.append(rig.snap())
    assert CALLS and all(ok for _, _, ok in CALLS), CALLS  # (prepare / capture met every step up to date)
    if isinstance(rig.be.spec, SM.SpecSwitch):  # (every step brought up to date once it is current)
        for i in range(len(rig.steps)):
            rig.be.spec.select(i)
            assert rig.holds(rig.steps[i]), (lazy, i)
    return snaps, stale, len(rig.log)


# ---- 1. fuzz: the served steps on the sharded pool (and a pool-MTP-cache variant, a lone step without a switch):
#         after every op the main tables and the CURRENT step's tables hold exactly the old full write's bytes, and
#         GLM53_SPEC_PT_LAZY=1 snapshots equal =0's; lazy leaves non-current steps stale and writes less
for cfg in (dict(), dict(pool=True), dict(switch=False, steps=(("one", 4, 3),)), dict(switch=False, steps=(("one", 0, 3),)),
            dict(switch=False, steps=(("one", 0, 3),), pool=True)):  # fmt: skip
    for seed in (1, 2, 3):
        ev = script(8, 48, 220, seed, len(cfg.get("steps", SERVED)))
        s0, st0, w0 = run(Rig(8, 48, **cfg), ev, "0")
        s1, st1, w1 = run(Rig(8, 48, **cfg), ev, "1")
        assert len(s0) == len(s1) and all(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
                                          for a, b in zip(s0, s1)), (cfg, seed)  # fmt: skip
        assert st0 == 0, (cfg, seed, st0)
        if cfg.get("switch", True):
            assert st1 > 0 and w1 < w0, (cfg, seed, st1, w1, w0)
        else:
            assert st1 == 0 and w1 == w0, (cfg, seed, st1, w1, w0)

# ---- 2. the write counts of the served pattern (lone current; users on slots 0 / 2 / 4): a block crossing in slot 0
#         writes the main table, its chunk table and every step whose bases hold slot 0 (old) or the lone step only
#         (lazy); a select writes the stale step once
for lazy, want in (("0", [["pt", "pt_c0", "lone.pt_v", "lone.pt_vc", "primary.pt_v", "primary.pt_vc", "alt.pt_v"],
                          ["pt", "pt_c0", "alt.pt_v"], ["pt", "pt_c1", "primary.pt_v", "primary.pt_vc", "alt.pt_v"],
                          [], [], []]),
                   ("1", [["pt", "pt_c0", "lone.pt_v", "lone.pt_vc"], ["pt", "pt_c0"], ["pt", "pt_c1"],
                          ["alt.pt_v"], ["primary.pt_v", "primary.pt_vc"], []])):  # fmt: skip
    os.environ["GLM53_SPEC_PT_LAZY"] = lazy
    rig = Rig(8, 48)
    own = (torch.arange(48) // BPU) % 8
    n, base = {0: 5, 2: 9, 4: 3}, {0: 1, 2: 100, 4: 200}

    def table():
        v = own.expand(MB, -1).clone()
        for s, k in n.items():
            v[s, :k] = own[:k] + 8 * (base[s] + torch.arange(k))
        return v

    rig.publish(table())
    got = []
    for act in ("grow 0", "grow 2", "grow 4", "select 2", "select 1", "select 0"):
        rig.log.clear()
        what, s = act.split()
        if what == "grow":
            n[int(s)] += 1
            rig.publish(table())
        else:
            rig.be.spec.select(int(s))
        got.append(list(rig.log))
        assert rig.holds(rig.cur())
    assert got == want, (lazy, got)


# ---- 3. the generator's publishes (Glm53Generator._write_page_rows on the owner-block map, GLM53_PT_CHANGED_ROWS):
#         rows growing a block, a release + a new request, two slots trading rows, a repeated-block cut, step
#         switches; the shim backend forwards every page-table write to the real StackBackend.write
def gen_run(lazy):
    os.environ["GLM53_SPEC_PT_LAZY"] = lazy
    hold = [None]

    class Be(T._MockPrefixBackend):
        def allocate_decode_io(self, kv):
            io = super().allocate_decode_io(kv)
            self.pt_buf = io.page_table
            return io

        def write(self, buf, value):
            super().write(buf, value)
            if buf is getattr(self, "pt_buf", None):
                if hold[0] is None:
                    hold[0] = Rig(self.C, int(torch.as_tensor(value).shape[1]))
                hold[0].publish(value)

    be = Be(MB)
    gen = Glm53Generator(be, tokenizer=SimpleNamespace(stop_token_ids=()), max_batch=MB, max_seq_len=T.SEQ)
    kv = gen.allocate_kv_cache(MB, T.SEQ, num_blocks=MB * T.BPS + MB, null_block=0)
    gen.shared_pages = True
    b, rig = gen._binding(kv), hold[0]
    n = {0: 5, 2: 9, 4: 3, 8: 12, 12: 4, 14: 6}

    def row(s, blocks=None):
        r = torch.full((T.BPS,), -1, dtype=torch.int64)
        bl = blocks if blocks is not None else T._blocks(s, n[s] * T.BLOCK_SIZE)
        r[: len(bl)] = torch.tensor(bl, dtype=torch.int64)
        return r

    used = lambda: {s: (n[s] - 1) * T.BLOCK_SIZE + 1 for s in n}  # noqa: E731
    snaps = []

    def pub(rows=None):
        gen._write_page_rows(b, rows if rows is not None else {s: row(s) for s in n}, used())
        rig.main_ok()
        assert rig.holds(rig.cur())
        snaps.append(rig.snap())

    pub()
    for grow, sel in (([0], None), ([2, 8], 2), ([], None), ([4], 1), ([0, 12, 14], 0), ([2], 2)):
        for s in grow:
            n[s] += 1
        pub()
        if sel is not None:
            rig.be.spec.select(sel)
            assert rig.holds(rig.cur())
            snaps.append(rig.snap())
    n[4] = 4  # a new request in slot 4 (the old row released by its owner first): another pool's blocks
    gen.release_slot(kv, 4)
    new4 = [1 + 15 * T.BPS + j for j in range(4)]
    pub({s: row(s, new4 if s == 4 else None) for s in n})
    rows = {s: row(s, new4 if s == 4 else None) for s in n}
    rows[0], rows[2], n[0], n[2] = rows[2], rows[0], n[2], n[0]  # (slots 0 and 2 trade rows: a remap)
    pub(rows)
    rep = T._blocks(8, n[8] * T.BLOCK_SIZE)
    rows[8] = row(8, rep + [rep[2]])  # (a repeated block: the row is cut there)
    pub(rows)
    rig.be.spec.prepare()
    for i in range(len(rig.steps)):
        rig.be.spec.select(i)
        assert rig.holds(rig.steps[i])
    return snaps, len(rig.log), int(gen.counters["page_table_refresh"])


CALLS.clear()
g0, w0, r0 = gen_run("0")
g1, w1, r1 = gen_run("1")
assert len(g0) == len(g1) and r0 == r1 and w1 < w0, (len(g0), len(g1), r0, r1, w0, w1)
assert all(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a) for a, b in zip(g0, g1))
assert CALLS and all(ok for _, _, ok in CALLS), CALLS
print("PT_LAZY_OK")
"""


def test_spec_pt_lazy_tables():
    """GLM53_SPEC_PT_LAZY (default 1): a page-table publish writes the CURRENT speculative step's tables only, its
    chip-local rows gathered from the backend's localized table; another step is written when made current (select) or
    before prepare / capture. Against the old path (=0: every step written at every publish, each localizing its own
    rows), on the real StackBackend.write + SpecMTP / SpecSwitch table code with stub device buffers: (1) random op
    sequences on the served lone 1x3 + primary 4x3 + alternate 8x1 steps (the sharded pool; a pool-MTP-cache variant; a
    lone step without a switch) -- block crossings, releases, new requests, slot remaps, prefix attaches, same-table
    publishes, step switches, entries, prepare, capture: after every op the main / chunk tables and the current step's
    tables hold exactly the bytes dsa_shard.local_rows gives (=0 too), the two runs' snapshots are equal, lazy leaves
    non-current steps stale and writes fewer tensors; (2) the served write counts (a slot-0 crossing: 7 tensor writes ->
    4, a crossing on another step's base: 3 -> 2, the stale step written once at its select); (3) the generator's own
    publishes (Glm53Generator._write_page_rows on the owner-block map) through the real backend write, with a release +
    new request, a slot remap and a repeated-block cut. spec_mtp / stack_model import ttnn: a child with a stub ttnn"""
    _stub_child(_PT_LAZY_CHILD, "PT_LAZY_OK")
    assert "ttnn" not in sys.modules
