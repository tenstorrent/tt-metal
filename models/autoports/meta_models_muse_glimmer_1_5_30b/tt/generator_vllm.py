# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""vLLM adapter for Muse-Glimmer-1.5-30B (text): translates vllm-tt-plugin's calls into tt/MODEL_API.md.

Select it with TT_MODEL_CLASS_OVERRIDES (serve/launch.sh does). Environment:
  MUSE_GENERATOR        module:Class of the model behind the adapter (tt/standin.py for the stand-in)
  MUSE_KV_POOL_TOKENS   tokens in the shared KV pool
  MUSE_SPECULATE        1: the DFlash-2 drafter is loaded (serve/launch.sh sets it together with --speculative-config)
  MUSE_STATS_FILE       JSON of the counters below, rewritten every few seconds
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from .sampling_ref import MAX_TOP_K, VOCAB
from .speculator import Answer, Speculator

GENERATOR = "models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator:Generator"
KV_POOL_TOKENS = 1048576
STATS_EVERY_S = 10.0


@dataclass
class SamplingRows:
    temperature: np.ndarray  # fp32 [B]; 0 = greedy
    top_k: np.ndarray  # int32 [B], 1..MAX_TOP_K
    top_p: np.ndarray  # fp32 [B]
    seed: np.ndarray  # uint64 [B]


@dataclass
class PrefillRow:
    tokens: np.ndarray  # int32 [end]
    start: int
    end: int
    blocks: np.ndarray  # int32 [ceil(end / block)]
    sample: bool
    params: tuple[float, int, float] | None  # temperature, top_k, top_p
    seed: int
    slot: int


@dataclass
class DecodeStep:
    batch: int
    inputs: tuple[np.ndarray, np.ndarray] | None
    table: np.ndarray
    dirty: list[tuple[int, int, int]]
    sampling: SamplingRows | None
    device_sampling: bool


def source_hash() -> str:
    """Of the model's sources as they are on disk now. In a checkout shared with others a commit's hook can take
    unstaged edits away for seconds, so a server may load other code than the tree shows: launch.sh compares."""
    h = hashlib.sha256()
    root = Path(__file__).parent
    for p in sorted(q.relative_to(root).as_posix() for q in root.rglob("*") if q.suffix in (".py", ".cpp", ".hpp")):
        h.update((root / p).read_bytes())
    return h.hexdigest()[:16]


SOURCE_AT_IMPORT = source_hash()


def place(blocks):
    """vLLM's block ids -> the device's: the same 8 blocks in every row of the banks (bank = id % 8, kv.py), turned by a hash of the row.
    Users that decode side by side get their blocks in turns; once recycled, a prompt's blocks are every 8th or 16th of the pool, which is
    one bank, and the KV reads wait for it: 17.0 -> 21.1 ms per step for 8 users at 32K (tests/test_kv_banks.py). One to one; 0 stays 0."""
    b = np.asarray(blocks, np.int64)
    turn = ((b >> 3) * 0xF23554BD & 0xFFFFFFFF) >> 29
    return ((b & ~7) + ((b + turn) & 7)).astype(np.int32)


def placed(pool):
    """place() of every id of a pool; the ids after its last whole group of 8 stay, else some would leave the pool"""
    ids = np.arange(pool, dtype=np.int32)
    ids[: pool // 8 * 8] = place(ids[: pool // 8 * 8])
    return ids


def generator_class():
    module, name = os.environ.get("MUSE_GENERATOR", GENERATOR).split(":")
    return getattr(importlib.import_module(module), name)


class Stats:
    """Served-step counters: the plugin does not log which steps the host sampled."""

    def __init__(self):
        self.c = dict.fromkeys(
            "decode_steps host_sampled_steps decode_tokens host_sampled_tokens reloads table_ranges prefill_calls "
            "prefill_rows prefill_tokens realigned_tokens host_sampled_prefills "
            # cycles on the device, requests in them, tokens they gave; the plugin's steps they answered; starts from host state;
            # verifies done one position at a time; tokens of a stream that had no room for a cycle
            "spec_cycles spec_users spec_tokens spec_steps spec_reloads spec_by_steps spec_switches spec_narrow spec_single_tokens".split(),
            0,
        )
        self.prefill_s = 0.0
        self.path = os.environ.get("MUSE_STATS_FILE")
        self._last, self._seen = time.monotonic(), None

    def add(self, **kw):
        for k, v in kw.items():
            self.c[k] += int(v)

    def report(self, force=False):
        now = time.monotonic()
        if (not force and now - self._last < STATS_EVERY_S) or self.c == self._seen:
            return
        self._last, self._seen = now, dict(self.c)
        c = self.c
        share = c["host_sampled_steps"] / max(1, c["decode_steps"])
        logger.info(
            "MUSE_STATS host-sampled decode steps {}/{} ({:.2%}) {}",
            c["host_sampled_steps"], c["decode_steps"], share, json.dumps({**c, "prefill_s": round(self.prefill_s, 3)}),
        )  # fmt: skip
        if self.path:
            tmp = f"{self.path}.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump({"time": time.time(), **c, "prefill_s": self.prefill_s, "host_sampled_share": share}, f)
            os.replace(tmp, self.path)


class _Capabilities(dict):
    """model_capabilities; `fabric_config` belongs to the model class and is looked up only when the plugin asks."""

    def get(self, key, default=None):
        if key == "fabric_config":
            return getattr(generator_class(), "fabric_config", default)
        return super().get(key, default)


class MuseGlimmerForCausalLM:
    decode_input_update_contract = 1
    model_capabilities = _Capabilities(
        supports_chunked_prefill=True,
        supports_prefix_caching=True,
        supports_async_decode=True,
        supports_sample_on_device=True,
        supports_prefill_sampling_mask=True,
        max_device_top_k=MAX_TOP_K,
        # Penalties, logprobs, min_p, grammars and logit bias are sampled on the host from the full logits.
        supports_device_penalties=False,
        host_resume_sampling_history=True,
        # Speculation (used only when the launch asks for it): the model drafts, verifies and accepts on the device.
        supports_spec_decode=True,
        spec_requirements=["device_propose"],
        spec_ids_are_sampled=True,
        spec_last_positions=True,
        spec_serves_logit_bias_min_p=True,  # such a request takes no drafts and is sampled on the host
        supports_async_spec_decode=True,
    )
    SPEC_K = ((1, 15), (2, 7), (8, 3), (16, 1))  # drafts by users: 16 rows in all, from 5 users on 32

    # vLLM inspects this protocol before the TT loader takes over; nothing calls it.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("served through prefill_forward / decode_forward")

    def forward(self, input_ids, positions, **kwargs):
        raise NotImplementedError("served through prefill_forward / decode_forward")

    def compute_logits(self, hidden_states, **kwargs):
        raise NotImplementedError("served through prefill_forward / decode_forward")

    # ---- setup
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        if tt_data_parallel != 1 or mesh_device.get_num_devices() != 4:
            raise ValueError("Muse-Glimmer-1.5-30B serves on one 1x4 mesh (MESH_DEVICE=P300x2)")
        self = cls()
        self.max_batch, self.max_seq_len = int(max_batch_size), int(max_seq_len)
        self.gen = generator_class().build(
            hf_config, mesh_device, max_batch=self.max_batch, max_seq_len=self.max_seq_len
        )
        sizes = tuple(sorted(b for b in self.gen.decode_batch_sizes if b <= self.max_batch))
        if not sizes or sizes[-1] != self.max_batch:
            raise ValueError(f"max_num_seqs {self.max_batch} is not a decode batch size {self.gen.decode_batch_sizes}")
        self.tt_supported_decode_batch_sizes = sizes
        self.stats = Stats()
        self.kv = None
        self.slot_seed = [secrets.randbits(64) for _ in range(self.max_batch)]
        return self

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        k = max(k for _, k in cls.SPEC_K)
        if requested_k < k:
            return SpecReject(f"the drafter's block is {k + 1} tokens", (k,))
        rows = [e for e in cls.SPEC_K if e[0] < max_num_seqs]
        rows += [(max_num_seqs, next((d for n, d in cls.SPEC_K if n >= max_num_seqs), 0))]
        return SpecPlan(
            effective_k=k, lanes_per_request=1, extra_bytes_per_seq=0,
            extra_bytes_per_token=4 * 5 * 2 * 34816 // 128,  # five layers, two heads per chip
            accept_modes=("argmax_ids", "logits"), drafter_state="internal", supports_narrow_decode=True, k_by_rows=tuple(rows),
        )  # fmt: skip

    @classmethod
    def get_max_tokens_all_users(cls, max_model_len=None, **kwargs):
        # Read before the model loads, so it cannot be measured here: the default is what fits next to the weights,
        # and allocate_kv fails at startup if it does not.
        pool = int(os.environ.get("MUSE_KV_POOL_TOKENS", KV_POOL_TOKENS))
        if max_model_len and pool < max_model_len:
            raise ValueError(f"KV pool of {pool} tokens is below max_model_len {max_model_len}")
        return pool

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        """Every layer fully paged, sliding ones too: one group, one block table, native prefix caching."""
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        cfg = vllm_config.model_config.hf_text_config
        spec = FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=cfg.num_key_value_heads,
            head_size=cfg.head_dim,
            dtype=torch.bfloat16,
        )
        return {f"model.layers.{i}.self_attn": spec for i in range(cfg.num_hidden_layers)}

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        shapes = {tuple(shape) for shape, _, _ in per_layer_specs}
        if len(shapes) != 1 or len({i for _, _, i in per_layer_specs}) != len(per_layer_specs):
            raise ValueError(f"one uniform KV group expected, got {shapes}")
        blocks, heads, self.block, dim = shapes.pop()
        if (heads, dim) != (1, 128) or self.block % self.gen.prefill_align:
            raise ValueError(f"unexpected KV shape {(blocks, heads, self.block, dim)}")
        width = min(-(-self.max_seq_len // self.block), blocks)
        self.table = np.zeros((self.max_batch, width), np.int32)  # what the device's table holds (ids of place())
        self.positions = np.full(self.max_batch, -1, np.int64)  # the device's positions
        self.gen.allocate_kv(blocks, self.block, width)
        self.placed = placed(blocks)
        self.kv = (blocks, self.block)
        self.spec = None
        if os.environ.get("MUSE_SPECULATE") == "1":
            self.spec = Speculator(self.gen, blocks, self.block, width, self.max_seq_len, self.stats)
        logger.info("Muse KV pool: {} blocks of {} = {} tokens, table width {}", blocks, self.block,
                    blocks * self.block, width)  # fmt: skip
        return self.kv

    def warmup_model_prefill(self, kv_cache, enable_trace, **kwargs):
        self.gen.warmup_prefill(bool(enable_trace))

    def warmup_model_decode(self, kv_cache, enable_trace, **kwargs):
        self.gen.warmup_decode(bool(enable_trace))
        if enable_trace:
            logger.info("MUSE_SOURCE loaded {} warmed up {}", SOURCE_AT_IMPORT, source_hash())

    # ---- prefill
    def _seed(self, slot, requested):
        """The seed of the request in `slot`: its own, or one drawn when the request was (re)admitted."""
        return (self.slot_seed[slot] if requested is None else int(requested)) & 0xFFFFFFFFFFFFFFFF

    def prefill_forward(
        self, tokens, page_table, kv_cache, prompt_lens, start_pos, empty_slots=None, sampling_params=None,
        prefill_sampling_mask=None, enable_trace=True, **kwargs,
    ):  # fmt: skip
        unknown = {k for k, v in kwargs.items() if v is not None}
        if unknown:
            raise TypeError(f"unsupported prefill inputs {sorted(unknown)}")
        n = len(prompt_lens)
        slots = list(range(n)) if empty_slots is None else [int(s) for s in empty_slots]
        mask = [True] * n if prefill_sampling_mask is None else list(prefill_sampling_mask)
        on_device = sampling_params is not None
        tokens, table = np.asarray(tokens), np.asarray(page_table)
        rows, moved = [], 0
        for i, slot in enumerate(slots):
            start, end = int(start_pos[i]), int(prompt_lens[i])
            if not 0 <= start < end <= self.max_seq_len:
                raise ValueError(f"prefill range {start}..{end} outside the context {self.max_seq_len}")
            # A chunk may start anywhere (two prompts sharing a step's budget). Going back to the alignment stays in
            # this request's own unfinished block, since a prefix hit always starts on a block boundary.
            aligned = start - start % self.gen.prefill_align
            moved += start - aligned
            self.slot_seed[slot] = secrets.randbits(64)
            seed = self._seed(slot, sampling_params.seed[i] if on_device else None)
            params = None
            if on_device:
                params = (sampling_params.temperature[i], sampling_params.top_k[i], sampling_params.top_p[i])
            blocks = self.placed[table[i, : -(-end // self.block)]]
            rows.append(
                PrefillRow(tokens[i, :end].astype(np.int32), aligned, end, blocks, bool(mask[i]), params, seed, slot)
            )
        # The rows run in this order, the ends of several in one chunk where none reads what another writes (tt/packing.py). A row may have a prefix hit on blocks that another row of this call writes (vLLM hashes a block once
        # it is scheduled) and the plugin puts new requests first: by their starts, the writer always comes before the reader.
        order = sorted(range(n), key=lambda i: rows[i].start)
        rows = [rows[i] for i in order]
        t0 = time.monotonic()
        if self.spec is None:
            out = self.gen.prefill(rows, on_device)
        else:
            with self.spec.lock:
                self.spec.disturbed()
                out = self.gen.prefill(rows, on_device)
                self.spec.prefilled(rows)
        out = [x for _, x in sorted(zip(order, out), key=lambda x: x[0])]
        self.stats.prefill_s += time.monotonic() - t0
        self.stats.add(
            prefill_calls=1, prefill_rows=n, prefill_tokens=sum(r.end - r.start for r in rows), realigned_tokens=moved,
            host_sampled_prefills=not on_device and any(mask),
        )  # fmt: skip
        self.stats.report()
        if on_device:
            return torch.tensor([[0 if t is None else int(t)] for t in out], dtype=torch.int64)
        logits = torch.zeros(n, 1, VOCAB, dtype=torch.float32)
        for i, x in enumerate(out):
            if x is not None:
                logits[i, 0] = torch.from_numpy(np.asarray(x, np.float32))
        return logits

    # ---- decode
    def _table_changes(self, new, batch):
        """Bring the mirror up to date for the live rows, up to the block each one writes -> changed ranges."""
        dirty = []
        for row in range(batch):
            pos = int(self.positions[row])
            if pos < 0:
                continue
            live = pos // self.block + 1
            old, cur = self.table[row, :live], self.placed[new[row, :live]]
            changed = np.flatnonzero(old != cur)
            if changed.size:
                a, b = int(changed[0]), int(changed[-1]) + 1
                old[a:b] = cur[a:b]
                dirty.append((row, a, b))
        return dirty

    def decode_forward(
        self, tokens, start_pos, page_table, kv_cache, *, reload_inputs=True, reload_page_table=False,
        reload_sampling_params=False, reset_sampling_state=False, sampling_params=None, slot_remap=None,
        enable_trace=True, read_from_device=True, prompt_tokens=None, output_tokens=None, num_valid_drafts=None,
        accepted_counts=None, spec_mode=None, one_by_one=False, **kwargs,
    ):  # fmt: skip
        unknown = {k for k, v in kwargs.items() if v is not None}
        if unknown:
            raise TypeError(f"unsupported decode inputs {sorted(unknown)}")
        if reload_inputs and reload_page_table:
            raise ValueError("reload_inputs already covers the page table")
        on_device = sampling_params is not None
        if not on_device and not reload_inputs:
            raise ValueError("a host-sampled decode must reload its inputs")
        batch = int(tokens.shape[0])
        if batch not in self.tt_supported_decode_batch_sizes:
            raise ValueError(f"decode batch {batch} is not one of {self.tt_supported_decode_batch_sizes}")
        if slot_remap is not None:
            self.slot_seed = [self.slot_seed[int(j)] for j in slot_remap]
        if spec_mode is not None:
            return self._verify(tokens, start_pos, page_table, num_valid_drafts, spec_mode, sampling_params)
        if self.spec is not None and on_device and reload_inputs and not one_by_one:
            # The stream's next token, on the host: the plugin then proposes, and verifies from the next step on.
            block = np.asarray(tokens).reshape(batch, 1), np.asarray(start_pos).reshape(batch, 1)
            a = self._stream(*block, page_table, np.zeros(batch, np.int32), sampling_params)
            if a is not None:
                self.stats.add(decode_steps=1, decode_tokens=len(a.asked), reloads=1)
                self.stats.report()
                # Waiting for the answer here would hold back what the engine has not sent yet: after a prefill, the first token.
                return self.process_decode_output_host(_Pending(a)) if read_from_device else _Pending(a, started=True)
        inputs = None
        if reload_inputs:
            pos = np.asarray(start_pos).reshape(-1).astype(np.int64)
            self.positions[:] = -1
            self.positions[:batch] = pos
            inputs = (np.asarray(tokens).reshape(-1).astype(np.int32), pos.astype(np.int32))
        # A row entering a new block is compared whatever the plugin's flag says: that table entry must be right.
        entering = self.positions[self.positions >= 0] % self.block == 0
        changed = reload_inputs or reload_page_table or entering.any()
        dirty = self._table_changes(np.asarray(page_table), batch) if changed else []
        sampling = None
        # (with speculation at every reload: the speculator may have used the 1-row lane since)
        if on_device and (reload_sampling_params or reset_sampling_state or (reload_inputs and self.spec is not None)):
            sampling = SamplingRows(
                np.asarray(sampling_params.temperature, np.float32),
                np.asarray(sampling_params.top_k, np.int32),
                np.asarray(sampling_params.top_p, np.float32),
                np.array([self._seed(r, s) for r, s in enumerate(sampling_params.seed)], np.uint64),
            )
        out = self._plain(DecodeStep(batch, inputs, self.table, dirty, sampling, on_device))
        live = self.positions >= 0
        self.positions[live] += 1
        self.stats.add(
            decode_steps=1, host_sampled_steps=not on_device, decode_tokens=live.sum(), reloads=reload_inputs,
            host_sampled_tokens=0 if on_device else live.sum(), table_ranges=len(dirty),
        )  # fmt: skip
        self.stats.report()
        if read_from_device:
            return self.process_decode_output_host(out, is_tokens=on_device)
        return _Pending(out)

    def _plain(self, step):
        if self.spec is None:
            return self.gen.decode(step)
        with self.spec.lock:
            self.spec.disturbed()
            return self.gen.decode(step)

    # ---- speculation
    def _stream(self, tokens, positions, page_table, valid, sampling_params):
        """the step's rows as an Answer of the speculator; None: they must be decoded plainly"""
        live = np.flatnonzero(positions[:, 0] >= 0)
        if not 0 < len(live) <= self.spec.max_users:
            return None
        drafts = [tokens[r, 1 : 1 + int(valid[r])].tolist() for r in live]
        sp = sampling_params
        params = [(float(sp.temperature[r]), int(sp.top_k[r]), float(sp.top_p[r]), self._seed(r, sp.seed[r])) for r in live]
        table = np.asarray(page_table)
        blocks = np.zeros((len(live), self.table.shape[1]), np.int32)
        w = min(blocks.shape[1], table.shape[1])
        blocks[:, :w] = self.placed[table[live, :w]]
        streams = self.spec.begin(tokens[live, 0], positions[live, 0], blocks, params, drafts)
        if streams is None:
            return None
        asked = [(int(r), s, int(positions[r, 0]), d) for r, s, d in zip(live, streams, drafts)]
        return Answer(len(tokens), asked, tokens.shape[1])

    def _verify(self, tokens, positions, page_table, valid, mode, sampling_params):
        from vllm_tt_plugin.spec_decode import VerifyOutput

        tokens, positions, valid = (np.asarray(x) for x in (tokens, positions, valid))
        ids = mode == "argmax_ids"
        if ids and self.spec is not None and sampling_params is not None:
            a = self._stream(tokens, positions, page_table, valid, sampling_params)
            if a is not None:
                self.stats.add(decode_steps=1, decode_tokens=len(a.asked), reloads=1)
                self.stats.report()
                return VerifyOutput(mode, argmax_ids=_Pending(a, started=True))
        # A request joined that no cycle can serve (host sampling, a ninth user): the block one position at a time, once.
        # ids without sampling parameters: every row is greedy, but the step is the host's (min_tokens, say); the ids are the argmax then.
        drawn, steps, (batch, width) = ids and sampling_params is not None, [], tokens.shape
        for j in range(1 + int(valid[positions[:, 0] >= 0].max())):
            pos = np.where((positions[:, 0] >= 0) & (j <= valid), positions[:, j], -1)
            x = self.decode_forward(torch.from_numpy(np.where(pos >= 0, tokens[:, j], 0)), torch.from_numpy(pos), page_table, self.kv,
                                    reload_inputs=True, reload_sampling_params=drawn, reset_sampling_state=drawn,
                                    sampling_params=sampling_params if drawn else None, one_by_one=True)  # fmt: skip
            steps.append(x.argmax(-1) if ids and not drawn else x)
        self.stats.add(spec_by_steps=1)
        out = torch.zeros((batch, width, *([] if ids else [VOCAB])), dtype=torch.int32 if ids else torch.float32)
        for j, x in enumerate(steps):
            out[:, j] = x[:, 0]
        return VerifyOutput(mode, **{"argmax_ids" if ids else "logits": out})

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None, last_positions=None):
        from vllm_tt_plugin.spec_decode import DraftOutput

        rows = len(committed_tokens)
        ids, n = torch.zeros((rows, num_drafts), dtype=torch.int32), torch.zeros(rows, dtype=torch.int32)
        if self.spec is not None:  # rows the speculator does not know get none
            tok, pos, count = (np.asarray(x) for x in (committed_tokens, committed_positions, accepted_counts))
            for r in range(rows):
                c = int(count[r]) - 1
                if c >= 0 and pos[r, c] >= 0:
                    d = self.spec.offer(r, int(pos[r, c]), int(tok[r, c]), num_drafts, None if last_positions is None else int(last_positions[r]))
                    ids[r, : len(d)], n[r] = torch.tensor(d, dtype=torch.int32), len(d)
        return DraftOutput(ids, n)

    # ---- reading
    def read_decode_output(self, out, async_read=False):
        if isinstance(out, torch.Tensor) or (isinstance(out, _Pending) and isinstance(out.handle, Answer)):
            return (out, []) if async_read else out  # on the host already, or waited for when it is read
        host, events = self.gen.read_start(out.handle)
        out = _Pending(host, started=True)
        return (out, events) if async_read else out

    def process_decode_output_host(self, out, is_tokens=False):
        if isinstance(out, torch.Tensor):
            return out
        if isinstance(out, _Pending) and isinstance(out.handle, Answer):
            return torch.from_numpy(self.spec.answer(out.handle))
        if not isinstance(out, _Pending):
            out = _Pending(out)
        host = out.handle if out.started else self.gen.read_start(out.handle)[0]
        x = self.gen.read_finish(host)
        if is_tokens:
            return torch.from_numpy(np.asarray(x, np.int64)).reshape(-1, 1)
        return torch.from_numpy(np.array(x, np.float32)).reshape(-1, 1, VOCAB)

    def release_persistent_capture(self):
        self.stats.report(force=True)
        self.gen.close()


@dataclass
class _Pending:
    """A submitted decode's output; opaque to the plugin."""

    handle: object
    started: bool = False

    @property
    def host_answered(self) -> bool:
        """the plugin's mark of an ordinary decode the speculator answers (SPEC_DECODE_CONTRACT.md 4d)"""
        return isinstance(self.handle, Answer)
