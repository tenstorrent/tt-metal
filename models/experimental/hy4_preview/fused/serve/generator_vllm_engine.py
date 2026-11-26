# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview on the REAL engine as a vLLM model class for the Tenstorrent vLLM plugin: the prefill stack in
its workbench, the pool of frames, the fused decode model on pool frames through the rows' frame tables
(``fused/model/prefill_decode_model.py`` ``PrefillDecodeModel(pool_frames=)``: what ``board_engine.BoardEngine`` drives
for ``server.py --engine board``). Select it with

    TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_engine:HYV4EngineForCausalLM"

(``serve_vllm.sh`` does). ``generator_vllm.py`` beside this file is the decode-only class (prompts through decode steps).

Who owns what. vLLM owns the requests, the schedule and the KV BLOCKS; this class owns nothing but the device:

    a vLLM KV block        = a POOL FRAME (launch with --block-size 8192): block id b is pool frame b. A request's
                             page-table row is its conversation's frame list. vLLM's block pool allocates, frees and
                             evicts them; ``kv_store.manager.KvStore`` is not used here.
    prefix caching         = vLLM's block hashes: a later prompt that starts with a stored conversation gets that
                             conversation's FULL frames in its page table (read-only: a full block is never written
                             again) and its prefill starts at a multiple of 8,192. Our own store reuses on a 4,096
                             grid and continues a conversation inside its last frame: here the tokens above the last
                             full frame are prefilled again (half a frame = half a pass more per request on average).
    chunked prefill        = the stack's passes: --max-num-batched-tokens 4096 with the plugin's
                             ``prefill_chunk_alignment`` 4096 makes every prefill STEP one pass of one request
                             (4,096 tokens from a multiple of 4,096), or the short ends of several requests.
    1 prefill : k decode   = the plugin's ``decode_interleave_prefill_steps`` / ``decode_interleave_decode_steps``.

How the plugin's calls become the engine's six operations (engine.py ``Engine``):

    prefill_forward    per row, per pass: [copy_in of what the workbench does not hold of this conversation]
                       -> prefill_pass(start, end, ids) -> copy_out of the frames the pass wrote. For a row whose
                       chunk ends its prompt: write_tables binding a decode row to its frames and ONE decode pass of
                       the last prompt token at position n - 1 (as the serving loop does: "decode runs the last
                       prompt token itself"): its token (or logits) is the request's first output.
    decode_forward     [write_tables when a row's frame list changed] -> decode_pass of the live rows.
    copy_pool          not used: vLLM shares full frames between requests instead of copying them. The decode model
                       refuses a frame in the tables of two rows with different lists (decode_model.set_tables), so
                       rows that share frames run in SEPARATE passes of one step (tables rewritten between them):
                       correct, slower for those steps; it only happens while two requests with a common first frame
                       are both generating.

The workbench is one conversation's scratch: this class tracks per workbench frame which pool frame, at which
version, it equals (every write of a pool frame bumps its version: a copy_out, a decode pass's append), copies in
exactly the frames that are not current and copies out after every pass, so nothing lives only in the workbench.

Rows. The class is front-packed and holds no per-request state: a decode row is the batch row, its conversation is
its page-table row; ``slot_remap`` / ``empty_slots`` / ``release_request`` have nothing to move or free.

Sampling. The model's own choice is argmax (ids). With ``keep_logits`` in the model's arguments the pass's logits can
be read ([8, vocab] from DRAM, about 9 ms more a pass) and vLLM's host sampler serves temperature, top_p, penalties,
logprobs. Without it a step the plugin wants host-sampled (a sampled request, or a prefill step with an intermediate
chunk in it) gets ONE-HOT logits of the model's argmax: greedy whatever was asked, said once in the log.

Environment: HY4_VLLM_MODEL_ARGS (JSON keyword arguments of PrefillDecodeModel: layers, shared_layers, reserve_gb,
check_every, keep_logits, ...; max_positions defaults to --max-model-len rounded up to frames), HY4_VLLM_POOL_FRAMES
(the pool's frames = vLLM's KV blocks; required: the plugin sizes its block pool before the model exists),
HY4_VLLM_STATS (a JSON file the counters are written to, at most once a second).
"""

from __future__ import annotations

import importlib
import json
import os
import time

import torch
from loguru import logger

from models.experimental.hy4_preview.fused.serve.generator_vllm import MODEL_ARGS_ENV, MODEL_ENV, _ints, mesh_fabric

DEFAULT_MODEL = "models.experimental.hy4_preview.fused.model.prefill_decode_model:PrefillDecodeModel"
POOL_ENV, STATS_ENV = "HY4_VLLM_POOL_FRAMES", "HY4_VLLM_STATS"
FRAME = 8192  # positions of a pool frame (kv_store/frames.py FRAME_TOKENS) = the vLLM block size
ROWS = 8  # decode rows of a pass
_IGNORED = {"page_tables_per_layer", "prompt_tokens", "output_tokens", "finishing_slots", "rope_deltas_all_users"}


def pool_frames_env() -> int:
    value = os.environ.get(POOL_ENV)
    assert value, f"{POOL_ENV}: the pool's frames (the plugin sizes its KV block pool before the model is built)"
    return int(value)


class HYV4EngineForCausalLM:
    model_capabilities = {
        "supports_chunked_prefill": True,  # a chunk is a pass of the prefill stack
        "supports_prefix_caching": True,  # vLLM's blocks are the pool's frames
        "prefill_next_token_ids": True,  # (-1 marks a chunk that ends its prompt)
        "supports_sample_on_device": True,  # the model's argmax
        "max_device_top_k": 1,  # ... and nothing but argmax
        "supports_device_top_p_without_top_k": False,
        "supports_device_penalties": False,
        "supports_device_logprobs": False,
        "supports_device_grammar": False,
        "supports_async_decode": False,  # every decode carries the host's tokens, positions and page table
        "output_tokens_per_step": 1,
        "fabric_config": mesh_fabric(),
    }
    decode_input_update_contract = 1

    def __init__(self, model, max_batch_size: int, max_seq_len: int, pool_frames: int):
        assert getattr(model, "pooled", False), "PrefillDecodeModel(pool_frames=): the workbench + pool form"
        self.model = model
        self.rows, self.chunk, self.grid = int(model.rows), int(model.prefill_chunk), int(model.prefill_grid)
        self.pool_frames, self.bench_frames = int(model.pool_frames), int(model.bench_frames)
        self.max_positions = int(model.max_positions)
        assert self.pool_frames >= pool_frames, f"the pool has {self.pool_frames} frames, {POOL_ENV}={pool_frames}"
        assert 1 <= max_batch_size <= self.rows, f"--max-num-seqs {max_batch_size}: a pass has {self.rows} rows"
        assert max_seq_len <= self.max_positions, f"--max-model-len {max_seq_len}: a conversation holds {self.max_positions}"
        assert FRAME % self.grid == 0 and self.chunk <= FRAME
        self.max_batch_size, self.max_seq_len = int(max_batch_size), int(max_seq_len)
        self.supports_logits = bool(getattr(getattr(model, "dm", None), "supports_logits", False))
        self.model_capabilities = dict(type(self).model_capabilities)
        self.vocab = None
        self._version = [0] * self.pool_frames  # per pool frame: bumped by every write of it
        self._bench = {}  # workbench frame -> (pool frame, version) it equals
        self._tables = [[] for _ in range(self.rows)]  # the rows' frame lists as the device's tables hold them
        self._onehot_said, self._split = False, False
        self.count = {k: 0 for k in ("prefill_steps", "prefill_passes", "prefill_tokens", "decode_steps", "decode_passes", "first_token_passes", "rows_in_passes", "copy_in", "copy_out", "frames_copied", "tables", "split_steps", "logit_reads", "onehot_steps")}  # fmt: skip
        self.busy_s = {"prefill": 0.0, "decode": 0.0, "copy": 0.0, "tables": 0.0, "prefill_call": 0.0, "decode_call": 0.0}
        self._stats_path, self._stats_at, self._t0 = os.environ.get(STATS_ENV), 0.0, time.time()

    # ---- construction ------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        """The plugin's factory (loader.py): the model on the mesh the PLUGIN opened and will close."""
        assert tt_data_parallel == 1, f"one model on the whole mesh; tt_data_parallel={tt_data_parallel}"
        module, _, name = os.environ.get(MODEL_ENV, DEFAULT_MODEL).partition(":")
        factory = importlib.import_module(module)
        for part in name.split("."):
            factory = getattr(factory, part)
        args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
        frames = pool_frames_env()
        args.setdefault("max_positions", -(-int(max_seq_len) // FRAME) * FRAME)
        args.setdefault("pool_frames", frames)
        t0 = time.perf_counter()
        model = factory(mesh_device, **args)
        logger.info(
            f"HY4_VLLM engine class: model built in {time.perf_counter() - t0:.0f} s: pool {model.pool_frames} frames, "
            f"workbench {model.bench_frames} frames, {model.max_positions} positions a conversation, arguments {args}"
        )
        return cls(model, int(max_batch_size), int(max_seq_len), frames)

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name=None, num_devices=None, tt_data_parallel=1, max_model_len=0, max_num_seqs=1, **kwargs
    ):
        """The KV budget in tokens BEFORE the plugin's headroom (one block a sequence): the plugin's block pool then
        has exactly the pool's frames as block ids, block 0 (vLLM's null block) = pool frame 0, never used."""
        return (pool_frames_env() - int(max_num_seqs)) * FRAME

    def allocate_kv_cache(self, shape, dtype, num_layers):
        """shape = (num_blocks, heads, block_size, head_size): the blocks are the pool's frames, already allocated
        by the model. Checked here: the block size is a frame and every block id is a frame of the pool."""
        num_blocks, block_size = int(shape[0]), int(shape[2])
        assert block_size == FRAME, f"--block-size {block_size}: a KV block must be a pool frame ({FRAME} positions)"
        assert num_blocks <= self.pool_frames, f"{num_blocks} KV blocks for a pool of {self.pool_frames} frames"
        logger.info(f"HY4_VLLM engine class: {num_blocks} KV blocks of {block_size} positions on a pool of {self.pool_frames} frames")
        return [None] * int(num_layers)

    # ---- warmup and shutdown -----------------------------------------------------------------------------------
    def warmup_model_prefill(self, kv_cache=None, enable_trace=False, can_sample_on_device=False, **kwargs):
        """The model's constructor compiled and captured the stack's pass, the decode step and the copies."""

    def warmup_model_decode(self, kv_cache=None, enable_trace=False, max_batch_size=None, num_blocks=None, can_sample_on_device=False, **kwargs):  # fmt: skip
        """As above."""

    def release_persistent_capture(self):
        """TTModelRunner.shutdown, while the mesh is open: the model's traces, its registry on ttnn, the stack (the
        mesh itself is the plugin's to close: the model did not open it)."""
        self._write_stats(force=True)
        logger.info(f"HY4_VLLM engine class at shutdown: {json.dumps(self.stats())}")
        self.model.close()

    def release_request(self, slot):
        """Nothing to free: the request's frames are vLLM's blocks."""

    def note_state_slots_moved(self, moves):
        """Nothing moved: a decode row's conversation is its page-table row, written again when it differs."""

    # ---- the device ----------------------------------------------------------------------------------------------
    def _frames(self, page_row, need: int) -> list:
        """The conversation's pool frames from its page-table row: the allocated blocks (block 0 is vLLM's null
        block and the padding), at least ``need`` of them."""
        row = _ints(page_row)
        frames = []
        for block in row:
            if block == 0:
                break
            frames.append(block)
        assert len(frames) >= need, f"page table {row[: need + 1]}: {need} frames needed"
        assert all(0 < f < self.pool_frames for f in frames), (frames, self.pool_frames)
        return frames

    def _copy(self, name: str, pairs) -> None:
        t0 = time.perf_counter()
        getattr(self.model, name)(pairs)
        self.busy_s["copy"] += time.perf_counter() - t0
        self.count[name] += 1
        self.count["frames_copied"] += len(pairs)

    def _prefill_pass(self, frames, ids, start: int, end: int) -> None:
        """One pass of the stack for the conversation on ``frames``: tokens ids[start:end] at [start, end)."""
        assert start % self.grid == 0 and 0 < end - start <= self.chunk, (start, end)
        # the workbench must hold [0, start): copy in the frames that are not this conversation's current ones
        need = -(-start // FRAME)
        pairs = [(frames[j], j) for j in range(need) if self._bench.get(j) != (frames[j], self._version[frames[j]])]
        if pairs:
            self._copy("copy_in", pairs)
            for pool, j in pairs:
                self._bench[j] = (pool, self._version[pool])
        t0 = time.perf_counter()
        self.model.prefill_bench(ids, start, end)
        self.busy_s["prefill"] += time.perf_counter() - t0
        self.count["prefill_passes"] += 1
        self.count["prefill_tokens"] += end - start
        # ... and nothing stays only in the workbench: the frames the pass wrote go out at once
        written = list(range(start // FRAME, (end - 1) // FRAME + 1))
        for j in written:
            self._version[frames[j]] += 1
        self._copy("copy_out", [(j, frames[j]) for j in written])
        for j in written:
            self._bench[j] = (frames[j], self._version[frames[j]])

    def _passes(self, steps: dict, want_logits: bool):
        """One decode STEP: steps = {row: (frames, token, position)}. Rows whose frame lists share a frame without
        being equal cannot be in one pass (decode_model.set_tables): they are run in separate passes. Returns
        ({row: id}, {row: logits [V]} or None)."""
        if all(self._tables[row] == step[0] for row, step in steps.items()) and not self._split:
            groups = [steps]  # the tables as the last step left them: nothing to regroup, nothing to write
        else:
            groups = []  # each: {row: step}, no frame shared between two of its rows
            for row, step in steps.items():
                for group in groups:
                    if all(not (set(step[0]) & set(other[0])) for other in group.values()):
                        group[row] = step
                        break
                else:
                    groups.append({row: step})
        self._split = len(groups) > 1
        if self._split:
            self.count["split_steps"] += 1
        ids, logits = {}, ({} if want_logits else None)
        for group in groups:
            wanted = list(self._tables)
            for row in range(self.rows):
                if row in group:
                    wanted[row] = list(group[row][0])
                elif wanted[row] and (self._split or any(set(wanted[row]) & set(s[0]) for s in group.values())):
                    wanted[row] = []  # an idle row must not hold a frame of a live one under another list
            if wanted != self._tables:
                t0 = time.perf_counter()
                self.model.set_tables(wanted)
                self.busy_s["tables"] += time.perf_counter() - t0
                self.count["tables"] += 1
                self._tables = wanted
            order = sorted(group)
            t0 = time.perf_counter()
            out = self.model.decode([(row, group[row][1], group[row][2]) for row in order], want_logits)
            self.busy_s["decode"] += time.perf_counter() - t0
            self.count["decode_passes"] += 1
            self.count["rows_in_passes"] += len(order)
            got, lg = out if want_logits else (out, None)
            for k, row in enumerate(order):
                frames, _, position = group[row]
                self._version[frames[position // FRAME]] += 1  # the pass appended the row of ``position``
                ids[row] = int(got[k])
                if want_logits:
                    logits[row] = lg[row].to(torch.float32).clone()
                    self.count["logit_reads"] += 1
        return ids, logits

    def _step(self, steps: dict, host_sampled: bool):
        """A decode step for the plugin: ({row: id}, {row: logits [V] float32} or None). A host-sampled step of a
        model without logits answers with one-hot logits of the argmax."""
        if not host_sampled:
            return self._passes(steps, False)
        if self.supports_logits:
            ids, logits = self._passes(steps, True)
            self.vocab = int(next(iter(logits.values())).shape[-1])
            return ids, logits
        if not self._onehot_said:
            self._onehot_said = True
            logger.warning(
                "HY4_VLLM engine class: the plugin asked for logits (a sampled request, or a prefill step with an "
                "intermediate chunk) and the model was built without keep_logits: one-hot logits of the argmax are "
                "returned (greedy whatever the request asked)"
            )
        self.count["onehot_steps"] += 1
        ids, _ = self._passes(steps, False)
        logits = {}
        for row, token in ids.items():
            logits[row] = torch.full((self._vocab(),), -1e4, dtype=torch.float32)
            logits[row][token] = 1e4
        return ids, logits

    def _vocab(self) -> int:
        if self.vocab is None:
            self.vocab = int(os.environ.get("HY4_VLLM_VOCAB", "120832"))
        return self.vocab

    # ---- prefill -----------------------------------------------------------------------------------------------
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table=None, kv_cache=None, enable_trace=False, empty_slots=None, sampling_params=None, next_token_ids=None, **kwargs):  # fmt: skip
        """Row i: tokens[i, start_pos[i]:prompt_lens[i]] of the conversation on page_table[i]'s frames, as passes of
        the prefill stack. A row whose chunk ends its prompt (next_token_ids[i] < 0) then gets its first output
        from one decode pass of its last prompt token. Returns int32 ids [B] when the plugin samples on the device
        (``sampling_params``), else float32 logits [B, 1, V] (zeros for rows whose chunk is intermediate)."""
        unknown = set(kwargs) - _IGNORED
        if unknown:
            raise TypeError(f"prefill_forward: unsupported arguments {sorted(unknown)}")
        t_call = time.perf_counter()
        B = int(tokens.shape[0])
        starts, ends = _ints(start_pos, B), _ints(prompt_lens, B)
        final = [True] * B if next_token_ids is None else [t < 0 for t in _ints(next_token_ids, B)]
        slots = list(range(B)) if empty_slots is None else _ints(empty_slots, B)
        assert len(set(slots)) == B and all(0 <= s < self.rows for s in slots), f"empty_slots {slots}"
        firsts = {}
        for i in range(B):
            start, end = starts[i], ends[i]
            assert 0 <= start < end <= self.max_positions, f"row {i}: chunk [{start}, {end}) of {self.max_positions}"
            assert start % self.grid == 0, (
                f"row {i}: a chunk from {start}: the prefill stack starts at multiples of {self.grid} "
                f"(--block-size {FRAME}, tt.prefill_chunk_alignment {self.grid})"
            )
            frames = self._frames(page_table[i], -(-end // FRAME))
            ids = tokens[i, :end].tolist()
            position = start
            while position < end:
                if final[i] and position == end - 1:
                    break  # only the last prompt token is left: the decode pass below runs it
                stop = min(position + self.chunk, end)
                self._prefill_pass(frames, ids, position, stop)
                position = stop
            if final[i]:
                firsts[slots[i]] = (frames, int(tokens[i, end - 1]), end - 1)
        self.count["prefill_steps"] += 1
        on_device = sampling_params is not None
        ids, logits = {}, None
        if firsts:
            ids, logits = self._step(firsts, not on_device)
            self.count["first_token_passes"] += 1
        self.busy_s["prefill_call"] += time.perf_counter() - t_call
        self._write_stats()
        if on_device:
            assert all(final), "a device-sampled prefill step with an intermediate chunk"
            return torch.tensor([ids[slots[i]] for i in range(B)], dtype=torch.int32)
        out = torch.zeros(B, 1, self._vocab(), dtype=torch.float32)
        for i in range(B):
            if final[i]:
                out[i, 0] = logits[slots[i]]
        return out

    # ---- decode ------------------------------------------------------------------------------------------------
    def decode_forward(self, tokens, start_pos, page_table=None, kv_cache=None, enable_trace=False, read_from_device=True, slot_remap=None, sampling_params=None, reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False, **kwargs):  # fmt: skip
        """One step: row i runs tokens[i, 0] at start_pos[i] (-1: idle) on page_table[i]'s frames. Returns int32
        ids [B] when the plugin samples on the device, else float32 logits [B, 1, V]; idle rows are 0."""
        if "reset_batch" in kwargs:
            raise TypeError("decode_forward: reset_batch belongs to the reload contract's version 0; this class declares 1")
        unknown = set(kwargs) - _IGNORED
        if unknown:
            raise TypeError(f"decode_forward: unsupported arguments {sorted(unknown)}")
        if not reload_inputs:
            raise ValueError("decode_forward(reload_inputs=False): every pass takes the host's tokens and positions")
        t_call = time.perf_counter()
        B = int(tokens.shape[0])
        assert B <= self.rows, f"{B} decode rows for {self.rows} rows a pass"
        positions = _ints(start_pos, B)
        steps = {}
        for row, position in enumerate(positions):
            if position < 0:
                continue
            assert position < self.max_positions, f"row {row}: position {position} of {self.max_positions}"
            steps[row] = (self._frames(page_table[row], position // FRAME + 1), int(tokens[row, 0]), position)
        assert steps, "a decode without a live row"
        on_device = sampling_params is not None
        ids, logits = self._step(steps, not on_device)
        self.count["decode_steps"] += 1
        self.busy_s["decode_call"] += time.perf_counter() - t_call
        self._write_stats()
        if on_device:
            out = torch.zeros(B, dtype=torch.int32)
            for row, token in ids.items():
                out[row] = token
            return out
        out = torch.zeros(B, 1, self._vocab(), dtype=torch.float32)
        for row in ids:
            out[row, 0] = logits[row]
        return out

    # ---- counters ------------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        c, b = self.count, self.busy_s
        return {
            "t": time.time(),
            "up_s": round(time.time() - self._t0, 1),
            "count": dict(c),
            "busy_s": {k: round(v, 3) for k, v in b.items()},
            "prefill_pass_ms": round(1e3 * b["prefill"] / c["prefill_passes"], 2) if c["prefill_passes"] else None,
            "decode_pass_ms": round(1e3 * b["decode"] / c["decode_passes"], 2) if c["decode_passes"] else None,
            "rows_a_pass": round(c["rows_in_passes"] / c["decode_passes"], 2) if c["decode_passes"] else None,
            "pool_frames": self.pool_frames,
            "logits": self.supports_logits,
        }

    def _write_stats(self, force: bool = False) -> None:
        if not self._stats_path or (not force and time.time() - self._stats_at < 1.0):
            return
        self._stats_at = time.time()
        try:
            tmp = self._stats_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.stats(), f)
            os.replace(tmp, self._stats_path)
        except OSError:
            pass
