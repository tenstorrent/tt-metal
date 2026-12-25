# Hy4.1-flash: what the device generator must implement for vLLM

Pinned stack: vllm-tt-plugin 5731313 (`bringup-base`), vLLM 0.32.0. Everything here was read from that code unless
marked **measured** (host-only microbenchmarks) or **to verify** (needs the running server, deliverables 2-4).

Two layers:

- **Adapter** (`tt/generator_vllm.py`, serving side): speaks the plugin's interface. Owns token history, the
  row/slot mapping, page-table diffs, the snapshot index and the hit cap, sampling-parameter normalisation,
  output handles and accounting.
- **Backend** (the device model): speaks the smaller interface of section 2. It never sees vLLM objects.

If you only write the device model, read sections 1, 2, 3 and 9. Sections 4-8 are the plugin's rules behind them.

## 1. Decisions that shape the device programs

| Item | Recommendation | Why |
|---|---|---|
| KV block | **256 tokens** (128 also possible; the backend's plan sets it) | Multiple of 4 chips x 32 rows, so one page table serves all chips (64 tokens per chip per block). Multiple of 4, so the compressed indexer has no partial group at a block edge. A 1M request has 4096 table entries (16 KB; 16 users 256 KB) against 8192 at 128. 512 needs a ring larger than 1024. |
| Pool | plan for 2,097,152 tokens (8192 blocks) + 1 block per user | 16 x 131072 exactly. Floor from run_spec: 1,048,576. |
| Sliding-window ring | **1024 positions** per layer and slot, not 512 | A snapshot must lie on a block edge, up to 255 tokens behind the last token, plus 1-2 overrun steps, plus 511 of window: at most 772. With 512 the window at the edge is already overwritten. |
| Slots | 16 physical slots, addressed through an index input (`slot_index[row]`) | The plugin renumbers slots whenever a request ends. With an index, a renumbering is a host table update; without it, rings must be copied. It also lets a batch-1 program serve any slot. |
| Decode batches | **1 and 16** | Batch 1 is the speed gate. Add 4 only if measured step time at 4 is clearly below 16. Results must not depend on the bucket or the row (section 7). |
| Prefill chunk | one fixed grid size C, a multiple of the block; start with **2048** | See section 6 for how C sets TTFT and the decode rate under load. One request per prefill call. |
| Sampler | full vocabulary (120832) on device: greedy and temperature, no top-k/top-p | The card's sampling (0.9, top_p 1, top_k -1) then stays on device. Everything else falls back to the host (section 7). |
| Steady decode | the device feeds itself: token, position, RNG counter **and the n-gram history** | On steady async steps the host has not seen the previous token yet. The n-gram host thread must take each token from the device, not from the plugin. |
| Command queues | design for **one** | The plugin opens the mesh without `num_command_queues`. |

## 2. Backend interface (proposal for `tt/backend_api.py`)

```python
@dataclass(frozen=True)
class BackendPlan:            # host only; computed before the mesh is opened
    slots: int                # 16
    kv_block: int             # 256
    pool_tokens: int          # without the plugin's extra block per user
    max_len: int              # 1048576
    prefill_chunk: int        # C
    decode_buckets: tuple     # (1, 16)
    ring: int                 # 1024
    snapshots: int            # snapshot entries in device DRAM

@dataclass(frozen=True)
class Sampling:               # one row
    temperature: float        # 0.0 = greedy
    seed: int                 # always set, signed 64 bit; the adapter draws one for unseeded requests

class Backend(ABC):
    @classmethod
    def plan(cls, hf_config, num_chips, max_len, slots) -> BackendPlan: ...
    def __init__(self, mesh, hf_config, plan): ...
    def allocate(self, num_blocks): ...              # paged latents + indexer keys, rings, snapshots
    def warmup(self, trace: bool): ...               # called with False, then True; see section 8

    def write_pages(self, slot, first_col, blocks): ...
        # int32 block ids for table columns first_col.. of this slot; only changes are sent

    def prefill(self, slot, tokens, start, end, want, sampling): ...
        # tokens: int32 ids of positions start-2 .. end-1 (pad id 120002 before position 0)
        # start: multiple of kv_block; end-start <= C. An end off the grid is the end of the sequence
        #        or, rarely, a block edge.
        # want: "none" | "token" | "logits"; token/logits are for the token that follows position end-1
        # returns None, int, or float32 [120832]. Blocks until done. Touches no other slot.

    def decode(self, step: DecodeStep) -> handle: ...    # non-blocking
    def read_begin(self, handle) -> (host_handle, events): ...
    def read_end(self, host_handle) -> Tensor: ...   # tokens int32 [B] or logits float32 [B,120832]

    def snapshot_save(self, slot, pos, snap): ...    # window [pos-511, pos) of all 30 layers -> entry snap
    def snapshot_load(self, snap, slot, pos): ...    # the reverse; the next prefill starts at pos
    def release(self, slot): ...
    def close(self): ...                             # mesh still open

@dataclass
class DecodeStep:
    bucket: int                       # B, 1 or 16
    want: str                         # "token" | "logits"
    reload: Optional[Reload]          # None = steady step: use only device-resident state

@dataclass
class Reload:                         # row-aligned, length B
    slot_index: Tensor                # physical slot per row
    position: Tensor                  # position at which `last3[:, -1]` is consumed; -1 = inactive row
    last3: Tensor                     # int32 [B,3]: ids at position-2, position-1, position
    sampling: list[Sampling]
```

Rules for the backend:

1. A decode step consumes the token at `position`, writes that position's latents, indexer key and ring entry, and
   samples the token for `position + 1`. The next steady step consumes that sample at `position + 1`.
2. An inactive row (-1) must write nothing anywhere.
3. After `decode` with `want="logits"` the host samples and **every** following step carries a `Reload`.
4. `write_pages` is ordered with programs: it applies to the next submitted program, never to one in flight.
5. Up to two decode steps are outstanding. `snapshot_save`, `snapshot_load`, `release` and `prefill` may be submitted
   behind them and must be ordered after them (one command queue gives this).
6. The random draw depends only on (seed, position of the sampled token): not on row, slot, bucket or step count.
   All 64 seed bits count. `prefill` and `decode` use the same sampler.
7. A position may be rewritten after a re-seat or preemption; the ring is addressed by position modulo its size.
8. If the indexer keeps a partial group between multiples of 4, it is per-slot state. It is empty at block edges, so
   snapshots need not hold it. Storing the raw per-token key instead removes the case.
9. `events` may be an empty list if tokens arrive by another path; then `read_end` waits by itself.

## 3. State that KV blocks do not hold

vLLM shares the paged latents by itself. A hit of m tokens is usable only if the rings at position m can be restored.

**Where snapshots are taken** (adapter decides, backend copies), all on block edges:

- prompt end: `floor((P - 1) / 256) * 256`, P the prompt length. Without tools the template drops earlier reasoning, so
  the next turn shares exactly the previous prompt, including its `<think:opensource>` (**measured** with the tokenizer).
- request end: the last edge at or below the written length, taken in `release_request`. With tools the reasoning is
  kept, so the next turn continues from here. The same snapshot serves resumption after preemption.
- during long prompts: at chunk ends every 16384 tokens (tunable), for shared prefixes that diverge later.

**Key**: chained hash of the token ids per block. **Store**: LRU in device DRAM first. At 35 MB a snapshot is about
9 MB per chip, so 64 entries cost about 0.6 GB per chip, and a copy is DRAM to DRAM. A host tier crosses PCIe on
the only command queue and stalls decoding; add it only if hit rates demand it.

**How the hit is capped**: with `prefix_cache_recurrent_state_in_model`, the plugin calls
`vllm_tt_plugin.prefix_hit_clip(token_ids, n) -> m` in the scheduler. The adapter registers it at construction.

- m must be a block multiple; m >= n keeps the hit, m <= 0 drops it. n is at most `floor((len - 1) / block) * block`.
- It runs again at every scheduling attempt of a waiting request, so it must be cheap and have no side effects except
  protecting the entry it promised. **Measured**: hashing 1,048,576 ids per 256-block takes 12 ms, 32768 ids 0.4 ms;
  the adapter caches the result per request.
- The promise is redeemed by a `prefill_forward` whose `start_pos` is m, possibly one step later. A missing entry then
  is an error, never a silent recompute.
- The hook lives in the engine process, so it needs the in-process executor (`uni`, the default for one worker).
- Block eviction and snapshot eviction are independent. A snapshot without blocks does no harm; blocks without a
  snapshot are clipped.

**Fallback without a snapshot**: the rings can be rebuilt exactly by replaying the last 30 x 511 = 15,330 tokens against
the paged latents without writing them. The scheduler would count this as a few tokens, so it would stall all decoders.
Not planned; clipping to an older snapshot is the default.

**n-gram history**: `decode_forward` gives only the last token. The adapter keeps every slot's ids (from prefill
`tokens`, prefill results and decode results) and passes the last three on each reload.

## 4. Plugin calls the adapter answers

Registration: the plugin prefixes the architecture with `TT`; map it with
`TT_MODEL_CLASS_OVERRIDES="TT<Arch>=models.autoports.tencent_hy4_1_flash.tt.generator_vllm:<Class>"`. The log must show
`Applied TT_MODEL_CLASS_OVERRIDES`, in the engine process too.

| Call | Semantics |
|---|---|
| `initialize_vllm_model(hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None)` | classmethod; returns the adapter |
| `get_max_tokens_all_users(model_name, num_devices, tt_data_parallel, max_model_len, max_num_seqs) -> int` | classmethod, before the model exists. The plugin adds one block per user and rounds up. Block 0 is vLLM's null block. Default without it: 131072. A `max_model_len` above the pool fails at startup. Nothing measures free DRAM: the number must be right. |
| `get_kv_cache_spec(vllm_config)` | classmethod; return one plain full-attention group. The default reads `sliding_window=512` from the config, which conflicts with MLA in vLLM. |
| `allocate_kv_cache(shape, dtype, num_layers)` or `allocate_kv_cache_per_layer(specs)` | only `shape[0]`, the block count, matters to us. The return value is opaque and comes back as `kv_cache`. |
| `prefill_forward(...)`, `decode_forward(...)` | sections 5 and 6 |
| `read_decode_output(out, async_read=True) -> (host, events)` | right after submission |
| `process_decode_output_host(host, is_tokens)` | after `ttnn.event_synchronize` on each event; may run on another thread, so the adapter locks its bookkeeping. Tokens `[B]` or `[B,1]`, logits `[B,1,120832]`. Skipped if `out` already is a host tensor, so return a wrapper. On synchronous steps it receives the raw `decode_forward` result. |
| `note_state_slots_moved({old: new})` | after a decode with a remap was accepted; information only, do not move again |
| `release_request(slot)` | request finished, aborted **or preempted** (no way to tell). Called at the start of the next step, before the slot is reused. |
| `release_persistent_capture()` | shutdown, mesh still open |

**Page table**: int32 `[rows, W]`, W = `max_model_len / block` (4096). Entry `[r, j]` is the physical block of positions
`256j .. 256j+255`; unused entries are 0. The plugin always passes the full table; the adapter compares it with what
each slot has and sends changes only (one entry per user every 256 tokens). Blocks from a prefix hit are shared and
read-only; writes start at `start_pos`. **Measured** build plus compare for 16 users: 0.06 ms (block 256), 0.09 ms (128).

## 5. Decode

`decode_forward(tokens [B,1], start_pos [B], page_table, kv_cache, enable_trace, read_from_device=False, slot_remap,
sampling_params, prompt_tokens, output_tokens, reload_inputs, reload_page_table, reload_sampling_params,
reset_sampling_state)`

- B is the smallest entry of the instance attribute `tt_supported_decode_batch_sizes` that holds the active requests.
  Active rows come first; padding rows have `start_pos = -1`.
- `slot_remap`: int32 over all 16 slots, also at B = 1. Slot i takes over the state of slot `remap[i]`. Absent means
  identity. Apply once, before the step. In our design: `physical = physical[remap]`, seeds and history likewise.
- `sampling_params` is present only when the device samples. Absent means return logits.
- The class sets `decode_input_update_contract = 1`; the adapter must refuse the older `reset_batch` argument.

| Situation | reload_inputs | reload_page_table | reload_sampling_params | reset_sampling_state |
|---|---|---|---|---|
| First decode after any prefill; a request joined, left or resumed; sampling moved between host and device | yes | implied | yes | yes |
| Steady, device sampled | no | only if the table changed | no | no |
| Host sampled | every step | implied | n/a | n/a |

On a reload, `start_pos` is the position where `tokens` is consumed. On a steady step `tokens` and `start_pos` are
**one step old and must be ignored entirely**. Before any reload the plugin has read back all outstanding steps, so the
history is complete. A finished request usually has one more step in flight: it writes one extra position, and its
token is dropped.

## 6. Prefill and sharing the device with decoding

`prefill_forward(tokens [R, max end], page_table, kv_cache, enable_trace, prompt_lens, start_pos, empty_slots,
prefill_sampling_mask, original_prompt_lens, sampling_params)`

- `tokens` holds the history from position 0. Row r computes `[start_pos[r], prompt_lens[r])`; `prompt_lens` is the
  absolute **end of this chunk**, not the prompt length.
- `empty_slots[r]` is the slot that receives the state; it need not equal r. `start_pos = 0` starts clean;
  `start_pos > 0` is either the next chunk of this slot or a hit that needs a snapshot. The adapter tells them apart by
  slot ownership and written length.
- `prefill_sampling_mask[r] = False` marks an intermediate chunk: write state, sample nothing, advance no RNG.
- After preemption, prompt **and** generated tokens are replayed, so the end can exceed `original_prompt_lens[r]`.
- Returns host tensors synchronously: tokens `[R]` or logits `[R,1,120832]`.

A step is either prefill or decode, never both. Knobs, with their exact names:

| Knob | Setting | Effect |
|---|---|---|
| `--max-num-batched-tokens` | C | tokens per prefill step |
| `tt.prefill_chunk_alignment` (default 128) | C | partial chunks end on the grid; must not exceed the step budget |
| `tt.prefill_rows_per_step` (default 0, no cap) | 1 | one new prompt at a time gets the whole budget |
| `tt.decode_interleave_enabled` (true), `tt.decode_interleave_prefill_steps` (2), `tt.decode_interleave_decode_steps` (1) | true, 1, tune | N decode steps after every chunk |
| env `TT_PREFILL_WAIT_FOR_GRID=1` | on | no off-grid slivers from leftover budget |
| env `TT_DECODE_SLOT_ORDER=1` | on | rows return in slot order after a prefill, so remaps are mostly identity |

The `tt.*` keys go in `--additional-config '{"tt": {...}}'`.

With N decode steps per chunk, chunk time Tc, decode step Td and switching cost Ts:

    tokens/s per user = N / (Tc + N*Td + Ts)
    TTFT of a prompt of L tokens = ceil(L / C) * (Tc + N*Td + Ts)

Longest chunk that keeps 5 tokens/s, **for illustration** with Td = 40 ms and Ts = 15 ms (neither is measured on device):

| N | Tc at most | 32768 tokens at C = 2048 and that Tc |
|---|---|---|
| 1 | 145 ms | 3.2 s |
| 2 | 305 ms | 6.4 s |
| 4 | 625 ms | 12.8 s |

- Each switch back to decode rebuilds the batch from Python lists. **Measured** for 16 users: 8.6 ms with 32768-token
  histories, 33 ms with 131072. This is part of Ts, once per chunk.
- vLLM's `--long-prefill-token-threshold` cannot give "large chunk when idle, small under load": the plugin hides the
  decoding requests during the prefill pass, so vLLM sees one request and ignores the threshold.
- With `--max-num-seqs 16` and 16 users decoding, a new prompt **waits for a free slot**. The mixed-load case is then
  at most 15 decoding plus one in prefill (section 10, question 1).

## 7. Sampling

Routing is per step for the **whole batch**: one row that needs the host sends all rows there.

| Request feature | Where |
|---|---|
| temperature 0; temperature > 0 with top_p = 1 and top_k unset | device |
| top_p < 1, or a top_k that truncates (including 1) | host |
| presence, frequency, repetition penalty | host (declared unsupported on device) |
| logprobs, also `logprobs=0` | host on 4 chips, always |
| logit_bias, min_tokens, bad words, structured output, forced tool choice | host |
| min_p | host, unless `device_decode_min_p` is implemented |

A host step costs the full logits read-back, no overlap between steps, a full reload, and the sampler itself.
**Measured** sampler time, 8 threads: 16 users 25 ms (plain), 43 ms (top_p), 40 ms (top_k 50), 37 ms (penalties);
1 user 2-8 ms. Correct, but slow, so evals must send the card's sampling. The adapter counts decode steps by route.

What the 22 API tests ask of the device model:

- 32 concurrent requests with temperature 0.9, half with seed 0: all 16 of those must give the same 50 tokens while the
  batch fills and drains. So logits must not depend on bucket, row, slot or neighbours, bit for bit in practice.
- Repeating a seeded or greedy request must give the same text, and a sentence must be echoed exactly.
- Penalties, `top_k=1`, `top_p=0.01` and logprobs run through the host path, so `want="logits"` must work in
  both prefill and decode, at both buckets, from the first served build on.

## 8. Warm-up and capabilities

Order of calls: `warmup_model_prefill(enable_trace=False)`, `warmup_model_decode(enable_trace=False)`, then both again
with `enable_trace=True`. Every shape must be compiled in the first pass: all prefill lengths, both buckets, token and
logits output, page writes, snapshot save and load. Anything allocated or compiled after trace capture can corrupt a
trace; run the server once with `TT_METAL_TRACE_ALLOC_TRACKING=1`. The trace region defaults to 50,000,000 bytes
(`tt.trace_region_size`); `tt.l1_small_size` and `tt.worker_l1_size` also exist.

`model_capabilities`, identical on class and instance, real booleans:

```python
supports_chunked_prefill = supports_prefix_caching = prefix_cache_recurrent_state_in_model = True
preserve_prefill_state_slots = supports_prefill_sampling_mask = supports_original_prompt_lens = True
supports_sample_on_device = device_sampler_full_vocab = supports_async_decode = True
host_resume_sampling_history = supports_logprob_token_ids = reconcile_async_grammar_rows = True
supports_device_penalties = False   # the default is True
# not declared: max_device_top_k, supports_device_grammar, device_seeded_companions, device_decode_min_p
# "fabric_config": {"config": ttnn.FabricConfig....} only if the default FABRIC_1D is not wanted
```

Plugin option `sample_on_device_mode: "all"` puts prefill's first token on the device too.

## 9. Invariants the stand-in backend will check

The device backend may rely on the adapter for these; the stand-in raises on any violation.

1. Every position is written before it is read, and exactly once per seating of a request.
2. No write goes to a shared block, to block 0, or through a stale table entry.
3. `start` is a block multiple and equals the slot's written length or a loaded snapshot's position.
4. `last3` equals the true history on every reload; steady steps follow a step with the same bucket and rows.
5. A snapshot loads only under the token prefix it was saved for, and its window was intact when saved.
6. No slot is used after release without a new prefill.

## 10. Open questions, with recommendations

1. **"16 users decoding while new prompts arrive".** Recommend 16 slots and a closed loop of 16 users (15 decoding, one
   in prefill). Reading it as 16 decoding **plus** an arrival needs a 17th slot and a decode batch above 16.
2. **Block size.** Recommend 256. The device author may choose 128.
3. **Architecture name.** Recommend our own text-only architecture and config through `--hf-overrides`: transformers
   5.16.1 does not know `hy_v4_flash`, and the original name leads into the multimodal path. To verify at first launch.
4. **Sampler scope.** Recommend full vocabulary only, as above. Exact top-p on device (`max_device_top_k` with
   `supports_device_top_k_unset`) is worth it only if an eval must send top_p < 1.
5. **Second command queue.** Recommend one. A second needs a plugin change (a new option, which the plugin's AGENTS.md
   allows only on a person's explicit request).
6. **Chunk size by load.** Recommend one C for both. If the measured Tc makes TTFT and the 5 tokens/s target conflict,
   the fix is a small plugin change so that vLLM's existing threshold counts decoding requests; no new option needed.
7. **C and N.** Need the device's Tc(C), Td(16) and Ts. Please report Tc at 1024, 2048, 4096 and 8192 when available.
