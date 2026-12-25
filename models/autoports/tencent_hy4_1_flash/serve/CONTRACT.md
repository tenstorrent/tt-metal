# Hy4.1-flash: what the device generator must implement for vLLM

Pinned stack: vllm-tt-plugin 5731313 (`bringup-base`), vLLM 0.32.0. Everything here was read from that code unless
marked **measured** (host-only microbenchmarks) or **to verify** (needs the running server).

Two layers:

- **Adapter** (`tt/generator_vllm.py`, serving side): speaks the plugin's interface. Owns token history, the
  row/slot mapping, page-table diffs, the snapshot index and the hit cap, sampling-parameter normalisation,
  output handles and accounting.
- **Backend** (the device model): speaks the smaller interface of section 2. It never sees vLLM objects.

If you only write the device model, read sections 1, 2, 3 and 9. Sections 4-8 are the plugin's rules behind them.

## 1. Decisions that shape the device programs

| Item | Recommendation | Why |
|---|---|---|
| KV block | **256 tokens** | One page table serves all chips: latents are split by sequence, group g of 4 tokens on chip g % 4, so each chip holds 64 tokens of every block. Multiple of 4, so the compressed indexer has no partial group at a block edge. A 1M request has 4096 table entries (16 KB; 16 users 256 KB) against 8192 at 128. 512 needs a ring larger than 1024. |
| Pool | plan for 2,097,152 tokens (8192 blocks) + 1 block per user | 16 x 131072 exactly. Floor from run_spec: 1,048,576. |
| Sliding-window ring | **1024 positions** per layer and slot, not 512 | A snapshot must lie on a block edge, up to 255 tokens behind the last token, plus 1-2 overrun steps, plus 511 of window: at most 772. With 512 the window at the edge is already overwritten. |
| Slots | 16 physical slots, addressed through an index input (`slot_index[row]`) | The plugin renumbers slots whenever a request ends. With an index, a renumbering is a host table update; without it, rings must be copied. It also lets a batch-1 program serve any slot. |
| Decode batches | **1 and 16** | Batch 1 is the speed gate. Add 4 only if measured step time at 4 is clearly below 16. Results must not depend on the bucket or the row (section 7). |
| Prefill chunk | one fixed grid size C, a multiple of the block, set by the backend's plan (2048-8192 expected) | See section 6 for how C sets TTFT and the decode rate under load. One request per prefill call. |
| Sampler | full vocabulary (120832) on device: greedy and temperature, no top-k/top-p | The card's sampling (0.9, top_p 1, top_k -1) then stays on device. Everything else falls back to the host (section 7). |
| Steady decode | the device feeds itself: token, position, RNG counter **and the n-gram history** | On steady async steps the host has not seen the previous token yet. The n-gram host thread must take each token from the device, not from the plugin. |
| Command queues | design for **one** | The plugin opens the mesh without `num_command_queues`. |

## 2. Backend interface

`tt/backend_api.py` is the authority; this is its outline. `HY41_BACKEND=module:Class` selects the implementation, by
default `tt/backend.py:DeviceBackend`. `plan` must run before the mesh is opened; the server's flags are derived from it.

```python
BackendPlan(slots, kv_block, pool_tokens, max_len, prefill_chunk, decode_buckets, ring, snapshots, vocab)
Sampling(temperature, seed)                       # 0.0 = greedy; the seed is always set
Reload(slot_index [B], position [B], last3 [B,3], sampling [B])   # numpy int32; position -1 = inactive row
DecodeStep(bucket, want, reload)                  # want "token" | "logits"; reload None = steady step

class Backend(ABC):
    plan(text_config, num_chips, max_len, slots) -> BackendPlan           # classmethod, host only
    __init__(mesh, model_path, text_config, plan)
    allocate(num_blocks)                          # paged latents + indexer keys, rings, snapshot entries
    warmup(trace)                                 # called with False, then True (section 8)
    write_pages(slot, first_col, blocks)          # changed table columns only
    prefill(slot, tokens, start, end, want, sampling)
        # tokens: ids of positions start-2 .. end-1 (pad id 120002 before position 0); end-start <= C
        # start is a block multiple. An end off the grid is the end of the sequence or, rarely, a block edge
        # want "none" -> None, "token" -> int, "logits" -> float32 [vocab], for the token after end-1. Blocking
    decode(step) -> handle                        # non-blocking
    read_begin(handle) -> (host_handle, events)
    read_end(host_handle)                         # tokens int32 [B] or logits float32 [B, vocab]; any thread
    snapshot_save(slot, pos, snap)                # window [pos-511, pos) of all 30 layers -> entry snap
    snapshot_load(snap, slot, pos)                # the reverse; the next prefill starts at pos
    release(slot);  stats() -> dict;  close()     # close: mesh still open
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
`TT_MODEL_CLASS_OVERRIDES="TT<Arch>=module:Class"` (`serve/vllm_main.py` does). An architecture vLLM does not ship must
carry the `TT` prefix in `--hf-overrides` already, because vLLM looks it up before the plugin adds the prefix. The log must show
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
- With `--max-num-seqs 16` and 16 users decoding, a new prompt **waits for a free slot**.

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

**Batch invariance is a requirement on the device programs**, not something for the adapter or the tests to work around:
the test with 16 identical seed-0 answers must pass on real logits and is not special-cased anywhere.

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

## 10. Decided (coordinator, 2026-12-25)

1. **Mixed load.** 16 slots. The headline is the literal case: 16 users decoding long outputs and extra 32768-token
   prompts arriving on top, time to first token counted from arrival, the wait for a slot also shown by itself. The
   closed loop of 16 (15 decoding, one prefilling) is measured too and labelled as such. `serve/checks/mixed_load.py`.
2. **KV block** 256.
3. **Architecture**: our own text-only one through `--hf-overrides` (`tt/hf_config.py`). `serve/checks/identity.py` shows
   that tokenizer, template, stop ids and default sampling are the snapshot's.
4. **Device sampler**: full vocabulary only; everything else on the host path.
5. **One command queue.**
6. **One chunk size C**, from the backend's plan.
7. **C and N** are set from the device's timings when they exist. The stand-in's times are parameters.
