# GLM-5.3 server: closing the gaps with the DeepSeek V4.1 server

Status (2026-12-28): phases 1 to 4 are written and work on hardware, on the full 78 layers over both Galaxies; section 8
has the results. Phases 5 to 8 are plan only. Numbers marked *est.* are arithmetic, not measurements.

**Goal.** Bring `demo/server.py` to the level of `deepseek_v41_flash/demo/server.py`: several conversations at once,
real sampling, long context, prompt cancellation, monitoring. Prefill is being built separately
(`PREFILL_PLAN.md`); section 5 is the interface between the two.

## 1. Scope

| Gap | Phase |
|---|---|
| `ignore_eos` ignored, reply capped at 2048, `tool_choice` partly ignored | 1 |
| A turn cannot be cancelled during its prompt | 2 |
| Greedy only | 3 |
| One conversation in the cache | 4 |
| One turn at a time | 5 |
| 4096-token context | 6 |
| No shared prefixes, fixed-size slots | 7 |
| No monitoring | 1 (counters), 8 (page) |
| Prefill | Not here |
| **Images, `/files`** | **Not possible**: the checkpoint has no vision weights. DeepSeek's `/files` only serves images. Keep the current 400 |

Left out on purpose: DeepSeek's multiple model instances and B=4 batch steps. GLM fills both Galaxies with one copy of
the weights, so its concurrency has to come from the pipeline (phase 5). Host-RAM parking of idle conversations is also
left out: at about 97 KB a token, a 32k conversation is 3.2 GB to move each way.

## 2. What the code allows today

- **A step takes about 28 ms** (running server, `--pmoe`, MTP: 112 steps in 3.11 s, 60 tok/s). One sequence crosses
  four stages in turn, so each stage is idle most of the time.
- **The on-device token loop cannot hold a sequence per stage.** `send_direct_async` writes straight into the
  receiver's tensor, so a send waits until the next stage is ready to receive. With four sequences on four stages, every
  stage would wait to send: a deadlock. The loop also has no way to drop a finished sequence's packet.
- **The caches are nearly ready for sessions.** The select, picked-row gather and attention ops all read the KV cache
  through a page table, and so does the index-key write. Only `qkv_decode`'s KV write uses the raw position
  (`mla/qkv_decode/device/kernels/writer.cpp:590`).
- **RoPE and key counts are separate inputs** from the cache row, so a step can run at logical position `p` and write
  at physical row `base + p`.
- **The MTP drafts from the chosen token in the same step.** So the token must be chosen on device; sampling cannot
  move to the host.
- **The DFlash2 drafter's cache has no page table** and concatenates all `max_seq` rows each step.

## 3. Main design choice: close the token loop on the host

Today the last stage hands the next packet to stage 0 on device. Instead, let rank 0 read each step's packet and write
the next one, using the trace forms that prompt replay already uses (`host` in, `host` out). Both ends are on rank 0.

- It allows one sequence per stage, with no deadlock and no stale packets to drain.
- A stop, cancel or new request takes effect at the next step, instead of after up to 8 posted ones.
- Each step can carry its own session, sampling parameters and noise.
- The cost is one host round trip a step, *est.* under 1 ms of 28 ms.

Keep the device loop as the fast path for a lone reply only if phase 2 measures a loss above 3%.

## 4. Phases

Each phase leaves a working server. Phases 1 to 3 do not need 4. Host-only work is marked; the rest needs the running
server stopped for tests.

### Phase 1: request handling and counters (host only)

1. `ignore_eos` (boolean, else 400): run to `max_tokens` or the context, dropping stop tokens from the text.
2. No reply cap by default: `max_tokens` defaults to the room left in the context. `--max-new-tokens` still caps.
3. `tool_choice`: 400 for `required` or a named function, which are silently ignored today.
4. `GET /metrics` (Prometheus text): active and queued turns, tokens in and out, cached tokens, step time, MTP
   acceptance, and time to first token.
- **Done when:** `tests/test_server.py` covers each one on the stand-in decoder.

### Phase 2: host-closed loop and cancellation

1. `GLM53TracedDecoder.submit(packet)` / `poll()`: post one step on every stage, and read one result. Replies and
   prompts use the same path.
2. Move the token loop into `Engine`: the next in-packet is slots 0-5 of the MTP verify packet, or the block packet's
   equivalent.
3. Followers get one "post n" message covering several steps. Their traces do not depend on which session a step is for.
4. Feed prompts as single steps, checking for cancel between them. Several prompt steps can be in the pipeline at once,
   because each stage sees them in order. This should also speed up replay, by up to the number of stages (*est.*),
   which helps short turns even after prefill lands.
- **Done when:** greedy tokens equal the device loop's over 256 tokens, tok/s is within 3%, and a cancel during a
  2000-token prompt frees the server within one pipeline's worth of steps.

### Phase 3: sampling

1. **On the last stage, replacing `vocab_sharded_argmax`:** each chip's top 32 logits, all-gathered to 256 candidates;
   scale by temperature, apply `top_k` and `top_p`, add Gumbel noise, take the argmax.
2. **Noise and parameters come from the host.** Rank 0 drives the last stage, so it writes a small
   `[rows, 256]` noise tensor and the parameters before each step. This gives per-request temperature, `top_p` and
   `seed`, repeatable whatever else is running. DeepSeek's device sampler has one temperature for the whole server.
3. **MTP acceptance needs no change:** accept the draft when it equals the token drawn for that row. The output
   distribution stays exact; acceptance falls as temperature rises.
4. Temperature 0 (or `top_k` 1) runs the unchanged argmax trace, so greedy output cannot move. Sampling is a trace form
   of its own.
5. Same change in the block step (`next_packet_block`), so DFlash2 samples too.
- `tt/sampling.py` already has the host oracle (`candidate_sample_reference`). Limit: `top_k` above 32 per chip is
  approximate; report how much probability the 256 candidates miss.
- **Done when:** given the same logits and noise, device picks equal the oracle's; greedy output is bit-identical to
  today's; the same seed gives the same text with other requests running (once phase 5 lands); and cost is measured,
  with a target under 0.5 ms a step.

### Phase 4: several conversations in the cache

1. Split each cache into `S` equal slots of `R` rows (`R` a multiple of 64), plus a scratch area for warm-up.
2. Add a `slot` field to the packet. Each stage derives, once a step and shared by its layers, the write row
   `slot * R + pos` and that slot's page table for the reads. The table must be as long as the whole cache, because
   `qkv_decode` takes the block size from the two lengths. **One kernel change** (this plan first said none):
   `qkv_decode/device/kernels/reader.cpp` patches the step's own rows into the picked ones by comparing picks with the
   write row, so it now compares both as cache rows. With one slot it behaves as before. Compute block ids in fp32: bf16
   cannot hold them exactly. The MTP layer uses the same code.
3. RoPE tables stay at `R` rows. `idx_page_table` stays the identity, since the key write then gets the physical row.
4. **Slot pool** in the server. Pick the slot whose conversation the prompt continues (it shares that slot's whole last
   prompt, so a common system prompt does not take over another conversation's slot), then an empty one, then the
   least recently used. Match on token ids, as `Engine` does now, not on `user`.
5. `/v1/sessions` lists every slot; `DELETE` frees the user's.
6. With DFlash2, allow one slot only, until its cache gets the same treatment.
- **Done when:** two conversations alternating turns each feed only their new tokens, and each one's greedy output
  equals its output when run alone.

### Phase 5: several replies at once

1. A scheduler thread keeps at most one generation step in flight per session, over up to four sessions (one per
   stage), and matches results to sessions by dispatch order.
2. Prompt steps interleave with replies. Limit their share so a long replay does not stall replies.
3. Requests beyond the running limit wait first come, first served. A client that disconnects leaves the queue.
4. **Main risk: the MoE servers.** Stages 0 and 3 share one, stages 1 and 2 the other. Two stages requesting at once has
   never been exercised, because only one sequence existed. Test that alone first: two requesters with different
   layers, checked against one-at-a-time results.
- **Expected** (*est.*): each MoE server is busy about 4.5 ms of a 28 ms step and each stage about 7 ms, so four
  replies might reach 2.5 to 3.5 times today's total throughput, with each reply slower than when alone.
- **Done when:** four concurrent greedy replies match their solo output, total tok/s is recorded for 1 to 4 users, and
  a one-hour mixed load of cancels and disconnects does not hang.

### Phase 6: longer context

Independent of phases 3 to 5. `GLM53_MAX_SEQ` already sets the size; what is missing is evidence.

1. Measure free DRAM on the attention columns with everything loaded. KV and index keys cost about 27 KB a token a
   chip on the largest stage (*est.*), so 128k tokens in total, over all slots, need about 3.5 GB. The limit is likely
   rank 1's third stage, which also holds the experts of layers 59-61.
2. Check L1: the attention op loads the whole page table, 8 KB at 128k tokens.
3. Build `rope_tables` without its Python loop over positions.
4. Check accuracy and step time at 8k, 32k and 128k. Compare indexer picks with `glm_decoder_layer_reference`, not
   HF: HF ignores `indexer_rope_interleave` (see `PREFILL_HANDOVER.md`, section 5).
- **Done when:** a needle-in-a-haystack prompt works at 32k, and picks match the reference at 4096 tokens or more.
- Until prefill lands, a 32k prompt takes about 9 minutes to replay at 60 tok/s. That is a test path, not a product.

### Phase 7: shared pages and prefixes

1. Give `qkv_decode`'s KV write the page-table lookup its key write already has, per token, so a verify step may cross
   a block boundary. This needs a kernel change. Leave it off when no table is given.
2. Replace fixed slots with a pool of 64-row blocks and a page table per session, so one conversation can use the
   whole pool.
3. Count references on blocks. A new conversation with the same system prompt maps those blocks instead of re-feeding.
   Share whole blocks only and copy nothing: the partial last block is re-fed.
4. When the pool is full, evict idle conversations, oldest first; if that is not enough, end the reply with `length`.
- **Done when:** a second conversation with a 2000-token shared system prompt reports about 1984 cached tokens and
  produces the same output as a cold one.

### Phase 8: monitor page

Serve one status page from the counters of phase 1: slots and their owners, tok/s in total and per reply, queue, KV pool
use, MTP acceptance. DeepSeek's `monitor.html` is a starting point; its `monitor.py` reads the Rust host runtime's
counters, which GLM does not have.

## 5. Interface with the prefill work

Agree on this before phase 4 or prefill's hand-off (its phase 4) starts. Both change the same caches.

| Item | Proposal |
|---|---|
| Import call | `commit_prefill(slot, start, rows)` rather than `commit_prefill(pos, rows)` |
| Where rows go | Through the slot's page table, never raw row numbers, so phase 7 does not break it |
| State after import | Rows `0 .. N-2` present; decode runs token `N-1` |
| Ordering | The scheduler owns the device thread. Prefill hands it finished layers to import between steps |
| Slot reservation | The server reserves the slot before the prompt is sent, and frees it on cancel |
| Cached prefix | The server passes `start`, so prefill skips tokens already in the slot |
| Files | `demo/server.py`, `tt/decode/model.py` and the caches in `tt/decode/attention.py` belong to this plan. Prefill adds its import in a new file |

## 6. Order

1. **Phase 1** now: host only, so it can be written beside the running server.
2. **Phase 2**, since 3 and 5 build on it.
3. **Phases 3 and 4**, in either order. They touch different parts of the step: the head, and the caches.
4. **Phase 5**, then **6**. Measure DRAM (6.1) at the first device window, because it sets the slot count.
5. **Phases 7 and 8** last.

If only part gets done, 1 to 5 give the largest gain. Work in a separate worktree with its own build: the running server
uses `/home/smanoj/metal_1` on both hosts, and kernels compile from its sources at run time.

## 7. Decisions needed

Phases 2 to 4 follow the recommendations below; 1 and 2 can still be changed with flags.

1. **Default sampling.** The checkpoint's defaults are temperature 1.0 and `top_p` 0.95; the server is greedy.
   Recommendation: use the checkpoint's defaults, as DeepSeek's server does. MTP will accept fewer drafts, so replies
   get slower, and tests must ask for temperature 0.
2. **Slots and context** for phase 4, before paging. Recommendation: 4 slots of 32k, if DRAM allows; otherwise 4 of 16k. As
   built: 4 slots of `GLM53_MAX_SEQ`, still 4096 until phase 6 shows that longer contexts are right.
3. **Device time.** The running server holds all 64 chips. Phases 2 to 7 each need it stopped for testing.

## 8. Phases 2 to 4: results (2026-12-28)

| Check | Result |
|---|---|
| Sampler against the host reference (`test_sampler.py`, 1, 2 and 8 rows) | Every draw matches. Among equal logits of one chip, `ttnn.topk` may pick another of the tied tokens |
| A slot against a cache of its own (`test_cache_slots.py`, 1, 2 and 8 tokens a step) | Bit-identical; other slots untouched |
| Host loop against device loop (`-k step_api`, 9 layers, one Galaxy) | Same greedy tokens in every slot; 148.8 against 151.6 tok/s |
| Sampler cost (same run) | About 0.2 ms a token (target: under 0.5 ms a step) |
| Full server, time a step | Greedy 28.6 to 29.0 ms, sampled 29.0 ms, against 27.8 ms for the old server: **3 to 4% slower, just over the 3% target** |
| Full server, replies | 63 to 67 tok/s, on other prompts than section 2's 60 |
| Full server, two conversations in turn | Each fed only its new tokens (12 and 9); one repeated from an empty slot gave the same text |
| Full server, seeds | Same seed, same text for another user in a slot with 29 of 30 tokens cached; another seed, other text |
| Full server, cancel in a 2424-token prompt | Freed in about 10 ms; the 346 tokens already fed were reused by the next request |

**Known test problems, not from this work.** In `test_attention.py`, the verify cases fail at `boundary` and `sparse` on
TP8 and at every T = 2 case on TP4. One TP8 and one TP4 case were run on HEAD without these changes and fail the same way.
On TP8 the outputs do match HF: the test then reads `selected_v`, which attention no longer fills. Run TP4 and TP8 tests in separate
sessions: together, on overlapping submeshes, they hung.

**Open**

- The 3 to 4% a step has not been split between the host loop, the slots and the longer trace set.
- With MoE servers a prompt's steps go one at a time (`--prompt-ahead 1`), because two stages have never asked a server
  at once. Phase 5's first test settles that, and may speed up prompt replay.
- Not run on hardware: the block step (DFlash 2) through the server.
