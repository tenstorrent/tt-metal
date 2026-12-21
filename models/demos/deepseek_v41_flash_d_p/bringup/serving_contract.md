# Serving contract: DeepSeek-V4.1-Flash prefill under tt-d-gen

Read from tt-d-gen @ a286b6221da5 (main, 2026-10-14), tt-metal's prefill runner (`models/demos/common/prefill`, this
branch) and disagg_lb @ e001a53c (it pins tt-d-gen ba4c33e3). Line numbers are at those commits unless marked
**dsv4-disag**; tt-d-gen paths are relative to its root. **DG.1 (2026-12-02): the serving branch is now tt-d-gen
jazpur/dsv4-disag @ 05e483801** (checkout /scratch/$USER/tt-d-gen-dsv4disag; read and run, never edited); every point
it changed is marked "dsv4-disag" below with its file and line at that commit. Summary of what it changed: the chunk
record grows from 12 bytes to {slot, start, end, cached_prefix} + 3 token ids (Input); a prefix hit forwards from
cached_prefix - 128 (bounded replay, replay_window 128); a PD prefill stops at decode_prompt_start (handoff_tail 128);
the engram tail ids come with the chunk. Tests live in `models/demos/deepseek_v41_flash_d_p/tests/bringup/contract/`; the rules they apply
are ported in `server_rules.py`, the cache geometry is `caches.py`.

Numbers used below: **deploy** = galaxy_4x4, SP 4 (mesh rows) x TP 4, chunk 8192, max seq 1,048,576, W = chunk / SP =
2048 tokens per SP row per chunk. **This run** = quietbox_2x2, SP 2 x TP 2, chunk 5120, max seq 56,320 (W 2560).
**Tests** = chunk 2048, max seq 4096 (golden rung s4096, every position dumped), W 1024 on this box.

## Input

Build:
- `prefill_chunk` gets the H2D tensor: uint32 ROW_MAJOR `[SP, 1, chunk / SP]`, sharded over mesh axis 0, replicated
  over axis 1 (prefill_runner.py:79, runner_utils.make_h2d_spec), plus the chunk record. a286b622: the 12-byte header
  `{slot_id, actual_start, actual_end}` (pipeline_types.hpp:42-53). **dsv4-disag** (DeepSeek-V4.1's engine settings
  replay_window 128, prefill_token_window 3): 7 words, `{slot_id, actual_start, actual_end, cached_prefix}`
  (PrefillReplayMetadata, engine/include/engine/pipeline/pipeline_types.hpp:56-63, sent when replay_window != 0:
  pipeline_config.hpp:67) followed by the prompt's 3 ids at [actual_start - 3, actual_start), PAD_ID below position 0
  (PrefillRecordLayout pipeline_types.hpp:108-123; packed by prefill_wire.hpp:52-75, filled by
  engine/src/runtime/prefill_writer.cpp:250-259). The runner must be set to the same layout, `PREFILL_CACHED_PREFIX=1`
  and `PREFILL_TOKEN_WINDOW=3` (common/prefill/prefill_chunk.py `record_words`; the H2D metadata size is checked at
  connect), and passes `slot_id, actual_start, actual_end` as keywords plus `global_write_start=cached_prefix` and
  `prev_token_ids=<the 3 ids>` (prefill_runner.py `_replay_kwargs`; jazpur/dsv41-prefill-engram's runner glue, ported
  in DG.1). Without the two settings the runner reads the 12-byte record as before.
- Ids past `actual_end` are PAD_ID 0xFFFFFFFF (types.hpp:20, prefill_writer.cpp:93-97). Mask positions >= actual_end,
  clamp the ids before `ttnn.embedding` (K-72); the engram hash must skip them too.
- Token order is `ring_sdpa_reshuffle` with kv_offset = actual_start (prefill_pipeline.cpp:146-153,
  ring_sdpa_reshuffle.hpp:9-19, 31-68): absolute position g goes to SP row (g / W) % SP. Row c_start = (start / W) % SP
  gets [start, start + W - intra) and then the chunk's last `intra = start % W` tokens; every other row gets one whole
  W block. Identity when start % chunk == 0.
  Deploy, start 2944: row 1 = [2944, 4096) + [10240, 11136), row 2 = [4096, 6144), row 3 = [6144, 8192),
  row 0 = [8192, 10240). Tests, start 960: row 0 = [960, 1024) + [2048, 3008), row 1 = [1024, 2048).
  Every local row is its absolute position for RoPE, the 128-token window, causal masks, compressor groups and engram
  n-grams.
- Every start is a multiple of 32 and nothing more: chunk bases are `align_down_to_tile(resident)`
  (prefill_writer.cpp:60-61, types.hpp:22-30); max_seq_len is a multiple of 32 and >= chunk (backend_runtime.cpp:124-129);
  chunk % SP == 0 (prefill_pipeline.cpp:37-39). disagg_lb's tt-d-gen (ba4c33e3) adds `chunk_aligned_start=true`, which
  snaps follow-ups to chunk multiples; main has no such option. Build for main.
- Engram (layers 1, 14): the hash at positions start..start+2 needs the ids of [start - 3, start). **dsv4-disag**: they
  come with the chunk (the record's token window, above; prefill_writer.cpp:250-259 reads them from the request's
  prompt buffer, so a continuation's first chunk has them too): the runtime sets every engram layer's tail from them
  (`DS41DeviceState.take_engram_tail`, tt/model.py; `prefill_chunk(prev_token_ids=)`, tt/runners/adapter.py) and keeps
  no id history for the slot: the replay path is then stateless (DS41-455's missing input; tests/test_header_tail.py).
  An engine sending no window (a286b622, PREFILL_TOKEN_WINDOW 0): the old rule, below. Keep per slot the ids by
  absolute position (written from each chunk's input) and read the three before `start` from it. On a prefill node a slot's earlier positions are always its own: a follow-up remounts the slot that
  holds the prefix (backend_runtime.cpp:527-557), and a prefill node never copies a prefix between slots (copy needs
  `kv_owned_by_control()`, decode only: backend_runtime.hpp:175, backend_runtime.cpp:616-618). d2p is the exception
  (see Questions).
- Device-model entry points (for the part tests; positional ladder calls stay valid): `model.embed(tokens, start=0)`
  (natural-order ids, PAD_ID tail, laid out as above), `model.from_host(h, start=0)` (block-input rows, same layout),
  `model.layer(i, h, start, state, end=None)` (`end` = actual_end), `begin_chunk(tokens, start)`. Hidden rows from
  `to_host` / `logits(hidden, rows)` are device-major in that layout (natural order when start % chunk == 0).

Tests: `test_cache_starts.py` (layer 0 from `embed` with the server's ids at the starts of server_rules.SCENARIOS:
seed 2048 / 4096: 0, 960, 1312, 2048; galaxy_8x4 5120 / 10240: 0, 2496, 2848, 5120; under WINDOW_KV_KEEP=snapshot128
the window KV through its served snapshot at decode's cap after every turn, the per-position rules on the compressed
KV and index K only, FIX.48), `test_adapter_acks.py` (the real payload through the runtime), `test_runner_contract.py`.

## KV cache

Build these served caches, in this table order (a config is present when a served layer has it):

| config | tensor type | layers (full model) | rows per 32-token record | width | positions served | content (checkpoint inference/model.py) |
|---|---|---|---|---|---|---|
| 0_window_kv | snapshot | every layer, 0-39 | 32 | 512 (1024 B a row) | 0, 32, 64, 96 (4 records of 32,768 B) | window KV snapshot at cap: row p % 128 = position p, p in [cap - 128, cap) (`Attention._window_kv`: kv_norm(wkv x), RoPE, fp8 q-dq) |
| 1_compress_kv_r2 | KV | 2, 8, 14 | 16 | 320 B (bfloat4_b row record; bf16 512 by switch) | decode pulls [0, cap) | latent per 2-token group, RoPE at the group's first token, fp4 q-dq (`_compress_kv`) |
| 2_index_k_r2 | KV | 2, 8, 14 | 16 | 192 B (fp8 row) | decode pulls [0, cap) | index key per group: k_norm(wk latent), RoPE (`Indexer`); Blaze decode's scaled e4m3 row (below) |
| 3_compress_kv_r1 | KV | 20 | 32 | 320 B (bfloat4_b row record; bf16 512 by switch) | decode pulls [0, cap) | as above, ratio 1 |
| 4_index_k_r1 | KV | 20, 24, 28, 32, 36 | 32 | 192 B (fp8 row) | decode pulls [0, cap) | as above, ratio 1; the entries of the re-index layers 24-36 are ALIASES of layer 20's records |

**P.42 (OWNER-AUTHORIZED CONTRACT CHANGE 2026-11-07, decode's review, Brian Liu, #blaze-deepseek-v4 2026-11-06;
tt-d-gen jazpur/dsv4-replay-window 48b79127fb1).** Two settings (tt/settings.py), each old behaviour kept:
- **The cap.** cap = (prompt_len - 1) // kv_block_size x kv_block_size (tt-d-gen prefix_indexer.hpp
  reusable_prefix_cap; kv_block_size = setting `KV_BLOCK_SIZE`, 64 deployed). Decode receives rows [0, cap) of the
  history caches (1_ .. 4_) and the window snapshot, and replays [cap, prompt_len) itself. Prefill computes and
  attends every position up to prompt_len as before (positions >= cap attend normally); only what is served is
  clamped. Deploy: a 3000-token prompt gives cap 2944.
- **Window snapshot (`WINDOW_KV_KEEP=snapshot128`, default; old values full / ring / none kept).** Per slot and layer
  (all 40) a 128-row ring, bf16 ROW_MAJOR 512 wide: position p at row p % 128, written only for p < cap (rows of no
  position < cap, a prompt shorter than 128 + 64, are zero). 4 records of 32 rows (32,768 B) per (slot, layer), each
  in one DRAM bank (the record rule), the same bytes on every chip (one device group: the whole mesh). Published as
  0_window_kv with `KvChunkTensorType.Snapshot` (tt-d-gen#1955's tagging; the branch's KV Manager has it:
  kv_manager/include/kv_tensor_type.hpp, cached_tensor_mode.hpp `movesTensor`, the prefill reader ships snapshot
  configs with the last chunk's acks of a recurrent model, prefill_reader.cpp:235; **dsv4-disag**: of any
  snapshot-handoff model, replay_window != 0 included: `tensors = !snapshot_handoff_ || head.is_last_chunk ? ALL :
  KV`, engine/src/runtime/prefill_reader.cpp:273, RuntimeConfig::snapshot_handoff types.hpp:246). Records exist at positions 0, 32,
  64, 96 only, and the config declares max_sequence_length 128 (P.43), what decode's table declares
  (engine/tests/integration/dsv4_tables.py "swa" snapshot, 128; tt-d-gen's loader reads it as that extent:
  kv_manager/src/control_plane/maps/kv_chunk_table.cpp conformSnapshot -> SnapshotOfExtent). tt-metal's
  KvChunkAddressTable refuses a lookup at or past the declared length (kv_chunk_address_table.cpp:138), so no reader
  looks a snapshot config up past 128: the bring-up framework's contract check (testing/contract.py AckReads) reads a
  Snapshot config at the request's last chunk only, its 4 records, as tt-d-gen ships it; history configs keep every
  chunk's first / last block check. The model keeps its own last 192 rows
  a layer (P.32's ring) for attention and rewrites the snapshot from them after each layer's window write, before
  the layer's ack, on every chunk (tt-d-gen's chunk header has no last flag; the last chunk's is the one shipped).
  The pulled-back last chunk (max_seq - chunk, ...) needs a carry about a chunk behind the previous end, outside the
  ring: each layer also keeps the 128 rows before max_seq - chunk when a chunk writes them (`TtWindowCache.pin`).
  (P.42's conflict with the framework's ack check, acks_early 40, DS41-218: resolved in P.43, see above.)
- **Decoder skip and the snapshot (`SKIP_TAIL_START=cap`, default; end = P.42's rule kept; P.43, owner 2026-11-07).**
  Only under `DECODER_SKIP=exact` / `replay128` (default off: unchanged) and only on chunks the caller marks
  (`begin_chunk(.., last=True/False)`; the engine marks none today, so every chunk runs every layer). The decoder
  layers (layer 20's attention / MoE, 21-39) compute window rows only on the request's last chunk, so that chunk
  must reach back to decode's snapshot rows [cap - 128, cap). The caller starts it at or before
  `TtDS41Model.last_start(end, request_start)` and ends the chunk before it there:
  replay128: min(end - 128, cap - 128), and the decoder tail starts there too (it holds [cap - 128, end), 129 to 192
  rows, at the tail model's fixed 1024 rows on 8x4); exact: min(end - 2688, cap - 2668) (the decoder is exact from
  the chunk's start + 20 x 127); both clamped at 0 / the request's start, 32-aligned. Minimum last-chunk length:
  replay128 end - (cap - 128) = 129..192 tokens (128 + (end - cap)); exact 2688..2732 tokens (end - cap up to 64);
  a shorter prompt is one chunk from 0. The model refuses a later start (ValueError at the first decoder layer: the
  encoder layers of that chunk already ran), never pulls back itself, and writes every layer's snapshot on the last
  chunk (replay128's decoder layers from the tail's own window rows, truncated at the tail's start by design).
  What serving would need: a last-chunk flag in tt-d-gen's chunk header (owner raising it with tt-d-gen; the runner
  contract is unchanged here) and a chunk plan whose last chunk starts at last_start(end) with the previous chunk
  ending there (any 32-aligned start is accepted, DS41-17). SKIP_TAIL_START=end: the tail = the last <= 128 rows,
  exact's last chunk at or before end - 2688, no check, no snapshot for the layers replay128 runs on its tail.
- **Re-index aliases (`REINDEX_SERVE=alias`, default; copy = P.39's copies).** 4_index_k_r1 still covers 20, 24, 28,
  32, 36, but the entries of 24-36 are layer 20's records: the same noc_addr, size and device group at the same
  (slot, position), so they resolve to layer 20's bytes. No slab of their own, nothing written for them. Checked
  against tt-d-gen at 48b79127fb1: no code refuses several entries at one address. The table import keeps per
  coordinate entries only (make_kv_chunk_table.cpp:1060 refuses a duplicate COORDINATE, not an address);
  KvChunkTable::create / validConfigs (kv_chunk_table.cpp) check ids, chunk_n_tokens and num_slots;
  migration_strategy_builder.cpp looks entries up per (slot, layer, position) and books per layer; the chunk index
  builder (kv_chunk_index_builder.cpp:191) takes each entry's address as is; tableWithinDramGeometry checks
  alignment and bank bounds only. tt-metal's KvChunkAddressTable (kv_chunk_address_table.cpp) has no address
  uniqueness check either. An acked re-index layer's records were final at layer 20's ack, earlier in the same chunk.
- **Memory per chip per slot (8x4, SP 8).** Window KV: full 1.25 GiB at 1M (40 x 1M / 32 x 1 KiB) -> snapshot128
  20 MiB (40 x (192 ring + 192 pin + 128 snapshot) KiB) at any length, plus one 6 MiB gather buffer a model.
  Re-index copies: 96 MiB at 1M -> 0.

**P.49 (OWNER-AUTHORIZED CONTRACT CHANGE 2026-11-12, decode's review: Brian Liu, #blaze-deepseek-v4 2026-11-06
21:38, "stop prefill at the 64 boundary if you are only storing 128 SWA"; Kartik 2026-11-11). Replaces P.42's "prefill
computes and attends every position up to prompt_len" and its cap formula.** tt-d-gen jazpur/dsv4-replay-window
48b79127fb1:
- **dsv4-disag (handoff_tail 128) replaces this bullet's end.** With handoff_tail != 0 (or a snapshot handoff:
  replay_window != 0) a PD_DISAGG prefill's prompt is cut at decode_prompt_start = align_down(N - handoff_tail,
  kv_block) (engine/include/engine/runtime/types.hpp:109-116; admit cuts the request, backend_runtime.cpp:462-467,
  migration_end 1025-1030), so the last chunk's actual_end is P.51's P (N 5002 -> 4864) and cap = P; prefill no longer
  ends at prompt_len - 1. The model needs nothing new (cap = actual_end // 64 x 64 = P; tt/attention.decoder_skip_stop
  is the same formula). A LOCAL_PREFIX prefill (no handoff) still computes to the prompt end (handoff_cuts_prompt ->
  compute_end = prompt_len, backend_runtime.cpp:1095-1096). The a286b622 / 48b79127fb1 reading:
- **What the engine passes.** Under PD_DISAGG a prefill node computes [0, prompt_compute_end), prompt_compute_end =
  max(prompt_len - 1, 1) (engine/include/engine/runtime/types.hpp:101-110: decode forwards the last prompt token
  itself); the request's last chunk ends there (engine/src/runtime/prefill_writer.cpp:125-131, `hi == prefill_end`),
  so the model's actual_end is prompt_len - 1. Decode asks for [0, prompt_len - 1) (backend_runtime.cpp:817,
  decode_prompt_start) and its cap is reusable_prefix_cap(kv_block, prompt_len) = (prompt_len - 1) // kv_block x
  kv_block (engine/include/engine/control/prefix_indexer.hpp:78-81).
- **The cap (DS41-219).** cap = actual_end // KV_BLOCK_SIZE x KV_BLOCK_SIZE (tt/attention.snapshot_cap) = decode's cap
  for every prompt length (a one-token prompt: actual_end 1, cap 0 both ways). P.42's (actual_end - 1) // 64 x 64 was
  64 positions early when prompt_len % 64 == 1 (2,945 tokens: 2,880 instead of 2,944). server_rules.self_check checks
  the identity for every length 1..258 at blocks 32 and 64.
- **Prefill stops at cap (`PREFILL_END=cap`, default; `end` = P.42's path kept).** The serving runtime
  (tt/runners/adapter.py) runs each chunk with the model's end = cap of its actual_end: positions >= cap are pad (not
  attended, not in any cache, not in the window ring or the snapshot, not hashed for Engram, not in the slot's id
  history). The chunk keeps its fixed padded size, and its acks still name the engine's (actual_start, actual_end): the
  engine counts layers_per_chunk acks a chunk. A chunk with cap <= actual_start (the last chunk, wholly in
  [cap, actual_end)) computes nothing: each layer's snapshot is rewritten at cap from its ring, then the layer acks.
  History records in [cap, actual_end) are not written (they keep the slot's earlier bytes; decode replays those
  positions); "Write only [actual_start, actual_end)" and the pad-row rule below apply with cap in place of actual_end.
  A non-last chunk ends on a kv block, so its cap is its end and nothing changes there: a cold request's chunks start at
  multiples of the chunk size (itself a multiple of 64), and **dsv4-disag**'s replay_window slot is not recurrent
  (backend_runtime.cpp:158: replay_window and recurrent_state exclude each other), so it reuses prefixes: its follow-up
  chunks start at cached_prefix - 128 (a multiple of 64 minus 128: still a multiple of 64), so every non-last chunk
  still ends on a block. (48b79127fb1's "a recurrent slot always starts cold", backend_runtime.cpp:1063-1064, no longer
  describes this model's slot.)
- **Bit-identity.** For the same prompt, every served byte below cap (each layer's 4 snapshot records, every history
  record of [0, cap)) is the same under end and cap: tests/test_prefill_end.py (metric served_bytes_differ == 0, also
  past_cap_written == 0). The contract / acks / runner tests compare [lo, cap) and [0, cap) under cap
  (caches.served_end); under end every range is as before.

**P.51 (OWNER-AUTHORIZED CONTRACT CHANGE 2026-11-12, decode's proposal: Kartik Paigwar, #blaze-deepseek-v4
2026-11-12; written before tt-d-gen had it. dsv4-disag @ 05e483801 implements it: the stop P is handoff_tail's
decode_prompt_start (types.hpp:109-116, backend_runtime.cpp:462-467), global_write_start is the record's cached_prefix
word (pipeline_types.hpp:56-63, the runner's PREFILL_CACHED_PREFIX=1), the replay start is cached_prefix - 128
(backend_runtime.hpp:279-286). tt-d-gen marks no chunk last, so the model runs DECODER_SKIP=decode for that engine: a
chunk starting below its global_write_start is refused under off). `DECODER_SKIP=decode` (the shipped default stays `off`
until the owner decides from the A/B).**
- **What tt-d-gen will send.** Prefill stop P = (N - 128) // KV_BLOCK_SIZE x KV_BLOCK_SIZE (N = prompt length; N 5002
  -> P 4864); chunks with actual_end <= P (positions outside [actual_start, actual_end) are pad); decode runs [P, N)
  through all 40 layers itself (DeepSeek's Decoder SWA Bounded Replay, arXiv 2609.19969 3.2.2). The chunk header gains
  `global_write_start` = Xp, the frontier of the long-range caches decode / the prefix cache already hold: header
  {slot_id, actual_start, actual_end, global_write_start}; `prefill_chunk(..., global_write_start=None)` (missing =
  actual_start: no replay, so today's engine calls still work). Example (N 5002, Xp 4096): encoder replay
  [3968, 4096), new computation [4096, 4864), decode [4864, 5002).
- **Per valid position p of a chunk, as implemented** (tt/model.py begin_chunk(.., last=False, write_start=g),
  TtDS41Model.write_from, tt/compressor.py TtCompressor.write(write_from=) / _write_from):
  - p < g (encoder replay): layers 0-19 run; every encoder window is truncated at the chunk's start (begin_chunk's
    replay: carry masked, start class 0); the compressed KV and index keys (and layer 20's) are read as cached and no
    row of a position < g is written: the served row write starts at g (the chunk's rows shifted by (g - start) / r and
    written as a chunk at g); under STATIC_TABLES=on (not the default since FIX.38) the private attention table's
    rows below g are put back as they were (off, the default, has no private table: it gathers the served rows); a KV
    source whose chunk lies wholly below g skips its compressor. Layer 20's KV / index head (kv_only) does not run on a chunk
    wholly below g.
  - p >= g: layers 0-19 plus layer 20's KV / index head (attn_hc, attn_collapse, attn_norm, compressor), writes as
    before.
  - Layers 21-39 (and layer 20's attention / MoE) never run on any chunk; every chunk still acks every served layer
    0-39 once, in order, naming the engine's (actual_start, actual_end) (tt-d-gen does not know which layers ran).
  - The window ring (the model's own working rows for the next chunk's carry, never served) is written for every
    computed position, replayed ones included. A replay under WINDOW_KV_KEEP=full is refused (ValueError): its served
    0_window_kv of every position would be written below g. A global_write_start above actual_start under any other
    DECODER_SKIP value is refused (ValueError).
- **What is served.** History caches (1_compress_kv_r2, 2_index_k_r2, 3_compress_kv_r1, 4_index_k_r1 + aliases) for
  [0, P); 0_window_kv snapshot of layers 0-19 at P (rows [P - 128, P) at p % 128), written on every chunk. Layers
  20-39's snapshot records are **not written** under decode (their table entries stay; the bytes are whatever the
  slot held: zeros on a fresh slot, an earlier request's rows otherwise). Decode must not read them: it rebuilds
  those windows from P with its own bounded replay.
- **Checks.** tests/test_decoder_skip_decode.py: no prefix hit, every served byte (history [0, P) and layers 0-19's
  snapshot) bit-identical between off and decode, both prompts, 5 prompt lengths; decode never writes a decoder
  snapshot; acks once per layer per chunk; prefix hit: no history record below global_write_start written, rows from
  it on vs a fresh prefill and vs the golden reported (approximate by design). The framework's ladder / profile drive
  the model directly with `last` unset: under decode they run every layer (the off path).
  FIX.28 (OWNER 2026-11-13): the gate tests also run the decode path itself, on the same model (loaded off, switched
  by `use_decoder_skip`): tests/test_determinism.py (a prompt of 4 chunks, request A [0, 7680) then B from 7552 with
  global_write_start 7680 up to P, every chunk last=False; bit for bit cold / warm, both prompts:
  `determinism_max_abs_diff_decoder_skip`), test_contract (hooks.contract_variants: the request [0, P), P = 10048 for
  the contract's 10208 tokens, global_write_start = actual_start, last=False, on the other slot; acks, ack timing,
  history [0, P) and layers 0-19's snapshot and fixed state vs the golden's handoff snapshot at P, nothing written in
  [P, N): metrics `*_decoder_skip`) and test_adapter_acks (the same request at end P and at P + 40, whose cap is P:
  P.49's rule holds under decode). Layers 20-39's windows are not judged under decode (never written, never read).

**Index keys (P.39, owner 2026-11-06, PD migration first cut: compatibility with Blaze decode for now; P.42 replaced
the re-index copies with aliases, above).** Setting
`INDEX_K_SERVED` (tt/settings.py): `fp8_row192` (default) or `bf16` (the earlier contract: bf16 rows of 128, 256 B,
on the KV sources 2, 8, 14 / 20 only, records 16 x 256 / 32 x 256 B). Under `fp8_row192` an index row is tt-blaze's
indexer key cache row (blaze/ops/dsa_indexer_direct_k_cache_update, `SCALED_ROW_BYTES` 192), uint8 [.., 192]
row-major, one row per compressed position:
- bytes 0..127: e4m3 of key[i] / scale, in the bf16 key's order; values times the scale's reciprocal truncated to
  TF32 (`& 0xFFFFE000`), the e4m3 mantissa truncated toward zero, below 2^-6 flushed to zero;
- bytes 128..131: scale, fp32 little endian, scale = clamp(amax |key|, 1e-4, 3e38) x float32(1/448) (not a power of
  two);
- bytes 132..191: zero. A pad row (a group past actual_end) is all zero, its scale too.
Byte-exact reference: the stock `ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(x,
round_scale_to_power_of_two=False)` packed [e4m3 | scale | zeros] (tt-blaze 8223e7f9963e
tests/blaze/micro_ops/dsa/test_dsa_indexer_direct_k_cache_update.py:75-118 checks bytes 0..131 against it;
`_quantize_scaled_keys` is the torch recipe). The model encodes on the device: the chunk's server-order bf16 key rows
-> tiled -> that stock cast -> `ttnn.bringup.ds41.pack_fp8_rows` (tt/compressor.py `fp8_rows`) -> update_padded_kv_cache.
Under INDEX_K_COPY=bfp8 (P.41) the cast is applied, since P.44 (`INDEX_K_SERVED_FROM=bf16`, the default), to the
chunk's bf16 keys as they are, the tiled rows the bfp8 scoring copy is rounded from: the served row is fp8(key), the
stock cast of the bf16 key, which is what tt-blaze's writer test compares its writer with. `INDEX_K_SERVED_FROM=bfp8`
keeps P.41's fp8(bfp8(key)). tt-blaze's torch helper `pack_index_keys` (tests/blaze/deepseekv4_1/csa2_harness.py:402)
rounds to nearest even and divides by 448, a different recipe from both the writer and the stock cast (about half of
the e4m3 values and the scale bytes differ from the writer's recipe on random keys, CPU 2026-11-10); the model does not
follow it.
Records: 16 x 192 = 3072 B (ratio 2), 32 x 192 = 6144 B (ratio 1), still one ND shard [1, 1, 32 / r, 192] in one bank,
SP-sharded and TP-replicated as before. Blaze decode keeps an index cache on its REINDEX layers 24, 28, 32, 36 too:
it quantizes the key the stage payload carries (`index_cache_row`, the producer's post-norm post-RoPE bf16 key,
blaze/models/deepseek_v4_1_flash/stage_payload.py:29-32; csa_attention/op.py:1126-1161), and the only producer
before them is layer 20 (the candidate-source stage, csa_candidate_pool_stage/op.py:271-281). So 4_index_k_r1 covers
20, 24, 28, 32, 36 and each re-index layer's slab holds layer 20's rows (written with them, in the same chunk, before
layer 20's ack). The prefill indexer scores a private copy of the keys, not the fp8 rows: a bfloat8_b copy under
INDEX_K_COPY=bfp8 (P.41, the default), else a persistent bf16 compute copy (the old served slab, now private). Memory per chip per slot, 8x4 (SP 8) at 1,048,576 tokens: served index rows 3 x 65,536 x
192 B + 131,072 x 192 B = 60 MiB (bf16: 80 MiB), the re-index copies 4 x 24 MiB = 96 MiB, the compute copy 80 MiB:
236 MiB (bf16 contract: 80 MiB).

Reader layers (3-7, 9-13, 15-19, 21-23, ...) own only 0_window_kv. topk, candidates and the compressor's partial group
are not served: topk / candidates are recomputed every chunk, and no partial group is pending at a chunk start
(a multiple of 32) or at the decode boundary (a multiple of 64), with ratio <= 2.

Rules:
- **Per position, never overwritten** (the per-position (KV) configs; under P.42 the window KV is the snapshot above,
  rewritten every chunk). The KV Manager ships every acked layer's [actual_start, actual_end) by token
  position (prefill_reader.cpp:121-155), record by record (migration_strategy_builder.cpp:143-166), while later
  chunks run. A follow-up starts at any 64-aligned prefix (prefix_indexer.hpp:75-78) and needs the window KV of
  [start - 127, start). The reference's 128-slot ring (spec state window_kv) can serve neither: keep the window KV of
  every position. Later chunks may rewrite a position only with the same rows.
- **The record rule.** One table entry is one address and a size in ONE DRAM bank: `noc_addr = (bank << 32) |
  offset` (kv_manager/device_io/src/noc_addr.cpp:12-18, noc_addr.hpp:15-16), `offset % 64 == 0`
  (noc_address_resolver.cpp:18-22), size = the config's chunk_size_bytes (migration_strategy_builder.cpp:154-165).
  chunk_n_tokens = 32 for every config (tools/launch_harness/tables.py:37). So each 32-token record (32 / r rows x
  width) must be contiguous in one bank. Allocate every cache in DRAM, ND-sharded with shard `[1, 1, 32 / r, width]`,
  `ShardDistributionStrategy.ROUND_ROBIN_1D` over all DRAM banks, as DeepSeek's `init_kvpe_cache`
  (deepseek_v3_d_p/utils/kv_cache_utils.py:986-1080). Never DRAM interleaved (a page per row spreads a record over
  banks).
- **Compressed KV: 320-byte bfloat4_b row records (OWNER DECISION 2026-12-21, PW.1: `COMPRESS_KV_SERVED=bfp4_rows`,
  the default; decode moves to 4-bit with prefill).** A row of 512 values is one record `[32 exponents | the same 32 |
  256 nibble bytes]` (uint8 ROW_MAJOR, records 16 x 320 / 32 x 320 B), the record decode's split BFP4 cache stores
  byte for byte and the bytes prefill's attention history reads. Each chip encodes its own compressor rows once; every
  served write (aligned, follow-up, encoder replay, packed lanes) moves those records as rows. `COMPRESS_KV_SERVED=bf16`
  keeps the bf16 rows of 512 below (a switch value).
- **Other caches: bf16, ROW_MAJOR** (index keys: the fp8 rows above, P.39; the compressed KV under
  `COMPRESS_KV_SERVED=bf16`). The owner's rule was a bf16 KV cache. A
  16-row record cannot be a 32-row tile, and kv_dump_compare reads bf16 row-major records (kv_dump_compare.py:90-93;
  not the fp8 index rows: our tests decode them). bf16 holds the reference values exactly (fp8 e4m3 / fp4 e2m1 times
  power-of-two or e4m3 scales), so the cache adds no error. The ladder, the contract and serving all run on these
  caches (report them in `state.formats()`: the index configs as fp8_e4m3).
- **One region per slot.** A slot's rows of a layer never alias another slot or layer.
- **Placement.** Shard the sequence over SP rows like the input: position g on row (g / W) % SP, local row
  (g / (W * SP)) * W + g % W. A compressed row j (tokens [j r, j r + r)) sits on the row of token j r, local row =
  that token's local row / r. TP: replicate (the table's device group lists every chip holding the same bytes) or
  dedup (single-chip groups). That choice is the plan's.
- **Memory per chip per slot (bf16 compressed KV; the 320 B records take 0.31 of it).** Deploy at 1M: window_kv 40 x
  262,144 rows x 1 KiB = 10 GiB when replicated
  over TP (2.5 GiB deduped). compress r2 3 x 131,072 x 1 KiB = 384 MiB (records: 120 MiB), index r2 96 MiB, compress r1
  256 MiB (records: 80 MiB),
  index r1 64 MiB. Total ~10.8 GiB per slot (~2.7 GiB deduped). This run (56,320, layers 0-3,14,20,21,24): ~0.3 GiB
  per slot.
- **Interfaces.** `KvCaches.by_config = {config name: ttnn.Tensor}` in table order. On the device model,
  `state.served(layer, length) -> {config: tensor}` returns natural-order rows of the records covering
  [0, ceil32(length)). `state.load_served(layer, tensors, length)` and `state.load_tokens(ids)` load a migrated prefix.

Tests: `test_kv_layout.py` (memory configs, table vs allocation), `test_cache_starts.py` (read back through
`state.served`; the window snapshot through the cache's `snapshot_host()`, FIX.48).

## Attention and cache writes

Build:
- **Every start the server sends.** Cold: (0, chunk), (chunk, 2 chunk), ... A follow-up starts at
  `base = align_down_to_tile(resident)`, `resident = min(align_down(prev_end, kv_block_size), reusable_prefix_cap)`
  (backend_runtime.cpp:1238-1247, prefill_writer.cpp:60-61, prefix_indexer.hpp:75-78, prefill_reader.cpp:177).
  **dsv4-disag, replay_window 128**: a slot resuming on a cached prefix P forwards from P - 128 (0 when P <= 128;
  engine/include/engine/runtime/backend_runtime.hpp:279-286), and every chunk of the request carries cached_prefix P
  (the slot's resident prefix at admit, prefill_writer.cpp:256-258): the first chunk is (P - 128, P - 128 + chunk), the
  model replays [P - 128, P) (windows truncated at the chunk start) and writes no history row below P
  (global_write_start, P.51 below). Only the KV tensors are reused (reused_tensors, backend_runtime.hpp:276); the
  window snapshot is rebuilt by the replay. Galaxy test case (chunk 5120): a 2536-token turn, then 10240 tokens: P 2496,
  chunks (2368, 7488), (5120, 10240) pulled back, cached_prefix 2496 on both (test_runner_dsv4disag.py).
  kv_block_size is 64 in every shipped config (models/*/dynamo.disagg.prefill.json); 32 is legal.
  Deploy: a 3000-token turn, then 9000 tokens: resident 2944, chunk (2944, 9000).
- **The pulled-back last chunk.** When lo + chunk > max_seq, lo = max_seq - chunk (prefill_writer.cpp:63-67,
  tt-d-gen #430). It recomputes positions the chunk before it wrote. Deploy, a follow-up to 1,048,576 over 2944:
  ..., (1035136, 1043328), (1040384, 1048576), so [1040384, 1043328) is computed twice. Tests: (960, 3008), then
  (2048, 4000).
- **Write only [actual_start, actual_end).** Window rows of the chunk's positions. Compressed / index rows of the
  groups that complete inside the chunk: group j once (j + 1) r <= actual_end. Rows below start (the resident prefix)
  stay untouched. A position written again gets the same bytes where the computation is the same: layer 0's window
  KV depends only on the token and its position. Deeper layers must stay within the PCC limits.
- **Chunks that cross a block.** When start % W != 0, the c_start row's local rows wrap. Cache writes, the window
  gather and the compressor follow absolute positions, not local indices.
- **Context.** The window of position p is [p - 127, p]; the part before `start` comes from the cache. Compressed rows
  t < (p + 1) // r come from the source layer's cache, including this chunk's own groups. Indexer, candidates and
  top-k run per chunk.
- **Pad rows.** Rows at or past actual_end never enter attention, the compressor (an incomplete group at the end stays
  out), the indexer or a cache. The last record ships whole, so its rows past actual_end are zero in DRAM before the
  layer's ack: window rows [end, ceil32(end)), compressed rows from end // r to the record's end. That is what
  DeepSeek does: `update_padded_kv_cache(valid_global=actual_end)` clamps the write (deepseek_v3_d_p/tt/mla/mla.py:1403-1445),
  and `zero_pad_and_ack` zeroes the pad rows before the ack (deepseek_v3_d_p/tt/kv_ack.py). Start from it.
- **Compressor state.** Reset the partial group at every chunk start (no group is pending there). The group cut by a
  request's last actual_end is recomputed by the next turn, which starts at or before it.

Test: `test_cache_starts.py`, at chunk 2048 / max 4096. cold_mid_end: (0, 2048), (2048, 3017). follow_block: 1000,
then (960, 3000). follow_tile: kv_block 32, 1330, then (1312, 3001). pulled_back: 1000, then (960, 3008),
(2048, 4000). galaxy_8x4 (chunk 5120 / max 10240): cold_mid_end (0, 5120), (5120, 6089); follow_block 2536, then
(2496, 6072); follow_tile 2866, then (2848, 6073); pulled_back 2536, then (2496, 7616), (5120, 10144). Checked for every
served cache of the gate's block type (0_window_kv under snapshot128: its snapshot, FIX.48).

## Acks

Build:
- **One ack per served layer per chunk, in layer order.** The engine's layers_per_chunk = the served layers (40).
  The k-th ack of a chunk ships layer k's [actual_start, actual_end) of every config covering that layer. After
  layers_per_chunk acks the chunk retires; on the last chunk PREFILL_DONE fires at actual_end
  (prefill_reader.cpp:121-160, 177-211). Every layer owns 0_window_kv, so every layer acks: no `kv_slot_layer_ids`.
- **Before layer k's ack, its records are final in DRAM:** window rows, its compressed / index rows, pad rows zeroed.
  An early ack ships stale KV (K-71).
- **Both transports.** Host sink: `set_layer_completion_sink(sink)`, then
  `sink.layers_completed(g, g + 1, slot_id, actual_start, actual_end)` (g the global layer) after
  `ttnn.synchronize_device` (prefill_runner.py:856-870). Shipped manifests leave PREFILL_LAYER_ACK_D2H unset, which
  selects the sink (engine/tools/manifests/deepseek/runner_1rank_migrate.yaml). D2H (PREFILL_LAYER_ACK_D2H=1):
  `prefill_chunk` gets `d2h_service` and `metadata_msg`; enqueue
  `ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(d2h_service, metadata=metadata_msg)` after the
  layer's writes, on the same command queue. The runner requires `set_d2h_ack_service(service)` whenever D2H is on
  and calls it when traced (prefill_runner.py:761-767, 846-847). Model: deepseek_v3_d_p/tt/kv_ack.py
  `zero_pad_and_ack`.
- Deploy: 40 acks per chunk, so 5,120 for a 1M prompt (128 chunks). Tests: 4 per chunk (layers 0-3).

Tests: `test_adapter_acks.py` (host sink, ack timing, order), `test_runner_contract.py` (D2H, counts).

## Adapter and table

Adapter: a `PrefillModelAdapter` registered as `deepseek_v41_flash_d_p` in
models/demos/common/prefill/adapter.py `ADAPTER_PATHS` (spec `contract.adapter`). What the runner calls:
- **Class attributes.** `model_config` with `NUM_LAYERS = 40` and `FABRIC_PAYLOAD_SIZE` in [4352, 15232]
  (runner_utils.py:19-62, K-79). `l1_small_size = 24576` (the spec's device_params; the runner opens the mesh with
  the adapter's value).
- **Factory methods.** `load_hf_config()`, `weight_cache_path(mesh_shape)`,
  `build_runtime(*, mesh_device, hf_config, params)` (prefill_runner.py:682), and
  `allocate_kv_cache(*, mesh_device, hf_config, params)`, which returns a `KvCaches` with `.by_config` (688).
  `PREFILL_NUM_LAYERS = N` builds layers [0, N): runner layer k is model layer k.
- **Runtime attributes.** `.mesh_device`, `.config` (is_first_rank, is_last_rank, use_trace, first_layer_idx,
  num_layers).
- **Runtime methods.**
  - `compile(kv)` (689).
  - `prefill_chunk(tokens, kv, *, slot_id, actual_start, actual_end, request_id, d2h_service=None,
    metadata_msg=None)` (437-447); DG.1 (the runner's dsv4-disag glue): also `global_write_start=` (the record's
    cached_prefix, under PREFILL_CACHED_PREFIX=1) and `prev_token_ids=` (the record's token window, under
    PREFILL_TOKEN_WINDOW > 0), passed only when the runner is set for them.
  - `set_layer_completion_sink(sink)` (859) and `set_d2h_ack_service(service)` (762, 847).
  - `kv_migration_stages(kv, first_layer_idx, num_layers)`: one `KvCacheStage(base_addr, first_layer, count)` per
    config, in table order (936).
  - `build_kv_chunk_table(kv, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None) -> path`
    (955-990; also called as `(kv, path=...)`, 887).

Table rules (`ttnn.experimental.disaggregation.KvChunkAddressTable`):
- **Config fields.** The configs above, in that order, with those names: they sort in table order, because
  `KvChunkAddressTable`'s name-to-config constructor gives ids in sorted name order
  (ttnn/cpp/ttnn-nanobind/disaggregation.cpp:117-122). chunk_n_tokens 32. chunk_size_bytes = (32 / r) x width x 2
  (index configs under fp8_row192: (32 / r) x 192).
  num_layers = the served layers. num_slots = max_slots, the same in every config (kv_chunk_table.cpp:41-72).
  max_sequence_length = PREFILL_MAX_SEQ_LEN (the window snapshot under snapshot128: 128, P.43). Compression UNROLLED or STRIDED_ROWS (tables.py:37).
- **Coverage.** Config 0 (0_window_kv) covers exactly the served layers 0..N-1 (tables.py:67-74). Every other config
  covers exactly its layers: a layer covered on one side only fails the migration
  (migration_strategy_builder.cpp:107-121).
- **Matching decode.** Names, ids and chunk_n_tokens must equal the decode side's table
  (kv_chunk_table_loader.cpp:26-51).
- **Entries.** Every (slot, layer, position < max_seq, step 32) has an entry of chunk_size_bytes
  (migration_strategy_builder.cpp:143-166; size 0 means no entry, proto_kv_chunk_table.cpp:79-82).
- **Hosts and slots.** Every chip has its host (tables.py:50-54), one host per (config, layer)
  (kv_chunk_table.cpp:100-112), slots >= the worker's max_slots (tables.py:75-77).
- **Device groups.** A device group is exactly the chips holding identical bytes (the KVM reads one, writes all).

The server's KV checks (tools/launch_harness/validation.py:18-22, 55-61; README 380-396):
- Prefill KV vs golden PCC >= 0.93. Ours is max(0.93, the spec's state threshold 0.97).
- Decode receives [0, cap), cap = (prompt_len - 1) // 64 * 64 (= actual_end // 64 * 64 under PD, P.49), compared byte for byte. It recomputes
  [cap, prompt_len), the last block, compared by PCC >= 0.99. Deploy: a 3000-token prompt gives cap 2944.

Tests:
- `test_runner_contract.py`: the real runner, mock migration, D2H acks, 2 interleaved slots, follow-ups, a near-max
  prompt pulled back. KV read back through the table and checked with tables.py and kv_dump_compare.
- `test_runner_smoke.py`: the decode stand-in.
- `test_kv_layout.py`.

## Deployment

- **Runner.** The tt-run rank binding's global_env (template: engine/tools/manifests/deepseek/runner_1rank_migrate.yaml):
  - `PREFILL_MODEL=deepseek_v41_flash_d_p`, `PREFILL_SP=4`, `PREFILL_TP=4`, `PREFILL_NUM_LAYERS=40`,
    `PREFILL_CHUNK_SIZE=8192`, `PREFILL_MAX_SEQ_LEN=1048576`. Max seq must be > chunk (disagg_lb).
  - `PREFILL_NUM_USERS` = the worker's max_slots, `PREFILL_H2D_SERVICE_ID=ds41_prefill`.
  - `PREFILL_FABRIC_MODE`: galaxy_4x4 uses `2d_torus_xy` (spec device_params; it needs a descriptor with RING on both
    axes, runner_utils.py:36-41), every other box `2d`. Never `1d`. The runner's default is `2d_torus_xy`, so set it on
    every box.
  - Mesh graph descriptor for the box. The LoudBox 2x4 one is `p150_x8_mesh_graph_descriptor.textproto` (disagg_lb).
  - `PREFILL_USE_TRACE=0` until `capture_trace` exists.
  - `PREFILL_ENABLE_MIGRATION=1`, `PREFILL_MIGRATION_EXPORT_TO_FILE=1`, and the table / device-map paths for the KVM
    fleet.
  - `TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0`: disagg_lb's fix for a KMD 2.9.0 hang pinning large file-backed
    uploads. The engram tables stay memory-mapped from the checkpoint on the host.
- **Worker.** The models/*/dynamo.disagg.prefill.json schema: role prefill, `layers_per_chunk = kv_num_layers = 40`,
  `chunk_size = 8192`, `sp_factor = 4`, `max_seq_len = 1048576`, `kv_block_size = 64`, `max_slots`, `service_id`,
  `ack_shm_name = /tt_prefill_layer_acks_<service_id>`. **dsv4-disag**: plus `replay_window = 128`,
  `handoff_tail = 128`, `prefill_token_window = 3` (RuntimeConfig, types.hpp:235-243, engine_ext.cpp:303 / 337-338),
  and the runner then needs `PREFILL_CACHED_PREFIX=1`, `PREFILL_TOKEN_WINDOW=3` (the record layout) and
  `DS41_DECODER_SKIP=decode` (a replay chunk's global_write_start is above its start; P.51). The galaxy_8x4 run
  serves at chunk 5120 (the deployment's default since MB; 8192 is the experimental showcase).
- **This box (tests).** quietbox_2x2, SP 2 x TP 2, `PREFILL_FABRIC_MODE=2d`, chunk 2048 / max seq 4096, 2 slots.
  - The runner subprocess gets `TT_METAL_OPERATION_TIMEOUT_SECONDS=600` (K-80).
  - tt-d-gen is not built here and `serving.require_engine` is false, so tt-metal's prefill_producer feeds the runner
    with the server's plan and payload (K-78).
  - The runner tests serve layers 0-3, the contiguous prefix of the spec's subset.

## Questions for the owner

1. **Decode-side cache format.** (Stale since P.39 / P.42: Blaze decode exists, tt-blaze's DeepSeek-V4.1 ring.) Served
   today: the five config names and order above, 320-byte bfloat4_b row records for the compressed KV (bf16 rows by
   switch), Blaze's 192-byte fp8 index rows,
   the 128-row window snapshot. **dsv4-disag** declares its own test table with other names and sizes
   (engine/tests/integration/dsv4_tables.py:26-31: global_m2 [2, 8, 14] 1024 B, global [20] 2048 B, swa snapshot
   0-39 128 rows 2048 B): an integration-test layout, not a contract with this model; names, ids and record sizes
   must still match decode's real table (kv_chunk_table_loader.cpp). Answered 2026-12-21 (owner, PW.1): the
   compressed KV is served as 320-byte bfloat4_b row records by default (`COMPRESS_KV_SERVED=bfp4_rows`, the record
   decode's split BFP4 cache stores: records 16 x 320 / 32 x 320 B; `bf16` a switch value). OFF by default: the
   compressed-KV reuse layers as aliases of their source (`COMPRESS_KV_SERVE=alias`, migration_configs open point 8).
2. **Window KV memory at 1M.** 10 GiB per chip per slot on galaxy_4x4 when replicated over TP. Default: TP-dedup
   (2.5 GiB). The alternative, fp8 rows, is lossless for this fp8 data but not yet in the server's tools.
3. **Slots.** Default max_slots 1 at 1M on galaxy_4x4 (the window KV above per slot, on top of the weights);
   2 in the tests.
4. **Prefix reuse.** Default on, kv_block_size 64. The model handles any 32-aligned start.
5. **d2p (decode to prefill).** Default off (`d2p_enabled = false`, engine/include/engine/runtime/types.hpp:96). A
   pulled prefix arrives without its token ids, which the engram hash needs. Turning it on needs a token-id config
   in both tables.
6. **Server tooling for this model.** `tables.layout()` knows only 576 / 128-wide caches (tables.py:106-117), and
   kv_dump_compare assumes 32-row records, while the ratio-2 configs have 16. Default: our tests decode with explicit
   geometry; tt-d-gen needs a DeepSeek-V4 entry before a launch-harness run. **dsv4-disag** still has no DeepSeek-V4
   entry in tables.layout (tools/launch_harness/tables.py:106-117, MLA_WIDTH 576 only); it added the handoff_tail
   rule to the harness's prefill-KV range (validation.py:60-69 prefill_kv_end, checks.py:160-174) and a DS-V4 shaped
   table test (engine/tests/integration/dsv4_tables.py, run_dsv4_pd.sh).
7. **The runner smoke in this partial run.** It cannot answer, because it needs all 40 layers, yet K.1 requires
   `smoke_runner_ok == 1`. Default: run it on the deployment Galaxy and waive that metric for this run's K.1.
