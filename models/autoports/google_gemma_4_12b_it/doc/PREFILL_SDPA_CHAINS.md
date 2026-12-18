# Brief: K/V chain forwarding for chunked (paged) SDPA in prefill

The prefill path is `tt/prefill.py` (`Gemma4Prefill`). Attention for each layer is a call to
`ttnn.transformer.chunked_scaled_dot_product_attention` on the paged KV cache (about line 584, `_sdpa_prog` at
about line 276). The task: make the K/V read of a chunked call happen once per KV head instead of once per
(q chunk, q head) work unit, by enabling the existing K/V chains of the SDPA op for chunked paged calls.
The work is in tt-metal, outside the model folder. List every file you change in REPORT.md under "Changes
outside the model folder".

## Bound (why it pays)

- Gemma4 12B has 8 full-attention layers (every 6th): 16 q heads, 1 KV head, head dim 512. The other 40 layers
  are sliding (8 KV heads x 256, window 1024). The sliding K/V per call is at most one window, so this brief is
  about the full layers.
- The KV cache is bf16 (default from 86b6c306148 on). The K+V of one full layer at 32K context is
  32768 x 512 x 2 x 2 B = 67 MB.
- The SDPA factory splits Q into (head, q chunk) work units over the 110-core grid. `_sdpa_prog` lowers the q chunk
  until heads x chunks fill the grid: for a 512-row call that is q chunk 64, so 8 x 16 = 128 units. Without chains
  every unit streams the whole K/V prefix from DRAM, so a 512@32768 call reads about 128 x 67 MB = 8.6 GB. At the
  ~350 GB/s an all-core read reaches, that is about 24 ms per full layer, about 190 ms for the 8 full layers.
- With one K/V read per KV head, forwarded or multicast along a chain, the call is compute bound: about 3 ms per
  full layer at HiFi2 with fp32 accumulation. The expected saving is about 170 ms per 512-token chunk at 32K. The
  same mechanism applies to every chunk of a long prompt. At 262144 tokens with the 4096-row chunk, each later
  chunk reads its whole prefix 64 to 128 times, so the saving there is large too. Measure it; do not assume it.
- Measure the bound first: profile the 512@32768 case (below) and read `sdpa_full` against its FPU floor before
  changing code.

## Where the chains are turned off today (tt-metal at b06e23eb21d)

`ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp`:
- `kv_chain_mode_for` (line 238) returns 0 when `plain_kv_stream` is false. The call site (line 1434) passes
  `plain_kv_stream = !is_chunked && !has_sliding_window && !is_windowed` (line 1438), so every chunked call
  (`is_chunked`) has no chains.
- Mode meanings: 0 no chain; 1 the non-causal lock-step chain; 2 and 3 the causal prefix chains (reader forwards
  at 1-2 q tiles per chunk, writer forwards at 4). See `build_causal_chains` (line 345, called at about line 399),
  `kMaxCausalChainCores = 8` (line 280) and `causal_pairs_uniform` (line 222, required at line 269).
- `fp32_legacy_block_float_kv` (line 266) turns chains off for fp32 accumulation with block-float K/V. The bf16
  cache makes this gate false, so it no longer applies. Prefill keeps fp32 accumulation on for full layers
  (`sdpa_cfg[True]`; turning it off cost KL, attempt P3).
- The causal chains need `Sq_chunk_t <= 4`. Prefill's full layers use q chunk 128 (4 tiles) or, with the grid
  fill rule, 64 (2 tiles), and k chunk 128 (`GEMMA4_PREFILL_FA_CHUNKS`, default 128x128; head dim 512 fits L1 only
  at q 128).

`ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/reader_interleaved.cpp`:
- The per-q-chunk forward and receive decisions are at about lines 680-712. In the causal branch,
  `needed(qc)` (line 696) is the number of K chunks a q chunk needs. For a chunked call it must use the absolute
  chunk `chunked_q_chunk_offset + q_chunk`; `chunked_q_chunk_offset` is set at about lines 386-444 (and from
  `BATCHED_CHUNK_START` at line 493).
- K read: at line 760 the chunked branch calls `read_paged_chunk_with_padding` with the comment "forwarding not
  supported for paged mode". The non-paged branch reads into the forwarding slot with `read_chunk_for_forwarding`
  (line 19, used at line 781). V is the same at lines 1043-1065.
- What is needed: a paged version of `read_chunk_for_forwarding` (page table lookup as in
  `read_paged_chunk_with_padding`, `kernels/dataflow/dataflow_common.hpp` line 256, writing into the slot
  `cb_k.get_write_ptr()` the chain sends from). Receivers do not read DRAM, so they need no page table.
- The writer kernel computes the same K ranges (`writer_forwards`, mode 3). Keep the reader, writer and compute
  ranges identical.

## Constraints

- Results must not change. Prefill resume is bit-exact today: a prompt prefilled in pieces gives the same cache
  and logits as one pass (test below). Chains move data but must not change the order of any reduction. Check
  max|d| = 0 against the unchained op on the same inputs before anything else.
- Batch 1 per call; the page table comes from `tb["sdpa_parts"]` in `tt/prefill.py`. The served path also calls
  prefill with several users' segments (`multi`), one SDPA call per segment.
- Sliding layers pass `sliding_window_size=cfg.window`. Leave them unchained unless you measure a gain; their K/V
  per call is at most about one window.
- Device rules: one device job at a time, through
  `models/autoports/google_gemma_4_12b_it/scripts/devjob.sh <timeout_s> <log> -- <cmd>`. Jobs of 10 minutes at
  most. Commit before each job. Never run tt-smi reset yourself. A job that can hang must be killed by devjob's
  timeout or exit nonzero with unfiltered output, so that the queue resets the card. Do not leave uncommitted
  edits in files other jobs import (the working tree is shared).
- New behaviour goes in behind a switch, off by default, until the full `test_prefill` passes with it on.

## How to test

From the tt-metal root, with `source python_env/bin/activate; export PYTHONPATH=$PWD`, and
`T=models.autoports.google_gemma_4_12b_it.tests.test_prefill`:

1. Op level first: the chunked SDPA on the full-layer shape (16 q heads, 1 KV head, 512 head dim, block 128,
   bf16 cache) at chunk starts 0, 4096 and 32768, chained vs unchained, max|d| = 0.
   `scripts/probe/prefill_sdpa_sweep.py` builds these shapes (its cache is bfp8; switch it to bf16).
2. `python -m $T resume`: splits 301, 128+200 and 33+64+400 must print `bit-exact True` and RESUME PASS.
3. `python -m $T model --texts agentic,code,reasoning,window1536`: KL vs fp32 must not move from the bf16-KV
   numbers in REPORT.md (agentic 0.0278, code 0.0055, reasoning 0.0408, window1536 0.0908).
4. Speed: `python -m $T short --cases 512@4096,2048@4096,512@32768,2048@32768` (wall per chunk) and
   `python -m $T perf --lengths 4096,32768 --ops` (per-op times; `sdpa_full` against its floor). 262144 tokens
   (`--lengths 262144`, one run, about 4 minutes) once the shorter cases pass.
5. Report expected vs measured gain per case, with hours.
