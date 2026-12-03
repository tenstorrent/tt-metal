# residual_whole_block: free L1 so more residual rows are prefetched during the walk

This README was requested by the perf-coordinator as the graduation recipe.

## Layout
- `variant/`: a copy of the op (descriptor + kernels). Its kernel includes point into `variant/kernels/`. The knobs are
  `RWB_A_CHUNKS`, `RWB_A_SLOTS`, `RWB_B_CHUNKS`, `RWB_B_SLOTS` and `RWB_OUT_IN_RESIDUAL`. Setting them to 1 / 1 / 1 / 1 / False
  gives the op exactly.
- `baseline_kernels/`: a snapshot of the op's kernels taken when the experiment started.
- `test_rwb.py`: runs the real op and the variant on the same inputs. It prints each plan and the PCC / relative RMS
  against torch, and asserts that the variant output is bit-identical to the op's.
- `run.sh <tag> -k <token>`: one profiled run. It prints the device time per call in order (`parse_csv.py`) and the walk / epilogue zone
  split per call (`zones.py`, using the device log copied into `logs/<tag>.device.csv`).
- `graduate.diff`: a unified diff of the op's descriptor, `line_stream.hpp`, the reader and the writer against the variant, with the
  include paths mapped back to `kernels/`.

Usage: `RWB_KNOBS="RWB_A_CHUNKS=2;RWB_B_CHUNKS=2" RWB_ORDER=op,var ./run.sh mytag -k focus`. The case tokens are `focus`, `flux`
and `dom`.

## Recommended graduation: chunked line staging, CHUNKS = 2, SLOTS = 1 (both lines)
Kernel (`kernels/line_stream.hpp`):
- `gm_line::Stream` gains the template parameters `CHUNKS` and `SLOTS`. A turn's K-block is split into `NCH` contiguous chunks of
  `CU = ceil(UNITS / CHUNKS)` units. Each chunk is multicast with its own full pipe `send()` (handshake + payload + flag).
  On a non-turn round a receiver calls `receive(r + off)` `NCH` times. That is the only protocol change, and the
  mcast library is unchanged.
- Staging is `NSLOT = min(SLOTS, NCH)` chunk-sized slots. Before the turn, only the first `NSLOT` chunks are read (with
  the same WINDOW pacing). Chunk `c + NSLOT` is read into slot `c % NSLOT` right after chunk `c`'s send has fenced. Each slot
  has its own trid, `TRID + s` (1, 2). On the reader, trid 2 is otherwise used only by the R1a prefetch, which is
  exclusive with split lines. On the writer, trid 2 is otherwise used only by the R1b stream.
- `round()` takes a `ub(r)` functor that gives round r's unit bytes. A chunk past the round's valid bytes (the head-ramp
  deliveries) sends a 32-byte token. Compute never reads it, because it lands in K / M space the delivery does not cover.
- `CHUNKS = SLOTS = 1` compiles to the original code (one send, `bytes` as given).

Reader (B column line): passes `GM_LINE_CHUNKS` / `GM_LINE_SLOTS` to `BLine` and the unit-bytes lambda
`block_n_tiles * b_tile_bytes` (a unit is one K row, which is contiguous). The existing `b_line_read` works unchanged, because
it is handed a slot-shaped virtual base.

Writer (A row line): when `GM_LINE_CHUNKS > 1` the units are **M rows** (an A slot is `[m][a_stride]`, so a K range
is not contiguous). The new functor `a_line_read_rows(r, l1, m_lo, m_hi)` reads all of a row's valid K tiles, and
`a_line_ub(r) = a_stride * a_tile` (`kv` under `GM_COMPACT_A`). `K_ROWS` becomes `block_m_tiles`.

Host (descriptor):
- `a_stage_tiles(blk)` / `b_stage_tiles(blk)` = `min(SLOTS, nch) * CU * (block_k | block_n)` replace
  `act_kblock_tiles` / `weight_kblock_tiles` in `staging_bytes`, `output_cb_pages` (the B staging that is aliased into the
  output CB), and the `CB_ACT_STAGE` / `CB_WEIGHT_STAGE` sizes. The staged solve keeps pricing `block_k` with full-depth
  staging (`depth + 1`), so `block_k` is unchanged and S5 receives the L1 that chunking frees.
- The reader and writer defines are `GM_LINE_CHUNKS` (clamped to `block_k` / `block_m`) and `GM_LINE_SLOTS`.
- **The chunk count must be part of the solve. Do not use a constant.** Use CHUNKS > 1 only when full staging leaves
  `residual_rows < block_m` and CHUNKS buys rows. Where the whole residual already fits, chunking buys nothing and costs
  2-3 % of the walk: klein to_out 2048 104.7 -> 107.4 us, Qwen w_down 1221.8 -> 1250.7 us (medians of 3).

## Option: output packed in place over the residual (`RWB_OUT_IN_RESIDUAL`)
- Host: one `CBDescriptor` with two format descriptors, `CB_RESIDUAL_TILES` (page `r_tile`) and `CB_OUTPUT_TILES` (page
  `o_tile`), `total_size = block_m * block_n * r_tile`. There is no separate output CB, and `stage_in_output` is off, so the B
  staging gets its own CB. `_try_out_in_residual` accepts the plan only when the core walks one block, `r1g` is off,
  `o_tile <= r_tile`, and `allocated_bytes(...)` with `residual_rows = block_m` fits the budget.
- Kernels: no change. Compute packs output tile i at the residual tile i it has already unpacked (pack waits for math,
  and math waits for the unpack). The writer and the reader's tail-write share use the output CB pointers as before.
- Effect: the epilogue is never held up by the writer (46 us on every core for Qwen wo, against 46-126 before). To fit the
  whole block, though, Qwen wo needs staging of 33 tiles or less, which means 4 chunks per line, and the walk pays for it
  (+27 us). So the net result ties the CHUNKS = 2 option. It was flat on FLUX to_out.
