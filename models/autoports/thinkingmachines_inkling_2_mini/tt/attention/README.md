# TP4 attention

Each rank owns six query heads and two key/value heads. The first 70 workers of a 9 by 8 logical rectangle each produce one FP32 projection tile in CB16. A projection row contains the following 32-column tiles in order.

| Tiles | Content |
|---|---|
| 0–23 | Six queries |
| 24–47 | Six output gate vectors |
| 48–50 | Six 16-column relative queries |
| 51 | Six sink logits in columns 0–5 |
| 52–59 | Two keys |
| 60 | Four dynamic taps per key in columns 0–7, ignored for local attention |
| 61–68 | Two values |
| 69 | Four dynamic taps per value in columns 0–7, ignored for local attention |

## Device boundary

Use the `attention_buffers` allocation in addition to CB16 and CB3 for decode. Call `prologue_{read,compute,write}` then `sdpa_{read,compute,write}` on the corresponding processors. This consumes CB16 and pushes 24 BF16 gated context tiles into CB3 on all 72 cores. Enable TRISC2 RVV and FP32 destination accumulation. `Grid{worker, coordinate_offset, arrival_id, release_id}` uses 72 packed translated NoC coordinates in logical row order. The low byte is x and the next byte is y. Both semaphore values must start at zero. Barrier five clears the counter on worker 71 before release, then each worker clears its local release flag.

For contiguous prefill call `tt.attention.prefill.run(mesh, x, coeff, raw, pages, kv, profiles, out, start=start, valid_rows=n, full=full)`. Each rank supplies tiled FP32 projections of shape [round_up(n, 32), 2240] and receives a tiled BF16 output of shape [round_up(n, 32), 768]. The call updates raw and kv in place and returns out. Input row zero is at absolute position start. Any padding through the last output tile is zeroed. A single launch processes groups of 16 rows in causal order, so the next group can use the previous group's history.

| Argument | Layout per rank |
|---|---|
| coeff | Row-major BF16 [64, 128] from `packing.coefficients` |
| raw | Row-major BF16 [physical_pages × 12, 128] |
| pages | Row-major int32 [sequences, padded_page_count], 8-entry alignment and one row for contiguous prefill |
| kv | Tiled BF16 [physical_pages × 4, 128, 128] |
| profiles | Tiled BF16 [1056, 32, 32] from `packing.relative_bank` |
| full | True on global visits, false for a 1024-token window |

Decode takes an additional row-major int32 [1, 16] absolute positions tensor. A value of −1 disables a row. Each physical page holds K0, K1, V0, V1 in that order. Within each raw group the last three unconvolved rows occupy ring slots `(position % 128) % 3`. At a resumed prefix the page table must retain each of those three absolute positions, potentially spanning two pages. A partial page with newer writes needs its ring restored before replay. For a local layer, keep every page in the active window and schedule any page recycling after its final use.

## Checks and costs

Run the `probe` module with `--sdpa`, `--chunk`, or `--timing` through the job runner. It injects checkpoint projections from the CPU layer snapshots, tests the state ring, K and V, and compares every worker's gated context with the FP32 result. The timing inputs share synthetic repeated short prefixes at position 32768. Timing includes projection injection, excludes debug stores, and uses the median of three trace measurements after warmup. The `check_prefill` module exercises a single contiguous call and validates every output row, cache write and surviving ring entry. For lengths beyond the original chat it repeats only the normalized layer inputs and recomputes a causal FP32 attention reference.

| Attempt | Estimated h | Actual h | Result |
|---|---:|---:|---|
| Decode and 16-row prefill | 2.5 | 0.36 | Initial page reads had a DRAM/L1 alignment mismatch. Matched addresses modulo 64 and passed 10 decode and 20 contiguous cases across visits 0, 5, 18, 23 and 47. Relative gated-context error below 0.0035. |
| Isolated timing at position 32768 | 0.03 | 0.02 | B1 local/global 63.47/171.90 µs. B16 local/global 224.95/2022.66 µs. Useful KV lower bounds at 512 GB/s were 2.05/65.54 and 32.74/1048.58 µs. |
| Multi-tile prefill baseline | 0.25 | 0.15 | Ten launches on visits 0 and 5, including 47 rows at 125 and 512 rows at 1015. Maximum row error 0.009532, maximum gain error 0.000197. Local/global 1076/1222 µs at 128, 4593/5165 µs at 512 and 22701/26441 µs at 2048. |
