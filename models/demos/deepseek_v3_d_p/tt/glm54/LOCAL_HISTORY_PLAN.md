# Chip-local pass-2 history experiment

## Goal and controls

Compare placement alone while preserving the ring and the existing shared-window implementation. Start from local snapshot af4137e565a on pinned tt-metal 8932d3e6b32. Keep HEAD, the index, existing work and the half-hourly ring check intact.

| TT_GLM54_EXPERIMENTAL_SHARED_WINDOW | TT_GLM54_WINDOW_LOCAL_HISTORY | Placement |
|---|---|---|
| unset or 0 | any | Four-chunk ring, unchanged default |
| 1 | unset or 0 | Current fixed owner, fabric transfer |
| 1 | 1 | Chip-local DRAM, experimental |

Keep TT_GLM54_WINDOW_OVERLAP and TT_GLM54_WINDOW_FUSE independent of placement. Read placement at construction, include it in cached history identity and kernel selection, and never reinterpret a captured trace or a live prefix under a different layout. Migration remains disabled.

## Address contract

Let C be the physical chunk capacity (5120), S = C / 32 (160) and [s,e) the valid part of a chunk. Position p maps to shared scratch row (s % C + p − s) mod (2C). Its chip is floor(p / S) mod 32. Subtracting whole chunks changes only the half, even for short or rotated writes. Keep the existing SP-major indexing. Nothing in this change makes attention itself local.

On each chip, reserve 128 rows per slot and layer. Only the scratch owner writes token p at row (slot × layers + layer) × 128 + p % 128. Earlier versions may leave stale bytes elsewhere. Read only the owner of a valid absolute position. Reset the selected entry on every chip at request start. Keep the fixed-owner source descriptors restricted to the old layout.

| First chunk | SAVE | RESTORE before the next chunk |
|---|---|---|
| [0, 2000) | 48 rows on chip 11 and 80 on chip 12 | 47 and 80 on the same two chips |
| [0, 2048) | 128 on chip 12 | 127 on chip 12, then write at row 2048 |
| [0, 5120) | 128 on chip 31 | 127 on chip 31 at scratch rows 10113–10239 |
| [32, 5152) | 96 on chip 31 and 32 on chip 0 | 95 and 32 across the wrap |

## Implementation sequence

1. Extend the existing transfer operation and its validation. Select a local data-movement program without fabric connections, landing buffers, peer counters or a gather semaphore. Keep the fixed path and its checks. Distinguish the layouts even when the two tensor sizes coincide.
2. Copy all 656 FP8 payload bytes and zero the 48 alignment bytes. Copy all 1,152 bytes for BF16. RESTORE reads [max(0,s−127),s). SAVE writes [max(s,e−128),e). Never overwrite older valid rows on short appends. Drain reads and writes before reusing staging or returning. A paired call saves layer N then restores N+1. The dispatcher consumes the same two-chunk scratch layout as before.
3. Keep stage lookahead and pre-send eligibility unchanged. Join communication and sparse SDPA before output projection completes. Preserve the pass-specific KV acknowledgment before residual and FFN. Verify that mesh ordering covers visibility without depending on the old transfer's peer barriers.
4. Exercise independent row oracles, poisoned scratch, two short appends, inactive slots, owner changes, partial chunks, paired and single modes, trace metadata changes and the actual receiver. Compare FP8 and BF16 and check the fixed path after switching. Use scripts/run_safe_pytest.sh on the reserved Galaxy for every pytest run.
5. Measure allocator use and complete window cost, then compare integrated isolated G2 against fixed owner and ring at matched settings with and without bank A pre-send. Repeat in reverse order. Record medians, p95 and variation. A reduction in transfer time alone cannot establish end-to-end parity.

## Cost and decision

At 33 slots × 28 layers × 128 rows × 704 bytes, each chip reserves 79.40625 MiB of history plus the existing 0.215 MiB scratch before rounding. This costs about 76.91 MiB/chip over fixed ownership and saves about 317.41 MiB/chip over the ring. Measure rather than infer actual allocation. Keep the experiment opt-in until all original accuracy, component performance, peak memory and pipeline gates pass. Revert to the prior shared layout by unsetting the new switch and rebuilding the runtime with fresh cache state.
