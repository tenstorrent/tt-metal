# paged_sparse_sdpa (ttnn.transformer.sparse_sdpa with paged_kv)

The sparse DSA prefill attention (`ttnn.transformer.sparse_sdpa`) takes its keys as ONE dense ROW_MAJOR tensor
`kv [1,1,T,512]` indexed by token id, so every DSA layer of every prefill chunk copied the user's whole prefix out
of the paged TILE latent cache into a fresh ROW_MAJOR tensor (1 KiB per position per chip, 1 GiB at 1 M). On the
served 1 M profile (4 resident users per row, ~2 GiB of headroom beside the caches) that transient killed the
per-row waves at 378 K, 477 K and 112 K positions in three different ways (two copies, a growing copy against a
fragmented bank, a constant copy against the scorer's blocks) and a resident scratch left no room for a chunk's MoE
buffers (`doc/mesh/README.md`, 2026-10-30). This op reads the cache in place.

| tensor | shape | dtype / layout | role |
|---|---|---|---|
| `q` | `[1, H, S, K_DIM]` (H % 32 == 0) | bf16 ROW_MAJOR, DRAM interleaved | the absorbed queries (as the stock op) |
| `cache` | `[max_blocks, 1, 32, K_DIM]` | bf16 TILE, DRAM interleaved | the paged latent cache (read in place) |
| `indices` | `[1, 1, S, TOPK]` | uint32 ROW_MAJOR | the index rows: 4-token pools (ids 4p..4p+3 at row positions 4g..4g+3), the tail pool's ids, then 0xFFFFFFFF sentinels |
| `out` | `[1, H, S, v_dim]` | bf16 ROW_MAJOR | the attention output (allocated here) |

Scalars: `slot_block0` = the user's first physical block (the identity page table: block of token `id` =
`slot_block0 + id // 32`), `blocks_per_seq` (ids outside the user's pages read as zero rows), `v_dim`, `scale`,
`k_chunk_size` (128), `pool` (4).

The op is `ttnn.transformer.sparse_sdpa(q, cache, indices, v_dim, kv_format=BF16, scale, k_chunk_size,
paged_kv=SparsePagedKV(slot_block0, blocks_per_seq, pool))`: the stock op's reader gathers each K chunk's pools out of
the cache's tiles into the recipe's K tiles (a 4-token pool is 4 consecutive rows inside one 16-row face of the source
block and of the destination tile: one read of 128 contiguous bytes per tile and face column, the 64-byte DRAM
alignment Blackhole needs; the writer gathers the odd head-dim tiles on its NoC), zeroes the rows at or past nv, and
compute skips the K tilize. Everything else is the stock sparse_sdpa (the precision recipes; default STANDARD).

Contract: bit-identical to `ttnn.transformer.sparse_sdpa(q, user_rows_rm, indices)` on the same data (the same K tiles
and recipe steps); the index rows must have the pool structure above (the indexer's `expand_pools` output).

Test: `tests/custom_ops/test_paged_sparse_sdpa.py` (single chip: the op vs the stock op on the ROW_MAJOR copy at the
DSA shapes, pools + a short tail + sentinels, several users' slots, a second call with new indices).
