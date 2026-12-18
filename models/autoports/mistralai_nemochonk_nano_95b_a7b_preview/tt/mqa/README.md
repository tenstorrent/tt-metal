# Sparse MQA (DSA) mixer stage

Eight blocks (idx 3, 7, 12, 17, 22, 27, 32, 36) use the sparse MQA mixer: 16 query heads x 256, one K/V head
(256), no RoPE, scale 1/16; a lightning indexer (4 heads x 128, relu, per-head weights) picks the top-2048 cached
positions per query (all positions while t < 2048). Math as in doc/ARCH.md §3; torch version in `golden.py`
(matches `reference/model.py` `Reference.mqa` exactly, max diff 0.0 on 2200 tokens).

Files: `golden.py` (fp32 parts), `cache.py` (paged caches, page copy kernel), `prefill.py` (ttnn ops),
`decode.py` + `kernels/mqa_decode_role.cpp` (fused decode stage), tests `tests/test_mqa_prefill.py`,
`tests/test_mqa_decode.py`, op probe `tests/probe_mqa_ops.py`.

## Caches (cache.py)

Per MQA layer, replicated on every chip:

| tensor | layout | bytes / token |
|---|---|---|
| `kv`  | ROW_MAJOR bf16 `[num_blocks * B, 512]`, row = `K(256) \| V(256)` | 1024 |
| `idx` | TILE bfp8_b `[num_blocks, 1, B, 128]` (indexer keys after LayerNorm) | 136 |

Block size B = 64 (multiple of 32; vLLM block tables index both tensors). Physical row of position p:
`pt[p // B] * B + p % B`. A row of `kv` is one 1 KB NoC read, which is what the decode gather needs (2048 random rows
per user per layer); the key tiles hold 32 positions so the indexer streams whole tiles.

Capacity: 1160 B per token per layer per chip, 9.28 KB per token per chip over the 8 layers.
`num_blocks_for(free_bytes_per_chip, B)` sizes the pool from measured free DRAM; with ~16 GB free per chip that is
~1.7 M cached tokens (all users together). `allocate(mesh, num_blocks, B)` / `allocate_all(...)` allocate.
Helpers: `fill_kv`, `fill_idx` (contiguous -> paged), `gather_kv`, `gather_idx` (paged -> contiguous), one
generic_op each (`kernels/page_copy_role.cpp`).

## Sharding decision (decode)

Bytes each chip must read per user per layer and step (t = context):

| layout | 4K | 32K | 1M | collectives per layer |
|---|---|---|---|---|
| R: caches replicated, chip = 4 of the 16 heads | 2.56 MB (5.0 us) | 6.46 MB (12.6 us) | 144.6 MB (282 us) | 0 |
| H: indexer keys sharded by context, K/V replicated | | 3.1 MB | 37.6 MB | 1 (top-k merge) |
| S: both sharded by context | | 1.6 MB | 36.2 MB | 2 |

Per step over the 8 layers at 32K: R 101 us (b1) / 1.6 ms (b16), H 49 us + 8 collectives, S 26 us + 16
collectives (~10+ us each on this mesh). v1 is R: no collective inside the stage, no extra hop for the indexer
result, the same program on every chip. Below ~64K tokens per user R costs at most a few us per layer more than H
once collective latency is counted; above that H/S win and are the next step (the decode kernel already scans an
arbitrary subset of key groups per core and merges top-k by histograms, so a cross-chip merge is one more
histogram round over the fabric).

## Prefill (prefill.py)

`prepare_mqa_weights(mesh, block)` -> dict of device weights (disk-cached under `ckpt.CACHE/mqa`).
`mqa_prefill(w, h, caches, page_table_row, start_pos)` -> per-chip partial `[1, 1, T, 3072]` (sum over chips =
the mixer output), as DESIGN.md "Shared helpers and the prefill stage API". `reduced=True` returns the replicated
output (all_gather instead of the caller's all-reduce). `start_pos % B == 0`. Design notes in the module docstring.

## Decode (decode.py, kernels/mqa_decode_role.cpp)

One program per chip; see the kernel header comment for the per-RISC split. Interface in the decode.py docstring.
