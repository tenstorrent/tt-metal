# ttnn.bringup.ds41.embedding

Made for and tested with deepseek_v41_flash_d_p only (no other model calls it; one that needs it copies it).

## Origin
copied from the legacy flat fork `ttnn/ttnn/bringup/embedding` @ `d952ddb31f348a667ebccbcef8b75817431e4ecb`. Entered as: a copy to extend. Moved by DS.2 (the legacy folder deleted), cleaned to what deepseek_v41_flash_d_p calls (CHANGELOG.md).

## What it does
Fork of `ttnn.embedding`: the stock op, plus an option that keeps its cores inside a rectangle of the compute grid, the
server order of the engine's ids (NC.9), and an index stride over UINT8 or BFLOAT16 rows (PW.1).

## Consider it instead of
`ttnn.embedding`, when an op may not use the whole grid (a Galaxy: at most 110 of a chip's 120 Tensix cores, agent rule 18).

## Options
- `max_grid` (ttnn.CoreCoord, default None): an interleaved output's work split runs on the rectangle (0, 0) .. (max_grid.x - 1, max_grid.y - 1). None: the whole grid, the stock op's program.

- `server_start`, `server_valid`, `clamp_max` (int, default None; all three or none; deepseek_v41_flash_d_p NC.9): the input is every mesh row's ids in the server's order ([SP, 1, W] uint32, the same on every chip); each chip embeds its natural-order rows [r W, (r + 1) W) of the chunk at server_start (r its mesh row), positions >= server_valid and ids > clamp_max read as clamp_max. server_start / server_valid are runtime values (no program per value). TILE output only.

- `index_stride` (int, default 1 = the stock program; deepseek_v41_flash_d_p PW.1): r > 1, output row i = weight row ids[r i] / r: a token-order index row picks whole r-token rows (the model's ratio-2 compressed-KV records). uint32 ROW_MAJOR ids of one batch, ids % r == 0 at the picked positions (the caller's), a GENERIC interleaved ROW_MAJOR output. The weight may be UINT8 on any ROW_MAJOR output (a byte copy of rows; e.g. 320 B bfloat4_b row records).

## Measured
8x4 Galaxy (deepseek_v41_flash_d_p FIX.15): 120 -> 110 cores a chip; per-op device time in that model's BREADCRUMBS FIX.15.
Server order (NC.9, 8x4, 8192 / 5120 chunks): vs the model's IdsReorder kernel + this op, same bytes; host 163-165 -> 133-134 us a call, device 42-48 -> 34-36 us (results/NC.9_layer.md).
Upstream sync @ d8954a394ca (P1.5b; #66604: a repeated token reuses the staged row): the model's calls exact vs torch on every chip, 3 repeats bit-identical, 0 program-cache growth on new server values; server order host 65-80 us a warm call without the all-gather (deepseek_v41_flash_d_p tests/test_emb_resync.py).

Index stride (PW.1, 8x4): the model's record moves byte-identical to the bf16 path's encoded rows on every chip
(deepseek_v41_flash_d_p tests/test_compress_kv_served.py PW.1 cases); its cost in the model: results/PW.1_report.md.

## Limits
Server order: GENERIC embeddings, uint32 ROW_MAJOR ids, a TILE interleaved output, the mesh rows as the SP axis. Only the interleaved paths take `max_grid`; sharded inputs / outputs keep their shard grid. Source tests not yet carried (tests/source.yaml: selection and baseline in task F.1; FIX.15 ran no fork suite on the 8x4, OV-25).

## How to call
`ttnn.bringup.ds41.embedding`(..., max_grid=ttnn.CoreCoord(11, 10)) — every other argument as the stock op.

## Used by
deepseek_v41_flash_d_p FIX.15: tt/attention.py window-cache server rows (TtWindowCache.write), tt/compressor.py served rows; NC.9: tt/model.embed (server order, tt/page_copy.IdsReorder.embed); PW.1: tt/compressor.record_rows (the served compressed-KV records' server-order / lane moves, index_stride = the ratio, UINT8 rows)

## History
CHANGELOG.md
