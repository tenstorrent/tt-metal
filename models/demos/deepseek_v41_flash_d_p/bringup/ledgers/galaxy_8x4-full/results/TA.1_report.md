# TA.1: serving cost of the index top-k fix (upstream 40d443f5bed1's DEST-bank wait)

Owner 2026-12-22. One session on this node: 'before' is the tree at 698e352bded (the header without the fix, measured by the orchestrator), 'after' is the tree with the fix.

## The change

`tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/experimental/ckernel_sfpu_topk_xl_split.h`, +3/-5. After the edit the file is byte-identical to 1737d867d7d (= upstream 40d443f5bed1). In `topk_xl_split::math_row`, MATH now waits for every posted PACK token on a K 512 row of two chunks (`need = posted` when `K == 512 && num_chunks == 2`). Both tiles of such a row share DEST bank 0 (DS41-613). No other file changed. The header is JIT-compiled, so no rebuild is needed; the resident runner restarts on the edit (F380, DS41-614).

There is no model Setting: the owner ordered "nothing else". The two sides are the header without the fix and with it.

## Reach (TW.1, from the code)

- Case A: the ratio-2 index layers 2 / 8 / 14 on the plain top-k path, as a packed 2048 segment.
  - History 131072 gives 66560 keys; history 262144 gives 132096 keys.
  - The later segment of 2 chunks of 512 runs `math_row<512>(2)`.
- History 1024000 takes the block path. It is the control: no change is expected there.

## Expected (written before the measurement)

| | device a chunk | host a chunk |
|---|---|---|
| expected | ~0 (TW.1 op level: within +-0.5 %, e.g. 428.9 -> 431.2 us a packed 256-row call; at most 3 calls a chunk) | 0 |

TW.1's op-level probe: 0 wrong and 0 non-deterministic outputs on either side (1743 calls x 32 chips a side), with the same bytes.

## A/B (the orchestrator's measurement; the owner decides)

| cell | before (no fix) | after (fix) |
|---|---|---|
| lanes 4x2k @131072: steady device ms / indexer top-k ms / tok/s / resumed b2b wall ms | _orchestrator_ | _orchestrator_ |
| lanes 4x2k @262144: steady device ms / indexer top-k ms / tok/s / resumed b2b wall ms | _orchestrator_ | _orchestrator_ |
| lanes 4x2k @1024000 (control): steady device ms / indexer top-k ms / tok/s / resumed b2b wall ms | _orchestrator_ | _orchestrator_ |
| determinism max abs diff | _orchestrator_ | _orchestrator_ |
| no_rebuild pass / program builds after warm-up | _orchestrator_ | _orchestrator_ |

The agent ran no device measurement in this task (owner order).
