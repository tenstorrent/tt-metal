# GLM-5.4 prefill receiver experiment

The paired tt-d-gen branch carries the launcher and build instructions in `tools/prefill_decode/README.md`. Its serial service uses two `Worker` instances from `prefill_decode.py`. The fixture in `tests/glm54/prefill_pair.py` supplies synthetic weights, final norm and LM head. Each worker owns a complete, eager stack and its own fixed slots.

## State contract

| Config | Layer ID | Position | Bytes |
| --- | --- | --- | --- |
| 00 | Trunk layer | Natural token | KVPE, including positional fields |
| 01 | Owning full indexer’s trunk layer | Natural token | Tiled index keys |
| 02 | Trunk layer plus trunk depth | Ring offset or compact position | Pass-2 KVPE |

Only the index owners have physical slots. Ordinary configs publish up to the prefix capacity, while the real stride of both tensors includes four extra chunks. `Slab.address` accounts for that stride and carries the bank rotation across users. The compact staging allocation reserves one 32-row record per chip per user and loop layer. The table exposes four records total per user and loop layer.

At the agreed handoff H, worker A waits for the prefix to be quiescent. It copies rows for positions p in [max(0,H−128),H) from ring offset `2C + p % (2C)` to export row `p % 128` for chunk length C. Unused records are zero. Worker B receives the selected records, restores the canonical ring rows and verifies them before running the suffix. Scaled-FP8 rows retain the scale and RoPE fields. Host mirrors reconstruct page padding as zero. All copies are synchronous and preserve the original data types.

The normal runner can export the full-ring protobuf with `PREFILL_MIGRATION_EXPORT_TO_FILE=1` and `PREFILL_ENABLE_MIGRATION=0` on a single eager stage without MTP. Live publication stays disabled. This diagnostic table includes the entire working ring, so only use fresh or cleared slots. The local receiver builds its own per-request tables. A per-layer streaming implementation must stage the compact state before publishing the corresponding pass-2 acknowledgment.
