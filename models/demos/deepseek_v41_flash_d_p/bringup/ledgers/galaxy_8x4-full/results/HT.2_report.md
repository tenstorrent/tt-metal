# HT.2: prompt isolation of a packed chunk with a segment ending inside it (noeng / eng)

Gate: `gate HT.2 --check` printed PASS HT.2 (test_determinism, test_tails_isolation and test_served_isolation).

## Model change
tt/gather_hide.py Hide.tails: the basic (non-owned) tail loop is replaced by a RuntimeError that names the reason
(DS41-616: bf16 history is refused by sdpa_lanes, and bfp4 makes every gathered source owned). The owned branch and the
engine branch are unchanged.

## Test: tests/packed/test_tails_isolation.py
- Settings: the gate's shipped settings (bfp4 history, fused compressor, every packed switch on). The eng variant sets
  GATHER_ENGINE_ALWAYS=on at call time, on the same load.
- Case: J [0,8192), J [8192,14336), then J[14336,16384) | K | L | M [0,2048). J starts at 14336 % 8192 = 6144 and ends at
  16384 < 14336 + 8192, so its tail is trimmed to 2 periods.
- Poison: before every case-chunk call (alone and packed, 12 calls in all), the 3 owned history buffers are filled with
  0x77.
- Slots: eng's packed slots are rotated (J K L M -> 3 0 1 2). Bystander slots are 4, 5 and 14, digested at the variant
  boundaries.

| metric (case chunk, 2 runs) | noeng | eng |
|---|---|---|
| Hide.tails owned / engine / other | 6 / 0 / 0 | 0 / 6 / 0 |
| plans basic / engine | 2 / 0 | 0 / 2 |
| owned_tails_send calls (rows) | 6 (3072) | 0 (0) |
| engine launches carrying the tails piece | 0 | 6 |
| tail entries trimmed to the segment end | 6 | 6 |
| mismatches vs alone: outputs / served / acks / bystanders | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| repeat mismatches | 0 | 0 |
| program builds (recorded, not gated) | 0 | 3 (the forced engine's first calls) |

- Canary: 0. Fallback: 0. Model loads: 0 (it reused the load of the shared process). Wall time: 206 s.
- Result: no mismatch. Both live tail paths keep prompt isolation when a segment ends inside the chunk.
