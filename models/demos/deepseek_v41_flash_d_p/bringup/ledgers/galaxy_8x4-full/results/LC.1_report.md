# LC.1 (OWNER 2026-12-07, cleanup): qk_bf16 and the plain-LoFi path removed

## What changed
- Fork `ttnn.bringup.ds41.ring_indexer_score`: option `qk_bf16` removed (attribute, program hash entry, API / nanobind
  argument, the cb_qk bf16 branch of the ring factory). No kernel code was specific to it. CHANGELOG, README, INDEX.md
  updated; tests/unit/test_qk_transposed.py drops the bf16-tile checks (block maxes now checked on qk_transposed +
  qk_lofi).
- Model: Setting `INDEXER_QK_FIDELITY` removed (settings, hooks call-time lists), `tt/indexer.py` `qk_lofi()`,
  `_score_ckc_lofi` and the `score_ckc` property removed (`score_ckc` is the ATTN_FIDELITY config built once).
  `INDEXER_QK_LOFI`: on (default: qk_transposed + qk_lofi) / off (the HiFi2 path). Before LC.1, off fell back to
  INDEXER_QK_FIDELITY's default lofi; now off is HiFi2.
- Probes: test_il0_qk_lofi_probe.py deleted; test_il1_qk_probe.py (hifi2 / exact, byte differences fail, sha256 of
  each form), test_il1_model_probe.py (off = HiFi2), test_iv1_interleave.py / iv1_tables.py (sides off / on),
  test_iz1_score_zones.py (variant xb removed) updated. REMOVED.md: two rows.

## Shipped path bytes, before / after
The HiFi2 call (no qk option) is unchanged by the edit (qk_bf16 was False on it: the same CB format and hash inputs).
The shipped call is compared with it byte for byte on the held model's TtIndexer (the dynamic glued form: lane_ranges,
keys_gathered, q chunk 128 at 256 rows a chip, the block-select epilogue at 1M), every chip. IL.1 recorded 0
differences between the same two calls before the change, so the shipped bytes did not move.

| history | scores differing | block maxes differing | deterministic | top-512 vs native (hifi2 / exact) | sha256 (both forms) |
|---|---|---|---|---|---|
| 131072 | 0 / 570,425,344 | n/a (no block select) | yes | 0.8527 / 0.8527 | 40819916fcedd645bef6df3f9224ab3ecf4afc8d51f3a98127f5c3cb31aeeff8 |
| 1024000 | 0 / 4,227,858,432 | 0 | yes | 0.8143 / 0.8143 | 86ce98396bd6f49388fe693bd04547085806ce01b11504eebd9b02b99754402f |

Fork checks on the 8x4 held mesh (tests/perf/test_il1_fork_check.py: qk_transposed x 3 geometries, the refusals,
block_max_compute default path): passed. One resident request (20261207-103451-87eac1), 1 model load, 0 extra opens.

Re-run (resident submit, the gate's walls env):
`IL1_N=1 scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_qk_probe.py models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_fork_check.py`
