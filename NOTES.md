# Task 1909 notes (H3 audio encoder: one matmul program for pre_block.proj)

State at 11:03 PST 12-14 (run 7468):
- Code committed on `ttp/t1909-h3-audio-encoder-one-matmul-program-for-` (base c1386094baad): the encoder passes
  `Linear.forward(matmul_config=...)` one `ttnn.MinimalMatmulConfig(8, 8, 2, subblock 2x2, get_matmul_core_grid)`
  at `pre_block.proj`; new CPU test `test_voice_encoder_proj_runs_one_matmul_program_at_a_short_and_a_long_row_count`
  in tests/models/minimax_h3/test_policy_minimax_h3.py. NOT yet run (blx04 CPU held by a live stream): run it on
  yyz2-d30u08's host CPUs from the staged tree, devices hidden, on the head and with the base's encoder file.
- Device job not yet sent. Plan: tt-project/t1909/drive1909.py + box/flash1909.sh from task 1902's pattern
  (tt-project/t1902/drive1902.py, box/flash1902.sh), serving's device row (ring, 4352 B, l1_small 32768, trace
  640 MiB), F=1 only (MINIMAX_H3_AUDIO_T_SHARD=0; F=8 named not covered: the split hangs reference jobs).
  Cases: randn60800, randn60801 (/home/smarton/fasth3/data/t1886/edge/edge0a/par.pt), randn800 (1 hop) and voice.wav
  204000 (/home/smarton/fasth3/data/t1886/par/par0/par.pt). Per case: arm A (fixed) and B (own), each before
  (proj_matmul_config=None) and after; rows A vs B after at proj/mean/logs per channel, after vs before per arm,
  each arm vs task 1892's saved bytes.
- Staging: /mnt/raid/smarton/fasth3-d30u08/t1909/ (tree by rsync -c --link-dest=tree-c1386094baad, build
  build-a29b7b89691c, venv $T/venv). Ledger entry needed.
- Send only when no job of tasks 1908, 1891, 1895 runs or waits on yyz2-d30u08 (order 6005).

## State at 11:08 PST 12-14 (4th compaction)
- Code commit bd1364aa100a (encoder + CPU test, 46 lines, 2 files); the test has NOT run yet (blx04's CPU lock is held
  by a live stream): run it on yyz2-d30u08's host CPUs from the staged tree, devices hidden; once on the head, once
  with the base's encoder file (expect `['linear', 'minimal_matmul']`).
- Driver written: /home/smarton/fasth3/tt-metal/tt-project/t1909/drive1909.py (compiles). Per case 4 encodes
  (A/B x before/after), rows ab / own / saved / case_done in loc.jsonl; resumes after a stop.
- Next: box/flash1909.sh + box/dry1909.sh (from t1902/box), stage tree of bd1364aa100a under
  /mnt/raid/smarton/fasth3-d30u08/t1909 (rsync --link-dest=tree-c1386094baad), ledger entry, unit test + dry collect on
  the box, device-lint, read the broker, ONE send (tag proj1) when no job of 1908/1891/1895 runs or waits.
- Then: note --reply 81cd187f30873517 + ROWS note, ponytail (opus), slop, checks, tp-commit, result.json (no_push).
