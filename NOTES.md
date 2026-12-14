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

## State at 11:15 PST 12-14 (run 7468, after the 5th compaction)

Done:
- Code commit bd1364aa100a (encoder + CPU test), base c1386094baad. Not pushed (no_push).
- CPU test on yyz2-d30u08's host CPUs, devices hidden (`dry1909.sh unit`): 1 passed. On the base's encoder file
  (`dry1909.sh unitbase`): 1 failed, `['linear', 'minimal_matmul']` against `['minimal_matmul', 'minimal_matmul']`
  (test_policy_minimax_h3.py:626). First try of both ended before any test with
  `ValueError: option names {'--tt-arch'} already added`: `-p conftest` loaded the tree's conftest twice for a test
  file inside the tree. Fix: `-p conftest` only in `collect` mode (dry1909.sh, copied to the box).
- Driver dry collect on the box: `test_t1909proj[NOTSET-4x8_serving]`, 1 collected.
- Staged on yyz2-d30u08 by tt-project/t1909/stage1909.sh: $T/tree-bd1364aa100a, $T/t1909/{bin,in,job.env,*.sha256}.
  Machine change ledger #10568 (undo: rm the two folders; expires 12-21).
- Box read at 11:13 PST: broker in its post-job reset and hold, job 294 of task 1891 queued, 32 chips, load 32.

Next step (exact):
1. `ssh yyz2-d30u08 'tt-device-mcp status | head -14'`: send only when no job of tasks 1908, 1891 or 1895 runs or
   waits and no hold is on.
2. From the project root:
   `ttp detach t1909-job --idle-ok "waits on the yyz2-d30u08 broker" --step none -- tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1909 proj1 570 "encoder-only proj candidate bd1364aa100a: fixed vs own length before/after, 5 saved cases" -- bash /mnt/raid/smarton/fasth3-d30u08/t1909/bin/flash1909.sh proj1`
   rc 7 = stopped on time: send the same tag again (it resumes at the next case); write the reason first.
3. Rows: `ssh yyz2-d30u08 cat /mnt/raid/smarton/fasth3-d30u08/t1909/out/proj1/loc.jsonl` -> tt-project/t1909/proj1.loc.jsonl;
   read the `ab` (after/before), `own`, `saved` and `run` rows.
4. Notes: `ttp note --reply 81cd187f30873517 ...` (under 4,000 chars, ends `[Authored by AI]`) and
   `ttp note "ROWS encoder proj candidate: ..."`.
5. Ponytail lane (opus subagent), `ttp slop --diff c1386094baad..HEAD`, `ttp checks --target origin/ltx-rt`,
   tp-commit of tt-project/t1909/, result.json with no_push.
