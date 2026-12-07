# Task 1444: HyperFlow Flash on ltx-rt (notes; times PST, 2026-12-07)

Work one step per run, reads small (coordinator, 12:28): no read over 150 lines, logs by `tail -c 1500`.

## State
- Branch `ttp/t1444-hyperflow-flash-on-ltx-rt-as-a-model-opt`, code head `8dd303a1d6d0` on ltx-rt `9ef37adb150f`:
  `7c937b9b08b4` port, `397237914f25` end-to-end device test, `8dd303a1d6d0` `adopt` (class swap on a built
  pipeline), `_lowres_weights` = Flash digest, `_build_transformer` reads the config again.
- CPU: `test_flash_minimax_h3.py` 16 passed (13:0x) on the head. Not yet run: touched minimax_h3 unit tests,
  `ttp slop --diff`, `ttp checks --target origin/ltx-rt`, self-check of the 3 new tests on the base commit.
- Commit hook `check-models-do-not-import-tests` fails on ltx-rt's own `models/tt_dit/tools/diffvae_bench.py:756`
  (LTX file, not ours): commit with `SKIP=check-models-do-not-import-tests`.
- Weights: `/home/smarton/fasth3/data/flash` (52G, ledger 7870). Job data `/home/smarton/fasth3/data/t1444`
  (ledger 7871): `tree-<sha12>`, `dit_cache` (Flash leaf = reflink of task 1445's arm-A leaf, 504 tensors), `jit`
  (reflink of t1429's), `frames`, `cases.json`, `out/<label>/`.
- Rig (project root, tp-committed 84c35d39a16e): `tt-project/t1444/{prep1444.sh,run1444.sh,drive_flash1444.py,
  chain1444.sh,blx04-submit.sh}`.
  - `prep1444.sh <sha>`: stages the tree copy of a head (git archive: minutes under host load; run detached).
  - `run1444.sh <sha> <label> <570|check> <plan> [opt|-]`; labels `flashs*` arm S, `flasho*` arm O, `flashw1*`
    swap Flash first, `flashw2*` swap HyperFlow first.
  - `T1444_SHA=<sha> ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1444/chain1444.sh
    <name> <label> <plan> [opt|-] [max jobs]` from the project root.
  - Tokens: `[w][h](ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)`, `swaph`, `swapf`
    (w = warm-up clip, not counted; h = rendered by HyperFlow; e first+last, a first picture, t text).
- Arms: S = `MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0` (as 8-step HyperFlow is served); O = S plus AGMM accurate,
  hifi4 on QKV/FF-up/SDPA/VAE matmuls, step cache off, AdaLN precompute off, prompt reuse off.
- Rules written first: `/home/smarton/fasth3/private/flash/RULE-port.txt` (5.1-5.6, 6.1-6.6).
- Reuse list: `/home/smarton/fasth3/private/fast-hyperflow/FLASH-REUSE.txt` (requests, noise hashes, served clips,
  measures, post step). Served S warm: 22.5-22.7 s stream, 20.8 s text, 20.4-22.4 s first picture; forward 2.54 s.

## Learned
- Flash `_timestep_rows` returns `(rows of padded width, None)`: both times go into one host row. Whether the
  device's `StateTensor` time inputs take the width change after a class swap is open until the swap job.
- Task 1445's driver skips every warm-up clip (3-tuple compared with a 4-tuple); fixed in `drive_flash1444.py`.
- Estimate for 6 dense forwards at 10 s: 2.3 s fixed + 6 x 2.54 s = about 17.5 s (author's table 12.87 s).

## Next steps (in the coordinator's order)
1. First job, arm S on the head (see "Running" below); read `out/flashs1/results.jsonl` (call_s, step_t, marks).
2. Rows at 10 s (S and O; text, first picture, first+last) with the split, against 8.0 s; then 5 s (124 frames;
   121 sits under the authors' floor of 124) and 15 s (362) -> note `ROWS flash seconds`.
3. Arm O against task 1445's clip A (rules 5.1-5.4), S against O (5.5), swaps W1/W2 (5.6):
   W1 `flashw1`: `mos-n107-f6-t-s44,swaph,hex4s-n243-f8-e-s44`; W2 `flashw2`: `hmos-n107-f8-t-s44,swapf,
   ex4s-n243-f6-e-s44` (must equal arm S's clip). First clips 6.1-6.6 -> `ROWS flash first-clips` naming the head.
   Delete lossless frames once rows are written (disk order, message id 3804).
4. CPU checks, `why this size:` line (head adds over 400 lines), ponytail review lane, land branch + `ttp push`,
   `landed:` note, note to sulphur.

## Running
- 12:51 PST: detached `flashseq1` (`tt-project/t1444/seq1444.sh 8dd303a1d6d0...`, root commit 9b9d0ce4c8ca): chains
  `flashs1` (arm S) -> if clean `flasho1` (arm O), `flashw1` (Flash, swap to HyperFlow, render), `flashw2`
  (HyperFlow, swap to Flash, render). S/O plan `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44`, optional
  `wmos-n243-f6-t-s44,mos-n243-f6-t-s44,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44`; at most 2 jobs a chain.
- First job: blx04 job 642, accepted 12:51:48 PST, behind jobs 637-641 of other tasks (about 30-40 min).
- Read per chain (project root): `tail -c 600 tt-project/t1444/<chain>.results`; a job's records:
  `/home/smarton/fasth3/data/t1444/out/<label>/{results.jsonl,setup.jsonl,times.json,stopped,done}`; job log by
  `tt-device-mcp logs -j <id> | tail -c 1500` or grep -m 20.
- Probe for the wake: `grep -q 'chain done' tt-project/t1444/flashs1.results` (arm S's chain ended; O and the
  swaps go on behind it); all four: `ttp detach --check tt-project/state/runs/5289/flashseq1.rc`.
- Input checks passed 12:49 PST for all four labels on 8dd303a1d6d0 (build e73131f2687c, Flash leaf 914cbb9c38f9);
  the driver collects on CPU (1 test).
- 12:52 PST update (coordinator): the push gate collects no HyperFlow or Flash unit test file; before the landing
  run by exact id on the head to be pushed and give pass counts: `test_flash_minimax_h3.py` and
  `models/tt_dit/tests/unit/test_minimax_h3_hyperflow.py`; never edit the gate script. Author's branch as is at
  10 s on blx04: 15.9 / 16.1 s a clip (6 x 2.19 s + 0.2 s set-up, decode 1.6 s, sound 0.4 s, encodes 0.5 s).
- 13:00 PST: code head is now `07854f93db9b` = `8dd303a1d6d0` + one test line
  (`test_sol_schedule_minimax_h3.py`: its stub hands the config through `_read_config`, which `_build_transformer`
  now calls). Runtime files equal the head the device jobs run (`git diff --stat 8dd303a1d6d0 07854f93db9b -- models`
  = that test file only). CPU on 07854f93db9b: 51 passed (16 Flash + `unit/test_minimax_h3_hyperflow.py` + the
  7 cases of the changed test), wrapper `/home/smarton/fasth3/data/t1444/tmp/cpu-flash.sh <ids>` through
  `tt-project/harness/bin/fasth3-cpu`.
- 13:00 PST: `ttp checks --target origin/ltx-rt --detach` on 07854f93db9b: output
  `tt-project/state/runs/5289/checks.out`, exit code `checks.rc`; probe `ttp checks --result
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/5289` (`--passed` for pass only).
- The landing head will need its own device run if runtime files change again (review fixes): one arm S job and
  one swap job on that exact head.

## Task 1456 (fix of review 1455), run 5314, 2026-12-07 13:35 PST: stopped on budget, nothing tested

Code commit 0eeeb097b095 holds the edits for findings 1-3. No test has run on it and no device job was started.
- Done in code: transformer file back to ltx-rt (no temb_from_host); base pipeline back to ltx-rt plus the
  _build_transformer config re-read, a new _partition_dir hook and _read_checkpoint_tensors (moved from Turbo);
  Flash: host time embedding, _timestep_rows, read_flash_tensors, create_pipeline override and densified_linears
  gone, _prepare_transformer sets transformer.two_time (endpoint tensors read from the Flash folder, padded),
  _step_endpoints calls MiniMaxH3HyperFlow.endpoints, _read_safetensors goes through the base reader,
  resolve_flash_dir catches LocalEntryNotFoundError; unit tests rewritten on _built_base_pipeline + adopt;
  device test parametrized (task, forwards, duration), no env vars.
- CPU run failed before collecting: wrapper = /home/smarton/fasth3/data/t1444/tmp/cpu-flash.sh with W set to
  worktrees/t1456, through fasth3-cpu. First error line:
  "E   ModuleNotFoundError: No module named 'ttnn.comparison'" (conftest.py:22 ->
  tt_py_test_utils_common/utility_functions.py:18). The t1140-land build's ttnn lacks that module for this
  worktree's conftest; cause not looked into.
- Left: get the two unit files running by exact id and fix what fails; a CPU test that _prepare_transformer
  sets two_time with the gate and padded endpoint weights; each test's failing result without the change;
  ttp slop --diff; land branch from origin/ltx-rt (code commits only) with a true "why this size:" line; the
  arm O PSNR floor written before the compare; blx04 jobs on the land head (arm S, arm O, W1, W2, one case of
  the device test or cut the file); ttp checks --target origin/ltx-rt; the ponytail lane.
- To check on the device: after W1 (Flash then HyperFlow) the rebuilt transformer must not keep Flash's two_time.
