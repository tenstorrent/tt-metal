# Task 1463 notes (Flash port: darkening with the on-device two-time mix)

State at 17:30 PST 12-07 (run 5354). Budget: about $16 of $50 left. Each tool call costs about $1: batch commands.

## Done
- Step 1: rule addendum `/home/smarton/fasth3/private/flash/RULE-port-add-1463.txt` (sha256 ca7088f2...; rows Y, L, P; outcomes a/b/c).
- Step 2 (cell cpu-embed-compare): no formula or input difference between heads. The mix cancels 35x-150x per channel
  (emb_t up to 467, emb_r up to 1414, mix at most 26), so a device relative error of 1e-4 in a stage is about 1% of temb.
  Files: `/home/smarton/fasth3/data/t1463/embed_cpu.json`, `embed_host64.pt`.
- Scratch arm M-host: branch `t1463-mhost-scratch` = land head 10155687b2b4 + 975b45d687df (host float64 mix back; CPU 44 pass,
  1 expected failure `test_endpoint_embedder_is_read_from_the_flash_folder_and_padded`). Candidate for outcome (b).
- Rig in the project root `tt-project/t1463/` (commits 98ae6e2d3182, 6666a870066f on fasth3-opt): blx04-submit.sh, chain1463.sh,
  launch1463.sh, job1463.sh, run1463.sh, drive_flash1463.py, embed_cpu.py, post1463.sh, post1463.py, after1463.sh.
  The untracked `tt-project/` folder inside this worktree is a stale copy: ignore it.
- Dry run of post1463.py on existing clips (separate jobs): mean Y at frames 8/24/120: A 122.18/121.29/120.35;
  land head S (flashs2, device mix) 120.90/120.17/120.01 (mean -0.89 after frame 0); earlier head S (flashs1, host mix)
  122.18/121.31/120.80 (mean +0.13). Latent PCC to A 0.9866 / 0.9887.

## Running
- Step 3 job 1: chain `c1463a` (label mx1), blx04 broker job 716 submitted 17:14 PST; up to 3 jobs (exit 7 resubmits).
  Log `tt-project/state/runs/5354/c1463a.log`; state `tt-project/t1463/c1463a.state`; ends with `tt-project/t1463/c1463a.done`.
  Arms under `/home/smarton/fasth3/data/t1463/out/`: `mdev1` (land head, read-back `readback.json` or `readback.error.json`),
  `mhost1` (975b45d687df), `mdevb1` (land head again: the spread). Each: `run.last.log`, `results.jsonl`, `arm.ok`.
- Detached `c1463p` (`after1463.sh`): waits for `c1463a.done`, then runs `post1463.sh 1`. Results in
  `/home/smarton/fasth3/data/t1463/post/`: `measure.out`, `measure.json`, `dark/<arm>.txt`, `steps/<pair>.json`,
  `sheets/f008.jpg f024.jpg f120.jpg f242.jpg diff-vs-A-f024.jpg diff-vs-A-f120.jpg`, `log/post.log`.

## Next step (the wake)
1. One command: `tail -5` of c1463a.log, `cat` post/measure.out, post/dark/*.txt, `head -c 1500` of each steps json and of
   mdev1/readback.json, the `clip_s` rows of each arm's results.jsonl. A failed job: its last 20 log lines and first error line.
2. Open sheets f024.jpg and f120.jpg (Read tool) before any number is posted.
3. `ttp note "ROWS flash-port dark ..."` (at most 3 parts under 1,100 chars); `ttp obligation progress o569 "..."`.
4. Decide by the addendum: (a) M-dev within spread of A: head 10155687b2b4 stays; (b) M-host matches A and M-dev does not:
   device fix only if the read-back names one op, else land branch from 10155687b2b4 with the host mix (cherry-pick
   975b45d687df, fix the expected-failure test and the device test's last assert, add a CPU test that fails without it);
   (c) neither: rows to the coordinator.
5. Job 2 on the FINAL head (not submitted; a swap run on the land head would be wasted under (b)): label wx2, rule 5.6 swap
   and W1, way-back checks, one device test case. Before it, fix in drive_flash1463.py: `_embedder_states` names the
   non-existent `_load_time_embedder_states` (use `_fused_time_embedder_states()`); clip names collide when a token repeats
   in a plan (H1/H2, F1/F2); `two_time` of a swapped-in transformer is attached at the next `_prepare_transformer`, so
   check it after the render. W2's single-file render (10Eros-Max) is not made: base-models-first Restriction.
6. Step 5: `ttp checks --target origin/ltx-rt`, Flash and HyperFlow CPU files by exact id, ponytail lane, no push.
   If the budget cannot hold steps 5-6: hand off done with a `continue:` follow-up naming head, rows and what is left.
- Commit hook: `SKIP=check-models-do-not-import-tests` (fails on models/tt_dit/tools/diffvae_bench.py:756, not ours).
