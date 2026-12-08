# t1463 state at the end of run 5384 (18:57 PST 12-07): read this first

Worktree W is left on the code branch `t1463-land` (ttp checks was started on it); notes are on this task branch.

- Verdict (b), posted: the on-device two-time mix darkens Flash; the host float64 mix matches the author's clip (job 716 rows below in the older notes).
- FINAL land head candidate: branch `t1463-land`, 5335e68f5e7e52bb6e56464bd7038272416e010c = 10155687b2b4 + 2c39be07ba8e (host float64 mix) + 5335e68f5e7e (adopt's way back `release`, tests, lean cuts, device test cut to one 600 s case). Not pushed; the push is task 1457's.
- CPU: 46 pass (command in the older notes; build tree tt-project/worktrees/t1442-build). 8 new test ids fail on 10155687b2b4.
- Ponytail on 5335e68f5e7e: pass, no block (tt-project/state/runs/5384/ponytail.json; copy it to the new run folder if the head is unchanged). One note not taken: Flash still builds and uploads the unused device time_embedder (the cut changes the converted cache, needs its own device run).
- Chain c1463b (rig commit f494d2c9aadd in the root, tt-project/t1463/): blx04 job 748 submitted 18:49 PST = job A, arm flashw2a: H0 (8-step HyperFlow) -> adopt Flash F1 -> release H1 -> adopt F2, plus wayback.json, readback_hyperflow.json, readback_turbo.json. Job B after A: arm e2e2b = device test `test_flash_end_to_end[NOTSET-4x8-fl2va-6fwd-10s]` (e2e.json), arm flashx2b = W2 build-only with /home/sulphur/models/v1/v1t.safetensors (loaded, checked, never rendered: base-models-first Restriction) then adopt Flash F3. Chain files: tt-project/t1463/c1463b.{log,state,done,results}. Outputs: /home/smarton/fasth3/data/t1463/out/{flashw2a,e2e2b,flashx2b}/.
- Post waiter after1463b writes /home/smarton/fasth3/data/t1463/post2/{summary.txt,measure.out,measure.json,pairs.json,dark/,steps/,sheets/} and deletes the lossless frames folders if the chain ended 0.
- ttp checks --target origin/ltx-rt on 5335e68f5e7e: started detached, was waiting for a host checks slot at 18:55 PST. Result: `ttp checks --result tt-project/state/runs/5384` (checks.out, checks.rc there).

## Next steps for the wake (read caps: head -c 3000)
1. post2/summary.txt: row Y = F1 against the author's clip A (within 0.5 grey level at frames 8 and 24, mean after frame 0; rows 5.2, 5.4, 5.5 again); W1 = H1 identical to H0; rule 5.6 = F2 identical to F1; W2 = F3 identical to F1; out/flashw2a/wayback.json; out/e2e2b/e2e.json. A failed job: quote its last 20 log lines and first error line.
2. Post `ROWS flash-port swaps ...` and `ROWS flash-port turbo read-back ...`: the LightX2V 4-forward adapter has no second time embedder and no gate (readback_turbo.json records it), so there is no mix to read; the 8-step HyperFlow has the on-device mix: give its rows from readback_hyperflow.json and say whether a host-against-device pair is a follow-up.
3. Open point: the rig's way back clears `pipeline._time_embedder_states = None` by hand (drive_flash1463.py:206 and :280) on top of `release`. Check whether the tree needs that (pipeline_minimax_h3_turbo.py:256-274). If it does, it belongs in `release` with a CPU test that fails without it: a new code commit, which needs its own device run of the swap. If not, say so.
4. Checks result; if it did not run, start it again on the final head.
5. `timeout 60 du -sh /home/smarton/fasth3/data/t1463` (105G at 18:55 PST, mostly lossless frames); delete out/*/frames if the post step kept them and the rows are written.
6. `ttp obligation receipt o569`, then result.json `done` with the message (rows, final head sha, branch, added lines by file: 840 = transformer 7, base pipeline 45, Flash pipeline 354, CPU tests 322, device test 111, one test line; Turbo loses 15), `no_push`, cells.
- Seconds per timed clip, job 716: host mix 16.77 s (denoise 14.76, decode 1.30), device mix 16.70 s (14.73, 1.28), beside task 1456's 16.73 s.

---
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
