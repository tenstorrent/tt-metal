# Task 1913: land the voice encoder's one-matmul-program change (notes; stays off ltx-rt)

## Done (13:20 PST 12-14)
- Step 1: code commit 866e64f2e43c on this branch, on ltx-rt tip 91b739f8f40b; a cherry-pick of bd1364aa100a
  (task 1909), `git diff bd1364aa100a HEAD` empty for both files; +46 -1.
- Step 2, CPU tests on the head (build /home/smarton/fasth3/data/builds/91b739f8f40b, no device): the H3 policy test
  file, 4 host tests of test_audio_minimax_h3.py and the 4x8 preset test of test_pipeline_minimax_h3.py:
  209 passed, 1 skipped (real-checkpoint fusion test: no audio_vae on blx04). Log: state/runs/7509/out/clip-2.log.
  The new test fails on the base encoder file: `['linear', 'minimal_matmul'] == ['minimal_matmul', ...]`.

## Open
- Step 3, device job: box yyz2-d30u08 (task 1909's kit there; build-91b739f8f40b = a build of the tip exists there).
  At 13:15 PST job 328 of task 1908 waited in its queue: no send while one waits.
  Plan: tt-project/t1913/{stage1913.sh, box/flash1913.sh, drive1891.py (task 1891's committed driver), wait-send.sh}
  in the project root; tree-866e64f2e43c and kit folder t1913 on the box; one job `flash1913.sh <tag>`:
  part 1 = drive1909.py's five cases (env of flash1909.sh), part 2 = one LightX2V voice + first + last clip
  (drive1891.py, T1891_MESH=serving, arm off) if 300 s or more are left. Exit 7 = clip stopped on time: same tag again.
- Step 4: tell-first note to ltx-rt-mac (reply 93374bac1f7430fe), ponytail lane, land branch
  `ttp/t1913-land-the-voice-encoder-s-one-matmul-prog-land` from origin/ltx-rt + cherry-pick 866e64f2e43c,
  `ttp push --detach`; then `ttp task FastH3 superseded 1909 <sha>`, `ttp note "landed: ..."`, serving note
  (reply 7879e336769ab439).
- Step 5: saved evidence of job 317 under tt-project/t1913/ (project root), reply to 93374bac1f7430fe.

## Next step
Write the four kit files, killscan, tp-commit, stage, ledger entry, device-lint, start the detached wait-send.

## State at 13:25 PST 12-14 (after the 4th compaction)

Done: steps 1-2 (code commit 866e64f2e43c on ltx-rt 91b739f8f40b; 209 passed, 1 skipped; new test fails on the base).

Kit in the project root, `tt-project/t1913/` (not yet tp-committed, nothing on the box yet):
- `box/flash1913.sh` (written, `bash -n` ok): part 1 = task 1909's five cases (drive1909.py, same env as job 317),
  part 2 = one LightX2V clip (voice male0 + first + last) by `drive1891.py` (copy of task 1891's driver, commit
  011217676497), only when 240 s are left. Tree `tree-866e64f2e43c`, build `build-91b739f8f40b` (the tip's build).
  Exit 0 both done; 7 stopped on time or the clip did not fit (send the same tag again: part 1 is skipped);
  6 failed; 75 nothing opened. The clip counts only with a `"kind": "clip"` row in `out/<tag>/clip/rows.jsonl`.
- Still to write: `stage1913.sh` (as `tt-project/t1909/stage1909.sh`; `--link-dest=$T/tree-bd1364aa100a`; clip inputs
  copied on the box from `$T/t1891/in`; `job.env` with `TT_METAL_HOME=$T/build-91b739f8f40b`) and `wait-send.sh`
  (as task 1909's; no send while a `/t1908/` job is queued; tag `land1`, budget 570).

Next step: write the two scripts, `ttp killscan` all three, tp-commit, stage to yyz2-d30u08, ledger entry
(`ttp machines change add yyz2-d30u08 ...`), `ttp occupancy yyz2-d30u08 --step test`, device-lint, then
`ttp detach t1913-job --idle-ok "waits on the yyz2-d30u08 broker" -- tt-project/t1913/wait-send.sh` from the root.
While it waits: step 5 (saved evidence from job 317's files) and the two note drafts. The landing needs only the
five cases (bit-equal as in job 317, rc 0, no hang); the clip is best effort.

## State at 13:38 PST (after the 5th compaction)

- Staged on yyz2-d30u08: `tree-866e64f2e43c` and kit `/mnt/raid/smarton/fasth3-d30u08/t1913` (ledger entry #10645, open while the evidence is on the box). Kit files tp-committed in the root as 607ebc2ced8f.
- Device job: broker job 330 (tag land1, budget 570 s), sent 13:26:34 PST by detached `t1913-job`
  (log `tt-project/state/runs/7509/t1913-job.log`). It ended `RC 7 SECONDS 280` (stopped on time or by the broker: read
  `$Q/out/land1/loc.jsonl`, `$Q/out/land1/done`, `clip/rows.jsonl` and the run log on the box to see which part ended).
  A 7 with the five cases done: the same tag may be sent again (`wait-send.sh 7200 land1`), it goes on with the clip.
- Step 5 (saved evidence of job 317): written by a subagent to `tt-project/t1913/evidence/` (README.md, loaded modules 162
  lines, manifests, bindings present/absent, isfinite: 5 files, 80 tensors, 371712 values, 0 NaN, 0 inf). Not yet
  tp-committed, reply to 93374bac1f7430fe not yet sent.
- Next: read job 330's rows; compare with `tt-project/t1909/proj1.loc.jsonl`; tell-first note (reply 93374bac1f7430fe);
  ponytail lane; slop; land branch + `ttp push --detach`; `superseded 1909`; `landed:` note; serving note
  (reply 7879e336769ab439); tp-commit evidence and broker files; result.json.
