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

## State at 13:43 PST

- Job 330 (land1, first send): stopped on time, RC 7 after 280 s. Cold kernels (JIT 0/1028 hits): case randn60800 took
  187 s, all rows equal (ab, own, saved), as job 317; the driver skipped randn60801 with 257 s left. No clip part.
- Same tag sent again 13:38 PST: broker job 332 (detached `t1913-job2`, log and rc in `tt-project/state/runs/7509/`;
  `retry_when`: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7509/t1913-job2.rc`).
  The driver goes on from the `case_done` rows; kernels are warm now (`$T/cache/jit`).
- Tell-first + saved evidence sent to ltx-rt-mac 13:40 PST: reply to 93374bac1f7430fe, filed as 36195fdd5a444b2d
  (text: `tt-project/t1913/note-ltx-rt-mac.txt`). Evidence tp-committed as 6b9d1051c5b0 (root, fasth3-opt).
- Ponytail lane (opus, fresh context) on 866e64f2e43c: pass, no findings (`state/runs/7509/ponytail.json`).
  `ttp slop --diff origin/ltx-rt..866e64f2e43c`: "models: magic +5" (the five block sizes; known answer).
- Land branch `ttp/t1913-land-the-voice-encoder-s-one-matmul-prog-land` = 866e64f2e43c (one commit on tip 91b739f8f40b).
- Update o942 (msg 6073) is for task 1916: no change here (acked).

Next, in this order:
1. Read job 332: `tail tt-project/state/runs/7509/t1913-job2.log`, `tt-project/t1913/broker/land1.rec`; on the box
   `$Q/out/land1/loc.jsonl` (5 `case_done`, every `equal` true in ab / own / saved rows; `done` file), `clip/rows.jsonl`.
   Copy loc.jsonl (and clip rows) to `tt-project/t1913/land1.loc.jsonl`; compare with `tt-project/t1909/proj1.loc.jsonl`.
2. Five cases bit-equal: `git fetch origin ltx-rt`; tip still 91b739f8f40b -> `git switch <land branch>`,
   `ttp push --detach`, switch back. Tip moved -> rebase the one commit (new sha; say the device job ran on 866e64f2e43c
   with the same two files), rerun the ponytail lane on the new head.
3. After the landing: `ttp task FastH3 superseded 1909 <sha>`; `ttp note "landed: <sha> voice encoder projection, one
   matmul program; device job ..."`; serving note `ttp note --reply 7879e336769ab439` (draft:
   `tt-project/t1913/note-serving.txt`); short follow-up to ltx-rt-mac with the landed sha and the head's rows.
4. tp-commit broker files, land1 rows, notes; `tp-commit --check`; result.json (`no_push`: landed by own `ttp push`).

## State at 13:46 PST (after compaction 6)
- Job 332 still runs (ends by about 13:51 PST). At 13:44:54 PST: 3 of 5 `case_done` (randn60800, randn60801 78.8 s, randn800).
- New reader: `tt-project/t1913/collect-land1.sh` (cwd = project root; read only on the box). It copies `loc.jsonl` to
  `tt-project/t1913/land1.loc.jsonl` and compares the AB / OWN / SAVED lines (task 1909's `rows1909.py`) with job 317's
  (`tt-project/t1909/proj1.loc.jsonl`). The "before" lines are unequal by design (the old 1D program at 60800 / 60801);
  the bar is `COMPARE identical to job 317`, `case_done 5` and `after-lines not equal: 0`.
- Next: when `t1913-job2.rc` exists, run the reader; then steps 2-4 of "State at 13:43 PST" (push, superseded, landed note,
  serving note, ltx-rt-mac follow-up, tp-commit of broker files + land1 rows, result.json).
- 13:46 PST: follow-up note for ltx-rt-mac drafted: `tt-project/t1913/note-ltx-rt-mac-landed.txt` (placeholders `@SHA@`, `@JOBS@`,
  `@CLIP@`; send with `ttp note --to ltx-rt-mac --reply 93374bac1f7430fe`). Serving draft: `note-serving.txt` (`@SHA@`, `@JOBS@`).
  origin/ltx-rt re-fetched 13:45 PST: still 91b739f8f40b. Root commits: 36acc38bcae3 (reader), 186527d3492f (draft + partial rows).
  The rows file and `broker/land1.*` change when job 332 ends: tp-commit them again.

## State at 13:58 PST 12-14: LANDED, only the clip is open

- Landed: 866e64f2e43c is the ltx-rt tip since 13:56 PST (`ttp checks` passed 13:54 PST; `ttp push` marker
  `tt-project/state/pushes/t1913-20261214-215441-2959999.json`, "pushed 866e64f2e43c... to origin/ltx-rt"). The first push
  try was refused only because the worktree had been switched back to the task branch too early.
- Device proof (pass): broker jobs 330 (280 s) + 332 (361 s) on yyz2-d30u08, tag land1, F=1, serving's device set, this
  head's Python on a build of tip 91b739f8f40b: 5 of 5 cases, all 45 compare lines identical to job 317, fixed shape = own
  length after the change in all five, weight cache unchanged (175 files, digest 5f56e40cac61), clean close. Rows:
  `tt-project/t1913/land1.loc.jsonl`, `land1.compare.txt`, `job317.compare.txt`. Box-hours rows of both jobs are written.
- Done after the landing: task 1909 recorded as superseded by 866e64f2e43c; the `landed:` note; serving told (note
  482526b4cf1ccfb3, reply to 7879e336769ab439: clip queued, its row follows); ltx-rt-mac told (note 389ff876bf2bcc7e, reply
  to 93374bac1f7430fe; queued until its machine is reachable). Sent texts: `tt-project/t1913/note-*.out.txt`.
- Open: the clip (LightX2V 10 s, a voice + first + last pictures) = broker job 335, queued since 13:49 PST (detached
  `t1913-job3`, rc in `tt-project/state/runs/7509/t1913-job3.rc`). `tt-project/t1913/after-clip.sh` (the wait's on_pass_cmd)
  writes `tt-project/t1913/land1.after-clip.txt` and commits the records.

Next (the wake after job 335 ended)
1. Read `tt-project/t1913/land1.after-clip.txt` (run `after-clip.sh` from the root if it is missing). rc 0 with a clip row:
   the clip ran on the exact head. rc 7: the clip did not fit again (say so; do not send a fourth time unless the wait was
   short). rc 6: quote the last 20 log lines and the first error line.
2. One line to serving with the clip's outcome: `ttp note --reply 7879e336769ab439 "..."` (ends `[Authored by AI]`), and a
   `ttp note` for the project. Check the box-hours row of job 335; `tp-commit --check` lists none of mine.
3. result.json `done`: `message` for the chat (landed commit with link, device row, what is not covered, the clip),
   `no_push` "landed by my own ttp push from the land branch: 866e64f2e43c", `self_check` kept from the draft, ledger entry
   #10645 open until 2026-12-21 (the kit and rows on yyz2-d30u08), order o942 changed nothing here.

## Final state at 14:58 PST 12-14: DONE, no clip of my own
- Coordinator's plan change (14:50 PST): broker job 335 (the clip) expired undispatched at yyz2-d30u08's 14:12 PST power
  cycle. It is not sent again: task 1916's proof cells run the same LightX2V voice + first + last clip on serving's device
  set on a head that contains 866e64f2e43c (first cell passed 14:29 PST). The serve line moves with task 1916's landing.
- Detached job `t1913-job3` ended by itself, rc 75 (55 minutes without a dispatch); no process of it is left.
- Root records committed with tp-commit: 8a6cb4e79c8c (broker/land1.probe, STATE.md), 072c0ecee628 (receipt of the note).
  `tp-commit --check` lists none.
- Serving told that no clip row comes from this task: note f3ecaf6ff67460f2 (reply to 7879e336769ab439).
- Open, not this task's: own-length rows at F=8 until the split path runs (coordinator follow-up 22080); other lengths,
  other boxes. Ledger entry #10645 (kit and rows on yyz2-d30u08) stays open until 2026-12-21.
- Nothing is left to do here. This branch holds only NOTES.md (no_push).
