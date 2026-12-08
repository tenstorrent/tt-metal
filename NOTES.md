# Task 1510 notes
Base 59c3debd2a7d (ltx-rt + Flash floor rung 113664). Step 1 = settings-only Q-chunk A/B; no code edit yet.
- Arms are one blx04 job each (600 s cap, 1 warm + 3 timed per job): chain1510.sh (tt-project/t1510/), labels flashq<Q>_<10|15>,
  hook = T1510_Q in drive_flash1510.py (overrides MiniMaxH3Attention.measured_sdpa_chunk_sizes at 9728 / 14208, k=512; Q=256 = today).
- Tree copy: /home/smarton/fasth3/data/t1510/tree-59c3debd2a7d; results under data/t1510/out/<label>/; summary RESULT1.txt.
- Chunk arithmetic: 10 s (9728 rows/dev) q=96 only reaches 1.008x (13 chunks of 14*102/110); 15 s (14208) q=128/160/192 give 1.062x, q=96 1.009x.
- True tile-row split (step 3) needs the compute kernel's compile-time Sq_chunk_t to vary per core: kernel change, not factory-only.
Next: after 06:25 PST 12-08: device-lint, submit chain via `ttp detach chain1510 --idle-ok ...`, then read step_t per forward + frames_sha256.
## 12-08 06:57 PST (run 5650)
- Job 126 (b10.1, flashq256_10) was cancelled in the queue at 06:41 PST by the coordinator (users-first gap, message id 4126): the chain
  logged it as no try, waited out the hold (8 refused submits, rc 75) and resubmitted the arm itself as job 135 (b10.2) at 06:53 PST.
- Wait: tt-project/t1510/chain1510-probe.sh (DONE line in RESULT1.txt, or the driver gone -> relaunch with launch.sh; the chain adopts its state file).
- Reading wake: per pair check both arms' job times lie in the same hour (rule of the 06:42 PST update); a 15 s arm that gains
  >= 0.1 s a clip but ran over an hour from flashq256_15 gets a baseline job beside it before it counts.
  Then step_t per forward + clip seconds via fasth3_ab.py table, frames_sha256 per seed across arms, stop check, step 3 decision.
## 12-08 10:45 EST (run 5670): step 1 rows, chain b, quality rule
Rows (blx04, Flash dense, first+last 1344x768, 6 forwards, seeds 44/42/43, warm clip dropped; `python3 scratch/read1510.py <label>...`):
| arm | job | UTC 12-08 | s a forward | denoise s | call s | bytes vs q256 |
| flashq256_10 | 135 | 15:01 | 2.2233 | 13.450 | 15.228 | base |
| flashq96_10 | 139 | 15:11 | 2.9214 | 17.632 | 19.405 | differ; 4.2 s a clip slower |
| flashq256_15 | 142 | 15:18 | 4.4161 | 26.615 | 29.088 | base |
| flashq192_15 | 145 | 15:30 | 4.3585 | 26.263 | 28.826 | differ; 0.35 s denoise / 0.26 s call faster |
- Job 126 = first flashq256_10 submit, cancelled in queue by coordinator (no try). Job 150 (flashq96_15) cancelled in queue by me.
- Max tile rows on busiest core: 10 s q256 40 (ideal 38.7); only q96 is more even (39) and it loses -> 10 s has nothing in settings.
  15 s q256 64, q192/q320/q384/q160/q128 60, q96 57 (ideal 56.5). q96/q160/q128 at 15 s dropped as dominated (more K/V passes).
- Chain a stopped (`ttp detach --stop chain1510`). Chain b = tt-project/t1510/chain1510b.sh, detached as `chain1510b` in run 5670:
  b15b (flashq256b_15, job 151) then q320k384_15 (flashq320k384_15); writes data/t1510/RESULT2.txt ending `CHAIN1510B DONE`.
  Labels: flashq<Q>[k<K>][letter]_<len> (run1510.sh), hook T1510_Q="len:q[:k],..." (drive_flash1510.py).
- Step 3 (bit-equal even split in the factory alone): not buildable. Sq_chunk_t is compile-time in compute/reader/writer kernels, no
  per-chunk valid-row arg; output bits depend on chunk boundaries (first 2 tile rows of each Q chunk take the split-drain V matmul,
  compute_streaming.hpp ~1288-1350 vs ~1473-1530). Bit-equal needs whole 256-token chunks = today's split. Kernel change = sibling's area.
- Landing state: Flash is on origin/ltx-rt (74111facfc6f at 10:40 EST) but the floor rung (59c3debd2a7d, task 1488) is NOT; a 14208
  entry only matters with the floor -> landing waits on task 1488's landing.
- Quality rule for a byte-changing setting (same as 1488): /home/smarton/fasth3/private/flash/RULE.txt lines 26-46 +
  RULE-port-add-1488.txt 23-40 + RULE-port-add2-1488.txt 20-29. Tool: tt-project/t1488/qual1488.sh (hard-wired to data/t1488/out, copy
  and repoint to data/t1510/out), background row worktrees/t1488/scratch/bgkept15.sh (bgkept.py), each through fasth3-cpu.
Next: when RESULT2.txt has `CHAIN1510B DONE`: `python3 scratch/read1510.py flashq256_15 flashq256b_15 flashq192_15 flashq320k384_15`;
  same-hour check; pick the 15 s pair (q192 +0.35 s so far vs (320,384)); write RULE-1510 before reading clips; qual rows winner vs
  flashq256(b)_15; then table entry 14208 + off switch + CPU test, checks, review, land after 1488's floor is on ltx-rt.

## 12-08 10:50 EST (run 5670, after compaction 4): which cells have an uneven deal, the rule, quality scripts

Per cell (4x8, 110 SDPA cores and 14 heads a device, Q chunk of r tile rows: busiest core = ceil(14*ceil(rows/r)/110)*r):

| cell | rung | rows a device (tile rows) | busiest core q256 | ideal | better pair |
|---|---|---|---|---|---|
| 10 s text / first keyframe | 76800 | 9600 (300) | 40 | 38.2 | none (q96: 39, and q96 is 4.2 s slower) |
| 10 s first + last, floor | 77824 | 9728 (304) | 40 | 38.7 | none |
| 15 s text / first keyframe | 111616 | 13952 (436) | 56 | 55.5 | none needed: already even |
| 15 s first + last, floor | 113664 | 14208 (444) | 64 | 56.5 | q192 or q320: 60 |
| 15 s first + last, no floor | 120320 | 15040 (470) | 64 | 59.8 | q320: 60 |

So the uneven deal exists only in the 15 s first + last cell. The 2.0-2.3 s gaps of 15 s text and first keyframe to the
author's table are not from the Q deal.

Rule written before any clip of a changed arm: /home/smarton/fasth3/private/flash/RULE-add-1510.txt
(sha256 d728b764edf0bc6e1d6bd782128ee79117527a6a60a29e6f7fcd8024b8fce746, .sha256 beside it; copy tt-project/t1510/RULE-add-1510.txt).
Spread file it pins: timings/QUAL-flashld15-vs-flashoff15-n362.txt sha 88c6d620...e8068.
Quality scripts: tt-project/t1510/qual1510.sh (copy of qual1488.sh, data/t1510/{out,post}), scratch/bgkept1510.sh.
  ttp detach --cores 4 qual1510 -- env QUAL_ONLY='ex4s-n362-f6-e-*' bash tt-project/t1510/qual1510.sh <ON> <OFF> n362
  then: bash scratch/bgkept1510.sh <ON> <OFF>

Task 1488 land state (its NOTES, run 5665): Flash port on origin/ltx-rt; floor heads 10 s 2cb1d70adf65, 15 s cd235c0fd478
(waits on vb15.go). The 14208 table entry matters only when rung 113664 lands; without it the cell runs at 15040 rows
and needs its own A/B (MINIMAX_H3_AGMM_TABLE_FLOOR=0 and `15040:Q:K` in T1510_Q; run1510.sh does not set 15040 today).

Next: chain b (job 151 flashq256b_15, then flashq320k384_15) -> RESULT2.txt `CHAIN1510B DONE` ->
`python3 scratch/read1510.py flashq256_15 flashq256b_15 flashq192_15 flashq320k384_15` -> pick by the rule's gain line ->
qual1510 + bgkept on the winner against its same-hour OFF -> code (table entry 14208 + off switch + CPU test) -> checks,
review, device job on the head, landing after task 1488's floor is on ltx-rt.

## 12-08 10:57 EST (run 5670, after compaction 5): baseline repeat, code commit, head-check plan

- Job 151 flashq256b_15 (second baseline, 10:47 EST): 4.4224 s a forward, denoise 26.648 s, call 29.096 s; its three
  clips are byte-equal to job 142's (same frame hashes). Baseline repeat: 0.03 s denoise, 0.008 s call.
- Job 154 flashq320k384_15 started about 10:55 EST (chain b; `RESULT2.txt` ends `CHAIN1510B DONE`).
- Code commit 1451d26c0d95: `FLOOR_RUNG_SDPA_CHUNKS = {14208: (320, 384)}` in attention_minimax_h3.py, read in
  `_sdpa_program_config` only for rows in `agmm_table_floor_rows` (only Flash passes any), off switch
  `MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS=0`. The pair is a placeholder until job 154 is read: if (192, 512) has the lower
  denoise seconds, change the dict, the comment (Q 192: 74 chunks a head, 10 or 9 a core, 60 tile rows), the test's
  expected pair and the commit message.
- Committed with `SKIP=check-models-do-not-import-tests`: that hook fails on models/tt_dit/tools/diffvae_bench.py:756,
  a file this branch does not touch and that is the same on origin/ltx-rt.
- CPU test (17 passed), against the build the device jobs use (the build dir of HEAD's key is empty):
  `B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1442-build; W=$PWD; export TT_METAL_HOME=$B
  PYTHONPATH=$W:$B/ttnn:$B/tools LD_LIBRARY_PATH=$B/build_Release/lib TTP_NO_DEVICE=1; python -m pytest -q
  "models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py::test_only_a_floor_rung_takes_the_sdpa_chunk_pair_measured_there"
  "...::test_only_flash_reads_the_block_table_floor_and_only_at_its_measured_rungs"`
- Head-check plan (one blx04 job a head, 600 s): `bash tt-project/t1510/mktree1510.sh <head>`; label `flashq256h_15`
  style (a q256 label sets no T1510_Q, so the head's own table decides) with a 15 s first + last clip (expect the ON
  arm's bytes), a 10 s first + last clip (expect job 135's bytes) and one served 8-step HyperFlow clip (`h` plan token,
  as task 1488's spec-servedhead.txt: `whmos-n124-f8-t-s44,hmos-n124-f8-t-s44`) against the same clip of the base head.
- Next: read job 154 -> pick by the rule's gain line -> qual1510 + bgkept on the winner against its same-hour OFF ->
  fix the placeholder if needed -> head check -> checks, review -> landing waits on task 1488's 15 s floor on ltx-rt.

## 12-08 11:03 EST (run 5670, after compaction 6): pair picked, head check running

- Job 154 (flashq320k384_15, 15:56 UTC): 4.3732 s a forward, denoise 26.327 s, call 28.812 s; bytes differ from q256.
  Its same-hour OFF is job 151 (flashq256b_15: 4.4224 / 26.648 / 29.096, byte-equal to job 142).
- Gain line of RULE-add-1510: q192 against job 142: call -0.262 s, denoise -0.352 s; q320k384 against job 151:
  call -0.284 s, denoise -0.321 s. Both count; lower denoise seconds is q192 (26.263 < 26.327) -> (192, 512) is the
  judged arm. Code commit 8976856587c6 carries it (FLOOR_RUNG_SDPA_CHUNKS = {14208: (192, 512)}); 17 CPU tests pass.
- Head tree copy: /home/smarton/fasth3/data/t1510/tree-8976856587c6.
- Running detached (run 5670): `qual1510a` = qual1510.sh flashq192_15 flashq256_15 n362 (table
  /home/smarton/fasth3/private/flash/timings/QUAL-flashq192_15-vs-flashq256_15-n362.txt); then
  `bash scratch/bgkept1510.sh flashq192_15 flashq256_15`.
- Running detached: `chain1510c` (tt-project/t1510/chain1510c.sh <head> <base>; result
  /home/smarton/fasth3/data/t1510/RESULT3.txt, ends `CHAIN1510C DONE`): head15 (job 157, label flashon15h, expected
  frame hashes of the q192 arm: s44 76a6c9fdf316e21f, s42 9d13beba5a0b32c6, s43 f2454415371f6f58), head10 (label
  head10h: Flash 10 s s44 = job 135's hash, plus HyperFlow hmos-n124-f8-t-s44), sbase (label servedbase: the same
  HyperFlow clip on the base; frames and audio must equal head10h's).
- Landing waits on task 1488's 15 s floor rung (113664) reaching origin/ltx-rt (at 15:57 UTC the tip 7855d92e9333 has
  only 77824). Probe: `git -C /home/smarton/fasth3/tt-metal show origin/ltx-rt:models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py | grep -q 113664`
  (after a fetch). Then: land branch from origin/ltx-rt, the two code commits (1451d26c0d95, 8976856587c6) squashed
  into one, CPU tests, exact-head device job, ttp checks --target origin/ltx-rt, ttp push, note to sulphur, landed note,
  fasth3-gap-row.
- Next: read the QUAL table + bgkept + crops and difference video -> verdict/background lines; read RESULT3.txt;
  ponytail review + ttp checks; result.json (waiting on the landing).

## 12-08 11:25 EST (run 5670, after compaction 7): quality rows in, checks fix, waiting on the landing

- Review (opus, ponytail lane): pass on 30b6eb81cc64 (comment-only fix of its should-fix finding; `$TTP_RUN_DIR/ponytail.json`).
- QUAL table `/home/smarton/fasth3/private/flash/timings/QUAL-flashq192_15-vs-flashq256_15-n362.txt` (qual1510a rc 0):
  every picture line 1-7 HOLDs on the three-seed mean (ON (192,512) / OFF (256,512)): flicker text 0.167/0.167,
  leaves 0.148/0.155; pulse 0.0303/0.0313; held frames 2.3/3.3; fur detail f8 2.07/1.97, f24 1.72/1.71, f120 2.13/2.19;
  thin lines 1.813/1.810; luma f0 123.8/123.8, f8 120.6/120.6, f24 114.3/114.3, f120 112.2/111.5; last frame
  34.71/34.76 dB, frame 0 36.79/36.77 dB. First pass (decides nothing): luma PSNR 28.63 dB, latent PCC 0.9902.
- Background row (bgkept, `$TTP_RUN_DIR/bgkept1510.log`): kept share at the clip's end, three-seed mean, ON 0.7583 /
  OFF 0.7587 (0.0003 lower, line 0.01): HOLD. At 25/50/75 % of the clip ON 0.888/0.901/0.827, OFF 0.886/0.892/0.825.
- By eye (subagent, stills at frames 8/24/120/240/361 of all three seeds, 2x fur crops, ON-minus-OFF x4 stills):
  no new artifact in ON; the difference sits on the moving animals (pose), background fixed, fur equally sharp.
  Files: `/home/smarton/fasth3/data/t1510/post/flashq192_15-vs-flashq256_15/look1510/`.
- `ttp checks --target origin/ltx-rt` first run: rc 1. My new test failed on the spill host yyz2-d26u02 (9 TypeErrors:
  that host's ttnn build's SDPAProgramConfig takes fewer arguments than this tree passes); it passed on blx04.
  Fix 205a293e535a (test only: the config class is a recorder in that test); 17 passed here; checks1510b running
  (`$TTP_RUN_DIR/checks1510b.rc`).
- Still running: chain1510c (head check, job 157 on), vb1510 (VBench of the 6 clips on yyz2-d26u02).
- Landing waits on task 1488's 15 s floor rung (113664) reaching origin/ltx-rt: probe `tt-project/t1510/probe1510.sh`.
  Then: land branch from origin/ltx-rt, the code commits (1451d26c0d95, 8976856587c6, 30b6eb81cc64, 205a293e535a)
  squashed into one, CPU tests, exact-head job (chain1510c.sh <land head> <its base>), ttp checks, ponytail on the
  land head, ttp push, note to sulphur, `ttp note "landed: ..."`, bin/fasth3-gap-row.

## 12-08 11:25 EST (run 5670, after compaction 8): hand-off written, waiting on the landing

- `ttp checks --target origin/ltx-rt` rerun (checks1510b): 4 checks passed on 205a293e535a.
- Still running detached at the hand-off: chain1510c (job 162 = head10: Flash 10 s first + last s44 and HyperFlow
  `hmos-n124-f8-t-s44` on the code head; then sbase = the same HyperFlow clip on the base) and vb1510 (VBench, 6 clips).
  Read on the wake: `python3 scratch/read1510.py head10h flashq256_10 servedbase` (expect head10h's Flash clip = job 135's
  s44 clip, head10h's HyperFlow clip = servedbase's), `/home/smarton/fasth3/data/t1510/RESULT3.txt`,
  `/home/smarton/fasth3/data/t1510/vb/*.log`.
- result.json is written by `scratch/result1510.py <result.json> <head10 line> <vbench line> <checks line>`; on the
  wake copy it, change status and the three lines, and add the landing.
- Next step: unchanged (land branch from origin/ltx-rt once probe1510.sh passes; see the section above).
## 12-08 11:55 EST (run 5714): land head made, exact-head job and VBench awaited
- chain1510c (code head 8976856587c6) passed: flashon15h job 157 = the Q 192 arm's bytes (s44 76a6c9fdf316e21f, s42 9d13beba5a0b32c6,
  s43 f2454415371f6f58); head10h job 162: Flash 10 s s44 0b9816e082610250 = job 135's, HyperFlow hmos-n124-f8-t-s44 e3cfdbb1a5528bec =
  servedbase's (job 165). RESULT3.txt.
- Land branch `ttp/t1510-flash-dense-attention-deal-q-evenly-to-t-land` = origin/ltx-rt bb3645e89ac9 + ONE commit e046caea27a7
  (the four code commits squashed; 49 lines, 2 files). CPU: test_flash_minimax_h3.py 41 passed; the new test fails 9/9 with the
  attention file of origin/ltx-rt. Ponytail (opus, fresh): pass, 2 notes, no block; $TTP_RUN_DIR/ponytail.json of run 5714 names e046caea27a7
  (a later run must write its own ponytail.json: same head, same verdict, or rerun the lane if the head moved).
- Exact-head job: chain1510d (tt-project/t1510/chain1510d.sh e046caea27a7 e046caea27a7; labels flashon15l, head10l; RESULT4.txt ends
  `CHAIN1510D DONE`), launched 11:47 EST detached from run 5714. sulphur held blx04 then (users first); the chain retries by itself.
  Expected hashes: the five above. Read with `python3 scratch/read1510.py flashon15l head10l`. Only if one differs: run the same
  labels on bb3645e89ac9 (base) before judging, since the ltx-rt tip may have moved the bytes.
- VBench: vb1510 (run 5670's detached job) still scoring; rows = `grep '^VB' /home/smarton/fasth3/data/t1510/vb/*.log`. Verdict rule:
  three-seed means of flashq192_15 not worse than flashq256_15 (dense, OFF) beyond the dense spread task 1488 measured
  (subject 0.0009, background 0.0007, imaging 0.00077).
- Wait probe: tt-project/t1510/probe1510d.sh.
Next (in order): 1) read hashes + VBench; 2) `git fetch origin ltx-rt`; if the tip moved, rebase the land branch (new sha -> new
  ponytail.json, CPU tests; a new device job only if the tip touched minimax_h3 attention or Flash); 3) `git switch` to the land branch,
  `ttp push --detach`, switch back to the notes branch; 4) after it lands: `ttp note "landed: <sha> ..."`, note to sulphur
  (key MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS, off value 0), `bin/fasth3-gap-row` for the row, result.json with the chat `message`
  (base: scratch/result1510.py).

## 12-08 14:10 EST (run 5775): land head rebased, review needed before the push, smoke on the land head

Done in this run:
- VBench three-seed means, ON (Q 192) / OFF (Q 256), 15 s first + last: subject 0.97353 / 0.97345, background 0.98243 / 0.98206,
  imaging 0.78712 / 0.78708, dynamic degree 0.333 / 0.333, motion smoothness 0.99519 / 0.99529 (-0.00011, told with its numbers;
  no dense spread on record for motion smoothness). Logs: /home/smarton/fasth3/data/t1510/vb/*.log.
- ltx-rt moved to 48f9f6a47a13 (four commits, none on the attention file). Land head rebuilt on it:
  `ttp/t1510-flash-dense-attention-deal-q-evenly-to-t-land` = 9b31af855a61af4680374709cde9ef9da45046f4, one commit, 48 added lines
  (attention_minimax_h3.py +13, test_flash_minimax_h3.py +35). CPU: 42 passed; the new test fails 9/9 on the base's attention file.
- Ponytail lane on 9b31af855a61: pass, 2 notes (the off switch is cached per process; the test's check runs in all 9 cases).
- `ttp push --detach` and `ttp push --land --detach` on the land head were both refused: a landing needs a passed review whose
  marker names exactly this commit ("Commit, run `ttp checks` and hand off; the review lands the change").
- Branch arrangement so the review marks exactly the code-only commit: notes and drivers live on
  `ttp/t1510-flash-dense-attention-deal-q-evenly-to-t-notes` (this branch, old head e58040b3597e plus this commit);
  the task's recorded branch `ttp/t1510-flash-dense-attention-deal-q-evenly-to-t` is moved to 9b31af855a61 (same as `-land`).
  Neither is on origin. Nothing is on ltx-rt yet.
- Smoke on the land head (it differs from the device-tested head e046caea27a7 by the tip's four commits): one arm, Flash 15 s
  first + last, label flashon15m, chain `chain1510e` run from the copy /home/smarton/fasth3/data/t1510/drv-e/ (made by
  `tt-project/t1510/smoke1510e.sh <head>`), one 600 s preemptable blx04 job.
  Read: /home/smarton/fasth3/data/t1510/RESULT5.txt, line `SMOKE1510E PASS|MISMATCH|INCOMPLETE`, last line `CHAIN1510E DONE`.
  PASS = seeds 44/42/43 carry frame hashes 76a6c9fdf316e21f / 9d13beba5a0b32c6 / f2454415371f6f58 (those of the tested head).
  MISMATCH: before judging, render the same plan on the base 48f9f6a47a13 (the tip's commits may have moved the bytes) and
  compare the base's bytes with task 1510's Q 256 arm (flashq256_15); only a head-against-own-base difference beyond the
  Q 192 / Q 256 one is a finding.

Exact next step: `ttp checks --target origin/ltx-rt --detach` on 9b31af855a61 (worktree on the recorded branch), hand off
waiting on its probe with on_pass done; the review then covers 9b31af855a61 and the landing follows it. After the landing:
`ttp note "landed: <sha> ..."`, the note to sulphur (key MINIMAX_H3_FLOOR_RUNG_SDPA_CHUNKS, off value 0, read once a process),
`bin/fasth3-gap-row` with 0.26 s saved a 15 s first + last clip.

## 12-08 14:30 EST (run 5775, after the 4th compaction): state and exact next step

Done
- Code: one commit 9b31af855a61 on `ttp/t1510-flash-dense-attention-deal-q-evenly-to-t` (= `-land`), base origin/ltx-rt 48f9f6a47a13,
  48 added lines. CPU 42 passed; the new test fails 9/9 on the base's attention file. Ponytail lane: pass ($TTP_RUN_DIR/ponytail.json).
- Smoke of that commit: chain `chain1510e` (detached under run 5775), blx04 job 206 submitted 14:13 EST, still queued at 14:27 EST.
  Verdict line `SMOKE1510E PASS|MISMATCH|INCOMPLETE` goes to /home/smarton/fasth3/data/t1510/RESULT5.txt (last line `CHAIN1510E DONE`).
  On MISMATCH: render the same plan on the base 48f9f6a47a13 before judging.
- Audio own-quality rows: /home/smarton/fasth3/data/t1510/AUDIO-1510.txt (tt-project/t1510/audio1510.sh through fasth3-cpu). Q 192 / dense:
  loudness -15.8, -13.9, -11.8 against -15.2, -13.9, -11.6 LUFS; noise floor within 1 dB; no clipped runs. No listening or speech/sync row.
- VBench motion smoothness per seed, Q 192 / dense: s44 0.99478 / 0.99495, s42 0.99550 / 0.99553, s43 0.99528 / 0.99539 (lower on all three,
  by 0.00003-0.00017; seeds spread over 0.0008). Told in the hand-off message.
- Reconcile (15 s first + last, steady clips): Q 192: 4.447 + 5 x 4.3585 = 26.240 (denoise 26.263), decode 2.021, rest 0.54, call 28.826.
  Q 256: 4.507 + 5 x 4.4161 = 26.588 (denoise 26.615), decode 1.927, rest 0.55, call 29.088.
- ab-check: `fasth3-reconcile bucket` warns at both lengths (339.6 ms bucket against 57.6 ms saved at 15 s; 45.5 against 0 at 10 s). The bucket
  is an upper bound for a perfectly even deal at no cost; Q 192 takes the busiest core from 64 to 60 tile rows (even 56.5) and smaller chunks
  cost more per row. The rest (up to 282 ms a forward) needs the kernel change: follow-up in the hand-off.

Not done
- `ttp checks --target origin/ltx-rt` on 9b31af855a61: could not run. Spill host yyz2-d26u02: `ssh` rc 255, "route (bridge or tunnel) down: the
  loopback forward refused the connection" (port 2254). blx04's load 56-102 against the gate of 32 cores. My waiting checks run (pid 3433064)
  was stopped by its pid after 3 min (spill rule); checks.rc 143 in run 5775 says nothing.
- Nothing is on ltx-rt. `ttp push` and `ttp push --land` refuse until a review passes this exact commit.
- Notes to sulphur, `landed:` note, gap row: in the `continue:` follow-up of the hand-off.

Exact next step
1. `bash /home/smarton/fasth3/data/t1510/drv-e/probe1510e.sh` (copy: tt-project/t1510/probe1510e.sh) exits 0 once checks can run.
2. Then `bash /home/smarton/fasth3/data/t1510/drv-e/next1510e.sh`: checks HEAD is 9b31af855a61, starts `ttp checks --target origin/ltx-rt
   --detach`, and writes the hand-off that waits on them with the final `done` in `on_pass`
   (`python3 /home/smarton/fasth3/data/t1510/drv-e/handoff1510e.py checks`; mode `spill` writes the wait on the probe).
3. Failed checks: fix on the code branch (one commit, code only), ponytail again if the head changes, checks again.

## 12-08 15:45 EST (run 5808): rebased onto daba1be9758b, checks waiting in the queue, hand-off written

Woken by the coordinator's update of 15:36 EST (rebase, start the landing detached, wait on its own end).

- Code head: `1c36a9150127561be16dce795e5da11ef14cc20b` on origin/ltx-rt `daba1be9758b` (was 9b31af855a61 on 48f9f6a47a13).
  `git range-diff 48f9f6a47a13..9b31af855a61 origin/ltx-rt..HEAD` prints `1: 9b31af855a61 = 1: 1c36a9150127`: same patch.
  Both `ttp/t1510-flash-dense-attention-deal-q-evenly-to-t` and its `-land` twin point at it.
- daba1be9758b (6 files, +73/-75) does not touch attention_minimax_h3.py; the floor rows now come from
  `_table_floor_rows()` in pipeline_minimax_h3.py, the same frozenset as before. The Q 192 path is unchanged, so
  the A/B rows and the device proof stand. No device job ran in this run.
- CPU tests on the new head: 42 passed in test_flash_minimax_h3.py (python of the t1442-build tree); the new test
  fails 9 of 9 with origin/ltx-rt's attention file.
- Smoke of the same patch (blx04 job 206, label flashon15m): PASS. Hash prefixes 76a6c9fdf316e21f / 9d13beba5a0b32c6 /
  f2454415371f6f58 = the tested head's (job 183). The `SMOKE1510E INCOMPLETE` line in RESULT5.txt came from
  drv-e/verdict1510e.py looking the clips up without the `flashon15m-` prefix; a corrected PASS line is appended.
- `ttp push --detach` and `ttp push --land --detach`: both refused (a code task's head needs a passed review of the
  exact commit). Not worked around. Instead `ttp checks --target origin/ltx-rt --detach` runs (pid 141787, started
  15:36 EST, run folder state/runs/5808); it waits for a place under blx04's load limit and is not stopped for it.
- Ponytail lane on 1c36a9150127: pass, 3 notes (state/runs/5808/ponytail.json).
- Hand-off: `waiting` on `ttp checks --result <run 5808>` with `on_pass` done (writer: tt-project/t1510/handoff1510f.py,
  copy of /home/smarton/fasth3/data/t1510/drv-f/).
- After the landing (follow-up `continue:`, wait `landed:#1510`): `bash /home/smarton/fasth3/data/t1510/drv-f/after1510.sh`
  sends the `landed:` note and the note to sulphur (text in sulphur-note.txt) once each.
- Gap table: `fasth3-gap-row` not run. It counts seconds on the 10 s 10Eros-Max clip (this commit saves 0 s there) and
  a call with `load-evening` would write 0.26 s into task 905's row.

Exact next step if this run's checks fail: read state/runs/5808/checks.log, fix on the code branch, rerun the tests by id,
`ttp checks --target origin/ltx-rt --detach` again. If they pass: nothing; the review lands the commit.
