# Task 1523 notes (run 5691 started 10:58 EST 12-08)

## Done
- Facts gathered by three read-only subagents: FACTS-served.md, FACTS-recipe.md, FACTS-pan.md (this folder).
- RULE.txt written 11:22 EST before any clip was opened; sha256 in RULE.sha256. Never rewrite it.

## Findings so far
- Served two-pass rows (head dip 15/0/9 px; colour bands) are on request ex4s (start picture alone).
  All of task 1508's 2pLs3 clips are on ex4fl. So 2pLs3 must be rendered on ex4s: job A.
- Colour trims (15bb9b9ec960, e1004b93bcb6) are on the ltx-rt head only and list v1t 8+3 start-picture jobs
  only. Tree 74d30a3909cd has no trim code. 2pLs3's row is untrimmed. Spec step 5: follow-up, not built.

## Jobs (blx04 broker, preemptable, -t 600, budget 570, one model load each)
- Job A: `bash tt-project/t1508/run1508.sh 2pLs3 570 ex4s-10-f4r3-2e-s44-w,ex4s-10-f4r3-2e-s44,ex4s-10-f4r3-2e-s42,ex4s-10-f4r3-2e-s43`
  (first `run1508.sh 2pLs3 check <plan> -`). Clips land in /home/smarton/fasth3/data/t1508/out/2pLs3/.
- Job B: L on the pan scene, three seeds, S left / L right pairs to /home/smarton/fasth3/private/eros-adapters/round3/.

## Next step
See the bottom of this file (updated as the run goes).

## State at the hand-off of run 5691 (11:27 EST 12-08): two device jobs queued, nothing measured yet

Done: RULE.txt committed before any clip (c780c44543e9, sha256 43129f10...e201; never rewrite). Chain launched:
`ttp detach chain1523 ... bash tt-project/t1523/chain1523.sh` (state chain1523.state, lines chain1523.results, end
marker chain1523.done = 0 or the fault). Job A = blx04 job 164 (2pLs3 on ex4s, seeds 44 42 43 after one untimed clip,
run1508.sh); job B follows by itself (L 4 forwards on pan scene ex2, first+last, seeds 44 42 43, runL1460.sh).
Both input checks and device-lint passed. Ledger #8224: link data/t1460/jitL -> data/t1442/jit (undo `rm` of the link).
No clip opened, no note to sulphur sent, no round3 folder yet.

Choices made (say them in the hand-off):
- Pan scene = ex2 (beach-bar pan), not the sheet's text pan cam1: S's clips from the same noise exist
  (/home/smarton/fasth3/private/fast-vs-full/headturn/pan/clips/srv-ex2fl-10-f4-eu-s{44,42,43}-raw.mp4), task 1460
  measured this scene with the background-stability tool, a driver takes the token; no driver takes cam1. Offer a
  cam1 pair as a follow-up. Check the noise matches: noise_sha256 in data/t1460/out/srv/srv-ex2fl-10-f4-eu-s<seed>.json
  against data/t1460/out/L/L-ex2fl-10-f4-eu-s<seed>.json.
- Colour: the head's trims (15bb9b9ec960, e1004b93bcb6) list only v1t 8+3 start-picture jobs and tree 74d30a3909cd has
  no trim code, so 2pLs3's row is untrimmed. Outside RULE.txt's band = MISS: option only, follow-up names the one-commit
  listing change (policy.py `chroma_ramp_trim`), not built.

Next steps, in order (all CPU work as `tt-project/harness/bin/fasth3-cpu <cmd>`, ffmpeg `-threads 4`):
1. `cat tt-project/t1523/chain1523.results`; a failed job: quote its log's last 20 lines and first error line
   (data/t1508/out/2pLs3/run.log, data/t1460/out/L/run.log). Seconds a clip: renders.jsonl beside them.
2. Head dip (Line A): `fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1422/tpdip1422.py
   /home/smarton/fasth3/data/t1442/frames/ex4-first.png /home/smarton/fasth3/data/t1508/out/2pLs3/2pLs3-ex4s-10-f4r3-2e-s{44,42,43}.yuv`
   > tt-project/t1523/hd-2pLs3.jsonl. PASS: own.D and picture.D at most 16 / 1 / 10 px (seeds 44 / 42 / 43).
3. Colour (Line B): raw export of each yuv (flags: post1508.sh line 36 and 101), then `mag` of
   tt-project/worktrees/t1487/tt-project/t1487/ramp1487.py (mode `info NAME MP4 OUT.json`; see tt-project/t1494/p0c1494.py
   for rows at frames 0 1 2 4 8 24 48 120) and the every-frame series over 0-120. PASS: 0.988-1.006 at frames 0-48,
   0.988-1.019 at 120, series inside 0.988-1.019. grep the job's run.log for a trim line (none expected).
4. If a line misses: pairs 2pLs3 against the served two-pass clips (FACTS-served.md; trims on CPU:
   /home/smarton/fasth3/data/t1494/clips/H{44,42,43}-p0c.mp4) into round3.
5. L pan pairs into /home/smarton/fasth3/private/eros-adapters/round3/ (new folder: `ttp machines change add blx04`):
   raw export of L-ex2fl-10-f4-eu-s<seed>.yuv, labelled pair S left / L right about 1280 px wide (post1508.sh lines
   74-83), difference video under each colour video (line 106, DIFF line 35), per-seed table: bgstab
   (tt-project/t990/bgstab.py --pairs, S on the dense side, line: ratio_mean and ratio_own at most 1.10), seconds a clip.
6. Two notes `ttp note --to sulphur` (each under 4,000 characters, end `[Authored by AI]`): keys and files from
   FACTS-recipe.md, rows beside task 1508's (round2/TABLE.txt, ROWS-2pLs3.txt), the eyes-at-frame-120 miss, method parts
   covered (1-3, 5, 6; part 4 and part 2's date/box/release label not done; this task adds part 1's moving-camera clip
   for L only), 74d30a3909cd "is on origin/ltx-rt". 2pLs3: option, not default; "replaces the served two-pass recipe"
   only if both rule lines pass. L: candidate to replace S after sulphur's served proof and the chat agent's look.
7. result.json: `message` for the chat, cells 2pLs3-headdip, 2pLs3-colour, 2pLs3-handover, L-handover, L-pan-pairs,
   note ids, RULE.txt path and sha256, rows, pair folder; follow-ups: trim listing change (if Line B misses), cam1 pair.
   `tt-project/harness/bin/tp-commit --check` must list none of ours.

## State at the hand-off of run 5717 (11:55 EST 12-08): job A done, arm L waits for sulphur's hold on blx04

Run 5717 was a mechanical wake (spec update of 08:44 PST: users-first hold; the coordinator cancelled queued job 167).
- Job A = blx04 job 164 ended `completed exit 0` at 11:35 EST. On disk, not opened or measured yet:
  /home/smarton/fasth3/data/t1508/out/2pLs3/2pLs3-ex4s-10-f4r3-2e-s{44,42,43}.yuv (+ .json, .aud.npy), run.log,
  renders.jsonl. Seconds a clip (renders.jsonl `render_s`, timed clips after one untimed): 11.82 / 11.83 / 11.84 s on
  seeds 44 / 42 / 43; learned upscale 0.30-0.32 s; refine pass 3 forwards from sigma 0.813.
- Job B: chain1523 is ALIVE (ttp detach pid 265057, child 265060 `bash chain1523.sh`; rc file
  tt-project/state/runs/5691/chain1523.rc, not written yet). It recorded job 167 as `B.1 end killed` (the
  coordinator's cancel: no failed arm, no stop check) and went on to try B.2. B.2's submit is refused by the
  users-first gate of blx04-submit.sh (sulphur's hold file blx04-chat.test-hold, expires 12:42:06 EST at the latest);
  chainlib retries the submit every 300 s, 40 tries (to about 15:00 EST), so the live chain submits arm L by itself
  after the hold lifts. Arm L is not marked failed or skipped; B.3 is left as one more submit.
- Wait: `tt-project/harness/bin/fasth3-blx04-users-first` passes, then
  `ttp detach --check tt-project/state/runs/5691/chain1523.rc` (0 = chain ended 0, 4 = died or failed).
- If the chain is dead when you wake (check exits 4, or chain1523.done holds 11): relaunch it once the users-first
  probe passes, `ttp detach chain1523 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1523/chain1523.sh`.
  It reads chain1523.state: A.1 is recorded ended 0 (not submitted again), B.1 ended killed, B.2 `refused` is
  submitted afresh. Submit nothing on blx04 while the users-first probe fails. Jobs stay preemptable, 600 s, never 1200.
- Then steps 1-7 of the section above (run 5691), unchanged. Nothing of steps 2-7 is done.

## Run 5772 (12-08, from 13:45 EST): rows read, CPU post work

Done:
- Chain ended 0 (chain1523.results): A.1 job 164 (2pLs3, ex4s, seeds 44/42/43) and B.2 job 191 (L, ex2fl pan,
  seeds 44/42/43), both blx04, tree 74d30a3909cd. B.1 job 167 was the coordinator's cancel, not a failed arm.
- Line A (head dip, hd-2pLs3.jsonl): 2pLs3 own.D = picture.D = 0 / 0 / 7 px on seeds 44 / 42 / 43; limits
  16 / 1 / 10; served 15 / 0 / 9. PASS. To tell: on seed 44 the head window's best match moves UP 20 px by
  frame 2 (the measure counts only downward moves; edge true on all three seeds).
- Line B (colour, colour-2pLs3.jsonl; measure colour1523.py; raw export, frames 0 1 2 4 8 24 48 120):
  seed 44: 1.032 1.036 1.043 1.051 1.053 1.049 1.048 1.056 (series 1.032-1.056)
  seed 42: 1.025 1.030 1.044 1.048 1.055 1.051 1.053 1.060 (series 1.025-1.061)
  seed 43: 1.037 1.046 1.054 1.061 1.065 1.066 1.067 1.092 (series 1.037-1.092)
  Band 0.988-1.006 (0.988-1.019 at 120): MISS on all three seeds. No trim line in job 164's log and tree
  74d30a3909cd has no trim code: the trims do not apply to this job. Check of the measure (colour-check.jsonl):
  served two-pass, trims off, reads 1.049 ... 1.113 (s44), 1.048 ... 1.109 (s42), 1.046 ... 1.103 (s43), within
  0.006 of FACTS-served.md 3c; 2pLs3's lossless frames read 0.002-0.010 above its raw export.
  So: 2pLs3 goes to sulphur as an option only (no "replaces the served two-pass" sentence); follow-up = the
  one-commit listing change in models/tt_dit/pipelines/minimax_h3/policy.py chroma_ramp_trim (not built).
- Start noise of S and L on the pan scene: same sha256 on all three seeds. Seconds: S 10.378 / 9.79, L 9.838 /
  9.941 (seeds 42 / 43; seed 44 was each job's first clip).
- CPU post work: post1523.sh, detached as post1523 (rc file tt-project/state/runs/5772/post1523.rc; log
  /home/smarton/fasth3/private/eros-adapters/round3/log/post1523.log). Exports, difference videos and the six
  pairs are in round3/{clips,pairs}; bgstab (L against S, pan) was the last step. The job ended rc 0 at
  13:56 EST (an earlier line here said "still running at 14:10 EST": wrong).
- Ledger: #8224 (jitL link), #8257 (round3 folder).
- Background rows, L against S on the pan scene ex2fl (round3/bgstab/rows.jsonl; tt-project/t990/bgstab.py, S on
  the dense side; seeds 44 / 42 / 43, blx04, 10 s 1344x768):
    BG-S (ratio_mean) 1.142 / 1.673 / 1.232      BG-own (ratio_own) 1.06 / 1.343 / 1.147
    camera px a frame: S 1.294 / 0.848 / 1.142,  L 0.464 / 0.141 / 0.723
    swim_mean S 0.653 / 0.581 / 0.351, L 0.746 / 0.972 / 0.433; warp_err S 6.82 / 7.17 / 5.66, L 7.55 / 11.14 / 6.75
    static share S 0.345 / 0.337 / 0.313, L 0.276 / 0.208 / 0.29; mask_iou 0.771 / 0.573 / 0.801
  Task 1460's line (at most 1.10, narrow miss to 1.20; a pair counts only when both cameras move >= 0.5 px a
  frame and are within 3x): seeds 44 and 42 do not count (L's camera under 0.5 px); seed 43 counts and misses
  BG-S (1.232), BG-own a narrow miss (1.147). L misses the background line on the moving-camera scene.
- By eye (sheets in round3/sheets/, made by sheet1523.sh, sheet2-1523.sh and one direct fasth3-cpu ffmpeg call
  for pan-L-s42-ghost-window.jpg): on seed 42 L shows a ghosted double picture (a cross-dissolve: the character
  half see-through, the post and lamps doubled, a veil at the left edge) from about frame 24 to about frame 130,
  strongest at frames 45-90, about 4 s of the 10 s clip; clean at frames 8-16 and from about frame 150. S from
  the same noise is clean. Seeds 44 and 43: L's frames 45-90 are clean, its camera moves less than S's.
  So: L is a candidate only; my pick is not to replace S on first+last moving-camera jobs. 2pLs3 (same weights
  and adapter) has no moving-camera clip at all: unchecked, named as a follow-up.

Next, in order:
1. Write round3/TABLE.txt (per-seed pan table, pairs and sheets list, rows of 2pLs3 beside the served two-pass
   rows, rule verdicts, render date / box / tree).
2. Two notes `ttp note --to sulphur` (2pLs3 option only, Line B missed; L candidate with the pan finding), each
   under 4,000 characters, ending `[Authored by AI]`; record the ids here.
3. tp-commit all t1523 files (`tp-commit --check` lists none of ours); result.json with `message`, cells, no_push.

State at 14:07 EST 12-08 (after the 5th compaction of run 5772; an earlier copy of this line said 14:25, wrong):
- Step 1 of the list above is done: /home/smarton/fasth3/private/eros-adapters/round3/TABLE.txt (written 14:02 EST).
- Head sheets (sheet3-1523.sh): round3/sheets/head-served2p-vs-2pLs3-s{44,42,43}.jpg, frames 0 1 2 3 4 8, served
  two-pass on top, 2pLs3 below. The served head sinks over frames 1-4 and comes back by frame 8 (seeds 44 and 43;
  little on 42). 2pLs3 does not sink, but it leaves the start picture in one step: the eyes snap open between
  frames 1 and 2 on seed 44 (head and arms about 20 px up at once), by frame 2-3 on seed 42, at frame 1 on
  seed 43. Line A counts downward moves only, so the row (0 / 0 / 7) passes; the pop is told in the note, the chat
  message and the hand-off. Follow-up: a start-pop measure that counts both directions.
- Checked for the notes: /home/sulphur/models/v1/upscaler.safetensors has the sha256 of our upscaler (e45171c8...).
  L's time in task 1508 is one steady clip (9.74 s, seed 42). L's eyes row (1.30 vs 1.34 at frame 120) is from
  /home/smarton/fasth3/private/eros-adapters/VERDICT.txt (task 1442).
- Drafts of the two notes: sulphur-note-2pLs3.txt, sulphur-note-L.txt (each under 4,000 characters).
Next: send both with `ttp note --to sulphur "$(cat <file>)"`, record the ids below, `ttp note` a progress line,
tp-commit, result.json (status done, no_push, `message` for the chat).

Notes to sulphur, sent 14:09 EST 12-08 (an earlier copy of this line said 14:27, wrong) (queued in the outbox as numbers 3 and 4; the daemon files them):
- 2pLs3, option only: id a558dd1d68e75eee, stored 3947 characters, sha256 c7c9f06e6441 (draft sulphur-note-2pLs3.txt).
- L, candidate with the pan finding: id c76d77cac17a3562, stored 3807 characters, sha256 6fb13a78d7ea (draft sulphur-note-L.txt).
Status of a note: `ttp note --status <id>`.
Left: result.json of run 5772 (status done, no_push). Nothing else is open in this task; the follow-ups are in result.json
(colour trims for the 4+3 job, a moving-camera clip of 2pLs3, a start-pop measure and VBench on the pan clips).
Machine-change ledger entries of this task still open: #8224 (link data/t1460/jitL, ends 12-11) and #8257 (round3 folder).
