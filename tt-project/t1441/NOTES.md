# Task 1441 notes (Mystic as served, control2: the owl scene with its text matched to the picture)

Output folder: /home/smarton/fasth3/private/mystic-chili/control2/ (RULE.txt, RULE-ADDENDUM-EULER.txt, rows/, clips/,
diff/, look/, log/). Data: /home/smarton/fasth3/data/t1441 (machine change 7827, ends 12-10 07:47 PST).

## State at 08:13 PST 12-07 (run 5220)

- rule: RULE.txt sha256 77a2e41193a72bb7618d4f15cb05789f28be1ea66f8257e6e06656331aac9cad, written before any frame.
  RULE-ADDENDUM-EULER.txt sha256 9dc91ea65dc698f7c7dc1a2c0f3fd0a6bdcd2a368df407e578fe6da8b89c07ae: its text says
  08:10 PST, its true time is the file time 08:04:49 PST (job 576 went in at 08:05:29 PST; no frame had been opened).
- Why the addendum: the rig's arm S (and task 1418's control, job 544) renders with serving's res_multistep wrapper,
  but serving's code (ltx-server github/main 3a94195c5, ltx_server/h3.py:586-593) has run the tree's Euler for every
  H3 mode since commit 84951674c (11-30 07:27 PST) unless the worker sets LTX_H3_RES_MULTISTEP=1. Whether the live
  worker sets it is not known here. So the spec's pair (res_multistep) stays as RULE.txt's pair, and the same six
  clips under Euler (rig arm E) are a second 600 s job. This is one job more than the spec's "one blx04 broker job".
- clips-on-disk: done. Six base clips (task 1402, LightX2V two passes 4+3 LCM, 12-06, tree 4357e651603e, seeds
  44/42/43, text alone and tree keys), measured and looked at: rows/BASE-LOOK.txt and the base section of
  rows/CONTROL2.txt. All six hold by the two lines; by the look seeds 44 and 42 keep the background and enlarge the
  owl and car, seed 43 is a double exposure from frame 10 on. No HyperFlow and no one-pass LightX2V start-picture clip
  of this scene is on disk.
- control-pair: blx04 broker job 573 (chain c2, plan-c2.txt: ex1p then ex1, arm S, seeds 44/42/43), queued since
  07:54 PST, log /var/log/tt-device-broker/2026-12-07_155432_573.log. Job 576 (chain c3, plan-c3.txt, arm E), queued
  since 08:05 PST, log /var/log/tt-device-broker/2026-12-07_160526_576.log. At 08:12 PST they were 9th and 10th in
  the broker's queue. Detached drivers: go1441 (c2) and go1441e (c3) in run 5220; each runs post1441.sh after its
  chain and writes post.c2.done / post.c3.done here.
- rows: post1441.sh measures every clip (raw export, diff video, bgkept, swim, cadence, crisp, sign flicker,
  whole-frame change), builds look/mys-s{44,42,43}.png (frames 0, 14, 60, 120, 242; four rows a, b, aE, bE) and the
  pair videos, and writes rows/CONTROL2.txt with both verdict lines by the numbers.

## Next step (the wake after `bash tt-project/t1441/probe1441.sh` exits 0)

1. `cat tt-project/t1441/post.c2.done tt-project/t1441/post.c3.done`; a chain that ended without records: last 20
   lines and first error line of its job log before any cause is named. If a go script died with its run (no .done,
   no .rc): relaunch the same script with `ttp detach` (the chain adopts its job from c2.state / c3.state).
2. `bash tt-project/t1441/post1441.sh` once more if a sheet has fewer than four rows, then
   `head -c 3000 /home/smarton/fasth3/private/mystic-chili/control2/rows/CONTROL2.txt`: noise "same" on all twelve,
   (b) crc32 against task 1418's.
3. Looks: look/mys-s44.png, mys-s42.png, mys-s43.png; more frames around a max_d frame with look1441.py when a clip
   misses or looks odd. A look can only turn a hold into a miss.
4. Verdict of RULE.txt for (a)/(b) and of the addendum for (aE)/(bE), side by side; where they differ, rows only.
5. Post `ROWS mystic-chili control2` (at most 3 parts under 1,100 characters), write result.json with the same as
   `message`, `ttp obligation receipt o569` only after the rows are checked.

Card differences to name in the hand-off (tt-project/t1437/CARD.txt): step LCM/simple on the 10Eros-Max card (Mystic
names none) against Euler or res_multistep here; an upscale pass "still optimal" against one pass at full size;
10% VSA or 13% SLA sparsity against every forward dense; Mystic strength 0.5-0.9 on its card against 0.25 fused into
v1tm025; RTX Video Super Resolution x1.2 and film grain after against the raw export; shift 12/3 the same.

## State at 09:30 PST 12-07 (run 5239): control2 judged and posted; the Euler recheck waits on blx04 job 593

Control2 (done):
- Verdict: `/home/smarton/fasth3/private/mystic-chili/control2/VERDICT.txt` (copy: VERDICT-CONTROL2.txt here).
  CONFIRMED by RULE.txt + RULE-ADDENDUM-EULER.txt on the Euler pair (as served, job 576: it decides, sulphur's
  note 8cb6934414fbe41c says no serving worker sets LTX_H3_RES_MULTISTEP=1) and on the res_multistep pair (side
  row, job 573). Matched text: all six clips hold (kept_min 0.992-0.999, largest change 1.9-2.2). As written,
  Euler: s44 0.944/2.7 holds, s42 0.454/11.3 misses (push-in from frame 70), s43 0.826/28.4 misses (cut between
  frames 12 and 14); res_multistep the same clip by clip (0.936/2.8, 0.407/10.2, 0.818/30.7).
- Base row (task 1402's clips, LightX2V fused, two passes 4+3 LCM, text as written): all six hold, no cut.
- Posted `ROWS mystic-chili control2` 1/3-3/3 at 09:25 PST. Table: control2/rows/CONTROL2.txt.

Euler recheck of task 1418's findings (coordinator update 2; open):
- Rule: RULE-ADDENDUM-EULER-RECHECK.txt, 09:03 PST, sha256 120cb02d1a88..., before job 593 was submitted.
- Chain c4 (plan-c4.txt): blx04 job 593, submitted 09:06 PST, nine clips (ex4lk Ek, ex4lks E, ex4lkn E; seeds
  44/42/43), cases in /home/smarton/fasth3/data/t1441/cases-lk.json (prep1441k.sh). At 09:27 PST it was 9th in
  the broker's queue (jobs 585-592 ahead, all FastH3's own, up to 10 min each).
- Launcher go1441k.sh runs detached (run 5239, pid 349550): chain c4, then postk1441.sh (measures, near-copy,
  crisp, sheets, pair videos, recheck1441.py table), then writes post.c4.done and notes progress on o569.
- Sampler list of 1418's clips: `recheck1441.py samplers` (written to control2/rows/SAMPLERS-1418.txt by
  postk1441.sh): every locked-text clip and the control of 1418 ran res_multistep; Euler only on KE/KEk/H4x.

## Next step (the wake after `test -s tt-project/t1441/post.c4.done`)
1. `cat tt-project/t1441/post.c4.done` (c4 rc, records, last post line); `tail -c 1500 post.c4.log`;
   `head -c 600 /home/smarton/fasth3/private/mystic-chili/control2/log/postk.err`. If the launcher died (no
   post.c4.done, no go1441k.rc): relaunch go1441k.sh with `ttp detach` (the chain adopts job 593 from c4.state).
2. `head -c 3000 control2/rows/EULER-RECHECK.txt`: record check first (Euler, 8 forwards, 0 warnings, text and
   noise equal to 1418's); a clip marked NOT JUDGED is not judged.
3. Read the sheets before quoting any number: look/lk-s44.png (s42, s43), lks-lkn-s44.png (s42, s43),
   lk-last.png, eyes-lk.png, quill-lk.png, sign-lk.png, diff-lk.png, diff-lks.png, diff-lkn.png.
4. Judge A1..A7 (finding A) and B1, B2 (finding B) by the addendum; a look can only turn a hold into a miss; a
   miss: rows only, the coordinator decides, nothing is rerun.
5. Post `ROWS mystic euler-recheck` (at most 3 parts under 1,100 characters; `ttp links --file` on each part
   first), write result.json (`message` = control2 verdict + recheck), `ttp obligation receipt o569`.

## State at 10:26 PST 12-07 (run 5262): the Euler recheck is judged and posted; the task is done
- blx04 job 593 ended clean at 10:05 PST; postk1441.sh finished 10:20 PST (9 of 9 Euler clips measured, 15 pair videos).
- Records: 9 of 9 judged. Every sheet and diff sheet read before a number was quoted.
- Verdict by RULE-ADDENDUM-EULER-RECHECK.txt: finding A (LK as steady as Chili's locked clips) carries over to Euler
  (A1..A7 hold); finding B (the repaint follows the plant-shelving clause) carries over (LKs repaints on seeds 44 and
  43, LKN holds on all three). No miss, nothing for the coordinator to decide.
- Files: VERDICT-EULER-RECHECK.txt (here and in control2/), control2/rows/EULER-RECHECK.txt, rows-post/k1..k3.txt
  (the posted parts).
- Posted `ROWS mystic euler-recheck` 1/3-3/3 at 10:25 PST.
- Nothing is left to run. The data folder /home/smarton/fasth3/data/t1441 is in blx04's change ledger (#7827, ends
  2026-12-10 07:47 PST).
