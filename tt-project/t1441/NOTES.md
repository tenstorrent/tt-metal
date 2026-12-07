# Task 1441 notes (Mystic as served, control2: the owl scene with its text matched to the picture)

Output folder: /home/smarton/fasth3/private/mystic-chili/control2/ (RULE.txt, RULE-ADDENDUM-EULER.txt, rows/, clips/,
diff/, look/, log/). Data: /home/smarton/fasth3/data/t1441 (machine change 7827, ends 12-10 07:47 PST).

## State at 08:25 PST 12-07 (run 5220)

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
  since 08:05 PST, log /var/log/tt-device-broker/2026-12-07_160526_576.log. At 08:15 PST they were 10th and 13th in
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
