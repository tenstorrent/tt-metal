# Task 1642 notes (Flash 15 s first keyframe: 1c against the author's own clip)

State on 2026-12-09 08:27 EST. Runs: 6241 (first), 6259 (second; its run folder holds result.json).

## Done (the spec's own part is finished)
- RULE-1c-vs-author.txt (commit e529d1388b6a), RULE-camera.txt (758992d8b884). Never rewrite them.
- Author render: blx04 broker jobs 466 (warm clip, seeds 44, 42) and 468 (seed 43), label flasha-r1, clips in
  /home/smarton/fasth3/data/t1642/out/flasha-r1/. Valid: same request, 6 forwards, same noise sha256 as 1c.
- Rows (qual1573.sh through fasth3-cpu), VBench (fasth3-score on yyz2-c31u02), camera (sway.py, xc.py), pairs,
  crops, stills: all in /home/smarton/fasth3/private/flash/kf15-1c-vs-author/ ; TABLE.txt there and in this folder
  (commit 393afcb1f59c). Notes sent: `FIRST:` and `ROWS camera:`. Obligation o569: progress recorded once.
- Verdict: 1c is NOT at least like the author's clip on every line -> the cell stays as served. Misses (1c / A, mean
  of 3 seeds): sign flicker 0.565 / 0.528 (1.07x, seed 44 only), leaves flicker 0.805 / 0.600 (seed 44 only), fur
  detail frame 120 2.62 / 2.73 (-0.11, limit 0.10), pulse (still 0.0377 / 0.0339, fur window 0.638 / 0.165, sign
  window 0.245 / -0.001), VBench background 0.9624 / 0.9641 and imaging 0.7800 / 0.7815 (0.002 below). Holds: luma,
  frame 0 PSNR, bgstab, VBench subject, audio, by eye on stills. Same take: seeds 42, 43 yes (PCC 0.941, 0.912);
  seed 44 by the letter (0.731) but all three arms cut to a close-up at 5.3-5.5 s (A frame 131, 1a 129, 1c 128).
- Camera (author / 1a / 1c sign shift px): seed 42 4 / 2 / 4; seed 43 4 / 0 / 0; seed 44 268 / 310 / 301 (a cut).
- Call seconds with load: A 30.9 / 30.6 / 28.9 s (load 31.6 / 35.2 / 56.2, blx04); 1c 28.0 / 27.8 / 27.7 (lane, load
  42-44); 1a 29.4 / 29.2 / 29.1 (lane, load 29-32). Gap: as served 28.76 s with text encode vs Parshwa's 25.17 s
  (+3.59 s); open cuts: 1c -1.2 to -1.4 s (not taken: picture misses), floor at 111616 -0.95 s (task 1571, not
  taken), box part about +2.1 s not ours.
- Not checked: nothing watched in motion; sound not listened to; three seeds of one prompt; A on another box.

## Open: coordinator update of 07:45 EST (the author's tree on task 1622's 15 s first + last request)
- One more job with the author's tree at 1536x672, and 768x1344 too if both fit one preemptable 600 s job: hedgehog
  start + last picture, seed 44, 6 forwards, task 1622's start noise. Report mean luma at frames 0, 60, 120, 240,
  last; kept_min; one labelled pair per shape (author left, ours right, about 1280 px) into the private folder; one
  `ROWS 15s-firstlast-author:` note. No verdict on the rung. Our defects to compare: (a) 1536x672 mean luma 130.8 at
  frame 0 -> 94.1 at frame 120, back at the last frame; (b) 768x1344 cut to a darker scene mid-clip (kept_min 0.040
  rung off, 0.132 rung on).
- blx04 reason: the author's tree is staged and built only on the project host; one job, after the broker update
  below is installed.
- Broker update guard before every submit: field 2 of /opt/tt-device-broker/pending-head against
  /opt/tt-device-broker/installed.sha (read only). At 08:10 EST they differ (9c0f3ad849c6... vs 22451aa0d4cb...).
  If they differ: queue nothing while any job runs or waits; once idle wait until they match, at most 3 min of idle,
  then submit. Never queue behind a running FastH3 job.
- Inputs: fitted pictures /home/smarton/fasth3/data/t1622/frames/ex4-{first,last}-z{1536x672,768x1344}.png; our
  clips /home/smarton/fasth3/private/flash/firstlast-rung-shapes/flash{on,off}-t1622-fl15-<size>-ex4s-z<size>-n362-f6-e-s44-raw.mp4
  and records /home/smarton/fasth3/data/t1622/out/flash{on,off}-t1622-fl15-<size>/ (noise sha256 in the json).
- Scripts written (08:25 EST): drive_flash1642fl.py (plan token ex4s-z<size>-n362-f6-e-s44, per-clip size and
  pictures), runfl1642.sh (copy of runa1642.sh: fl driver, pictures /home/smarton/fasth3/data/t1622/frames/
  ex4-{first,last}-z{size}.png), chainfl1642.sh (copy of chain1642.sh: the broker update guard before each chain_job,
  a next job only while the 1536x672 clip is missing; exit 2 = 1536x672 there, 768x1344 did not fit).
  Label flasha-fl15 -> clips in /home/smarton/fasth3/data/t1642/out/flasha-fl15/ . Plan:
  wex4s-z1536x672-n362-f6-e-s44,ex4s-z1536x672-n362-f6-e-s44,wex4s-z768x1344-n362-f6-e-s44,ex4s-z768x1344-n362-f6-e-s44
- Next step: `bash tt-project/t1642/runfl1642.sh 4bf18ea1f1538661292cdb6167b1870b8fb50eb4 flasha-fl15 check "$PLAN" -`,
  the same with T1205_COLLECT=1 and 570, a dry test of the guard (GUARD_STATUS, GUARD_PEND, GUARD_INST), ttp killscan,
  device-lint, tp-commit, then from the project root
  `ttp detach --idle-ok "waits on the blx04 broker" chainfl1642 -- bash tt-project/t1642/chainfl1642.sh fl1 flasha-fl15 "$PLAN" 3`,
  a launch note, hand off waiting on `tt-project/harness/bin/ttp detach --check <run folder>/chainfl1642.rc`.
- After the job: noise sha256 against task 1622's records, one encode for every clip, luma rows, kept_min (task
  1622's measure, see t1622/qual1622.sh), pairs, stills read first, the note, then the final hand-off (see below).

## Final hand-off
background:, verdict:, gap:, conclusion:, cells (rule, author-render, same-take, rows-vs-author, vbench, pairs,
camera-read), no_push, the corrected blx04 reason of the first render (author's tree copy, converted transformer
leaf and kernel cache exist only on the project host; main build restaged there), the rows route; ledger 8595
(`ttp machines change close 8595` after its undo, once no more job is needed); `ttp obligation receipt o569`;
`tp-commit --check` lists none of mine.
