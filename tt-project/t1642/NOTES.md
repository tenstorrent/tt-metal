# Task 1642 notes (Flash 15 s first keyframe: 1c against the author's own clip)

State on 2026-12-09 08:32 EST. Runs: 6241 (first), 6259 (second; its run folder holds result.json).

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

## Open: two jobs with the author's tree, staged as one detached sequence (launched 08:27 EST)
- `ttp detach seq1642 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1642/seq1642.sh` (run 6259):
  log tt-project/state/runs/6259/seq1642.log, rc .../runs/6259/seq1642.rc. It runs chain cam1 (camera10), then chain
  fl1 (first + last). Per-chain rc: /home/smarton/fasth3/data/t1642/chain/cam1.rc and fl1.rc; logs cam1.log, fl1.log.
  Scripts: chainfl1642.sh (CHAIN_KIND cam|fl), seq1642.sh, runa1642.sh, runfl1642.sh, drive_flash1642*.py (commit
  dd3e0ea018cc). An earlier chain (chainfl1642, launched 08:18 EST) was stopped by me before it submitted anything.
- Guard: the coordinator's broker update rule (pending-head field 2 against installed.sha; 9c0f3ad849c6 vs
  22451aa0d4cb at 08:27 EST; nothing queued while any job runs or waits). ltx-host's serving job restarts within
  seconds, so the broker is never idle: after GUARD_MAX 1500 s (about 08:52 EST) the chain writes
  chain/guard-waited and goes on under the harness's own update hold (180 s with no FastH3 job, then one submit).
  Told the coordinator in the launch note.

### Update 3 (08:22 EST): camera10 = the author's tree on task 1623's 10 s start-picture cell (chain cam1, first)
- RULE-camera10.txt (commit ef0a63faec5b), written before any author's clip of the cell existed. 'slides like ours':
  sign shift over 10 px on 2 of 3 seeds by sway.py with xc.py as cross-check; 'holds': 10 px or under on 3 of 3.
- No author's-branch clip of that request exists in tasks 1486 (timing rows only) or 1624 (task 1445's first+last
  clips, other noise) -> one job: label flasha-cam10, plan ex4s-n243-f6-a-s42,-s43,-s45, clips in
  /home/smarton/fasth3/data/t1642/out/flasha-cam10/ (json, mp4, frames/<clip>.yuv).
- Ours: /home/smarton/fasth3/data/t1623/clips/flasho10/flasho10-ex4s-n243-f6-a-s{42,43,45}.{json,mp4} (blx04 job
  415); sway / xc px: seed 42 32 / 33, seed 43 0 / 4, seed 45 50 / 46 (tt-project/t1623/sway-flasho10.txt).
  Noise sha256 per seed is in those json records; the author's clips must carry the same (say so in the note).
- After the job: valid check (request, 6 forwards, noise sha256), one encode for every clip (compare the two
  drivers' mp4 with ffprobe; if they differ, encode both arms from frames/<clip>.yuv with one command),
  measure-cam10 (sway.py + xc.py, through fasth3-cpu), stills read before numbers (cut or slide), pairs (author
  left, ours right, 1280 px) into /home/smarton/fasth3/private/flash/kf15-1c-vs-author/camera10/, then one
  `ttp note "ROWS camera10: ..."`: px per seed author / ours, the verdict by the rule, pair paths, job id.
  Nothing beyond the verdict line.

### Update 2 (07:45 EST): the author's tree on task 1622's 15 s first + last request (chain fl1, second)
- Label flasha-fl15, plan ex4s-z1536x672-n362-f6-e-s44,ex4s-z768x1344-n362-f6-e-s44, clips in
  /home/smarton/fasth3/data/t1642/out/flasha-fl15/. fl1.rc: 0 both clips; 2 only 1536x672; 6 a job failed; 1 jobs
  used up.
- Report mean luma at frames 0, 60, 120, 240, last; kept_min; one labelled pair per shape (author left, ours right,
  about 1280 px) into the private folder; one `ROWS 15s-firstlast-author:` note. No verdict on the rung. Our defects:
  (a) 1536x672 mean luma 130.8 at frame 0 -> 94.1 at frame 120, back at the last frame; (b) 768x1344 cut to a darker
  scene mid-clip (kept_min 0.040 rung off, 0.132 rung on).
- Ours: /home/smarton/fasth3/private/flash/firstlast-rung-shapes/flash{on,off}-t1622-fl15-<size>-ex4s-z<size>-n362-f6-e-s44-raw.mp4,
  records /home/smarton/fasth3/data/t1622/out/flash{on,off}-t1622-fl15-<size>/ (noise sha256 in the json); measure:
  tt-project/t1622/qual1622.sh, table1622.py.

### If a job fails
Quote its last 20 log lines and first error line (/var/log/tt-device-broker/*_<id>.log,
/home/smarton/fasth3/data/t1642/out/<label>/batch/run.last.log) before naming a cause.

## Final hand-off
background:, verdict:, gap:, conclusion:, cells (rule, author-render, same-take, rows-vs-author, vbench, pairs,
camera-read), no_push, the corrected blx04 reason of the first render (author's tree copy, converted transformer
leaf and kernel cache exist only on the project host; main build restaged there), the rows route; ledger 8595
(`ttp machines change close 8595` after its undo, once no more job is needed); `ttp obligation receipt o569`;
`tp-commit --check` lists none of mine. While the jobs wait: hand off `waiting`, wake_tier standard, retry_when
`test -e /home/smarton/fasth3/data/t1642/chain/cam1.rc` (then, after the camera note, the seq1642.rc check).
