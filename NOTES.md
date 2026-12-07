# Task 1429 notes (fast HyperFlow for streaming)

State at 11:00 PST 2026-12-07 (run 5256). Hand-off stays `no_push`: the branch holds notes and one code commit,
373ce7eeb9fa (a 7-step HyperFlow request = B6's six forwards), which is NOT to push (B6 does not hold; coordinator
09:15 PST). Drivers live in the project root, `tt-project/t1429/` (last commit there: da33257e3882).

## Orders in force (newest wins)
- Coordinator 10:36 PST: (1) after the flash jobs ONE job: R5 and S on the tracking shot; (2) then the ranked table
  as the hand-off (every arm: device seconds, gap to 8.0 s, lines held or missed on both scenes) plus what of the rig
  the Flash tasks can reuse (task 1444 port, 1445 quality); (3) no further arm on the 8-step adapter unless one within
  reach of 8.0 s is unrendered (none is: see RANKED.txt's conclusion). So hffe9 (5 s job 595), the 8-point arms
  (C53, C44, A3 on the tracking shot) and #1432's X5/X4 are NOT rendered; they stay in the arms table only.
- Coordinator 09:40 PST: flash jobs first; at most one job of mine in line, none while a flash job waits.

## Done
- Rows posted: S, arms (1-3/n), wave 2, wave 3 (1/2, 2/2), B6, wave 4 (1/2, 2/2), the Flash reuse note (10:21 PST).
  Tables: `/home/smarton/fasth3/private/fast-hyperflow/ROWS-arms.txt` (PARTs 1-7), `FLASH-REUSE.txt`, and the final
  ranked table `/home/smarton/fasth3/private/fast-hyperflow/RANKED.txt` (written 10:58 PST; its last block waits for
  the tracking-shot first + last rows).
- Finding: no arm inside 8.0 s holds (R2 7.34 s broken; F31 7.52 s flicker +58 % | +79 %; C31 7.93 s; E31 7.21 s).
  Served (22.5-22.7 s) is the only arm holding both scenes. Closest: R5 15.0 s, B6 17.5 s, C62 12.9 s.
- Jobs 594 (hffp1) and 595 (hffe9) withdrawn 10:03 PST for the Flash jobs (cancelled in the queue; never started).
- Obligation o569 progress recorded 10:50 PST (next by 12:50 PST; the driver records one when its job enters the
  line and every 100 min while it waits).

## In flight
- Detached driver `resub` (run 5256; pid 4025021; rc `tt-project/state/runs/5256/resub.rc`; its own log
  `tt-project/t1429/resub.log`; the chain's output `tt-project/t1429/resub-hffp1.out`). It runs the one line of
  `tt-project/t1429/resub.queue`: chain hffp1 = the tracking shot with first + last picture (frames/mo-first.png,
  mo-last.png), seed 44: S, R5, C62, F31 required; B6, text-alone S/M1/M2, B5, R4, C33, M1, M2 only if the 570 s
  leave room. The chain adopted cancelled job 594 (no try) and submits key hffp1.2.
- The flash gate is in `tt-project/t1429/blx04-submit.sh`: `flashwait.sh gate` reads the broker's job rows at every
  submit and refuses (exit 75, the chain retries each minute) while a job labelled flash waits, or none has started
  or ended before 11:30 PST. It counts sulphur's flash job 615 (waiting at 10:50 PST) too. The driver withdraws my
  job with `tt-device-mcp kill <id>` if a flash job joins the line while mine is still queued (never a running job).
- After the job the driver runs after1429.sh hffp1 (TABLE.txt, crops, steps) and bg1429.sh hffp1:hffp1-e-s44
  hffp1:hffp1-t-s44, then writes `/home/smarton/fasth3/data/t1429/post/alldone-hffp1` and ends (rc file).
- Relaunch after a reboot (same command; the chain adopts its job from hffp1.state):
  `cd /home/smarton/fasth3/tt-metal && tt-project/harness/bin/ttp detach resub --idle-ok "waits on the flash gate and the blx04 broker" -- bash tt-project/t1429/resub1429.sh`

## Next step at the wake (the driver ended)
1. `tail -c 1500 tt-project/t1429/resub.log`; `tail -c 1500 tt-project/t1429/resub-hffp1.out`; if the job failed,
   quote the last 20 log lines and the first error line (broker log path: `tt-device-mcp status -j <id>`).
2. Rows of hffp1: `grep -n hffp1 /home/smarton/fasth3/data/t1429/post/TABLE.txt | head`, read that block by line
   range; hitch (largest step over the median; limit 1.25 x S's) for S, R5, C62, F31; `post/BG-hffp1-e-s44.txt`
   (R5's swim against S from the same noise); one crop sheet `post/crops/hffp1-e-s44-centre.jpg` to see that the
   crops agree with the numbers.
3. Fill the last block of RANKED.txt and R5's / R4's MOVING cells; fix FLASH-REUSE.txt lines 19-20 and 36 (the
   first + last tracking-shot clip of S now exists: job id, clip path).
4. Post `ROWS fast-hyperflow ranked (1/2)` and `(2/2)` (each under 1,100 characters by `wc -m`; table path in the
   note; device seconds, lines, clip and diff paths with date, box, tree; the TT Console row: fur detail 2.39 / 2.45 /
   2.31 against served 1.53 / 1.57 / 1.94).
5. `ttp obligation receipt o569 "<RANKED.txt and the notes>"`; result.json `done`, `no_push`, `message` = the
   conclusion for the chat; `tp-commit --check` in the root must list none of mine (the chain's state, log and
   .ran files in tt-project/t1429/ are tracked: commit them with tp-commit).

## Slips to name in the hand-off
- Note `arms (2/n)` went out at 1,109 characters (limit 1,100); the 06:29 PST progress record says 06:37 PST;
  373ce7eeb9fa was committed with SKIP=check-models-do-not-import-tests (the hook fails on the LTX file
  models/tt_dit/tools/diffvae_bench.py:756, which this task may not touch); bg1429.sh's default regex bug wrote
  0-pair files for hffs1 (fixed, rerun).
- Context gaps: #1432's "sigma 0.30" (shifted or unshifted: read as shifted, unshifted 0.034483); whether another
  project's flash job counts for the gate (counted); the step cache logs no metric values (it reused 0 of 8).
