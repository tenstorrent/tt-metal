# t1630: Flash text 10 s 1536x672 rung 73728: background row on scene sc1, and the seed-43 landmark track

Measurement and notes only (order o569). No code change, no push.

## State (05:47 EST 12-09)
- Step 1 chain: `ttp detach lane1630 ... -- bash tt-project/t1630/lane1630.sh` (waits on the yyz2-c21u08 lock, renders
  ON `flashon-t1630-sc1` and OFF `flashoff-t1630-sc1`, seeds 42, 43, 44, fetches to
  /home/smarton/fasth3/data/t1526/out/<label>/, then after1630.sh: rows, look rows and pairs on yyz2-c31u02 into
  /home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1/). Last line of its log: `AFTER1630 DONE rc=<n>`.
- Lane check before the launch: yyz2-c21u08 READY, in/cases.json has ex4, mo, sc1; tree-6922546cce57/COMMIT is
  6922546cce577d660645746e0c2615bc3dc90017; bin/job1603.sh and tasks/t1603-{on,off}.env as task 1603 left them.
- Seeds: the spec says 42, 43, 44 (the rule's 15 s line names 43, 44, 45): the spec is followed.
- Step 3 (seed-43 tracking-shot landmark track, frames 100-170): done, see below.
- Ledger: 8550 (yyz2-c21u08: out/flash{on,off}-t1630-sc1), 8552 (yyz2-c31u02: t1630-track, out-mp4, res-sc1-1630); both end in 7 days.
- 05:47 EST: the chain still waits on the yyz2-c21u08 lock (held shared since 05:14 EST by ttproject's post-land job, pid 3899164; 2 ahead).

## Step 3: seed-43 tracking shot, landmark track, frames 100-170 (read 05:43 EST 12-09)
Clips /home/smarton/fasth3/data/t1526/out/flash{on,off}-t1603-x10/flash{on,off}-t1603-x10-mos-z1536x672-n243-f6-t-s43.mp4
(the #1603 pair; ON = rung 73728, OFF = 76800). Corners tracked with a forward-backward check on yyz2-c31u02
(track1630.py, track1630.sh; ledger entry 8552). Files: /home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1/track/
(track-{on,off}-s43.{txt,jpg,npz}, pick-*, speeds-*, profile-*, strip-{on,off}-seam-s43.jpg).

Answer: no stretch. Both arms move as rigid layers with a step at a recess, not as a ramp.
- ON, speed by x at frame 170 over frames 150-170 (profile-on-f150-170-s43.txt): front wall 11.78-11.98 px a frame
  (x 96-430), arched gateway surround 10.40-10.49 (x 432-575), its gate 9.98-10.08 (x 576-860), the wall right of the
  gate 11.2-11.45. Inside a layer the spread is 0.1-0.2 px a frame.
- ON landmarks, frames 100/135/170: sign end 197, pilaster capital 128, stone 443: 12.15, 12.08, 11.97 px a frame;
  distances 197-128 122.0/124.1/127.4 px (x1.04), 197-443 165.0/172.8/178.1 (x1.08). Arch 24, 358, 163: 10.38, 10.43,
  10.37; distance 24-163 209.0/211.7/210.1 (x1.005). Across the step, pilaster 128 to arch base 24: 218.0/279.6/336.6 px
  (x1.54, +119 px in 70 frames): stone is uncovered next to the arch at 1.5-1.7 px a frame, as a gateway set back from
  the wall would be. By eye (strip-on-seam-s43.jpg) the wall's crack keeps its length and the new stone comes out at
  its right end, beside the arch pier; the corner there is drawn faintly.
- OFF, same profile: wall 12.34-12.61 (x 48-575), recessed window and door 11.41-11.63 (x 624-860), wall 11.86-12.22.
  Landmarks 241, 120, 289: 12.66, 12.65, 12.66; door frame 35, 32 and window edge 26: 12.36, 12.26, 12.14; distances
  120-35 153.0/165.2/173.4 (x1.13), 35-26 236.0/247.2/251.4 (x1.07), 241-120 68.0/68.7/68.5 (x1.007).
- So the step at the recess is 1.4-1.8 px a frame in ON (12-15 % of the pan speed) and 0.8 in OFF (6.5 %): ON drew a
  deeper recess (an arched gateway), OFF a shallow one (a window grille and a door in a flat wall). The two arms are
  different pictures from the same noise, so no landmark is shared. What read as "a possible slow stretch of what
  enters from the right" in #1603 is the gateway layer moving 13 % slower than the shop wall.
- Beside (all shopfront tracks, mixed depths, track-*-s43.txt): right edge minus left edge of the speed over frames
  100-170: ON +1.48 px a frame (13.4 %), OFF +0.59 (4.9 %).
- Not checked: one seed, one scene; landmarks picked by hand from the numbered sheets; no depth map, so "set back"
  rests on the step being clean, each side rigid and the gate behind being slower again.

- TABLE.txt: part 1 (the track) appended at the end of section 6 at 05:47 EST; the copy before it is t1630-sc1/TABLE.before-1630.txt. Part 2 (sc1 rows) and table1611.py: done at 06:45 EST, see below.
- Other lanes at 05:46 EST: yyz2-d30u08 held by Quad, yyz2-d26u08 has no READY file, f201 and f302 have no leaves for this shape: stay on yyz2-c21u08.

## Step 1 and 2 result: the background row holds on sc1 (06:50 EST 12-09)
- Chain lane1630 of run 6199 ended `AFTER1630 DONE rc=0`. It got the yyz2-c21u08 lock after 38.3 min; ON job
  `t1630-on-111033` 06:10:40-06:13:01 EST rc 0, OFF job `t1630-off-111033` from 06:13:07 EST in the same hold. The ssh
  that drove hold try 1 ended rc 255 at 06:15:15 EST (282 s in) while OFF ran; the job on the box finished (OFF
  run.log: 4 clips, buckets_seen [76800]); try 2 found both arms complete and rendered nothing. Fetched 06:20 EST, rows
  on yyz2-c31u02 done 06:29 EST. Noise sha256 equal on and off per seed; ON buckets_seen [73728].
- Rows (OUT/means-sc1.txt; ON/OFF, seeds 42, 43, 44, mean): bgstab ratio_own 0.992, 1.000, 1.003, mean 0.998 (line
  1.10), three valid seeds, none outside: HOLD. Static share 0.862/0.863, 0.923/0.923, 0.869/0.866; swim 0.053/0.053 px
  a frame. Held frames 0.0/0.0 on all. Pulse n/a on all three (under 2000 still pixels; cadence 1.04/1.04, 1.06/1.07,
  1.05/1.05); task 1603 had no pulse read on the tracking shot either. Beside: flicker text x1.020 (seed 42 alone
  x1.094), leaves x1.010, hitch x1.005, kept_min +0.016. First pass 17.88/18.34/18.18 dB, PCC 0.704/0.733/0.686.
- By eye (read in run 6224: stills s42-1,3,5, s43-3,5, s44-3,5; 2x crops s42-f120, s43-f8, s43-f120, s44-f120; frame-step
  sheet s44): no new artifact with the rung on; both arms sharp, lines straight; the arms are different samples
  (other posters and window places). Frame-step max over median ON/OFF 1.41/1.44, 1.10/1.10, 1.43/1.37. Clips not
  watched in motion. The look-<token>.txt headers carry task 1603's template words ("one seed (44) ... tracking shot
  (prompt key mo)"): stale wording only; token, jobs, buckets, tree and noise in them are right.
- Seconds (OUT/rows-sc1.txt, load1 35-40, OFF second in the hold): ON 14.531, 14.443, 14.366 (mean 14.447); OFF
  15.044, 14.837, 14.816 (mean 14.899); ON 0.452 s faster; forward 2.035 against 2.100; each row adds up to its call.
  Author's 10 s text 13.54 s: ON 0.91 s over (OFF 1.36). Tracking shot in task 1603: 14.582 / 14.929. Open cuts on
  record (task 1612, 10 s 1344x768, same rung): decoder fidelity off -0.48 s measured; low-res first 2 forwards
  -2.35 s on one seed, picture verdict open.
- Verdict: holds on every line that reads; rung 73728 stays on at 10 s 1536x672; the fallback decision is not needed.
- Written: TABLE.txt section 6 "TASK 1630, PART 2" (copy before it: t1630-sc1/TABLE.before-1630-part2.txt);
  table1611.py entry and its NEVER RENDERED lines (commit 372f86e66d94); shapes-72/SHAPES-72.txt rebuilt (215 lines,
  copy before: SHAPES-72.before-1630.txt); ROWS note; note to sulphur (queued, sha256 71aa8c2ca288, files as
  86388fc07cf418e3); `ttp obligation progress o569` and the receipt.
- Not checked: one sc1 prompt; the rule's seed 45; no VBench or sound verdict; pairs not watched in motion; pulse
  unread; seconds under load on one box; open cuts not measured at 1536x672.
- Ledger: entries 8550 (yyz2-c21u08) and 8552 (yyz2-c31u02) cover the files on the boxes; they expire in 7 days.

## Next step
None: the task is complete. Hand-off written in run 6224.
