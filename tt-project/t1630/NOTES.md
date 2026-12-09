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

- TABLE.txt: part 1 (the track) appended at the end of section 6 at 05:47 EST; the copy before it is t1630-sc1/TABLE.before-1630.txt. Part 2 (sc1 rows) and table1611.py are still to do.
- Other lanes at 05:46 EST: yyz2-d30u08 held by Quad, yyz2-d26u08 has no READY file, f201 and f302 have no leaves for this shape: stay on yyz2-c21u08.

## Next step
1. `tail -1 tt-project/state/runs/6199/lane1630.log` (the chain of run 6199; its rc file is lane1630.rc beside it).
   `AFTER1630 DONE rc=0`: go to 2. Still "ttp lock: waiting for yyz2-c21u08": the holder was ttproject's post-land
   check group (pid 3899164, shared, since 05:14 EST); if that pid is gone and the chain is not running any more
   (`ttp detach --check` on the rc file), start it again: `ttp detach lane1630 --idle-ok "waits on the yyz2-c21u08 lock"
   -- bash tt-project/t1630/lane1630.sh` (it skips what is fetched: marker tt-project/t1630/lane1630.fetched).
2. Valid arms: run.log of each label under /home/smarton/fasth3/data/t1526/out/flash{on,off}-t1630-sc1/ shows bucket
   73728 (ON) and 76800 (OFF), and the noise sha of each seed is the same in both.
3. Read OUT=/home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1: means-sc1.txt (background line: mean of
   valid seeds at most 1.10, no seed outside, two valid seeds or more), rows-sc1.txt (seconds, load1; 6 x forward +
   stages = call), look-<token>.txt per seed, pair-<token>.txt (PSNR, PCC), then stills/ and the pairs by eye.
4. TABLE.txt: part 2 of the task-1630 block (sc1 rows) after part 1; tt-project/t1611/table1611.py entry
   ("text", 10, "1536x672") and SHAPES-72.txt again; one ROWS note; the note to sulphur; `ttp obligation receipt o569`.
5. A miss: change no code; the one decision is to key rung 73728 to 1344x768 and 768x1344 only (about 0.35 s a call
   at 10 s 1536x672).
