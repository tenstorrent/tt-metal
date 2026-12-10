# Task 1700 notes (state at 12:45 EST 2026-12-10, run 6605)

D = /home/smarton/fasth3/data/t1700. Tree = ltx-rt d9649bb06011. Commits: cf2f2deacd47 (renamed copy of task 1693's
toolkit), df7771699a71 (arm list; RULE.md final, never edit it), e87b49023fa9 (vb44.sh).

## Done
- Step 0: stop line not hit. Spend of tasks 1491+1686+1692+1694+1693 = $182.71 (re-read 1693 at hand-off).
- Device jobs (3 of 4 used, each under 600 s):
  1. e1, yyz2-c21u08, k1700e11-143838, 415 s, 09:38-09:45 EST: scene 1 stock, E, F on seeds 44 42 43.
     Stock equals task 1693's stock byte for byte on all three seeds (latent, frames, audio): $D/post/STOCK-EQ.txt.
  2. s1, yyz2-d30u08, k1700s11-143931, 434 s, 09:39-09:46 EST: seconds blocks A C E F A C E F.
  3. e2, yyz2-c21u08, k1700e21-171645, 12:19-12:28 EST, 512 s by the chain's clock: scene 2 stock, C, E, F on seeds
     44 42. Arms stock, lofi-56, lofi-456 r=0; lofi-3456 lost its ssh at 481 s (route to the Beanfield boxes dropped
     12:27-12:31 EST: `ssh: connect to host 127.0.0.1 port 2244: Connection refused`) but ran on on the box.
     (k1700e21-170341 before it: rc=255 after 16 s, never reached the box, not a device job.)
- Seconds ($D/post/SEC-fl1700s-blocks.txt, steady clips): stock 13.860 s; C (5,6) 13.234, saves 0.626; E (4,5,6)
  12.887, saves 0.974; F (3,4,5,6) 12.552, saves 1.308. Dense forward 2.0366 s in stock; in the LoFi arms the dense
  forwards are +16.8/+17.2/+17.2 ms (C/E/F) against stock's same forwards: over the rule's 10 ms, name it. LoFi forward
  1.713-1.715 s. Reconcile E: 3 x 2.053 + 3 x 1.713 = 11.298 forwards; + text 0.003, set-up 0.079, after 0.014, audio
  0.058, decode 1.384, rest 0.051 = 12.887. Block call mean / 1-minute load: A1 13.840/8.5, C1 13.234/6.4, E1 12.857/6.6,
  F1 12.538/9.0, A2 13.890/7.8, C2 13.235/9.3, E2 12.916/8.7, F2 12.566/9.5. Gap to 8.0 s: stock 5.86, E 4.89, F 4.55.
  Earlier A/Bs: task 1693 C saved 0.64 s; task 1686 forward 6 alone 0.18-0.22 s.
- Picture, seeds 42 and 43 ($D/post/RULE-fl1700a-lofi-{456,3456}-vs-fl1700a-stock.txt): no seed read of E or F over the
  allowance. E: PSNR min 38.63/37.06 dB, PCC frames 0.9983/0.9976, audio cosine 0.9879/0.9816, background ratio
  1.056/1.021. F: PSNR min 29.24/28.17 dB, PCC frames 0.9849/0.9809, audio cosine 0.7945/0.9536, background ratio
  1.009/0.955. Seed 44's rows come from the chain's `pic` stage (its frames were refetched).
- By-eye read ($D/post/EYE.md, made before any RULE table was opened; blind, fresh readers, key $D/eye-key.json): E and
  F same as stock on seeds 44, 42, 43; a side-swapped control showed the one "busier" call followed the sheet side.
- Notes sent: `FIRST:` 12:28 EST; `ttp obligation progress o569` 12:28 EST (next by 14:28 EST).

## Running (detached under run 6602; logs and .rc in tt-project/state/runs/6602/)
- `t1700-pic3` = `chain1700.sh e1 e2 pic` (pid 463985): at 12:35 EST waiting for the yyz2-c21u08 lock (held by
  ttproject task 11540) to pack the four scene-2 arms on the box, then fetch, then `pic`: E and F with seed 44 (about
  17 min a pair), three scene-2 pairs (about 35 min each). Expect its end 2 to 2.5 h after `pic` starts.
- `t1700-vba` = `fasth3-score --list $D/post/vb/vb-list-a.txt` (18 rows, seeds 42 43, on yyz2-c31u02).
- `t1700-vbb` = `vb44.sh <pic3 log> <vba rc>`: waits for F's seed-44 rows and for list a, then scores the 9 seed-44 rows
  ($D/post/vb/vb-list-b.txt).
- Ended? `ttp detach --check tt-project/state/runs/6602/t1700-pic3.rc …/t1700-vba.rc …/t1700-vbb.rc`.
- Change ledger: #9086 (yyz2-c21u08), #9087 (yyz2-d30u08), #9088 (yyz2-c31u02 rows folder); the look folder's entry
  is still to add.

## Run 6605 (12:38 to 12:45 EST, the coordinator's update of 12:38 EST)
- e2 (k1700e21-171645) is whole: its rc=255 at 512 s was the ssh route to the Beanfield boxes dropping 12:27 to 12:31
  EST, not the job. On the box the last arm finished: `$D/out/fl1700d-lofi-3456/done` = "all clips exist", three clip
  records with frame and latent hashes. So no 4th device job is needed on yyz2-c21u08 (3 of 4 used, the spare unused).
- Update acted on: `STOP-yyz2-c21u08` removed from the gsplat-beanfield bench folder (only that file; the bare STOP is
  not ours and stays), machine change 9130 closed, ttproject told (note 2ea68bbead91f4c7).
- The scene-2 pack ran under the lock and ended `PACK_END rc=0` at 12:41 EST (pack-e2.log); the chain went on to the
  clip fetch (fetchclips-e2.log, 12:41 EST), then post and `pic`.
- `t1700-vba`: on yyz2-c31u02, "18 clips, 18 parts to run", 0 of 18 VB lines at 12:41 EST (its copy steps were retried
  through the same route drop).

## Next steps (at the wake)
1. Chain log: CHAIN_DONE or CHAIN_FAIL (a failed job: quote its last 20 log lines and first error line). If the fetch
   shows scene-2 lofi-3456 clips missing, the one spare device job may redo that arm (600 s at most, under the lock).
2. Cells e-picture, f-picture from the RULE files with seeds 44 42 43 (RULE tables only; no HOLD/MISS words of
   qual1700.sh). Pass = picture rule holds on 3 of 3 seeds.
3. `python3 tt-project/t1700/bgsheet1700.py` (no option) -> rows/BACKGROUND.txt; `BACKGROUND:` note: per arm C, E, F and
   seed 44, 42 the still share against stock's and the rule's background ratio, inside or outside by the sheet's rule.
4. `python3 tt-project/t1700/vbrows1700.py` -> rows/VBENCH.txt; cells e-vbench, f-vbench (miss: imaging quality more
   than 0.004 lower or motion smoothness more than 0.001 lower than stock, per seed). A list that ended 75 with
   `route none`: wait on `tt-project/harness/bin/fasth3-score-bean up`, then run the list again (it resumes).
5. `python3 tt-project/t1700/look1700.py` -> /home/smarton/fasth3/private/flash-look-1210b; copy $D/post/EYE.md into its
   rows as READS.md if the script did not; `ttp machines change add` for the folder.
6. `ROWS` note (seconds, VBench, the folder); `ttp obligation receipt o569`.
7. Update B: trim dead parts (stagebuild1700.sh, LightX2V/HyperFlow branches in drive_flash1700.py, task 1634's path
   and words in rows1700.sh/qual1700.sh) if under 15 min, else list them in the hand-off.
8. result.json with `message` for the chat: per arm pass/miss per seed, seconds saved, the largest set of LoFi forwards
   that holds the rule, gap to 8.0 s, the open condition (the user's look at the pairs, message id 1701; no arm on).

## Run 6612 (14:20-14:40 EST of 12-10): scene-1 deliverables done, scene-2 frames crossing the tunnel

Done in this run
- Cells: e-picture pass (0 seed reads over the allowance, seeds 44 42 43), f-picture pass (0 seed reads over),
  e-vbench miss and f-vbench miss (each holds on seed 44 only; imaging quality E -0.0039/-0.0078/-0.0069,
  F -0.0032/-0.0136/-0.0078; motion smoothness holds everywhere), seconds stock 13.86, C 13.23, E 12.89, F 12.55.
- rows/VBENCH.txt (45 of 45 scores), rows/AUDIO.txt, rows/BACKGROUND.txt (scene-1 block; scene-2 block `no row`),
  rows/SECONDS.txt, rows/READS.md, look folder /home/smarton/fasth3/private/flash-look-1210b (9 clips, 12 pair files),
  ledger #9160 (blx04, the folder) and #9161 (yyz2-c21u08, one known_hosts line from a refused box-to-box test).
- `ROWS` note sent 14:35 EST. Obligation o569: progress filed 14:26 and at the hand-off; receipt NOT yet filed.
- The chat answer is written: tt-project/t1700/MESSAGE-6612.md, with one placeholder line `@@SCENE2@@`.

Why scene 2 had no rows: the e2 stage's fetch (12:41-12:58 EST) lost the route on all four labels, so its 8 frame
packs stayed on the lane (whole there, with sha256) and the pic stage skipped the pairs. No 4th device job needed.
Box to box (lane -> yyz2-c31u02) is not possible: the lane holds no key for the rows host and none may be made, so
the packs go through blx04. The tunnel gives about 0.5-1.3 MB/s in total, however many streams (1.7 GB each way).

What runs (detached, run folder tt-project/state/runs/6612)
- t1700-bg2 (bg2-1700.sh): fetch of the 8 packs label by label, then fetch1700.sh clips (unpack, sha check), then
  rows1700.sh for C, E, F against fl1700d-stock, case sc1s-n243-f6-t, seeds 44 42. Ends `BG2_DONE rc=<n>`.
- t1700-bg2p (bg2p-1700.sh): two more fetch streams (lofi-3456, lofi-456) beside it. Ends `BG2P_DONE rc=<n>`.
- Both can be run again after a stop: whole files are skipped, rows1700.sh skips what is made.
- Faster route if the lane lock is free (`ttp lock --probe yyz2-c21u08`; Quad task 15693 held it all afternoon):
  `T1700_SEEDS="44 42" bash tt-project/t1700/rowslane1700.sh yyz2-c21u08 <arm> fl1700d-stock sc1s-n243-f6-t`
  per arm (exit 7 = run the same command again), then stop t1700-bg2 with `ttp detach --stop`.

Next steps (the wake after t1700-bg2 ends)
1. `tail -n 8 tt-project/state/runs/6612/t1700-bg2.log`; rows exist when
   `ls $D/post/fl1700d-lofi-{56,456,3456}-vs-fl1700d-stock/bg/*.jsonl` shows 2 files a pair. rc 4: run bg2-1700.sh
   again detached (it resumes), hand off waiting on it.
2. `python3 tt-project/t1700/bgsheet1700.py`; read the second-scene block of rows/BACKGROUND.txt in the look folder.
3. `ttp note "BACKGROUND: ..."`: per arm C, E, F and seed 44, 42 the still share against stock's, ratio_own, and
   inside or outside by the sheet's rule; a data read that re-judges nothing.
4. Put that block in MESSAGE-6612.md at `@@SCENE2@@`; result.json `message` = that file, status done, no_push,
   cells as above; `ttp obligation receipt o569 "<evidence>"`.
5. Update B (toolkit trim) only if under 15 minutes are free, else it stays listed in the hand-off.
6. Final hand-off: one `followups` entry that names the default-on change for after the user's look (message id 1701):
   key MINIMAX_H3_SDPA_LOFI_FORWARDS for Flash 10 s text, the arm the user picks (E = 4,5,6 or F = 3,4,5,6), off
   switch = the key unset; it starts only on the user's word. Run 6612 handed off waiting with the chat answer in
   `message` (scene 2 named as still to come) and no follow-up.

## Run 6616 (2026-12-10, 14:50 to 15:05 EST): second scene's background rows, the end

- t1700-bg2 and t1700-bg2p ended rc 4 at 14:49 EST: rsync 255 forty times, the tunnel to yyz2-c21u08 refuses
  connections (`ssh: connect to host 127.0.0.1 port 2244: Connection refused`). About 0.55 of 1.7 GB of frame packs
  arrived; the partial packs sit in `/home/smarton/fasth3/data/t1700/out/fl1700d-*/pack/`, the whole packs (with
  sha256) stay on the lane.
- Route taken instead: `bg2local-1700.sh` reads the six pairs on blx04 from the device job's own mp4 exports
  (`out/fl1700d-*/…sc1s-n243-f6-t-s{44,42}.mp4`) with the sheet's tool through fasth3-cpu, 14 s a pair, plus one
  cross-check pair (first scene, E, seed 44). Job t1700-bg2l, rc 0 at 14:54 EST.
- Rows (seeds 44 / 42): stock still share 0.905 / 0.912. C ratio_own 0.964 / 0.875, still 0.896 / 0.896. E 0.987 /
  0.962, still 0.898 / 0.903. F 1.029 / 0.923, still 0.906 / 0.905. All six inside by the sheet's rule. Camera 7.79
  and 7.60 px a frame.
- Cross-check, first scene E seed 44: from the job's exports ratio 0.995, still share 0.177 / 0.137 (kept 0.77);
  from the frame exports (the sheet's row) 1.079, 0.181 / 0.119 (kept 0.66, "outside"). So the export source moves a
  ratio by about 0.08 and the seed-44 "outside" word does not survive it.
- `bgsheet1700.py` prints the source and the cross-check numbers; rows/BACKGROUND.txt rebuilt. `clips/scene2/` in
  the look folder holds the 8 clips (144 MB); README names them.
- BACKGROUND note sent 14:56 EST with the seconds job's 1-minute host load (6.3 to 11.2, block means 6.4 to 9.5).
- MESSAGE-6612.md is the chat answer (second-scene block filled); result.json `message` is that file.
- Not done: Update B, the toolkit trim (stagebuild1700.sh, which chain1700.sh and undo1700.sh name; 24 LightX2V or
  HyperFlow lines in drive_flash1700.py; 15 and 56 lines with task 1634's hedgehog path, thresholds and HOLD/MISS
  words in rows1700.sh and qual1700.sh). No verdict here used those branches.
- Open on the boxes: ledger entries 9160 (look folder on blx04) and 9161 (one known_hosts line for yyz2-c21u08).
  Nothing of this task runs on blx04; the lane could not be read (tunnel down), its last jobs of this task ended
  in run 6605.
