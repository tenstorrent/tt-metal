# Task 1328: two passes 3 small + 1 full on ErosMax stream clips (order o497)

Result folder: /home/smarton/fasth3/private/stream-2pass (R). Data: /home/smarton/fasth3/data/t1328 (ledger entry 7378).
Run 4826 (first run), started 05:38 PST 12-05.

## What exists
- R/RULE-SHARP2P.txt: written 05:46 PST before any export was read; dated lines D1-D4 added after the coordinator's
  update of 05:40 PST (the line 1.20 / 1.32 / 1.22 with MARGIN=16, the Euler set, the web two-pass reads).
  Never rewrite it: only add dated lines.
- R/TABLE-SHARP2P.txt: built by `python3 tt-project/t1328/table1328.py R > R/TABLE-SHARP2P.txt` (rebuild when a
  detached job below ends). Section A = step A verdict per set, B = every export, C = the line and Console, D = web shapes.
- Step A, LCM set (task 1316's frames: served Euler, two-pass arms LCM), deciding export st.sharp: PASS for 3+1 and
  for overlap 32 + 3+1 on seeds 44 and 42. ROWS note sent 06:12 PST.

## Detached jobs of run 4826 (logs and rc in tt-project/state/runs/4826/)
- post1328 (post1328.sh): LCM set, modes st.sharp st me.sharp me. Ends "all done".
- web1328 (post1328x.sh web): task 1315's 4 small + 3 full frames (W43, served WSV; seeds 44, 42, 43) and task 1317's
  8 small + 3 full frames (W83-s44 LCM, W83e-s42 Euler). Marker R/log/done.web.
- copy1328 (copy1328.sh): rc 0, four Euler dumps of task 1324's job 738 (seeds 44, 42) in data/t1328/eu, crc-checked.
- eu1328 (post1328x.sh eu): the Euler set SRVe / 2Pe, modes st.sharp st me.sharp me. Markers R/log/done.eu.<mode>.
- vb1328: rc 0, VBench of the six LCM st.sharp clips (exabox job 258274 on bh-glx-110-a08u14, 452 s).
All CPU steps go through fasth3-cpu, so the three post jobs take turns step by step.

## Next steps
1. When R/log/done.eu.st.sharp exists: VBench of SRVe-s44/42 and 2Pe-s44/42 st.sharp through
   `fasth3-score --list R/vb/list-eu.txt` (detached), rebuild the table, read lines (i)-(iv) of 2Pe against SRVe.
2. When R/log/done.web exists: rebuild the table, send the second ROWS note (web flicker cost and background rows).
3. Step B: task 1324's stream-pair verdict (RULE-RATE.txt part 4) in
   /home/smarton/fasth3/private/head-dip-rate/table.txt and table.json, and its HEAD10 note.
   Clears + step A passes for the Euler arm: one note to sulphur (keys, Euler, upscaler, overlap 32, sharpen kept).
   Otherwise: the proposal with pairs and the per-seed table.
4. Step C only after B clears: one blx04 job, second first+last-frame scene with camera motion, seeds 44 and 42,
   served 4 against 3+1 with overlap 32, no old Eros arm.
5. When the Euler exports are checked: remove data/t1328/eu/*.yuv and close ledger entry 7378's undo.

## State 06:22 PST 12-05 (run 4826)

- blx04: chip 13 (0000:46:00.0) fell off the bus at 06:17:28 PST; the broker's notice
  `/run/tt-device-broker/power-cycle-pending.json` says a power cycle of the host is possible. A reboot kills
  the detached jobs `web1328` and `eu1328` (not resumable by the daemon); both resume by hand, they skip what
  is done: `ttp detach web1328b -- tt-project/t1328/post1328x.sh web`, `ttp detach eu1328b -- tt-project/t1328/post1328x.sh eu`.
  `vbeu1328` (VBench of the four Euler st.sharp clips, list `R/vb/list-eu.txt`) was started `--resumable`.
- Step A, LCM set: in, PASS (first `ROWS:` note 06:12 PST). Euler set and both web shapes: measuring.
- Coordinator update 06:17 PST: the note to sulphur carries the sharpen rows of step A and both web shapes, and
  per shape whether it reaches the line on the raw export, with the sharpen only, or not at all.
- Step B: task 1324's post step has written the 3+1 Euler rows of all 10 seeds (3+1 ducks, D >= 3 px, on seeds
  45, 46, 47, 48); the served arm's rows (`f4-eu`) come last. Re-count with
  `python3 -I tt-project/t1328/head1328.py` (read only); the verdict that decides is task 1324's own table
  (`/home/smarton/fasth3/private/head-dip-rate/table.txt`) and its `HEAD10:` note.
- Step C: nothing prepared or submitted (waits on step B clearing; and on blx04's device after the chip fault).

## State at 06:39 PST 12-05 (run 4826, after the 06:25 PST update and order o496)
- Rule line D5 appended to RULE-SHARP2P.txt before any fur row or frame-1/2 head figure was read (hash in RULE-SHARP2P.sha256.d5).
- Fur-window read: fur1328.sh (detached job fur1328 of run 4826) -> $R/tools/perframe.fur.*.txt, perframe.whole.recheck.txt, TOOLS-FUR.sha256.
  Read so far: Console fur 2.39 / 2.45 / 2.31 (blur line 2.09 / 2.15 / 2.01 raw). 3+1 Euler is not softer than served on the fur (D5 b PASS,
  both seeds, raw and sharpened); 3+1 LCM misses D5 b on seed 44 frame 8 sharpened (1.31 against 1.49). No clip of ours reaches the blur
  line on the raw export. whole.recheck: the edited perframe.py gives the same whole-frame rows as the older file.
- Pose jump at frames 1-2 (jump1328.py -> $R/JUMP.txt): 3+1 Euler 4 of 10 clips (seeds 45, 47, 48, 50), 3+1 LCM 6 of 10. With RULE-RATE
  part 4 MISS: no recipe goes to sulphur; the hand-off is the proposal, and it says the head-dip fix comes first.
- Pairs of task 1324's 10 seeds: pairs10_1328.py -> $R/pairs/H31e-s42..51.mp4, H31l-s42..51.mp4.
- Left: fur rows of task 1324's 10 seeds (perframe.fur.h10.*), the fur section in the table, PROPOSAL.txt, the rows note to sulphur,
  2Pe VBench (vbeu1328), ledger entry 7378, result.json.

## regrid-4 grids (06:54 PST 2026-12-05, written before the device job)
- Served one-pass grid (task 1324's record srv-ex4fl-10-f4-eu-s44.json): video 1.0, 0.97297, 0.92308, 0.8, 0.0
  (shift 12 on u = 1, .75, .5, .25, 0); audio 1.0, 0.9, 0.75, 0.5, 0.0 (shift 3). Its last forward starts at 0.8.
- Grid A (arm ga): video shift 1.6154 -> 1.0, 0.829, 0.6176, 0.35, 0.0; audio = video under shift 0.25 (the tree's
  refine pairing audio_shift / video_shift) -> 1.0, 0.548, 0.288, 0.1186, 0.0.
- Grid B (arm gb): video shift 1.1667 -> 1.0, 0.7778, 0.5385, 0.28, 0.0; audio 1.0, 0.4667, 0.2258, 0.0886, 0.0.
- Set in the driver's scheduler wrapper with set_timesteps(sigmas=...) (used verbatim). The shifts are load keys
  (MINIMAX_H3_VIDEO_SHIFT / MINIMAX_H3_AUDIO_SHIFT, read at pipeline build), not request keys: a per-request grid
  needs a tree change. Rule: line D6 of RULE-SHARP2P.txt (hash RULE-SHARP2P.sha256.d6). Sound not judged.
- Plan: one job, label srv, untimed clip per arm then eu/ga/gb interleaved for seeds 44, 42, 43 (108 AdaLN rows).

## State at the hand-off of run 4826 (07:33 PST 12-05)
- 07:05 decision: the gate is rule line D7 (five rows) on task 1324's 10 seeds. The fur-window flicker row FAILS (+11%), so no
  hand-over: the proposal is /home/smarton/fasth3/private/stream-2pass/PROPOSAL.txt (= the message of runs/4826/result.json). Sharpen rows sent to sulphur
  (/home/smarton/fasth3/private/stream-2pass/NOTE-SULPHUR.txt; receipt in /home/smarton/fasth3/private/stream-2pass/log/sent.sulphur-sharp). Do not send it again.
- Detached, both from run 4826: h10_1328 (the rest of the gate: h10_1328.sh, then h10table1328.py writes /home/smarton/fasth3/private/stream-2pass/TABLE-H10.txt and
  h10.json; markers /home/smarton/fasth3/private/stream-2pass/log/done.h10 / failed.h10) and regrid1328 (chain g, blx04 job 761; postg1328.sh writes
  /home/smarton/fasth3/private/stream-2pass/TABLE-REGRID.txt; markers /home/smarton/fasth3/private/stream-2pass/log/done.regrid / failed.regrid; its log tt-project/t1328/g.post.log).
- The wake has about 4 dollars: at most 3 calls, every output capped. (1) grep -E "^\(|^GATE|^failed|^pending" /home/smarton/fasth3/private/stream-2pass/TABLE-H10.txt;
  head -c 4500 /home/smarton/fasth3/private/stream-2pass/TABLE-REGRID.txt; tail -3 tt-project/t1328/g.log. No TABLE-H10 rows: python_env/bin/python -I
  tt-project/t1328/h10table1328.py /home/smarton/fasth3/private/stream-2pass. Chain ended without done.regrid or failed.regrid: run
  harness/bin/fasth3-cpu bash tt-project/t1328/postg1328.sh srv (detached). (2) Write the new result.json from
  runs/4826/result.json: status done, parts 1 and 6 of the message filled from the two tables (a regrid arm that passes D6: its
  keys are load keys MINIMAX_H3_VIDEO_SHIFT / MINIMAX_H3_AUDIO_SHIFT, a per-request grid needs a tree change; nothing to sulphur),
  ttp obligation receipt o497, tp-commit the g.* files, tp-commit --check.

## State of run 4860 (07:52 PST 12-05)
- Run 4826 ended without a hand-off (context filled). Run 4860: cap every output; state lives here.
- TABLE-H10.txt rebuilt (background rows in): gate D7 FAILS on fur-window still-pixel flicker (+10.9% raw, +11.0%
  sharpened; whole frame -10.3% holds); fur detail, brightness hold; background no verdict (still camera); VBench row
  pending (h10_1328 of run 4826 rebuilds the table when the list ends; cannot change the verdict). No hand-over.
- regrid-4: blx04 job 761 done (exit 0, 235 s, 12 clips; 9.97-10.24 s a clip in every arm, host load 65-80).
  postg1328.sh writes R/TABLE-REGRID.txt (marker R/log/done.regrid). Fur rows read by hand: neither grid lifts frame 8.
- Sheets for seeds 45, 47, 48, 50: sheets1328.sh (detached job sheets1328 of run 4860) -> R/sheets/pose-s<S>.jpg and
  look-s<S>.jpg. The AI look at them decides part (a) of the 07:25 settlement.
- data/t1328/eu/*.yuv removed (Euler exports checked). Ledger entries 7378, 7390, 7395 stay open (data until 2026-12-12).
- Left: R/PROPOSAL.txt, runs/4860/result.json, ttp obligation receipt o497, tp-commit, tp-commit --check.

## Hand-off of run 4860 (08:05 PST 12-05)
- AI look at the four sheets (R/LOOK.txt): no pose jump that served lacks on seeds 45, 47, 48, 50; the mouth narrows (seed 45:
  the eyes open) one frame earlier. Part (a) holds, part (b) fails (fur-window flicker), so no hand-over.
- R/REGRID-VERDICT.txt: neither grid is a candidate by D6; same seconds as served; nothing to sulphur.
- `python_env/bin/python -I tt-project/t1328/handoff1328.py R tt-project/state/runs/<run>` builds R/PROPOSAL.txt and result.json.
  Written for run 4860: status done, outcome shelved, one follow-up (cut the fur flicker and head travel of 3 + 1 Euler, re-gate).
- VBench row (5): 2 of 20 rows at 07:57 PST; h10_1328 of run 4826 rebuilds R/TABLE-H10.txt when the list ends (R/log/done.h10).
  Nothing else of this task runs. Ledger entries 7378, 7390, 7395 stay open until 2026-12-12.
