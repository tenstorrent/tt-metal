# t1267 notes (state at 15:40 PST 12-03, written in run 4645)

Read this first. Output /home/smarton/fasth3/private/lx-fl-cpu (RULE.txt sha256 1910cbd1..., never rewrite; later text
only appended under a dated line). Data /home/smarton/fasth3/data/t1267. Budget is short: read little.

Done:
- rule (commit 35ab030c43c4), hf-cadence (commit 381f66f73d4a; rows in table-notes.txt).
- cpu448: complete (data/t1267/cpu448, record.json). Cost only: forwards 1061 + 1393 + 1258 + 1252 s, call 5719.5 s.
- Twins, both sizes: blx04 job 519, completed exit 0, 132.1 s = 2.2 box-minutes, 1 job (twin1267.results: "chain done
  fail=0 jobs=1"). Both records: commit 51a4e808fa4c, noise.result "equal", warnings [], kind "start and end frame".
  Clips data/t1267/out/lx/lx-ex4s-w448x256-n124-f4-e-s44.{yuv,json} and lx-ex4s-w1344x768-n39-f4-e-s44.{yuv,json}.
  Their timing fields are never reported (optimization pause). Log and state committed (f4fd03f6915e).
- Read A (448x256), pairs/A/part.txt, lossless judged: VERDICT DIFFERS on lines 1 and 2; served export the same outcome.
  Line 1: D0 cpu -2.59, twin -3.01 (apart 0.42, bound 0.6: inside); M2 gain cpu 1.013, twin 1.027 (apart 0.013, bound
  0.010: outside). Line 2: max |c cpu - c twin| 4.26 (bound 1.0); c[8] +3.81 / +5.83, c[24] +2.78 / +4.05.
  Line 3 SAME (share ratios 0.89-1.06). Line 4 SAME (DL -2.53 / -2.24; PL 24.43 / 23.59 dB). Line 5a SAME (R 0.57 /
  0.45), 5b SAME (sign text Q 1.33 / 1.80, leaves 0.76 / 0.77). First pass (not judged): PSNR 31.2 / 23.1 / 17.3 / 27.0
  dB and PCC 0.991 / 0.944 / 0.799 / 0.975 at frames 0 / 8 / 24 / 123.
  My look at the stills (apart from the rule, no limit changed): at 448x256 BOTH sides show coloured smears at frames 8
  and 24 (green/pink at 8; orange/yellow/pink at 24), in different places; frames 0 and 123 look alike. Line 2's gap
  follows those smears (content differs, PCC 0.80 at frame 24); on still pixels both brighten, the twin less (fit
  0.990 x +1.77 against 0.981 x +2.78 at frame 8). 448x256 is not a card size (the adapter is trained at 1344x768).

Running:
- CPU chain `chain1267`, relaunched 15:32 PST in run 4645 (log and rc tt-project/state/runs/4645/chain1267.log, .rc;
  wake1267.sh probes that rc). It skipped the done steps and started the 1344x768 x 39 frames arm (python pid 3617978,
  log data/t1267/cpu1344.log, run.log in data/t1267/cpu1344). About 72 min a forward (each saved, replayed after a
  reboot), then the video decode, then `read all` (post1267.sh all: both parts, VBench's three fast dimensions,
  TABLE.txt; log data/t1267/post-all.log). Likely end 20:45-21:15 PST. The 8 h cap counts from 15:19 PST (cpu1344.start)
  and ends 23:19 PST. Exit 0 ok, 3 cap, 4 memory floor, 6 failed twice, 75 no room. An arm is complete when its
  record.json exists. The chain itself posts a note and `obligation progress o413` at each forward's end.
- Why relaunched: the first 1344 start (15:19 PST) waited 14 min with 460 GB free: refrun1267.sh's others() counted
  task 1271's one script twice (its `sh -c` wrapper names the venv python in an argument). Fixed: it counts only
  processes whose own program is the venv's python. The old chain (runs/4607) was stopped with `ttp detach --stop`.

Noise files are positional, do not rename: noise-condition.pt = draw 1 (keyframe 1), noise-video.pt = draw 2
(keyframe 2), noise-audio.pt = draw 3 (video latents), noise-draw4.pt = draw 4 (audio rows).

Read: post1267.sh <A|B|all> (post1267.py). Writes pairs/<X>/part.txt, numbers.json, pictures, vb-*.log, and TABLE.txt
(parts, VBench lines, table-notes.txt). By hand: `nice -n 19 tt-project/t1267/post1267.sh all` (fasth3-cpu's per-task
lock is held while an arm runs).

Left for the final wake: tail of post-all.log; pairs/B/part.txt (VERDICT lines; size B's cadence lines are THIN: a
"differs" resting on them alone is an open point, not the verdict); VBench lines (twin not worse = no dimension more
than 0.02 below the CPU clip's); TABLE.txt (capped read); a look at B's stills and crops; CONCLUSION.txt in the output
folder; commit t1267 files (tp-commit); `ttp obligation receipt o413`; hand-off `done` with the V/B/S/E/C/J/P/X lines
first and the whole answer in `message`, cells rule, hf-cadence, cpu448, twin448, cpu1344, twin1344, read, table, and
no_push. A difference is a proposal with the pair and its numbers, never a fix here. CPU hours for the J line: the
forwards' seconds in cpu448/progress.jsonl and cpu1344/progress.jsonl plus the 762.7 s text state (cost only).
If the chain ended 3, 4, 6 or 75: the finished forwards are on disk; relaunch the same line once there is room
(`ttp detach chain1267 --cores 4 --mem-gb 200 --resumable -- tt-project/t1267/chain1267.sh`) and point wake1267.sh at
the new rc; after the cap (exit 3) report what is done instead and name the rest as a follow-up.

## State at 20:52 PST 12-03 (run 4696, a wake before the chain's end; nothing redone)
- chain1267 (runs/4645) still runs: all 4 forwards of 1344x768 x 39 frames ended (16:44, 17:59, 19:10, 20:21 PST;
  4095 + 4470 + 4267 + 4240 = 17072 s, cost only), final-latents.pt saved 20:21 PST; the CPU video decode is under way
  (448x256's took 12.3 min; this one has 2.9 times the latent positions), then the record, then `read all`.
  Likely end 21:20-21:45 PST. wake1267.sh still probes runs/4645/chain1267.rc. tp-commit --check listed none of ours.
- The model-card and sources lines are already in table-notes.txt (lines 10-27), so TABLE.txt carries them.
- The final wake's steps are unchanged (see "Left for the final wake" above). Budget left at 20:52 PST: about $17.

## Final state at 21:25 PST 12-03 (run 4699): task finished
- chain1267 (runs/4645) ended 0 at 21:03 PST: cpu1344 complete (record.json, r3.mp4, frames; final latents sha256
  2166e4f29bdc09f6), `read all` exit 0, TABLE.txt 187 lines.
- Verdicts by RULE.txt: B (1344x768 x 39 frames) SAME AS THE AUTHORS' CODE on all five lines (lossless); on the served
  export line 5b reads differs in the leaves window (Q 4.45 CPU / 2.87 device, quotient 1.55 against 1.5; thin: an open
  point). A (448x256 x 124 frames) DIFFERS on lines 1 and 2 (unchanged). VBench: device not worse on both sizes.
- CONCLUSION.txt written (sha256 4cb7fab345219ab5...) in /home/smarton/fasth3/private/lx-fl-cpu/. Stills and crops of B
  looked at: clean and alike on both sides.
- Nothing of this task runs (ttp detach --list: all three jobs ended). Hand-off `done`, no_push.
