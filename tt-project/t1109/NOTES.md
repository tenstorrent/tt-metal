# task #1109 notes (read first at every wake)

Written 2026-12-01 16:50 PST by run 4035. Serves o379: `ttp obligation progress o379 "<evidence>"` at least every 2 h
(last: about 16:52 PST 12-01); `ttp obligation receipt o379` once TABLE.txt exists and is checked.

## What runs now (detached, survives the run)
`sweep1109` (started by run 4035: log and rc in `tt-project/state/runs/4035/sweep1109.{log,rc}`, pid 2127396) runs
`sweep1109.sh 2c54fa19e0ee180289df918657bcdc39161b0286 s010 s015 s005 s025`: one chain a label, in that order
(`chain1109.sh`; blx04 broker jobs of `run1109.sh <sha> <label>`, 600 s preemptable, at most 2 a label, 10 in all).
- s010 / s015 / s005 = Turbo file + MysticXXX LoRA fused in memory at load at 0.10 / 0.15 / 0.05 (`fuse1109.py
  install()`, cache off, no weights file), clips `<label>-f8-d-s42` and `-s44` (ex4, start frame only, 8 forwards,
  all dense with `H3_SOL_ATTN=0`, 10 s, 1344x768).
- s025 = the served Mystic 0.25 file as it is: `s025-f8-d-s42`, `-s44` (the same-box end), then `step0`
  (`dddd-1344-c1-s42`, the case-1 clip of step 0), then optional `f8-d-s43`, `f4-d-s42/44/43` while time allows.
- First job: blx04 job 016 (s010), submitted 16:39 PST 12-01, place 6 then.
- After each job `post1109.py <label>` writes `clips/<name>.mp4` (crf 17) and `strips/<name>.jpg` in
  `/home/smarton/fasth3/private/fine-noise/repaint-ltx-rt/` and deletes the lossless frames. It runs no measure.
- The chain notes each submit and job end (`ttp note`), reports `ttp progress report`, and sends the step-0 path by
  `ttp notify` itself (marker `/home/smarton/fasth3/data/t1109/out/step0.notified`).
- Per label: `chain1109-<label>.results` (what happened), `.state`, `.ran` (job ids), `.done` (rc), `.post.log`;
  job records in `/home/smarton/fasth3/data/t1109/out/<label>/` (`setup.jsonl`, `renders.jsonl`, `<name>.json`,
  `stopped`).

## At a wake (probe1109.sh passed): for each label with `out/post-<label>.done` and no `out/read-<label>.done`
1. `cat tt-project/t1109/chain1109-<label>.results`; job log = newest `/var/log/tt-device-broker/*_<id>.log`.
   A failed job: quote its last 20 lines and first error line before naming a cause. If no clip fitted in 600 s:
   `ttp note` at once with the times (load_s, fuse_s, read_s, transformer_load_s from `out/<label>/setup.jsonl`),
   never raise the limit (never 1200); one clip a job is what the chain already does on exit 7.
2. Proof of the fuse: `setup.jsonl` field `fused.handed` must equal the CPU expectation
   (`check1109.py <tree> expect 0.10 0.15 0.05` through fasth3-cpu prints them; 0.10 is
   cb7ede9b6ae8dfbc / 05be5f0c535ee0a1 / 63a1ef54dff83e2a for blocks 0 / 25 / 49 mlp.fc2), `cache_written` false,
   202 targets. The seed-42 clip's `latent_sha256` and `crc32` (clips/index.jsonl) differ from the 0.25 end's and
   from the other strengths'. Same seed = same `noise_sha256` over all labels (like for like): check it.
   Attention: each `<name>.json` has `attention` "dense (H3_SOL_ATTN=0, …)", `pattern_ran` dddddddd.
3. `bash tt-project/t1109/read1109.sh sheets <label>` then Read the two sheets
   `strips/sheets/<label>-f8-d-s42.jpg` and `-s44.jpg` (rows: Turbo end / the clip / Mystic 0.25 end).
4. Append my stills read to `strips/READS.txt`, one line a clip: `<name>: KEPT|REPAINTED|PARTLY | what the stills
   show | does it still look like Mystic (against the two ends: look, colour, faces, detail)`. RULE.txt decides
   (never rewrite it). The read is written BEFORE step 5.
5. `bash tt-project/t1109/read1109.sh bgkept <label>` (appends to `bgkept.jsonl`, marks the label read).
6. One `ttp notify --severity normal` for the strength: kept_50, kept_100, kept_min of both seeds, my stills
   verdicts, the strip paths, the ends beside them, one line on whether it still looks like Mystic, "a look by an
   AI on stills". Ends: relayer, served API, another box (f302): Turbo kept_min 0.56 / 0.86, Mystic 0.25
   0.38 / 0.25 for seeds 42 / 44 (my bgkept run on the relayer's clips confirms: 0.558 / 0.857 and 0.381 / 0.247;
   my stills: Turbo KEPT both, Mystic 0.25 REPAINTED both). Once s025 is read, the same-box 0.25 end too.
   After the third strength: the highest of 0.05 / 0.10 / 0.15 at which both seeds keep the background by RULE.txt
   (stills first, kept_min beside; kept_min >= 0.40 kept, 0.35-0.45 near the line, stills decide a dispute).
7. s025: compare `s025-f8-d-s42`'s noise and latent sha with task #1110's control clip (blx04 job 008: Mystic 0.25,
   ex4, seed 42, 8 forwards, `H3_SOL_ATTN=0`; `tt-project/t1110/`, log
   `/var/log/tt-device-broker/2026-12-01_234817_008.log`) and say if they are the same clip.
8. Still waiting on labels: hand off `waiting`, `retry_when` `bash /home/smarton/fasth3/tt-metal/tt-project/t1109/probe1109.sh`,
   `wake_tier` standard. All four read: TABLE.txt, `sheet-s42.jpg` (strip1109.py --sheet), then the rest below.

## After the sweep (order of the 16:07 PST update, point 7; only if jobs are left of the 10)
Seed 43 and the 4-forward cells at the strengths that matter, strength 0 on this box (label `s000`, plan in
run1109.sh), HyperFlow and LightX2V (labels not written yet: no run1109.sh label, no driver path; say so if not
run), Sol optional and last (`s025sol`). Launch more labels with
`ttp detach --idle-ok "waits on the blx04 broker" sweep1109b -- bash tt-project/t1109/sweep1109.sh <sha> <label>...`
(a fused label other than s005/s010/s015 needs its `dit_cache_<label>` folder: prep1109.sh's `others`).

## TABLE.txt must carry
One row per arm and seed: tree sha 2c54fa19e0ee, model (file or fuse strength), forwards, attention mode as the
job log confirms, NEW / existing, kept_50 / kept_100 / kept_min, my stills read, strip path. Then:
- `export:` line: `-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params
  colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv`, 24 fps, AAC 192k stereo, no sharpen, from
  lossless frames; measures on that export.
- route: "fuse of the LoRA at the strength, in memory at load, plain add rounded to bf16, bit-equal to the served
  file at 0.25 (fuse025.json: all 202 tensors), cache off, no weights file".
- dense = `H3_SOL_ATTN=0` at load (no sparse schedule built); Euler; no step cache; shifts 12 / 3;
  `MINIMAX_H3_LOWRES_STEPS=0` (the tree's default table would give Turbo-digest weights a low-res first stage at 4
  forwards); the ex4 prompt is serving's 1215-char text (the spec's 1276-char one is t1086's variant); serving's
  first-frame pin is not in the tree; the relayer's ends are labelled 'relayer, served API, another box' and have
  245 frames by bgkept's count; start noise of the served API: same seed gives the same noise only if the served
  tree's draw code equals the tip's (not checked; the served box's noise sha is not visible).
- lossless frames deleted after export; what did not run and why; looks are by an AI on stills.
- spec lines `verdict:` and `background:`; no speed measurement, no VBench in this task.

## Done so far
Step 1 (bgkept agrees with stills on 7 existing clips: `strips/existing/`), the relayer's ends read and measured
(`strips/relayer/`, `strips/READS.txt`, `bgkept.jsonl`), the fuse proof (`/home/smarton/fasth3/data/t1109/fuse025.json`),
the CPU dry run of the load hooks at 0.10 (fuse 79 s, read+fuse+convert 83 s at 4 threads), the driver's collect check.
Ledger: blx04 changes #6875 (data folder) and #6876 (result folder), both end 2026-12-15.

## Rules that bind every wake
600 s preemptable only, never 1200; device only through the blx04 broker (the chain does); no LTX clip; nothing
in serving changes; no push, no PR (`no_push`); chat-run, chat-int, /home/sulphur, the served tree read only; CPU
work through `harness/bin/fasth3-cpu` (one at a time: a second call waits); data folder at most 12 G; commit
changed t1109 files with `harness/bin/tp-commit "tt-project: t1109 <what>" <paths>`; times in PST; `ttp notify` is
sent at run end, `ttp note` is live; result.json `message` is the chat answer.

## Run 4050 (17:17-17:30 PST 12-01): the 16:55 and 17:10 PST updates (queue 0.15 and 0.05 now)
- Tried at 17:19 and 17:20 PST with `presubmit1109.sh <sha> s015 s005` (new file; same spec, job script and submit
  script as the chain; on a submit it writes `<label>.1 job <id>` into the label's chain state so the chain adopts
  it). Both refused, exit 75, by the shared queue check `harness/bin/fasth3-blx04-locked-run`:
  `a t1109 job is already running or queued on blx04` (one job of a task runs or waits; a third waiting FastH3 job
  is refused too). Not edited, not bypassed (the update's own rule); note sent. The chain is unchanged: it submits
  s015 the minute job 016 has ended, s005 after s015, s025 after s005.
- If a later update says the shared rule now lets more of our jobs wait: `bash tt-project/t1109/presubmit1109.sh
  2c54fa19e0ee180289df918657bcdc39161b0286 s015 s005` again (it skips a label whose chain state exists).
- Tickets ahead of s015 in `state/fasth3-blx04-waiting.json` at 17:19 PST: task #1112 attn (since 16:49 PST) and
  task #1110 turbo (since 17:13 PST). So s015 runs behind job 017 (#1108) and those two.
- s025 gate (16:55 PST update, point 2: after #1112's first job is in the queue or has run, or 30 min after s005
  ended): the chain submits s025 when s005 has ended; #1112's ticket is ahead of s015, so its first job will have
  run by then. At the s005 wake check it in `tt-device-mcp status` / #1112's notes and say so.
- Job 016 (s010): place 1 at 17:21 PST behind Quad's running job 015 (25 min preemptable, started about 17:18 PST).

## Run 4052 (17:37-17:55 PST 12-01): strength 0.10 read and scored; the 17:39 PST update (submits retry by themselves)
- s010 (blx04 job 016, exit 0, 277.8 s of 600: load 195 s, clips 45.6 s and 16.7 s): fuse proof ok (`fused.handed`
  = the CPU expectation, 202 targets, `cache_written` false, `H3_SOL_ATTN` 0, `pattern_ran` dddddddd). Reads in
  `strips/READS.txt` (written before the measure), then bgkept: seed 42 KEPT, kept_50 0.68 / kept_100 0.62 /
  kept_min 0.56 (the Turbo clip almost still for still, not Mystic's look); seed 44 REPAINTED, 0.37 / 0.26 / 0.25
  (from the middle the sign fades and a pegboard / plant-shelf shop replaces the wall; background Mystic-like,
  characters Turbo-plain). Stills and bgkept agree. Note, notify (normal) and o379 progress sent. `read-s010.done` set.
  So 0.10 does not keep the background on both seeds.
- s015: its chain got job 032 in by itself at 17:42 PST (place 3 behind jobs 030 Quad and 031 of task #1110).
- `run1109.sh` (renamed over, 17:44 PST, before job 032 starts): the fused labels (s0NN) now carry optional clips
  `f8-d-s43,f4-d-s42,f4-d-s44` (the third seed and two 4-forward cells of `sweep-rest`), rendered only while the
  job's time allows. Not f4-d-s43: five clips' lossless frames (0.38 G each) keep the data folder under 10 G beside
  `jit` (7.1 G). At the wake EVERY exported clip of the label needs its stills read in READS.txt before
  `read1109.sh bgkept <label>` runs (it measures all `clips/<label>-*.mp4`); seed 43 has no relayer end, its sheet
  has one row (plus this box's 0.25 once s025 is exported). The per-strength notify still leads with seeds 42 and
  44 at 8 forwards; seed 43 and the 4-forward cells go beside, named as such.
- The 17:39 PST update: `preretry1109.sh <sha> s015 s005 s025`, detached as `preretry1109` (pid 3060044; log and rc
  in `tt-project/state/runs/4052/preretry1109.{log,rc}`), tries `presubmit1109.sh` once a minute until 18:47 PST
  for s005, then s025 (its gate is met: job 029 of task #1112 started 17:42 PST). A label is tried only while it
  has no chain state and the label before it has its job queued or running for under 150 s (so the sweep cannot
  start that label's chain during a try: no job twice); later it is left to its chain. On a submit the id goes in
  `chain1109-<label>.state` as `<label>.1 job <id>` (the chain adopts it) and a `ttp note` names the job, time and
  place. First try 17:48 PST: refused, exit 75, `a t1109 job is already running or queued on blx04` (the gate is
  not widened yet). After 60 minutes it ends with a note; every label is then left to its chain as before.
- At the next wake: `cat tt-project/state/runs/4052/preretry1109.log | tail`, `cat chain1109-s0*.state`, and
  `tt-device-mcp status`: note each job id, its place in line and the PST time (the update's point 3).
- Job count: 2 of 10 used or queued (016, 032); s005 and s025 make 4.

## Run 4059 (18:25 PST 12-01 on): 0.15 and 0.05 read; the 17:55 and 18:05 PST updates (finish the six, add the strength-0 control)
- Jobs (update point 3): 032 (s015) in at 17:42 PST, ran 18:19-18:23 PST, exit 0, 5 clips; 033 (s005) in at 17:50 PST
  at place 3, ran 18:23-18:27 PST, exit 0, 5 clips; 035 (s025 + step 0) in at 17:51 PST at place 5, ran 18:30-18:34 PST;
  042 (s000, the 18:05 PST control) in at 18:28 PST at place 4 (behind 035, 036 of task #1108, 038 Quad's).
  Job count: 5 of 10 used or queued (016, 032, 033, 035, 042).
- Fuse proof ok for 0.15 and 0.05 (`fused.handed` = the CPU expectation, 202 targets, cache off, `H3_SOL_ATTN` 0,
  `pattern_ran` dddddddd / dddd). Same start noise per seed in every label (`noise_sha256`).
- Reads (READS.txt, written before the measure) and bgkept (kept_50 / kept_100 / kept_min):
  0.15: s42 REPAINTED 0.49 / 0.38 / 0.38; s44 REPAINTED 0.22 / 0.21 / 0.21; looks like Mystic (the 0.25 end's
  plant-shelf background). Beside: s43 KEPT 0.66 / 0.57 / 0.57; 4 fwd s42 REPAINTED 0.48 / 0.44 / 0.32, s44 REPAINTED
  0.24 / 0.18 / 0.18.
  0.05: s42 KEPT 0.67 / 0.60 / 0.55 (Turbo's picture); s44 REPAINTED by stills (sign gone at 50%, a pale wall of
  small pots), measure 0.48 / 0.44 / 0.43 = kept, near the line: DISPUTED, the stills decide (RULE 4). Beside: s43
  KEPT 0.67 / 0.56 / 0.56; 4 fwd s42 REPAINTED 0.62 / 0.31 / 0.31 (8 forwards kept it); 4 fwd s44 REPAINTED by
  stills, measure 0.61 / 0.47 / 0.46: DISPUTED.
  Kept-strength line: by stills 0.05 and 0.10 keep seed 42 and repaint seed 44, 0.15 repaints both. No strength
  keeps both seeds, and none that keeps a seed still looks like Mystic. (The coordinator already ruled a lower
  strength is not a fix candidate, 17:55 PST.)
  Why the measure can miss a repaint: bgkept correlates the top 45% band of frame 0 with later frames; the price
  tag, posters and ears in that band stay, so a swapped wall can still score 0.43-0.46.
- Notify (normal) and note sent for each of 0.15 and 0.05; o379 progress recorded 18:33 PST.
- 17:55 PST update: seed 43 and the 4-forward cells (`sweep-rest`) get no job of their own (reason for the hand-off:
  box time goes to the layer test and the controls). The three that had already ridden along in jobs 032 and 033
  (`f8-d-s43`, `f4-d-s42`, `f4-d-s44`) are reported beside; `run1109.sh` (renamed over, 18:27 PST) gives s025 and
  s000 the same three as optional clips (their same-box ends, about 40 s of job time), `f4-d-s43` dropped.
- 18:05 PST update: label `s000` = the Turbo file as it is through our driver (weights from our own `dit_cache`),
  clips `s000-f8-d-s42`, `-s44` (+ the three optional). `presubmit1109.sh <sha> s000` put job 042 in line at
  18:28 PST; chain `sweep1109b` (detached by run 4059: `tt-project/state/runs/4059/sweep1109b.{log,rc}`) adopted it.
  At its wake: report like a strength, and one line on whether our driver's Turbo clip is the same picture as the
  served Turbo clip of that seed (stills at 0% and 50%; the served clips' strips are `strips/relayer/turbo8-*`).
- `probe1109.sh` (renamed over): covers s010 s015 s005 s025 s000; a label whose chain failed must be marked read
  (`touch /home/smarton/fasth3/data/t1109/out/read-<label>.done`) after it is looked at, or the probe keeps passing.

## Run 4059, later (18:34-19:10 PST 12-01): 0.25 end, strength 0, the served seed-43 ends, the adapters in line, the table
- Same-box 0.25 end (job 035, read and reported, notify queued): seed 42 REPAINTED 0.45 / 0.39 / 0.39, seed 44 REPAINTED
  0.26 / 0.20 / 0.20 (the served API's clips: kept_min 0.38 / 0.25); seed 43 KEPT by stills, measure 0.57 / 0.26 / 0.26
  = DISPUTED (a camera tilt); 4 forwards repaint both seeds (kept_min 0.28 / 0.14). Not the same clip as any cell of
  task #1110's control job 008 (that job has no 10 s 1344x768 cell). The case-1 clip: `clips/dddd-1344-c1-s42.mp4`,
  `strips/dddd-1344-c1-s42.jpg` (Mystic 0.25, start + last frame, 4 forwards all dense, seed 42).
- Strength 0 (job 042, read and reported, notify queued): Turbo through our driver keeps every clip (kept_min 0.59 /
  0.85 seeds 42 / 44; seed 43 0.58; 4 forwards 0.55 / 0.86) and is the same picture as the served Turbo clip at the 0%
  and 50% stills. So the driver adds no repaint; it comes with the Mystic weights.
- Found late (19:02 PST): `/home/smarton/chat-run/drift2/` holds the relayer's served seed-43 clips (there since
  15:19 PST). Strips in `strips/relayer/`, sheet `strips/relayer/ends-s43.jpg`, reads written first, then measured:
  served Turbo KEPT 0.73 / 0.56 / 0.56, served Mystic 0.25 KEPT 0.67 / 0.59 / 0.59. So at 0.25 the repaint is on 2 of
  3 seeds (42, 44) on both boxes. READS.txt lines that say 'no ends of seed 43 on hand' are dated history.
- Adapters (the 17:55 PST update: cells hyperflow-ltxrt, lightx2v-ltxrt). Labels `hf` and `lx` in `run1109.sh` and
  `drive_t1109.py` (commit f1d2e78f0817): `MiniMaxH3TurboPipeline` as the tree runs it, nothing set but
  `MINIMAX_H3_LOWRES_STEPS=0`. hf = HyperFlow 8 forwards (shifts 12 / 3), plan `f8-t-s42,-s44,-s43`; lx = LightX2V 4
  forwards (shifts 6 / 3), plan `f4-t-s42,-s44,-s43` + optional all-dense `f4-d-s42,-s44` (`H3_SOL_DENSE_JOB=1`).
  Expected from the tree's defaults (to be confirmed from the job log, not assumed): hf all dense at 10 s (over its 6 s
  Sol length); lx `dsss` with ring attention matmuls at LoFi; lx's first LoFi clip runs untraced (no warm-up).
  Device weights come from caches only, read only (`dit_cache/minimax-h3/` holds symlinks: hf to the served cache leaf,
  whose `cache_dict.json` is 0 bytes; lx to task #772's). The driver's guard stops at once on a cache miss: nothing is
  converted (a conversion takes 280-446 s, it cannot fit 600 s), nothing is written to `/home/sulphur/tt_dit_cache`.
- Chain `sweep1109c` (detached by run 4059: `tt-project/state/runs/4059/sweep1109c.{log,rc}`, labels hf lx): job 047
  (hf) in at 18:59 PST at place 3 (behind 044 Quad's, 045 of task #1108, 046 of task #1112); still place 3 at
  19:06 PST. lx is submitted by the chain when hf ends (the shared queue check: one job of a task at a time).
  Job count: 6 of 10 used or queued (016, 032, 033, 035, 042, 047); lx makes 7.
- `table1109.py` + `table-head.txt` + `read1109.sh final`: `sheet-s42.jpg` (every arm of seed 42) and `TABLE.txt`
  (35 rows at 19:06 PST: 22 NEW, 13 existing; 3 disputed; start noise the same per seed). TABLE.txt says
  `STATE: NOT FINAL` until hf and lx are in. `read1109.sh sheets hf|lx` puts this box's Turbo row beside the clip.
- At the wake (probe passes when a label's exports are over or its chain failed), per label:
  1. `cat tt-project/t1109/chain1109-<L>.results`; `/home/smarton/fasth3/data/t1109/out/<L>/setup.jsonl` (adapter
     digest, `adapter_cache` all "read", shifts) and each `<name>.json` (`pattern_ran`, `attention`,
     `ring_matmul_lofi`). A failed job: quote its last 20 log lines and first error line before naming a cause, then
     `touch /home/smarton/fasth3/data/t1109/out/read-<L>.done`.
  2. `bash tt-project/t1109/read1109.sh sheets <L>`; look at `strips/sheets/<L>-*.jpg`; write one line a clip in
     `strips/READS.txt` (`<clip>: KEPT|REPAINTED|PARTLY | what the stills show | does it look like Mystic`); only then
     `bash tt-project/t1109/read1109.sh bgkept <L>`.
  3. One `ttp notify --severity normal` a label, like a strength (kept_50 / kept_100 / kept_min a seed, the stills
     verdict, the attention mode from the log, for lx the pattern and LoFi, the strip paths, 'a look by an AI on stills').
  4. When both are read: edit `table-head.txt` (STATE line to FINAL, answer point 6, like-for-like: an adapter row
     also differs in the pipeline, its shifts and, for lx, sparse steps and LoFi), `bash tt-project/t1109/read1109.sh
     final`, check TABLE.txt, `ttp obligation receipt o379`, remove `/home/smarton/fasth3/data/t1109/jit` (7.1 G of
     compile cache) and `tmp/`, hand off done. Not done and to be named so: cell sweep-rest ('box time goes to the
     layer test and the controls'), the Sol rows.

### The wait probe (19:10 PST 12-01)
`probe1109.sh` (the `retry_when`) changed twice by rename: (a) it wakes the task when the driver `sweep1109c` is gone with
labels open (`ttp detach --check tt-project/state/runs/4059/sweep1109c`: 1 = running), since no marker file would ever
come after a kill or reboot; (b) hf waits for lx at most 45 minutes after `out/post-hf.done`, so the two adapters are read
in one wake. Job 047 (hf) at 19:10 PST: place 3 in blx04's queue, behind 045 (task #1108) and 046 (task #1112); the broker
was running its own fabric check. lx is submitted by the chain when hf's job has ended (sweep1109.sh goes on after a
failed label unless its safety stop file exists).

## Run 4070 (19:15 PST 12-01): the 19:00 PST update, Turbo's own repaint rate (cell turbo-base-rate)
- The order: one more job, plain Turbo (the served v1t file), ex4 start frame only, 10 s 1344x768, 8 forwards Euler all
  dense, crf 17, seeds 45 upward, as many as fit one 600 s job (aim 6 or more). Why: the fp32 reference task's device
  control found plain Turbo repainting on seed 44 at 8 s 1344x768 and at small sizes, so 3 kept seeds are not enough
  before a Turbo-like Mystic file is called a fix. Between 0.40 and 0.50 on the measure the stills decide.
- Label `s000r` in `run1109.sh` (same setup as s000: `H3_TRANSFORMER_FILE` the Turbo file, `H3_SOL_ATTN=0`, the device
  weight cache of job 042): plan seeds 45-50, optional 51-54 (ten clips' lossless frames 3.8 G + the folder's 7.4 G
  stays under 12 G; job 042: load 63 s, first clip 36 s, then 17 s a clip, so ten fit). `run1109.sh` was changed by
  rename; its `check` output for hf, lx and s000 is the same before and after. `drive_t1109.py` is unchanged.
- Queue at 19:24 PST: 047 (hf) running; 049 (task #1108); 050 (lx, put in by `presubmit1109.sh`, adopted by
  `sweep1109c`'s chain); 051 (s000r, chain `sweep1109d`, detached by run 4070:
  `tt-project/state/runs/4070/sweep1109d.{log,rc}`). Job count: 8 used or queued (016, 032, 033, 035, 042, 047, 050,
  051); the limit is 9 jobs and 2 retries (raised by 1 at 19:00 PST); the chain's own cap over all labels is 10.
  The first/last-frame-with-reference task also uses the box: its jobs are never touched.
- `probe1109.sh`: label s000r added; hf, lx and s000r are read in ONE wake (a label waits for the later ones at most
  45 min after its exports); each driver (4059/sweep1109c for hf lx, 4070/sweep1109d for s000r) is checked only while
  a label of its own is open.
- `table1109.py`: label s000r (arm "Turbo's rate"), and a CHECKS line "Turbo's own rate ... N of M seeds REPAINTED"
  over the Turbo file's 8-forward rows on this box (s000 and s000r). `read1109.sh sheets s000r`: three clips a sheet
  (`strips/sheets/s000r-<k>.jpg`; seeds 45 upward have no served ends) and `sheet-turbo-rate.jpg` with every clip.
- At the wake, after hf and lx (steps 1-3 above), s000r:
  1. `cat tt-project/t1109/chain1109-s000r.results`; each `/home/smarton/fasth3/data/t1109/out/s000r/<name>.json`
     (`pattern_ran` dddddddd, weights the Turbo file). A failed job: last 20 log lines and first error line first.
  2. `bash tt-project/t1109/read1109.sh sheets s000r`; look at `strips/sheets/s000r-*.jpg`; one line a clip in
     `strips/READS.txt` by RULE.txt; only then `bash tt-project/t1109/read1109.sh bgkept s000r`.
  3. `ttp notify --severity normal`: kept_50 / kept_100 / kept_min a seed, the stills read, how many of N repaint
     (with the 3 earlier seeds: of N+3), the strip paths, 'a look by an AI on stills'; a seed between 0.40 and 0.50:
     the stills decide, say so.
  4. Then step 4 above (table-head.txt: STATE to FINAL, point 2 gets the rate over all Turbo seeds, point 6 the
     adapters; `read1109.sh final`; receipt; remove `jit` and `tmp/`; hand off done with cells hyperflow-ltxrt,
     lightx2v-ltxrt, turbo-base-rate, strips, table).

## Run 4073 (19:43 PST 12-01): the three last labels read; the task is finished

- Jobs 047 (hf), 050 (lx) and 051 (s000r) ended rc 0 with every planned clip kept (3 + 5 + 10). No further device job.
  Job count: 8 used (016, 032, 033, 035, 042, 047, 050, 051) of 9; no retry used; never 1200.
- Stills first (READS.txt, three dated groups written before the measure), then bgkept: stills and measure agree on
  all 18 clips.
  - HyperFlow, 8 forwards (the tree's default ran dddddddd): KEPT 3 of 3, kept_min 0.85 / 0.83 / 0.85 (seeds 42 / 43 / 44).
  - LightX2V, 4 forwards: tree default (dsss, LoFi) KEPT 3 of 3, kept_min 0.62 / 0.83 / 0.83; dense by request (dddd)
    KEPT 2 of 2, 0.61 / 0.83 (seeds 42, 44). Sparse against dense: the same background, kept_min within 0.01.
  - Plain Turbo, seeds 45-54, 8 forwards all dense: REPAINTED on 51, 53, 54 (kept_min 0.21 / 0.20 / 0.20), KEPT on the
    other 7 (0.50 to 0.84; seed 45 at 0.50, the stills decide: kept). Turbo's rate over all its seeds: 3 of 13.
- What this changes in the answer: it is not 'the model' by RULE 5. Plain Turbo repaints too; on seeds 42-44 Turbo
  repaints 0 of 3 and Mystic 0.25 2 of 3, so Mystic makes it more frequent and does not create it. Mystic was not
  rendered on seeds 45-54 (not ordered). The adapters keep seeds 42-44, as plain Turbo does on those seeds.
- `table-head.txt`: STATE FINAL, points 2, 3, 6 and 7, the adapters' settings line, like-for-like, NOT RUN, the
  background line. `read1109.sh final`: TABLE.txt 53 rows (40 NEW, 13 existing), 3 disputed (as before), start noise
  the same per seed over all 40 NEW clips; sheet-s42.jpg has 14 rows (hf, lx-d and lx-t included), checked by eye.
- Three `ttp notify --severity normal` lines sent (hf, lx, s000r). Receipt recorded on o379.
- Removed: `/home/smarton/fasth3/data/t1109/jit` and the contents of `tmp/`. The data folder is 0.36 G, the result
  folder 0.19 G; both stay until 2026-12-15 (blx04 changes #6875 and #6876).
- Nothing is left to do in this task. Not run, by order: cell sweep-rest ("box time goes to the layer test and the
  controls"), the Sol rows for Turbo and Mystic, Mystic on seeds 45-54.
- A lead found while writing the answer, NOT tested (point 8 of the table head): the ex4 prompt's last sentence asks
  for "the lush potted green plants on the metal shelving in the softly blurred background". The start frame shows
  a plain wall and the sign behind the characters; the repainted clips paint in potted plants on metal shelving.
  No task on record has rendered ex4 with that sentence changed (`ttp task FastH3 list --all`, by title). Not run
  here: no update ordered it and box time is ruled (17:55 PST update). Handed on as a follow-up: one job, plain
  Turbo, seeds 45-54, the clause cut (`cases.json` holds the prompt; `drive_t1109.py` reads the case from it), read
  against s000r's rows of the same seeds (3 of 10 repaint with the full prompt).
