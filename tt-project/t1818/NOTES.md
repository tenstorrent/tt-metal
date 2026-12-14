# t1818 notes (LightX2V + reference sheet + start picture: does a candidate that needs no code carry the level?)

All times PST (2026-12-13). Run 7144 started 18:47.

## State (19:13 PST 12-13, run 7144, at the waiting hand-off)
- Rule: RULE-carry.txt, commit 4df567f50f9f at 18:53 PST, before any clip (its text says "about 19:05 PST": the commit
  time is the record; the file is not rewritten).
- The 8-step file is on yyz2-d30u08, sha256 equal on both ends (COPY-OK 9bac880b... in
  tt-project/state/runs/7144/copy1818.log, 19:08 PST; two route cuts, `ttp copy` resumed by itself). Machine change
  #10155 (the file, $T/t1818, $T/jobs/job-t1818-*, the two weight caches; undo rm; expires 3d).
- Kit: drive1818.py, job1818.sh, send1818.sh, run1818.sh, read1818.py (dry run on arm (a)'s rows passes), first1818.sh.
- Device part: the chain runs detached as run1818b (run 7144): log tt-project/state/runs/7144/run1818b.log, rc
  tt-project/state/runs/7144/run1818b.rc. At 19:11 PST it waits at the box lock, 2 FastH3 jobs ahead (the holder was
  task 1815). Its first launch (run1818, 19:05 PST) was stopped by me at 19:11 PST: its lock wait gave up after 900 s
  and would have lost its place; the lock wait now reaches to 20:30 PST. No job of ours had run before that.
  Exit codes of run1818b: 0 both arms' jobs ended with 0; 9 an arm was not sent in time (HELD note); 5 a job did not
  end with 0; 75 / 6 no job ran.
- FIRST notes: the chain's own FIRST text named a wrong figure for arm (a) (91.8 to 95.1; by the rule's measure arm
  (a)'s middles are s42 67.5, s43 83.2, s44 78.7: out/twolevel-lx/read/rows.md). Its notes are held back by
  FIRST-<arm>.noted; first1818.sh (detached as first1818b, rc tt-project/state/runs/7144/first1818b.rc) posts each
  arm's FIRST note once that arm's job is over, and writes FIRST-<arm>.posted.
- DUE note posted at 19:13 PST: rows about 20:45 PST.
- Job logs /home/smarton/fasth3/data/ref-cells-base/jobs/t1818-<arm>-<n>.{log,res}; rows and look frames come back to
  /home/smarton/fasth3/data/ref-cells-base/out/carry-lx/ (<arm>/results.jsonl, <arm>/sNN/look-fNNN.jpg, setup.jsonl,
  sharp-a.json, st-<arm>/done|failed|error.txt).

## Decisions
- One arm per device job, not "one job, two model loads": each arm builds its device weights first (a new adapter file
  for arm e, a new strength for arm w: no cache of either on the box), and two such loads do not fit one 570 s body.
  Each job at most 540 s. The lock is released between the two.
- Arm w is sent first (it needs no new file), arm e once the 8-step file is whole on the box.
- Shifts of arm e: 12 / 3, passed explicitly. The authors state no settings for the ref2v 8-step v1.0 file (HF card
  lightx2v/Minimax-h3-Turbo; ModelTC/Minimax-H3-Turbo README). Nearby: ref2v 4-step config 12 / 3, strength 1.0;
  fl2v 8-step v1.0 768p "8 NFE, video shift 6, audio shift 3"; LightX2V's 8-step configs use 12 / 3.
- Arm e has no sparse-attention preset in the tree (LIGHTX2V_SOL_PRESETS holds only the two 4-step files): it runs the
  default schedule; setup.jsonl records `sol_preset`.
- Strength 0.7 (arm w) scales only the LoRA deltas; the file's dense adds go in at full ("Dense edits follow the LoRA
  delta ... and ignore lora_strength", pipeline_minimax_h3_turbo.py). The load line `turbo adapter ... merged N
  targets, strength 0.7; D dense adds` gives the counts.
- The box lock is taken in arrival order: the sender joins the line (several FastH3 tasks share the box until 20:40).
- A ref2v 8-step v1.1 768p file exists upstream (newer than the v1.0 the spec names): not an arm here; follow-up if
  arm e misses.


## Next (the wake, once run1818b.rc exists)
1. `cat tt-project/state/runs/7144/run1818b.rc; tail -n 12 tt-project/state/runs/7144/run1818b.log | cut -c1-300`.
   rc 9: the arm with no st-<arm>/done goes to blx04 through its broker per the spec (copy
   harness/templates/blx04-submit.sh, `blx04 reason:` line, device-lint.sh first, at most 600 s). rc 5 or 6: quote the
   job log's last 20 lines and its first error line before naming a cause.
2. Check out/carry-lx/setup.jsonl per arm: adapter_sha (e: 9bac880b1a5d...), shifts [12.0, 3.0], forwards 8 / 4,
   sol_preset (e: none: a stated difference), and the `turbo adapter ... merged N targets, strength ...` line in
   jobs/t1818-<arm>-<n>.log (arm w: how many dense adds stay at full strength).
3. Look at out/carry-lx/<arm>/sNN/look-f*.jpg (frames 8, 24, 60, 120, 180, 235) for the sheet's ginger cat; write
   tt-project/t1818/held.json: {"e": {"42": [true, "why"], ...}, "w": {...}}.
4. `D=/home/smarton/fasth3/data/ref-cells-base; tt-project/harness/bin/fasth3-cpu
   /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1818/read1818.py $D/out/carry-lx
   $D/out/twolevel-lx/a $D/in-novel` -> read/rows.md, rows.json, carry-lx-grid.jpg. Noise hashes must equal arm (a)'s.
5. Dated section in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md beside task 1810's (adapt
   t1810/apply_section.py and SECTION-cells-base.md), head line 'luma lines are read on raw clips; the serving host
   corrects them for users', fix line updated. If an arm carries: what serving would take, from records only.
6. Notes ROWS and PATHS; tp-commit every t1818 file (the *.noted and *.posted markers too); `tp-commit --check`;
   result.json with cells s42-e ... s44-w, `no_push`, the standing lines (no VBench: the rule is the read; sources;
   model card), the one-arm-per-job deviation, arm (e)'s missing sparse preset, strength scales only the LoRA deltas,
   the v1.1 8-step file upstream, machine change #10155.

## Run 7163 (12-13, 19:46 to about 20:05 PST): read, table, notes: done
- Jobs: t1818-w-1 19:16-19:24 PST rc 0 (453 s); t1818-e-1 19:33-19:39 PST rc 7, the job's own planned stop (cold build
  of the 8-step file's device weights; no error line; the wake's "run1818b rc=5" is this stop); t1818-e-2 19:41-19:43
  PST rc 0 (143 s, warm). Box-hours recorded by send1818.sh.
- Result by RULE-carry.txt: arm e carried 3 of 3, held 3 of 3, soft 0 of 3 (middles 120.3 / 119.8 / 122.3 against
  128.5; arm a 67.5 / 83.2 / 78.7); arm w carried 1 of 3 (118.8 / 94.2 / 94.6), held 3 of 3, soft 0 of 3.
- Look (held.json, scratch/side1818.py): arm e has doubled objects on 3 of 3 seeds and reference-sheet panels pasted
  into the frame on seed 44: keeps the level, not ready to serve. Arm w clean. Added read (scratch/half1818.py): w s43
  really dims; w s44's low middle is the hedgehog's dark back (content).
- Table: section 'Added 2026-12-13 19:55 PST (task #1818)' and the fix-line update applied to
  /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md by apply_section.py (copy from before:
  /home/smarton/fasth3/data/ref-cells-base/out/carry-lx/read/CELLS-base.before-t1818.md). Sheets in cells-base/:
  carry-lx-grid.jpg, carry-lx-side-s42/43/44.jpg.
- Notes ROWS and PATHS posted. Machine change #10155 on yyz2-d30u08 stays open (expires in 3 days).
- Side-by-side clips a | e | w: scratch/pair1818.sh queued detached at the box's CPU lock (run 7163, t1818-pair.log);
  it starts only until 20:28 PST and copies cells-base/carry-lx-s<seed>.mp4 itself. Not there = it got no turn.
- Next: nothing in this task. Proposed follow-up: arm e's artifacts (video shift 6 / 3, the v1.1 8-step file, the
  'lightx2v-ref' preset forced), look line for doubled objects and sheet panels in the rule before any clip.
