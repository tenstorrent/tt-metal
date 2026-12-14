# t1818 notes (LightX2V + reference sheet + start picture: does a candidate that needs no code carry the level?)

All times PST (2026-12-13). Run 7144 started 18:47.

## State (19:10)
- Rule: RULE-carry.txt, commit 4df567f50f9f at 18:53 PST, before any clip (its text says "about 19:05 PST": the commit
  time is the record; the file is not rewritten).
- Copy of the 8-step file to yyz2-d30u08: copy1818.sh, detached as copy1818 in run 7144 (log
  tt-project/state/runs/7144/copy1818.log, prints COPY-OK <sha> when both ends match). The route was cut twice
  (18:58, 19:02 PST); `ttp copy` resumed by itself each time. 914 of 1320 MB at 19:06.
- Driver drive1818.py (from task 1810's), box job job1818.sh, sender send1818.sh, run1818.sh: written.
- Device part: `ttp detach run1818 --idle-ok "waits on the box lock" -- bash tt-project/t1818/run1818.sh`.
  Job logs /home/smarton/fasth3/data/ref-cells-base/jobs/t1818-<arm>-<n>.{log,res}; rows and look frames come back to
  /home/smarton/fasth3/data/ref-cells-base/out/carry-lx/<arm>/ (results.jsonl, sNN/*.jpg), setup.jsonl, sharp-a.json.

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

## Next
1. When copy1818.log shows COPY-OK: `ttp machines change add yyz2-d30u08 ...` (file, t1818 folder, two weight caches;
   undo rm; --expires 3d).
2. When run1818 ends: read1818.py (from t1810/read1810.py) through fasth3-cpu; look at the frames for the cat; section
   in /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md; notes ROWS, PATHS; result.json.
3. If an arm is not sent by 20:40 PST (HELD note): blx04 through its broker per the spec.
