# t1065 notes (stream clip split, dense-steps arms)

- Step 1 (code reading) is posted as a `result:` note (18:5x PST 11-30). The coordinator's update of 19:01 PST: a
  parallel task builds the per-request switch (`H3_SOL_DENSE_STEPS_JOB`); this task only measures and gives both forms.
- Job files here: `drive_t1065.py` (driver), `run1065.sh <commit> <s10|s4> [check]`, `blx04-submit.sh`, `spec-s10.txt`,
  `spec-s4.txt`, `chain1065.sh` (launched as `ttp detach chain1065 --idle-ok ... -- chain1065.sh 9cf21b09f31b chain1065 2 s10 s4`),
  `wait1065.sh` (probe: exit 0 once `chain1065.done` exists), `cases.json` (the 4 clips and their start/last frames).
- Data: `/home/smarton/fasth3/data/t1065/out/9cf21b09f31b-<s10|s4>/` (results.jsonl = clips, events.jsonl = load and
  audio trace, `<arm>-<clip>.mp4` /v1 export, `frames/<tag>.yuv`, `audio/<tag>.npy`, `batch/run.log`).
- Arms d3 (ddds, control), d2 (ddss), d1 (dsss) as blocks in one process; clips c4-s42, c4-s43, c1-s42, ca-s6; in s10 one
  chain clip a block (`<arm>-chain2-c4-s42`: starts on the last decoded frame of `<arm>-c4-s42`, ends on the source's
  first frame, seed 142).
- Next: when a label is done, `post1065.py <commit12> <label> --post` posts the split note (the chain calls it); then
  RULE.txt (before any clip is opened), measures, pairs, index.html under /home/smarton/fasth3/private/streaming/dense-steps/.
