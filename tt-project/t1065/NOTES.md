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
- State 19:35 PST 11-30: chain `chain1065` runs detached; its first job is blx04 broker job 787 (s10), queued behind
  FastH3 job 785 (t1066) and sulphur's job 786. The s4 job follows in the same chain. `chain1065.results` gets one
  line a job (PST); `chain1065.done` at the end. The chain posts each label's split note itself (`post1065.py`,
  marker `split-<label>.posted`, text `split-<label>.txt`). A job that failed: `chain1065.off-<label>`; read
  `out/<..>/batch/run.last.log` (last 20 lines, first error line), fix, relaunch the same detach command.
- The pass rule is written: `/home/smarton/fasth3/private/streaming/dense-steps/RULE.txt` (19:26 PST 11-30, before any
  clip was rendered; copy `RULE.txt` here). Never rewrite it.
- Next (step 4), from tt-project, `PY=/home/smarton/fasth3/tt-metal/python_env/bin/python`, each stage resumes:
  1. `harness/bin/fasth3-cpu $PY -I t1065/measure1065.py export` (lossless clips, /v1 copies to the page folder)
  2. `... stills`, look at `t1065/place/<len>-<clip>.png`, write `t1065/windows.json` (`{"10s-c4-s42": [x, y], ...}`, 96x96,
     fur / feathers / the face, placed on the control still BEFORE any measure), commit it
  3. `... measure` (about 2 min a 10 s clip), `... bgpairs` then
     `harness/bin/fasth3-cpu $PY -I t990/bgstab.py --pairs <DEST>/bg-pairs.txt --out <DEST>/bg-rows.jsonl`
  4. `... vblist` then `ttp detach vb1065 --idle-ok "waits on exabox Slurm jobs" -- tt-project/harness/bin/fasth3-score --list <DEST>/vb-list.txt`
  5. `... pairs`, `... sheets`; look at the sheets; write `t1065/look.json` (`{"dense2-10s": {"holds": true, "text": "..."}}`)
  6. `... page` (RESULT.txt, cells.json, index.html with the verdicts by RULE.txt); copy `split-*.txt` beside them.
  Then the final `result:` note, result.json (`message` = the chat answer, both setting forms), `ttp obligation receipt o350`.
