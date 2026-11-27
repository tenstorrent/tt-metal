# t777 notes (continues #764: Sol on 10Eros, o93 milestone `gap`)

State at the 21:27 PST 11-26 hand-off (run 2956):
- Done: 6 s before-tree rows (job 688) and the pre-pass over-3-ms finding are in tt-project/t764/NOTES.md (commit ac53084189d8).
  The "after" 6 s rows there still hold the placeholders AFTER158_JOB / AFTER158_DENSE / AFTER158_SOL.
- Running (not mine to restart unless dead): chain764 (run 2933, after-158 left) and chain764b (run 2940, sweep 243-A,
  243-B, 158-A). Probe: `ttp detach --check tt-project/state/runs/2933/chain764.rc tt-project/state/runs/2940/chain764b.rc`.
- Script: `python3 tt-project/t777/analyze.py rows|sweep|prepass` (python_env) reads /home/smarton/fasth3/data/t764/.

Next, once tt-project/t764/chain764b.done exists:
1. `analyze.py rows` -> fill the after-158 rows in t764/NOTES.md (job id from t764/chain764.results).
2. `analyze.py sweep` -> "Tau sweep split" section in t764/NOTES.md: fixed cost, cost per kept block, tau -100 against
   dense, at 243 and 158 frames; name it for #767 (kernel work stays there).
3. `ttp obligation receipt o93 "<evidence>" --milestone gap` (rows 6 s + 10 s, jobs 677 failed cold start, 684, 685, 688,
   the after-158 job and the sweep jobs, the cause).
4. `ttp note --reply 9c650ac6ee841eb1` to sulphur: 6 s and per-tau numbers, under 4,000 chars, ends [Authored by AI].
5. tp-commit NOTES.md; result.json `message` carries the full table and the split. Push nothing, open no PR.
If a driver died without its .done: `ttp occupancy blx04`, then relaunch unchanged
(`ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t764/<name>.sh`, CHAIN_MODES for missing cells).
