# t777 notes (continues #764: Sol on 10Eros, o93 milestone `gap`)

State at the 21:50 PST 11-26 hand-off (run 2962):
- Done: all 6 s and 10 s rows are in tt-project/t764/NOTES.md (after-158 = job 690, commit f9304e10e4de); the o93
  `gap` receipt is recorded; sulphur has the 6 s rows (note 4af1562a0337e4eb).
- Not done: the tau sweep. No sweep job has run. chain764b died at start in run 2940 (rc 2: an unused `ls` under
  `set -eo pipefail`; fixed in f9304e10e4de). My relaunch was refused by tt-project/t764/blx04-submit.sh:
  "TTP_NO_DEVICE=1: this task holds no device". Task #777 has no `resource:blx04` label (#764 and #767 have it).
  Filed `missing-entry: task #777 resources | blx04 | order #971` at 21:39 PST. I did not override the flag.
- Nothing of mine is running: the refused driver was stopped by its process group; chain764b.done was removed.
- Script: `/home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t777/analyze.py rows|sweep|prepass`
  (system python3 has no numpy) reads /home/smarton/fasth3/data/t764/.

Next, in a run where `echo $TTP_NO_DEVICE` prints 0 (the task holds blx04):
1. `ttp occupancy blx04 --step test` and `tt-project/harness/bin/fasth3-box-health blx04`; then
   `rm -f tt-project/t764/chain764b.done && ttp detach chain764b --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/tt-metal/tt-project/t764/chain764b.sh`
   (3 jobs: sweep 243-A, 243-B, 158-A; limit 600 s each; about 35-45 min with the 240 s waits). Hand off `waiting`
   on `ttp detach --check <run dir>/chain764b.rc`, wake at standard tier.
2. When tt-project/t764/chain764b.results has its 3 rows: `analyze.py sweep` -> "Tau sweep split" section in
   t764/NOTES.md: fixed cost, cost per kept block, tau -100 against dense, pre-pass share, at 243 and 158 frames;
   name it for #767 (kernel work stays there). An arm skipped for the deadline: rerun only that unit (CHAIN_MODES).
3. `ttp obligation progress o93 "<sweep job ids + split>"`.
4. `ttp note --reply 9c650ac6ee841eb1` to sulphur: per-tau numbers, under 4,000 chars, ends [Authored by AI].
5. tp-commit both NOTES.md; result.json `message` carries the full table and the split. Push nothing, open no PR.

State at the 23:06 PST 11-26 hand-off (run 2983):
- `TTP_NO_DEVICE=0`, `ttp occupancy blx04 --step test` free (no live stream), fasth3-box-health passes.
- chain764b relaunched unchanged at 23:03 PST with `ttp detach chain764b --idle-ok ... -- env CHAIN_SUBMIT_WAIT=120
  CHAIN_SUBMIT_TRIES=100 bash tt-project/t764/chain764b.sh` (pid 404040; log and .rc in
  tt-project/state/runs/2983/). The submit is retried every 120 s (chainlib default 300 s) because the broker refuses
  while another FastH3 job is running or queued (#772's s1 chain, job 716, had the box). First try refused for that.
- Wait: `test -e tt-project/t764/chain764b.done` (written by the driver's EXIT trap; 0 = all 3 units passed), or
  `ttp detach --check tt-project/state/runs/2983/chain764b.rc` if the driver died.
- /tmp/t764_note1.txt and /tmp/t764_note2.txt are already gone. t764/NOTES.md has the pre-pass section and a
  preliminary split; the sweep replaces the split (steps 2-5 above are what is left).


State at the 00:25 PST 11-27 hand-off (run 3012): done.
- chain764b ended 00:07 PST with 0: jobs 718 (243-A), 727 (243-B), 739 (158-A), each completed on its first run.
- The split is in tt-project/t764/NOTES.md, "Tau sweep split for #767 (kernel work) and #768 (token grouping)";
  `analyze.py sweep` prints it, with the estimated ms/step per tau.
- Sulphur has the per-tau numbers (reply to 9c650ac6ee841eb1); o93 progress recorded. Nothing pushed, no PR.
