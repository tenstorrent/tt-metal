# t1831 notes (LightX2V + reference sheet + start picture: 8-step arms e6, s7, v11, ep)

State at 20:47 PST 12-13 (run 7176):
- Rule: `RULE-8step.txt`, committed before any clip (3fa5634bacce). Never rewritten.
- DUE note sent (box yyz2-d35u02 through its broker, under the shared lock; tree b5fe2096ada7 on build 7521c0d87053).
- Box folder `/mnt/raid/smarton/fasth3-t1831` on yyz2-d35u02 (machine change #10186, ends in 3 days; undo: `ssh yyz2-d35u02 rm -rf /mnt/raid/smarton/fasth3-t1831`).
  - `tree-b5fe2096ada7/` (COMMIT checked), `models/` with both 8-step files fetched from Hugging Face lightx2v/Minimax-h3-Turbo (public, no token), size 1383677808 each, sha256 equal to HF metadata:
    v1.0 9bac880b1a5d7ac052171cf6cce769f0cceaaa42ffa51de4b8e41143a2bdd2d2, v1.1 46c64fc94509489f18dd1f545172e30c8df7d4cc50a30e96744409b4288c937d.
  - The lane `/mnt/raid/smarton/fasth3-d35u02` is read in place: build-7521c0d87053, venv, models/minimax-h3, cache; its READY / HOLD / NOT-USABLE and job.lock are honoured.
- Arm ep is runnable with no pipeline change: `H3_SOL_ATTN=1` on the 8-step file (preset None) gives `SolSchedule()`, the same values as the `lightx2v-ref` entry (policy.py at b5fe2096ada7, sol_schedule). Arms a and e ran dense (only 10eros-max is on by default).
- Arm a's and arm e's comparison frames on blx04 are half-size (`/home/smarton/fasth3/data/ref-cells-base/out/{twolevel-lx/a,carry-lx/e}/sNN/look-fNNN.jpg`); their raw frames sit on yyz2-d30u08, which is with Quad tonight.

Next step: write `drive1831.py`, `job1831.sh`, `send1831.sh` (from tt-project/t1818), copy inputs + `sharp-a.json` + scripts to the box, `ttp killscan`, then
`ttp detach chain1831 --idle-ok "waits on the yyz2-d35u02 broker" -- bash tt-project/t1831/send1831.sh chain` (e6, s7 always; v11, ep by the rule).
Then reads (`fasth3-cpu`), ROWS notes, PATHS note, the dated section in `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md`, result.json.
Results folder: `/home/smarton/fasth3/data/ref-8step-arms/`.

## State 21:02 PST 12-13 (run 7176, 5 compactions)
- Box side ready on yyz2-d35u02 (Q=/mnt/raid/smarton/fasth3-t1831, ledger change #10186): both adapters (sha256 ok),
  tree b5fe2096ada7 Python, inputs equal to blx04's, sharp-a.json, own cache dir `$Q/cache/dit` (six links to the
  lane's shared parts; our transformer entries are built into it), job.env (TT_METAL_HOME = lane build 7521c0d87053).
- Broker facts (probe job 015, opened nothing): env file works, mask unset inside a job, 32 chips, cwd from -w.
  The broker reaps a job that is silent 300 s -> job1831.sh prints a line every 20 s. `--preemptable -t 600`.
- The device-weight cache keeps a build only whole (staging dir `.name.staging-*`, renamed at the end): a build must
  finish inside one job (363 s on yyz2-d30u08). A cut build leaves nothing: no second identical send; say so.
- Entry names: `..._resident_adaln_<adapter stem>_<digest12>_x1.0` / `_x0.7`. 141G free at the start; floor 40 GB
  (send1831.sh `room` keeps 42 GB and removes only our own entries: x0.7 first, then v1.1, then v1.0 x1.0).
- ep is runnable with no pipeline change: H3_SOL_ATTN=1 on the 8-step file gives the lightx2v-ref schedule values.
- Scripts: drive1831.py (driver), job1831.sh (box, inside the broker job; state in $Q/jobs/job-<tag>.rc: 0 done,
  7 send again, 75 not free, 3 file, 4 chips, 6 failed), setup1831.sh (box folder, idempotent), send1831.sh (chain).
- Chain: `ttp detach chain1831 --idle-ok "waits on the yyz2-d35u02 broker" -- bash tt-project/t1831/send1831.sh chain`
  e6, s7 always; v11 then ep only while no arm kept the level 3 of 3 by the numbers. Single arms: `chain v11`.
  Its files: /home/smarton/fasth3/data/ref-8step-arms/{jobs,out}; state-jobs.txt, state-arms.txt here.
- Next: read the clips (read script from tt-project/t1818/read1818.py: level rows, sharpness vs arm a, look sheets
  with arm a and arm e, held), the look read on full-size frames, ROWS notes, PATHS note, the dated section in
  /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md, result.json. Hand off by about 22:00 PST.
