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
