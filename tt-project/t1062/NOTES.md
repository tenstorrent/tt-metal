# Task 1062 notes: final state, 15:58 PST 2026-11-30

Done. Nothing is running (chain1062 ended 15:53 PST, exit 0; bg1062 ended 15:55 PST, exit 0).

Answer: no recipe difference removes the fine noise. Full text: `/home/smarton/fasth3/private/fine-noise/recipe-audit/RECIPE.txt`
(ANSWER.txt + TABLE.txt + RECIPE-table.txt of this folder).

- Device: blx04 job 743 only (15:42-15:48 PST, exit 0, 6 of 6 clips), 1 of 3 jobs, about 6 of 30 box-minutes.
  Driver `drive_t1062.py` under `run1062.sh`, chain `chain1062.sh 044720054576`; scorer `score1062.py`.
- Arms (lossless export, dense DDDDDDDD, exact, Euler, same start noise), fur F / A seeds 42, 43:
  ropefile 3.43 / 5.78, 2.99 / 5.37; hfsig 3.48 / 6.05, 2.93 / 5.48; control 3.29 / 5.82, 2.99 / 5.25;
  Chili 2.13 / 3.27, 2.00 / 3.03. Both arms class `same` by RULE.txt.
- Background (t990/bgstab.py, ratio_own): ropefile 0.97, 1.02; hfsig 0.88, 1.08.
- Not run: HyperFlow under 10Eros-Max's list (needs its own job; the swap did not move 10Eros-Max), an LCM arm
  (chat message 1953's row), a ComfyUI-native CPU run (sizing line in RECIPE.txt).
- Data kept until the ledger entry #6772 ends (12-14): `/home/smarton/fasth3/data/t1062/{out,exports,bg,comfy-src,
  tree-044720054576}`; raw frames in `out/044720054576-turbo-ra/frames/`, start noise in `.../noise/`.
  Deleted: `tmp/`, `dit_cache/` (a copy), `comfy-tree.txt`, `comfy-tree.err`.
- Notes sent: step 1/2 results (15:20 PST), size dependence (15:36), RoPE-by-formula (15:46), ropefile (15:51),
  hfsig (15:52), final answer (15:57); obligation o278 progress 15:28 and 15:53 PST.
