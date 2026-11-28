# Batch b903 (lead #903, members #908, #906): checkpoint

Times PST. Run dir of the first run: tt-project/state/runs/3295.

## #903 H3 VAE readback (batch branch, commit ecd1c0a41c0)
- Fix: `models/tt_dit/utils/yuv_d2h.py` `_read_planes(..., kept)`: the yuv readback reuses its host tensors
  (`ttnn.allocate_tensor_on_host` + `copy_device_to_host_tensor`) instead of `cpu()` per wave; H3 strip path opts in
  with `vae._host_planes`; `vae._host_planes = None` is the old path. CPU tests: 11 passed; the new test fails on the base.
- Device check: detached chain `chain903b` (run 3295) runs `tt-project/t903/chain903.sh`: waits for
  `tt-project/t908/chain908.done` (or 90 min), then one blx04 job per length (6, 10): `run903.sh <sec>`.
  Results: `/home/smarton/fasth3/data/t903/out/len6|len10/results.jsonl`, `tt-project/t903/chain903.results`.
  Job passes when `out/len<sec>/done` exists. The new read path has NOT run on a device yet: a failing `new` arm is
  recorded as `kind: error` (quote the job log's last 20 lines).
- Before numbers: #864 jobs 888 (6 s) and 894 (10 s), `/home/smarton/fasth3/data/t864/out/results.jsonl`.
- Re-scope (coordinator 19:07 PST): steady readback wait is chip compute; host tail bound about 0.06 s (sync blocks
  in the plan measure it); first-decode-10s is the main cell.
- Left: summary table (old/new blocks, first decode, per-thread faults), reconcile + gap lines,
  `fasth3-reconcile bucket`, `fasth3-gap-row`, receipts o93/o167, opus ponytail lane, `ttp checks --target origin/ltx-rt`.

## #908 Sol default for HyperFlow
- Detached chain `chain908` (run 3295): `tt-project/t908/chain908.sh`, jobs f158 then f243 (arms dense, hf3, em;
  t2v and fl2v; seeds 0,1). Results `/home/smarton/fasth3/data/t908/out/f158|f243/results.jsonl`, clips
  `<arm>/<task>_s<seed>.mp4`, `tt-project/t908/chain908.results`.
- Code goes on its OWN branch from #880's head (`ttp/t880-ship-the-sol-preset-that-keeps-audio-lev`, db4c14fcf0c),
  not on this branch. Mechanism there: `policy.SOL_DEFAULT_ON = {"10eros-max": 158}` (preset -> longest clip that
  runs sparse by default), `SOL_PRESETS["hyperflow"] = SolSchedule(sinks=False)`; the Turbo pipeline's
  `_sol_preset()` returns "hyperflow" when the HyperFlow LoRA is loaded. Change: set the preset to the arm that
  held (hf3: `dense_steps=3`; em: tau 1.13, 3 dense steps, sinks) and add `"hyperflow": <158 or 243>`; test in
  `models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py`.
- Verdict tools to copy: `tt-project/t863/export863.py`, `audio863.py`, `page863.py`; t828 `sheet828.py`.
  VBench only through `fasth3-score --list`.
- Then: `ttp note --to sulphur` with the default, commit, off switch `H3_SOL_ATTN=0`, times, sheet path.

## #906 ref2va set-up
- Not started on a device. Notes of #865: `tt-project/t865/NOTES.md` (root checkout). Branch from origin/ltx-rt.

## State at 20:00 PST 2026-11-27 (run 3295; newest section wins)

Update 19:43 PST (user msg 1320): land each piece the moment its check passes; #908's cells go to review alone.

- **#908** branch `ttp/t908-sol-default-hyperflow` (worktree tt-project/worktrees/t908, base #880's head db4c14fcf0c):
  commit b5e5a6fd767 = HyperFlow Sol on by default up to 158 frames (preset hyperflow: tau 1.0, 3 dense steps,
  2 dense layers, no sinks; t2va only; off `H3_SOL_ATTN=0`). Test file 73 passed; 9 fail on the base.
  6 s: job 947 (6.5 box-min), verdict in /home/smarton/fasth3/data/t908/verdict908.json, sheet
  /home/smarton/fasth3/private/sol-hyperflow/index.html. 10 s: job 950 (exit 0, 16 of 19 clips: the em image clips
  are left; chain908 resubmits). VBench: detached vb908a (6 s list) and vb908b (10 s list), logs in
  /home/smarton/fasth3/data/t908/vb/. Ledgers #6492 (data), #6506 (sheet).
- **#903** commit ecd1c0a41c0 on this branch; device check in detached chain903b (starts after chain908 ends):
  results /home/smarton/fasth3/data/t903/out/len6|len10/results.jsonl, tt-project/t903/chain903.results.
- **#906** branch `ttp/t906-ref2va-refiner-setup` (worktree t906), commits 9f942ee3dec + 79c14352fe7; device job
  in detached chain906 (after chain903's done file): read with `python3 -I tt-project/t906/read906.py`.
- origin/ltx-rt was 006e48b30d3 at 19:45 PST: rebase each branch onto it at landing.

## State at 20:25 PST 2026-11-27 (run 3295 ends here; newest section wins)

Run 3295 ended after #908's part by order (update 19:43 PST, user msg 1320: each piece lands alone, at once).

- #908, two commits, each for its own review and landing (not on this branch):
  - 6 s, text and image: 38401be12e3 on `ttp/t908-sol-default-hyperflow` (worktree t908), rebased onto #880's head
    08f0023c32c. 74 tests pass; `ttp checks --target origin/ltx-rt` 5 of 5 (run dir 3295, `checks-6s.*`).
  - 10 s, text jobs only: ac57a6b78a3 on `ttp/t908-sol-hyperflow-10s-text` (worktree t908b), on the 6 s commit.
    77 tests pass; checks 5 of 5 (`checks-10s.*`). 10 s image jobs stay dense (one clip 4.0 LU under dense).
  - Jobs: 947 (370 s), 950 (520 s), 956 (296 s; the em image clips at 10 s, timing only, audio not judged).
  - Note to sulphur: f3144210f3f40907. Sheet: /home/smarton/fasth3/private/sol-hyperflow/index.html.
  - VBench: detached `vb908a` (6 s list) and `vb908b` (10 s list), slow under host load; logs
    /home/smarton/fasth3/data/t908/vb/<tag>.log, one `VB {json}` line each. Not read yet.
- #903: commit ecd1c0a41c0 here. Device jobs not run yet: detached `chain903b` waits its turn on blx04's broker
  (20:21 PST: t875 goes first). Results: `tt-project/t903/chain903.results`,
  /home/smarton/fasth3/data/t903/out/len6|len10/results.jsonl. Next: the before/after table, receipts o93/o167.
- #906: 79c14352fe7 on `ttp/t906-ref2va-refiner-setup`. Detached `chain906` starts after chain903 ends; its job runs
  from worktree t906, which must stay until then. Read with `python3 -I tt-project/t906/read906.py`
  (`tt-project/t906/NOTES.md`).
