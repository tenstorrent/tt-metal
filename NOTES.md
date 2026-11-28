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
