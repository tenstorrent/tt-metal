# t923 notes: FastH3 Preview v1 with NVIDIA's exact Sol policy, 10 s like-for-like

State at 20:30 PST 2026-11-27 (run 3322): device chain and post-processing are running detached. Nothing is
measured yet. The next run reads the results, judges quality and writes the gap-table row.

## The order

User msg 1332 (verbatim): "yes, run the 10 s quality check of FastH3 Preview with NVIDIA's exact Sol settings; the
like-for-like row is needed." no_push: measurement, sheet and notes only.

## What runs

- Code: commit 3d02500fd168 (origin/ltx-rt 006e48b30d3 + #821's Sol schedule), snapshot
  `/home/smarton/fasth3/data/t923/tree`, binaries of `tt-project/worktrees/t772`.
- Policy map (cell `policy_map`, done): `tt-project/t923/POLICY.md`. Sol arm =
  `H3_SOL_ATTN=1 H3_SOL_TAU=1.0 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=2 H3_SOL_SINKS=1`; dense arm = no `H3_SOL_*`.
- Merged checkpoint (CPU, done 20:19 PST): `/home/smarton/fasth3/cache-t923/merged/fasth3_dense_datafree_merged.safetensors`,
  sha256 55765662...; the fill job deletes it once the device weight cache entry exists.
- Device chain `chain923` (detached from run 3322): `tt-project/t923/chain923.sh`, state `chain923.state`, results
  `chain923.results`, end marker `chain923.done`; log `tt-project/state/runs/3322/chain923.log`.
  Jobs, each at most 600 s, preemptable, through `blx04-submit.sh`: fill 1 (weight cache), hifi 1-2 (dense and Sol,
  text and image jobs, seeds 0-4, one untimed warm clip per block), lofi 1 (Sol with
  `MINIMAX_H3_SDPA_MM_FIDELITY=LoFi`), repeats only for parts a preempt cut. Plan: 4 jobs, about 30 box-minutes;
  at most 6 jobs, 60 box-minutes. First job submitted 20:27 PST as broker job 961, after 4 refusals while other
  FastH3 jobs were ahead.
- Post-processing `post923b` (detached from run 3322, CPU only): `tt-project/t923/post923.sh`; log
  `tt-project/state/runs/3322/post923b.log`, rc `post923b.rc`. It waits for the hifi arm, scores VBench through
  `fasth3-score --list` (exabox CPUs when /data there has 200,000 free inodes or more, else blx04's 4 places after
  the chain), then after the chain's end writes `sheet/reconcile.txt`, runs `sheet923.py measure` and `page`.
  (`post923` without the b was the first start, stopped by me to add the per-arm progress reports.)
- `sheet923.py` was dry-tested on stand-in clips (t828's 243-frame clips) at 20:25 PST: page, sound tables, pair
  pictures and summary came out; test folder removed.

## Where results land

- Clips: `/home/smarton/fasth3/data/t923/out/<hifi|lofi>/<dense|sol>/<t2v|i2v>_s<seed>.mp4` (+ `.npy` latents).
- Timing records: `out/<hifi|lofi>/results.jsonl`; table: `python_env/bin/python -I tt-project/t923/fasth3_ab.py
  table <results.jsonl>`. Job logs: `out/<arm>/batch/run.log`.
- VBench: `/home/smarton/fasth3/data/t923/vb/vbench.txt` (logs in `vb/logs/`).
- Sheet work files: `/home/smarton/fasth3/data/t923/sheet/` (`summary.json`, `sheet.json`, `reconcile.txt`,
  `pair_<job>_s<seed>_<mid|worst>.jpg` for the look).
- Page: `/home/smarton/fasth3/private/fasth3-preview-sol-sheet/index.html` (ledger #6510).
- Ledger: #6507 (cache-t923 and data/t923), #6510 (sheet folder); both end 2026-12-04.

## 2026-12-07 12:25 PST: the weight cache folder is gone (task #1450, disk clean-up, coordinator's decision)

- `/home/smarton/fasth3/cache-t923` was removed whole (63.6 G: the converted transformer entry
  `transformer_resident_adaln_adapter_model_4ce198c83132_x1.0`; the other entries were links into
  `/home/smarton/fasth3/data/t772/dit_cache`, which is untouched). No result was in it: clips, logs and the sheet
  are under `/home/smarton/fasth3/data/t923` and are kept.
- Before any further device job of this task (the lofi arm is still open): run `merge923.sh` again (CPU, about
  25 minutes, writes the 62 G merged file), remove the marker `/home/smarton/fasth3/data/t923/out/fill/done`, and
  let `chain923.sh` run its `fill` job first (`prep923.sh` recreates the folder and the links). With the marker
  left in place the chain would skip the fill and the next job would find no transformer entry.

## Next steps (the wake, once post923b has ended)

1. `cat tt-project/t923/chain923.results; tail -30 tt-project/state/runs/3322/post923b.log`. A failed device job:
   quote its last 20 log lines and first error line before naming a cause.
2. Timing: `fasth3_ab.py table` on hifi and lofi `results.jsonl`; `sheet/reconcile.txt`; `sheet/summary.json`.
   Each block's warm clip is untimed; report set-up apart from forwards, decode device apart from joining, with
   host load and free memory.
3. Quality: `vb/vbench.txt`; look at every `sheet/pair_*.jpg` (artifacts or tile seams fail); the sound table by
   its own measures. Write the verdict to `/home/smarton/fasth3/data/t923/sheet/verdict.txt`, then
   `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t923/sheet923.py page`.
4. Gap table: in `tt-project/t879/GAP.md` replace the estimated row "The same with NVIDIA's policy" in T1b with the
   measured clip time and its gap to 3.73 s, update the "Like for like" bullet, add a reconcile bullet and the
   LoFi-on-full-H3 number; rebuild `/home/smarton/fasth3/private/gap-table/index.html` with
   `tt-project/t879/md2html.py`; commit with tp-commit.
5. Commit the chain's state files (`chain923.state`, `.results`, `spec-*.txt`) only after the chain has ended
   (they change while it runs). Obligation receipts o172 and o93 once the row and the sheet are checked.
6. result.json: cells, the lines `sources:`, `model card:`, `verdict:`, `reconcile:`, `gap:`, `no_push`.
