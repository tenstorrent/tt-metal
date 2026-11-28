# t916 notes (LightX2V, LoFi ring attention matmuls) - written 2026-11-27 20:18 PST

## State
- Code branch `ttp/t916-lightx2v-full-h3-at-10-s-lofi-ring-atten`: ef5371b7d66 on origin/ltx-rt 006e48b30d3.
  The LightX2V LoFi default, set per request from `lora_path` (Turbo pipeline `_ring_matmul_lofi`), the attention's
  `set_ring_matmul_lofi`, CPU tests in `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py`.
  NOT judged yet: it covers every LightX2V length. If a cell fails, narrow it (pass num_frames to the hook) or
  revert it before the hand-off. Off switch: `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`.
  Commit needed `SKIP=check-models-do-not-import-tests` (the hook fails on base, models/tt_dit/tools/diffvae_bench.py:756, an LTX file not touched).
  Base check: with the 4 source files at 006e48b30d3 the test file errors at collection (ImportError LIGHTX2V_LORA_STEM).
- Measurement tree: 3d02500fd168 (`ttp/t916-measure-tree`, not for landing) = ltx-rt + #821's Sol schedule,
  snapshot /home/smarton/fasth3/data/t916/tree, binaries of worktrees/t772. Arms differ only by
  `MINIMAX_H3_SDPA_MM_FIDELITY=LoFi` in the job's environment.
- Drivers in tt-project/t916/ (fasth3-opt 43ffd4e2ee4, 69cb48ddbaa).
- Detached, run dir state/runs/3315:
  - chain916 (pid 1581672): device jobs hifi then lofi, at most 3 jobs. State tt-project/t916/chain916.state,
    .log, .results, .done (fail count). Clips /home/smarton/fasth3/data/t916/out/<hifi|lofi>/.
  - post916 (pid 2452342): waits for chain916.done, then sheet916.py measure, VBench lists through fasth3-score
    (d2 then dense), vb916.py sum, sheet916.py page. Log state/runs/3315/post916.log, rc post916.rc.
    A rerun resumes (same command).
- Outputs: sheet /home/smarton/fasth3/private/lofi-lightx2v-sheet/index.html; times
  /home/smarton/fasth3/data/t916/sheet/summary.json; VBench /home/smarton/fasth3/data/t916/vb/vbench.txt.
- Machine change ledger: blx04 #6504 (data and sheet folders).

## Findings so far
- Premise holds: transformer_block_minimax_h3.py sets ring LoFi only for pruned (adaln_curve) checkpoints.
- Sulphur swaps LightX2V and HyperFlow in place on a live transformer (ltx_server/hotswap.py h3_swap), so a
  construction-time default would leak or miss: the default follows lora_path per request. A change of fidelity
  releases the denoise traces and marks the buckets cold: a LightX2V <-> HyperFlow swap pays one eager clip
  and a recapture per bucket (say this in the note to sulphur). Sulphur's stem: h3.py TURBO_LORA, same as ours.
- Both SDPA ops hash `args.program_config` whole, so a fidelity change compiles a new program.
- The live switch (HiFi2 -> LoFi on a warm transformer) has no device run: only the CPU test and the first-request
  path (config changed before any compile, the same configs the lofi arm ran with). Say so.

## Next step (after post916 ends)
1. `cat state/runs/3315/post916.log | tail -40`; `cat tt-project/t916/chain916.results`. A failed job: quote the
   last 20 lines and first error line of /home/smarton/fasth3/data/t916/out/<arm>/batch/run.last.log first.
2. Check `fidelity_in_force` in each results.jsonl record; times from summary.json; reconcile with
   `fasth3_ab.py table <results.jsonl> --reconcile ...| fasth3-reconcile`.
3. Judge each cell (lofi-10s-text, lofi-10s-image, lofi-6s-text, lofi-6s-image): VBench not worse than HiFi2
   plus a look at the sheet's pairs and 2x crops; audio by its own quality after the served export.
4. Passing cells: keep (or narrow) ef5371b7d66; note to sulphur (`ttp note --reply f47e6425cc89b203` or
   `--to sulphur`), `[Authored by AI]`. Failing cells: stay off, numbers reported.
5. `ttp slop --diff 006e48b30d3..HEAD`, the opus ponytail lane, `ttp checks --target origin/ltx-rt`,
   `tp-commit --check`, `fasth3-gap-row` if it lands, result.json with `message`.
6. Nothing changed for orders o172 (#1332) and o174 (#1346): neither touches this task.

## 2026-11-28 02:47 PST (run 3414, after the 23:15 PST reboot)
- post916 relaunched with the same command: state/runs/3414/post916.{log,rc}. It resumes VBench of list.d2 (4 clips: 10 s text, both arms, seeds 0 and 1).
- The device chain is over: its 3 jobs (970, 974, 982) each ended exit 1 after 4 clips. First error line (run.last.log, hifi 472, lofi 467): `TT_THROW: Statically allocated circular buffers in program 9154 clash with L1 buffers on core range [0-0 - 10-3]`, thrown when the process starts its 2nd Sol shape (the L1 clash of #933/#941). Until #933's fix is on the tree: one Sol shape per job.
- Have: HiFi2 10 s text and 10 s image (seeds 0, 1); LoFi 10 s text only. No LoFi 10 s image, nothing at 6 s.
- 10 s text, steady clips (n=2): forwards 7.66 -> 6.65 s (-1.02 s; ms per forward 2238/1594 -> 1885/1438, dense/sparse). Clip 10.77 -> 8.36 s, but 1.38 s of that is host decode joining in the HiFi arm (0.03-2.79 s), not LoFi's. Parts sum to the clip, residue "other" 0.04 s. fidelity_in_force: hifi None, lofi MathFidelity.LoFi.
- post916.log's "a / b" sound figures are hifi / lofi (summary.json served_lufs hifi -21.8, lofi -20.9).
- Design: a default per length or per job type flips the fidelity between requests, and each flip releases the traces (one eager clip + recapture). So ef5371b7d66 (all LightX2V lengths) should land only when every cell passes; with 3 cells unmeasured it stays off (no_push) and a follow-up measures them.
- Next: tail state/runs/3414/post916.log; /home/smarton/fasth3/data/t916/vb/vbench.txt; look at the sheet pairs and crops; verdict for lofi-10s-text; result.json with message; follow-up for the 3 cells without LoFi data.
