# t821 notes (tasks #821 and #822, one branch: ttp/t821-lightx2v-sol-d2-10-s-rows-and-vbench-ver)

State at 16:50 PST 11-27 (end of run 3213, handed off `waiting`). Probe: `tt-project/t821/wait821.sh`.

## Done
- LightX2V Sol d2 rows at 6 s and 10 s, the full-size look on 20 pairs, audio after sulphur's export, the grid check:
  sheet /home/smarton/fasth3/private/sol-lightx2v-sheet/index.html (built 15:32 PST), numbers in
  tt-project/t772/RESULTS.md ("Task 821") and tt-project/t821/message-draft.md.
- 6 s VBench: all 8 rows within spread (/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.d2.txt).
- Branch head 421b7614fb9 (clean): 08faf0b67c0 (run-time packed length), d6365b59f89 (presets), 6c2990900b6
  (warm-up fix), a5dea291900 (merge of origin/ltx-rt), 421b7614fb9 (empty H3_SOL_PRESET names no preset; review nit;
  on the code before it the new case fails: ValueError "H3_SOL_PRESET must be one of [...], got ''").
- LightX2V default-on prepared but NOT on the branch: commit 125ca19e051 (detached in the scratch worktree
  /home/smarton/fasth3/data/t821/head0, parent 421b7614fb9; was 2575491c196 before the rebase). Host tests with it:
  70 passed (schedule, turbo, lowres files); the wider set passed 116 before the rebase. On the base its two new
  cases fail (None instead of the schedule). Land it only if the 10 s VBench is not worse than dense:
  `git cherry-pick 125ca19e051` (SKIP=check-models-do-not-import-tests), then rerun `ttp checks`.
- Opus ponytail review of origin/ltx-rt...2575491c196: no block findings. Fixed: the empty-preset nit. Left, to name
  in the hand-off: (1) Sol state (pre-pass buffers per layer, route constants per rung) stays allocated after Sol
  turns off or the adapter is swapped: follow-up, needs a device test; (2) SolPrepass.prepare keeps a private-
  constants mode only device tests use; (3) dense_steps=0 warm-up runs two sparse forwards (harmless); (4) the route
  program's compile arg 6 is an unused 0. The two "unrelated" hunks are black's reformatting.
- `ttp slop --diff origin/ltx-rt...HEAD`: "did not finish in its time budget" 3 times; no findings printed.
- #822 device rows (blx04, 243 frames, LightX2V image job, 5 points, rung 82688; out/<key>/results.jsonl under
  /home/smarton/fasth3/data/t821/out):
  - job 893 `after` (a5dea291900), 16:23-16:33 PST: status failed exit 1 on two checks of the driver itself (it
    asked for 2 captured run_blocks traces, but the 4x8 preset and sulphur run the denoise untraced, so there are
    none; and it held the worker's first request to "no denoise compile", where one program still compiles). First
    error line: `E AssertionError: ['warm-up left 0 captured run_blocks traces for rung 82688: {}', "p1_first:
    denoise compiled or recaptured ({'encoder': 21, 'vae_encode': 0, 'denoising': 1, 'audio': 0, 'vae': 0}, {})"]`.
    Its rows are complete and hold #822's claims; the driver is fixed (6153787befa) and not rerun for this.
  - job 896 `before` (ed2adc7c6fd + the #794 pre-pass fix), 16:37-16:45 PST: completed exit 0.
  - warm-up: before ran dense steps only (flags [True, True]); after one dense and one sparse ([True, False]).
  - first request (p1_first): before wall 20.08 s, step 3 4661 ms, 6 denoise programs compiled; after 16.43 s,
    steps normal (2579/1893/1896 ms), 1 denoise program (both: 21 prompt-encoder programs, the driver skips that
    warm-up).
  - second prompt length, first request (p2_first): before wall 16.64 s, to step 1 5.13 s, step 3 4856 ms, 2
    programs; after 11.70 s, 3.38 s, steps 2595/1906/1898 ms, 0 programs.
  - going back to a length seen before (p1_back, p2_back): before to step 1 5.13 and 5.16 s; after 3.42 and 3.40 s
    (same-length repeats: 3.25-3.41 s in both).
  - Sol off: dense clip of seed 0 has the same sha256 (mp4 62c5cf49..., audio npy 8ccac088...) in before, after
    and #772's dense row: bit-identical.

## Running (detached from run 3213)
- chain821 (device chain, blx04 broker): left `preset` (10Eros-Max), `presethf` (HyperFlow), `unit`. Log
  tt-project/t821/chain821.log, results tt-project/t821/chain821.results, done marker tt-project/t821/chain821.done.
- chain821b: one job `lentr` (the len job with trace_denoise=True and a 640 MiB trace region, to size two traces
  a rung; serving on 4x8 is untraced, so this is for the traced path only). Log tt-project/t821/chain821b.log, done
  marker chain821b.done, rows out/lentr/results.jsonl.
- vb243x821 (exabox 10 s VBench, tt-project/t772/vb772.sh lightx2v_f243 d2): Slurm job 242129 (12 clips, 30 min)
  RUNNING on bh-glx-120-a06u08 since 16:31 PST; 242130 (8 clips, 24 min) follows it. Verdict file when done:
  /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt. rc: state/runs/3213/vb243x821.rc.
- vb243loc (the same scoring on one blx04 place, fallback; about 8 min a clip): logs
  /home/smarton/fasth3/data/t821/vb/{fast,motion}/. Stop it once the exabox verdict is in:
  `ttp detach --stop vb243loc --why "the exabox route delivered"`.
- `ttp checks --target origin/ltx-rt --detach` on 421b7614fb9: `ttp checks --result tt-project/state/runs/3213`.

## Next (standard wake)
1. `cat /home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt`. Verdict rule: VBench not worse than dense
   (4 dims, both modes) plus the look (passed) and audio's own quality (passed). If a clip is missing, rerun the
   same vb772.sh call (it resumes) or use the local partial: `python_env/bin/python -I
   tt-project/t821/vbpart821.py /home/smarton/fasth3/data/t821/vb`.
2. Pass: cherry-pick 125ca19e051, rerun `ttp checks --target origin/ltx-rt`. Not passed: no code change; the
   default is reported with the rows that decide it.
3. `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t821/sheet821.py page` (adds the 10 s
   VBench to the sheet); update tt-project/t772/RESULTS.md "Task 821"; tp-commit.
4. Chain rows: out/preset, out/presethf, out/unit, out/lentr. Compare preset clips with the t828 sheet clips
   (sha256, else PSNR): /home/smarton/fasth3/data/t828/out/v1/eros8_f243/card13/t2v_s0.{mp4,npy} and
   /home/smarton/fasth3/data/t828/out/hf/hyperflow_f243/hf/t2v_s0.{mp4,npy}. A failed job: quote its last 20 log
   lines and first error line (out/<key>/run.last.log).
5. Finish message-draft.md into result.json `message`; `ttp note --reply f47e6425cc89b203` to sulphur with the
   LightX2V outcome only (nothing about the presets: the coordinator sends that); obligation receipts o100, o93.
6. Remove the scratch worktrees head0 and base (`git worktree remove`, base with --force); tp-commit the chain
   files; `ttp push --own --detach`; hand off for the independent review (it also reviews ttp/t772-sol-land's four
   commits and lands after one standard H3 e2e on the landing head).
