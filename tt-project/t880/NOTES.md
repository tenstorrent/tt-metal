# t880: the Sol preset for 10Eros-Max that keeps audio level with dense, on by default up to 6 s

State at 19:45 PST 2026-11-27 (run 3293). Times PST.

## What the user ordered
- msg 1248: ship the preset that keeps audio level with dense. msg 1295 (17:30 PST 11-27): once the 10 s measurement
  and the look hold with the 3-dense-step preset, Sol on by default for 10Eros-Max and HyperFlow, sulphur gets the
  preset, tonight. HyperFlow is another task's (it adds its entry to `SOL_DEFAULT_ON` on top of this branch).

## Code (branch ttp/t880-ship-the-sol-preset-that-keeps-audio-lev, worktree tt-project/worktrees/t880)
- On #821's 421b7614fb9 (not on ltx-rt yet; its commits ride along, they change no default; 125ca19e051 stays out).
- 3db42b2d217, 086ce4e995d: `SOL_PRESETS["10eros-max"]` = tau 1.13, 3 dense steps, sinks on.
- c598d02d044: on by default for the Turbo file (`v1t`, t2va pipeline) with `H3_SOL_ATTN` unset; `H3_SOL_ATTN=0` off.
- 6a71c47de0d: the default stops at 158 frames (6 s); a longer clip runs every step dense; `H3_SOL_ATTN=1` has no limit.
- db4c14fcf0c: merge of origin/ltx-rt 006e48b30d3 (#769: LoFi FF up and to_qkv matmuls by default).
- 08f0023c32c: test stub fix (test_lowres_stage_never_runs_sol), limit by `get_num_frames(6)`, rewrap. Head.

## Measured (jobs 907 at 6 s and 923 at 10 s, on 3db42b2d217, before #769's LoFi default)
- 10 s: dense 16.85 s a clip (1885 ms a forward); preset 14.40 s (3 x 1892 + 5 x 1396 ms). 6 s: dense 10.47 s
  (1050 ms); preset 8.19 s (3 x 1051 + 5 x 753 ms); 0.78 s of the 6 s clip gain is decode joining under host load.
- Served audio (task 863's export and rule): 6 s preset level with dense on both seeds (-1.0 and -0.4 LU). 10 s
  preset still quieter (-2.2 and -1.8 LU; seed 1 also loses crest, -3.6 dB) -> 10 s stays dense by default.
- Look: no seams or tile artifacts in the worst frames; PSNR against dense 24-26 dB mean. Sheet:
  /home/smarton/fasth3/private/sol-audio-preset/index.html (sheet880.py; numbers in data/t880/sheet.json).

## Running
- Smoke of the default on head 08f0023c32c: `chain880d.sh` (detached as smoke880 in run 3293), two broker jobs:
  plan `default` (6 s, 10 s, 6 s, 10 s with nothing set, then `H3_SOL_ATTN=0` at 6 s) and plan `short` (5 s and 4 s,
  default and off). Results: chain880d.results, /home/smarton/fasth3/data/t880/out/<plan>/results.jsonl and `done`.
  Read them with `fasth3-cpu python_env/bin/python -I tt-project/t880/smoke880.py` (times and served audio of each
  pair; writes data/t880/smoke.txt). A length whose served audio is still quieter or loses dynamics: lower the limit
  (`SOL_DEFAULT_ON`) or run it dense, and report it.
- VBench: vb880 (fasth3-score --list vb880.list, exabox job 242372), logs data/t880/vb/<tag>.log; compare preset
  against dense per length (tt-project/t769/vbsum769.py). A 6 s cell worse than dense outside the seed spread: off again.
- `ttp checks --target origin/ltx-rt` on the head (first run failed on the test stub, fixed in 08f0023c32c).

## Left
- After landing: `ttp note --to sulphur` (default, commit, off switch, times, sheet), then the receipts for o93, o165, o169,
  and `bin/fasth3-gap-row` for the row.
- Unmeasured under the default: keyframe (fl2va) requests on the t2va pipeline, 4-forward stream clips. Dense by
  default and unmeasured with Sol: 7-15 s other than 10 s, Mystic (`v1tm`), non-Turbo (`v1n`), ref2va.
- 10 s: find the dense-step count that keeps the served audio level (4 or 5), more seeds and prompts, then raise the limit.
- Review nits not taken: warm-up with `H3_SOL_DENSE_STEPS=0` warms no dense trace; `_denoise`'s `num_latent_frames`
  has a default; a clip over the limit still logs the Sol-Attn line while its steps run dense.
