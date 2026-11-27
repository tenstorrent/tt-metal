# t792 notes (H3 VAE decode: several waves per decoder call, tile overlap, stage overlaps)

Branch `ttp/t792-h3-vae-decode-and-the-stages-outside-the`, base ltx-rt f5a3c0431f34.

## Done
- Step 1 (commit 8a1a17788230): `H3_VAE_WAVES_PER_CALL` (default 1) -> `MiniMaxH3Vae(waves_per_call=N)`: the yuv420
  strip stitch decodes N waves per decoder call (each chip gets its unit of every wave as a batch), then stitches wave
  by wave as before. CPU tests: `test_vae_decode_stream_minimax_h3.py` (23 pass; 13 fail on base).
  Device test `test_batched_calls_match_one_wave_per_call_bitwise[2,4]` (stub decoder) is the chain's `bitwise` unit.

## Device jobs (blx04 broker, one at a time; files here)
- `run792.sh arm <name> <wpc> <overlap> [chunks] [reps] [ref arm] [latents dir]` / `run792.sh bitwise`: code is the
  commit in `COMMIT.t792`, unpacked to `/home/smarton/fasth3/data/t792/snap/<sha>`; build is #764's
  (`worktrees/t764`, dd353bb06b04, same C++ as the base). Output `/home/smarton/fasth3/data/t792/out/<name>/`.
- `chain792.sh <plan>`: plan `s1.plan` = wpc1, wpc2, wpc4 (VAE-only decode of seeded noise latents, 14 chunks = 10 s
  and 9 chunks = 6 s, 3 timed decodes each, planes compared with wpc1's), then `bitwise`.
  Launched 23:52 PST 11-26 as `ttp detach chain792s1`; results in `s1.results`, end marker `s1.done` (0 = all ok).
- Read a result: `out/<arm>/results.jsonl` rows (wall_s, profile.total, cmp.identical) and the
  `VAE decode profile` lines in `out/<arm>/run.log`.
- CPU env for tests in the worktree: `source ../../t792/env.sh` (from `worktrees/t792`).

## Baseline to compare with (blx04 job 685, 10 s, served e2e)
`VAE decode profile: 1.37 s over 13 waves / 392 units` (t764 out_after_f243/run.log line 1822); 6 s: 0.85 s.

## Next
- Read s1 rows: does 2 or 4 waves per call cut the decode wall? Identical bytes expected against wpc1.
- Step 3 (overlap 32): the strip planner needs S spare columns (grid 4x6 on 4x8: 2 spare -> 4 chunks per 3 waves,
  14 chunks = 11 waves); then a real-latent dump (5 seeds) and the seam check.
