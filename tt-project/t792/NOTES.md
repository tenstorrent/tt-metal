# t792 notes (H3 VAE decode: several waves per decoder call, tile overlap, stage overlaps)

Branch `ttp/t792-h3-vae-decode-and-the-stages-outside-the`, base ltx-rt f5a3c0431f34, head 84dc215fa1b9
(diff against base: 4 files, +109/-33, tile overlap only).
All times PST. Run 3004 handed off `waiting` on the s2 chain at about 00:35 PST 11-27.

## Code on the branch (opt-in, default path unchanged)
- e6259f76cc78 + 5079292c30b2 step 3: `H3_VAE_TILE_OVERLAP` (unset = 64) -> `MiniMaxH3Vae(decode_tile_overlap=px)`;
  set, the strip stitch also packs an extra chunk onto every spare mesh column (`strip_waves`). At 1344x768 overlap 32
  is a 4x6 grid: 14 chunks = 11 waves (13 today), 9 chunks = 7 waves (8 today).
- Step 1 (several waves per decoder call, `H3_VAE_WAVES_PER_CALL`, 8a1a17788230 + ca3e1a9f9a45) was taken back out in
  84dc215fa1b9 at about 00:30 PST, before wpc4 ran: 2 waves per call measured 6-7% slower (below). The code stays in the
  branch history; if wpc4 is faster than wpc1 after all, bring it back with `git revert 84dc215fa1b9` and run
  `run792.sh bitwise@<head>` (after removing `out/bitwise/done`, a by-hand skip marker: that unit never ran).
- CPU tests: `source ../../t792/env.sh && python3 -m pytest --rootdir=. --confcutdir=. -p no:cacheprovider -q
  models/tt_dit/tests/models/minimax_h3/test_vae_decode_stream_minimax_h3.py` from the worktree: 17 passed at
  84dc215fa1b9 (30 at ca3e1a9f9a45, with step 1's 13).
- `ttp checks` (on ca3e1a9f9a45 and again on 84dc215fa1b9) stops at `ltx-unit-tests.sh`: 7 failures in
  `tests/unit/test_ltx_dit_trace_reload.py` (`'Pipe' object has no attribute 'ccl_manager'`). Not ours: the test reads
  only `pipelines/ltx/pipeline_ltx.py`, which this branch does not touch; run 2874 (#731) hit the same. LTX is stopped
  (user #978), so it is not fixed here.
- Opus review (run 3004, on the diff at 5079292c with both steps): one block, in step 1's warm-up (code now gone);
  default path confirmed unchanged, overlap-32 plan and stitch confirmed. Not re-run on the smaller diff.
  Its open nit, not from this diff: the warm-up decodes one chunk, so the held-strip programs of a packed run
  (slice, concat, row stitch) compile on the first real request, at overlap 64 and 32 alike.
- `ttp slop --diff`: `MiniMaxH3Vae.__init__` 76 -> 81 lines; nothing else.

## Result so far: step 1 gives no gain (blx04 jobs 738 wpc1, 743 wpc2; commit 8a1a1778; seeded noise latents)
Decode without clip assembly (`total - blend`; `blend` is noisy in this driver, 0.07-1.3 s, page faults):
| arm | 10 s (14 chunks, 13 waves, 392 units) | 6 s (9 chunks, 8 waves, 252 units) |
| 1 wave per call | 1.274 / 1.253 / 1.254 s; dispatch 0.67, readback_join 0.42 | 0.782 / 0.784 / 0.782 s |
| 2 waves per call | 1.357 / 1.336 / 1.338 s; dispatch 0.40, readback_join 0.82 | 0.842 / 0.837 / 0.836 s |
2 waves per call: planes differ from 1 wave by at most 1 level (112.8 dB, worst frame 104.0 dB).
Reading: dispatch got cheaper but the wait for the device grew by more: the decode is bound by device compute, a
batch of 2 costs a chip a little more than two calls of 1. NVIDIA's batching gain does not carry over.
Step 1's code is out of the branch (84dc215fa1b9). wpc4 still runs, for the record.

## Device jobs (blx04 broker, one FastH3 job at a time; files here)
- `run792.sh arm|bitwise|packed|dump[@sha] ...` (header explains); output `/home/smarton/fasth3/data/t792/out/<name>/`
  (`results.jsonl`, `run.log`, `planes/`, `done`); snapshots of the code in `/home/smarton/fasth3/data/t792/snap/<sha>`;
  build is #764's (`worktrees/t764`, dd353bb06b04).
- Chain s1 (`ttp detach chain792s1b`, plan `s1.plan`, commit 8a1a1778): wpc1 done (738), wpc2 done (743), wpc4
  waiting for its turn; `bitwise` is skipped (marker `out/bitwise/done` written by hand, see above). Results `s1.results`, end marker `s1.done`.
- Chain s2 (`ttp detach chain792s2` = `after792.sh s1 s2`, plan `s2.plan`, commit 84dc215fa1b9): starts when s1 ends.
  `packed` (stub-decoder device test of the packed plan), `dump` (10Eros-Max, 5 seeds, 243 frames, 4 forwards: saves
  the latents to `/home/smarton/fasth3/data/t792/lat/c14_s<seed>.pt`), `b64` (default, same driver: the baseline for
  ov32 and a byte check against wpc1), `ov32` (overlap 32 on the noise latents, 10 s and 6 s), `r64` and `r32` (the
  5 real latents at overlap 64 and 32), then on the host `seam792.py out/r64 out/r32 out/seam`
  (`out/seam/seam.log`, `seam.json`, one PNG per clip: reference | overlap 32 | 16x difference).
  rc file: `tt-project/state/runs/3004/chain792s2.rc`.

## Next (the wake)
1. `cat s1.results s2.results`; for a failed unit quote the last 20 lines of `out/<name>/run.last.log` and the
   first error line before naming a cause.
2. Rows: `out/{wpc4,b64,ov32,r64,r32}/results.jsonl`: compare `profile.total - profile.blend` (b64 vs ov32 at 10 s
   and 6 s; wpc4 vs wpc1). Expected for overlap 32: about 11/13 of the decode at 10 s (about 0.19 s less).
   b64's `cmp` against wpc1 must say identical (default path unchanged on the device).
3. Seams: read `out/seam/seam.log` and look at every PNG (5 seeds). Clean = no line at the tile borders in the
   overlap-32 panel that the overlap-64 panel lacks. PSNR alone decides nothing.
4. Seams clean and `packed` passed: the branch at 84dc215fa1b9 goes to review as it is (device-tested on that
   commit). Seams not clean: nothing lands (`no_push`, outcome rejected).
5. Still open for the quality gate: VBench and the audio listen need full pipeline clips with the switch on (the
   decode-only compare covers the video frames only). Steps 4-6 of the spec are a follow-up (filed in run 3004's
   hand-off as `continue: ...`; do not file it twice).
6. Unlanded branches that also change `vae_minimax_h3.py`: #767/#768 touch other lines; #482 not checked.
