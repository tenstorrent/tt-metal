# t792 notes (H3 VAE decode and the stages outside the steps)

Times are PST. Branch `ttp/t792-h3-vae-decode-and-the-stages-outside-the`, base f5a3c0431f34 (ltx-rt),
head 663e216688ca. Rewritten 02:20 PST 11-27 (run 3030).

## What is known (all measured, do not rerun)

- Units per chip per call, blx04, VAE-only, decode time = total minus clip assembly, 3 reps:
  1 unit (job 738): 10 s 1.274/1.253/1.254 s, 6 s 0.782/0.785/0.782 s.
  2 units (job 743): 10 s 1.357/1.336/1.338, 6 s 0.842/0.836/0.835 (planes within 1 level).
  4 units (job 750): 10 s 1.342/1.346/1.355, 6 s 0.844/0.847/0.845 (53.4 dB against 1 unit on noise).
  Both batched forms are about 7% slower. Code removed (84dc215fa1b9).
- The decode's swing on a busy box is the host clip assembly (`blend` in `VAE decode profile`), not the device:
  #793's 10 s rows (blx04 job 736, data/t793/out/eros4_f243_t2v/{dense,sol}/run.log) had warm decodes of
  2.13, 2.22, 1.61 and 3.70 s; the device-side stages sum to 1.24-1.26 s every time; `blend` was 0.87, 0.97,
  0.36 and 2.44 s against 0.08-0.14 s on a quiet box. Same in job 738 (1.268, 0.958, 0.139 s).
- Sulphur's served path already streams frames (`on_video_frames`, ltx_server/h3.py line 1101), so it already
  assembles beside the decode. Callers with no frame consumer (benchmark rows, warm-up, non-streamed requests) do not.

## Code on the branch (all off by default)

- `H3_VAE_TILE_OVERLAP=32` -> `MiniMaxH3Vae(decode_tile_overlap=32)`: 4x6 tile grid at 1344x768, extra chunk on the
  2 spare columns: 11 waves instead of 13 at 10 s, 7 instead of 8 at 6 s. Output changes: needs the seam check.
- `H3_VAE_ASSEMBLE_BESIDE_DECODE=1` -> `MiniMaxH3Vae(assemble_beside_decode=True)`: a yuv420 decode with no frame
  consumer assembles its clip while later chunks decode. Same bytes (CPU test fails on base).
- Review (opus, fresh context, on f5a3c0431f34..7fe27fb96a31): no block, 4 nits, all fixed in 663e216688ca
  (comments, one redundant condition, an assert that the overlap sits on the latent grid). Device jobs below run
  7fe27fb96a31: same behaviour for 32 and 64.
- `ttp checks` on 7fe27fb96a31: 7 failed / 175 passed, the 7 are the known LTX trace-reload tests (memory #796).
  Rerun on 663e216688ca: the same 7 failed / 175 passed (state/runs/3030/checks792b.log).

## Jobs (run 3047, 03:10 PST 11-27)

- blx04 jobs 772 (host) and 778 (dump) of chain s3 failed in 0.5 s, exit 5: run792.sh's own disk line refused /home at
  86% (limit was 85%). The coordinator raised the limits (93%, 800 G; root commit 004ea0cc55df). Now blx04-submit.sh
  checks disk before the submit (exit 75, no box handover); the two lines stay in run792.sh only because
  device-lint.sh refuses the script without them.
- Chain **s4** (`s4.plan`, fresh state; s3.state holds the failed units and chainlib would adopt them):
  1. `host`  VAE-only load: timing rows at overlap 64 (clip assembled after / beside the decode) and overlap 32, 14 and
     9 chunks, idle host only (`T792_HOSTS=idle T792_HOGS=0`). Rows: `$R/out/host/results.jsonl`.
  2. `dump`  one pipeline load: 5 seeds' 243-frame latents to `$R/lat`, then in the same load the seam decodes at
     overlap 64 and 32 on the pipeline's own VAE (`T792_SEAM=$R/out/seam`; planes in `$R/out/seam/o64|o32/planes`).
  3. `seam`  fallback, VAE-only, skipped when `$R/out/seam/done` exists.
  Launched as `ttp detach chain792s4` in run 3047; log `s4.log`, results `s4.results`, end marker `s4.done`.
- Exabox run `t792-vae-1127T103223`, Slurm job 240296 (submitted 02:32:59 PST 11-27, tree t764tip): idle and loaded
  host arms, overlap 32, packed stub test. Behind about eight FastH3 jobs; **not waited for** (coordinator, 02:5x PST):
  it is the open cell. `tt-project/exabox/submit.sh status|fetch t792-vae-1127T103223`.
  R=/home/smarton/fasth3/data/t792.

## Next step on wake

1. `cat tt-project/t792/s4.results`; for a failed unit quote the last 20 lines and the first error line of its log
   (`$R/out/<unit>/run.log`, broker log) before naming a cause.
2. Host rows: per overlap / chunks / assemble, median `wall_s`, `profile.total - profile.blend`, `profile.blend`,
   `take_s`; `same_as_after`; `vs_overlap64`.
3. Seams: `python tt-project/t792/seam792.py $R/out/seam/o64 $R/out/seam/o32 $R/out/seam/check`, then look at the PNGs
   for the 5 seeds. Overlap 32 stays opt-in unless every seam is clean; a default flip needs VBench and a look (follow-up).
4. If the exabox run ended: fetch it, `ttp note` the Slurm job (cluster, id, node, start, end, purpose); else name it as
   the open cell with its run id.
5. tp-commit the rows; hand off `done` for review with the before/after table (per-step and whole-clip, with the line
   "reconcile: per-step x steps + stages = whole clip, residue named"), the quality verdict and the distance to both
   acceptance lines; `ttp obligation receipt o93` once checked. Steps 4-6 of the spec are already a follow-up (run
   3004): do not file them twice.

## Host rows read (run 3060, 03:30 PST 11-27)
blx04 job 792 (host unit, 32 rows, done 03:21 PST): rows in tt-project/t792/rows/host.job792.results.jsonl, medians in
tt-project/t792/host-summary.json. The host was busy (load 52-72, serving has the CPU: ledger #6389), so this is the loaded-host row.
Medians of 4, seconds, wall / device side (total - blend) / clip assembly:
- 10 s, overlap 64: after 1.432 / 1.254 / 0.171; beside 1.286 / 1.258 / 0.027 (same output).
- 10 s, overlap 32: after 1.237 / 1.079 / 0.156; beside 1.326 / 1.080 / 0.245 (reps 5.814, 1.107, 1.104, 1.544: host swing).
- 6 s, overlap 64: after 1.142 / 0.781 / 0.360 (reps 1.613, 1.346, 0.938, 0.934); beside 0.811 / 0.784 / 0.026 (first rep 3.766).
- 6 s, overlap 32: after 0.819 / 0.692 / 0.127; beside 0.725 / 0.696 / 0.026.
Overlap 32 against 64 on the same latents: 44.4 dB (worst frame 43.75 at 10 s, 44.02 at 6 s): output changes, seam look still owed.
Still open: chain s4 unit dump (5 seeds + seam decodes), then steps 3-5 of "Next step on wake".
