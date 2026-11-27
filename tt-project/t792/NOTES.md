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

## Jobs queued (new count: 1 exabox run + 3 blx04 jobs; about 10-30 exabox node-minutes, about 20 blx04 minutes)

1. exabox, `t792-vae`: fh792.sh, one model load, test_t792_host.py: per length (10 s, 6 s) idle then loaded host,
   4 x (assemble after, beside); then overlap 32 idle; then the stub device test of the packing.
   `--time 10 --repeat 3`. Rows: <run>/results.jsonl.
   Submit driver: `t792/sub792.sh`, detached as sub792d (log state/runs/3030/sub792d.log); it writes the run's
   name to `t792/exabox.run`. Not submitted yet at 02:20 PST: the wrapper's tree sync refuses while another job of
   ours uses the built tree t764tip (t790's job 240189, pending), and every other built tree is in use too. The
   driver tries again every 2 min; after 40 tries (about 03:50 PST) it submits on the tree name t792 instead (the
   wrapper then queues a build job first). Relaunch the same command if it died: it submits nothing twice.
   Earlier: sub792 refused by the lint (no disk check before the untar; fixed in fh792.sh, the lint's verdict on
   the fix is not seen yet); sub792b and sub792c refused by the tree sync. Run folders t792-vae-1127T10{0714,0904,1310}
   on exabox are those refused tries: no Slurm job was ever queued for them.
   Queue at 02:12 PST: 2 jobs running (a07u02, a07u08), 7 pending, two of them 40 min builds: a result is 2-3 h away.
2. blx04 chain s3 (`chain792.sh s3.plan`, detached as chain792s3, state s3.state, results s3.results):
   host  -> out/host/results.jsonl (same driver, box as it is, no load added, T792_HOSTS=idle)
   dump  -> data/t792/lat/c14_s{0..4}.pt (10Eros clips of 5 seeds, the latents the VAE gets)
   seam  -> out/seam/o64/planes, out/seam/o32/planes (the 5 latents at overlap 64 and 32, one model load)
   At 02:00 PST every submit was refused by `fasth3-blx04-users-first`: sulphur's `blx04.test-hold` (set 00:30,
   expires 06:30). Not bypassed. missing-entry note sent (order o128, msg 1064). The chain retries every 45 s
   for about 4 h per unit: if the hold lasts past about 06:00 PST the chain skips `host` (counted failed) and goes
   on to `dump`. Relaunch the same command afterwards for a skipped unit (done units are skipped):
   `ttp detach chain792s3 --idle-ok "waits on the blx04 broker" -- bash tt-project/t792/chain792.sh tt-project/t792/s3.plan`.

## Next step on wake

1. `tt-project/t792/probe.sh` says what ended. `tt-project/exabox/submit.sh fetch $(cat tt-project/t792/exabox.run)`;
   `ttp note` the Slurm job (id, node, start, end: `submit.sh status <RUN>` prints them). Read results.jsonl:
   per (overlap, chunks, host, assemble): median wall_s, profile.blend, take_s, minflt, forced_switches.
   Answer: does assembling beside the decode remove the loaded-host swing; which counter moves with the swing;
   how much faster is overlap 32 (profile total minus blend); did the packed stub test pass (done.packed).
2. blx04: out/host/results.jsonl the same way; after `seam` is done:
   `python tt-project/t792/seam792.py $R/out/seam/o64 $R/out/seam/o32 $R/out/seam/check` (R=/home/smarton/fasth3/data/t792),
   look at the PNGs it writes for each of the 5 seeds.
3. Overlap 32 stays opt-in unless seams are clean on all 5 seeds; a default flip still needs VBench and a look
   (follow-up, not this task). Record every Slurm job (id, node, start, end) with `ttp note`.
4. Hand off done: cells units-1-2-4, overlap-32, vae-6s, vae-10s; receipt o93. Steps 4-6 of the spec (audio decode
   on idle chips, text encode beside the preamble, LoFi pins) are already filed as a `continue:` follow-up by run
   3004: do not file it twice.
