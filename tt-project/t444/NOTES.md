# t444: LTX-2.3 8+3 full bf8 vs bf16, 5 seeds (blx01)

## Setup
- Tree/build/JIT: blx01 /var/tmp/fasth3/t428/main @ 3ba039aee20 (same as #435). Unmodified standard test
  test_pipeline_ltx_distilled.py::test_pipeline_distilled -k 4x8sp1tp0nl2_ring_is_fsdp0, 8+3, 1088x1920, 145 f.
- 5 seeds per process: SEED=0 RUN_VBENCH=1 VBENCH_EXPORT_DIR=<out>/vbench. The test renders gen #2 (replay prompt,
  seed 0) then seeds 1-4 as warm replays (_1001.._1004.mp4) and exports a bundle without scoring on device.
- Arms (one per job; a cold arm is ~320-380 s, so a pair does not fit the 600 s cap):
  bf8nf = LTX_QUANT=all_bf8_lofi + DISABLE_FABRIC_AGMM=1 (full bf8 needs it, job 895 crash);
  bf16nf = matched 16-bit arm (DISABLE_FABRIC_AGMM=1); bf16 = main default (noise reference: bf16 vs bf16nf
  differs only in the AGMM path, #435 seed 10 PSNR 24.5 dB).
- Driver: t444/chain444.sh bf8nf bf16nf bf16 (detached). Log t444/chain.log, per-job logs t444/logs, clips t444/out/<arm>/.

## Next
When chain.log has T444_CHAIN_DONE: cmp (../t435/cmp435.py, python_env python) per seed bf8nf vs bf16nf and
bf16 vs bf16nf (files _2 = seed 0, _1001.._1004 = seeds 1-4); VBench on g15blx02 per arm; stills; judge visually.

## Run 1646 (2026-10-12 02:50 PDT)
- Chain detached (run folder 1646, t444chain.rc). bf8nf = blx01 job 906 (started 09:47Z).
- Post driver detached (t444post.rc): waits for the chain, then cmp per seed (bf8nf vs bf16nf, bf16 vs bf16nf, bf8nf vs bf16)
  and per-clip VBench on g15blx02 CPU (vb444.py, nice 15) -> t444/RESULTS.txt, last line T444_POST_DONE <rc>.
- vb444.py smoke test on #435's bf16nf seed-10 clip: run folder 1646 vbtest.log.
- Next on wake: read RESULTS.txt, view stills out/still_bf8nf_vs_bf16nf_s*_f72.png, verdict.

## Run 1656 (2026-10-12 04:47 PDT, after host reboot)
- Chain done (906/909/923 all exit 0, no drops). PCC/PSNR + stills in RESULTS.txt / out/.
- VBench: bf8nf done (5/5); bf16nf/bf16 cut off by the reboot. Rerun detached: vbrest444.sh (run 1656 t444vb.rc).
- Visual: bf8 drifts content far past the bf16 noise floor (s4 whole background swapped, s1 reeds/boat moved,
  s3 torn boat rim); bf16 vs bf16nf keeps composition. Verdict: not quality-neutral.
- on_pass: final444.py writes the hand-off (VBench means in VBENCH.txt).
