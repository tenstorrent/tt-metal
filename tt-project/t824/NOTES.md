# t824: re-review of #823 (fix of review #813 on #792's H3 VAE change)

Head reviewed: 67e56b93d5ba4f9573e91a30f7482ebb73efd1af on ttp/t823-h3-vae-decode-and-the-stages-outside-the
(base f5a3c0431f34; +27/-1 in 3 files). Verdict: pass.

- Finding of #813, part 1 (default H3_VAE_ASSEMBLE_BESIDE_DECODE on, env 0 turns it off): fixed.
  Constructor default True, pipeline passes env != "0", one comment line each, the test covers on and off.
- Part 2 (cut H3_VAE_TILE_OVERLAP / decode_tile_overlap): fixed, no reference left under models/.
- Part 3 (cut strip_waves / pack_spare_columns): fixed; the VAE file differs from the base only by the
  5 beside-decode lines; test_stitch_device_minimax_h3.py equals the base.
- Cut code kept at tag archive/t792-overlap32-packing (663e216688ca).
- Ponytail lane (opus subagent): pass, 1 note (the off cases of the new test repeat
  test_the_batch_assembly_is_unchanged[yuv420]); state/runs/3124/ponytail.json.
- CPU tests: test_vae_decode_stream_minimax_h3.py 16 passed on the head; `ttp checks` 3 checks passed
  (the 7 test_ltx_dit_trace_reload.py failures are on the base too).
- Device evidence reused, no new device job: tt-project/t813/ab-rows.jsonl (blx04 job 812, on 663e216688ca
  with the switch toggled inside one model load): 9.345 s off, 9.241 s on, frames equal.
- Push: `ttp push --detach` to origin/ltx-rt started 07:23 PST 11-27;
  probe: tt-project/harness/bin/ttp push --result tt-project/state/pushes/t824-20261127-152310-2847146.json
