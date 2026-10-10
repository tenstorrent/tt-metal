# t343 — rebase draft PR 60209 (ttp/ltx23-main-pr) onto main

## Done
- Rebased onto origin/main 14565689d1e. New head 2981ef5d2a9 (code only, 8 commits; old head ae3469d0a26).
- Conflicts (main #59195 RoPE head split, #58676 rmsnorm affine_tile_row_map) resolved keeping both:
  - dit_fused_distributed_rmsnorm op (.cpp/.hpp/nanobind/device op/program factory): both `affine_tile_row_map`
    and `preserve_rope_rounding` params; L1 budget counts both; PR RoPE CBs moved c_22..c_24 -> c_23..c_25
    (main took c_22 for tile_row_map; ids reach the kernel via CT args 44-46).
  - normalization.py DistributedRMSNorm.forward: passes both kwargs.
  - rotary_embedding_llama program factory: auto-merged; active_cores_only works with the head split.
  - test_rope_active_core_source.py updated for the head split (n_heads runtime arg, per-(seq,head) coverage).
- CPU tests and `ttp checks` pass.

## Running (blx01)
- setup343.sh (detached, pgid 3492458): lean builds /var/tmp/fasth3/t343/{main,pr}; marker t343/setup.rc.
- drv343.sh (setsid, pid 3520453): waits for setup.rc=0 and 11:50 UTC (trays quiet window ends 11:45),
  then broker jobs main then pr (-t 570, one at a time, rerun once if no T343_EXIT=0).
  Log t343/drv343.done.log; marker t343/drv343.done; arm logs t343/run_<arm>_job<id>.log.
- Scripts copied in tmp/t343/.

## Next
1. Read drv343.done(.log); quote gen #2 PERFORMANCE table (third box) of both arms verbatim; PCC/PSNR of the
   two mp4s (cmp301.py in /var/tmp/fasth3/t301).
2. Update PR 60209 body (/tmp/t343_body.md): new shas in Gains table, new tables (clamped -> relative only).
3. Publish code-only head 2981ef5d2a9 to ttp/ltx23-main-pr (non-ff rebase: check ttp push --own allows it).
4. Clean blx01 /var/tmp/fasth3/t343 builds and jit caches.

## Delivery caveat (found 07:55 UTC)
`ttp push --own` publishes onto ttp/ltx23-main-pr as a fast-forward only (batch.py pushes without --force);
the rebased head is not a fast-forward of ae3469d0a26, so expect a refusal. Before pushing, take the notes
commit off the tip (code head must be 2981ef5d2a9). If refused: hand off blocked asking for a force-push of
ttp/ltx23-main-pr (PR 60209 head); do not work around it.
