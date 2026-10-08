# t247 notes

Code commit: 658990fce77 (on top of t48 @34a571c5f47). Hash now includes compute_kernel_config,
interior_mask presence + memory config, K/V/gather-table memory configs, and the actual output
memory config (preallocated output_tensor's when given). Found by reading the factory: all of these
reach compile-time args (TensorAccessorArgs, CB setup, ComputeConfigDescriptor, EXP_APPROX_MODE).
Test: models/tt_dit/tests/unit/test_neighborhood_sdpa.py::test_program_cache_keys_on_compile_time_inputs
(the neighborhood SDPA tests live there, not under tests/ttnn).

blx01 driver: /var/tmp/fasth3/t247/drv/driver247.sh (pgid 1153671, started 2026-10-08 02:00 UTC).
Builds /var/tmp/fasth3/t247/b, then broker job T (test pre-fix on t238/b, post-fix on t247/b),
then job D (DiffVAE default decode seed 0, md5 vs t244/out/def and ef3940530a1795b1edfed7882ee8abf2).
Log: drv/driver.log; marker: drv/driver.marker; outputs outT/run.log, outD/run.log.

Next: read driver.log; expect PRE_FIX_RC!=0 (entries [e,e+1,e+1,e+1,e+1]), POST_FIX_RC=0, MD5 IDENTICAL.
Then: remove /var/tmp/fasth3/t247/b (git -C /var/tmp/fasth3/t48 worktree remove --force), ttp checks,
land 658990fce77 on t48 via a -land branch + ttp push --detach.
