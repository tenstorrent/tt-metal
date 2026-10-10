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

## A/B run 1 (drv343.sh, done 12:41 UTC), all at the 900 MHz clamp (32 AICLK warnings each)
- main jobs 410, 413: FAILED, pytest-timeout >540 s before gen #0 (410 in audio-decode warmup, cold JIT;
  413 in image-encoder warmup, JIT 2698/4226 hits). Not a drop. TT_DIT_CACHE_DIR unset -> ~200 s weight conversion per run.
- pr job 417: FAILED same timeout (cold JIT). pr job 427: PASSED 535 s, gen #2 Total 8.16 s (tables: tmp/t343/pr_job427_tables.txt).
- Drop: 12:26 UTC blx01 chip 13 left PCIe right after our job 417 timed out; broker fabric-check failed (418),
  bridge-reset failed, pci-rescan recovered chip 13, health-gate + fabric-check passed, hold ended 12:30 UTC. We reset nothing.
- No room for a DiT weight cache: /var/tmp/fasth3 on blx01 is 148G (cap 150G).
## A/B run 2: drv343b.sh (main attempt 3 only, JIT warm), broker job 429, marker t343/drv343b.done,
  detached via ttp detach --remote g15blx01 t343-main3 (run 1386). Note: ttp detach --remote writes ~/.ttp-detach on blx01 /home (tiny).
- Rebased shas: e2efcea16a1 RoPE fuse, 0a6f0ebccf3 noise, f26872c2664 S2 prompt, 3eb94707517 V2A pad, 533c60ffa5d AAC,
  2ddbdbc5788 mel trace (reverted by 2981ef5d2a9), be3d6b2dc03 x264 ultrafast.

## A/B result (done 12:51 UTC)
- main job 429 PASSED (297 s pytest), gen #2 Total 8.41 s (S1 2.93, S2 3.38, VAE 0.95, audio 0.48, enc 0.55).
- pr job 427 PASSED, gen #2 Total 8.16 s (S1 2.82, S2 3.24, VAE 0.94, audio 0.48, enc 0.55). Both at 900 MHz clamp.
- Video main vs pr (decoded frames): gen0 PCC 0.998823 PSNR 39.56, gen1 0.998802/38.97, gen2 0.998321/38.03 dB:
  identical to t301's pre-rebase numbers. Tables: tmp/t343/{main_job429,pr_job427}_tables.txt, tmp/t343/cmp.txt, still png.
- New PR body ready: tmp/t343/body_new.md (not posted: it cites shas not yet on the PR branch).
- blx01 cleanup done 13:0x UTC: builds and jit caches removed; logs/mp4s kept in /var/tmp/fasth3/t343.

## Blocked: delivery
ttp/ltx23-main-pr is at ae3469d0a26, not an ancestor of 2981ef5d2a9; `ttp push --own` never force-pushes.
Needs a user/coordinator decision: force-push 2981ef5d2a9 to ttp/ltx23-main-pr, e.g.
  git push --force-with-lease=ttp/ltx23-main-pr:ae3469d0a26 origin 2981ef5d2a9:refs/heads/ttp/ltx23-main-pr
then: gh pr edit 60209 --repo tenstorrent/tt-metal --body-file tmp/t343/body_new.md
