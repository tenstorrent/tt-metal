# t608: LTX-2.3 speed gains vs main, and the PRs to bring them to main (2026-11-12 PST)

Answers user #494: "how much speed does 60209 gain? is that the only speed gains we have vs main? They should all be
pred to main." This is a plan from existing records only. No device jobs, builds or measurements ran.

Refs read: origin/main 0de8c7f3aad (2026-11-08), ltx-rt 85b0c0db242, ttp/t48-ltx25-integrated 1cbd0714a00,
PR 60209 branch ttp/ltx23-main-pr e89fcffc655. Sources: t428/report/pair1.md and pair2.md,
CLASSIFICATION.md v2 (#506, branch ttp/t296-ltx23-gain-classification), t372/FINAL.md, t581/pr60209-body.md,
commit messages.

**Clamp:** every blx01 number below is from the 900 MHz clock clamp. It is **relative only** (user #230) and is
marked "clamp". Run-to-run noise is about 0.05 s per stage. The standard test is the 8+3 distilled pipeline,
1080p, 145 frames, on 4x8 (`test_pipeline_ltx_distilled.py::test_pipeline_distilled`).

## 1. What PR 60209 gains

| Measure | main | PR 60209 | Gain | Source |
|---|---|---|---|---|
| Total, clamp | 8.08 s | 7.86 s | -0.22 s (2.7%) | #428 pair 2, jobs 930/933, PR at 2981ef5d2a9 |
| Total without encoder row, clamp, rebased | 7.86 s | 7.61 s | -0.25 s | jobs 429/427 |
| Total without encoder row, full clock 1350 MHz, pre-rebase | 5.96 / 6.00 s | 5.77 s | about -0.2 s (about 3%) | jobs 210/214 vs 213. Not clamped. |
| mp4 export (outside the timing table) | 0.65 s | 0.15 s | about -0.5 s | x264 ultrafast, host bench |

Most of the table gain is stage 2 (-0.16 s). The rest is within noise. The 6 gains in the PR are 5 bit-identical
changes (QK-RoPE fusion, seeded noise drawn on a host thread, stage-2 prompt reuse, V2A mask skip, AAC encoded
alongside the video) plus x264 ultrafast crf 20, which is quality-neutral but makes the mp4 about 3.5x larger. The
merged PR head has not been re-run on device.

## 2. It is not the only gain: the full list vs main

On the same test, t48 runs 7.18 s against main's 8.12 s (clamp, #428 pair 1: main 3ba039aee20 vs t48
1c5a2127400). That is -0.94 s, of which PR 60209 holds about -0.22 s. About -0.68 s more is on our branches:

| Gain | Commits (all on ltx-rt and t48, none on main) | Stage gain, clamp | Class | Owner | Where now |
|---|---|---|---|---|---|
| On-device YUV export by default, plus the wide_rows fix for clips over 32 frames | 84538e83ee6, 73feec17564 (local branch ttp/t509-pr-60209-on-device-yuv-export-default-wi; not pushed) | VAE 0.94 -> 0.70-0.72 s (-0.22 to -0.24) | b: yuv420p PSNR 53.4-55.0 dB vs the float path, 5 seeds (#446) | FastH3 (#509, review #510 passed) | no PR. #512 delivery held by #335 |
| Conv VAE trims (exact shard, T-pad fold, W-mask fold, halo-only reader, blockings) and the t372 conv VAE fusions (see below) | row 13: 83c11ee2b34 07a5df97490 1968790b040 558c15e0b97 0e1a2585b17 2fbc74d9567 e21bcbad8d9 ce356b8815a f5ac9ecaa72 64571a953b2 7e25dc0dbad ac892b57003 (+11cdcb2caea, Noble Woodall); t372: 09a77e41d58 98dd8fa26d3 ba3636df5ee 8bf9dfab414 301f66f27ee 24043bae1ba 20b40f459a9 d2c3d298f96 dad2d7a90cc ad29a34c459 5cf825b01ea 7f7497e0de2 1c5a2127400 | VAE about -0.23 s for both together (what is left of the t48 VAE gap after the YUV export) | a vs ltx-rt (md5-identical); **c vs main** (never compared with main's VAE) | FastH3 | no PR |
| Fused RMSNorm+AdaLN (`LTX_FUSE_NORM_ADALN`) | aef81cd4a10 (opt-in), f6b806516cc (on by default) | stage 2 likely -0.1 to -0.16 s (the only default-on DiT difference left between t48 and the PR; not measured alone) | c | FastH3 | no PR |
| Latent stats off by default (logging only) | 4194cd98852 (on top of 925e11369b4) | about 0.017 s per generation (~7 ms after stage 1 + ~10 ms after stage 2, from the commit's estimate), unmeasured | a | FastH3 | no PR |

The t372 fusions in detail. They were measured on the LTX-2.5 conv VAE weights, which use the same `vae_ltx.py`
module as 2.3. Clamp numbers, bit-identical vs t48:
- conv_out unpatchify fused into rgb_to_yuv: decode 0.621 -> 0.516 s (job 466).
- Fused YUV output path by default: VAE row 0.55 -> 0.51 s (jobs 504/510).
- YUV frame assembly moved to the export worker: VAE 0.50 -> 0.46 s, Total 7.23 -> 7.20 s (jobs 538/581).
- Depth-to-space from the conv3d writer: 582.1 -> 570.7 ms.
- Residual add in the conv3d epilogue, and T_out_block 2: no separate number found.
- 1c5a2127400: a hang guard, no speed.

## 3. Proposed draft PRs to main (largest standalone gain first)

The trial merges and cherry-picks ran on 2026-11-11 PST, read-only, in a scratch worktree that has since been removed.
- PR 60209's branch merges current main cleanly.
- The t48 branch has 46 conflicted files against main, and ltx-rt has 31.
- So everything except PR-1 is a port onto main, not a cherry-pick.

### PR-1: on-device YUV export on by default (+ wide_rows fix for clips over 32 frames)
- Commits: 84538e83ee6, 73feec17564. Both cherry-pick cleanly onto origin/main 0de8c7f3aad, and onto the PR 60209 head.
- Default: **on**. It is class b with evidence (5 seeds, 53.4-55.0 dB). It switches on only where the VAE shards H
  on mesh axis 0 and W on axis 1, single host. Multi-host stays opt-in. `LTX_YUV_EXPORT=0` restores the old path.
- Depends on: nothing. Main already has the YUV export code; this PR changes the default and fixes wide_rows.
- Gain: VAE decode -0.22 to -0.24 s, clamp (jobs 950/951, 963).
- Unverified: not re-run on main's current head, and no full-clock number.

### PR-2: conv VAE trims + conv VAE fusions, opt-in
- Commits: row 13 and the t372 list above, minus the tooling and notes files (tmp/, NOTES.md).
- Default: **off** (class c vs main). Each piece has its own flag: LTX_VAE_EXACT_SHARD, LTX_VAE_FOLD_TIME_PAD,
  the W-mask fold, the halo-only reader, the blockings, the unpatchify fusion and LTX_VAE_FUSE_RESIDUAL.
  Turning it on needs an A/B against main's VAE. That is a new measurement, so it waits for the #335 pause to lift.
- Depends on: not on PR-1 (corrected by #630). 5cf825b01ea (export-worker YUV assembly) and 7f7497e0de2 (its
  default flip) build on the ltx-rt export-worker commits 63902277007 (LTX_ASYNC_EXPORT), e6911ab558c and
  5e4e0cd643a (LTX_AUDIO_OVERLAP), 214e3a6e81d (fused yuv_planes_to_host defer) and e823d13b945 (timing support).
  Main's YUV export code works with the flag set, without PR-1's default.
- Conflicts:
  - Row 13 sits on about 20 earlier ltx-rt `vae_ltx.py` commits (DiffVAE merge, traced pipeline, YUV tail), so
    the first commit does not apply to main.
  - Shared C++ also changed on main since 2026-09-29: conv3d program factory 4 times, neighbor_pad_async 2 times,
    rgb_to_yuv 2 times, yuv_d2h.py 3 times.
  - This is the largest PR. It needs op tests for conv3d (residual, depth-to-space, ring guard),
    neighbor_pad_async (logical_w) and rgb_to_yuv (patchified input), and a C++ build.
- Gain: VAE about -0.23 s for the whole group, clamp, inferred from the stage gap and never measured on main.
  11cdcb2caea (Noble Woodall's halo CCL routing) is probably already on main as the halo VAE. Check before porting.
- Could split into PR-2a (row 13 trims) and PR-2b (t372 fusions) if reviewers want smaller PRs.

### PR-2c: export worker, opt-in (#630)
- Commits: 63902277007 -> 2097b11431e (LTX_ASYNC_EXPORT: mp4 video track encoded on a worker thread);
  e6911ab558c + 5e4e0cd643a -> b5ae9d64b7e (LTX_AUDIO_OVERLAP: the conv VAE returns a DeferredYuvPlanar built on
  main's existing `fast_device_to_host_yuv(defer=True)`, and the worker assembles the frames). Branch
  ttp/t630-draft-pr-2c-to-main-port-the-export-work from main 0de8c7f3aad; draft PR https://github.com/tenstorrent/tt-metal/pull/65339 (head b5ae9d64b7e).
- Default: both flags **off**; the mp4 is byte-identical to the serial export (CPU tests).
- Left out: 7f7497e0de2 (default flip, needs an A/B: #335 pause); 5cf825b01ea's fused part, 214e3a6e81d and
  e823d13b945 (they patch the fused unpatchify path, which is PR-2b 65295 and not on main yet).
- Gain: the t372 'YUV frame assembly moved to the export worker' line above (VAE 0.50 -> 0.46 s, jobs 538/581),
  measured on ltx-rt with audio overlap on; relative only, not re-measured on main.

### PR-3: fused RMSNorm+AdaLN, opt-in
- Commit: aef81cd4a10. It cherry-picks cleanly onto origin/main and onto the PR 60209 head. It is Python only.
- Default: **off**. The default-on commit f6b806516cc stays out: class c, it needs A/B-12, and it conflicts with
  main in 1 hunk.
- Gain: stage 2 likely -0.1 to -0.16 s, clamp, inferred and not measured alone.

### PR-4: latent stats behind a flag (logging only)
- Commits: hand-port the stats part of 925e11369b4 and 4194cd98852. Both conflict on main (8 and 6 hunks), and
  main has no per-step syncs left to drop.
- Default: stats **off** (class a: logging only, output unchanged).
- Gain: about 0.017 s per generation (~7 ms + ~10 ms), unmeasured. It is small, so it may be better folded into another PR.

## 4. Excluded, and why
- Turbo and H3 work, including #531 (H3 Turbo pipeline): paused by user #335.
- LTX-2.5 DiffVAE and neighborhood attention (James Lee, Jonathan Su, Noble Woodall): on hold and owned by
  others. Main has no LTX-2.5, Gemma-4 or DiffVAE code, so LTX-2.5-only work has no target there.
- 8-bit `LTX_QUANT=all_bf8_lofi` and stage 2 cut from 3 to 2 steps: they degrade quality (#435/#444, #190).
- Audio VAE/BWE traces (rows 8 and 9: main already traces them or never evicts) and the mel-VAE trace (about 2 ms,
  dropped by 2981ef5d2a9): no gain on main 4x8. The gated-residual fold (row 11) and the gate fold into QKV
  (a613d669eef) are already on main.
- Turning on PR-2 and PR-3 by default: each needs a new A/B vs main, which the #335 pause bans for now.
- The t372 rejected levers (LoFi, vol2col row ring, norm+SiLU fold, blocking sweep): not gains.
- ltx-rt-only portrait conv3d blockings and Euler-tail trace 2a19f8fab08: not in the classification and not on the
  standard 1080p test. Main already runs a traced on-device Euler step. Not proposed.

## 5. Not checked
- GitHub: the list of the user's open PRs, and whether any open PR from others overlaps (conv3d, neighbor_pad_async,
  rgb_to_yuv). The `ttp gh-queue` call was queued (exit 75) and gh on blx04 stays logged out.
- No number above was re-measured on current main or on the 60209 head.
