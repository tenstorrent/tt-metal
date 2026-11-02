### Summary
Turns on, by default, the LTX-2.3 distilled (8+3) speed gains that are bit-identical or quality-neutral. Rebased on main 14565689d1e, then merged with main 3c8681218b0 (2026-11-02). In `test_pipeline_distilled` 8+3 on BH Galaxy 4x8 the denoise stages drop by about 0.25 s, about 3% of the Total: Stage 1 denoise -0.11 s, Stage 2 denoise -0.14 s (tables below, warm gen #2). VAE decode, latent upsample and audio decode do not change. The rebased A/B ran with all chips clamped to 900 MHz, so its numbers are relative only.

The two mp4 export gains (AAC encode overlapped with the video encode, x264 ultrafast) run after the test fills its timing table, so the table below does not include them. Host bench for x264 ultrafast on 1080p, 145 frames: 0.15 s vs 0.65 s.

### Gains
| Commit | Change | Class | Evidence | Off switch |
|---|---|---|---|---|
| e2efcea16a1 | Fuse QK RoPE into the Q/K RMSNorm, keeping the BF16 rounding (`preserve_rope_rounding`). `rotary_embedding_llama` runs on active cores only | bit-identical | latents and mp4 unchanged on BH 4x8 (before the rebase) | `LTX_FUSE_QK_ROPE_PRESERVE_BF16=0`, `LTX_ROPE_ACTIVE_CORES_ONLY=0` |
| 0a6f0ebccf3 | Draw the seeded latent noise once, on a host thread | bit-identical | `test_ltx_seeded_noise.py` (CPU): same values as the global-seed draws | - |
| f26872c2664 | Traced stage 2 reuses the prompt that stage 1 persisted | bit-identical | same buffers, same data; `test_ltx_stage_prompts.py` | `LTX_S2_PROMPT_REUSE=0` |
| 3eb94707517 | Skip the V2A video pad-mask multiply under SP; ring SDPA already drops the padded K/V via `kv_logical_n` | bit-identical | md5-identical on BH; stage-2 block -0.29 ms | `LTX_V2A_SKIP_PAD_MUL=0` |
| 533c60ffa5d | Encode the mp4 AAC track alongside the video encode (export only) | bit-identical | same streams; `test_ltx_export_latency.py` | - |
| be3d6b2dc03 | Encode the mp4 at x264 ultrafast, crf 20 (was veryfast, crf 23) (export only) | quality-neutral | Y PSNR vs source rises from 45.6 to 47.9 dB. Main vs this PR after the rebase, decoded frames of gens #0-#2: PCC 0.9983-0.9988, PSNR 38.0-39.6 dB (the encoders differ; same values as before the rebase), stills look identical. **mp4 files are about 3.5x larger** (accepted) | - |

2ddbdbc5788 added a default-on mel-VAE decode trace and 2981ef5d2a9 reverts it: it saved only about 2 ms.

### Merge with main 3c8681218b0 (2026-11-02)
Head 8320e547935: merge commit 1dafeee87fd (`git merge origin/main`, no rebase) plus one test-stub fix. There were no textual conflicts. Main changed four of this PR's files in that time, all mechanical, and git kept both sides:
- `rotary_embedding_llama` device op: main's `buffer() != nullptr` -> `is_allocated()` (#62567) sits next to this PR's `active_cores_only` check.
- `rotary_embedding_llama` program factory: `range_args` now holds `ArgValue` (#62552). `test_rope_active_core_source.py` compiles that factory code against small stubs, so it gets one line, `using ArgValue = uint32_t;`. Without it the test fails to compile.
- `dit_fused_distributed_rmsnorm` reader and writer kernels: main's header split (#61991) and compute-API shim removal (#57797). This PR's added kernel code uses none of the removed APIs.

Nothing this PR turns on by default changed in the merge. **The merged head has not been re-run on device.** The timings and quality numbers below are from before the merge.

### Rebase onto main 14565689d1e
- `dit_fused_distributed_rmsnorm` (op, device op, program factory, nanobind): takes both main's `affine_tile_row_map` (#58676) and this PR's `preserve_rope_rounding`; the L1 budget counts both. The RoPE CBs moved from c_22..c_24 to c_23..c_25, since main uses c_22 for the tile-row map.
- `normalization.py` `DistributedRMSNorm.forward` passes both arguments.
- `rotary_embedding_llama` program factory: merged with main's head split (#59195); `active_cores_only` works per (seq, head) block. `test_rope_active_core_source.py` updated to match.

### Timing (unmodified standard test, warm gen #2, verbatim)
Command (same in both arms; bf16, seed 10, 8+3):
```
pytest "models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled" -k 4x8sp1tp0nl2_ring_is_fsdp0
```
blx01 (BH Galaxy 4x8), all chips clamped to 900 MHz AICLK (relative only). main = 14565689d1e, this PR = 2981ef5d2a9.

main, broker job 429:
```
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.55 s │
│ Stage 1 denoise                                                 │ 2.93 s │
│ Latent upsample                                                 │ 0.13 s │
│ Stage 2 denoise                                                 │ 3.38 s │
│ VAE decode                                                      │ 0.95 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.41 s │
└─────────────────────────────────────────────────────────────────┴────────┘
```
this PR, broker job 427:
```
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.55 s │
│ Stage 1 denoise                                                 │ 2.82 s │
│ Latent upsample                                                 │ 0.13 s │
│ Stage 2 denoise                                                 │ 3.24 s │
│ VAE decode                                                      │ 0.94 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.16 s │
└─────────────────────────────────────────────────────────────────┴────────┘
```
Excluding the Encoder row: main 7.86 s vs this PR 7.61 s. Gen #1 moved the same way (10.78 -> 10.51 s). Before the rebase, at full AICLK (1350 MHz), main 80b1cd689d0 jobs 210/214 vs this PR job 213 gave 5.96 / 6.00 s vs 5.77 s without the Encoder row.

### Checks
- On the merged head (CPU only): `test_rope_active_core_source.py`, `test_ltx_seeded_noise.py`, `test_ltx_stage_prompts.py` and `test_ltx_export_latency.py` pass (22 tests), and the LTX unit tests in `models/tt_dit/tests/unit/test_ltx_*.py` pass (27 tests). pre-commit passes on all changed files, `git diff --check` is clean and the changed .py files compile. CI builds the C++ changes.
- Before the merge: C++ build of this branch on blx01 passed, and the e2e test above passed in both arms.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

### Code owners
<!-- Tick to ping pending code owners on Slack (same as commenting /codeowners ping).
     Untick and tick again to re-ping. Leave unticked until the PR is ready for their review. -->
- [ ] Ping pending code owners

### CI Status
_Auto-generated on every push. Badges update live. Click a badge to filter runs by this branch._

- [![](https://github.com/tenstorrent/tt-metal/actions/workflows/sanity-tests.yaml/badge.svg?branch=ttp/ltx23-main-pr)](https://github.com/tenstorrent/tt-metal/actions/workflows/sanity-tests.yaml?query=branch:ttp/ltx23-main-pr)
- [![](https://github.com/tenstorrent/tt-metal/actions/workflows/runtime-sanity-tests.yaml/badge.svg?branch=ttp/ltx23-main-pr)](https://github.com/tenstorrent/tt-metal/actions/workflows/runtime-sanity-tests.yaml?query=branch:ttp/ltx23-main-pr)
- [![](https://github.com/tenstorrent/tt-metal/actions/workflows/tt-metal-l2-nightly.yaml/badge.svg?branch=ttp/ltx23-main-pr)](https://github.com/tenstorrent/tt-metal/actions/workflows/tt-metal-l2-nightly.yaml?query=branch:ttp/ltx23-main-pr)
- [![](https://github.com/tenstorrent/tt-metal/actions/workflows/all-model-tests.yaml/badge.svg?branch=ttp/ltx23-main-pr)](https://github.com/tenstorrent/tt-metal/actions/workflows/all-model-tests.yaml?query=branch:ttp/ltx23-main-pr)
- [![](https://github.com/tenstorrent/tt-metal/actions/workflows/t3000-tests.yaml/badge.svg?branch=ttp/ltx23-main-pr)](https://github.com/tenstorrent/tt-metal/actions/workflows/t3000-tests.yaml?query=branch:ttp/ltx23-main-pr)
- [![](https://github.com/tenstorrent/tt-metal/actions/workflows/galaxy-tests.yaml/badge.svg?branch=ttp/ltx23-main-pr)](https://github.com/tenstorrent/tt-metal/actions/workflows/galaxy-tests.yaml?query=branch:ttp/ltx23-main-pr)

