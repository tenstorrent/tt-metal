### What this does

Three opt-in settings for the LTX VAE decode (`LTX_VAE_FUSE_UNPATCH`, `LTX_VAE_FOLD_D2S`, `LTX_VAE_FUSE_RESIDUAL`), plus the `conv3d` options behind them. Each change sits behind its own setting, and all of them are off by default. With every setting off, main behaves as it does today.

| Setting | Default | What it does |
|---|---|---|
| `LTX_VAE_FUSE_UNPATCH=1` | off | `rgb_to_yuv` takes `input_patch_size` and reads the VAE's patchified `conv_out` output directly. This removes the separate reshape + permute (unpatchify) before YUV conversion. |
| `LTX_VAE_FOLD_D2S=1` | off | `conv3d` takes `output_depth_to_space=(p1, p2, p3)` and `output_trim_t_front`. The writer stores each channel group straight into its depth-to-space slot and drops the causal first frame. This replaces the upsampler's reshape + permute + reshape + slice. The upsampler uses it only when the channel blocking fits (`LTXCausalConv3d.can_fold_depth_to_space`). |
| `conv3d(output_depth_to_space=...)` | `(1, 1, 1)`, no trim | This is the op-level option behind `LTX_VAE_FOLD_D2S`. The default compiles the old write path unchanged. Validation rejects unsupported setups: groups that are not a multiple of 32 channels or don't nest with `C_out_block`, more than 8 groups per block, and padded-output mode. |
| `LTX_VAE_FUSE_RESIDUAL=1` | off | Each resnet block's second conv adds the skip tensor in its epilogue, replacing the separate `ttnn.add` over the whole activation. The block uses it only when the skip tensor fits (bf16, row-major, DRAM interleaved, unpadded tile-aligned channels; `LTXCausalConv3d.can_fuse_residual`) and otherwise keeps conv + add. |
| `conv3d(residual_tensor=...)` | `None` | This is the op-level option behind `LTX_VAE_FUSE_RESIDUAL`. The reducer's writer reads the block's residual rows into L1, and compute untilizes to bf16 and adds them before the write, the same rounding as conv3d followed by `ttnn.add`. Without it, no residual CB or code is compiled in. Validation requires bf16 input, residual and output, a DRAM interleaved row-major residual of the output's shape, and a DRAM-aligned `C_out_block`, and rejects padded output and depth-to-space. Its two CBs count in the L1 plan. When they would not fit L1 beside the plan the conv uses without them (they would overrun L1, eat the headroom kept for L1 tensors, or cost the blocking its L1 prefetch shard), `conv3d` runs without the residual and returns `ttnn.add(residual, output)`, the same result as the unfused path. This was found on a Blackhole 2x4 mesh, where the LTX VAE resnet conv (T10 H4 W8, `C_in_block` 64, `C_out_block` 128) lost its prefetch shard with the residual on. Without this fallback, that blocking in halo mode would run the fused conv on the direct reader, which ignores the halo buffer and zero-pads the H/W edges: wrong output at device boundaries, with no error. |

On the depth-to-space path only, `conv3d` also refuses `T_out_block * H_out_block * W_out_block` blockings that are not a multiple of 32 and are over 64. Those blockings overrun the vol2col CB ring and hang the device. Main's ring sizing has the same problem. I checked all 367 LTX blockings in `models/tt_dit/utils/conv3d.py` and none of them trips it. Other models' blockings are unproven, so the default path stays unguarded here.

### Why everything is off

Turning any of these on by default needs an A/B against main, for both speed and quality. Optimization work is paused right now, which blocks that A/B. So this PR only adds the switches.

Expected gain, inferred and not measured on this branch: about 0.23 s less VAE decode time for PR-2a and PR-2b together. That figure comes from earlier runs with clocks clamped to 900 MHz. Read it as a relative change, not an absolute time.

### Build and tests

- Local Release build (clang-20, ccache): passed at `ebd707f4019` (`./build_metal.sh --enable-ccache`, Release); head `25ed031ac8b` changes only a test file; `clang-format --dry-run -Werror` on the changed conv3d C++: clean
- CPU tests at `25ed031ac8b`, run with no device (`python -m pytest -c pytest.ini <exact files/ids>`):
  - `models/tt_dit/tests/unit/test_vae_ltx_fuse_residual.py` (new: flag defaults off; residual eligibility; with the flag off the block still runs conv2 then `ttnn.add`): 13 passed
  - `models/tt_dit/tests/unit/test_vae_ltx_fold_d2s.py` (flag defaults off; fold eligibility): passed
  - `models/tt_dit/tests/unit/test_yuv_d2h_patch_input.py`: passed (32 CPU tests in these three files)
- pre-commit on the changed files: passed
- Device test files collect cleanly on CPU (`pytest --collect-only` of `test_conv3d_residual.py`, 6 cases at `25ed031ac8b`, and `test_conv3d_depth_to_space.py`); they were not run
- **No device test ran at this head.** These device tests were added or extended but have not run:
  - `models/tt_dit/tests/unit/test_rgb_to_yuv_patch_input.py`, including the new `wide_rows=True` cases `(32, 2, 8)` and `(17, 6, 10)`
  - `models/tt_dit/tests/unit/test_conv3d_depth_to_space.py` (new): `conv3d(output_depth_to_space=...)` against reshape + permute of the default output, bit-exact, for `(2, 2, 2)` with and without the front-frame trim, `(1, 2, 2)`, several groups per `C_out_block` and a group spanning blocks. It also checks the refusals (untiled groups, padded output, a 5x4x4 vol2col ring overrun) and that 48- and 192-patch blockings still run. The 5x4x4 blocking is not run on the default output, since the default path is unguarded and would likely hang.
  - `models/tt_dit/tests/unit/test_conv3d_residual.py` (new): `conv3d(residual_tensor=...)` must equal conv3d followed by `ttnn.add` bit for bit, on the streaming path (one `C_in` block) and the reducer path (two `C_in` blocks, two `C_out` blocks), with full and partial H/W edge blocks. It also has `test_conv3d_residual_halo_falls_back`: halo-mode conv3d with a residual at the 2x4 blocking above and at a wider one, which must equal the plain halo conv plus `ttnn.add` bit for bit. Its halo buffer is random, so the case fails if the halo is dropped. An earlier version of that case, with an all-zero halo buffer, passed on a Blackhole galaxy (2x4 submesh) on the ltx-rt branch; this version has not run on a device.

### Left out, and why

- Deferred YUV assembly and audio overlap (ltx-rt 5cf825b01ea and 7f7497e0de2). Both build on the deferred/fused YUV path from #65292, which main doesn't have yet, and 7f7497e0de2 also flips a default. They wait until #65292 lands.
- The residual fusion's A/B script (`test_vae_ltx_fuse_residual_ab.py` from ltx-rt 98dd8fa26d3). It is timing tooling, which is paused.
- Default flips (ltx-rt 20b40f459a9, d2c3d298f96). They need the A/B above.
- A/B and timing tooling (ltx-rt 301f66f27ee, ad29a34c459) and a conv3d blocking retune (dad2d7a90cc). These are optimization work, which is paused.

[authored by AI]

🤖 Generated with [Claude Code](https://claude.com/claude-code)
