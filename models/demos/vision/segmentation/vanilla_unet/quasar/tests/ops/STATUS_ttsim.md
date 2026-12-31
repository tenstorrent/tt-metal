# Vanilla UNet Quasar per-op tests on ttsim

All 34 cases: 34 passed, 0 xfail, 0 failed, 0 skipped, 0 not run.
Last run: 2026-12-31, commit 182c02402fc6 + uncommitted changes in quasar/, ttsim d93a4c5e (libttsim.so built 2026-12-31 11:54 UTC), grid end 3,2, `-k test_conv2d and builder_668-device_params0`, 1 cases; the others keep their result from an earlier run.

- passed: the device output matches the host output.
- xfail: the device op raised the error it raised in the recorded run, a known Quasar gap.
- failed: the device op raised another error, or its output differs from the host's.
- skipped: not run on the device; the generated tests skip an op, or a call whose sites are all, in `VANILLA_UNET_HOST_OPS`.
- not run: no result, the run was killed or crashed before the case (ttsim aborts the process on
  an unsupported feature).

Cases per op. The op is the ttnn op the cases called: the Quasar fork (`ttnn.experimental.quasar.*`) where the build has one, else mainline ttnn; two of them: the cases ran on different builds.

| op | passed | xfail | failed | skipped | not run |
|---|---|---|---|---|---|
| [ttnn.concat](test_concat.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.conv2d](test_conv2d.py) | 16 |  |  |  |  |
| [ttnn.experimental.quasar.conv_transpose2d](test_conv_transpose2d.py) | 4 |  |  |  |  |
| [ttnn.experimental.quasar.linear](test_linear.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) | 4 |  |  |  |  |
| [ttnn.permute](test_permute.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 4 |  |  |  |  |
