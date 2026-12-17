# Vanilla UNet Quasar per-op tests on ttsim

All 34 cases: 30 passed, 0 xfail, 4 failed, 0 skipped, 0 not run.
Last run: 2026-12-17, commit e443980929b + uncommitted changes in quasar/, ttsim 7e1b7027 (libttsim.so built 2026-12-17 11:17 UTC), grid end 3,2, `-k test_max_pool2d`, 4 cases; the others keep their result from an earlier run.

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
| [ttnn.experimental.quasar.max_pool2d](test_max_pool2d.py) |  |  | 4 |  |  |
| [ttnn.permute](test_permute.py) | 1 |  |  |  |  |
| [ttnn.experimental.quasar.to_memory_config](test_to_memory_config.py) | 4 |  |  |  |  |

## Triage

The causes of the failed, xfail and not run cases, one row each, with the cases it covers. Area is where the cause lies, and so who fixes it: ttsim, ttnn op, LLK, tt-metal runtime, port; from [triage.json](triage.json), untriaged where no entry matches, suspected where an entry is not verified ([README, Triage](README.md#triage)).

| # | area | cases | ops | cause and fix |
|---|---|---|---|---|
| 1 | ttnn op (suspected) | 4 | max_pool2d | A 2x2 window (4 sticks) gives the input tile a face_r_dim of 4 (pool_multi_core_program_factory.cpp rounds the window up to a power of 2, not to 16): an 8x32 tile, which the Quasar reduce-col strided tilize does not take (it needs a full 32x32 tile, as the factory's own comment states). Only the first face column of each tile pair comes out right: channels 0-15 (C=32), 0-15 and 32-47 (C=64); the rest are 0 or stale values. Windows of 9 and 16 (face_r_dim 16) are right, and the same op is right on Blackhole. Fix: In the Quasar pool factory, give the input tile face_r_dim 16 for every window up to 16 (the in_cb page is already padded to a full tile and its padding rows hold the pool identity). |

## Cases

Failed, xfail and not run cases. The case links to its pytest.param, the call site to the model line it records; why is the device error or the mismatch; # is the cause's row in Triage.

| op | case | call site | result | why | area | # |
|---|---|---|---|---|---|---|
| ttnn.experimental.quasar.max_pool2d | [model_136](test_max_pool2d.py#L21) | [model.py:136](../../tt/model.py#L136) | failed | AssertionError: output 0: max diff 2.703, max host value 2.703 | ttnn op (suspected) | 1 |
| ttnn.experimental.quasar.max_pool2d | [model_136_2](test_max_pool2d.py#L55) | [model.py:136](../../tt/model.py#L136) | failed | AssertionError: output 0: max diff 2.625, max host value 2.844 | ttnn op (suspected) | 1 |
| ttnn.experimental.quasar.max_pool2d | [model_136_3](test_max_pool2d.py#L89) | [model.py:136](../../tt/model.py#L136) | failed | AssertionError: output 0: max diff 2.422, max host value 2.672 | ttnn op (suspected) | 1 |
| ttnn.experimental.quasar.max_pool2d | [model_136_4](test_max_pool2d.py#L123) | [model.py:136](../../tt/model.py#L136) | failed | AssertionError: output 0: max diff 2.656, max host value 2.656 | ttnn op (suspected) | 1 |
