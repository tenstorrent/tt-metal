Task #1638, answer (07:00 EST 12-09): with fp32 on, the attention op's own error does not fall to the level of the authors' bf16 run. It reads 0.93 % at block 0 and 1.52 % at block 24, against 0.17 % for the authors' bf16 and 2.25 / 2.50 % for the base arm. That is above the task's 0.5 % line, so by its stop rule the kernel route is answered: my answer on starting the kernel change is no. No kernel work, no model code change and no camera clip was started. The choice now goes to the user.

**Each op's own error, %** (error at the op's own output against the float32 op on the same input)

| op | block 0 base | block 0 fp32 | block 0 authors' bf16 | block 24 base | block 24 fp32 | block 24 authors' bf16 |
|---|---|---|---|---|---|---|
| norm1 | 0.554 | 0.554 | 0.501 | 0.290 | 0.290 | 0.337 |
| to_q | 0.166 | 0.166 | 0.165 | 0.167 | 0.167 | 0.166 |
| to_k | 0.168 | 0.168 | 0.167 | 0.167 | 0.167 | 0.166 |
| to_v | 0.167 | 0.167 | 0.166 | 0.169 | 0.169 | 0.166 |
| RMSNorm + rotary, q | 0.238 | 0.238 | 0.300 | 0.233 | 0.233 | 0.274 |
| RMSNorm + rotary, k | 0.239 | 0.239 | 0.300 | 0.233 | 0.233 | 0.275 |
| **attention op (ring SDPA)** | **2.246** | **0.928** | **0.170** | **2.499** | **1.515** | **0.169** |
| to_out | 0.578 | 0.583 | not split | 0.361 | 0.360 | not split |
| gated residual | 0.229 | 0.229 | not split | 0.188 | 0.188 | not split |

**What each op adds at the output of the attention half, video rows, %**

| op | block 0 base | block 0 fp32 | block 0 authors' bf16 | block 24 base | block 24 fp32 | block 24 authors' bf16 |
|---|---|---|---|---|---|---|
| norm1 | 0.268 | 0.268 | 0.170 | 0.070 | 0.071 | 0.073 |
| to_q, to_k, to_v | 0.048 | 0.048 | 0.047 | 0.037 | 0.037 | 0.036 |
| RMSNorm + rotary | 0.218 | 0.218 | 0.279 | 0.093 | 0.094 | 0.096 |
| attention op | 1.690 | 0.451 | 0.044 | 0.651 | 0.389 | 0.036 |
| to_out + gated residual | 0.576 | 0.575 | 0.335 | 0.377 | 0.375 | 0.228 |
| the whole half | 1.779 | 0.912 | 0.451 | 0.773 | 0.638 | 0.265 |

fp32 changes one row only, the attention op. Its own error falls by 59 % at block 0 and 39 % at block 24, and it stays 5.5 and 9 times the authors' bf16 level.

**What holds the rest**

- Inside the attention half with fp32 on, two ops share the error above bf16. The attention op holds 47 % of it at block 0 and 63 % at block 24. to_out + gated residual holds 51 % and 37 %: it reads 0.575 / 0.375 % against 0.335 / 0.228 % for bf16, the same in both arms. to_out runs at HiFi2 with approximate mode on and has no switch. Every other op is at the bf16 level.
- With the attention op at the bf16 level the half would still read about 0.7 % (block 0) and 0.4 % (block 24) against 0.45 / 0.27 % for bf16, because of to_out + gated residual. This is an estimate: the ops' rows summed in squares.
- Across the model (whole-model table of task #1623, forward 0): fp32 lowers block 0 (2.14 to 1.45 %) but not blocks 2 to 16 (1.9-2.0 to 2.0-2.2 %). The error then grows in blocks 24 to 39 (5.1 to 3.5 % at block 24, 39.6 to 32.1 % at the peak, block 39) and the forward ends at 6.25 % against 4.13 % for the authors' bf16. A late block's error is mostly handed to it by the blocks before it (task #1609: 95 to 99.8 %), so no single late block holds it.

**Why no on the kernel change**

1. The fp32 arm already runs two of the change's three places in fp32, the running row sum and the logits, with the exact exp on top. The kernel code says so (tree [632e733c6260](https://github.com/tenstorrent/tt-metal/commit/632e733c6260), `ttnn/cpp/ttnn/operations/transformer/sdpa/device/ring_joint_sdpa_program_factory.cpp` lines 2525-2532: with `fp32_dest_acc_en` the row sum and Q.K^T buffers are Float32, the running output buffers stay bf16). The op is still at 0.93 / 1.52 %.
2. The one place left is the running output. The emulation of task #1623 gives bf16 there alone 1.16 / 1.11 %. That is the size of what is left at block 0, but it does not cover block 24's 1.52 %. So fp32 there may bring the op down; nothing shows that it reaches 0.17 %.
3. The camera: the full fp32 arm still slides (sign shift 34 / 0 / 12 px on seeds 42 / 43 / 45, base 33 / 4 / 46; 10 s start-picture clips, 1344x768, task #1623). And to_out + gated residual keeps the half above bf16 whatever the attention op does.
4. Seconds: the full fp32 arm costs 18.4 s more per 10 s clip, measured (22.21 to 40.61 s). A streaming-path kernel with fp32 in the three places is not measured. It lies between about +2 s (exact exp alone, estimated) and +18.4 s. My first estimate is +3 to +9 s per 10 s clip: in this arm the fp32 logits already forced the q chunk from 256 to 128 to fit L1.

**Not known**

- Anything beyond blocks 0 and 24, forward 0, seed 42 and every 8th row: forwards 1 to 5, other blocks, other seeds.
- How the fp32 arm's gain splits among fp32 accumulation, the exact exp, the other kernel and the smaller q chunk. The dump does not separate them.
- Whether fp32 for the running output too brings the op under 0.5 %, and whether it fits L1.
- Whether the camera holds even with the attention half at the bf16 level. The authors' bf16 on CPU holds it on seed 42 (0.05 px, 4 s clip, task #1536); no CPU clip exists for seeds 43 and 45. Tasks #1617 and #1612 point at Flash's few steps as part of the slide.

**The reference**

Forward 0 of Flash, seed 42, the 4 s hedgehog start-picture request (107 frames, 1344x768). Device dump on blx04: job 462 for the fp32 arm, job 437 for the base arm (task #1623). The fp32 arm ran all 25 attention calls with fp32 at (q, k) chunks 128x512; 256x512 does not fit L1 with fp32. CPU replay with the authors' code in float32 and in bf16 on f201's host CPUs, on the device's own inputs. Every 8th packed row: 4,362 of 34,892 (4,158 video, 45 audio, 159 text).

**If the user wants one more step** (not started, it needs a go)

One diagnostic arm on a test tree: the running output in fp32 too (one line in the kernel's factory, one build) and to_out at HiFi4 through a patch in the driver. Then the same op dump at blocks 0 and 24 and the camera on seeds 42 / 43 / 45. It says whether the camera holds once the device's attention half is at the bf16 level, which decides whether any precision work helps Flash's slide. Two device jobs under 600 s each and one build.

Files: `tt-project/t1638/ops-table-fp32.md` (the full table with audio and text rows), `tt-project/t1638/ops-fp32-b00.json`, `tt-project/t1638/ops-fp32-b24.json`, `tt-project/t1638/NOTES.md`.
