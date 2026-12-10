# FastH3's exabox jobs

Written by `tt-project/exabox/submit.sh` from the cluster's records (`/data/smarton/fasth3/alloc.log` and `sacct`);
do not edit by hand. Times are America/Los_Angeles. Every job is one whole node, taken by sbatch and ended by itself.

The node: `--node auto` is the default and is right for every job whose files are under /data/smarton/fasth3/ (all of
ours: every node mounts it). Name a node only to compare a number with an earlier job on that node. Our scoring
jobs wait for our pending device jobs that ask for the same node (EXABOX.md, order among our own jobs).
Since 2026-12-08 (task 1516) every job goes to partition bh_wan_machines, on one of its eight nodes
bh-glx-120-b0{2,3,4,5}u{02,08}: the toolkit refuses any other partition or node with exit 75. Rows of other
partitions below are from before that day; that lane is withdrawn.

| job | node | partition | kind | start | end | state | purpose |
|---|---|---|---|---|---|---|---|
| 239740 | bh-glx-120-a08u02 | bh_wan_machines | build | never started | - | CANCELLED exit=0:54 (cancelled by us: still pending after 60s) | build for: t778 first build of t764-sol-10eros-tip f5a3c0431f34 and page-cache prewarm |
| 239880 | bh-glx-110-a06u08 | bh_sc36_6 | build | 11-26 23:10:01 PST | 11-26 23:13:49 PST | FAILED rc=20 | build for: t778 build + 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 239902 | bh-glx-110-a06u08 | bh_sc36_6 | build | 11-26 23:27:01 PST | 11-26 23:31:52 PST | COMPLETED rc=0 | build for: t778 build + 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 239948 | bh-glx-110-a06u08 | bh_sc36_6 | device | 11-26 23:32:31 PST | 11-26 23:41:28 PST | FAILED rc=75 | t778 build + 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 239960 | bh-glx-110-a06u08 | bh_sc36_6 | device | 11-26 23:42:06 PST | 11-26 23:42:39 PST | FAILED rc=1 | t778 build + 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 240022 | bh-glx-110-a06u08 | bh_sc36_6 | build | 11-27 00:26:36 PST | 11-27 00:37:24 PST | COMPLETED rc=0 | build for: t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240036 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 00:32:02 PST | 11-27 00:41:03 PST | FAILED rc=75 | t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 240043 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:39:31 PST | 11-27 00:41:43 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240045 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 00:41:15 PST | 11-27 00:50:17 PST | FAILED rc=75 | t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 240047 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:41:50 PST | 11-27 00:43:50 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240049 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:43:55 PST | 11-27 00:45:21 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240052 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:45:31 PST | 11-27 00:47:01 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240054 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:47:05 PST | 11-27 00:48:05 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240057 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:48:10 PST | 11-27 00:49:19 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240058 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:49:30 PST | 11-27 00:51:07 PST | FAILED rc=75 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240062 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 00:50:23 PST | 11-27 00:59:25 PST | FAILED rc=75 | t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 240067 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 00:51:20 PST | 11-27 00:53:15 PST | COMPLETED rc=0 | t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240084 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 00:59:32 PST | 11-27 01:08:37 PST | FAILED rc=75 | t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 240095 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 01:08:40 PST | 11-27 01:15:27 PST | COMPLETED rc=0 | t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
| 240124 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 01:35:26 PST | 11-27 01:46:23 PST | COMPLETED rc=0 | build for: t794 Sol 10 s repeatability: cause and fix |
| 240131 | bh-glx-120-a07u02 | bh_wan_machines | build | 11-27 01:39:50 PST | 11-27 01:43:28 PST | COMPLETED rc=0 | build for: t791 batched: 10 s zone profiles with SwiGLU zones, row-parallel to out, bfp8 on the wire, FF up without SwiGLU |
| 240136 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 01:43:40 PST | 11-27 01:50:38 PST | FAILED rc=75 | t791 batched: 10 s zone profiles with SwiGLU zones, row-parallel to out, bfp8 on the wire, FF up without SwiGLU |
| 240141 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 01:46:23 PST | 11-27 01:57:43 PST | COMPLETED rc=0 | build for: t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240144 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 01:57:43 PST | 11-27 02:07:22 PST | COMPLETED rc=0 | build for: t789 low-res first steps spike: 6 s dense, k=0/1/2 alternating in one job, 5 seeds, 8 and 4 forwards |
| 240145 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 01:50:38 PST | 11-27 01:59:32 PST | FAILED rc=75 | t794 Sol 10 s repeatability: cause and fix |
| 240152 | bh-glx-120-a07u02 | bh_wan_machines | build | 11-27 01:59:32 PST | 11-27 02:08:44 PST | COMPLETED rc=0 | build for: t789 low-res first steps: 10 s Sol rows, k=0/1/2 alternating in one job, 3 seeds, 4 and 8 forwards |
| 240153 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 02:08:44 PST | 11-27 02:15:28 PST | FAILED rc=75 | t791 batched: 10 s zone profiles with SwiGLU zones, row-parallel to out, bfp8 on the wire, FF up without SwiGLU |
| 240160 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 02:07:22 PST | 11-27 02:16:02 PST | COMPLETED rc=0 | build for: t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240166 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 02:16:02 PST | 11-27 02:24:53 PST | FAILED rc=75 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240177 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 02:15:28 PST | 11-27 02:24:28 PST | FAILED rc=75 | t794 Sol 10 s repeatability: cause and fix |
| 240180 | bh-glx-120-a07u02 | bh_wan_machines | build | 11-27 02:24:28 PST | 11-27 02:33:39 PST | COMPLETED rc=0 | build for: t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240184 | bh-glx-120-a07u08 | bh_wan_machines | build | never started | - | CANCELLED exit=0:0 | build for: t767 sparse ring SDPA: tau 100 floor split, same-job A/B of the first kernel cut, nightly sparse tests |
| 240189 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 02:24:54 PST | 11-27 02:25:03 PST | FAILED rc=3 | t790 10Eros-Max at 4 forwards dense, 6 s and 10 s, 5 seeds each, one model load |
| 240190 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 02:25:03 PST | 11-27 02:34:36 PST | COMPLETED rc=0 | build for: t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240196 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 02:34:36 PST | 11-27 02:43:45 PST | FAILED rc=75 | t789 low-res first steps spike: 6 s dense, k=0/1/2 alternating in one job, 5 seeds, 8 and 4 forwards |
| 240202 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 02:33:39 PST | 11-27 02:42:38 PST | FAILED rc=75 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 alternating in one job, 3 seeds, 4 and 8 forwards |
| 240206 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 02:42:38 PST | 11-27 02:49:14 PST | FAILED rc=6 | t791 batched: 10 s zone profiles with SwiGLU zones, row-parallel to out, bfp8 on the wire, FF up without SwiGLU |
| 240207 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 02:43:45 PST | 11-27 02:53:04 PST | FAILED rc=75 | t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240214 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 02:49:14 PST | 11-27 02:56:38 PST | FAILED rc=75 | t794 Sol 10 s repeatability: cause and fix |
| 240215 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 02:53:04 PST | 11-27 02:59:39 PST | FAILED rc=75 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240290 | bh-glx-120-a07u02 | bh_wan_machines | build | 11-27 02:56:38 PST | 11-27 03:07:00 PST | COMPLETED rc=0 | build for: t772 Sol arms on 10Eros-Max, batched (eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1) |
| 240294 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 02:59:39 PST | 11-27 03:15:50 PST | COMPLETED rc=0 | build for: t772 Sol arms on 10Eros-Max, batched (eros8:158:dense+d2+tau05+all,eros4:158:dense+hf+tau05+all) |
| 240296 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:15:50 PST | 11-27 03:21:57 PST | FAILED rc=75 | t792 VAE-only decode, one model load: clip assembly after vs beside the decode, idle and loaded host, tile overlap 64 vs 32, 10 s and 6 s |
| 240298 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:07:00 PST | 11-27 03:16:16 PST | FAILED rc=75 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240299 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:21:58 PST | 11-27 03:29:13 PST | FAILED rc=75 | t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240304 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:16:16 PST | 11-27 03:17:33 PST | CANCELLED exit=0:0 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 alternating in one job, 3 seeds, 4 and 8 forwards |
| 240309 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | CANCELLED exit=0:0 | t789 low-res first steps spike: 6 s dense, k=0/1/2 alternating in one job, 5 seeds, 8 and 4 forwards |
| 240329 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:29:14 PST | 11-27 03:35:51 PST | FAILED rc=75 | t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240455 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:35:51 PST | 11-27 03:43:06 PST | FAILED rc=75 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240550 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:17:52 PST | 11-27 03:27:05 PST | FAILED exit=75:0 | t772 Sol arms on 10Eros-Max, batched (eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1) |
| 240575 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:43:06 PST | 11-27 03:52:19 PST | FAILED rc=75 | t772 Sol arms on 10Eros-Max, batched (eros8:158:dense+d2+tau05+all,eros4:158:dense+hf+tau05+all) |
| 240577 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:27:05 PST | 11-27 03:35:55 PST | FAILED rc=75 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240588 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | CANCELLED exit=0:0 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 240589 | bh-glx-120-a07u02 | bh_wan_machines | device | never started | - | CANCELLED exit=0:0 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
| 240592 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:35:55 PST | 11-27 03:36:41 PST | COMPLETED rc=0 | t792 VAE-only decode, one model load: clip assembly after vs beside the decode, idle and loaded host, tile overlap 64 vs 32, 10 s and 6 s |
| 240595 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:52:19 PST | 11-27 03:57:07 PST | FAILED rc=75 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 240596 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:36:41 PST | 11-27 03:42:44 PST | FAILED rc=75 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
| 240600 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:42:44 PST | 11-27 03:47:57 PST | COMPLETED rc=0 | t800 batched dense 6 s: 3 seeds x 2 repeats in one model load |
| 240601 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:47:57 PST | 11-27 03:54:13 PST | FAILED rc=75 | t772 Sol arms on 10Eros-Max, batched (eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1) |
| 240607 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 03:57:07 PST | 11-27 04:02:25 PST | FAILED rc=75 | t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240611 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:02:25 PST | 11-27 04:10:25 PST | FAILED rc=75 | t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240612 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 03:54:13 PST | 11-27 04:01:12 PST | FAILED rc=75 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240620 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:01:12 PST | 11-27 04:10:12 PST | FAILED rc=75 | t800 test on a new tree: build by copy (no build job) and the kernel cache per build key |
| 240621 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 04:10:25 PST | 11-27 04:20:51 PST | COMPLETED rc=0 | build for: t806 FF up zones for the math thread's un-zoned time (10 s, 10 s LoFi diagnostic, 6 s) |
| 240622 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:10:12 PST | 11-27 04:18:05 PST | FAILED rc=75 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
| 240623 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:20:51 PST | 11-27 04:28:21 PST | FAILED rc=75 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240643 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:28:21 PST | 11-27 04:33:28 PST | FAILED rc=6 | t772 Sol arms on 10Eros-Max, batched (eros8:158:dense+d2+tau05+all,eros4:158:dense+hf+tau05+all) |
| 240646 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:18:05 PST | 11-27 04:27:22 PST | FAILED rc=75 | t772 Sol arms on 10Eros-Max, batched (eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1) |
| 240650 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:33:28 PST | 11-27 04:41:25 PST | FAILED rc=75 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 240657 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:27:22 PST | 11-27 04:34:49 PST | FAILED rc=75 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240658 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:34:49 PST | 11-27 04:41:31 PST | FAILED rc=75 | t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240666 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:41:31 PST | 11-27 04:46:28 PST | COMPLETED rc=0 | t800 test on a new tree: build by copy (no build job) and the kernel cache per build key |
| 240668 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:41:25 PST | 11-27 04:45:57 PST | FAILED rc=75 | t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240675 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:46:28 PST | 11-27 04:54:14 PST | FAILED rc=75 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
| 240678 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:45:57 PST | 11-27 04:54:35 PST | FAILED rc=75 | t806 FF up zones for the math thread's un-zoned time (10 s, 10 s LoFi diagnostic, 6 s) |
| 240683 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:54:14 PST | 11-27 05:03:37 PST | FAILED rc=6 | t772 Sol arms on 10Eros-Max, batched (eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1) |
| 240684 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:54:35 PST | 11-27 05:01:17 PST | FAILED rc=75 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240694 | bh-glx-120-a09u02 | bh_wan_machines | device | 11-27 04:33:42 PST | 11-27 04:42:53 PST | FAILED rc=124 | t800 stage job: the first job of ours on bh-glx-120-a09u02 (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node |
| 240695 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 05:03:37 PST | 11-27 05:10:32 PST | FAILED rc=75 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240708 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 05:01:17 PST | 11-27 05:08:17 PST | COMPLETED rc=0 | t800 batched job on a07u08: dense 6 s, seeds 0-2 x 2 reps in one model load, weights and kernel cache reused (o124 receipt) |
| 240727 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 05:08:17 PST | 11-27 05:13:03 PST | FAILED rc=75 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 240728 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 05:10:32 PST | 11-27 05:17:51 PST | FAILED rc=75 | t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240741 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | CANCELLED exit=0:0 | t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240759 | bh-glx-120-a09u02 | bh_wan_machines | device | 11-27 04:53:49 PST | 11-27 04:57:21 PST | COMPLETED rc=0 | t800 cold-start step for bh-glx-120-a09u02, no device use: read the weights and kernel caches into its page cache |
| 240760 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 05:17:51 PST | 11-27 05:23:33 PST | FAILED rc=75 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
| 240763 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 05:13:03 PST | 11-27 05:19:31 PST | FAILED rc=75 | t806 FF up zones for the math thread's un-zoned time (10 s, 10 s LoFi diagnostic, 6 s) |
| 240766 | bh-glx-120-a09u02 | bh_wan_machines | device | 11-27 04:57:40 PST | 11-27 04:58:34 PST | CANCELLED exit=0:0 | t800 stage job: the first device job of ours on bh-glx-120-a09u02 after its cold-start step (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node |
| 240781 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 05:19:31 PST | 11-27 05:25:56 PST | FAILED rc=75 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240788 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 05:23:33 PST | 11-27 05:30:29 PST | FAILED rc=75 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240828 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 05:25:56 PST | 11-27 05:34:20 PST | FAILED rc=75 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 240834 | bh-glx-120-a09u08 | bh_wan_machines | device | 11-27 05:13:50 PST | 11-27 05:13:50 PST | FAILED rc=32 | t800 pre-check of bh-glx-120-a09u08, seconds, no device use: free hugepages, memory, load |
| 240835 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 05:14:12 PST | 11-27 05:14:19 PST | COMPLETED rc=0 | t800 pre-check of bh-glx-120-a06u08, seconds, no device use: free hugepages, memory, load |
| 240838 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 05:15:06 PST | 11-27 05:16:12 PST | FAILED rc=75 | t800 cold-start step for bh-glx-120-a06u08, no device use: read the weights and kernel caches into its page cache |
| 240873 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 05:16:24 PST | 11-27 05:20:06 PST | COMPLETED rc=0 | t800 cold-start step for bh-glx-120-a06u08, no device use: read the weights and kernel caches into its page cache |
| 240877 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 05:27:38 PST | 11-27 05:27:46 PST | FAILED rc=5 (moved from bh-glx-120-a07u02 while pending, by t800) | t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240881 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 05:20:30 PST | 11-27 05:26:40 PST | COMPLETED rc=0 | t800 stage job: the first device job of ours on bh-glx-120-a06u08 after its pre-check and cold-start step (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node |
| 240886 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 05:30:30 PST | 11-27 05:35:02 PST | COMPLETED rc=0 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
| 240903 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 05:34:21 PST | 11-27 06:03:33 PST | FAILED rc=75 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 241308 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 06:34:12 PST | 11-27 06:34:39 PST | FAILED rc=1 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 241392 | bh-glx-120-a07u08 | bh_wan_machines | build | 11-27 07:18:33 PST | 11-27 07:23:21 PST | COMPLETED rc=0 | build for: t806: FF up zone profile with the math thread's commits, block init and start-up zoned (8 sum slots), 10 s, 10 s LoFi, 6 s |
| 241402 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 07:23:24 PST | 11-27 07:25:29 PST | FAILED rc=6 | t806: FF up zone profile with the math thread's commits, block init and start-up zoned (8 sum slots), 10 s, 10 s LoFi, 6 s |
| 241474 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 07:52:24 PST | 11-27 08:02:22 PST | COMPLETED rc=0 | t806: FF up zone profile with the math thread's commits, block init and start-up zoned (8 sum slots), 10 s, 10 s LoFi, 6 s |
| 241525 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 08:12:34 PST | 11-27 08:26:10 PST | FAILED rc=75 | t832 low-res first steps, 10Eros-Max 10 s Sol: default against k=2 at 896x512 in repeated blocks, 4 then 8 forwards |
| 241550 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 08:26:15 PST | 11-27 08:45:14 PST | COMPLETED rc=0 | t832 low-res first steps, 10Eros-Max 10 s Sol: default against k=2 at 896x512 in repeated blocks, 4 then 8 forwards |
| 241554 | bh-glx-120-a07u02 | bh_wan_machines | cpu | 11-27 08:32:05 PST | 11-27 08:34:59 PST | COMPLETED rc=0 | t819 scoring 6 clips |
| 241567 | bh-glx-120-a07u02 | bh_wan_machines | cpu | 11-27 08:41:04 PST | 11-27 08:57:06 PST | COMPLETED rc=0 | t790 scoring 14 clips |
| 241570 | bh-glx-120-a07u02 | bh_wan_machines | cpu | 11-27 08:57:06 PST | 11-27 09:21:12 PST | COMPLETED rc=0 | t769 scoring 19 clips |
| 241626 | bh-glx-120-a06u08 | bh_wan_machines | cpu | 11-27 08:49:15 PST | 11-27 08:56:36 PST | COMPLETED rc=0 | t790 scoring 1 clips |
| 241672 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 09:13:34 PST | 11-27 09:42:41 PST | FAILED rc=75 | t832 low-res first steps, LightX2V 4-step, 158 frames, Sol: default against k=2 at 896x512, seeds 0 and 1 |
| 241678 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 09:21:12 PST | 11-27 09:49:26 PST | FAILED rc=75 | t832 low-res first steps, HyperFlow 8-step, 158 frames, Sol: default against k=2 and k=4 at 896x512, seeds 0 and 1 |
| 241679 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 10:38:32 PST | 11-27 11:03:15 PST | COMPLETED rc=0 (moved from bh-glx-120-a06u08 while pending, by t849) | t828 scoring 48 clips |
| 241680 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 11:03:15 PST | 11-27 11:18:40 PST | COMPLETED rc=0 (moved from bh-glx-120-a07u02 while pending, by t849) | t828 scoring 20 clips |
| 241681 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 09:42:42 PST | 11-27 10:09:04 PST | FAILED rc=75 | t840 sparse ring call profile |
| 241682 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 09:49:26 PST | 11-27 10:18:29 PST | FAILED rc=75 | t832 low-res first steps, standard MiniMax H3 49 forwards, 158 frames, dense: default against k=24 at 896x512, seeds 0 and 1 |
| 241684 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 11:18:40 PST | 11-27 11:29:31 PST | COMPLETED rc=0 (moved from bh-glx-120-a06u08 while pending, by t849) | t828 scoring 6 clips |
| 241720 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 11:29:31 PST | 11-27 11:32:05 PST | COMPLETED rc=0 (moved from bh-glx-120-a07u02 while pending, by t849) | t789 scoring 5 clips |
| 241722 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 10:09:04 PST | 11-27 10:27:11 PST | COMPLETED rc=0 | t832 low-res first steps, LightX2V 4-step, 158 frames, Sol: default against k=2 at 896x512, seeds 0 and 1 |
| 241723 | bh-glx-120-b05u08 | bh_wan_machines | device | 11-27 09:44:57 PST | 11-27 09:45:00 PST | FAILED rc=33 | t849 pre-check of bh-glx-120-b05u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 241724 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 09:46:15 PST | 11-27 09:46:23 PST | FAILED rc=30 | t849 pre-check of bh-glx-120-a07u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 241727 | bh-glx-120-b04u08 | bh_wan_machines | device | 11-27 09:47:32 PST | 11-27 09:47:45 PST | FAILED rc=33 | t849 pre-check of bh-glx-120-b04u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 241735 | bh-glx-120-a09u08 | bh_wan_machines | device | 11-27 09:49:03 PST | 11-27 09:49:04 PST | FAILED rc=32 | t849 pre-check of bh-glx-120-a09u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 241736 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 10:18:29 PST | 11-27 10:30:11 PST | COMPLETED rc=0 | t832 low-res first steps, HyperFlow 8-step, 158 frames, Sol: default against k=2 and k=4 at 896x512, seeds 0 and 1 |
| 241744 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 10:30:11 PST | 11-27 10:35:39 PST | FAILED rc=6 | t847: device profile of the small H3 step kernels at 9216 rows (item 2 of #806) |
| 241745 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 10:27:11 PST | 11-27 10:49:52 PST | FAILED rc=6 | t847: H3 stage-start timing, one arm repeated against arms alternating (follow-up of #789) |
| 241746 | bh-glx-110-a08u14 | bh_110a_sc16 | device | 11-27 09:54:12 PST | 11-27 09:54:22 PST | FAILED rc=33 | t849 pre-check of bh-glx-110-a08u14, seconds, no device use: free hugepages, memory, chips that read all ones |
| 241747 | bh-glx-110-c04u02 | bh_sc36_5 | device | 11-27 09:55:42 PST | 11-27 09:55:45 PST | FAILED rc=33 | t849 pre-check of bh-glx-110-c04u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 241748 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 11:32:06 PST | 11-27 11:47:22 PST | COMPLETED rc=0 (moved from bh-glx-120-a06u08 while pending, by t849) | t849 scoring 2 clips |
| 241760 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 10:49:52 PST | 11-27 11:04:58 PST | COMPLETED rc=0 | t840 sparse ring call profile |
| 241778 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 10:35:39 PST | 11-27 10:54:28 PST | COMPLETED rc=0 | t832 low-res first steps, standard MiniMax H3 49 forwards, 158 frames, dense: default against k=24 at 896x512, seeds 0 and 1 |
| 241787 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 10:34:35 PST | 11-27 10:35:53 PST | COMPLETED rc=0 | t849 CPU-only check that the scoring environment loads on bh-glx-120-a07u08 (no device use) |
| 241788 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 10:54:28 PST | 11-27 11:09:51 PST | COMPLETED rc=0 | t832 low-res first steps, 10Eros-Max 6 s Sol, 4 forwards: default against 2 and 3 low-res forwards at 896x512 and 3 at 672x384, seeds 0-4 |
| 241796 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 11:04:58 PST | 11-27 11:17:20 PST | COMPLETED rc=0 | t832 low-res first steps, LightX2V 4-step, 243 frames, Sol: default against k=2 at 896x512, seeds 0 and 1 |
| 241797 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 11:09:51 PST | 11-27 11:23:27 PST | COMPLETED rc=0 | t832 low-res first steps, HyperFlow 8-step, 243 frames, Sol: default against k=2 and k=4 at 896x512, seeds 0 and 1 |
| 241853 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 11:23:28 PST | 11-27 11:41:18 PST | COMPLETED rc=0 | t832 low-res first steps, standard MiniMax H3 49 forwards, 243 frames, dense: default against k=24 at 896x512, seeds 0 and 1 |
| 241877 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 11:47:23 PST | 11-27 11:49:57 PST | COMPLETED rc=0 | t789 scoring 5 clips |
| 241889 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 11:49:57 PST | 11-27 12:13:15 PST | COMPLETED rc=0 | t832 scoring 18 clips |
| 241890 | bh-glx-120-a07u02 | bh_wan_machines | cpu | 11-27 12:14:04 PST | 11-27 12:37:58 PST | COMPLETED rc=0 | t832 scoring 18 clips |
| 241904 | bh-glx-120-a07u08 | bh_wan_machines | cpu | 11-27 12:17:28 PST | 11-27 12:22:53 PST | COMPLETED rc=0 | t832 scoring 17 clips |
| 241933 | bh-glx-120-a07u02 | bh_wan_machines | cpu | 11-27 14:12:34 PST | 11-27 14:37:59 PST | COMPLETED rc=0 | t774 scoring 12 clips |
| 241934 | bh-glx-120-a06u08 | bh_wan_machines | cpu | 11-27 14:22:31 PST | 11-27 14:48:02 PST | COMPLETED rc=0 | t774 scoring 12 clips |
| 242056 | bh-glx-120-a07u02 | bh_wan_machines | cpu | 11-27 17:57:48 PST | 11-27 18:22:55 PST | COMPLETED rc=0 | t774 scoring 12 clips |
| 242075 | bh-glx-120-a06u08 | bh_wan_machines | cpu | 11-27 15:34:14 PST | 11-27 15:50:12 PST | COMPLETED rc=0 | t774 scoring 4 clips |
| 242118 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 16:19:19 PST | 11-27 16:26:02 PST | COMPLETED rc=0 | t847: device profile of the small H3 step kernels at 9216 rows (item 2 of #806), rerun with the driver fixed |
| 242129 | bh-glx-120-a06u08 | bh_wan_machines | cpu | 11-27 16:31:02 PST | 11-27 17:00:24 PST | FAILED rc=75 | t821 scoring 12 clips |
| 242130 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 | t821 scoring 8 clips |
| 242165 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 16:24:48 PST | 11-27 16:31:02 PST | COMPLETED rc=0 | t869 VSA cube-order mask timing beside the Sol control |
| 242186 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 17:00:24 PST | 11-27 17:13:42 PST | COMPLETED rc=0 (moved from bh-glx-120-a07u02 while pending, by t873) | t873 sparse ring call, cross-chip row-block swap on against off: unprofiled and profiled (o162) |
| 242200 | bh-glx-120-a09u02 | bh_wan_machines | device | 11-27 16:33:05 PST | 11-27 16:33:08 PST | FAILED rc=33 | t878 pre-check of bh-glx-120-a09u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242205 | bh-glx-120-a06u08 | bh_wan_machines | build | never started | - | CANCELLED exit=0:0 | build for: t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 15 nightly ids |
| 242206 | bh-glx-120-b05u08 | bh_wan_machines | device | 11-27 16:40:05 PST | 11-27 16:40:07 PST | FAILED rc=33 | t878 pre-check of bh-glx-120-b05u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242207 | bh-glx-120-a09u08 | bh_wan_machines | device | 11-27 16:41:05 PST | 11-27 16:41:06 PST | FAILED rc=32 | t878 pre-check of bh-glx-120-a09u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242208 | bh-glx-110-a09u08 | bh_110a_sc16 | device | 11-27 16:42:28 PST | 11-27 16:42:29 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-a09u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242210 | bh-glx-110-a07u08 | bh_110a_sc16 | device | 11-27 16:42:59 PST | 11-27 16:43:00 PST | FAILED exit=33:0 | t878 pre-check of bh-glx-110-a07u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242211 | bh-glx-110-a02u14 | bh_sc36_6 | device | 11-27 16:43:23 PST | 11-27 16:43:29 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-a02u14, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242215 | bh-glx-110-c02u08 | bh_sc36_5 | device | 11-27 16:44:43 PST | 11-27 16:44:52 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c02u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242218 | bh-glx-110-c03u02 | bh_sc36_5 | device | 11-27 16:46:02 PST | 11-27 16:46:09 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c03u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242219 | bh-glx-120-a07u02 | bh_wan_machines | build | never started | - | CANCELLED exit=0:0 | build for: t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 242221 | bh-glx-110-c03u08 | bh_sc36_5 | device | 11-27 16:47:36 PST | 11-27 16:47:37 PST | FAILED exit=33:0 | t878 pre-check of bh-glx-110-c03u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242222 | bh-glx-110-c02u02 | bh_sc36_5 | device | 11-27 16:47:53 PST | 11-27 16:48:00 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c02u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242226 | bh-glx-110-c04u08 | bh_sc36_5 | device | 11-27 16:49:10 PST | 11-27 16:50:08 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c04u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242229 | bh-glx-110-c05u02 | bh_sc36_5 | device | 11-27 16:50:29 PST | 11-27 16:51:37 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c05u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242234 | bh-glx-110-c05u08 | bh_sc36_5 | device | 11-27 16:52:47 PST | 11-27 16:53:00 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c05u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242238 | bh-glx-110-c07u02 | bh_sc36_5 | device | 11-27 16:54:06 PST | 11-27 16:54:19 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c07u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242240 | bh-glx-110-c09u08 | bh_sc36_5 | device | 11-27 16:55:36 PST | 11-27 16:55:38 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c09u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242244 | bh-glx-110-c01u20 | bh_sc36_5 | device | 11-27 16:57:08 PST | 11-27 16:57:16 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c01u20, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242249 | bh-glx-110-c07u08 | bh_sc36_5 | device | 11-27 16:58:08 PST | 11-27 16:58:09 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c07u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242255 | bh-glx-110-c07u14 | bh_sc36_5 | device | 11-27 16:59:38 PST | 11-27 16:59:41 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c07u14, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242258 | bh-glx-110-c07u20 | bh_sc36_5 | device | 11-27 17:01:08 PST | 11-27 17:01:10 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c07u20, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242262 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 | t821 scoring 12 clips |
| 242267 | bh-glx-120-a06u08 | bh_wan_machines | build | never started | - | CANCELLED exit=0:0 | build for: t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 242309 | bh-glx-120-a07u02 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t893-scores-on-blx04-instead-update-1750PST) | t893 scoring 15 clips |
| 242319 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 17:57:48 PST | 11-27 17:57:48 PST | FAILED rc=30 | t891 balance kernel marks |
| 242320 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 18:26:22 PST | 11-27 18:35:28 PST | COMPLETED rc=0 | t891 balance kernel marks |
| 242341 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 18:35:28 PST | 11-27 18:35:33 PST | FAILED rc=31 | t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 242346 | bh-glx-120-b05u02 | bh_wan_machines | device | 11-27 18:23:16 PST | 11-27 18:23:18 PST | FAILED rc=33 | t878 pre-check of bh-glx-120-b05u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242349 | bh-glx-120-a09u08 | bh_wan_machines | device | 11-27 18:23:38 PST | 11-27 18:23:38 PST | FAILED rc=32 | t878 pre-check of bh-glx-120-a09u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242351 | bh-glx-120-b09u02 | bh_sc5_B2B9_D12 | device | 11-27 18:24:08 PST | 11-27 18:24:27 PST | FAILED rc=33 | t878 pre-check of bh-glx-120-b09u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242353 | bh-glx-120-a06u08 | bh_wan_machines | cpu | 11-27 19:53:41 PST | 11-27 20:23:04 PST | FAILED rc=75 | t890 scoring 30 clips |
| 242357 | bh-glx-120-b09u08 | bh_sc5_B2B9_D12 | device | 11-27 18:25:37 PST | 11-27 18:25:39 PST | FAILED rc=33 | t878 pre-check of bh-glx-120-b09u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242358 | bh-glx-110-c01u08 | bh_sc36_5 | device | 11-27 18:26:18 PST | 11-27 18:26:30 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c01u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242359 | bh-glx-110-c09u20 | bh_sc36_5 | device | 11-27 18:27:18 PST | 11-27 18:27:24 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c09u20, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242360 | bh-glx-110-c10u20 | bh_sc36_5 | device | 11-27 18:28:54 PST | 11-27 18:29:05 PST | FAILED rc=33 | t878 pre-check of bh-glx-110-c10u20, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242366 | bh-glx-120-a06u08 | bh_wan_machines | build | never started | - | CANCELLED exit=0:0 | build for: t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 242370 | bh-glx-120-a06u08 | bh_wan_machines | build | 11-27 18:59:43 PST | 11-27 19:14:19 PST | COMPLETED rc=0 | build for: t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 242372 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t986 pends forever BadConstraints asked node left bh wan machines) | t880 scoring 8 clips |
| 242376 | bh-glx-120-b04u08 | bh_wan_machines | device | 11-27 18:51:36 PST | 11-27 18:51:46 PST | FAILED rc=33 | t910 pre-check of bh-glx-120-b04u08, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242377 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t951 scores these 5 clips on blx04 instead: node left bh wan machines, job pending BadConstraints, its driver died in the 23:15 PST reboot) | t875 scoring 5 clips |
| 242380 | bh-glx-110-a08u14 | bh_110a_sc16 | device | 11-27 18:56:25 PST | 11-27 18:56:33 PST | FAILED rc=33 | t910 pre-check of bh-glx-110-a08u14, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242387 | bh-glx-110-c04u02 | bh_sc36_5 | device | 11-27 19:01:41 PST | 11-27 19:01:52 PST | FAILED rc=33 | t910 pre-check of bh-glx-110-c04u02, seconds, no device use: free hugepages, memory, chips that read all ones |
| 242395 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 19:14:19 PST | 11-27 19:24:45 PST | COMPLETED rc=0 | t912: K/Q wait split by step class and wait, one profile job |
| 242396 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 19:24:45 PST | 11-27 19:53:41 PST | FAILED rc=75 | t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 242400 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t986 pends forever BadConstraints asked node left bh wan machines) | t902 scoring 42 clips |
| 242401 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t986 pends forever BadConstraints asked node left bh wan machines) | t902 scoring 12 clips |
| 242420 | bh-glx-120-a06u08 | bh_wan_machines | device | 11-27 20:23:04 PST | 11-27 20:48:10 PST | COMPLETED rc=0 | t871: sparse ring op ms a call on ltx-rt tip, +66705, +row-max cut; growth test bit compare; 10 s Sol clip before/after |
| 243184 | bh-glx-120-b05u02 | bh_wan_machines | cpu | 11-28 10:33:22 PST | 11-28 10:33:22 PST | FAILED rc=33 | t986 pre-check of bh-glx-120-b05u02 for CPU-only scoring, seconds, no device use: free hugepages, memory |
| 243187 | bh-glx-120-b05u08 | bh_wan_machines | cpu | 11-28 10:35:14 PST | 11-28 10:35:15 PST | FAILED exit=33:0 | t986 pre-check of bh-glx-120-b05u08 for CPU-only scoring, seconds, no device use: free hugepages, memory |
| 243188 | bh-glx-120-b04u08 | bh_wan_machines | cpu | 11-28 10:35:21 PST | 11-28 10:35:35 PST | FAILED rc=33 | t986 pre-check of bh-glx-120-b04u08 for CPU-only scoring, seconds, no device use: free hugepages, memory |
| 243192 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 10:40:21 PST | 11-28 10:40:28 PST | COMPLETED rc=0 | t986 pre-check of bh-glx-120-a06u08 for CPU-only scoring, seconds, no device use: free hugepages, memory |
| 243200 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 10:57:17 PST | 11-28 11:00:07 PST | COMPLETED rc=0 | t986 scoring 2 clips |
| 243213 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 11:04:21 PST | 11-28 11:15:46 PST | COMPLETED rc=0 | t963 scoring 3 clips |
| 243232 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 11:33:21 PST | 11-28 11:50:03 PST | COMPLETED rc=0 | t940 scoring 20 clips |
| 243262 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 12:20:33 PST | 11-28 12:33:37 PST | COMPLETED rc=0 | t916 scoring 8 clips |
| 243313 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 13:38:04 PST | 11-28 13:48:04 PST | COMPLETED rc=0 | t940 scoring 20 clips |
| 243323 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 14:20:38 PST | 11-28 14:45:43 PST | COMPLETED rc=0 | t940 scoring 20 clips |
| 243356 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 15:49:30 PST | 11-28 16:04:29 PST | COMPLETED rc=0 | t940 scoring 20 clips |
| 243379 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-28 16:27:44 PST | 11-28 16:44:58 PST | COMPLETED rc=0 | t932 scoring 13 clips |
| 244042 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: its clips were scored on blx04) | t1007 scoring 6 clips |
| 244046 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: its clips were scored on blx04) | t1013 scoring 5 clips |
| 244050 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 03:40:05 PST | 11-29 03:40:12 PST | COMPLETED rc=0 | t1016 CPU-only pre-check of bh-glx-120-a09u08 for scoring, seconds, no device use: the scoring environment loads, CPUs, memory |
| 244051 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 03:41:16 PST | 11-29 03:41:22 PST | COMPLETED rc=0 | t1016 CPU-only pre-check of bh-glx-110-a08u14 for scoring, seconds, no device use: the scoring environment loads, CPUs, memory |
| 244052 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 11-29 03:41:35 PST | 11-29 03:41:46 PST | COMPLETED rc=0 | t1016 CPU-only pre-check of bh-glx-110-a02u14 for scoring, seconds, no device use: the scoring environment loads, CPUs, memory |
| 244053 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 03:43:11 PST | 11-29 03:47:21 PST | COMPLETED rc=0 | t1016 scoring 1 clips |
| 244054 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 03:46:03 PST | 11-29 03:50:24 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244123 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 06:45:25 PST | 11-29 06:58:45 PST | FAILED rc=1 | t1007 scoring 4 clips |
| 244124 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 06:47:50 PST | 11-29 07:06:15 PST | COMPLETED rc=0 | t1020 scoring 48 clips |
| 244125 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 06:58:45 PST | 11-29 07:19:03 PST | FAILED rc=75 | t1020 scoring 24 clips |
| 244126 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 07:06:15 PST | 11-29 07:17:22 PST | COMPLETED rc=0 | t1020 scoring 4 clips |
| 244139 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 07:21:18 PST | 11-29 07:50:37 PST | FAILED rc=75 | t1020 scoring 21 clips |
| 244140 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 07:28:16 PST | 11-29 07:32:43 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244155 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 08:13:02 PST | 11-29 08:33:21 PST | FAILED rc=75 | t1020 scoring 18 clips |
| 244160 | bh-glx-120-a09u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 08:34:27 PST | 11-29 09:03:45 PST | FAILED rc=75 | t1020 scoring 17 clips |
| 244166 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 09:20:34 PST | 11-29 09:34:26 PST | COMPLETED rc=0 | t1020 scoring 14 clips |
| 244185 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 10:01:15 PST | 11-29 10:06:10 PST | COMPLETED rc=0 | t1020 scoring 20 clips |
| 244186 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 11-29 10:01:21 PST | 11-29 10:06:29 PST | COMPLETED rc=0 | t1020 scoring 20 clips |
| 244187 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-29 10:01:27 PST | 11-29 10:07:23 PST | COMPLETED rc=0 | t1020 scoring 20 clips |
| 244232 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 13:07:46 PST | 11-29 13:12:14 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244249 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 14:10:11 PST | 11-29 14:15:08 PST | COMPLETED rc=0 | t1022 scoring 20 clips |
| 244292 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 15:28:18 PST | 11-29 15:32:44 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244302 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 15:56:32 PST | 11-29 16:00:59 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244323 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 16:54:32 PST | 11-29 16:58:59 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244369 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-29 18:31:14 PST | 11-29 18:35:47 PST | COMPLETED rc=0 | t1007 scoring 6 clips |
| 244871 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 03:08:40 PST | 11-30 03:31:58 PST | FAILED rc=75 | t1039 scoring 16 clips |
| 244873 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 03:31:58 PST | 11-30 04:01:16 PST | FAILED rc=75 | t1039 scoring 24 clips |
| 244874 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 04:01:16 PST | 11-30 04:12:11 PST | COMPLETED rc=0 | t1039 scoring 8 clips |
| 244917 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 04:51:23 PST | 11-30 05:10:17 PST | CANCELLED exit=0:0 (cancelled by us: t1039 vbench lists stopped scores not needed) | t1039 scoring 16 clips |
| 244937 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t1039 vbench lists stopped scores not needed) | t1039 scoring 16 clips |
| 244956 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t1039 vbench lists stopped scores not needed) | t1039 scoring 16 clips |
| 244957 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: t1039 vbench lists stopped scores not needed) | t1039 scoring 16 clips |
| 244972 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 11-30 04:06:40 PST | 11-30 04:29:53 PST | COMPLETED rc=0 | t1039 scoring 6 clips |
| 244973 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 11-30 04:30:10 PST | 11-30 04:53:33 PST | FAILED rc=75 | t1039 scoring 16 clips |
| 245026 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 11-30 04:55:40 PST | 11-30 05:10:17 PST | CANCELLED exit=0:0 (cancelled by us: t1039 vbench lists stopped scores not needed) | t1039 scoring 6 clips |
| 245716 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 09:41:58 PST | 11-30 09:45:21 PST | COMPLETED rc=0 | t1057 scoring 16 clips |
| 245820 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: its clips are scored on blx04 t1046) | t1046 scoring 20 clips |
| 245846 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: its clips were scored on blx04) | t1057 scoring 12 clips |
| 245853 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-30 09:09:39 PST | 11-30 09:13:23 PST | COMPLETED rc=0 | t1048 scoring 8 clips |
| 246067 | bh-glx-120-a06u08 | bh_rev_c_sp4_A2A9 | cpu | 11-30 11:21:54 PST | 11-30 11:28:36 PST | COMPLETED rc=0 | t1048 scoring 24 clips |
| 246381 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 13:42:07 PST | 11-30 13:53:57 PST | COMPLETED rc=0 | t1048 scoring 48 clips |
| 246382 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 11-30 13:54:12 PST | 11-30 14:03:14 PST | COMPLETED rc=0 | t1048 scoring 32 clips |
| 247672 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-01 06:42:19 PST | 12-01 06:46:36 PST | COMPLETED rc=0 | t1098 scoring 24 clips |
| 249350 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: its clips were scored on blx04) | t1105 scoring 16 clips |
| 250323 | bh-glx-120-b04u02 | bh_wan_machines | cpu | never started | - | ended rc=0 | t8247 read tmp usage after failed health check |
| 254515 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-03 18:48:45 PST | 12-03 19:08:06 PST | COMPLETED rc=0 | t1280 scoring 20 clips |
| 254521 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-03 19:08:06 PST | 12-03 19:34:53 PST | COMPLETED rc=0 | t1280 scoring 10 clips |
| 254569 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-03 19:34:53 PST | 12-03 19:46:40 PST | COMPLETED rc=0 | t1280 scoring 8 clips |
| 258214 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 04:28:18 PST | 12-05 04:32:08 PST | COMPLETED rc=0 | t1316 scoring 10 clips |
| 258235 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 04:32:09 PST | 12-05 04:36:04 PST | COMPLETED rc=0 | t1316 scoring 12 clips |
| 258265 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 05:20:48 PST | 12-05 05:32:53 PST | COMPLETED rc=0 | t1315 scoring 48 clips |
| 258274 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 05:55:00 PST | 12-05 05:58:36 PST | COMPLETED rc=0 | t1328 scoring 6 clips |
| 258305 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 10:05:59 PST | 12-05 10:09:20 PST | COMPLETED rc=0 | t1334 scoring 12 clips |
| 258317 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 10:09:20 PST | 12-05 10:13:45 PST | COMPLETED rc=0 | t1328 scoring 20 clips |
| 258318 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 10:13:45 PST | 12-05 10:13:51 PST | COMPLETED rc=0 | t1327 scoring 20 clips |
| 258505 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 10:14:08 PST | 12-05 10:18:00 PST | COMPLETED rc=0 | t1351 scoring 18 clips |
| 258599 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 10:57:51 PST | 12-05 11:02:26 PST | COMPLETED rc=0 | t1352 scoring 16 clips |
| 258642 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 11:19:45 PST | 12-05 11:49:04 PST | FAILED rc=75 | t1357 scoring 42 clips |
| 258643 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 11:49:17 PST | 12-05 12:12:36 PST | FAILED rc=75 | t1357 scoring 16 clips |
| 258665 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 12:12:55 PST | 12-05 12:36:34 PST | COMPLETED rc=0 | t1357 scoring 4 clips |
| 258686 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 12:37:01 PST | 12-05 13:04:11 PST | COMPLETED rc=0 | t1357 scoring 14 clips |
| 258902 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 17:52:14 PST | 12-05 18:21:39 PST | FAILED rc=75 | t1367 scoring 30 clips |
| 258942 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 15:39:00 PST | 12-05 16:08:19 PST | FAILED rc=75 | t1367 scoring 30 clips |
| 259170 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 18:52:47 PST | 12-05 19:04:15 PST | COMPLETED rc=0 | t1380 scoring 13 clips |
| 259179 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 19:04:18 PST | 12-05 19:19:10 PST | COMPLETED rc=0 | t1372 scoring 24 clips |
| 259194 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 19:20:19 PST | 12-05 19:43:44 PST | FAILED rc=75 | t1380 scoring 6 clips |
| 259198 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 19:24:22 PST | 12-05 19:48:34 PST | COMPLETED rc=0 | t1367 scoring 3 clips |
| 259214 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 19:45:25 PST | 12-05 20:08:32 PST | COMPLETED rc=0 | t1380 scoring 2 clips |
| 259241 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 20:19:31 PST | 12-05 20:42:56 PST | FAILED rc=75 | t1386 scoring 6 clips |
| 259275 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 20:52:27 PST | 12-05 21:15:39 PST | COMPLETED rc=0 | t1380 scoring 3 clips |
| 259276 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 20:54:04 PST | 12-05 21:16:53 PST | COMPLETED rc=0 | t1386 scoring 4 clips |
| 259280 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 21:15:40 PST | 12-05 21:39:05 PST | FAILED rc=75 | t1380 scoring 18 clips |
| 259284 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 21:16:53 PST | 12-05 21:40:09 PST | COMPLETED rc=0 | t1386 scoring 6 clips |
| 259306 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 21:44:19 PST | 12-05 22:13:44 PST | FAILED rc=75 | t1380 scoring 16 clips |
| 259312 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 22:04:28 PST | 12-05 22:33:48 PST | FAILED rc=75 | t1388 scoring 36 clips |
| 259324 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 22:24:23 PST | 12-05 22:47:36 PST | COMPLETED rc=0 | t1380 scoring 3 clips |
| 259326 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 22:47:37 PST | 12-05 23:10:59 PST | COMPLETED rc=0 | t1380 scoring 5 clips |
| 259327 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 22:33:48 PST | 12-05 22:56:56 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259328 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 22:56:56 PST | 12-05 23:19:54 PST | COMPLETED rc=0 | t1380 scoring 5 clips |
| 259329 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 23:11:00 PST | 12-05 23:36:37 PST | COMPLETED rc=0 | t1388 scoring 12 clips |
| 259413 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 23:19:54 PST | 12-05 23:42:30 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259416 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 23:36:38 PST | 12-05 23:59:52 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259420 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-05 23:59:52 PST | 12-06 00:12:05 PST | COMPLETED rc=0 | t1388 scoring 18 clips |
| 259421 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-05 23:42:30 PST | 12-06 00:03:54 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259514 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 01:14:09 PST | 12-06 01:37:19 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259570 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 02:30:05 PST | 12-06 02:53:35 PST | COMPLETED rc=0 | t1400 scoring 3 clips |
| 259571 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 02:33:52 PST | 12-06 02:57:05 PST | COMPLETED rc=0 | t1400 scoring 3 clips |
| 259573 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 02:53:35 PST | 12-06 03:15:42 PST | COMPLETED rc=0 | t1400 scoring 3 clips |
| 259587 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 02:57:05 PST | 12-06 03:19:37 PST | COMPLETED rc=0 | t1402 scoring 3 clips |
| 259596 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 03:15:42 PST | 12-06 03:38:55 PST | COMPLETED rc=0 | t1402 scoring 3 clips |
| 259598 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 03:19:37 PST | 12-06 03:30:20 PST | COMPLETED rc=0 | t1402 scoring 3 clips |
| 259602 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 03:38:55 PST | 12-06 04:01:29 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259608 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 03:30:21 PST | 12-06 03:40:48 PST | COMPLETED rc=0 | t1402 scoring 3 clips |
| 259609 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 04:01:30 PST | 12-06 04:24:44 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259610 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 03:40:48 PST | 12-06 04:03:46 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259612 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 04:24:45 PST | 12-06 04:47:35 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259613 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 04:03:46 PST | 12-06 04:26:18 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259614 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 04:47:36 PST | 12-06 04:47:43 PST | COMPLETED rc=0 | t1388 scoring 2 clips |
| 259664 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 04:26:24 PST | 12-06 04:49:56 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259665 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 04:49:56 PST | 12-06 05:12:40 PST | COMPLETED rc=0 | t1388 scoring 3 clips |
| 259666 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 04:48:09 PST | 12-06 04:48:16 PST | COMPLETED rc=0 | t1388 scoring 1 clips |
| 259706 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 05:22:01 PST | 12-06 05:44:58 PST | COMPLETED rc=0 | t1405 scoring 3 clips |
| 259709 | bh-glx-110-a02u14 | bh_sc36_6 | cpu | 12-06 05:26:19 PST | 12-06 05:49:08 PST | COMPLETED rc=0 | t1405 scoring 3 clips |
| 259741 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 06:09:53 PST | 12-06 06:33:23 PST | COMPLETED rc=0 | t1400 scoring 1 clips |
| 259813 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 07:29:24 PST | 12-06 07:52:10 PST | COMPLETED rc=0 | t1409 scoring 3 clips |
| 259845 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 08:05:57 PST | 12-06 08:31:37 PST | COMPLETED rc=0 | t1409 scoring 18 clips |
| 260611 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-06 23:41:14 PST | 12-06 23:41:21 PST | COMPLETED rc=0 | task 1417 CPU pre-check: cores, memory, python, Hugging Face reach |
| 260694 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 00:58:33 PST | 12-07 01:11:58 PST | COMPLETED rc=0 | t1422 scoring 18 clips |
| 260790 | bh-glx-120-b04u02 | bh_wan_machines | cpu | 12-07 02:22:55 PST | 12-07 02:23:04 PST | COMPLETED rc=0 | task 1417 pre-check of bh-glx-120-b04u02 for a CPU render: cores, memory, free hugepages, network (seconds, no device) |
| 260796 | bh-glx-120-b04u02 | bh_wan_machines | cpu | 12-07 02:23:04 PST | 12-07 02:23:12 PST | COMPLETED exit=0:0 | t1424 |
| 260819 | bh-glx-120-b04u02 | bh_wan_machines | cpu | 12-07 02:32:23 PST | 12-07 02:32:32 PST | FAILED rc=8 | task 1420 seconds-long CPU-only pre-check: the node answers, CPUs, memory, hugepages |
| 261090 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 03:58:40 PST | 12-07 04:09:45 PST | COMPLETED rc=0 | t1422 scoring 4 clips |
| 261097 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 04:09:46 PST | 12-07 04:13:37 PST | COMPLETED rc=0 | t1427 scoring 16 clips |
| 261693 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: its clips were scored on blx04) | t1419 scoring 6 clips |
| 262538 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | never started | - | CANCELLED exit=0:0 (cancelled by us: task 1442 ended no row waits for it) | t1442 scoring 12 clips |
| 262544 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 19:33:02 PST | 12-07 19:44:36 PST | COMPLETED rc=0 | t1445 scoring 18 clips |
| 262746 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 19:44:36 PST | 12-07 19:49:51 PST | COMPLETED rc=0 | t1446 scoring 10 clips |
| 262870 | bh-glx-110-a09u20 | bh_110a_sc16 | device | 12-07 17:12:02 PST | 12-07 17:12:09 PST | FAILED rc=33 | t1451 pre-check of bh-glx-110-a09u20, seconds, no device use: free hugepages, memory, chip count |
| 262934 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 19:49:52 PST | 12-07 20:01:20 PST | COMPLETED rc=0 | t1445 scoring 7 clips |
| 263043 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-07 16:50:41 PST | 12-07 16:50:42 PST | FAILED rc=30 | t1451 pre-check of bh-glx-120-b05u08, seconds, no device use: free hugepages, memory, chip count |
| 263077 | bh-glx-110-a08u14 | bh_110a_sc16 | cpu | 12-07 20:01:53 PST | 12-07 20:05:10 PST | COMPLETED rc=0 | t1464 scoring 3 clips |
| 263087 | bh-glx-120-b04u08 | bh_wan_machines | device | 12-07 17:21:27 PST | 12-07 17:21:38 PST | FAILED rc=30 | t1451 pre-check of bh-glx-120-b04u08, seconds, no device use: free hugepages, memory, chip count |
| 263168 | bh-glx-110-a09u20 | bh_110a_sc16 | device | 12-07 18:25:12 PST | 12-07 18:25:18 PST | COMPLETED rc=0 | t1451 pre-check of bh-glx-110-a09u20, seconds, no device use: every chip read, host memory |
| 263225 | bh-glx-110-a09u20 | bh_110a_sc16 | build | 12-07 20:39:43 PST | 12-07 20:49:59 PST | COMPLETED rc=0 | build for: t1451 staging batch and smoke: ErosMax v1.0 low-step, hedgehog first+last 10 s, 2 clips matched against blx04 job 454 |
| 263449 | bh-glx-110-a09u20 | bh_110a_sc16 | device | 12-07 21:25:30 PST | 12-07 21:54:37 PST | FAILED rc=75 | t1451 staging batch and smoke: ErosMax v1.0 low-step, hedgehog first+last 10 s, 2 clips matched against blx04 job 454 |
| 263726 | bh-glx-110-a09u20 | bh_110a_sc16 | device | 12-07 23:24:27 PST | 12-07 23:44:52 PST | COMPLETED rc=0 | t1451 staging batch and smoke: ErosMax v1.0 low-step, hedgehog first+last 10 s, 2 clips matched against blx04 job 454 |
| 265152 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 08:31:35 PST | 12-08 08:31:36 PST | FAILED rc=30 | t1516 pre-check of bh-glx-120-b05u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 265162 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 08:38:11 PST | 12-08 08:38:11 PST | FAILED rc=30 | t1516 pre-check of bh-glx-120-b05u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 265198 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 08:45:41 PST | 12-08 08:45:41 PST | FAILED rc=30 | t1516 pre-check of bh-glx-120-b05u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 265230 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 08:59:41 PST | 12-08 08:59:41 PST | FAILED rc=30 | t1516 pre-check of bh-glx-120-b05u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 266829 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 21:10:57 PST | 12-08 21:10:59 PST | COMPLETED rc=0 | t1516 pre-check of bh-glx-120-b05u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 266833 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 21:11:33 PST | 12-08 21:11:34 PST | COMPLETED rc=0 | t1573 pre-check of bh-glx-120-b05u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 266835 | bh-glx-120-b05u08 | bh_wan_machines | device | 12-08 21:12:26 PST | 12-08 21:13:53 PST | FAILED rc=77 | t1516 staging batch and smoke clips on bh-glx-120-b05u08 (bh wan machines): ErosMax v1.0 low-step, hedgehog first+last frame, seed 44, 10 s 1344x768, one pass 4 forwards and the fast recipe, against blx04's twins by sha256 |
| 269549 | bh-glx-120-b03u08 | bh_wan_machines | device | 12-10 00:54:51 PST | 12-10 00:55:06 PST | COMPLETED rc=0 | t1516 pre-check of bh-glx-120-b03u08 (bh wan machines), seconds, no device use: every chip read, host memory |
| 269553 | bh-glx-120-b03u08 | bh_wan_machines | device | 12-10 00:56:19 PST | 12-10 01:12:47 PST | COMPLETED rc=0 | t1516 staging batch and smoke clips on bh-glx-120-b03u08 (bh wan machines): ErosMax v1.0 low-step, hedgehog first+last frame, seed 44, 10 s 1344x768, one pass 4 forwards and the fast recipe, against blx04's twins by sha256 |
