# FastH3's exabox jobs

Written by `tt-project/exabox/submit.sh` from the cluster's records (`/data/smarton/fasth3/alloc.log` and `sacct`);
do not edit by hand. Times are America/Los_Angeles. Every job is one whole node, taken by sbatch and ended by itself.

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
| 240678 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 04:45:57 PST | - | RUNNING exit=0:0 | t806 FF up zones for the math thread's un-zoned time (10 s, 10 s LoFi diagnostic, 6 s) |
| 240683 | bh-glx-120-a07u02 | bh_wan_machines | device | 11-27 04:54:14 PST | - | RUNNING exit=0:0 | t772 Sol arms on 10Eros-Max, batched (eros8:243:dense+hf+hf.r2+d1,eros4:243:dense+hf1+d1) |
| 240684 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t769 batched A/B, 10 s ex1: base, balanced, LoFi arms in one job |
| 240694 | bh-glx-120-a09u02 | bh_wan_machines | device | 11-27 04:33:42 PST | 11-27 04:42:53 PST | FAILED rc=124 | t800 stage job: the first job of ours on bh-glx-120-a09u02 (batched dense 6 s, seed 0 x 2), to clear it as a FastH3 node |
| 240695 | bh-glx-120-a07u02 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t769 batched A/B, 6 s ex1 then 10 s ex2: base, balanced, LoFi arms in one job |
| 240708 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t800 batched job on a07u08: dense 6 s, seeds 0-2 x 2 reps in one model load, weights and kernel cache reused (o124 receipt) |
| 240727 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t789 low-res first steps spike: 6 s dense, k=0/1/2 and late hand-offs, then an 896x512 first pass, 5 seeds, 8 and 4 forwards |
| 240728 | bh-glx-120-a07u02 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t767 sparse ring SDPA: same-job A/B of the first kernel cut at 10 s and 6 s, tau 100 floor split, nightly sparse tests |
| 240741 | bh-glx-120-a07u08 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t793 scoreboard rows, 10Eros-Max 4 forwards, dense and Sol interleaved in one job (243:t2v:dense+sol,158:t2v:dense+sol,124:t2v:dense+sol,158:fl2v:dense+sol,243:t2v:solall+sol) |
| 240759 | bh-glx-120-a09u02 | bh_wan_machines | device | 11-27 04:53:49 PST | - | RUNNING exit=0:0 | t800 cold-start step for bh-glx-120-a09u02, no device use: read the weights and kernel caches into its page cache |
| 240760 | bh-glx-120-a07u02 | bh_wan_machines | device | never started | - | PENDING exit=0:0 | t789 low-res first steps: 10 s Sol rows, k=0/1/2 and late hand-offs, then an 896x512 first pass, 3 seeds, 4 and 8 forwards |
