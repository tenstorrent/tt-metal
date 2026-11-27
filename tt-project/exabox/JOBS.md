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
| 240022 | bh-glx-110-a06u08 | bh_sc36_6 | build | 11-27 00:26:36 PST | - | RUNNING exit=0:0 | build for: t791 zone profile and single-op timings of the H3 cross-chip matmuls |
| 240036 | bh-glx-120-a07u08 | bh_wan_machines | device | 11-27 00:32:02 PST | - | RUNNING exit=0:0 | t778 6 s dense smoke (10Eros-Max, 158 frames, 9 steps, seed 0) |
