# t943 exabox /data clean-up (run 3498, 2026-11-28)
- 09:25 PST read (exabox-read-run3498.txt): df -i /data = 22,311,326 free of 400,602,352 (95% used). At 22:00 PST 11-27 it was 115,114. FastH3 deleted nothing: someone else freed it (run 3493's read already showed 22,316,973).
- The 200,000 gate for new exabox builds is passed.
- Listing is partial: du --inodes -d 2 was cut at 40 s, so trees/, runs/, score/, tmp/, ccache/, jit/, models/, dit_cache/, t160, t417, t482, t496, t778, t789, t793, t832, vbench_* have no count. Counted: python_env 79,791; t48 21,855 (build_Release 5,906); uv-python 5,853; cpm-cache about 10,000; t772 14; nodes 66; bin 17.
- Nothing deleted, no candidate list made: under the 07:32 PST rule environments, build trees and caches are never candidates, and the output folders counted so far are tiny.
- squeue -u smarton: 242372, 242400, 242401 (smarton-fasth3-score-*, FastH3 scoring driver) PENDING (BadConstraints), requested node bh-glx-120-a06u08; 242461 smarton-t14294-leg1 PENDING on drained bh-glx-120-b03u02, not a FastH3 task id. None cancelled.
- JOBS.md lines for these ids:
197:| 242372 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | PENDING exit=0:0 | t880 scoring 8 clips |
204:| 242400 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | PENDING exit=0:0 | t902 scoring 42 clips |
205:| 242401 | bh-glx-120-a06u08 | bh_wan_machines | cpu | never started | - | PENDING exit=0:0 | t902 scoring 12 clips |
- Not done: the scoring-submit fix (skip drained/reserved/failed nodes); the full listing.
