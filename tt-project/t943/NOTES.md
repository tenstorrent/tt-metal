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

# t984 (continues t943), run 3499, 2026-11-28
- 09:36 PST read (exabox-read-run3499.txt): df -i /data = 22,275,242 free of 400,602,352 (95% used). 22,311,326 at 09:25 PST: steady, about 111 times the 200,000 line.
- Listing job not started, no candidate list, nothing deleted: the spec's condition (free slots falling toward 200,000) is not met. No Slurm job submitted or cancelled by this task.
- Why the scoring jobs pend: 242372, 242400, 242401 ask for node bh-glx-120-a06u08 in partition bh_wan_machines (ReqNodeList in scontrol), but sinfo -p bh_wan_machines now lists only bh-glx-120-b02u[02,08], b03u[02,08] (drain) and b04u[02,08], b05u[02,08] (idle). a06u08 left the partition after 20:48 PST 11-27 (job 242420 ended there), so these jobs can never start (BadConstraints). They also exclude b04u02 and b05u02; b04u08 and b05u08 are idle and not excluded.
- 242461 smarton-t14294-leg1 (not FastH3's) still pends on drained b03u02. Left alone.
- Open: the scoring driver's exabox submit should take its node from the partition's current idle nodes, and cancel its own jobs that pend with BadConstraints; the listing only if free slots fall toward 200,000.
