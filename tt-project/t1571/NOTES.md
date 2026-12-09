# Task 1571: Flash against the author's table after the floor, the text rung and the extra SDPA cores

Written 2026-12-08 22:17 EST. Reads and arithmetic only: no device job, no scoring, no code change.

Done: the table, the contributors, the ranked cuts with device arms for the first two, and the 10 s
clip against 8.0 s are in `/home/smarton/fasth3/private/flash/timings/GAP-after-landings.txt` (outside git, beside `GAP-port-1474.txt`).

Result (blx04, dense, 6 forwards, with the text encode, against his table):

| cell | ours | his table | matched |
| --- | --- | --- | --- |
| 5 s text | 5.73 | 5.80 | yes |
| 5 s first keyframe | 6.61 | 7.06 | yes |
| 5 s first + last | 6.97 | 8.09 | yes |
| 10 s text | 14.3-14.5 | 13.54 | no, +0.7 to +0.9 |
| 10 s first keyframe | 14.99 | 14.20 | no, +0.8 |
| 10 s first + last | call 15.16-15.23, about 15.5 with encode | 15.22 | yes within the spread |
| 15 s text | 28.27 now, about 26.3 after task 1560 | 24.58 | no, +1.7 after it |
| 15 s first keyframe | 28.76 | 25.17 | no, +3.6 |
| 15 s first + last | about 29.1 now, about 28.1 after task 1561 (call 27.70-27.81) | 27.77 | yes within the spread once landed |

Against his branch on blx04 the port is at or under it in every cell except 15 s first keyframe
(+0.36 s; forwards 26.19 against 24.73 s). The rest of the gap is the box's.

Next cuts: (1) a rung at his length 111360 for 15 s first keyframe, with and without the floor,
0.5-1.46 s (estimate); (2) his padded lengths 73728 / 75776 for 10 s text and first keyframe, 0.35 and
0.10-0.16 s (measured in task 1474). Both are follow-ups of the hand-off; none was run.

10 s against 8.0 s: 6.1 to 7.2 s over; nothing known closes it.

Checks run: `fasth3-reconcile bucket` on rescale (gaps 89.7 / 169.1 ms a forward, not reconciled,
named), idle SDPA cores at 15 s (143.0 ms left, cut 3) and the multiplier passes (345 ms, reconciled:
LoFi drops one of two passes). Tasks 1560 and 1561 were still queued and not on origin/ltx-rt
(tip 5c9369c8e26e) when read.

Next step: none for this task; the hand-off is in the run folder's result.json.
