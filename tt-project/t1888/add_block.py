"""Task 1888: add the 'State 04:36 PST 12-14' block and bullet lines to STAGE-TABLE-1707.md (one-off)."""
import os, sys
P = "/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md"
s = open(P).read()
if "State 04:36 PST 12-14" in s:
    sys.exit("already there")

BLOCK = """#### State 04:36 PST 12-14: vr5 ended with no voice row (4 plain rows on a tree with all three cuts); the voice legs are now the serving project's driver vr6 (task 1888; read only, no job of ours)

One read at 04:34-04:36 PST 12-14: the folders of the serving project's runs 33997 (vr5) and 34025 (vr6), and
its rollout records for the tree each box serves.

- vr5 (run 33997, d35u02, tree 33060df8d39f) ended at 04:32 PST 12-14 with no voice row. Its own task 10744
  stopped it (`vr5.rc` 137; `vr5.lost`: stopped by its owning task, run 34025). Its rows file holds the tree
  row and 4 clip rows, all plain first+last (LightX2V h3-fast, 10 s, 1344x768, case ex1), all `ok`, with
  picture and sound present (10.14 s of audio). The seconds are the request's wall time, the serving project's
  measure on a test box, not a device job of ours:

  | leg | seed | job | wall s | row written PST |
  | --- | --- | --- | --- | --- |
  | warm plain (holds the model switch to h3-fast) | 41 | video_182 | 460.4 | 04:04 |
  | plain | 42 | video_184 | 12.8 | 04:06 |
  | plain | 43 | video_185 | 12.5 | 04:07 |
  | plain | 44 | video_186 | 12.4 | 04:09 |

  Plain first+last at seeds 42-44 on 33060df8d39f: 12.4-12.8 s, mean 12.6 s. (The old tree's plain rows on
  blx04 were `gen_s` 12.3-12.7 s: another box and another clock, so no gain or loss is read from the pair.)
- The voice warm-up leg (seed 41, voice female6) started after 04:09 PST and gave no row. The serving project's
  rollout #10990 (its release 8497ddc90eac) started on d35u02 at 04:10 PST and restarted the host at 04:22 PST,
  inside that leg; the serving project marked the leg void and stopped vr5 ("its voice warm-up spanned
  d35u02's 04:22 PST restart; void"). No male new, male repeat or female new leg ran.
- The `log` field of every vr5 row is empty: no PERF, load, switch or audio line of the worker was saved. So
  these rows say nothing on whether the reference twin was loaded, whether a voice job ran on a warmed 79872,
  `keep_audio_encoder`, or seconds by stage.
- vr6 (run 34025 of the same task, started 04:34 PST 12-14) holds the legs now, on d35u02. It waits for
  rollout #10990 to end and the box to be ready, and pinned release 8497ddc90eac with tree 33060df8d39f at
  04:35 PST. Its plan: voice warm-up seed 41 (female6), then male new, male repeat and female new at seeds
  42-44, then the plain twins at seeds 42-44 again on the same release, then ErosMax plain and male new at
  seeds 42-44 (in its words "v1t; no v1tva card on d35u02", so this may not be the h3-10eros-max-r2v twin a
  serving box loads), with the worker's PERF stage lines for each leg. The serving project expects the rows
  about 06:00 PST 12-14; the driver's hard stop is 10:00 PST 12-14. At 04:36 PST its rows file has a gate row
  (yielded: the rollout was still running) and the release row: no clip row. It runs case ex1 only.

The H3 tree each box serves (the serving project's served-trees file and rollout logs; ancestry from our git):

| box | served H3 tree | record | a23a4f6660ac | d57307c1cdd5 | 232250cdd29c |
| --- | --- | --- | --- | --- | --- |
| f201 | b81e9c0ca24f | served-trees record of 23:24 PST 12-13 | yes | no | no |
| blx04 | 54bc1bd94258 | served-trees record of 04:13 PST 12-14; its rollout of 04:10 PST (its task 11018) failed at the canary at 04:27 PST (the picture job could not reach the box's edge VM) | no | no | no |
| cs04, f202, f301, f302 | 54bc1bd94258 | served-trees records of 19:02 PST 12-13 to 03:45 PST 12-14; f301's rollout (its task 10681) not deployed: fleet window closed, the next opens 19:00 PST 12-14 | no | no | no |
| b20u08, c21u02, c31u08, d27u08, d30u20, f102 | 3170ed33b257 | served-trees records of 12-08 | no | no | no |
| d35u02 (test streams, no users) | 33060df8d39f | served-trees record of 04:10 PST 12-14; vr6's release row of 04:35 PST | yes | yes | yes |

d35u02 serves no users: it is a test-stream box. No box that serves users is on ltx-rt 232250cdd29c or later.

The two lines on a served worker, as they stand:

| line | served tree | rows | verdict |
| --- | --- | --- | --- |
| warm voice against plain first+last, within 0.5 s | 33060df8d39f (d35u02, all three cuts) | plain only: 12.8 / 12.5 / 12.4 s wall (seeds 42-44). No voice row, new or repeated: vr5 ended before its voice legs | not shown |
| the same | b81e9c0ca24f (f201, a23a4f6660ac only) | none: vr3 and vr4 ended with 0 legs | not shown (our own device rows on that tree: +0.28 to +0.44 s repeated voice, +1.1 to +1.3 s new voice) |
| the same | 54bc1bd94258 (blx04, LightX2V, no cuts) | 15.0 and 15.1 s against 12.3-12.7 s: +2.5 and +2.6 s | MISSED, unchanged |
| first voice job after a twin load against warm, within 1.0 s | 33060df8d39f (d35u02, all three cuts) | none: vr5's voice warm-up leg is void (the host restarted inside it) | not shown; whether the twin was loaded before it and whether it ran on a warmed 79872: not known (no worker log line saved) |
| the same | b81e9c0ca24f (f201, a23a4f6660ac only) | none | not shown; a warmed 79872: not known (our own device rows there: +1.8 s, +0.2 s with the warm-up at load) |
| the same | 54bc1bd94258 (blx04, LightX2V, no cuts) | generate 37.4 and 36.1 s after a load, 15.0 and 15.1 s warm | MISSED, unchanged; the first job did not run on a warmed 79872 path |
| ErosMax (h3-10eros-max-r2v), both lines | no served row on a tree with the cuts | old tree, f301 (task 1734): first after load 45.9 s against 25.9-30.2 s warm, wall time | not shown on a tree with the cuts; MISSED on the old tree |

Cells still missing, and whose step each is:

| cell | whose step |
| --- | --- |
| LightX2V on a tree with the cuts: warm voice against plain, new voice and repeated voice apart, seeds 42-44 | the serving project's driver vr6 on d35u02 (its task 10744, run 34025), tree 33060df8d39f on its release 8497ddc90eac; rows about 06:00 PST 12-14 |
| LightX2V first voice job after a twin load on that tree, whether the twin was loaded before it and whether it ran on a warmed 79872 | the same driver's voice warm-up leg (seed 41), if its row carries the worker's load lines: the serving project's step |
| the same cells on a box that serves users | the serving project's tree moves: f201 is on b81e9c0ca24f, every other such box on 54bc1bd94258 or older; its next fleet window opens 19:00 PST 12-14 |
| `keep_audio_encoder` on the reference twins, from a worker load line | the serving project (vr5 saved no worker line; vr6 saves PERF lines) |
| ErosMax (h3-10eros-max-r2v) on a tree with the cuts, both lines | vr6 has ErosMax plain and male new legs at seeds 42-44, on its v1t card; the r2v twin as a serving box loads it: the serving project's step |
| the woman scene | in no driver (case ex1 only): the serving project's step |
| device seconds by stage | vr6 saves the worker's PERF stage lines for each leg; none yet: the serving project's step |
| worker start seconds with MINIMAX_H3_WARMUP_SPLIT_VOICE | the serving project's task 10844 |
| vr6's rows read into this table | ours: one read after vr6 ends, as a new task; this task ends here (one run, no waiting runs) |

Our note d8f6ed8bde19ead6 (04:16 PST 12-14, information only) told the serving project of the three cells no
driver had: ErosMax with a voice, the woman scene and seconds by stage. No request went to it in this read
and no job of ours ran.

"""

A0 = "\n## Twin check\n"
assert s.count(A0) == 1
s = s.replace(A0, "\n" + BLOCK.rstrip("\n") + "\n" + A0, 1)

ADDS = [
 ("    b81e9c0ca24f; blx04, cs04, f202, f301, f302: 54bc1bd94258). ErosMax (h3-10eros-max-r2v) as served on a\n"
  "    tree with the cuts: still missing, in no driver.\n",
  "    State 04:36 PST 12-14 (task 1888, read only; block 'State 04:36 PST 12-14' at the end of section 'Served\n"
  "    rows'): vr5 ended at 04:32 PST with no voice row. It made 4 plain first+last rows on d35u02 (a test box\n"
  "    with no users), tree 33060df8d39f: 460.4 s with the model switch, then 12.8 / 12.5 / 12.4 s wall at seeds\n"
  "    42-44 (the serving project's measure). Its voice warm-up leg is void: the serving project's rollout\n"
  "    restarted the host inside it at 04:22 PST, and its own task then stopped the driver. No worker log line\n"
  "    was saved with the rows, so nothing on the twin load, a warmed 79872 or `keep_audio_encoder`. So neither\n"
  "    line has a served row on a tree with the cuts: warm voice within 0.5 s of plain first+last, not shown\n"
  "    (new voice and repeated voice both without a row); first voice job after a twin load within 1.0 s of\n"
  "    warm, not shown. The legs are now vr6's (its run 34025, d35u02, same tree, release 8497ddc90eac), voice\n"
  "    legs first, rows expected about 06:00 PST 12-14; it also has ErosMax plain and male new legs (on its v1t\n"
  "    card, not stated to be the h3-10eros-max-r2v twin). No box that serves users is on 232250cdd29c or later\n"
  "    (f201: b81e9c0ca24f; blx04, cs04, f202, f301, f302: 54bc1bd94258; blx04's rollout of 04:10 PST failed at\n"
  "    its canary).\n"),
 ("    none made at 04:00 PST; it runs case ex1 only. The woman scene: still missing, in no driver of the\n"
  "    serving project.\n",
  "    State 04:36 PST 12-14: vr5 made the plain seed 44 row (12.4 s wall) and no voice leg at any seed. vr6 (run\n"
  "    34025, d35u02) has the seed 44 voice legs in its plan, none made at 04:36 PST; it runs case ex1 only. The\n"
  "    woman scene: still missing, in no driver of the serving project.\n"),
 ("    driver of the serving project. vr5 will save the worker's PERF log lines with each clip row; none yet.\n",
  "    State 04:36 PST 12-14: vr5's 4 rows carry the request's wall time only; their `log` field is empty, so no\n"
  "    PERF line and no seconds by stage. vr6 plans to save the worker's PERF stage lines for each leg; none yet.\n"
  "    Seconds by stage on a served worker: still missing.\n"),
 ("    33997) on d35u02, tree 33060df8d39f, none made at 04:00 PST; no leg starts after 05:00 PST 12-14.\n",
  "    State 04:36 PST 12-14: the plain twins exist on a tree with the cuts (vr5, d35u02, 33060df8d39f, seeds\n"
  "    42-44: 12.8 / 12.5 / 12.4 s wall), with no voice row beside them. vr6 (its run 34025) runs the voice legs\n"
  "    and then the plain twins again on one release (8497ddc90eac), none made at 04:36 PST.\n"),
]
for anchor, add in ADDS:
    assert s.count(anchor) == 1, anchor[:60]
    s = s.replace(anchor, anchor + add, 1)

tmp = P + ".t1888.tmp"
open(tmp, "w").write(s)
os.replace(tmp, P)
print("ok", len(s.splitlines()))
