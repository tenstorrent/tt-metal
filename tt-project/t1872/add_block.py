"""Task 1872: add the 'State 04:00 PST 12-14' block and bullet lines to STAGE-TABLE-1707.md (one-off)."""
import os, sys
P = "/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md"
s = open(P).read()
if "State 04:00 PST 12-14" in s:
    sys.exit("already there")

BLOCK = """#### State 04:00 PST 12-14: vr4 ended with no voice row (0 of 14 legs); the serving project moved the rows to d35u02, a test box on a tree with all three cuts (task 1872; read only, no job of ours)

One read at 03:56-04:00 PST 12-14: the folders of the serving project's runs 33887 (vr4) and 33997 (vr5), and
its rollout records for the tree each box serves.

- vr4 (run 33887, f201, tree b81e9c0ca24f) ended with no voice row and no clip row: 0 of its 14 legs ran. Its
  rows file holds the plan row and 113 gate rows from 01:35 to 03:54 PST 12-14, every one yielded before the
  first leg (warm plain, seed 41): a real user's stream held f201 or its quiet window after a stream ran
  (85 rows), the warm-only rule closed the box (27 rows: 23 because a model switch runs only on a drained box,
  3 because the other pool box held h3-10eros warm, 1 other), or an H3 hold for a guest proof was on f201
  (1 row, 03:46 PST). f201 was never switched to h3-fast. Its own task 10744 stopped
  it at 03:55 PST 12-14 (`vr4b.rc` 137; `vr4b.lost`: "voice rows move to d35u02 (ready first; f201 held by a
  user's stream)").
- vr5 (run 33997 of the same task, started 03:56 PST 12-14): the same 14 LightX2V legs (h3-fast, 10 s,
  1344x768, case ex1 first+last: warm plain seed 41, plain seeds 42-44, voice warm-up seed 41, then male new,
  male repeat and female new at seeds 42-44), sent to d35u02 through that box's own front door and broker.
  d35u02 is a test-stream box with no users. Its tree row: slot `tt-metal-ltx-rt-b`, head 33060df8d39f, worker
  started 03:24 PST 12-14. No leg starts after 05:00 PST 12-14, and the serving project expects the rows about
  then; its notes say a Flash rollout on d35u02 about 04:45 PST may take the last legs. At 04:00 PST its rows
  file has the tree row only: no clip row. Each clip row will carry the request's wall time and up to 25 lines
  of the worker's log (PERF, load, switch, audio), so the load before the first voice job and what was warm
  can be read from them. It has no ErosMax leg and runs case ex1 only.

The H3 tree each box serves (the serving project's rollout records and vr5's tree row; ancestry from our git):

| box | served H3 tree | record | a23a4f6660ac | d57307c1cdd5 | 232250cdd29c |
| --- | --- | --- | --- | --- | --- |
| f201 | b81e9c0ca24f | served-trees record of 23:24 PST 12-13 | yes | no | no |
| blx04 | 54bc1bd94258 | its task 11007, restart 02:07 PST 12-14, "no tree change" | no | no | no |
| cs04, f202, f301, f302 | 54bc1bd94258 | served-trees file of 03:45 PST 12-14; f301's rollout of 03:42-03:53 PST (its task 10681) not deployed: fleet window closed, the next opens 19:00 PST 12-14 | no | no | no |
| d35u02 (test streams, no users) | 33060df8d39f | vr5's tree row: worker started 03:24 PST 12-14 (the served-trees file still shows b81e9c0ca24f, a record of 23:24 PST 12-13) | yes | yes | yes |

No box that serves users has moved to ltx-rt 232250cdd29c or later. d35u02 is the first served worker on such
a tree (33060df8d39f holds all three cuts); it has no row yet.

The two lines on a served worker, as they stand:

| line | served tree | rows | verdict |
| --- | --- | --- | --- |
| warm voice against plain first+last, within 0.5 s | 33060df8d39f (d35u02, all three cuts) | none yet: vr5's legs, expected about 05:00 PST 12-14 | not shown |
| the same | b81e9c0ca24f (f201, a23a4f6660ac only) | none: vr4 ended with 0 legs | not shown (our own device rows on that tree: +0.28 to +0.44 s repeated voice, +1.1 to +1.3 s new voice) |
| the same | 54bc1bd94258 (blx04, LightX2V, no cuts) | 15.0 and 15.1 s against 12.3-12.7 s: +2.5 and +2.6 s | MISSED, unchanged |
| first voice job after a twin load against warm, within 1.0 s | 33060df8d39f (d35u02, all three cuts) | none yet: vr5's voice warm-up leg (seed 41) | not shown; whether it runs on a warmed 79872: not known |
| the same | b81e9c0ca24f (f201, a23a4f6660ac only) | none | not shown; a warmed 79872: not known (our own device rows there: +1.8 s, +0.2 s with the warm-up at load) |
| the same | 54bc1bd94258 (blx04, LightX2V, no cuts) | generate 37.4 and 36.1 s after a load, 15.0 and 15.1 s warm | MISSED, unchanged; the first job did not run on a warmed 79872 path |
| ErosMax (h3-10eros-max-r2v), both lines | no served row on a tree with the cuts | old tree, f301 (task 1734): first after load 45.9 s against 25.9-30.2 s warm, wall time | not shown on a tree with the cuts; MISSED on the old tree |

Cells still missing, and whose step each is:

| cell | whose step |
| --- | --- |
| LightX2V on a tree with the cuts: plain seeds 41-44, warm voice against plain, a clean repeated-voice row, seed 44 | the serving project's driver vr5 on d35u02 (its task 10744, run 33997), tree 33060df8d39f; no leg after 05:00 PST 12-14 |
| LightX2V first voice job after a twin load on that tree, and whether it ran on a warmed 79872 | the same driver's voice warm-up leg (seed 41) with the worker log lines of its row; if the twin is already loaded by then, the serving project's step |
| the same cells on a box that serves users | the serving project's tree moves: f201 is on b81e9c0ca24f, every other such box on 54bc1bd94258; its next fleet window opens 19:00 PST 12-14 |
| `keep_audio_encoder` on the reference twins, from a worker load line | the serving project (vr5's rows carry worker load lines) |
| ErosMax (h3-10eros-max-r2v) on a tree with the cuts, both lines | in no driver: the serving project's step |
| the woman scene | in no driver (case ex1 only): the serving project's step |
| device seconds by stage | in no driver: the server returns `gen_s` only (vr5 saves the worker's PERF lines with each row, not read yet): the serving project's step |
| worker start seconds with MINIMAX_H3_WARMUP_SPLIT_VOICE | the serving project's task 10844 |
| vr5's rows read into this table | ours: one read after vr5 ends (about 05:00 PST 12-14), as a new task; this task ends here (one run, no waiting runs) |

No request went to the serving project and no job of ours ran.

"""

A0 = "\n## Twin check\n"
assert s.count(A0) == 1
s = s.replace(A0, "\n" + BLOCK.rstrip("\n") + "\n" + A0, 1)

ADDS = [
 ("    as served on a tree with the cuts: still missing, in no driver.\n",
  "    State 04:00 PST 12-14 (task 1872, read only; block 'State 04:00 PST 12-14' at the end of section 'Served\n"
  "    rows'): vr4 ended with no voice row: 0 of 14 legs, every gate read from 01:35 to 03:54 PST yielded (a\n"
  "    user's stream held f201, or the warm-only rule closed it), and its own task stopped it at 03:55 PST 12-14.\n"
  "    The serving project moved the same legs to d35u02 (vr5, its run 33997), a test-stream box with no users\n"
  "    whose worker runs 33060df8d39f since 03:24 PST 12-14: the first served worker on a tree with all three\n"
  "    cuts (a23a4f6660ac, d57307c1cdd5, 232250cdd29c). At 04:00 PST it has no clip row; rows expected about\n"
  "    05:00 PST. So neither line has a served row on a tree with the cuts yet: warm voice within 0.5 s of plain\n"
  "    first+last, not shown; first voice job after a twin load within 1.0 s of warm, not shown, and whether it\n"
  "    runs on a warmed 79872 not known. No box that serves users is on 232250cdd29c or later (f201:\n"
  "    b81e9c0ca24f; blx04, cs04, f202, f301, f302: 54bc1bd94258). ErosMax (h3-10eros-max-r2v) as served on a\n"
  "    tree with the cuts: still missing, in no driver.\n"),
 ("    it runs case ex1 only. The woman scene: still missing, in no driver of the serving project.\n",
  "    State 04:00 PST 12-14: vr4 ended with no leg. vr5 (run 33997, d35u02) has the seed 44 legs in its plan,\n"
  "    none made at 04:00 PST; it runs case ex1 only. The woman scene: still missing, in no driver of the\n"
  "    serving project.\n"),
 ("    whole-clip seconds on a private test worker, not a stage split.\n",
  "    State 04:00 PST 12-14: unchanged, no served row. Seconds by stage on a served worker: still missing, in no\n"
  "    driver of the serving project. vr5 will save the worker's PERF log lines with each clip row; none yet.\n"),
 ("    made at 01:38 PST; no leg starts after 04:30 PST 12-14.\n",
  "    State 04:00 PST 12-14: none made by vr4 (ended 03:55 PST, 0 legs). The same legs are now vr5's (its run\n"
  "    33997) on d35u02, tree 33060df8d39f, none made at 04:00 PST; no leg starts after 05:00 PST 12-14.\n"),
]
for anchor, add in ADDS:
    assert s.count(anchor) == 1, anchor
    s = s.replace(anchor, anchor + add, 1)

tmp = P + ".t1872.tmp"
open(tmp, "w").write(s)
os.replace(tmp, P)
print("ok", s.count("State 04:00 PST 12-14"))
