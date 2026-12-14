"""Task 1889: add the 'State 05:03 PST 12-14' block and bullet lines to STAGE-TABLE-1707.md (one-off)."""
import os, sys
P = "/home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md"
s = open(P).read()
if "State 05:03 PST 12-14" in s:
    sys.exit("already there")

BLOCK = """#### State 05:03 PST 12-14: vr6 ended at 05:00 PST after three failed legs: one warm voice row, two first-after-load voice rows, no repeated-voice row, no plain twin, no ErosMax voice row (task 1889; read only, no job of ours)

One read at 05:02-05:03 PST 12-14: the rows file of the serving project's run 34025 (vr6), once, and its
served-trees file. The copy all figures below come from: `tt-project/state/runs/7370/vr6-rows.copy.jsonl`
(sha256 ff1681d1d973ccf86135dc3015db580c9f590042b884894a707601e3df8ad0b1).

- vr6 (the serving project's task 10744, run 34025; d35u02, its release 8497ddc90eac, tree 33060df8d39f with
  all three cuts) started at 04:34 PST and ended at 05:00 PST with `vr6.rc` 1: its own rule stopped it after
  three legs that did not pass (row `stop-three-fails`, 04:59 PST). It made 5 of its 10 planned LightX2V voice
  legs (h3-fast, 10 s, 1344x768, case ex1, first + last pictures, the voice sent as an audio reference), and
  each leg's row carries the worker's PERF lines. All seconds are the serving project's measure on a test
  box, not a device job of ours:

  | leg | voice | seed | job | result | request wall s | generate s | forwards s | the worker before the job |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | voice warm-up | female6 | 41 | video_189 | ok | 54.4 | 16.27 | 6.12 / 2.55 / 2.56 / 2.57 | up on weights r1: the job itself switched to the twin h3-fast-r2v (36.6 s) |
  | male new | male0 | 42 | video_191 | FAILED after 184.2 s (TT_THROW) | none | none | none | on the twin (a 6 s job on r1 ran between: switches of 1.75 s and 2.14 s) |
  | male repeat | male0 | 42 | video_192 | FAILED after 558.0 s (the same TT_THROW) | none | none | none | cold start at 04:44 PST (load 144.5 s) |
  | female new | female0 | 42 | video_193 | ok | 339.2 | 27.59 | 6.28 / 2.55 / 2.55 / 2.55 | cold start at 04:53 PST (load 133.1 s), on the reference task |
  | male new | male1 | 43 | video_194 | rendered in 14.0 s; the driver's pixel check FAILED | 14.0 | 12.90 | 2.83 / 2.55 / 2.55 / 2.55 | warm: the twin resident, one voice job before it |

  Not run: male repeat at seeds 43 and 44, male new at seed 44, female new at seeds 43 and 44, the three plain
  twins on this release, and every ErosMax leg.
- Line 1, warm voice against plain first+last, within 0.5 s. One warm voice row, a new voice (male1, seed
  43): 14.0 s request wall, 12.90 s generate, of which 10.48 s in the four forwards (first 2.83 s, then
  2.55 s each) and 2.42 s outside them. No plain twin ran on this release. Against vr5's plain rows of about
  an hour before on the same box and tree, one release earlier (12.8 / 12.5 / 12.4 s wall at seeds 42-44):
  +1.2 to +1.6 s. So the line is not shown to hold, and the one row there is reads over it. That row is
  not clean: its clip failed the driver's pixel check ("the video cuts hard mid-clip: frame 14 differs from
  the one before by 50 grey levels", of 41 sampled frames). Repeated voice: no row; the one repeat leg
  failed. (Our own device rows on b81e9c0ca24f were +1.1 to +1.3 s for a new voice and +0.28 to +0.44 s for a
  repeated voice.)
- Line 2, first voice job after a twin load against warm, within 1.0 s: MISSED in both rows that show it.
  - The warm-up leg (seed 41): the twin was not loaded before the leg. The worker was on r1 and the job
    itself made the switch to h3-fast-r2v (36.6 s: `rebuilt=1`, `host_hit=0`, placing 26.8 s). Generate
    16.27 s against 12.90 s warm: +3.4 s, all of it in the first forward (6.12 s against 2.83 s; 2.47 s
    outside the forwards, as warm).
  - The first job after a cold start of the worker (female0, seed 42): the worker came up on the reference
    task (260 fabric tensors, the reference encoders built at load, no switch line in the job). Generate
    27.59 s against 12.90 s warm: +14.7 s. The first forward was 6.28 s (+3.5 s) and 13.66 s lay outside the
    forwards against 2.42 s warm (+11.2 s; an audio encoder reload of 1.15 s is the only part a line names).
  - A warmed 79872: no line names the padded length. At both cold starts the load's warm-up was skipped on a
    mark of another shape (`h3_warm skipped=kernel_cache_complete mark=r1-mystic.t2va.243x768x1344`), and
    the first forward of both first voice jobs was 6.1-6.3 s. So neither first voice job ran on a warmed
    reference path.
- `keep_audio_encoder`: no load line prints it. The worker printed an audio encoder reload on the first voice
  job after each cold start (`h3_audio_enc|ev=reload`, 11.88 s and 1.15 s; a line of the serving worker, not
  of our tree) and none on the next voice job, which had a new voice (male1, seed 43). That is what a kept
  encoder gives after its first use; the setting itself is not shown.
- Seconds by stage from the PERF lines (the serving project's measure on a test box). The warm row: request
  prep 0.16 s (reference conditioning 0.12 s), generate 12.90 s (forwards 2.83 + 3 x 2.55 s), after the
  device 0.60 s; the worker's frame-0 lock line reads 1.52 s. No line gives the reference encode, the picture
  decode or the sound decode, so the 2.42 s outside the forwards is not split and the stage rows of this
  table cannot be filled from them. At each cold start the worker built the audio decoder for nine lengths
  (67.7 s and 46.6 s) and captured their traces (26.2 s and 25.6 s).
- The two failed legs. Both are male0 at seed 42: one on the warm worker right after the switch back to the
  twin, one right after a cold start. Both end in `TT_THROW @ tt_metal/impl/dispatch/system_memory_manager.cpp:670`,
  which in tree 33060df8d39f is the completion-queue wait's timeout ("TIMEOUT: device timeout, potential hang
  detected, the device is unrecoverable"). Each came about 3 minutes after the job's last line before it
  (04:37:22 to 04:40:23 PST after the prep line; 04:46:57 to 04:50:02 PST after the audio encoder reload),
  with no forward line between: the device hung before the first forward ended. The worker was started cold
  after each. The other three voices (female6, female0, male1) rendered. The rows do not say what hung, and
  this read did not look further (read only).
- ErosMax: no row from the planned legs (plain and male new at seeds 42-44 did not run). The only ErosMax
  clip is the driver's end step (`end-reload`, 05:00 PST): one first+last clip with no voice on card
  h3-10eros-max, seed 44, 34.2 s wall, pixel check passed, no PERF lines. That is not the h3-10eros-max-r2v
  twin and not a voice row.

The H3 tree each box serves, from the served-trees file at 05:03 PST 12-14 (unchanged since 04:36 PST but
for the time of f301's record):

| box | served H3 tree | record | a23a4f6660ac | d57307c1cdd5 | 232250cdd29c |
| --- | --- | --- | --- | --- | --- |
| f201 | b81e9c0ca24f | 23:24 PST 12-13 | yes | no | no |
| blx04 | 54bc1bd94258 | 04:13 PST 12-14 | no | no | no |
| cs04, f202, f301, f302 | 54bc1bd94258 | 19:02 PST 12-13 to 04:59 PST 12-14 (f301) | no | no | no |
| b20u08, c21u02, c31u08, d27u08, d30u20, f102 | 3170ed33b257 | 12-08 | no | no | no |
| d35u02 (test streams, no users) | 33060df8d39f | 04:10 PST 12-14 | yes | yes | yes |

d35u02 serves no users: it is a test-stream box. No box that serves users is on ltx-rt 232250cdd29c or later;
the serving project's next fleet window opens 19:00 PST 12-14.

The two lines on a served worker, as they stand:

| line | served tree | rows | verdict |
| --- | --- | --- | --- |
| warm voice against plain first+last, within 0.5 s: new voice | 33060df8d39f (d35u02, all three cuts) | one row (male1, seed 43): 14.0 s wall, 12.90 s generate. Plain: none on this release; vr5's 12.4-12.8 s wall one release earlier: +1.2 to +1.6 s. The clip failed the pixel check | not shown to hold; the one row reads over the line |
| the same: repeated voice | 33060df8d39f (d35u02) | none: the one repeat leg failed (TT_THROW) | not shown |
| the same | b81e9c0ca24f (f201, a23a4f6660ac only) | none | not shown, unchanged |
| the same | 54bc1bd94258 (blx04, LightX2V, no cuts) | 15.0 and 15.1 s against 12.3-12.7 s: +2.5 and +2.6 s | MISSED, unchanged |
| first voice job after a twin load against warm, within 1.0 s | 33060df8d39f (d35u02, all three cuts) | generate 16.27 s (the job itself switched to the twin) and 27.59 s (first job after a cold start) against 12.90 s warm: +3.4 s and +14.7 s; first forward 6.1-6.3 s against 2.83 s | MISSED; the twin was not loaded before the warm-up leg, and neither first job ran on a warmed reference path (the load's warm-up was skipped) |
| the same | b81e9c0ca24f (f201), 54bc1bd94258 (blx04) | as in the 04:36 PST block | unchanged |
| ErosMax (h3-10eros-max-r2v), both lines | no served row on a tree with the cuts | vr6's ErosMax legs did not run; its end step is a plain h3-10eros-max clip | not shown on a tree with the cuts; MISSED on the old tree (f301, task 1734) |

Cells still missing, and whose step each is:

| cell | whose step |
| --- | --- |
| LightX2V on a tree with the cuts: a warm voice row beside a plain twin of the same release, new voice and repeated voice apart, seeds 42-44 | the serving project's (its task 10744): vr6 stopped after three failed legs, and no driver of it runs now |
| LightX2V first voice job after a twin load, with the twin loaded and the 79872 rung warmed before it | the serving project's: its worker skips the load's warm-up on the kernel-cache mark of another shape |
| the two male0 seed 42 voice jobs that ended in a device timeout on 33060df8d39f | not diagnosed; the tree is ours, so the reproduction through a broker lane is ours, as a new task (follow-up of task 1889) |
| the hard mid-clip cut in the male1 seed 43 voice clip | not looked at; ours, as a new task (follow-up of task 1889) |
| the same cells on a box that serves users | the serving project's tree moves; its next fleet window opens 19:00 PST 12-14 |
| `keep_audio_encoder` on the reference twins, from a worker load line | the serving project's: no load line prints it |
| ErosMax (h3-10eros-max-r2v) on a tree with the cuts, both lines | the serving project's: no ErosMax leg ran, and d35u02 has no card of that twin |
| the woman scene | in no driver (vr6 ran case ex1 only): the serving project's step |
| device seconds by stage | the worker's PERF lines give the forwards and the generate total only: the serving project's step |
| worker start seconds with MINIMAX_H3_WARMUP_SPLIT_VOICE | the serving project's task 10844 |

No request went to the serving project in this read and no job of ours ran.

"""

A0 = "\n## Twin check\n"
assert s.count(A0) == 1
s = s.replace(A0, "\n" + BLOCK.rstrip("\n") + "\n" + A0, 1)

ADDS = [
 ("    (f201: b81e9c0ca24f; blx04, cs04, f202, f301, f302: 54bc1bd94258; blx04's rollout of 04:10 PST failed at\n"
  "    its canary).\n",
  "    State 05:03 PST 12-14 (task 1889, read only; block 'State 05:03 PST 12-14' at the end of section 'Served\n"
  "    rows'): vr6 ended at 05:00 PST, stopped by its own rule after three failed legs. On d35u02 (a test box\n"
  "    with no users), tree 33060df8d39f, the serving project's measure: one warm voice row (new voice male1,\n"
  "    seed 43) at 14.0 s wall and 12.90 s generate, with no plain twin on its release; against vr5's plain rows\n"
  "    (12.4-12.8 s) it is +1.2 to +1.6 s, and its clip failed the driver's pixel check (a hard cut mid-clip).\n"
  "    So warm voice within 0.5 s of plain: not shown to hold, the one row reads over it; repeated voice has no\n"
  "    row. First voice job after a load within 1.0 s of warm: MISSED, generate 16.27 s (the job itself\n"
  "    switched to the twin, 36.6 s) and 27.59 s (first job after a cold start) against 12.90 s warm; the first\n"
  "    forward was 6.1-6.3 s against 2.83 s, and the load's warm-up was skipped on the mark of another shape, so\n"
  "    neither ran on a warmed reference path. `keep_audio_encoder`: printed by no load line; an audio encoder\n"
  "    reload (11.9 s, 1.2 s) only on the first voice job after each cold start. Two male0 seed 42 voice jobs\n"
  "    ended in a device timeout (TT_THROW at system_memory_manager.cpp:670), not diagnosed. No ErosMax leg\n"
  "    ran. No box that serves users is on 232250cdd29c or later (served-trees file at 05:03 PST; the next\n"
  "    fleet window opens 19:00 PST 12-14).\n"),
 ("    34025, d35u02) has the seed 44 voice legs in its plan, none made at 04:36 PST; it runs case ex1 only. The\n"
  "    woman scene: still missing, in no driver of the serving project.\n",
  "    State 05:03 PST 12-14: vr6 ended before any seed 44 leg (voice rows at seeds 41, 42 and 43 only). The\n"
  "    woman scene: still missing, in no driver of the serving project.\n"),
 ("    PERF line and no seconds by stage. vr6 plans to save the worker's PERF stage lines for each leg; none yet.\n"
  "    Seconds by stage on a served worker: still missing.\n",
  "    State 05:03 PST 12-14: vr6's rows carry the worker's PERF lines. They give the generate total and the\n"
  "    forwards (warm voice row: 12.90 s, forwards 2.83 + 3 x 2.55 s, 2.42 s outside them; first after a load:\n"
  "    16.27 s and 27.59 s with a first forward of 6.12 and 6.28 s), the serving project's measure on a test\n"
  "    box. No line gives the reference encode or the decodes: seconds by stage on a served worker stay missing\n"
  "    beyond that split.\n"),
 ("    42-44: 12.8 / 12.5 / 12.4 s wall), with no voice row beside them. vr6 (its run 34025) runs the voice legs\n"
  "    and then the plain twins again on one release (8497ddc90eac), none made at 04:36 PST.\n",
  "    State 05:03 PST 12-14: vr6 ended before its plain twins, so no plain row exists on release 8497ddc90eac.\n"
  "    The one warm voice row (14.0 s wall) stands beside vr5's plain rows of one release earlier only (same box\n"
  "    and tree): a same-release twin is still missing.\n"),
]
for anchor, add in ADDS:
    assert s.count(anchor) == 1, anchor[:60]
    s = s.replace(anchor, anchor + add, 1)

tmp = P + ".t1889.tmp"
open(tmp, "w").write(s)
os.replace(tmp, P)
print("ok", len(s.splitlines()))
