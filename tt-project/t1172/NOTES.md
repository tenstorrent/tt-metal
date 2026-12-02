# t1172: blx04 data folder before the 14:30 PST submits (12-02)

**JIT rows: this task took none.** Task #1147's own worker took the t789 group at 13:58-14:01 PST
(12 folders, 7.2 G real, `t1147/jitrun-1202-135647-dry/deleted.log`: the folder is named "dry" but
the deletes are real) and `t1048/dit_cache` (5.2 G) at 13:58:52 PST. Task #1147 skips both at its
next wake. `t1115/jit` (11.9 G) and `t875/jit` are left: open task #1165's `prep1165.sh` names
t1115/jit, `t925/prep925.sh` names t875/jit.

**This task deleted nothing.** Every row the rules allowed was already taken; see "Why nothing more".

All times PST, 12-02.

## (a) Numbers

| when | data folder (line 1300 G) | /home free (line 300 G) | source |
|---|---|---|---|
| 12:43-12:50 | 1152.5 G | 478 G | task #1147's read `t1147/read-1202-1237` |
| about 13:40 | 1219 G | about 398 G | the coordinator's watcher |
| 13:54 | | 397 G | task #1147's read `t1147/read-1202-1352` |
| 14:01:41 | | 400 G | this task, first df |
| 14:04:18 | 1207 G | 399 G | this task, `du -sxBG` in 12 s (`du-total-1.txt`) |
| 14:06:03 | passes | 398 G | `harness/bin/fasth3-blx04-disk`, exit 0 |

Room at 14:06: 93 G under the data line, 98 G over the free line. The aim of under 1150 G was not
reached.

## (b) What grew from 12:37 to 13:52 (per-folder reads of task #1147; +65.9 G in the data folder)

| folder | then | now | what | who | kind |
|---|---|---|---|---|---|
| t1123 | 131.5 G | 193.6 G | second device weight cache, `dit_cache-s3m025/minimax-h3/transformer_resident_adaln_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`, 63 G, written 13:28-13:31 | task #1123, row m025hf, job 257 | one-off for each (base, step adapter) pair, not for each job |
| t1168 | 0 | 4.4 G | `jit` 4.2 G (copy of task #1143's), tree copy 0.2 G | task #1168's prep | one-off |
| t1161 | 0 | 1.9 G | `cpu-merged` 1.2 G, `out` 0.6 G | task #1161's CPU arms | one-off for each arm |
| t1160 | 8.1 G | 9.6 G | JIT cache and `out` | task #1160 | grows with new kernels |
| t1150 | 4.4 G | 0.2 G | its own export cleanup | task #1150 | |

/home lost 81 G in that time; about 15 G of it is outside the data folder (not looked at: outside
this task's bounds). From 13:52 to 14:04 nothing in the data folder grew. `shared` is unchanged at
77.2 G.

The 62 G is what task #1147's notes predicted at 12:50 ("task #1123's second cache"). The 13:24
line in `t1123/chains/seq.log` shows its sequence script already stopped on the data-folder line.

### What the nine 14:30 jobs add

None builds a weight cache: `t1168/run1168.sh`, `t1165/run1165.sh` and `t1143/run1143.sh` (task
#1159 runs through it, in `data/t1143`) use links to existing leaves and exit 3 when the leaf's
`cache_dict.json` is missing.

- lossless frames and waveform until export: about 0.37 G a 10 s clip, 0.22 G a 6 s clip; 1-3 G a job;
- JIT caches: `t1168/jit` 4.2 G and `t1143/jit` 4.3 G can grow to about 16 G each on a new head.

Estimate: 10-30 G for all nine, against 93 G and 98 G of room. The check holds through the 14:30
submits unless task #1123 starts a new base (62 G base copy + 63 G a cache); its sequence script
wants 513 G free on /home first, which /home does not have.

## (c) Deletes

None by this task. Taken by task #1147's worker while this task ran (12.4 G):

| path | real size | when |
|---|---|---|
| `/home/smarton/fasth3/data/{t789,t811,t856,t864,t865,t884,t893,t897,t903,t906,t913,t955}/jit` | 7.2 G together (hard-linked copies) | 13:58:15-14:01:15 |
| `/home/smarton/fasth3/data/t1048/dit_cache` | 5.2 G | 13:58:52 |

### Why nothing more

- a. Rows the list allows: all taken (task #1147's `deleted.log`; `scan-1202-1355/del-wcache.sh` is empty).
- b. Weight caches of finished tasks: `t807/dit_cache` 38.6 G is the leaf open task #1168 links
  (`prep1168.sh`, through `t1122/dit_cache`); `t772/dit_cache` 66.8 G is linked by tasks 1122-1125
  and 1131; `t648/dit_cache` 38.6 G by open tasks 890 and 901; `t828/dit_cache` 4.6 G by task 925;
  t940 and t1060 are on the never-touch list.
- c. JIT rows: see the top.

## (d) Measured only, largest first (nothing touched)

| path under the data folder | G | state | proposal |
|---|---|---|---|
| t1123/dit_cache-s3m025 (2 leaves) | 126 | open task #1123 | goes when that base's rows end; nothing sooner |
| t1140/dit_cache | 100.7 | open task #1140 | its chain deletes it at its last step: let that job run first |
| t772/dit_cache | 66.8 | linked store | keep while tasks 1122-1131 are open |
| t1123/h3-layout (base copy, 14 files) | 61.7 | open task #1123 | `run1123s.sh` points the pipeline at it, so it stays while this base's rows run; `seq1123s.sh` removes it with the base's caches when they end |
| t1125/comfy-models | 53.4 | never-touch | keep |
| t807/dit_cache, t648/dit_cache | 38.6 each | linked stores | keep while linked |
| te0817/text_encoders, t498/text_encoders | 24.5 each | LTX (stopped) | the user's word on LTX |
| JIT caches of open tasks: t1165 15.8, t1115 11.9, t925 11.4, t1166 11.0, t1125 10.4, t1124 7.9, t1123 7.2, t1106 6.9, t1140 14.0 (3), t1131 6.5, t1100 6.0, t1160 8.3 (2), t1151 8.4 (2), t1143 8.4 (2), t1168 4.1 | about 150 | open | one shared JIT cache for each tree head instead of a copy a task |
| t1081/exports | 9.4 | finished | task #1147's list |
| t764/masks | 8.5 | not approved | task #1147's list |
| t1151/out: 19 `.yuv` 6.5 G, `.npy` 0.5 G | 7.0 | open task #1151 | export, then delete the frames |
| t1136/out: 12 `.yuv` 4.2 G, 39 `.npy` 1.6 G | 5.8 | task #1136 | export, then delete the frames |
| t1124/out: 21 `.pt` 1.9 G, `.yuv` 0.3 G | 2.2 | task #1124 | keep until its compare ends |
| t1161: cpu-merged 1.2 G, out 0.6 G | 1.8 | open task #1161 | keep |
| t1125/out, t1160/out, t1140/twin | 1.8 | open | keep |

Kept after export (step 5): `t1151/out` and `t1136/out` still hold lossless frames (about 0.34 G a
clip) of clips whose jobs ended. Task #1150's `post1150.py` and task #1143's `post1143.py` delete
theirs after export.

## Checks made

- `df -BG /home`, `du -sxBG` under `timeout 120`, task #1147's two per-folder reads diffed
  (`read-1202-1237/du.tsv`, `read-1202-1352/du.tsv`, `du-d1.raw`).
- The prep, run and chain scripts of tasks #1123, #1140, #1143, #1159, #1165 and #1168 read for the
  paths they name.
- No device job, no submit, no clip rendered, read or measured; no process signalled; no hold file edited.

## Found on the way

- Task #1147's worker ran the 13:41 block after the 13:50 update told it not to. Its deletes were
  inside its own list and rules; nothing of an open task went.
- The watcher's data warning says 1150 G where the check's line is 1300 G.
- `t1123/seq1123s.sh` counts a leaf as 39 G (`LEAF_G=39`) where an H3-layout leaf is 62-63 G, and its floor of 513 G free (`FLOOR=513`) was set for a data line of 1150 G. It removes each row's leaf once that row's clips are exported (63 G each for m025lx and m025hf).
