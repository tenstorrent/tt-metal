# Task 1675 notes (Flash 10 s text: one forward per op group, ours beside the author's, three largest open cuts)

Run 6434 started 18:28 EST 12-09. Files: FB = private/flash-cuts/FLASH-BEYOND.txt, FC = FLASH-CUTS-1606.txt,
Z = ZONES-1637.txt, R7 = ROW7-DESIGN-1643.md, RD = tt-project/t1672/READ-1672.txt, RV = t1652/REVIEW-OPEN-POINTS.md.
Lane T = /mnt/raid/smarton/fasth3-d30u08 (lock yyz2-d30u08).

## Step 1, records (done 18:45 EST; digests of three read-only subagents)

Measured per op group at 73,728 rows, ms a forward (task 1637, ops CSV of the streaming profiler, yyz2-c21u08,
tip e6b750851e27, 47 blocks, load 30.8; Z:8-25): attention op 1380.6 (47 calls, kernel phases not split), ff1 198.6,
ff2 90.4, to_qkv 149.0, to_out 94.7, norms 47.8 (188 + norm_out), scale/shift/gate 16.9, heads split/join 16.2,
in and out 18.3; sum 2012.4; device gaps 4.9; host outside 1.7; profiled forward 2019.0; unprofiled 2037.6 from
ANOTHER job at load 40 (so the profiler's cost was never measured: reviewer of run 6249).
Inside the attention kernel at 73,728: no profile. Estimate scaled from task 1491 (blx04, 77,824 rows, older head;
FB:67-74): Q.K 465, attn x V + accumulate 452, exp/sum 104, rescale 97, max 94, wait for K 48, idle 39, other 25 = 1325.
A/Bs at 73,728: skip the max pass 137.3 ms a forward (task 1643, 126-130 at low load; R7:11-17); constant shift
20-27 ms (task 1652; RV:43-47). Movement between chips: never split from the matmuls (Z:37-49, FB:62-65); only the
epilogue's 3 all-gathers, 10.87 ms (Z:27-34).

Earlier A/Bs (saving; picture rule): LoFi attention all six forwards 345 ms a forward = 2.06 s a clip, miss 3 of 3
(1491); lazy rescale 25 ms, flicker 2.0x/2.9x (1511); float32 one-slot 4 ms (1619); ff1 LoFi 38 ms, to_qkv LoFi 32 ms,
picture not read (1620); to_out row-parallel 14-15 ms, miss (1498); factored weights both layers 0.54 s text (1634),
to_qkv only 0.09-0.15 s text, luma miss (1669); balanced pins first+last 0.48 s landed, text 0.35 s misses flicker,
pulse, luma (1633; FB:120-125); Sol-Attn tau 1.0 2.98 s, tau 1.25 2.52 s, flicker miss 3 of 3 (1581); text rung
73,728 0.39 s landed (1574); decode overlap 32 0.17 s miss (1620); softmax shift 0.12-0.16 s a clip, text misses on
seeds 42 43 45 46, closed (1652).

Open cuts in the records: 4 forwards (clip 10.62 s, FB:230; misses pulse, luma 2.1-2.6 grey, last frame; with the
user); one low-res first forward on text 13.99 -> 12.81 s measured, head dip 2.4-3.4 grey over frames 1-8 (FB:230-233;
with the user); Sol sparse 2.5-3.0 s measured, flicker miss, waits on the user; LoFi on one forward 0.35 s each, risk
high; Sol-H3-VAE decode 0.7-0.9 s estimate, waits on the user; route D (1673, running) 0 to 137.3 ms a forward, at
most 0.82 s, no picture risk (exact), ends under 50 ms; softmax shift repair 31-49 ms a forward, closed; K-wait relay
0.1-0.2 s estimate, never built; bf8 K/V up to 0.2 s; row-7 routes B and C 120-133 ms a forward with picture risk.
Floor (task 1629, FB:11-13, 213-223), likely / best: attention kernel 7.9 / 7.7, linears norms rest 3.7 / 2.9,
decode 1.25 / 0.9, encoders set-up rest 0.34 / 0.19 = 13.2 / 11.7 s; 6.5 s / 4.9 s short of 8.0.

Task 1672 newest (quiet repetition n4, loads 6.20 ours / 4.60 his; RD:20-31): clip 14.122 / 14.468 s; six forwards
12.349 / 12.249; steady forward his ahead 16.6 ms; text encode 0.202 / 0.159; set-up 0.115 / 0.205; audio decode
0.057 / 0.433; video decode 1.383 / 1.405. Loaded n2: 2061.2 / 2031.1 ms; n3: 2063.2 / 2049.5.
Trees on the lane: ours source T/tree-f45ee407c95d on build T/build-a29b7b89691c (the Tracy build 1637's profiler
used), caches T/cache/jit, T/cache/dit. His source T/t1672/tree-4bf18ea1f153 on T/t1672/main-87a83b29395d (HIS
prebuilt main, not ours), caches T/t1672/jit, T/t1672/dit, needs T/t1672/CACHE-OK. Python T/venv/bin/python -m pytest,
drivers in T/t1672/in/ (drive_ours1672.py, drive_his1672.py), env in tt-project/t1672/abjob1672.sh:112-136.
Ours runs bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0), no pins, traced audio; his dynamic length, balanced pins, eager audio.

Model card (FB:198-207, FC:162-169): steps 4 speed / 6 balanced / 8 quality (we serve 6); Euler, fixed grid, no CFG
(same); shift 12 video / 3 audio (same per FC); low-rank weights kept factored (ours multiplied out); INT8 weights
(ours bf16); attention exact dense (ours HiFi2 bf16 dense); VAE 256x256 tiles stock (ours same, overlap 64); no
low-res stage or step cache (same); upscaler: not in records.

## Step 4, code read of his forward against ours (done; subagent, git only)
Same op sequence, neither 4x8 forward is traced, same host loop (sync per step and before each fused gather matmul).
Differences (his / ours), sizes not in code: to_qkv fused all-gather matmul pin (4,6,16) not transposed, 11x10 grid,
5 workers a link (agmm_config.py:125) / table (4,6,16) transposed by the M>N rule, 12x9 grid, 6 workers a link
(utils/matmul.py:849); ff1 (4,3,16) not transposed / transposed; to_out (6,8,6) / (6,8,8); per-token modulation
gathers minimal_matmul (8,1,6) / ttnn.matmul auto; AdaLN ttnn.embedding lookup / resident tables + step selector;
ring SDPA same chunks (256,512) HiFi2, dynamic_local_n True / False; head split runtime_rows True / False; final
all-gathers 4 workers a link / op default; his clones the time embedding each forward. Builds differ: merge base
184ce8bd6b09 (11-30); 87a83b29395d is not an ancestor of ltx-rt. Ring SDPA kernels identical.
Other stages: set-up: his projects all steps' AdaLN tables on the device each clip (fits 0.205 vs 0.115); audio: his
dynamic path forces untraced audio (0.433 vs 0.057); text encode: his encoder runs at dynamic length (guess for
0.159 vs 0.202). Profiler: ENABLE_TRACY defaults ON in both; his build's CMakeCache not yet checked.

## Next step
Rule file RULE-1675.md, then one profile chain on yyz2-d30u08 built from tt-project/t1637 (job1637.sh, drive1637.py,
prof1637.py, split1637.py) and t1667's soak gate (job1667.sh:95-119).

## Job plan (written 2026-12-09 19:00 EST, before any job)

Box pre-check 18:58 EST: lock yyz2-d30u08 held by task 1673, one waiter; load 59.7 (loaded). No profiled JIT
cache exists on the box, so the first profile of each tree is a cold job. His prebuilt main
(T/t1672/main-87a83b29395d) has the streaming profiler (libtt_metal.so string, rtoptions.cpp:154) and Tracy
files in build/lib: no build needed for his tree.

At most 3 jobs, each 570 s, FIFO 32 MiB, each its own `ttp lock yyz2-d30u08` hold in one detached chain:
- J1 ours, cold profile (arm p): tree-f45ee407c95d on build-a29b7b89691c, own JIT cache cache/jit_prof1675,
  clips wex4s-n243-f6-t-s44 then ex4s-n243-f6-t-s44, each stopped at the audio SectionStart.
- J2 his, cold profile (arm q): t1672/tree-4bf18ea1f153 on t1672/main-87a83b29395d, own JIT cache
  t1675/jit_prof_his, his weight cache read as is. Fails or is cut: his column reads 'not measured'.
- J3 ours warm: arm o unprofiled (warm-up + timed clips), then arm p profiled warm (the same-job overhead
  bucket), then arm d (MINIMAX_H3_DYNAMIC_LENGTH=1 unprofiled) only if time is left.
Files: prof1675.py (copy of t1637/prof1637.py), drive_ours1675.py / drive_his1675.py (1672's drivers plus the
profile hooks, made by patch1675.py), job1675.sh (from t1672/abjob1672.sh plus t1667's soak gate),
chain1675.sh, split1675.py (t1637/split1637.py plus a clip filter on the step marks).
Next step: write these, killscan, commit, stage to T/t1675 on the box, ledger entry, `ttp detach` the chain,
hand off waiting.

## Launched 2026-12-09 19:11 EST (run 6434) — the wake reads from here

Done: rule d72a8d2a4441; scripts 8ac3f322aa7e (job1675.sh, chain1675.sh, prof1675.py, patch1675.py,
drive_ours1675.py, drive_his1675.py); staged on yyz2-d30u08 in /mnt/raid/smarton/fasth3-d30u08/t1675
(in/, tree-his and main-his as own copies of 1672's trees, dit-his as a links-only copy, DONE-stage1675),
bin/job1675.sh; hook checked without a device in both trees ("prof hook ok"); ledger entry 8786.

Chain: `ttp detach --step none --idle-ok ... --resumable chain1675 -- bash tt-project/t1675/chain1675.sh`
- pid 4161823, log tt-project/state/runs/6434/chain1675.log, rc file tt-project/state/runs/6434/chain1675.rc
- wake check: `tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6434/chain1675.rc`
- at launch the lock yyz2-d30u08 was held by task 1677 (chain1677b), 2 waiting; my j1 waits its turn.
- order: t1675-j1 (arm p, ours cold profile), t1675-j3 (arms o, p, d: ours unprofiled, profiled warm,
  DYNAMIC_LENGTH=1 if 120 s are left), t1675-j2 (arm q, his cold profile). j1 or j3 ending other than
  0 or 7 ends the chain (exit 0) so the wake reads why. No job is re-run once its arms.txt has a line.

Where the results land (project host):
- /home/smarton/fasth3/data/t1675/chain/{results.txt,done-<tag>,job-<tag>.try<n>.log}
- /home/smarton/fasth3/data/t1675/lane-yyz2-d30u08/jobs/<tag>/{arms.txt,flash-<arm>.log,prof-ended.txt,result}
- /home/smarton/fasth3/data/t1675/lane-yyz2-d30u08/out/ss1675<arm><n>/{prof.<tag>.c<clip>.json,ops.<tag>.csv,<label>-*.json,run.log}
What a result means:
- arm p done = rc 0, passed, non-empty ops CSV, a log line 'ended with Stop'. j3's p clip 2 (steady, warm
  JIT) is the table's source for ours; its overhead bucket = profiled forward minus arm o's forward of j3.
  j1 is the cold profile: reported apart, enters the table only if j3's p has no steady clip.
- arm q (j2) is a cold first run of his tree under the profiler: if its second clip ran, that is his
  column (unprofiled reference 2041.5 ms from task 1672's quiet row, marked 'from another job');
  else 'first clip of its process' or 'not measured' with the reason, his lead = 16.6 ms a forward
  (quiet, task 1672 job 4) with the loaded range 0.082-0.181 s a clip beside it.
- arm d: seconds a clip beside arm o of the same job, load1 at start and end from arms.txt; no picture read.
- a failed job: quote its last 20 log lines and first error line before naming a cause.

Exact next step (wake run, new run dir):
1. read chain1675.log, results.txt, each arms.txt and prof-ended.txt (small reads).
2. cp tt-project/t1637/split1637.py tt-project/t1675/split1675.py; at :150 keep only the DenoiseStep marks
   with m.get("clip") == J.get("clip"); run it per tree:
   split1675.py <prof.json> <ops.csv> --unprofiled-json <arm o clip json> --out <prefix>
   map its rows onto the 12 groups of RULE-1675.md.
3. `ttp note "FIRST: <group row>"`; fasth3-reconcile bucket per group against the A/Bs (digest: task 1637
   table, 1643 max pass 137.3 ms, 1652 softmax 20-27 ms, 1491 LoFi 345 ms, 1620, 1498, 1634, 1669, 1633).
4. write /home/smarton/fasth3/private/flash-cuts/FORWARD-GROUPS-1675.txt: table (ours, his, share, earlier
   A/B, sum against the unprofiled forward), follow-up 17939's three candidates sized (his matmul pins,
   eager dynamic-length against traced, AdaLN row gather and selector upload), the three largest open cuts
   ranked, the largest safe one, the gap to 8.0 s from 14.122 s, what is not known, sources, model card.
5. result.json: message (answer first), cells groups-ours, groups-author, cuts3, author-diff, ONE follow-up
   'Proposal: ...', no_push; `ttp obligation receipt o569`; tp-commit; ledger 8786 stays until the files are read.

## Results (run 6454, written 2026-12-09 about 20:20 EST) — three jobs done, no device job left

Jobs: all rc 0, 19:15-19:41 EST, yyz2-d30u08. 1-minute load at arm start -> end: j1 p 7.68 -> 10.25;
j3 o 4.20 -> 6.19 (quiet); j3 p 6.09 -> 8.12 (quiet at start); j3 d 7.79 -> 15.17 (loaded in the clips,
13.0-16.1); j2 q 3.77 -> 5.00 (quiet).
Split: `fasth3-cpu python -I tt-project/t1675/split1675.py <prof.json> <ops.csv> --out <prefix>`; outputs in
/home/smarton/fasth3/data/t1675/split/{ours-warm,ours-cold,his}.txt. The script's regex puts his block
modulation ops (about 17.0 ms) in "in and out": re-mapped by hand to scale/shift/gate below.

ms a forward, mean chip, forwards 5 and 6 | ours j3 warm | ours j1 | his j2
attention op        | 1399.4 (68.0 %) | 1378.2 | 1385.9 (68.5 %)
ff1                 |  202.5 (9.8 %)  |  201.6 |  207.1
to_qkv              |  150.0 (7.3 %)  |  149.0 |  123.0
to_out              |  107.2 (5.2 %)  |  106.5 |  109.3
ff2                 |   92.8 (4.5 %)  |   92.3 |   93.7
norms               |   48.3          |   48.2 |   49.5
scale/shift/gate    |   17.0          |   17.0 |   17.0 (re-mapped)
heads split/join    |   16.1          |   16.1 |   16.1
in and out          |   18.0 (epilogue all-gathers 10.6) | 15.0 (7.6) | 15.3 (6.6)
sum of op groups    | 2051.2          | 2023.9 | 2016.8
device gaps         |    4.9          |    5.0 |    4.3
host outside        |    1.5          |    1.6 |    2.5
profiled wall       | 2057.6          | 2030.4 | 2023.7
Unprofiled, ours (j3 arm o, 15 steady forwards of 3 clips): 2043.5 ms (s42 2048, s43 2058, s44 2024; first
forward 2113). Profiler overhead: +14.2 ms (0.7 %) same job. His unprofiled: 2041.5 (task 1672, another job),
so his overhead reads -17.8 ms (different jobs). The same code's attention op moved 21 ms between j1 and j3.

Author-diff: only to_qkv differs in both of our runs: his 26-27 ms a forward faster (his pin is not
transposed; same blocking (4,6,16) and fp32 accumulation). His ff1 4.6-5.5 slower, to_out 2.1-2.8 slower,
norms 1.2, ff2 0.9-1.4, host 1.0 slower. Net without attention about -16 ms = his quiet lead 16.6 ms (1672).

Arm d (ours, MINIMAX_H3_DYNAMIC_LENGTH=1 = the author's path and all three of his pins) against arm o, 3 timed
clips each: steady forward 2036.3 vs 2043.5 ms (-7); audio decode 0.429 vs 0.057 s; text encode 0.177 vs
0.201; clip 14.372 vs 14.059 s (+0.313 s slower; loaded). Reconcile arm o: denoise 12.346 + text 0.201 +
audio 0.057 + decode 1.390 = 13.994; residue 0.065 s (gaps between stages).

Follow-up 17939's candidates: (a) his pins: only to_qkv pays, 26-27 ms a forward = 0.16 s a clip (estimate,
profiles of two trees in different jobs); all three together -7 ms measured (arm d, loaded). Not checked that
the output is identical. (b) eager dynamic length: +0.31 s a clip, a loss. (c) AdaLN row gather + selector
upload: at most about 0.01-0.04 s a clip (host outside 1.5 ms + non-gather part of in/out).
In/out group whole: 15-18 ms a forward = at most 0.09-0.11 s a clip (records said 0.1-0.3 s).

Open cuts by the rule (4 forwards and Sol sparse are closed by missed rules unless the user accepts them):
1. low-res first forward 1.18 s measured (1631/1640/1651; head dip 2.4-3.4 grey; waits on the user, 17474)
2. route D at most 0.82 s (estimate, bound from 1643's 137.3 ms; exact by construction; task 1673 owns it)
3. Sol-H3-VAE decode 0.7-0.9 s (estimate; waits on the user)
Largest safe: route D (task 1673). Next safe-by-design one with no owner: his to_qkv pin, 0.16 s estimate.
Gap: 14.122 - (1.18 + 0.82 + 0.7..0.9) = 11.2-11.4 s, 3.2-3.4 s short of 8.0 s.
Follow-up 17940 (repetition 5 of task 1672's table) was not run.

Exact next step: `ttp note "FIRST: ..."`; fasth3-reconcile bucket rows; write
/home/smarton/fasth3/private/flash-cuts/FORWARD-GROUPS-1675.txt; obligation receipt o569; result.json.

## Wrap-up (run 6454, 2026-12-09 about 20:50 EST)
- FIRST: note posted. Table file written: /home/smarton/fasth3/private/flash-cuts/FORWARD-GROUPS-1675.txt
  (copy: tt-project/t1675/FORWARD-GROUPS-1675.txt).
- fasth3-reconcile bucket: every group within the line against task 1637's table; one gap named (max pass:
  zone estimate 94-98 ms against task 1643's measured 137.3 ms; task 1673's timing arm settles it).
- Task 1673 (route D): timing job still waits for the lock; its builder's estimate is about 10 ms a forward.
- yyz2-d30u08: my files removed (t1675/, cache/jit_prof1675, bin/job1675.sh, out/ss1675*, jobs/t1675-*),
  ledger entry 8786 closed. Results stay on the project host in /home/smarton/fasth3/data/t1675/.
- Left: result.json with the message and ONE follow-up 'Proposal: ...' (the author's to_qkv pin).
