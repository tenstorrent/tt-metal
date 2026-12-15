# Task 1936: ErosMax fast aliasing arms (teeth, lips, knit), Momo seeds 42-44

no_push: renders, measures and at most a local patch; nothing goes to ltx-rt.
Obligation o948: `ttp obligation progress o948 "<evidence>"` at least every 2 h; `receipt` when the deliverable exists.

## State (11:27 PST 12-15, run 7679)
- 11:20 PST FIRST note sent (first rows 14:30 PST, all rows + sheet 17:30 PST).
- RULE.txt written 11:27 PST before any arm clip exists.
- Coordinator update 11:25 PST: reply to sulphur's note c2bc2c99e45f7164 (yes to the split) before the first
  device job; later rows for sulphur on that thread. Export filter is sulphur's; no other sharpen strength.
- Route: blx04 through its broker by the template (one FastH3 job at a time). blx04 reason: yyz2-c21u08's lane has
  no ErosMax weight file (40.2 G, /mnt/raid 33 G free) and is reported down since 11:06 PST; f201 and f202
  warm-cover 75 at 11:19 PST (user jobs), f202 HOLD; f201 / om-f3-gbh02 kits take only the Flash proof driver.
- Nothing rendered yet. No worktree, no data folder yet.

## Arms (cells)
base = as served: Euler, LOWRES_STEPS=3, REFINE_STEPS=1, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, PROMPT_KEYFRAMES=1
samp-euler-lcm = small Euler, full LCM (local patch: sampler key per pass)
samp-lcm-euler = small LCM, full Euler (same patch)
noise-lo / noise-hi = MINIMAX_H3_REFINE_DENOISE 0.2 / 0.4 (served 0.3)
upscale-plain = MINIMAX_H3_LOWRES_UPSCALE=trilinear
refine3 = MINIMAX_H3_REFINE_STEPS=3 (costs about +4 s)
speed-off = our speed defaults off (second load: fidelity keys hifi4 / AGMM off); per pass would need a patch
On record, not rerun: LCM both passes (arm b of task 1923/1927), 2 full forwards (arms c, d of task 1923).

## Records used
- drive: tt-project/t1923/box/drive1923.py; job body: tt-project/t1735/run1735e.sh; measures: tt-project/t1927/
  (rows1927.py, teeth1927.py, box/export1927.py), tt-project/t1923/ (region1923.py, bg1923.sh, pick1923.py).
- same-noise hashes of arm a (tree 03e000630779): 42 2b95fd6e88b0892c, 43 2a02fc31d753a30e, 44 c61d96a189b42f36;
  prompt ec9cec8320ee02db (tt-project/t1912/box/cases1912.json), picture fa510436a66e3eed (data/t1927/in/home.png).
- build for tip c43101b15110: /home/smarton/fasth3/data/builds/91b739f8f40b; ErosMax tensor cache
  /home/smarton/fasth3/data/t1707/eros/dit_cache (leaf comfy_pruned_v1t_40222982712_resident_adaln).

## Next step
1. note to sulphur (reply c2bc2c99e45f7164); 2. worktree of c43101b15110 under /home/smarton/fasth3/data/t1936/tree
with the sampler-per-pass patch; 3. drive1936.py, run1936.sh, blx04-submit.sh, chain1936.sh; collect-only check;
device-lint; launch chain detached; 4. measures + sheet; ROWS notes.
