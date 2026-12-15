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

## State 11:33 PST 12-15 (run 7679, after compaction 4)
- Notes sent: FIRST 11:20 PST; reply to sulphur on thread c2bc2c99e45f7164 filed as 0abe54bf1a2e166a (914 chars, over the 900 asked).
  Later rows for sulphur: `ttp note --reply c2bc2c99e45f7164 "... [Authored by AI]"`, under 860 chars.
- Coordinator update 11:25 PST: split with sulphur agreed (they: export side; we: latent upscale, refine strength/steps).
  No other sharpen strength. Their rows reach the owner by 14:45 PST; put their figure beside ours on the sheet as theirs.
- Route: blx04 broker by template. Tree of tip c43101b15110 does not exist anywhere: make
  /home/smarton/fasth3/data/t1936/tree (git archive models tests conftest.py pytest.ini + COMMIT), run against build
  /home/smarton/fasth3/data/builds/91b739f8f40b (key of the tip; no C++ change since).
  Pattern kit: tt-project/t1735 (run1735e.sh, chain1735.sh, blx04-submit.sh, env1735.yaml), unset list data/t1735/job/unset.inc.
  Driver base: tt-project/t1923/box/drive1923.py (it ran on yyz2-d30u08, off limits now; base hashes there
  42 2b95fd6e88b0892c, 43 2a02fc31d753a30e, 44 c61d96a189b42f36 may not repeat bit for bit on blx04).
- Arms and keys (as-served = SAMPLER euler, LOWRES_STEPS 3, REFINE_STEPS 1, LOWRES_SCALE 2/3, LOWRES_UPSCALE learned, PROMPT_KEYFRAMES 1, n=4):
  samp-euler-lcm / samp-lcm-euler: no key per pass in the tree; `_denoise` reads MINIMAX_H3_SAMPLER from os.environ at call
  time, so the driver wraps pipeline._denoise_refine and sets the env for that call (landing form: a key
  MINIMAX_H3_REFINE_SAMPLER read where _denoise picks the sampler, pipeline_minimax_h3.py ~5200 / policy.sampler).
  Math: one full forward ending at sigma 0 is the same step under Euler and LCM, so samp-euler-lcm == base and
  samp-lcm-euler == arm b (LCM both) up to fp32-host vs device arithmetic; show with max frame difference.
  noise-lo/hi: MINIMAX_H3_REFINE_DENOISE 0.2 / 0.4 (served 0.3, valid (0, 0.5]). upscale-plain: MINIMAX_H3_LOWRES_UPSCALE=trilinear.
  refine3: MINIMAX_H3_REFINE_STEPS=3. own arm noise-held: wrap pipeline._refine_noise, repeat one latent frame's noise over all frames.
  speed-off: fidelity keys off = second process load (own job), its base twin in that same job.
- LightX2V Momo clips (exported by serving) for the rule's 25 %: /home/smarton/relayer-momo/momo_h3-lightx2v_s4{2,3,4}.mp4 (read only).
- Next: data folder + ledger, tree, drive1936.py, run1936.sh, unset.inc, env yaml, blx04-submit.sh, chain1936.sh, collect-only,
  device-lint, `ttp detach chain1936 --idle-ok ...`, hand off waiting; then exports (t1927/box/export1927.py), measures by RULE.txt, ROWS notes, sheet.
