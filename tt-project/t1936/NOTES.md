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

## State 11:46 PST 12-15 (run 7679, after compaction 6): kit written, chain launched

- Kit (this folder, copies under /home/smarton/fasth3/data/t1936/job): box/drive1936.py (driver; arms table, per-pass
  sampler and held noise as driver wraps), run1936.sh (job body, 570 s budget, modes fast | speedoff),
  env1936.yaml, blx04-submit.sh (the template, names changed, FASTH3_BLX04_REASON set), chain1936.sh, unset.inc.
- Data folder /home/smarton/fasth3/data/t1936 (ledger #10836): tree/ = git archive of c43101b15110 (models, tests,
  conftest.py, pytest.ini, tt_py_test_utils_common); build /home/smarton/fasth3/data/builds/91b739f8f40b;
  dit_cache/minimax-h3 = real folders with 881 links into data/t1707/eros/dit_cache (remove the links first, never
  follow them, when the folder is cleaned); out/<label>/ = rows.jsonl, frames-<arm>-s<seed>.npy, done-*.json, run logs.
- Checks before launch: collect-only 1 test; device-lint g15blx04 rc 0; killscan clean.
- Chain launched 11:44 PST: `ttp detach chain1936 --idle-ok ... chain1936.sh chain1936
  arms:fast:base,samp-euler-lcm,samp-lcm-euler,samp-lcm,noise-lo,noise-hi,upscale-plain,noise-held,refine3,full:6
  speedoff:speedoff:base:4`. Log state/runs/7679/chain1936.log, rc file beside it; done marker
  /home/smarton/fasth3/data/t1936/chain1936.done; steps in data/t1936/chain-steps.log; state file chain1936.state
  (a relaunch of the same driver adopts a running job).
- 11:45 PST: blx04 held by a live stream of sulphur (occupancy rc 75); the submit waits by itself, looking every 15 s.
  No heavy copy, build or suite on the host while it is held (update 11:40 PST).
- run1936.sh exit codes: 0 done, 7 stopped or out of time or a clip hit the job's time limit (resend), 6 failed, 3 a
  file is missing.
- speed-off = second process load (mode speedoff): QKV/FF_UP/SDPA fidelity hifi4, AGMM accurate, VAE tile overlap 64,
  both passes; its twin is base of the arms job.
- Seconds (update 11:40 PST): no quiet option on blx04; for refine3 or an arm that passes: device seconds of arm and
  base from one job with the 1-minute load, not clean above about 8, gap to 8.0 s in the row.
- Next ROWS note must say: the 33 G free on yyz2-c21u08 was read on /mnt/raid (the coordinator's digest shows 274.5 GB).
- The reply to sulphur's note c2bc2c99e45f7164 was filed as 0abe54bf1a2e166a (914 characters, over the 900 asked).

## Exact next step

1. `ttp detach --check .../state/runs/7679/chain1936.rc`; read data/t1936/chain-steps.log and out/arms/rows.jsonl
   (clips per arm and seed, base sha against the records 2b95fd6e88b0892c / 2a02fc31d753a30e / c61d96a189b42f36,
   the repeat row, samp-euler-lcm against base and samp-lcm-euler against samp-lcm as max frame difference).
2. Exports of every clip (none + k25) with tt-project/t1927/box/export1927.py through fasth3-cpu.
3. Measures by RULE.txt: owner's agent's windows from /home/smarton/chat-run (read only, python -I) if they are
   there, else rows1927.py / region1923.py windows, said as not its measure; LightX2V figure from
   /home/smarton/relayer-momo/momo_h3-lightx2v_s4{2,3,4}.mp4; base must show the aliasing before any arm is read.
4. ROWS note to the chat (under 900 characters) and rows to sulphur on thread c2bc2c99e45f7164 (under 860).
5. Sheet under /home/smarton/fasth3/private/t1936-erosmax-aliasing/.
6. A passing arm: seconds job (arm + base, one job), fasth3-score --device first read, keys to sulphur.
