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

## State of 12:10 PST (run 7679, after compaction 7): supersedes steps 2 and 3 above

- Chain `chain1936` (launched 11:44 PST) still waits by itself: blx04 is held by a real user's stream (occupancy
  read 11:58 PST: "f201's front door: a real user's stream clip 22532 is dispatched there"). No job sent yet.
- Driver fix before any job ran: arm `full` is n=9 (not 11) with SAMPLER=lcm, LOWRES_STEPS=8, REFINE_STEPS=3: the
  served two-pass recipe of serving's TWO_PASS_ENV as task 1760 read it (t1760/NOTES.md, Part C: num_inference_steps=9).
- Measure kit (all compiled, dry-run on the reference clips):
  - `export1936.py <out> <name>=<frames.npy>...`: `<name>-u00.mp4` (no sharpen) and `<name>-k25.mp4` (as served today).
  - `rows1936.py <clips> <name>=<frames.npy>...` or `--ref <name>=<exported.mp4>...`: rows in `<clips>/measures.jsonl`.
  - `table1936.py <clips>`: rule items 1, 3, 4, 5 per arm and seed, baseline condition first, to `<clips>/table.txt`.
  - `measure1936.sh`: all of it in one run:
    `ttp detach meas1936 --step none -- tt-project/harness/bin/fasth3-cpu bash tt-project/t1936/measure1936.sh`.
  - Background reference of bg.jsonl is the full recipe's clip of the seed (arm `full`), not one-pass dense steps.
- The owner's agent's sweater, mouth and wall scripts are not in /home/smarton/relayer-momo or /home/smarton/chat-run
  (only its still-area flicker: relayer-momo/em/conv/bin/measure.py, one shared still mask over the clips of a run).
  My measure is the records' S in rows1927.py's windows. Calibration on its own job clips (video_14568-14570, after the
  export fix), mine / its figure, seeds 42 / 43 / 44:
  - wall 0.101 / 0.106 / 0.101 against 0.098 / 0.103 / 0.101; still-area F 0.068 / 0.075 / 0.066 against the same;
    F23 0.032 / 0.039 / 0.033 against 0.032 / 0.039 / 0.032: the same measure to 0.003.
  - sweater 1.190 / 0.962 / 0.946 against 0.96 / 0.71 / 0.68; mouth 0.410 / 0.269 / 0.288 against
    0.374 / 0.249 / 0.261: not its windows (mine reads 24-39 % higher on the sweater, 8-10 % on the mouth).
- Reference rows (measures.jsonl; served exports, read only):
  - lx2v-srv (served LightX2V, relayer-momo/momo_h3-lightx2v_s4x.mp4; its sharpen is not known): wall 0.081 / 0.069 /
    0.077; sweater 0.457 / 0.354 / 0.373; mouth 0.262 / 0.324 / 0.183; F 0.036 / 0.035 / 0.036; teeth-pixel shimmer
    5.52 / 7.64 / 4.80.
  - emfast-srv (ErosMax fast as served): teeth-pixel shimmer 5.40 / 10.87 / 9.72.
  - Seed 43: the served ErosMax fast mouth (0.269) is below our LightX2V's (0.324): if my own base clip agrees, the
    baseline condition holds on seeds 42 and 44 only, and an arm must meet item 1 on both (table1936.py reads it so).
- Reading of RULE.txt kept in table1936.py (RULE.txt itself untouched): LightX2V's figure per seed; baseline condition
  per seed, arms read when it holds on 2 of 3 seeds; item 1 not met on a seed where it does not hold.
- Card against what we run (records: t1760/NOTES.md Part C and card read, t1485/comfy-noise-read.md, t1033/NOTES.md,
  t1037/NOTES.md; card https://huggingface.co/TenStrip/10Eros-Max):
  - card: LCM/simple, 8-12 steps, an upscale pass "still optimal", first pass at 0.4-0.6 MP; its workflow: lcm,
    pass 1 simple 8 steps, pass 2 linear_quadratic 3 steps at denoise 0.3 (sigmas 0.813, 0.618, 0.347, 0), shift 12
    video / 3 audio, no CFG, learned 2D upscaler about 1.83x from 0.3 MP, fresh noise for pass 2.
  - ErosMax fast: Euler (arms samp-*), 3 small forwards (not 8: the speed recipe; arm full is the 8+3 reference),
    1 full forward at denoise 0.3 (arms noise-lo / noise-hi, refine3), learned upscaler 1.5x from 896x512 = 0.46 MP
    (arm upscale-plain), shift as the card's.
  - On record already: LCM against Euler on 3+1 (tasks 1923/1927: teeth-pixel shimmer 4.69/6.38/4.76 against
    6.30/8.82/7.69, wall S level, mouth S higher under LCM); 3+2 costs +2.1 to +2.5 s (task 1923); denoise 0.2 only on
    8+3 (task 1741, missed); trilinear against learned only on beta7 (task 808); speed defaults off only on one pass 4
    (task 1422). None settles an arm of this task on 3+1, so none is dropped.

## Exact next step (12:10 PST)

1. `ttp detach --check .../state/runs/7679/chain1936.rc` (a later run: the rc file stays in run 7679's folder); read
   /home/smarton/fasth3/data/t1936/chain-steps.log and out/arms/rows.jsonl as step 1 above.
2. Clips there: start measure1936.sh detached (above); read clips/table.txt; teeth 3x crops (t1923/crops1923.py form).
3. Steps 4-6 above. A ROWS note before 14:30 PST if the first rows slip (blx04 held by a stream since 11:42 PST).

## State of 12:09 PST (run 7679 hand-off, true clock; the labels 12:10-12:14 above ran a few minutes ahead)

- chain1936 still waits by itself on blx04 (a real user's stream holds it since 11:42 PST); no job sent yet.
- New: sheet1936.sh (per arm and seed the 2x2 mp4 base left / arm right with each difference video x8 under it, 3x
  crop videos and stills of teeth and sweater, from the k25 exports; tested on two reference clips: 2688x1536 at
  24 fps, about 13 MB per 48 frames, about 55 s a full pair) and follow1936.sh (detached as `follow1936`: after new
  clips are on disk and once after the chain's end it runs measure1936.sh and sheet1936.sh through fasth3-cpu;
  log and rc in state/runs/7679/follow1936.{log,rc}; its last pass in data/t1936/follow.pass).
- probe1936.sh is the hand-off's retry_when: the chain ended, or table.txt has samp-lcm on three seeds, or 13:45 PST.
- Update of 12:04 PST (order o949, message 6316) is for task 1895 (its ex2 pair on yyz2-d26u08); this task uses
  blx04 only, nothing changed for it.

## Exact next step (after the wake)

1. `bash tt-project/t1936/probe1936.sh`; `tail -5 state/runs/7679/follow1936.log`; data/t1936/chain-steps.log;
   data/t1936/clips/table.txt; out/arms/rows.jsonl (clips per arm and seed, base sha against the records' hashes,
   the repeat row; samp-euler-lcm against base and samp-lcm-euler against samp-lcm as max frame difference).
2. If the wake is the 13:45 PST one with no rows: a ROWS note with the new first-rows time (box free time + about
   50 min: jobs of 600 s, 30 clips, then measures of about 2 min a clip), before 14:30 PST; hand off waiting again
   with a probe without the time line (or a later time).
3. Rows there: ROWS note to the chat (my measure, calibration, box blx04, tree c43101b15110, sheet path) and to
   sulphur's thread c2bc2c99e45f7164 (under 860 characters, `[Authored by AI]`); the page (index.html in
   /home/smarton/fasth3/private/t1936-erosmax-aliasing/ in page1927.py's form: rows table, v/ and c/ files, stamp
   with render date, box, commit; not written yet); teeth look at 3x on c/*-teeth.png for rule item 2.
4. An arm that passes, and refine3: one blx04 job with base and the arm for device seconds with the 1-minute load;
   `fasth3-score --device` first read; keys to sulphur; `ttp obligation receipt o948` when the deliverable is checked.

## Run 7688 (started 12:20 PST 12-15), state at 12:40 PST

Updates taken:
- 12:15 PST (guest box): blx04 is stream-held; if still held at 12:45 PST the arms go to a guest box as preemptable
  broker jobs of at most 600 s (body 570 s), base first on that box, every arm against base of the same box and seed.
  Order when short of time: the two sampler-per-pass arms and the two noise arms before the rest.
- 12:31 PST (message id 6323): the rule's figures are read with the owner's agent's shim.py
  (/home/smarton/relayer-momo/tools/shim.py sha256 68b492605dbc37f1ab36d5637a46e727e05c21121fe4fb0535182e32de3ecd12,
  regflick.py sha256 0b846cede250dc296cbefe6c7914e5119e1ad3206c2550c77aad677dcbeea214; read-only). Run:
  `tt-project/harness/bin/fasth3-cpu env PATH="$PATH" /home/smarton/sulphur/ltx-server/.venv/bin/python -I -B
  /home/smarton/relayer-momo/tools/shim.py <clip.mp4>...` (columns: sweater end/all, mouth end/all, wall end/all,
  hair end/all; end = frames 215-242).
  Windows (x, y, w, h): sweater 400,470,200,130; mouth 590,250,180,120; wall 980,120,200,130; hair 470,330,110,130.
  S = mean |x[t-1] - 2x[t] + x[t+1]| / 2 of (luma minus 5x5 box blur).
- Proof of scale (12:34 PST), /home/smarton/relayer-momo/em2/erosmax_fast_s42.mp4: sweater 0.962 / 1.450, mouth
  0.374 / 1.133, wall 0.098 / 0.078, hair 0.591 / 0.824 (end / all): equal to the owner's agent's 0.962 / 0.374 / 0.098.
- RULE.txt: one dated line added before any arm clip existed (tp-commit 799b75be19cf). Case for the ROWS note: no
  arm clip had been opened, the line was added.
- ROWS note sent 12:30 PST: f302 is the open box, first rows about 15:00 PST. Obligation o948 progress 12:30 PST.

Boxes at 12:38 PST: blx04 stream-held (chain1936 of run 7679 still waits, nothing submitted); f201, f202 held;
om-f3-gbh02 (f302) free.

f302 route (design; files to write in tt-project/t1936/):
- Lane /mnt/sulphur/fasth3, jobs only by `SEND1599_PLAN=<tokens> tt-project/t1599/send1599.sh submit <tag> 570 <label>
  <file under tasks/>` (returns at once, runs warm-cover itself, 75 = not now); `send1599.sh wait` is the probe.
  Tree there: tree-ba296b215de6 with build-f1d42f712847. Weights read in place: /mnt/sulphur/models/v1/v1t.safetensors
  (sha256 equals ours) and upscaler.safetensors. Our ErosMax tt_dit leaf must be built there (own job, T1588_BUILD=1).
- box/drive_flash1936.py: lane driver (# READY1205, _stop_gate, test_t1205; env T1205_ROOT/DEADLINE/PLAN/JOB/STOP_FILE),
  stop path and leaf writer copied from tt-project/t1598/drive_flash1598.py, clip loop from box/drive1936.py; plan
  tokens build | warm | arm names; after each clip the frames npy stays in the lane and box/post1936.py writes
  <name>-u00.mp4, <name>-k25.mp4 (export of today) and <name>-rawwin.mp4 (lossless, only the measure windows kept,
  so shim.py and my windows on raw are bit-exact at about 15-20 MB).
- chain302.sh: build -> warm -> base -> samp-euler-lcm,samp-lcm-euler -> noise-lo,noise-hi -> upscale-plain,refine3 ->
  speed-off; fetch k25 + rawwin + rows.jsonl; box-hours after each job; stops chain1936 (own pid) before its first arm
  job so no arm runs twice; ledger entry for om-f3-gbh02 with an end date.
Next step: write those files, test post1936.py locally, stage, ledger, start the chain detached, ROWS note, hand off
`waiting` by 13:50 PST.

## Run 7688, state at 12:46 PST (after compaction 4)

Done since 12:40 PST:
- `box/post1936.py` written and tested on a synthetic 12-frame clip (stage copy in `/home/smarton/fasth3/data/t1936/stage/in/t1936/`,
  test `/home/smarton/fasth3/data/t1936/stage/test/check_post.py`): box-side export of one clip: `<name>-u00.mp4`, `<name>-k25.mp4`
  (export1936.export) and `<name>-rawwin.mp4` (lossless qp 0, everything outside the shim.py windows and my windows + 8 px set to 128;
  about 11% of the frame kept). Decoded as yuv420p it is bit-exact inside the windows. OPEN: decoded as regflick.py does
  (`-vf crop=w:h:x:y,format=gray`) the crop is not equal to the raw luma (most likely ffmpeg's tv to full range step, the same for
  every clip with the same tags). Check before use: gray crop of rawwin against gray crop of a full-frame lossless encode of the
  same frames; equal = shim.py on rawwin reads what it reads on the whole raw clip.
- `box/drive_flash1936.py.new`: first half assembled (head, arms of drive1936.py 46-81, stop path / leaf writer / load guard of
  t1598/drive_flash1598.py 131-192, 226-227, 230-320, `_sha`, `_host`). Still to add: `_clip`, `_wrap` (drive1936.py 114-201, no
  `_quiet`), `_row`, `_run` (plan tokens build / warm / arms, posts as nice-19 subprocesses), `_MESHES`, fixture + test of
  drive_flash1598.py 617-653 with `_MESHES`.

Exact next step: finish the driver (ast check), write `tasks` files `t1936.env`, `t1936b.env` (+ `T1588_BUILD=1`), `t1936so.env`,
`stage302.sh` (pattern t1713/stage1713d.sh, under `ttp lock om-f3-gbh02 --`), `chain302.sh` (pattern t1713/chain1713e.sh, killscan),
ledger entry (`ttp machines change add om-f3-gbh02 ... --expires`), start `ttp detach t1936-f302 --idle-ok "waits on the om-f3-gbh02
broker" --step none -- bash tt-project/t1936/chain302.sh`, ROWS note, `ttp obligation progress o948`, hand off `waiting` by 13:50 PST.

## Run 7688, state at 12:53 PST (after compaction 5)

Done since 12:46 PST:
- rawwin check settled: `<name>-rawwin.mp4` read through `crop,format=gray` equals a full-frame lossless
  encode in all four shim.py windows (`rawwin == full: True`); both differ from raw luma only by ffmpeg's
  tv-to-full range step, the same for served and exported clips. shim.py on rawwin = shim.py on the raw clip.
- f302 lane route (om-f3-gbh02, blx04 held by a user's stream since before 11:42 PST, still at 12:52 PST):
  driver `box/drive_flash1936.py`, key files `box/t1936.env`, `t1936b.env` (build), `t1936so.env` (speed-off),
  `stage302.sh` ran under `ttp lock om-f3-gbh02`: STAGED, hashes equal on box and here. Ledger #10846
  (expires 2026-12-19). Commit 8bc5954911e1.
- Nothing submitted to any broker yet. blx04 chain1936 (run 7679) has submitted nothing.

Exact next step:
1. `chain302.sh` (pattern t1713/chain1713e.sh; `bash -n`, `ttp killscan`), jobs in this order on label `t1936`:
   plan `build,warm` with `t1936b.env`; plan `base,samp-euler-lcm,samp-lcm-euler,noise-lo,noise-hi` with
   `t1936.env` (resend under a new tag while STOPPED); plan `base,upscale-plain,refine3,full`; then label
   `t1936so`, `t1936so.env`, plan `base`. Start:
   `ttp detach t1936-f302 --idle-ok "waits on the om-f3-gbh02 broker" --step none -- bash tt-project/t1936/chain302.sh`
2. Once a guest job runs: stop my own blx04 chain1936 by its pid (only if it has submitted nothing).
3. ROWS note (rule case: no arm clip opened, dated line added 799b75be19cf; proof of scale exact; box
   om-f3-gbh02; new time), `ttp obligation progress o948`.
4. Served em2 s43/s44 and our LightX2V Momo clips through shim.py (`fasth3-cpu`, `-I -B`).
5. probe1936.sh: pass also when the f302 chain ends or new clips are fetched; result.json `waiting` by 13:50 PST.

## Run 7688, state at 13:03 PST (after compaction 6)

- Rule: message id 6330 confirms the dated line in RULE.txt (commit 799b75be19cf); shim.py scale first, my windows second.
- shim.py rows of the served clips and our LightX2V clips: `/home/smarton/fasth3/data/t1936/shim/served.txt`.
  ErosMax fast as served (em2) end pose sweater 0.962 / 0.712 / 0.681, mouth 0.374 / 0.249 / 0.261 (seeds 42-44):
  equal to the owner's agent's figures. LightX2V `momo_h3-lightx2v_s42.mp4`: sweater 0.420, mouth 0.251 (the
  owner's agent quoted mouth 0.436 for TT Console LightX2V: another file, `momo_console_s42.mp4` not measured yet).
- om-f3-gbh02 lane: `chain302.sh` (detached as t1936-f302 at 12:54 PST) sent one job, t1936fw1 (broker job 844,
  12:55:23 PST). It stopped itself before its start: `hold.out` = `busy: the worker is starting`. Cause as read:
  `job1599.sh` lines 67-72 run the serving project's `ltx-idle-check` at the job's start; its 12-14 version counts
  `/health`'s `preparing` as busy, and the serving worker the broker has just displaced reports that. The worker then
  reloaded its model (12:57-12:59 PST). I stopped my chain at 12:58:27 PST (`ttp detach --stop t1936-f302`).
  Nothing of ours ran on the box: no weight cache, no warm pass, no clip. DO NOT restart chain302.sh as it is: on
  "STOPPED users first before the start" it resends, and each send costs that box's users a model reload.
- Reply to the serving project's note eecb16f47a714a7c filed as 447c856ac0f399d3 (957 chars, over the 900 asked).
- Ledger #10846 (om-f3-gbh02 lane files) end moved to 2026-12-18.
- blx04: a user's stream holds it; chain1936 of run 7679 still waits there and has submitted nothing.
- Next: (1) note to the serving project on thread c2bc2c99e45f7164: what happened at 12:55 PST, and how a guest job
  must enter so their idle check stays idle at its start; (2) ROWS note to the coordinator with the new time;
  (3) `ttp obligation progress o948` before 14:30 PST; (4) hand off `waiting` by 13:50 PST.

## Run 7688, state at 13:18 PST (after compaction 7)

- No arm clip exists yet. blx04: a user's stream holds it; chain1936 (run 7679, pid 3733276) waits and starts by itself.
  om-f3-gbh02: my chain t1936-f302 is stopped (12:58 PST); its first job t1936fw1 (broker job 844) gave way at its
  start check (`hold.out`: `busy: the worker is starting`). Nothing is resent until the serving project answers
  note d4e314a83552b2a9 (reply on its note eecb16f47a714a7c: what a guest job should read to give way, the
  customer-pod check, the 10-minute rule, the users' model reload).
- The on-box `/home/sulphur/ltx-server/deploy/host/ltx-idle-check` (sha256 49c1bc42c5fd..., dated 12-14 03:48 box
  time, after the lane's last use on 12-12) differs from the local copy under /home/smarton/sulphur (936e081d3021...).
  At 13:05 PST it said idle; /health: jobs_running 0, queue_depth 0, tenant_active false. A read of the local tree
  (not the deployed one): "the worker is starting" is the worker's own phase while its broker job (re)starts, so the
  lane's start check and its mid-run check (job1599.sh lines 56-72 and 122) can read busy from the worker's state
  with no user job. Fix plan for tt-project/t1599/job1599.sh (a FastH3 lane script): both checks read what the
  serving project names as the user signal (e.g. /health jobs_running and queue_depth, or only the broker's SIGTERM),
  then `stage1599.sh` restages it. Not done: it waits on the answer.
- chain302.sh now ends (rc 9) on a RESULT with "before the start" instead of sending the next tag.
- The shim.py scale is checked on both quoted reference rows: served em2 clips (sweater end 0.962 / 0.712 / 0.681,
  mouth end 0.374 / 0.249 / 0.261) and `momo_console_s42.mp4` (sweater 0.418, mouth 0.436) = the owner's agent's
  figures. Our LightX2V clips: sweater 0.420 / 0.321 / 0.312, mouth 0.251 / 0.278 / 0.160. Files: data/t1936/shim/.
  Fact for the table: at seed 43 the served mouth figure (0.249) is below our LightX2V's (0.278), so the rule's
  baseline condition would not hold there if base reads like the served clip.
- Notes sent: ROWS about 13:10 PST (no rows by 15:00 PST, not all by 18:30 PST, no real time yet: owed before
  17:00 PST once a box opens); o948 progress 13:10 PST (next before 15:10 PST).
- c21u08: /mnt/raid has 33 G free (the ErosMax weights need 40 G): no arm job there. f201, f202: user jobs.
- probe1936.sh: wakes on the blx04 chain moving or ending, first table rows, or 14:55 PST.
- NEXT: (1) measure1936.sh has no shim.py step and table1936.py reads the rule's items with my windows: put the
  shim.py end-pose figures (k25 and rawwin) in before the first arm clip is measured (see the entry below if done);
  (2) on wake: `ttp steer`, the serving project's answer, the boxes; arm jobs base first, then the two sampler and
  two noise arms; ROWS note after each job; sheet index.html saying whose windows are whose.

## Run 7688, state at 13:30 PST 12-15 (hand-off of this run; compaction 8)

Done since the entry above:
- The measure route reads the rule on the shim.py scale before any arm clip exists (message id 6330): `shim1936.sh`
  (shim.py on every `*-k25.mp4` and `*-rawwin.mp4` of a folder, lines in `<folder>/shim.txt`), `measure1936.sh` makes the
  rawwin files locally and calls it, `table1936.py` reads items 1 and 3 from the shim.py figures (end pose, k25) with the
  raw figure beside them and my own windows as a second column that decides nothing. Commit 86d8abcab89a.
- Coordinator update of 13:18 PST: the order's time is 22:00 PST today; exabox to be checked; one cache question to the
  serving project; ROWS note by 13:50 PST, then at first rows, then before 17:00 PST with the time for all rows and the sheet.
- Sent 13:27 PST: cache question to the serving project, note d1647ca717d1c74d (reply on eecb16f47a714a7c; text in
  `/home/smarton/fasth3/data/t1936/note-cache.txt`): may our guest jobs read its converted ErosMax leaf on om-f3-gbh02 in
  place or copy it into /mnt/sulphur/fasth3. Not answered. d4e314a83552b2a9 (what a guest job reads to give way) is
  delivered and not answered either. Nothing is sent to om-f3-gbh02 before that answer.
- Sent 13:28 PST: ROWS note (`rows-1330b.txt`, 848 characters; the first copy `rows-1330.txt` was 925 and is replaced by it).

Facts read (by subagents; not checked again by me):
- om-f3-gbh02: the serving project's leaf `minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16`
  (531 files, cache_dict.json) is under `/mnt/sulphur/tt_dit_cache/minimax-h3-v1` and `/mnt/sulphur/srv/tt_dit_cache/minimax-h3-v1`;
  the name is what tree ba296b215de6 reads under `$TT_DIT_CACHE_DIR`; our lane cache `/mnt/sulphur/fasth3/cache/dit/minimax-h3/`
  has no ErosMax leaf; ext4 (no reflink), 4.5T free. Its earlier word: never use or copy its cache (t1599/NOTES.md:190).
- exabox (13:20 PST and my one read at 13:27 PST): tree `/data/smarton/fasth3/trees/t1451` at 9ef37adb150f (reads the four
  recipe keys, `learned` too), `models/10eros-max/10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors` (40,222,982,712 B),
  `t1451/upscaler/upscaler.safetensors`, cache leaf `t1451/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/...`
  (531 files). Partition bh_wan_machines at 13:27 PST: 6 nodes allocated, 2 drained, 9 jobs pending, running jobs with
  1 h 13 min, 2 d 5 h and 2 d 5 h left. `submit.sh` queues a job as a pending sbatch behind them.
- exabox, the one line: not staged, because no node is free, 9 jobs wait ahead and only one running job ends within
  days (1 h 13 min), so it cannot give first rows earlier than blx04 or om-f3-gbh02 would after opening; its tree is also
  9ef37adb150f, older than ba296b215de6, and a newer one needs a sync and a build job of up to 30 min.

State of the boxes at 13:28 PST: blx04 behind a user's stream (chain1936 of run 7679, pid 3733276, log 1 line, no rc,
nothing submitted); f201, f202 warm-cover 75; om-f3-gbh02 warm-cover 0, waits on the answer; chain t1936-f302 not running.

Next steps, in order:
1. `bash tt-project/t1936/probe1936.sh` passes when chain1936 moved, the first rows are in the table, or 14:55 PST passed.
   `ttp obligation progress o948` before 15:25 PST; ROWS note before 17:00 PST with the time for all rows and the sheet.
2. blx04 opens: chain1936 runs by itself, `follow1936.sh` measures (shim.py figures included); ROWS note at first rows.
3. The serving project answers d4e314a83552b2a9: put its signal into the start and mid-run check of
   `tt-project/t1599/job1599.sh` (lines 56-72, 122), restage (`stage302.sh`), then one job with base and the two
   sampler-per-pass arms (`T1936_STEPS`, without the arms that already have rows elsewhere). A yes on d1647ca717d1c74d:
   point the lane job at its leaf (or copy it) and drop step `w`'s build.
   The lane collects no frames npy: `rows1936.py` needs a route from the rawwin and k25 files there (not written).
4. exabox: read `submit.sh nodes` once per run; when the queue has cleared, a job on tree t1451 needs no copy
   (drive1936.py not tried on that tree). Never the same arm on two boxes: take it out of the other chain first.
5. Sheet index.html, teeth 3x look, rows to the serving project on thread c2bc2c99e45f7164, hand-off; the lane files of
   ledger #10846 are removed at the end unless a passing arm's landing needs them.

## run 7694, state at 14:05 PST 12-15 (3 compactions so far: read this first)
Done in this run (commit 51091e0d3689 and this one):
- om-f3-gbh02 lane: hold check is now health-only (`t1599/hold-health.sh`, ROUTE names it, old ROUTE kept as
  ROUTE.before-t1936, ledger #10851); pre-send check `pre302.sh` (pod check rc 0, /health idle 600 s);
  one box per arm through `claim1936.sh` + `/home/smarton/fasth3/data/t1936/claims.txt`.
  Reply to the serving project sent (note 8b1888d1d0eb9778 on thread d47fb0cb72c3a90d).
- chain302 (gen g) started 13:41 PST; t1936gw1 (build,warm) sent 13:49:03, STOPPED 13:51:54 by a user job
  (hold-health: queue_depth=1). No clip. I stopped the chain by pid at 14:02 PST (nothing on the broker):
  the cache jobs are no longer needed, see next.
- Update 13:45 PST: the serving project allows reading its leaf in place (note 6b9bf5a9e6c42eee):
  /mnt/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
  (531 files, 41,462,625,169 B). Never /mnt/sulphur/srv/tt_dit_cache. No write there: our own leaf folder
  under /mnt/sulphur/fasth3/cache with symlinks to its files; a new real file in our folder after a job
  = mismatch: stop, ROWS note, build our own leaf. NEXT: make the symlink leaf (move gw1's partial leaf
  aside), restart chain302 with `T1936_GEN=h` and steps without `w` (steps are read from fd 3), reply on
  thread 6b9bf5a9e6c42eee in one line, ROWS note with the new first-row time.
- yyz2-c21u08 (update 13:45 PST): I remove nothing there (a clean-up task does, to 200 G free).
  /mnt/raid/smarton/fasth3-t1936/KEEP.txt written 14:03 PST (24 lines: tree-ba296b215de6,
  build-f1d42f712847, venv, bin, in, cache/jit, upscaler, text_encoder/vae/audio leaves and model folders).
  No copy from blx04 was started. 83 G free at 14:03 PST. NEXT: ledger entry for the folder; find which
  ErosMax files are public (v1t = 10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors 40,222,982,712 B; upscaler is
  already there), anonymous check from the box, download with curl -C - only when free >= size + 100 G,
  sha256 against our copy; then leaf build and arms through templates/broker-box/send.sh.
- exabox: tree t1451 (9ef37adb150f) takes drive1936.py for base, noise-lo, noise-hi, upscale-plain
  (subagent read; it has no MINIMAX_H3_REFINE_COLOR, so its base is not the served base). Job body
  `exa1936.sh` written (cuts clips into parts/ for the fetch). The local worktree t1451 is gone: a clean
  worktree folder named t1451 at 9ef37adb150f is needed for submit.sh. `submit.sh nodes` listed no node
  that passes its check and the account holds 6 nodes against its limit of 4: a submit is refused now.
  Submit line: `tt-project/exabox/submit.sh <wt>/t1451 tt-project/t1936/exa1936.sh --with
  tt-project/t1936/box/drive1936.py --with tt-project/t1936/unset.inc --with
  /home/smarton/fasth3/data/t1912/in/home.png --with /home/smarton/fasth3/data/t1912/in/prompt.txt
  --time 30 --repeat 2 --name t1936-arms --purpose "..."`.
- blx04 chain1936 (pid 3733276) still waits behind the stream; its job body filters arms by claims.

## run 7694, state at 14:16 PST 12-15 (4 compactions; read this entry first)

No arm clip exists yet. Three detached drivers of this run wait and work by themselves:
- om-f3-gbh02 lane: `t1936-f302i` (`T1936_GEN=i bash tt-project/t1936/chain302.sh`; log and rc in
  `tt-project/state/runs/7694/t1936-f302i.{log,rc}`), steps a (base + samp-euler-lcm + samp-lcm-euler), c (base +
  noise-lo, noise-hi, upscale-plain), b (base + refine3, full), s (speed-off). No cache job any more: the serving
  project's leaf (note 6b9bf5a9e6c42eee) is read through our own leaf of 531 symlinks (`leaf302.sh make`, 14:04 PST:
  `LEAF links=531 real=0 folders=1 broken=0 their_writable=532 their_newer=0`); `pre302.sh` runs `leaf302.sh check`
  before each send and a real file of ours, a second leaf folder, a broken link or a newer file of theirs ends the
  chain with rc 9 (then: ROWS note, build our own leaf into /mnt/sulphur/fasth3/cache). Answer sent: 4cef2b6060e93d70.
  The box's users generated about once a minute from 14:05 PST, so the 600 s rule kept every send out so far.
  The first lane job of this run, t1936gw1 (build,warm; 13:49:03 PST), was stopped 13:51:54 PST by the hold check for
  a user job and left no leaf; 171 s recorded in box-hours.
- blx04: chain1936 of run 7679 (pid 3733276, log `tt-project/state/runs/7679/chain1936.log`). The stream ended 13:49
  PST, and from then to 14:11 PST every submit failed with `blx04-submit.sh: Permission denied`: the copy in
  `/home/smarton/fasth3/data/t1936/job/` had no execute bit (my fault; 22 free minutes lost). `chmod +x` at 14:12 PST;
  a new stream holds blx04 since 14:11 PST, the chain tries each minute (150 tries, to about 16:19 PST).
- Claims (`/home/smarton/fasth3/data/t1936/claims.txt`): noise-lo, noise-hi, upscale-plain are om-f3-gbh02's; every
  other arm is taken by the box that sends first (chain302.sh now claims when a job is about to go, `claim_now`, not
  when the step starts to wait; the blx04 job claims at its start). An arm moves only by an edit of that file while its
  box has no clip of it.
- yyz2-c21u08: `t1936-get` (`getwatch1936.sh`; log and rc `tt-project/state/runs/7694/t1936-get.{log,rc}`) asks the box
  every 5 min to run `/mnt/raid/smarton/fasth3-t1936/get1936.sh`, which downloads the public ErosMax low-step file
  (anonymous https, sha256 204b9a5d...476b as our copy's) only when /mnt/raid has the file's rest + 100 G free
  (94 G free at 14:13 PST, 137 G needed). The upscaler is already in the lane there with our sha256 (e45171c8...).
  I removed nothing there and started no copy from blx04; KEEP.txt written 14:03 PST; ledger #10854.
  After GET_DONE: build the converted leaf by broker jobs (41 G more: same df rule, `templates/broker-box/send.sh`,
  device-lint first, compile-only warm pass first), then arms that still have no rows and no other box's claim.
- exabox: no batch. `tt-project/exabox/submit.sh nodes` named no candidate node: our account had 6 jobs on 6 nodes
  against its limit of 4. Tree t1451 (9ef37adb150f) takes base, noise-lo, noise-hi, upscale-plain (`exa1936.sh`).
- ROWS note sent 14:14 PST (`/home/smarton/fasth3/data/t1936/rows-1415.txt`; 913 characters, 13 over the limit: keep
  the next ones shorter). Owed: a ROWS note at first rows; one before 15:45 PST if first rows slip; one before
  17:00 PST with the time for all rows and the sheet.

Next step at a wake (`probe1936.sh` passed): read which driver moved (`tail -n 3` of the three logs). New lane clips
(`/home/smarton/fasth3/data/t1936/f302/out/<label>/*-rawwin.mp4`, `-k25.mp4`) or blx04 clips
(`/home/smarton/fasth3/data/t1936/out/arms/`): measure base and arms with shim.py in the rule's windows (the command
is in the 14:05 entry above), rows per seed against the base of the same job and box, ROWS note. Then write what was
read into `/home/smarton/fasth3/data/t1936/probe.seen` as `<lane post-*.ok count> <lines of chain-steps.log>` and each
read rc file's path into `probe.rcseen`, and set `T1936_WAKE` in the retry_when for the next time note.

## run 7694, added 14:21 PST 12-15: the measure watcher (read after the entry of 14:16 PST)

- `meas1936.sh` runs detached as `t1936-meas` (log and rc in `tt-project/state/runs/7694/`, cap 6 h): for each lane
  folder `<Q>/f302/out/<label>/` it runs `shim1936.sh` on clips with no line in `shim.txt`, the exported k25 clips
  first (`SHIM_ONLY=k25`, then `rawwin`); after each blx04 job end (a new line in `<Q>/chain-steps.log`) it runs
  `measure1936.sh` (exports, measures.jsonl, table.txt, shim.txt under `<Q>/out/arms/clips/`). One CPU batch at a
  time under `fasth3-cpu`. After each batch it writes the time into `<Q>/meas.done`.
- `probe1936.sh` now passes when `meas.done` is newer than the third number of `<Q>/probe.seen`, when clips sit 30
  minutes with no batch, when one of the four rc files is new (lane chain, blx04 chain, download watcher, measure
  watcher), or at `T1936_WAKE` (default 15:25 PST). The run that reads rows writes
  `<lane post-*.ok count> <lines of chain-steps.log> <meas.done>` into `probe.seen` and read rc paths into `probe.rcseen`.
- Lane clips: after the shim lines the watcher (restarted 14:20 PST as `t1936-meas2`) runs `lane1936.sh <folder>`:
  `rows1936.py --ref` on each k25 clip (S wall / knit / mouth, F, F23, teeth; no raw and no luma lines, the lane
  brings no frames), first frames on the u00 clips, background against `full-s<seed>` once step b brought it, then
  `table1936.py <folder>` into `<folder>/table.txt`, on the seeds whose base has a shim line (`T1936_SEEDS`; the
  served clips' rows are copied in from `<Q>/clips/measures.jsonl`). With fewer than three seeds the table stops at
  its baseline condition (2 of 3 seeds): then read `measures.jsonl`, `shim.txt` and `first_frames.jsonl` by hand.
  Dry test on one served clip linked in as base-s42 (14:22 PST, folder removed after): rows, first frames and shim
  lines came out, the table ran to that stop.
- To check at the first lane clips: steps a, c and b share the label t1936 and each lists base. The rule compares an
  arm with the base of its own job: read in `<folder>/rows.jsonl` whether each job rendered base again or kept the
  first job's clip, and say which in the rows.
- At 14:18 PST: no clip anywhere. Lane `t1936ia1` waits (users on om-f3-gbh02 about once every 1-4 minutes, the
  rule wants 600 s); blx04 held by a live stream since 14:11 PST; yyz2-c21u08 94 G free against 137 G.

## Run 7705 (14:37 PST 12-15 on): yyz2-c21u08 by the broker kit (updates of 14:40 and 14:45 PST)
- Orders: arms on yyz2-c21u08 through tt-buddy's broker now (kit: templates/broker-box/send.sh + job.sh, 570 s bodies),
  om-f3-gbh02 and blx04 only as a bonus; exabox: nothing more today. Exported clips (the -k25.mp4 files) of seeds 42-44
  go to /home/smarton/relayer-momo/em4 on blx04 with a README like em2's, by `ttp copy -- rsync`, as soon as the first
  exist; a ROWS note (under 900 characters) the minute they are there. em4 is the only folder there we may write.
- Box facts: lane /mnt/raid/smarton/fasth3-c21u08 (tree-ba296b215de6, build-f1d42f712847, venv, models, cache/dit with
  no ErosMax leaf), v1t.safetensors in /mnt/raid/smarton/fasth3-t1936 (public file, anonymous https 14:23:47-14:34:44 PST,
  sha256 204b9a5de0284e15... equal to ours). No kernel cache for build f1d42f712847: ours is t1936/cache/jit-f1d42f712847 (cold).
- Files of this run: job1936c.sh (box side, job1599's body and stop path for the kit; exits 0 done, 7 stopped, 75 nothing
  opened, 6 failed), stage1936c.sh (stages /mnt/raid/smarton/fasth3-c21u08/t1936), chain1936c.sh (detached as t1936-c21),
  em4_1936.sh (clips and README into em4).
- Claims at 14:55 PST: the om chain sent its job t1936ia1 (base, samp-euler-lcm, samp-lcm-euler) as its gap opened, so
  those two arms stay om's; yyz2-c21u08 takes the arms no box has rendered or sent a job for, checked right before each send.
- Next step after a wake: read the chain's log (state/runs/<run>/t1936-c21.log), `send.sh probe yyz2-c21u08 1936 <tag>`,
  then measures (shim1936.sh, lane1936.sh) on /home/smarton/fasth3/data/t1936/c21/out/<label>.

## Run 7705, state at 15:20 PST 12-15 (5 compactions; read this entry first)
Updates taken: 14:40, 14:45, 15:00, 15:10 PST (acked by `ttp note "update: ..."` at 15:12 PST).
- **Where every arm is rendered (claims.txt; one box per arm):** om-f3-gbh02: base, samp-euler-lcm, samp-lcm-euler
  (job t1936ia1, 14:57-15:01 PST, done) and base, noise-lo, noise-hi, upscale-plain (job t1936ic1, sent 15:11:47 PST).
  blx04: base, samp-lcm, noise-held, refine3, full (jobs 910 and 914, done 15:02 PST) and speed-off (job 920, done
  15:05:57 PST; clips named `speedoff-s<seed>`). Chain logs: `tt-project/state/runs/7694/t1936-f302i.log` (om),
  `/home/smarton/fasth3/data/t1936/chain.log` and `chain-steps.log` (blx04).
- **yyz2-c21u08:** chain `tt-project/t1936/chain1936c.sh`, detached as `t1936-c21b` (log and rc in
  `tt-project/state/runs/7705/`; the first start `t1936-c21` was stopped by me at 15:13 PST for the restart). Leaf job
  `c21w1` = broker job 203, queued 15:08:43 PST behind job 200 (Quad's, box booked for it until 16:04 PST). Steps: w
  (plan build,warm, env c21b.env, up to 8 sends), then the arms named in `/home/smarton/fasth3/data/t1936/c21/arms.txt`
  (one line, comma-joined; default noise-lo,noise-hi,upscale-plain, which om-f3-gbh02 has sent, so the step skips unless
  arms.txt names arms no box has claimed; the driver staged on the box must know each name: re-stage with
  stage1936c.sh after a driver edit). No new job is sent after 21:30 PST (the broker there is upgraded from 22:00 PST).
  Each job reports `ttp progress report result --key c21-<tag>`.
- **Raw file on yyz2-c21u08 (15:00 PST update):** the loader needs it at every load (pipeline_minimax_h3.py
  `_transformer_file_from_env`: `is_file()`, a header read with safe_open for the layout; the leaf's name holds its stem
  and size), and job1936c.sh checks it. So it stays until all arms on that box have their clips, then
  `ssh yyz2-c21u08 rm /mnt/raid/smarton/fasth3-t1936/v1t.safetensors` and a ROWS note with the free space
  (232 G free at 15:13 PST before the leaf; about 191 G with the leaf). KEEP.txt names the leaf and its staging folder.
- **em4:** `/home/smarton/relayer-momo/em4` made 15:07 PST by `tt-project/t1936/em4_1936.py` (not "em4_1936.sh"); the
  watcher `tt-project/t1936/em4watch1936.sh` (detached `t1936-em4`, every 120 s, at most 6 h) adds clips and rewrites
  README.txt. ROWS note sent 15:10 PST. The chain's pull also runs the script.
- **Ledger:** #10854 (folder fasth3-t1936) and #10859 (job folder and leaf), both end in 7 days.
- **Notes sent this run:** ROWS em4 (15:10 PST), ROWS leaf (15:11 PST at 969 characters by mistake, replaced 15:12 PST
  by one of 834), update ack, obligation progress o948 (15:12 PST; next at the latest 17:10 PST).
- **Next:** read the watcher's rows (`/home/smarton/fasth3/data/t1936/f302/out/t1936/{table.txt,shim.txt}`,
  `/home/smarton/fasth3/data/t1936/clips/{table.txt,shim.txt,measures.jsonl}`), judge each arm against the base of its
  own box and seed by RULE.txt, ROWS note at first rows; write arms.txt for yyz2-c21u08 if a follow-up arm is worth a
  job; sheet (sheet1936.sh) under /home/smarton/fasth3/private/; seconds row only for a passing arm (quiet timing job
  on yyz2-c21u08); hand-off.

## Run 7705, state at 15:40 PST 12-15 (hand-off: waiting on rows; 9 compactions in this run)

Orders taken in this stretch: 15:25 PST (message id 6373: upscale-plain, noise-lo, noise-hi side by side on the idle
boxes; speed-off split into its three parts with the seconds of each; noise-held switch check) and 15:35 PST
(yyz2-c21u08 now: its own base + the three arms, all nine clips, the one-box rule lifted for these three arms, clips
named by box; then the three parts with the quiet option; raw file removed when the loader no longer needs it).

Done:
- noise-held: switch checked (drive1936.py:188-197 copies latent frame 1's noise over all frames of the full-size
  pass, as written; at about 72 % noise with one forward the shared pattern stays as picture content). Not rendered
  again. em4's README says DO NOT READ for those clips.
- The three speed-off parts, each a job of its own (the math and accurate keys are read when the model is built):
  so-vae64 (H3_VAE_TILE_OVERLAP=64), so-hifi4 (MINIMAX_H3_FF_UP/QKV/SDPA_MM_FIDELITY=hifi4), so-accurate
  (MINIMAX_H3_AGMM_MODE=accurate). Key files box/t1936sov.env, t1936soh.env, t1936soa.env (staged on om-f3-gbh02 in
  /mnt/sulphur/fasth3/tasks/; on yyz2-c21u08 as env/c21sov.env, c21soh.env, c21soa.env made from c21.env).
  A part folder holds only base-s4x-* clips: em4_1936.py maps them to the part's name (PARTS, part(), so_keys(envfile)).
- om-f3-gbh02: chain t1936-f302i (run 7694) still owes the last 4 clips of noise-lo / noise-hi / upscale-plain (waits
  for 600 s without a generation; one ended 15:29:45 PST). chain302j.sh (detached as t1936-f302j, rc file
  state/runs/7705/t1936-f302j.rc) waits for chain i, then runs steps v, h, x (folders f302/out/t1936sov, t1936soh,
  t1936soa). chain302.sh got the claim cases v, h, x.
- yyz2-c21u08: chain1936d.sh (detached as t1936-c21d, log state/runs/7705/t1936-c21d.log, rc file
  state/runs/7705/t1936-c21d.rc), quiet option on. Job 207 (tag c21d1; label c21a; base + noise-lo, noise-hi,
  upscale-plain) ended RC 0 after 178 s at 15:37 PST: 12 clips done on the box (done-*.json for all), pull to
  /home/smarton/fasth3/data/t1936/c21/out/c21a running at 15:38 PST. Next in that chain: c21v (c21sov), c21h (c21soh),
  c21x (c21soa), plan base each; when every step ended rc 0 it removes /mnt/raid/smarton/fasth3-t1936/v1t.safetensors
  (needed at every load until then; 195 G free at 15:33 PST, about 235 G after) and logs RAW_REMOVED with the free space.
- Serving project answered on thread aee782fc7e77b933: note 1421b247ab73a74a. Its note 598fb40e56050b6a: om-f3-gbh02
  stays ours for guest jobs, f301 always serves, blx04 / f201 / f202 have a stream.
- ROWS note of 15:37 PST sent (867 characters) with the times: nine c21 clips in em4 by 16:10 PST, rows by 16:25 PST;
  parts 16:30 / 16:50 / 17:10 PST, rows and seconds 15 min after each.

Next steps (next run):
1. Rows of the nine c21 clips: f302/out/c21-c21a/shim.txt and table.txt (watcher t1936-meas2), beside that box's own
   base; ROWS note (under 900 characters, rows name their box, the owner's agent's figures beside mine).
2. om-f3-gbh02 rows the same way when its last 4 clips are in (folders t1936*, base folder t1936).
3. Parts: figures from each part folder's shim.txt (its base-s4x lines are the part) beside the box's base folder
   (c21-c21a on c21, t1936 on om); seconds per clip from rows.jsonl (steady clips, drop the first of each process;
   wall_s, the stage lines, before.load1, aiclk); quiet records under the lane's quiet folder (tag t1936-<tag>).
   lane1936.sh has no link step yet that lets table1936.py read a part as an arm: add it or read shim.txt by hand.
4. ROWS note when the raw file is removed (with free space); one if arms are still open at 21:30 PST (no c21 job is
   sent after that: broker upgrade at 22:00 PST).
5. Sheet (sheet1936.sh, under /home/smarton/fasth3/private/): promised 17:00-17:30 PST.
6. If chain d fails with the quiet option, start it again with QUIET=0 and say so. At the task's end remove my staged
   files on om-f3-gbh02. A landing follow-up only if an arm passes RULE.txt.

## Run 7715, state at 15:56 PST (12-15)

- Updates of 15:25, 15:35, 15:45 and 15:50 PST taken and acked. f302 parts chain restarted as `t1936-f302k`
  (order x, h, v: the reverse of yyz2-c21u08; rc file `tt-project/state/runs/7715/t1936-f302k.rc`); it waits for
  `t1936-f302i` (runs/7694), which still owes 4 clips of noise-lo / noise-hi / upscale-plain and waits for 600 s
  without a user generation on the box (the 15:50 update: the serving project's own guest jobs, t9485 / t11193, are
  not users' jobs; pre302.sh reads only the serving worker's /health, so they do not hold it).
- yyz2-c21u08 chain `t1936-c21d` (rc file in runs/7705): base + three arms done (job 207, ROWS note sent 15:49 PST:
  none passes RULE.txt); so-vae64 done (job 208, ROWS note 15:55 PST); so-hifi4 rendered 15:53 PST (job 209), its
  pull runs; so-accurate after it; then the raw file is removed (`RAW_REMOVED` in the chain log; /mnt/raid had 192 G
  free at 15:53 PST, the owner wants 200 G).
- New tool `parts1936.py <base lane folder> <arm>=<part folder> ...`: view folder
  `/home/smarton/fasth3/data/t1936/parts/<base folder name>/` (table.txt by table1936.py) and SEC / STEADY / DELTA
  lines (seconds per clip and stage from rows.jsonl; first clip of a process is cold). Call for yyz2-c21u08:
  `O=/home/smarton/fasth3/data/t1936/f302/out; python3 -I tt-project/t1936/parts1936.py $O/c21-c21a so-vae64=$O/c21-c21sov so-hifi4=$O/c21-c21soh so-accurate=$O/c21-c21soa`
  For om-f3-gbh02 the base folder is `$O/t1936` and the part folders are `$O/t1936soa`, `t1936soh`, `t1936sov`
  (check the names with `ls $O` once chain302 has collected them).
- so-vae64 on yyz2-c21u08 (seeds 42/43/44; base in brackets): sweater 0.934/0.674/0.649 (0.978/0.722/0.696), mouth
  0.380/0.246/0.260 (0.398/0.251/0.266), wall 0.085/0.091/0.098, F 0.0625/0.0721/0.071; detail at frames 0/8/24
  3-4 % under base (item 4 not met on 3 of 3); item 1 on 0 of 3. Seconds steady: 6.70 against 6.40 s a clip; VAE
  decode 1.27 against 1.09 s on the device (13 waves / 392 units against 11 / 336); 699 against 706 ms a step.
  Not clean: load1 18-20, the QUIET rows (on the box, `/mnt/raid/smarton/fasth3-c21u08/quiet/rows.log`, tag
  t1936-<job tag>) say `clean: no` because job1936c.sh has no gate or clip wraps; the quiet option paused one
  FastH3 CPU render (pid 2093622) for each job's window and continued it by its trap.
- Next: ROWS note per part when its shim.txt is in (so-hifi4 about 16:10 PST, so-accurate about 16:25 PST), ROWS
  note at RAW_REMOVED with the free space, om-f3-gbh02 rows when in, sheet (sheet1936.sh), `ttp obligation progress
  o948` by 17:10 PST, then the hand-off.

## Run 7715, state at 16:00 PST (12-15)
- so-hifi4 (yyz2-c21u08 job 209) read and sent (ROWS note 15:58 PST): sweater 0.951/0.687/0.662 against base
  0.978/0.722/0.696 (-2.8/-4.8/-4.9 %), mouth 0.407/0.242/0.237 against 0.398/0.251/0.266, wall 0.085/0.092/0.100,
  F 0.059/0.067/0.069; detail frames 0-24 7-21 % over base (item 4 met 3 of 3); item 1 on 0 of 3, item 3 on 3 of 3.
  Seconds steady 9.89 against 6.40 s (+3.49 s): small forwards 1228 against 706 ms a step, full pass 3.9 against 2.1 s,
  decode unchanged. load1 21.4/19.7. Not clean.
- so-accurate (job c21x1, label c21soa) rendered 15:57 PST; pull and measures pending at 16:00 PST. Rows promised
  about 16:15 PST. After it the chain removes the raw file and logs RAW_REMOVED with /mnt/raid free: ROWS note owed.
- Rule item 2 look, yyz2-c21u08 lane, seed 42 teeth stills (c/<arm>-s42-teeth.png): notches present in base, noise-lo,
  noise-hi (harder gaps), upscale-plain (face distorted): not gone, not weaker. Seeds 43, 44 not looked at (no arm
  meets item 1).
- Sheet: yyz2-c21u08 lane encodes done (9 pairs, 15:57 PST). Parts sheet t1936-sheet-c21p (rc in runs/7715) running
  on parts/c21-c21a -> <page>/yyz2-c21u08-parts for so-vae64, so-hifi4; rerun the same command after so-accurate's
  measures are in (existing files are kept), then page1936.py <page>.
- om-f3-gbh02: t1936-f302i was 25 s from its 600 s wait at 15:59 PST (4 clips owed), then t1936-f302k (x, h, v).
- Next: parts1936.py with so-accurate=$O/c21-c21soa added; ROWS note; which part gives the 10 %; RAW_REMOVED note;
  page; hand-off (waiting on the om-f3-gbh02 chains if they still render).

## Run 7715, state at 16:10 PST (12-15), after the 3rd compaction

Done on yyz2-c21u08 (all jobs of this task there are over; no further job goes there; raw low-step file removed 15:59 PST, /mnt/raid 229 G free, said in a ROWS note):
- base (job 207) steady 6.40 s a clip, load1 17-18. noise-lo 6.42 s, noise-hi 6.40 s, upscale-plain 6.09 s (lane mode of parts1936.py: `parts1936.py --lane $O/c21-c21a` writes seconds.txt). Seconds of these three NOT yet in a ROWS note.
- so-vae64: sweater -4.5/-6.6/-6.8 %, +0.30 s (decode), detail 3-4 % under base. so-hifi4: sweater -2.8/-4.8/-4.9 %, +3.49 s (forwards). so-accurate: sweater -0.7/-1.2/0.0 %, 6.58 against 6.40 s, no stage moves. All sent in ROWS notes (15:53, 15:58, 16:03 PST). No arm or part meets RULE.txt item 1; teeth notches (item 2) present in every arm looked at.
- Sheet: yyz2-c21u08 (9 pairs) and yyz2-c21u08-parts so-vae64, so-hifi4 encoded; so-accurate encodes run as `t1936-sheet-c21p2` (rc in runs/7715), started 16:09 PST.

Open on om-f3-gbh02 (O=/home/smarton/fasth3/data/t1936/f302/out):
- chain `t1936-f302i` (rc and log in runs/7694) owes 4 clips of lane t1936 (upscale-plain s43, noise-lo s44, noise-hi s44, upscale-plain s44). Its job t1936ic3 (sent 16:00:19 PST) was stopped by a user job at 16:01:24 PST with no clip; t1936ic4 waits (PRE_NO jobs_running=1) for 600 s without a user generation.
- chain `t1936-f302k` (rc in runs/7715) waits for f302i, then runs the parts in the order so-accurate (t1936soa), so-hifi4 (t1936soh), so-vae64 (t1936sov).
- watchers `t1936-meas2` (runs/7694) and `t1936-em4` (runs/7705) must stay alive while clips come.

Exact next steps:
1. ROWS note: the om job of 16:00 PST was stopped by a user job; plus seconds of noise-lo, noise-hi, upscale-plain on yyz2-c21u08.
2. When clips are pulled and measured: `parts1936.py $O/t1936 so-accurate=$O/t1936soa so-hifi4=$O/t1936soh so-vae64=$O/t1936sov`; `parts1936.py --lane $O/t1936`; ROWS notes beside that box's own base.
3. Sheets (detached, fasth3-cpu): `sheet1936.sh $O/t1936 <page>/om-f3-gbh02`, `sheet1936.sh /home/smarton/fasth3/data/t1936/parts/t1936 <page>/om-f3-gbh02-parts`; then `page1936.py /home/smarton/fasth3/private/t1936-erosmax-aliasing`; ROWS note with the page path (promised 17:00-17:30 PST).
4. `ttp detach` needs a `ttp note "scale: ..."` first in a run (written 16:09 PST in run 7715).
5. Hand-off: result.json with `message` (chat answer), cells, no_push; remove staged files on the boxes at the task's end (ledger #10854, #10859 and the om entry; rule of message id 5106).

## Run 7715, state at 16:12 PST (12-15): the mechanical end runs detached; a wake reads and writes the hand-off

(Correction to the entry above: `t1936-sheet-c21p2` ended 16:08:34 PST, 9 pairs, 0 bad.)
- ROWS note sent about 16:09 PST: om job of 16:00 PST stopped by a user's job, new times; seconds of noise-lo 6.42, noise-hi 6.40, upscale-plain 6.09 against base 6.40 s on yyz2-c21u08.
- New scripts: `note1936.py <folder> <head> [--tail <text>] <arm>...` (ROWS text from table.txt + seconds.txt, split under 900 chars) and `after1936.sh` (detached as `t1936-after`, rc `tt-project/state/runs/7715/t1936-after.rc`, log beside it; state files in /home/smarton/fasth3/data/t1936/after/: lane, part-soa, part-soh, part-sov, sheet-first, sheet; unsent notes as unsent-*.txt there). It waits for chain f302i (lane t1936) and f302k (parts), runs parts1936.py (lane mode and view /home/smarton/fasth3/data/t1936/parts/t1936), sends the ROWS notes with rows and seconds, encodes the om sheets, writes the page and sends the sheet note (a first time at 17:05 PST with what is there). Ends 0 when all is in, 75 after 16200 s.
- `t1936-sheet-om` (rc in runs/7715) encoded the om lane pairs that exist (11 pairs, ended 16:11:58 PST).
- Item 2 look, so-accurate s42 on yyz2-c21u08 (3x still beside base): notches on the lower teeth edge present in both, not gone, not clearly weaker.

The wake (after `t1936-after.rc` exists):
1. `tail -n 30 tt-project/state/runs/7715/t1936-after.log`; `ls /home/smarton/fasth3/data/t1936/after/` (send any unsent-*.txt by hand, under 900 chars).
2. Read `/home/smarton/fasth3/data/t1936/parts/t1936/table.txt` + `seconds.txt` and `$O/t1936/table.txt` + `seconds.txt` (STEADY / DELTA lines only). Item 2 look on om stills: `<page>/om-f3-gbh02/c/<arm>-s42-teeth.png`, `<page>/om-f3-gbh02-parts/c/<part>-s42-teeth.png` beside `base-s42-teeth.png` (join with `ffmpeg -i a -i b -filter_complex hstack`; PIL is not installed).
3. Clean-up at the task's end (no arm passes, no landing needs the files; rule of message id 5106: only my own files, find -xdev shows no symlink or mount to another place, no process uses them):
   - yyz2-c21u08: `rm -rf --one-file-system /mnt/raid/smarton/fasth3-t1936` (ledger #10854); `/mnt/raid/smarton/fasth3-c21u08/t1936` and the leaf `/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln` (ledger #10859; the leaf sits in the lane's shared cache: remove it only if no process of anyone reads it; else leave it and say so). Then `ttp machines change close <id>`.
   - om-f3-gbh02 (ledger #10846): `cd /mnt/sulphur/fasth3 && rm -rf in/drive_flash1936.py in/t1936 tasks/t1936.env tasks/t1936b.env tasks/t1936so.env out/t1936 out/t1936so` plus the part folders out/t1936soa, out/t1936soh, out/t1936sov and their tasks/*.env (check names with ls first). #10851 (ROUTE hold line) stays as the serving project asked.
4. `ttp obligation receipt o948` after the rows, sheet and answer are delivered; `tp-commit --check`.
5. result.json (run dir of the wake): status done, `no_push`, `message` for the chat, cells (base, samp-euler-lcm, samp-lcm-euler, noise-lo, noise-hi, upscale-plain, refine3, speed-off), tried, artifacts, what the serving project answered (note 1421b247ab73a74a answered by 23d74495720e8d0a: a generation through a front door on f302 is a user's job, keep the 600 s wait; its own guest jobs t9485 / t11193 wait behind mine).

Draft of the chat message (fill the om figures in):
"ErosMax fast aliasing (teeth, lips, sweater), Momo seeds 42-44: no recipe or sampler arm meets the rule written before the clips. Arm to take forward: none. shim.py at the end pose on the export as served, sweater / mouth, seeds 42/43/44, each beside the base of its own box:
yyz2-c21u08 base 0.978/0.722/0.696 and 0.398/0.251/0.266 (our LightX2V: 0.42/0.321/0.312 and 0.251/0.278/0.16), 6.40 s a clip.
- noise-lo 0.965/0.730/0.750, 0.384/0.240/0.236, 6.42 s. noise-hi 0.817/0.773/0.752, 0.315/0.355/0.310, wall flicker doubles (0.20 against 0.09), 6.40 s. upscale-plain 1.021/0.878/0.820, 0.632/0.570/0.460, 6.09 s (-0.31 s).
- speed-off split: VAE tile overlap 64 alone: sweater -4.5/-6.6/-6.8 %, +0.30 s (decode), detail of frames 0-24 3-4 % under base. hifi4 math alone: -2.8/-4.8/-4.9 %, +3.49 s (forwards 1228 against 706 ms a step). accurate alone: -0.7/-1.2/0.0 %, no stage moves (6.58 against 6.40 s, one clip with +0.36 s ahead of its first forward). So the 10 % of speed-off is VAE 64 plus hifi4; accurate gives about 1 %. The rule needs a fall of 25 % of the distance to LightX2V (sweater 0.14 on seed 42): no part reaches it.
- blx04 lane: refine3 no change; samp-lcm and samp-lcm-euler worse on seeds 43, 44; samp-euler-lcm equal to base; noise-held not to be read (the switch fills the frame with noise).
- Teeth at 3x: the notches are present in every arm and part looked at, not gone and not clearly weaker.
om-f3-gbh02 (parts in reverse order): <rows>.
Sheet: /home/smarton/fasth3/private/t1936-erosmax-aliasing/index.html; clips in /home/smarton/relayer-momo/em4."
- Run 7715 handed off `waiting` at 16:13 PST: `retry_when` = the rc file of `t1936-after` exists, or 17:35 PST has passed (epoch 1797384900; then the wake answers with the rows that exist and says what om-f3-gbh02 still owes). Page rewritten 16:12 PST (4 lanes, 48 videos; the om parts lane appears once its view exists).

## Run 7719, wrap-up after the update of 16:20 PST (message id 6390: the arm round is closed), state at 16:31 PST
- Chains ended 16:18 PST by process group, before job ic4 could be sent: t1936-f302i, t1936-f302k, t1936-after.
  Watchers t1936-meas2 and t1936-em4 stopped 16:27 PST with `ttp detach --stop` (measures and em4 were complete:
  53 clips + README). `ttp detach --list` shows nothing running. No job of this task is in any broker
  (om-f3-gbh02: last submit t1936ic3 = job 860, stopped by a user's job 16:01 PST; blx04 chain ended earlier).
- Serving project told (note 362f000d5932b439, reply to 23d74495720e8d0a): om-f3-gbh02 free of our jobs from 16:18 PST.
- Routes from blx04 to om-f3-gbh02 and yyz2-c21u08 read as down from about 16:16 PST (single checks at 16:24:47 and 16:30:17 PST:
  `route (bridge or tunnel) down: the loopback forward refused the connection`). No tunnel or retry loop of mine.
  So: NOT removed: my files on om-f3-gbh02 under /mnt/sulphur/fasth3 (ledger #10846, ends 12-18 00:00 PST): a
  follow-up in result.json removes them by the rule of message id 5106 when the route is back. Left on purpose on
  yyz2-c21u08 for the new task: job folder and leaf (#10859), /mnt/raid/smarton/fasth3-t1936 with get1936.sh (#10854).
- HANDOVER.md written 16:25 PST (commit 7808fa822db1), ROWS note sent 16:26:40 PST (its text is labelled 16:30 PST:
  my label was ahead of the clock). Sheet page rewritten 16:26 PST with the om lane's
  seconds (seconds.txt by `parts1936.py --lane`), 4 lanes, links checked (244, none missing); ROWS note sent 16:27:25 PST (labelled 16:33 PST).
- om-f3-gbh02 lane seconds (steady): base 6.45 s; samp-euler-lcm -0.02 s; samp-lcm-euler +0.26 s (small pass 782
  against 710 ms a step); noise-lo -0.06 s, noise-hi -0.03 s (one steady clip each). Its sweater and mouth rows
  equal yyz2-c21u08's where both exist (base, noise-lo, noise-hi seeds 42, 43; upscale-plain seed 42).
- blx04 lane clip seconds (rows.jsonl of out/arms and out/speedoff; no quiet option, no timing rows): base 6.42-6.72,
  samp-lcm 6.54-6.56 (6.95 first), refine3 10.50-10.74, full 15.3-15.4, speed-off (all three parts) 9.98-10.33 s.
- Conclusion under RULE.txt: no arm goes forward (item 1 on 0 of 3 seeds for every arm and part except noise-hi on
  1 of 3; item 2: notches in every arm). Item 5 was measured on the blx04 lane only (the other lanes have no full clip).
- Hand-off: done, no_push, message = the chat answer arm by arm; follow-up: the om-f3-gbh02 clean-up.
