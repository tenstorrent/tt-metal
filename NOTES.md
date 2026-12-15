# t1891 — device hang, LightX2V reference job (voice + 2 pictures, 10 s, 5 steps) on ltx-rt 33060df8d39f

Run 7375 started 05:15 PST 12-14. Order: msg 5857 (chat c3897f6). Due 07:30 PST 12-14.

## Step A — records (done 05:30 PST)
Serving logs (yyz2-d35u02, read only, log times UTC): /var/log/tt-device-broker/2026-12-14_122927_046.log, ..._124047_047.log.
- Operation timeout of the serving worker: TT_METAL_OPERATION_TIMEOUT_SECONDS=180. Both throws come 180 s after the last device progress
  (TT_THROW TIMEOUT, system_memory_manager.cpp:670).
- Stage: the reference soundtrack (voice) encode. In 047 (job 192, the worker's FIRST job, no weight switch before it): prompt encode
  04:46:34-42 PST, picture encode passed, audio encoder reload done 04:46:57.089 (11.88 s), no further line, throw 04:50:02.
  So the wait that never ended began ~4.6 s after the reload: the T-sharded audio encoder's device forward
  (readback at references.py:325 `encode_audio(waveform[:, None]).float().cpu()`), before pack and any forward.
  In 046 job 191: prompt reused 04:37:22.4, no reload line, throw 04:40:23 → same stage (reference not kept → device encode).
- 046 job 187 (first job, same shape) ran CLEAN: worker 046 spawned with kernels cold (misses=32), load-time warm ran; reference
  encode 103.68 s (reload 31.75 s + compiles). 047 spawned with kernels warm: `PERF|load|h3_warm skipped=kernel_cache_complete`,
  i.e. NO warmup(); only h3_audio_built (9 lengths; corrected 08:00 PST: an eager untraced decode at each length with the CCL pairs kept, 67.7 s, not build only), h3_image_encoders_built, h3_decode_warm (canvases=6), then 9 audio
  decode traces captured (`audio_trace_kept length=178..603`), then job 192 → hang.
- Serving keys: LTX_TRACED=1 H3_TASK=ref2va H3_STEPS=5 MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
  MINIMAX_H3_VIDEO_SHIFT=12.0 MINIMAX_H3_AUDIO_SHIFT=3.0 MINIMAX_H3_LORA_STRENGTH=1.0 TT_DIT_WARM_BUILD_ONLY=1
  TT_METAL_KERNEL_PREWARM=1 TT_DIT_CACHE_VERIFY=1 TT_DIT_HOST_WEIGHT_CACHE=1 PYTHONFAULTHANDLER=1 mesh bh_4x8sp1tp0_ring.
  Server release code (/opt/ltx-server-releases/8497ddc9...) is not readable by my account.
- FastH3 runs of near shapes that were clean: t1860 job 069 (Flash + voice + first/last, tree 33060df8, d30u08, warmup=False,
  no audio traces), t1886 jobs 175-180. Differences of serving: 9 kept audio decode traces before the first encode
  (trace_audio on → `_audio_ccl_transient()` is nullcontext; encoder shares audio_ccl_manager with the decoder),
  TT_METAL_KERNEL_PREWARM=1, LightX2V, the box.
- Hypotheses (unverified): (a) T-sharded reference audio encoder (2381a5e15bfb, caaae1b30075) hangs when it runs after the
  audio decode traces are captured/kept (b5fe2096ada7) — buffers allocated after trace capture / shared CCL pairs;
  (b) timing race hidden by compile gaps. Arms: MINIMAX_H3_AUDIO_T_SHARD=0; no audio traces; encoder warmed before capture.
- Job's own inputs (voice, pictures, prompt, seed) not readable → asked sulphur (note 052be0b0440b87c1); repro uses FastH3's own
  voice + two pictures in the same shape (/mnt/raid/smarton/fasth3-t1793/in/voice on d30u08).
- Notes sent: tt-buddy pre-notice 532d696aa76b1ea6 (≤5 hanging jobs on yyz2-d30u08, 05:35-07:30 PST); sulphur 052be0b0440b87c1.

## Step B — plan (next)
Driver tt-project/t1891/drive1891.py + job1891.sh + job.env (from t1860 drive/job + t1873 LightX2V create). Lane
/mnt/raid/smarton/fasth3-d30u08 (T): tree t1847/tree-33060df8d39f, build build-a29b7b89691c. Load like worker 047:
create_pipeline(warmup=False, task=ref2va, lora ref2v turbo 4step, strength 1.0, dit_fsdp=False), audio decoder built + 9 audio
traces captured (_capture_audio(True)), then the request: voice + 2 pictures, 243 frames 1344x768, num_inference_steps=5.
Stage lines + faulthandler. Send: templates/device-lint.sh then broker-box/send.sh run yyz2-d30u08 1891 <tag> 570 ... under ttp detach.
A hanging job exits non-zero → broker resets and holds the box ~4 min. Then `FIRST hang repro:` note (also --to sulphur).

## Jobs
(none yet)

## Update 05:33 PST 12-14 (coordinator, wins over the first spec)
New order: (1) 33060df8d39f, MINIMAX_H3_AUDIO_T_SHARD=0 against the split on, about 12 cheap tries per arm
(the voice encode alone after a reload, looped, male0 + female0, operation timeout 60 s; off arm first in a job);
then the tip cfce12888e58 the same way. (2) off clean + on hangs = the cut is 2381a5e15bf: `FIRST hang repro`
note, then land `audio_t_shard` False in the two 4x8 presets (key kept; CPU test that fails on base; same sequence
clean on the head cold and warm; seconds of one voice clip; tell-first `ttp note --reply e507442db34a726d`;
ttp push; serve file line 1; sulphur note). (3) op, program, chip, core with the split on by key. (4) off hangs
too or nothing in 12 tries: `ROWS` note, prepare the preset change without landing, commit search.
(5) hard cut of job 194's clip (read on host while a device job runs): `ROWS hard cut:`.
54bc1bd94258 arm: from serving's records (6 clean jobs: 10992, 10993, 11005, 11007, two at 04:55 PST), no device job.
Times told: first rows 06:15 PST, preset on ltx-rt 08:00 PST, op and chip 09:30 PST (`TIME hang:` note if missed).
Order o932 (user msg 5875): `ttp obligation progress o932` at least every 2 h, `receipt` when checked.

## Found 05:35-05:45 PST
- Every voice is padded to 483200 samples (`pad_waveform_to_max_duration`): the device shapes are the same for male0
  and the voices that rendered. The hang is intermittent or sequence dependent, not shape dependent.
- Serving's inputs: /home/smarton/sulphur/ltx-server/tt-project/state/runs/33347/vr/in/{male0,female0,male1}.wav,
  first.jpg, last.jpg, prompt.txt (read only).
- Switch: `_audio_encoder_t_shard(preset)`; presets `"audio_t_shard": True` at pipeline_minimax_h3.py 629 and 656.
- d30u08 lane has tree t1847/tree-33060df8d39f, build-a29b7b89691c, the LightX2V ref2v x1.0 resident cache.
- Notes sent: tt-buddy 532d696aa76b1ea6; sulphur 052be0b0440b87c1; sulphur thread reply dc3f9462b9b72164.

## Driver design (tt-project/t1891/drive1891.py, job1891.sh)
One process per arm (off first). create_pipeline(warmup=False, lora), _prepare_transformer, _warm_audio_decode,
_warm_vae_decode, _capture_audio(True) (9 kept traces), then tries: deallocate the voice encoder, reload, encode
the padded wave under vae_ccl transient + _audio_ccl_transient; one row per try. A device timeout ends rc 6.

## Next step
Write the driver and job script, stage under /mnt/raid/smarton/fasth3-d30u08/t1891, lint, send through the kit.

## State at 06:00 PST 12-14 (after the 7th compaction)

Done:
- Job a1 (broker job 186, 05:52 PST, tree 33060df8d39f, arm off): RC 6 after 36 s, my driver's own error
  (`ValueError: an audio reference must be paired with at least one image or video reference`), no hang. It cost
  one broker reset. Fixed in 8a9e2bead999: the voice goes through `prepare_references` with first + last pictures.
- Job a2 (broker job 190, sent 05:57 PST): tree 33060df8d39f over build a29b7b89691c, arms off then on, 12 tries
  per arm, voices male0 and female0, operation timeout 60 s, load = dit + 9 kept audio decode traces.
  Sender: `$TTP_RUN_DIR/t1891-a2.log/.rc` (run 7375). Rows on the box:
  `/mnt/raid/smarton/fasth3-d30u08/t1891/out/a2/rows.jsonl`, code in `.../t1891/rc/a2`.
- Hard cut of job 194's clip: read on the host, a scene cut by the model at frame 14 (0.58 s), not a fault.
  `ROWS hard cut:` note sent; the same to sulphur on thread e4847ffda3a79e4f (note 95620fa36edde279, with my
  times: first rows 06:55 PST, preset change on ltx-rt 08:30 PST, op and chip 10:00 PST).
- Notes so far: tt-buddy 532d696aa76b1ea6; sulphur 052be0b0440b87c1, dc3f9462b9b72164, 95620fa36edde279.
- `ttp obligation progress o932` sent 05:55 PST.

Next step, exactly:
1. Read a2's rows. Off clean on all tries and on hangs: `FIRST hang repro:` note (also on thread
   e4847ffda3a79e4f), then the preset change (`"audio_t_shard": False` in the two 4x8 presets of
   `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`, key kept) with its CPU test, the same loop on the
   exact head, the ltx-rt-mac tell-first note (`ttp note --reply e507442db34a726d`), checks, review, `ttp push`.
2. Nothing hangs: add what serving's worker has and my loop lacks, one at a time: the pipeline-path try
   (`T1891_PIPE=1`), `T1891_LOAD=dit,traces,vaewarm`, timeout 180 s, then whole clips; `ROWS hang repro:` note
   with every difference.
3. Then the tip cfce12888e58 the same way (stage its tree with rsync --link-dest; reuse the build only if
   `git diff --stat 33060df8d39f cfce12888e58 -- ttnn/cpp tt_metal` is empty).

## State at 06:10 PST 12-14 (after the 8th compaction; run 7375 hands off `waiting` here)

Done since 06:00 PST:
- Job a2 (broker job 190, rc `0 461`), tree 33060df8d39f over build a29b7b89691c, yyz2-d30u08, timeout 60 s,
  load = dit + 9 kept audio decode traces, `trace_denoise` false (warmup=False):
  - arm off: create 18.81 s, audio_decode_warm 185.88 s (cold compiles), capture 34.67 s, 0 tries (out of time).
  - arm on (split on, key unset): create 18.73 s, warm 107.11 s, capture 34.91 s, 12 of 12 tries clean: try 0
    male0 14.31 s (first compile), then 0.11-0.12 s each, reload 0.28-0.35 s, latents [2, 32, 604], finite, the
    same per voice on every try (male0 sha 378f240390b4, female0 231f7907efbd).
  So the looped voice encode alone, split on, after the kept audio decode traces: no hang. A try costs 0.4 s.
- Preset change prepared, NOT landed: commit 30b655588402 (`"audio_t_shard": False` in the (4, 8) Blackhole
  preset, key `MINIMAX_H3_AUDIO_T_SHARD=1` turns it on; the quad (4, 32) preset keeps True). Test
  `test_build_audio_encoder_is_unsharded_on_the_4x8_blackhole_preset_and_the_key_time_shards_it` fails on base
  (`assert True is False`), 12 passed on head. Commit needs `SKIP=check-models-do-not-import-tests` (a hook
  trips on models/tt_dit/tools/diffvae_bench.py:756, not mine).
- Tip tree staged on the box: /mnt/raid/smarton/fasth3-d30u08/t1891/tree-cfce12888e58 (cp -al of the 33060 tree
  + the 7 files the tip changes, all under models/tt_dit; `git diff --stat 33060df8d39f cfce12888e58 -- ttnn/cpp
  tt_metal` is empty, so build a29b7b89691c serves it).
- Chain sent 06:08 PST (first job: broker job 196), detached (`tt-project/t1891/chain1891.sh`; log and rc `t1891-chain.log/.rc` in run
  folder 7375): one arm per broker job so each has the whole 570 s; it stops at the first job that does not end 0.
  a3 = 33060df8d39f off x60, a4 = 33060df8d39f on x200, a5 = tip cfce12888e58 off x60, a6 = tip on x200.
  Rows: /mnt/raid/smarton/fasth3-d30u08/t1891/out/<tag>/rows.jsonl, code in .../t1891/rc/<tag>.

Differences between my loop and serving's worker job (for the rows notes):
warmup=False and `trace_denoise` false (serving: warm worker with traced denoise, so the encoder's reload goes
through `_release_denoise_traces()`: 11.88 s / 1.15 s there, 0.3 s here); the voice encode is called directly (no
prompt encode and no picture encodes before it in the same call); no whole clip before it (no denoise, VAE decode
or audio decode trace replay between encodes); timeout 60 s, not 180 s; no TT_DIT_WARM_BUILD_ONLY=1,
TT_METAL_KERNEL_PREWARM=1, TT_DIT_CACHE_VERIFY=1, LTX_QUALITY=high; no second transformer resident (serving's
bank_free_mb 915->838 is tighter); box yyz2-d30u08, not yyz2-d35u02.

Next step, exactly (the wake reads rows and judges, standard tier):
1. `tail -20 <run 7375>/t1891-chain.log`; per tag `ssh yyz2-d30u08 "cat $L/t1891/rc/<tag>; grep -c '\"kind\": \"try\"'
   $L/t1891/out/<tag>/rows.jsonl; tail -3 $L/t1891/out/<tag>/rows.jsonl"` (L=/mnt/raid/smarton/fasth3-d30u08).
2. A split-on job hung and off is clean: `FIRST hang repro:` note (+ `ttp note --reply e4847ffda3a79e4f`), then
   land 30b655588402 from a land branch off origin/ltx-rt (same loop clean on the exact head, tell-first
   `ttp note --reply e507442db34a726d`, `ttp checks --target origin/ltx-rt`, ponytail review, `ttp push --detach`,
   serve file line 1 by rename, sulphur note), then op, program, chip and core with the split on by key.
3. Nothing hung: `ROWS hang repro:` with the counts; then the replay of serving's worker in one process: a driver
   mode with `create_pipeline(warmup=True)` (traced denoise), timeout 180 s, whole clips with male0 at seed 42
   looped (voice + first + last pictures, 243 frames, 5 steps), the serving keys above; split on first here,
   since off is only the control once on hangs. Then the same on the tip. The driver's `T1891_PIPE=1` try
   (pipeline path to the pack) is written but has never run; its errors are fatal (rc 6 = one broker reset).
4. Times told: preset change on ltx-rt 08:30 PST "if the rows name it", op and chip 10:00 PST: write a
   `TIME hang:` note before either passes if it will be missed. `ttp obligation progress o932` with each rows note.

## State at 06:42 PST 12-14 (run 7389, after its 3rd compaction)
Update 06:20 PST (wins): the preset change goes first, then the reproduction with the split on by its key.
- Serving's rows (its data): d35u02, tree 33060df8d39f, `MINIMAX_H3_AUDIO_T_SHARD=0`: 0 of 6 hangs (video_197..202) against
  2 of 4 with the split on. Rows: /home/smarton/sulphur/ltx-server/tt-project/state/runs/34093/so6/rows.jsonl (read only).
- Own loop jobs on yyz2-d30u08 (build a29b7b89691c, timeout 60 s, voice encode alone, no DiT on the device, no traced
  denoise): 33060df8d39f a2 on 12/12, a3 off 60/60 (job 196), a4 on 200/200 (job 197, 268 s); tip cfce12888e58 a5 off
  60/60 (job 198, 399 s), a6 on 200/200 (job 199, 255 s). Not reproduced: 412/412 on, 120/120 off, shas equal
  (male0 378f240390b4, female0 231f7907efbd).
- Land branch `...-light-land`, head c1386094baad on 0ef5cfaa8ead: the 4x8 preset's `audio_t_shard` False, key kept,
  one CPU test (13 added lines). `ttp checks --target origin/ltx-rt`: 4 checks passed on c1386094baad.
- Reply to serving sent: note 0b04e2749777b424 (thread 805cacbc33e97f25), landing told for about 07:45 PST.
- Drivers now take `T1891_TRACE=1` (traced denoise), `T1891_UNTIMED`, the quiet kit's gate and marks, arm `def` (key
  unset, the tree's preset decides) and `T1891_KEYS`. `chainh.sh` sends one job through send.sh (which runs the lint
  itself: no lint call of our own) with `BROKER_BOX_QUIET=1`.
- Head tree on the box: /mnt/raid/smarton/fasth3-d30u08/t1891/tree-c1386094baad.
- Job h1 sent 06:40 PST (detached, `$TTP_RUN_DIR/h1.rc`, run 7389): arm def, 4 whole voice clips traced (2 untimed),
  then 40 voice encodes. Rows: `$L/t1891/out/h1/rows.jsonl`, rc `$L/t1891/rc/h1`, QUIET row in `$L/quiet/rows.log`.

### Next steps, in order
1. Read h1 (pipeline row: audio_t_shard false, trace_denoise true; clips' seconds; tries clean, shas as above).
2. `ROWS hang repro:` note (ttp note and to sulphur), `ttp obligation progress o932` by 07:55 PST.
3. Tell-first note `ttp note --reply e507442db34a726d`, ponytail review (opus subagent), `ttp push` from the land branch.
4. After the landing: `landed:` note, serve file line 1 by rename with backup + `SERVE line:` note, reply on thread
   805cacbc33e97f25, box hours for a3-a6 and h1.
5. Step (g): arm `on1` on the head with `T1891_TRACE=1`, whole clips of male0 seed 42, `T1891_TIMEOUT=180`,
   `T1891_KEYS="TT_DIT_WARM_BUILD_ONLY=1 LTX_QUALITY=high"`; at most 5 hanging jobs; op, program, chip, core.

## State at 06:55 PST 12-14 (run 7389, after its 4th compaction)

Done since 06:42 PST:
- h1 (broker job 201) failed in 13 s, rc 6: `T1891_TRACE=1` is refused by the 4x8 preset (`use_persistent_ccl_buffers=False relies on a host sync ... which a traced denoise does not replay`). Serving's 4x8 worker also runs trace_denoise off, trace_audio on. Never set T1891_TRACE on this box.
- h2 (broker job 204, rc "0 155", tree-c1386094baad, key unset) = the device check of the land head: pipeline row audio_t_shard false, trace_audio true, trace_denoise false, mesh [4, 8]. 4 of 4 whole LightX2V voice clips (10 s, 243 frames, 1344x768, first + last picture, 5 steps = 4 forwards): clip 0 cold 38.516 s, clip 1 13.968 s, timed clips 12.837 s and 12.862 s (denoise 11.26-11.29 s, 2.74 s a forward, vae 1.38 s, audio 0.06 s); frames sha equal per voice and seed (male0 cb3e5994dbb0, female0 42063855f5f5). Then 40 of 40 voice encodes clean (0.68 s, reload 0.28 s). QUIET row not clean: load_start 6.66, load_end 8.21 (post as not clean with its load).
- Ponytail lane on c1386094baad: pass ($TTP_RUN_DIR/ponytail.json, run 7389).
- Notes: tell-first to ltx-rt-mac 98e93c7e8f6d998f; ROWS to sulphur b502cac9c589eeb2 (thread 805cacbc33e97f25).
- 06:35 PST update: name the landed commit to serving with `ttp note --reply 5bb5e5a374126c1a` (read the exit code), with h2's rows.
- Landing: first `ttp push` (06:47 PST) ended with no spill host free and blx04 load over 24. Second `ttp push --detach` started 06:52 PST (load 22): marker tt-project/state/pushes/t1891-20261214-145229-3883076.json; check `ttp push --result <marker>`. Spill stage for d30u08 retried as detached `stage30b` (its import check waits while a device job holds a chip there).
- The worktree is on the land branch (`...-light-land`, head c1386094baad) while the push runs: do not switch it.

Next:
1. After the landing: `ttp note "landed: <sha> ..."` with the commit link; serve file line 1 (/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt) 0ef5cfaa8ead -> landed commit by rename with a backup + `SERVE line:` note; `ttp note --reply 5bb5e5a374126c1a` to serving with h2's rows; `ttp obligation progress o932`.
2. Step (g), job g1: `CHAINH_QUIET=0 ttp detach g1 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1891/chainh.sh t1891-g1 $L/t1891/tree-c1386094baad c1386094baad on1 40 "<title>" T1891_TIMEOUT=180 T1891_CLIPS=2 T1891_UNTIMED=2 T1891_LOAD=traces T1891_KEYS="TT_DIT_WARM_BUILD_ONLY=1 TT_METAL_KERNEL_PREWARM=1 TT_DIT_CACHE_VERIFY=1 LTX_QUALITY=high"` (split on by its key, serving's keys). On a hang: last 20 log lines, first error line, faulthandler stack, TIMEOUT text; at most 5 hanging jobs; box hours after each job.
3. Hand-off: result.json with `message`, `no_push` naming the landed commit, follow-up "the split returns to the 4x8 preset once the cause is fixed and serving's sequence runs clean".

## State at 07:10 PST 12-14 (run 7389, after the landing)

- LANDED on ltx-rt 06:54 PST: c1386094baad14b1d04075ff3d4bfa0448e20296 (the 4x8 preset builds the reference voice
  encoder unsharded; MINIMAX_H3_AUDIO_T_SHARD=1 turns the split on). Serve line moved (LTX-RT-SERVE.txt, backup
  .bak-1214-t1891). Serving told: note 9022c5b2de19fd46 (reply on thread 5bb5e5a374126c1a). Obligation o932 progress
  sent 06:56 PST (next by 08:56 PST). result.json takes `no_push` naming c1386094baad.
- Coordinator update 06:56 PST: third hang, d35u02 broker job 061 (split ON by key), worker jobs 204-209 clean, job 210
  (h3-fast-r2v, male0, seed 43, audio + image + image) stalled after 'prompt encode reused', before 'reference encode'.
  Split-off workers (jobs 059, 063) clean. 3 hangs, all split on. Recipe: mirror 061 in ONE process, 180 s timeout,
  watch between 'prompt encode reused' and the reference encode line; then a `ROWS hang repro:` note (plain and to
  serving by --reply on 5bb5e5a374126c1a / 1eb4afe4f93b67ab / 835b8bc10d08d590). Acked 07:03 PST.
- What serving's worker does that my loops (412/412 split on clean) did not: keep_audio_encoder=True and
  _register_residency() again (worker.py:2768), DiT resident before the job, 9 audio traces by _decode_audio, the
  request path (presentation tokens with the vision tower, the two pictures' VAE encode in the same `with` as the voice
  encode: vae transient ping-pong buffers + _audio_ccl_transient()). The 4x8 preset refuses trace_denoise=True
  (never set T1891_TRACE=1); serving's 4x8 worker runs the denoise untraced too.
- Driver changes (tt-project/t1891/): job1891.sh takes extra keys comma-separated in T1891_KEYS; drive1891.py has
  T1891_KEEP=1 (keep_audio_encoder + _register_residency), T1891_NEWVOICE=1 (clips from the 3rd scale the voice so no
  kept row matches: a fresh encode; every 4th clip a seen voice), T1891_TAIL=n (request-path tries stopped before the
  pack, a new voice each; T1891_TAIL_WHOLE=k runs every k-th as a whole clip), stack dump every 45 s of a stalled try.
- JOB g1 sent 07:06 PST (detached, rc file state/runs/7389/g1.rc; box out dir t1891/out/g1): arm on1 (key =1), tree
  c1386094baad, T1891_LOAD=dit,vaewarm,traces T1891_TIMEOUT=180 T1891_CLIPS=4 T1891_SEEDS=43,41,42
  T1891_KEYS=TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,T1891_KEEP=1,T1891_NEWVOICE=1,
  T1891_TAIL=60,T1891_TAIL_WHOLE=6. It queued behind t1886's job 210 on yyz2-d30u08. Hanging jobs used: 0 of 5.
- Next: read g1 (`ssh yyz2-d30u08 'tail -30 /mnt/raid/smarton/fasth3-d30u08/t1891/out/g1/job.log; cat .../rows.jsonl;
  cat .../stacks-on.txt'`), box hours, on a hang: FIRST hang repro note (also to sulphur), the stack (op), the timeout
  lines; then chip and core: TT_METAL_INSPECTOR_SERIALIZE_ON_DISPATCH_TIMEOUT=1 or the triage hook
  (TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=<wrapper>, tools/tt-triage.py --run=dump_running_operations; ttexalens
  is NOT in the box's venv: pip install --target t1891/pylib). No hang: g2 with a weights reload before the encode
  (047's hang was the encoder's first load + first encode; 061's came after a change of weights and back).
- Open: ROWS hang repro note; the fix or design; follow-up: the split returns to the 4x8 preset once the cause is
  fixed and serving's sequence runs clean repeatedly.

## State at 07:32 PST 12-14 (run 7389, step (g): reproduction with the split on)

- Job g1 (yyz2-d30u08 broker job 212, 07:12-07:19 PST, arm on1, tree c1386094baad, timeout 180 s, LOAD dit,vaewarm,traces):
  rc 0, 440 s, **no clip ran**: create_pipeline 161 s + VAE warm 24 s + audio decode warm of all 9 lengths 197 s +
  trace capture 34 s = 424 s, 112 s left, under the 200 s a clip plus the timeout needs. Not a hanging job (0 of 5 used).
  Detach name g1b (first `ttp detach g1` waited on blx04's occupancy: use `--step none` after my own
  `ttp occupancy yyz2-d30u08 --step test`).
- 07:05 PST update from the coordinator: serving worker 061's leg order (notes 4c81e7fac9f0035d, 852d7bfed4361236):
  video_206 seed 41 female6 (first voice after load), 207 seed 42 male0, 208 seed 42 male0 again, 209 seed 42 female0,
  210 seed 43 male1 (stalled). Rows /home/smarton/sulphur/ltx-server/tt-project/state/runs/34134/vr7/rows.jsonl, voices
  .../runs/33347/vr/in (read only). Count: split on 3 of 4 workers hung (046, 047, 061; 052 clean), split off 0 (059).
  Use that order, and a second pass in the same worker if the first is clean. Acked 07:27 PST with the serve-line check
  (line 1 names c1386094baad; note 9022c5b2de19fd46 told serving).
- Job g2 (sent 07:26 PST, detach g2, rc $RD/g2.rc, box out t1891/out/g2): arm on1, tree c1386094baad, LOAD dit only,
  timeout 120 s (180 s leaves under 2 passes in a 600 s job), T1891_SEEDS=41,42,42,42,43,
  T1891_VOICES=female6,male0,male0,female0,male1 (female6.wav copied to the box's t1891/in, sha256 2c3abfbcb092fda6...),
  KEEP=1, NEWVOICE=1 (driver change: pass k of the leg order scales the voice by 1 - 0.003 k, so every pass encodes
  fresh voices and leg 3 still reuses leg 2's kept row), TAIL=40 request-path tries at the end. The first clip captures
  the audio trace of its own length; the 8 other lengths the serving worker captures at start are not in the job.
- Read of serving's log 061 (d35u02, data): jobs 204, 206-210 ref2va h3-fast-r2v, audio+image+image; reference encode
  5.34 s (204, encoder load), 0.18, 0.01, 0.01, 0.12 s, 210 none. Job 205 was fl2va with weights r1, 9 steps: weights
  switch to r1 and back with release_traces and a retrace before 206. 30 s host gap before 210. Job 210: 'prompt encode
  reused' 14:31:31.920 UTC, then only alive lines, timeout 14:34:32 UTC. Timeout lines: `Timeout detected
  (metal_context.cpp:822)`, `Serializing Inspector RPC data (metal_context.cpp:825)`, the TT_THROW
  (system_memory_manager.cpp:670). Broker: 32 chips at the busy AI clock, all ARC and eth heartbeats advancing, then its
  reset. Nothing in the log names the device, core or queue. Log 047's job 192 hung at the same stage right after the
  encoder's first load.
- Where chip and core can come from: `MetalContext::on_dispatch_timeout_detected()` (tt_metal/impl/context/
  metal_context.cpp:817-831) serializes Inspector RPC data under `<logs dir>/generated/inspector` when the rtoption is
  on (it was in serving's runs: ask serving for that folder of jobs 046, 047, 061) and runs the command in
  TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE (meant for tools/tt-triage.py; tools/triage/ has
  dump_running_operations.py, dump_callstacks.py, dump_fast_dispatch.py). ttexalens is not in the box's venv
  (a `pip install --target /mnt/raid/smarton/fasth3-d30u08/t1891/pylib ttexalens` and a wrapper would be needed; untried).
- Code read of the split (subagent, data; the three facts below checked by grep):
  with the split on each voice encode runs about 22 `neighbor_pad_async` halo exchanges and one `all_gather_async`
  through `audio_ccl_manager` (pipeline :1268), the same manager and mesh axis 1 the traced audio decoder uses;
  `_audio_ccl_transient()` (:4116-4130) is a no-op when trace_audio is on (4x8); H3 never calls
  `reset_global_semaphores` (parallel/manager.py:1036, only from release_shape_buffers :454). Trace replays reuse the
  semaphores fixed at capture and do not advance the host's ping-pong indices, the kernels wait for a count and then
  clear it (neighbor_pad_async kernels/minimal_default_writer.cpp:196, :244): a lost increment hangs the op at its
  first barrier. **Candidate cause (not proven):** the eager T-split encoder and the replayed decoder trace share the
  axis-1 semaphores. Candidate fix: a CCLManager of its own for the reference voice encoder (built at init beside
  :1268); smallest test: `ttnn.synchronize_device` + `audio_ccl_manager.reset_global_semaphores(all_pools=True)` right
  before the encode (:3223), split on, many whole clips, against the same count without it.
- Next: read g2 (rows.jsonl, job.log, stacks-on.txt; box hours); on a hang the FIRST note, the stack, the reset check;
  ROWS hang repro note (plain and `ttp note --reply 852d7bfed4361236`); hand-off by 08:05 PST.

## State at 07:36 PST 12-14 (run 7389): g2 clean, g3 running

- **g2** (broker job 218 on yyz2-d30u08, 07:26-07:33 PST, 362 s, rc 0; arm on1 = split on by key, tree c1386094baad,
  LOAD dit, timeout 120 s, KEEP=1): serving worker 061's leg order x 4 passes: **20 of 20 whole clips clean**, 16 fresh
  voice encodes (vae_encode 0.114-0.119 s; kept-row legs 0.006 s), cold clip 55.8 s (encoder 11.5, vae_encode 21.0,
  denoising 13.1, audio 8.0, vae 2.1; no VAE warm before it), warm clips 12.79-13.34 s (denoising 11.25-11.39 s),
  host load 5.1-7.9; legs 2 and 3 byte-identical (sha cb3e5994, sound 6de36759) like serving's 207 = 208; then 40
  request-path tries with a new voice, 0.24-0.25 s each, clean. create_pipeline took 26 s (161 s in g1: page cache).
  Box hours recorded (g1 440, g2 362). Hanging jobs used: 0 of 5.
- **g3** (sent 07:33 PST, detach g3, rc $RD/g3.rc, box out t1891/out/g3): as g2 with LOAD dit,traces (the 9 audio
  decode traces captured at start, as the serving worker does, then the legs): hang 2's situation (log 047 job 192:
  first voice encode of the worker). Not yet read; record its box hours.
- Serving's Inspector data: job 061's worker cwd /opt/ltx-server-releases/964b5b68... (not readable), TT_METAL_HOME
  /home/smarton/tt-metal-ltx-rt-b (no generated/), TT_METAL_LOGS_PATH=/var/lib/ltx-host/scratch/tt-metal-logs: the dump
  is under .../generated/inspector there, ltx-host only (permission denied for us), and later workers (063, 070) on the
  same path probably overwrote it. Asked serving to list it and to copy it aside after any further hang: note
  f9f27bea8d596c9e (reply on 852d7bfed4361236, 07:34 PST) with the rows so far and the candidate cause.
- Obligation o932 progress recorded 07:34 PST (next by 09:34 PST).
- Driver: T1891_SEMRESET=1 resets the audio CCL semaphores before each clip (untested; only useful once a job hangs).
- Open differences between my jobs and serving's hung workers: the box (all three hangs on yyz2-d35u02, none of
  FastH3's device jobs may run there), the weights and task switch before the legs (job 205: fl2va r1, back with a
  retrace), the worker's other settings (its command line in log 061's COMMAND line).
- Next: read g3; ROWS hang repro note (plain); hand-off by 08:05 PST with the `continue:` follow-up.

## State at 07:45 PST 12-14 (hand-off of run 7389)

- g3: detach name `g3` (run folder `/home/smarton/fasth3/tt-metal/tt-project/state/runs/7389`, `g3.rc`, `g3.log`), broker job 220 on
  yyz2-d30u08, sent 07:33 PST, queued behind task 1893's job 219. As g2 (split on by key, KEEP=1, serving's leg order x passes,
  timeout 120 s) plus `T1891_LOAD=dit,traces`: the 9 audio decode traces captured at start, then the legs. Box output
  `/mnt/raid/smarton/fasth3-d30u08/t1891/out/g3` (rows.jsonl, job.log, run-on-*.log, stacks-on.txt), rc `t1891/rc/g3`.
  To read: clip rows as for g2, then `fasth3-box-hours add yyz2-d30u08 1891 <s> g3`. NOT yet recorded.
- Notes sent: plain `ROWS hang repro:` note 07:40 PST (sequence and tries per arm); serving f9f27bea8d596c9e (Inspector folder
  request, reply on 852d7bfed4361236). Serving's reply to 9022c5b2de19fd46 is f3c740babb55cd61 (it takes c1386094baad for its
  next tree move; log 047 had the split on by the tree default; f201 and f202 never served 33060df8d39f).
- Broker incident folder of hang 047 on yyz2-d35u02 (read only, subagent read = data):
  `/var/lib/tt-device-broker/health/incidents/20261214T125044Z_job_killed_none` (incident.json, telemetry_trace.json, kernel.log,
  job.log, reset.log). All 32 chips' ARC heartbeat advancing across 12:44:08-12:50:41 UTC (40 samples), AER counters and therm
  trips 0, no kernel line at 12:47-12:51 UTC, no chip stands out (chips 11 `0000:44:00.0`, 25 `0000:82:00.0`, 30 `0000:87:00.0`
  are 2-3 heartbeat counts behind: they had regulator retries at the 12:41 boot). job.log names no chip, core, queue or program.
  So: no chip died; the stall is in a kernel or the dispatch waiting, which fits a semaphore wait.
- Serving's switch path (subagent read of /home/smarton/sulphur/ltx-server/ltx_server/{worker,hotswap,config}.py = data):
  `Swapper.switch` (worker.py:6947) -> `_switch_h3_weights` (:7533) -> `hotswap.h3_dit_swap` (hotswap.py:1278-1412) with
  `_h3_task_device` (:680-739): sets the task fields, `p._build_transformer()`, releases only the denoise traces in keep mode
  (`p._release_denoise_traces()`; audio decode traces kept while `H3_AUDIO_TRACE_KEEP` and `h3_capture_fixed()`), clears
  `p._buckets` and `p._request_state`, `release_shape_buffers()` on every CCL manager except `audio_ccl_manager` when audio
  traces are kept, `old_tr.deallocate_weights()`, places the new weights, `p._transformer = tr`. No switch deallocates the voice
  encoder (only the out-of-memory retry, `h3_drop_audio_encoder`, worker.py:2839). NOTE: `release_shape_buffers` is the one
  caller of `reset_global_semaphores` (manager.py:454), and the switch skips it for `audio_ccl_manager`.
  Tree test with the same calls: `models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py`.
- Next steps (continuation): read g3; if clean, mirror the weights and task switch inside the job (r2v -> r1 fl2va 9 steps ->
  r2v, with `_release_denoise_traces()` and the kept audio traces) before the legs; on a hang: the job's
  `cwd/generated/inspector` files (programs_log.yaml, mesh_workloads_log.yaml) name the program; then the `T1891_SEMRESET=1`
  arm (inside `T1891_KEYS`) as the test of the candidate cause. Hanging jobs used: 0 of 5. Real fix design: a `CCLManager` of
  its own for the reference voice encoder, built at init beside pipeline_minimax_h3.py:1268, or the semaphore reset before
  the encode (:3223); then the split returns to the 4x8 preset once serving's sequence runs clean repeatedly.

## State at 08:15 PST 12-14 (run 7408): THE HANG REPRODUCES on yyz2-d30u08 with serving's device params

- Job g3 (broker job 220, 412 s, rc 0): tree params, serving's keys, 9 audio traces, split on: 14/14 whole clips + 37/37
  tries clean.
- Job g4 (broker job 224, sent 07:57:38 PST, rc 6 after 441 s): the same legs with `T1891_MESH=serving` (driver commit
  20e9dbbe3502): the serving worker's device params = plain `ring_params` (fabric default packet payload 4352 B; the
  tree's test row asks for 8192 B), `l1_small_size` 32768 (row: 65536), trace region 640 MiB. Split on by key.
  Clips 0-2 passed (86.4 s cold, 13.4 s, 12.9 s); whole clip 3 (voice female0, a new voice, seed 42) HUNG: dispatch
  timeout after 120 s at 08:04:58 PST, `Timeout detected (metal_context.cpp:822)`, `Serializing Inspector RPC data`,
  TT_THROW system_memory_manager.cpp:670. Python stack at 45 s and 90 s of the clip and at the throw: the same as serving's
  hangs: `_call_ref2va` 3231 -> `encode_references` references.py:339 -> the voice encoder's forward
  encoder_minimax_h3_audio.py:533 `read(self.mean_proj(projected))` -> `ttnn.to_torch` -> `from_device`.
  Files on the box: `/mnt/raid/smarton/fasth3-d30u08/t1891/out/g4/` (rows.jsonl 16 rows, error-on.txt, stacks-on.txt,
  run-on1-1214-075744.log); Inspector folder `/mnt/raid/smarton/fasth3-d30u08/t1891/cwd/generated/inspector`.
  The broker recovered the box by itself (its jobs 228 fabric-check rc 0, 229 "device RECOVERED, hold ended"); task
  1893's job 225 ran right after. Hanging jobs used: 1 of 5.
- So the difference between my earlier clean jobs (about 550 split-on encodes) and serving's worker is the device params,
  not the box. Which of the three (packet payload, l1_small, trace region) is not yet split.
- Corrections to earlier notes: 047's `h3_audio_built` is an eager decode with the CCL pairs kept (line 16, fixed); my
  warm (`_warming_audio_trace=True`) keeps the pairs too (the transient is a nullcontext then).
- ttexalens: not in the box venv; blx04's python_env has tt_exalens 0.3.30; the tree's tools/triage/requirements.txt
  pins tt-exalens==0.4.1. `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE` (rtoptions.cpp:1459) runs a command at the
  dispatch timeout, before the throw: the route to name program, chip and core inside the hanging broker job.
- NEXT: (1) job g5 = g4 again with tt-triage's read-only scripts run at the timeout (names program, chip, core);
  (2) job g6 = serving's params but the 8192 B packet payload (clean = the payload is the cause);
  (3) ROWS / TIME notes, obligation o932 progress, result.json (no_push: c1386094baad landed by my own push).

## State at 08:28 PST 12-14 (run 7408): g5 running (triage at the timeout), clip repeatability read

- **g4 = the reproduction** (broker job 224, 441 s, rc 6): split on + serving's device params (T1891_MESH=serving). Box
  hours recorded. Its Inspector folder is kept at box `t1891/out/g4/inspector` (last dispatched ops: MinimalMatmul,
  Unary, BinaryNg, Untilize, Conv3d of the voice encoder's head, runtimeId 93586-93595; read with `bin/insp.py`).
- **g5** (broker job 231, sent 08:23 PST, detach `g5`, rc `state/runs/7408/g5.rc`, box out `t1891/out/g5`): g4 again
  with `T1891_TIMEOUT=60`, `TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=.../t1891/bin/triage1891.sh`,
  `TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS=localhost:50991`. Hanging job 2 of 5. Read `out/g5/triage.log`,
  `triage-ops.txt` (running ops per chip), `triage-stacks.txt` (tensix PCs of cores not DONE), `triage-sem.txt`.
  Then `fasth3-box-hours add yyz2-d30u08 1891 <s> g5`, and check the box came back with all chips.
- Triage kit on the box: `t1891/triage/` (tt-triage, `rsync -aL` so inspector.capnp is a file; `dump_callstacks_tensix`
  = tensix only; inspector_data.py patched to keep the serialized file open), `t1891/pylibs` (ttexalens 0.4.1, tt-umd).
  Reads only: no ethernet/DRAM core, no halt, no gdb, no sockets scripts.
- Driver: `T1891_MESH=serving8k` added (serving's params with the 8192 B payload) for job g6: clean = the 4352 B
  payload is the trigger. On the box already (bin/drive1891.py). NOT yet committed at this line's writing.
- **Clip repeatability (coordinator's 08:22 update), from rows.jsonl hashes (no latents were saved):**
  - g2's later passes scale the voice by 1 - 0.003 x pass (T1891_NEWVOICE), so passes are different requests by design.
  - Same request inside one job: byte-equal (picture and sound hash): male0 seed 42 twice in a row in g2 (4/4 pairs),
    g3 (3/3), g4 (1/1); h2 (split off) male0 42 at n=0,2 and female0 42 at n=1,3.
  - Split on = split off: g2 pass 0 male0 42 (cb3e59/6de367) and female0 42 (420638/45b0c1) equal h2's.
  - Same request across jobs differs when the worker's set-up differs: female6 seed 41 as the first clip gives
    3348a3 (g2: no audio traces), 733913 (g3: 9 audio traces captured at start), fa41e9 (g4: g3 + serving's device
    params); male0 42 likewise cb3e59 / b35bb3 / 48350f. First differing stage: not in my records (only clip hashes).
- Next: read g5 -> op and chip note; g6 (serving8k); ROWS notes; o932 progress; result.json before 09:40 PST.

## State at 08:40 PST 12-14 (run 7408): g5 hung without chip state, kit fixed and proven (v1), g6 running

- g5 (broker job 231, rc 6, 316 s): 2nd hang of 2 with split on + serving's device params (`T1891_MESH=serving`), again
  at clip 3 (female0, seed 42 = the 3rd voice encode). Its triage failed in all stages: the live Inspector RPC cannot
  deliver getPrograms (290 MB, capnp limit; the RPC client returns None), and the folder loader had the same limit.
- Fix: box copy `t1891/triage/triage/inspector_data.py` reads with `traversal_limit_in_words=2**60`; wrapper
  `triage1891.sh` uses only the serialized folder (`--inspector-rpc-port=1`). `scratch/t1891_getters.py` checks every
  getter host-only (all OK on `out/g5/inspector`).
- v1 (broker job 237, healthy device, `T1891_TRIAGE_AFTER=0`): whole kit rc 0 in 43 s (ops 12 s, stacks 11 s, sem 20 s).
  Idle device shows only dispatch cores 16-2 (12,0) cq_prefetch, 16-3 (12,1) cq_dispatch, 16-11 (12,9).
- g6 sent 08:34 PST (hanging job 3 of 5; = g5 with the fixed kit). At the hang read `out/g6/triage.log`,
  `triage-ops.txt` (op per chip), `triage-stacks.txt` (non-DONE worker cores), `triage-sem.txt`.
- Coordinator update 08:35 PST: after the op and chip note, ONE broker job (at most 600 s, tree params, no hang) that
  saves hashes of voice latents, start state and final latents under two worker set-ups (LOAD=dit against
  LOAD=dit,traces); note line `ROWS clip set-up dependence:` (plain and to sulphur). The close-order crash on
  yyz2-d35u02 broker job 078 is not a hang of this kind.
- Next after g6: op and chip note (plain + `ttp note --to sulphur`), `ttp obligation progress o932`, payload split job
  (`T1891_MESH=serving8k`, tag g7), the set-up dependence job, result.json before about 09:40 PST.

## State at 08:46 PST 12-14 (run 7408, after compaction 7)

- v1 (triage kit on a healthy device): the 43 s of live tt-triage reads were all rc 0, but the NEXT clip's first device
  write (`bf16_tensor` in `_encode_prompt_device`) then timed out: v1 rc 6 after 170 s, a broker reset. So tt-triage on
  a live device is not harmless (one observation): run it only at a timeout. v1 counts as a hanging job (4 of 5 used).
- g6 (broker job 238) = 3rd reproduction (g4, g5, g6: 3 of 3), split on + `T1891_MESH=serving` + LOAD=dit,traces, clip 3
  (3rd voice encode). Triage ran at the timeout: `out/g6/triage-ops.txt` (111 lines), `triage-stacks.txt` (1462 lines),
  `triage-sem.txt`, `triage.log`. Running op at the hang: op 93537 NeighborPadAsyncDeviceOperation ([1, 76, 2048]
  FLOAT32), previous op 93536 UntilizeWithUnpadding, on 3 devices (14, 2, 3). NEXT: read stacks for chip and core.
- Clip repeatability from records: with LOAD=dit the same request gives the same clip across jobs and split on = off
  (g2, v1, h2); with LOAD=dit,traces every job differs, even identical g4 and g5. Direct voice encodes are byte-equal
  everywhere. Stage job (coordinator 08:35 PST, after the op and chip note, one job <= 600 s): driver `T1891_STAGES=1`
  (commit b9ef02a4bb70) puts `stage_sha` in each clip row; command in the summary of this run:
  `chainh.sh s1 <tree-c1386094baad> c1386094baad off,on1 0 "<title>" T1891_LOAD=dit,traces T1891_TIMEOUT=60
  T1891_CLIPS=2 T1891_SEEDS=42 T1891_VOICES=male0 T1891_UNTIMED=1 T1891_FIRST_CLIP_S=80
  T1891_KEYS=...,T1891_KEEP=1,T1891_STAGES=1`. Result line: `ROWS clip set-up dependence:` (plain and to sulphur).
- Left: op/chip note (plain + sulphur), `ttp obligation progress o932`, box hours for v1 (170 s) and g6, copy
  `cwd/generated/inspector` to `out/g6/inspector`, optional g7 (`T1891_MESH=serving8k`), stage job, result.json.

## State at 08:56 PST 12-14 (run 7408, after compaction 8): op and chip named, g7 sent

Op and chip note written 08:55 PST (plain `ROWS hang op and chip:` note; to sulphur as note 5b60bcac25acd0d7,
text in `scratch/note-opchip-sulphur.txt`); `ttp obligation progress o932` recorded.

Chip state at g6's timeout (broker job 238; files on yyz2-d30u08 under
`/mnt/raid/smarton/fasth3-d30u08/t1891/out/g6/`: triage-ops.txt, triage-stacks.txt, triage-sem.txt, inspector/):
- Dispatch cores all idle (16-2 (12,0) cq_prefetch, 16-3 (12,1) cq_dispatch, 16-11 (12,9) realtime profiler: same PCs
  as on a healthy idle device). The stop is on worker cores.
- Stuck program: host id 93537 (0x16d61), Inspector op NeighborPadAsyncDeviceOperation, tensor [1, 76, 2048] FLOAT32
  row-major DRAM, previous op 93536 UntilizeWithUnpadding. Still running on Device 2 (T1:N3), Device 3 (T1:N4),
  Device 14 (T2:N7), each worker core 1-2 logical (0,0). The other 29 chips are on host id 93543 (labelled
  AllBroadcastDeviceOperation, 42 cores, but its kernels are neighbor_pad_async's local_copy_reader/writer and
  minimal_default_reader/writer): one exchange ahead, waiting.
- Device 14 core (0,0): BRISC kernel id 24508 minimal_default_writer (offset 0xe0c0) at pc 0x101cc in
  WorkerToFabricEdmSenderBase::close_finish <- FabricConnectionManager::close <- kernel_main
  minimal_default_writer.cpp:527. NCRISC 24507 minimal_default_reader (offset 0x10220) DONE.
- Device 3 core (0,0): BRISC in firmware wait_ncrisc_trisc (brisc.cc:477, pc 0x4574); NCRISC not done, pc 0x103c4.
  Launch message: same offsets (0xe0c0, 0x10220), enables BRISC+NCRISC, host id 93537, RT args [0]=0,[1]=0,[2]=0x4c as
  Device 14's, but kernel ids 24448 / 24447, which the Inspector names aa_snake_writer / aa_snake_reader (the vocoder's,
  models/tt_dit/layers/kernels/aa_snake_reader.cpp; with that ELF the pc resolves to cb_reserve_back <- kernel_main
  aa_snake_reader.cpp:50).
- Device 2: no non-idle worker row, but it has not moved on.
- Two readings of Device 3, not settled: (B) the core really runs the vocoder's aa_snake kernel under the NeighborPad
  launch (stale kernel ids or binaries from the audio decode traces; fits "needs traces loaded" and "clips differ per
  process once traces are captured"; the Inspector's aa_snake ids follow reader = 0, writer = 1, compute = 2 mod 3 up to
  24448 and NeighborPad kernels were compiled later, ids 24507+); (A) the Inspector's id to name map is wrong for
  24447/24448 and they are Device 3's own NeighborPad kernels (24507 - 24447 = 60 = 15 programs x 4 ids). The
  "previous kernel" columns are unreliable.
- Global semaphores (initial 0) nonzero everywhere: address 0x1746c0: devs 0,1 = 5/5 on cores (0,0),(1,0); dev 2 = 6/6;
  dev 3 = 4/6; devs 12,13 = 6/6; dev 14 = 7/7; dev 15 = 4/6; devs 20-23 = 4/6; devs 24-27 = 3/5; = 4 on devs 7, 11,
  16-19, 28-31. Address 0x174680: devs 4, 8 = 9; devs 5, 6, 7, 9, 10, 11, 16-19, 28-31 = 8. Dispatch counters: devs 2
  and 3 equal (121240), dev 14 121239, dev 13 121249, dev 0 121248.

Jobs: v1 (170 s) and g6 (350 s) box hours recorded. g7 = g6 with T1891_MESH=serving8k (serving's params, 8192 B payload),
broker job 251, started 08:51:13 PST. Hanging jobs so far: g4, g5, v1, g6 = 4 of at most 5.

## State at 09:00 PST 12-14 (run 7408): trigger = fabric packet payload; stage job s1

- tt-buddy asked about the hung jobs (its note 42745a8b22b71d0e; jobs 224, 231, 237, 238). Answered 08:55 PST (reply
  160c2461614a7500, text in `scratch/note-reply-ttbuddy.txt`). Job 237 = v1 (live triage on a healthy device, then the
  next write timed out). Hanging jobs: 4 of 5. No more jobs meant to hang.
- g7 (broker job 251; = g6 but T1891_MESH=serving8k: serving's l1_small 32768 and 640 MiB trace region, the tree's
  8192 B payload; split on): passed clip 3 (female0/42), where g4, g5 and g6 hung, and its first-pass hashes equal g3's
  (tree params): female6/41 733913/1a3922, male0/42 b35bb3/029f0b (twice), female0/42 00912d/3904fc, male1/43
  5c3d6a/43b852. So the trigger is the fabric packet payload (4352 B default in serving's mesh open against 8192 B).
  Later passes differ by design (T1891_NEWVOICE=1 gives the voice a new level on each later pass).
- Candidate mechanism (from sizes, not proven): the halo tensor is [1, 76, 2048] FLOAT32 row-major, so one page is
  2048 x 4 = 8192 B: it fits one 8192 B packet and not one 4352 B packet. Check in
  ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async (minimal_default_writer.cpp) how a page larger than the
  payload is sent and whether the op should assert on it.
- Clip repeatability, corrected: with the 4352 B payload and split on, first-pass clips differ between identical jobs
  (female6/41: g4 fa41e9, g5 da8c1e, g6 fa41e9; male0/42: g4 48350f, g5 9e9f19, g6 ae934e; inside one process the
  back-to-back repeat is equal). With 8192 B the clip repeats across jobs (g3 = g7) but depends on the set-up:
  LOAD=dit gives female6/41 3348a3, male0/42 cb3e59 (g2, v1, h2: split on = off); LOAD=dit,traces gives 733913, b35bb3.
- Stage job s1 (the coordinator's order of 08:35 PST: one broker job, at most 600 s, tree params, cannot hang): arms
  `offd,off` = split off with LOAD=dit, then split off with LOAD=dit,traces (job1891.sh got the arm offd for it),
  T1891_STAGES=1, male0/42 twice in each process. Read `stage_sha` of the clip rows: offd against off stage by stage
  (ref_rows, ref_audio_rows, start_prompt_embeds, start_video_rows, start_audio_rows, final_video_rows,
  final_audio_rows); the `pipeline` row before the clips has `load`. Expected frames sha: cb3e59 (dit), b35bb3 (traces)
  if split off = on holds with traces too. Then write `ROWS clip set-up dependence:` (plain note and to sulphur) naming
  the first stage that differs, record box hours, and hand off.

## State at 09:05 PST 12-14 (run 7408, hand-off `waiting` on s1)

- g7 final: yyz2-d30u08 broker job 251, rc 0, 470 s, split on (on1), `T1891_MESH=serving8k`,
  `LOAD=dit,traces`: 18 of 18 clips clean, passed clip 3 where g4/g5/g6 hung. First-pass hashes equal g3's.
  Box hours recorded.
- CAVEAT (found 09:02 PST from serving's answer a2e78dbb34ced74c): `T1891_MESH=serving` in drive1891.py is
  `ring_params` (FABRIC_1D_RING) + l1_small 32768 + 640 MiB, `serving8k` is `ring_params_8k`. Serving's worker
  opens `line_params` (FABRIC_1D), default payload. So: ring + 4352 B + split on hangs (3 of 3);
  ring + 8192 B + split on clean; line + 4352 B + split on = serving's own two hangs; line + 8192 B + split on
  has not run anywhere. Serving's main pins MINIMAX_H3_AUDIO_T_SHARD=0 for H3 workers (its 0a8b9c9a0).
- Notes sent: sulphur 5b60bcac25acd0d7 (op and chip), aedec4aed0b98004 (trigger), c80a3d4781e06e0f (reply to
  a2e78dbb34ced74c: the 8192 B row + the ring/line correction); tt-buddy 160c2461614a7500 (answer on jobs
  224/231/237/238).
- s1 = broker job 255 (sent 08:59 PST; queued #2 at 09:02 PST behind jobs 253, 254): arms offd (split off,
  LOAD=dit) and off (split off, LOAD=dit,traces), tree c1386094baad, tree mesh parameters, `T1891_STAGES=1`,
  2 clips each of male0 seed 42. Cannot hang by record (split off).
- NEXT (the wake): read `$L/t1891/out/s1/rows.jsonl`: `stage_sha`, `sha`, `sound_sha` of the clip rows of arm
  offd against arm off, clip 0 against clip 1 in each process; frames against cb3e59 (dit) and b35bb3 (traces).
  Write the plain note `ROWS clip set-up dependence: ...` naming the first stage that differs; send the row to
  sulphur with `ttp note --reply a2e78dbb34ced74c`; box hours for s1 from `$L/t1891/rc/s1`; hand off `done`
  with the `continue:` follow-up (page-size mechanism in neighbor_pad_async's minimal_default_writer; reading A
  against B for Device 3 from `out/g6/inspector`; a line_params / line_params_8k row only if the coordinator
  wants it: line + default payload + split on can hang and would be the 5th hanging job).
- Hanging jobs used: 4 of at most 5 (224, 231, 237 unplanned, 238). None planned.

## State at 09:20 PST 12-14 (run 7437): s1 read, cause confirmed in code, FIX hang note sent, hand-off `done`

- s1 (broker job 255, yyz2-d30u08, rc 0, 333 s, tree c1386094baad, split off, voice male0 seed 42, 2 clips a
  process; rows in `/mnt/raid/smarton/fasth3-d30u08/t1891/out/s1/rows.jsonl`):
  - process offd (transformer only): both clips sha cb3e5994dbb0, sound 6de36759eb4e;
  - process off (audio decode traces warmed and captured first): both clips sha b35bb38b3559, sound 029f0b54195d;
  - stage hashes equal between the two: ref_rows 3fcf53d598, ref_audio_rows 3ecedce776, start_prompt_embeds
    2df912d519, start_video_rows 30635cbfc6, start_audio_rows 711dc9e00b;
  - first stage that differs: the denoise output (final_video_rows ca9c9d8472 / 2ed1f4ef6d, final_audio_rows
    2fef054b69 / 96c960cd52). Inside a process clip 0 = clip 1. Which forward and why: not read.
- Cause in code: NeighborPadAsync's writer kernel
  (`ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/kernels/minimal_default_writer.cpp`
  lines 379-391) sends one row (stick = aligned page, factory line 243; one row a packet, line 383) as one fabric
  packet, no split, no check against the payload. The encoder's last conv (k3, input 2048 channels float32,
  `encoder_minimax_h3_audio.py` line 226) has 8192 B rows; all other halo rows are <= 4096 B (residual units and
  strided convs take dim // 2). Default payload 4352 B, so only that one exchange overruns.
- Halo helper: `_t_neighbor_pad` in `models/tt_dit/layers/audio_ops.py` lines 268-330; the op's output buffer is
  a ping-pong pair keyed by shape (`models/tt_dit/parallel/manager.py` line 1012), so two same-shape pieces in a
  row get different buffers; more than two pieces need a copy or non-persistent buffers.
- Denoise traces dropped when the voice encoder loads after a warm-up: by design, `_prepare_audio_encoder`
  (`pipeline_minimax_h3.py` lines 2688-2698).
- Notes sent: `ROWS clip set-up dependence:` (plain note; sulphur ccf95fa82c8f3db3, reply to a2e78dbb34ced74c);
  `FIX hang:` (plain note; sulphur 91329f3aa6be21ee; tt-buddy 025d39e21eb8a899). Texts in `scratch/note-*.txt`.
  Pick: (1a) pieces in `_t_neighbor_pad`. Nothing lands without the coordinator's word.
- Box hours for job 255 recorded (333 s). Receipt filed on o932.
- Hanging jobs used: 4 of 5 (224, 231, 237, 238). None sent in this run.
- Next step (a follow-up, on the coordinator's word): write (1a) with its CPU test, then one job with serving's
  sequence on a line (new `T1891_MESH` option: line_params, l1_small 32768, 640 MiB) at 4352 B with the split on
  (the fifth hanging job if the reading is wrong) and one at 8192 B; then the preset back on (base pipeline
  file: tell-first note to ltx-rt-mac by `ttp note --reply e507442db34a726d` before the push).

## State at 09:33 PST 12-14 (run 7437): job s2 (per-forward and per-block hashes, both set-ups) being built

Order (coordinator, 09:22 PST): one broker job of at most 600 s on yyz2-d30u08, tree c1386094baad, split off, the same
request: hash each forward's output under both set-ups (lazy = `T1891_LOAD=dit`, arm offd; first = `T1891_LOAD=dit,traces`,
arm off), for the first differing forward hash each transformer block, give PSNR and PCC of the pictures, correlation of
the sound, relative RMS of the first differing forward's output; say whether the denoise runs traced and what the audio
trace capture changes that the forwards read. Rows go to sulphur (`ttp note --reply a2e78dbb34ced74c`), ltx-rt-mac
(`ttp note --reply e507442db34a726d`) and a note line starting `ROWS clip set-up dependence 2:`.

Design:
- driver `tt-project/t1891/drive1891.py`: `T1891_FWD=1` installs hooks right after `pipeline._prepare_transformer()` on
  `transformer.prologue`, each block's `forward` and its `norm1/attn/norm2/ff` forwards, and `transformer.epilogue`; each
  point writes a row (forward index, point, per-device sha256 of raw bytes, program cache count, first device's buffer
  address) to `<out>/fwd-<setup>.jsonl`, samples and outputs to `<out>/fwd-<setup>-f<N>.npz`, clip frames and sound to
  `<out>/clip-<setup>-*.npy`. `T1891_FWD_BUDGET` caps the read-back seconds per process.
- compare `tt-project/t1891/cmp1891.py <out dir>` (numpy only, on the box at nice 19): first differing point, program
  count deltas, relative RMS and PCC, PSNR and PCC of the pictures, sound correlation; prints `CMP {json}` lines.
- send: `chainh.sh s2 <tree-c1386094baad> c1386094baad offd,off 0 "<title>" T1891_LOAD=dit,traces T1891_TIMEOUT=60
  T1891_CLIPS=1 T1891_VOICES=male0 T1891_FIRST_CLIP_S=130 T1891_KEYS=T1891_STAGES=1,T1891_FWD=1,T1891_FWD_BUDGET=60`
  under `ttp detach --step none t1891-s2 --idle-ok "waits on the yyz2-d30u08 broker"`.
- free checks: s2's clip shas against s1's (lazy cb3e5994dbb0, first b35bb38b3559): the hooks are neutral or not.
- first idea to test: a program cache key shared by a transformer op and an audio decode op (whoever compiles first
  wins): a block that adds fewer programs in set-up first than in lazy.

Exact next step: write the hooks and the compare script, `python -m py_compile`, copy both to
`yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1891/bin/`, send s2, hand off `waiting` with
`tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1891 s2`. After it ends: compare on the box, the
three notes, box hours row, delete the big arrays on the box, `done` hand-off with `cells` (7 cells) and the 1a follow-up.

## State at 09:46 PST 12-14 (run 7437): job s2 sent, not read yet

- Job s2 = broker job 264 on yyz2-d30u08, sent 09:37 PST (tag s2, at most 570 s, ends by about 09:47 PST).
  Detached as `t1891-s2`: log `$TTP_RUN_DIR/t1891-s2.log`, rc `$TTP_RUN_DIR/t1891-s2.rc` (run folder 7437).
  Probe: `tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1891 s2` (0 ended, 1 not yet, 255 no route).
- Box copies: bin/drive1891.py (sha256 c6b1ed5e8b4432ee, pre-black, same code as ce44db19d697), bin/cmp1891.py (cf2deebe4c98764f).
- Arms: offd (set-up lazy, T1891_LOAD=dit) then off (set-up first, T1891_LOAD=dit,traces); split off; tree c1386094baad;
  T1891_FWD=1, T1891_FWD_BUDGET=60, 1 clip, voice male0.
- Out folder on the box: /mnt/raid/smarton/fasth3-d30u08/t1891/out/s2 (rows.jsonl, fwd-lazy.jsonl, fwd-first.jsonl,
  fwd-<setup>-f<N>.npz, clip-<setup>-{frames,sound}.npy).
- Code read (no run) of what could make the bytes depend on the order: the audio side has its own CCL manager
  (pipeline_minimax_h3.py:1268, 2790), so no shared Python state. Candidates on the device: (1) attention programs whose
  set-up is picked from free L1 at build time and kept by the program cache (sparse_ring_sdpa_program_factory.cpp:1138-1153,
  exp_ring_joint_sdpa_program_factory.cpp:1043-1069); (2) persistent all-gather buffers allocated without clearing
  (parallel/manager.py:308) whose unwritten rows hold other bytes; (3) a program cache key shared by an audio op and a
  transformer op (not checked in code; s2's program-count steps test it).
- Next step: when s2 ended, one ssh: `nice -n 19 /mnt/raid/smarton/fasth3-d30u08/venv/bin/python
  /mnt/raid/smarton/fasth3-d30u08/t1891/bin/cmp1891.py /mnt/raid/smarton/fasth3-d30u08/t1891/out/s2 | cut -c1-600`, and the
  rows.jsonl rows of kind pipeline, fwd_hooks, fwd, fwd_diverged, clip, clips_stop. Clip shas against s1 (lazy cb3e5994dbb0,
  first b35bb38b3559) say whether the hooks are neutral. Then the note line `ROWS clip set-up dependence 2:`, the rows to
  sulphur (`ttp note --reply a2e78dbb34ced74c`) and ltx-rt-mac (`ttp note --reply e507442db34a726d`), delete the
  clip-*-frames.npy on the box, and the hand-off with `cells`.

## State at 09:57 PST 12-14 (run 7437): s2 read and sent; fix (1a) ordered, being built

Job s2 (broker job 264 on yyz2-d30u08, 09:37-09:46 PST, tree c1386094baad, split off, seed 42, one clip per
set-up; both arms rc 0, about 489 s of chip time). Rows in `scratch/rows2.txt` (the text of note line
`ROWS clip set-up dependence 2:`), compare output on the box in `/mnt/raid/smarton/fasth3-d30u08/t1891/out/s2/cmp.txt`.
- Hooks neutral: clip shas equal s1's (lazy cb3e5994dbb07653, first b35bb38b35597dbb).
- First differing point: forward 0, block 0, `norm1` (DistributedRMSNorm -> dit_fused_distributed_rmsnorm), bytes
  differ on 9 of 32 chips (0 and 8-15). 23 points before it are equal on all chips. Programs added at that point:
  8 (lazy) against 20 (first). Cause not named.
- Clips: pictures PSNR 21.71 dB, PCC 0.9112; sound correlation 0.2666. Two different clips from equal inputs.
- Next job for the cause (not sent; a follow-up): full norm1 output of block 0 on chips 0, 1 and 8 under both
  set-ups, the stats buffer's bytes before and after the call, a lazy arm with a small L1 buffer held, and the CPU
  reference of the same request to say which clip is right.
- Notes sent: project note `ROWS clip set-up dependence 2:`; reply to sulphur b40f8a0bbbfba684; reply to
  ltx-rt-mac a63db3ffe206175b.

Coordinator update 09:50 PST (acked): build fix (1a) in this task. Serving's reply 7879e336769ab439 agrees (reply
route `ttp note --reply 7879e336769ab439`); tell-first to ltx-rt-mac with `ttp note --reply e507442db34a726d`.
What (1a) must hold before it lands:
- 3a CPU test: split-and-joined halo equals the unsplit one bit for bit (a row wider than the payload, one that fits).
- 3b piece size from the mesh's real fabric payload (`ttnn.get_tt_fabric_max_payload_size_bytes()`), not 4352.
- 3c device (yyz2-d30u08 broker kit, device-lint first, -t 600): split on by its key, serving's device parameters
  (4352 B payload, l1_small 32768, 640 MiB trace region), sound-decode traces captured first, the 18-clip sequence
  18 of 18 clean in two separate jobs; voice rows and clips byte-equal to the split-off run in the same job; the
  same sequence on line_params_8k clean. A hang: stop, no second job, write what the Inspector shows, no reset.
- 3d new-voice encode seconds: split on 4352 B beside split off and the old split at 8192 B (0.11 s),
  BROKER_BOX_QUIET=1, 1-minute host load.
- Landing: first commit = the fix alone (4x8 preset still unsharded), `SKIP=check-models-do-not-import-tests`,
  `ttp push`; then a second small commit turns the preset's split on again once 3c holds on the landed head; send
  serving both commits. Over 400 added lines against origin/ltx-rt: no push, note `why this size:`.
- (1b) the size check in the op: proposal in notes and hand-off only; no PR, no issue.
- Notes to write: `FIX hang:`, `ROWS hang fix:`, `TIME hang fix:`.

Design of (1a): in `_t_neighbor_pad` (models/tt_dit/layers/audio_ops.py), when C x bytes per value is over the
fabric payload, slice x_BTC along C into pieces that fit, halo each piece, concat along C. The manager's ping-pong
buffer is keyed by output shape and alternates between two: equal-shaped pieces would overwrite each other, so
the concat must own its memory (ttnn.concat makes a new tensor) and each piece is consumed before the third use
of the same key... see the code for what was chosen.

Exact next step: write the split and its CPU test (tests under models/tt_dit/tests/unit/), run it against build
/home/smarton/fasth3/data/builds/7521c0d87053, commit the code alone, stage on yyz2-d30u08, send the first 3c job.

## State at 10:10 PST 12-14 (run 7437, after compaction 6): fix (1a) committed, job f1 sent

- Fix (1a) = commit 07f7fdc43340 on this branch (code + test only; 39 lines in `models/tt_dit/layers/audio_ops.py`,
  111 in `models/tt_dit/tests/unit/test_audio_halo_row_split.py`). `_t_neighbor_pad` cuts a row wider than the
  mesh's real fabric payload (`ttnn.get_tt_fabric_max_payload_size_bytes()`, read, not hard-coded) into equal
  channel pieces of whole 64 B (a last-dim fp32 concat is bit-exact only then), exchanges each and joins each
  padded piece at once (the manager's two ping-pong buffers per shape: the third equal piece would overwrite the
  first). 8192 B mesh: one exchange as before. 4352 B mesh: two pieces of 1024 channels (4096 B, also inside
  neighborhood_attention.py's MAX_HALO_STICK_BYTES). CPU test: 7 passed (before black's reformat; rerun once).
- Not landed. origin/ltx-rt = c1386094baad (10:07 PST). Landing = a land branch from origin/ltx-rt with a
  cherry-pick of 07f7fdc43340 alone (150 added lines), after 3c holds; tell ltx-rt-mac first
  (`ttp note --reply e507442db34a726d`); then the preset commit (pipeline_minimax_h3.py line 631,
  `"audio_t_shard": False` -> True, `MINIMAX_H3_AUDIO_T_SHARD=0` keeps it off) as a second landing; then both
  commits with the rows to the serving project (`ttp note --reply 7879e336769ab439`).
- Box: `$L/t1891/tree-07f7fdc43340` = hard-link copy of tree-c1386094baad with COMMIT and audio_ops.py replaced
  (sha256 54d2c4f32f8286d2 = this head's file; the old tree's file unchanged, b97aea840d4100bf).
- Job f1, sent 10:05 PST (detached, `t1891-f1`, rc file `state/runs/7437/t1891-f1.rc`; probe
  `send.sh probe yyz2-d30u08 1891 f1`): g6's exact command (hung at clip 3) on the new tree, arm on1:
  `chainh.sh f1 $L/t1891/tree-07f7fdc43340 07f7fdc43340 on1 0 "<title>" T1891_LOAD=dit,traces T1891_TIMEOUT=60
  T1891_CLIPS=20 T1891_SEEDS=41,42,42,42,43 T1891_VOICES=female6,male0,male0,female0,male1 T1891_UNTIMED=1
  T1891_FIRST_CLIP_S=80 T1891_KEYS=TT_DIT_WARM_BUILD_ONLY=1,TT_METAL_KERNEL_PREWARM=1,TT_DIT_CACHE_VERIFY=1,
  T1891_KEEP=1,T1891_NEWVOICE=1,T1891_TAIL=40,T1891_TAIL_WHOLE=0,T1891_MESH=serving,
  TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE=$L/t1891/bin/triage1891.sh` with CHAINH_QUIET=0.
  Read: `out/f1/rows.jsonl` clip rows (18 expected; g7 took 470 s), `sha`/`sound_sha` against g7's
  (`out/g7/rows.jsonl`: same requests, unsplit exchange at 8192 B; female6/41 733913/1a3922, male0/42
  b35bb3/029f0b, female0/42 00912d/3904fc, male1/43 5c3d6a/43b852): equal = the split-and-join is bit-exact
  on the device. A hang here is the 5th of 5: then stop, send nothing, copy `cwd/generated/inspector`.
- Order o938 (10:05 PST update): proofs of a tree for serving run on serving's set, the voice path included.
  f1 is ring + 4352 B; serving opens the line fabric. Driver: `T1891_MESH=line` (line_params + l1_small 32768 +
  640 MiB trace region) and `line8k` (line_params_8k) added; copy drive1891.py to `$L/t1891/bin/` only while no
  t1891 job runs.
- Jobs left for 3c-3e (each <= 600 s, one FastH3 job at a time, device-lint runs inside send.sh):
  f2 = f1 on `T1891_MESH=line` (second 18-clip job, serving's real set);
  f3 = arms `off,on1` on `line`, T1891_CLIPS=5 (set-up 165 s + 48 s first clip + 16 s a clip per arm), default
  quiet timing (CHAINH_QUIET unset = BROKER_BOX_QUIET=1): same-job byte equality of voice rows and clips (3c, 3e)
  and the new-voice encode seconds split on against split off (3d; `sections_s.encoder` and the wave rows; the
  old split at 8192 B read 0.11 s, unsharded 0.69 s at serving);
  f4 = f1 on `T1891_MESH=line8k` (the same sequence on line_params_8k).
- (1b) proposal for the op (no pull request or issue; hand-off only): in
  `ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_async/device/neighbor_pad_async_device_operation.cpp`,
  `NeighborPadAsyncDeviceOperation::validate_on_program_cache_miss`, beside the existing TT_FATALs:
  `const auto row_bytes = input.logical_shape()[-1] * input.element_size();`
  `TT_FATAL(row_bytes <= tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(), "neighbor_pad_async sends one row
  as one fabric packet: a row of {} B does not fit the {} B payload", row_bytes, <payload>);`
  (the writer kernels `minimal_default_writer.cpp` / `local_copy_writer.cpp` send a page = one row with no split).
- Denoise-trace point (by design per the serving project): pipeline_minimax_h3.py line 2507,
  `keep = kept_vae and not (self.trace_denoise and self.audio_t_shard and ttnn.using_distributed_env())`.
- Hand-off still needs: `cells` (7), the chat `message`, the 09:25/09:19 receipt slip in context_gaps, follow-ups
  (s3 for the set-up dependence cause + CPU reference).

## State at 10:12 PST 12-14 (run 7437, hand-off `waiting`)

- f1 = yyz2-d30u08 broker job 274 (sent 10:05 PST, detached `t1891-f1`, log and rc in state/runs/7437/).
- `tt-project/t1891/chainfix.sh` runs detached as `t1891-fix` (log state/runs/7437/t1891-fix.log, lines `CHAINFIX <tag> rc:`,
  `CHAINFIX stop:` or `CHAINFIX done`): after f1 with rc 0 it sends f3 (off,on1, line, 5 clips, quiet), f2 (on1, line, 18 clips),
  f4 (on1, line8k), f5 (f2 again), and stops at the first job whose rc is not 0.
- Notes sent: `FIX hang:`, `TIME hang fix:` (jobs read by about 11:10 PST, fix on ltx-rt by about 11:50 PST, preset commit by
  about 12:40 PST), tell-first reply to ltx-rt-mac cfcd14ef165ccde4, ack of order o938 (line mesh options in the driver).
- Next step: read out/{f1,f3,f2,f4,f5}/rows.jsonl on the box (18 of 18 clips; sha and sound_sha against g7's; f3 off against
  on1 byte-equal; encode seconds with load1). Clean and equal: note `ROWS hang fix:`, land branch from origin/ltx-rt with a
  cherry-pick of 07f7fdc43340 alone, `ttp checks --target origin/ltx-rt`, `ttp push`, note `landed:`, reply to the serving
  project (`ttp note --reply 7879e336769ab439`), one 18-clip job on the landed head, then the preset commit (line 631).
  A hang (the fifth): send nothing, copy cwd/generated/inspector, never reset the box.
- result.json of run 7437: `waiting`, retry_when greps t1891-fix.log for `CHAINFIX (f4 rc|stop|done)`.

## State at 10:55 PST 12-14 (run 7459)

- Land head ready: `tmp/land`, branch `...-light-land`, head 6302bd345d64 = origin/ltx-rt c1386094baad + the fix's two
  files (150 added lines). CPU test 7 passed (7 failed on the base's audio_ops.py), `ttp checks` 4 passed, ponytail
  pass (state/runs/7459/ponytail.json). Only the device rows are missing.
- f1 (broker job 274, 10:15-10:25 PST): rc 0, 0 clips: cold kernel cache for the new tree path at load 36. Fixed with
  key `TT_METAL_KERNEL_PATH=$L/t1891/tree-c1386094baad`.
- f1b (broker job 284, 10:36:53-10:46:24 PST): rc "6 571", no clip row, NO hang. Sent without the quiet option; task
  1895's two CPU renders took the load from 11 to 40; set-up 403 s (dit 35, sound warm 306, capture 62); clip 1 passed
  the split voice encode at 4352 B on the ring and 3 of 4 forwards, then pytest-timeout ended it; device closed
  normally. The non-zero end made the broker reset the mesh (job 287) and hold the box about 4 min.
  Rule since: every job quiet (`CHAINH_QUIET=1`), `T1891_FIRST_CLIP_S=160` (a slow box ends 7, never 6).
- Chain now: `tt-project/t1891/chainfix.sh` (commit 13d2fb6cb058) detached as `t1891-fix3`, log
  state/runs/7459/t1891-fix3.log, rc file state/runs/7459/t1891-fix3.rc. Jobs: f1c (on1, ring 4352, 18 clips),
  f3 (off,on1, line, 5 clips), f2 and f2b (on1, line, 18 clips each), f4 (on1, line8k, 18 clips). It stops at the
  first job that is not clean and waits while a task 1908 job runs or waits (order o939). f1c = broker job 289.
- Order o939 (10:47 PST): the clip set-up dependence is task 1908's and goes first. My change: no device time of mine
  on it, my chain waits for 1908's jobs.
- 10:38 PST update: (2) one matched Flash first + last + voice clip (204000-sample voice, serving's line set): base
  split off, candidate split off, candidate split on; equal voice mean and log-variance on both channels, equal packed
  conditioning, byte-equal video and audio; packet to ltx-rt-mac by `ttp note --reply aeee52ee9f426306`.
  (3) the preset commit keeps the split off for Flash (add the off override in pipeline_minimax_h3_flash.py; it has
  none today) and says so. Full text: state/runs/7459/steer.md.
  Recipe to read for the Flash job: `$L/t1906/drive1906.py`, `plan-flash.json`, `plan-voice.json`, `weights.json` on
  yyz2-d30u08 (task 1906's, read only). drive1891.py has no Flash path yet.
- Notes sent this run: ack of o939, `TIME hang fix:` (jobs read by about 12:40 PST, fix on ltx-rt about 13:00 PST).
- Obligation o932: progress last at 10:36 PST, next by 12:36 PST.
- Next step: read the chain's `CHAINFIX <tag> rc:` lines and out/<tag>/rows.jsonl on the box (18 of 18 clips; f3 off
  against on1 voice rows and clips byte-equal; new-voice encode seconds with load1). All clean and equal: note
  `ROWS hang fix:`, `ttp push --detach` from tmp/land (rebase first if origin/ltx-rt moved, then checks and ponytail
  again), note `landed:`, serve file line 1 by rename, replies (`--reply 7879e336769ab439`, `--reply aeee52ee9f426306`),
  one 18-clip line job on the landed head, receipt o932. Then the Flash clip and the preset commit.
  A hang: send nothing more, copy cwd/generated/inspector, never reset the box.

## State at 10:58 PST 12-14 (run 7459, after the 4th compaction)

- Chain `t1891-fix3` runs: f1c = broker job 289 started 10:52:37 PST, 7 clips at 311 s (ring, 4352 B, split on by key), no hang so far.
  Behind it in the queue: task 1899's sa1 (292), task 1908's a1 (293); my chain waits for task 1908's jobs (order o939).
- Flash matched clip (10:38 PST update, item 2), design, not yet written:
  - `T1891_MODEL=flash` in drive1891.py: `pf.MiniMaxH3FlashPipeline.create_pipeline(mesh_device=..., weights_dir=..., task="ref2va",
    dit_fsdp=False, vae_output_type="yuv420", warmup=WARMUP, flash_path=$T1891_FLASH)`, `num_inference_steps=pf.FLASH_DEFAULT_FORWARDS + 1` (6 + 1),
    inputs `/mnt/raid/smarton/fasth3-t1793/in/voice/{voice.wav,first.png,last.png,prompt.txt}` (voice [2, 204000] at 32000 Hz = 255 hops),
    Flash weights `/mnt/raid/smarton/fasth3-t1793/flash`; 1 clip an arm; same set-up order as the LightX2V jobs; `T1891_MESH=line`; quiet.
  - Flash sends the voice at its own length (`_reference_audio_pad_to_max_duration = False`, pipeline_minimax_h3_flash.py line 286).
  - Encoder `forward(waveform_BCT)` returns (mean, logs) as host tensors (encoder_minimax_h3_audio.py lines 464-536).
  - Arms: `boff` = base tree c1386094baad with the key =0; `off` = fix tree, key =0; `on1` = fix tree, key =1. Two jobs (three arms with
    trace set-up do not fit 540 s): fA = boff,off and fB = off,on1; candidate off is the bridge. Never on1 on the base tree (the old hang).
  - Each arm dumps arrays (encoder mean, logs, input waveform; ref rows; start rows; final rows; frames; sound) with sha256, shape, dtype;
    a later arm compares with earlier dumps and writes mismatch counts. One identity row an arm (tree COMMIT, loaded source shas, build
    `.so` shas, driver shas, Flash weights manifest of task 1906 `weights.json`, payload readback, mesh set, split flag, t_factor).
  - New file names on the box (drive1891f.py, job1891f.sh) so the running chain's files stay untouched; a follow-on detached chain sends
    fA, fB only after `CHAINFIX done`.
- Next: write that, CPU syntax check, copy to the box, start the follow-on chain; read f1c .. f4 rows; ROWS note; land 6302bd345d64.

## State at 11:08 PST 12-14 (run 7459, after the 5th compaction)

- f1c (broker job 289): rc "0 472", 18 of 18 clips, split on by key, ring fabric with the 4352 B set. Clean: the
  sequence that hung at clip 3 runs through with the fix.
- Chain `t1891-fix3` waits for task 1908's job a1 (order o939), then sends f3 (off,on1 line), f2, f2b (line 18 clips),
  f4 (line8k). retry_when: `ttp detach --check $TTP_RUN_DIR/t1891-fix3.rc` (run 7459's folder).
- Flash matched clip (10:38 PST update, item 2): CORRECTION to the 10:58 PST note: one arm per job, three jobs
  (an arm's set-up is about 175 s + first clip; two arms do not fit 510 s): fA = boff (tree-c1386094baad, key =0),
  fB = off (tree-07f7fdc43340, key =0), fC = on1 (fix tree, key =1), each quiet, line fabric set, seed 51, the
  fixture /mnt/raid/smarton/fasth3-t1793/in/voice, Flash dir /mnt/raid/smarton/fasth3-t1793/flash.
  Driver `tt-project/t1891/drive1891f.py` is written (compiles); dumps go to out/<tag>/dump-<arm>/ with meta.json;
  fB compares with fA's dump, fC with fA's and fB's (T1891_CMP). Still to write: job1891f.sh, chainflash.sh (sends
  only after `CHAINFIX done`, waits for task 1908's jobs, stops at the first job that is not clean), copy to the
  box under the new names with a copy of task 1906's weights.json, start it detached.
- Then: ROWS note, `ttp push --detach` from tmp/land (head 6302bd345d64) once rows (a)-(e) hold, landed note, serve
  file line 1, replies (7879e336769ab439 to the serving project, aeee52ee9f426306 to ltx-rt-mac with the packet),
  obligation o932 progress by 12:36 PST or its receipt.

## State at 11:16 PST 12-14 (run 7459, after the 6th compaction)

- Main chain `t1891-fix3` (log `$TTP_RUN_DIR/t1891-fix3.log`): f1c clean (rc "0 472", 18 of 18, ring 4352 B, split on by key).
  f3 (off,on1 on serving's line set) sent as broker job 294 at about 11:13 PST; then f2, f2b (18 clips, line), f4 (line8k).
- Flash matched clip: `drive1891f.py`, `job1891f.sh`, `chainflash.sh` in `tt-project/t1891/`, one arm a job
  (fA boff on tree c1386094baad, fB off and fC on1 on tree 07f7fdc43340); the driver's dump, compare and identity code
  passed a CPU smoke test (`tmp/smoke/smoke1891f.py`: equal 9 of 9; one changed value counted per channel, valid part apart).
  Chain start: `ttp detach t1891-flash --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1891/chainflash.sh
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7459/t1891-fix3.log` (it sends nothing before `CHAINFIX done`).
- Flash ref2va weights' sha256 check on the box writes `$L/t1891/flash-ref2va.check` (off the device, nice 19).
- Left: read f3/f2/f2b/f4 rows, `ROWS hang fix:` note, land 6302bd345d64 from `tmp/land` with `ttp push`, the landed
  note, serve file line 1, replies (7879e336769ab439 to the serving project, aeee52ee9f426306 to ltx-rt-mac with the
  Flash packet), one 18-clip job on the landed head, the second commit (4x8 preset split on, Flash's own off override).

## State at 11:30 PST 12-14 (run 7459, after the 7th compaction)

Done since 11:16 PST:
- f1c vs g7 by place in the sequence (`python3 bin/sum1891.py f1c g7` on the box): 18 places, 36 clips, frames and
  sound byte-equal at every place. So the fix at 4352 B (two 4096 B pieces) gives the clips of the old split at
  8192 B (one exchange). f1c: 18 of 18, steady clip 12.9-13.1 s, new-voice encode 0.116 s (median of 13), load 12-22.
  The `sha` of a clip row is the frames' sha, not a voice row: a voice-row sha comes only from try rows (job f5).
- **f3 (broker job 294) ended rc 6 after 297 s: no hang.** It was the first job on serving's line fabric set
  (`T1891_MESH=line`): its split-off arm (the fix's code not on its path) compiled 1032 kernels cold (about 200 a
  minute up to 19:19:41 UTC) and met the test's 284 s limit at 19:19:42 in the audio decode warm-up. No device call
  timed out (0 TT_THROW / TT_FATAL lines), no hang or error row, no triage, the mesh closed
  ("Closing devices in cluster completed"). Cost: the broker reset the mesh and held the box 160 s (job 299,
  "device RECOVERED"). Kernels it compiled stay in the cache.
- Fix of the driver (commit 2d6da0c3a53a; on the box job1891.sh sha 9f9cb0bb4756, job1891f.sh sha 1b298fac1c6a):
  `coldend <run log>` = the test limit fired, 200 or more kernels compiled, the last one within 20 s of the device
  close, no TT_THROW / TT_FATAL / TIMEOUT line, the devices closed. Such an arm ends the job 7 (stopped on time,
  no reset) and leaves `out/<tag>/cold-<arm>`. Checked on past logs: f3's is cold, f1c's (clean) and f1b's (a slow
  box) are not. The chains send a job that ended 7 with a cold or stop file again (tags `<tag>`, `<tag>r2`,
  `<tag>r3`); anything else stops the chain.
- The chains now (old t1891-fix3, t1891-rows, t1891-flash2 ended, nothing sent by the last two):
  - `t1891-fix4` = chainfix.sh: f1c (ran), **w1** (off, 1 clip, line: the kernel cache), **f3b** (off,on1, 5 clips,
    line), **f2**, **f2b** (on1, 18 clips, line), **w8** (off, 1 clip, line8k), **f4** (on1, 18, line8k), **f5**
    (off,on1, 12 direct encodes each, LOAD=none, line; `end` rows' `sums` = the voice-row shas). Log
    `$TTP_RUN_DIR/t1891-fix4.log`, ends `CHAINFIX done` or `CHAINFIX stop: ...`.
  - `t1891-flash3` = chainflash.sh on that log: fA (base, split off), fB (fix, off), fC (fix, on), each against the
    earlier dumps; ends `CHAINFLASH done (dumps: ...)`. Flash kernels on the line set are cold too: expect r2 jobs.
  - Both wait while a task 1908 job runs or waits (order o939).
- Flash ref2va weights on the box: 8 OK of 8 (`$L/t1891/flash-ref2va.check`).
- Order o940 (11:17 PST, text cut at 500 characters): acked, nothing changes in the plan. Ranks from the Flash
  configs (`lowrank_ranks`): ref2va_bf16 114 layers in 19 blocks, min 1, median 460.5, max 3120, sum 79171;
  fl2va_bf16 102 layers in 17 blocks, min 2, median 392, max 3137, sum 68428 (width 7168, ffn 14336, 50 layers).
  Not searched: a timing with the layers kept factored, the share of a forward. Goes in the hand-off as a follow-up.

Next step: read `tail -n 30 $TTP_RUN_DIR/t1891-fix4.log`; on the box `python3 bin/sum1891.py f3b f2 f2b f4 f5 g7`
(rows per arm, SAME line: unequal places, voice rows). Rows (a)-(e) hold when: f3b off vs on equal at every place
and to g7's; f2, f2b 18 of 18; f4 18 of 18; f5's sums equal off vs on. Then send `ROWS hang fix:`, land
6302bd345d64 from `tmp/land` with `ttp push --detach`, the landed note, the serve file's line 1, the replies
(7879e336769ab439, aeee52ee9f426306), one 18-clip line job on the landed head, the receipt for o932. Then the Flash
rows (`CHAINFLASH` lines in `$TTP_RUN_DIR/t1891-flash3.log`) and the packet. A hang (a `hang` row, rc 6 with a
device timeout): stop, send nothing more, write what the Inspector shows, never reset.

## State at 11:32 PST 12-14 (run 7459, after the 8th compaction: hand-off `waiting`)

- w1 (line fabric set, split off, one clip: warms the kernel cache) went out as broker job 300 at 11:27 PST from chain
  `t1891-fix4`. After it the chain sends f3b, f2, f2b, w8, f4, f5; chain `t1891-flash3` then sends fA, fB, fC. Both wait
  behind task 1908's jobs (order o939). Logs: `tt-project/state/runs/7459/t1891-fix4.log`, `t1891-flash3.log`.
- Obligation o932: progress recorded at about 11:28 PST; the next is due by about 13:28 PST. A `ROWS hang fix:` note with f1c's rows
  and f3's rc 6 (cold kernel cache, no hang) went out at about 11:28 PST.
- Nothing is landed beyond the hard cut c1386094baad. Land head 6302bd345d64 waits in `tmp/land` for rows (a)-(e).
- Order o940, part (1), from records (a subagent's read, two records checked by me):
  - The layers kept factored were timed in three tasks, none landed. Task 1634 (both layers, yyz2-c21u08, 3 seeds):
    10 s text 13.99 -> 13.45 s, first + last 15.43 -> 14.74 s; every cell missed a per-seed picture line, code shelved
    (tag `archive/t1634-factored-312cd588a078`). Task 1656 (one layer at a time, first + last): to_qkv 0.18 s, ff1
    0.32 s, all four arms missed the picture rule (tag `archive/t1656-flash-factored-fold-9bde64099fa8`, switch
    `MINIMAX_H3_FLASH_FACTORED`). Task 1669 (to_qkv only, text): 0.09-0.15 s, luma miss.
  - Share of a forward (`tt-project/t1629/NOTES.md` lines 14-17, Flash first + last, forward 2,224.8 ms): ff1 231,
    to_qkv 171, to_out 118, ff2 + reduce-scatter 100 ms: 620 ms, 28 %. That counts every linear of all 50 blocks with
    its gather and scatter, not only the low-rank ones. No figure for the low-rank layers alone was found.
  - Multiply-back at load: `pipeline_minimax_h3_flash.py` lines 172-182 (`densify_lowrank`, line 179), called from
    `flash_state_to_base` line 211.
  - Part (2) of the order reached this task cut at 500 characters: not answered.
- Next step (the wake): `tail -n 30 tt-project/state/runs/7459/t1891-fix4.log`; on the box
  `cd /mnt/raid/smarton/fasth3-d30u08/t1891 && python3 bin/sum1891.py f3b f2 f2b f4 f5 g7 | cut -c1-900`.
  Rows (a)-(e) hold when f3b off = on at every place (frames and sound) and = g7's, f2 and f2b 18 of 18, f4 18 of 18,
  f5's sums equal off and on. Then: `ROWS hang fix:` note, `ttp push --detach` from `tmp/land`, the landed note, the
  serve file's line 1, the replies (7879e336769ab439, aeee52ee9f426306), one 18-clip line job on the landed head, the
  receipt for o932; then the Flash rows from `t1891-flash3.log` and the packet. A job that hung: stop, send nothing
  more, write what the broker shows, never reset the box.

## State at 11:50 PST (run 7483)

- w1 (broker job 300, 11:29-11:38 PST, line set, split off) ended rc 0 after 516 s with 0 clips: `audio_decode_warm`
  306.9 s (the line fabric's kernels compiled cold), `audio_trace_capture` 34.84 s, then `clips_stop before 0` (167 s
  left, 180 needed). No hang, no reset. Chain `t1891-fix4` stopped on it ("w1 is not clean").
- Driver fix, commit a79ddafeb6b0: `warm()` in `tt-project/t1891/chainfix.sh`: a kernel cache job is clean with 0
  clips; a second one (`<tag>b`) then runs the clip.
- Chains relaunched in run 7483's folder: `t1891-fix5` (log `tt-project/state/runs/7483/t1891-fix5.log`, rc file
  `t1891-fix5.rc`) and `t1891-flash4` (log `t1891-flash4.log`, waits for `CHAINFIX done` in the fix chain's log).
  Fix chain's list: w1b (broker job 306, sent 11:43 PST), f3b, f2, f2b, w8 (w8b if w8 has no clip), f4, f5. Task 1908's
  jobs go first (order o939): its job 307 waited behind 306 at 11:46 PST.
- Box hours recorded for w1 (516 s). Not yet for w1b and later jobs.
- Notes sent: `TIME hang fix:` (device rows read by about 13:20 PST, latest 14:00 PST; fix on ltx-rt about 13:50 PST,
  latest 14:40 PST); the answer on f1's delay and the 10:28 PST down report (below); ack of order o941 (not this task's).
  Obligation o932 progress at 11:50 PST; the next is due by about 13:50 PST.
- f1's delay, from the broker's logs (`/var/log/tt-device-broker/*_274.log`, `_277` to `_282`, `_284`, `_286`, `_287`):
  f1 (job 274) waited 570 s behind task 1899's job, ran 10:15:25-10:24:47 PST, rc 0, 0 clips (cold kernels, load 36).
  The broker service started anew at 10:20:22 PST while f1 ran (job 277 `[broker]startup`; not by me); after f1 it
  held the device as `startup_unverified` (job 278, 10:24:47), its fabric check aborted (job 279, exit 134 after 57 s),
  it reset the Galaxy (job 280, 33 s), the second check passed (job 281) and the hold ended at 10:28:34 PST (job 282,
  226.5 s). f1b (job 284, 10:37-10:46 PST) rc 6: sent without the quiet option at load 40; the broker reset after it
  (jobs 286, 287). f1c (job 289) quiet: 18 of 18.
- Second commit drafted, not pushed: branch `ttp/t1891-device-hang-on-ltx-rt-33060df8d39f-light-land2`, worktree
  `tmp/land2`, commit ee52a11e698f over the land head 6302bd345d64: the exact reverse of c1386094baad (the 4x8 preset's
  `audio_t_shard` True again, the test as before the cut; `MINIMAX_H3_AUDIO_T_SHARD=0` keeps the split off). CPU test:
  11 passed (`-k "audio_encoder or audio_t_shard"`, build `/home/smarton/fasth3/data/builds/7521c0d87053`). Its
  message is a draft: fill in the rows of the landed head's 18-clip job and the Flash line before the push.
  Flash: ltx-rt-mac's words are "Keep Flash split OFF until the bound Flash equivalence below passes" and "preserve
  Flash's existing MINIMAX_H3_AUDIO_T_SHARD=0 override" (the key: it stays). Plan: land this commit only after the
  Flash row (fA, fB, fC) passes and the packet went to ltx-rt-mac (`--reply aeee52ee9f426306`), with its own
  tell-first note (`--reply e507442db34a726d`). If the Flash row does not pass: the commit must keep Flash off in
  code (`pipeline_minimax_h3_flash.py`; `adopt` on a built pipeline needs the built encoder dropped and built again,
  `_prepare_audio_encoder` and `_ensure_residency_entry` do the rest), or it is held.
- Next step (the wake): `tail -n 30 tt-project/state/runs/7483/t1891-fix5.log`; on the box
  `cd /mnt/raid/smarton/fasth3-d30u08/t1891 && python3 bin/sum1891.py f3b f2 f2b f4 f5 g7 | cut -c1-900`.
  Rows (a)-(e) hold when f3b off = on at every place (frames and sound) and = g7's, f2 and f2b 18 of 18, f4 18 of 18,
  f5's sums equal off and on. Then: `ROWS hang fix:` note (also `--to sulphur`), `ttp push --detach` from `tmp/land`
  (first `git fetch origin ltx-rt`; rebase, checks and ponytail again only if it moved off c1386094baad), the landed
  note, the serve file's line 1 by rename, the replies (7879e336769ab439, aeee52ee9f426306), one 18-clip line job on
  the landed head, the receipt for o932, box hours per job; then the Flash rows from `t1891-flash4.log` and the packet;
  then the second commit. A job that hung: stop, send nothing more, write what the broker shows, never reset the box.

## State at 11:55 PST (run 7483, hand-off `waiting`)

- w1b (broker job 306, line fabric, split off, 1 clip after the kernel cache job w1): rc 0, 311 s, 1 of 1 clip
  clean; box hours recorded (311 s). The line set's kernel cache is warm now.
- Chain t1891-fix5 waits behind task 1908's job 307 (c5, order o939), then sends f3b, f2, f2b, w8 (w8b), f4, f5.
  Chain t1891-flash4 waits for `CHAINFIX done` (its log is still empty).
- Logs: `tt-project/state/runs/7483/t1891-fix5.log`, `.../t1891-flash4.log`; rc files beside them.
- Next step on the wake: as in "State at 11:50 PST" above. Box hours for each job that ended since (seconds from
  the chain log's `rc:` lines: f3b, f2, f2b, w8, w8b, f4, f5, fA, fB, fC). Obligation o932: progress by about
  13:50 PST if no receipt yet.
- Order o941 (11:43 PST update): nothing changed for it in this task; I render no ErosMax clip.

## State at 12:30 PST (run 7495)

- f3b (chain t1891-fix5) ran 0 clips and stopped the chain: each arm got half the job (102 s and 171 s left after
  a 163 s set-up), under the driver's start threshold `max(need 160, 75) + 20`. Its on arm still gave 27 split-on
  voice encodes clean on the line fabric at 4352 B (first 63.49 s cold, then 0.28 s each).
- f3c replaces it (`T1891_ARM_S=285` gives the first arm 285 s, `T1891_FIRST_CLIP_S=75` lowers the threshold to
  95 s; job1891.sh on the box has sha256 b61364f43eb04e2d). The kit allows a budget of at most 570 s, so two
  18-clip arms cannot share a job: the same-job comparison is 1 clip, the 18-clip equality is by place across jobs.
- f3c = broker job 318, rc 0, 472 s: off 1 clip, on 2 clips, all clean. Place 1 (female6, seed 41): frames
  2385e7fec5e45140 and sound 925e9cc473bf148d in off, on and w1b (line, off, another job): split on = split off,
  byte-equal. The ring fabric gives another clip at the same place (f1c and g7: frames 733913ae5d66e5ca): line
  against ring differs, split on against off does not. So f2, f2b and f4 are compared by place with each other and
  with f3c, not with g7.
- Chain t1891-fix6 (launched 12:17 PST, log `tt-project/state/runs/7495/t1891-fix6.log`): f3c done, then f2, f2b
  (18 clips each, line, split on), w8, w8b, f4 (line8k), f5 (voice rows off and on in one job).
  Chain t1891-flash5 (`.../t1891-flash5.log`) waits for `CHAINFIX done` there, then sends fA, fB, fC.
- ltx-rt moved to 91b739f8f40b (MeshDevice close, 4 C++ files). The land head is rebased: 6bcc62170da2 in
  `tmp/land` (39 lines in audio_ops.py, 111 in the test); CPU test 7 passed against build 7521c0d87053; the review
  lane passes on it (`tt-project/state/runs/7495/ponytail.json`). `ttp checks --target origin/ltx-rt` (detached,
  `.../t1891-checks2.log`) waits at blx04's load gate (load 42-56, ceiling 24; other projects' checks).
- The job on the landed head needs a build of key 91b739f8f40b: `fasth3-build --tree 91b739f8f40b` runs detached
  (`.../t1891-build91.log`); then copy it to the box as `build-91b739f8f40b` (rsync with `--link-dest` against
  `build-a29b7b89691c`, through `ttp copy`).
- yyz2-c21u08: not used. It has no Flash reference weights, no LightX2V reference adapter, no cache leaves and no
  kernel cache for this tree; setting it up costs more than the rows left. Line sent.
- Times told at 12:20 PST: rows about 13:40 PST, the fix on ltx-rt about 14:10 PST.
- Next step (the wake): `tail -n 30 tt-project/state/runs/7495/t1891-fix6.log`; on the box
  `cd /mnt/raid/smarton/fasth3-d30u08/t1891 && python3 bin/sum1891.py f3c f2 f2b f4 f5 w1b | cut -c1-1500`.
  Rows hold when f2 and f2b are 18 of 18 clean and equal by place (and to f3c at places 1 and 2), f4 is 18 of 18,
  f5's voice sums are equal off and on. Then: `ROWS hang fix:` note (also `--to sulphur`), the tell-first note
  (`ttp note --reply e507442db34a726d`, head 6bcc62170da2), `git fetch origin ltx-rt` (rebase, CPU test and review
  again only if it moved off 91b739f8f40b), `ttp push --detach` from `tmp/land`, the landed note, the serve file's
  line 1 by rename, the replies (7879e336769ab439, aeee52ee9f426306), one 18-clip line job on the landed head with
  the new build, the receipt for o932; then the Flash rows and the packet; then the second commit (`tmp/land2`,
  Flash split stays off until its row passes). A job that hung: stop, send nothing more, never reset the box.

## State at 12:35 PST (run 7495, after the notes of 12:30 PST)

- Fix chain t1891-fix6: f2 was sent at about 12:33 PST (broker job 320) once task 1908's job 319 ended; then f2b, w8, w8b,
  f4, f5. Flash chain t1891-flash5 waits for `CHAINFIX done`.
- `tmp/land2` is rebased onto 6bcc62170da2: new head 027d73290431 (the 4x8 preset's split on again; a DRAFT message:
  the device rows and the Flash line are still to fill in; Flash split stays off until its row passes).
- The box's proof tree `t1891/tree-07f7fdc43340` was checked against the land head: 643 `models/tt_dit/**/*.py` files,
  each sha256-equal to 6bcc62170da2's; only the new CPU test file is not on the box. So the device rows are for the land
  head's Python on build a29b7b89691c (the C++ before 91b739f8f40b's MeshDevice close change).
- The build of key 91b739f8f40b (the land head's key) runs on blx04 (`t1891-build91`), and `t1891-stage91`
  (`tt-project/t1891/stagebuild1891.sh 91b739f8f40b`) copies it to the box when it is finished (last line `STAGED build-91b739f8f40b`).
- `tt-project/t1891/chainpost.sh <landed commit> 91b739f8f40b <git dir>` is the job on the landed head: it stages
  `t1891/tree-<sha12>` on the box (hard-link copy of the proof tree + `git archive` of models/tt_dit, lists compared),
  then p0 (kernel cache job, split off, one clip), then p1 (the 18 clips, split on by key, line fabric set).
  `chainh.sh` takes the build from `CHAINH_BUILD` now (default as before). Launch after the landing:
  `ttp detach t1891-post --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1891/chainpost.sh <sha> 91b739f8f40b $PWD/tmp/land`
- Checks on 6bcc62170da2 (`t1891-checks2`) still wait at blx04's load gate (1-min load 40-56, ceiling 24).
- Next step: unchanged from the 12:30 PST section (read the rows with `sum1891.py f3c f2 f2b f4 f5 w1b` once the chain's
  rc file is there; ROWS note; tell-first note; push; landed note; chainpost; serve file; receipt; Flash packet; second commit).

## State at 12:55 PST (run 7504, hand-off `waiting`)

Clock: the notes of this run carry times 4-7 minutes ahead of the clock (my ROWS and TIME notes say 12:55 PST, they went out
about 12:49 PST). The times promised in them stand.

- **f2 (broker job 320) was not a hang.** rc 0 after 472 s, 17 of 18 clips, no bad clip; its stop row:
  `{"arm": "on", "kind": "clips_stop", "before": 17, "left_s": 86, "need_s": 31}`. A clip takes 14.3 s on the line fabric
  (12.9-13.1 s on ring) and drive1891.py starts a clip only with 95 s left (60 s op limit + 15 + 20). So f2 counts with 17
  clean clips, each byte-equal by place to f3c and w1b: `SAME {"places": 17, "clips": 21, "frames_unequal": {},
  "sound_unequal": {}, "voice_rows": {}}`.
- **Driver changes** (commits 88f5678d3c1f, 5f3aac22fdf4): `job1891.sh` takes `T1891_DL_SLACK` (default 30; 8 gives clip 18
  room, a hang in it still ends about 25 s before the kit's budget); on the box sha256 c65c3d6b2915d211. `chainfix.sh`: f2
  counts with 17; f2c and f2b are the two 18-clip line jobs with `T1891_DL_SLACK=8`; f4 (line8k) counts with 17. Both chain
  scripts wait for task 1908 (`wait1908`: two reads of the broker queue 40 s apart with no job of `/t1908/` running or
  waiting, a failed ssh read is not a clear read).
- **Update of about 12:44 PST (message id 6005, 'Task #1908 should not wait in the queue.'):** read both brokers. yyz2-c21u08's
  queue was empty, but it has no LightX2V reference adapter, no Flash reference weights, no cache leaves and no kernel cache
  for this tree: staging plus four warm-up jobs take over an hour, the wait on yyz2-d30u08 about 15 minutes. Decision: stay
  on yyz2-d30u08. Told in note `TIME hang fix:` (device rows about 14:10 PST, at the latest 14:50 PST; fix on ltx-rt about
  14:50 PST, at the latest 15:40 PST).
- **Chains running** (detached, run 7504's folder `tt-project/state/runs/7504/`): `t1891-fix8` (log `t1891-fix8.log`, rc
  `t1891-fix8.rc`): f2c, f2b, w8, w8b, f4, f5, then `CHAINFIX done`; `t1891-flash8` waits for that line, then fA, fB, fC.
  At 12:53 PST task 1908's broker job 323 ran (c4), nothing queued; f2c goes next. fix7 and flash7 were stopped by me before
  they sent anything.
- **Still running from run 7495** (`tt-project/state/runs/7495/t1891-<name>.{log,rc}`): `checks2` (`ttp checks --target
  origin/ltx-rt` on 6bcc62170da2 in `tmp/land`; waits for a spill host, blx04's load 64 is over the ceiling), `build91`
  (`fasth3-build --tree 91b739f8f40b`, at [1558/1687] at 12:53 PST, log `/home/smarton/fasth3/data/builds/91b739f8f40b.log`),
  `stage91` (copies that build to the box as `build-91b739f8f40b`, last line `STAGED build-91b739f8f40b`).
- **Notes sent this run:** `ROWS hang fix` and `TIME hang fix` (own notes); to the serving project 2e5b45a308775b72 (interim
  rows) and its correction 5c1e08e4d0917ec2: the "about 12 s" for split off was the COUNT of encodes in
  `new_voice_encode_s [min, median, max, count]`. Right row: split on with the fix at 4352 B 0.116 s median, 0.12 s max over
  12 new-voice encodes (broker job 320); unsplit 0.69 s as read at serving; old split at 8192 B 0.11 s. My own split-off
  row on the line set comes from f5. Obligation o932: progress recorded.
- **Ring against line:** the update of 12:44 PST calls serving's set "ring, 4352 B"; the serving project's own answer
  (a2e78dbb34ced74c, lines 483-487 above) says its worker opens `line_params`. Both are covered: f1c on ring (18 of 18),
  f3c, f2, f2c, f2b on line. Say so in the hand-off.

**Next step for the wake** (when `ttp detach --check tt-project/state/runs/7504/t1891-fix8.rc` passes):
1. `tail -n 30 tt-project/state/runs/7504/t1891-fix8.log`; a `CHAINFIX stop:` line: read that job's rows and log first. A
   hang: stop, send nothing more, write what the Inspector shows, never reset the box.
2. On the box: `cd /mnt/raid/smarton/fasth3-d30u08/t1891 && python3 bin/sum1891.py f3c f2 f2c f2b f4 f5 w1b | cut -c1-1500`.
   Rows hold when f2c and f2b are 18 of 18 clean and equal by place, f4 runs clean, f5's voice sums are equal off and on.
3. `bin/fasth3-box-hours add yyz2-d30u08 1891 <seconds> <what>` per new job (f3c and f2 are recorded).
4. `ROWS hang fix:` note (own and `--reply 7879e336769ab439`), with the `reconcile:` and `gap:` lines of row d.
5. Landing: checks2's result; `git fetch origin ltx-rt` (rebase, CPU test and review lane again only if it left
   91b739f8f40b); tell-first note `--reply e507442db34a726d` naming 6bcc62170da2; `ttp push --detach` from `tmp/land`.
6. After it: `landed:` note, serve file line 1 by rename, replies (7879e336769ab439, aeee52ee9f426306), `chainpost.sh <sha>
   91b739f8f40b $PWD/tmp/land` detached once `STAGED build-91b739f8f40b` is there (give p1 `T1891_DL_SLACK=8` for 18 of 18
   on the line), `ttp obligation receipt o932`.
7. Flash rows and packet from fA, fB, fC to ltx-rt-mac; then the second commit (`tmp/land2`), Flash split kept off.

## State at 14:35 PST (run 7523) — READ THIS ONE FIRST

- **Box:** yyz2-d30u08 was power-cycled by its broker at 14:12 PST after task 1916's job 334 failed its health gate
  (coordinator's box note of 14:28 PST). No job of this task ran or hung then. My broker job 337 (w8b) expired
  undispatched; chain t1891-fix8 waited on it because the kit's `ENDED` pattern had no `expired`. Fixed in the kit
  (harness repo commit bb41da53, by rename; test-collect and test-quiet-send pass), w8b collected (RC 75, no hours).
  Rows from the box after 14:13 PST carry the words "after the 14:12 PST power cycle; Quad's 32/32 word open" until the
  coordinator passes Quad's word.
- **Rows before the cycle (proof tree tree-07f7fdc43340 = 6bcc62170da2's Python, build a29b7b89691c, line fabric, 4352 B):**
  f2c (broker job 329) 18 of 18, rc 0, 492 s; f2b (job 331) 18 of 18, rc 0, 488 s; w8 (job 333) rc 0, 320 s.
  `sum1891.py f3c f2 f2c f2b w1b`: `SAME {"places": 18, "clips": 57, "frames_unequal": {}, "sound_unequal": {}}`:
  every clip of f2, f2c, f2b (split on) equals by place the split-off clips (f3c off, w1b off) in frames and sound.
  New-voice encode with the fix: 0.116 s median, 0.12 s max (13 encodes a job, f2c and f2b). Box hours recorded for the three.
- **Land head rebased:** origin/ltx-rt is 866e64f2e43c (task 1913, Python only; build key still 91b739f8f40b).
  `tmp/land` = 95f258fedcf1 (the fix alone, 150 added lines); CPU test 7 passed; review lane pass on that exact head
  (`tt-project/state/runs/7523/ponytail.json`). `tmp/land2` = 7a44eab446a7 (the preset commit, DRAFT, on 95f258fedcf1).
  Checks: detached `t1891-checks3` (run 7523) waits at blx04's stream gate (a live user stream), not started yet.
- **Detached now (all run 7523, `--step none`, they wait on the broker):** `t1891-fix9b` = chainfix.sh (w8b = job 356,
  then f4, f5); `t1891-post2` = chainpost.sh 95f258fedcf1 91b739f8f40b (tree-95f258fedcf1 staged, sha list
  c4add87bd11c88f4; p0 = job 357, then p0b if needed, p1 = 18 clips split on, on the exact head);
  `t1891-flash9` = chainflash.sh behind fix9b's `CHAINFIX done` (fA, fB, fC on the proof trees).
- **Notes sent this run:** `TIME hang fix:` (14:24 PST) and `ROWS hang fix, times:` (14:31 PST): rows about 15:20 PST
  (latest 16:00), fix on ltx-rt about 16:00 PST (latest 16:45). Obligation o932 progress recorded 14:25 PST.

**Next step:**
1. Logs: `tail tt-project/state/runs/7523/t1891-{fix9b,post2,flash9,checks3}.log`. A `stop:` line: read that job's rows
   first. A hang: stop, send nothing more, write what the broker shows, never reset the box.
2. `sum1891.py f3c f2 f2c f2b f4 f5 w1b p0 p1` on the box; box-hours add for w8b, f4, f5, p0, p1 (and fA, fB, fC).
3. `ROWS hang fix:` note (own and `--reply 7879e336769ab439`) with `reconcile:` and `gap:` lines and the power-cycle words.
4. Landing once f4 is clean, p1 is 18 of 18 on 95f258fedcf1 and checks3 passed (fetch first; if the tip left
   866e64f2e43c: rebase, CPU test, review lane, p1 again): tell-first note `--reply e507442db34a726d`, then
   `ttp push --detach` from `tmp/land`.
5. After it: `landed:` note, serve file line 1 by rename, replies (7879e336769ab439, aeee52ee9f426306),
   `ttp obligation receipt o932`. The p1 job on the exact head stands for the post-landing device check.
6. Flash packet from fA, fB, fC to ltx-rt-mac; then the second commit (`tmp/land2`), Flash split kept off.

## State at 14:40 PST (run 7523, second part) — READ THIS ONE FIRST

- w8b ended rc 0 (broker job 356, 184 s, 1 clip). f4 is broker job 359, p0 broker job 357 (both waiting at 14:35 PST).
  Chains still detached: `t1891-fix9b` (f4, then f5), `t1891-post2` (p0, p0b if needed, p1 on tree-95f258fedcf1),
  `t1891-flash9` (fA, fB, fC, after `CHAINFIX done`), `t1891-checks3` (waits at blx04's live-stream gate, not started).
- Tell-first note for the landing of 95f258fedcf1 sent to ltx-rt-mac at 14:38 PST: note id 9e5e23035498215c
  (text in `tmp/tellfirst-1435.txt`; it replaces cfcd14ef165ccde4). It says: lands after job 359 (f4) and the 18-clip
  job on the exact head are clean, about 16:00 PST (latest 16:45 PST).
- Next (the wake): steps 1-6 of the 14:35 PST section, minus the tell-first note (sent). In short: read the four logs;
  `sum1891.py f3c f2 f2c f2b f4 f5 w1b p0 p1` on the box; box hours for w8b (184 s, job 356), f4, f5, p0, p1, fA-fC;
  `ROWS hang fix:` note (own and `--reply 7879e336769ab439`) with the words 'after the 14:12 PST power cycle; Quad's
  32/32 word open' on every row after 14:13 PST; `git fetch origin ltx-rt` (tip still 866e64f2e43c?), then
  `ttp push --detach` from `tmp/land` (stop checks3 first if it still waits: `ttp detach --stop`).

## State at 15:52 PST (run 7542) — READ THIS ONE FIRST

- Quad's word (update of about 14:30 PST): rows of jobs that started after 14:14:24 PST need no mark and no rerun.
- **Chains (logs still in `tt-project/state/runs/7523/`):** `t1891-fix9b` done (`CHAINFIX done`): w8b job 356 rc 0 184 s;
  f4 (8192 B, line8k) job 359 rc 0 426 s, 18 of 18; f5 job 362 rc 0 150 s, 12 encode tries an arm, the 4 voice rows
  equal off and on, new-voice encode 0.67 s split off against 0.115 s split on. `t1891-post2` on tree-95f258fedcf1:
  p0 job 357 rc 7 567 s (cold kernel cache, ended by its own budget before a clip), p0r2 job 361 rc 0 546 s 1 clip,
  p0b job 366 rc 0 273 s 1 clip, p1 = job 377 (18 clips, split on) queued behind task 1916's jobs 374 and 375,
  starts about 15:57 PST. `t1891-flash9`: fA job 367 rc 0 160 s; fB = job 378 behind 377; fC after it.
- `sum1891.py f3c f2 f2c f2b f4 f5 w1b p0 p0r2 p0b`: `SAME {"places": 18, "clips": 77, "frames_unequal": {},
  "sound_unequal": {}}`, voice rows female0 231f7907efbd, female6 5e96ecb1b920, male0 378f240390b4, male1 80983bc7c7f8
  (equal off and on in f5).
- Checks: `t1891-checks3` passed, 4 checks on 95f258fedcf1 (the rerun of the 2 added tests was skipped: the checks
  collect none of them; the CPU test runs by exact id, 7 passed).
- origin/ltx-rt is still 866e64f2e43c at 15:49 PST. Box hours recorded for w8b, f4, f5, p0, p0r2, p0b, fA.
- Notes: `ROWS hang fix, times:` at 15:48 PST (p1 ends about 16:06 PST; fix on ltx-rt about 16:25 PST, latest 16:45).

**Next step:** when `grep '^CHAINPOST p1 rc' tt-project/state/runs/7523/t1891-post2.log` shows `rc: 0 ..., least clips
18 of 18` and `sum1891.py ... p1` still says SAME with nothing unequal: `git fetch origin ltx-rt` (tip 866e64f2e43c?),
`cd tmp/land && ttp push --detach`; then the `landed:` note, serve file line 1 by rename, `ROWS hang fix:` note (own,
`--reply 7879e336769ab439`), reply `aeee52ee9f426306`, `ttp obligation receipt o932`, box hours for p1, fB, fC; then
the Flash packet and the second commit (`tmp/land2`, 7a44eab446a7; its own tell-first note `--reply e507442db34a726d`).

## State at 16:15 PST (run 7542) — READ THIS ONE FIRST

- p1 (broker job 377, the gate job on the exact land head 95f258fedcf1, split on by its key) ended rc 0 in 494 s with
  **15 of 18 clips**. No hang: the test passed (1 passed in 477.84 s), the devices closed cleanly, row `clips_stop`
  `{"before": 15, "left_s": 90, "need_s": 31}`: drive1891.py starts a clip only with 95 s left. Clips 1-14 took
  14.25-14.42 s each, the voice encode 0.115-0.119 s (0.006 s on a repeated voice).
- Why it ran short: a slow start. `audio_decode_warm` 133.6 s and clip 0 64.55 s (voice encode 42.4 s), against
  51.4 s and 27.8 s in f4 (18 of 18 in 424 s). p1's kernel cache hit rate was 88.6 % (4391 of 4957; 566 kernels
  compiled in the job: the split-on programs were new for build-91b739f8f40b). f4, f2c, f2b: 99.9-100 %.
  p0b (same build, split off): 91.1 %, warm stage 134 s. `stacks-on.txt` of p1 is the 45 s watchdog dump during
  clip 0's slow voice encode, not a hang.
- The land driver (run 7542 `t1891-land`) stopped rc 3 at 16:05 PST: "p1 is not clean, nothing is pushed". Nothing
  was pushed. Its `failure` progress line under key `t1891-land` is real (two earlier ones were dry tests, corrected).
- Next: the same job again as **p1r2** (the kernels p1 compiled are now in the cache, so the start should be the
  50 s + 28 s of f4), with `T1891_DL_SLACK=0` (8 s more). Chain script `tt-project/t1891/chainp1r2.sh`, started
  detached; then `land1891.sh` again with `T1891_LAND_CH` on that chain and `T1891_LAND_OUT` unchanged;
  `post1891.sh` as `on_pass_cmd` with the same two variables. If p1r2 hangs: stop, send nothing, write what the
  broker shows, never reset the box.
- Box hours still to record: p1 494 s (job 377), fA 160 s, fB 152 s (job 378), fC (job 380, queued 16:08 PST), p1r2.
- Flash chain `runs/7523/t1891-flash9`: fA rc 0, fB rc 0, fC queued as job 380.
- Order o943 (messages 6105, 6111) is for task 1917 only: acknowledged, nothing changes here.
- The wake after the landing: serve file line 1 by rename (check line 1, 91b739f8f40b needs a rebuild, 866e64f2e43c's
  own clip check), `ttp obligation receipt o932`, the Flash packet to ltx-rt-mac (`--reply aeee52ee9f426306`), then
  the second commit `tmp/land2` 7a44eab446a7 with its tell-first note (`--reply e507442db34a726d`) or a `continue:`.

## State at 16:20 PST (run 7542, after the 5th compaction) — READ THIS ONE FIRST (it replaces the 16:15 section's names)

- p1 (job 377) ran 15 of 18 clips, rc 0, 494 s: cut by the clip-start rule after 566 kernel compiles, no hang.
  It goes again as **p1r2 = broker job 382** (T1891_DL_SLACK=0), sent by the detached chain
  `state/runs/7542/t1891-p1r2b.{log,rc}` (chainpost.sh with CHAINPOST_SKIP=p1 CHAINPOST_SLACK=0).
- The detached land driver `state/runs/7542/t1891-land3.{log,rc}` (land1891.sh, T1891_LAND_CH=.../t1891-p1r2b,
  T1891_LAND_WAIT_S=7200) waits for that chain, checks the gates (18 of 18, sum1891.py SAME with 18 places and
  at least 95 clips, tip 866e64f2e43c, head 95f258fedcf1 clean, at most 400 lines), lands tmp/land with
  `ttp push --detach` and sends the `landed:` note. rc 0 landed; 3 a gate failed; 5 push; 6 a wait ran out.
- Stopped leftovers (started without `--step none`, they sent nothing): t1891-p1r2.*, t1891-land2.* (rc 137).
- After the landing `tt-project/t1891/post1891.sh` (the wait's on_pass_cmd) sends the ROWS note to the serving
  project (reply 7879e336769ab439), the landed note to ltx-rt-mac (reply aeee52ee9f426306) and p1r2's box hours.
- **Flash row passed** (chain t1891-flash9 of run 7523: fA job 367 rc 0 160 s, fB job 378 rc 0 155 s, fC job 380
  rc 0 156 s). One Flash first + last + voice clip, seed 51, 243 frames 1152x1344, sound [1, 2, 324000], line
  fabric, 4352 B, 4x8, build a29b7b89691c. fA = base tree c1386094baad split off, fB = fix tree 07f7fdc43340 split
  off, fC = fix tree split on (audio_t_shard true, key "1"). fB against fA, fC against fA, fC against fB: 26 of 26
  arrays equal, unequal {}; voice mean/log-variance (enc_mean, enc_logs, [2, 32, 255], 8160 valid values) 0
  unequal, sha256 54a4821ee0a910fc / 025afd8db9b486f4; frames sha256 8621f6f09422638d; sound sha256
  b84c4dd40c76a6fd; 28 plain values equal. Clip seconds 38.4 / 33.3 / 34.2 (host load 5.8 / 9.2 / 10.0).
  audio_ops.py of 07f7fdc43340 is byte-equal to the land head's (git diff: 0 lines).
- Box hours recorded: p1 494, fB 152 (chain says 155), fC 156; fA was entered twice, a -160 line corrects it.
- o932: progress recorded 16:16 PST, next due about 18:16 PST. Receipt only after the landing and the notes.
- The wake after the landing (a model run): (1) serve file line 1 by rename after checking it and the two
  in-between commits 91b739f8f40b (C++, rebuild) and 866e64f2e43c; (2) the notes if post1891.sh did not send them;
  (3) `ttp obligation receipt o932`; (4) the second commit tmp/land2 (7a44eab446a7: 4x8 preset split on again,
  Flash kept off) rebased on the new tip, CPU test, review lane, checks, its tell-first note
  (`--reply e507442db34a726d`) and the commit to the serving project, or a `continue:` follow-up.
- 16:20 PST: the Flash packet went to ltx-rt-mac as note 1aaaea91f48ac6d4 (reply aeee52ee9f426306, 2049 characters; text in tmp/flashpacket/note.txt). post1891.sh's two notes now say the Flash row is read.
- 16:22 PST: corrected landing time sent to the serving project as note 02dc4d687890a171 (reply 7879e336769ab439): job 377 cut at 15 of 18 (no hang), job 382 runs it again, on ltx-rt about 17:15 PST, latest 18:00 PST.
- Hand-off of run 7542 (`waiting`, on_pass_cmd post1891.sh) was REFUSED: an on_pass_cmd must itself write a done hand-off to $TTP_RESULT, and post1891.sh writes none (the wake needs a model run).

## Run 7552 (16:26 PST): the wait without on_pass_cmd — READ WITH the 16:20 PST section above
- New driver `tt-project/t1891/postwait.sh` (commit 74908967a9fc): waits for `runs/7542/t1891-land3.rc`, then runs `post1891.sh` (the two after-landing notes, p1r2's box hours). Started ONCE detached as `t1891-postwait` (pid 3510912; log and rc in `tt-project/state/runs/7552/`). Do not start it, the chain `t1891-p1r2b` or the land driver `t1891-land3` again.
- Hand-off of run 7552: `waiting`, NO on_pass_cmd, wake_tier standard, retry_when = probe in `tmp/probe2.txt` (exit 0 once `runs/7552/t1891-postwait.rc` exists or epoch 1797300600 = 18:10 PST passed).
- 16:26 PST: job 382 (p1r2) runs on yyz2-d30u08 since 16:23 PST (3m20s of at most 10 min); the land driver log is still empty.
- The wake reads: `runs/7542/t1891-land3.{log,rc}` (0 landed, 3 a gate failed, 5 push, 6 a wait ran out), `runs/7552/t1891-postwait.{log,rc}` (0 told, 3 not landed, 5 a note not sent, 6 no end), `tmp/land1891/` (landed marker, sent.* markers). Then: serve file line 1 by rename, `ttp obligation receipt o932`, the second commit `tmp/land2` (7a44eab446a7) with its tell-first note, as listed above. If p1r2 hung: stop, send nothing, write what the broker shows, never reset the box.

## Run 7555 (16:45 PST 12-14): ltx-rt moved, the rebased head — READ THIS ONE FIRST
- p1r2 (job 382) on 95f258fedcf1: rc 0, 501 s, 18 of 18 clips, sum1891.py SAME (18 places, 95 clips, 0 frames or
  sound unequal). The land driver t1891-land3 stopped rc 3 at 16:32 PST: origin/ltx-rt had moved to 03e000630779
  (task 1916). Nothing was pushed; postwait ended rc 3 (no notes sent).
- `tmp/land` rebased: head **5b8e5dee0004c7c90f9bd250b177716c92866490** on 03e000630779 (150 added lines, build key
  91b739f8f40b unchanged).
- One device job on the rebased head, as the 16:25 PST update orders: the chain chainpost.sh with
  CHAINPOST_SKIP="p1 p1r2" sends it as **p1r3** (split on by its key, the 18-clip sequence, serving's line fabric set).
- Pass rule for p1r3, written before the job: rc 0 for the broker, the test passed, no device timeout; at least 10
  whole clips, among them at least 3 voice encodes of a new voice after a whole clip; the voice rows of every voice
  equal to the hashes on record (female0 231f7907efbd, female6 5e96ecb1b920, male0 378f240390b4, male1 80983bc7c7f8:
  the split-off and split-on arms of 95f258fedcf1 gave these). Clip bytes are NOT compared with hashes from before
  the rebase (task 1916's fix changes capture-first clips).
- Then: an update on the tell-first thread to ltx-rt-mac (`--reply e507442db34a726d`), `ttp push --detach --land` from
  tmp/land, the landed note, the serving project (`--reply 7879e336769ab439`), ltx-rt-mac (`--reply aeee52ee9f426306`),
  serve file line 1, box hours (p1r2 501 s, p1r3), `ttp obligation receipt o932`.

## Run 7555, state at 17:00 PST 12-14 (after the landing) — READ THIS ONE FIRST

- LANDED: 5b8e5dee0004c7c90f9bd250b177716c92866490 on ltx-rt since about 16:56 PST 12-14 (03e000630779..5b8e5dee0004,
  by `ttp push` from tmp/land; marker tt-project/state/pushes/t1891-20261215-005345-1553468.json, status pushed; the
  push's checks 965 passed, 3 skipped; `ttp checks` before it: 4 passed; ponytail.json of run 7555: pass on that head).
  The 4x8 preset keeps the split OFF (c1386094baad); `MINIMAX_H3_AUDIO_T_SHARD=1` turns it on.
- Proof rows: p1r2 (broker job 382, head 95f258fedcf1) rc 0, 501 s, 18 of 18, equal to split off in every frame and
  sample. p1r3 (broker job 391, the exact landed head, split on by key, line set) rc "0 422": 18 of 18 clips, 17
  timed, no bad clip, no device timeout, 13 new-voice encodes 0.006-0.119 s, 14.39-14.52 s a clip. An 18-clip job
  gives NO voice-row hashes (only `try` rows of the f5 form do): p1r3 did not check them, and its clip bytes differ
  from p1r2 by design (base moved). The same-head off/on comparison is job s1 below.
- 16:45 PST update (turn 7553.4), five items: (1) rebase, tests, one job, tell-first, land: done. (2) serve line: move
  /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt line 1 to the landed commit only if a job on the exact landed
  head held the LightX2V voice + first + last cell on serving's set (ring, 4352 B, l1_small 32768, 640 MiB); write a
  note starting `ROWS serve line:` either way. (3) Flash row and question are in the tell-first note; do not wait and
  do not turn the split on for Flash here (follow-up 22285). (4) times note `ROWS hang fix, times:` written (landed
  16:56 PST, promised 17:45). (5) each commit to the serving project the minute it lands: first one done.
- Notes sent: ltx-rt-mac tell-first + Flash 972f6c7eb9898fa7; serving 42e51e8fe2605bb6 (reply to 7879e336769ab439;
  says: default unchanged, do not turn the key on in serving yet, s1's row follows); ltx-rt-mac landed
  5c12311d99a38a3f; plain notes `landed: 5b8e5dee0004 ...` and `ROWS hang fix, times: ...` (recording not verified:
  `ttp task FastH3 show 1891 | grep -c "landed:"`); progress key t1891-land; o932 progress 16:53 PST.
- Box hours added: yyz2-d30u08 1891 501 (job 382) and 422 (job 391). s1's are still to add.
- Order o944 (user msg 6127, ErosMax fast aliasing): does not touch this task; nothing changed for it.
- Job s1 = broker job 398 on yyz2-d30u08 (sent 16:55 PST behind jobs 372, 373, 376 of other owners): exact landed
  head, ring set (mesh serving), task 1916's voice + first + last cell (lx, seed 42), arms `lazy,lazys,first`
  (lazys/firsts = key =1). Scripts: tt-project/t1891/mks1.sh (makes $L/t1891/bin/job1891s.sh and drive1908s.py from
  task 1916's, read only there), chains1.sh. Chain `t1891-s1`: log and rc in tt-project/state/runs/7555/t1891-s1.{log,rc};
  wait: `ttp detach --check .../runs/7555/t1891-s1.rc`. Box: $L/t1891/rc/s1, $L/t1891/out/s1/rows.jsonl, job.log.
  Expected: every arm's clip row sha cb3e5994dbb07653 and sound_sha 6de36759eb4e705f; arm lazys' pipeline row
  audio_t_shard true, shard_key "1". Arm `first` starts only with 250 s left (not started = a clean end).
- NEXT: read s1 -> note `ROWS serve line:` (move line 1 by rename of a temp file only if a split-off ring arm gave the
  two hashes; else leave 03e000630779 and say so) -> s1's row to serving (`ttp note --reply 7879e336769ab439`) -> box
  hours -> `ttp obligation receipt o932` -> result.json (no_push naming 5b8e5dee0004; followups: the default-on
  commit tmp/land2 bc8cee8b9d9e, branch ...-light-land2, 11 host tests, NOT landed since it would turn the split on
  for Flash too; the #1916 comment/naming fix at pipeline_minimax_h3.py:5396 and transformer_block TILE_SIZE vs
  WRITE_SLOTS, needs a tell-first note). If s1 hung with the fix in: stop, send nothing, write what the broker
  shows, no reset, hand off.

## Run 7555, update of 17:03 PST 12-14 (turn 7561.8) — binding, read with the section above

1. Chat was told 17:00 PST: 5b8e5dee0004 landed 16:56, job 391 18 of 18, serve line moves after s1, then the preset
   commit; Flash stays off.
2/3. ltx-rt-mac (note 682c711ffde8f8c3; reply with `ttp note --reply 682c711ffde8f8c3`) asks for one immutable
   packet of the EXISTING Flash evidence (no new device job): dump folders fA/dump-boff, fB/dump-off, fC/dump-on
   with arrays, metadata, source manifests; job rows (Flash class, audio_t_shard/key, payload/topology, terminal
   receipts) of jobs 367, 378, 380; loaded build, weight, cache and input identities; a finite-value count over the
   arrays, computed on the host; per-clip receipts of jobs 382 and 391; one line tying 5b8e5dee0004 to the tested
   heads (halo helper + its unit test byte-identical between 07f7fdc43340 and 95f258fedcf1). Put it where the
   thread names (the existing flashpacket directory has only the note and send/time text), each file with its
   sha256, no credentials, no user prompts; then ONE reply in that thread with path + manifest hash. Order: after
   s1 and the serve line note. Do not wait for ltx-rt-mac's yes.
   The preset commit (tmp/land2) is in this task but must never turn the split on for Flash.
4. The folded #1916 comment/naming fix is NOT mine (a separate task started 17:00 PST). I had drafted it before
   the update: branch ...-light-land3, head 33bc5f91d41f over 5b8e5dee0004 (18+/15-, 11 host tests pass, review
   PASS; nit: transformer_minimax_h3.py:782 still chunks by ttnn.TILE_SIZE). NOT pushed, never push it. My
   tell-first note c1f65f8bba4f8480 to ltx-rt-mac said I would push about 17:30: correct it (done? see below).
5. Notes under 900 characters; a moved time goes in a note starting `ROWS hang fix, times:`.

## Run 7555, state at 17:10 PST 12-14 (after the 4th compaction) — READ AFTER THE TWO SECTIONS ABOVE

Done since the 17:03 PST update:
- ltx-rt-mac notes c1f65f8bba4f8480 (tell-first for the land3 comment/naming draft) and its correction
  0f2fc7e9a04a09aa (I do not push it: a separate task of 17:00 PST carries it). `update:` ack sent.
  tmp/land3 head 33bc5f91d41f is free for that task; never push it from here.
- Job s1 = broker job 398 on yyz2-d30u08, started 16:59:00 PST, body limit 570 s. Arms lazy (split off),
  lazys (split on by key), first (only with 250 s left). At 17:09 PST: `stop` file written 17:08 PST,
  broker shows `running [PREEMPTING]` (the body limit ending it), rc/s1 still `running`.
  out/s1 also holds files of a 09:07 PST job with the same tag (run-off-*, run-offd-*, stacks-off.txt):
  read only run-lazy-1214-165901.log, run-lazys-1214-170046.log, run-first-1214-170226.log and the
  rows.jsonl rows of 16:59 PST and later.
- Flash dump folders on the box (existing evidence for the packet; L=/mnt/raid/smarton/fasth3-d30u08):
  $L/t1891/out/fA/dump-boff (base c1386094baad, split off, job 367, rc "0 160"),
  $L/t1891/out/fB/dump-off (fix tree 07f7fdc43340, split off, job 378, rc "0 155"),
  $L/t1891/out/fC/dump-on (fix tree, split on by key, job 380, rc "0 156"). Each 510 MB, 26 .npy +
  meta.json (per-array sha256/shape/dtype) + source.txt (loaded sources with sha256). rows.jsonl of each
  has rows of kind pipeline (model flash, audio_t_shard, key, mesh, payload_bytes), clip, identity
  (build dir + lib sha256, loaded_py_sha256, weights, caches, inputs, device, kmd), dump, compare.

NEXT (in order):
1. Read s1: rc/s1, the clip and pipeline rows of 16:59 PST and later. Expected every arm:
   frames cb3e5994dbb07653 / sound 6de36759eb4e705f; arm lazys `audio_t_shard: true`.
2. Note `ROWS serve line: ...` (under 900 characters). Move line 1 of
   /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt to 5b8e5dee0004c7c90f9bd250b177716c92866490 only
   if the split-off arm held the cell on the ring set; else say it stays at 03e000630779.
3. s1's row to serving (`ttp note --reply 7879e336769ab439`), box hours for s1.
4. Preset commit: tmp/land2 (bc8cee8b9d9e) must be reworked so Flash keeps the split off, with a host
   test for it; tell ltx-rt-mac first (`--reply aeee52ee9f426306`); ttp checks, ttp push --detach.
5. Flash packet (no device job): arrays + meta + source of the three dump folders, job rows, identities,
   finite counts on the host, receipts of jobs 382 and 391, the line tying 5b8e5dee0004 to the tested
   heads; manifest with sha256 of each file; one reply `ttp note --reply 682c711ffde8f8c3`.
6. `ttp obligation receipt o932`, result.json (no_push on this branch, landed commit(s) named).

## Run 7555, state at 17:20 PST 12-14 (after the 5th compaction)

Done since 17:10 PST:
- Job s1 = broker job 398 on yyz2-d30u08 (tree-5b8e5dee0004, build-91b739f8f40b, ring set 4352 B / l1_small 32768 / 640 MiB,
  LightX2V voice + first + last seed 42, 5 steps). Arm lazy (split off): frames cb3e5994dbb07653 / sound 6de36759eb4e705f,
  wall 67.8 s. Arm lazys (split on by key): the same two hashes, wall 63.7 s. Arm first: no clip. Its kernel cache was cold,
  the compile ran past the 570 s body limit and the broker ended the job at 661 s (preempted, SIGTERM, rc "6 661").
  First error line: `TT_THROW: ncrisc build failed` at 01:10:00.945 UTC (the compiler was killed by the signal, no stall).
  The broker's health gate then ran its own tt-smi -glx_reset (26 chips at the busy clock). My sizing miss. Not a hang
  with the fix in (that arm ran split off). No second job sent. s1's clip rows carry no encode timing (`calls: {}`).
  `out/s1` also holds files of an older 09:07 PST job with tag s1 (arms off/offd): not job 398's.
- Serve line `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` line 1 moved 17:14 PST to 5b8e5dee0004 (temp + rename).
- Notes sent: plain `ROWS serve line:` (text in tt-project/t1891/notes/rows-serve-line.txt); serving b45ef127a3790e11
  (reply to 7879e336769ab439, text in notes/serving-s1.txt). Box hours: 501 (job 382), 422 (job 391), 661 (job 398).
- One `sudo -n true` slipped into a read-only ssh command on yyz2-d30u08 (a no-op probe, nothing ran). Say so in the hand-off.

Updates in force (newest first):
- 17:15 PST (turn 7564.6): the serving project keeps its serve line at 03e000630779 with the key unset until my row on
  today's serving device set is in. s1's rows with the new-voice encode seconds go as `ttp note --reply 94150c248a888034`.
  Order of what is left: (1) s1 rows + serve line + note, (2) the Flash packet for ltx-rt-mac (thread 682c711ffde8f8c3,
  no new device job), (3) the preset commit, never for Flash. Notes under 900 characters.
- Order o945 (user msg 6143, task 1925's AdaLN arm): touches nothing here. Order o944 (ErosMax aliasing): nothing here.

Preset commit findings (tmp/land2, head bc8cee8b9d9e, DRAFT, turns the split on for every model on 4x8):
- `MiniMaxH3FlashPipeline.adopt` (pipeline_minimax_h3_flash.py:301) sets `pipeline.__class__` on a built base pipeline and
  `release` (374) sets it back. `self.audio_t_shard` is read once in base `__init__` (line 1094), so a class attribute
  alone would not keep Flash off for an adopted pipeline, and a kept audio encoder built with t_factor=8 would be reused.
- Flash on the quad (4, 32) preset already has the split on: must stay as it is.
- The rework must resolve the split per class at use time and rebuild or key the kept encoder on adopt/release.

NEXT (exact order):
1. `ttp note --reply 94150c248a888034` with s1's rows and the encode seconds on record (0.67 s off / 0.115 s on, job 362;
   0.006-0.119 s on the landed head with the split on, job 391; s1 timed none).
2. Packet: /home/smarton/fasth3/data/t1891/flashpacket-20261214/ (arrays of fA/dump-boff, fB/dump-off, fC/dump-on from
   yyz2-d30u08 `$L/t1891/out`, rows, rc, job status text, finite counts, overlay check, bridge line, MANIFEST.sha256),
   small files also under tt-project/t1891/flashpacket/. Then one reply `ttp note --reply 682c711ffde8f8c3`.
3. Preset rework in tmp/land2 (or a followups entry with these findings), tell ltx-rt-mac first (aeee52ee9f426306).
4. `ttp obligation receipt o932`, result.json.

## Run 7555, hand-off state at 17:45 PST 12-14

Done in this run after 17:20 PST:
- Serving has job 398's rows: replies b5f1017ee530ec18 and 00921018e2ba79fa in thread 94150c248a888034.
- Flash packet exported (no device job): `/home/smarton/fasth3/data/t1891/flashpacket-20261214/`, read-only, 119 files,
  sha256 of MANIFEST.sha256 3a7a62af2341d6eb406372c0e014188e7af674127e18e004d7f76dedb35d9762. Small files mirrored
  byte-exact in tt-project/t1891/flashpacket/ (commit ba5a12bb8d63). Reply a4bd2214fd7e1243 in thread 682c711ffde8f8c3.
  Findings: 26 of 26 arrays equal for each pair; 419,901,461 values a folder, 0 nan, 0 inf; fB/fC loaded 4 files that are
  not 07f7fdc43340's (audio encoder, both pipelines, references.py = c1386094baad's content); against 5b8e5dee0004 two
  loaded files differ (encoder_minimax_h3_audio.py, transformer_block_minimax_h3.py); rows of jobs 382/391 have no
  identity row; no Flash arm was rerun on 5b8e5dee0004. Open: ltx-rt-mac names the repository, then copy it there.
- Preset commit drafted, NOT pushed: tmp/land2, branch ttp/t1891-device-hang-on-ltx-rt-33060df8d39f-light-land2, head
  1768454c98be over bc8cee8b9d9e over 5b8e5dee0004 (94 added, 27 deleted against origin/ltx-rt). `audio_t_shard` is a
  property (key first, else the preset's value, off on the class's `_audio_t_shard_off_meshes`; Flash: {(4, 8)});
  `_prepare_audio_encoder` drops an encoder built with the other split and builds it again. Host tests (subagent):
  test_flash_minimax_h3.py 106 passed; test_pipeline_minimax_h3.py 25 passed, 84 skipped;
  test_transformer_switch_minimax_h3.py -k audio_encoder 10 passed. Tell-first notice sent: 70bd063817a21d2d
  (reply to aeee52ee9f426306).
  Review points left: the dropped encoder's `on_evict` callbacks are not run and cached audio CCL buffers are not freed;
  the key is now read at each use; test_audio_minimax_h3.py:905 (device test) edited, not run; `adopt` has no caller in
  this repository (serving calls it).
- 17:31 PST update: no rerun of the `first` arm as its own job; before any device job on an arm with uncompiled kernels,
  compile-only warm passes, each its own broker job that ends by itself, until a pass compiles nothing (about 195
  kernels a minute); no job may end by the broker's limit or a kill.
- o932 receipt recorded.

NEXT (the continuation): the preset commit's proof job and landing, see the follow-up in result.json of run 7555.

## Run 7555, hand-off state at 17:52 PST 12-14

- 17:44 PST update (coordinator, turn 7572.7): ltx-rt-mac's note 81eb5034863063a5 asks the halo owner (this task) for the
  remaining saved evidence; no Flash enablement; no new render. Done from saved files only, no device job.
- Addendum to the Flash packet: blx04 `/home/smarton/fasth3/data/t1891/flashpacket-20261214-add1/` (read-only, 18 files,
  46,360 bytes; sha256 of its MANIFEST.sha256 314e6bb79a9c968281b6fbe313d3ab60c6eb67a98b1417953a4c7b547ee1a79b). `LIST.md`
  maps the list item by item and names what was never saved. Mirror: `tt-project/t1891/flashpacket-add1/` (ba4768c5b598).
  Base packet: `/home/smarton/fasth3/data/t1891/flashpacket-20261214/` (MANIFEST sha256 3a7a62af2341...).
  LIST.md's header says 'Written 17:55 PST'; it was written at 17:48 PST (folder left as it is, read-only and manifested).
- Reply to ltx-rt-mac on thread 81eb5034863063a5: note 6af895f9db196869, 17:48 PST (stored 909 characters, 9 over: my miss).
  `ROWS halo packet:` note sent 17:49 PST, its time corrected by a `ROWS halo packet, times:` note at 17:49 PST.
- Change ledger entry 10705 on blx04: both packet folders, ends 2026-12-28 (undo: chmod -R u+w, rm -rf of both).
- result.json: the spec's cells are now `records, split-off-vs-on, tip, preset-landing, op-chip, hard-cut, real-fix`.
- Step left (the `continue:` follow-up in result.json): the preset commit (tmp/land2, head 1768454c98be over bc8cee8b9d9e over
  5b8e5dee0004; never on for Flash): tell ltx-rt-mac first, independent review, compile-only warm passes until one compiles
  nothing, ONE proof job (both start orders, split off against on), then the landing. Open: ltx-rt-mac names where a copy of
  the packet goes.
- 17:58 PST: the hand-off check asked for the new tests on their base commits. Halo tests on 03e000630779 with the fix's test
  file: 7 failed (`KeyError: '_row_pieces'`). Preset test on 0ef5cfaa8ead with c1386094baad's test file: 1 failed
  (`assert True is False`). Commands and the de-slop answers (two `64`, `_t_neighbor_pad` 65 -> 92 lines) are in result.json's self_check.

## Run 7576 (task #1926), from 18:03 PST 12-14

Land worktree: `tmp/land`, branch `ttp/t1926-continue-the-4x8-preset-turns-the-refere-land`, ONE commit over
origin/ltx-rt 5b8e5dee0004: **6e3ab229be9b** (tree 85563797911c; 150 added lines). The message gets its device
rows by `git commit --amend` before the push (tree unchanged). Commit there with
`SKIP=check-models-do-not-import-tests` (the hook fails on ltx-rt's own models/tt_dit/tools/diffvae_bench.py).

Step 1, review of draft 1768454c98be: done 18:25 PST.
- on_evict: the drop now goes through the table: new `Residency.evict(module)` (the loop `load` had), called by
  `load` and by `_prepare_audio_encoder` (`_ensure_residency_entry(stale)` first). Weights freed, entry's
  `on_evict` run (`()` co-resident, else `release_traces`).
- CCL buffers: an eviction frees none either; the BH presets keep them by design (traced, persistent); the manager
  has no per-owner record. Left as is, said in the code comment and the commit message.
- Key: read once at the build again (`_audio_t_shard_key`, set in `__init__`); the property asks the class only
  for `_audio_t_shard_off_meshes`.
- Device test at test_audio_minimax_h3.py:905: to run as its own broker job after the warm passes.
- `adopt` has no caller here: host tests only. New real-table test
  `test_audio_encoder_built_for_the_other_split_is_evicted_and_built_again[True|False]` in
  test_transformer_switch_minimax_h3.py; `test_evict_follows_the_modules_entry` in unit/test_residency.py.
- Host tests on 6e3ab229be9b (build 91b739f8f40b): test_residency + test_flash + test_pipeline +
  test_transformer_switch (-k "not renders_each_way"): 157 passed, 84 skipped.
- On base 5b8e5dee0004 (worktree tmp/base, the four test files copied in), -k "test_evict_follows_the_modules_entry
  or test_reference_voice_encoder_split_by_model_and_mesh or test_adopt_and_release_build_the_reference_voice_encoder_again
  or test_build_audio_encoder_time_shards_over_the_columns or test_audio_encoder_built_for_the_other_split":
  10 failed (AttributeError: 'Residency' object has no attribute 'evict'; ... has no attribute 'audio_t_shard').
- `ttp slop --diff origin/ltx-rt..HEAD`: "models: magic +2 (longest function now 3728 lines)": the two are the
  mesh shape `(4, 8)` in Flash's `_audio_t_shard_off_meshes` (the preset tables' own key) and the key value "1";
  the long function is `__init__` (+1 line, the key read).

Next: step 2 (warm passes on yyz2-d30u08 through its broker; read the broker's status first, one ssh call).

### Step 2 plan and findings (written 18:25 PST 12-14, after compaction 4)

- Coordinator update of 18:20 PST (acked): the `first` order's hashes are on record (task #1925's broker jobs 431 and 432:
  cb3e5994dbb07653 / 6de36759eb4e705f on both start orders, split off); several compile-only passes, each ends by itself;
  tell-first note to ltx-rt-mac before `ttp push` (`ttp note --reply 81eb5034863063a5`); a seconds row only from a job
  sent with `BROKER_BOX_QUIET=1`; one ssh call a check, none faster than 60 s.
- Box read at 18:20 PST (tmp/box/read1.txt): broker job 437 of task #1925 running, queue empty. On the box
  (`L=/mnt/raid/smarton/fasth3-d30u08`): builds build-91b739f8f40b, build-a29b7b89691c; trees under `$L/t1891/tree-*`
  (5b8e5dee0004 is the base for a hard-link copy); inputs `$L/t1891/in`; no `$L/t1926` yet.
- Job script and driver to copy: task #1925's `job1925.sh` and `drive1908.py`
  (`/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1925/tt-project/t1925/`): they hold the proven self-stop
  (`T1908_SELFSTOP` -> SIGALRM -> `WarmStop`, `warmstop-<ARM>`, rc 0, 110 s before the share ends), the `JIT cache stats`
  line and the break after a warm-stopped arm. Its `chain.sh` + `judge.py` are the chain pattern (one broker job a pass
  through the kit's `send.sh run`, an arm counts only from a pass that compiled no kernel).
- My arms: `lazy`, `first` with `MINIMAX_H3_AUDIO_T_SHARD=0` (off); `lazyd`, `firstd` with the key unset (on, the new
  default). #1891's job script sets the key to 0 in the base env: mine must not for the `d` arms.
- Settings: host libs and kernel root build-91b739f8f40b (as job 398, whose cache has lazy off and lazy on warm and
  1,463 of 3,378 kernels of first off), BIG 0, TRACE 0, 243 frames, kernel path `$L/t1908/tree-c1386094baad`.
- The clip rows carry no encode seconds: the proof driver has to time the new-voice encode itself (see #1891's
  drive1891.py, `T1891_NEWVOICE=1`, for how job 362 got 0.67 s against 0.115 s).
- Next: write `tt-project/t1926/{job1926.sh,drive1926.py,stage.sh,chain.sh,judge.py}`, stage tree-6e3ab229be9b, read the
  broker once, launch the chain with `ttp detach ... --idle-ok "waits on the yyz2-d30u08 broker"`, hand off `waiting`.

### Step 2/3 driver design (written 18:32 PST 12-14, after compaction 5)

Drivers under `tt-project/t1926/` (notes branch only): `drive1926.py` (task 1925's drive1908.py + the pipeline row's
`audio_t_shard`/`shard_key`, the clip row's `encoder_t_sharded`, and `_encode_tries`: 6 timed new-voice encodes after the
clip, rows of kind `try` with `encode_s`), `job1926.sh` (task 1925's job1925.sh, edited: folder `$T/t1926`, inputs
`$T/t1891/in`, arms `lazy`/`first` with `MINIMAX_H3_AUDIO_T_SHARD=0`, `lazyd`/`firstd` with the key unset, `enctest` = the
tree's device test; every arm stops itself at DL - 110 s; an arm with less than NEED + 110 s left is not started).
- Job arguments (as broker job 398, to reuse its kernel cache): `$L/t1926/tree-6e3ab229be9b 6e3ab229be9b
  $L/build-91b739f8f40b <arms> voice serving lx 1 0` (no 10th argument).
- Chain (`chain.sh`, to write): warm passes `w1..wN` with arms `first,firstd,lazy,lazyd,enctest` through the kit's
  `send.sh run yyz2-d30u08 1926 <tag> 570 ...` after `device-lint.sh`; an arm is warm when it gave its clip and compiled
  0 kernels in the same pass; stop at the first job that is not clean. Then the proof with `BROKER_BOX_QUIET=1`: one job
  with all four arms if the measured arm seconds fit (sum + 150 <= 510), else two jobs that each hold both start orders
  (`lazy,first` with key 0; `lazyd,firstd` with the key unset).
- Still to do at this point: judge.py, stage.sh, chain.sh, staging on the box, the launch (`ttp detach t1926-chain
  --idle-ok "waits on the yyz2-d30u08 broker" --step none -- bash tt-project/t1926/chain.sh`), then hand off `waiting`.
- Gotcha: a background job of a non-interactive shell ignores SIGINT, so `timeout -s INT` cannot stop pytest; the
  enctest arm uses an alarm inside Python instead.

## Driver decisions after compaction 6 (written 18:38 PST 12-14)

Not done yet when written: enctest1926.py, chain.sh; judge.py and stage.sh are still task 1925's copies; nothing staged
on the box, no job sent. Decisions:
- enctest arm: a Python launcher `enctest1926.py` (the test has `@pytest.mark.timeout(600)`, which owns SIGALRM, and a
  background job of a shell ignores SIGINT): a timer thread calls `_thread.interrupt_main()` at T1908_SELFSTOP; at the
  limit it writes `warmstop-enctest` and exits 0; on rc 0 `done-enctest`.
- job1926.sh: `MARGIN=${T1926_MARGIN:-110}` (NEED check and T1908_SELFSTOP=DL-MARGIN); QUIET_SH/QUIET_DIR/QUIET_TAG
  pass through `env -i`; no `timeout -s INT`, no rc-124 line.
- drive1926.py: `_encode_tries` calls `bash $QUIET_SH gate` (once a job), `mark start` before the tries, `mark end` after.
- judge.py: arms ending in `d` expect the split on (`encoder_t_sharded` true, `t_factor=8`), the others off
  (`t_factor=1`): else `VERDICT wrongsplit`; hashes cb3e5994dbb07653 / 6de36759eb4e705f else `VERDICT unequal`; an arm is
  proven by a clip with 0 kernels compiled in the same pass; enctest by rc 0 and `1 passed`; prints TRY/SECS/LEFT/VERDICT.
- stage.sh: Q=$T/t1926; tree from `git -C tmp/land archive 6e3ab229be9b ...` with `--link-dest=$T/t1891/tree-5b8e5dee0004`;
  inputs read from $T/t1891/in; job.env = TT_METAL_HOME=$T/build-91b739f8f40b; files to $Q/bin.
- chain.sh: cell `warm` = arms lazy,lazyd,enctest,first,firstd, up to 14 passes, T1926_NEED=60, margin 110, not quiet;
  then proof as two quiet jobs (a warm `first` arm takes 252-335 s, so `first` and `firstd` cannot share one 540 s job):
  `pa` = first,lazyd and `pb` = firstd,lazy, BROKER_BOX_QUIET=1, T1926_MARGIN=70, up to 3 passes each. rc 75 from
  send.sh: sleep 90 and the same tag again, never removing the `.job` file. Job settings as job 398:
  `bash $Q/bin/job1926.sh $TREE 6e3ab229be9b $T/build-91b739f8f40b <arms> voice serving lx 1 0`.
- Launch: `ttp detach t1926-chain --idle-ok "waits on the yyz2-d30u08 broker" --step none -- bash tt-project/t1926/chain.sh`;
  hand off `waiting` with the printed retry_when (standard wake). Results: tt-project/t1926/proof.log and rows/.

## Drivers written (18:46 PST 12-14, run 7576, after compaction 7)

Nothing is staged on the box yet and no device job of mine has been sent.

Files under `tt-project/t1926/` (notes branch only, never reach ltx-rt):
- `drive1926.py`: the clip driver; around the new-voice encode tries it calls the kit's quiet gate and marks (QUIET_SH, QUIET_DIR, QUIET_TAG).
- `enctest1926.py`: launcher of the device test `test_audio_encode_as_the_pipeline_builds_it` with a stop of its own (timer thread, `_thread.interrupt_main()`; pytest-timeout owns SIGALRM). A stop that comes while pytest still imports escaped `pytest.main` (exit 130, no `warmstop-enctest`): now caught (`except KeyboardInterrupt: rc = 2`). Retest: see below.
- `job1926.sh`: args `tree sha build ARMS REQ MESH MODEL BIG TRACE [HB]`; arms `lazy` (key 0), `first` (key 0), `lazyd` and `firstd` (key unset = the new default), `enctest`; `T1926_MARGIN` (default 110) and `T1926_NEED`; an arm starts only with NEED + MARGIN s left and stops itself MARGIN s before the limit.
- `judge.py <rows file> <cell> <pass> <clip sha> <sound sha> <arms sent>`: lines TEST / WARM / CLIP / TRY / QUIET, then `LEFT <arms or ->` and `VERDICT ok|unequal|wrongsplit`.
- `stage.sh`: archives land head 6e3ab229be9b to `$T/t1926/tree-6e3ab229be9b` on yyz2-d30u08 (link-dest t1891's tree), copies the three scripts to `$T/t1926/bin`, writes job.env if missing. Four ssh/rsync calls.
- `chain.sh`: cells `warm` (lazy,lazyd,enctest,first,firstd; up to 14 passes; NEED 120), `pa` (first,lazyd; quiet; margin 70, NEED 100), `pb` (firstd,lazy; quiet). Each pass a broker job through the kit's `send.sh run ... 570`, waits while a `/t1908/` job runs or waits, rows in `rows/<cell>-p<N>.txt`, verdicts in `rows/<cell>-p<N>.judge` and `proof.log`. Stops on a failed job, a verdict other than ok, or arms not proven in the passes.

Decisions: BIG=0 on every arm (it only decides whether the recorder saves tensors to disk), so off and on differ only in the key. Build and cache settings as job 398: `build-91b739f8f40b`, no 10th argument. The proof is two jobs because a warm `first` arm takes 252-335 s: each job holds both start orders and both split states.

Next step, exactly:
1. Retest the launcher in `tmp/enct` (stop at +1 s, stop at +12 s, full run with X_LOOPS=5), then delete `tmp/enct` and the stray `run2.log` in the worktree root.
2. `tt-project/harness/bin/fasth3-build --key 6e3ab229be9b` (expect 91b739f8f40b).
3. `bash tt-project/t1926/stage.sh`; `ttp machines change list yyz2-d30u08 | cut -c1-150 | tail -3`; `ttp occupancy yyz2-d30u08 --step test`; one broker status read.
4. From the worktree root: `ttp detach t1926-chain --idle-ok "waits on the yyz2-d30u08 broker" --step none -- bash tt-project/t1926/chain.sh`; `ttp note` the launch; hand off `waiting` with the printed `retry_when` (standard wake).
5. Next wake: read `tt-project/t1926/proof.log` and `rows/`; then the land commit's message, the tell-first note, the review, checks and the push (NOTES above).

## Chain launched, review done (18:56 PST 12-14, run 7576, after compaction 8)

- Staged: `tt-project/t1926/stage.sh` ran (rc 0). Box folder `/mnt/raid/smarton/fasth3-d30u08/t1926`
  (tree-6e3ab229be9b, bin/, job.env with build-91b739f8f40b). Ledger entry #10718 on yyz2-d30u08
  (undo: remove that folder; expires in 6 d).
- Chain: `ttp detach t1926-chain --idle-ok "waits on the yyz2-d30u08 broker" --step none -- bash tt-project/t1926/chain.sh`,
  launched 18:49 PST, pid 3662451. Log `state/runs/7576/t1926-chain.log`, rc `state/runs/7576/t1926-chain.rc`.
  First pass `warm-p1` = broker job 443 (queued behind task 1925's job 440).
  Wait check: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7576/t1926-chain.rc`
- Results to read: `tt-project/t1926/proof.log` (one line a pass and its verdict), `rows/<cell>-p<N>.txt`
  (job rows), `rows/<cell>-p<N>.judge` (TEST / WARM / CLIP / TRY / QUIET, LEFT, VERDICT), `rows/<cell>.ok`
  (cell proven), `send.log`. Cells: `warm` (up to 14 passes, not quiet), `pa` = first,lazyd and
  `pb` = firstd,lazy (quiet, up to 3 passes each). The chain stops on a failed job, on a verdict other
  than ok (unequal, wrongsplit, testnotpassed), on 40 refusals (75) by send.sh, or passes used up.
  A stop for 75 or passes: relaunch the same detach line (it resumes from `rows/`). A hung or failed
  job: send no second one; quote the log's last 20 lines and first error line.
- Launcher `enctest1926.py` fixed and retested (stop at +1 s outside a test: rc 0 with done + warmstop
  files; stop in the test: rc 0, fixture closed once; full run: rc 0, `1 passed`). `judge.py` now says
  `testnotpassed` when the device test ran to its end without `1 passed` (a skip too).
- Independent review of land head 6e3ab229be9b (opus, fresh context; spec + message + diff):
  **Ship, no block finding.** Record: `state/runs/7576/ponytail.json`. Notes: (1) the edited device
  test has not run yet (the chain's enctest arm); (2) no host test covers `__init__` reading the key
  (the proof's key-0 arms do, on a device); (3) after `adopt` the split encoder's ping-pong buffers
  stay in `audio_ccl_manager` (bounded, in the commit message); (4) `audio_t_shard` is now a read-only
  property: outside code that assigns it would raise AttributeError -> say it in the note to the
  serving project. A later run's push needs a ponytail.json in ITS run folder naming the pushed head:
  if the head is still 6e3ab229be9b, copy this record's content (same head); after a rebase, review again.
- Decision: do not amend 6e3ab229be9b's message with device rows (review, proof and checks then name
  one sha); the rows go into the notes to the serving project and ltx-rt-mac.

### Exact next step (next wake)
1. Read the chain: rc file, `proof.log`, `rows/*.judge`. Note the rows with `ttp note`.
2. `git fetch origin ltx-rt`: if it moved (task 1925), rebase `tmp/land`, host tests, restage, one job
   on the exact head, review again.
3. Tell-first note to ltx-rt-mac (`ttp note --reply 81eb5034863063a5`), under 860 bytes, `[Authored by AI]`.
4. In `tmp/land`: `ttp checks --target origin/ltx-rt`, `ttp push --detach`; then `landed:` note, rows to
   the serving project (`--reply 94150c248a888034`) and ltx-rt-mac (`--reply aeee52ee9f426306`).
5. Remove `tmp/base` worktree; final hand-off with `no_push` on this notes branch.

## Run 7583 (task #1926): the 19:10 update, the landing head, the chain (written 19:40 PST 12-14, after compaction 3)

Woken by the spec's second `## Update` (19:10 PST): ltx-rt-mac's note 72d013482ae29cd5 names a source gap (warm voice W
with split 0, change the key to 1, ask W again: the property says on, the kept rows are of split off).

- Found: head 6e3ab229be9b already closes it. The pipeline reads `MINIMAX_H3_AUDIO_T_SHARD` once in `__init__`
  (pipeline line 1093); the `audio_t_shard` property (2643-2650) never reads the environment. The kept-rows key also
  holds the pad policy (`references.py:333`; base True, Flash False), so base and Flash never share rows.
- Fix: no source line changed. One repeated-voice regression on CPU, commit c17e9ede81bb18ec97d2691628d8160468bdf4a9 on
  the land branch (27 added lines in `test_transformer_switch_minimax_h3.py`,
  `test_voice_repeated_after_the_split_key_changed_reads_kept_rows_of_the_split_in_force`).
  Passes on c17e9ede81bb; fails on base 5b8e5dee0004 (`AttributeError: ... no attribute 'audio_t_shard'`) and when the
  property reads the key live (`assert (not True)`). Host files: 366 passed, 104 skipped, 99 s.
- LANDING HEAD = c17e9ede81bb (6e3ab229be9b + c17e9ede81bb over origin/ltx-rt 5b8e5dee0004; 177 added, 35 deleted).
  Independent review (opus) of that exact head: pass, `state/runs/7583/ponytail.json`.
- Staged on the box as `tree-c17e9ede81bb` (`stage.sh`, `C=c17e9ede81bb`).

Finding on the `first` start order (key 0 = today's ltx-rt on 4x8, so not caused by the change): it compiles about 440
kernel sources again in EVERY pass and takes 400-410 s. Pass 1 stopped itself (1982/2197 hits, 149 s); pass 2
4517/4976 hits, 459 compiled, 400 s; pass 3 4534/4976 hits, 442 compiled, 409 s. New hash folders in the cache: 185,
15, 0, 0: the same kernels are built again, no new hashes. Lazy arms: 2306/2306 and 2309/2309 hits, 104-105 s.
The cause is not found and is outside this task (follow-up: one first-order pass with `TT_METAL_LOG_KERNEL_COMPILE=1`).

So a first-order arm never "compiles nothing" and no second arm fits beside it in a 600 s job. Chain as of now
(`chain.sh`, `judge.py` with `T1926_ANYCOMP=first,firstd`):
- cell `warm`: `first` (warm-p4 = broker job 450, tree c17e9ede81bb), then `firstd` alone (pass 5, margin 80). Each a
  job of its own that ends by itself. This goes against the spec's letter ("Do not run the `first` order as a job of
  its own") and follows "sized to end by itself" and "never ends by the broker's limit".
- cell `pl`: `lazy,lazyd` in one quiet job (`BROKER_BOX_QUIET=1`): hashes, `t_factor` 1 and 8, encode seconds off
  against on.
Driver: `ttp detach t1926-chain3` (launched 19:36 PST), rc file `state/runs/7583/t1926-chain3.rc`. `t1926-chain2` was
stopped by me at about 19:33 PST (no broker job ended).

Evidence so far (tree 6e3ab229be9b, same non-test source): lazy and lazyd EQUAL to cb3e5994dbb07653 / 6de36759eb4e705f
with 0 compiles; `first` EQUAL twice (`t_factor [1]`); enctest passed; encode seconds, not quiet: off about 0.69 s, on
about 0.135 s.

Next, in order: (1) `ROWS preset gap:` note; (2) reply to ltx-rt-mac `ttp note --reply 72d013482ae29cd5` (the
tell-first note) before any push; (3) when the chain says "chain done": read `proof.log`, `rows/warm-p4.judge`,
`rows/warm-p5.judge`, `rows/pl-p*.judge`; (4) `git fetch origin ltx-rt`: if it moved, rebase the land branch, host
tests, restage, one job on the exact head, review again; (5) in `tmp/land`: `ttp checks --target origin/ltx-rt`,
`ttp push --detach`; (6) `landed:` note, rows to the serving project (`--reply 94150c248a888034`) and to ltx-rt-mac
(`--reply aeee52ee9f426306`); (7) remove `tmp/base`.

## Run 7583, hand-off state (written 19:42 PST 12-14)

- Notes sent: `ROWS preset gap:` (stored 877 bytes); reply and tell-first note to ltx-rt-mac
  (`--reply 72d013482ae29cd5`, filed as 137ca1c0ab6c2567, stored 895 characters). No second tell-first note is needed
  unless the head changes.
- Broker job 450 (warm-p4: `first`, key 0, tree c17e9ede81bb) was `running` at 19:40 PST (log name
  `2026-12-15_032926_450.log`, sent 19:29 PST). Driver `t1926-chain3` waits on it; then pass 5 `firstd`, then cell `pl`.
- `ttp checks --target origin/ltx-rt --detach` started 19:40 PST on c17e9ede81bb from `tmp/land` (pid 3831879): result
  with `ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/7583`, output in that folder's
  `checks.out`, exit code in `checks.rc`.
- `ttp slop --diff origin/ltx-rt..HEAD` on c17e9ede81bb: `models: magic +2 (longest function now 3728 lines)` (the same
  finding as on 6e3ab229be9b; the preset change adds two literals in the pipeline's long function, no new function).
- origin/ltx-rt at 19:40 PST: 5b8e5dee0004 (unchanged). 177 added, 35 deleted against it.

Exact next step for the next run: `tail -20 tt-project/t1926/proof.log`; the chain's last line is
"chain done: warm (first and firstd on the landing head) and pl proven" when all passed. Then read
`rows/warm-p4.judge`, `rows/warm-p5.judge`, `rows/pl-p1.judge` (clips EQUAL on all four arms, `t_factor` 1 with key 0
and 8 by default, `QUIET ... clean: yes` in pl, encode seconds off against on from pl), `ttp checks --result` of run
7583, `git fetch origin ltx-rt`, then `ttp push --detach` in `tmp/land` and the notes of the spec's step 4.
If the chain stopped: its last lines in `proof.log` say why; a failed job: its last 20 log lines and first error line;
after a hang send no second job.
- 19:42 PST: `ttp checks --target origin/ltx-rt` passed on c17e9ede81bb (4 checks; the 4 added tests rerun 5 times
  each; `state/runs/7583/checks.log`). Run it again only if the head changes.
- 19:42 PST: broker job 450's log says it waited in the queue and has had no output since about 19:36 PST (its start);
  the broker keeps it alive on storage IO. Expected end about 19:44 PST.
- result.json of run 7583 written: `waiting` on `ttp detach --check .../runs/7583/t1926-chain3.rc`.

## Run 7588 (task #1926): the proof read, the push refused twice (written 20:27 PST 12-14, after compaction 2)

- Proof on tree c17e9ede81bb (the landing head), all jobs exit 0 and ended by themselves, all four arms EQUAL to
  frames cb3e5994dbb07653 / sound 6de36759eb4e705f:
  - warm-p4, broker job 450 (391 s): `first`, key 0: t_factor [1], 442 kernels compiled, encode median 0.681 s (not quiet).
  - warm-p5, job 452 (386 s): `firstd`, key unset: t_factor [8], 442 compiled, encode median 0.143 s (not quiet).
  - pl-p1, job 454 (194 s, quiet, `clean: yes`, 20:02:58-20:06:10 PST): `lazy` key 0 t_factor [1], 42 compiled, encode
    median 0.672 s; `lazyd` key unset t_factor [8], 0 compiled, encode median 0.109 s. The seconds row: 0.672 s off
    against 0.109 s on.
  - pl-p2, job 456 (142 s) and pl-p3, job 457 (154 s): `lazy` again, 42 then 0 compiled, encode 0.671 s, clean yes.
  - `proof.log` ends "chain done: warm (first and firstd on the landing head) and pl proven".
- Box at 20:24 PST: job 457 completed exit 0; the queue holds only the serving project's own guard job (458); the two
  CPU renders quiet.sh paused run again. Nothing reset.
- origin/ltx-rt at 20:25 PST: 5b8e5dee0004 (unchanged). Land branch clean at c17e9ede81bb.
- 20:23 PST: `ttp push --detach` in `tmp/land` refused: "task #1926's spec does not ask it to land on origin/ltx-rt".
  `ttp push --land --detach` refused: "`--land` needs a passed review of this exact commit (c17e9ede81) ... Commit,
  run `ttp checks` and hand off; the review lands the change".
  Why: the push tool reads a landing step only from a spec line like "Land on ltx-rt with `ttp push`." (task #1891's
  spec had it) or a line that starts with `ttp push`; step (4) of this spec ("(4) `ttp checks ...`, `ttp push --detach`
  from tmp/land2") matches neither. `--land` wants the daemon's own review marker on exactly this commit; my opus
  ponytail lane (run 7583's `ponytail.json`, pass) does not count for it.
- 20:27 PST: notes sent: `ROWS preset proof:` (779 bytes) and `missing-entry: the spec of task #1926 | Land on ltx-rt
  with `ttp push`. | order #5857` (568 bytes). The second asks the coordinator for the spec line.

Exact next step: once the spec has the landing line (`ttp task FastH3 show 1926 | grep -n "Land on ltx-rt"`, or an
"Update for your task"): `git -C tmp/land fetch origin ltx-rt`; if origin/ltx-rt is still 5b8e5dee0004, `ttp push
--detach` in `tmp/land` and hand off `waiting` on the printed probe. If the tip moved: rebase the land branch, host
tests, restage the tree, one job on the exact head (chain kit), the opus ponytail lane and `ttp checks --target
origin/ltx-rt` again, a new tell-first note to ltx-rt-mac, then the push. After the landing: `ttp note "landed: <sha>
<one line>"`, the rows to the serving project (`ttp note --reply 94150c248a888034`) and to ltx-rt-mac (`ttp note
--reply aeee52ee9f426306`), each under 900 characters, ending `[Authored by AI]`.
- 20:29 PST: result.json of run 7588 written: `waiting`, probe = the spec has "Land on ltx-rt with" (or ltx-rt moved
  off 5b8e5dee0004). Drafts of the two after-landing notes: `tt-project/t1926/drafts/` (826 and 801 bytes, links to
  6e3ab229be9b and c17e9ede81bb: correct them if a rebase changes the commits). The hand-off script:
  `tmp/handoff/mk_waiting.py` (not tracked). No `upstream:` follow-up filed yet for the spec form the push tool does
  not read: put it in the final hand-off.

## Run 7591 (task #1926): the landing line arrived, the push started (written 20:36 PST 12-14)

- Woken by the probe at 20:33 PST: the coordinator's update of 20:34 PST carries the line
  "Land on ltx-rt with `ttp push`." and the steps (tell-first note, push, after-landing notes,
  the 442-kernel rebuild as a follow-up only).
- Tell-first note to ltx-rt-mac sent 20:36 PST (`--reply 72d013482ae29cd5`, filed as a2d073ef5e923d63).
  Stored 1180 characters: my text was 835 bytes, the harness appended the live record of the task the
  text named ("task #1926"). Over the 900 limit as stored: my miss. The after-landing drafts name no
  task number, so they get no such suffix.
- origin/ltx-rt still 5b8e5dee0004 at 20:35 PST; land head c17e9ede81bb unchanged.
- `ttp push --detach` in tmp/land started 20:35 PST (pid 54796):
  marker /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1926-20261215-043558-53773.json
  log    /home/smarton/fasth3/tt-metal/tt-project/state/pushes/t1926-20261215-043558-53773.log
  probe  /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp push --result <marker>
- Exact next step: run the probe. "pushed <sha>": check the two landed shas against 6e3ab229be9b and
  c17e9ede81bb (if the push rebased them, the proof is not on the exact head: one proof job on the new
  head through the broker, then say so). Then `ttp note "landed: <sha> <one line>"`, the two drafts in
  tt-project/t1926/drafts/ (`--reply 94150c248a888034` to serving, `--reply aeee52ee9f426306` to
  ltx-rt-mac), a `ROWS preset landed:` note with the time, `git worktree remove --force tmp/base`,
  the final hand-off `done` with `no_push` and the first-order kernel rebuild follow-up.
  "not pushed": exit 3 rebase conflict (task 1925 landed first): resolve, host tests, one job on the new
  head, review and checks again; exit 4: hand off failed with the output; killed: rerun once.

## Run 7592 (task #1926): landed

- The push ended 20:37 PST 12-14: `ttp push: pushed c17e9ede81bb18ec97d2691628d8160468bdf4a9 to origin/ltx-rt`.
  origin/ltx-rt after a fetch: c17e9ede81bb over 6e3ab229be9b over 5b8e5dee0004. Not rebased, so the
  proof of 20:26 PST is on the exact landed head. No further device job.
- Notes sent (20:40 PST): `landed:` note; serving 366299b34186e0e4 (reply to 94150c248a888034, stored
  858 characters); ltx-rt-mac 6002b6bd8ba126bf (reply to aeee52ee9f426306, stored 833 characters, waits
  for the Mac's daemon); `ROWS preset landed:` note.
- tmp/base and tmp/land worktrees removed (the land branch stays).
- Open, follow-up only (no work here): start order `first` compiles 442 kernels at every start
  (jobs 450 and 452 on c17e9ede81bb: 391 s split off, 386 s split on; lazy order 42 then 0).
- Nothing left in this task but the hand-off (done, no_push: the code is on ltx-rt by my own push).
