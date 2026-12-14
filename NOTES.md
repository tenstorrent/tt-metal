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
  i.e. NO warmup(); only h3_audio_built (9 lengths, build only), h3_image_encoders_built, h3_decode_warm (canvases=6), then 9 audio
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
