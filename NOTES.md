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
