# t1702: ErosMax first + last after a references job: the 2 denoise-stage programs (read only)

Run 6591, 2026-12-10. Served tree 54bc1bd94258; log read: om-f3-gbh02
`/var/log/tt-device-broker/2026-12-10_124720_739.log` (key lines saved in the run folder 6591:
log-keylines.txt, log-job5205.txt). Line numbers below are of 54bc1bd94258.

## Done
- Ack note 7482f77a7b7876d4 (reply to 1be1bd13e2d528f9).
- Log read. Jobs (UTC): 5205 12:59 first+last on r1 (cold rungs, denoising misses 44), 5206 13:34
  references on r1-r2v (0), 5207 13:35:22 first+last on r1 (denoising 2), 5208/5209 start picture (0).
- No op names anywhere in the log: the 2 programs cannot be named from it.

## Findings
- The count = growth of `mesh_device.num_program_cache_entries()` over the "denoising" block
  (pipeline_minimax_h3.py `_track_cache_misses` 1538-1546; block 3270-3351: small pass, learned
  upscale, refine pass). New program entries, not kernel compiles (serving's idle warm lines show
  `kernel_misses=0/0/0` beside `programs_new=17/17/17`).
- Most of the "about 1 s" is not the 2 programs: first+last packs bigger buckets than a start picture
  (36864 vs 34816: 750 vs 709 ms/step x 8; 77824 vs 75776: 1986 vs 1918 ms/step x 3) and encodes 2288
  instead of 256 presentation tokens. First-step excess in job 5207 is about 0.05-0.1 s (small pass)
  and about 0 (full pass). So the 2 programs cost about 0.1 s or less (from log lines).
- No trace captured again in 5207 (first steps are a steady step long; 5205 shows 2.7 s first steps).
  Traces are held per transformer object (pipeline `_rung_captured` 4022-4027; transformer
  `release_traces` 1004-1010). Upscaler pass ruled out (0.305 s vs 0.292 s).
- Ruled out from code: prompt refine rows (t2va cap 3008+2112=5120 < PROMPT_REFINE_RUNG 8192,
  transformer 53-63, policy 647/654); source-table slice_write keys (fixed caps, pipeline 475-490).
- Leading candidate (not proven): 5207 is the first warm (traced) run of the first+last request at
  rungs 36864 and 77824. 5205 ran them cold (untraced); serving's idle `h3_switch_warm` never ran
  `t2va+fl2v frames=243 1344x768`. Traced, `StateTensor.update` on an existing buffer is
  `ttnn.copy(value, self._data)` (models/tt_dit/utils/tracing.py), a device op keyed by shape; untraced
  it only rebinds. The per-rung state rebuild (pipeline 4888-4973) after `_prepare_transformer`
  cleared every `shape_key` (2157-2164) copies into rung-shaped buffers: one new copy program per rung
  would give 2.
- The switch line (`retraced=1`), `h3_switch_warm`, `h3_task_free` are serving-worker code, not in ltx-rt.

## Next step
Step 3 (miss-naming log change or existing ttnn setting), step 4 (lane boxes holding r1 and r1-r2v
weights; fix or no fix), step 5 (`ttp note --reply 1be1bd13e2d528f9`, under 1200 chars), result.json.
