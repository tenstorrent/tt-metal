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

## Added after the 4th compaction (run 6591, about 08:45 EST 2026-12-10)

Corrections and new findings (code at 54bc1bd94258):
- A cold rung runs every step untraced and captures nothing (models/tt_dit/utils/tracing.py: `if not traced:` in
  `Tracer.__call__` just calls the function; pipeline `_denoise`: `traced = self.trace_denoise and warm`).
  So job 5205 (12:59 UTC) captured no trace. The traces job 5207 replayed at rungs 36864 and 77824 came from
  serving's idle warm gens of another shape that packs into the same rungs (243 frames at 768x1344 has the
  same token count as 1344x768).
- Job 5207 is the first traced run of first + last at 243 frames 1344x768 on r1: the idle warm ran
  `t2va+fl2v` at 1344x768 at 124, 362, 158, 192, 107, 328, 226, 175 frames, never at 243.
- Traced, `StateTensor.update` on a bound buffer is `ttnn.copy` (tracing.py `update`), and the tracer refreshes
  a moved input with `ttnn.copy` (`_update_input`); untraced both only rebind. A `ttnn.copy` of a tensor spec
  not copied before is a new program entry. Traced-only per-rung state in the transformer prologue:
  `_timestep_idx_state[pad_to]` (transformer_minimax_h3.py about 674-678), `_temb_state`, `_eye_states[rows]`.
- Ruled out: `_tt_cond_video`, `_tt_video`, `_tt_audio`, LCM `held` (all padded to fixed arena caps), prompt
  refine rows, source-table writes, the upscaler pass, a trace captured again (first steps 0.8 s and 2.0 s).
- Leading candidate, not proven: 2 `ttnn.copy` programs, one per pass, first built when this request first ran
  traced after the task switch. Which tensor: unknown from log and code.
- Naming them: the log has no op names. Existing means: `mesh_device.set_program_cache_misses_allowed(False)`
  (ttnn/core/distributed/distributed_nanobind.cpp:414-415) makes the first miss throw with the op name
  (ttnn/api/ttnn/device_operation.hpp:567-569); `program_cache_key_hashes` (nanobind 547-549) lists key hashes,
  no names; the `Launching Device Operation` debug lines exist only in a Debug clang build
  (device_operation.hpp:165-181).
- Tip of origin/ltx-rt d9649bb06011: 1 commit ahead; adds `self._sdpa_step_fidelity` to the trace key
  (flash only) and a `_before_denoise` hook; nothing else in the lines that matter.
- Lanes (tt-project/harness/bin/fasth3-lanes.txt): yyz2-d30u08, yyz2-c21u08, yyz2-d26u08, f201, om-f3-gbh02, f202.

Next step: one bounded `ls` per lane folder for the r1 / r1-r2v weights, send the reply note
(`ttp note --reply 1be1bd13e2d528f9`), re-grep cites, write result.json.

## End of run 6591 (about 09:05 EST 2026-12-10)

- Lanes read (one bounded `ls` per lane folder's `models`): no lane holds an ErosMax transformer.
  yyz2-d30u08: erosmax (only upscaler.safetensors), flash, lightx2v-h3-turbo, minimax-h3; yyz2-c21u08 and
  yyz2-d26u08 (no READY file): flash, lightx2v-h3-turbo, minimax-h3; f201: the same plus upscaler;
  om-f3-gbh02 lane and f202: flash, minimax-h3. The project host holds our ErosMax files and device caches
  (`~/models/10eros-max`, `~/fasth3/data/t*/dit_cache/minimax-h3/comfy_pruned_v1t_*`) and reference (ic) files
  in `~/models`. Which files serving's tags r1 and r1-r2v name is not in our records (serving's files are
  under /mnt/q1/srv/models on om-f3-gbh02; not listed by this task): asked sulphur.
- Cite corrections: `_track_cache_misses` is pipeline_minimax_h3.py 1539-1546; the debug op log is
  device_operation.hpp 166-181; the forbidden-miss throw is 567-569.
- Other existing means to name a miss: ttnn per-op hooks (ttnn/ttnn/decorators.py 305 and 362,
  `register_pre_operation_hook` / `register_post_operation_hook`), only with fast runtime mode off.
- Reply note to sulphur: 2e2ac76c3dd36e96 (1234 characters: 34 over the spec's 1200; ack note 7482f77a7b7876d4).
- Hand-off written to the run folder's result.json. Nothing left for this task.
