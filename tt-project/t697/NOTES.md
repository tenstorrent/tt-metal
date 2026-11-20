# t697: 10Eros H3 as sulphur serves it: profiler baseline and candidates (user #796, phase 1)

Times are PST. Measurements and notes only; no code lands (`no_push`).

## State and next step

- Worktree `tt-project/worktrees/t697` at e0812fb0b0d5977975f8fc0edac05c6532b36551 (sulphur's serving commit on blx04).
- Build done 20:06 PST 11-19, rc 0, `ENABLE_TRACY:BOOL=ON`. Command: `ionice -c3 ./build_metal.sh --enable-ccache`
  with `CCACHE_BASEDIR=<tt-project>/worktrees` (`t697/build697.sh`, started with `ttp detach build697 --cores 32`).
  The tree has the streaming profiler (`tt_metal/tools/profiler/STREAMING_PROFILER*.md`).
- Device box: blx06 through its broker (blx04 serves users: occupancy exit 75 at 19:46 PST 11-19; coordinator noted).
  Sulphur's coordinator (note 8cc1199f21149232): go ahead on blx06 now; user jobs and sulphur's H3 legs come first.
- blx06 had nothing of ours. `stage697.sh` copies the built tree, `python_env` and this folder to the same absolute
  paths on g14blx06; data in `/home/smarton/fasth3/data/t697` there (change ledger entry on blx06).
- Device jobs: `chain697.sh` (launched with `ttp detach chain697 --idle-ok ...`), one broker job at a time, each
  `run697.sh <job>` submitted by `blx06-submit.sh` (occupancy, box health, lint, `ttp lock blx06-device`,
  `run-bg --preemptable -t 1400`; the job ends itself by 1180 s). Order: smoke, cold (up to 3), base, prof (up to 3),
  base8k, base2, names (up to 2). State `chain697.state`, log `chain697.log`, one line per job in `chain697.results`,
  `smoke.done` once the smoke job ended, `chain697.done` (exit code) at the end.
- Results come back to blx04 under `/home/smarton/fasth3/data/t697/out_<job>/` (tracy files and files over 400 MB
  stay on blx06 in the same path).
- Next: when `chain697.done` exists: analysis (per-stage times from `gen_*.json`, `ops.csv` grouped by the op-id
  ranges in `gen_seed0.json`, names from the Tracy capture of the names job with `tracy-csvexport -m`), candidates,
  reply to sulphur note 8cc1199f21149232, and the full-model addition to the skill report (see the 21:05 section).

## Run 2721, 21:05 PST 11-19: smoke done, skill report sent

- smoke = blx06 broker job 647: completed, exit 0, 32 chips after. It got the 4x8 mesh (test id `[blackhole-4x8]`,
  32 devices in the ops CSV), so no note to sulphur was needed. All three arms passed (plain 185.6 s with the
  kernel compiles, CSV 170.4 s, Tracy 165.3 s). Results: `/home/smarton/fasth3/data/t697/out_smoke/`
  (`smoke_summary.txt`; `smoke.tracy` stays on blx06).
- Skill report, part 1: `t697/SKILL_REPORT.md`. Sent with `ttp notify --severity normal` (delivered when run 2721
  ends) and to ttproject (note 936cbcbc1b95ce99). `ttp obligation progress o80` recorded.
- Op-name join, checked on all 320 smoke rows: the last number of a `TT_DNN_DEVICE_OP` message is
  (GLOBAL CALL COUNT << 10) + DEVICE ID. Message fields: op name, program hash, device id, cache hit, that id.
- `references/op-report.md` and `references/csv-format.md` do exist on the skill branch (the first run did not fetch
  them); neither mentions the streaming profiler.
- blx06 queue at 20:57 PST: sulphur yield_guard and tray-test jobs 653-659 ahead of cold (job 660). Each of our jobs
  queues at the tail (smoke: 29 min from submit to end), so the chain likely ends 00:00-02:00 PST 11-20.
- `prog697.sh` (detached as 2721/prog697, idle by design) sends one `ttp obligation progress o80` and one `ttp note`
  per new line of `chain697.results`; it ends with the chain. State: `prog697.seen`.
- Left for the wake after `chain697.done`: cells baseline-e2e, profile, candidates; then add to the skill report
  whether the profiler ran on the full 10Eros pipeline and its overhead (notify + `ttp note --to ttproject`), reply
  to sulphur note 8cc1199f21149232 with the candidates, `ttp obligation receipt o80` is not due (phase 1 only:
  `ttp obligation progress`), result.json with one follow-up per candidate.

## Hand-off 20:25 PST 11-19 (run 2715 ended on budget; a continuation picks up here)

- Running: `chain697` (detached; exit code will be in `tt-project/state/runs/2715/chain697.rc` and
  `t697/chain697.done`). Launched 20:23 PST. smoke = blx06 broker job 647, queued behind sulphur's yield_guard jobs
  642-646. Later job ids appear in `t697/chain697.state`, `chain697.log` and `chain697.results`.
  Never stop or cancel it. If it died (reboot), relaunch the same command: it adopts recorded jobs.
  `ttp detach chain697 --idle-ok "waits on the blx06 broker" -- bash /home/smarton/fasth3/tt-metal/tt-project/t697/chain697.sh`
- Pre-checks at 20:22 PST: `ttp occupancy blx06 --step test` rc 0, `fasth3-box-health blx06` rc 0 (broker up, device
  not held), lock `blx06-device` free, lint rc 0 (one warning: caches cold, the cold job fills them), driver collects
  on blx06 (2 tests), 32 chips in /dev/tenstorrent. Change ledger entry #5507 on blx06 (staged files).
- `device-lint.sh` does not carry `LINT_CAP` to a remote host (it refused `--timeout 1400` on g14blx06);
  `blx06-submit.sh` runs the same `lint.sh --device` over ssh with `LINT_CAP=1400`. Upstream follow-up filed in the
  hand-off.
- Cells done: serving-config, build. Staging and job submission done. Cells left, in order:
  1. skill-report: as soon as `t697/smoke.done` exists, read `/home/smarton/fasth3/data/t697/out_smoke/smoke_summary.txt`
     and the tails of `smoke_plain.log`, `smoke_csv.log`, `smoke_tracy.log` there; check the job got the 4x8 mesh (if the
     mesh open was refused, `ttp note --to sulphur "... [authored by AI]"`); write the report (list below plus the
     device results) and send it at once: `ttp notify --severity normal "<report>"` and
     `ttp note --to ttproject "<report> [authored by AI]"`; same text in result.json.
  2. baseline-e2e: `out_base/gen_seed{0,1,2}.json` (and `out_base2`): wall, sections (encoder, denoising, vae, audio),
     per-step times, `other_s`; compare with the served table below; broker job ids from `chain697.results`.
  3. profile: `out_prof/gen_seed0.json` against `out_base/gen_seed0.json` (overhead; same box, same hour);
     `out_prof/ops.csv` grouped by the op-id ranges in `gen_seed0.json` (sections and steps); names from the names job:
     on blx06 (CPU only, over ssh, not a device job) `<tree>/build/tools/profiler/bin/tracy-csvexport -m -s ";"
     /home/smarton/fasth3/data/t697/out_names/names.tracy` and `-u -t TT_` for host time per op; join on the op id
     (check whether GLOBAL CALL COUNT is the base program id or the per-device encoded one: `EncodePerDeviceProgramID`).
     Top 15 ops by total device time; per-step device-busy against step wall (host and dispatch gap).
  4. candidates: 3-8, ranked by steady per-clip time, ponytail lens; base8k against base and base2 is the fabric
     packet A/B (config only, sulphur's mesh open); earlier ledger in this file's hand-off summary and
     `tt-project/t412/PLAN.md`, `t407/PLAN.md`. Send them to sulphur: `ttp note --reply 8cc1199f21149232 "... [authored by AI]"`.
  5. `ttp obligation progress o80` every 2 h, `ttp obligation receipt o80` when the deliverable is checked.

## Skill report so far (before any device run)

- `ls` detection command in SKILL.md ("Which one this checkout has"): worked as written at e0812fb0b0d.
- "A Tracy-enabled build": the skill gives no build command. `./build_metal.sh --enable-ccache` is Tracy-enabled by
  default here (`ENABLE_TRACY:BOOL=ON` in CMakeCache.txt).
- `./build/tools/profiler/bin/tracy-capture -o run.tracy` (capture.md): the binary is at that path in this build;
  the smoke job runs it with `-f -p <port>` and `TRACY_PORT=<port>` in the app (needed headless; not in the skill).
- Missing or wrong in the skill (to confirm against the smoke job):
  the streaming CSVs carry no op names and the skill does not say how to map GLOBAL CALL COUNT to an op
  (`TTNN_OP_PROFILER=1` + a Tracy capture + `tracy-csvexport -m`; `python -m tracy` has no streaming mode and sets
  `TT_METAL_DEVICE_PROFILER` itself, which is a TT_FATAL beside the streaming switch); no column description for the
  streaming ops and zone CSVs; CSVs are written at capture end or process exit (not stated); `_SYNC_EVENTS` and
  `_SYNC_CHECK` not listed; no word that profiled kernels recompile (cold first run; use a separate kernel cache);
  the eth-core requirement's failure mode (TT_FATAL at bring-up) not stated; no warning about zone CSV volume on a
  multi-chip model; STREAMING_PROFILER.md is only a Tracy GUI primer, usage is in STREAMING_PROFILER_DETAILED.md §1;
  examples use `./your_program`; `references/op-report.md` and `references/csv-format.md` were not in the copy under
  test (`t697/skill/`); no headless recipe for `_TRACY=1`.

## Jobs (what each measures)

| Job | Profiler | What |
|---|---|---|
| smoke | streaming | the tt-profiler skill's commands on 5 matmul+add ops, served mesh: switch alone; + ops and zone CSV; + Tracy with `tracy-capture` and `TTNN_OP_PROFILER=1` |
| cold | off | fills our own weight cache and kernel cache; one warm gen |
| base, base2 | off | one warm gen (seed 100), then seeds 0, 1, 2; per-stage times; A-B-A around base8k |
| base8k | off | the same with 8192-byte fabric packets (`T697_ROUTER=8k`) |
| prof | streaming + ops CSV | one warm gen, then seed 0; no zone CSV (see below) |
| names | streaming + ops CSV + host op records to a Tracy capture | names for each GLOBAL CALL COUNT; not a timing run |

Every job: 4x8 ring mesh opened as sulphur's worker does (`ring_params`, `l1_small_size` 32768, 640 MiB trace region),
`create_pipeline(task="t2va", vae_output_type="yuv420", warmup=False)`, dense ladder, 243 frames 1344x768, 5-point grid,
served env (`MINIMAX_H3_DYNAMIC_LENGTH=0 H3_TRANSFORMER_LAYOUT=comfy_pruned LTX_TRACED=1 TT_DIT_HOST_WEIGHT_CACHE=1
TT_METAL_KERNEL_PREWARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=180 TT_METAL_TDP_LIMIT_WATTS=160`). Both boxes read
160 W on all 32 chips at 20:02 PST. The job prints the hwmon power limits before and after.

Facts found while preparing:
- Sulphur's mesh open passes no fabric router config, so fabric packets are the default 4352 bytes; the tree's own
  H3 4x8 test row uses `create_fabric_router_config()` = 8192 bytes (`models/tt_dit/utils/test.py`). base8k tests it.
- AdaLN tables are active in serving (worker log: "resident_adaln" cache dir, 0 "adaLN tables not allocated" lines).
- The streaming ops and zone CSVs carry no op names. Names need host op records (`TTNN_OP_PROFILER=1`) captured with
  `tracy-capture` and exported with `tracy-csvexport -m`. `python -m tracy` has no streaming mode.
- Zone CSV on the full model would be hundreds of millions of rows (ops x 32 chips x zones): only the smoke job
  writes one.

## serving-config (sulphur's records, read only; cites are in /home/smarton/sulphur/ltx-server)

| What | Value | Where |
|---|---|---|
| tt-metal branch | `ltx-rt`, detached, in blue/green trees `/home/smarton/tt-metal-ltx-rt`, `-b`, `-x` | `deploy/runbooks/deploy-tt-metal.sh:33-48,88-89` |
| tt-metal commit | e0812fb0b0d on blx04 (`-b` tree, live worker row) and f202; f101 last recorded 6796f8d2b3e; blx06 trees 6796f8d2b3e and c34ea102ff9 | live broker row job 004; tree heads |
| Boxes | blx04, blx06, f101, f102, f201, f202; always-warm 10Eros floor on f101 and f202 | `ltx_server/fleet.py:43-44,51-69`; `config.py:850-863` |
| Mesh | `bh_4x8sp1tp0_ring`: 32 Blackhole chips, 4x8, ring fabric (`ring_params`: FABRIC_1D_RING, default router config), `l1_small_size` 32768, trace region 640 MiB per slot | `fleet.py:22-23`; `worker.py:598,644-665` |
| DiT checkpoint | `/home/sulphur/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors` (40,265,608,072 bytes), layout `comfy_pruned` | `h3.py:90-92`; `config.py:1431-1433` |
| ref2v twin | `10Eros_Max_h3_TURBO_ref2va_beta2_nogrid.safetensors` | `h3.py:102-104` |
| Text encoder, VAE, audio VAE, tokenizer | `/home/sulphur/models/minimax-h3/{text_encoder (model-000NN-of-00014.safetensors), vae (diffusion_pytorch_model-0000N-of-00003.safetensors), audio_vae (diffusion_pytorch_model.safetensors), tokenizer, processor}` | `config.py:375-381,1380-1381`; `docs/MODEL_BRINGUP.md:460`; directory listing |
| VAE | the H3 video VAE on device, output `yuv420`; no upsampler, no LoRA | `worker.py:727-729` |
| Pipeline build | `MiniMaxH3Pipeline.create_pipeline(mesh_device=submesh, weights_dir=MINIMAX_H3_MODEL_PATH, task=H3_TASK, vae_output_type="yuv420", warmup=False)`, then the audio trace guard, a dense denoise ladder (a rung every 2048 rows), length and shape warm-ups | `worker.py:705-766,785-812` |
| Call | `pipeline(prompt, num_frames, height, width, seed, num_inference_steps=H3_STEPS, **conditioning)`; one clip per call; no guidance argument exists | `h3.py:747-761`; tree `pipeline_minimax_h3.py:2130-2145` |
| Steps | `H3_STEPS=5` (a 5-point grid: 4 transformer forwards) | `h3.py:106-109` |
| Output | 24 fps video, 32 kHz stereo audio, yuv420 mp4 (host x264) | `docs/MODEL_BRINGUP.md:484-499` |
| Sizes | short edge 768, up to 1344x768; 4 to 15 s | same |
| Worker env (live blx04 row, job 004) | `LTX_PIPELINE=h3 H3_TASK=t2va H3_STEPS=5 MINIMAX_H3_DYNAMIC_LENGTH=0 H3_TRANSFORMER_LAYOUT=comfy_pruned LTX_TRACED=1 LTX_QUALITY=high LTX_T2V_PER_TOKEN=0 TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_KERNEL_PREWARM=1 TT_DIT_CACHE_VERIFY=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=180 HF_HUB_OFFLINE=1 LTX_MESH=bh_4x8sp1tp0_ring LTX_LORAS='[]'` | `config.py:1876-1967`; broker row |
| Worker command | `python -m ltx_server.worker --root /home/sulphur --data-dir /home/sulphur/ltx-server/data --mesh bh_4x8sp1tp0_ring --length 10s --seed 10 --weights h3-10eros --resolution 1344x768` | broker row |

The 4x8 denoise is bucketed and not traced (every op is dispatched from the host each step), `LTX_TRACED=1` or not:
the tree's 4x8 preset has `bucket_denoise` on and `trace_denoise` only on the quad (`pipeline_minimax_h3.py:437-464`).

Not readable by me: the ltx-host env file. Asked sulphur (note 12db5212a043d0d7) whether it holds anything
speed-relevant.

## What users ask for (blx04 worker log, broker job 004, 13:43-19:42 PST 11-19, commit e0812fb0b0d)

431 clips: h3-10eros 213, h3-10eros-r2v 18, h3-hyperflow 108, h3-hyperflow-r2v 93. All 1344x768.
10Eros: t2v 10 s (243 frames) 158, fl2v 10 s 53, ref2v 6.6 s 18.

## Served baseline (same log; `python3 -I tt-project/t697/parse_served.py <log> h3-`; median / p90, seconds)

| Request | n | render wall | denoise preamble | first step | steady steps | ms/step | VAE decode | rest | mp4 export (after) |
|---|---|---|---|---|---|---|---|---|---|
| 10Eros t2v 10 s, 5-point | 158 | 12.11 / 12.81 | 0.40 | 2.20 | 6.60 (3) | 2202 | 2.35 / 2.85 | 0.54 | 3.33 / 4.38 |
| 10Eros fl2v 10 s, 5-point | 53 | 14.08 / 16.57 | 0.30 | 2.50 | 7.70 (3) | 2552 | 1.37 / 3.02 | 2.05 | 3.45 / 7.00 |
| 10Eros ref2v 6.6 s, 5-point | 18 | 9.54 / 11.68 | 1.20 | 1.40 | 4.10 (3) | 1359 | 1.19 / 1.55 | 1.67 | 3.67 / 5.56 |

- t2v 10 s: denoise 9.2 s of 12.1 s (76%), VAE decode 2.35 s (19%), rest 0.5 s (text encode, audio decode, host).
- The mp4 export (x264 on the host, sulphur's code, 2.9 s median) runs after the render, beside the next clip's render.
- VAE decode profile lines: device (dispatch) 0.71 s, readback_join 0.42 s of the 2.35 s; the remainder is waiting
  for the device inside the 13 waves.
- Rows: t2v 73659 -> bucket 73728 (9216 per device); fl2v -> 77824.

## Run 2723 (2026-11-19 23:24 PST to 2026-11-20): baseline, A/B, profile attempt

blx06 after its soft reboot (booted 22:34:58 PST 11-19): 32 x 1 GiB hugepages (`Hugetlb 33554432 kB`, 2 MB pool 0).
Every job below ran on that boot except cold 660 (pre-reboot, pre-hugepages). base 675 was cut by the reboot and
resubmitted once as 681. Chips after every job: 32. Job outcomes: `chain697.results`. Table: `python3 -I times697.py`.

```
job tag wall enc denoise step1 steps2-4 vae audio other ops video_sha
cold warm0 253.35 24.68 51.54 44.82 2.21/2.24/2.24 88.83 88.28 0.03 24981 a28d6826e9
base seed0 11.07 0.23 9.33 2.55 2.25/2.25/2.25 1.36 0.08 0.07 12576 4312765727
base seed1 11.17 0.24 9.41 2.61 2.25/2.26/2.26 1.36 0.08 0.08 12576 67bbd58986
base seed2 11.17 0.23 9.43 2.62 2.26/2.26/2.25 1.36 0.07 0.07 12576 af7a75577c
base warm0 36.94 3.92 12.50 5.73 2.24/2.24/2.24 12.60 7.84 0.08 24243 a28d6826e9
base8k seed0 11.01 0.24 9.28 2.51 2.25/2.25/2.25 1.33 0.09 0.07 12576 4312765727
base8k seed1 10.93 0.24 9.25 2.44 2.26/2.26/2.26 1.34 0.07 0.03 12576 67bbd58986
base8k seed2 11.14 0.24 9.40 2.60 2.25/2.26/2.25 1.35 0.08 0.07 12576 af7a75577c
base8k warm0 64.65 15.06 26.24 19.55 2.19/2.23/2.23 14.35 8.92 0.08 24243 a28d6826e9
base2 seed0 10.99 0.27 9.22 2.44 2.25/2.25/2.25 1.35 0.08 0.07 12576 4312765727
base2 seed1 11.23 0.24 9.47 2.64 2.26/2.27/2.26 1.36 0.07 0.08 12576 67bbd58986
base2 seed2 11.01 0.23 9.32 2.51 2.26/2.26/2.25 1.36 0.07 0.03 12576 af7a75577c
base2 warm0 35.47 3.46 12.43 5.70 2.22/2.23/2.24 11.51 7.98 0.08 24243 a28d6826e9
prof seed0 11.16 0.23 9.40 2.62 2.24/2.25/2.25 1.36 0.09 0.08 12576 4312765727
prof warm0 227.46 26.82 62.50 55.74 2.22/2.24/2.25 38.79 99.25 0.10 24243 a28d6826e9
names seed0 11.32 0.39 9.42 2.61 2.26/2.25/2.26 1.37 0.07 0.07 12576 4312765727
names warm0 37.81 3.74 13.39 6.61 2.24/2.25/2.25 11.83 8.76 0.09 24243 a28d6826e9
```

Findings (steady clip = seeds after the warm gen, 10Eros t2v 10 s, 243 frames 1344x768, 4 forwards):
- Steady clip wall 10.93-11.23 s (9 clips, 3 jobs). Denoise 9.2-9.5 s (84%): 4 steps, steady step 2.25 s (4 x 2.25 = 9.0 s,
  81%), step 1 costs 0.2-0.4 s more. VAE 1.33-1.36 s (12%; `readback_join` 0.48 s of it, 0.61 GB read back).
  Encoder 0.23 s, audio 0.08 s. Program cache misses 0 on warm clips. 12576 ops per clip: encoder 1957, step 1 1231,
  steps 2-4 1193 each, VAE 5806, audio 3 (op-id ranges in `gen_*.json`).
- Output is deterministic: seed-0 mp4 sha256 4312765727... in base, base8k, base2, prof and names.
- 8192-byte fabric packets (base8k 689) against the served 4352 (base 681, base2 694), A-B-A on one boot: no difference
  (steady step 2.25 s in all three; wall 10.93-11.14 against 10.99-11.23). Dropped as a candidate.
- Profiler overhead on a steady clip: about 0-1% (prof 11.16 s, names 11.32 s; steps 2.24-2.26 s). First profiled gen
  recompiles kernels (prof warm0 227 s; cache now in `jit_prof`).
- OPEN: ops CSV empty. In prof (683) and names (695) the test PASSED, the last log lines are the clock solver's
  ("link sync precision over 128 of 128 links ..."), then the process never exits and the broker ends the job as hung
  about 5 min later; `ops.csv` is 0 bytes (the file is opened in the consumer's constructor, `ops_csv.cpp:19`; rows are
  written only by `write_csv()` after `Service::detach_receiver`'s `wait_acks`, `service.cpp:183-199`). The 10-op smoke
  (647) wrote its CSV. So the stall is in the profiler teardown before the CSV write: a slow drain or a deadlock.
- `out_names/names.tracy` on g14blx06 (95 MB) has the host op records (names per GLOBAL CALL COUNT; no device zones).

Chain `chain697b` (detached from run 2723, rc file `state/runs/2723/chain697b.rc`): blx06 job 702 = `run697.sh prof2`,
the prof job again with a watch: after PASSED it prints every 30 s the ops.csv size, RSS and the 10 busiest threads
(name, state, CPU ticks), which keeps the broker's no-output timer off and gives the teardown about 1000 s.
Results: `chain697b.results`, `/home/smarton/fasth3/data/t697/out_prof2/` (ops.csv over 400 MB stays on g14blx06).

Next steps (continuation):
1. Read job 702's log (`out_prof2/*.log`, lines "watch +"): ops.csv size at the end; which threads gained ticks
   (`sp-con:ops-csv` busy = slow drain, give it less data: `T697_WARM=0`, or one stage; all asleep = deadlock, report it).
2. With a CSV: device time per op = DEVICE KERNEL DURATION [ns], key (DEVICE ID, GLOBAL CALL COUNT); op names from
   names.tracy (`<tree>/build/tools/profiler/bin/tracy-csvexport -m -s ";"`; last number of a TT_DNN_DEVICE_OP message
   = (GLOBAL CALL COUNT << 10) + DEVICE ID; ids repeat run to run: op counts are identical). Sum per stage with the
   op-id ranges in `out_prof2/gen_*.json`; top 15 ops; compare device time per step with the 2.25 s step wall.
3. Host side without a device job: timestamps of the device-0 TT_DNN_DEVICE_OP messages in names.tracy give wall time
   per op name per stage (time to the next op); `-u -t <zone>` gives LaunchProgramAsync, WriteRuntimeArgsToDevice,
   FDMeshCommandQueue::finish totals inside a step.
4. Candidates (leads, not yet sized with device data or checked against the Tried ledger, GAINS.md, t412/t407 plans):
   the 4 host-dispatched denoise steps (9.0 s, 1193 ops each, not traced on 4x8); step-1 extra 0.2-0.4 s;
   VAE readback_join 0.48 s. Then send the ranked list to sulphur (`ttp note --reply 8cc1199f21149232`).
5. Skill report: part 2 sent in run 2723 (below); add job 702's result.

---
## Run 2725 (00:10-00:25 PST 11-20, light wake): job 702 (prof2) result

Facts only; the analysis is the continuation's (see "Next steps" in the Run 2723 section, steps 2-5; step 1 is answered here).

- blx06 job 702 = `run697.sh prof2` (profiler on, `T697_WARM=1 T697_SEEDS=0`, JIT cache `jit_prof`): broker status
  completed, exit 0, runtime 588.7 s, queue wait 1556.6 s. Submitted 23:32:32 PST 11-19, ran 23:58:29-00:08:16 PST,
  finished 00:08:17 PST 11-20. Chips before 32, after 32; 160 W before and after. Post-job health gate: host-pci 32/32,
  ARC heartbeat healthy on all 32, "device healthy; no reset needed". Same boot as 681/689/694 (22:34:58 PST 11-19,
  32 x 1 GiB hugepages: `/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages` = 32).
- The process exited by itself after PASSED. pytest: "1 passed, 2 warnings in 567.04s"; durations: teardown 473.99 s,
  call 82.00 s, setup 11.01 s. Script: "job prof2 rc=0 after 588 s".
- Clips (profiler on): `warm0` wall 36.43 s (encoder 3.52, denoising 12.73, vae 11.73, audio 8.37; steps 5.96 2.24 2.25
  2.24; 24243 ops); `seed0` wall 11.19 s (encoder 0.25, denoising 9.40, vae 1.37, audio 0.09; steps 2.62 2.25 2.25 2.25;
  12576 ops). Program cache misses 0, JIT cache 1331/1331 hits. Load 31.5 s.
- Teardown timeline (PST): PASSED 00:00:08; 00:00:09.6 the clock solver's lines ("link sync precision over 128 of 128
  links: round scatter 0.867 ns", "parallel link agreement over 64 link pairs: rms 0.908 ns, worst 3.497 ns (chip 12 -
  chip 20)"); no output until 00:07:49.3 `warning | [streaming profiler] consumer "ops-csv" missed 28056912768 bytes of
  frames (service.cpp:367)`; 00:08:02.5 `[streaming profiler] capture: 380414243 frames, 62988.0 MB from 32 device(s);
  FIFO high-water marks 0%`; devices closed 00:08:07-10.
- `ops.csv`: 97,161,968 bytes, 943,232 rows plus header, sha256 3a1ca40065acc830..., at
  `/home/smarton/fasth3/data/t697/out_prof2/ops.csv` on blx04 and g14blx06. 32 devices, 29,151-29,805 rows per device,
  GLOBAL CALL COUNT 1-36819 (= 24243 + 12576, both clips), 27,468-28,134 distinct call counts per device. Not yet
  checked: which call counts are missing and whether the 28 GB of missed frames explains them. Check that before
  using per-op device time.
- Watch lines (17, every 30 s after PASSED): ops.csv 0 bytes from +0 s through +450 s, 97,161,968 bytes at +480 s: the
  file is written in one go at the end. The watch followed the wrong pid (1293917, a bash wrapper: rss 1992 kB,
  "1 bash S 0"), so there is no thread data from this job. `run697.sh` `watch()` line 59 takes the first child of the
  `tee` pipeline's subshell; a later profile job must take the python pid (`pgrep -P` down the tree by its own pid,
  never by name).
- Broker log copy (the raw file under /var/log/tt-device-broker is not readable by us): `out_prof2/broker_job702.log`
  (474 lines, from `tt-device-mcp logs 702 -n 100000`). `say` lines and the watch go to the broker stdout, not `prof2.log`.
- Jobs 683 and 695 (same config, no watch) were ended by the broker as hung about 5 min after PASSED with a 0-byte
  ops.csv; job 702's teardown took 474 s before the CSV appeared.
- Sent: reply to ttproject note eab6e1d5ce3ca666 with these facts. Not done here: profile analysis, candidates, the
  skill-report addition (continuation task).

## Run 2728 (t700, 2026-11-20 PST): CPU-only analysis of job 702's profile. No device jobs.

Scripts (run on blx04 with `python_env/bin/python3 -I`): `names700.py <messages.csv> <out dir>` -> names.pkl;
`profile700.py <ops.csv> <gen_seed0.json> <names.pkl> [coverage stages timeline top host]`;
`breakdown700.py <ops.csv> <gen_seed0.json> <names.pkl>`. Outputs in `/home/smarton/fasth3/data/t697/analysis700/`
(names.pkl, profile_cov.txt, profile_timeline.txt, profile_top.txt, profile_host.txt, breakdown.txt).
Inputs: `out_prof2/ops.csv`, `out_prof2/gen_seed0.json`, `names_blx06/messages.csv`.

### Coverage
- 943,232 rows = 889,245 distinct (device, call count) + 53,987 EXECUTION=1 rows (summed into their op).
- seed0 (steady clip, call counts 24244-36819): all 12,576 ops on all 32 devices. Usable as is.
- warm0: 24,243 ops; 13,041 on all 32 devices, 5,370 on 1-31, 5,832 on none (46.2% not complete). The missed
  28.06 GB of frames (44.5% of 62.99 GB) fell there. Do not use warm0 for sums.

### Per-stage device time, seed0 (wall 11.191 s)
| stage | ops | wall s | device s (mean over chips) |
|---|---|---|---|
| encoder | 1957 | 0.253 | 0.188 |
| step 1 (driver counts the 0.4 s preamble in it) | 1231 | 2.620 | 2.234 |
| step 2 | 1193 | 2.246 | 2.237 |
| step 3 | 1193 | 2.247 | 2.239 |
| step 4 | 1193 | 2.251 | 2.243 |
| vae | 5806 | 1.373 | 1.232 |
| audio | 3 | 0.085 | ~0 |
| other (between sections) | | 0.084 | |

Host/dispatch gap against the 2.25 s step: none to win. The host issues a step's 1193 ops in about 0.3 s and then
waits about 2.0 s on the step's last op; device idle gaps inside a steady step total about 7 ms per chip. Tracing
the denoise step can save at most 7-9 ms per step.

### Steady denoise step by program (step 2; mean over chips)
| program | calls | ms per call (mean / fastest chip / slowest chip) | s per step |
|---|---|---|---|
| RingJointSDPA, 14 heads x 9216 q against 73,728 k, q_chunk 256, k_chunk 512, HiFi2, fp32 acc off, matmul_math_fidelity unset | 50 | 30.49 / 27.62 / 31.77 | 1.524 (68%) |
| all-gather matmul FF up, 9216x5376 -> 7168, SwiGLU fused | 50 | 4.31 / 4.18 / 4.60 | 0.215 |
| all-gather matmul to_qkv, 9216x5376 -> 5376 | 50 | 3.35 / 3.19 / 3.68 | 0.167 |
| all-gather matmul to_out, 9216x7168 -> 1344 | 50 | 2.56 / 1.78 / 4.89 | 0.128 |
| matmul + reduce-scatter FF down, 9216x3584 -> 5376 | 50 | 1.98 / 1.88 / 2.19 | 0.099 |
| DitFusedDistributedRmsnorm (2 programs) | 200 | 0.28, 0.24 | 0.052 |
| Matmul 9216x32 -> 1344 | 100 | 0.14 | 0.014 |
| AllGatherAsync 9216x96 | 1 | 9.9 | 0.010 |
| NlpCreateHeads, NLPConcatHeads | 50 each | 0.18, 0.17 | 0.017 |

- Per clip: ring attention 6.1 s of 11.19 s (55%); the three all-gather matmuls 2.04 s (18%); FF down 0.40 s.
- All matmuls: HiFi2, fp32 acc on, grid 12x9, 2 links. FF up and to_qkv run at about 80 TMAC/s per chip.
- Ring attention and the next gather trade time between chips (correlation -0.997): chips 16, 17, 20, 21, 28, 29
  end attention early (1.39-1.45 s per step against 1.52-1.57 s) and wait in the gather. Their sum per chip is
  2.026-2.041 s. So the split between attention and to_out is smeared by up to 0.13 s per step.
- The CSV holds spans, not busy time. It cannot split an op into compute and link wait.
- The chunk sizes are not a lead: 9216 is not in `measured_sdpa_chunk_sizes`, but the fallback gives (256, 512),
  the measured optimum for 9184 tokens (one tile row shorter) in the upstream sweep the docstring cites.

### Denoise preamble (the "step-1 extra")
- prof2.log line 300: "preamble 0.4s (rope 0.1s) | first step 2.2s | steady 6.7s over 3 steps (2248 ms/step)".
  The first step is not slower; the driver counts the preamble in step 1.
- Device-side: idle 194 ms before the RoPE upload (host builds RoPE tables, draws latents; includes the 0.084 s
  "other"), then 204 ms idle after `prepare_static_sources` (sync, tile-row remap, index and latent uploads).
- Step 1's 38 extra ops (token refiner, source-table writes) cost little device time.

### VAE (wall 1.373 s, device 1.232 s, 468 attention blocks over 13-14 waves)
- MLP up matmul 0.382 s, qkv matmul 0.162 s, SDPA 0.147 s, MLP down 0.139 s, RMS norm 0.080 s, LayerNorm 0.055 s,
  gathers 0.074 s. Matmuls run at 66-103 TMAC/s per chip, the same class as the DiT's.
- The VAE's own profile: dispatch 0.69 s, readback 0.06 s, readback_join 0.45 s. readback_join is the host waiting
  for the devices to finish computing, not readback cost. Real device idle is 0.126 s per chip (0.11 s of it
  after the 14 RgbToYuv calls), plus a 0.146 s host tail after the last one.
- Encoder: device 0.188 s, of which 402 all-gathers 0.139 s.

### Earlier FastH3 work against e0812fb0b0d
- In it: resident AdaLN tables (649f52ce79a, on by default) and the correctness fixes from t636, t647, t650, t659.
- In it but unused: the C++ option `SDPAProgramConfig.matmul_math_fidelity` (sdpa_config.hpp:27, nanobind,
  ring_joint_sdpa_program_factory.cpp:2476). The Python that sets it is not: `MINIMAX_H3_SDPA_MM_FIDELITY` and the
  LoFi default live only on ttp/t473 (1e7685d1165, ae9534f5fb2). Job 702 ran with it unset.
- Rejected or shelved earlier: host-precomputed AdaLN (PSNR 25-30 dB), bf8 weights (PSNR 20-24.5 dB), the upstream
  perf bundle t478/t481 (0.45% slower), pack-thread SwiGLU (no gain), H3 VAE tracing and denoise tracing (no
  gain), CCL fusion rework (not recommended, t412/PLAN.md). Those timings were on Turbo 768p, none on 10Eros.

### Ranked candidates (by upper bound on the 11.19 s steady clip)
1. Ring attention QK and PV matmuls at LoFi. Up to 0.95 s (8.5%): 15.6% of 1.524 s x 4 steps, the cut measured on
   Turbo 768p (#468; 10 s denoise -10.7%). Changes numerics (VBench neutral on Turbo, unchecked on 10Eros).
   Python only: `attention_minimax_h3.py` `_sdpa_program_config` passes `matmul_math_fidelity` for the ring path,
   flag `MINIMAX_H3_SDPA_MM_FIDELITY`. Small. Test: same-seed A/B on blx06, PSNR against HiFi2, VBench 5 seeds.
2. Denoise preamble caching. Up to 0.48 s (4.3%), likely 0.2-0.3 s. Bit-identical. `pipeline_minimax_h3.py`
   `_device_metadata` (RoPE tables) and `_denoise` lines 3237-3384 (index and tile maps, uploads): cache by request
   shape, keep resident on the devices. Medium. Test: same seed, byte-identical output, preamble line drops.
3. LoFi for FF up and to_qkv. 0.23-0.46 s if it cuts them 15-30% (they cost 1.53 s per clip; halving them would
   be 0.76 s). Changes numerics, high quality risk (bf8 weights were rejected). `transformer_block_minimax_h3.py:168`
   and `attention_minimax_h3.py:245` `mm_compute_kernel_config`, one flag per family. Small code, but only worth it
   if PSNR holds. Test: one arm per family, same seed, PSNR against HiFi2, stop if it falls like bf8.

Dropped as marginal: denoise tracing (at most 0.03 s per clip), ring attention chunk sweep (already measured at
this length), VAE readback (at most 0.13 s idle), encoder gathers (at most 0.14 s), RMS norm (0.2 s per clip in
total, no lever on record).

Question the data cannot answer: how ring attention's 30.5 ms splits into matmul compute and ring transfer wait.
No separate rerun is proposed: candidate 1's A/B is the smallest job that answers it.

Sent: sulphur note 3181292f3974fdde (ranked list, reply to 8cc1199f21149232); ttproject note 0457e32607d98f66 and a
user notify (skill verdict). The o80 progress record and phase-1 receipt were refused by the daemon ("task #700 is
not a required owner of o80", daemon.log 2026-11-20 00:44 PST); the coordinator has to attach #700 or record them.
