# t1917 notes (worker state; read first on resume)

Task: per-forward PCC rows of the LightX2V reference job (lxr-fl, seed 44, 243 frames) on the device against the
authors' fp32 run (task 1542), fed-in rows, half-precision bar, same for plain first + last and ErosMax stream.
Hand-off file: $TTP_RUN_DIR/result.json. Obligation o942: progress every 2 h (first by 15:46 PST 12-14).

## Sent so far (12-14)
- 13:43 PST plan note (early branch: fp32 run kept forwardNN.pt; first row about 15:30 PST).
- ltx-rt-mac thread e507442db34a726d: CORRECTNESS ITEM, note ids 9d5c056fd3258c96, fa299a315ec95ae9.
- 13:55 PST update ack (pixel measures in first R1 note).

## Findings so far
- Pixel pairs: both from /home/smarton/fasth3/data/t1908/g1/pix.txt (pix1908.py): luma PSNR per frame, device I420 Y
  plane (raw decode, frames-<arm>.npy) against BT.601 studio-range luma of the fp32 run's PNG frames, peak 255, mean of
  per-frame dB. 15.99 / 16.00 dB = frames 0-242 (whole clip); 14.98 / 15.08 dB = frames 9-46 only. Same measure,
  different span. My pixel measure for R1-R5: this one, whole clip plus spans 0, 1-8, 9-46, 47-144, 145-234, 235-241, 242.
- ADAPTER MISMATCH (first-order): job 325 (t1908 g1, req a44) loaded minimax_h3_fl2v_turbo_4step_v1.3 (job1908.sh
  line 17 picks fl2v for every req but voice; job.log names it). The fp32 run (t1542) is said to use the ref2v v1.0
  adapter: VERIFY in t1542/bean/go1542.sh (which adapter file was staged) before saying it in a note.
  Plan: device arm A = fl2v v1.3 (reproduces 0.6741), arm B = ref2v v1.0 (like for like with the fp32 run).
- fp32 run files: /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44 (forward00-03.pt keys x, xa, timestep, v, va;
  final-latent-video.pt; text-state.pt; layout.pt; noise-*.pt). Rows 74592 = 2016 condition + 72576 target.
- Half precision as in the Flash 0.951 bar: transformer torch_dtype bfloat16, rest fp32, no autocast (t1517/ref1517.py
  flash via t1792/job1792.sh DTYPE=bfloat16).
- cpu1542 box folder was removed: CPU rig must be staged again.

## Next steps (in order)
1. Verify fp32 adapter; write drive1917.py / job1917.sh / cmp1917.py here (from worktrees/t1908/tt-project/t1908).
2. Start CPU runs detached (R3 bf16 lxr-fl; R4 fp32 + bf16 107 frames) on idle cores of c21u08 / c31u02 / d26u08.
3. Stage /mnt/raid/smarton/fasth3-d30u08/t1917, device-lint, two broker reads 40 s apart (task 1916 first), send R1+R2.
4. Notes: FIRST:, ROWS per-forward read R<n>: (under 900 chars), each also `ttp note --reply e507442db34a726d`.

## State at 14:00 PST (after compaction 5)
- Adapter mismatch VERIFIED: job 325 (0.6741) loaded fl2v v1.3; the fp32 run (t1542/bean/job1542.sh line 13) and task 1524's 12-03 device rows (0.7521; run1524.sh line 6) loaded ref2v v1.0. Sent to chat and ltx-rt-mac (note id 6edb6149eaefb97b).
- Box folder made: yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1917 (bin in/cpu out home); ledger entry 10659 (expires 12-21). fp32 files forward00-03.pt + final-latent-video.pt copied to in/cpu (rc 0).
- torch.load of text-state.pt in blx04 python_env fails (pickled class of the authors' Diffusers branch); forwardNN.pt keys: x, xa, timestep, v, va.
- Driver design (to write): tt-project/t1917/drive1917.py from t1908's drive1908.py: transformer.forward instance wrapper (reads v, va before Euler scale), pipeline._before_step override (fed-in upload of CPU x[2016:], xa), on_event DenoiseStep (latent after step), _denoise wrapper (condition rows, prompt embeds). Arms: B = ref2v v1.0 (free, fed, fedall), A = fl2v v1.3 (free; must give 0.6741/0.852).
- Next: write drive1917.py, job1917.sh, cmp1917.py; stage; device-lint; two broker reads 40 s apart (task 1916 first); send with send.sh run ... 570. In parallel start CPU runs (R3 bf16 lxr-fl, R4 107-frame fp32 + bf16).

## 14:15 PST: kit written
- CPU run conventions (measured): timestep = 1 - sigma; x_{k+1} = x_k + (s_k - s_{k+1}) v_k (positive coefficient);
  condition rows constant over the forwards; latent after forward k = x of forward k+1 (rows [2016:]), after
  forward 4 = final-latent-video.pt (= x3 + 0.8 v3, checked by cmp1917.py); final sound = xa3 + 0.5 va3.
- Kit: drive1917.py (passes free / fed / fedc / fede), job1917.sh (arms `fl2v=free+ref2v=free,fed,fedc`),
  cmp1917.py (per-forward rows), pix1917.py (the one pixel measure: pix1908's luma PSNR, whole clip + spans).
- Next: stage bin/ + job.env on yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1917, read the broker twice 40 s apart
  (task 1916 first), send tag j1 with send.sh run, then cmp1917.py + pix1917.py on the box at nice 19.

## 14:33 PST: kit staged on yyz2-d30u08, job j1 sent (run 7515 hands off here)
- yyz2-d30u08 lost its route 14:09-14:13 PST (broker power-cycled the box at 14:12 PST after task 1916's job 334). Every
  row from it after 14:13 PST carries the words: after the 14:12 PST power cycle; Quad's 32/32 word open.
- Staged: $Q/bin (drive1917.py, job1917.sh, cmp1917.py, pix1917.py), $Q/job.env, $Q/in/cpu (forward00-03.pt, final),
  Q=/mnt/raid/smarton/fasth3-d30u08/t1917. job1917.sh now: a pass starts only with 60 s to DL-60; arm 2 needs 300 s.
- Job j1 (tag j1): `job1917.sh fl2v=free+ref2v=free,fed,fedc`, sent detached as t1917-j1 (send.sh run). If arm ref2v was
  not started (time), send tag j2 with `ref2v=free,fed,fedc` alone. Rule: no job cut inside a forward.
- NEXT when j1 ended (rc in the run folder's t1917-j1.rc, log t1917-j1.log; box log $Q/out/j1/job.log):
  1. on the box, nice 19: `$T/venv/bin/python $Q/bin/cmp1917.py --cpu $Q/in/cpu --out $Q/out/j1 --arm fl2v --passes free`
     (final video row must read 0.6741 / 0.852, else the job is not counted), then `--arm ref2v --passes free,fed,fedc`,
     then `pix1917.py $Q/out/j1/frames-ref2v.npy $T/t1908/in/a44/cpu-frames ref2v` (and frames-fl2v.npy).
  2. copy cmp-*.txt, rows.jsonl to /home/smarton/fasth3/private/t1917/ ; FIRST: + ROWS per-forward read R1: / R2: notes
     (ttp note, and --reply e507442db34a726d), each under 900 chars. R1 note carries: adapter of each side (device arm
     fl2v = fl2v v1.3; arm ref2v = ref2v v1.0; fp32 run = ref2v v1.0; task 1524's 12-03 rows = ref2v v1.0), which
     adapter the tree picks for a LightX2V reference job without a voice (read from the tree's code and records: still
     to do), the pixel measure (pix1917: luma PSNR per frame, device raw Y plane against BT.601 studio luma of the fp32
     PNG frames, mean of per-frame dB; 15.99/16.00 dB = frames 0-242, 14.98/15.08 dB = frames 9-46), speed defaults on,
     and with arm ref2v one line on forward-first against capture-first distance (task 1908 g1 rows; rows only).
  3. `ttp obligation progress o942 "<rows>"` (due about 15:46 PST).
- CPU rig (written by a subagent, NOT yet run for real; bf16 and fl paths untested): tt-project/t1917/ref1917.py
  (--transformer-dtype float32|bfloat16 as ref1517.py; --stage embeds writes embeds.pt [1,2288,5120]; --workflow fl;
  --noise-dir) and cpu1917.sh (env T OUT CPUS THREADS DTYPE REQ FRAMES VENV TEXT_STATE NOISE_DIR; watch $T/$OUT/forward??.pt).
  Stage to T=/mnt/raid/smarton/fasth3-c21u08/cpu1917: bin/ (ref1917.py, cpu1917.sh, tt-project/t1542/anchor1542.py,
  /home/smarton/models/minimax-h3/SHA256SUMS as SHA256SUMS.h3, /home/smarton/models/lightx2v-h3-turbo/SHA256SUMS as
  SHA256SUMS.lx, modular_model_index.json), in/ from /home/smarton/fasth3/data/t1542/stage/fasth3-t1542/in/, in/fl/
  {prompt.txt,first.jpg,last.jpg} (the device job's files, yyz2-d30u08 $T/t1908/in), dl-lx/ the ref2v v1.0 adapter
  (1.38 GB; not on yyz2-c21u08), text-state.pt of the fp32 run. Reuse VENV=/mnt/raid/smarton/fasth3-t1792/venv and the
  weights in /mnt/raid/smarton/fasth3-c21u08/models (read only). Task 1542's run: CPUs 40-63, 24 threads, in/ex4-prompt.txt,
  seed 44, 243 frames, in/anchor-first.png, in/anchor-last.png, in/arm.json; 7500-7700 s a forward fp32, peak 174 GB.
  R3: `env T=... OUT=ref-lxr-fl-s44-bf16 CPUS=<idle> THREADS=24 DTYPE=bfloat16 REQ=lxr FRAMES=243 VENV=... TEXT_STATE=... bash $T/bin/cpu1917.sh`
  R4: REQ=fl FRAMES=107 DTYPE=float32 and DTYPE=bfloat16 on two other hosts (adapter fl2v v1.3 on both sides).
  Start each with `ttp detach --remote <alias> <name> --results '<glob>' -- ...`, ledger entry, nice 19, idle cores only.
  Told times: R3 forward 1 about 16:45 PST (will move: write `ROWS per-forward read, times:`), R4 18:30-20:30 PST,
  R5 sizing note by 17:00 PST.
- Sent to ltx-rt-mac so far (thread e507442db34a726d): 9d5c056fd3258c96, fa299a315ec95ae9, 6edb6149eaefb97b (adapter).

## 15:08 PST: state after compaction 3 of run 7531 (R1, R2 done; R3 running)
- Job j1 = broker job 358 (14:43 PST, yyz2-d30u08, tree c1386094baad on build a29b7b89691c, forward-first, dense
  attention, speed defaults on). Rows in /home/smarton/fasth3/private/t1917/j1/ (cmp-*.txt, pix-*.txt, rows.jsonl);
  box outputs $Q/out/j1/ (free-fl2v.pt, free-ref2v.pt, fed-ref2v.pt, fedc-ref2v.pt, frames-*.npy). PCC / rel RMS:
  - arm A fl2v v1.3 (not like for like) free: final video latent 0.6741/0.852, sound 0.3723, pixels 15.99 dB.
  - arm B ref2v v1.0 free: video model output forward 1-4 0.8459/0.557, 0.8690, 0.8769, 0.8774; latent after forward
    1-4 0.9998, 0.9984, 0.9868, 0.7521/0.701; sound latent 0.9993, 0.9879, 0.9117, 0.7024; pixels 18.85 dB.
  - arm B fed in: video output 0.8459/0.557, 0.9978/0.067, 0.9994/0.036, 0.9997/0.025 (forward 1 by latent frames
    0 / 1-11 / 12-42 / 43-70 / 71: 0.9998, 0.8957, 0.7363, 0.9365, 0.9995); sound 0.9725, 0.9939, 0.9970, 0.9984.
  - fedc (CPU condition rows too): 0.8417, 0.9979, 0.9993, 0.9997. Noise against the CPU's 1.0000; condition rows 0.999942.
  First-pass reading: one forward is off, the first. Whether that is the device or half precision: R3 forward 1.
- Notes sent (texts in state/runs/7531/notes/): FIRST, R1, R1 (2), R2 to the chat and as replies to ltx-rt-mac
  (ids e3208c33e6296f78, 3397962261a6da95, 88b710e35fd1b1bf, 84674ee2870f1220; before them 9d5c056fd3258c96,
  fa299a315ec95ae9 = correctness item, 6edb6149eaefb97b = adapter).
- Updates acked: 14:53 PST (CPU places yyz2-d26u08 and yyz2-c21u08; yyz2-c31u02 only after Quad's free note about
  16:50 PST), 15:03 PST (six items: note ids in a progress note; serving note --reply 2b6c5549fcdfea25 on adapter
  files (a)(b)(c); R3 forward 1 row at once; prompt-token padding read from code; job j2 = CPU embeddings, defaults
  off (name the five), capture-first with ref2v v1.0 as `R1 (3), set-ups:`; a times note `ROWS per-forward read, times:`).
- R3 RUNNING: yyz2-c21u08, started 15:03:39 PST, detached pid 3658024, T=/mnt/raid/smarton/fasth3-c21u08/cpu1917,
  OUT=ref-lxr-fl-s44-bf16, CPUs 40-63 (SMT siblings of task 1895's render on 8-31), 24 threads, nice 19, transformer
  bfloat16, rest fp32, text state of the fp32 run, adapter ref2v v1.0 fetched by the script, venv of task 1792.
  Log $T/detach/t1917-r3.log, rc $T/detach/t1917-r3.rc. Ledger entry 10678. `--results` is refused with --remote.
  When forward00.pt exists: x against the fp32 forward00 x, v / va PCC and rel RMS overall and by latent frames,
  device forward 1 ($Q/out/j1/fed-ref2v.pt on yyz2-d30u08) against it; post `ROWS per-forward read R3 (forward 1)`.
- Hosts: on yyz2-c21u08 and yyz2-d26u08 logical CPU N and N+32 are siblings; "idle" 40-63 share cores with another
  task's render on 8-31. yyz2-d26u08 free physical cores: 0,3-7 (logical 0,3-7,32,35-39). `ttp copy` is 2 MB/s.
- R4 OPEN: device fl files yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1908/in/{prompt.txt,first.jpg,last.jpg}
  (prompt sha 94c26bb6) differ from task 1792's Flash first + last request on yyz2-c21u08
  (/mnt/raid/smarton/fasth3-t1792/in/ex4-prompt.txt sha f5588a0c, first.png, last.png, noise-fl-s42, ref-fl-s42 text
  state at 107 frames). Pick one request for both sides. On yyz2-d26u08: folder under the home folder, cpu1917.sh's T
  check (line 36) widened, LANE with links to /home/smarton/fasth3-t1876/{model,lx}, VENV=/home/smarton/fasth3-t1876/venv
  (model there has no text_encoder: the text state must come from yyz2-c21u08).
- Still to do: times note, serving note, note-id progress note, padding read, R4 start, job j2, R5 sizing, sheet.

## 15:30 PST: state after compaction 4 of run 7531 (read this first)
- R3 first start (15:03 PST) FAILED at load 15:10 PST: `pipe.load_components(dtype={TNAME: bf16, default: fp32})` gave an
  fp32 transformer; the guard refused it. Fix in ref1917.py: cast the whole transformer `.to(torch.bfloat16)` after the load.
  Restarted as detach `t1917-r3b` on yyz2-c21u08 (pid 3703890, python 3704104, CPUS 40-63, 24 threads, OUT
  `$T/ref-lxr-fl-s44-bf16`, T=/mnt/raid/smarton/fasth3-c21u08/cpu1917); forward 1 began 15:15:03 PST; noise sha equals the
  device arm's. Check: `ttp detach --check --host yyz2-c21u08 --mirror tt-project/state/runs/7531 $T/detach/t1917-r3b`;
  the forward-1 file is `$T/ref-lxr-fl-s44-bf16/forward00.pt`; progress in `progress.jsonl` / `run.log` there.
- Cores: CPUs 40-63 on yyz2-c21u08 are the SMT siblings of task 1895's render cores 8-31 (no box has 24 free whole cores:
  c21u08 0, d26u08 6 = CPUs 0,3-7 + 32,35-39, d30u08 2). Said in the times note of 15:28 PST with "say if R3 must leave
  them"; say it in the hand-off too. yyz2-d26u08: Quad's tray test uses 33,34,56-63 until about 17:00 PST; task 1841 on 8-31.
- Notes sent: times (15:13 PST, then 15:28 PST after the restart), serving dd94f5668f48b391 (reply to 2b6c5549fcdfea25),
  ltx-rt-mac thread e507442db34a726d: FIRST e3208c33e6296f78, R1 3397962261a6da95, R1 (2) 88b710e35fd1b1bf, R2
  84674ee2870f1220; before them 9d5c056fd3258c96 + fa299a315ec95ae9 (item) and 6edb6149eaefb97b (adapters).
- Earlier record of the same stage (state it beside R3 forward 1): task 1876, LightX2V v1.3 start picture, seed 44, 107
  frames, forward 1 velocity against the authors' fp32: device 40.16 % off, the authors' bf16 (partial cast) 14.01 %, ratio 2.87.
- Item 4 (padding read, code only; NOT YET POSTED): device pads input_ids with id 0 to a rung (pipeline_minimax_h3.py
  :1956-1969, rung list :477), true length in tags -> l_len (:5103); pad rows dropped, not masked: refiner windows
  (transformer_minimax_h3.py:66-79, :515-530, prompt_len=l_len pipeline :5266), packed sequence gathers text rows [0,l_len)
  (:2437-2438), tail pad masked by logical_n (attention_minimax_h3.py:858), encoder causal with attention_mask None
  (:2052-2054). CPU (diffusers in the venv): no padding (modular_pipelines/minimax_h3/encoders.py:91-98, all-ones mask),
  no mask in forward (models/transformers/transformer_minimax_h3.py:562-566, :653, :193-200, :310-316, :631). Same
  treatment by design; that l_len == 2288 is to be checked in job j2.
- R5 sizing (NOT YET POSTED, due 17:00 PST): recipe on record t1893/NOTES.md:131 + plan-j4.json (v1t, first + last, 243
  frames, 4 small LCM forwards at 896x512, learned upscaler, 2 full; keys MINIMAX_H3_PROMPT_KEYFRAMES=0 SAMPLER=lcm
  LOWRES_SCALE=2/3 LOWRES_UPSCALE=learned REFINE_STEPS=2 LOWRES_STEPS=4, num_inference_steps 5); 3 + 1 named in
  t1906/NOTES.md:185; one pass of 4 "as served" on 12-13 (task 1777): which is served is open. ComfyUI rig on blx04
  /home/smarton/fasth3/data/t1125 for start-picture 8 + 3 only (t1342/ref1342.py 22 frames, t1495/ref1495.py 243 frames on
  d26u08). CPU fp32 24 threads: 4,503-5,060 s a small forward, 20,177-21,226 s a full one: 4 + 2 about 17 h, 18-19 h with
  decode. Missing: first + last 4 + 2 driver, a CPU host, a device twin fed the CPU's noise. Not like for like: card is 8 + 3
  from a start picture, LCM step noise differs (task 1490), ComfyUI full attention. Proposal: small-pass forward 1 fed the
  same noise first (about 1.4 h fp32 + a bf16 twin) once a host has room.
- R4 plan: task 1792's first + last request on both sides (yyz2-c21u08 /mnt/raid/smarton/fasth3-t1792: in/ex4-prompt.txt,
  in/first.png, in/last.png, seed 42, 107 frames, noise-fl-s42/, ref-fl-s42/text-state.pt), adapter fl2v v1.3 both sides.
  CPU on yyz2-d26u08 under /home/smarton/fasth3-t1917 (lane links to /home/smarton/fasth3-t1876/model and lx, VENV
  /home/smarton/fasth3-t1876/venv): fp32 on CPUS 0,3-7,32,35-39 first; bf16 twin on the next box with room (c31u02 after
  Quad's free note about 16:50 PST, or d30u08 when task 1895's renders leave). cpu1917.sh line 36 must accept the home folder.
- Next device job j2 (yyz2-d30u08 broker, <= 600 s): ref2v capture-first free (`ROWS per-forward read R1 (3), set-ups:`),
  fede (CPU embeds.pt from `ref1917.py --stage embeds`), ref2v-off (names the five defaults), fl107 free; record l_len.
- Due: o942 progress by 16:50 PST; R5 sizing note by 17:00 PST; R3 time firmed by 16:15 PST.

## 15:47 PST 12-14: state after compaction 6 of run 7531 (read this first)

Running (both detached, nice 19, authors' code):
- R3b lxr-fl half precision, yyz2-c21u08 CPUs 40-63, 24 threads, T=/mnt/raid/smarton/fasth3-c21u08/cpu1917, out `$T/ref-lxr-fl-s44-bf16`,
  forward 1 from 15:15:03 PST, 204 s a block (50 blocks) at host load 53: forward 1 ends about 18:06 PST, each later forward +2 h 50 min
  (forward 4 about 02:35 PST 12-15). Check: `ttp detach --check --host yyz2-c21u08 --mirror <run dir> $T/detach/t1917-r3b`.
- R4 fp32 plain first + last, 107 frames, task 1792's request (ex4 prompt, first.png, last.png, seed 42, noise-fl-s42, kept text state),
  adapter fl2v v1.3, yyz2-d26u08 CPUs 0,3-7,32,35-39 (6 cores, 12 threads), T=/home/smarton/fasth3-t1917 (ledger 10685), out
  `$T/ref-fl107-s42-fp32`; set-up passed, `--workflow fl` works; forward 1 from 15:30:38 PST, 141 s a block at host load 46:
  forward 1 ends about 17:28 PST, forward 4 about 23:20 PST. Check: `... --host yyz2-d26u08 ... $T/detach/t1917-r4-fp32`.
  Command: `env T=$T LANE=$T/lane OUT=ref-fl107-s42-fp32 CPUS=0,3-7,32,35-39 THREADS=12 DTYPE=float32 REQ=fl FRAMES=107 SEED=42
  VENV=/home/smarton/fasth3-t1876/venv TEXT_STATE=$T/in/fl/text-state.pt NOISE_DIR=$T/noise-fl-s42 PROMPT=$T/in/fl/ex4-prompt.txt
  FIRST=$T/in/fl/first.png LAST=$T/in/fl/last.png bash $T/bin/cpu1917.sh` (cpu1917.sh line 36 now accepts /home/smarton/fasth3-t1917*).
- R4 half-precision twin: no host yet (no box has free whole cores): yyz2-c31u02 after Quad's free note (about 16:50 PST, the
  coordinator passes it) or yyz2-d30u08 when task 1895's renders leave. Same command with DTYPE=bfloat16 OUT=ref-fl107-s42-bf16.

Sent since 15:30 PST: item 4 padding read (ltx-rt-mac reply 74b1a759a73163a9 + chat), R5 sizing note (chat), times note 15:28 PST
(a 912-char copy may also be in the chat).

Device job j2 (prepared by a subagent, not yet sent): drive1917.py has pass `first` (capture-first = drive1908.py:423-433: after the load
and before the first forward `_warm_audio_decode()` then `_capture_audio(True)`; saves `first-<arm>.pt`), prints `PROMPT_LEN true= padded=`
and `EMBEDS_PCC <v> rows=<n>`, `fede` now replaces rows [0, true length); `T1917_FL_PROMPT/FIRST/LAST` name the fl files.
- j2a: `job1917.sh ref2v-off=fed+ref2v=first,fede a44 243` (about 320-350 s; short arm first).
- j2b: `env T1917_FL_PROMPT=ex4-prompt.txt T1917_FL_FIRST=first.png T1917_FL_LAST=last.png bash $Q/bin/job1917.sh fl2v=free fl 107`
  (about 95 s warm); its CPU side is R4 fp32's forward files (copy to `$Q/in/cpu-fl107` once forward00.pt exists; the free pass needs
  none... check job1917.sh's gate) and the ex4 files in the fl input folder.
- `embeds.pt` (sha df5241d11b7d2b7f) is in `$Q/in/cpu/` on yyz2-d30u08. Restage drive1917.py, job1917.sh, cmp1917.py to `$Q/bin`.
- `-off` arm turns off: MINIMAX_H3_ADALN_PRECOMPUTE, MINIMAX_H3_FOLD_NORM_WEIGHT, MINIMAX_H3_PROMPT_REUSE, MINIMAX_H3_KEYFRAME_REUSE, LTX_TRACED.

Next: times note (firmed) by 16:15 PST; send j2a through the broker (device-lint, two broker reads 40 s apart, task 1916 first);
`ttp obligation progress o942` by 16:50 PST; R3 forward-1 row at about 18:06 PST (cmp against `$Q/out/j1/fed-ref2v.pt`); hand off
`waiting` on forward00.pt.

## 16:00 PST 12-14: state after compaction 7 of run 7531 (read this first)
- Order o943 (15:48 PST, owner's agent, messages 6105/6106): protect R3 against a power cycle of yyz2-c21u08 (chip 0 hung
  15:30 PST, broker recovery). Done: second copy of R3 started 15:55 PST on yyz2-d35u02 as remote detach `t1917-r3c`
  (pid 1279961), `T=/mnt/raid/smarton/fasth3-d35u02/cpu1917`, `LANE=/mnt/raid/smarton/fasth3-d35u02`, OUT
  `ref-lxr-fl-s44-bf16`, CPUS 40-63, 24 threads, nice 19, DTYPE bfloat16, REQ lxr, FRAMES 243, VENV
  `/mnt/raid/smarton/fasth3-t1792/venv`, TEXT_STATE `$T/in/text-state-lxr-fp32run.pt`. bin/ and in/ staged with ttp copy,
  sha256 of the 12 files equal. Ledger 10690. Serving told first: note eb802870b047f10f (reply to 3fc85c266a05ed85): if it
  says its timed stream's seconds are spoiled, stop the copy at once (`touch $T/stop`, or kill pid of my own run).
  Never yyz2-c31u08. Keep both copies until one `forward00.pt` is saved, then end only my own slower copy
  (`touch <its T>/stop`: it leaves after its next saved block, exit 75).
  Check: `ttp detach --check --host yyz2-d35u02 --mirror <run dir> /mnt/raid/smarton/fasth3-d35u02/cpu1917/detach/t1917-r3c`.
  STILL TO CHECK on r3c: set-up passed, the bf16 guard line, noise sha256 equal to the device arm's, seconds a block.
- R3b (yyz2-c21u08): block 10 of 50 at 15:49:36 PST, 207 s a block, load 54: forward 1 about 18:08 PST.
- Serving's adapter answer (its note a8c3d6c873f0090e): reference jobs run ref2v v1.0 at 4 forwards, video shift 12, audio 3;
  plain first+last and start-picture jobs run fl2v v1.3 at 4 forwards, video shift 6. Arm B and R3 match (12 / 3).
  R4 did NOT: the rig forced video shift 12 everywhere. Fixed: cpu1917.sh takes `VSHIFT` / `ASHIFT` (default 12 / 3);
  job1917.sh takes the video shift as arg 4 (default 12.0): the fl107 device arm must be sent as
  `T1917_FL_PROMPT=ex4-prompt.txt T1917_FL_FIRST=first.png T1917_FL_LAST=last.png bash $Q/bin/job1917.sh fl2v=free,fed fl 107 6.0`
  (job1917.sh on yyz2-d30u08 `$Q/bin` is NOT yet restaged with arg 4: restage and check sha256 before that send; j2a/j2b
  use the old copy at shift 12, which is right for ref2v).
- R4 fp32 moved to video shift 6 without losing forward 1 (pure noise at sigma 1.0 under both shifts, the block key is the
  hash of the forward's input): `relaunch1917.sh` (new) started 15:57 PST on yyz2-d26u08 as remote detach
  `t1917-r4-fp32-s6` (pid 993430): it writes `$T/stop`, waits for `detach/t1917-r4-fp32.rc` (75), removes the stop file and
  starts cpu1917.sh again with `$T/bin/r4-shift6.env` (the same settings plus VSHIFT=6). R4 was at block 10 of 50 at
  15:54 PST, about 150 s a block, load 47: forward 1 about 17:40 PST. STILL TO CHECK: the relaunch log says
  `forward 1: goes on after block N from block-ckpt.pt` and the run's sigmas are the shift-6 ones.
  Check: `ttp detach --check --host yyz2-d26u08 --mirror <run dir> /home/smarton/fasth3-t1917/detach/t1917-r4-fp32-s6`.
- Device job j2: `sendj2.sh` runs detached as `t1917-j2` (run 7531 folder: t1917-j2.log / .rc): sends j2a
  (`ref2v=first,fed,fede`) then j2b (`ref2v-off=fed`) once two broker reads 40 s apart list no job of task 1916.
  Read: cmp1917.py on yyz2-d30u08 at nice 19 (`--cpu $Q/in/cpu --out $Q/out/j2a --arm ref2v --passes first,fed,fede`;
  `--out $Q/out/j2b --arm ref2v-off --passes fed`), plus `PROMPT_LEN` and `EMBEDS_PCC` lines of j2a's log.
- Notes this stretch: times note 15:47 (times3.txt), serving eb802870b047f10f, times note 16:00 (times4.txt).
- Next: (1) the checks above; (2) R3 forward-1 row the minute a `forward00.pt` exists on either box: copy it to
  yyz2-d30u08 `$Q/in/cpu-bf16/`, compare against fp32 `$Q/in/cpu/forward00.pt` (v, va; overall and latent frames
  0 / 1-11 / 12-42 / 43-70 / 71) and against the device's `$Q/out/j1/fed-ref2v.pt` forward 1; a CPU-against-CPU compare
  script is still to write; (3) j2 rows; (4) R4 rows after its forward 1 (copy to `$Q/in/cpu-fl107`, send the fl107 arm at
  shift 6); (5) `ttp obligation progress o942` by 16:50 PST.

## 16:05 PST 12-14: hand-off of run 7531 (8 compactions), status waiting. Read this first.

Running by themselves (all write in `tt-project/state/runs/7531/`, `<name>.log` and `<name>.rc`):
- `t1917-r3row` (watchr3.sh): when `forward00.pt` of either half-precision copy exists (yyz2-d35u02 `t1917-r3c`, forward 1
  began 16:02:56 PST, noise equals the device arm's by sha256; yyz2-c21u08 `t1917-r3b`, about 18:08 PST) it copies the file to
  yyz2-d30u08 `$Q/in/cpu-bf16`, runs `bin/cmpcpu1917.py` (new: half against fp32 for the forwards both folders hold, the
  device's forward 1 against both; self-test reproduced job 358's row), posts `ROWS per-forward read R3 (forward 1)` to the
  watcher and to ltx-rt-mac, files obligation progress. Result in `/home/smarton/fasth3/data/t1917/r3/` (first-box,
  r3-forward1.txt, r3-note.txt, r3-note.id). Exit 3 copy, 4 compare, 5 a cell missing (no note sent: post by hand), 75 none in 4 h.
- `t1917-j2` (sendj2.sh) sends j2a and j2b behind task 1916's jobs; `t1917-j2rows` (readj2.sh) then runs cmp1917.py on
  yyz2-d30u08 and posts `R1 (3), set-ups` and `R2 (defaults off)`; files in `/home/smarton/fasth3/private/t1917/j2/`.
  Check its notes went out (note-j2a.id, note-j2b.id); a cell it could not read means no note: read cmp-j2a.txt and post by hand.
- `t1917-beat` (beat1917.sh): one obligation progress line at 17:50 PST if the R3 row is not out by then.
- yyz2-d26u08 `detach/t1917-r4-fp32-s6` (relaunch1917.sh): at 16:03 PST the first R4 run had not yet left with 75. Check
  `t1917-r4-fp32.rc` = 75, the line `goes on after block N from block-ckpt.pt` and the shift-6 sigmas in the new log.
- job1917.sh with the shift argument (arg 4) IS staged on yyz2-d30u08 `$Q/bin` (sha b1f6476651a2).

Next wake, in order: (1) R3 forward 1: read r3-forward1.txt and the note; write the reading (device forward 1 against the
half-precision forward 1 says whether the 0.846 is the tree or half precision itself). (2) End only the slower R3 copy:
`touch <its T>/stop`, wait for exit 75, remove the stop file; keep the other to forward 4. yyz2-d35u02: stop at once if serving
says on thread 3fc85c266a05ed85 its timed seconds are spoiled; nothing new there before its timed-part-done note. (3) j2 rows
as above; book box-hours. (4) R4: when `ref-fl107-s42-fp32/forward00.pt` exists copy the folder to yyz2-d30u08
`$Q/in/cpu-fl107` with the prompt and pictures, send `T1917_FL_PROMPT=ex4-prompt.txt T1917_FL_FIRST=first.png
T1917_FL_LAST=last.png bash $Q/bin/job1917.sh fl2v=free,fed fl 107 6.0` through send.sh behind task 1916; name shift 6 and
adapter fl2v v1.3 on both sides in the rows. Half-precision twin on a box with room (yyz2-c31u02 after Quad's free note).
(5) R5 forward 1 of the small pass once cores are free. (6) R3 forwards 2-4, the sheet and rows table, receipt for o942.

## 16:25 PST 12-14: run 7547 (update 6111: box of the second R3 copy, saved state of the CPU runs)

- Second R3 copy **moved to yyz2-c31u02**: remote detach `t1917-r3d` (python pid 3396702 at the start), started 16:17 PST,
  `T=/mnt/raid/smarton/fasth3-t1917/cpu1917 OUT=ref-lxr-fl-s44-bf16 CPUS=0,3,32,35 THREADS=4 DTYPE=bfloat16 REQ=lxr
  FRAMES=243 LANE=/mnt/raid/smarton/fasth3-t1792/lane VENV=/mnt/raid/smarton/fasth3-t1895/venv
  TEXT_STATE=$T/in/text-state-lxr-fp32run.pt`. Cores 0 and 3 are the only whole cores the renders of task 1895
  (CPUs 4-17, 18-31 and siblings) leave; CPUs 1-2 are wekanode. Ledger entry 10693 (ends 12-16 04:16 PST; undo
  `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1917`). The lane there has only audio_vae and vae, so the rig
  fetched the other parts with no token into `$T/dl-minimax-h3` (done 16:19 PST). At 4 threads it is insurance (a ready
  rig), not a runner. Check: `ttp detach --check --host yyz2-c31u02 --mirror <run dir>
  /mnt/raid/smarton/fasth3-t1917/cpu1917/detach/t1917-r3d`.
- yyz2-d35u02 copy (R3c): serving's worker is pinned to CPUs 0,3-31, my copy's CPUs 40-63 are the second threads of
  its cores 8-31, no whole core outside its set is free. Stop file set 16:19:39 PST; the run leaves with code 75 at its
  block-10 save (about 16:30 PST). Its block-ckpt.pt stays there (ledger 10690). Nothing else of ours starts on
  yyz2-d35u02 before about 19:30 PST, and then only pinned to whole cores outside the serving set after a note to serving.
- Notes sent first: serving 1a02ea324f147d06 (reply to e00c88e630486bb4), Quad e4475c11d294cc11 (reply to 28543d53c0fafac7).
- Saved state on the project host (update step 5): `mirror1917.sh <alias> <remote OUT> <local folder> 300` as local
  detached jobs of run 7547, `t1917-mir-r3b2` (yyz2-c21u08 `/mnt/raid/smarton/fasth3-c21u08/cpu1917/ref-lxr-fl-s44-bf16`
  to `/home/smarton/fasth3/data/t1917/mirror/r3b`) and `t1917-mir-r42` (yyz2-d26u08
  `/home/smarton/fasth3-t1917/ref-fl107-s42-fp32` to `.../mirror/r4-fp32`). They pull block-ckpt.pt, forward*.pt and the
  logs at about 1.2 MB/s (R3's block state is 1.67 GB: about 23 min a pull; R4's 0.79 GB: about 11 min). R4's
  text-state.pt (sha256 33ae6974c92e0b78) is in `.../mirror/r4-fp32` too, so R4 can restart on another box with
  `TEXT_STATE=` and no text encoder. They are detached and outlive run 7547 (each ends when forward03.pt is local or after 14 h); a later run only starts one again if its rc file exists and the run it mirrors still goes.
- A restart from a mirrored block state works only when the forward's input is bit for bit the same (the key in
  block-ckpt.pt); else the rig starts that forward at block 0. forwardNN.pt files are taken as they are.
- Lesson: a local `ttp detach` that touches no device waits on blx04's live stream unless it has `--step none`;
  `--idle-ok` is refused together with `--remote`.
- Job j2 (free + fed-in at the fp32 run's shift, sender `t1917-j2` of run 7531, gives up about 17:41 PST): not sent by
  16:23 PST, task 1916's job 381 still ran on yyz2-d30u08 and 6 jobs of other owners queue; rows told for about 17:15 PST.
- R4 half-precision twin: no whole free cores on an allowed box at 16:25 PST (yyz2-c31u02's two free cores hold r3d,
  yyz2-d35u02 is closed until about 19:30 PST, yyz2-d26u08 holds R4 fp32). Not started.
- Times told (ROWS notes 16:1x and 16:24 PST): R3 forward 1 about 18:10 PST, R4 fp32 forward 1 about 17:35 PST, j2 rows
  about 17:15 PST. Obligation o942 progress recorded 16:24 PST (next by 18:24 PST).

## 16:35 PST 12-14: run 7547, update 7550.2 (coordinator, 16:26 PST): no second R3 copy; R4's half-precision twin on yyz2-c31u02

- Update 7550.2: no second copy of R3 continues (no box has whole free cores for one that could beat the
  first copy to forward 1); the two whole free cores of yyz2-c31u02 go to R4's half-precision twin; the
  saved state of R3 is copied off yyz2-c21u08 so that it can go on elsewhere.
- yyz2-d35u02 copy (R3c): left with code 75 at 16:26:39 PST at block 10 of forward 1. Its block-ckpt.pt
  stays at /mnt/raid/smarton/fasth3-d35u02/cpu1917/ref-lxr-fl-s44-bf16/ (ledger 10690, ends 12-16).
  Serving told (note 7e8713a155569ba0, reply to d97bfa452d982bf0): nothing of ours there before 19:30 PST.
- yyz2-c31u02 copy `t1917-r3d`: stopped 16:31 PST with `ttp detach --stop`; its transformer_ref fetch
  (65 GB), model link, out folder and claim file removed (disk gate of the rig: 250 GB free; was 247).
- R4 half-precision twin: remote detach `t1917-r4-bf16` on yyz2-c31u02 since 16:33:42 PST, pid 1856962,
  T=/mnt/raid/smarton/fasth3-t1917/cpu1917, OUT=ref-fl107-s42-bf16, CPUS=0,3,32,35 THREADS=4
  DTYPE=bfloat16 REQ=fl FRAMES=107 SEED=42 VSHIFT=6 LANE=/mnt/raid/smarton/fasth3-t1792/lane
  VENV=/mnt/raid/smarton/fasth3-t1895/venv, inputs `$T/r4in/fl/{text-state.pt,ex4-prompt.txt,first.png,
  last.png}` and `$T/r4in/noise-fl-s42` (copied from the project host stage
  /home/smarton/fasth3/data/t1917/stage/d26, 13 files sha256 equal, text state 33ae6974c92e0b78 = R4
  fp32's). The rig fetches the base `transformer` part and the fl2v v1.3 adapter with no token.
  Check: `ttp detach --check --host yyz2-c31u02 --mirror <run dir> $T/detach/t1917-r4-bf16`.
  To do once it runs: its start.json noise hashes against R4 fp32's (mirror/r4-fp32/start.json), its
  seconds a block, a `ROWS per-forward read, times:` note with its forward 1 time.
  Quad told (note 5ae9be9f6abaf3f2, reply to 28543d53c0fafac7): stops on Quad's word (`touch $T/stop`).
- Mirrors keep going (`t1917-mir-r3b2`, `t1917-mir-r42`, logs and rc in tt-project/state/runs/7547/):
  R3's block state is 1.67 GB, a pull takes about 23 min at 1.2 MB/s, so the copy off yyz2-c21u08 is
  about every 25-30 min, not 15. If yyz2-c21u08 restarts: `relaunch1917.sh` there at once + times note.
- R4 device side, not sent yet (one job of mine at a time, behind task 1916 and j2):
  `fl2v=free fl 107 6.0` through job1917.sh. Missing on yyz2-d30u08: ex4-prompt.txt, first.png, last.png
  (take them from stage/d26/in/fl with `ttp copy`, then give them as T1917_FL_PROMPT/FIRST/LAST absolute
  paths); `$Q/in/cpu-fl107/forward00.pt` must not exist until all four forwards do (drive1917.py loads
  four); the forward-1 row against R4 fp32's forward00.pt needs a `--cond-rows` option in cmpcpu1917.py
  (no final-latent file yet; do not break watchr3.sh's use of it at about 18:10 PST).

## 16:41 PST 12-14: run 7547, the j2 sender's fault, new detached jobs, the compare for R4

- The j2 sender of run 7531 never sent: `clear_read` in sendj2.sh matched `/t1916/` in the RECENT part of the
  broker's status (finished job 381), so j2a and j2b waited from 15:47 to 16:37 PST for nothing. Fix: only the
  RUNNING and QUEUED parts are read (`o=${o%%RECENT*}`). The old sender and reader were stopped by their rc paths.
- Jobs of this run (logs and rc in `tt-project/state/runs/7547/`; they outlive the run):
  `t1917-j2s` (sendj2.sh: j2a sent 16:37:24 PST behind 4 queued jobs of others, then j2b),
  `t1917-j2r` (readj2.sh with RC of this run: rows of j2 to `/home/smarton/fasth3/private/t1917/j2/`, ROWS notes),
  `t1917-r4a` (sendr4.sh: waits for t1917-j2s.rc, then sends r4a = fl107 fl2v free, video shift 6, to yyz2-d30u08;
  its inputs are in `$Q/in/fl/`, out `$Q/out/r4a/free-fl2v.pt`),
  `t1917-mir-r3b2`, `t1917-mir-r42` (state mirrors), `t1917-r4-bf16` (remote, yyz2-c31u02: R4's half-precision twin).
- `cmpcpu1917.py` now takes `--cond-rows <N|dev>` and runs without `--half` (device rows against fp32 only).
  Staged on yyz2-d30u08 as `$Q/bin/cmpcpu1917-b.py` (the old `cmpcpu1917.py` there is what watchr3.sh calls: left as is).
  Test on j1: same cells as before (forward 1 fed-in 0.8459/0.557, condition rows 2016).
- Next: `watchr4.sh` (waits for `mirror/r4-fp32/forward00.pt` and `$Q/out/r4a/free-fl2v.pt`, copies forward00.pt to
  yyz2-d30u08 `$Q/in/r4cmp/`, runs `cmpcpu1917-b.py --ref in/r4cmp --dev out/r4a/free-fl2v.pt --cond-rows dev`,
  writes `/home/smarton/fasth3/private/t1917/r4-forward1.txt`, posts the ROWS note). Never put forward00.pt into
  `$Q/in/cpu-fl107/` before all four forwards exist (drive1917.py would try to load four).
- After each device job: `bin/fasth3-box-hours add yyz2-d30u08 1917 <seconds> <what>` (j2a, j2b, r4a: not yet added).

## 16:53 PST 12-14: run 7547, update 7553.2, job j2a read early, the wake probe

- Update 7553.2 (16:45 PST) carried out: nothing of ours runs on yyz2-d35u02 (ended 16:26:39 PST, line sent to
  the serving thread 750b74c51d7f93e1; serving names free cores after 19:30 PST); `R3 host:` note sent
  (yyz2-c21u08 fine, `uptime -s` there is UTC, no restart); Quad's landing smoke on yyz2-c31u02 is likely
  17:30-19:30 PST (a restart is possible: twin state mirrored by `t1917-mir-twin` to
  `/home/smarton/fasth3/data/t1917/mirror/r4-bf16`); Quad's kill repro on yyz2-d26u08 starts 17:45 PST exactly.
- `watchr4.sh` (job `t1917-r4row2`; the first try `t1917-r4row` was stopped): step 1 pulls R4 fp32's forward00.pt
  from yyz2-d26u08 by itself as soon as it exists (to `/home/smarton/fasth3/data/t1917/r4/`, sha256 both sides,
  a `ROWS per-forward read, times:` note), step 2 waits for the r4a sender and posts the R4 forward-1 row.
  The block state comes off the box through `t1917-mir-r42` (`mirror/r4-fp32/`).
- `twintime1917.sh` (job `t1917-twintime`): after 3 blocks of the twin on yyz2-c31u02 it posts the measured
  forward-1 time as a `ROWS per-forward read, times:` note. Twin: python started 16:42:27 PST, 4 threads.
- `wake1917.sh [cap unix]` is the hand-off's `retry_when`: exit 0 when the three row watchers have ended
  (`runs/7547/t1917-j2r.rc`, `runs/7531/t1917-r3row.rc`, `runs/7547/t1917-r4row2.rc`), a CPU run's
  progress.jsonl is stale, a box does not answer 3 probes in a row, `t1917-twintime` failed, or the cap
  (default 18:50 PST 12-14) is reached. State in `/home/smarton/fasth3/private/t1917/wake-state/`.
- Device jobs: j2a = broker job 388, 267 s, code 0 (box-hours added). j2b = broker job 394, sent 16:46:07 PST
  behind 4 jobs of others. `t1917-r4a` sends r4a once `t1917-j2s.rc` exists. Box-hours for j2b and r4a: not yet.
- j2a read early at 16:50 PST (`/home/smarton/fasth3/private/t1917/j2/cmp-j2a-early.txt`; readj2.sh writes
  `cmp-j2a.txt` again when j2b ends and posts its own two notes). Video model output against fp32, PCC/rel RMS:
  free (capture-first) forwards 1-4 0.8478/0.553, 0.8703/0.510, 0.8775/0.494, 0.8782/0.493, final latent
  0.7538/0.699; fed 0.8478/0.553, 0.9973/0.074, 0.9993/0.036, 0.9997/0.025 (final 0.9996); CPU embeddings fed
  0.8484/0.553, 0.9976, 0.9994, 0.9997. Latent after forward 1 (free) is 0.9998/0.022 from the CPU's, and the
  free forward 2 from it gives 0.8703: small input differences grow about 23 times at these forwards.
  Forward 1 by latent frames: (0,1) 0.9998, (1,12) 0.898, (12,43) 0.737, (43,71) 0.939, (71,72) 0.9995.
  Sound, forward 1: 0.973/0.234 (0.9885/0.152 with CPU embeddings). Note 1b52902b87090ff9 to ltx-rt-mac.
- o944 (user msg 6127, ErosMax fast aliasing) does not touch this task: nothing changed for it.
- Next run: read the rows the watchers posted (j2b, R3 forward 1 about 18:07 PST, R4 forward 1), say which
  reading they fit; o942 progress by 18:45 PST; restart rules of update 7553.2 if a box went down; fed-in
  fl107 passes once all four R4 fp32 forwards exist (about 23:20 PST); R5; table and sheet; the receipt.

## 16:55 PST 12-14: run 7547, R3's state never came off its box whole: snapmir1917.sh

- Found at 16:51 PST: `t1917-mir-r3b2` (mirror1917.sh) ended each pull of R3's 1.67 GB block state at its
  20-minute limit (one stream needs 23 min), and the state on the box changes every 17 min, so `--partial` could
  not resume: no whole copy of R3's block state was ever on the project host (only a partial file, removed).
  R4's 0.79 GB state is not hit (11 min a pull; whole copies at 16:36 and 16:50 PST).
- Fix: `snapmir1917.sh <alias> <remote OUT> <local folder> [streams 2] [hours]`: `split -n 2` of block-ckpt.pt
  into `<OUT>/snap/part.00/01` on the box (the state file is written by rename, so the cut is of one whole save),
  two `ttp copy -- rsync --partial` streams (1.4 MB/s each measured), joined here, sha256 against the box's.
  Good copy: `/home/smarton/fasth3/data/t1917/mirror/r3b/block-ckpt.pt`, with `block-ckpt.at` (the progress line
  at the cut). Job `t1917-mir-r3b3` (12 h), first snapshot 16:53:10 PST, a round is about 11-13 min.
  The old job was stopped by its name with `ttp detach --stop`. mirror1917.sh's copy limit is now 1500 s.
- wake1917.sh also wakes when `t1917-mir-r3b3` ended or no `block-ckpt.at` is there by 17:25 PST.

## 17:25 PST 12-14: run 7565 (the update of 17:10 PST: files outside the task folder, the EMBEDS_PCC figure)

- Update item 1 done: ledger entry 10699 (blx04) for `/home/smarton/fasth3/data/t1917` (ends 12-28, undo
  `rm -rf` of that folder); `/tmp/t1917-stage.sha` moved to `/home/smarton/fasth3/data/t1917/stage/t1917-stage.sha`.
  Every hand-off from now lists the paths written outside the task folder: `/home/smarton/fasth3/data/t1917/`
  (stage/, mirror/r3b, mirror/r4-fp32, mirror/r4-bf16, r3/, r4/), `/home/smarton/fasth3/private/t1917/`, and the
  box folders of ledger entries 10659 (yyz2-d30u08), 10678 (yyz2-c21u08), 10685 (yyz2-d26u08), 10690
  (yyz2-d35u02), 10693 (yyz2-c31u02).
- Update item 4, EMBEDS_PCC 0.788867: it is over the 2288 true prompt rows only (drive1917.py compares rows
  [0, n_true) x 5120 channels, one PCC over all values; the device pads to 4096, those rows are not in it).
  New script `embcmp1917.py` (CPU only, on yyz2-d30u08 as `$Q/bin/embcmp1917.py`), output in
  `/home/smarton/fasth3/private/t1917/j2/embeds-rows.txt`: rel RMS 0.62; by token row PCC min 0.4945, p5 0.8833,
  p25 0.9925, median 0.9988, p75 0.9996; 135 of 2288 rows under 0.9. Rows [0,286) are about 9 times larger
  (rms device 29.3, CPU 34.4) and read 0.771; the later eighths 0.971 to 0.997. 8 of 5120 channels hold 95.5% of
  the CPU's energy; without them 0.955. Sent: hosts note 17:21 PST and to ltx-rt-mac note b28c0a3037ebc6e6.
- Box-hours: j2a, j2b and r4a were added by their senders; j2a stands twice (lines 236 and 237 of
  `/home/smarton/fasth3/data/box-hours/2026-12-14.tsv`, 267 s counted double; left as it is, an append-only file).
- 17:21 PST: R4 fp32 (yyz2-d26u08) block 45/50 of forward 1, 149 s a block: forward 1 about 17:33 PST;
  R3 (yyz2-c21u08) block 36/50, 204 s: about 18:06 PST; twin (yyz2-c31u02) block 6/50, 327 s: about 21:24 PST.
  Watchers `t1917-r3row` (runs/7531), `t1917-r4row2`, mirrors `t1917-mir-r3b3`, `t1917-mir-r42`,
  `t1917-mir-twin` (runs/7547) alive.

### 17:27 PST 12-14: hand-off of run 7565 (waiting)

- Rows table draft: `/home/smarton/fasth3/private/t1917/ROWS.md` (R1 and R2 of lxr-fl, the embeddings rows; R3, fl107,
  fl243 and erosmax-stream marked as not yet there). The next run adds the forward-1 rows of R4 fp32 and of R3.
- result.json of run 7565: `waiting`, `retry_when` `bash tt-project/t1917/wake1917.sh 1797303000` (cap 18:50 PST).
  At 17:27 PST the probe said not yet (no `t1917-r3row.rc`, no `t1917-r4row2.rc`, no `r4-forward1.txt`).
- Exact next step: read `/home/smarton/fasth3/private/t1917/r4-forward1.txt` and the R3 forward-1 row
  (`tt-project/state/runs/7531/t1917-r3row.log`), put both in ROWS.md, say which of the three readings they fit in a
  ROWS note and a reply to ltx-rt-mac (thread e507442db34a726d, under 900 characters: check `wc -c` first), o942
  progress by 19:20 PST.

## 18:05 PST 12-14: run 7574 (updates qwait-1917-own and 7575.8)

Done in this run:
- Embeddings rows (`embrows1917.py`; file `/home/smarton/fasth3/private/t1917/j2/embeds-rows2.txt`): the CPU run has 5
  huge-norm rows (0, 34, 58, 62, 64), the device 3 (0, 58, 64); rows 34 and 62 lack it on the device (norm 283 and 250,
  row PCC 0.816 and 0.797); channel 731 holds 92.9 % of the CPU's energy. Sent: coordinator 17:51 PST, ltx-rt-mac
  247fe938b0d92913.
- yyz2-d26u08 read 17:50 PST: up 19 h 35 min, R4 fp32 alive. Quad's kill test may restart it until about 21:45 PST; after
  a restart forwards 2 to 4 begin again THERE from `/home/smarton/fasth3/data/t1917/r4/forward00.pt` only after Quad's
  free note (the coordinator passes it on).
- Cores (18:00 PST; CPU n and n+32 are sibling threads on yyz2-c21u08 and yyz2-c31u02; weka holds 1, 2):
  yyz2-c21u08: R3 on 40-63; task 1895 `ref-ex4-s45` on 8-31 (the SIBLINGS of R3's cores: never count as free) and
  `ref-ex4-s46` on 0,3-7. yyz2-c31u02: the twin on 0,3,32,35; task 1895 `ref-ex5-s45` on 4-17 and `ref-ex5-s46` on
  18-31 (forward 2 of 6 at 18:00 PST, about 7 h left). No whole free core on either box.
- fl243 (plain first + last, 243 frames): fp32 forward 1 not started. Times note 17:55 PST named a wrong place; the
  correction went 18:00 PST (`/home/smarton/fasth3/private/t1917/note-times-1803.txt`): start about 01:00 PST 12-15 on
  yyz2-c31u02 (24 cores, about 2.5 h a forward) unless the coordinator orders a pause of R3 or of a task 1895 render.
  Launch: `cpu1917.sh` with DTYPE=float32 REQ=fl FRAMES=243 SEED=42, TEXT_STATE = R4's `r4in/fl/text-state.pt`; then
  one broker job on yyz2-d30u08 for the device's 243-frame clip.
- New: `cmpfw1917.py` (one forward's rows: half and/or device free pass against fp32; on the box as `$Q/bin/`) and
  `watchfw1917.sh <r3|r4|twin> <first forward>`: waits for forward0K.pt, pulls it to
  `/home/smarton/fasth3/data/t1917/{r3,r4,r4h}`, copies it to yyz2-d30u08, compares, posts the row to the coordinator
  and ltx-rt-mac, records o942 progress. Files `/home/smarton/fasth3/private/t1917/fw-<series>-forward<K>.txt` and
  `note-fw-<series>-forward<K>.txt`.
- Detached in `tt-project/state/runs/7574/`: `t1917-fw2-r3` (R3 forwards 2-4), `t1917-fw2-r4` (R4 fp32 forwards 2-4,
  then `cmp-r4a.txt`), `t1917-fw2-twin` (the twin's forwards 1-4). The first three (`t1917-fw-*`, without `--step none`)
  hung at the occupancy gate of the project host and were stopped; a watcher that touches no device is launched with
  `ttp detach <name> --step none --idle-ok "waits on the CPU run" -- bash tt-project/t1917/watchfw1917.sh <series> <K>`.
- R3 forward 1 is still posted by `t1917-r3row` (run 7531).

Open (in order): R3 forward-1 row and the reading; the text-encoder rows of update 7575.8 (tokens at rows 0, 34, 58, 62,
64 and the ten rows; the authors' encoder alone in bf16 against fp32 and the device; note `ROWS per-forward read, text
encoder:` to the coordinator and ltx-rt-mac); the wake probe `wake1917b.sh`; R4 fed-in device job once fp32 forwards 1-4
exist (about 23:20 PST); fl243; R5 sizing; R3 pixels; table and sheet; o942 receipt.

## 18:20 PST 12-14: run 7574, after R3 forward 1 (state saved at the 5th compaction)

- R3 forward 1 row is in (posted 18:10 PST by `t1917-r3row`; `/home/smarton/fasth3/private/t1917/r3-forward1.txt`): the authors'
  bf16 transformer against their fp32 run, video model output 0.8530/0.545 (spans 0.9999, 0.8915, 0.7317, 0.9613, 0.9997);
  the device against fp32 0.8459/0.557; the device against the authors' bf16 0.9167/0.408. Sound: bf16 0.9923, device 0.9725,
  device against bf16 0.9707. Reading sent 18:14 PST (coordinator and ltx-rt-mac 9a96a2d22cecfba5): the rows fit reading (c) for
  forward 1; two rows stand apart (device against bf16 0.9167; the device's sound).
- Token rows (update 7575.8 item 2a): `tokrows1917.py`, output `/home/smarton/fasth3/private/t1917/j2/token-rows.txt`. Embedding row i
  is token i (no chat template, no special tokens added). 2288 rows = 268 text + 2020 picture rows; the tags built from the
  tokenizer equal `text_token_tags` of the fp32 run. Row 0 = id 21604 '<P', the first token of the label "<Picture 1>: "
  (6 tokens). Rows 34, 62, 58, 64 = id 151655 `<|image_pad|>`, picture 1 patches 27, 55, 51, 57 (grid row 0 column 27; row 1
  columns 13, 9, 15 of 24 x 42). Rows 1275, 1965, 1334, 1117, 1081 (and 1281, 1417) = `<|image_pad|>` of picture 2; 814 of picture 1.
- Text encoder: the device runs it in bf16 on the device (HiFi4, fp32 accumulate; `model_qwen3vl.py:215-221`,
  `loader_minimax_h3.py:163`); the authors' rig ran it in fp32 (116 s, rss 125.7 GB, peak 187 GB on a free box). Its weights are
  only on yyz2-c21u08 (`/mnt/raid/smarton/fasth3-c21u08/models/minimax-h3/text_encoder`). A bf16 pass needs a small variant of
  `ref1917.py --stage text` (`conditioner.text_encoder.to(torch.bfloat16)` after load_components, then `--stage embeds`).
- Still to do in this run: the text-encoder note, the re-pointed wake probe (`wake1917b.sh`), result.json (waiting).

## 18:50 PST 12-14: run 7574, hand-off after the 8th compaction (updates 7577.6 of 18:20 PST and 7578.7 of 18:35 PST)

Done since the 18:20 PST section (all sent, nothing to redo):
- Text-encoder note (device runs it in bf16 on the device, the authors' rig in fp32; token rows): coordinator and
  ltx-rt-mac 5f7049b3bd6857eb, 18:19 PST. Token rows: `/home/smarton/fasth3/private/t1917/j2/token-rows.txt`.
- Error-direction read of forward 1 (errdir1917.py; `/home/smarton/fasth3/private/t1917/errdir-forward1-fed.txt`):
  PCC of (bf16 - fp32) with (device - fp32) whole 0.7344; spans 0.2820 / 0.7936 / 0.7520 / 0.5955 / 0.4403; sound
  0.2846. Sent to the coordinator and ltx-rt-mac b23d6b78705c1c76 (about 18:30 PST).
- Correction in the same note: the 18:10 PST R3 forward-1 device cells came from job j1's record. With job j2a
  (`fw-r3-forward1-j2a.txt`): device against fp32 0.8478/0.553, device against the authors' bf16 0.9211/0.396,
  authors' bf16 against fp32 0.8530/0.545. The watchers use job j2a.
- cmpfw1917.py gives the final latent three ways at forward 4 (installed on yyz2-d30u08 `$Q/bin`, commit 7e7a47304b4f).
- Times note of 18:35 PST (906 characters, 6 over the limit; sent once, not resent): 01:00 PST 12-15 withdrawn; R5
  and fl243 have no start time or box. R3 forwards: 2 about 21:05, 3 about 00:00, 4 about 02:55 PST 12-15.

Update 18:35 PST (7578.7), where its items stand:
1. The authors' text encoder alone in bfloat16: RUNNING since 18:47 PST on yyz2-c21u08, CPUs 32-39, 8 threads,
   nice 19 (script `ref1917t.py` = ref1917.py with the cast and a layer timer; launcher and watcher `te1917.sh`,
   detached as `t1917-te-bf16` in run 7574; remote folder `/mnt/raid/smarton/fasth3-c21u08/cpu1917/text-lxr-fl-bf16`
   with `log`, `layers.jsonl`, `estimate.txt`, `rc`). Loaded in 23 s, cast to bfloat16, rss 62.7 GB. The script times
   layers 2 to 4 and stops itself with 76 if one pass is over 90 minutes (the watcher then sends the times note); a
   hard end at 110 minutes. On rc 0 the watcher pulls `embeds.pt` to `/home/smarton/fasth3/data/t1917/te-bf16/`.
   NEXT: copy that embeds.pt to yyz2-d30u08 (`$Q/in/te-bf16/embeds.pt`, mkdir first, `ttp copy -- rsync`), then on that
   box (nice 19, CPUs 60-63) run embrows1917.py / embcmp1917.py for device against bf16, and a bf16-against-fp32 read
   (both are plain tensors: wrap one as {"embeds": t} or pass through a 3-line variant). Device embeds and fp32 embeds:
   the files named at the top of `/home/smarton/fasth3/private/t1917/j2/embeds-rows2.txt`. Rows wanted: norms of bf16
   beside fp32 and the device at rows 0, 34, 58, 62, 64 and the ten listed rows; which <|image_pad|> rows carry the
   huge norm in each of the three; row-median PCC of bf16 against fp32 and of the device against bf16; no verdict.
   One `ROWS per-forward read, text encoder:` note to the coordinator and to ltx-rt-mac (under 900 characters).
   If the log says "again under autocast", say so in the note (mode line in the log).
2. Flash row-63 line: NOT done. Task 1870's dump under `/home/smarton/fasth3/data/t1870` (read only): find the Flash
   job where row 63 read about 17,400 on the device against 201 on CPU, rebuild its tokens as tokrows1917.py does
   (`tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I ...`, tokenizer
   `/home/smarton/models/minimax-h3/tokenizer`), say what token row 63 is and whether it is <|image_pad|>.
3. Done (01:00 PST withdrawn).

Update 18:20 PST (7577.6): items 1, 3, 4, 5 done. Open: item 2 (R5 forward 1 of the small pass fed in, fp32 and
half precision, then fl243 forward 1, on the next whole free cores: yyz2-d35u02 if the serving project names cores
after 19:30 PST; yyz2-d26u08 after Quad's free note; R3's cores after 02:55 PST 12-15; yyz2-c31u02 after task 1895's
renders, its own date 09:30-11:30 PST 12-15) and item 6 (one `ROWS per-forward read, times:` note once R5 and fl243
have a start time and a box).

R5 rig: a subagent's plan, not verified, nothing run: `R5-PLAN.md` and draft loader `v1t1917e.py` (syntax only).
Route A: authors' Diffusers transformer loaded with v1t through the tree's convert_comfy_minimax_h3.py plus a
time-path swap; device side a `fede` pass stopping after forward 1 of the small pass. Open unknowns are listed in the
plan. v1t (40,222,982,712 bytes) is only on yyz2-d30u08 (`/mnt/raid/smarton/fasth3-d30u08/models/v1/v1t.safetensors`)
and on the project host under /home/sulphur/models/v1/: a CPU host needs a copy first (ttp copy, sha256, ledger).

Wake probe: `wake1917b.sh <cap>` (tested: not-yet line, exit 1). Events and how to switch one off after handling:
`touch /home/smarton/fasth3/private/t1917/wake-state-b/seen-<event>` with event one of rc-r3, rc-r4, rc-twin,
dead-r3, dead-r4, dead-twin, twin1, mir-r3, te, dead-te, stale-<r3|r4|twin>, down-<r3|r4|twin>.

Still to come (unchanged): R4 fed-in device job once R4 fp32 has four forwards (about 23:20 PST; one broker job on
yyz2-d30u08, kit + device-lint, 600 s); the twin's rows (forward 1 about 21:24 PST); R3 forwards 2 to 4 and the final
latent three ways (about 02:55 PST 12-15), then pixels; fl243; R5; the table and the side-by-side sheet under
/home/smarton/fasth3/private/t1917/; the o942 receipt. No `done` before R1-R4 exist.

## 18:56 PST 12-14: the text-encoder run goes on; its watcher was started again

- The first watcher (`t1917-te-bf16`) ended with 3 at 18:48 PST: the launch ssh did not return within 60 s, and the
  script took that for a failed launch. The run itself was launched and goes on (yyz2-c21u08, CPUs 32-39; slice figure:
  64 layers, 4.1 s a layer, one pass about 5 min). `te1917.sh` skips the launch when `$O/launched` exists, so the same
  script runs again as `t1917-te-bf16b` (run 7574) and only watches and pulls. `wake1917b.sh` follows that name
  (commit 102e22f21e19). The old `t1917-te-bf16.rc` (3) means nothing.
- NEXT, in order: (1) the text-encoder rows from `/home/smarton/fasth3/data/t1917/te-bf16/embeds.pt` (steps in the
  section above), then `touch /home/smarton/fasth3/private/t1917/wake-state-b/seen-te`; (2) the Flash row-63 line;
  (3) the R5 rig from R5-PLAN.md, fl243, the times note once they have a box and a start time.

## Run 7581 (18:57 to about 20:57 PST 12-14): text encoder three ways, R5 staged on yyz2-d35u02

Done in this run (rows only, no verdict):
- Text encoder three ways on lxr-fl: note e92244e057da3846 (coordinator + ltx-rt-mac). Output `/home/smarton/fasth3/private/t1917/j2/te-rows.txt`.
- Flash row 63 line: note 0759abb482380099 (row 63 of the Flash voice job is an `<|image_pad|>` placeholder, picture 1 patch 51 = lxr-fl row 58).
  Output `/home/smarton/fasth3/private/t1917/j2/token-rows-flash1870.txt` (script `tokrows1870f.py`).
- Coordinator update 19:14 PST, item (1): authors' text encoder in bfloat16 on the Flash voice job's prompt (2293 rows):
  rig `ref1917v.py` (ref1917t.py + `--voice`), launcher and watcher `te1917v.sh`, run on yyz2-c21u08 CPUs 32-39 at nice 19,
  started 19:28:41 PST, folder `/mnt/raid/smarton/fasth3-c21u08/cpu1917/text-flash-voice-bf16` (ledger #10727, to 12-17).
  The first watcher `t1917-te-flash` ended with 3 ("the launch failed") though the run went on: its rc means nothing; the watcher
  was started again as `t1917-te-flashb` (run 7581). Result goes to `/home/smarton/fasth3/data/t1917/te-flash-bf16/`.
  Compare (three ways, rows 0,63,67,69,87):
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1917/terows1917.py
   /home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/p1/dump/prompt-embeds-v0.npy
   /home/smarton/fasth3/data/flash-fl-voice-cpu-ref/text-s42/text-state.pt
   /home/smarton/fasth3/data/t1917/te-flash-bf16/embeds.pt 2293 0,63,67,69,87 > /home/smarton/fasth3/private/t1917/j2/te-rows-flash.txt`
  then one note `ROWS per-forward read, text encoder (3): ...` under 900 characters to the coordinator and to ltx-rt-mac.
- R5 (ErosMax stream recipe, forward 1 of the small pass, 896x512, 243 frames, seed 42, task 1893's plan-j4 set f1 pictures and prompt):
  CPU rig `ref1917e.py` + `cpu1917e.sh` (see `R5-RIG.md`), staged on yyz2-d35u02 under `/mnt/raid/smarton/fasth3-d35u02/cpu1917`
  (`bin/{ref1917e.py, cpu1917e.sh, convert_comfy_minimax_h3.py}`, `in/eros/{prompt.txt, first.png, last.png}`, sha256 equal, ledger #10728, to 12-17).
  The serving worker there is pinned to CPUs 0,3-31 (one read, not to be repeated): no whole core lies outside its set.
  The serving project was told (note 8fa8ee6f3b5e9c7a): R5 takes 12 whole cores idle in a sample right before the start, about 21:00 PST, not before.
  Start and watch: `r5start1917.sh` detached (see below); stop: `r5stop1917.sh`.

Still running: R3 (authors' bf16, lxr-fl; yyz2-c21u08 CPUs 40-63; forwards 2/3/4 about 21:05, 00:00, 02:55 PST 12-15), R4 fp32 (fl107;
yyz2-d26u08; four forwards about 23:20 PST), R4 half-precision twin (yyz2-c31u02; forward 1 about 21:24 PST). Watchers under
`tt-project/state/runs/7574/` post their rows themselves.

Next steps after this run: R4 fed-in device job on yyz2-d30u08 once R4 fp32 has four forwards (broker, device-lint, behind task 1916);
R5 device side (not written); fl243 forward 1 and its device clip; ROWS.md and the side-by-side sheet; o942 receipt.

## 20:00 PST 12-14: run 7581, hand-off state (read this first). R5 starts 23:30 PST by a detached job

The coordinator's update of 19:36 PST wins over the lines above: R5 on yyz2-d35u02 starts **23:30 PST, not 21:00 PST**
(the serving project's note 32f237f57f82f716; our answer 4c11a0562188cf3e; times note to the coordinator sent 19:50 PST).

Done in this part:
- Text encoder (3), the Flash voice job's prompt (2293 rows), posted 19:40 PST (ltx-rt-mac note 8250cd69b8621eef). The token tags of
  the bf16 and fp32 text states are equal (checked 19:58 PST), so the rows compare like with like.
  Files: /home/smarton/fasth3/private/t1917/j2/te-rows-flash.txt, note-te-rows3.txt.
- cpu1917.sh has `STOP_AFTER=<k>` (forward 1 only for fl243; the launcher then ends with 10 and no DONE), commit 56a5ca544ecb.
- R5 + fl243 rig: `r5chain1917.sh` (on the box: R5 fp32, R5 bf16 with fp32's text state, then fl243 fp32 forward 1; `--stop <T>`
  ends it), `r5start1917.sh <epoch>` (project host, detached as `t1917-r5-start` in run 7581, pid in its .started file:
  sleeps to 23:30 PST, one box check, occupancy, staged files by sha256 against /home/smarton/fasth3/data/t1917/r5-in/stage.sums,
  12 whole idle cores from a 30 s /proc/stat sample (cores 31 down to 3), starts the chain, sends the times note, pulls each
  forward-1 file to /home/smarton/fasth3/data/t1917/r5/{fp32,bf16,fl243}/, pushes to yyz2-d30u08 `$Q/in/cpu-eros243`,
  `-bf16`, `cpu-fl243`, runs cmpfw1917.py (--rows-per-frame 448, --cond-rows rows-32256) and posts R5's half-precision row to the
  coordinator and to ltx-rt-mac (note-r5-half.txt/.id)), `r5stop1917.sh ["why"]` (ends it at once on the serving project's word,
  sets the hold file /home/smarton/fasth3/private/t1917/r5-hold), `stage1917f.sh` (the copies; done, rc 0),
  `scratch/r5test1917.sh` (dry test with stand-ins: passed 19:53 PST).
  An earlier start, if the coordinator passes on that the serving project ended sooner: `touch /home/smarton/fasth3/private/t1917/r5-go`.
  Exit codes of r5start1917.sh: 0 all pulled; 20 box silent; 21 a live stream held it 30 min; 22 a staged file differs;
  23 fewer than 12 whole idle cores; 24 launch failed; 30 its 10 h limit; 31 chain gone; else the chain's code.
- Ledger: #10731 (yyz2-d35u02, expires 12-17), #10732 (yyz2-d30u08 compare inputs, expires 12-17); earlier #10727, #10728.
- Staged on yyz2-d35u02 under /mnt/raid/smarton/fasth3-d35u02/cpu1917: bin/r5chain1917.sh, bin/cpu1917.sh (new), in/fl/text-state.pt
  (R4's text state, sha256 33ae6974...; hashed there only at the start).
- wake1917b.sh: events rc-r5 / dead-r5 on tt-project/state/runs/7581/t1917-r5-start.{rc,started}; twin1 switched off.

Times told (19:50 PST): R5 fp32 forward-1 file about 01:00 PST 12-15, bf16 and the half-precision row about 02:30 PST,
fl243 forward-1 file about 05:30 PST (estimates: no earlier run of this rig). R4 fp32 four forwards about 23:46 PST
(forward 2 took 7519 s at host load 55). R3 forwards 2/3/4 about 21:05, 00:00, 02:55 PST. R4 half-precision bar forward 1 about 21:24 PST.

Exact next steps (next wake, by `bash tt-project/t1917/wake1917b.sh <cap>`):
1. rc-r4 (watcher r4 ended with 0, about 23:46 PST): R4's fed-in device job on yyz2-d30u08 through its broker (device-lint first,
   behind task 1916's jobs, at most 600 s), then its compare and the `ROWS per-forward read R4 fed-in` note. `touch .../wake-state-b/seen-rc-r4`.
2. rc-r5 = 0: R5's CPU row is posted. Not done and not written: R5's device side (drive1917e.py / job1917e.sh, arm `fede`,
   CPU=$Q/in/cpu-eros243) and fl243's device job (one broker job) with its compare against $Q/in/cpu-fl243/forward00.pt.
   rc-r5 20 to 24: R5 follows R3's cores on yyz2-c21u08 (CPUs 40-63, free about 02:55 PST): stage the same files there and run
   r5chain1917.sh by hand with that box's T, LANE and VENV.
3. When R3 has four forwards: the final latent three ways. Then ROWS.md + the side-by-side sheet under /home/smarton/fasth3/private/t1917/,
   `ttp obligation receipt o942`, hand off done. Budget left for the task at 20:00 PST: about $34.

## 20:02 PST 12-14: run 7581 hand-off (read this first; it follows the 20:00 PST section)

Three detached jobs post rows by themselves; the task wakes only on an error or for the table.
- `t1917-r4b` (run 7581, `sendr4b.sh`): waits for watcher r4 (`runs/7574/t1917-fw2-r4.rc` = 0, about 23:46 PST), links
  `$Q/in/cpu-fl107 -> r4cmp` on yyz2-d30u08, sends device job r4b (`job1917.sh fl2v=fed fl 107 6.0`, kit, behind task
  1916's jobs), compares the four forwards (cmpfw1917.py `--dev out/r4b/fed-fl2v.pt`) and posts
  `ROWS per-forward read R4 fed-in` to the coordinator and ltx-rt-mac. Files `private/t1917/r4b-forward{1..4}.txt`,
  `note-r4b.txt/.id`. Codes: 4 no forward files, 5 watcher r4 failed, 6 device job failed, 7 no row, 75 wait ran out.
  Untested path: `fed` on req fl. If code 6: read `$Q/out/r4b/job.log` on yyz2-d30u08, fix, `rm tt-project/t1917/broker/r4b.rec`, start it again.
- `t1917-r5-start` (run 7581): R5 fp32, R5 bf16, fl243 forward 1 on yyz2-d35u02 from 23:30 PST (20:00 PST section).
- Watchers r3, r4, twin (run 7574) as before.
- Wake probe `wake1917b.sh <cap>` now wakes on: a watcher or sender ending with a code other than 0 or gone with no
  code; a stale CPU run or a box down; the table moment (watcher r3 and sender r4b both ended, about 02:55 PST 12-15); the cap.
  A watcher that ends with 0 no longer wakes (its rows are posted).
- Ledger #10733 (yyz2-d30u08: the link and out/r4b, expires 2026-12-17).

Next run (the table wake, about 03:00 PST 12-15):
1. `tp-commit --check`; read `runs/7581/t1917-r4b.log`, `t1917-r5-start.log`, `runs/7574/t1917-fw2-{r3,r4,twin}.log` (tails only).
2. Write `/home/smarton/fasth3/private/t1917/ROWS.md`: one table of all rows (R1 free, R2 fed in, R3 half bar with the final
   latent three ways, R4 free / fed in / half bar, text encoder three ways on both prompts, R5 half bar if posted) from the
   `note-*.txt` and `fw-*-forward*.txt` files in `private/t1917`, and the side-by-side sheet; the reading (which of the
   three readings each row fits), no verdict. Post it; `ttp obligation receipt o942`.
3. Hand off `done` with `continue:` follow-ups for what the budget does not cover: R5's device side (drive1917e.py and
   job1917e.sh are not written; arm `fede`, CPU files `$Q/in/cpu-eros243`), fl243's device job and row
   (`$Q/in/cpu-fl243/forward00.pt`, `job1917.sh fl2v=first,fed fl 243 6.0`), and closing the ledger entries.
Stop R5 at once on the serving project's word: `bash tt-project/t1917/r5stop1917.sh`. Earlier start on the coordinator's
word: `touch /home/smarton/fasth3/private/t1917/r5-go`.

## Run 7596 (21:09 PST 12-14 on): R5's and fl243's device side

Done: wake probe fix (307955b5caf0); the four /tmp files removed (coordinator's order of 21:19 PST: nothing in /tmp,
every hand-off lists each path written outside the task folder); progress note and obligation progress at 21:20 PST
(next by 23:20 PST).

`drive1917e.py` (c89e0cb0638d; a copy of drive1917.py with edits): T1917_MODEL lx|v1t (v1t: task 1886's weight-cache
guard, `create_pipeline`, serving's ladder), T1917_REQ eros (the fl request + serving's stream request keys, set right
before the pipeline call), loads only the forwardNN.pt that exist, records and feeds only in the first `_denoise` call
of a request (a two-pass request calls it three times), lends the CPU's prompt rows to a first-stage call in fede, ends
a pass by itself at a forward boundary when under T1917_STEP_MARGIN s (45) are left before its deadline
(`cut-<pass>-<arm>.pt`, file `cut-<arm>`, rc 0), and ends a fed pass after the last forward the CPU has a file for
(T1917_STOP_FED=1; the process ends there, so a fed pass with fewer than 4 CPU files goes last in its arm).
`job1917e.sh` (same commit): job1917.sh for it; `T1917_MODEL=v1t` takes serving's load keys
(tt-project/t1886/eros1886.sh:206-214), arm name `v1t*`, REQ `eros`; CPU folder `$Q/in/cpu-<REQ><FRAMES>`.
Staged 21:32 PST on yyz2-d30u08 (sha256 equal): `$Q/bin/{drive1917e.py,job1917e.sh,cmpfw1917.py}`, `$Q/in/eros/{prompt.txt,
first.png,last.png}`; made there: `$Q/in/cpu-eros243`, `$Q/in/cpu-fl243` (r5start1917.sh's watcher fills them and
`in/cpu-eros243-bf16` with forward00.pt; marker files /home/smarton/fasth3/data/t1917/r5/{fp32,bf16,fl243}.ok).
`sendr5.sh a|b|c` (5374a85037fb): a = job r5a (v1t free, the first device run of drive1917e.py); b = waits for fp32.ok,
pulls embeds.pt from yyz2-d35u02, job r5b (v1t fede), compare with `--rows-per-frame 448 --cond-rows dev`, posts;
c = waits for fl243.ok, job r6a (`fl2v=fed+fl2v-free=free fl 243 6.0`), compares forward 1, posts.
wake1917b.sh wakes on a non-zero rc of t1917-r5a/-r5b/-r5c (run 7596).
A failed job costs a broker reset and a 4-minute hold of the box: read `$Q/out/<tag>/job.log` and the run log beside it
before sending again (`rm tt-project/t1917/broker/<tag>.*` first: a tag with a record is not sent again).

## 21:46 PST 12-14, run 7596, second part: r5a ran, the sheet, the table wake

- Job r5a (broker job 472 on yyz2-d30u08): code 0, 79 s. The v1t path of drive1917e.py is proven on the device: the
  ladder is applied (added 48, rungs 74), the small pass has 896 condition rows + 32,256 target rows and 4 forwards,
  then two denoise calls at full size (74,592 rows each); decode [243, 1152, 1344]. Files: `$Q/out/r5a/` (done-v1t,
  frames-v1t.npy 376 MB, free-v1t.pt, job.log, rows.jsonl); rows here: /home/smarton/fasth3/private/t1917/r5a-rows.txt.
- Sheet (264eedac53f5): `sheet1917.py` (the tool, staged at `$Q/bin/`), `sheet1917.sh` (the runner: copies R3's frames
  once its decode is done, builds the sheet and the window sheet on the box at nice 19 on CPUs 60-63, pulls them).
  Two-column sheet written 21:43 PST: /home/smarton/fasth3/private/t1917/sheet-lxr-fl.jpg, sheet-lxr-fl-window.jpg,
  sheet-lxr-fl.txt (device against fp32, luma: frame 0 42.47 dB, 8 24.22, 24 17.30, 60 14.15, 120 14.15, 180 24.49,
  234 29.61, 242 43.01). Viewed: colours right, both clips sharp and whole; the middle differs in motion (the device's
  camera moves in at frames 60 and 120).
- `sheetwait1917.sh`: detached as `t1917-sheetw` (run 7596). Waits (a check every 300 s, cap 12 h, then code 75) for
  R3's `cpu.mp4` and 243 PNG frames on yyz2-c21u08, then runs sheet1917.sh: the third column (half precision) and
  `pix-r3-half.txt` (half precision against fp32 in pixels). R3's decode follows its forward 4 (about 02:55 PST 12-15).
- `wake1917b.sh`: a non-zero rc of t1917-sheetw wakes too; the table event now waits for R3's watcher, r4b AND the
  sheet waiter. Probe: `bash tt-project/t1917/wake1917b.sh 1797336000` (cap 04:00 PST 12-15).
- ROWS.md (/home/smarton/fasth3/private/t1917/ROWS.md, 78 lines at 21:45 PST) has: lxr-fl R1, R2, embeddings, the R3
  table (forwards 1 and 2), the sheet section, the fl107 table (device forwards 1-3, half bar forward 1), fl243 and
  erosmax-stream as "what runs". Missing: the reading section, the text-encoder rows, R3 forwards 3-4 and the final
  latent three ways with pix-r3-half.txt, R4 forward 4 and fed in, R5 rows, the three-column sheet.
- Rows posted since the last section: R4 forward 3, device against fp32 0.9921 / 0.125 (input 0.9998 / 0.022, sound
  0.9589 / 0.287), 21:44 PST.
- Box seconds: send.sh `collect` books each broker job's row itself (r5a is booked); the senders need no line of
  their own.

Next step (the table wake, when the probe passes, about 03:00-04:00 PST 12-15):
1. Tails of `tt-project/state/runs/7574/t1917-fw2-{r3,r4,twin}.log`, `runs/7581/t1917-{r5-start,r4b}.log`,
   `runs/7596/t1917-{r5b,r5c,sheetw}.log` (10 lines each) and the files under /home/smarton/fasth3/private/t1917/.
2. Finish ROWS.md: R3 forwards 3-4 and the final latent three ways (device/fp32, half/fp32, device/half), the pixel
   row of pix-r3-half.txt beside the device's 16 dB, R4 forward 4 and its fed-in rows, R5 rows (r5b; the half-precision
   row of the CPU chain), the three-column sheet; then the reading: for each job which of the three readings its rows
   fit (one forward is off / the error builds / as far in the authors' own half precision). No verdict of ours.
3. Post: `ttp note "ROWS per-forward read ..."`, the rows-only reply to ltx-rt-mac
   (`ttp note --reply e507442db34a726d`), `ttp obligation receipt o942`; hand off done with all eight cells in `cells`
   or `cells_unrunnable`, or `continue:` follow-ups for what still runs (fl243's fp32 file about 05:30 PST then job
   r6a; R4's half-precision twin forwards 2-4 about 10:50 PST; closing the ledger entries).

## Run 7630 (01:10 to about 01:30 PST 12-15): the route is down, the R5 input-row answer, the feed check

- The route from the project host to every yyz2 box (the access bridge, loopback forwards kept by the user's Mac)
  is down since between 00:41 and 00:55 PST 12-15 ("Connection refused ... route (bridge or tunnel) down"; checked
  01:13, 01:16, 01:20 PST). Not ours to repair: no tunnel, login, key or retry loop of our own. The CPU runs go on on
  their boxes; all watchers here are alive and take up when it is back. The wake that woke this run was `down-r3`.
- Coordinator's update on R5 (job r5b): its "input" row (-0.0001 / 1.414) is `rec["x"]`, which `drive1917e.py` takes
  BEFORE the feed: at forward 1 the device's own start noise, and the R5 CPU run has its own noise. The feed ran by the
  log (fed_forwards 1, prompt rows 0.999979) but no readback was on record. Answer posted to the coordinator 01:16 PST
  (`note-r5-input-answer.txt`) and to ltx-rt-mac 01:24 PST (`note-r5-input-mac.txt`, id 2e416ff768cf06cd).
- `drive1917e.py`: new `fed_check` in the pass row: after `held.update` the held video and sound rows are read back
  and set against the CPU's rows as bfloat16 (pcc, rel_rms, equal, rows, sha_held, sha_cpu), one entry per fed forward.
  The copy on yyz2-d30u08 (`$Q/bin/drive1917e.py`) is the old one until `sendr5d.sh` stages it (sha256 checked).
- `sendr5d.sh`: detached as `t1917-r5d` (run 7630; log and rc `tt-project/state/runs/7630/t1917-r5d.{log,rc}`). Waits
  for the route (cap 8 h from 01:15 PST, then code 75), stages the driver, waits for two broker reads 40 s apart with
  no task-1916 job, sends job r5d (r5b again) through the broker, compares, and posts "ROWS per-forward read R5 feed
  check: ..." to the coordinator and ltx-rt-mac (`note-r5d.txt`, `note-r5d.id`): "the feed took" when both PCC >=
  0.9999, else "THE FEED DID NOT TAKE" (then the r5b row does not stand: rerun or explain). Codes 4, 6, 7 wake.
  Job r6a (fl243, by `sendr5.sh c`) uses the same staged driver, so its row carries the check too once r5d went first.
- `beat1917.sh`: detached as `t1917-beat` (run 7630; pid in `runs/7630/t1917-beat.started`). Every 100 minutes (first
  about 03:03 PST) it posts "ROWS per-forward read, progress: ..." with no model run: which boxes answer, which awaited
  rows are on the project host, how many watchers live; and `ttp obligation progress o942`. Ends after 10 h, or once
  `/home/smarton/fasth3/private/t1917/beat.stop` exists, or once every watcher has ended. A run that posts its own
  notes may stop it by that pid.
- `wake1917c.sh <soft cap> <hard cap>`: calls wake1917b.sh (no cap) and adds the r5d sender (error codes, gone), a
  "feed did not take" event, the `all` event (every watcher and sender ended: the full table) and the caps. The soft
  cap wakes only once the route has answered for 40 minutes. Switched off in this run: `seen-down-r3`, `seen-down-r4`,
  `seen-down-twin` (the route is known down). Probe: `bash tt-project/t1917/wake1917c.sh 1797334800 1797355200`
  (soft 03:40 PST, hard 09:20 PST 12-15).
- Watcher deadlines if the route stays down: `sendr5.sh c` 07:36 PST (then code 75: start it again with a longer
  WAIT_S), sheet waiter 09:44 PST, row watchers r3 and twin 12:03 PST, r5d sender about 09:15 PST.
- ROWS.md (state of 01:25 PST 12-15, 190 lines) now has: R3 forward 3 three ways (video and sound), fl107 free forward 4
  with the final latent, fl107 fed in forwards 1-4 (job r4b), the ErosMax stream forward-1 row (job r5b) with the
  note on its input row, the reading of 01:25 PST. Still missing: R3 forward 4, the final latent three ways,
  pix-r3-half.txt and the sheet's third column; R5's half-precision bar (`note-r5-half.txt`) and feed check
  (`note-r5d.txt`); fl243 (job r6a); fl107's half-precision forwards 2-4 (twin, about 10:50 PST).
- Notes of this run: 01:16 PST R5 input-row answer; 01:17 PST times note (route down, told times shift by the
  outage; R3's block pace on yyz2-c21u08 had not slowed: 207-231 s a block at 00:41 PST).

Next step (when the probe passes):
1. `tail -5 tt-project/state/runs/7630/t1917-{r5d,beat}.log`, then the 10-line tails of `runs/7574/t1917-fw2-{r3,twin}.log`,
   `runs/7596/t1917-{r5c,sheetw}.log`, `runs/7581/t1917-r5-start.log`; `ls -t /home/smarton/fasth3/private/t1917 | head -20`.
2. Put into ROWS.md what arrived (the list of "still missing" above), each with its file; bring the reading up to
   date (three readings per job, no verdict). If `note-r5d.txt` says the feed did not take: say so plainly in the next
   ROWS note and rerun the row.
3. Post the ROWS note(s) and the rows-only reply to ltx-rt-mac (`ttp note --reply e507442db34a726d`, under 900
   characters, "[Authored by AI]"). When R1-R4 are whole (R4 needs the twin's forwards 2-4): `ttp obligation receipt o942`,
   `touch /home/smarton/fasth3/private/t1917/beat.stop`, hand off done with the eight cells, or `continue:` follow-ups.

## Run 7644 (03:49 to about 04:15 PST 12-15): the wait made patient (read this first)

Woken by a false "copy job of R3's state ended with 0": snapmir1917.sh took a cut copy of `mirror/r3b/forward03.pt`
(3,342,336 of 57,496,751 bytes) for the whole file. No new row since 01:25 PST. The route to every yyz2 box opened
only for minutes (about 02:01-02:10 and 03:41 PST), down again at 04:02 PST ("the loopback forward refused"). R3's
forward 4 ended on yyz2-c21u08 about 02:47 PST by its pace; `forward03.pt` and `final-latent-video.pt` are not here.

What changed (all in tt-project/t1917/):
- `watchfw1917b.sh <r3|twin> <K0>`: patient form of watchfw1917.sh. Poll 30 s; pull with
  `rsync --partial-dir=.part` (a cut copy is kept and resumed; the file gets its name only when whole), sha256 of the
  box read once into `<local dir>/.sum-<file>`; forward 4 pulls the final latent first. After the pull it reads half
  precision against fp32 on the project host (`fasth3-cpu python -I cmpfw1917.py --ref <fp32> --half <bf16> --k K`;
  fp32 of lxr-fl: /home/smarton/fasth3/data/t1542/ref-lxr-fl-s44, of fl107: /home/smarton/fasth3/data/t1917/r4) and
  posts that row (`$P/note-fw-<ser>-forward<K>-local.{txt,id}`, `$P/fw-<ser>-forward<K>-local.txt`). Then the copy to
  yyz2-d30u08 and the three-way row there as before (`$P/note-fw-<ser>-forward<K>.txt`). Each step until it passes or
  WAIT_S (33600 s, so about 13:21 PST) is over: code 75.
- Old watchers t1917-fw2-r3 and t1917-fw2-twin (run 7574) stopped with `ttp detach --stop` (rc 137, expected).
  New: `7644/t1917-fw3-r3` (K0 3, pid 3911542) and `7644/t1917-fw3-twin` (K0 1, pid 3913373).
- `beat1917.sh` fixed (it died at 03:02 PST: "LIVE: unbound variable"); runs as `7644/t1917-beat3` (pid 191816;
  beat2 was stopped for a second fix: a waiter's 75 with a live restart job reads "not yet"), a progress note every
  100 minutes (first about 05:46 PST), ends after 10 h or on `touch /home/smarton/fasth3/private/t1917/beat.stop`.
- `again1917.sh <stem> <until> <command...>`: the same restart for the feed-check sender (`7644/t1917-r5d2`, pid 97191,
  behind 7630/t1917-r5d, cap 09:15 PST) and the sheet job (`7644/t1917-sheetw2`, pid 98354, behind 7596/t1917-sheetw,
  cap 09:44 PST): on 75 only, the same command again with a wait until 13:20 PST. sendr5d.sh sends no second job: it
  ends with 75 only before its send, and `broker/r5d.rec` guards the rest.
- 7547/t1917-mir-twin (the mirror of the twin's block state, 794 MB a pull, last good 00:36 PST) stopped with
  `ttp detach --stop`: in route windows of minutes it could not end a pull and took the lane from the 26 MB
  forward files. The twin's run on yyz2-c31u02 has no fresh state copy here; its box holds its own checkpoints.
- `r5c2.sh` (`7644/t1917-r5c2`, pid 3914765): when the fl243 sender r5c (run 7596) ends with 75 at 07:36 PST it
  starts `sendr5.sh c` again with a wait until 13:20 PST; any other code of r5c is its own code.
- `wake1917d.sh <soft> <hard>`: the wake probe now. New events: `rc-fw3-r3`, `dead-fw3-r3`, `rc-fw3-twin`,
  `dead-fw3-twin`, `rc-r5c2`, `dead-r5c2`, `rc-r5d2`, `dead-r5d2`, `rc-sheetw2`, `dead-sheetw2`, `r3f4` (R3 forward 4 posted three ways, or half against fp32 posted 45
  minutes ago), `all2`; then it runs wake1917c.sh. Switched off in wake-state-b (seen files): mir-r3, rc-r3, dead-r3,
  rc-twin, dead-twin, table, all, stale-r3, rc-r5c, dead-r5c, rc-r5d, dead-r5d, rc-sheetw, dead-sheetw.
- Still alive from earlier runs: 7581/t1917-r5-start, 7596/t1917-r5c (cap 07:36 PST), 7596/t1917-sheetw (cap
  09:44 PST), 7630/t1917-r5d (cap 09:15 PST); each cap ends in 75 and its restart job takes over.
- Notes: 04:04 PST times note (`$P/note-times-7644.txt`). ROWS.md has a state note of 04:05 PST.

Next step (when the probe passes):
1. `for n in fw3-r3 fw3-twin r5c2 r5d2 sheetw2 beat3; do tail -3 tt-project/state/runs/7644/t1917-$n.log; done`, the tails of
   `runs/7596/t1917-{r5c,sheetw}.log` and `runs/7630/t1917-r5d.log`; `ls -t /home/smarton/fasth3/private/t1917 | head -20`.
2. Event r3f4: put R3 forward 4 (and the final latent, three ways) into ROWS.md, bring the reading up to date (three
   readings per job, no verdict), `touch wake-state-b/seen-r3f4`. The pixel row of R3's decode (`pix-r3-half.txt`) and
   the sheet's third column come from sheetwait1917.sh when yyz2-c21u08 answers.
3. The hard cap of the wait is 11:30 PST (the twin's forward 4 is due on its box about 11:05 PST): then write the
   table with what is here; a row still out goes on waiting until at most 13:20 PST (the restart jobs' cap).
4. When R1-R4 are whole (R4 needs the twin's forwards 2-4, forward 4 due about 11:05 PST on its box): final ROWS.md,
   ROWS note(s), rows-only reply to ltx-rt-mac, `ttp obligation receipt o942`, `touch .../beat.stop`, hand off done
   with the eight cells or `continue:` follow-ups. Due 14:00 PST 12-15.

## Run 7650 (04:22 to about 04:50 PST 12-15): R3 whole in the latent, the R5 feed check, the sheet job made passable (read this first)

Woken by event r3f4. The route answered for all four boxes from about 04:20 PST.

Read and written into `/home/smarton/fasth3/private/t1917/ROWS.md` (237 lines; the copy from before this run is
`ROWS.md.before-7650`; the edit script is `tt-project/t1917/tmp/rows7650.py`):
- R3 forward 4 and the final latent, three ways (`$P/fw-r3-forward4.txt`; to ltx-rt-mac 94b91a7020f517b2):
  half | device | device against half: forward 4 0.8767 | 0.8782 | 0.9308; final latent 0.7517 | 0.7538 | 0.8634.
- fl107 half bar forward 2 (`$P/note-fw-twin-forward2.txt`; c9e4e4e8d22782f5): 0.9964 | 0.9933 | 0.9922.
- R5 half bar (438ccac271fd3116): 0.9989 / 0.046; device against half 0.9942 / 0.107 (`$P/r5d-threeway.txt`, read by
  hand over ssh on yyz2-d30u08 with cmpfw1917.py).
- R5 feed check: broker job 500 (job r5d, RC 0) has `fed_check` in its pass row (video 32,256 rows and sound 810
  rows bit-equal, sha d8dcba9fca1b3f5e and ea75c88f05b409b8 on both sides). The sender `sendr5d.sh` ended with 7 and
  posted a wrong hosts note at 04:24 PST ("no fed_check in the pass row"): its copy of the rows file was cut at
  2,512 bytes. Posted by hand: `$P/note-r5d.txt` (ROWS note; to ltx-rt-mac f80f4a9033bfc628).
- The reading in ROWS.md is rewritten (state of 04:40 PST): (a), (b), (c) per job, no verdict.

The sheet job: R3's run on yyz2-c21u08 ended 04:05 PST with 243 frames, but wrote no `cpu.mp4` (its box has no clip
writer: run.log says "no clip written here (FileNotFoundError...)" and then "done:"). `sheetwait1917.sh` and
`sheet1917.sh` waited for `cpu.mp4`, so they could never pass.
- `sheet1917.sh` line 32 now also takes `grep -q ' done: ' $SD/run.log` for the end of the decode.
- `sheetnow1917.sh <until>` (new; `7650/t1917-sheet3`, cap 11:20 PST): runs sheet1917.sh every 60 s until it gives
  the sheet with the half-precision column, then posts R3's pixel row (`$P/note-pix-r3.txt`, the reply id in
  `$P/note-pix-r3.id`) as a ROWS note and in ltx-rt-mac's thread, and an o942 progress line. Codes 0 / 5 / 6 / 75.
- Stopped with `ttp detach --stop`: 7596/t1917-sheetw and 7644/t1917-sheetw2 (rc 137, expected).
- Seen files set in `$P/wake-state-b`: rc-sheetw2, dead-sheetw2, rc-r5d2, dead-r5d2, r3f4.

Times at 04:24-04:26 PST: the twin on yyz2-c31u02 at forward 3 block 26 of 50, about 330 s a block (box load 33-36
from task 1895's renders; no idle cores to widen it): forward 3 about 06:36 PST, forward 4 about 11:11 PST. fl243's
fp32 forward 1 on yyz2-d35u02 at block 22 of 50, 204 s a block: file about 06:02 PST, then the watcher pulls it,
sender r5c (run 7596; restart r5c2 until 13:20 PST) sends device job r6a: row about 06:20 PST. Times note posted
04:32 PST.

The sheet job ended with 0 at 04:37 PST: sheet with three columns, `$P/pix-r3-half.txt`, the pixel row posted
(`$P/note-pix-r3.txt`; to ltx-rt-mac 6d92c1f77d1fba64) and in ROWS.md (`tmp/rows7650b.py`). R1, R2, R3 are whole.

Alive: 7644/t1917-fw3-twin (pid 3913373), 7596/t1917-r5c with 7644/t1917-r5c2,
7644/t1917-beat3 (progress note every 100 minutes; ends on `touch /home/smarton/fasth3/private/t1917/beat.stop`).

Wake probe now: `bash tt-project/t1917/wake1917e.sh 1797363900` (hard cap 11:45 PST): wakes when fw3-twin, r5c2 or
sheet3 ends with a code other than 0 or is gone, when all three have ended, or at the cap. Events `e-rc-<job>`,
`e-dead-<job>`, `e-all` (seen files in `$P/wake-state-b`).

Next step (when the probe passes):
1. `tail -3` of `runs/7644/t1917-{fw3-twin,r5c2}.log`, `runs/7596/t1917-r5c.log`, `runs/7650/t1917-sheet3.log`;
   `ls -t /home/smarton/fasth3/private/t1917 | head -20`.
2. Into ROWS.md: the twin's forwards 3 and 4 with the final latent (`$P/note-fw-twin-forward3.txt`, `-forward4.txt`,
   `fw-twin-forward<K>.txt`), the fl243 rows (r6a; `$P/r6a-*`, the note the sender posts), R3's pixel row
   (`$P/pix-r3-half.txt`) and the sheet's third column if not in yet; the reading for fl107 (is the build the job's own
   in half precision: device against the bar at forwards 3-4 and the final latent) and fl243.
3. A job that failed: read its last 20 log lines and first error line; a route failure goes back to a patient
   detached wait (no model retry loop), anything else is fixed in the driver.
4. When R1-R4 are whole: final ROWS note(s), rows-only reply to ltx-rt-mac (`ttp note --reply e507442db34a726d`),
   `ttp obligation receipt o942 "<evidence>"`, `touch /home/smarton/fasth3/private/t1917/beat.stop`, hand off done
   with the eight cells (or `cells_unrunnable` / `continue:` follow-ups). Due 14:00 PST 12-15.

## Run 7674 (12-15, from about 10:25 PST)

State at 10:55 PST:
- yyz2-d30u08 and yyz2-d35u02 are gone for good (owner's word, message id 6290): no connection of any kind, no host key. The
  device pass files that were only there (`out/r4a/free-fl2v.pt` among them) are lost: no new device-against-half cell without
  a device rerun (name it in the hand-off, do not start it: r4a again, plain LightX2V first + last, 107 frames, seed 42, free
  pass, under 600 s, on a broker box after staging tree, weights and a warm kernel cache).
- fl107 half-precision twin (R4 bar): forwards 1-3 done, rows in `$P/ROWS.md` (forward 3: half 0.9955 / 0.095, device against
  half 0.9909 / 0.135). The run on yyz2-c31u02 was cut 10:23 PST by Quad's reboot in forward 4 at block 40 of 50.
  - `$D/r4h/forward00-02.pt`: the states after forwards 1-3 (project host).
  - `$D/r4h/block-ckpt.pt`: c31u02's block 40 of forward 4 (saved 10:18 PST), pulled 10:47 PST, sha256
    f272474821b2e964afe02a7648a0578c9798545e8a78cfcecfbc0da9b2719b05 equal to the box's. Logs: `$D/r4h/c31-logs/`.
  - A restart of mine ran on yyz2-d26u08 10:37-10:49 PST (patched rig `ref1917c.py` + `cpu1917c.sh`, env `r4h-d26.env`,
    `--adopt-saved-input 2016` because the picture tokens differ between boxes by 2.3e-6). Task 1895's ex2 renders came
    onto the same cores 10:39 PST, so I paused it with the stop file at forward 4 block 10 (rc 75; state in
    `yyz2-d26u08:/home/smarton/fasth3-t1917/ref-fl107-s42-bf16/`; stop file removed). Nothing of mine runs there.
    Do not start it again while task 1895's renders hold those cores (update of 10:46 PST: only on free physical cores
    that slow no other FastH3 render; never both boxes).
- Update of 10:46 PST (binding): no CPU job on yyz2-c31u02 before the coordinator passes on Quad's free note (window about
  10:25-12:30 PST; a box that answers ssh is not free). Inside the window only file copies of my own state and logs.
  Restart there right after the free note, on the cores the run had before, from the block-40 state (10 blocks, about
  325 s each = about 55 min); then pull forward03.pt and final-latent-video.pt, compare on the project host
  (`cmpfw1917.py --ref $D/r4 --half $D/r4h --k 3`, `cmpcpu1917.py --ref $D/r4 --half $D/r4h`), a ROWS note, the same rows
  to ltx-rt-mac (`ttp note --reply e507442db34a726d`), then hand off. Not free by 13:30 PST or the restart fails: a
  ROWS note with the new time. From the forward-3 state alone it is 50 blocks, about 4.5 h.
- The correctness item goes to ltx-rt-mac before 14:00 PST with every row in hand, naming the bar still to come.
- Notes sent this run: `ROWS t1917 twin cut:` and `ROWS t1917 boxes:` (10:42 PST), `ROWS t1917 twin cut:` (10:51 PST, the
  new plan), the `update:` ack (10:53 PST).
- The sheet `$P/sheet-lxr-fl.jpg` already has the third column (half precision): no rebuild.
- `watchd26-1917.sh` (watcher for the d26 run) ended with 3 when the render was paused: not in use now.

### Run 7674, hand-off state (about 11:00 PST): EXACT NEXT STEP

- Sent 10:54 PST to ltx-rt-mac (thread e507442db34a726d): the correctness item with every row in hand, three notes
  f669e1414fc384c1 (lxr-fl), ee3a6443625b40ac (fl107, names the bar to come), c24597dd47752f64 (fl243, ErosMax stream,
  the lost device files). Texts: `$P/note-item{1,2,3}.txt`. `$P/ROWS.md` is at the state of 11:00 PST; the two open cells
  carry the markers `<!--R4H_FORWARD4-->` and `<!--R4H_FINAL-->`.
- Waiting for the coordinator's spec update that passes on Quad's free note for yyz2-c31u02. Nothing of mine runs on any
  box. When the update is there:
  1. `FREE_NOTE="<id or time of the passed-on note>" bash tt-project/t1917/restart-c31.sh` (dry run 10:57 PST: no render
     of ours on the box, 3 saved forwards, block state sha256 equal). It starts remote detach `t1917-r4-bf16c`; the log
     should say "goes on after block 40 from block-ckpt.pt". 10 blocks at about 325 s = about 55 min.
  2. `ttp detach --step none --idle-ok "waits on the CPU run on yyz2-c31u02" t1917-watchc31 -- bash tt-project/t1917/watchc31-1917.sh`
     (pulls forward03.pt and final-latent-video.pt, compares on the project host, posts both rows to the coordinator and
     to ltx-rt-mac, records progress on o942).
  3. One `ROWS t1917` note with the start time and the row time; hand off `waiting` on the watcher's rc
     (`ttp detach --check <run dir>/t1917-watchc31.rc`).
  4. When the rows are in: fill the two marked cells of `$P/ROWS.md` (forward 4: "PCC / rel RMS (spans); input ...";
     final latent), the reading's fl107 bullet (last step and final latent against the bar), then hand off `done`.
- No free note by 13:30 PST, or the restart fails: a `ROWS t1917` note with the new time (from block 40 about 55 min
  after the start; from the forward-3 state alone 50 blocks, about 4.5 h).
- The probe of the wait: `bash tt-project/t1917/wake1917f.sh` (passes at 13:30 PST 12-15; starts nothing).

## Run 7680 (12-15, from 11:08 PST)

- 11:10 PST: sent the coordinator's yes for an 11:05 PST window to Quad (c3723b73b8a30e9f, by the 10:55 PST update); the
  11:11 PST update made it void (Quad's free note 9cd6e51f309d11f3: window ended 10:55 PST, no more reboots today), so I
  voided it with reply e55aa033286d9964 (the coordinator's note 9773dd1f7047211a stands).
- 11:12 PST: `restart-c31.sh` started remote detach `t1917-r4-bf16c` on yyz2-c31u02 (block state sha256 equal). Log:
  11:15:33 PST "forward 4: goes on after block 40 from block-ckpt.pt". 10 blocks at about 330 s: forward 4 ends about
  12:10 PST. Nothing of mine on yyz2-d26u08 (the paused copy had exited at 10:49 PST).
- 11:14 PST: watcher `t1917-watchc31` (run dir 7680: `t1917-watchc31.log`, `.rc`) pulls forward03.pt and
  final-latent-video.pt, compares on the project host, posts both rows to the coordinator and to ltx-rt-mac (the
  final-latent post names the two device-against-half cells as not made and what one rerun would need), records
  progress on o942. Note `ROWS t1917 restart:` sent 11:15 PST (rows 12:20 PST, at the latest 12:40 PST).
- EXACT NEXT STEP when the watcher's rc is there:
  rc 0: read `$P/fw-twin-forward4-local.txt` and `$P/fw-twin-final-local.txt`; fill the cells of `$P/ROWS.md` marked
  `<!--R4H_FORWARD4-->` and `<!--R4H_FINAL-->` and the reading's fl107 bullet; `ttp obligation receipt o942 "<evidence>"`;
  `touch /home/smarton/fasth3/private/t1917/beat.stop`; `tp-commit --check`; hand off `done` with the eight cells
  (`message` = the answer for the chat: rows, the reading, paths, note ids).
  rc 3 (render ended without the file) or 75 (watch over) or 4: read the remote log's last 20 lines and first error
  line; a `ROWS t1917` note with the new time; restart from the newest saved block with `restart-c31.sh` after
  refreshing `$D/r4h/block-ckpt.pt` and its `.sum-` file if the box has a newer block state.
  If the box went down: `ROWS t1917` note at once, then restart from the newest saved block when it answers.
- Do not start the r4a device rerun (update of 10:55 PST); ltx-rt-mac says if it wants it.

## Run 7687 (12:13-12:25 PST 12-15): closed, hand-off done

- Woken by watcher t1917-watchc31 rc 0: fl107 half-precision forward 4 and final latent on the project host
  (`/home/smarton/fasth3/data/t1917/r4h/`, sha256 equal to yyz2-c31u02's), rows posted 12:10 and 12:11 PST
  (ltx-rt-mac notes 7f93bce37676b199, a31bbb3266522b0d).
- Rows: forward 4 half against fp32 0.9939 / 0.110 (input 0.9988 / 0.049); final video latent 0.9916 / 0.129;
  sound forward 4 0.9335 / 0.363. Device beside them: 0.9897 / 0.143, 0.9852 / 0.172, sound 0.9533 / 0.304.
- ROWS.md (`/home/smarton/fasth3/private/t1917/ROWS.md`, copy before this run: ROWS.md.before-7687): both marked
  cells, the sound cell, the fl107 header, the reading's fl107 bullets and a state note of 12:20 PST filled in.
- The run's decode stage on yyz2-c31u02 (after forward 4) was still computing at 12:17 PST and could not end before
  13:36 PST (the fp32 decode took 57 min on 12 threads). I stopped my own process there at 12:19 PST (SIGTERM to
  pid 1110633, rc 143; `$R/stop` left in place); nothing of task 1917 runs on that box. So: no half-precision
  fl107 clip, no fl107 pixel row (the device's fl107 clip is lost anyway; the fp32 frames are only on
  yyz2-d26u08, `/home/smarton/fasth3-t1917/ref-fl107-s42-fp32/frames`, 118 MB).
- Coordinator update qwait-1917-own (12:18 PST) done: closing item note to ltx-rt-mac 960e3e14daec18ae (12:20 PST;
  922 characters, 22 over our own 900 limit), receipt on o942 recorded, timed beat t1917-beatf stopped through
  `ttp detach --stop`.
- Not made: device against half precision at fl107 forward 4 and final latent (one r4a rerun through the broker on
  yyz2-c21u08 after staging would give both; not started, ltx-rt-mac says if it wants it); forwards 2-4 of fl243
  and of the ErosMax stream recipe.
- Next step: none. A later ask for the rerun or for a half-precision fl107 clip is a new task.
