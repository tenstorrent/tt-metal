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
