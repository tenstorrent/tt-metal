# Task 1524 notes: luma offset at frame 0 of clips with references or first + last frames

## Pass line (written 2026-12-08 11:12 EST, before any clip was opened; never rewritten)

an offset is left if frame 0 reads more than 2 grey levels from the TV-range copy of the picture on still pixels

## Step 1: the read from files (2026-12-08 11:20 EST)

Script `fit1524.py`, rows `ROWS-step1.txt` (LightX2V, HyperFlow) and `ROWS-step1-erosmax-artifact-check.txt` (one ErosMax
clip, artifact check of message id 3552 only). Clips: sulphur's, `/home/smarton/chat-run/rfl/`, case ex4, seed 44, 10 s,
1344x768, yuv420p, range tv, matrix smpte170m. Pictures: `/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/`.

Frame 0 against first.jpg. `tv` = mean of stored Y minus the TV-range copy (0.859 P + 16), divided by 0.859 (full-range
grey levels). `rgb` = sulphur's read (ffmpeg rgb24, BT.601 luma, every pixel): fit and mean difference.

| clip | still share | tv, still pixels | tv, all pixels | shadows / highlights (stored) | rgb fit | rgb mean |
|---|---|---|---|---|---|---|
| lightx2v rfl2v | 1% | -7.56 | -5.54 | -9.16 / -5.31 | 0.993 P - 5.9 | -6.75 |
| lightx2v rf2v | 1% | -6.32 | -5.62 | | 1.000 P - 6.8 | -6.83 |
| hyperflow rfl2v | 79% | -5.15 | -4.80 | -6.00 / -2.73 | 1.025 P - 9.2 | -6.02 |
| hyperflow rf2v | 70% | -4.87 | -4.48 | | 1.028 P - 9.2 | -5.68 |
| 10eros-max rfl2v (artifact check) | 83% | -7.97 | -8.06 | -7.18 / -6.02 | 1.006 P - 10.0 | -9.30 |

Last frame against last.jpg (rfl2v): lightx2v tv all -5.13, rgb 0.996 P - 5.8; hyperflow tv all -4.43, rgb 1.029 P - 9.4;
10eros-max tv all -6.84, rgb 1.014 P - 9.9. The two g15blx04-* clips read the same as their twins to the last digit.

Later frames on still pixels (tv, full range): hyperflow rfl2v f8 -7.11, f120 -7.94; hyperflow rf2v f8 -10.63, f120 -12.34;
lightx2v rfl2v f8 -13.20, f120 -14.51 (on 1% of the frame); 10eros-max rfl2v f8 -7.47, f120 -7.44.

Verdict by the pass line: MET, an offset is left. Frame 0 reads 4.5 to 5.6 grey levels (all pixels) and 4.9 to 7.6 (still
pixels) below the TV-range copy on LightX2V and HyperFlow with references. Step 2 runs.

Is it the TV range? No. Sulphur's lumafit.py decodes with ffmpeg's rgb24, which already undoes the TV range; the `rgb`
columns here reproduce their numbers to the digit (lightx2v rf2v 1.000 P - 6.8, hyperflow rf2v 1.028 P - 9.2, erosmax rfl2v
1.006 P - 10.0). A read with no mapping (stored Y minus picture) gives other numbers (-6.6, -5.6, -8.8 on all pixels,
where a faithful copy would itself read -1.9 to -1.2). What differs between their read and ours:
- their -9.2 for HyperFlow is the intercept of a fit with gain 1.028; the mean difference is -5.7 to -6.0 (shadows lose
  about 6, highlights 2 to 3: a contrast stretch around a smaller offset);
- their -13 to -16 (HyperFlow rf2v, frames 8 to 120) and -36 (LightX2V rf2v, frame 24 on) are over every pixel, moving
  ones too; on still pixels HyperFlow rf2v reads -10.6 to -12.3 and the LightX2V clip has 1% still pixels (scene moves).
- Their clips come from serving's references branch, which ships the raw device decode (no luma match, no frame-0 pin).

## Step 2 plan and facts gathered (2026-12-08 11:27 EST; no device job submitted yet)

- Sulphur's adapters (their `ltx_server/h3.py`, read only): LightX2V with references = `minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16`
  on `transformer_ref`, video shift 12, audio 3; HyperFlow with references = `minimax_h3_hyperflow_8step_v1.0`, 8 forwards,
  12 / 3, on `transformer_ref` (mode h3-hyperflow-r2v, DiT sharded with MINIMAX_H3_DIT_FSDP=1).
- In the tree (origin/ltx-rt) frame 0 is never the anchor's latent: with first + last (fl2va) the keyframes are extra
  condition rows, with references (`_call_ref2va`) anchored references are extra rows too; frame 0 is the model's
  prediction in both. No luma correction after the decode exists in the tree.
- Records for the split: task 1472 (ErosMax first + last, stored levels): export 0, keyframe encode 0, device decode
  -0.20, authors' VAE round trip of the still -0.85, model's latents -4.7 to -5.1. Base H3 start frame only: -1.4 to -2.5
  stored at frame 0 (t1494, t1224).
- Drivers to copy: `tt-project/t1124/drive_t1124.py` (fl2va, hooks at :338-371), `tt-project/t1306/drive_t1306.py`
  (ref2va, build :735, references :866, same noise :798), run1306.sh, chain1306b.sh, selftest1306.py.
- Jobs planned (blx04 broker, each at most 600 s, one in line at a time): 1 LightX2V first + last without a reference;
  2 LightX2V with a reference + first + last anchors; 3 HyperFlow with a reference. Per arm: anchor latent after encode,
  final rows before decode, raw device frames, export.
- Exact next step: write drive_t1524.py / run1524.sh / blx04-submit.sh / chain1524.sh, CPU start proof, device-lint,
  launch with `ttp detach chain1524 --idle-ok "waits on the blx04 broker"`.

## Step 2 launched (2026-12-08 12:07 EST), step 3 first note sent (12:09 EST)

- Drivers are in commit cefec318bd46 (drive_t1524.py, run1524.sh, chain1524.sh, prep1524.sh, read1524.py, spec-j1..j3.txt,
  blx04-submit.sh, selftest1524.*). CPU start proof passed for j1, j2, j3; device-lint (host g15blx04) passed; killscan clean.
- Chain: `ttp detach chain1524 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1524/chain1524.sh` (run 5697).
  Detach log `tt-project/state/runs/5697/chain1524.log`, rc file `tt-project/state/runs/5697/chain1524.rc`.
  Chain's own files: `tt-project/t1524/chain1524.{state,log,results}`, at its end `chain1524.done` (one line per job:
  `j1 id=.. rc=.. status=.. exit=..`), on a failed job `chain1524.failed` (job, id, rc, broker log, our log, arms kept).
- At 12:09 EST no device job had run: every submit is refused by the users-first gate (sulphur's hold
  `/home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04-chat.test-hold`). The chain retries the submit every 60 s,
  up to 240 tries a job (4 h), then stops with rc 11. The hold is not worked around.
- Jobs (each one model load, 600 s limit, script budget 570 s, deadline 40 s before it), data in `/home/smarton/fasth3/data/t1524/`:
  - j1: LightX2V first + last adapter on `transformer`: arms `lx-fl` (first + last, no reference), `lx-f` (first only).
  - j2: LightX2V references adapter on `transformer_ref`: `lxr-rfl` (sheet + first + last anchors), `lxr-fl`, `lxr-rf`.
  - j3: HyperFlow 8 forwards on `transformer_ref`, sharded: `hfr-rfl`, `hfr-fl`.
  Per job `job-<j>/{run.last.log,run.log,arms.jsonl,done}`; per arm `<arm>/` with the clean anchor latents, the rows handed
  to the decode, the raw yuv420 device frames, a JSON side file and, if it fit, a second decode with latent 0 swapped for
  the anchor's (frames 0-24). Exit 7 = cut by the clock or a signal (kept arms stay), 6 = failed test, 3 = missing input
  (`T1524_INPUT` line), chain rc 13 = the input check failed, 11 = the box never opened.
- First note to sulphur (reply to ab375718822603d0) queued as 2109d1ed0157965d, text in `REPLY-sulphur.txt`: not the TV
  range, the offset is real (5 to 7 as a mean for LightX2V and HyperFlow), the fit, the bound from records, what to change
  in their read. The loss per stage is promised once the jobs are read.

### Next step at the wake
1. `cat tt-project/t1524/chain1524.done tt-project/t1524/chain1524.failed 2>/dev/null`; for a job with rc != 0 read
   `/home/smarton/fasth3/data/t1524/job-<j>/run.last.log` (last 20 lines, first error line) before naming a cause. No retry
   of a job that ran our script without that read; 3 device jobs in all.
2. Per arm: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1524/read1524.py
   /home/smarton/fasth3/data/t1524/<arm> /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg`
   (latent 0 against the anchor's; raw device frames against 0.859 P + 16; the swap decode).
3. Export: encode the raw yuv of each arm on CPU as the tree does and read it with fit1524.py; export loss = that minus (2).
4. Table per arm in grey levels: anchor encode, after the last forward (latent 0 vs anchor, and the swap decode as its
   size in pixels), device decode, export. From records: device decode against the authors' -0.20, VAE round trip -0.85.
5. Second note to sulphur with the stage; hand off `done`. If the loss is in the model's latents: `continue:` follow-up for a
   CPU reference render of the authors' code with references + an anchored first frame (none on record).
