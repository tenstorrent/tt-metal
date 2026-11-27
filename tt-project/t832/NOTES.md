# t832: low-res first steps, clean timed rows on four H3 models and the VBench verdict

Times are PST (2026-11-27). Worker runs: 3138 (started 07:51).

## Job plan (written before the first submit)

All device work is on exabox through `tt-project/exabox/submit.sh`, one model load per job, node `auto`
(cleared nodes: bh-glx-120-a07u02, bh-glx-120-a06u08; a07u08 is on the keep-off list).

| Step | Jobs | Limit each | Box-minutes (expected / at most) | What |
|---|---|---|---|---|
| 1 | 1 (a repeat only if cut) | 25 min | 10 / 25 | 10Eros-Max 10 s Sol: 4 forwards default x3, k=2@2/3 x3 (the stop condition), then 8 forwards default, k=2, k=4 |
| 3a | 3 cold jobs | 30 min | 60 / 90 | convert the standard H3, HyperFlow and LightX2V transformers once (outside any timed gen) |
| 3b | 6 | 15-30 min | 90 / 150 | per model 10 s and 6 s: default and arms in repeated blocks, 2 seeds, clips kept |
| total | 10 | | about 160 / 265 | steps 3a and 3b only if step 1 saves 1.0 s or more |

## Findings before any job

- The switch is task #789's (`MINIMAX_H3_LOWRES_STEPS`, `MINIMAX_H3_LOWRES_SCALE`), code head d2306e205dc8. Exabox
  tree `t789b` holds that head, built, with #789's 243-frame Sol kernels. My local worktree for the submit:
  `/home/smarton/fasth3/data/t832/wt/t789b` (detached at d2306e205dc8; no code change).
- **Optional cell (784x448) cannot run without a code change.** The patch size is [1, 2, 2]
  (`/home/smarton/models/minimax-h3/transformer/config.json`); 784x448 is latent 49x28 and 49 is odd, so the
  switch refuses it ("does not apply to this request"). The nearest sizes it takes: 768x448 (latent 48x28, scale
  4/7 of the width only, not one scale) or 896x512 (56x32, scale 2/3). Reported as unrunnable.
- **Sol settings on this tree.** The t789 tree has `H3_SOL_ATTN` and `H3_SOL_TAU` only. #772's schedule switches
  (`H3_SOL_DENSE_STEPS`, `H3_SOL_DENSE_LAYERS`, `H3_SOL_SINKS`: commits 88b055a0d294, 60a701ca0a6f) are not on
  ltx-rt and touch `_set_sol_attention`, which the low-res switch also changes. Merging them is a pipeline change,
  which this task does not make. So HyperFlow and LightX2V run with plain `H3_SOL_ATTN=1` (#772's arm `d1`: 1
  dense step, 2 dense layers, sinks) and standard H3 runs dense; #772's own picks (`hf`, `d2`, `nv10`) cannot run
  beside the low-res switch until both are on one branch.
- **What exabox lacks for step 3 (08:00 PST):** the two LoRA files (on blx04 in
  `/home/smarton/models/lightx2v-h3-turbo/`, 4.2 G) and every converted transformer but 10Eros-Max's
  (`/data/smarton/fasth3/dit_cache/` holds only `eros`). The standard H3 raw transformer is there
  (`models/minimax-h3`).
- The Sol pre-pass race at 243 frames (#794's fix a182fbb4a6a5, not on ltx-rt, not in the t789 tree) changes the
  picture of a 10 s Sol clip from run to run, not its time. Step 1 only times.

## State (08:40 PST 11-27, run 3138)

- Correction to the line above: exabox had no standard H3 transformer (`models/minimax-h3/transformer` held only
  `config.json`). `stage-base.sh` downloads the 14 public shards (64.9 GB) and the index on the login node,
  each checked against the repo's LFS sha256 (log `$F/t832/stage-base.log`, last line `STAGE_RC=<rc>`; started
  08:24 PST, 5 of 15 files after 4 minutes). Both LoRA files are staged (`stage-lora.sh`, `STAGE_RC=0`).
- Step 1, run `t832-eros243-1127T161224` on bh-glx-120-a06u08: job 241525 (08:12-08:26 PST) ended with exit 75
  after its cold first gen alone: that gen took 680 s at 243 frames (first step 340 s, audio 143 s, encoder
  77 s, VAE 41 s; every program built again although all kernels were cached) and the driver took its wall as
  the next gen's estimate. Its repeat, job 241550, started 08:26 PST with 30 minutes. The driver now takes the
  estimate only from gens that compiled nothing, scaled by forwards (not in run eros243, whose copy is older).
- Every process on exabox pays that cold gen, and each arm at a new shape its own compile gen: sized into the
  jobs (30 minutes each, never 20).
- Step 3 plan (submit832.sh tags): per model the 158-frame run first (it converts the model's weights), then
  the 243-frame run; LightX2V `4:0,4:2@2/3` Sol, HyperFlow `8:0,8:2@2/3,8:4@2/3` Sol, standard H3
  `49:0,49:24@2/3` dense with 4-forward warm-ups; 3 timed gens of seed 0 and one of seed 1 per arm (standard
  H3: 2 + 1 at 6 s, 1 + 1 at 10 s, where a default gen is about 135 s). Sol for the two LoRA models as in
  #772's `d1` rows (plain `H3_SOL_ATTN=1`); #772's schedule switches are not in this tree.
- `chain832.sh` (detached job `chain832` of run 3138) does the mechanical steps: waits for step 1, fetches,
  rows, stop condition (saving under 1.0 s: `$D/STOP`), waits for the staging, runs step 3 on up to 3 nodes,
  then `post832.sh` (rows, sheets, audio figures, VBench list through `fasth3-score --list`).
  `$D` = `/home/smarton/fasth3/data/t832`: `chain.summary`, `rows-<tag>.txt`, `rows-all.txt`, `q/<phase>/`,
  `vb/`, `vbsum.txt`, `post.log`.
- Next step once the chain has ended: read `chain.summary` and `rows-all.txt`, look at the sheets in `q/`,
  read the audio tables and `vbsum.txt`, read #789's scores with `python_env/bin/python
  tt-project/t789/vbsum789.py` if `score789` (run 3107) has ended, write the report. A step that failed in
  `post832.sh` is rerun with `bash tt-project/t832/post832.sh` (it skips clips already scored).
- 784x448 (step 2) is not runnable without a code change: the latent would be 49 wide and the patch is 2.

## State (09:35 PST 11-27, run 3168)

Worker runs: 3138 (07:51), 3168 (09:21, woken by the spec's update).

**Step 1 is done** (run `t832-eros243-1127T161224`, job 241550, bh-glx-120-a06u08, 08:26-08:45 PST; job 241525
before it was cut, exit 75, no timed row). 10Eros-Max, 10 s (243 frames), Sol, seed 0, repeated arms, every
timed gen with 0 program cache misses (`$D/rows-eros243.txt`, table by `table832.py $D/rows-eros243.json`):

| forwards | arm | whole clip s (median of 3) | low step | full step | switch | saved s | residue |
|---|---|---|---|---|---|---|---|
| 4 | default | 7.498 (7.496-7.567) | - | 1.418 | - | - | - |
| 4 | first 2 at 896x512 | 6.129 (6.105-6.159) | 0.623 | 1.410 | 0.150 | 1.369 | +0.003 |
| 8 | default | 13.218 | - | 1.419 | - | - | - |
| 8 | first 2 at 896x512 | 11.798 | 0.630 | 1.409 | 0.141 | 1.420 | +0.017 |
| 8 | first 4 at 896x512 | 10.239 | 0.630 | 1.413 | 0.149 | 2.979 | +0.006 |

- 4 forwards, default: wall 7.498 = encoder 0.194 + denoising 5.830 + audio 0.057 + VAE 1.384 + gaps 0.043
  (off by -0.010); denoising = start 0.134 + 4 x 1.418 + tail 0.018.
- 4 forwards, first 2 low: wall 6.129 = encoder 0.204 + denoising 4.421 + audio 0.056 + VAE 1.398 + gaps 0.050;
  denoising = start 0.192 + 2 x 0.623 + switch 0.150 + 2 x 1.410 + tail 0.014.
- Saving 1.369 s = steps -1.606, start +0.058, switch +0.150, tail -0.004, encoder +0.010, audio -0.001,
  VAE +0.014, gaps +0.007; residue +0.003. The stop condition (1.0 s) passed, so step 3 runs.

**The spec's update, part 1: VAE decode of the first clip against the later ones** (`rows832.py` now prints
each gen's VAE time and a `vae decode, job <id>` line per job). Job 241550, quiet node a06u08: the process's
first gen compiles (88 VAE programs, 60.2 s; job 241525's: 40.8 s); the first decode that compiled nothing took
1.41 s; the 30 later ones: median 1.40 s (1.35-1.44). So no slow first decode on a quiet exabox node.
Limit of that answer: this tree (d2306e205dc8, merge base with ltx-rt f5a3c0431f34) does not have the assembly
beside the decode (`H3_VAE_ASSEMBLE_BESIDE_DECODE`, commits f78c1b9218c and db64696263a, on by default on ltx-rt
since 07:23 PST 11-27). #811's 3.33 s first clip on blx04 was on a tree that has it, under host load of about
120. So these rows clear the older decode path on a quiet node; they cannot say whether the assembly change or
the host load caused #811's slow first clip. The same line comes for every step 3 job in `rows-all.txt`.

**The spec's update, part 2: audio by its own quality** (message id 1179). New `audioq832.py`: per clip the
loudness (LUFS), loudness range, true peak (ffmpeg `ebur128` on the mp4's audio track), clipped samples, the
noise floor and the silent share from the `.audio.npy`; the default and the arms measured alike. `post832.sh`
writes `$D/audioq.txt` for every phase. Speech and sync are not measured: the prompt asks for no speech.
Step 1's clips (seed 0; timing clips, the Sol pre-pass race changes the picture run to run on this tree):

| clip | LUFS | LRA | true peak dBTP | clipped % | floor dBFS | silent % | flags |
|---|---|---|---|---|---|---|---|
| 4 forwards default | -47.6 | 1.9 | -31.0 | 0 | -57.1 | 0 | near silent |
| 4 forwards, first 2 low | -51.1 | 1.1 | -31.0 | 0 | -57.4 | 0 | near silent; 3.5 LU under the default |
| 8 forwards default | -43.9 | 2.0 | -21.1 | 0 | -55.4 | 0 | near silent |
| 8 forwards, first 2 low | -48.2 | 2.5 | -27.7 | 0 | -55.6 | 0 | near silent; 4.3 LU under the default |
| 8 forwards, first 4 low | -46.7 | 1.2 | -26.2 | 0 | -54.0 | 0 | near silent |

Very quiet in the default and the arms alike, no clipping, the same noise floor.

**Step 3 at 09:31 PST** (chain832 of run 3138 still running; the two cleared nodes are shared with #840's
profile job and other tasks' scoring jobs):

| tag | run | Slurm job | state |
|---|---|---|---|
| lightx2v158 | t832-lightx2v158-1127T171234 | 241672 | running on bh-glx-120-a06u08 since about 09:14 |
| hyperflow158 | t832-hyperflow158-1127T171517 | 241678 | running on bh-glx-120-a07u02 since about 09:16 |
| base158 | t832-base158-1127T171627 | 241682 | pending behind 241678 on a07u02 |

Then the three 243-frame runs, a `b` rerun where a job ends with exit 75, and `post832.sh`.

**Next step once `chain832.rc` exists** (`ttp detach --check tt-project/state/runs/3138/chain832.rc`): read
`$D/chain.summary`, `$D/post.log`, `$D/table-all.md` (the report's table, one reconciled line per arm),
the `vae decode, job` lines of `$D/rows-all.txt`, the sheets `$D/q/<phase>/ov_*.png` and `crop_*.png`,
`$D/audioq.txt`, `$D/vbsum.txt`, and #789's scores (`python_env/bin/python tt-project/t789/vbsum789.py`) if
`score789` of run 3107 has ended. Judge each arm by the look first, then VBench; write the report with the job
ids, nodes and box-minutes from `chain.summary`. A post step that failed: `bash tt-project/t832/post832.sh`
again (clips already scored are skipped).

## State (10:35 PST 11-27, run 3193)

Worker runs: 3138 (07:51), 3168 (09:21), 3193 (10:15, woken by the spec's 09:40 PST update).

**The 09:40 PST update: the 4-forward shape with 3 low-res forwards and 1 full-size one.** No batch still to
submit loads 10Eros-Max, so it is one batch of its own: tag `eros158` in `submit832.sh` (30 minutes,
`--repeat 1`: "at most one exabox batch"), run `t832-eros158-1127T183050`, Slurm job 241788, submitted
10:31 PST, pending on bh-glx-120-a07u02. 10Eros-Max, 6 s (158 frames), Sol, 4 forwards, seeds 0-4, arms in
this order: default, first 2 at 896x512 (the reference that passed #789's look), first 3 at 896x512, first 3
at 672x384 (last: the one cut if the job runs out of time). Clips in phase `eros_f158_sol`:
`t2v_fox_f4_k0_s<seed>.mp4`, `..._k2s23_...`, `..._k3s23_...`, `..._k3s12_...`. The upscale is the switch's own
(trilinear). `post832.sh` scores this phase with motion_smoothness and dynamic_degree besides the 3 fast
dimensions; the other phases keep the 3 fast ones. `vbsum832.py` prints all 5.

**Tail chain** `chain832b.sh` (detached job `chain832b` of run 3193, rc
`tt-project/state/runs/3193/chain832b.rc`): waits for run eros158 and fetches it, rows in
`$D/rows-eros158.txt`; waits for `chain832` (run 3138) to end, so that two post steps never overlap; then
`post832.sh` once more (`$D/post2.log`): it then covers eros158 too and skips clips already scored. A relaunch
adopts what is there.

**Step 3 at 10:33 PST**

| tag | run | Slurm jobs | state |
|---|---|---|---|
| lightx2v158 | t832-lightx2v158-1127T171234 | 241672 (a06u08, 09:13-09:42, exit 75: out of time, progress kept), 241722 (a06u08, 10:09-10:27, exit 0) | done, fetched |
| hyperflow158 | t832-hyperflow158-1127T171517 | 241678 (a07u02, exit 75), 241736 | 241736 running on a07u02 |
| base158 | t832-base158-1127T171627 | 241682 (a07u02, exit 75), 241778 | 241778 pending on a07u02 |
| eros158 | t832-eros158-1127T183050 | 241788 | pending on a07u02 |

Still to submit by chain832: lightx2v243, hyperflow243, base243 (30 minutes each, one `b` rerun where a job
ends with exit 75).

LightX2V 6 s, Sol, 4 forwards (job 241722, 3 timed gens of seed 0, seed 1 beside it):

| arm | whole clip s | low step | full step | switch | saved s | residue |
|---|---|---|---|---|---|---|
| default | 4.585 (seed 1: 4.58) | - | 0.822 | - | - | - |
| first 2 at 896x512 | 3.920 (seed 1: 3.91) | 0.401 | 0.825 | 0.154 | 0.665 | -0.002 |

- default: wall 4.585 = encoder 0.199 + denoising 3.419 + audio 0.046 + VAE 0.882 + gaps 0.029 (off by +0.010).
- arm: wall 3.920 = encoder 0.205 + denoising 2.763 + audio 0.046 + VAE 0.875 + gaps 0.023 (off by +0.008).
- saving 0.665 s = steps -0.836, start +0.027, switch +0.154, tail -0.001, encoder +0.006, VAE -0.007,
  gaps -0.006; residue -0.002.
- VAE, job 241722 on a06u08: first clean decode 0.88 s; 12 later ones median 0.88 s (0.86-0.90). No slow
  first decode.

**For the final report: where the 0.071 s goes** (10Eros-Max 10 s, 4 forwards, first 2 at 896x512, job 241550).
Expected: 2 x (1.418 - 0.623) = 1.590 s, minus the 0.150 s switch = 1.440 s. Measured: 1.369 s. The 0.071 s
between them, from `$D/rows-eros243.txt` line "against the default of this group":

| term | s |
|---|---|
| denoising start longer in the arm (0.192 against 0.134) | +0.058 |
| VAE (1.398 against 1.384) | +0.014 |
| encoder (0.204 against 0.194) | +0.010 |
| gaps between stages (0.050 against 0.043) | +0.007 |
| the arm's two full-size steps 8 ms faster each (1.410 against 1.418) | -0.016 |
| tail | -0.004 |
| audio | -0.001 |
| residue (medians of terms) | +0.003 |
| sum | 0.071 |

So 0.058 s of it is the longer start of the denoising stage in the arm (it sets up the second shape), the
rest is run-to-run spread of stages the switch does not touch.

**Audio rule for the final report** (user message id 1202: "sulphur's served export already levels H3 audio",
"if they come out level with dense after it, it's not a blocker"): give the raw LU difference to the full-res
run as a number; take the audio verdict from task #853's after-export result when it is in; never call
low-res failed on raw loudness alone. Do not chase the cause of the quieter audio here.

**Next step once `tt-project/state/runs/3193/chain832b.rc` exists** (`ttp detach --check` on it): read
`$D/chain.summary`, `$D/post.log`, `$D/post2.log`, `$D/table-all.md`, the `vae decode, job` lines of
`$D/rows-all.txt`, `$D/rows-eros158.txt`, the sheets `$D/q/<phase>/ov_*.png` and `crop_*.png`,
`$D/audioq.txt`, `$D/vbsum.txt`, #789's scores (`python_env/bin/python tt-project/t789/vbsum789.py`) if
`score789` of run 3107 has ended, and #853's result (`ttp task FastH3 show 853`). Put the eros158 sheet under
`/home/smarton/fasth3/private/`. Judge each arm by the look first, then VBench; write the report with the job
ids, nodes and box-minutes from `chain.summary` and `tt-project/exabox/JOBS.md`, with the line
'reconcile: per-step x steps + stages = whole clip, residue named' and the verdict line of the 09:40 update.

## Final (run 3205, 15:35 PST Nov 27): done

The next-step list above is done. The report is `tt-project/t832/REPORT.md` (also the hand-off's message); the
sheet is `/home/smarton/fasth3/private/lowres-rows-sheet/index.html` (built by `sheet832.py`: 38 frame sheets,
53 clips, the timed rows, the look, VBench and audio per phase).

- Timed rows, all arms as blocks: first 2 forwards at 896x512 save 0.58-0.67 s at 6 s and 1.37-1.54 s at 10 s;
  10Eros-Max 10 s, 4 forwards: 7.50 s default, 6.13 s with the arm (target 3.7 s: 2.4 s left).
- Standard H3 10 s: the seed-0 default gen had 17 compiles on its first step (5.16 s; wall 135.67 s). The clean
  row is seed 1: 133.71 s default, 88.57 s arm, 45.14 s saved. `table-all.md` still shows the seed-0 row.
- The look (mine, every crop sheet): 10Eros-Max 6 s at 896x512 passes on 5 of 5 seeds for 2 and for 3 low-res
  forwards; HyperFlow passes; LightX2V fails on 4 of 4 clips (marks drawn on the fox); standard H3 has one clear
  artifact in 4 clips (10 s seed 0, structures in the tree line); 10Eros-Max 10 s 8 forwards has a green flare
  on the fox's forehead (1 seed). 672x384 does not pass: small artifacts on 3 of 5 seeds, near-silent audio on
  3 of 5. No tile seams anywhere.
- VBench: no arm at 896x512 worse than its default beyond seed spread; it does not see LightX2V's marks.
- Audio: no clipping in 53 clips; raw level at 896x512 between -2.6 and +2.8 LU of the default on the 6 s and
  2-seed cells, 2.8-4.3 LU down on the 10Eros-Max 10 s seed-0 clips; after sulphur's export task 853 found
  about 3.4 LU down; cause with task 863.
- Jobs: 12 device jobs, 227 box-minutes (4 out of time after a cold first gen, 100 box-minutes); 3 CPU scoring
  jobs, 53 node-minutes.
- Not run: 784x448 (odd latent width); task 772's Sol schedule picks beside the switch; 3 low-res forwards at
  10 s; 5 seeds outside the 10Eros-Max 6 s batch.
