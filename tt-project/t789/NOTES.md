# t789: low-res first steps on H3 alone (o93, plan #775 task E; continues #780)

State at 01:42 PST 2026-11-27 (run 3025). Read this first; do not redo finished work.

## Code (done, CPU-checked, reviewed once)
- Branch `ttp/t789-low-res-first-steps-on-h3-alone-o93-plan`, base f5a3c0431f34, head 78921da13bf4
  (8198dd705f0a the switch, 78921da13bf4 the review fix: the low-res first stage always runs dense).
- Switch: `MINIMAX_H3_LOWRES_STEPS=k` (default off, read per request): first k forwards at 672x384, x2 latent
  upscale, the rest at 1344x768. t2va only. Diff: 3 files, +381/-11.
- CPU test (213 passed, 1 skipped on the head): see `self_check` in result.json of run 3025; the new test file
  `models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py` fails at import on the base.

## Device plan (batched, exabox only; replaces the one-arm blx04 chain s1)
The old chain `chain789.sh s1` (blx04, one arm per job) was stopped at 01:20 PST with nothing finished: its only
job (blx04 753) was killed with 0 gens, `s1.done` holding `0` is the chain's exit trap, not a result.
New plan: one job loads the model once and alternates every k (0 = default, 1, 2) gen by gen, so each A/B shares
the node, the job and the traces. No tau 0 / tau -100 arms; blx04 job 685's baselines are not re-run.

| run | tree on exabox | node | clip | arm | forwards | k | seeds | timed gens | jobs |
|---|---|---|---|---|---|---|---|---|---|
| A `t789-a158` | `t789` (from `tt-project/worktrees/t789`) | bh-glx-120-a07u08 | 6 s, 158 f | dense | 8 then 4 | 0,1,2 | 5 | 30, with clips | 1 build + up to 7 device (expect 5) |
| B `t789-b243` | `t789b` (from `/home/smarton/fasth3/data/t789/t789b`, detached at the head) | bh-glx-120-a07u02 | 10 s, 243 f | Sol | 4 then 8 | 0,1,2 | 3 | 18, with clips | 1 build + up to 8 device (expect 6) |

Job count and box time: 2 build jobs (CPU only, 5-11 min each with ccache) + about 11 device jobs of 10 min
= about 130 box-minutes, cap 15 device jobs (150 min). The old plan was 15+ one-arm jobs (about 4 h).
The first 2-3 device jobs of each tree only fill its kernel cache (exit 75, `--repeat` reruns them).
Run A is the spike (step 4: 8 forwards, 5 seeds, default against k=1 and k=2) and gives the 6 s dense rows;
run B gives the headline 10 s rows (4 forwards first) with Sol at full resolution.

Files: `h3-789.sh` (exabox job script), `test_t789_drive.py` (driver, passed with --with), `submit789.sh`
(submits A then B through `tt-project/exabox/submit.sh`; run names land in
`/home/smarton/fasth3/data/t789/exa.runs`, each call's output in `sub-<tag>.log` there), `wait789.sh`
(retry_when: exit 0 once both runs ended). Results on exabox: `/data/smarton/fasth3/t789/f<frames>_<arm>/`
(results.jsonl, one line per gen; clips `t2v_fox_f<forwards>_k<k>_s<seed>.mp4` + `.audio.npy`; `done`),
hard-linked into each run's `out/`.

A first foreground submit of run A at 01:35 PST was cut by my own 285 s timeout during the tree sync; it left
the tree `t789` at the head and an empty run folder (removed). No Slurm job came of it.

## Next step (the judging wake)
0. `judge789.sh` (detached as `judge789` from run 3025; log and rc in `tt-project/state/runs/3025/`) already does
   the mechanical part: it waits for both runs, fetches them, writes `/home/smarton/fasth3/data/t789/rows-a158.txt`
   and `rows-b243.txt` (`rows789.py`: medians per forwards and k, change against k=0, residue), links run A's
   8-forward clips and runs `post789.sh` (sheets, VBench, audio → `/home/smarton/fasth3/data/t789/cmp`), then
   writes `judge.done`. The wake reads those files and judges; steps 1-3 below are what it did, for a redo by hand.
1. `tt-project/t789/wait789.sh` exits 0 → for each run in exa.runs: `tt-project/exabox/submit.sh status <run>`,
   then `tt-project/exabox/submit.sh fetch <run>` → `/home/smarton/fasth3/data/exabox/<run>/out/f<frames>_<arm>/`.
   A run that ended `RUN_RC=1` with exit 75 jobs only ran out of repeats: submit it again (the store resumes).
   A failing k>0 gen fails the test: its traceback in `job-<id>.out` is the step 3 finding.
2. Rows from results.jsonl: per-step time per stage (`step_end_s`, the "denoise breakdown" lines), wall, sections;
   k=0 against k=1/k=2 in the same job. Step 3: do both rungs' traces stay when k alternates (walls of the
   "warm" gens, cache_misses). Reconcile: per-step saving x steps + stages outside the steps = whole-clip change,
   residue named. Never an A/B against blx04 numbers.
3. Quality (CPU on blx04): link the fetched clips to where `post789.sh` expects them (or pass paths), contact
   sheets, VBench (`tt-project/t444/vb444.py`), audio (`tt-project/t707/audio707.py`); 5 seeds, frame-by-frame
   look. Stop rule: every arm clearly fails → outcome rejected, with the clips.
4. If an arm passes: 6 s Sol rows, HyperFlow and LightX2V (check their weight caches exist on exabox first; no
   conversion inside a measurement job), second prompt, models where default-on is justified.
5. Before the final hand-off: `ttp slop --diff f5a3c0431f34..HEAD`, `ttp checks`, remove worktree
   `/home/smarton/fasth3/data/t789/t789b`, `ttp obligation receipt o93`.

## Orders that touched this task
- msg 1027: exabox jobs are queued at once, no idle-time condition.
- msg 1050 (common update B): batch, drop ruled-out arms, use both nodes, no weight conversion in a timed job.
- o126 (msg 1057, 01:33 PST): no fixed 03:00 hold on blx04; its pause lifts when sulphur's hold file is gone and
  `ttp lock blx04` is allowed. This run's resource is exabox only, so both runs stay on exabox; a later blx04
  job goes through `blx04-submit.sh`, users first.

## State at 02:25 PST 11-27 (run 3037, a wake with nothing to judge yet)

- Run A `t789-a158-1127T094556`: build job 240144 on bh-glx-120-a07u08, 01:57-02:07 PST, COMPLETED rc 0; first device job 240196 queued 02:07 PST.
- Run B `t789-b243-1127T094653`: build job 240152 on bh-glx-120-a07u02, 01:59-02:09 PST, COMPLETED rc 0; first device job 240202 queued 02:09 PST.
- Both nodes usable; each has about 4 FastH3 jobs queued, so one of my 10 min jobs runs about every 40 min. Likely end of both runs about 05:10 PST, judging files about 05:30 PST.
- `judge789` (detached from run 3025, pid 34462) is alive: it rewrites `/home/smarton/fasth3/data/t789/status-a158.txt` every 2 min.
- Budget: about $7 of the task's $75 is left. The judging wake must stay lean: read `rows-*.txt`, the 5 sheets, `cmp/vb/k*/vbench.txt`, `cmp/k*/audio.txt`, write the answer. Step 5 (HyperFlow, LightX2V, 6 s Sol rows) goes to a `continue:` follow-up.

## State at 03:30 PST 11-27 (run 3045: msg 1075 folded in; this section replaces the arm lists above)
**Card backing (msg 1075 item 1).** TenStrip's 10Eros-Max card, https://huggingface.co/TenStrip/10Eros-Max (raw:
`/raw/main/README.md`). It has no headings; the advice is the paragraph right after the one that starts
"v1.0: combination of beta5, 7, and sulphur3 on a fl2va hybrid": "Using an upscale pass like in the workflows is
still optimal but single pass is better than the beta7 version. First pass MP resolution around 0.4-0.6 will
produce better quality." Same paragraph: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity
on all blocks with start at 0.2." The card names no upscaler. Its "WORKFLOW:" link
(https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized, file
`H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`, by LokkenJP, not by the card's author) runs the WHOLE first pass at low
resolution (0.3 MP, LCM/simple, 8 steps, denoise 1), upscales the latent with a learned community model
(`MinimaxH3LatentUpscalerNode2D`, `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`,
https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler; not NVIDIA's; licence and quality not checked), then
refines at about 1 MP for 3 steps at denoise 0.3. Its note: "try 0.4 or 0.5 MP for pass 1".
What this means here: the card backs "most of the denoising at low resolution, a short pass at full size". Our
switch hands off after k of N forwards with a trilinear upscale of the clean estimate, re-noised to the next sigma.
A learned upscaler (NVIDIA's from Sol-H3, arXiv 2609.35110, if the research task finds it published; or the
community one above) would replace exactly that trilinear upscale in `lowres_handoff_rows`. Trilinear stays until
the research answer arrives as a spec update.

**Code.** d2306e205dc8 (on 8a7a4fd65a94): `MINIMAX_H3_LOWRES_SCALE` (a fraction, default 1/2) sets the low-res size;
the low-res noise is the request's own noise cut to its lowest spatial frequencies (one recipe for every scale);
one log line says whether the stage ran. CPU tests: 217 passed, 1 skipped. Second opus review (whole diff): no
block; its two `should` (one frequency had double power; a skipped stage was silent) are fixed in d2306e205dc8.

**Arms (msg 1075 item 2), same batched jobs, same seeds.** `T789_KS=0,1,2,-2,-1,2@2/3,-2@2/3` (k < 0 = all but the
last -k forwards; `@2/3` = 896x512, 0.46 MP, latent 56x32; no `@` = 672x384, 0.26 MP, latent 42x24).
8 forwards: k=0,1,2,6,7 at 672x384, then k=2,6 at 896x512. 4 forwards: k=0,1,2,3 at 672x384, then k=2 at 896x512.
The late hand-offs (6, 7 of 8; 3 of 4) are the card workflow's split. Scaled arms run last in each run, each
forwards with its own default gen of that job (kind `ref`), so a size the mesh cannot run costs no other row.
Run A (6 s dense, 5 seeds, 8 then 4 forwards, bh-glx-120-a07u08): 45 + 15 timed gens. Run B (10 s Sol, 3 seeds,
4 then 8 forwards, bh-glx-120-a07u02): 27 + 9 timed gens. Expect per run 1-2 ten-minute jobs that only compile
kernels, then about 3 for run A and 3 for run B: about 10 device jobs, 100 box-minutes (cap 15 jobs).
`judge789.sh` links the 8-forward clips of arms 1 2 6 7 2s23 6s23 beside k=0 and runs `post789.sh` on them.

**Slurm jobs so far (cluster exabox, all bh_wan_machines).** 240144 build a07u08 done; 240196 device a07u08
02:34-02:43 PST exit 75, 0 gens (cold kernels); 240152 build a07u02 done; 240202 device a07u02 02:33-02:42 PST
exit 75, 0 gens; 240309 (a07u08) cancelled while pending; 240304 (a07u02) cancelled about 03:18 PST within a
minute of starting, nothing recorded; 240588 and 240589 (head 8a7a4fd65a94) cancelled while pending at 03:25 PST
for the review fix. Old run lists: `exa.runs.1`, `exa.runs.2` in the data folder. Current: `exa.runs`.

**Next step.** The detached `judge789` of run 3045 (log and rc in `tt-project/state/runs/3045/`) waits for both
runs, fetches, writes `rows-a158.txt`, `rows-b243.txt`, runs `post789.sh`, writes `judge.done`. The wake reads
those and judges as in "Next step" above, with the arm list of this section.

## State at 07:15 PST 11-27 (run 3107: run A read; rows in rows-a158.txt)

Run A = `t789-a158-1127T112415`, exabox node bh-glx-120-a07u08, 10Eros-Max, 6 s (158 frames), 1344x768, dense,
branch head d2306e205dc8, fox prompt. 84 gens, all recorded while the node read aiclk 32x1350. Slurm jobs (UTC):
240595 (ended 11:57:06, exit 75), 240650 (12:41:24, 75), 240727 (13:13:02, 75, a cold gen only), 240828 (13:34:19, 75),
240903 (13:34:30-14:03:32, 75), 241308 (14:34:23-14:34:51, FAILED exit 1). Exit 75 = the script ran out of its time
with progress kept. Full per-arm rows: `rows-a158.txt` (from `rows789.py`). Fetched copy:
`/home/smarton/fasth3/data/exabox/t789-a158-1127T112415/`.

Timed loop (arms alternate per seed, 5 seeds; wall = text encode + denoise + audio + VAE decode, no export):

| cell | wall median (min-max) s | step durations, median s | wall vs k0 | sections residue |
|---|---|---|---|---|
| f4 k0 | 6.968 (6.285-7.208) | 2.318, 1.157, 1.154, 1.156 | - | - |
| f4 k1 | 6.983 (6.634-7.960) | 1.62, 2.161, 1.153, 1.157 | +0.015 | +0.020 |
| f4 k2 | 5.686 (5.004-6.740) | 1.006, 0.309, 2.038, 1.156 | -1.282 | -0.003 |
| f4 k2@2/3 (4 seeds) | 4.627 (4.601-6.572) | 0.566, 0.408, 1.304, 1.156 | -2.341 | +0.008 |
| f4 k3 | 5.149 (4.275-5.829) | 1.215, 0.308, 0.308, 2.155 | -1.819 | -0.004 |
| f8 k0 | 11.385 (11.372-11.419) | 2.121, then 1.154-1.156 x7 | - | - |
| f8 k1 | 11.613 (11.543-11.651) | 1.409, 2.05, 1.156 x6 | +0.228 | +0.007 |
| f8 k2 | 10.616 (10.583-10.660) | 1.413, 0.308, 1.928, 1.157 x5 | -0.769 | -0.009 |
| f8 k2@2/3 | 10.745 (10.278-11.002) | 1.001, 0.408, 2.157, 1.156 x5 | -0.640 | +0.001 |
| f8 k6 | 8.435 (8.397-8.492) | 1.726, 0.309 x5, 2.8, 1.154 | -2.950 | +0.001 |
| f8 k6@2/3 | 8.005 (7.729-9.111) | 1.921, 0.408 x5, 2.157, 1.155 | -3.380 | +0.003 |
| f8 k7 | 6.399 (6.356-6.485) | 1.193, 0.309 x6, 2.161 | -4.986 | -0.007 |

"sections residue" = change in wall minus the change in the four sections' sum (the denoise section holds every
step; encoder about 0.20 s, audio 0.047 s, VAE decode 0.88-0.89 s in every cell).

Steady step: full size dense 1.154-1.157 s; 672x384 0.308-0.310 s (0.27x); 896x512 0.407-0.408 s (0.35x).

Repeated-arm gens (the same arm 2-3 times at seed 0, job 240828; no alternation):
- f4 k0: 5.87, 5.87, 5.87 s; steps 1.24, 1.15, 1.15, 1.15.
- f4 k3: 3.54, 3.55 s; steps 0.45, 0.31, 0.31, 1.30. That is 2.33 s below k0.
  Reconcile: 3 steps x (1.15 - 0.31) = 2.52 s saved; the low-res stage start costs 0.14 s and the hand-off plus the
  full-size stage start 0.15 s, against 0.09 s for k0's one stage start: net 0.20 s; 2.52 - 0.20 = 2.32 s
  (measured 2.33 s, residue 0.01 s).
- f4 k1@2/3: 5.31, 5.34 s; steps 0.55, 1.29, 1.16, 1.15.

Step 3 answered: both low-res sizes run on the 4x8 mesh. A new size compiles once (19-20 denoising programs: the
first k3 gen took 20.5 s, the first 896x512 gen 60.4 s); after that every gen reads 0 program-cache misses, so the
low-res and the full-size programs stay resident together. Packed sequence at 158 frames: full size 47935 ->
bucket 48896; 672x384 12403 -> bucket 18944 (1.53x padding: a tighter length class would make the low-res step
cheaper, not tried); 896x512 21615 -> bucket 21760.

Open: stage-start extra in the timed loop. From the first timed gen on (it follows the first 8-forward request of
the process) the first step of every stage, default arm included, takes 0.2-1.5 s longer than in the repeated-arm
gens (f4 k0 first step 1.65-2.55 s against 1.24 s; f4 k3 last step 1.72-2.51 s against 1.30 s). The pipeline's own
"denoise breakdown" line reads the same in both (preamble 0.1 s, first step 1.1 s or 0.3 s), so the time sits
between the preamble timer's end and the first step's timer (level upload, adaLN table preparation, progress bar)
or after the stage's last step. At 8 forwards it is the same for every seed (ranges under 0.13 s); at 4 forwards
it rises from gen to gen and wraps (0.2 -> 1.5 s), which is why the f4 ranges are wide. Cause not found. Both arms
pay it, so the timed deltas stand roughly, but the whole-clip numbers to quote for a served config are the
repeated-arm ones. Follow-up: find it (it is not from this branch: k0 pays it too).

Node fault, not from this branch's code: from 13:41:30 UTC (05:41 PST) bh-glx-120-a07u08 reads 8 of its 32 chips as
0xffffffff (`aiclk 24x1350 8x4294967295`, fw `24x19.17.1.0 8x255.255.255.255`), 8 s after the last recorded gen,
while job 240903 ran seed 4 of f4 k=2@2/3 (the one missing cell). 241308 then failed at device open: `RuntimeError:
Read 0xffffffff over PCIe ID 24: the board should be reset.` Not reset by this task; the node is left out until a
pre-check passes.

Rows task #808 can reuse as its trilinear arm (6 s, 8 forwards, node a07u08, jobs 240650/240828/240903): k=0, 1, 2,
6, 7 at 672x384 and k=2, 6 at 896x512, times above, clips `t2v_fox_f8_k<k>[s23]_s<0-4>.mp4` under
`/home/smarton/fasth3/data/exabox/t789-a158-1127T112415/out/f158_dense/`. Compare them only with rows from the
same node.

## Quality look and audio check of run A's clips (07:20 PST 11-27, run 3107)

Sheets: `/home/smarton/fasth3/data/t789/cmp/sheets/` (`s{0-4}.png` and `detail_s{0-4}.png`: 8 forwards,
rows k0, k1, k2, k6, k7, k2@2/3, k6@2/3; `detail4_s{0-4}.png`: 4 forwards, rows k0, k1, k2, k3, k2@2/3;
detail = full-resolution centre crops of frames 62 and 124). 10Eros-Max, 6 s, dense, fox prompt, seeds 0-4.
Looked at: all ten detail sheets and the seed 0 overview. Nobody listened to the audio: it is measured only.

8 forwards (k = low-res forwards of 8):
- k=1, k=2 at 672x384: pass on all 5 seeds (k=1 changes the composition, both stay sharp and coherent).
- k=2 and k=6 at 896x512: pass on all 5 seeds; k=6 is a little softer than the default.
- k=6 at 672x384: borderline. Softer on every seed, white specks on the face at seed 1.
- k=7 at 672x384 (one full-size forward): fails on all 5 seeds: doubled contours on ears and fur,
  smeared eyes and nose, rippled snow, chrome-like patches on the legs (seed 4).
4 forwards (k of 4):
- k=1, k=2 at 672x384: pass on all 5 seeds (small flare-like specks on the forehead at seeds 1 and 4).
- k=2 at 896x512: pass on the 4 seeds it has (seed 4 missing: node fault); softer than k=2 at 672x384.
- k=3 at 672x384 (one full-size forward): fails on seeds 2, 3 and 4 (garbled patches on a leg and at the
  feet, white streaks at the ears), slight on seeds 0 and 1. Milder than k=7 of 8: at 4 forwards the
  hand-off happens at a higher noise level, so the last full-size forward still redraws detail.
Rule that fits both: at least two full-size forwards after the hand-off.

Audio check (#707's script on the 8-forward arms against k0 of the same seed; `audio-f8-k*.txt`):
- 896x512 arms (k=2, k=6): every reference-free figure within the default's seed-to-seed spread
  (silent share +0.3 to +1.0 %, not significant); log-mel distance to the default 0.84-0.87 dB against
  2.06 dB between two default seeds.
- 672x384 arms (k=2, k=6, k=7): peak, spectral flatness and left-right correlation differ from the default
  (flatness 0.004 -> 0.019, left-right correlation 0.53 -> 0.83 at k=2 and 0.97 at k=6 and k=7: nearly
  mono; level 2.9 to 4.8 dB lower, not significant). Log-mel distance 1.5-1.6 dB (still under 2.06).
  Cause not looked for. The audio tokens run in both stages; at half size the audio comes out noisier
  and near mono already with 2 low-res forwards.
So the audio check passes at 896x512 and does not pass at 672x384. This matches the 10Eros-Max card's
advice (first pass at 0.4-0.6 MP: 896x512 is 0.46 MP, 672x384 is 0.26 MP).

VBench: three fast dimensions (subject_consistency, background_consistency, imaging_quality) running
through `fasth3-score` as detached job `score789` (run 3107), logs in `cmp/vb/fast/f{8,4}_k*_s*.log`;
motion_smoothness and dynamic_degree are not scored (19 min per clip on the 4 shared places).

## Run B rows: 10 s (243 frames), Sol on, 10Eros-Max (read 07:15 PST 11-27, run 3107; rows in rows-b243.txt)

Exabox node bh-glx-120-a07u02, `H3_SOL_ATTN=1`, 1344x768, fox prompt, 64 gens. Timed loop: arms
alternate per seed, seeds 0-2. Wall = text encode + denoise + audio + VAE decode, no export.
The low-res stage runs dense; the full-size steps run with Sol.

| cell (jobs) | wall median (min-max) s | step durations median (s) | vs k0 wall | residue |
|---|---|---|---|---|
| f4 k0 (240622) | 8.919 (7.849-9.168) | 2.673, 1.496, 1.498, 1.499 | | |
| f4 k1 (240622) | 9.138 (8.615-9.682) | 1.733, 2.926, 1.493, 1.501 | +0.219 | +0.016 |
| f4 k2 (240622) | 7.099 (6.425-7.459) | 1.054, 0.357, 2.079, 1.498 | -1.820 | +0.050 |
| f4 k2@2/3 (240675) | 6.538 (6.463-7.974) | 0.874, 0.709, 1.631, 1.5 | -2.381 | +0.090 |
| f4 k3 (240622) | 6.299 (5.766-6.879) | 1.285, 0.354, 0.355, 2.504 | -2.620 | +0.049 |
| f8 k0 (240622, 240675) | 14.739 (14.632-14.822) | 2.473, then 1.502-1.510 x7 | | |
| f8 k1 | 14.672 (14.653-14.681) | 1.484, 2.42, 1.494-1.505 x6 | -0.067 | +0.034 |
| f8 k2 | 13.385 (13.383-13.418) | 1.474, 0.351, 2.281, 1.498-1.504 x5 | -1.354 | +0.005 |
| f8 k2@2/3 (240675) | 13.958 (13.566-14.242) | 1.279, 0.709, 2.494, 1.498-1.509 x5 | -0.781 | +0.017 |
| f8 k6 | 9.993 (9.991-10.107) | 1.81, 0.354-0.358 x5, 3.181, 1.494 | -4.746 | -0.014 |
| f8 k6@2/3 (240675, 240886) | 11.052 (11.023-12.164) | 2.373, 0.707-0.712 x5, 1.861, 1.499 | -3.687 | +0.017 |
| f8 k7 | 7.675 (7.661-7.680) | 1.269, 0.352-0.357 x6, 2.512 | -7.064 | +0.013 |

Residue = wall change minus the change summed over the sections (encoder, each step, hand-off,
audio, VAE decode). Other stages: encoder 0.21-0.22 s, audio 0.056-0.058 s, VAE decode 1.42-1.45 s
(13 waves, 392 units); export 0.34-0.44 s (not in wall). Steady step at 243 frames: full size with
Sol 1.48-1.51 s; 672x384 dense 0.354-0.358 s (0.24x); 896x512 dense 0.706-0.712 s (0.47x).
0 program-cache misses in every timed cell.

Repeated-arm gens (seed 0, 4 forwards; the numbers to quote for a served config, because the
timed loop adds 0.2-1.5 s to every stage start, default arm included):
- k0: 7.79, 7.81, 7.86 (240622), 7.80, 7.80, 7.84 (240675), 7.83, 7.82 (240886) s; steps
  1.59-1.61, 1.48, 1.48, 1.48.
- k3 at 672x384: 4.61, 4.65 (240622), 4.57, 4.60 (240675) s; steps 0.51-0.54, 0.34, 0.34-0.35,
  1.62-1.66. 3.2 s below k0.
- k1 at 896x512: 7.26, 7.23 (240675), 7.23, 7.27 (240886) s; steps 0.87-0.88, 1.62-1.65, 1.48,
  1.49. 0.57 s below k0.
- `ref` gens: f4 k0 8.25 s, f8 k0 14.74 s. First gen of a new size: k3 46.80 s (19 denoising
  programs compiled, job 240622) and 9.91 s (240675, cache on disk); k1@2/3 43.09 s (18) and
  11.33 s. Cold gens: 299.70, 113.38, 127.63, 255.28, 134.03 s (jobs in id order).

Reconciliation (repeated arms):
- k3 at 672x384: 3 steps x (1.48 - 0.34) = 3.42 s saved. Stage starts: low-res 0.18 s + hand-off
  and full-size start 0.16 s, against k0's one start 0.12 s: 0.22 s added. 3.42 - 0.22 = 3.20 s;
  measured 7.82 - 4.61 = 3.21 s. Residue 0.01 s.
- k1 at 896x512: (1.48 - 0.71) = 0.77 s saved, 0.17 + 0.15 - 0.12 = 0.20 s added: 0.57 s; measured
  0.57 s.

Estimates for a served config (not measured as repeated arms):
- k2 of 4 at 672x384: 7.82 - 2 x (1.48 - 0.354) + 0.22 = about 5.8 s.
- k2 of 4 at 896x512: 7.82 - 2 x (1.48 - 0.707) + 0.20 = about 6.5 s (its timed cell, which ran
  with almost no stage-start extra, measured 6.54 s).

Distance to the acceptance lines:
1. Whole clip at 3.7 s (10 s clip, 4 forwards): default with Sol on this node 7.8 s. k3 at 672x384
   4.6 s measured (0.9 s short), but k3 fails the look at 6 s on 3 of 5 seeds. k2 at 672x384 about
   5.8 s (2.1 s short; passes the look, does not pass the audio check). k2 at 896x512 about 6.5 s
   (2.8 s short; passes look and audio at 6 s).
2. Every sparse step 1.55x over dense: this branch does not change the full-size Sol step
   (1.48-1.51 s here). A low-res dense step takes its place at 0.354 s (4.2x faster) or 0.707 s
   (2.1x faster).

Slurm jobs of run B (cluster exabox, node bh-glx-120-a07u02, ends in PST): 240596 ended 03:42:43
exit 75; 240622 ended 04:18:04 exit 75; 240675 ended 04:54:13 exit 75; 240760 ended 05:23:32
exit 75; 240886 ended 05:35:01 exit 0. Exit 75 = the driver's "not done, resubmit" code at its
time limit. Purpose: the 10 s Sol rows above.

Scripts added: sheetb-789.sh (run B's detail sheets and audio check), vbsum789.py (table from
score789.sh's logs).

## Look and audio check of run B's clips: 10 s, Sol on (07:18 PST 11-27, run 3107)

Sheets: /home/smarton/fasth3/data/t789/cmp/sheets/detailb{4,8}_s{0,1,2}.png (frames 80 and 200,
full-resolution centre crops; rows at 4 forwards: k0, k1, k2, k3, k2@2/3; at 8 forwards: k0, k2,
k6, k7, k2@2/3, k6@2/3). Two frames per clip, 3 seeds; not whole clips.
- 4 forwards: k1 and k2 at 672x384 and k2 at 896x512 pass on all 3 seeds (the default with Sol is
  itself soft at seeds 0 and 2; the low-res arms are no softer). k3 fails on all 3: doubled ear
  contour at seed 2, dark streaks beside the eyes at seed 0, a crease across the forehead at seed 1.
- 8 forwards: k2 and k6 pass at both sizes on all 3 seeds (small green flare-like specks on the
  face where the sun is in frame). k7 fails on all 3 (smeared eyes and nose, rippled contours,
  doubled ears).
- Same rule as at 6 s: at least two full-size forwards after the hand-off.

Audio check (#707's script, each arm against k0 of the same seed, 3 seeds; measured, nobody
listened; results in cmp/b/f{4,8}_k*/audio.txt):
- 896x512 arms (k2 of 4, k2 and k6 of 8): no figure differs. Log-mel distance 0.39-0.54 dB against
  0.67 dB (4 forwards) and 1.18 dB (8 forwards) between two default seeds.
- 672x384 arms: left-right correlation differs at 4 forwards (0.47 in the default, 0.67 at k1,
  0.86 at k2, 0.88 at k3) and at 8 forwards with k6 and k7 (0.66 to 0.93; peak 0.08 to 0.25;
  spectral centroid 814 to 515 Hz); k2 of 8: centroid 814 to 537 Hz. Log-mel distance 0.29-0.78 dB.
So the 6 s finding repeats at 10 s with Sol: 896x512 leaves the audio alone, 672x384 pulls it
toward mono. Cause not looked for.

VBench: score789 (detached by run 3107, fast dimensions, 44 clips of run A) had scored 1 clip (488 s) at
07:19 PST: one clip at a time through the 4 shared scoring places, about 6 h for all 44. Table once it has: `python_env/bin/python
tt-project/t789/vbsum789.py`. Run B's clips are not in its lists.
