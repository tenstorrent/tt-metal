# t707: 10Eros H3 LoFi ring matmuls: VBench on 5 seeds, an audio check, then the default decision

Order o80, user #796. Base: #702's A/B (`tt-project/t702/NOTES.md`): flag `MINIMAX_H3_SDPA_MM_FIDELITY` (commit
f54355e39aa on ltx-rt ba46fbe2627, not pushed, default HiFi2). LoFi is 15.8% faster per step, and its clips are a
different sample from HiFi2's (PSNR 14-24 dB, audio PCC 0.14-0.70 on seeds 0-2), so quality is judged here on 5 seeds
with VBench, an audio metric and stills. No default changes in this task; no push (measurement and notes only).

## Design

- Seeds 3 and 4, both arms: `run707.sh <hifi2|lofi>` on blx06 through its broker (preemptable, -t 600, budget 540 s).
  It is run702.sh with `T702_SEEDS=3,4` and its own output folder `~/fasth3/data/t707/out_<arm>` (run702.sh wipes
  `data/t702/out_<arm>`, which holds seeds 0-2). Same staged tree (ledger #5604), driver `t702/test_t702_drive.py`
  with sulphur's audio trace guard, cases, caches and served env. `blx06-submit.sh` submits one job;
  `chain707.sh` runs hifi2 then lofi with `chain_job` (state `chain707.state`, results `chain707.results`, end
  marker `chain707.done`), checks 32 chips after each job and stops with exit 40 on a drop.
- After the jobs the chain runs `post707.sh` on blx06 (CPU): `t702/cmp702.py` with `T702_ROOT=data/t707` (PSNR/PCC,
  stills, mp4s of seeds 3-4 -> `data/t707/cmp/`), then `audio707.py` (seeds 0-4 -> `cmp/audio.txt`, `audio.json`,
  `cmp/listen/*.wav`). It fetches `cmp/` to blx04 and runs `T707_SUM=1 vb707.sh 0 1 2 3 4`.
- VBench: its own venv `~/fasth3/data/t707/vbench_env` on blx04 (`vbenv707.sh`, the recipe of
  `models/tt_dit/models/MiniMaxH3.md`; vbench 0.1.5, torch 2.14.1 on CPU, numpy 1.26.4), weights in
  `data/t707/vbench_cache`. `vb707.sh <seeds>` runs `t444/vb444.py` per clip (4 threads, 6 at a time, nice 19) on the
  mp4s in `data/t702/cmp/videos` (seeds 0-2) and `data/t707/cmp/videos` (seeds 3-4); results `data/t707/vb/*.log`.
  `vbsum707.py` writes `data/t707/vb/vbench.txt` and `vbench.json`.
- Verdict rule, fixed before any VBench or 5-seed audio figure was seen: per mode and dimension, the lofi-hifi2 gap
  (mean over 10 clips, paired by clip) is "within spread" when |gap| <= hifi2's seed-to-seed sd (within case,
  pooled); "lower"/"higher" when it is larger than that and than 2 standard errors of the paired gap.
- Audio: log-mel distance (80 mels, dB) of lofi against hifi2 at the same seed, beside hifi2 against hifi2 at another
  seed; and per-clip figures without a reference (level, peak, clipping, centroid, energy above 8 kHz, flatness,
  silence, L/R correlation) with the same rule.

## State

- 2026-11-20 05:33 PST: venv built (`vbench ok 2.14.1+cu130 1.26.4`). t707 folder staged on blx06, ledger #5621
  (ends 2026-11-27). audio707.py tried on seeds 0-2 there: it runs (mel distance lofi-vs-hifi2 0.25-0.57 of the
  seed-to-seed distance; L/R correlation 0.011 lower with lofi, to be read again on 5 seeds).
- 05:34 PST: launched from run 2749, both detached and resumable:
  `chain707` (log and rc in `tt-project/state/runs/2749/`) and `vb707a` (`vb707.sh 0 1 2`).

- 05:36 PST: the chain's first submit waits for the `blx06-device` lock (Quad task #13447's reset series holds it
  for each of its jobs); the broker queue then had 797 and 798 (sulphur yield guards), 799 (tray test) and 802
  (Quad) ahead. The first VBench clip passed the DINO and CLIP downloads and was in motion_smoothness after 2 min.
  Hand-off: waiting on `ttp detach --check` of `chain707.rc` and `vb707a.rc` (run 2749).

- 06:10 PST: blx06 job 812 (hifi2, seeds 3-4) completed, exit 0, 32 chips after. blx04 soft-rebooted after 06:12
  PST; the daemon relaunched both detached jobs. The chain adopted job 812 from `chain707.state` ("already ended
  (recorded); not submitting again") and submitted the lofi arm once: job 821, completed 06:53 PST, exit 0, 32 chips
  after, same blx06 boot (fa945b2e). `post707.sh` rc 0 at 06:54 PST. `vb707a` (seeds 0-2) was relaunched by the
  daemon with its recorded 24 cores and ended rc 0 at 08:28 PST before a wake could relaunch it with 4 (the
  coordinator's 05:58 PST update); the chain's own VBench pass (seeds 3-4, summary) ended rc 0 at 09:54 PST.
  `chain707.done` = 0. No device job is left; nothing was submitted twice.
- 10:05 PST (run 2784): results read, `motion707.py` and `blurcal707.py` added and run (CPU, blx04), stills and
  1:1 crops looked at (`data/t707/cmp/sheets/`). Verdict below.

## Results (seeds 0-4, 2 cases x 2 modes, 10 clips per mode and arm)

Valid A/B: flag line hifi2 `None -> None`, lofi `'lofi' -> MathFidelity.LoFi`; 0 of 8 new clips byte-identical.
Seeds 3-4 against hifi2: PSNR 14.3-23.5 dB, PCC 0.67-0.94, audio PCC 0.15-0.62: a different sample, as in #702.

Measured tree: ltx-rt ba46fbe2627 + f54355e39aa (blx06, ledger #5604). Landed on ltx-rt as 3fc308b8b8e (same two
files and line counts) + 62b9774ca86 (moves the env parser to `utils/tensor.py` `math_fidelity_from_env`): same
behaviour, so the verdict holds for the landed flag.

Speed, seeds 3-4, median of 4 clips (`cmp/table.txt`): t2v 2261 -> 1902 ms/step (-15.9%), clip 11.15 -> 9.69 s
(-13.2%); fl2v 2676 -> 2258 ms/step (-15.6%), clip 13.40 -> 11.79 s (-12.0%). VAE 1.35 s in both.

VBench (`data/t707/vb/vbench.txt`), hifi2 -> lofi (gap; hifi2 seed sd; gap se). All ten rows "within spread":

| mode | dimension | hifi2 | lofi | gap | seed sd | gap se |
|---|---|---|---|---|---|---|
| t2v | subject_consistency | 0.9611 | 0.9628 | +0.0017 | 0.0072 | 0.0007 |
| t2v | background_consistency | 0.9601 | 0.9649 | +0.0047 | 0.0070 | 0.0031 |
| t2v | motion_smoothness | 0.9934 | 0.9937 | +0.0002 | 0.0002 | 0.0001 |
| t2v | dynamic_degree | 0.60 | 0.50 | -0.10 | 0.3162 | 0.10 |
| t2v | imaging_quality | 0.7542 | 0.7558 | +0.0016 | 0.0112 | 0.0030 |
| fl2v | subject_consistency | 0.8174 | 0.8170 | -0.0004 | 0.0140 | 0.0017 |
| fl2v | background_consistency | 0.8806 | 0.8794 | -0.0012 | 0.0090 | 0.0022 |
| fl2v | motion_smoothness | 0.9903 | 0.9906 | +0.0003 | 0.0017 | 0.0005 |
| fl2v | dynamic_degree | 1.00 | 1.00 | 0 | 0 | 0 |
| fl2v | imaging_quality | 0.7521 | 0.7465 | -0.0057 | 0.0064 | 0.0016 |

t2v dynamic_degree is one clip (t2v_ex1_s3) going 1 -> 0. fl2v imaging_quality is lower in 9 of 10 clips (about
3.5 se), still inside the seed sd.

Motion and sharpness without a reference (`motion707.py`, `cmp/motion.txt`), all "within spread" by the rule but
one-sided:

| mode | figure | hifi2 | lofi | gap | seed sd | gap se | lower in |
|---|---|---|---|---|---|---|---|
| t2v | motion (mean abs luma change) | 2.061 | 1.932 | -0.129 (-6.3%) | 0.153 | 0.040 | 10 of 10 |
| t2v | sharpness (Laplacian variance) | 141.4 | 128.6 | -12.7 (-9.0%) | 18.1 | 2.3 | 10 of 10 |
| fl2v | motion | 6.013 | 5.742 | -0.270 (-4.5%) | 0.491 | 0.134 | 7 of 10 |
| fl2v | sharpness | 122.3 | 104.8 | -17.5 (-14.3%) | 22.7 | 5.8 | 10 of 10 |

Scale for the sharpness gap (`blurcal707.py`, `cmp/blurcal.txt`): blurring the hifi2 clips with a Gaussian of sigma
0.34 px (t2v) or 0.37 px (fl2v) lowers the Laplacian variance by the same amount. That is a sub-pixel blur at
1344x768.

Audio (`cmp/audio.txt`): log-mel distance of lofi to hifi2 at the same seed is 0.28-0.55 of hifi2's distance to
another seed (t2v ex1 1.84 vs 6.49 dB, t2v ex2 1.24 vs 3.91, fl2v ex1 3.52 vs 6.42, fl2v ex2 1.27 vs 4.05); the
largest single clip is fl2v_ex1_s0, 5.00 dB against a seed-to-seed minimum of 5.34. Of 16 reference-free rows, 13
are within spread. t2v L/R correlation 0.9677 -> 0.9587 (-0.0090, sd 0.0087, se 0.0021) "differs" (fl2v -0.0003).
The two clipped-sample rows read "outside spread, not significant": hifi2 never clips (sd 0) and lofi clips a few
samples (0 -> 1.5e-5% in t2v, 1e-4% in fl2v). One-sided shifts inside the spread: level +0.73 dB (t2v) and +0.87 dB
(fl2v), peak 0.81 -> 0.87 and 0.77 -> 0.85, energy above 8 kHz 0.398 -> 0.302% (t2v) and 0.360 -> 0.317% (fl2v).
0 non-finite samples. Pairs to hear, `cmp/listen/<tag>_{hifi2,lofi}.wav`: t2v_ex1_s3 (2.54 dB),
t2v_ex2_s3 (2.01), fl2v_ex1_s0 (5.00), fl2v_ex2_s0 (2.20).

Visuals: whole frames and 1:1 crops of fl2v_ex1 s0/s1, t2v_ex1 s3/s4, fl2v_ex2_s3 (frames 12 and 120) and
t2v_ex2_s4 (frame 120). Both arms show the same scene as a different sample. No artifacts, noise or blockiness in
lofi, and no softening that I can see at 1:1. I did not listen to the audio; the four pairs are for a person.

## Verdict

LoFi ring matmuls pass the brief's test on 10Eros H3 as sulphur serves it: every VBench dimension is within
hifi2's seed-to-seed spread in both modes, the audio is closer to hifi2 than another hifi2 seed is, and the frames
show no fault. Clips are 12-13% shorter.

It is not strictly neutral. LoFi clips carry slightly less fine detail on average: sharpness lower in 20 of 20
clips (the size of a 0.34-0.37 px blur), motion lower in 17 of 20, fl2v imaging_quality lower in 9 of 10, audio
about 0.8 dB louder with less energy above 8 kHz, t2v stereo correlation 0.009 lower. Each is inside the spread
and none is visible in the frames, but they point the same way, so further LoFi steps (FF up, to_qkv) must be
judged against hifi2, not against this arm, or the losses add up unseen.

No default was changed here. Follow-ups proposed in the hand-off: (a) make lofi the default for 10Eros H3 on
ltx-rt, (b) the LoFi A/B for the FF up and to_qkv matmuls (3529 from #700).

Left in place: blx06 staging of this folder (ledger #5621, ends 2026-11-27) and the raw frames in
`data/t707/out_<arm>` there.
