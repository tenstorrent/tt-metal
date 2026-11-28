**Low-res first steps with the learned x2 upscaler: result (10Eros-Max beta7, 1344x768, 6 s, 8 forwards, seeds 0-4, blx04)**

Answer: the learned x2 latent upscaler that NVIDIA's Sol-H3 uses is public and runs here, but it does not make low-res first steps better than the plain trilinear upscale, and on the host CPU it costs about 290 s for a 6 s clip. All four low-res arms score level with the default clip on VBench (every difference is smaller than the default's own spread between seeds; 3 of 5 dimensions scored), and I saw no tile seams or artifacts in any of them. The side-by-side sheet for your look is on blx04: `/home/smarton/fasth3/private/lowres-upscaler-sheet/index.html` (default beside each arm, same seeds and frames, all 25 clips). I do not propose a TT port of the upscaler: trilinear gives the same quality at no cost.

| arm | forwards low + full | upscaler s (host CPU) | denoise s | whole clip s | PSNR dB mean / min | PCC mean / min | audio cosine mean / min | VBench change against default: subject / background / imaging | verdict |
|---|---|---|---|---|---|---|---|---|---|
| default, full size | 0 + 8 | none | 9.32 | 10.93 | reference | reference | reference | 0.9657 / 0.9671 / 0.6790 (its own values) | reference |
| 2 low-res, trilinear | 2 + 6 | none | 8.81 | 9.96 | 12.18 / 10.47 | 0.596 / 0.405 | 0.408 / 0.091 | -0.0013 / -0.0009 / +0.0029 | VBench level with the default; no seams or artifacts seen; your look decides |
| 2 low-res, learned | 2 + 6 | about 290 | 8.80 | 9.98 on the device, about 300 with the upscaler | 12.60 / 10.77 | 0.623 / 0.427 | 0.435 / 0.104 | -0.0033 / +0.0047 / -0.0032 | VBench level with the default; no seams or artifacts seen, a little softer than trilinear; your look decides |
| 5 low-res, trilinear | 5 + 3 | none | 7.44 | 8.96 | 11.95 / 10.39 | 0.591 / 0.418 | 0.282 / 0.080 | -0.0001 / -0.0031 / +0.0104 | VBench level with the default; no seams or artifacts seen; your look decides |
| 5 low-res, learned (closest to the card's shape) | 5 + 3 | about 290 | 6.73 | 7.86 on the device, about 298 with the upscaler | 12.10 / 10.62 | 0.595 / 0.429 | 0.299 / 0.109 | -0.0048 / +0.0034 / -0.0067 | VBench level with the default; no seams or artifacts seen, a little softer than trilinear; your look decides |

Times are medians of 5 seeds with no compile in them. Low-res forwards run at 672x384. The learned arms' device time does not contain the upscaler: it ran on the host CPU between two device jobs, and the second job loaded its output (checked: the low-res latents of both jobs are identical).

How to read the quality numbers
- PSNR near 12 dB means every low-res arm is a different take of the same prompt, which any change to the first steps gives. PSNR, PCC and audio cosine are a first pass only; no arm is ruled out by them. The learned upscaler moves PSNR by +0.4 dB (2 low-res forwards) and +0.15 dB (5) over trilinear.
- The VBench changes are inside the default's own spread between seeds (subject 0.959-0.974, imaging 0.649-0.702). Motion smoothness and dynamic degree were not scored: at about 19 minutes a clip they could not finish by 12:00 PST.
- Why the upscaler can hardly matter at these points: at the hand-off the upscaled picture is mixed with fresh noise and keeps 2.8% weight after 2 forwards (noise level 0.972) and 12.3% after 5 (noise level 0.877). The full-size forwards after it make almost all the detail.
- My look at all five seeds: no tile seams, no block artifacts. The trilinear rows are as sharp as the default; the learned rows are a little softer in the fur on seeds 1, 2 and 4.

Reconcile (seconds, medians of 5 seeds)
- A forward takes 1.046 s at full size and 0.282 s at low res.
- Default: 10.93 = encoder 0.20 + denoise 9.32 + audio 0.05 + VAE 1.29 + 0.08 between stages. Denoise 9.32 = 8 x 1.047 + 0.92 set-up before the first forward + 0.03.
- 2 low-res, trilinear: 9.96 = 0.20 + 8.81 + 0.05 + 0.88 + 0.02. Denoise 8.81 = 2 x 0.282 + 6 x 1.046 + 1.20 set-up before the first low-res forward + 0.75 before the first full-size forward + 0.02.
- 2 low-res, learned: 9.98 = 0.30 + 8.80 + 0.05 + 0.85 - 0.01. Denoise 8.80 = 2 x 0.282 + 6 x 1.045 + 0.67 + 0.95 + 0.35 outside the step timers (most likely this arm's loading and checking of the saved latents; not profiled).
- 5 low-res, trilinear: 8.96 = 0.20 + 7.44 + 0.05 + 0.91 + 0.38 between stages (medians taken per column; whole clips ranged 8.51-9.45). Denoise 7.44 = 5 x 0.282 + 3 x 1.046 + 1.28 + 1.62.
- 5 low-res, learned: 7.86 = 0.20 + 6.73 + 0.05 + 0.85 + 0.04. Denoise 6.73 = 5 x 0.282 + 3 x 1.044 + 1.32 + 1.00 - 0.13 (medians taken per column).
- Residue named: the set-up before a stage's first forward. A two-stage run pays it twice, which takes back 1.0 s (2 low-res forwards) to 2.0 s (5) of the 1.5 s and 3.8 s the cheaper forwards save. That is why the denoise stage gains only 0.51 s (2 low-res forwards) and 1.88 s (5, trilinear) or 2.59 s (5, learned arm's job). It was not profiled here.
- In the 4-forward timing clips of the same jobs that set-up is only 0.1-0.2 s per stage (first forwards 1.16 s at full size, 0.44 s at low res, 1.19 s after the switch to full size), so the 0.7-1.6 s in the 8-forward clips is not a fixed cost of running two stages. What differs was not looked at.
- The whole-clip gains (0.97 s, 1.97 s, 3.07 s) are about 0.4 s larger than the denoise gains because the default rows' VAE stage took 1.29 s against 0.85-0.91 s in the other arms for the same decode. That 0.4 s is not a low-res gain; its cause was not looked at.
- The two 5-forward arms run the same forwards; their 1.1 s difference is that set-up (1.62 s against 1.00 s) in two different jobs, not the upscaler.
- Video export (about 0.27 s) is outside the whole-clip time in every row.

The upscaler's own time, and what it would have to cost on TT
- Host CPU: 288-297 s for a 6 s clip at 8 threads (455-503 s for the later six clips, on shared CPUs); 672 s at the 10 s size on 4 threads.
- Work: 24 3D-convolution blocks at 512 channels, about 62 trillion multiply-adds for a 6 s clip (72 processed latent frames x about 856 billion).
- To beat the default it would have to run in under 1.0 s (2 low-res forwards) or 2.0-3.1 s (5) per 6 s clip on TT, about 100 to 300 times faster than the host. Against trilinear it has nothing to pay with, because quality is the same. Our H3 path on TT has no 3D-convolution stage to take a time from (the H3 decoder is attention-based).

Against NVIDIA's 3.7 s for the 10 s clip: the 6 s clip alone takes 10.9 s by default here and 7.9-9.0 s with 5 low-res forwards, so low-res first steps close about 2 to 2.6 s of a gap of more than 7 s. No 10 s row was run in this task. Timing only, no quality check: the 4-forward warm-up clips of the same jobs took 5.5-6.0 s at full size and 3.3-3.9 s with 3 low-res forwards and 1 full-size forward (6 s length).

Model card beside what we ran
- Card (TenStrip/10Eros-Max, v1.0 paragraph): "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7 version. First pass MP resolution around 0.4-0.6 will produce better quality." Its workflow finishes an 8-forward pass at low resolution, upscales the clean latent with the LBH 2D upscaler, then runs 3 forwards from noise level about 0.81.
- Model: we ran beta7, as this task was set; the card's text is for v1.0. Not an arm here.
- First-pass size: ours is 672x384 (0.26 MP), the size NVIDIA uses and the only one that doubles exactly to 1344x768; the card says 0.4-0.6 MP. The 896x512 first pass belongs to the trilinear task (#789).
- Upscaler: we ran the 3D variant, the one NVIDIA pins and your order named; the card's workflow uses the 2D variant. Not an arm here.
- Recipe: the card spends 11 forwards (8 finished low-res, then 3). Ours splits one 8-forward schedule 5 + 3, so the upscaler sees an unfinished estimate. The card's exact recipe was not run. By arithmetic from the measured forwards it would take about 9 s plus the upscaler (8 x 0.282 + 3 x 1.046 = 5.4 s of forwards, 2.3-2.9 s of set-up, 1.1 s for the other stages): no faster than 5 + 3 with trilinear. That is an estimate, not a measurement.
- Sparsity (the card's 10% and 13% settings): not part of this task; all arms here use dense attention.

Sources read
- Card: https://huggingface.co/TenStrip/10Eros-Max (README and its workflow `H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`).
- Sol-H3 paper, arXiv 2609.35110, section "Cross-resolution two-stage generation": "the learned H3 x2 upscaler first raises the draft resolution".
- NVIDIA's code: https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3 (commit 1006b6a2); `Sol-H3-RTX5090/configs/checkpoints.json:119-125` pins `LBH-123-AI/Minimax_h3_latent_Upscaler`. NVIDIA ships no upscaler of its own.
- Upscaler: https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler (weights, Apache-2.0, commit 85a01870) and https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (code, MIT; `nodes/minimax_h3_latent_upscaler_3d.py` read, never run; our module is written from it).
- NVIDIA's 3.7 s is the project's target figure from the Sol-H3 results.

Files and jobs
- Sheet: `/home/smarton/fasth3/private/lowres-upscaler-sheet/index.html` (pictures in `png/`, clips in `mp4/`).
- One clip per arm: `/home/smarton/fasth3/data/t808/out/f158_fw8/k0/t2v_fox_s0.mp4`, and the same name under `k2t/`, `k2u/`, `k5t/`, `k5u/` (seeds 0-4 each).
- One still per arm: `/home/smarton/fasth3/data/t808/cmp/f158_fw8/stills/k0_s0.png`, `k2t_s0.png`, `k2u_s0.png`, `k5t_s0.png`, `k5u_s0.png`.
- Contact sheets: `/home/smarton/fasth3/data/t808/cmp/f158_fw8/sheets/k0.png`, `k2t.png`, `k2u.png`, `k5t.png`, `k5u.png` (one row per seed) and `detail_s0.png` to `detail_s4.png` (all five arms, full-resolution crops).
- Jobs: blx04 broker job 804 (default and trilinear arms, ended 04:35 PST) and job 820 (learned arms, ended 07:58 PST). Job 802 ran out of time on cold kernel compiles (exit 7) and was rerun as 804.
- Weights: `/home/smarton/fasth3/data/t808/weights/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`, 690,592,992 bytes, sha256 `4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6` (equal to Hugging Face's metadata and to NVIDIA's pin). Licences: weights Apache-2.0, node code MIT. Loaded with safetensors only.
- Upscaler code: our copy of the network, its CPU test and the host scripts that ran it (`h3_latent_upscaler.py`, `test_h3_latent_upscaler.py`, `upscale808.py`, `upscale808.sh`, `diag808.py`, `diag808b.py`) were removed from the tree; they are at root commit `17fab8855a2` (`git show 17fab8855a2:tt-project/t808/<file>`), from where the learned arms can be rerun.
- The one-shot runners of the finished steps (`vb3-808.sh`, `pipe808.sh`, `build808.sh`) were removed too; they are at the same commit.
- Rows: `tt-project/t808/rows-f158_fw8.txt`; quality: `/home/smarton/fasth3/data/t808/cmp/f158_fw8/quality.json`; VBench logs: `/home/smarton/fasth3/data/t808/cmp/f158_fw8/vb3/`.

Not run
- The 4-forward arm and the 10 s row: they were to run only once the card-shape arm passed, and that verdict is now your look.
- Motion smoothness and dynamic degree (time).
- A check of our copy of the upscaler on a clean full-size latent (shrink it, upscale it, compare with trilinear). An independent review found the module matches the published code line by line, but this check would be needed before any port.
