# Task 1997: beyond the gap list, ErosMax web default 8 + 3, 10 s 1344x768 (read only, 12-16 PST)

Answer: no route to 8.0 s exists on 8 + 3. The 11 forwards alone are 11.1 s (8 x 0.668 + 3 x 1.92). With task 1971's listed cuts the clip is about 10.1 s. With 8 + 2 as well, the forwards are 9.18 s and the floor is about 9.2-9.5 s. Under 8.0 s needs a different recipe: the stream split 2 small + 2 full is measured at 7.77 s (task 1777, holds), or Sol on the full pass plus a smaller small pass (untested).

blx04 reason: no device job is sent; records, code and the card only.

gap: 13.63 s now (LCM device step on). Target 8.0 s: gap 5.63 s (older 3.7 s line: 9.93 s). Listed cuts (task 1971 note 11:12 PST 12-16): 8 + 2 about 1.9 s (high risk), decode host part up to 0.6, LCM step extra 0.33 + up to 0.3, first-step set-up up to 0.27, small decode ops 0.03-0.10: about 3.5 s, clip about 10.1 s, gap left 2.1 s (6.4 s to 3.7 s). Open cuts beyond the list, estimates: Sol on full forwards 0.9-1.4 s, smaller small pass 1.7-2.1 s, bf8 linears 0.4-0.7 s, to_qkv lofi about 0.2 s, step cache 0-0.5 s.

reconcile: 8 x 0.668 = 5.34 s + 3 x 1.92 = 5.76 s = 11.10 s forwards; + text 0.37 + pictures 0.30 + upscale 0.30 + sound 0.06 + decode 1.22 = 2.25 s -> 13.35 s against 13.63 s measured. Residue 0.28 s = first-step set-up and host work of the LCM steps (task 851 table write 0.27 s; task 1971 stage rows 5.4 + 5.9 absorb part of it).

sources: Sol-H3 (NVIDIA) README.md:55,63-65 and h3_runtime/engine.py:22,330-333 under tt-project/state/runs/3048/src/sana/models/minimax_h3, paper arXiv 2609.35110 (local /home/smarton/fasth3/data/t775/web/solh3.txt): 3.73 s on 8 B300 is a 4-forward run, tau 1.0, 1 dense step, 2 dense layers, INT8 QKV / FP8 output transport, parallel VAE decode. 10Eros-Max card on Hugging Face (read through a summarising fetch, quotes may not be exact). HyperFlow/LightX2V repos: only via user msg 999 (Sol on few-step models). Vendor claims are NVIDIA's, not measured by us.

model card: 8 first-pass steps, LCM sample path, shift 12 video / 3 audio, learned latent upscaler, 3 refine steps at denoise 0.3: same as ours. First-pass size card 0.4-0.6 MP; ours 896x512 = 0.459 MP; the workflow's 0.3 MP at 1.83x is untested (task 1037). Card adds a x1.3 pixel upscale after a smaller second pass: we have none, untested. Sparsity 10% / 13% from step fraction 0.2: we run dense on full forwards (reason: v1t entry missing in SOL_DEFAULT_ON_WEIGHTS, policy.py:132, because sparse made still background flicker more on the judged clip; two-pass Sol held for the user's look, task 1022). Sampler: card says Euler/Simple for the turbo; we use LCM (arm: Euler 3 + 1 on streams). The card gives no step split: 8 + 3 is the workflow's. Not read: the "Newer Ref2va ErosMax" workflows.

Switches off here (origin/ltx-rt policy.py / pipeline_minimax_h3.py):
- Sol attention: off by default for v1t (H3_SOL_ATTN=0). Measured 1873-1888 -> 1414 ms a forward at 10 s, 8 forwards (task 764, job 685); 1049 -> 750 ms at 6 s (task 807). The 8 small steps stay dense; with dense_steps=3 the 3 full steps would also be dense, so it needs lower dense_steps or H3_SOL_COUNT_LOWRES. Estimate 0.9-1.4 s on 3 full forwards (about 0.46 s each). Risk medium: background flicker.
- Pruned speed defaults (PRUNED_SPEED_DEFAULTS_OFF, policy.py:139): the served worker and run1971.sh set SDPA lofi, FF-up lofi, balanced pins and tile overlap 32 back on by env, so only to_qkv stays hifi2 (about 0.02 s a forward, 0.2 s a clip, estimate; seed 44 vs 42 disagree, tasks 1150/1168/1191).
- Held masks, plan cache: Sol only, nothing here (task 773: 0 at 10 s).
- Step cache: excludes two-pass; no v1t default (policy.py ~415-450). 0.
- Chunked decode: already tile-parallel (1.22 s). NVIDIA's parallel decode 7.55 -> 1.16 s is on 8 ranks. Sol-H3-VAE was 0.86 s slower (task 924). At most 0.1-0.2 s more.
- Low-res first steps: already the small pass (2/3 scale). 1/2 scale not run: estimate 1.7-2.1 s, high risk.
- bf8 linears: not measured. Row-parallel output projection: no record found.

conclusion (ranked; seconds are estimates unless marked measured; "streams" = stream 3 + 1 clip):
| # | Lever | Seconds a clip, source | Risk | Test | Streams |
| 1 | Change the split (3 + 2, 2 + 2) | stream 2 + 2 measured 7.77 s, 3 + 2 8.45 s, as served 9.25 s (task 1777, calm host); 6 + 2 and 4 + 2 missed on 8 + 3 (task 1971 job 118) | the web default changes; user decides | 1 job about 10 min + CPU rescore | no, streams are 3 + 1 at 5.97-6.4 s |
| 2 | Smaller small pass (1/2 scale) | 1.7-2.1, Sol-H3 paper | high (detail) | 2 jobs about 20 min + rescore | little |
| 3 | Sol on the 3 (or 2) full forwards | 0.9-1.4 (0.4-0.7 on 2), tasks 764/807 | medium, still-background flicker | 2 jobs about 20 min + user look | yes, small |
| 4 | bf8 linears | 0.4-0.7, untested | medium | 2 jobs about 20 min | yes |
| 5 | Step cache on the full pass | 0-0.5 | medium | 1 job | no |
| 6 | to_qkv lofi | about 0.2 | seed-dependent | 1 job | yes |
| 7 | Card's x1.3 pixel upscale after a smaller second pass | 2.5-3 | unknown | needs a build first | no |
Route to 8.0 s on 8 + 3: none. Floor about 9.2-9.5 s (8 + 2 and every listed cut). Paper routes: 8 + 2 + smaller small pass (-1.7 to -2.1) -> 7.3-8.0 s, plus Sol on 2 full forwards -> lower; both untested. Cheapest: change the split to 3 + 2 (8.2-8.5 s now, under 8.0 s with the listed cuts that survive).
