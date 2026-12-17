# Task 2040: ErosMax web default first + last 10 s (8 small + 3 full LCM, device LCM step on): the card's 0.3 MP first pass (736x416) against as served

Cell: ErosMax (EROS_MAX_V1_TURBO), first + last pictures, 10 s, 1344x768, 8 small + 3 full forwards LCM, device LCM step on.
As served the first pass is 896x512 (MINIMAX_H3_LOWRES_SCALE=2/3). Order: message id 7001 ('Go ahead with small03 and bf8 by
19:40 as you planned. The same bars and the 11-28 swim rule apply. Measure each one with 10 at once.').

## Rule (written 19:29 PST 12-16, before any clip of this task exists and before any job was sent; never rewritten)
The lines and bars are task 1998's for this cell (tt-project/t1998/NOTES.md lines 4-34), with the sides renamed, plus dynamic
degree, which this task's spec adds:
arm = small03 (the first pass at 736x416 through MINIMAX_H3_LOWRES_SIZE, everything else as served) or ssmall (as served's
896x512 first pass with Sol, the preset's tau 1.13, on the small forwards from 0.2 of the schedule on: forwards 1-2 dense,
3-8 sparse, every full forward dense);
reference = the as-served arm of the SAME job (dense, serving's env), same seeds 42-44, same noise and pictures.
Every line is arm minus as served, read against as served's own seed spread over seeds 42-44:
- VBench subject, background and motion: the arm's mean of each dimension not below as served's mean by more than as served's
  seed SD of that dimension. Scored on the scorer's device backend; a line within 0.002 of its bar is rescored on CPU.
- Dynamic degree: the arm's mean over the seeds not below as served's mean by more than as served's seed SD (0 where as
  served's three clips agree: there a clip that loses its motion is a miss).
- Background stability (the background-stability measure, bg.left.swim_mean): ratio arm / as served per seed inside
  1 +- twice as served's seed spread (SD / mean), never over 1.25. A cell that swims does not ship (the 11-28 rule: 'A speed
  gain that makes the background swim does not ship.').
- Still-pixel flicker with its own mask (judge line 'flicker h3 (own mask)'): arm per seed not above as served by more than
  as served's seed SD.
- Still-quarter flicker on the common mask (flk line 'flick1923 still quarter'): arm per seed not above as served by more than
  as served's seed SD.
- Detail (Laplacian) and hair band at frames 0 / 8 / 24 / 120 against the start picture: arm not below as served by more than
  as served's seed spread.
- Luma at frames 0 / 8 / 24 / 120 against the start picture, and the last frame against the last picture (raw clips): the
  arm's offset not larger than as served's by more than as served's seed SD; last-frame PSNR against the last picture not
  below as served's by more than 0.5 dB a seed.
- Head shift in frames 1-8: the arm's largest luma shift against frame 0 not above as served's by more than 1.0 grey level.
- Sound, by its own quality: loudness within 1 LU of as served per seed, no new clipping.
- Look: worst frame of each pair (lowest frame PSNR) and the 2x crops of a still background region and of the subject: no
  seam, tile edge, banding, smear, shimmer or artifact that as served lacks; visibly softer texture at 2x is a miss.
- PSNR / PCC against as served, audio cosine: a first pass only; a miss is a row, never a drop.
Counting (message id 6722): a line misses on a seed when it is over its bar there. An arm's lines HOLD when no line misses on
more than one seed and no miss is at 1.5 times its bar or more; a single-seed miss under 1.5 times its bar is a letter miss:
it is reported with its bar and ratio and does not turn the arm's lines to missed. Background outside its limits on any seed,
or a look miss on any seed, is a miss whatever the other lines say.
Each miss is reported with its bar and its ratio. Luma lines are read on raw clips; the serving host corrects them for users.
Landing: only an arm whose lines HOLD with no letter miss on background or look lands, alone, on by default for exactly this
cell; a miss lands nothing and the coordinator decides.

## State (append only)

- 19:29 PST 12-16: step 1 from code, no device job: the per-axis size fits as a switch off by default (MINIMAX_H3_LOWRES_SIZE=<w>x<h>
  px, read only with MINIMAX_H3_LOWRES_STEPS), about 25 lines, no new upscaler weights: only _lowres_stage derives the low
  size from one fraction; keyframes, noise crop, packing, the learned upscaler (a scale per axis) and the decode already take
  (height, width). 736x416 = latent 26x46 = 13x23 patches a frame; 48-26 and 84-46 are even, so the low-frequency noise crop
  holds. Tables keyed on the first pass (LCM device step, chroma ramp trim at 896x512) do not list the new size: the arm
  sends MINIMAX_H3_LCM_DEVICE_STEP=1, and the driver lists the chroma cell for its own process.
- 19:42 PST 12-16: switch code on branch ttp/t2040-erosmax-web-default-the-card-s-0-3-mp-fi, commit 8147c9bed5a3 (policy.py
  LOWRES_SIZE_ENV + _lists False at a named size; pipeline _lowres_stage reads the size). CPU tests not written yet. No clip
  exists, no job sent.
- Sol placement of the card (order 7006), read from files, no device job:
  - Card README `/home/smarton/fasth3/data/t1030/card/README.md:25`: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or
    13% SLA sparsity on all blocks with start at 0.2. ... First pass MP resolution around 0.4-0.6 will produce better
    quality." (736x416 is 0.31 MP, under the card's own advice; 896x512 is 0.46 MP.)
  - Card workflows (`.../card/workflow/SampleWorkFlowTwoPassOptimized/Newer Ref2va ErosMax/*.json`, node 100
    BlockSparseAttention): `['sla', 13, 0.2, 1, '', ...]` = keep 13 %, start 0.2, end 1, all blocks; the node sits on the
    model that feeds BOTH passes (pass 1 lcm/simple 8 steps; pass 2 linear_quadratic 3 steps, denoise 0.3).
  - Authors' node `/home/smarton/fasth3/data/t1125/comfyui/comfy_extras/nodes_sparse_attention.py:94`: dense while
    `sigma > sigma_start`; `:354-355` sigma_start = percent_to_sigma(0.2) = 0.9796 at shift 12 (t803/NOTES.md:69-74).
  - Our 8 small forwards run at sigma 1.0, 0.988, 0.973, 0.952, 0.923, 0.878, 0.800, 0.632: small 1-2 dense, 3-8 sparse.
    The 3 full forwards (0.813, 0.618, 0.347) are below 0.9796 too: under the card's wiring all 3 are sparse as well.
  - Keys: H3_SOL_ATTN=1 + H3_SOL_DENSE_STEPS=2 (preset tau 1.13, all blocks). What the tree cannot express: (1) no key
    puts Sol on a first-stage pass (`_is_sol_dense_step` returns dense for first_stage before any key; `_set_sol_attention`
    sets Sol only when not first_stage), so ssmall runs through a process patch in the driver (as t1998's _sol_on_refine);
    (2) the node keeps a fixed top 13 % (top-k); the tree's tau 1.13 is a threshold that keeps about 12.9 % on average.
  - Arm ssmall as ordered = small 3-8 sparse, small 1-2 dense, full 1-3 dense. The card's whole wiring = ssmall + Sol on
    the 3 full forwards; that half is task 1998's arm sol3 (still-quarter flicker miss on all three seeds).
- Addendum to the arms (before any clip): if a 600 s job holds it, arm scard = the card's whole wiring (small 3-8 and full
  1-3 sparse) is rendered beside ssmall under the same lines and counting as above. It is reported, not a landing arm
  of its own order.
- Next: CPU tests for the switch (test_lowres_steps_minimax_h3.py), then copy the t1998 kit here (arms srv, small03,
  ssmall[, scard]), stage on yyz2-c21u08, device-lint, send.

- 19:46 PST 12-16: CPU tests committed on the branch (d6bd9cd803a3; code 8147c9bed5a3). 40 selected tests passed
  (the new ones and their neighbours, run with /tmp/t2040-pytest.sh = the push check's way: --noconftest
  -p fasth3_ltx_unit_fixtures). The run of the two whole test files writes /tmp/t2040-files.log (still running).
  No kit file, no lane folder, no job, no clip yet.
  Next: copy the t1998 kit to tt-project/t2040/ with names changed (drive2040.py: arms srv, small03 with
  MINIMAX_H3_LOWRES_SIZE=736x416 and the in-process chroma cell (10, 1344, 768, 8, 736, 416, 3); ssmall with
  H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2 and a process patch around the low-res denoise so its Sol calls see
  first_stage=False; scard if a job holds it), check the plan against 570 s, stage on the lane, device-lint, send
  through the yyz2-c21u08 broker (job A = srv + small03, job B = srv + ssmall), detached chain, hand off waiting.
- 19:53 PST: whole-file CPU run of the two test files: 424 passed, 0 failed (/tmp/t2040-files.log). Kit copied from
  tt-project/t1998 (names 1998 -> 2040), not yet edited: drive2040.py, run2040-box.sh, stage2040-box.sh,
  chain2040-box.sh and the readers (after/rows/pairs/pic/flk/gate/judge/secs/index/crop/handoff/finish). The readers
  still carry task 1998's arm names and bars: check each against the Rule above before its output is used.
  The lane's build-91b739f8f40b fits head d6bd9cd803a3 (build inputs equal to tree 4f60c90b109a's); the head needs its
  own tree on the lane (tree-d6bd9cd803a3, staged with --link-dest against tree-44077ab2fda3).
  The chroma trim table covers job kind "image" only (start picture only): the first + last cell does not take it, so
  small03 needs no patch of it. REFINE_COLOR_CONST lists only the 3 + 1 Euler form: not this cell either.
  Job plan: j1 = srv + small03 (MINIMAX_H3_LOWRES_SIZE=736x416), j2 = srv + ssmall (H3_SOL_ATTN=1,
  H3_SOL_DENSE_STEPS=2, driver patch that lets the small stage run under the Sol schedule: small 1-2 dense, 3-8
  sparse, full forwards dense), j3 = srv + scard (the card's whole wiring, full forwards sparse too; not a landing
  arm). Each one broker job of at most 600 s with BROKER_BOX_QUIET=1.
  Next: edit the driver and the three scripts, stage on the lane, ledger entries, launch the chain detached.
- 19:58 PST: job plan changed (order 7006: the Sol arm goes in small03's job). j1 = srv + small03 + ssmall in one broker
  job (13 clips, plan about 365 s of 570), j2 = srv + scard (the card's whole wiring, small 3-8 and full 1-3 sparse; not a
  landing arm). drive2040.py: arms srv/small03/ssmall/scard, `_sol_on_stages` (process patch: T2040_SOL names the stages
  that run Sol; the tree has no key for sparse first-stage forwards), each row carries `sol_steps` (stage, dense flag per
  forward). gate2040.py: `gate2040.py <out/jN> <arm>...` checks done file, 3 timed clips an arm, no cache misses, the
  wanted dense flags, the logged low-res latent size (32x56 as served, 26x46 for small03), the Sol log line and that each
  arm's frames differ from srv's. stage2040-box.sh now stages the head's tree: `cp -al tree-44077ab2fda3
  tree-d6bd9cd803a3` on the lane, rsync of the 7 files that differ, new COMMIT, hash check. Nothing on the lane yet, no
  job sent. Next: edit chain2040-box.sh's tail (j1, gate, j2, gate; stamp d6bd9cd803a3), bash -n + killscan, run the
  stage under `ttp lock --cpu yyz2-c21u08`, ledger entries, `ttp detach t2040-box ... chain2040-box.sh`, hand off waiting.
- 20:01 PST: staged on the lane (job files + tree-d6bd9cd803a3, hashes equal, collect check 1 test; ledger #11271 lane,
  #11272 project host data folder). Chain launched 20:00 PST: `ttp detach t2040-box` (rc file
  tt-project/state/runs/8259/t2040-box.rc; state /home/smarton/fasth3/data/t2040/box-chain.state). j1-1 = broker job 381
  (srv, small03, ssmall). Order in the chain: j1 -> gate per arm (gate-j1-<arm>.ok files in the data folder) -> j3
  (srv + ssmall) only if j1 failed -> j2 (srv + scard) -> gate. The readers are NOT run by the chain: after2040.sh and
  the *2040.py readers are t1998's copies and must be checked against the Rule above first. Next: when the chain's rc
  file exists, read box-chain.state, the gates, clips.jsonl of each job; box-hours rows; then the readers per arm.

### State 20:16 PST 12-16 (run 8259, after its 8th compaction: hand-off `waiting` on the readers)

- j1-1 (broker job 381: srv, small03, ssmall; seeds 42-44) ended 20:04 PST, code 0, 262 s, 9 clips; `gate j1 small03: ok`, `gate j1 ssmall: ok`.
  j2-1 (srv, scard) ended 20:11 PST, code 0, 183 s, 6 clips; `gate j2 scard: ok`; `chain done rc=0` at 20:12 PST.
  Rows and clips: `/home/smarton/fasth3/data/t2040/out/{j1,j2}`; box hours recorded for both (262 s, 183 s).
- Single-clip seconds, job j1 (same job, same noise, 3 timed clips an arm, AICLK 1350 MHz x32 at start and end, no program cache misses):
  | arm | clip s (SD; each) | saved | denoising | small steady | small set-up | full first | full steady | upscale | load1 |
  | srv | 13.415 (0.024; 13.385, 13.418, 13.443) | - | 11.515 | 0.653 | 0.098 | 2.365 | 1.907 | 0.302 | 7.4/7.0/6.5 |
  | small03 | 11.913 (0.019; 11.888, 11.935, 11.917) | 1.502 | 10.019 | 0.457 | 0.102 | 2.417 | 1.912 | 0.365 | 5.7/6.2/5.9 |
  | ssmall | 12.847 (0.009; 12.842, 12.839, 12.859) | 0.568 | 10.944 | 0.573 | 0.178 | 2.345 | 1.912 | 0.300 | 10.1/9.2/11.2 |
  srv's other sections: encoder 0.339, picture encode 0.295, audio 0.057, decode 1.197 (device 0.537, join 0.013), export 0.244 outside the clip time.
  QUIET rows (`/home/smarton/fasth3/data/t2040/box/quiet-rows.txt`): both jobs `clean: no`. j1: load 5.26 at start, 11.16 at end; clips 1-6 (srv, small03) clean, clips 7-9 (ssmall) not. j2: load 4.95 to 7.29; clips 1-4 clean, 5-6 not. So the seconds are posted as not clean, with both loads; srv and small03 come from clean clips.
  Gap to 8.0 s if small03 held: 3.913 s. The lever's estimate was 1.7-2.1 s; measured 1.50 s (the upscale and the first full forward each cost 0.05-0.06 s more).
  j2's seconds (scard) are not read yet: `python3 tt-project/t2040/secs2040.py /home/smarton/fasth3/data/t2040/out/j2/clips.jsonl srv scard`.
- `ttp checks` passed on d6bd9cd803a3 (4 checks). Readers adapted for this task: commit 85f4d7900562 (`after2040.sh`, `judge2040.py`, `secs2040.py`).
- Readers launched detached at 20:17 PST as `t2040-read` (rc file `tt-project/state/runs/8259/t2040-read.rc`): `after2040.sh j1 small03 ssmall`, then `after2040.sh j2 scard`; logs `/home/smarton/fasth3/data/t2040/after-{j1,j2}.log`; judge files `/home/smarton/fasth3/data/t2040/read/<arm>/judge-<arm>.txt`; pairs `/home/smarton/fasth3/private/web-default-beyond-list/t2040-<arm>/`.

Source identity of small03 and S-small (one block, for ltx-rt-mac's note 37ffd12c985a9d09; from existing work, no extra run):
- Card: https://huggingface.co/TenStrip/10Eros-Max ; our copy `/home/smarton/fasth3/data/t1030/card/README.md`, sha256 43ad266b8e414d419f69165ddfc699644194b1494052fc56624f4ca397aab8e4. Line 25 (cited): "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2. Using an upscale pass like in the workflows is still optimal ... First pass MP resolution around 0.4-0.6 will produce better quality." 736x416 is 0.31 MP, under that advice; today's 896x512 is 0.46 MP.
- Workflows (`.../card/workflow/SampleWorkFlowTwoPassOptimized/Newer Ref2va ErosMax/`; source in records: https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized): `H3_Turbo_2Pass_ErosMax_v1_Ref_advanced_v1b.json` 00ee2e6409035974a9860fa861e2c14918bf34a20e184a2881c2bac79b338999, `..._Ref_micro_v1.json` 484d981104524cbb8419dffa7826540b0c306daca0bbb52a3707ca378e47b20b, `..._Ref_simple_v1b.json` 25e86c49eb0b4c75c5e48baef1463148400102959e488cdf9ac61190256a96a2. Node 100 `BlockSparseAttention`, widgets `['sla', 13, 0.2, 1, '', 12288, 256, 'exact_kv_and_rows', False]`, on the model that feeds both passes.
- Authors' node: `/home/smarton/fasth3/data/t1125/comfyui/comfy_extras/nodes_sparse_attention.py` (ComfyUI checkout 89f6f3d5e3c6; file sha256 a937c899bc4499f8c1fcd0761e4c66db0b2af8938e6acb1ab078e9fd0034eb0c): line 94 `if sigma > self.sigma_start or sigma < self.sigma_end:` gives dense; lines 354-355 sigma_start = percent_to_sigma(0.2) = 0.9796 at shift 12; line 446 keeps a fixed top 13%.
- Weights on the lane: `/mnt/raid/smarton/fasth3-c21u08/models/erosmax-v1/v1t.safetensors` and `upscaler.safetensors`; no sha256 of either is in the records I searched (not read on the box in this run).
- Config of small03: first pass 736x416 px (latent 26x46 against 48x84), key `MINIMAX_H3_LOWRES_SIZE=736x416`, learned upscaler to 1344x768, 8 small + 3 full forwards, sampler LCM with the device LCM step on, first + last pictures, 10 s, Sol off (`H3_SOL_ATTN=0`).
- Config of S-small (arm ssmall): served sizes (first pass 896x512), `H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2`, plus the driver's process patch `T2040_SOL=small` (the tree has no key that makes first-stage forwards sparse); tau 1.13 on every block (about 12.9% kept on average against the card's fixed 13%: the tree has no top-k keep key). Small forwards at sigma 1.0, 0.988, 0.973, 0.952, 0.923, 0.878, 0.800, 0.632: forwards 1-2 dense, 3-8 sparse; the 3 full forwards dense. This is half of the card's wiring: the card also runs the full forwards sparse (arm scard here; task 1998's arm sol3 was that half and missed still-quarter flicker on all three seeds).
- Tree: commit d6bd9cd803a3 (switch 8147c9bed5a3 + tests) on ltx-rt base 0f426385c2fe; build key 91b739f8f40b; branch `ttp/t2040-erosmax-web-default-the-card-s-0-3-mp-fi`, not pushed.

Next step (the wake): read `judge-<arm>.txt` per arm and seed against the Rule; the look line from the sheets and 2x crops; a CPU rescore through `fasth3-score` for a VBench line within 0.002 of its bar or when `read/vbench-route-<job>.txt` shows mixed backends; ROWS note; for an arm that holds: the 10-at-once timing job (`BROKER_BOX_QUIET=1`, arm and as served in one job, the driver's per-clip bookkeeping out of the figure or as its own line; the driver has no batch mode yet: look at task 2021's cell b10 first), then its landing; a miss lands nothing (`no_push`). Before the final hand-off: `ttp checks --tests` for the new tests against origin/ltx-rt, the ponytail lane, `tp-commit --check`, ledger entries for the pairs folders, `ttp obligation receipt o1118`.
- 20:18 PST: the readers started at 20:15 PST (the entry above says 20:17). Ledger: #11276 (blx04, the pairs folders `t2040-{small03,ssmall,scard}`), #11277 (yyz2-c31u02, staging folder `/mnt/raid/smarton/fasth3-t1735/t2040p`); earlier #11271, #11272. Run 8259 handed off `waiting` on `t2040-read.rc`.

### State 20:43 PST 12-16 (run 8287: the read; all three arms miss, nothing lands)

- Judge files `/home/smarton/fasth3/data/t2040/read/<arm>/judge-<arm>.txt` (VBench on the device backend, scoring broker job 385). By the Rule above:
  - small03 MISSED. Background ratio 1.207 / 1.132 / 1.370 (band 0.613-1.250): seed 44 over 1.25, so it swims (11-28 rule). Detail against the start picture down on every seed: lap f0 76.2 74.2 74.9 -> 66.3 66.2 68.8 (6-10x the bar), lap f8 -9.7 -12.7 -6.5, lap f24 -24.9 -32.4 -6.9, hair the same way; still-quarter flicker s42 +0.029 (3.1x); |luma - picture| f120 s42 +3.32 (2.8x); loudness s43 +1.10 LU (letter). Holds: subject 0.9702, motion 0.9934 (near), dynamic degree, flicker in its own mask, last frame, head shift, no clipping. background_consistency 0.9739 against bar 0.9741 (near miss, CPU rescore).
  - ssmall (S-small) MISSED on detail only: lap f0 -1.7 -0.4 -3.1 (s42 1.7x, s44 3.1x the bar 1.0), hair f0 all seeds (1.1-3.6x), lap f8 -1.2 -2.2 -3.7 (1.2-3.6x), hair f8 all seeds, lap f24 s43 s44 (1.6x, 2.4x), lap f120 s42 (1.55x); letter misses: flicker own mask s43 (1.41x), |luma| f24 s42 (1.08x). Holds: background ratio 0.971 / 0.902 / 0.899 (steadier than as served), still-quarter flicker -0.047 -0.038 -0.046 (better), subject 0.9725, background_consistency 0.9766, motion 0.9935 (near), last frame, head shift, loudness, no clipping. The detail loss is 2-4% of the value.
  - scard MISSED: still-quarter flicker +0.053 +0.069 +0.068 on all seeds (5.7-7.4x; task 1998's sol3 again), flicker own mask s42 s43, |luma| f0 all seeds (3-5x), lap/hair f0 s44, motion 0.9931 against bar 0.9933 (near miss). Background ratio 1.136 / 1.117 / 1.156 holds.
- Look (63 stills: worst-frame sheets and 2x crops, read by a subagent, nothing measured): no arm-only seam, tile edge, banding or breakup; knit at f8 / f24 equally sharp by eye. small03 repaints the lamps (place and brightness) on every seed; s43 f120 sleeve ribs gone (maybe motion), s44 f120 plush paler with no fur grain: MISS s43, s44. ssmall and scard: s44 f120 background plush washed out under a brighter lamp glow, hands smear in the fast wave at f61: MISS s44; s42 an extra glowing orb on the left shelf; s43 pass.
- Seconds, single-clip (not clean, loads in the 20:16 entry). j1: srv 13.415, small03 11.913 (saves 1.502), ssmall 12.847 (saves 0.568). j2 (`read/secs-j2.txt`; load 5.0-8.1): srv 13.437 (SD 0.022), scard 11.580 (SD 0.007), saves 1.857: denoising 11.520 -> 9.666, small steady 0.655 -> 0.573 (set-up 0.088 -> 0.182), full first 2.354 -> 1.929, full steady 1.913 -> 1.479.
- No arm holds its lines: no 10-at-once job (step 6), nothing lands (step 7), `no_push`.
- Review (ponytail lane, opus, fresh context): one block finding, the `MINIMAX_H3_LOWRES_SIZE` comment said no table lists a job at a named size while `REFINE_SOUND_ON` still does. Fixed in commit b4aecc31cfea (comment says so, a policy test pins it; no behaviour change: the device rows were measured with the refine pass's sound). Branch head b4aecc31cfea on 0f426385c2fe.
- CPU rescore of the near VBench lines (background_consistency, motion_smoothness; 12 clips): `t2040-cpuvb` detached at 20:35 PST, rc file `tt-project/state/runs/8287/t2040-cpuvb.rc`; first host yyz2-d26u08 turned unusable after 349 s, moved to yyz2-c21u08's CPUs. Read with `judge2040.py <arm> --vb-left '.../score/cpu-j1-srv-s%s.log' --vb-right '.../score/cpu-j1-<arm>-s%s.log'` (scard: left `cpu-j2-srv`? no: the list has j1's srv only; j1 and j2 srv clips are the same bytes).

### State 20:52 PST 12-16 (run 8287: checks, the hand-off)
- Checks on head b4aecc31cfea: `ttp checks` 4 of 4 passed (on yyz2-c31u02; log `tt-project/state/runs/8287/checks.log`). Base proof: the 4 new tests of
  test_lowres_steps_minimax_h3.py and the changed policy test fail on origin/ltx-rt 0f426385c2fe and pass on the head (logs `t2040-baseproof.log`,
  `t2040-checks2.log` in the run folder). Added lines against origin/ltx-rt: 111 in 4 files.
- The branch is published under its own name with `ttp push --own-branch` (marker `tt-project/state/pushes/t2040-20261217-045112-2464932.json`);
  nothing goes to ltx-rt (`no_push`: all arms miss).
- The hand-off is built by `tt-project/state/runs/8287/build_result.py <status> <device|cpu> "<checks text>" <published yes|no>` from the judge
  tables and the seconds rows.
- Open: the CPU rescore of the 12 clips (`fasth3-score --list /home/smarton/fasth3/data/t2040/score/list-cpu.txt`, detached as t2040-cpuvb; it moved
  itself from yyz2-d26u08 to yyz2-c21u08's CPUs). When its rc file exists: for each arm
  `python3 tt-project/t2040/judge2040.py <arm> --vb-left '/home/smarton/fasth3/data/t2040/score/cpu-j1-srv-s%s.log' --vb-right '<cpu logs of the arm, %s = seed>'`
  (scard's logs are `cpu-j2-scard-s%s.log`), saved as `read/<arm>/judge-<arm>-cpu.txt`; the verdicts do not depend on it (every arm misses other lines).

### State 20:56 PST 12-16 (run 8287, after the 4th compaction)

- Publish: `ttp push --own-branch --detach` passed its checks (1014 passed, 3 skipped, on yyz2-c31u02); the push of
  `ttp/t2040-erosmax-web-default-the-card-s-0-3-mp-fi` (b4aecc31cfea) is queued for the user's workstation
  (delivery.gh_route is workstation). `ttp push --publish <branch>` gives the pushed sha once it went out (exit 75 until then).
  The builder takes `queued` as its 4th argument for this state.
- CPU rescore: 20 of 24 parts done; the 4 motion_smoothness parts of seed 44 end about 21:04 PST. The judge script prints to
  stdout (it writes no file), so `> read/<arm>/judge-<arm>-cpu.txt` is safe.
- Next: one check of `tt-project/state/runs/8287/t2040-cpuvb.rc`; done: the three judge-cpu files, builder with `cpu`;
  not done: builder with `device`. Then `tp-commit --check`, `ttp obligation receipt o1118`, the last `ttp note`.

## Job j3: the count of forwards (coordinator update, turn 8291.1, 20:55 PST 12-16; written 21:08 PST, before any j3 clip is opened)

Order: message id 5468 'A 4-minute job that makes a result mean something never needs a word from me: run it and tell me
after.'; message id 7001 'The same bars and the 11-28 swim rule apply. Measure each one with 10 at once.' It adds no code
change and no landing: the branch head stays b4aecc31cfea, `no_push` stands.

Arms (one broker job on yyz2-c21u08, lane tree `tree-d6bd9cd803a3` with no size and no Sol switch set, H3_SOL_ATTN=0 as
serving's worker, first + last pictures, 10 s, 1344x768, LCM, same start noise, seeds 42-44, sound kept, each arm a block
with its first clip untimed):

| cell | driver arm | small + full forwards | steps key | what the 10Eros-Max card says |
|---|---|---|---|---|
| srv-83 | srv | 8 + 3 | 9 | the workflow's default: first pass `simple` 8, second pass `linear_quadratic` 3 at denoise 0.3 (workflow nodes 24, 102); inside the v1.0 line's 8-12 (README.md:25) |
| arm-73 | a73 | 7 + 3 | 8 | outside the v1.0 line's '8-12 steps'; inside only the older list's 'LCM/simple 6-8 steps (best turbo audio)' (README.md:61). The arm is this difference. |
| arm-63 | a63 | 6 + 3 | 7 | as 7 + 3: under the v1.0 line's 8, the low end of the older 6-8. The arm is this difference. |
| arm-82 | a82 | 8 + 2 | 9 | first pass as the card; 2 refine steps only as a 'perhaps', paired with denoise 0.20 and extra first-pass steps (workflow note 154). The arm keeps denoise 0.3 and 8 first-pass steps: the difference is the arm. |

Reads and verdict: **the Rule above, unchanged** (lines 7-42: every line is arm minus as served against as served's seed
spread over seeds 42-44; background ratio inside 1 +- twice the spread and never over 1.25; counting by message id 6722),
with the forwards read's two lines that `judge2040.py --forwards` adds (last-frame PSNR not below by more than 0.5 dB,
head shift in frames 1-8 within 1.0 grey level), both already in the Rule's list. VBench on the device backend, a CPU
rescore of a line within 0.002 of its bar. An arm that holds every line gets the 10-at-once job beside as served; a miss
gets none and lands nothing.

Two judged tables key on the recipe, so request keys alone do not give an arm what 8 + 3 gets
(`models/tt_dit/pipelines/minimax_h3/policy.py`):
- `LCM_DEVICE_STEP_ON` (line 525) lists only 8 + 3: the arms are sent `MINIMAX_H3_LCM_DEVICE_STEP=1` (a request key).
- `REFINE_SOUND_ON` (line 718) lists only (8, 8, 3, lcm) of these: with keys alone an arm returns its first pass's sound.
  The driver adds the rows (7, 7, 3, lcm), (6, 6, 3, lcm) and (8, 8, 2, lcm) in its own process, so every arm returns
  the refine pass's sound like as served and the seconds compare like for like. A pass would need that row on ltx-rt
  (one line of code, not a key).

Records (step 1, 10 minutes): no same-noise row of 7 + 3 or 6 + 3 exists (only `tt-project/t2039/GAP.md:43` lists them
as untried). 8 + 2 has a row: task 1994 (`tt-project/t1994/NOTES.md:38-43`), same cell, on `tree-02551066d492`, which is
24 commits before ltx-rt 82482c13efa1, so not 'at or after': the arm is not dropped. Its row there: 13.642 -> 11.782 s
(1.86 s saved), last-frame PSNR -1.14 / -0.89 / -0.90 dB (bar 0.5), detail f0 -7.1 / -4.7 / -5.8, hair and luma f0/f8
miss on all seeds, background ratio 1.106 / 1.023 / 1.215, softer at 2x: miss. Task 1971 (`tt-project/t1971/NOTES.md:343-359`):
6 + 2 and 4 + 2 against 8 + 3, device step off, same old tree: 10.895 and 9.634 s against 14.416 s, both miss.

Also done 21:03 PST: the CPU rescore of j1/j2 ended (rc 0); `read/<arm>/judge-<arm>-cpu.txt` written for small03, ssmall,
scard. No near line flips: small03 background_consistency 0.9738 under 0.9741 (miss, as on the device), scard
motion_smoothness 0.9931 under 0.9933 (miss, as on the device), ssmall both pass.

### j3 state (21:12 PST 12-16)

- Driver arm names: `w73a` (7 + 3), `w63a` (6 + 3), `w82a` (8 + 2), not a73 / a63 / a82 as written above: the driver
  exports no clip of an arm whose name ends in "2" (task 1994 named its arm `w82a` for the same reason). Cells unchanged.
- Sound: the driver adds the rows (7,7,3,lcm), (6,6,3,lcm), (8,8,2,lcm) to `REFINE_SOUND_ON` in its own process, so each
  arm returns the refine pass's sound like as served; every clip row carries `sound_listed`, and the gate fails an arm
  whose row is not listed. A pass would therefore be request keys plus one table row on ltx-rt (not a key alone).
- Kit committed as 165694d6d772 (drive2040.py, gate2040.py, chain2040-box.sh, stage-job2040.sh). Job files are on the
  lane (hashes equal, collect check of j3 passes, tree-d6bd9cd803a3 unchanged).
- Plan: 17 clips (5 untimed, 12 timed and exported), about 440 s planned, one job of 570 s, one try.
- Next step: `ttp detach t2040-j3 --step none --idle-ok "waits on the yyz2-c21u08 broker" -- env T2040_ONLY=j3 bash
  tt-project/t2040/chain2040-box.sh 4 3 1`; then box-hours, ledger, `after2040.sh j3 w73a w63a w82a` detached,
  `secs2040.py .../out/j3/clips.jsonl srv <arm>`, `judge2040.py <arm> --forwards`, one ROWS note per arm, the hand-off
  (build_result.py needs its j3 section; cells small03, ssmall, srv-83, arm-73, arm-63, arm-82).
- 21:18 PST: job j3 done (broker job 391 on yyz2-c21u08, 289 s, sent 21:10:51, code 0; gates of w73a, w63a, w82a pass;
  every clip row `sound_listed` true; chip clock 1350 MHz on all 32 chips at start and end; QUIET row: 6 of 12 clips
  clean, host load1 3.8 at start, 8.6 at end). Box-hours added. Ledger #11298 (pairs folders t2040-{w73a,w63a,w82a}).
  Single-clip seconds, 3 timed clips an arm (`/home/smarton/fasth3/data/t2040/read/secs-j3.txt`):
  | arm | clip s (SD) | saved | gap to 8.0 s | load1 |
  |---|---|---|---|---|
  | srv 8 + 3 | 13.446 (0.018) | | 5.446 | 6.5-7.1 |
  | w73a 7 + 3 | 12.830 (0.022) | 0.616 | 4.830 | 5.7-7.7 |
  | w63a 6 + 3 | 12.137 (0.010) | 1.309 | 4.137 | 8.2-10.2 |
  | w82a 8 + 2 | 11.562 (0.045) | 1.884 | 3.562 | 8.6-10.4 |
  Stage split as served: small steady 0.657, set-up 0.091, full first 2.345, full steady 1.911, upscale 0.302.
  Readers started 21:18 PST: detached `t2040-after3` (`after2040.sh j3 w73a w63a w82a`), log
  `/home/smarton/fasth3/data/t2040/after-j3.log`, rc in the run folder (`t2040-after3.rc`).
  Next: judge files `read/<arm>/judge-<arm>.txt`, the look, one ROWS note per arm, `j3.json` beside build_result.py
  (run 8287; static text in `j3-static.md` there), rebuild result.json with `cpu` and published `yes`.

### j3 reads (21:32 PST 12-16): all three arms MISSED, no batch job, nothing lands
Readers `t2040-after3` ended 21:29:05 PST rc=0. Judge files `/home/smarton/fasth3/data/t2040/read/<arm>/judge-<arm>.txt` (device-backend VBench).
- w73a (7+3, cell arm-73): saves 0.616 s (13.446 -> 12.830), gap 4.830 s. MISSED: lap f0 -3.0/-1.2/-1.7 (bar 1.0), lap f8 -4.1/-2.8/-3.5,
  lap f24 -3.5/-8.9/-4.9 (bar 2.5), hair f0 -0.015/-0.011/-0.015 (bar 0.007), hair f8 -0.020/-0.028/-0.026 (bar 0.009), luma f0 +0.11/+0.06.
  Held: background ratio 1.035/0.915/1.006, own-mask flicker, VBench (background, motion NEAR), last frame, head shift, loudness, clipping, look.
- w63a (6+3, cell arm-63): saves 1.309 s (12.137), gap 4.137 s. MISSED: lap f0 -3.6/+0.4/-2.0, f8 -5.4/-1.2/-3.3, f24 -8.3/-9.5/-6.1,
  f120 -6.8/-10.3 (bar 5.6), hair f8, f24, luma last +0.07/+0.10 (bar 0.02), loudness +2.21/+1.45 LU. Held: background ratio 0.976/0.873/1.234,
  own-mask flicker, VBench (NEAR), last frame PSNR, head shift, clipping, look.
- w82a (8+2, cell arm-82): saves 1.884 s (11.562), gap 3.562 s. MISSED on every seed: last frame -1.14/-0.89/-0.90 dB (bar 0.5), lap f0 -7.1/-4.7/-5.8,
  f8 -9.3/-5.5/-7.8, f24 -9.1/-7.9/-9.5, hair f0/f8/f24, luma f0 +1.01/+0.85/+0.91, f8, last. Background ratio 1.106/1.023/1.215 (inside 1.25).
  The same numbers as task #1994's read on the older tree. Look: see the hand-off.
- Look (subagent, 4 images a seed: worst frame, 2x crops f24 bg, f24 subject, f120 subject): w73a hold, w63a hold (borderline: s43 f120 sleeve smoother).
- ROWS notes posted for arm-73 and arm-63 at 21:31 PST; arm-82 follows.
- CPU rescore of the NEAR VBench lines (background_consistency, motion_smoothness; 12 clips): `t2040-cpuvb3` detached 21:28 PST,
  list `/home/smarton/fasth3/data/t2040/score/list-cpu-j3.txt`, logs `score/cpu-j3-<arm>-s<seed>.log`, rc file
  `tt-project/state/runs/8287/t2040-cpuvb3.rc`. j1/j2's took 28 min. No verdict depends on it (each arm misses other lines).
Next step: when the rescore ends, `judge2040.py <arm> --forwards --vb-left score/cpu-j3-srv-s%s.log --vb-right score/cpu-j3-<arm>-s%s.log
> read/<arm>/judge-<arm>-cpu.txt` for the three arms, then `python3 build_result.py done cpu "$(cat checks-text.txt)" yes` in the run
folder (it reads j3.json there), `tp-commit --check`, `ttp obligation receipt o1118`.

### hand-off state (21:40 PST 12-16, run 8287): waiting on the CPU rescore only

- Done: job j3 read and judged (7 + 3, 6 + 3, 8 + 2 all MISS; ROWS notes posted), order o1125 acked (task #2052's, nothing here changes).
- Running detached: `t2040-cpuvb3` (fasth3-score --list `/home/smarton/fasth3/data/t2040/score/list-cpu-j3.txt`, 12 clips, started 21:28 PST, about 28 min). No verdict waits on it.
- Run 8287's result.json is `waiting` on `ttp detach --check .../runs/8287/t2040-cpuvb3.rc`, light wake, with `on_pass_cmd` `bash tt-project/t2040/finish-j3.sh`.
- `finish-j3.sh` (model-free): writes `read/<arm>/judge-<arm>-cpu.txt` for w73a, w63a, w82a and builds the final `done` hand-off as `/home/smarton/fasth3/data/t2040/handoff-build/result.json` (copies build_result.py, j3.json, checks-text.txt from run 8287; a failed rescore builds with the device-backend lines and says so). Tested with `T2040_FINISH_TEST=1`.
- Exact next step for the wake: `cp /home/smarton/fasth3/data/t2040/handoff-build/result.json "$TTP_RUN_DIR/result.json"` (run the script first if the file is missing), `tt-project/harness/bin/tp-commit --check`, `ttp obligation receipt o1118 "<evidence>"` (due 23:15 PST). Nothing else is left; branch head b4aecc31cfea stays, `no_push`.

### 21:42 PST 12-16, run 8306: the waiting hand-off again, with an on_pass_cmd that writes the done hand-off itself

- Run 8287's waiting hand-off was not taken: its on_pass_cmd wrote no hand-off to `$TTP_RESULT`. `finish-j3.sh` now copies the built `done` result to `$TTP_RESULT` and sends the receipt of obligation o1118 once (marker `/home/smarton/fasth3/data/t2040/handoff-build/sent.receipt`). Tested with `T2040_FINISH_TEST=1 TTP_RESULT=<tmp file>` (no receipt in test mode).
- Run 8306's result.json: `waiting` on `ttp detach --check .../runs/8287/t2040-cpuvb3.rc` (the rescore still runs; do not start it again), `on_pass_cmd` `bash /home/smarton/fasth3/tt-metal/tt-project/t2040/finish-j3.sh`.
- If a model run wakes anyway: `TTP_RESULT=$TTP_RUN_DIR/result.json bash tt-project/t2040/finish-j3.sh`, read its last line, `tp-commit --check`. Nothing else is left.
