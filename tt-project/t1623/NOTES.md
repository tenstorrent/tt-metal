# Task 1623 notes (Flash: does fp32 accumulation hold the camera?)

## State at 03:30 EST 12-09 (run 6123)
- Pass line written before any clip: `PASSLINE-1623.md`.
- Step A job files (copies of task 1577's, patched): `run1623.sh`, `arm1623.sh`, `chain1623.sh`, `blx04-submit.sh`
  (current template), `drive_clips1623.py` (fp32 arming on the attention op: T1623_SDPA_FP32=1, pairs 128x512 then
  128x256, record `t1623` in setup.jsonl and each clip json), `sway.py`.
- Arms: `flasho10` (arm O) and `flashofp10` (arm O with fp32 accumulation on the attention op), one job, one box.
- Plan: `wex4s-n243-f6-a-s42,ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43,ex4s-n243-f6-a-s45` (first clip is a warm-up).
- Clips land in `/home/smarton/fasth3/data/t1623/clips/<arm>/`.
- Launch: `FASTH3_BLX04_REASON="..." ttp detach chain1623 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1623/chain1623.sh camA "<plan>"`.

## Next step
1. Check mode: `bash tt-project/t1623/run1623.sh 632e733c626087492d717b6d6af0542bfe0d98a1 check "<plan>"`.
2. Launch the chain (blx04 was free at 03:28 EST; lanes d30u08, c21u08, d26u08 busy with 2-3 waiting).
3. After the job: sway.py + xc/crops per seed, noise hashes equal, seconds per clip, pairs into
   `/home/smarton/fasth3/private/flash/camera-fp32/`, `FIRST:` note.
4. Step B: forward-0 read with a matmul census and forced fp32 on the feed-forward matmuls (copies of task 1608's files).

## State at 03:31 EST 12-09 (run 6123, after the 4th compaction)
- Step A: chain `camA` detached (`ttp detach chain1623`), blx04 broker job 415 submitted 03:26 EST. Chain log
  `tt-project/t1623/camA.log`; detach rc `tt-project/state/runs/6123/chain1623.rc`. At 03:31 EST arm O (flasho10) has its
  `done` and 3 clips + warm-up in `/home/smarton/fasth3/data/t1623/clips/flasho10/`; the fp32 arm (flashofp10) is loading.
- `pairs1623.sh` written (arm O left, fp32 right, difference video under each colour video, crops): run with
  `tt-project/harness/bin/fasth3-cpu bash tt-project/t1623/pairs1623.sh` once both arms have their clips.
- Step B files written, not yet run: `drive_blocks1623.py` (1608's driver + census of every matmul-family and norm op's
  compute config at forward 0 in meta.json key `t1623_jobs`, and with T1623_FF_FP32=1 fp32 forced where a matmul-family call
  has it off; a refusal records the first error line and falls back), `run1623b.sh` (label `*fp32ff*` sets T1623_FF_FP32=1),
  `chain1623b.sh`. Launch after Step A's job has ended (one FastH3 job at a time on blx04):
  `FASTH3_BLX04_REASON="<why>" ttp detach chain1623b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1623/chain1623b.sh ffB flashofp32ffrefp none`
  Read: `FASTH3_CPU_THREAD_CAP=8 tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1577/cmp1577.py --cpu /home/smarton/fasth3/data/t1577/f32-f0 --dev /home/smarton/fasth3/data/t1623/dev/flashofp32ffrefp/blocks --out tt-project/t1623/blocks-table.md --json tt-project/t1623/blocks-rows.json`
  then `python3 tt-project/t1608/table1608.py tt-project/t1577/blocks-rows.json tt-project/t1623/blocks-rows.json <meta.json>`.
- Next: Step A read (records' t1623 state, noise hashes, sway.py + xc + crops per seed, seconds with stage split, load,
  pairs, pass line, `FIRST:` note, obligation progress o639 and o569), stop-condition check, then Step B.

## Step A result (read 03:36 EST 12-09, run 6123, after the 5th compaction)
- blx04 broker job 415: submitted 03:26 EST, ended 03:35 EST, completed exit 0; both arms in one job; 1-minute host load
  29.5-40.9. Same noise on the three seeds across arms (video hashes 8373e3a61427, 43ac775f2b95, e7c1a2edc4a9).
- fp32 state of the arm (last record): 47 of 47 blocks armed, 1328 of 1328 attention calls fp32, chunk pair (128, 512)
  in place of the model's own (128, 160), no refusal.
- Sign shift, px (xc.py / sway.py), 10 s start-picture clip, 243 frames, 1344x768:
  | seed | arm O | fp32 attention | authors' bf16 run |
  | 42 | 33 / 32 | 34 / 34 | 0.05 (4 s clip, task 1536) |
  | 43 | 4 / 0 | 0 / 0 | none rendered |
  | 45 | 46 / 50 | 12 / 0 | none rendered |
  By PASSLINE-1623.md (a seed with 1 px or more by either measure slides): seeds 42 and 45 slide with fp32 -> MISS
  (seed 45's 12 px by xc still to be confirmed on the crops and the difference video).
- Seconds per clip: arm O 22.16 / 22.25 / 22.23 (mean 22.21; 3.301 s a forward x 6 = 19.8, set-up 0.08, text enc 0.32,
  picture enc 0.09, audio 0.06, decode 1.78, residue 0.07; export 0.26-0.31 outside). fp32 arm 40.62 / 40.64 / 40.58
  (mean 40.61; 6.361 s a forward x 6 = 38.17, set-up 0.10-0.14, other stages equal, residue 0.06-0.07).
  Cost +3.06 s a forward, +18.4 s a clip; fp32 and the chunk-pair change are not separated.
- Files: `sway-<arm>.txt`, `xc-<arm>.txt`, `seconds-flashofp10.json` (from `measure1623.sh`, `read1623.py`).
- Stop condition after Step A: attention alone is at 6.25 % (task 1608) > 4.13 % and the camera slides on 2 of 3 seeds.
  "With both" still needs Step B's forward-0 read; if it is above 4.13 %: stop, no Step B camera clips, proposal.

## Next step (exact)
1. Step B launch (blx04 device free at 03:37 EST): the `ttp detach chain1623b ...` command above; rc file
   `tt-project/state/runs/6123/chain1623b.rc`, chain log `tt-project/t1623/ffB.log`.
2. Meanwhile: `fasth3-cpu bash tt-project/t1623/pairs1623.sh`; `fasth3-cpu python_env/bin/python
   tt-project/t1623/firstpass1623.py flasho10 flashofp10`; bgstab row (t990/bgstab.py, dense = flasho10, arm = flashofp10);
   `FIRST:` note for Step A; obligation progress o639, o569.
3. Step B read: cmp1577.py + table1608.py + census (meta.json key `t1623_jobs`), `FIRST:` note, stop condition, hand-off.

## State at 03:42 EST 12-09 (run 6123): Step A complete, Step B waits on the blx04 broker
- Pairs made (03:38 EST): `/home/smarton/fasth3/private/flash/camera-fp32/` holds pair-s42/43/45.mp4 (arm O left, fp32
  attention right, colour over its difference video x8, labelled, 1344 px wide, 243 frames), crops-s<seed>-<arm>.png,
  README.txt, bgstab/ pictures. Looked at: pair-s45 frame at 5 s (layout right; arm O's sign edges light up in the
  difference, fp32's are dimmer) and the seed-45 crops (fp32: the sign text still drifts left by about 10 px from frame 0
  to 242; arm O about 40 px). So seed 45 slides with fp32 by xc and by the crops; sway.py's 0 px under-reads it.
- First pass, fp32 arm against arm O, same noise (`firstpass-flashofp10.json`): PSNR mean 25.64 / 22.02 / 18.30 dB,
  frame 0 46.4 / 42.8 / 42.5 dB, last frame 22.2 / 18.7 / 14.0 dB, PCC last frame 0.899 / 0.770 / 0.345, audio cosine
  0.705 / 0.518 / 0.617 (seeds 42 / 43 / 45). The arms diverge over the clip: a first-pass miss if arm O were the
  reference; reported, not a drop (the reference for the camera is the authors' CPU run, not arm O).
- Background stability (t990/bgstab.py, dense = arm O, arm = fp32; `bgstab-rows.jsonl`): swim mean arm O 0.110 / 0.051 /
  0.139, fp32 0.116 / 0.035 / 0.092; ratio 1.05 / 0.69 / 0.66; camera px a frame-pair 0.111 / 0.029 / 0.196 against
  0.112 / 0.002 / 0.050. No added swim.
- VBench: `ttp detach vb1623` runs `fasth3-score --list tt-project/t1623/vb.list` (6 clips, subject_consistency,
  background_consistency, imaging_quality) on yyz2-c31u02; logs `/home/smarton/fasth3/data/t1623/vb/<arm>-s<seed>.log`
  (line `VB {json}`); rc `tt-project/state/runs/6123/vb1623.rc`.
- Step B: `ttp detach chain1623b` (chain `ffB`, label flashofp32ffrefp) launched 03:37 EST; the submit is refused while
  another FastH3 job runs or waits on blx04 (broker jobs 416 running, 417 queued at 03:39 EST; not ours); the chain
  retries by itself. `ttp detach post1623` waits on the chain's rc and then writes `ffB-lines.txt`, `ffB-census.txt`,
  `same-input.txt`, `blocks-table.md`, `blocks-rows.json`, `cmp1623.log`, `ffB-vs-base.md`, `post1623.log`;
  rc `tt-project/state/runs/6123/post1623.rc`.
- Obligation progress recorded for o639 and o569 at 03:40 EST. `FIRST:` note for Step A written.

## Next step (exact, for the wake)
1. `cat tt-project/t1623/post1623.log; tail -3 tt-project/t1623/ffB.log; cat tt-project/t1623/ffB-vs-base.md;
   head -40 tt-project/t1623/ffB-census.txt`. A failed job: quote the last 20 lines of
   `/home/smarton/fasth3/data/t1623/dev/flashofp32ffrefp/run.log` and its first error line.
2. Velocity error against 4.13 % (task 1608's attention-alone arm: 6.25 %; base arm 9.60 %), blocks 20/30/38, the
   14-row table; census: which matmul-family calls had fp32 off, what was forced, any refusal with its exact error.
3. `ttp note "FIRST: Step B, ..."`. Stop condition: above 4.13 % with both and 2 of 3 seeds slide (Step A) -> stop, no
   Step B camera clips, hand off the pairs and the choice as a proposal. At or below 4.13 %: Step B's camera clips
   (forcing added to drive_clips1623.py, label flashofpff10, one job with arm O) before the hand-off.
4. VBench rows: `grep -h '^VB' /home/smarton/fasth3/data/t1623/vb/*.log`.
5. Hand-off: result.json with `message` (chat), cells camA-s42, camA-s43, camA-s45, ffB-f0, no_push, obligation
   receipt o639 (and o569), tp-commit, `tp-commit --check`.

- 03:41 EST: chain ffB submitted blx04 broker job 419 (behind running job 418, not ours). Hand-off `waiting` on post1623.rc written at 03:42 EST.

## VBench (read 03:44 EST 12-09; list vb1623 on yyz2-c31u02, rc 0; rows in vbench-rows.txt)
subject_consistency / background_consistency / imaging_quality, seeds 42, 43, 45:
- arm O:          0.9697 / 0.9784 / 0.7866;  0.9745 / 0.9815 / 0.7909;  0.9681 / 0.9762 / 0.7891  (means 0.9707 / 0.9787 / 0.7889)
- fp32 attention: 0.9676 / 0.9786 / 0.7857;  0.9754 / 0.9829 / 0.7897;  0.9707 / 0.9785 / 0.7920  (means 0.9713 / 0.9800 / 0.7891)
Not worse than dense on the means (largest single drop: subject seed 42, -0.0020).
Left for the wake: only Step B's read (steps 1-3 and 5 of "Next step"); step 4 (VBench) is done.

## Step B read (run 6143, 03:50 EST 12-09): MISS, no Step B camera clips
- blx04 broker job 419 ended 03:45 EST, exit 0. Census: every matmul-family call with a config already has fp32
  accumulation on (664 on, 0 off; `ff_fp32 True, wrapped 12, absent []`), so "attention + feed-forward fp32" is the
  attention-alone arm. Inputs bit-equal to the base arm (`same-input.txt`).
- Forward-0 video velocity error 9.60 % (base) -> 6.25 % (audio 6.13 -> 6.23 %); block 00 2.14 -> 1.45 %, block 20
  3.14 -> 2.35 %, block 30 20.74 -> 13.58 %, block 38 39.24 -> 31.52 %. Pass line 4.13 % not met (`ffB-vs-base.md`).
- `FIRST:` note written. Pairs copied to `/home/smarton/fasth3/private/flash-camera/t1623/` (`ROWS` note 03:58 EST).

## Coordinator update of 03:45 EST: Step C (per-op read of the attention half)
- One device job (<= 600 s, preemptable, never 1200): dump input and output of each op inside the attention half
  (to_qkv, rotary step, ring SDPA, to_out) for blocks 0 and 24, forward 0, seed 42, base arm. Then a CPU replay (not on
  blx04's CPUs: f201 host CPUs or yyz2-c31u02, nice 19, <= 24 threads) of each op with the authors' code in float32
  and bf16 on the device's own input; per op: error the device adds, error bf16 adds, ratio. Name the op(s).
- Stop: no op holds >= half of the half's extra error over bf16, or the only closing setting costs > 1 s a 10 s clip
  -> hand off table + Step A pairs + the choice as a proposal. Else: list settings with seconds, run an existing
  per-op switch in one more job (forward-0 error + camera clips 42/43/45 vs base arm, seconds), hand off, no landing.

## Step C design (run 6143, 04:02 EST; nothing written yet)
- Ops: (a) norm1 + fused (1+scale), shift [gather of rows at HiFi2]; (b) to_qkv; (c) per-head RMS norm of Q,K + RoPE;
  (d) ring SDPA; (e) to_out + fused gate*x + residual.
- Device job: `drive_ops1623.py` = copy of `drive_blocks1623.py` with extra wrappers in `_hook_inner`:
  `block.norm1.forward` input (X), `block.attn.forward` kwarg `addcmul_gate`, `block.attn.to_qkv.forward` outputs
  (q, k, v; read sp_dim=2, tp_dim=3 -> (pad_to, 7168)), `block.attn.norm_q/norm_k.forward` outputs (per device
  [1,14,N,128]; read sp_dim=2, tp_dim=1), `block.attn.to_out.forward` input (att). Generic grab that records shapes
  (no (pad_to, 5376) assert). `T1577_INSIDE=0,24`, base-arm label `flashorefpops`, out
  `/home/smarton/fasth3/data/t1623/dev/flashorefpops/blocks/`. `run1623c.sh`, `chain1623c.sh` (state file under
  `/home/smarton/fasth3/data/t1623/`, not in the tree).
- Device weight layout: Q,K channels permuted inside each head by `rope_channel_permutation(128, rotary_dim)`;
  q_dev[:, h*128+j] = q_ref[:, h*128+perm[j]]; V not permuted; TP concat gives canonical head order.
- Replay `ops1623.py` (functions copied from `t1609/replay1609.py`, which cannot be imported: argparse + dispatch at
  module level). Telescoping at the half's output: T_k = authors' float32 chain from op k+1 on the device's output
  of op k; device error of op k = T_k - T_{k-1}; bf16 error of op k = float32 downstream of bf16 op k on the device's
  input - T_{k-1}; relative to the float32 half's output norm, per row group; SDPA on a query-row subset with all
  keys.
- f201: `/home/smarton/fasth3-f201/t1609/` has site-ref, src, dev (X and ares of blocks 0, 24 ...), cpu, f32, venv at
  `/home/smarton/fasth3-f201/venv`, weights `/home/smarton/fasth3-f201/models/flash/fl2va_bf16`. Task 1609's last wake
  runs clean1609.sh (removes site-ref, src, dev, cpu, f32) -> hardlink copy into `/home/smarton/fasth3-f201/t1623/`
  first, with a ledger entry. Link blx04 -> f201: 0.5-1.6 MB/s a stream, streams add up.

## Next step (exact)
1. ssh f201: `cp -al` of t1609/{site-ref,src,dev,cpu,cmp1577.py} and f32/{block-in.pt,blocks.json} into t1623/; ledger.
2. Write drive_ops1623.py, run1623c.sh, chain1623c.sh; check mode; device-lint; launch detached.
3. Write ops1623.py + transfer script; run on f201; table; stop-condition check; hand-off.

## Run 6143, 04:12 EST (after the 4th compaction): corrections to the design above
- f201's `t1609/` was already cleaned by task 1609 (only bf16, out, scripts left): no site-ref, src, dev, cpu there.
  The replay host needs the env and all device tensors anew. My empty f201 `t1623/` folder and the speed-test folder
  on yyz2-c31u02 (`/mnt/raid/smarton/fasth3-t1623`) are removed again; no ledger entry open from this run so far.
- f201 is not a READY lane (task 1597 sets it up): no device job of mine there. Device job goes to blx04's broker
  (tree 632e733c, build f1d42f712847, dit cache for the 4 s shape are there).
- Replay host: f201 host CPUs (venv torch 2.11 CPU + weights `models/flash/fl2va_bf16` are there; needs the fork's
  diffusers = `/home/smarton/fasth3/data/t1124/venv-ref/lib/python3.10/site-packages/` (1.2 G) or just its
  `diffusers` (32 M), src `/home/smarton/fasth3/data/t1446/src-gh-flash/repo/src/` (232 K), cmp1577.py, layout.pt,
  blocks.json, forward00-f32.pt, forward00-bf16-t1517.pt, entry.pt, meta.json). Link blx04 -> f201 about 4.4 MB/s
  total with parallel streams (1609: 4.6 GB in 17.5 min); blx04 -> yyz2-c31u02 3.6-3.8 MB/s, streams do not add up,
  and it has no weights. Keep the transfer small: full rows only for X, n1, k, v, kn; row subsets for q, qn, att, ares.
- Next step (exact): 1. write drive_ops1623.py / run1623c.sh / chain1623c.sh, check mode, device-lint, killscan,
  launch detached on blx04 (`FASTH3_BLX04_REASON`), 2. write ops1623.py + subset + transfer scripts, f201 folder
  `/home/smarton/fasth3-f201/t1623` with a ledger entry, 3. obligation progress o639/o569 before 05:40 EST,
  4. table, stop-condition check, hand-off.

## Run 6143, 04:21 EST (after the 5th compaction): Step C device-job files written, blx04's broker in recovery

- New, checked (`run1623c.sh <sha> flashorefpops check 0,24 -` ok; `T1577_COLLECT=1` collects 1 test; `ttp killscan` clean):
  - `drive_ops1623.py`: the block driver plus hooks that save, for each block of `T1623_OPS`, the attention half's op
    inputs and outputs: `blockNN-x.pt` (norm1 input), `-n1w.pt`/`-n1b.pt` (fused modulation weight and bias), `-n1.pt`,
    `-q.pt`/`-k.pt`/`-v.pt` (to_qkv outputs), `-qn.pt`/`-kn.pt` (QK norm + RoPE outputs, per head), `-att.pt` (to_out
    input = SDPA output with heads joined), `-gate.pt`, `-ares.pt` (the half's output), `-n2.pt`, `-mod.pt`, `blockNN.pt`.
    `meta.json` key `t1623_ops`: device and host shapes of each read, the kwargs present at norm1 / attn / to_out, the
    SDPA program configs asked for (which SDPA branch ran) and the attention flags. The run ends after the last ops block.
  - `run1623c.sh <sha> flashorefpops <budget<=550>|check <blocks> -`: base arm only; empties
    `/home/smarton/fasth3/data/t1623/dev/flashorefpops/blocks` first.
  - `chain1623c.sh <name> flashorefpops <blocks> - <max jobs>`: state file under `/home/smarton/fasth3/data/t1623/`.
- 04:16 EST: blx04's broker went into recovery (`fsm.json`: recovering / eth_frozen, escalated, "held, not reset");
  `blx04-submit.sh` refuses until `fasth3-box-health blx04` passes. Lanes: yyz2-d30u08 READY (held by task 1612, 1
  waiting), yyz2-c21u08 READY (held by task 1573, 4 waiting), yyz2-d26u08 no READY. The dump driver's tree
  (632e733c6260), its kernel cache and inputs are staged only on blx04: the job waits for blx04 (launcher below);
  a lane port is the fallback if blx04 stays down.
- Next: `wait1623c.sh` (detached: waits for blx04's health, then the chain, one job, blocks 0,24), then on f201's CPUs
  the replay `ops1623.py` (per op: device error on its own input, bf16 error, ratio; block 0 first).

## Run 6143, 04:40 EST 12-09 (after the 8th compaction): Step C dump done, CPU replay running on f201

Done:
- Step C device job: blx04 broker job 437, 04:20:48-04:23:19 EST, exit 0. Dump of blocks 0 and 24, forward 0, seed 42,
  base arm, in `/home/smarton/fasth3/data/t1623/dev/flashorefpops/blocks/` (per block: x, n1w, n1b, n1, gate, q, k, v,
  qn, kn, att, ares, n2; plus entry.pt, meta.json, rope-cos/sin.pt).
- What the dump showed (same for both blocks): the base arm runs `ring_joint_scaled_dot_product_attention` with
  q_chunk 256, k_chunk 512, exp_approx_mode false, HiFi4, segmented_accumulation false; norm1's scale and shift come
  from bf16 tables picked per 32-row tile; the gated residual is fused into to_out. From job 419's census: to_qkv
  HiFi4 fp32 accumulation approx on; QK RMSNorm fp32 HiFi4; to_out HiFi2 approx on; the row-gather matmuls HiFi2.
- Update 04:31 EST: sulphur's note c47b00d9aa8aaa54 asked for no more blx04 submits until its ltx-host worker is back
  after its reload. Answered (reply queued, files as 7e26d310e30415cd). A further device job goes to a READY lane first
  (yyz2-d30u08, yyz2-c21u08); blx04 only after a live broker read shows ltx-host jobs running.
- f201 folder `/home/smarton/fasth3-f201/t1623/{dev,cpu,out,site,src}` (ledger 8538, expires 12-16; the run itself is
  a second ledger entry, expires 12-10). Lean env: `site/` (the fork's diffusers) and `src/` (authors' code) ahead of
  `/home/smarton/fasth3-f201/venv`; weights `/home/smarton/fasth3-f201/models/flash/fl2va_bf16`.
- `copy1623ops.sh` (detached as copy1623ops, started 04:34 EST): x, n1, k, v, kn in full and every 8th packed row of
  q, qn, att, ares, gate (cut by `subset1623.py`) to f201; markers `copy-b00.done`, `copy-b24.done` there.
- `ops1623.py`: the per-op replay. Ops a (norm1 + scale/shift), b (to_q/k/v), c (RMSNorm + rotary), d (SDPA),
  e (to_out + gated residual). For each op: the device's output, and the authors' bf16 op on the device's input of
  that op, are each pushed through the rest of the half in float32; the error is read at the half's output on every
  8th row against the all-float32 half on the device's x. Writes `out/ops-bNN.md` and `.json`.
- `pipe1623ops.sh` (detached as pipe1623ops, 04:40 EST): waits for each block's copy, starts `run1623ops.sh` on f201
  (nice 19, 24 threads, detached there), fetches `out/` to `/home/smarton/fasth3/data/t1623/ops-out/`.

Exact next step (a later run):
1. `ttp detach --check tt-project/state/runs/6143/pipe1623ops.rc`; read `/home/smarton/fasth3/data/t1623/ops-out/ops-b00.md`
   (block 0 first) and `run-b00.log`. A failed run: fix `ops1623.py`, start the pipe again (the copy stays).
   Checks: the half on the device at block 0 should read near task 1609's 1.78 % (video rows), the bf16 half 0.27-0.45 %;
   a q layout fit near 100 % means the channel mapping is wrong.
2. Copy the tables to `tt-project/t1623/ops-table.md`, tp-commit.
3. Stop condition: no op holds at least half of the extra error over bf16, or the only setting that closes it costs
   more than 1 s a 10 s clip: hand off the table, Step A's pairs and the choice as a proposal. Nothing lands.
4. Else: list the settings of that op with seconds each; if a per-op switch exists, one more job (at most 600 s,
   preemptable, a READY lane first): forward-0 error of the attention half, and the camera clips on seeds 42, 43, 45
   against the base arm in the same job with seconds per clip. Pass line: PASSLINE-1623.md.
5. Clean up: `ssh f201 rm -rf /home/smarton/fasth3-f201/t1623` and close ledger 8538 once the table is final.

### 04:43 EST addendum (run 6143)
- `ops1623.py` fixed (commit a06204a00d3a): the float32 model is loaded once (`m32 = load_model(F32)`; `time_embedding`
  is a method). Set-up smoke run on f201 (`--blocks 99`) passed: temb and rope come out float32 in both models,
  rope width 96 of head width 128, 34892 rows. The per-block part had not run yet at 04:43 EST.
- Switches the tree (`/home/smarton/fasth3/data/t1577/tree-632e733c6260`) has per op: `MINIMAX_H3_QKV_MM_FIDELITY`,
  `MINIMAX_H3_SDPA_MM_FIDELITY`, `MINIMAX_H3_FF_UP_MM_FIDELITY` (all hifi4 in the base arm already). No switch for
  to_out or for the row-gather matmuls: both take the Linear default, `models/tt_dit/layers/linear.py:24-27`
  (`MATH_FIDELITY`: bf16 -> HiFi2; used at lines 120, 247, 629), and `models/tt_dit/blocks/attention_opt.py:159-166`
  (HiFi2, approx on), `models/tt_dit/blocks/transformer_block_opt.py:189`. If op e or op a is named, the test arm is a
  driver-side patch of that table or of those configs to HiFi4 with approx off (no model code change), in one job
  with the base arm.

## 04:48 EST addendum (after the 9th compaction)

- `fake1623.py` (commit 958d34e70df0) writes random tensors with the dump's shapes as a block of a side root. With it the
  per-block part of `ops1623.py` (`run_block`, stride 64) ran to the end on f201: rc 0, table and JSON written (numbers
  meaningless on random data). The side root on f201 is removed again.
- 04:46 EST: block 00's full files on f201 at 381 MB of 388-517 MB each; `copy1623ops` and `pipe1623ops` still running
  detached. The pipe starts the block-0 replay by itself once `copy-b00.done` exists, then block 24.
- Next step is unchanged: "Exact next step" 1-5 of the 04:40 EST section.

## Run 6187, 05:30 EST 12-09: Step C read, the named op, the settings list, the stop
- Step C table: `ops-table.md` (commit dfc3470105d4; device dump blx04 job 437, CPU replay on f201, rc 0). Video rows:
  the SDPA op holds 92.5 % (block 0) and 82.5 % (block 24) of the attention half's extra error over the authors' bf16;
  to_out + gated residual 7.1 % / 17.7 %; norm1, to_q/k/v, RMSNorm + rotary about 0. At the op's own output the device
  is 2.246 % / 2.499 % off the exact float32 op on its own inputs, the authors' bf16 0.170 % / 0.169 %.
  Stop condition, first half (no single op holds half): NOT met, the op is named: ring SDPA.
- Why, from the kernel at 632e733c6260 (`git show 632e733c6260:<path>`):
  - `ring_joint_sdpa_program_factory.cpp:1904` `use_streaming_compute = !fp32_dest_acc_en`: the base arm and serving
    run the streaming kernel, the fp32 arm the other one.
  - Streaming kernel `kernels/compute/compute_streaming.hpp:385` `exp_packthread_tile<true, false, InputClamping::None,
    iterations>` and its init `:997` `exp_packthread_tile_init<true, scale_fp32, InputClamping::None>()`: the softmax's
    main exp is hard-coded to the fast approximate exp (Schraudolph, `ckernel_sfpu_exp.h:1081`: int16(A x + B - C) << 15
    read as a float, A = 369.3299, B - C = 32500.818). The model's `exp_approx_mode=False` reaches only the small
    max-correction exp (`:458`, `:1472`). The fast exp is within -3.1 .. +3.1 % of exp(x), 2.0 % RMS (self-test in this
    run), 68 cycles a tile; the exact one (`_sfpu_exp_21f_bf16_tti_`, 16-17 instructions a row) about 510-550.
  - The other kernel (`compute_common.hpp:420-458`) does honour the setting, so the fp32 arm ran the exact exp: that,
    not only fp32 accumulation, can be what took its forward-0 error from 9.60 to 6.25 %.
  - `ring_joint_sdpa_program_factory.cpp:2525-2532`: intermediates stay bf16 on the streaming path (sum and Q.K^T are
    fp32 only with fp32_dest_acc_en); `:2485` matmul fidelity needs the streaming path; `:2029-2050` segmented
    accumulation needs one Q chunk per core.
  - Model side (`attention_minimax_h3.py:522-537`): chunk pair from a table per length, no env switch; k chunk 1024
    never fits L1; `exp_approx_mode=False` hard-coded; `MINIMAX_H3_SDPA_MM_FIDELITY` (`:265`) is the only per-op switch.
- Settings of the SDPA op that could close it:
  | setting | a switch per op today? | state | seconds a 10 s clip |
  | accumulation precision (fp32_dest_acc_en) | yes (driver T1608_SDPA_FP32) | run in Step A: 9.60 -> 6.25 %, camera slides on 42 and 45 | +18.4 measured (22.21 -> 40.61) |
  | matmul fidelity | yes (MINIMAX_H3_SDPA_MM_FIDELITY) | already HiFi4 in arm O | 0, nothing left to turn |
  | exp approximation | no: the flag exists but the streaming kernel ignores it for the main exp | kernel change, 2 lines + build | about +2 (1-3) estimated for 6 dense forwards: +480 cycles x 3.1e9 tiles a forward |
  | chunk size | no env switch; bigger k does not fit L1, smaller only adds rounding steps | nothing to run | - |
  | fp32 output accumulators on the streaming path | no | kernel change (L1 room unknown) | not known |
- Decision by the update's stop condition (second half): the only setting that exists as a per-op switch and moves the
  error is fp32 accumulation, at +18.4 s a clip, far over 1 s, and it does not hold the camera. No per-op switch is left
  to run, so no further device job. Hand off the table, Step A's pairs and the choice as a proposal; nothing lands.

## Run 6187, 05:35 EST 12-09 (after the 3rd compaction): the op's CPU emulation CORRECTS the "Why" above
- `expemu1623.py` on f201's host CPUs (nice 19, 24 threads, ledger entry 8549; rc 0, 05:23-05:28 EST): the SDPA op
  emulated on the device's own dumped qn / kn / v against its dumped output, 34892 keys, 2181 query rows, K chunk 512.
  Result files here: `expemu.md`, `expemu.json` (log: `/home/smarton/fasth3/data/t1623/ops-out/emu.log`).
  | block | arm | error at the op's output, % of the exact float32 op | cosine with the device's error |
  | 0 | the device's op (dump) | 2.241 | 1 |
  | 0 | fast exp alone | 0.419 | 0.117 |
  | 0 | bf16 accumulation alone (exact exp) | 1.977 | 0.267 |
  | 0 | both | 1.996 | 0.286 |
  | 24 | the device's op (dump) | 2.502 | 1 |
  | 24 | fast exp alone | 0.531 | 0.145 |
  | 24 | bf16 accumulation alone | 1.897 | 0.076 |
  | 24 | both | 1.896 | 0.119 |
  0 of 4.26e9 scaled logits are under -88 (the fast exp's lower bound is not hit).
- So the fast exp is NOT the main cause (0.42-0.53 % of 2.24-2.50 %: about 4 % of the error energy). bf16 rounding of
  the streaming path's intermediates gives the size (1.90-1.98 %), but not the device's exact error (cosine 0.08-0.29):
  the rounding model here (round to nearest even, one stream over all keys, no ring merge) does not match the device in
  detail. The note of 05:20 EST that named the fast exp is withdrawn; the settings table's "exp approximation" row
  would remove only a small part.
- Split run started 05:31 EST on f201 (same script, `--arms E,L,W,T,Ss,So --tag split`; out/split.log, out/split.rc,
  pid in out/split.pid): bf16 in one place at a time (logits, weights, 32-key tile steps, running sum, running output).
- Exact next step: read out/split.md on f201, copy it here as `split.md` / `split.json`, add its table below, commit
  with tp-commit; `ttp note` the corrected outcome; obligations o639 / o569 progress + receipt; remove
  /home/smarton/fasth3-f201/t1623 on f201, close ledger entries 8538 and 8549; write result.json (status done, the
  chat message with Step A's tables, the op table, this emulation, the settings list and the proposal; no device job).

## Run 6187, 05:40 EST 12-09: the split run (bf16 in one place at a time) and the final read
- `split.md`, `split.json` (f201 CPUs, rc 0, 05:31-05:35 EST; log `/home/smarton/fasth3/data/t1623/ops-out/split.log`).
  Error at the op's output, % of the exact float32 op, block 0 / block 24 (the device's op: 2.241 / 2.502):
  | bf16 only in | block 0 | block 24 |
  | the running row sum, per K chunk | 1.612 | 1.468 |
  | the running output, per K chunk | 1.163 | 1.111 |
  | the logits (Q.K^T over the head dim's 4 tiles, max subtraction) | 0.946 | 1.261 |
  | the 32-key tile steps inside a K chunk | 0.251 | 0.285 |
  | the weights after the exp | 0.033 | 0.024 |
  (fast exp alone 0.419 / 0.531; all bf16 places together 1.977 / 1.897.)
- Read: no single place inside the op; three running quantities (row sum, output, logits) each give 0.9-1.6 %. All three
  are what `fp32_dest_acc_en` turns to fp32, and that arm is Step A's: +18.4 s a clip, camera slides on 42 and 45.
  Cosines with the device's own error stay under 0.3, so the emulation shows the size, not the device's exact pattern
  (rounding mode, ring merge, HiFi4's multiply error are not modelled).
- Stop condition (second half) applies: the only setting that closes the op's error costs far over 1 s a clip. No device
  job. f201's device hold (chip 21, 05:24 EST) does not touch this: CPUs only.
- Coordinator's update 05:35 EST: context of tasks 1617 / 1612 noted (HyperFlow 8-step holds the camera on the
  start-picture clip where Flash moves it; a low-res first forward moves it on Flash): both point at Flash's few-step
  take, not only at rounding.
- Left: clean f201 (rm the task folder, close ledger entries 8538, 8549), obligations receipt, result.json (done).
- 05:47 EST: f201 folder removed, ledger entries 8538 and 8549 closed; result.json of run 6187 written (status done, op-setting not run by the stop condition; follow-up proposal: the op-by-op dump with the fp32 arm on, needs a written go). Nothing left to do in this task.
