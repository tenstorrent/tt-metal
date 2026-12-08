# Task 1523: recipe facts for the hand-over of L and 2pLs3 (and the served baseline S)

Read-only research, 2026-12-08, host blx04. No device job run, no clip opened. Every number is from a record named
beside it. Paths are absolute; P = /home/smarton/fasth3/tt-metal/tt-project.

Arms:
- L = ErosMax 50-step file v1n + LightX2V adapter at strength 1.0, 4 Euler forwards, one pass (task 1442).
- 2pLs3 = same weights, attention matmul hifi2 at load, two passes per request: 4 forwards at 896x512, learned
  upscale, 3 forwards at 1344x768 (task 1508, job 122).
- S = served low-step file v1t, 4 Euler forwards, one pass (task 1422 label srv).

## 1. Keys

### 1.1 L and 2pLs3: load

Record: P/t1442/RECIPE-L-L3.txt lines 28-39 (L), 83-106 (Ls3); P/t1508/run1508.sh lines 59-82; P/t1508/drive_t1508.py
lines 62, 249-252.

Set at load, both arms:

    MINIMAX_H3_DYNAMIC_LENGTH=0
    H3_SOL_ATTN=0
    LTX_TRACED=1
    MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
    MINIMAX_H3_QKV_MM_FIDELITY=hifi2
    MINIMAX_H3_AGMM_MODE=balanced
    MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
    H3_VAE_TILE_OVERLAP=32
    MINIMAX_H3_MODEL_PATH=/home/smarton/fasth3/data/t1442/h3-layout/v1n
    TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1442/dit_cache-v1n

Differs between the arms at load:

    L:      MINIMAX_H3_SDPA_MM_FIDELITY=lofi     no MINIMAX_H3_LOWRES_UPSCALER
    2pLs3:  MINIMAX_H3_SDPA_MM_FIDELITY=hifi2    (run1508.sh line 77)
            MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors   (lines 69, 79-82)

Unset at load: MINIMAX_H3_STEP_CACHE (the refine pass refuses it, pipeline_minimax_h3.py 3103-3106 at 74d30a3909cd),
H3_VAE_ASSEMBLE_BESIDE_DECODE, every per-request key below, every MINIMAX_H3_LORA_* key (the driver asserts it,
drive_t1508.py 197-198, 209-210).

Load call (adapter and shifts by argument, not by env):

    MiniMaxH3TurboPipeline.create_pipeline(mesh_device=..., weights_dir=<v1n folder>, task="t2va",
        vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER,
        lora_path="/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        lora_strength=1.0, video_shift=6.0, audio_shift=3.0)

The same four values can come from env instead: MINIMAX_H3_LORA_PATH, MINIMAX_H3_LORA_STRENGTH, MINIMAX_H3_VIDEO_SHIFT,
MINIMAX_H3_AUDIO_SHIFT (pipeline_minimax_h3_turbo.py 135-170, weights_minimax_h3.py 155-158 at 74d30a3909cd).

How the adapter is applied: merged into the weights on the host at load (`_read_transformer_state` ->
`iter_h3_host_deltas`, turbo file lines 196-225). Log line of job 605: "turbo adapter
minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors: merged 312 targets, strength 1; 0 dense". Nothing is applied
per forward.

Weight leaf name (turbo file lines 187-190): `transformer_resident_adaln_<adapter stem>_<first 12 hex of adapter
sha256>_x<strength>`, here

    /home/smarton/fasth3/data/t1442/dit_cache-v1n/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json

The leaf does not depend on the matmul keys: L, L3, Ls3 and 2pLs3 share it (RECIPE-L-L3.txt section 10). With a
single transformer file instead of a folder the name gets a `_merged` suffix, so serving's single-file route writes
its own leaf.

First leaf write: one whole 570 s job with no clip. Job 605 (/home/smarton/fasth3/data/t1442/out/L/run.log):
read and merge 218.6 s (638 tensors), device convert 148 s, write about 136 s, reload 11 s, then the 555 s clock
ended the job. Task 1508's own first write (job 109): read 210.1 s, weight load 368.3 s. P/t1508/NOTES.md 28-30
says about 510 s for the 62 G leaf.

Warm load: leaf read 50-62 s, whole load 96-130 s (job 122: 95.7 s; job 112: 113.1 s; job 630: 129.7 s with host
load 87).

### 1.2 L and 2pLs3: per request

Record: RECIPE-L-L3.txt 41-56; drive_t1508.py 88, 92-108, 380-404; /home/smarton/fasth3/data/t1508/out/2pLs3/*.json.

L (one pass):

    MINIMAX_H3_SAMPLER=euler
    MINIMAX_H3_LOWRES_STEPS=0
    MINIMAX_H3_PROMPT_KEYFRAMES=1      (first+last picture; 0 for a start picture only)
    MINIMAX_H3_PROMPT_REUSE=0
    pipeline(prompt, seed=<seed>, num_inference_steps=5, num_frames=243, height=768, width=1344,
             image=<first>, last_image=<last>)

No sigma list is passed; the scheduler makes it from the shifts. Video sigmas 1.0, 0.94737, 0.85714, 0.66667, 0.0;
audio 1.0, 0.9, 0.75, 0.5, 0.0.

2pLs3 (two passes), exactly as job 122 sent:

    MINIMAX_H3_SAMPLER=euler
    MINIMAX_H3_LOWRES_STEPS=4
    MINIMAX_H3_LOWRES_SCALE=2/3
    MINIMAX_H3_LOWRES_UPSCALE=learned
    MINIMAX_H3_REFINE_STEPS=3
    MINIMAX_H3_PROMPT_KEYFRAMES=1
    MINIMAX_H3_PROMPT_REUSE=0
    num_inference_steps=5, same call as L

Small pass at latent 32x56 (896x512): video 1.0, 0.94737, 0.85714, 0.66667, 0.0; audio 1.0, 0.9, 0.75, 0.5, 0.0.
Refine pass: video 0.813, 0.618, 0.347, 0.0; audio 0.68492, 0.44718, 0.20992, 0.0. Applied: qkv HiFi2, sdpa HiFi2,
ff1 LoFi, fused agmm.

The two-pass path takes v1n + LightX2V with no code change because the turbo pipeline's `_step_endpoints` is None
for LightX2V (P/t1508/NOTES.md 15-19); the refusal at pipeline_minimax_h3.py 3101-3102 hits HyperFlow only.

### 1.3 S: load and per request

Record: P/t1422/run1422.sh (label srv); P/t1422/drive_t1422.py 230-232, 352-374;
/home/smarton/fasth3/data/t1422/out/srv/{setup.jsonl,renders.jsonl,run.log} (job 454).

Load:

    MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
    H3_TRANSFORMER_LAYOUT=comfy_pruned
    H3_TRANSFORMER_FILE=/home/sulphur/models/v1/v1t.safetensors
    MINIMAX_H3_DYNAMIC_LENGTH=0  LTX_TRACED=1  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
    H3_SOL_ATTN=0  H3_VAE_TILE_OVERLAP=32
    MINIMAX_H3_QKV_MM_FIDELITY=hifi2  MINIMAX_H3_AGMM_MODE=balanced
    MINIMAX_H3_FF_UP_MM_FIDELITY=lofi  MINIMAX_H3_SDPA_MM_FIDELITY=lofi
    MINIMAX_H3_LOWRES_UPSCALER=/home/smarton/fasth3/data/t1106/ref/upscaler.safetensors
    TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1422/dit_cache

    MiniMaxH3Pipeline.create_pipeline(mesh_device=..., weights_dir=weights_dir("transformer", "text_encoder",
        "vae", "audio_vae"), task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)

No adapter. Shifts are the file's own: video 12.0, audio 3.0 (setup.jsonl; sol_preset '10eros-max').
Leaf: /home/smarton/fasth3/data/t1422/dit_cache/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/
(read in 32.1 s; whole load 84.4 s).

Per request (S clip): MINIMAX_H3_SAMPLER=euler, MINIMAX_H3_LOWRES_STEPS=0, MINIMAX_H3_PROMPT_KEYFRAMES=1,
MINIMAX_H3_PROMPT_REUSE=0, num_inference_steps=5. Video sigmas 1.0, 0.97297, 0.92308, 0.8, 0.0; audio 1.0, 0.9,
0.75, 0.5, 0.0.

## 2. Weight files

Record: /home/smarton/fasth3/private/eros-adapters/FILES.txt lines 1-3; P/t1508/NOTES.md 100-102; P/t1422/CARD.md;
P/t1311/NOTES.md:20.

| File | Path | Bytes | sha256 | Origin on record |
| --- | --- | --- | --- | --- |
| v1n (50-step) | /home/sulphur/models/v1/v1n.safetensors | 40222982192 | a4c8fcefca0628f717ddfc91cadbce7bbef6a7da1fd470d144d81ef3ca4de33f | card https://huggingface.co/TenStrip/10Eros-Max; file name in the repo not on record |
| v1t (low-step, served) | /home/sulphur/models/v1/v1t.safetensors | 40222982712 | 204b9a5de0284e15f9c539a67bb82cf8cd39a8050041d0c859aae7cfbbdb476b | same card |
| LightX2V adapter | /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors | 1383677808 | 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b | HF lightx2v/Minimax-h3-Turbo (gives no shift, sampler or strength) |
| upscaler | /home/smarton/fasth3/data/t1106/ref/upscaler.safetensors | 364309088 | e45171c819d6e80b288ec10b164160632a0da661833174d5d4d1818e3defe4e9 | repo not on record (CARD.md line 11); the card's file name is minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors |

Base model: https://huggingface.co/MiniMaxAI/MiniMax-H3 at /home/smarton/models/minimax-h3.

What sulphur has (`ls -la /home/sulphur/models/v1/`, listing only): v1n.safetensors 40222982192, v1t.safetensors
40222982712, v1nm, v1tm, v1nm025, v1tm025, upscaler.safetensors 364309088 (same size as ours; sha256 not compared
here), SHA256SUMS. So sulphur already has v1n and an upscaler. /home/sulphur/models/lightx2v-h3-turbo and
/home/sulphur/models/minimax-h3 are links to /home/smarton/models/..., so it has the adapter too.

H3 layout folder used by L and 2pLs3: /home/smarton/fasth3/data/t1442/h3-layout/v1n (built by
P/t1442/hybrid1442.sh; SOURCE.json: 532 tensors from the file, 102 unfolded, 4 time_embedder tensors from the base,
total 66280504216 bytes, index_sha256 ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e, built in
about 9 min). transformer/ = config.json + 14 shards; every other subfolder links into /home/smarton/models/minimax-h3.

Open point for sulphur: FastH3's rows are on this hybrid folder. Serving's hidden twin `h3-10eros-max-nt-lx` loads
the single v1n file + LightX2V x1.0, shifts 6/3, 4 forwards (P/t1442/NOTES.md 119-123, read of ltx-server
github/main e2d0acf24). Whether the single-file route gives the same rows is not known.

## 3. Commits (repo /home/smarton/fasth3/tt-metal, branch origin/ltx-rt)

- Tested tree for L and 2pLs3 and S: 74d30a3909cd40dedd637b3e458001c13a5e30f0 (2026-12-06 17:31 UTC).
- Head today: 5bcd3f6c3bd6c6900f01f2f748486dab0e124db5 (2026-12-08 15:54 UTC), 16 commits after 74d30a3909cd,
  17 files changed, none under ttnn/ or tt_metal/ (no C++ change; the same build fits).
- Pins, all ancestors of 74d30a3909cd:

| What | Commit | Date |
| --- | --- | --- |
| LightX2V and HyperFlow adapters | ee29e50469ed | 2026-10-22 |
| adapter merged on host | 15d5b0028220 | 2026-11-02 |
| H3_TRANSFORMER_FILE (single file) | 273996cdf57e | 2026-11-12 |
| MINIMAX_H3_SDPA_MM_FIDELITY | 3fc308b8b8e4 (last change d80644b84b67, 2026-11-29) | 2026-11-20 |
| refine pass, `_step_endpoints` refusal | 8f79ff9811f4 | 2026-11-30 |
| two passes as one request | 3c029caa2783 | 2026-12-01 |
| learned upscaler, MINIMAX_H3_LOWRES_UPSCALER | 131ab76fe28e | 2026-12-01 |
| MINIMAX_H3_PROMPT_KEYFRAMES | 3170ed33b257 | 2026-12-06 |
| two-pass prompt default narrowed | f0920c13c067 | 2026-12-06 |

- Lowest commit holding every key: 3170ed33b257 by key presence only. No arm was run below 74d30a3909cd, so
  74d30a3909cd is the lowest tested commit. Name that one.
- After 74d30a3909cd: MINIMAX_H3_CHROMA_RAMP_TRIM 15bb9b9ec960 (12-08), MINIMAX_H3_CHROMA_PICTURE_REF e1004b93bcb6
  (12-08), HyperFlow Flash as own option 4edcce3a91f9 (12-08, touches `_step_endpoints`; 2pLs3 not re-run on it).
- Tree sulphur serves today: not on record in any 12-08 note. Older records: P/t1447/NOTES.md:11 "the served tree
  3170ed33b257" (12-07); serving code read at ltx-server github/main c2579e5c3216 (task 1422), e2d0acf24 (task 1442).

Colour hold on the head (policy.py 485-537 at origin/ltx-rt): the table is keyed by the weights digest and lists
only v1t's two-pass 8+3 start-picture job at 10 s 1344x768. MINIMAX_H3_CHROMA_RAMP_TRIM=0 and
MINIMAX_H3_CHROMA_PICTURE_REF=0 are off switches only. 2pLs3 (v1n + LightX2V, 4+3) is not in the table, so the
keys cannot switch the hold on for it.

## 4. Warm-up and times

No trace capture in these jobs (trace_denoise False); warm-up means the first clip of each shape compiles programs.

| Arm | Load | Warm-up clip | Steady clip | Record |
| --- | --- | --- | --- | --- |
| 2pLs3 | 95.7 s | 35.3 s | 12.46 / 12.49 / 12.53 s | job 122, /home/smarton/fasth3/data/t1508/out/2pLs3/ |
| L | 129.7 s | 36.1 s | 9.74 s | job 630, /home/smarton/fasth3/data/t1442/out/L/ |
| S | 84.4 s | 70.4 s (first clip, no warm-up token) | 9.87 / 10.48 s (10.18 on record) | job 454, /home/smarton/fasth3/data/t1422/out/srv/ |

Summary tables: /home/smarton/fasth3/private/eros-adapters/round2/TIMES.txt and TIMES-L.txt (2pLs3 12.51 s = 4 x
0.715 + upscaler 0.30 + 3 x 2.246 + encode and decode; L 9.74; Ls3 9.00; S 10.18).

What to warm:
- 2pLs3: one two-pass clip at the served length. It also covers the one-pass full-size shape: the later one-pass
  clip in job 122 had zero cache misses (11.28 s, 4 x 2.247 s under SDPA hifi2).
- L: one one-pass clip (29-36 s).
- A new length or a new picture kind (start only vs first+last) may compile again; job 122 only ran first+last at
  10 s, so a start-picture-only plan should carry its own `-w` clip.

Job 122 wall split (process 14:31:45 to 14:35:03 UTC, pytest 190.3 s): about 12 s start and device open, 96 s
load, 35 s warm-up, 37.5 s three two-pass clips, 11.6 s one-pass clip, 6 s teardown. Queue wait before it: 11 min
46 s. Sizing a 600 s job (budget 570): 12 + 96-130 + 35 leaves about 390 s, about 30 two-pass clips at 12.5 s.

## 5. How to run a new job

### 5.1 Commands

    bash /home/smarton/fasth3/tt-metal/tt-project/t1508/run1508.sh <label> <budget, at most 570>|check <plan> [<optional plan>|-]

- Labels: ML, 2pL3, 2pLs3 (lines 64-71). Cells per label (drive_t1508.py line 66): 2pLs3 runs ("2e", 4, 3) and
  ("eu", 4, None) only.
- check mode: `run1508.sh 2pLs3 check <plan> -` checks inputs and tokens on CPU, prints "T1508 check ok: ...",
  uses no device.
- Exits: 0 plan kept, 7 ended by its own clock with part of the plan, 6 test failed, 2/3 bad input.
- Plan token: `<case><s|fl|t>-<seconds>-f<forwards>[r<refine>]-<arm>-s<seed>[-w|-b|-wb]`; shape s = start picture,
  fl = first+last, t = text only; arm eu = one pass Euler, 2e = two passes Euler, 2p = two passes LCM; -w = warm-up
  clip (not kept as a row). Regex at drive_t1508.py lines 161-163: cases ex4|ex1|ex6|mo, seconds 4|6|10.
- Chain plan file (P/t1508/round2.in): one line per job, `label|budget|plan`, # lines skipped. Launch:
  `ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1508/chain1508.sh <steps file> <name>`.
  chain1508.sh has a cap of 4 jobs per task 1508 (jobs.count), so task 1523 needs its own chain copy or a direct
  submit.
- Direct submit: spec file as P/t1508/spec-round2-4.txt (ID=, TASK=, CONFIG=, TIMEOUT=600,
  WORKDIR=/home/smarton/fasth3/data/t1508, ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml,
  CMD=bash .../run1508.sh 2pLs3 570 <plan>) then `P/t1508/blx04-submit.sh <spec>`.

A request is described by the token only: the prompt is `cases[<case>]["video_prompt"]` from
/home/smarton/fasth3/data/t1442/cases.json (run1508.sh line 90, drive line 399), the pictures are
/home/smarton/fasth3/data/t1442/frames/<case>-first.png and <case>-last.png, which must be 1344x768.

### 5.2 (a) 2pLs3 on the start-picture-only hedgehog job, seeds 44, 42, 43

Admitted by the regex and the label's cells as is:

    bash /home/smarton/fasth3/tt-metal/tt-project/t1508/run1508.sh 2pLs3 check ex4s-10-f4r3-2e-s44-w,ex4s-10-f4r3-2e-s44,ex4s-10-f4r3-2e-s42,ex4s-10-f4r3-2e-s43 -
    bash /home/smarton/fasth3/tt-metal/tt-project/t1508/run1508.sh 2pLs3 570 ex4s-10-f4r3-2e-s44-w,ex4s-10-f4r3-2e-s44,ex4s-10-f4r3-2e-s42,ex4s-10-f4r3-2e-s43

Shape s sends MINIMAX_H3_PROMPT_KEYFRAMES=0 and only image=<first> (served_env, lines 101-108). Picture:
/home/smarton/fasth3/data/t1442/frames/ex4-first.png (774543 bytes, sha256
fa775f75695ceac3a41b5248808690089600e5eb3661428791af86c8fcee7ba9). Prompt: case ex4 in
/home/smarton/fasth3/data/t1442/cases.json (1215 chars, sha256
f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085). About 12 + 96 + 35 + 3 x 12.5 s = 180 s: one
job, with room. The leaf is written already, so no leaf job.

Note: job 122's rows are first+last (ex4fl). The served web two-pass rows on v1t are start-picture only (ex4s), so
ex4s is the like-for-like shape.

### 5.3 (b) L and S on another scene with prompt + start picture

- L: `bash /home/smarton/fasth3/tt-metal/tt-project/t1442/run1442.sh L 570 <plan>` (same usage and check mode;
  label L admits arm eu f4 only, drive_t1442.py 159-160). Token `<case>s-10-f4-eu-s<seed>`.
  The `eu` f4 cell under run1508.sh label 2pLs3 is not arm L: it runs under SDPA hifi2 (that is Ls-like).
- S: `bash /home/smarton/fasth3/tt-metal/tt-project/t1422/run1422.sh srv 570 <plan>`, token
  `<case>s-10-f4-eu-s<seed>`; cases and frames from /home/smarton/fasth3/data/t1422/ (same content).
- Scenes these three drivers have today: ex4 (hedgehog), ex6 (woman and yak, first and last pictures), mo (text
  only, no picture). ex1 is in the regex but has no case entry or picture. So the only other prompt + start
  picture scene ready is ex6: `ex6s-10-f4-eu-s44-w,ex6s-10-f4-eu-s44,ex6s-10-f4-eu-s42,ex6s-10-f4-eu-s43`.
- Moving-camera scene: case ex2 (beach bar pan, 1352-char prompt) lives only with task 1519:
  /home/smarton/fasth3/data/t1519/cases.json and /home/smarton/fasth3/data/t1519/frames/ex2-first.png (885371
  bytes, 1344x768). To render L on it, run1442.sh needs a driver copy with `ex2` added to the regex
  (drive_t1442.py line 153) and the picture and case entry copied beside the others. The run script's input check
  (run1442.sh line 103, run1508.sh line 96, run1422.sh line 84) names only the ex4 and ex6 pictures, so a missing
  ex2 picture is caught by the driver, not by the script. For S on ex2 the same edit to drive_t1422.py, or task
  1519's driver (below), which already has ex2 on v1t.

### 5.4 Extra per-request keys

The drivers of tasks 1508, 1442 and 1422 cannot pass extra keys: they write a fixed REQUEST_KEYS set to os.environ
per clip (drive_t1508.py 92-93, 380-393) and run tree 74d30a3909cd, which has no chroma code at all.

Task 1519's driver can: /home/smarton/fasth3/data/t1519/job/run1519p.sh (label v1tp, tree e1004b93bcb6, served
v1t load) with /home/smarton/fasth3/data/t1519/job/drive_t1519p.py. Arms (lines 136-146): 2p (LCM two-pass), po =
2p with MINIMAX_H3_CHROMA_PICTURE_REF=0, 2o = 2p with MINIMAX_H3_CHROMA_RAMP_TRIM=0, 2e, eu. Token regex (line
449): `(ex4|ex1|ex2)(s|fl)-(10|5)-f(3|4|6|8)(?:r(1|2|3))?-(<arms>)-s(\d+)(-w2?|-wr|-c[1-4])?`. Every arm sends
MINIMAX_H3_PROMPT_KEYFRAMES=0 (line 892). Example: P/t1519/spec-j1.txt,
`CMD=bash /home/smarton/fasth3/data/t1519/job/run1519p.sh v1tp 570 ex2s-10-f8-po-s44-w,ex2s-10-f8-2p-s44,ex2s-10-f8-po-s44,ex2s-10-f8-po-s44-w2 -`.
It loads v1t only; it has no v1n + LightX2V label.

### 5.5 Served two-pass recipe on v1t

`run1422.sh srv` (P/t1422/NOTES.md 21-32, drive_t1422.py docstring 13-19):
- web recipe: `ex4s-<4|10>-f8r3-2p-s<seed>` = LCM, 8 small + 3 refine, KEYFRAMES=0. Request keys as sent:
  SAMPLER=lcm, LOWRES_STEPS=8, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, REFINE_STEPS=3, PROMPT_KEYFRAMES=0,
  PROMPT_REUSE=0. Warm 7.0 s at 4 s length; 13.6 s at 10 s (job 586, text scene).
- stream recipe: `ex4fl-10-f3r1-2e-s<seed>` = Euler, 3 small + 1 refine, KEYFRAMES=1. Warm 6.5-6.8 s.
- On the head with the colour hold: task 1519's driver, arm 2p (`ex4s-10-f8-2p-s<seed>` or ex2s).

## 6. Earlier notes to sulphur

- Best example of a recipe handed over "as switches": /home/smarton/fasth3/tt-metal/tt-project/t1392/sulphur-note-fullfile.txt
  (3950 bytes). Layout: first line "Request: ...", then WHAT with lines "Model file", "Adapter", "How it was
  merged", "Load-time keys as run", "Per-request keys", "Request form", "Commit", "Warm"; then ROWS, OPEN, paths
  of the pairs, "[Authored by AI]".
- Second: /home/smarton/fasth3/tt-metal/tt-project/t1409/sulphur-note.txt (3000 bytes): request keys with the
  MINIMAX_H3_ prefix factored out, the load key with the upscaler's path, bytes and sha256, "Lowest ltx-rt commit",
  "Off switch".
- Others: P/t1399/sulphur-note.txt, P/t1488/sulphur-10s.txt, P/t1508/note-sulphur-L3-ears.txt (1332 bytes; sent
  as note 95807c1c5d0dbb95, earlier d26b61c5e5d44065, P/t1508/NOTES.md 148).
- Limit: /home/smarton/fasth3/tt-metal/tt-project/harness/prompts/worker.md lines 25-27: `ttp note --to <project>
  "<text>"`, question or request first; a note over 4,000 characters is refused, not cut; check the length and
  hash it prints.

## Not on record / not checked

- The tree sulphur serves today.
- The HF repo of the upscaler and the file names of v1n and v1t inside TenStrip/10Eros-Max.
- Whether /home/sulphur/models/v1/upscaler.safetensors has the same sha256 as ours (same size; its SHA256SUMS file
  was not read).
- 2pLs3 on a start-picture-only request, on the head, or on serving's single-file load: never run.
