# Served recipes, start-picture 10 s 1344x768: 11-28/11-29 against release 9f1736c73 + tree a7d5d4bbed62

Read-only read of two repos on blx04, 2026-12-05. Nothing was run on a device.

- S = serving repo `/home/smarton/sulphur/ltx-server` (git objects only).
- T = model tree `/home/smarton/fasth3/tt-metal`, branch `origin/ltx-rt`,
  path prefix `models/tt_dit/pipelines/minimax_h3/` (`pipe.py` below = `pipeline_minimax_h3.py`).
- All times PST, from commit dates. A commit time is not a deploy time.
- Job = start picture only ("first"), not a stream clip, 10 s, 1344x768, unless a row says otherwise.
- Forwards = transformer calls. Serving passes `num_inference_steps = forwards + 1` (S 9f1736c73 `ltx_server/h3.py:1931-1934`).

## Not found

- **Which tree commit each box ran on 11-28 and 11-29.** The pin is `LTX_SERVED_TT_METAL` in `/etc/ltx-host/release.env`
  on each box (S 9f1736c73 `deploy/runbooks/deploy-tt-metal.sh:72`), not a file in S. `a7d5d4bbed62` is named nowhere in S.
  Leads from S commit messages only: `372c0cd84cd` named as served in S 294addd71 (11-28 13:36); `0e37c03133a0` named as
  blx04's tree in S c636a4f29 (12-01 17:22). The pins given in the task (`3159993419c8`, 12-01 20:07; `68ead95632ea`,
  12-03 12:36) are both later than 11-29.
- **When each S commit reached the boxes** (deploy time), and which boxes hold the upscaler file today.
- **How many jobs land on f301/f302 against the other boxes.**

## 1. What "steps 8" and "steps 4" map to

| Request | 11-28 23:53 on (S 97c6ce2ec) | Release 9f1736c73 |
| --- | --- | --- |
| h3-10eros-max, steps 8 | same mode, 8 forwards (`h3.py:203-208` STEP_FAMILIES; `:187` job_steps = forwards + 1) | same mode, 8 forwards (`h3.py:427-432`) |
| h3-10eros-max, steps 4 | same mode, 4 forwards (same lines) | same mode, 4 forwards (same lines) |
| h3-10eros-max-mystic, steps 8 | same mode, 8 forwards (same lines) | same mode, 8 forwards (same lines) |
| h3-10eros-max-mystic, steps 4 | same mode, 4 forwards (same lines) | same mode, 4 forwards (same lines) |
| steps unset | the mode's own count: ErosMax 6, Mystic 8 (`h3.py:148` EROS_V1_FORWARDS; `:228` mode_for_steps) | 8 on both (`h3.py:436` DEFAULT_STEPS, `:479` mode_for_steps); a stream clip 4 (`:219` STREAM_FORWARDS, `:522` job_forwards) |
| other values | 6 also offered on ErosMax; "full" = the non-Turbo build | 4, 8, "full" only (6 removed, S 46df6752d 12-02 04:49) |

Files: ErosMax = `v1t.safetensors`, Mystic = `v1tm025.safetensors` (S 9f1736c73 and 97c6ce2ec `ltx_server/model_codes.py:57,59`).
Before S 97c6ce2ec (11-28 23:53) Mystic was `v1tm.safetensors` (S 71a084cbd `model_codes.py:58`).

## 2. Recipe on 11-28 / 11-29

Serving states in those two days (S commit times):

- A: 11-28 05:41 to 23:53. ErosMax on res_multistep above 4 forwards (S 9baa0ca8c); Mystic file `v1tm`, Euler (S 71a084cbd `h3.py:148`).
- B: 11-28 23:53 on. Mystic file `v1tm025`, res_multistep at 8 steps (S 97c6ce2ec).
- C: 11-29 18:40 on. Mystic start-picture jobs at 8 forwards dense per request (S fdbee5ab5).
- D: 11-29 23:27 on. res_multistep off, Euler at every step count (S 84951674c).

| Item | Mystic 8 | Mystic 4 | ErosMax 8 | ErosMax 4 |
| --- | --- | --- | --- | --- |
| Passes | one, full size. S 97c6ce2ec and 84951674c `h3.py` hold no two-pass code; the tree skips its small pass for any job with picture rows (T 372c0cd84cd5 `pipe.py:3641`, 1422dcc51dfa `:3701`, 0e37c03133a0 `:3806`) | one (same) | one (same) | one (same). The tree's default small pass for v1t 10 s at 4 forwards (T 1422dcc51dfa `pipe.py:682`, 0e37c03133a0 `:691`) is for text jobs; the lines above skip it for a start picture |
| Forwards | 8 (S 97c6ce2ec `h3.py:206`) | 4 (`h3.py:206`) | 8 (`h3.py:205`) | 4 (`h3.py:205`) |
| Sampler | A: Euler (S 71a084cbd `h3.py:148,192`). B, C: res_multistep, serving's own (S 97c6ce2ec `h3.py:152,193`). D: Euler (S 84951674c `h3.py:244-250`) | Euler all the time: res_multistep only above 4 forwards (S 97c6ce2ec `h3.py:193`) | A, B, C: res_multistep (S 71a084cbd `h3.py:148,192`). D: Euler (S 84951674c `h3.py:244-250`) | Euler all the time (S 97c6ce2ec `h3.py:193`) |
| Small-pass size | none | none | none | none |
| Upscaler | none | none | none | none |
| Refine | none. The tree had no refine key before T 8f79ff9811f4 (11-30 06:35) and no sampler key before T 044720054576 (11-30 04:14) | none | none | none |
| Attention | Sol-Attn on by serving: forwards 1-3 dense, 4-8 sparse, tau 1.13 (S 97c6ce2ec `h3.py:129-130`, `config.py:2151-2152`, `fleet.py:48,68`). C on: every forward dense, `H3_SOL_DENSE_JOB=1` per request (S 84951674c `h3.py:156,215-225`); needs T 9cf21b09f31b (11-29 18:43) or later on the box | Sol-Attn on both days: 3 dense + 1 sparse (same lines; no ("image", 4) cell in S 84951674c `h3.py:156`) | serving set no Sol key (S 97c6ce2ec `h3.py:130,135`), so the tree default: dense at T 372c0cd84cd5 (default stops at 6 s, `policy.py:97`); 3 dense + 5 sparse at T 1422dcc51dfa (`policy.py:112`) and 0e37c03133a0 (`policy.py:111-112`, preset `:95`). Pin not found. S 7e38e3a3e (12-02) says "as served (5 of 8 forwards sparse)" | same as ErosMax 8: dense, or 3 dense + 1 sparse, by the pin. Not found |
| Sharpen on export | `unsharp=5:5:1.0:5:5:0` (S 97c6ce2ec `h3.py:167-168`; 1.0 since S af28e69d1 11-28 05:16, 0.5 before) | same | same | same |
| Load-time env | `H3_STEPS=9`, `H3_TRANSFORMER_FILE` = v1tm025, `H3_TRANSFORMER_LAYOUT=comfy_pruned`, `MINIMAX_H3_DYNAMIC_LENGTH=0`, `H3_SOL_ATTN=1`, `H3_SOL_TAU=1.13`, `H3_SOL_DENSE_STEPS=3`, `MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160` (S 97c6ce2ec `config.py:2130,2147-2153`, `h3.py:129`) | same worker | `H3_STEPS=7`, file v1t, layout `comfy_pruned`, `MINIMAX_H3_DYNAMIC_LENGTH=0`; no Sol keys (same `config.py` lines; `h3.py:148`) | same worker |
| Per-request keys | none before C; C on: `H3_SOL_DENSE_JOB=1` | none | none | none (the only low-res-off cell was text: S 84951674c `h3.py:148`) |

## 3. Recipe at release 9f1736c73 with tree a7d5d4bbed62

S 9f1736c73 = `9f1736c73d1b5471738cee811fa9c51c6575d851`, committed 12-05 06:41. T a7d5d4bbed62 committed 12-05 03:24.

The recipe depends on the box and on the stream flag, not on the model row.
Two passes run only when all of these hold (S 9f1736c73 `h3.py:361-369`): not a reference job, not a stream clip,
the worker was loaded with the upscaler file, the box is f301 or f302 (`h3.py:347`), and the shape is in the model's table
(`h3.py:353-356`; 10 s 1344x768 is in both). The step count is not part of the test.

### 3a. On f301 / f302 with the upscaler file loaded

| Item | Mystic 8 | Mystic 4 | ErosMax 8 | ErosMax 4 |
| --- | --- | --- | --- | --- |
| Passes | two (S `h3.py:361-369,1924`) | two | two | two |
| Forwards | 8 small + 3 full (S `h3.py:393-394`: all the job's forwards run small; `:342-343` refine 3) | 4 small + 3 full (same lines) | 8 small + 3 full | 4 small + 3 full |
| Sampler | LCM in both passes (S `h3.py:342`; T `policy.py:312,322-331`) | LCM | LCM | LCM |
| Small-pass size | 896x512, 2/3 of each side (S `h3.py:342`; T `pipe.py:4151-4190`). The start picture is shrunk to that size, encoded again and noised to 0.999 (T `pipe.py:2790-2803`, `packing.py:75`) | same | same | same |
| Upscaler | learned latent upscaler, file `upscaler.safetensors` beside the v1t file (S `h3.py:342,357-358`, `config.py:2232-2234`; T `pipe.py:1252-1254,4142`) | same | same | same |
| Refine | 3 forwards from denoise 0.3: serving sets no denoise key, the tree default is 0.3 (T `policy.py:347-352`). Sigmas 0.813, 0.618, 0.347, 0, so it starts at 0.813 (T `scheduler.py:37-52`). Fresh noise, seed + 1000 (T `pipe.py:241,4107-4125`) | same | same | same |
| Attention | every forward dense: `H3_SOL_ATTN=0` (S `h3.py:155-158`, `config.py:2229`) | same | same | same |
| Sharpen on export | none on a two-pass clip (S `h3.py:1926` `sharpen=not two_pass`, `:1867-1883`). Tone hold and the frame-0 pin stay (S `h3.py:1151,1880`) | same | same | same |
| Per-request keys | `MINIMAX_H3_SAMPLER=lcm`, `MINIMAX_H3_LOWRES_SCALE=2/3`, `MINIMAX_H3_LOWRES_UPSCALE=learned`, `MINIMAX_H3_REFINE_STEPS=3`, `MINIMAX_H3_LOWRES_STEPS=8` (S `h3.py:342-343,393-394`); `H3_SOL_DENSE_JOB=1` (S `h3.py:196,296-305`; no effect with Sol off) | the same four + `MINIMAX_H3_LOWRES_STEPS=4` (it replaces the "0" set two lines earlier, S `h3.py:388-394`) | the same four + `MINIMAX_H3_LOWRES_STEPS=8` | the same four + `MINIMAX_H3_LOWRES_STEPS=4` |

### 3b. On every other box (or f301 / f302 without the upscaler file)

| Item | Mystic 8 | Mystic 4 | ErosMax 8 | ErosMax 4 |
| --- | --- | --- | --- | --- |
| Passes | one, full size | one | one | one |
| Forwards | 8 | 4 | 8 | 4 |
| Sampler | Euler: serving's res_multistep is off (S `h3.py:412,415`), the LCM box list is empty (`h3.py:328`), the tree default is Euler (T `policy.py:318`) | Euler | Euler | Euler |
| Small-pass size / upscaler / refine | none: the tree runs a small pass on a start-picture job only when the request sets the key (T `pipe.py:2790-2793`), and refine is off unless set (T `policy.py:335-340`) | none; `MINIMAX_H3_LOWRES_STEPS=0` also sent | none | none; `MINIMAX_H3_LOWRES_STEPS=0` also sent |
| Attention | every forward dense, `H3_SOL_ATTN=0` (S `h3.py:155-158`) | same | same | same |
| Sharpen on export | `unsharp=5:5:0.5:5:5:0` (S `h3.py:238-240`); frame 0 is the start picture with the unsharp taken out, plus tone hold (S `h3.py:1867-1883,1151`) | same | same | same |
| Per-request keys | `H3_SOL_DENSE_JOB=1` (no effect with Sol off) | `MINIMAX_H3_LOWRES_STEPS=0` (S `h3.py:187-188`) | none | `MINIMAX_H3_LOWRES_STEPS=0` (S `h3.py:187-188`) |

### 3c. A stream clip (high_throughput), any box

One pass, 4 forwards, Euler, never two passes (S `h3.py:219,361-369`; `worker.py:7817-7821`), `MINIMAX_H3_LOWRES_STEPS=0`,
`unsharp=5:5:0.5:5:5:0` (S 2ca2eb48f). A `steps` value on a stream clip was not traced further.

### 3d. Load-time env of both models at 9f1736c73

`H3_STEPS` (ErosMax 7, Mystic 9; `config.py:2223`), `H3_TRANSFORMER_FILE`, `H3_TRANSFORMER_LAYOUT=comfy_pruned`,
`MINIMAX_H3_DYNAMIC_LENGTH=0` (`config.py:2205`), `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_AGMM_MODE=balanced`,
`MINIMAX_H3_FF_UP_MM_FIDELITY=lofi`, `MINIMAX_H3_SDPA_MM_FIDELITY=lofi` (`h3.py:167-168`, `config.py:2224`),
`H3_SOL_ATTN=0` (`h3.py:155-158`, `config.py:2229`), `MINIMAX_H3_LOWRES_UPSCALER=<dir of v1t>/upscaler.safetensors` where
the file exists (`config.py:2232-2234`). Mystic also keeps `H3_SOL_TAU=1.13`, `H3_SOL_DENSE_STEPS=3`,
`MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160` (`h3.py:138`, `config.py:2227-2228`); the first two do nothing with Sol off.

## 4. Web shape against API shape

The code has no web-against-API split.

- Web and /v1 map steps with the same call (S 9f1736c73 `ltx_server/webapp.py:1308`, `ltx_server/public_api.py:867,1074`).
- `two_pass_job` takes mode, kind, stream flag, box and shape; it has no surface argument (`h3.py:361-369`).
- So the claim holds in this form: since S ddb69a705 (12-03 09:33, f301) and S 58b0c9387 (12-04 01:36, f302) a start-picture
  job that is not a stream clip renders 8 small + 3 full LCM, learned upscale, refine denoise 0.3 at steps 8 on those two
  boxes, from the web or from /v1.
- "4 + 3" is what the same code gives a job with steps 4 on those boxes, for ErosMax and for Mystic. No line ties it to
  the API or to ErosMax only. A /v1 job with no steps gets 8 + 3. A /v1 stream clip gets one pass of 4.
- On every other box both surfaces still get one pass.

## 5. Serving commits 11-28 to 12-05 that changed the recipe of these models for start-picture jobs

All are ancestors of 9f1736c73.

| sha | PST | Change |
| --- | --- | --- |
| 69f3855cd | 11-28 04:11 | Sol-Attn on Mystic on the F3 boxes |
| be0f3d572 | 11-28 04:33 | Sol-Attn on Mystic on every serving galaxy |
| af28e69d1 | 11-28 05:16 | unsharp 0.5 to 1.0 |
| 9baa0ca8c | 11-28 05:41 | ErosMax: 6 forwards by default, res_multistep above 4 forwards |
| 97c6ce2ec | 11-28 23:53 | Mystic loads the 0.25 fuse (v1tm025) and steps 8 with res_multistep |
| fdbee5ab5 | 11-29 18:40 | Mystic start-picture jobs at 8 forwards dense per request (`H3_SOL_DENSE_JOB=1`) |
| 84951674c | 11-29 23:27 | res_multistep off: Euler at every step count |
| 717db9098, f62b81dfa | 11-30 05:43, 06:05 | f301 only: temporal hqdn3d filter on export |
| 3a7188888 | 11-30 16:38 | no unsharp on ErosMax and Mystic on any box |
| 7e38e3a3e | 12-02 01:11 | ErosMax and Mystic: every forward dense (`H3_SOL_ATTN=0`) |
| 46df6752d | 12-02 04:49 | steps menu 4 / 8 / 50, 8 preselected, no steps = 8; 6 removed |
| c75421de8, 10472ee79 | 12-02 06:36, 07:04 | f302 matmul canary on, then off |
| 940ad9d7d | 12-02 12:51 | QKV matmul hifi2 on every box |
| 5a6b33b18 | 12-02 13:47 | the four matmul settings set by serving |
| fb94f059f | 12-03 03:33 | f301 temporal filter off |
| e77f5742d | 12-03 04:04 | unsharp 0.5 again, clips outside a stream |
| 875cd5289 | 12-03 05:11 | f301: LCM on text and start-picture jobs, one pass |
| 182c889d5 | 12-03 05:37 | start-picture clips: tone hold; frame 0 pinned with the unsharp taken out |
| f5249e447 | 12-03 06:15 | LCM canary off |
| ddb69a705 | 12-03 09:33 | f301: two-pass recipe for text and start-picture jobs (forwards small, learned upscale, 3 LCM refine, no sharpen) |
| c9019dc2d | 12-03 10:49 | two passes only at 10 s 1344x768 |
| 7999eab08 | 12-03 17:52 | two passes at per-model lengths (ErosMax 4-15 s, Mystic 5 and 10 s) |
| 58b0c9387 | 12-04 01:36 | f302 joins the two-pass boxes |
| 42c902d2d, 9e7644d63, db3cb6e84 | 12-05 03:57 | steps mapped once for /v1; default 8 kept |

Read but not changing these rows: fdb874eab (11-29 04:15), c7eef7d57 (11-29 20:06), da321daf7 (11-30 12:38) are text jobs;
67e791ba8 (11-30 18:25), 7b9a99572 (12-01 03:56), 2ca2eb48f (12-03 04:24), 9fd1c3b1f (12-03 10:38) are stream clips.

## 6. Tree side: when each recipe key first existed (T origin/ltx-rt)

| Key | First commit | PST |
| --- | --- | --- |
| `H3_SOL_DENSE_JOB` | 9cf21b09f31b | 11-29 18:43 |
| `MINIMAX_H3_SAMPLER` (LCM) | 044720054576 | 11-30 04:14 |
| `MINIMAX_H3_REFINE_STEPS` | 8f79ff9811f4 | 11-30 06:35 |
| two-pass request (all forwards small, then refine) | 3c029caa2783 | 12-01 08:48 |
| `MINIMAX_H3_LOWRES_UPSCALER` (learned) | 131ab76fe28e | 12-01 10:51 |
| v1t dense unless `H3_SOL_ATTN=1` | 9d86674d8c1c | 12-02 07:59 |

Tree defaults at a7d5d4bbed62 with no key set: sampler Euler (`policy.py:318`), refine off (`policy.py:340`), refine
denoise 0.3 (`policy.py:352`), small pass off for a start-picture job (`pipe.py:2790-2793`), upscale kind bicubic before a
refine pass and trilinear otherwise (`pipe.py:721-724`).
