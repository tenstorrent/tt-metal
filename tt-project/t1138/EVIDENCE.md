# Task #1138: evidence table

Read and measured 2026-12-02, 01:10-02:40 PST. Answers only: no render, no device job, no code change.
Names: "Sulphur 3" is SulphurAI's fine-tune of H3; "ErosMax" is TenStrip's 10Eros-Max (served low-step file `v1t`,
non-low-step file `v1n`, both under `/home/sulphur/models/v1/`); "Mystic" is the Mystic V5 LoRA.

Code lines are at ltx-rt `b6a097564b9a` (02:09 PST 12-02):
https://github.com/tenstorrent/tt-metal/tree/b6a097564b9a/models/tt_dit/pipelines/minimax_h3
Sulphur's server lines are `/home/smarton/sulphur/ltx-server/ltx_server/h3.py` and `config.py` at its commit
`3d56a2087` (01:29 PST 12-02), read-only. Whether the serving box runs that commit was not checked.

sources: official repo and primary papers of each in-scope model read; each vendor claim cited.
- Sulphur 3: https://huggingface.co/SulphurAI/Sulphur-3 (card, file list of 28 files, revision 988224b9913740d60ee54b5a53c7a892467edc76; safetensors headers and single tensors by HTTP range request). No paper named.
- ErosMax: https://huggingface.co/TenStrip/10Eros-Max (card; local copy `/home/smarton/fasth3/data/t1125/card/README.md`, lines 15, 20, 23, 25, 34, 36, 47, 50-65). No paper named.
- LightX2V: https://huggingface.co/lightx2v/Minimax-h3-Turbo and https://github.com/ModelTC/Minimax-H3-Turbo. Its distillation method and paper: not stated there.
- HyperFlow: card, local copy `/home/smarton/fasth3/data/t1124/src-hf-hyperflow/README.md` (lines 33-34, 46-47, 50, 53-55, 103, 151, 156, 176-181).
- Mystic V5: no card readable. Not known.

## Q1. Does Sulphur 3 have low-step versions?

| fact | source |
| --- | --- |
| Card lists `s3` ("Please use this one"), `s3_raw` ("Sulphur 3 without the RL lora"), `s3_ref2va`, `s3_raw_lora`, `s3_corrector`, quantized/, experimental/ ("I'd recommend ignoring them"). No word on steps, turbo, distillation, LightX2V or HyperFlow; no settings section; no file name with 4step, 8step or turbo. | card and file list |
| `experimental/s3k8` has 42 blocks (452 tensors, 34.0 GB) against 50 (532 tensors, 40.2 GB). `adaln_t_table` and `final_layer.video_out.weight` are bit-equal to s3's; the `norm1` and `q_norm` weights of its 42 blocks are bit-equal to s3 blocks 0-7, 9, 11, 17-20, 22-49. Blocks 8, 10, 12-16, 21 are cut out. Not an 8-step build. | `s3k8-blocks.json` (`rsmall.py`) |
| RL LoRAs `experimental/s3rl3`, `s3rl3_e990`: rank 128, alpha 32, title `s31_student`, guidance distillation probability 0.5 scale 5.0, rollout steps 2 (probability 0.5, teacher none), 600 training steps. Purpose and step count: not stated. | file headers (`rhdr.py`) |
| s3 holds no step-adapter change: cosine of (s3 - base) with each of 8 step adapters is 0.003 or less on the query weights of blocks 12 and 47. | `s3w.jsonl` (`s3w.py`) |

## Q2. Is a low-step build LightX2V's or HyperFlow's; can the two adapters go onto Sulphur 3?

No low-step build exists (Q1). Target counts from `targets.json` (`targets.py`, through the tree's own
`map_comfy_shapes`):

| adapter (targets) | on s3, s3_raw, ErosMax `v1n`, `v1t` | on s3k8 |
| --- | --- | --- |
| LightX2V, every file (312 = 208 attention + 104 feed-forward) | 312 same shape, 0 other shape, 0 missing | 264 same shape, 48 missing |
| HyperFlow (316 = 312 + 4 time embedder) | 312 same shape, 4 missing (`time_embedder.linear_1/2`, `endpoint_time_embedder.linear_1/2`) | fewer |
| FastVideo FastH3 preview (362) | 312 same shape, 50 `adaln_proj.linear` other shape | - |

- s3 and s3_raw: 532 tensors, mapped to the same 635 names and shapes as ErosMax `v1n`; `is_pruned_layout` true (`convert_comfy_minimax_h3.py:22, 43-45, 52-53`; unit test `tests/unit/test_minimax_h3_comfy_layout.py:35, 81`). Not run with weights.
- With a single transformer file the tree never reaches the adapter merge: `pipeline_minimax_h3.py:1429-1435` against `pipeline_minimax_h3_turbo.py:192-215`.
- Second route in the repo: `s3_raw_lora` (rank 512, extracted, "`s3_raw` as a LoRA.") and `experimental/sulphur3_lora_r256` (base `minimax_h3_fl2va_pruned_bf16`, tuned `s3`, energy 0.95). Low-rank copies, not s3.

## Q3. What makes ErosMax's low-step file low-step?

| fact | source |
| --- | --- |
| `v1t` and `v1n` have the same 534 tensor names and shapes. No PDD heads, no grid, no contract in `v1t`. PDD heads only in `/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors`. | headers (`hdr.py`) |
| Header: `description = H3 LoRA merge (orthogonal=False, global_normalize=True)`, `shape_merge_alpha = 0.43`, sources `10Eros_Max_8stepTurbo2d_v1.0_hybrid_test3` and `OLD_10Eros_Max_h3_8stepTURBO_beta7`. | header metadata |
| Card: "The files with TURBO have a hybrid turbo delta fusion baked in ... instead of having to load both ref/fl turbos." Whose turbo: not stated. | card line 47 |
| low - non-low is not a rank-128 or rank-256 adapter (rank for 90% of its energy 387-909); all 8 step adapters together explain 0.42% of it or less. | `wcheck.jsonl` |
| Share of each adapter's own-block change found in (low-step - base), median over 27 weights of 9 blocks, chance level in brackets: LightX2V start-frame v1.3 +0.284 (0.010), v1.2 +0.279 (0.014), v1.0 +0.007 (0.001); LightX2V ref 4-step +0.196 (0.010), ref 8-step +0.190 (0.011); HyperFlow +0.054 (0.006); FastH3 dense +0.080 (0.008), VSA +0.211 (0.007). In (non-low-step - base): -0.055 to +0.034, chance 0.012-0.038. | `coef.jsonl` (`coef.py`, `csum.py`) |
| In blocks 37-47 every step adapter lines up (block 47 query weight: +1.09 to +2.54), so the weights do not say whose. | `coef.jsonl` |
| Forwards as served: 6 (ErosMax), 8 (Mystic). | sulphur `h3.py:188` |

## Q4. Can the two adapters go onto the non-low-step ErosMax file?

Counts: table under Q2. CPU merge of LightX2V start-frame v1.3 on `v1n`: 312 of 312 (task #1123, `tt-project/t1123/NOTES.md`).
HyperFlow's time path on a pruned file: `adaln_mean + adaln_t_table @ adaln_basis` gives base H3's
`silu(time_embedder(t))` within 0.6% (task #1123), not built; the loader drops both factors
(`convert_comfy_minimax_h3.py:43-45`). Card line 25: "Normal H3 loras at high rank on attn will work poorly because
they are much stronger and degrade the image." Card line 36: ""raw" version is non-turbo for use with pika or other
turbos." LightX2V rank 128, HyperFlow rank 256. Quality: not known without a render.

## Q5. Defaults ErosMax and Mystic still run

model card: the card of each in-scope model as served read; its recommended settings (resolution, steps, sparsity,
passes, upscaler) listed beside what we run; each difference is an arm or has a reason.

| setting | ErosMax card (v1.0) | tree at b6a097564b9a | as served (sulphur's server) | reason for the difference |
| --- | --- | --- | --- | --- |
| attention | "10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2" | sparse, tau 1.13, 3 full forwards, up to 10 s: `policy.py:94, 111, 142-143`; picked by stem `pipeline_minimax_h3.py:856, 3870` | full: `H3_SOL_ATTN=0`, `h3.py:150-152`, applied after the Mystic on-switch `config.py:2185-2187` | user's question of 12-02; sparse arm waits for proof clips |
| first-pass resolution | upscale pass "still optimal", first pass 0.4-0.6 MP | one pass at 1344x768; low-step file at 10 s, 4 forwards: first 2 forwards at 896x512, `pipeline_minimax_h3.py:735-737` | that cell off per job, `h3.py:159` | two-pass workflow not ported |
| LoFi matmuls | none named | none: `policy.py:124, 128` | none | - |
| sampler | "LCM/simple" for v1.0; list also has "Euler/simple 4-8 steps", "res_multistep/simple 6-8 steps" | Euler: `policy.py:329, 341` | Euler; res_multistep off, `h3.py:291` | LCM arm not rendered |
| steps | 8-12 (v1.0); "12/3 shift, 8 step Euler/Simple" on 8stepTurbo files | caller's count | 6 ErosMax, 8 Mystic: `h3.py:188` | sulphur's choice |
| shift | 12/3 | 12/3 | 12/3 | same |
| non-low-step | "non-turbo full step audio will always be better" | 50 steps, full attention, step cache on at 6 s: `policy.py:278, 291-297` | tree defaults | - |

Other cards: LightX2V: 4 or 8 forwards, Euler, shift 12/3 (544p) or 6/3 (768p), base `MiniMaxAI/MiniMax-H3`; nothing on
sparse attention or low-res passes. HyperFlow: 8 forwards on its fixed grid, sparse attention "optional and off by
default". Sulphur 3: "run it like any regular MiniMax H3 model"; no settings. Both adapters are out of the tree's
sparse, low-res and LoFi defaults (`policy.py:103-111`, `pipeline_minimax_h3.py:735`).

## Q6. ErosMax against Sulphur 3 and the adapters; how each model is checked

Query weights (`to_q`) of blocks 12 and 47, Frobenius norms (`s3w.jsonl`):

| | block 12 | block 47 |
| --- | --- | --- |
| base H3 | 759.4 | 896.5 |
| Sulphur 3 - base | 33.6 | 15.4 |
| s3_raw - base | 15.7 | 12.9 |
| ErosMax non-low-step - base | 29.4 | 22.9 |
| ErosMax low-step - base | 9.0 | 8.3 |
| ErosMax non-low-step - Sulphur 3 | 23.5 | 22.1 |
| ErosMax low-step - Sulphur 3 | 30.0 | 9.0 |
| share of Sulphur 3's change in non-low-step / low-step | 0.64 / 0.14 | 0.58 / 0.48 |
| cosine of Sulphur 3's change with non-low-step / low-step change | 0.73 / 0.52 | 0.39 / 0.88 |

Card line 15: "Shifted base H3 with shape changes, turbo, and data from Sulphur3"; line 23: v1.0 is a "combination
of beta5, 7, and sulphur3".

Checked (none is a render from other people's code):
- step grid equals ComfyUI "simple" at shift 12/3 to 5 digits; guidance; LCM rule: by reading (task #1125, `tt-project/t1125/STATE.md`).
- served Mystic file = low-step ErosMax + 0.25 x Mystic LoRA (coefficient 0.2500 / 0.2496): `wcheck.jsonl`.
- LightX2V merges 312 of 312 on `v1n`; adapter files' sha256 equal the authors' (task #1123).
- Sulphur 3's header maps through the loader like ErosMax's: `targets.json`.

Not checked: any frame against ComfyUI (task #1125's run R2 is prepared under `/home/smarton/fasth3/data/t1125/`,
never run); LCM against Euler by render; the card's two-pass workflow; our sparse attention against ComfyUI's SLA;
Sulphur 3's weights in our pipeline (the file was not on the box when this was written).

## What stays unknown

Whose distillation is fused into ErosMax's low-step file (the card does not say; the weights fit LightX2V-kind 4-step
adapters best but do not prove it), whether Sulphur 3 or ErosMax hold up with LightX2V at 4 or HyperFlow at 8
forwards, and whether our ErosMax and Sulphur 3 renders match ComfyUI's: each needs a render.

## Files

`hdr.py`, `rhdr.py` (headers, local and by range request), `rsmall.py` -> `s3k8-blocks.json`, `targets.py` ->
`targets.json`, `wcheck.py` -> `wcheck.jsonl` (`wsum.py`), `coef.py` -> `coef.jsonl` (`csum.py`), `s3w.py` ->
`s3w.jsonl`.

## Message 2385 (order of 02:22 PST): the 50-step ErosMax modes and the full-steps builds

Served trees read: `/home/smarton/tt-metal-ltx-rt` 372c0cd84cd5, `/home/smarton/tt-metal-ltx-rt-b` 3159993419; server code `/home/smarton/chat-int` 585a80615. Mystic LoRA header read with a 12-line script (header only).

### Part A

Message 2385, part A: how the tree runs the two 50-step ErosMax modes. Read from code at ltx-rt b6a097564b9a (02:09 PST 12-02), folder https://github.com/tenstorrent/tt-metal/tree/b6a097564b9a/models/tt_dit/pipelines/minimax_h3 ; nothing rendered.

In short: v1n (mode h3-10eros-max-nt) and v1nm025 (mode h3-10eros-max-mystic-nt) run like base H3 full in every setting but one. The step cache is on for them at 6 s and serving leaves it on, while serving turns it off for base H3. So a 6 s clip of these two modes skips forwards that base H3 as served runs.

| setting | v1n and v1nm025 | base H3 full | TenStrip's card, raw build |
|---|---|---|---|
| guidance | none: one forward a step, no unconditional pass, no scale, no negative prompt (pipeline_minimax_h3.py:10) | same | not stated |
| shift, video / audio | 12 / 3 (pipeline_minimax_h3.py:207-208) | same | "12/3 shift", said of the 8-step builds |
| sampler, steps, grid | Euler, 50 steps, the scheduler's grid at shift 12 (policy.py:278, 329, 341; pipeline_minimax_h3.py:2874) | same | not stated for the raw build |
| sparse attention | off: only the low-step files get the preset (pipeline_minimax_h3.py:856, 3870; policy.py:142-143) | off | named only in the 8-12 step line |
| low-res first steps | off: cells exist for 4 forwards only (pipeline_minimax_h3.py:735-737) | off | upscale pass named only in the 8-12 step line |
| step cache | ON at 6 s, threshold 0.06276: v1n on text and start-frame jobs, v1nm025 on text jobs (policy.py:295-296, 301) | tree: on at 10 s text jobs only (policy.py:292); as served: off (server h3.py:152) | "No cache or spectrum if doing reference, they cause accuracy loss" |
| matmul fidelity | no LoFi rows (policy.py:124, 128) | same | - |
| AdaLN table | 128 rows, not set per model (adaln_schedule_minimax_h3.py:53) | same | - |
| VAE decode | the tree's one path, no per-model switch (pipeline_minimax_h3.py:1224-1230) | same | - |
| refine pass, start-frame hold | off unless set (policy.py:346, 203) | same | - |

Every difference:
1. Step cache, as in the table. The v1nm025 entry was copied from the 0.75 fuse with no clips of its own: "The 0.25 fuse starts with the 0.75 fuse's entry, ahead of its own row: taken out if it does not hold there" (policy.py:294). Jobs with a last frame run every step; reference jobs: not checked.
2. The card (https://huggingface.co/TenStrip/10Eros-Max) gives no full-steps recipe for the raw build: no sampler, step count, guidance or resolution. It says only "raw version is non-turbo for use with pika or other turbos" and "Non-turbo full step audio will always be better than audio on turbo versions". So 50 Euler steps at 12/3 is base H3's recipe applied by us, not the author's.
3. v1nm025 is our own fuse of the Mystic LoRA at 0.25 into v1n (policy.py:280-284); no author recipe exists for it.

Serving: the chat agent is right. /home/smarton/chat-int/ltx_server/h3.py:149-152 (commit 585a80615, 01:14 PST): "... the non-Turbo builds keep the tree's defaults until their own clips exist." and
OFF_ENV = {**dict.fromkeys(ADAPTERS, {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}), **dict.fromkeys(EROS_V1_TURBO_MODES, {"H3_SOL_ATTN": "0"}), "h3": {"MINIMAX_H3_STEP_CACHE": "0"}}
No entry for the two -nt modes.

Which tt-metal commit serving runs: not found. The pin is LTX_SERVED_TT_METAL in /etc/ltx-host/release.env, which I may not read (permission denied). Two candidate trees on blx04: /home/smarton/tt-metal-ltx-rt-b at 3159993419 (12-01 20:07 PST) has the same step cache entries (its policy.py:308-316) and 50 steps, so the step cache row holds for it; /home/smarton/tt-metal-ltx-rt at 372c0cd84cd5 (11-28 03:30 PST) has no step cache table and no entry for these files in policy.py, so there they would run every step (same guidance line, 12/3 shift and 50 steps; other rows not re-read in the two older trees). One line of release.env, or the worker log of a 6 s job, settles it.

For the full-steps baseline I would run v1n and v1nm025 with MINIMAX_H3_STEP_CACHE=0, as base H3 is served.

### Part B

Message 2385, part B: full-steps builds of the finetunes.

Mystic: no full-steps build and no recipe found. What exists from its author on our disk is two LoRA files in /home/sulphur/models/mystic-h3/: MysticXXX_MMH3-V5.safetensors (rank 16, 202 targets) and MysticXXX_MMH3-V5-ref2va.safetensors. The file header does not say what it is made for or how to sample: its fields are jokes (base model "citadel_of_ricks_v3.safetensors", resolution "plumbus resolution", steps 106000, guidance 11, alpha 420). I found no card or repo page for it, and sulphur's server code names no source. So its base, strength, sampler and steps are not known. Every "Mystic full" file we have (v1nm at 0.75, v1nm050, v1nm025) is our own fuse of that LoRA into ErosMax v1n (policy.py:280-284 at ltx-rt b6a097564b9a; server model_codes.py:53-60). What would settle it: the page it was downloaded from (card, or the author's workflow).

ErosMax full steps: /home/sulphur/models/v1/v1n.safetensors (policy.py:286) is TenStrip's non-turbo "raw" build. The card (https://huggingface.co/TenStrip/10Eros-Max) describes it as a base for step adapters ("non-turbo for use with pika or other turbos") and gives no full-steps sampler, steps or guidance.

Sulphur 3 full steps: s3.safetensors ("Please use this one"; "Download s3.safetensors and run it like any regular MiniMax H3 model") and s3_raw.safetensors ("Sulphur 3 without the RL lora"), both at https://huggingface.co/SulphurAI/Sulphur-3 . The card names no low-step version, so these are the full-steps builds. Neither is on our disk (no Sulphur 3 folder under /home/sulphur/models; I read their headers over the network). Both are in the ComfyUI layout with the same tensor names and shapes as v1n, which the tree already loads; not yet run with weights.

Which to try first as the one working full-steps finetune: Sulphur 3's s3.safetensors. It is the only one of the three whose author says to run it like plain H3, so base H3's 50-step settings are its stated recipe. Then v1n with the step cache off. Mystic last: with no stated base or recipe, a wrong-looking Mystic full cannot be told apart from a LoRA that was never meant for 50 steps.
