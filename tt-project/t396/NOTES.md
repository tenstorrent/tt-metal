# t396: Turbo adapter settings vs LightX2V reference (seed-4 double fox)

## Settings diff (ours at 931b486dce vs LightX2V reference)
| Setting | Ours (t394 seed 4, job 650) | Reference | Source | Match |
|---|---|---|---|---|
| Steps | 4 forwards (num_inference_steps 5) | infer_steps 4 | LightX2V configs/minimax_h3/dmd/minimax_h3_bf16_4step.json (ref/) | yes |
| Video/audio shift | 6 / 3 at 768p (1344x768) | video_flow_shift 6, audio_flow_shift 3, size [768,1344] | same json; LightX2V README Aug 11 entry; comfyui-wiki v1.2 page | yes |
| 1080p shift | n/a | none: Turbo adapters are 768p only; base config is 544p 12/3 | HF lightx2v/Minimax-h3-Turbo file list, minimax_h3.json | n/a |
| Sigma grid / timesteps | linspace(1,0,N+1) shifted; t = 1 - sigma | same `_make_schedule` | ref/lightx2v_scheduler.py | yes |
| CFG | off | enable_cfg false | json | yes |
| Step update | x + (s - s_next) v, latents bf16 on device | training_euler, fp32 | json h3_step_update; ref/lightx2v_scheduler.py | same math, lower precision |
| Adapter file | **v1.2** (alpha 8 in metadata) | **v1.0** (strength 1.0, alpha 128) | json lora_configs | **no** |
| LoRA scale | alpha/rank = 8/128 = 0.0625 (file metadata; v1.2 ComfyUI file says training_scale 0.0625) | 128/128 = 1.0 for v1.0 | json; file metadata | matches each file's own alpha |
| LoRA apply | fused into bf16 weights on device | lora_dynamic_apply true (unmerged, per forward) | json; ref/lora.py, ref/model.py | **no** |

## Why the merge matters for v1.2
Host check on blx01 (no device): the v1.2 delta is ~1e-4 of the weight rms, below bf16 resolution, so
84-99% of it is lost when added into bf16 weights (block0 to_q 97.7%, block25 to_v 98.4%, block49 to_out.0 84%,
ff.net.2 99%). v1.0/v1.1 deltas are ~30x larger (to_q rms 1.6e-4/1.8e-4 vs 6e-6). A fp32 host merge would not
help: the merged weight is stored in bf16 either way. Only the unmerged (runtime) path keeps a v1.2-sized delta,
and our runtime LoRA mode supports replicated outputs only (not the TP-sharded H3 linears).
LightX2V hazard (not ours): its merge loader ignores file metadata and takes alpha from lora_configs (128),
so v1.2 under its sample config would run at 16x the training scale.

## The run
One job: seed 4, t2va, 768p 5 s, 4x8, build t288/b (931b486dce), CALIBRATED_FOX_PROMPT, v1.0 adapter
(md5 8055a4c29702456f2bd82e0a12626861, metadata alpha 128 -> scale 1.0), shift 6/3, 4 steps. Spec specs/blx01/s4.txt,
driver chain396.sh (detached on g15blx02), log chain.log, done marker `T396_CHAIN_DONE`.
Next: when chain.log has T396_CHAIN_DONE, build stills/sheet_s4_v10.jpg (2x2 of 1.5/2.5/3.5/4.5 s) and compare
with t394/stills/sheet_s4.jpg (v1.2, double fox) and t395/stills/sheet_s4_base.jpg (base, one fox).
Delete /var/tmp/fasth3/t396 and the v1.0 adapter on blx01 when done (v1.0 is 1.4 GB).
ref/ holds copies of the LightX2V sources and configs (the .py files were reformatted by the repo's black hook).

## Result (2026-10-10 23:55 PDT)
blx01 job 654, completed exit 0, PASSED, no drops (log: logs/run_t2va_s4_v10.log, which shows the v1.0 file bound with 208 targets, strength 1, shift 6/3).
Process wall 207 s (900 MHz clamp, relative only). mp4/t2va_s4_v10.mp4, sheet stills/sheet_s4_v10.jpg (1.5/2.5/3.5/4.5 s),
and stills/scan_s4_v10.jpg (20 frames, every 0.25 s).
Verdict: with v1.0 there is one fox in every sampled frame. With v1.2 (t394/stills/sheet_s4.jpg) there were two overlapping foxes. The scene changes a lot
(front-on walk past backlit brush instead of side-on on open snow); that is expected from a different adapter and is not a defect.
Small orange puffs (lit breath or snow spray) show near the fox in some frames; they look plausible, not like a ghost.
Limit: one seed. Seed 0 also had a ghost fox with v1.2 and was not rerun here.
Cleanup: /var/tmp/fasth3/t396 and the v1.0 adapter (plus its HF .cache metadata) deleted on blx01; v1.2 kept.
