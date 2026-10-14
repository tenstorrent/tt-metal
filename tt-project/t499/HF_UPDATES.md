# t499: HF artifacts the LTX code loads (partial; stopped by user #318, 2026-10-14)

Sulphur owns HF tracking, revision choice and deploys from now on (user #318). Read from code only
(origin/ltx-rt f6547442b30, ttp/t48-ltx25-integrated a9898c4c850, fasth3-opt). No HF API lookups
were made, so "latest" is unknown for every row except the LTX-2.5 text encoder.

| artifact | HF repo : file | rev we use | latest known | ltx-rt code change? |
|---|---|---|---|---|
| LTX-2.3 distilled DiT + conv VAE + audio VAE (monolith) | Lightricks/LTX-2.3 : ltx-2.3-22b-distilled-1.1.safetensors | unpinned (refs/main or ~/.cache/ltx-checkpoints/); sulphur's hub has snapshot 76730e634e70 | not checked | not known |
| LTX-2.3 dev (two-stage) | Lightricks/LTX-2.3 : ltx-2.3-22b-dev.safetensors | unpinned/main | not checked | not known |
| LTX-2.3 distilled LoRA | Lightricks/LTX-2.3 : ltx-2.3-22b-distilled-lora-384-1.1.safetensors | unpinned/main | not checked | not known |
| LTX-2.3 spatial upsampler | Lightricks/LTX-2.3 : ltx-2.3-spatial-upscaler-x2-1.1.safetensors (LTX_UPSAMPLER_HF_REF) | unpinned/main | not checked | not known |
| LTX-2.3 text encoder | google/gemma-3-12b-it-qat-q4_0-unquantized (GEMMA_PATH overrides) | unpinned/main | not checked | not known |
| LTX-2.5 text encoder (Gemma-4 + proj) | Lightricks/LTX-2.5 : text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors | 28dac7acdc1f (MLPerf mirror, refs/main default; stale file) | Aug-17 file at rev 1b92891ced+, sha256 ef7243612fda... | none: path override LTX25_TEXT_ENCODER_PATH; quality A/B in #498 |
| LTX-2.5 distilled DiT | Lightricks/LTX-2.5 : diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors | 28dac7acdc1f | not checked | not known |
| LTX-2.5 conv VAE | Lightricks/LTX-2.5 : vae/ltx-2.5-video-vae-conv-bf16.safetensors | 28dac7acdc1f if present, else falls back to the 2.3 monolith's VAE | not checked | no (gated; blx01 login reads it) |
| LTX-2.5 DiffVAE (opt-in LTX25_DIFFVAE=1) | Lightricks/LTX-2.5 : vae/ltx-2.5-video-vae-bf16.safetensors | 28dac7acdc1f | not checked | not known |
| LTX-2.5 audio VAE | Lightricks/LTX-2.5 : vae/ltx-2.5-audio-vae-bf16.safetensors | 28dac7acdc1f | not checked | not known |
| LTX-2.5 spatial upsampler | Lightricks/LTX-2.5 : latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors | 28dac7acdc1f | not checked | not known |
| FastH3 / MiniMax-H3 (transformer/, transformer_ref/ for ref2va, VAE, audio VAE) | local dir MINIMAX_H3_MODEL_PATH; no repo id or rev in code | not pinned in code | not checked | not known |

Not found in LTX code: a temporal upsampler, LTX IC-LoRA files, and the lightx2v Ref2VA 4-step adapter
(lightx2v filenames in ltx-rt belong to the Wan pipelines). LTX-2.5 root order: LTX25_ROOT, then
~/.cache/ltx-checkpoints/ltx-2.5, then /mnt/MLPerf/huggingface/hub/models--Lightricks--LTX-2.5 refs/main
(models/tt_dit/utils/ltx.py). run_ltx25_pipeline.sh / run_ltx25_diffvae.sh hard-code snapshot 28dac7ac.
