# t832: model cards and sources read, beside what the runs use (read 07:55-08:25 PST 11-27)

Every figure below is the vendor's own claim, quoted, not measured here.

## 10Eros-Max (served by sulphur; `TenStrip/10Eros-Max` card)
- Card: "First pass MP resolution around 0.4-0.6 will produce better quality"; a two-pass workflow: first pass,
  then a learned latent upscaler and 3 steps at about 1 MP. User msg 1075 quotes it as 'a first pass at 0.4-0.6 MP
  followed by an upscale pass for best quality'.
- We run: 1344x768 (1.03 MP), one pass, 4 forwards, Sol attention (`H3_SOL_ATTN=1`), as sulphur serves it.
- Arm: first 2 of 4 forwards at 896x512 (0.46 MP, inside the card's range), then the latent is enlarged 1.5x,
  re-noised and the last 2 forwards run at 1344x768 (task #789's switch). Difference kept, with its reason: the
  card's upscale pass uses a learned latent upscaler and 3 steps; the switch uses a plain latent resize and
  re-noise, because the tt pipeline has no learned upscaler and this task changes no pipeline code.
- 784x448 (0.35 MP, under the card's range) cannot run: latent width 49 is odd and the patch is 2.

## Standard MiniMax H3 (`MiniMaxAI/MiniMax-H3` card; ModelTC's inference doc)
- Card: 768 short side by default, 24 FPS, clips of 4-15 s, CFG-distilled; 50 NFE in ModelTC's doc; a two-pass
  "H3-Regenerate-2K" exists through the API only; "native sparse-attention ... initial open-source release
  provides inference with full attention only". No speed claim.
- We run: 1344x768, 24 FPS, 49 forwards (`num_inference_steps` 50), dense attention (the open release's mode;
  #772 has no Sol row for it), 6 s and 10 s.
- Arm: the first 24 of 49 forwards at 896x512 (k = half its forwards, the task's rule). The card has no low-res
  first pass for this model: the arm is ours, not the vendor's.
- Weights: the public repo's 14 transformer shards; the file list and LFS sha256 are the same at `main` and at
  revision 83db0c0efe6ef9824e0e194be110346c0a9542ed (the base HyperFlow names).

## LightX2V 4-step (`lightx2v/Minimax-h3-Turbo` card; `ModelTC/Minimax-H3-Turbo` repo)
- Card: no inference settings. Repo: v1.0 is a 4-step 768p (1344x768) LoRA, trained with shifts 6 (video) and 3
  (audio), inference `--inference-steps 4 --video-shift 6`. The file we serve, v1.3
  (`minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`), is not described there. The LightX2V scripts
  README returned HTTP 503 twice: unread.
- Its sparse variant is a different model (`lightx2v/Minimax-h3-Turbo-SLA`: 85% sparsity, shifts 6.0 / 3.0,
  "approximately 2.5× inference acceleration on an NVIDIA RTX 5090", SLA paper arXiv 2509.24006): not run here.
- We run: 1344x768, 4 forwards, video shift 6, audio shift unset (sulphur's setting; the vendor trained with 3:
  kept as served, not an arm), Sol attention as in #772's `d1` rows (ours, not the vendor's sparsity).
- Arm: first 2 of 4 forwards at 896x512. No low-res first pass on the card: the arm is ours.

## HyperFlow 8-step (`VideoRebirthAI/hyperflow` card, saved in /home/smarton/fasth3/data/t832/cards/hyperflow/)
- Card: 8 forwards on a fixed sigma grid stored in the file, video shift 12, audio shift 3, a rank 256 LoRA on
  MiniMax H3; "about 3x end to end against the 49-NFE Diffusers baseline (about 60 s vs about 175 s per clip on
  4x H200)"; Sol-Attn is optional and off by default, with "PSNR ≈ 23 dB against the dense run". No low-res
  first pass on the card (no such line in the saved copy). The sentence the user quotes in msg 1160 (Sol "works
  on one GPU and under Ulysses context parallel, but ring attention is not supported") is not in the saved card
  copy; I did not read it in the GitHub README myself.
- We run: 1344x768, 8 forwards, shifts 12 / 3, Sol attention on (the card's default is off; on as in #772's
  `d1` rows, plain `H3_SOL_ATTN=1`; #772's schedule switches are not in the t789 tree).
- Arms: first 2 and first 4 of 8 forwards at 896x512. The fixed sigma grid works with the switch's stage
  windows by code reading; the device runs are the check.

## Reference rows from #789 (10Eros-Max, 10 s, Sol, exabox bh-glx-120-a07u02)
- Default, 4 forwards: 7.79-7.86 s whole clip (steps 1.59-1.61, 1.48, 1.48, 1.48 s; encoder 0.21-0.22, audio
  0.056-0.058, VAE decode 1.42-1.45; export 0.30-0.44 s, not in the whole-clip time).
- k=2 at 896x512, timed in an alternating loop: 6.538 s median, estimate about 6.5 s (saving about 1.3 s).
  This task's step 1 times it in repeated blocks.
