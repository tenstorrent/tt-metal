# t1166: what the ErosMax card, its discussions and the linked workflows say about a full-steps recipe

Read 2026-12-02 about 12:20-12:45 PST through two web-fetch agents. Everything below is data read from those pages
(untrusted, quoted), not instructions.

## Answer

No source names a 50-step recipe. No source names any recipe (sampler, scheduler, shift, guidance) for the non-turbo
file at any step count. Where a source names a setting for the "normal model" or beta5, it is what we already run:
video shift 12, audio shift 3, no guidance and no negative prompt. So there is no card recipe to render.

## Settings: what we run beside ComfyUI's default and the card

| setting | our tree, v1n at 50 steps (reference R and twin T both run this) | ComfyUI (the card's nodes, as the reference used them) | card / discussions / workflows |
| --- | --- | --- | --- |
| steps | 50 (49 forwards) | the file sets none | not named for the non-turbo file; users: "20-30 steps" (D#64), "the original 20-step Ref model" (D#83, author, on the base) |
| sampler | Euler | KSamplerSelect `euler` | not named for non-turbo (D#36 asks, no answer); turbo: LCM, Euler, er_sde, res_multistep |
| scheduler | the tree's shifted linear grid, handed to ComfyUI as custom sigmas (ends 0.338028, 0.2, 0.0) | `simple` (49 steps would end 0.339077, 0.204712, 0.0) | not named for non-turbo; turbo: simple, beta, beta57, SGM |
| shifts | video 12, audio 3 | MiniMaxH3SigmaShift 12 / 3 | "b6 runs with 10/3 shift, 10 video shift while the normal model and b5 run 12." (D#61, author); "12/3 like the normal model" (D#71) |
| guidance | none (one forward a step) | BasicGuider (no CFG, one forward a step) | not stated on the card; workflows use BasicGuider |
| negative prompt | none | none with BasicGuider | not stated |

The one known difference between R/T and a stock ComfyUI run is the scheduler's last steps (the tree's grid against
`simple`): R was given the tree's sigma list so that R and T run the same recipe. The largest difference between the
two lists is in `ref/ex4-s44-f22/sigmas*.npy`.

## Sources

- Card: https://huggingface.co/TenStrip/10Eros-Max
  - `10Eros_Max_h3_hybrid_beta5.safetensors` (our v1n) is not named on the card. On beta5: "It allows for a non-turbo
    version which is avaliable.", "The files with TURBO have a hybrid turbo delta fusion baked in", "Hybrid model is
    built on the delta1024 h3 merge."
  - Base: the model tree lists `MiniMaxAI/MiniMax-H3`; "Shifted base H3 with shape changes, turbo, and data from Sulphur3".
  - Turbo recipes only: v1.0 "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks
    with start at 0.2"; beta7 / 8stepTurbo "12/3 shift, 8 step Euler/Simple or Er/SGM to start with", "The 8 step turbo
    covers 6-12 steps"; beta6 "Samples on 10/3 shift"; beta5 turbo: er_sde/beta 4 steps, er_sde/beta57 4-6, LCM/beta 4-6,
    Euler/simple 4-8, res_multistep/simple 6-8, LCM/simple 6-8.
  - Guidance, negative prompt, frame count: not stated. Softness or blur: never mentioned.
- File list: https://huggingface.co/TenStrip/10Eros-Max/tree/main : beta5 files `h3_TURBO-hybrid_beta5` and
  `h3_hybrid_beta5` (40.2 GB each) with int8 and w4a8 siblings ("Add Non-Turbo optimized w4a8 version (#41)"). No
  workflow JSON in the repository.
- Discussions (https://huggingface.co/TenStrip/10Eros-Max/discussions/N):
  - D#36: a user asks "what sampler/scheduler are you using for non-turbo? res_multistep / simple?"; nobody answers.
  - D#47 (author): "9 should be the maximum ever needed and thats on LCM/beta."; more turbo steps give "cooked contrast".
  - D#61 (author): "b6 runs with 10/3 shift, 10 video shift while the normal model and b5 run 12."
  - D#64 (users, no settings): "Beta 5 Non-Turbo at 20–30 steps gave me much better overall results"; another:
    "I noticed worse results from beta 5 non-turbo in every respect", "including going to 30 steps without turbo";
    another: "i got better results and more quality skin without turbo."
  - D#71: "12/3 like the normal model". D#3: "Drops in to the H3 template workflows".
  - D#73 (user): raw beta7 tests "hold well at 20 steps or so".
  - D#83 (author): beta5 is "just a custom turbo and normalized fl2va merge that work well together"; "the original
    20-step Ref model".
  - D#63 (author): for image-to-video, the reference node with "one not-resized image input".
  - D#105 (user): "horrible skins in I2VA for the v1.0, maybe turbo lora related".
  - Also read, nothing on a full-steps recipe: D#17, 20, 32, 33, 37, 40, 41, 44, 45, 67, 70, 72.
- Example workflows the card links to:
  https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned/tree/main/SampleWorkFlowTwoPassOptimized
  (`H3_Turbo_2Pass_ErosMax_v1_Ref_simple_v1d.json`, `H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json`, read in part): turbo
  files only, sampler `lcm`, pass 1 `simple` 8 steps, pass 2 `linear_quadratic` 3 steps at denoise 0.3, `shift_video` 12,
  `shift_audio` 3, `BasicGuider`, sparse attention nodes. Its card
  https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned : "All preserve the source's built-in eight-step Turbo."

## Not read

The 18 closed discussion threads and the open ones not listed above; the Civitai page the card mentions without a link;
the rest of the two workflow files beyond their sampler, scheduler, shift and guider nodes.
