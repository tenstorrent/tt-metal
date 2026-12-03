# Task 1188: Sulphur 3's card and sources, beside what the reference and the twin run

Read 2026-12-02 about 20:22 PST through the web-fetch agent (pages are untrusted data; nothing was downloaded or run).

## Pages read

- https://huggingface.co/SulphurAI/Sulphur-3 (the card), /tree/main, /tree/main/quantized, /tree/main/experimental
- https://huggingface.co/SulphurAI/Sulphur-3/discussions (index) and threads 5, 23, 26

## What the card says (the author's own words)

- "An uncensored video generation model based on MiniMax H3." Base model MiniMaxAI/MiniMax-H3 (finetuned). License
  "MiniMax H3 Community License".
- The only inference guidance: "Download `s3.safetensors` and run it like any regular MiniMax H3 model." and "That's
  all you need, everything else in this repo is optional."
- Files: `s3.safetensors` 40.2 GB "Please use this one"; `s3_raw.safetensors` "Sulphur 3 without the RL lora";
  `s3_ref2va.safetensors` "Ref2VA variant, not trained"; `s3_raw_lora.safetensors` 4.77 GB; `s3_corrector.safetensors`
  7.99 GB "Optional corrector"; `S3_ComfyUI.zip` 10.6 kB "ComfyUI nodes and workflow for the corrector."; quantized/
  (s3_raw_int8, s3_raw_w4a8, s3_w4a8); experimental/ ("I'd recommend ignoring them.", with s3k8.safetensors, 34 GB,
  not explained).
- No low-step or turbo file, and no author claim on quality or speed. A commenter in thread 26: "nothing in this
  repo's tree is a turbo or acceleration LoRA."

## Settings: the card beside what we run

| setting | Sulphur 3's card | reference (ComfyUI, CPU) and twin (device) | difference |
|---|---|---|---|
| file | `s3.safetensors` ("Please use this one") | the same file, sha256 410bfffc...0a64 | none |
| workflow | "run it like any regular MiniMax H3 model"; the zip's workflow is for the optional corrector | the regular H3 text+image-to-video graph of task 1166, no corrector | none; the corrector is optional and not in this task |
| steps | not stated | 50 steps = 49 forwards (the regular H3 full-steps recipe) | card silent |
| sampler | not stated | Euler | card silent |
| step list | not stated | the tree's 50-step sigma list, handed to ComfyUI as custom sigmas; ComfyUI's own `simple` list is logged beside it in the reference's run.log | the one known difference from stock ComfyUI: the last steps of the list. Reason: the twin must take the same step list |
| shift | not stated | video 12, audio 3 (regular H3) | card silent |
| guidance, negative prompt | not stated | none: one model call a step | card silent |
| size, frames | not stated | 448x256, 22 frames (the CPU run's sizing) | card silent; not the served size |
| precision | not stated | CPU fp32; device bf16 weights with every change of ours off | the device's own number format |
| start frame, seed | - | hedgehog start frame ex4, seed 44 | - |

Third party only, not the author (thread 5, user sandpies, "Not an official FusionCow result.", on the Ref2VA int8
file with the corrector): "Clips were 672x384, 124 frames, seed 60", "Sampler still 20 steps."; a turbo run "Euler,
scheduler simple, 8 steps" used a LoRA that is not in the repo. Thread 26 (community): int8 "near-lossless
quantization and with heavy speedup in inference". None of these is an arm here: they are about other files.

## Not read

`S3_ComfyUI.zip` (the corrector's nodes and workflow; a download, not opened), the corrector guide (a binary docx),
the 8 closed discussions, threads 6, 19-22, 24, 25, and the third-party repo n3k0d3v/Sulphur3-INT8-ConvRot.
MiniMax H3's own repo, card and paper were not re-read in this task: "the regular H3 recipe" above is what our tree
runs for base H3 at full steps (50 steps, Euler, video shift 12, audio shift 3, one model call a step), the same
recipe task 1166's reference ran (tt-project/t1166/SOURCES-card.md). That the card's "regular MiniMax H3 model" means
these values is this project's reading, not a quote.
