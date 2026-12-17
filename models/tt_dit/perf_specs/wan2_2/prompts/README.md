# Wan2.2 prompt sets

Prompt lists for multi-prompt configs (`input_spec.prompts`). Each entry is `{"id", "text", "vbench"?,
"text_targets"?}`: `text` is what the pipeline gets; `vbench` is the prompt's entry in VBench 0.1.5's
`VBench_full_info.json` (`prompt_en`, `dimension`, `auxiliary_info`), against which the VBench
prompt-suite dimensions score the clip; `text_targets` are the words the prompt asks to see written,
against which `quality.text.*` scores the clip (`models/tt_dit/perf/text_fidelity.py`).

- `vbench_suite5_short.json`: the first VBench prompt of each prompt-adherence dimension
  (object_class, multiple_objects, color, spatial_relationship, human_action), as written.
- `vbench_suite5_wan_extended.json`: the same five prompts as rewritten by Wan2.1's prompt extender
  (Qwen2.5-3B-Instruct, seed 42), from VBench's
  `prompts/augmented_prompts/Wan2.1-T2V-1.3B/all_dimension_aug_wanx_seed42.txt`, line for line with
  `prompts/all_dimension.txt`. VBench scores these clips against the short prompt, as for the short set.
- `text_suite6.json`: six prompts that each ask for two short pieces of text on a sign, shirt, board,
  mug or display, written for this suite in the style of TextVBench's medium prompts (a scene, the
  carriers, and the text in quotes). On TextVBench's own prompts Wan2.2 writes easy targets (one or two
  words) right in every config and garbles hard ones (sentences) in every config, so only medium
  prompts show what an optimization costs; these are pitched there.
