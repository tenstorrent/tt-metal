# Ming-Image CPU reference

`ming_cpu_reference.py` runs the public Ming-Image code (github.com/inclusionAI/Ming-Image) on CPU in bf16 and saves
the inputs/outputs of the MLLM, connector, proj_directvlm, one DiT forward and the scheduler schedule, with a
`manifest.json`, for module-level comparisons. Run it (no device needed; ~60 GB RAM) with the pinned reference venv
(torch 2.4.0+cpu, transformers 4.57.1, diffusers 0.36.0):

```
<run root>/ref_venv/bin/python ming_cpu_reference.py --code <run root>/Ming-Image \
    --weights <run root>/weights/Ming-Image-0.2-Design --spec <run root>/spec/spec.yaml \
    --out <run root>/reference/cpu [--dit-size 512] [--time-prod-block]
```

`ming_pipeline_reference.py` runs the whole text-to-image generation through the reference's own `infer.py` functions
(`load_model_and_processor`, `run_generation`) on CPU and saves, per prompt, the image (RGBA as `infer.py` saves it,
plus an RGB copy), the initial noise, the schedule, the final latent and wall times (~195 s per DiT forward at 2048):

```
<run root>/ref_venv/bin/python ming_pipeline_reference.py --code <run root>/Ming-Image \
    --weights <run root>/weights/Ming-Image-0.2-Design --spec <run root>/spec/spec.yaml \
    --prompts 0 --size 2048 --steps 12 --cfg 1.0 --out <out dir>
```

`ming_clip_score.py` scores images against the spec prompts with `tests/dataset_eval/clip_encoder.py` (open_clip
ViT-B/32 "openai", the scorer of the pipeline test); run it from a tt-metal python_env with the repo root on PYTHONPATH.
