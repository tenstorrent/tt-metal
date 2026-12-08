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
