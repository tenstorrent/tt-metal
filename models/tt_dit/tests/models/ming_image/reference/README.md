# Ming-Image CPU reference

The module and pipeline tests compare against tensors and images from the public Ming-Image code
(github.com/inclusionAI/Ming-Image) run on the CPU. These scripts make them; they need no device, the Ming-Image
checkout (`--code`, or MING_CODE) and the checkpoint (`--weights`, or MING_WEIGHTS), and run in a venv with the
reference's pinned packages (torch 2.4.0+cpu, transformers 4.57.1, diffusers 0.36.0). Point the tests at the output
root with `MING_REFERENCE=<root>`.

| Script | Output (`<root>/...`) | Used by |
| --- | --- | --- |
| `ming_cpu_reference.py --spec <spec.yaml> --out <root>/cpu` | token ids, MLLM, connector, proj_directvlm, a 512x512 DiT forward, schedules (bf16; ~60 GB RAM) | MLLM, connector, DiT, pipeline tests |
| `ming_dit_reference.py --cond <root>/cpu --out <root>/cpu-dit2048` | DiT block inputs and outputs at 2048x2048, steps 0 and 6 | DiT test |
| `ming_dit_reference.py --fp32 --cond <root>/cpu --out <root>/cpu-dit-fp32` | the same DiT forwards in fp32 (the bf16 floor) | DiT test |
| `ming_vae_reference.py --out <root>/cpu-vae` | VAE decodes of an encoded image and a unit-normal latent (fp32) | VAE test |
| `ming_pipeline_reference.py --spec <spec.yaml> --prompts 0,1 --out <root>/cpu-pipeline2048` | whole 2048x2048 generations through the reference's `infer.py` (~195 s per DiT forward) | pipeline test (PSNR) |
