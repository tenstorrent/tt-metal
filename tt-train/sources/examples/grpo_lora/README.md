# LoRA GRPO on a Blackhole Galaxy

- `native.py`: GRPO loss and backward pass on a DP4 x TP4 mesh.
- `adapters.py`: LoRA adapters, optimizer, export and restore.
- `trajectory.py`: packs scored answers into training batches.
- `sampler/`: LM head and token sampler for a 1x2 mesh, with its kernels.

The training loop and inference workers that drive these modules live in tt-d-gen.
