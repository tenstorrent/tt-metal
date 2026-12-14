# Non-model changes (outside models/demos/deepseek_v41_flash_d_p and ttnn/ttnn/bringup/ds41)

| Task | Files | What | Why | Upstream PR |
|---|---|---|---|---|
| MG.1 | ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_compute.cpp, ttnn/ttnn/bringup/sdpa/device/kernels/compute/sparse_sdpa_fused_dequant.hpp, ttnn/ttnn/bringup/sdpa/CHANGELOG.md | bare `SrcA` / `SrcB` UNPACR operands -> `p_srcs::SrcA` / `p_srcs::SrcB` (same values) | main #65815 (6d5c6dca6d6) made LLK `Srcs` scoped constants; the legacy flat fork's kernels no longer JIT-compile (task legacy_fork_edits) | none (bring-up fork) |
