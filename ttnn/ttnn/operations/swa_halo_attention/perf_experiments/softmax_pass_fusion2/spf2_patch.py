"""pytest plugin (-p ...softmax_pass_fusion2.spf2_patch): points the golden suite's `ttnn.operations.swa_halo_attention`
entry points at the op COPY in ./op before the suite imports them (variant via SWA_SPF)."""
import ttnn.operations.swa_halo_attention as _real
from ttnn.operations.swa_halo_attention.perf_experiments.softmax_pass_fusion2 import op as _copy

for _n in (
    "swa_halo_attention",
    "default_compute_kernel_config",
    "validate",
    "SUPPORTED",
    "EXCLUSIONS",
    "INPUT_TAGGERS",
):
    setattr(_real, _n, getattr(_copy, _n))
print("SPF_PATCH: golden suite uses the softmax_pass_fusion2 op copy")
