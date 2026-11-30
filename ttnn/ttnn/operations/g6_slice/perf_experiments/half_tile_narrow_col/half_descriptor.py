"""half_tile_narrow_col: wraps g6_slice_program_descriptor._create_lean_descriptor so a lean TILE page_copy plan
with a narrow last output tile column (cols_last_tile_col <= 16, 16/32-bit dtype) runs kernels/g6_slice_lean_half.cpp
with G6_HALF_MODE=<mode>. Every other plan is untouched. Variants (HALF_MODE env):
  rh_wh = 3 (read 2 faces, write 2 faces) | rh_ww = 1 | rw_wh = 2 | r3_w3 = 12 | r3_ww = 4 | rh_w3 = 9 | base0 = 0
"""
from pathlib import Path

import ttnn

KERNEL = Path(__file__).resolve().parent / "kernels" / "g6_slice_lean_half.cpp"
VARIANTS = {"base0": 0, "rh_ww": 1, "rw_wh": 2, "rh_wh": 3, "r3_ww": 4, "r3_w3": 12, "rh_w3": 9, "r3_wh": 6}
BLOCK = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def install(variant):
    import importlib

    mode = VARIANTS[variant]
    pd = importlib.import_module("ttnn.operations.g6_slice.g6_slice_program_descriptor")
    real = pd._create_lean_descriptor

    def patched(input_tensor, output_tensor, plan):
        desc, patch = real(input_tensor, output_tensor, plan)
        ok = (
            not plan["l1_own"]
            and not plan["sticks"]
            and plan["regime"] == "page_copy"
            and input_tensor.dtype not in BLOCK
            and plan["cols_last_tile_col"] <= 16
        )
        print(
            f"HALF_MODE variant={variant} applied={ok} lean={plan['lean']} cv={plan['cols_last_tile_col']}", flush=True
        )
        if ok:
            for k in desc.kernels:
                k.kernel_source = str(KERNEL)
                k.defines = list(k.defines) + [("G6_HALF_MODE", str(mode))]
        return desc, patch

    pd._create_lean_descriptor = patched


def install_graduate():
    """HALF_MODE=grad: the op's _create_lean_descriptor replaced by graduate/g6_slice_program_descriptor.py's (the
    exact code proposed for graduation, kernels from graduate/kernels/)."""
    import importlib, importlib.util

    pd = importlib.import_module("ttnn.operations.g6_slice.g6_slice_program_descriptor")
    spec = importlib.util.spec_from_file_location(
        "g6_grad_pd", Path(__file__).resolve().parent / "graduate" / "g6_slice_program_descriptor.py"
    )
    grad = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grad)
    print("HALF_MODE variant=grad installed", flush=True)
    pd._create_lean_descriptor = grad._create_lean_descriptor
