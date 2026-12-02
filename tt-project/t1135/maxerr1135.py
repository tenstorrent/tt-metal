#!/usr/bin/env python
"""t1135: where does one layer's "largest error in bf16 steps" of our rounding come from?

  python -I maxerr1135.py <adapter.safetensors> <base transformer dir> <ours dump dir> <key> [<key> ...]

For each key (hyperflow naming, e.g. transformer_blocks.45.ff.net.0.proj.weight) it prints the entries whose error
exceeds one bf16 step of the exact value, and for the worst one the base weight, the adapter's change, the exact sum
(float64), the loader's fp32 sum, the weight our loader made and the steps at the exact value and at our weight.
Reads only; one layer at a time.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

adapter_path, base_dir, dump_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
torch.set_num_threads(2)
weight_map = json.loads((base_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]


def step_of(values):
    _, exponent = torch.frexp(values.abs().float())
    return torch.pow(2.0, (exponent - 8).double())


with safe_open(adapter_path, framework="pt", device="cpu") as adapter:
    alpha = float(adapter.metadata()["lora_alpha"])
    for key in sys.argv[4:]:
        module = "transformer." + key[: -len(".weight")]
        a, b = adapter.get_tensor(module + ".lora_A.weight"), adapter.get_tensor(module + ".lora_B.weight")
        scale = alpha / a.shape[0]
        with safe_open(str(base_dir / weight_map[key]), framework="pt", device="cpu") as handle:
            base = handle.get_tensor(key)
        ours = torch.load(dump_dir / f"{key}.pt")
        delta = (b.double() @ a.double()) * scale
        exact = base.double() + delta
        fp32 = base.float() + scale * (b.float() @ a.float())
        err = ours.double() - exact
        in_exact_steps = err.abs() / step_of(exact)
        in_own_steps = err.abs() / step_of(ours.double())
        over = in_exact_steps > 1
        i = int(in_exact_steps.argmax())
        r, c = divmod(i, base.shape[1])
        row = {
            "key": key, "shape": list(base.shape), "base_dtype": str(base.dtype), "scale": scale,
            "entries_over_one_exact_step": int(over.sum()),
            "largest_in_exact_steps": float(in_exact_steps.max()),
            "largest_in_steps_of_our_weight": float(in_own_steps.max()),
            "entries_over_one_step_of_our_weight": int((in_own_steps > 1).sum()),
            "largest_abs_error": float(err.abs().max()),
            "largest_abs_error_among_over": float(err.abs()[over].max()) if bool(over.any()) else 0.0,
            "rms_weight": float(base.double().pow(2).mean().sqrt()),
            "rms_error": float(err.pow(2).mean().sqrt()),
            "worst": {
                "at": [r, c], "base": float(base[r, c]), "delta": float(delta[r, c]), "exact": float(exact[r, c]),
                "loader_fp32_sum": float(fp32[r, c]), "ours": float(ours[r, c]),
                "step_at_exact": float(step_of(exact)[r, c]), "step_at_ours": float(step_of(ours.double())[r, c]),
                "error": float(err[r, c]),
            },
            "over_same_sign_as_exact": int((torch.sign(ours.double()[over]) == torch.sign(exact[over])).sum()),
            "over_exact_abs_median": float(exact[over].abs().median()) if bool(over.any()) else 0.0,
            "over_exact_abs_max": float(exact[over].abs().max()) if bool(over.any()) else 0.0,
        }
        print(json.dumps(row), flush=True)
