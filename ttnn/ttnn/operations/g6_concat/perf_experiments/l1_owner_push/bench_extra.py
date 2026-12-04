# Domain-sweep bench of l1_owner_push for shapes outside the suite (the campaign bench only runs
# feature_spec cases). One case per process: EXTRA_CASE=<id> EXTRA_IMPL=base|push.
# base = the real op (ttnn.operations.g6_concat, pull path); push = the variant copy in ./push.
# 12 launches (synchronized), launch 1 checked bit-exact against torch.cat; read launches 2..12.
# Run: scripts/run_safe_pytest.sh --profile --no-py-zones <this file> --import-mode=prepend
import importlib.util
import os
import sys
from pathlib import Path

import pytest
import ttnn

BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# id: (shapes, dim, dtype, layout, output placement); every input in L1.
CASES = {
    # 16 one-page inputs: every page sits in bank 0, so push runs on ONE core (pull: 16 cores).
    "k16_1page": ([[1, 1, 32, 32]] * 16, -1, BF16, TILE, "dram"),
    # 8 inputs of 64 pages: banks 0..63 own 8 pages each (pull: 110 cores, 4-5 pages each).
    "k8_64pages": ([[1, 1, 32, 2048]] * 8, -1, BF16, TILE, "l1"),
    # fp32 4 KiB pages, L1 in -> DRAM out (DRAM-write side), 1536 pages.
    "fp32_big_dram": ([[1, 8, 512, 256], [1, 8, 512, 128]], -1, FP32, TILE, "dram"),
    # ROW_MAJOR outer join, 128 sticks of 5120 B, L1 -> L1.
    "rm_128sticks": ([[1, 64, 2560], [1, 64, 2560]], 1, BF16, RM, "l1"),
}

LAUNCHES = 12


def _load_variant():
    folder = Path(__file__).resolve().parent / "push" / "g6_concat"
    name = "l1_owner_push_variant_g6_concat"
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.use_module_device
def test_extra(device):
    import torch

    case_id = os.environ["EXTRA_CASE"]
    impl = os.environ.get("EXTRA_IMPL", "push")
    shapes, dim, dtype, layout, out_place = CASES[case_id]
    if impl == "push":
        op = _load_variant().g6_concat
    elif impl == "base":
        from ttnn.operations.g6_concat import g6_concat as op
    else:

        def op(tensors, dim, memory_config=None):
            return ttnn.concat(tensors, dim=dim, memory_config=memory_config)

    torch.manual_seed(0)
    inputs, host = [], []
    for shape in shapes:
        tt = ttnn.from_torch(
            torch.randn(shape), dtype=dtype, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        inputs.append(tt)
        host.append(ttnn.to_torch(tt))
    out_cfg = ttnn.L1_MEMORY_CONFIG if out_place == "l1" else ttnn.DRAM_MEMORY_CONFIG
    expected = torch.cat(host, dim=dim)
    first = op(inputs, dim, memory_config=out_cfg)
    ttnn.synchronize_device(device)
    got = ttnn.to_torch(first)
    iv = torch.int32 if got.dtype == torch.float32 else torch.int16
    assert torch.equal(got.view(iv), expected.view(iv))
    ttnn.deallocate(first)
    for _ in range(LAUNCHES - 1):
        out = op(inputs, dim, memory_config=out_cfg)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
    print(f"\nBENCH_OK case={case_id} impl={impl}", flush=True)
