# Bit-exact domain sweep of the page_push variant (perf experiment l1_owner_push).
# Run: scripts/run_safe_pytest.sh --run-all <this file> --import-mode=prepend
import importlib.util
import sys
from pathlib import Path

import pytest
import ttnn

VARIANT_DIR = Path(__file__).resolve().parent / "push" / "g6_concat"


def _load_variant():
    name = "l1_owner_push_variant_g6_concat"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, VARIANT_DIR / "__init__.py", submodule_search_locations=[str(VARIANT_DIR)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


V = _load_variant()
PD = sys.modules["l1_owner_push_variant_g6_concat.g6_concat_program_descriptor"]

BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# id: (shapes, dim, dtype, layout, input placements, output placement, expected regime)
CASES = {
    "qw157": ([[1, 1, 1, 64], [1, 1, 1, 192]], -1, BF16, TILE, ["l1"] * 2, "dram", "page_push"),
    "qw158": ([[1, 1, 6, 64], [1, 1, 6, 192]], -1, BF16, TILE, ["l1"] * 2, "dram", "page_push"),
    "pan32": ([[1, 64, 128, 64], [1, 64, 128, 256]], 3, BF8, TILE, ["l1"] * 2, "l1", "page_push"),
    "bf16_w_k3_l1out": (
        [[1, 4, 128, 320], [1, 4, 128, 64], [1, 4, 128, 32]],
        -1,
        BF16,
        TILE,
        ["l1"] * 3,
        "l1",
        "page_push",
    ),
    "bf16_w_trim17_dram": ([[2, 3, 49, 64], [2, 3, 49, 96]], -1, BF16, TILE, ["l1"] * 2, "dram", "page_push"),
    "fp32_w_trim5_l1": ([[1, 2, 37, 96], [1, 2, 37, 32]], 3, FP32, TILE, ["l1"] * 2, "l1", "page_push"),
    "bf16_h_lastpartial": ([[1, 2, 64, 96], [1, 2, 40, 96]], -2, BF16, TILE, ["l1"] * 2, "l1", "page_push"),
    "fp32_outer_trim1": ([[2, 3, 33, 64], [2, 1, 33, 64]], 1, FP32, TILE, ["l1"] * 2, "dram", "page_push"),
    "bf8_outer_dim0": ([[2, 3, 64, 64], [1, 3, 64, 64], [3, 3, 64, 64]], 0, BF8, TILE, ["l1"] * 3, "l1", "page_push"),
    "rm_outer_qw159shape_l1": ([[1, 2, 2560], [1, 1, 2560]], 1, BF16, RM, ["l1"] * 2, "dram", "page_push"),
    "rm_h_fp32": ([[2, 7, 64], [2, 300, 64]], 1, FP32, RM, ["l1"] * 2, "l1", "page_push"),
    "one_page_each": ([[1, 1, 32, 32], [1, 1, 32, 32]], -1, BF16, TILE, ["l1"] * 2, "l1", "page_push"),
    "big_bf16_w": ([[1, 8, 512, 256], [1, 8, 512, 128]], -1, BF16, TILE, ["l1"] * 2, "dram", "page_push"),
    # mixed placement keeps the pull path
    "mixed_pull": ([[1, 32, 64, 256]] * 2, 3, BF8, TILE, ["dram", "l1"], "l1", "page_copy"),
    "h_unaligned_gather": ([[1, 1, 40, 64], [1, 1, 24, 64]], -2, BF16, TILE, ["l1"] * 2, "dram", "row_gather"),
}


def _mem(name):
    return ttnn.L1_MEMORY_CONFIG if name == "l1" else ttnn.DRAM_MEMORY_CONFIG


@pytest.mark.use_module_device
@pytest.mark.parametrize("case_id", list(CASES))
@pytest.mark.parametrize("lanes,share", [(2, None), (1, None), (2, 0.57)], ids=["deal2", "lane1", "range57"])
def test_push(case_id, lanes, share, device, monkeypatch):
    import torch

    shapes, dim, dtype, layout, placements, out_place, regime = CASES[case_id]
    monkeypatch.setattr(PD, "PUSH_LANES", lanes)
    monkeypatch.setattr(PD, "PUSH_LANE0_SHARE", share)
    torch.manual_seed(hash(case_id) & 0xFFFF)
    tt_inputs, host_inputs = [], []
    for shape, place in zip(shapes, placements):
        t = torch.randn(shape, dtype=torch.float32)
        tt = ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=_mem(place))
        tt_inputs.append(tt)
        host_inputs.append(ttnn.to_torch(tt))
    out_cfg = ttnn.L1_MEMORY_CONFIG if out_place == "l1" else None
    plan = V.g6_concat_plan(tt_inputs, dim, memory_config=out_cfg)
    assert plan["regime"] == regime, plan["regime"]
    expected = torch.cat(host_inputs, dim=dim)
    for _ in range(2):  # second call: program cache hit, rebind
        out = V.g6_concat(tt_inputs, dim, memory_config=out_cfg)
        got = ttnn.to_torch(out)
        assert got.shape == expected.shape
        assert torch.equal(
            got.view(torch.int32) if got.dtype == torch.float32 else got.view(torch.int16),
            expected.view(torch.int32) if expected.dtype == torch.float32 else expected.view(torch.int16),
        ), case_id
        ttnn.deallocate(out)
    print(f"PUSH_OK {case_id} lanes={lanes} share={share} regime={plan['regime']} cores={plan['num_cores']}")
