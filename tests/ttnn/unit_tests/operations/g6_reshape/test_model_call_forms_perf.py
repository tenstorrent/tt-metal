"""Refinement 6 A/B: the forms this refinement adds where native launches a program, native vs g6_reshape in one
profiler session. Run under `scripts/run_safe_pytest.sh --profile --no-py-zones`: each test makes two native calls then
two g6 calls (the second of each is the reading; the first absorbs per-program first-call costs), so the ops CSV holds
native, native, g6, g6 per case in parametrize order. Without the profiler it is a correctness pin (bit-exact vs native).
"""
import pytest
import torch
import ttnn

from ttnn.operations.g6_reshape import g6_reshape

from .test_model_call_forms import BF8, BF16, DRAM, I32, L1, RM, TILE, WS_8, _bits, _input, _shard

PERF_FORMS = [
    ("l1-tile-facerow", (1, 16, 6, 256), BF16, TILE, L1, (1, 1, 16, 1536)),
    ("l1-tile-16x5120", (16, 1, 5120), BF16, TILE, L1, (1, 1, 16, 5120)),
    ("l1-tile-16x64", (16, 1, 64), BF16, TILE, L1, (1, 1, 16, 64)),
    ("l1-tile-elemrun-fp32", (1, 185), ttnn.float32, TILE, L1, (1, 1, 185, 1)),
    ("l1-rm-int32-4096", (1, 4096), I32, RM, L1, (4096, 1)),
    ("l1-rm-int32-1000", (1, 1000), I32, RM, L1, (1000, 1)),
    ("l1-rm-bf16-7x96", (7, 96), BF16, RM, L1, (14, 48)),
    ("dram-tile-facerow", (1, 16, 6, 256), BF16, TILE, DRAM, (1, 1, 16, 1536)),
    ("l1-rm-bf16-64x64", (64, 64), BF16, RM, L1, (32, 128)),
    ("l1-rm-int32-8x1", (8, 1), I32, RM, L1, (8,)),
    ("l1-rm-int32-16", (16,), I32, RM, L1, (4, 4)),
    ("l1-rm-int32-1x256", (1, 256), I32, RM, L1, (256, 1)),
    ("l1-rm-fp32-32x32", (32, 32), ttnn.float32, RM, L1, (16, 64)),
    ("l1-rm-bf16-128x512", (128, 512), BF16, RM, L1, (256, 256)),
    ("dram-rm-bf16-128x512", (128, 512), BF16, RM, DRAM, (256, 256)),
    ("l1-tile-bf16-64x128", (1, 64, 128), BF16, TILE, L1, (1, 128, 64)),
    ("l1-tile-bf16-1x8x64", (1, 1, 8, 64), BF16, TILE, L1, (8, 1, 64)),
    ("dram-rm-bf16-32x64", (32, 64), BF16, RM, DRAM, (64, 32)),
    ("dram-rm-bf16-7x96", (7, 96), BF16, RM, DRAM, (14, 48)),
    ("dram-rm-fp32-2x33x40", (2, 33, 40), ttnn.float32, RM, DRAM, (66, 40)),
    ("bf8-facerow", (1, 16, 6, 256), BF8, TILE, DRAM, (1, 1, 16, 1536)),
    ("bf8-16x5120", (16, 1, 5120), BF8, TILE, DRAM, (1, 1, 16, 5120)),
    ("bf8-4608", (1, 1, 16, 4608), BF8, TILE, DRAM, (16, 1, 4608)),
    ("bf8-16x64", (16, 1, 64), BF8, TILE, DRAM, (1, 1, 16, 64)),
    ("bf8-lastdim", (1, 1, 64, 128), BF8, TILE, DRAM, (1, 1, 128, 64)),
    ("bf8-l1-lastdim", (1, 1, 64, 128), BF8, TILE, L1, (1, 1, 128, 64)),
    # Refinement 6c: bfloat8_b partial face-rows (re-quantized), native: typecast -> reshape -> fill pad -> typecast.
    ("bf8-elemrun-185", (1, 185), BF8, TILE, DRAM, (1, 1, 185, 1)),
    ("bf8-elemrun-2048x24", (1, 1, 2048, 24), BF8, TILE, DRAM, (1, 1, 1024, 48)),
    ("bf8-elemrun-4000x10", (1, 1, 4000, 10), BF8, TILE, DRAM, (1, 1, 400, 100)),
    ("bf8-elemrun-64x1000", (1, 64, 1000), BF8, TILE, DRAM, (1, 1000, 64)),
    ("bf8-elemrun-l1-2048x24", (1, 1, 2048, 24), BF8, TILE, L1, (1, 1, 1024, 48)),
    # Refinement 6b: sharded TILE copies (> 32 tiles), output in native's shard placement.
    ("sharded-ws-16x5120", (1, 1, 16, 5120), BF16, TILE, WS_8, (1, 1, 32, 2560)),
    ("sharded-ws-batched-hpad", (1, 8, 1024), BF16, TILE, _shard("w", (3, 0), [32, 256]), (8, 1, 1024)),
    ("sharded-hs-1024x64", (1, 1, 1024, 64), BF16, TILE, _shard("h", (7, 0), [128, 64]), (1, 1, 512, 128)),
    ("sharded-hs-ragged", (1, 1, 768, 64), BF16, TILE, _shard("h", (2, 0), [256, 64]), (1, 1, 1536, 32)),
    ("sharded-bs-256x512", (1, 1, 256, 512), BF16, TILE, _shard("b", (3, 1), [128, 128]), (1, 1, 512, 256)),
]


@pytest.mark.parametrize("form", PERF_FORMS, ids=[f[0] for f in PERF_FORMS])
def test_ab_native_vs_g6(device, form):
    import json
    import os

    name, in_shape, dtype, layout, placement, shape = form
    x = _input(device, in_shape, dtype, layout, placement)
    spans, refs, gots = [], [], []
    for impl, fn, outs in (("native", ttnn.reshape, refs), ("g6", g6_reshape, gots)):
        for _ in range(2):
            ttnn.synchronize_device(device)
            first = ttnn._ttnn.get_device_operation_id()
            outs.append(fn(x, list(shape)))
            ttnn.synchronize_device(device)
            spans.append((impl, first, ttnn._ttnn.get_device_operation_id()))
    for got in gots:
        assert torch.equal(_bits(got), _bits(refs[0]))
    if os.environ.get("G6_AB_OUT"):
        with open(os.environ["G6_AB_OUT"], "a") as fh:
            fh.write(json.dumps({"form": name, "spans": spans}) + "\n")


# Refinement 7: the copy forms g6_reshape takes from ttnn's own tests (output placement, sub_core_grids, pad_value,
# ROW_MAJOR sharded, uint16, ranks 5 / 6) and the relabel / prefix copies that stand in for native's views. Each call's
# device-op id range goes to $G6_AB_OUT (JSON lines) so a profiler run can be joined on GLOBAL CALL COUNT.
from .test_g6_reshape_ttnn_calls import FORMS as _TTNN_FORMS, _args, _input as _ttnn_input, _kwargs

R7_PERF_FORMS = [
    f
    for f in _TTNN_FORMS
    if f[0]
    in (
        "sub-tile-rows",
        "sub-lcm-fp32",
        "sub-rm-split",
        "one-core-wrap",
        "uint16-lcm",
        "rank6-out",
        "rank5-rm-oob",
        "pad-rank1",
        "pad-rank2-h50",
        "bs-1024x32x4",
        "ws-tile",
        "ws-rm",
        "dram-to-l1-rm",
        "l1-to-dram-rm",
        "dram-to-l1-tile",
        "same-shape-new-placement",
        "hs-rm-copy",
        "prefix-b1",
        "prefix-lcm-fp32",
        "prefix-rm-50",
        "dram-ws-relabel",
        "relabel-1x90",
    )
]
R7_PERF_FORMS += [
    # The flagged perf case (golden LOOSE_CASES[0], Qwen #529): must not regress.
    ("flagged-dram-int32-4096", (1, 4096), I32, RM, ttnn.DRAM_MEMORY_CONFIG, [[4096, 1]], {}),
    # Qwen3.8-27B's relabel views (test_model_call_forms): native launches no program, g6_reshape copies.
    (
        "qwen-relabel-16x32to1",
        (16, 32, 1536),
        BF16,
        TILE,
        ttnn.DRAM_MEMORY_CONFIG,
        [("Shape", [16, 1, 1536])],
        {"padded_shape": [16, 32, 1536]},
    ),
    (
        "qwen-relabel-3872to3844",
        (1, 3872, 1536),
        BF16,
        TILE,
        ttnn.DRAM_MEMORY_CONFIG,
        [("Shape", [1, 3844, 1536])],
        {"padded_shape": [1, 3872, 1536]},
    ),
]


def _op_id():
    return ttnn._ttnn.get_device_operation_id()


@pytest.mark.parametrize("form", R7_PERF_FORMS, ids=[f[0] for f in R7_PERF_FORMS])
def test_ab_r7_native_vs_g6(device, form):
    import json
    import os

    name, in_shape, dtype, layout, placement, args, kwargs = form
    x = _ttnn_input(device, in_shape, dtype, layout, placement)
    args, kwargs = _args(args), _kwargs(kwargs)
    spans = []
    for impl, fn in (("native", ttnn.reshape), ("g6", g6_reshape)):
        for _ in range(2):
            ttnn.synchronize_device(device)
            first = _op_id()
            out = fn(x, *args, **kwargs)
            ttnn.synchronize_device(device)
            spans.append((impl, first, _op_id()))
            if impl == "native":
                ref = out
    assert torch.equal(_bits(out), _bits(ref))
    if os.environ.get("G6_AB_OUT"):
        with open(os.environ["G6_AB_OUT"], "a") as fh:
            fh.write(json.dumps({"form": name, "spans": spans}) + "\n")
