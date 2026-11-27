"""untilize_into_window bake-off: a private copy of conv2d_nhwc (./op) run through the golden runner.

REAL=1 -> baseline = HEAD op (ttnn.operations.conv2d_nhwc); default = this port (./op).
(compute untilizes straight into the window page, where _uiw_applies). REAL=1 runs the real op instead.
CASES: comma-separated LOOSE_CASES ids. Prints PCC / rel-RMS per case.
"""
import importlib
import os

import pytest

import eval.golden_tests.conv2d_nhwc.helpers as H
from eval.golden_tests.conv2d_nhwc.feature_spec import LOOSE_CASES
from eval.metrics import compute_metrics

_AXES = (
    "dtype",
    "weight_dtype",
    "output_dtype",
    "layout",
    "output_layout",
    "memory_layout",
    "fp32_dest_acc_en",
    "bias_mode",
    "padding_mode",
    "activation",
)
_BY_ID = {c["extras"]["case_id"]: c for c in LOOSE_CASES}


def _extra(case_id, inputs, dtype, memory_layout, **kw):
    import ttnn

    base = dict(_BY_ID["conv2d-009"])
    base.update(
        inputs=inputs,
        dtype=dtype,
        weight_dtype=ttnn.bfloat16,
        output_dtype=ttnn.bfloat16,
        memory_layout=memory_layout,
        extras={"case_id": case_id, "role": "correctness", "math_fidelity": ttnn.MathFidelity.HiFi4},
    )
    base.update(kw)
    _BY_ID[case_id] = base


def _extras():
    import ttnn

    ML = ttnn.TensorMemoryLayout
    # W % 32 != 0 (right-edge fix-up of the last partial input tile-column), zeros, TILE in.
    _extra("uiw-w50", ((1, 20, 50, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1), ttnn.bfloat16, ML.INTERLEAVED)
    # fp32 TILE input, 6 channel tiles: non-fast block-based pack-untilize path (sub-blocks).
    _extra(
        "uiw-f32c192",
        ((1, 12, 70, 192), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        ttnn.float32,
        ML.INTERLEAVED,
        output_dtype=ttnn.float32,
    )
    # bias + stride 2 + W % 32 != 0, bf8 TILE.
    _extra(
        "uiw-s2w45",
        ((1, 17, 45, 32), 40, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1),
        ttnn.bfloat8_b,
        ML.INTERLEAVED,
        bias_mode="with_bias",
        activation="none",
    )
    # reflect / replicate on the uiw path (mapped columns copied slot-to-slot after the untilize).
    _extra(
        "uiw-refl-w50",
        ((1, 20, 50, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        ttnn.bfloat16,
        ML.INTERLEAVED,
        padding_mode="reflect",
    )
    _extra(
        "uiw-repl-w50",
        ((1, 20, 50, 64), 64, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        ttnn.bfloat16,
        ML.INTERLEAVED,
        padding_mode="replicate",
    )
    _extra(
        "uiw-refl-s2w45",
        ((1, 17, 45, 32), 40, (3, 3), (2, 2), (1, 1, 1, 1), (1, 1), 1),
        ttnn.bfloat8_b,
        ML.INTERLEAVED,
        bias_mode="with_bias",
        activation="none",
        padding_mode="reflect",
    )
    _extra(
        "uiw-repl-p2",
        ((1, 24, 70, 32), 32, (5, 5), (1, 1), (2, 2, 2, 2), (1, 1), 1),
        ttnn.bfloat8_b,
        ML.INTERLEAVED,
        padding_mode="replicate",
    )
    _extra(
        "uiw-refl-009",
        ((1, 256, 512, 64), 128, (3, 3), (1, 1), (1, 1, 1, 1), (1, 1), 1),
        ttnn.bfloat8_b,
        ML.HEIGHT_SHARDED,
        padding_mode="reflect",
    )


_CASE = [None]


def _patch():
    pkg = (
        "ttnn.operations.conv2d_nhwc"
        if os.environ.get("REAL") == "1"
        else "ttnn.operations.conv2d_nhwc.perf_experiments.untilize_into_window_v2.op"
    )
    mod = importlib.import_module(pkg)
    H.conv2d_nhwc = mod.conv2d_nhwc
    H.prepare_conv2d_weights = mod.prepare_conv2d_weights
    H.prepare_conv2d_bias = mod.prepare_conv2d_bias
    orig = getattr(H.check_output, "_orig", H.check_output)

    def check(out, expected, **kw):
        if os.environ.get("DUMP"):  # bit-identity check: DUMP=<dir>, inputs seeded below
            import torch, ttnn

            os.makedirs(os.environ["DUMP"], exist_ok=True)
            torch.save(
                ttnn.to_torch(out),
                os.path.join(
                    os.environ["DUMP"],
                    f"{_CASE[0]}_uiw{os.environ.get('UIW', '1')}_real{os.environ.get('REAL', '0')}.pt",
                ),
            )
        print(
            f"\nUIW_METRICS uiw={os.environ.get('UIW', '1')} real={os.environ.get('REAL', '0')} "
            f"{compute_metrics(out, expected)}"
        )
        return orig(out, expected, **kw)

    check._orig = orig
    H.check_output = check
    if os.environ.get("JUNKPAD"):
        # Tile padding of the input = JUNKPAD (not zero): exercises the W % 32 right-edge fix-up.
        import ttnn

        def create(
            tensor, device, *, dtype, layout, memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, memory_config=None
        ):
            if memory_config is None:
                memory_config = H._build_memory_config(memory_layout, layout, list(tensor.shape), device, dtype=dtype)
            return ttnn.from_torch(
                tensor,
                dtype=dtype,
                layout=layout,
                device=device,
                memory_config=memory_config,
                pad_value=float(os.environ["JUNKPAD"]),
            )

        H.create_ttnn_input_tensor = create


@pytest.mark.parametrize("case_id", os.environ.get("CASES", "conv2d-009").split(","))
def test_uiw(device, case_id):
    _patch()
    _CASE[0] = case_id
    if os.environ.get("DUMP"):
        import torch

        torch.manual_seed(1234)
    _extras()
    case = _BY_ID[case_id]
    H.run_conv2d_nhwc(case["inputs"], device=device, extras=case["extras"], **{a: case[a] for a in _AXES})
