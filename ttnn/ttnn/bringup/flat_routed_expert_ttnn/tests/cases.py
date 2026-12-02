# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""One case per distinct ttnn.bringup.flat_routed_expert / flat_routed_expert_with_program call a model makes
(bringup-fork-tests skill). Append only; never edit or loosen another model's case. (CL.1, 2026-12-02: the two
flat_routed_expert_with_program cases left with the weighted combine they were built with, ttnn.bringup.combine_rf,
deleted with deepseek_v41_flash_d_p's flat and carried MoE paths; no model calls the op with a program any more.) Shapes are per device, exactly as
captured (fork_calls.json); the op's plan, weight layout and done words come from the fork's FlatRoutedExpert with the
literal configuration below."""

_DS41 = {
    "model": "deepseek_v41_flash_d_p",
    "task": "O.1",
    "mesh": [2, 2],
    # the model's mesh: 2D fabric, l1_small, 10880 B fabric packets (bringup/hooks.py)
    "device_params": {"fabric_config": "FABRIC_2D", "l1_small_size": 24576, "fabric_payload_bytes": 10880},
    "H": 5120,
    "act": "clamped_silu",
    "pin": 1,
    "weights_nk": True,
    "x_bf16": False,
    "h_bf16": False,
    "down_fp32": True,
    "math_fidelity": 0,  # LoFi (EXPERTS_PRECISION glm)
    # the FlatRoutedExpert's layout: a flat_layouts preset name or a dict of FlatLayoutOptions fields. LEGACY (the plan
    # before the DRISC-only / even-split defaults) for the calls made before settings.EXPERTS_LAYOUT=marko (2026-10-27)
    "layout": "LEGACY",
}

CASES = [
    {
        # deepseek_v41_flash_d_p tt/shared_expert.py (P.12, SE_PARTS 1): the chip's 1152 intermediate columns of the
        # shared expert (zero-padded to the op's 256-column down block: 1280) as ONE always-on expert over the chip's
        # 1024 own rows, read by token index (r 1024 + t) from the column's gathered rows [2048, 5120] bf16 ROW_MAJOR;
        # bfp8 weights (W1 | W3 | W2 as stored [N, K]), y bf16 TILE. Random weights rounded to exact bfloat8_b values
        # (check_exact), x ~ N(0, 1) bf16.
        **_DS41,
        "id": "deepseek_v41_flash_d_p-2x2-shared-expert-s1024-i1280-bfp8-lofi",
        "sig": "9df16e185a",
        "op": "flat_routed_expert",
        "I": 1280,
        "epc": 1,
        "n_global": 1,
        "m": 1024,
        "S": 1024,
        "wdtype": "bf8",
        "w_std": 0.02,
        "y_bf16": True,
        "seed": 0,
        "noise": {"inputs": ["bf16"], "out": "bf16"},
    },
    {
        # deepseek_v41_flash_d_p tt/shared_expert.py after FIX.1 (no padding to get around a kernel limit): the same
        # call as the shared-expert case above, with the chip's 1152 intermediate columns at their real width (36
        # tiles, down weights [6912, 256] per bank shard), no zero padding to a 256-column down block.
        **_DS41,
        "id": "deepseek_v41_flash_d_p-2x2-shared-expert-s1024-i1152-bfp8-lofi",
        # EXPERTS_LAYOUT=marko (2026-10-27): the same call on the op's default layout plus rows_hint = the chip's 1024
        # rows and one x helper (no reader down weights on that plan); was sig a274529a9f on LEGACY.
        "sig": "e2065c8d71",
        "op": "flat_routed_expert",
        "layout": {"rows_hint": 1024, "x_helpers": 1},
        "I": 1152,
        "epc": 1,
        "n_global": 1,
        "m": 1024,
        "S": 1024,
        "wdtype": "bf8",
        "w_std": 0.02,
        "y_bf16": True,
        "seed": 2,
        "noise": {"inputs": ["bf16"], "out": "bf16"},
    },
]
