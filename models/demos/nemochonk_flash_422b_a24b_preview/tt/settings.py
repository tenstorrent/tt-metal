# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Every switch of nemochonk_flash_422b_a24b_preview in one table. Environment variable = ``NEMOCHONK_FLASH_422B_A24B_PREVIEW_<NAME>``. Nothing else in tt/ or
bringup/hooks.py reads the environment (the framework's settings lint fails it).

Each precision switch (math fidelity, fp32 accumulation) also names its full-precision value in MAX_PRECISION:
component and swap tests run with it; the shipped defaults are judged end to end by the ladder. Weights and the KV
cache are bfloat8_b from the start (the prefill spec's dataformats), not switches lowered later.
"""

from ._settings_base import Setting, Settings  # noqa: F401  (Setting: the entries agents add to TABLE)

TABLE = {
    "NORM_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: HiFi4 in the wide-residual read norms (tt/norm.py)",
    ),
    "NORM_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the read norms' rms_norm"),
    "GDP_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the GDP attention's matmuls (projections, fold placement, U @ S_c, o-norm, wo; tt/gdp.py)",
    ),
    "GDP_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the GDP attention's matmuls"),
    "GDP_WY_INVERSE": Setting(
        "AUTO",
        ("AUTO", "HORNER", "FORWARD_SUBSTITUTION"),
        "chunk_gated_delta_rule's WY inverse (AUTO: the SFPU forward substitution on Blackhole at chunk 32)",
    ),
    "GDP_SCAN": Setting(
        "chunk",
        ("chunk", "row"),
        "chunk: per-chunk chunk_gated_delta_rule + exact matmul scan (the op's own chunk-to-chunk carry shrinks a "
        "non-decaying state ~2^-11 per chunk); row: one op call per SP row (faster, loses that state)",
    ),
    "MLP_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the dense clamped-ReLU^2 MLP's matmuls (tt/mlp.py)",
    ),
    "MLP_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the dense MLP's matmuls"),
}

MAX_PRECISION = {
    "NORM_FIDELITY": "HiFi4",
    "NORM_FP32_ACC": True,
    "GDP_FIDELITY": "HiFi4",
    "GDP_FP32_ACC": True,
    "MLP_FIDELITY": "HiFi4",
    "MLP_FP32_ACC": True,
}

settings = Settings("NEMOCHONK_FLASH_422B_A24B_PREVIEW_", TABLE, max_precision=MAX_PRECISION)
