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
}

MAX_PRECISION = {"NORM_FIDELITY": "HiFi4", "NORM_FP32_ACC": True}

settings = Settings("NEMOCHONK_FLASH_422B_A24B_PREVIEW_", TABLE, max_precision=MAX_PRECISION)
