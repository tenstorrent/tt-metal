# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""dbg_read_cfgreg's bank bases must match the HAL's CFG layout; checked by static_asserts, so building is the test."""

from pathlib import Path

import pytest
from conftest import blackhole_only
from helpers.format_config import DataFormat
from helpers.param_config import input_output_formats
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig

# Vendored tt-llk: parents[4] is tt_metal. A standalone checkout has no hw/inc (cfg_defines.h).
if not (Path(__file__).resolve().parents[4] / "hw" / "inc").is_dir():
    pytest.skip("tt-metal hw/inc is absent", allow_module_level=True)


@blackhole_only
def test_dbg_cfgreg_layout_matches_hal():
    formats = input_output_formats([DataFormat.Float16_b], same=True)[0]
    input_dimensions = [32, 32]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    configuration = TestConfig(
        "sources/dbg_cfgreg_layout_static_test.cpp",
        formats,
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
        ),
    )
    configuration.prepare()
