# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
tensix_sync() on its own must wait for a MOP that is still expanding.

Each TRISC runs a MOP whose only instruction increments a GPR, then tensix_sync(), and reads the
GPR back from the RISC. See sources/tensix_sync_mop_drain_test.cpp for the result layout.
"""

from conftest import blackhole_only
from helpers.format_config import DataFormat
from helpers.param_config import input_output_formats
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from loguru import logger

pytestmark = [blackhole_only]

# Must match sources/tensix_sync_mop_drain_test.cpp
RESULT_MAGIC = 0x4D4F5053
WORDS_PER_THREAD = 256
LONG_INCREMENTS_WORD = 1
LONG_COUNT_WORD = 2
SHORT_MISS_WORD = 3
SHORT_TRIALS_WORD = 4
SHORT_INCREMENTS_WORD = 5

THREADS = ["unpack", "math", "pack"]


def test_tensix_sync_drains_in_flight_mop():
    formats = input_output_formats([DataFormat.Int32])[0]
    input_dimensions = [32, 32]

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    configuration = TestConfig(
        "sources/tensix_sync_mop_drain_test.cpp",
        formats,
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=1,
            twos_complement=True,
        ),
    )

    words = [int(w) & 0xFFFFFFFF for w in configuration.run().result]
    assert len(words) >= len(THREADS) * WORDS_PER_THREAD

    for thread_index, thread in enumerate(THREADS):
        base = thread_index * WORDS_PER_THREAD
        region = words[base : base + WORDS_PER_THREAD]
        magic = region[0]
        assert magic == RESULT_MAGIC, f"{thread}: no result written (magic {magic:#x})"

        increments = region[LONG_INCREMENTS_WORD]
        long_count = region[LONG_COUNT_WORD]
        short_misses = region[SHORT_MISS_WORD]
        trials = region[SHORT_TRIALS_WORD]
        short_increments = region[SHORT_INCREMENTS_WORD]
        logger.info(
            f"{thread}: long MOP read {long_count}/{increments}; "
            f"short MOP ({short_increments} increments) read short on {short_misses}/{trials} runs"
        )

        assert (
            long_count == increments
        ), f"{thread}: tensix_sync returned with the long MOP unfinished ({long_count}/{increments})"
        assert (
            short_misses == 0
        ), f"{thread}: tensix_sync returned early on {short_misses}/{trials} short MOP runs"
