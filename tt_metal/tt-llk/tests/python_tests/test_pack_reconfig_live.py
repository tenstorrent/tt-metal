# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The compute API's constant-output pack reconfigure (pack_api_shim.h) of one output, before and after every other writer of the
packer fields it writes (Blackhole, sources/pack_reconfig_live_test.cpp). A reconfigure to the output whose configuration is live
writes nothing; every other writer must make the next one write again. Steps: R a reconfigure and four per-tile packs, U pack
untilize init and uninit, u pack untilize init alone (its Z stride is left), F fast untilize init and uninit, T fast tilize init and uninit, W pack_rows init and uninit, S the
run-time FP32 DEST switch off and on (all three threads), M the unpack and math reconfigure to another input and back, Z the
experimental compute API's W stride writes, h the same write left in place (halved, not restored), I a default pack init with its
strides, O the other FP32 DEST mode and back around a reconfigure at the other mode (the compute API's enable and disable of FP32 DEST
accumulation) and then the reconfigure at the kernel's mode, checked by reading PCK_DEST_RD_CTRL back, G a reconfigure to a two face output and from it to the four face output of the
same pack format, checked by reading the block pack flags the asserts use. Every R step is checked against the golden; after an O or G step
that finds the state wrong the next R step leaves its first result tile unwritten.
"""

import dataclasses
import hashlib
import os

import pytest
import torch
from conftest import blackhole_only
from helpers.bfp_format_utils import QUANTIZE_TO_FORMAT
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import PackGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, DestSync, MathFidelity, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    PACK_SRC_FROM_OUTPUT,
    TILE_COUNT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.utils import passed_test

NT = 4
TILE_ELEMS = 1024


@dataclasses.dataclass
class RECONFIG_LIVE(TemplateParameter):
    rl_steps: str = "R"

    def convert_to_cpp(self) -> str:
        chars = ", ".join(f"'{c}'" for c in self.rl_steps)
        # the headers of the writers a chain uses are included only for that chain: a kernel that links fast tilize, fast untilize or
        # untilize turns the live skip off (llk_pack_live_one_format), so the chains without them build as a production kernel without them does
        links = (
            f"#define RL_LINKS_UNTILIZE {int('U' in self.rl_steps or 'u' in self.rl_steps)}\n"
            f"#define RL_LINKS_FAST_UNTILIZE {int('F' in self.rl_steps)}\n"
            f"#define RL_LINKS_FAST_TILIZE {int('T' in self.rl_steps)}\n"
            # pack_rows marks a stride writer, which keeps a reconfigure from being a no-op; a chain with an O step and no W step is the kernel
            # whose every pack output has one format pair and face count, where it is
            f"#define RL_LINKS_PACK_ROWS {int('W' in self.rl_steps or 'O' not in self.rl_steps)}\n"
            f"#define RL_HAS_OUT2 {int('G' in self.rl_steps)}\n"
        )
        return (
            links + f"constexpr int RL_NSTEPS = {len(self.rl_steps)};\n"
            f"constexpr char RL_STEPS[] = {{{chars}}};\n"
            f"constexpr std::uint32_t RL_NR = {self.rl_steps.count('R')};"
        )


# a reconfigure, a writer, a reconfigure to the same output; RR and RMR skip the second reconfigure. RhR and RhRIR (a W stride left in
# place) leave a field the second reconfigure must write, and so does RZR for the formats whose stride is not the 16 bit one the restore
# writes: they fail where llk_pack_live_forget (called before those writes, as the experimental compute API does) does not clear the
# live output. The forgets of the other writers are not observable here: the headers of pack untilize, fast untilize and fast tilize turn the live skip off
# in a kernel that links them (llk_pack_live_one_format), so a reconfigure after their writers always writes; pack_rows, the default init and the FP32 DEST
# switch restore the fields they change.
# RuR (a Z stride left in place) does not pin it: its kernel links pack untilize, which turns the live skip off
# (llk_pack_live_one_format), so its second reconfigure always writes.
CHAINS = [
    "RR",
    "RRR",
    "RUR",
    "RuR",
    "RFR",
    "RTR",
    "RWR",
    "RSR",
    "RMR",
    "RZR",
    "RIR",
    "RhR",
    "RhRIR",
    "RURMR",
    "RTRWRFR",
    "RSRMRR",
]

# input -> output with a second pack format in the kernel (no skip-all reconfigure)
FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float16_b),
]


def _acc_modes(formats):
    if formats.input_format == DataFormat.Float32:
        return [DestAccumulation.Yes]
    return [DestAccumulation.No, DestAccumulation.Yes]


@pytest.mark.nightly  # every format and sync; the smoke run takes the _smoke slice
@blackhole_only
@parametrize(
    formats=FORMATS,
    dest_acc=_acc_modes,
    dest_sync=[DestSync.Half, DestSync.Full],
    chain=CHAINS,
)
def test_pack_reconfig_live(formats, dest_acc, dest_sync, chain):
    run_pack_reconfig_live(formats, dest_acc, dest_sync, chain)


def run_pack_reconfig_live(formats, dest_acc, dest_sync, chain):
    nr = chain.count("R")
    dims = [32, 32 * NT * nr]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dims,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dims,
    )
    configuration = TestConfig(
        "sources/pack_reconfig_live_test.cpp",
        formats,
        templates=[
            generate_input_dim(dims, dims),
            MATH_FIDELITY(MathFidelity.HiFi4),
            DEST_SYNC(dest_sync),
            PACK_SRC_FROM_OUTPUT(),
            RECONFIG_LIVE(chain),
        ],
        runtimes=[TILE_COUNT(tile_cnt_A)],
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            sfpu=False,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )
    res = torch.tensor(
        configuration.run().result, dtype=format_dict[formats.output_format]
    )
    golden = get_golden_generator(PackGolden)(
        src_A, formats.output_format, input_dimensions=dims
    )
    if formats.output_format in QUANTIZE_TO_FORMAT:
        golden = QUANTIZE_TO_FORMAT[formats.output_format](golden).to(
            format_dict[formats.output_format]
        )
    # LLK_RESULT_HASH_FILE: one line per id with the result's hash, to compare the bits of two trees
    if os.environ.get("LLK_RESULT_HASH_FILE"):
        with open(os.environ["LLK_RESULT_HASH_FILE"], "a") as f:
            h = hashlib.sha1(res.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
            f.write(
                f"{formats.input_format.name}>{formats.output_format.name} {dest_acc.name} {dest_sync.name} {chain} {h}\n"
            )
    bad = []
    for r in range(nr):
        lo, hi = r * NT * TILE_ELEMS, (r + 1) * NT * TILE_ELEMS
        if not passed_test(
            golden[lo:hi], res[lo:hi], formats.output_format, print_errors=False
        ):
            bad.append(r)
    assert not bad, f"wrong output after reconfigure steps {bad} of chain {chain}"


# The smoke run takes every chain in two configurations: a 16 bit DEST with half sync, a 32 bit DEST with full sync.
@blackhole_only
@parametrize(
    formats=[FORMATS[0], FORMATS[2]],
    dest_acc=lambda formats: _acc_modes(formats)[0],
    dest_sync=lambda dest_acc: (
        DestSync.Full if dest_acc == DestAccumulation.Yes else DestSync.Half
    ),
    chain=CHAINS,
)
def test_pack_reconfig_live_smoke(formats, dest_acc, dest_sync, chain):
    test_pack_reconfig_live(formats, dest_acc, dest_sync, chain)


# The state steps. O: the run-time FP32 DEST switch to the other mode, a reconfigure at the other mode, back, and the kernel's reconfigure, in a kernel whose
# reconfigure is a no-op (no W step: every pack output has one format pair and face count; with W the reconfigure writes) and in one
# where it is not. The reconfigure at the other mode writes that mode's Round_10b_mant and Read_int8 bits, and the switch back
# writes only Read_32b_data. G: the block pack flags after a reconfigure between two outputs of one pack format and different face counts.
STATE_FORMATS = [
    InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
]
STATE_CHAINS = ["ROR", "RWROR", "RGR", "ROGR"]


@blackhole_only
@parametrize(
    formats=STATE_FORMATS,
    dest_acc=_acc_modes,
    dest_sync=[DestSync.Half, DestSync.Full],
    chain=STATE_CHAINS,
)
def test_pack_reconfig_live_state(formats, dest_acc, dest_sync, chain):
    run_pack_reconfig_live(formats, dest_acc, dest_sync, chain)
