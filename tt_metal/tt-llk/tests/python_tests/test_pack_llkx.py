# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Functional golden ids of the pack conversions of the Blackhole LLK matrix (pack_conversion_space.llk_accepts) that test_pack does not run: the per-tile pack, the default
block pack (the W offset forms; 5: the plain and closed blocks that program the output), plain and with the zero ReLU, against the torch golden of the output format.
"""

import pytest
from conftest import skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat
from helpers.llk_params import DestSync, PackerReluType
from helpers.pack_conversion_space import hw_undefined_reason, llkx_accs, llkx_formats
from helpers.param_config import parametrize
from test_pack import test_pack as run_pack

# the pack conversion matrix is Blackhole's: Quasar rejects some of its format pairs while the parameters are built
if get_chip_architecture() == ChipArchitecture.QUASAR:
    pytest.skip("Blackhole pack conversion matrix", allow_module_level=True)

# the nightly slice: one output of each class (a block float, an exponent change, an unsigned integer, a pair the hardware leaves undefined) of the conversions above
NIGHTLY_OUTPUTS = (
    DataFormat.Bfp8,
    DataFormat.Float16,
    DataFormat.UInt16,
    DataFormat.Lf8,
)
NIGHTLY_FORMATS = [f for f in llkx_formats() if f.output_format in NIGHTLY_OUTPUTS]


@pytest.mark.llk_sweep  # exhaustive sweep, a study run (LLK_SWEEP_ALL=1), too long for the smoke and the nightly runs
@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=llkx_formats(),
    dest_acc=llkx_accs,
    input_dimensions=[[32, 32], [64, 64]],
    relu_type=[PackerReluType.NoRelu, PackerReluType.ZeroRelu],
    dest_sync=[DestSync.Half],
    dest_index=[0],
    pack_block=[False, 2, 5],
)
def test_pack_llkx(
    formats, dest_acc, input_dimensions, relu_type, dest_sync, dest_index, pack_block
):
    reason = hw_undefined_reason(formats, dest_acc)
    try:
        run_pack(
            formats,
            dest_acc,
            input_dimensions,
            relu_type,
            dest_sync,
            dest_index,
            pack_block=pack_block,
            allow_int32_mix=True,
        )
    except AssertionError:
        if reason is None:
            raise
        pytest.xfail(reason)
    # a pair the hardware leaves undefined must keep mismatching the golden: a match is reported, as xfail(strict=True) would
    if reason is not None:
        pytest.fail(
            f"expected a mismatch against the golden ({reason}), the run matched"
        )


@pytest.mark.llk_sweep  # exhaustive sweep, a study run (LLK_SWEEP_ALL=1), too long for the smoke and the nightly runs
@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=llkx_formats(),
    dest_acc=llkx_accs,
    input_dimensions=[[64, 64]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Full],
    dest_index=[0],
    pack_block=[False, 2, 5],
)
def test_pack_llkx_full_sync(
    formats, dest_acc, input_dimensions, relu_type, dest_sync, dest_index, pack_block
):
    """The same conversions at full DEST sync: the per-tile pack writes the destination by bytes (RMWCIB), the blocks program it whole."""
    reason = hw_undefined_reason(formats, dest_acc)
    try:
        run_pack(
            formats,
            dest_acc,
            input_dimensions,
            relu_type,
            dest_sync,
            dest_index,
            pack_block=pack_block,
            allow_int32_mix=True,
        )
    except AssertionError:
        if reason is None:
            raise
        pytest.xfail(reason)
    # a pair the hardware leaves undefined must keep mismatching the golden: a match is reported, as xfail(strict=True) would
    if reason is not None:
        pytest.fail(
            f"expected a mismatch against the golden ({reason}), the run matched"
        )


@pytest.mark.nightly
@skip_for_wormhole
@parametrize(
    formats=NIGHTLY_FORMATS,
    dest_acc=llkx_accs,
    input_dimensions=[[32, 32]],
    relu_type=[PackerReluType.NoRelu],
    dest_sync=[DestSync.Half, DestSync.Full],
    dest_index=[0],
    pack_block=[False, 5],
)
def test_pack_llkx_nightly(
    formats, dest_acc, input_dimensions, relu_type, dest_sync, dest_index, pack_block
):
    """The per-tile pack and the closed block pack of one output of each class, in the nightly (the whole sweep above is a study run)."""
    test_pack_llkx(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        pack_block,
    )
