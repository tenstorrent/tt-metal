# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""No collected id of test_matmul_mix gets both MATMUL_STREAM_NARROW and a forced MATMUL_REUSE_DIR: _llk_unpack_AB_matmul_init_ rejects the pair at compile time
(a forced reuse direction runs on the default body), and production takes the narrow stream only with reuse_dir 0 (llk_unpack_AB_matmul_api.h). A rule of the harness
that makes a mixed block take both fails here, not in a nightly compile. Every id of the sweep is checked, the nightly ones included.
"""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CHIP_ARCH", "blackhole")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_tests"))


@pytest.mark.skipif(
    os.environ.get("CHIP_ARCH") != "blackhole", reason="the stream keys are Blackhole's"
)
def test_mix_ids_never_stream_narrow_with_a_forced_reuse_direction():
    import test_matmul_mix as mix
    from helpers.llk_params import DestAccumulation, DestSync
    from helpers.test_variant_parameters import MATMUL_REUSE_DIR, MATMUL_STREAM_NARROW

    checked = both = held = 0
    for fidelity in (mix.MathFidelity.LoFi, mix.MathFidelity.HiFi2):
        for formats, dest_acc, (dims_a, dims_b) in mix.MIX_COMBINATIONS:
            assert dest_acc in (DestAccumulation.No, DestAccumulation.Yes)
            for dest_sync in (DestSync.Half, DestSync.Full):
                ct, rt = dims_b[1] // 32, dims_a[0] // 32
                keys = mix.mix_unpack_stream_keys(
                    formats, dest_acc, dest_sync, fidelity, ct, rt
                )
                narrow = any(isinstance(k, MATMUL_STREAM_NARROW) for k in keys)
                reuse = [k for k in keys if isinstance(k, MATMUL_REUSE_DIR)]
                checked += 1
                held += bool(reuse)
                if narrow and reuse:
                    both += 1
    assert checked > 0 and held > 0, "the sweep has blocks that hold an operand"
    assert (
        both == 0
    ), f"{both} of {checked} mix ids take the narrow stream with a forced reuse direction"
