# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fuser pads a generated source so no two different profiler markers in it share a 16-bit id."""

from fuser.config_parser import FuserConfigSchema
from fuser.fuser_config import FuserConfig
from fuser.kernel_generator import (
    FUSED_TESTS_DIR,
    FusedKernelGenerator,
    _marker_id,
    _markers,
    separate_marker_ids,
)
from fuser.sweep import validated_fuser_configs
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.llk_params import PerfRunType
from helpers.profiler import Profiler

# Found by search: INIT on line 3 and TILE_LOOP on line 5 of this file hash to the same id.
_FILE = "tests/sources/fused_tests/crafted_12587.cpp"
_COMMON = "#define FUSED_TEST\n"
_KERNEL = '{\nZONE_SCOPED("INIT")\n}\n    ZONE_SCOPED("TILE_LOOP")\n'


def _ids(common, kernels, file):
    source = common + "".join(kernels.values())
    return {
        (line, marker): _marker_id(file, line, marker)
        for line, marker in _markers(source)
    }


def test_crafted_collision_is_padded_apart():
    assert len(set(_ids(_COMMON, {"math": _KERNEL}, _FILE).values())) == 1

    kernels = separate_marker_ids(_COMMON, {"math": _KERNEL}, _FILE, {})

    ids = _ids(_COMMON, kernels, _FILE)
    assert list(ids) == [(3, "INIT"), (6, "TILE_LOOP")]
    assert len(set(ids.values())) == 2
    # The padding keeps the marker's indentation and only adds a comment.
    assert kernels["math"].split("\n")[3].startswith("    // ")


def test_marker_taken_by_a_shared_source_is_moved():
    taken = {_marker_id(_FILE, 3, "INIT"): ("tests/helpers/src/trisc.cpp", "KERNEL")}

    kernels = separate_marker_ids(_COMMON, {"math": _KERNEL}, _FILE, taken)

    assert (3, "INIT") not in _ids(_COMMON, kernels, _FILE)


def test_distinct_ids_are_left_alone():
    kernels = {"math": _KERNEL}
    assert separate_marker_ids(_COMMON, kernels, "tests/other.cpp", {}) == kernels


def test_ci_collision_case_renders_distinct_ids(monkeypatch, tmp_path):
    # WH perf_fused hit TILE_LOOP (line 96) and UNINIT (line 117) sharing id 29134 in this case's L1_TO_L1 source.
    if get_chip_architecture() != ChipArchitecture.WORMHOLE:
        return
    monkeypatch.setattr(FuserConfig, "ARTEFACTS_DIR", tmp_path, raising=False)
    case = (
        "sfpu_unary__tiles_16x32__dest_acc_True__op1_math1_unpack_to_dest_False"
        "__operand1_format_Float32__operand2_format_Float16_b"
    )
    definition = FuserConfigSchema.load_definition("sfpu_unary")
    config = dict(validated_fuser_configs("sfpu_unary", definition))[case]
    config.global_config.profiler_enabled = True
    config.global_config.perf_run_type = PerfRunType.L1_TO_L1
    config.operand_registry.allocate_l1_addresses()
    test_name = FUSED_TESTS_DIR / f"{case}_L1_TO_L1.cpp"

    source, _ = FusedKernelGenerator(config).render(test_name)

    seen = {}
    for line, marker in _markers(source):
        meta = Profiler._parse_meta(f"LLK_PROFILER:tests/{test_name}:{line}:{marker}")
        Profiler._assert_no_collision(seen, meta)
        seen[meta.id] = meta
    assert {m.marker for m in seen.values()} >= {"INIT", "TILE_LOOP", "UNINIT"}
