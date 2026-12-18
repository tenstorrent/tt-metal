# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The ttnn unit-test helpers copied out of model packages must stay equal to those sources."""

import ast
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[4]

# copy path, source path, names defined in both
_COPIES = (
    (
        "tests/ttnn/unit_tests/operations/llama_galaxy_fixtures.py",
        "models/demos/llama3_70b_galaxy/tt/model_config.py",
        (
            "PREFETCHER_NOC1_GRID",
            "PREFETCHER_NOC1_GRID_BH",
            "num_to_coregrid",
            "set_tg_attention_config",
            "_get_core_ranges_blackhole",
            "get_core_ranges",
        ),
    ),
    (
        "tests/ttnn/unit_tests/operations/llama_galaxy_fixtures.py",
        "models/demos/llama3_70b_galaxy/tests/all_reduce_core_ranges.py",
        ("SUB_DEVICE_CRS",),
    ),
    (
        "tests/ttnn/unit_tests/operations/experimental/fabric_topology.py",
        "models/demos/deepseek_v3_d_p/tt/tt_ccl.py",
        (
            "_FABRIC_PER_AXIS_TOPOLOGY",
            "per_axis_topology",
            "_determine_device_name",
            "get_num_links",
            "_fabric_wraps_axis",
            "_live_links_on_axis",
        ),
    ),
    (
        "tests/ttnn/unit_tests/operations/experimental/device_determinism.py",
        "models/demos/deepseek_v3_d_p/tests/measure/determinism.py",
        (
            "deterministic_input",
            "device_mismatch_marker",
            "merge_device_mismatch_markers",
            "fold_mismatches",
            "marker_chips",
            "device_mismatch_marker_is_set",
            "mismatch_report",
        ),
    ),
    (
        "tests/ttnn/unit_tests/operations/high_power.py",
        "models/demos/deepseek_v3_d_p/utils/smbus_telemetry.py",
        ("get_smbus_telemetry", "get_tdp_limit_max", "is_high_power", "require_high_power"),
    ),
    (
        "tests/ttnn/unit_tests/operations/fused/sdxl_group_norm_cases.py",
        "models/demos/stable_diffusion_xl_base/tests/sdxl_group_norm.py",
        ("run_sdxl_base_group_norm_test", "run_sdxl_base_group_norm", "run_sdxl_base_group_norm_negative_mask"),
    ),
    (
        "tests/ttnn/unit_tests/operations/experimental/test_attn_res_determinism.py",
        "models/demos/deepseek_v3_d_p/tt/attn_res/attn_res.py",
        ("STATS_FIDELITY",),
    ),
)


def _node(path, name):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value
    raise AssertionError(f"{name} is not defined in {path}")


def _load_value(path, name, globals_=None):
    node = _node(path, name)
    if not isinstance(node, ast.FunctionDef):
        node = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=node)
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = dict(globals_ or {})
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize(
    "copy_rel, source_rel, names",
    _COPIES,
    ids=[f"{Path(copy).name}-vs-{Path(source).stem}" for copy, source, _names in _COPIES],
)
def test_copied_helper_matches_source(copy_rel, source_rel, names):
    copy_path = _REPO / copy_rel
    source_path = _REPO / source_rel
    for name in names:
        copy_dump = ast.dump(_node(copy_path, name), include_attributes=False)
        source_dump = ast.dump(_node(source_path, name), include_attributes=False)
        assert copy_dump == source_dump, f"{name} in {copy_rel} drifted from {source_rel}"


def test_prefetcher_blackhole_mapping_matches_yaml():
    copy = _REPO / "tests/ttnn/unit_tests/operations/transformers/prefetcher_bh_mapping.py"
    loaded = yaml.safe_load((_REPO / "models/ttt_compat/tt/prefetcher/prefetcher_config.yaml").read_text())
    copy_mapping = _load_value(copy, "generate_sender_receiver_mapping", {"ARCH_CONFIG": loaded})
    model_mapping = _load_value(
        _REPO / "models/ttt_compat/tt/prefetcher.py",
        "generate_sender_receiver_mapping",
        {"ARCH_CONFIG": loaded},
    )
    assert copy_mapping(8) == model_mapping(8)
