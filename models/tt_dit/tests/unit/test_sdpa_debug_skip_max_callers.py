# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Who can turn on `SDPAProgramConfig.debug_skip_max`: only the MiniMax-H3 attention, and only from its env key.

The field makes the ring joint SDPA streaming kernel skip its row max pass, a timing-only arm whose output is not to
be used. Host only: these tests read source files.
"""

import ast
from pathlib import Path

MODELS = Path(__file__).resolve().parents[3]
TT_METAL = MODELS.parent
H3_ATTENTION = MODELS / "tt_dit" / "models" / "transformers" / "minimax_h3" / "attention_minimax_h3.py"
SDPA = TT_METAL / "ttnn" / "cpp" / "ttnn" / "operations" / "transformer" / "sdpa" / "device"
FLAG = "MINIMAX_H3_SDPA_DEBUG_SKIP_MAX"


def test_h3_attention_takes_debug_skip_max_only_from_its_env_key():
    tree = ast.parse(H3_ATTENTION.read_text(), filename=str(H3_ATTENTION))
    flags = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SDPA_DEBUG_SKIP_MAX_FLAG" for t in node.targets)
    ]
    assert flags == [FLAG]
    values = [
        ast.unparse(kw.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "SDPAProgramConfig"
        for kw in node.keywords
        if kw.arg == "debug_skip_max"
    ]
    assert values, "the H3 attention no longer passes debug_skip_max: the timing arm has no switch"
    # Off unless the key reads "1": unset, the comparison is False.
    assert all(value.endswith("os.environ.get(SDPA_DEBUG_SKIP_MAX_FLAG) == '1'") for value in values), values


def test_nothing_else_under_models_names_the_switch():
    here = Path(__file__).resolve()
    others = [
        f"models/{path.relative_to(MODELS)}"
        for path in MODELS.rglob("*.py")
        if path not in (H3_ATTENTION, here)
        and any(w in path.read_text(errors="ignore") for w in ("debug_skip_max", FLAG))
    ]
    assert not others, f"debug_skip_max or its env key is named outside the H3 attention: {others}"


def test_only_the_ring_joint_factory_sets_the_kernel_define():
    setters = sorted(
        path.name for path in SDPA.rglob("*.cpp") if 'defines["SDPA_DEBUG_SKIP_MAX"]' in path.read_text(errors="ignore")
    )
    assert setters == ["ring_joint_sdpa_program_factory.cpp"]
    kernel = (SDPA / "kernels" / "compute" / "compute_streaming.hpp").read_text()
    assert "#ifdef SDPA_DEBUG_SKIP_MAX" in kernel
