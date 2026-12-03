# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41: deepseek_v41_flash_d_p's forks, made for and tested with deepseek_v41_flash_d_p only (ttnn/ttnn/bringup/INDEX.md, section
ds41). No other model calls them; another model that needs one copies it (fork_op.py --from).

The C++ forks bind into the nanobind submodule ttnn._ttnn.operations.bringup.ds41 (namespace_nanobind.cpp) and ttnn's
auto-registration attaches them here as ttnn.bringup.ds41.<op>. The Python forks (a ProgramDescriptor op in a
subfolder) are listed in PYTHON_OPS: ``ttnn.bringup.ds41.<name>`` loads the subfolder on first use and registers the
function as a ttnn operation of that name. Nothing here imports at ``import ttnn`` time.
"""

NAMESPACE = "ds41"
MODEL = "deepseek_v41_flash_d_p"

# python name -> (fork folder in this namespace, function in its package)
PYTHON_OPS = {
    # BEGIN PYTHON OPS (fork_op.py)
    # bf16 TILE rows -> 320 B bfloat4_b / 576 B bfloat8_b row records, SFPU-rounded to nearest even (compressed / window
    # KV); still Python ProgramDescriptor programs (rule 21: DS.4 ports them)
    "ckv_bfp4": ("bfp_pack", "ckv_bfp4"),
    # bf16 TILE -> bfloat4_b / bfloat8_b TILE rounded to nearest even (index keys / query)
    "bfp_round": ("bfp_pack", "bfp_round"),
    # END PYTHON OPS (fork_op.py)
}


def __getattr__(name):
    if name not in PYTHON_OPS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    import ttnn

    folder, fn = PYTHON_OPS[name]
    function = getattr(importlib.import_module(f"{__name__}.{folder}"), fn)
    op = ttnn.register_python_operation(name=f"{__name__}.{name}")(function)
    globals()[name] = op
    return op
