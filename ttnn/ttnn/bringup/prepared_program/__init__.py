# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""RETIRED (deepseek_v41_flash_d_p P1.8, owner 2026-12-01): the prepared-program mechanism (ttnn.bringup.prepare_program
/ run_prepared, its C++ op) is removed; Python-built programs migrate to native C++ ops.

What is left is an import alias, nothing prepared: ``generic_op`` IS main's ``ttnn.generic_op``. It stays only because
modules outside the bring-up's paths still import ``ttnn.bringup.prepared_program.generic_op`` at module load
(models/demos/deepseek_v3_d_p/tt/moe/tt_k3_token_split_moe.py, models/demos/moe_block/tt/tail_a2a.py; and the
combine_rf example copy): they keep importing and run on main's plain generic_op. Delete this folder when they import
ttnn.generic_op themselves (README.md)."""

import ttnn


def generic_op(io_tensors, mesh_program_descriptor):
    """main's ttnn.generic_op(io_tensors, mesh_program_descriptor) (P1.8: no prepared dispatch any more)."""
    return ttnn.generic_op(io_tensors, mesh_program_descriptor)


def clear():
    """(no cache any more)"""
