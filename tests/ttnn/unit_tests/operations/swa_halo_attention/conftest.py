# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""swa_halo_attention unit tests.

swa_halo_attention is a multi-chip (fabric) op: every test opens the LoudBox 2x4 mesh through the root
conftest's `mesh_device` fixture, parametrized per module with `device_params` (fabric_config) and
`mesh_device` ((2, 4)). The single-device `use_module_device` marker does not apply to `mesh_device`, so —
like eval/golden_tests/swa_halo_attention/conftest.py — there is deliberately no pytest_collection_modifyitems
hook and no local `device` / `mesh_device` fixture here.
"""
