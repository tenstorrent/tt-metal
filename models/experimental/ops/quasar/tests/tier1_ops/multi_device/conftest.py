# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Local conftest for the generated tier-1 multi-device op tests (none fit the emulator: it is single-device).

Registers the ``emulator`` marker only. Which cases carry it is decided when the cases are parametrized
(``graph_case.case_params`` -> ``graph_case.fits_emulator``), from the case data: single device, small
inputs, every core the record names inside the 2-node emulator's 2x1 grid. The ``ttnn_mesh_device``
fixture is the shared one in ``models/experimental/ops/quasar/tests/conftest.py``.

    pytest models/experimental/ops/quasar/tests/tier1_ops/multi_device -m emulator
"""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "emulator: tier-1 op case that fits the 2-node Quasar emulator (single device, small, 2x1 grid)",
    )
