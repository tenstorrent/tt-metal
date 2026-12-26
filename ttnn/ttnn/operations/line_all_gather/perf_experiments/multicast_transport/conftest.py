# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from eval.golden_tests._ccl import mesh_fixtures  # noqa: E402

_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
