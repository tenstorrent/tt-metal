# SPDX-License-Identifier: Apache-2.0
"""Post-reset health check (run by devjob.sh under its lock): open the 1x2 mesh with fabric and close it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402

md = open_q4_mesh(0)
print("OPEN OK", md.get_num_devices())
ttnn.close_mesh_device(md)
