# kz2c_drv.py: t840's driver (tt-project/t840/test_t840_profile.py, imported unchanged: cases, traced timing, the
# profiler read-out per case) with one change: every sparse_ring_sdpa call also gets `block_counts`, as the pipeline's
# local attention passes them (attention_minimax_h3.py `_sparse_attention`). KZ2C_PLAN = the npz of kz2c-mask.py
# (its `counts`, [S * nb], go to the device replicated, uint32 row-major, as pipeline_minimax_h3_flash.py uploads them).
# Run by kz2c-job.sh with T767_ROWS=10240 T767_LOGICAL_N=81920 T767_CASES=kept-hifi:sol:<the same npz>.
import os
import sys

import numpy as np
import torch

import ttnn

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t840")
from test_t840_profile import runtime, test_t767_profile  # noqa: E402,F401 (the fixture and the test, collected here)

_PLAN = os.environ["KZ2C_PLAN"]
_op = ttnn.transformer.sparse_ring_sdpa
_counts = {}


def _with_counts(*args, **kwargs):
    mesh = kwargs["mesh_device"]
    if id(mesh) not in _counts:  # uploaded at the case's first (untraced) call, before the trace capture
        c = torch.from_numpy(np.load(_PLAN)["counts"].astype(np.int32)).reshape(1, 1, 1, -1)
        _counts[id(mesh)] = ttnn.from_torch(
            c,
            device=mesh,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
    kwargs.setdefault("block_counts", _counts[id(mesh)])
    return _op(*args, **kwargs)


ttnn.transformer.sparse_ring_sdpa = _with_counts
