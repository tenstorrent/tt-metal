# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixed independent prompt for the GLM-5.3 long prefill comparison."""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch

PYTORCH_WINDOWS = (11, 25, 50, 100, 196)
# glm-5.3/pytorch_1m.npy in the sparse SDPA input archive.
PYTORCH_SHA256 = "9dd81ffc7956ab4da0da27fbaa644103850ca3fbb300688c270ffa9bae6924ed"


def load_pytorch_ids(path: str | Path) -> torch.Tensor:
    """Verify the archive bytes before loading the first 196 complete probe chunks."""
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("GLM53_PYTORCH_IDS must be an absolute path")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PYTORCH_SHA256:
        raise ValueError(f"Unexpected GLM-5.3 PyTorch prompt SHA-256 in {path}")
    ids = np.load(io.BytesIO(data), allow_pickle=False)
    assert ids.shape == (1026211,) and ids.dtype == np.uint32
    return torch.from_numpy(ids[: PYTORCH_WINDOWS[-1] * 5120].astype(np.int64))
