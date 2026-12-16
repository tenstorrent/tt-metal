# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch


@pytest.fixture(autouse=True)
def torch_threads_all_cpus():
    # The host goldens here are large CPU matmuls; use every CPU for them. Set it per test and restore it,
    # so other tests in the same process keep their own thread count.
    previous = torch.get_num_threads()
    torch.set_num_threads(os.cpu_count() or 1)
    yield
    torch.set_num_threads(previous)
