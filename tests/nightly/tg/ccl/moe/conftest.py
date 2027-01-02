# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch


def torch_thread_budget():
    # The CPUs this process may run on (os.cpu_count() ignores affinity), capped by OMP_THREAD_LIMIT:
    # asking for more threads than that can give wrong CPU bfloat16 matmuls on some torch builds.
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    limit = os.environ.get("OMP_THREAD_LIMIT", "").strip()
    if limit.isdecimal() and int(limit) > 0:
        cpus = min(cpus, int(limit))
    return max(1, cpus)


@pytest.fixture(autouse=True)
def torch_threads_for_goldens():
    # The host goldens here are large CPU matmuls; use every allowed CPU for them. Set it per test and restore
    # it, so other tests in the same process keep their own thread count.
    previous = torch.get_num_threads()
    torch.set_num_threads(torch_thread_budget())
    yield
    torch.set_num_threads(previous)
