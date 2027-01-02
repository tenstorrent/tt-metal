# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Unit tests for DispatcherData.find_kernel's two sources. These need no hardware: fake Inspector data answers it.

import os
import sys
from types import SimpleNamespace

import pytest

metal_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(metal_home, "tools", "triage"))

from dispatcher_data import DispatcherData
from inspector_data import InspectorRpcController, InspectorUnserializedMethod
from triage import TTTriageError


def _kernel(watcher_kernel_id: int) -> SimpleNamespace:
    return SimpleNamespace(watcherKernelId=watcher_kernel_id)


def _programs(*ids: int) -> SimpleNamespace:
    return SimpleNamespace(programs=[SimpleNamespace(kernels=[_kernel(i) for i in ids])])


class LiveRpc(InspectorRpcController):
    """A live connection that knows kernels 1 and 2; its program list must never be asked for."""

    def __init__(self):
        pass

    def getKernel(self, watcher_kernel_id):
        if watcher_kernel_id not in (1, 2):
            raise RuntimeError("Kernel not found")
        return SimpleNamespace(kernel=_kernel(watcher_kernel_id))

    def getPrograms(self):
        raise AssertionError("the whole program list is read over live RPC")


class Serialized:
    """Serialized data without per-kernel reads; counts how often its program list is read."""

    def __init__(self):
        self.program_reads = 0

    def getKernel(self, watcher_kernel_id):
        raise InspectorUnserializedMethod("getKernel")

    def getPrograms(self):
        self.program_reads += 1
        return _programs(1, 2)


def _dispatcher(inspector_data) -> DispatcherData:
    dispatcher = object.__new__(DispatcherData)
    dispatcher.inspector_data = inspector_data
    dispatcher._kernels = None
    dispatcher.use_rpc_kernel_find = True
    return dispatcher


def test_live_rpc_reads_kernels_one_by_one_and_never_the_program_list():
    dispatcher = _dispatcher(LiveRpc())
    assert dispatcher.find_kernel(2).watcherKernelId == 2
    for missing in (-1, 7):
        message = f"Kernel {missing} not found"
        with pytest.raises(TTTriageError, match=message):  # allow-pytest.raises: no expect_error fixture
            dispatcher.find_kernel(missing)


def test_serialized_data_reads_the_program_list_once():
    data = Serialized()
    dispatcher = _dispatcher(data)
    assert [dispatcher.find_kernel(i).watcherKernelId for i in (1, 2, 1)] == [1, 2, 1]
    with pytest.raises(TTTriageError, match="Kernel 7 not found"):  # allow-pytest.raises: no expect_error fixture
        dispatcher.find_kernel(7)
    assert data.program_reads == 1
