# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "triage"))

from dispatcher_data import DispatcherData
from inspector_data import InspectorException, InspectorRpcController, InspectorRpcSerialized
from triage import TTTriageError


class Dispatcher(DispatcherData):
    def _load_firmware_elfs(self, build_env, elfs_cache, device):
        self._dm0_elf = Mock()
        self._dm0_elf.get_constant.return_value = 1


def dispatcher(inspector):
    inspector.getAllBuildEnvs = Mock()
    build_env = SimpleNamespace(metalDeviceId=0, buildInfo=SimpleNamespace(dramProgrammableCoresEnabled=False))
    inspector.getAllBuildEnvs.return_value.buildEnvs = [build_env]
    mapping = Mock()
    mapping.get_unique_id.return_value = 42
    checks = Mock(devices=[SimpleNamespace(unique_id=42)])
    return Dispatcher(inspector, {}, checks, mapping)


def test_live_kernel_lookup_never_downloads_all_programs():
    inspector = Mock(spec=InspectorRpcController)
    inspector.getKernel = Mock()
    inspector.getPrograms = Mock(side_effect=AssertionError("unexpected program list request"))
    kernel = SimpleNamespace(watcherKernelId=7)
    inspector.getKernel.return_value.kernel = kernel
    data = dispatcher(inspector)
    assert data.find_kernel(7) is kernel
    inspector.getKernel.side_effect = InspectorException("missing kernel")
    with pytest.raises(TTTriageError):
        data.find_kernel(8)
    inspector.getPrograms.assert_not_called()


def test_saved_kernel_lookup_reads_programs_once():
    inspector = Mock(spec=InspectorRpcSerialized)
    inspector.getPrograms = Mock()
    kernel = SimpleNamespace(watcherKernelId=7)
    inspector.getPrograms.return_value.programs = [SimpleNamespace(kernels=[kernel])]
    data = dispatcher(inspector)
    assert data.find_kernel(7) is kernel
    with pytest.raises(TTTriageError):
        data.find_kernel(8)
    inspector.getPrograms.assert_called_once_with()
