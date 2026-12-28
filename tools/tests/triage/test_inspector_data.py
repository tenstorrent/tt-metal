# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Unit tests of how triage reads Inspector data that no hang app has. They need no hardware.

import os
import sys

import pytest

metal_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
triage_home = os.path.join(metal_home, "tools", "triage")
sys.path.insert(0, triage_home)

import capnp
import inspector_capnp
from inspector_data import InspectorException, InspectorRpcController, InspectorRpcSerialized, read_kernel_args

GetProgramsResults = capnp.lib.capnp._StructModule(
    inspector_capnp.capnp_scheme.Inspector.schema.methods["getPrograms"].result_type, "GetProgramsResults"
)

# Inspector returns the programs in pages. By the first program id of the page:
PAGES = {
    0: GetProgramsResults.new_message(programs=[{"programId": 0}, {"programId": 2}], nextProgramId=5),
    5: GetProgramsResults.new_message(programs=[{"programId": 5}], nextProgramId=0),
}


def check_programs(results) -> None:
    assert [program.programId for program in results.programs] == [0, 2, 5]


def test_live_program_pages():
    class Controller:
        def __getattr__(self, name):
            return lambda first_program_id=0: PAGES[first_program_id]

    check_programs(InspectorRpcController.getPrograms(Controller()))


def test_saved_program_pages(tmp_path):
    (tmp_path / "getPrograms.capnp.bin").write_bytes(b"".join(page.to_bytes() for page in PAGES.values()))
    check_programs(InspectorRpcSerialized(str(tmp_path)).getPrograms())


def test_missing_kernel_args_file(tmp_path):
    """The kernel cache can be gone when saved data is read. Triage then shows N/A."""
    with pytest.raises(InspectorException):  # allow-pytest.raises: no expect_error fixture
        read_kernel_args(str(tmp_path))
