# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Unit tests of how triage reads Inspector data that no hang app has: programs that take more than the 64 MiB that Cap'n
# Proto allows in a message, so that Inspector returns them in pages, and files that are cut short. They need no
# hardware.

import asyncio
import os
import queue
import sys
import threading

import pytest

metal_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
triage_home = os.path.join(metal_home, "tools", "triage")
sys.path.insert(0, triage_home)

import capnp
import inspector_capnp
from inspector_data import InspectorException, InspectorRpcController, InspectorRpcSerialized, read_kernel_args

Inspector = inspector_capnp.capnp_scheme.Inspector

# Nine pages of 8 MiB. Program ids have gaps, because programs get destroyed.
PROGRAM_IDS = list(range(0, 90, 5))
PROGRAMS_PER_PAGE = 2
KERNEL_PATH = "x" * (4 * 2**20)


def get_page(first_program_id: int) -> dict:
    """The page of getPrograms that starts at a program."""
    start = PROGRAM_IDS.index(first_program_id)
    end = start + PROGRAMS_PER_PAGE
    return {
        "programs": [{"programId": i, "kernels": [{"path": KERNEL_PATH}]} for i in PROGRAM_IDS[start:end]],
        "nextProgramId": PROGRAM_IDS[end] if end < len(PROGRAM_IDS) else 0,
    }


def check_programs(inspector_data) -> None:
    programs = inspector_data.getPrograms().programs
    assert [program.programId for program in programs] == PROGRAM_IDS
    # Scripts can look at the same program for every core. Cap'n Proto counts each time against its limit for a message.
    for _ in range(20):
        assert programs[0].kernels[0].path == KERNEL_PATH


class InspectorServer(Inspector.Server):
    async def getPrograms(self, firstProgramId, _context, **kwargs):
        page = get_page(firstProgramId)
        _context.results.programs = page["programs"]
        _context.results.nextProgramId = page["nextProgramId"]


@pytest.fixture
def inspector_port():
    """The port of an RPC server with the programs."""
    started = queue.Queue()

    async def serve():
        async def on_connect(stream):
            await capnp.TwoPartyServer(stream, bootstrap=InspectorServer()).on_disconnect()

        stop = asyncio.Event()
        async with await capnp.AsyncIoStream.create_server(on_connect, "127.0.0.1", 0) as server:
            started.put((server.sockets[0].getsockname()[1], asyncio.get_running_loop(), stop))
            await stop.wait()

    thread = threading.Thread(target=lambda: asyncio.run(capnp.run(serve())), daemon=True)
    thread.start()
    port, loop, stop = started.get(timeout=30)
    yield port
    loop.call_soon_threadsafe(stop.set)
    thread.join(timeout=30)


def test_programs_over_rpc(inspector_port):
    inspector_data = InspectorRpcController("127.0.0.1", inspector_port)
    try:
        check_programs(inspector_data)
    finally:
        inspector_data.stop()


@pytest.fixture
def programs_file(tmp_path):
    """The programs in a file like the one that Metal saves: one message for each page."""
    results = capnp.lib.capnp._StructModule(Inspector.schema.methods["getPrograms"].result_type, "GetProgramsResults")
    path = tmp_path / "getPrograms.capnp.bin"
    with open(path, "wb") as f:
        for first_program_id in PROGRAM_IDS[::PROGRAMS_PER_PAGE]:
            f.write(results.new_message(**get_page(first_program_id)).to_bytes())
    return path


def test_programs_from_file(programs_file):
    check_programs(InspectorRpcSerialized(str(programs_file.parent)))


@pytest.mark.parametrize("pages", [0, 0.5, 1, 1.5])
def test_incomplete_programs_file(programs_file, pages):
    """Must not abort triage, as pycapnp can when it reads such a file."""
    page_size = programs_file.stat().st_size * PROGRAMS_PER_PAGE // len(PROGRAM_IDS)
    os.truncate(programs_file, int(pages * page_size))
    with pytest.raises(InspectorException):  # allow-pytest.raises: no expect_error fixture
        InspectorRpcSerialized(str(programs_file.parent)).getPrograms()


def test_incomplete_kernel_args_file(tmp_path):
    names = [f"some_named_compile_time_arg_{i}" for i in range(2500)]
    args = inspector_capnp.KernelArgs.new_message(compileTimeArgs=[{"name": name} for name in names]).to_bytes()
    path = tmp_path / inspector_capnp.kernelArgsFileName
    path.write_bytes(args)
    assert [arg.name for arg in read_kernel_args(str(tmp_path)).compileTimeArgs] == names

    path.write_bytes(args[:-8])
    with pytest.raises(InspectorException):  # allow-pytest.raises: no expect_error fixture
        read_kernel_args(str(tmp_path))

    path.unlink()
    with pytest.raises(InspectorException):  # allow-pytest.raises: no expect_error fixture
        read_kernel_args(str(tmp_path))
