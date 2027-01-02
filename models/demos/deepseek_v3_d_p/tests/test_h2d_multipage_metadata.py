# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""H2DStreamService metadata larger than one socket page, on device.

A service of SP rows of uint32 ids (the prefill runner's shape: one row per chip of the SP axis, replicated on the
other) with metadata of several sizes: one that fits the socket page (the one-page path, unchanged), and sizes that
take 2 pages, several pages with a partial last page, and the 64 KiB bound. Every forward's ids and metadata must reach
every chip: each chip's metadata, drained by inbound_socket_service_sync, is read back and compared byte for byte with
what was sent. Enough forwards run for the host FIFO (8 pages) to wrap. The pusher is the service itself, the service
with parallel host push, or a connector in another process (H2DStreamService.connect).

    pytest models/demos/deepseek_v3_d_p/tests/test_h2d_multipage_metadata.py   # 8 chips: 4x2 and 2x4
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params

SP_AXIS = 0
CHUNK = 2560  # ids per forward over the SP axis
FORWARDS = 12
WORKER_CORES = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))
MAX_MULTI_PAGE_METADATA = 64 * 1024  # kMaxMultiPageMetadataBytes in h2d_socket_service.cpp


def _page_bytes(sp: int) -> int:
    return CHUNK // sp * 4


def _metadata_sizes(sp: int) -> dict:
    """Metadata sizes (multiples of 4 B) by id: one page, two whole pages, several with a partial last, the bound."""
    page = _page_bytes(sp)
    return {
        "one-page": 64,
        "two-pages": 2 * page,
        "partial-last-page": 5 * page + 12,
        "64KiB": MAX_MULTI_PAGE_METADATA,
    }


def _ids(sp: int, f: int) -> np.ndarray:
    """A forward's [sp, 1, row] uint32 ids, distinct per forward and row."""
    row = CHUNK // sp
    return (np.arange(sp * row, dtype=np.uint32) + np.uint32(f * 100_000)).reshape(sp, 1, row)


def _metadata(size: int, f: int) -> bytes:
    """A forward's metadata: seeded bytes, so every page and forward differs."""
    return np.random.default_rng(f).integers(0, 256, size=size, dtype=np.uint8).tobytes()


def _service(mesh_device, metadata_size: int, parallel: bool = False):
    sp = mesh_device.shape[SP_AXIS]
    placements = [ttnn.PlacementReplicate(), ttnn.PlacementReplicate()]
    placements[SP_AXIS] = ttnn.PlacementShard(0)
    spec = ttnn.TensorSpec(
        shape=ttnn.Shape([sp, 1, CHUNK // sp]),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    return ttnn.H2DStreamService(
        mesh_device=mesh_device,
        global_spec=spec,
        fifo_size_bytes=8 * _page_bytes(sp),
        max_socket_page_size_bytes=_page_bytes(sp),
        mapper=ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig(placements=placements)),
        worker_cores=WORKER_CORES,
        metadata_size_bytes=metadata_size,
        parallel_host_push=parallel,
    )


_CONNECTOR = textwrap.dedent(
    """
    import sys
    import numpy as np
    import ttnn

    service_id, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    data = np.load(path)
    service = ttnn.H2DStreamService.connect(service_id, timeout_ms=60_000)
    for f in range(n):
        service.forward_to_tensor_bytes(data[f"ids{f}"], metadata=data[f"meta{f}"].tobytes())
    service.barrier()
    print("connector pushed", n)
    """
)

_MESHES = [
    pytest.param(
        (4, 2),
        fabric2d_device_params(),
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 2), topology="mesh-4x2"),
        id="4x2",
    ),
    pytest.param(
        (2, 4),
        fabric2d_device_params(),
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
        id="2x4",
    ),
]


@pytest.mark.parametrize("pusher", ["owner", "owner-parallel", "connector"])
@pytest.mark.parametrize("size_id", ["one-page", "two-pages", "partial-last-page", "64KiB"])
@pytest.mark.parametrize("mesh_device, device_params", _MESHES, indirect=True)
def test_every_chip_drains_the_metadata_that_was_sent(mesh_device, size_id, pusher, tmp_path):
    sp = mesh_device.shape[SP_AXIS]
    size = _metadata_sizes(sp)[size_id]
    assert (size <= _page_bytes(sp)) == (size_id == "one-page")
    service = _service(mesh_device, size, parallel=pusher == "owner-parallel")
    assert service.metadata_size_bytes() == size
    sent = [_metadata(size, f) for f in range(FORWARDS)]

    proc = None
    if pusher == "connector":
        service_id = f"h2d_multipage_meta_{os.getpid()}_{size}_{sp}"
        service.export_descriptor(service_id)
        data = tmp_path / "forwards.npz"
        np.savez(
            data,
            **{f"ids{f}": _ids(sp, f) for f in range(FORWARDS)},
            **{f"meta{f}": np.frombuffer(m, np.uint8) for f, m in enumerate(sent)},
        )
        script = tmp_path / "connector.py"
        script.write_text(_CONNECTOR)
        proc = subprocess.Popen(
            [sys.executable, str(script), service_id, str(data), str(FORWARDS)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    num_devices = mesh_device.get_num_devices()
    cols = mesh_device.shape[1]
    try:
        for f, meta in enumerate(sent):
            if proc is None:
                service.forward_to_tensor_bytes(_ids(sp, f), metadata=meta)
            tt_ids, tt_meta = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                service, metadata_size_bytes=size
            )
            got = ttnn.to_torch(tt_meta, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            got = got.reshape(num_devices, -1).to(torch.int64) & 0xFFFFFFFF
            for d, row in enumerate(got):
                raw = row.numpy().astype(np.uint32).tobytes()
                assert raw == meta, f"forward {f}: chip {d} metadata differs from what was sent"
            ids = ttnn.to_torch(tt_ids, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            ids = ids.reshape(num_devices, -1).to(torch.int64) & 0xFFFFFFFF
            want = _ids(sp, f).reshape(sp, -1).astype(np.int64)
            for d in range(num_devices):
                coord = (d // cols, d % cols)
                assert np.array_equal(ids[d].numpy(), want[coord[SP_AXIS]]), f"forward {f}: chip {d} ids"
            ttnn.deallocate(tt_ids)
            ttnn.deallocate(tt_meta)
        if proc is not None:
            out, _ = proc.communicate(timeout=120)
            print(out)
            assert proc.returncode == 0, "the connector failed; its output is above"
        else:
            service.barrier()
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    del service


@pytest.mark.parametrize("mesh_device, device_params", _MESHES[:1], indirect=True)
def test_metadata_over_the_bound_is_rejected(mesh_device, expect_error):
    """Metadata over one socket page and over 64 KiB is rejected at construction."""
    with expect_error(RuntimeError, "bound on metadata sent as several socket pages"):
        _service(mesh_device, MAX_MULTI_PAGE_METADATA + 4)
