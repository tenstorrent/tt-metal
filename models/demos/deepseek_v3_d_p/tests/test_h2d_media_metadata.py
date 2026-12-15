# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The first rank's H2D metadata with media refs, on device: the H2DStreamService the prefill runner builds
(build_h2d_service: SP rows of ids, one worker core) and the drain it runs (inbound_socket_service_sync), at one chunk
a forward of Mistral Large 4's 2560 tokens.

At PREFILL_MEDIA_MAX_REFS=1280 (mistral_large_4_4x4_media.json) the metadata is 56,336 B, far more than one socket
page (2560 / SP ids of 4 B), so the service sends it as several trailing pages. Every forward's ids and metadata must
reach every chip: each chip's drained metadata is read back and decoded to the refs that were sent. The forwards
mix the most refs, a few, none and a shutdown sentinel, enough of them for the host FIFO (8 pages) to wrap many
times. The pusher is the service itself, the service with parallel host push, or a connector in another process
(H2DStreamService.connect, as prefill_producer.py pushes). A cap that fits one page (57) runs the unchanged
one-page path.

    pytest models/demos/deepseek_v3_d_p/tests/test_h2d_media_metadata.py   # 8 chips: 4x2 and 2x4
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
from models.demos.common.prefill.prefill_chunk import (
    SHUTDOWN_WORD,
    MediaRef,
    PrefillChunk,
    decode_forward_metadata,
    decode_media_refs,
    metadata_size_bytes,
    pack_forward_metadata,
    sentinel_metadata,
)
from models.demos.common.prefill.runners.runner_utils import (
    SP_AXIS,
    axis_mapper_config,
    build_h2d_service,
    h2d_row_len,
    make_h2d_spec,
)
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params

CHUNK = 2560
WORKER_CORES = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))  # prefill_runner.SYNC_WORKER_CORES


def _refs(n: int, seed: int) -> list:
    """``n`` one-token lines at every other position of the chunk, each under its own key (n <= CHUNK / 2)."""
    rng = np.random.default_rng(seed)
    keys = rng.integers(0, 256, size=(n, 32), dtype=np.uint8)
    return [MediaRef(0, 2 * i, 2 * i + 1, bytes(keys[i])) for i in range(n)]


def _forwards(max_refs: int) -> list:
    """(chunk, refs, metadata bytes) per forward: the most refs, a few, none, the most again, then shutdown."""
    out = []
    for f, n in enumerate([max_refs, 3, 0, max_refs, max_refs // 2, 1]):
        chunk = PrefillChunk(f + 1, f * CHUNK, (f + 1) * CHUNK)
        refs = _refs(n, f)
        out.append((chunk, refs, pack_forward_metadata([chunk], 1, refs, max_refs)))
    shutdown = PrefillChunk(SHUTDOWN_WORD, SHUTDOWN_WORD, SHUTDOWN_WORD)
    out.append((shutdown, [], sentinel_metadata(SHUTDOWN_WORD, 1, max_refs)))
    return out


def _ids(sp: int, f: int) -> np.ndarray:
    """A forward's [sp, 1, row] uint32 ids, distinct per forward and row."""
    row = h2d_row_len(CHUNK, sp)
    return (np.arange(sp * row, dtype=np.uint32) + np.uint32(f * 100_000)).reshape(sp, 1, row)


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


@pytest.mark.parametrize("pusher", ["owner", "owner-parallel", "connector"])
@pytest.mark.parametrize("max_refs", [57, 1280], ids=["one-page-57", "pages-1280"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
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
    ],
    indirect=True,
)
def test_every_chip_drains_the_refs_that_were_sent(mesh_device, max_refs, pusher, tmp_path):
    mesh_shape = tuple(mesh_device.shape)
    sp = mesh_shape[SP_AXIS]
    meta_bytes = metadata_size_bytes(1, max_refs)
    page = h2d_row_len(CHUNK, sp) * 4
    assert (meta_bytes <= page) == (max_refs == 57), (meta_bytes, page)
    forwards = _forwards(max_refs)

    mapper_config = axis_mapper_config(ttnn.PlacementShard(0), ttnn.PlacementReplicate(), SP_AXIS)
    if pusher == "owner-parallel":
        # build_h2d_service's arguments, with the host push fanned out over worker threads.
        service = ttnn.H2DStreamService(
            mesh_device=mesh_device,
            global_spec=make_h2d_spec(mesh_shape, CHUNK),
            fifo_size_bytes=8 * page,
            max_socket_page_size_bytes=page,
            mapper=ttnn.create_mesh_mapper(mesh_device, mapper_config),
            worker_cores=WORKER_CORES,
            metadata_size_bytes=meta_bytes,
            parallel_host_push=True,
        )
    else:
        service = build_h2d_service(
            mesh_device,
            global_spec=make_h2d_spec(mesh_shape, CHUNK),
            mapper_config=mapper_config,
            worker_cores=WORKER_CORES,
            metadata_size_bytes=meta_bytes,
        )
    assert service.metadata_size_bytes() == meta_bytes

    proc = None
    if pusher == "connector":
        service_id = f"h2d_media_meta_{os.getpid()}_{max_refs}_{sp}"
        service.export_descriptor(service_id)
        data = tmp_path / "forwards.npz"
        np.savez(
            data,
            **{f"ids{f}": _ids(sp, f) for f in range(len(forwards))},
            **{f"meta{f}": np.frombuffer(m, np.uint8) for f, (_, _, m) in enumerate(forwards)},
        )
        script = tmp_path / "connector.py"
        script.write_text(_CONNECTOR)
        proc = subprocess.Popen(
            [sys.executable, str(script), service_id, str(data), str(len(forwards))],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    try:
        for f, (chunk, refs, meta) in enumerate(forwards):
            if proc is None:
                service.forward_to_tensor_bytes(_ids(sp, f), metadata=meta)
            tt_ids, tt_meta = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
                service, metadata_size_bytes=meta_bytes
            )
            # Every chip's metadata, one row each: the bytes sent, so the chunk record and refs decode as sent.
            got = ttnn.to_torch(tt_meta, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            got = got.reshape(mesh_device.get_num_devices(), -1).to(torch.int64) & 0xFFFFFFFF
            for d, row in enumerate(got):
                raw = row.to(torch.int64).numpy().astype(np.uint32).tobytes()
                assert raw == meta, f"forward {f}: chip {d} metadata differs from what was sent"
                if not chunk.is_sentinel:
                    words = np.frombuffer(raw, np.int32).tolist()
                    assert decode_forward_metadata(words, 1) == [chunk]
                    assert decode_media_refs(raw, 1, max_refs) == refs, f"forward {f}: chip {d} refs"
            # The ids: each SP row on every chip of its row of the mesh.
            ids = ttnn.to_torch(tt_ids, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            ids = ids.reshape(mesh_device.get_num_devices(), -1).to(torch.int64) & 0xFFFFFFFF
            want = _ids(sp, f).reshape(sp, -1).astype(np.int64)
            for d in range(mesh_device.get_num_devices()):
                coord = (d // mesh_shape[1], d % mesh_shape[1])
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
