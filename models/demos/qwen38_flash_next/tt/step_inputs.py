# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent host-made inputs of a model step (traceable prefill steps).

A step's ops read every value the host makes for it (token ids, RoPE rows, n-gram embeddings, index rows, masks,
one-hot picks) from a persistent device buffer, written in place before the step runs. The ops then do not depend on
those values, so one captured trace replays for every step of the same key, with the next step's values written into
the same buffers (StepInputs.write_recorded).

MeshInputs: the buffers of a mesh, one per (name, shape, dtype, layout, placement). StepInputs: a step's view of them
(mixed into row_split.RowSplitStep and slots.SlotPass): input() writes a value once per step and records how to make it,
so a replay of another step can write its own.

Placements (the host value's leading dims -> each chip's tensor):
- "rows": host [rows, *rest] -> mesh row r's chips hold [1, *rest] (row-sharded, replicated across the columns),
- "chips": host [rows, cols, *rest] -> chip (r, c) holds [1, 1, *rest] (slots.per_chip),
- "replicate": host [*shape] -> every chip holds it.
"""

import time

import torch

import ttnn


class MeshInputs:
    def __init__(self, mesh):
        self.mesh = mesh
        self.buffers = {}  # (name, shape, dtype, layout, placement) -> persistent device buffer
        self.written = {}  # name -> [writes, host seconds]: the host -> device writes (write(), not the look-ups)

    def mapper(self, placement):
        shape = tuple(self.mesh.shape)
        if placement == "rows":
            return ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=shape, dims=(0, None))
        if placement == "chips":
            return ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=shape, dims=(0, 1))
        assert placement == "replicate", placement
        return ttnn.ReplicateTensorToMesh(self.mesh)

    def upload(self, host, dtype, layout, placement, device=True):
        """host -> a new device tensor (device=False: the host-side multi-device tensor, for an in-place copy)."""
        placed = dict(device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) if device else {}
        return ttnn.from_torch(host, dtype=dtype, layout=layout, mesh_mapper=self.mapper(placement), **placed)

    def write(self, name, host, dtype, layout=ttnn.TILE_LAYOUT, placement="rows", write=True):
        """host into its persistent buffer: an in-place host -> device copy when the buffer exists, else the buffer is
        allocated (the first run of a new step key, which ensure_warm treats as a new program variant: no trace exists
        then). write=False: only look the buffer up (a trace capture; it must exist). -> (buffer, key)."""
        host = torch.as_tensor(host)
        key = (name, tuple(host.shape), dtype, layout, placement)
        buf = self.buffers.get(key)
        if not write:
            assert buf is not None, f"step input {key} captured before an eager run wrote it"
            return buf, key
        start = time.perf_counter()
        if buf is None:
            buf = self.buffers[key] = self.upload(host, dtype, layout, placement)
        else:
            ttnn.copy_host_to_device_tensor(self.upload(host, dtype, layout, placement, device=False), buf)
        count = self.written.setdefault(name, [0, 0.0])
        count[0] += 1
        count[1] += time.perf_counter() - start
        return buf, key

    def retain(self, keys):
        """Free every buffer whose key is not in keys (e.g. the ones live traces read)."""
        for key in [k for k in self.buffers if k not in keys]:
            ttnn.deallocate(self.buffers.pop(key))

    def free(self):
        self.retain(set())


class StepInputs:
    """Mixin: a step's persistent inputs. The step provides input_store (MeshInputs), capturing (bool: recorded into
    a trace; inputs are looked up, not written), recorded ({}) and _inputs ({})."""

    def input(self, name, make_host, dtype, layout=ttnn.TILE_LAYOUT, placement="rows"):
        """A step input shared by the layers: make_host(step) -> its host value, written once per step into the
        persistent buffer of that name and shape. Callers must not free the buffer. make_host must depend on the step
        only through its argument (and on state the replay leaves as the eager step saw it): a replay writes the input
        of another step of the same key with it (write_recorded)."""
        if name not in self._inputs:
            buf, key = self.input_store.write(
                name, make_host(self), dtype, layout, placement=placement, write=not self.capturing
            )
            self._inputs[name] = buf
            self.recorded[name] = (make_host, dtype, layout, placement, key)
        return self._inputs[name]

    def write_recorded(self, recorded):
        """Before a trace replay: write this step's values of a captured step's inputs (its `recorded`) into the
        buffers the trace reads."""
        for name, (make_host, dtype, layout, placement, key) in recorded.items():
            _, now = self.input_store.write(name, make_host(self), dtype, layout, placement=placement)
            assert now == key, f"step input {name}: buffer {now} is not the captured {key}"

    def close_inputs(self):
        self._inputs.clear()


def recorded_keys(recorded):
    """The input buffer keys a recorded step reads."""
    return {key for (*_, key) in recorded.values()}
