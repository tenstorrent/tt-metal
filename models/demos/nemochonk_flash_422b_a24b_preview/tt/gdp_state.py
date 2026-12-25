# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Move Flash state directly between the KDA slabs and Kimi’s sequence-parallel relay."""

from pathlib import Path

import ttnn
from models.demos.common.prefill.prefill_chunk import INVALID_SLOT

from .stage import CHUNK
from .wide import tile_work

E = ttnn.experimental
_KERNELS = Path(__file__).with_name("kernels") / "gdp_state"


_BOUNDS = ("conv_start", "conv_end", "scan_start", "scan_end")


def _program(cores, tensors, *, publish, device_record, relay):
    defines = {}
    if publish:
        defines["PUBLISH"] = "1"
        inputs = ["carry", "taps"]
        outputs = ["slab", "history"]
    else:
        inputs = ["slab", "history"]
        outputs = ["initial", "taps"]
        if relay:
            defines["RELAY_BOUNDS"] = "1"
            outputs.extend(_BOUNDS)
    if device_record:
        defines.update(DEVICE_RECORD="1", INACTIVE_SLOT=f"{INVALID_SLOT}u", FULL_CHUNK=f"{CHUNK}u")
        inputs.append("metadata")

    def dm(name, config, binding, keys, common):
        return E.KernelSpec(
            unique_id=name,
            source=str(_KERNELS / (name + ".cpp")),
            hw_config=config,
            compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
            dfb_bindings=[binding],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name=k, accessor_name=k) for k in keys],
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
                runtime_arg_names=["index"], common_runtime_arg_names=common
            ),
        )

    args = ["layer_base", "layers"] + ([] if device_record else ["slot", "start", "end"])
    return E.ProgramSpec(
        name="flash_gdp_publish" if publish else "flash_gdp_read",
        kernels=[
            dm("reader", E.create_reader_datamovement_config(), E.producer_of("data", "data"), inputs, args),
            dm("writer", E.create_writer_datamovement_config(), E.consumer_of("data", "data"), outputs, []),
        ],
        dataflow_buffers=[
            E.DataflowBufferSpec(unique_id="data", entry_size=4096, num_entries=2, data_format_metadata=ttnn.float32)
        ],
        tensor_parameters=[E.TensorParameter(unique_id=k, spec=t.spec) for k, t in tensors.items()],
        work_units=[E.WorkUnitSpec(name="state", kernels=["reader", "writer"], target_nodes=cores)],
    )


class GdpSlabs:
    """One kernel launch per read or publish. All state stays on its head owner."""

    def __init__(self, state):
        self.mesh = state.recurrent.device()
        self.slab = state.recurrent
        self.history = state.convolution
        self.layers, self.slots = state.num_layers, state.num_slots
        self.cores, work = tile_work(self.mesh, 24 + 33)
        if not all(n == 1 for n in work["count"].values()):
            raise ValueError("The Flash GDP slab copy requires 57 cores")
        self.indices = dict(index=work["start"])
        self.programs = {}

    def _transfer(self, layer, slot, start, record, publish, *, end=None, **tensors):
        if not 0 <= layer < self.layers or not 0 <= slot < self.slots:
            raise ValueError("Invalid GDP slab index")
        tensors.update(slab=self.slab, history=self.history)
        args = dict(layer_base=layer, layers=self.layers)
        if record is not None:
            if (
                tuple(record.shape) != (1, 1, 1, 3)
                or record.dtype != ttnn.uint32
                or record.layout != ttnn.ROW_MAJOR_LAYOUT
            ):
                raise ValueError("Expected a three-word Blaze metadata record")
            tensors["metadata"] = record
        else:
            args.update(slot=slot, start=start, end=end or 0)
        key = publish, record is not None, end is not None
        if key not in self.programs:
            self.programs[key] = _program(
                self.cores, tensors, publish=publish, device_record=record is not None, relay=end is not None
            )
        run = E.ProgramRunArgs(
            kernel_run_args=[
                E.KernelRunArgs(kernel="reader", runtime_arg_values=self.indices, common_runtime_arg_values=args),
                E.KernelRunArgs(kernel="writer", runtime_arg_values=self.indices),
            ],
            tensor_args=tensors,
        )
        E.generic_op(list(tensors.values()), self.programs[key], run)

    def read(self, layer, slot, start, record=None):
        return self._read(layer, slot, start, record, None)

    def read_for_relay(self, layer, slot, start, end, record=None):
        """Read compact carry and history, emitting the token and scan bounds with the same device metadata."""
        return self._read(layer, slot, start, record, end)

    def _read(self, layer, slot, start, record, end):
        def empty(shape, dtype, layout):
            return ttnn.empty(
                shape, dtype=dtype, layout=layout, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )

        taps = empty([1, 33, 192], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        carry = empty([1, 3, 128, 64], ttnn.float32, ttnn.TILE_LAYOUT)
        bounds = {}
        if end is not None:
            bounds = {name: empty([1], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) for name in _BOUNDS}
        self._transfer(layer, slot, start, record, False, end=end, initial=carry, taps=taps, **bounds)
        return (taps, carry, *bounds.values())

    def publish_taps(self, layer, slot, carry, taps, record=None):
        """Only the last three valid convolution rows and the 64 live carry columns persist."""
        if tuple(taps.shape) != (1, 33, 192) or taps.layout != ttnn.ROW_MAJOR_LAYOUT or taps.dtype != ttnn.bfloat16:
            raise ValueError("Expected three BF16 chronological taps for 33 groups")
        if tuple(carry.shape) != (1, 3, 128, 64) or carry.layout != ttnn.TILE_LAYOUT or carry.dtype != ttnn.float32:
            raise ValueError("Expected a three-lane FP32 carry")
        self._transfer(layer, slot, 0, record, True, carry=carry, taps=taps)
