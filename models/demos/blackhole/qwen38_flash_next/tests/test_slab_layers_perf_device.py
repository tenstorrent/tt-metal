# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Time and fidelity of a prefill slab's layers without the whole model: checkpoint layers 0 (GDN) and 3 (QSA) with their real
weights on the residual rows of a real text, pass after pass (the QSA at P = 0, rows, 2 rows, ...).

Run (loads two layers, about two minutes):
    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CACHE_ROOT=<root with caches/bf4-experts> pytest <this file> -s -k 8192
SLAB_TEXT names the text; SLAB_SAVE / SLAB_CHECK a file the outputs are saved to / compared with (PCC and relative error per
pass, to judge a change against the code before it); SLAB_L1_TOP holds the L1 from that address on; SLAB_EAGER=1 runs one untraced pass per layer under signposts, for tracy.
"""

import os
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, pcc
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38TTNNDevicePosition
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable, Qwen38TTNNTextModel
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38TTNNMoESyncPolicy

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held four-chip line (the no-device sets are masked)",
)
PARAMS = {**DEVICE_PARAMS, "trace_region_size": 200 << 20}
REPEATS = int(os.environ.get("SLAB_REPEATS", "8"))


class _Kept:
    """The expert streamer's ``layer`` on tensors that stay loaded."""

    def __init__(self, cache, mesh):
        self.cache, self.mesh, self.tensors = cache, mesh, {}

    @contextmanager
    def layer(self, layer_index, *, namespace="backbone"):
        if layer_index not in self.tensors:
            self.tensors[layer_index] = self.cache.load_layer(self.mesh, layer_index=layer_index, namespace=namespace)
        yield self.tensors[layer_index]


def _text_residual(checkpoint, count):
    from transformers import AutoTokenizer

    path = os.environ.get("SLAB_TEXT") or Path(ttnn.__file__).resolve().parents[2] / "METALIUM_GUIDE.md"
    ids = AutoTokenizer.from_pretrained(checkpoint.root)(Path(path).read_text())["input_ids"]
    ids = torch.tensor((ids * (count // len(ids) + 1))[:count])
    rows = checkpoint.tensor_rows("model.language_model.embed_tokens.weight", ids).to(torch.float32)
    return rows.reshape(1, 1, count, HIDDEN_SIZE).expand(1, 4, -1, -1)


@run_for_blackhole()
@pytest.mark.timeout(2400)
@pytest.mark.parametrize("rows", [2048, 8192])
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_slab_layers(tp_harness, rows):
    harness, mesh = tp_harness, tp_harness.mesh_device
    context, passes = int(os.environ.get("SLAB_CONTEXT", "65536")), int(
        os.environ.get("SLAB_PASSES", str(32768 // rows if rows > 2048 else 2))
    )
    eager = os.environ.get("SLAB_EAGER") == "1"
    layers, builder = {}, None
    wanted = [int(v) for v in os.environ.get("SLAB_LAYERS", "0,3").split(",")]
    for index in dict.fromkeys([0, *wanted]):  # layer 0 makes the rows constants
        builder, layers[index] = (
            harness.build_layer(index) if builder is None else (builder, builder.build_backbone_layer(index))
        )
    kept = _Kept(builder.bf4_cache, mesh)
    builder.enable_prefill_slab(rows)
    builder._attach_prefill_dense_weights(list(layers.values()))
    residual = _text_residual(harness.checkpoint, rows * passes)
    top = int(
        os.environ.get("SLAB_L1_TOP", "0")
    )  # leave L1 free up to this address, as beside a server's decode buffers
    if top:
        grid = mesh.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])

        def hold(size):
            shard = ttnn.ShardSpec(cores, (1, size // 4), ttnn.ShardOrientation.ROW_MAJOR)
            memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
            return ttnn.empty((1, 1, grid.x * grid.y, size // 4), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory)

        probe = hold(1024)
        end = probe.buffer_address() + 1024
        ttnn.deallocate(probe)
        held = hold(end - top)
        logger.info(f"SLAB L1 free up to {held.buffer_address()} (was {end})")
    saved, save, check = {}, os.environ.get("SLAB_SAVE"), os.environ.get("SLAB_CHECK")
    reference = torch.load(check) if check else {}

    for index, layer in ((index, layers[index]) for index in wanted):
        layer.expert_streamer = kept
        layer.mlp.synchronization_policy = Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
        gdn = layer.layer_type is Qwen38TTNNLayerType.GDN
        any_gdn = next((l.attention for l in layers.values() if l.layer_type is Qwen38TTNNLayerType.GDN), None)
        state = layer.allocate_generic_state()
        position = Qwen38TTNNDevicePosition.allocate(mesh, layer.mesh_contract, position=0)
        if gdn:
            short, constants = any_gdn.allocate_rows_constants(32), any_gdn.allocate_rows_constants(rows)
            derive = lambda: None
            rope = qsa_constants = None
        else:
            blocks = layer.attention.allocated_compressed_blocks
            short, constants = any_gdn.allocate_rows_constants(32), any_gdn.allocate_rows_constants(rows)
            position_constants = qsa_module.Qwen38TTNNQSAPositionConstants.build(mesh, layer.mesh_contract, blocks)
            qsa_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(
                mesh, layer.mesh_contract, blocks, rows=rows, fused_slab=True
            )
            derive = lambda: qsa_module.derive_qsa_chunk_inputs(position.scalar, position_constants, qsa_constants)
            holder = type("Rope", (), {})()
            holder.mesh_device, holder.mesh_contract, holder.rows = mesh, layer.mesh_contract, rows
            holder._plain_rope_hosts, holder.qsa_chunk_constants = {}, qsa_constants
            holder.rope_table = Qwen38TTNNRoPETable.build(
                mesh, layer.mesh_contract, harness.config, layer.attention.allocated_context
            )
            rope = Qwen38TTNNTextModel._allocate_chunk_rope_rows(holder, rows, qsa_constants.block_tiles)
        base = layer.allocate_chunk_state(short)
        chunk_state = layer.allocate_chunk_state(constants, base=base)
        source = harness.upload_sharded(residual[:, :, :rows])

        def body():
            inputs = derive()
            out = layer.forward_chunk_generic(
                ttnn.clone(source, memory_config=ttnn.DRAM_MEMORY_CONFIG), state, chunk_state, prepared_ple_rows=None,
                rope_rows=rope, qsa_chunk=inputs, qsa_chunk_constants=qsa_constants, selectors=None,
            )  # fmt: skip
            if inputs is not None:
                inputs.deallocate()
            return out

        def load(p):
            host = ttnn.from_torch(
                residual[:, :, p * rows : (p + 1) * rows].to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
            )  # fmt: skip
            ttnn.copy_host_to_device_tensor(host, source)
            position.reset(p * rows)
            if rope is not None:
                hosts = Qwen38TTNNTextModel.chunk_rope_host_rows(
                    holder, holder, torch.arange(p * rows, (p + 1) * rows).expand(3, -1)
                )
                for host, target in zip(hosts, (rope.cos, rope.sin, rope.block_start_cos, rope.block_start_sin)):
                    ttnn.copy_host_to_device_tensor(host, target)
            ttnn.synchronize_device(mesh)

        load(0)
        out = body()
        if eager:
            from tracy import signpost

            for p in [int(v) for v in os.environ.get("SLAB_EAGER_PASSES", "0").split(",")]:
                for q in range(p + 1):  # fill the caches up to P
                    load(q)
                    if q == p:
                        ttnn.ReadDeviceProfiler(mesh)
                        signpost(f"start-layer{index}-p{p}")
                    ttnn.deallocate(out)
                    out = body()
                ttnn.synchronize_device(mesh)
                signpost(f"stop-layer{index}-p{p}")
                ttnn.ReadDeviceProfiler(mesh)
            ttnn.deallocate(out)
            continue
        ttnn.deallocate(out)
        ttnn.deallocate(body())  # some programs differ with the L1 addresses of a second pass
        layer.reset_generic_state_inplace(state)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        out = body()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        layer.reset_generic_state_inplace(state)
        layer.reset_chunk_state_inplace(base, state)
        layer.reset_chunk_state_inplace(chunk_state, state)
        for p in range(passes):
            load(p)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            got = harness.download_sharded(out)
            saved[index, p] = got.to(torch.bfloat16)
            step = got - residual[:, :, p * rows : (p + 1) * rows]
            line = f"rms {step.square().mean().sqrt():.4f}"
            if (index, p) in reference:
                want = reference[index, p].to(torch.float32) - residual[:, :, p * rows : (p + 1) * rows]
                error = (step - want).norm() / want.norm()
                line = f"vs saved: injection PCC {pcc(step, want):.6f}, relative error {error:.5f}"
            times = []
            for _ in range(
                REPEATS
            ):  # replays keep P and rewrite the same cache rows; a GDN's state advances (same work)
                start = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                times.append((time.perf_counter() - start) * 500)
            if gdn and p + 1 < passes:  # back to the state after pass p
                layer.reset_generic_state_inplace(state)
                layer.reset_chunk_state_inplace(base, state)
                for q in range(p + 1):
                    load(q)
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            logger.info(f"SLAB layer {index} rows {rows} P {p * rows}: {sorted(times)[len(times) // 2]:.3f} ms  {line}")
        ttnn.release_trace(mesh, trace)
        ttnn.deallocate(out)
        ttnn.deallocate(source)
    if save:
        torch.save(saved, save)
