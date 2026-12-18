# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""AST sweep: record every ttnn.* call site in a file as an unresolved-shape record (op recall)."""
import ast
from common import *

ROOT = "/localdev/bbradel/tt-metal/"
NOT_RECORDED = {
    "from_torch",
    "to_torch",
    "as_tensor",
    "deallocate",
    "to_device",
    "from_device",
    "begin_trace_capture",
    "end_trace_capture",
    "execute_trace",
    "release_trace",
    "create_global_semaphore",
    "reset_global_semaphore_value",
    "synchronize_device",
    "init_device_compute_kernel_config",
    "get_device_tensors",
    "ReplicateTensorToMesh",
    "ShardTensorToMesh",
    "ShardTensor2dMesh",
    "ConcatMeshToTensor",
    "ConcatMesh2dToTensor",
    "replicate_tensor_to_mesh_mapper",
    "shard_tensor_to_mesh_mapper",
    "create_mesh_mapper",
    "create_mesh_composer",
    "using_distributed_env",
    "distributed_context_get_rank",
    "distributed_context_get_size",
    "distributed_context_barrier",
    "distributed_context_is_initialized",
    "distributed_context_world_size",
    "open_mesh_device",
    "close_mesh_device",
    "set_fabric_config",
    "get_fabric_config",
    "get_arch_name",
    "record_event",
    "event_synchronize",
    "allocate_tensor_on_device",
    "copy_host_to_device_tensor",
    "get_memory_view",
    "is_trace_capture_active",
    "load_tensor",
    "dump_tensor",
    "get_tt_fabric_max_payload_size_bytes",
    "setup_fabric_connection",
    "compute_program_descriptor_hash",
    "num_cores_to_corerangeset",
    "create_sharded_memory_config",
    "create_group_norm_input_mask",
    "create_group_norm_weight_bias_rm",
    "determine_expected_group_norm_dram_grid_size",
    "create_socket_pair",
    "unsqueeze_to_4D",
    "get_cluster_type",
    "divup",
    "is_blackhole",
    "is_wormhole_b0",
    "get_num_devices",
    "get_allocator_base_address",
    "create_layer_norm_reciprocals",
    "empty_like",
    "get_pcie_device_ids",
    "to_torch_auto_compose",
}
CTOR_SUFFIX = ("Config", "Grid", "Coord", "Range", "RangeSet", "Spec", "Shape", "Mapper", "Composer", "Semaphore")
_cache = {}


def _calls(path):
    if path in _cache:
        return _cache[path]
    src = open(ROOT + path).read()
    tree = ast.parse(src)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        parts = []
        while isinstance(f, ast.Attribute):
            parts.append(f.attr)
            f = f.value
        if not (isinstance(f, ast.Name) and f.id == "ttnn"):
            continue
        parts.reverse()
        name = parts[-1]
        if name in NOT_RECORDED or name[:1].isupper() or name.endswith(CTOR_SUFFIX):
            continue
        if parts[0] in ("operations", "cluster", "core", "device", "distributed") or "create_stats_buffer" in name:
            continue
        op = "ttnn." + ".".join(parts)
        op = {"ttnn.mul": "ttnn.multiply", "ttnn.sub": "ttnn.subtract", "ttnn.div": "ttnn.divide"}.get(op, op)
        args = [expr(ast.get_source_segment(src, a)[:80]) for a in node.args]
        kwargs = {k.arg: expr(ast.get_source_segment(src, k.value)[:80]) for k in node.keywords if k.arg}
        out.append((op, node.lineno, args, kwargs))
    _cache[path] = out
    return out


def sweep(ctx, path, phase=None, notes="", only_ops=None, skip_ops=(), lines=None, count_hint=None):
    n = 0
    for op, line, args, kwargs in _calls(path):
        if only_ops and op not in only_ops:
            continue
        if op in skip_ops:
            continue
        if lines and not (lines[0] <= line <= lines[1]):
            continue
        if op == "ttnn.generic_op":
            skip(op, f"{path}:{line}", "generic_op (custom kernel) not recorded per brief")
            continue
        md = any(
            s in op
            for s in (
                "all_gather",
                "reduce_scatter",
                "all_reduce",
                "neighbor_pad",
                "ring_",
                "halo",
                "slice_reshard",
                "send_async",
                "recv_async",
                "mesh_partition",
                "all_to_all",
                "point_to_point",
                "sparse_ring",
            )
        )
        rec(
            ctx,
            op,
            f"{path}:{line}",
            args,
            kwargs,
            [],
            confidence="unresolved",
            phase=phase,
            notes=(
                "AST sweep of call site; shapes symbolic (see expr); branch reachability per-call not verified. "
                + notes
            ).strip(),
            multi_device=md,
            ccl={"cluster_axis": None, "topology": ctx.topology, "num_links": ctx.links, "dim": None, "ring_size": None}
            if md
            else None,
            count_hint=count_hint,
        )
        n += 1
    return n


def sweep_ops(path):
    return sorted({op for op, *_ in _calls(path)})
