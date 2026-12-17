# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prefill-mode rotary_embedding_llama with the KC1 cos / sin reuse, as a ttnn.experimental.generic_op (ProgramSpec) op.

Host-side port of ttnn.experimental.rotary_embedding_llama in prefill mode (is_decode_mode=False) as PR #69609 had it
under TT_ROPE_KC1=1: the interleaved program factory (rotary_embedding_llama_multi_core_program_factory.cpp, its work
split and RELOAD_IMPL choice, buffers, defines and arguments) and the device op's prefill validation, running the
factory's kernels from ./kernels. KC1 (the ROPE_KC1 define) changes only RELOAD_IMPL == 1: the reader and the writer
walk sequence tiles outer and heads inner, a sequence tile's cos / sin rows come from DRAM once (for the core's first
head) and later heads copy them from the previous row's slot in L1. The compute sees the same tiles in the same rows, so
the output is bit-identical to ttnn's kernels without KC1.

Only the configuration gpt-oss reaches with KC1 is ported; anything else is rejected with an assertion:
  * the interleaved factory: input, cos, sin and trans_mat all interleaved (a HEIGHT_SHARDED cos / sin or trans_mat
    selects ttnn's prefill-sharded factory, which no gpt-oss call uses);
  * cos / sin broadcast over heads (cos.shape[1] == 1) and more than one head (freq_per_head false);
  * RELOAD_IMPL == 1, the factory's choice when a core gets more than 8 (head, sequence tile) rows. A call with
    RELOAD_IMPL == 0 never takes the KC1 path: rotary_embedding_llama_prefill sends it to ttnn.

rotary_embedding_llama_prefill is what the model calls: with TT_ROPE_KC1=1 (read once per process, as the C++ flag was)
and a call that takes the KC1 path, this op; otherwise ttnn.experimental.rotary_embedding_llama.

Caching: the program depends only on the device grid and the tensors' specs (see _key), never on buffer addresses: the
tensors are bound by name in the run args, and generic_op keys its program cache on the ProgramSpec's hash. _PROGRAMS
maps the key to the ProgramSpec and ProgramRunArgs built on the first call (validation included); later calls only
rebind the run args' tensors. _ROUTES caches the KC1-path decision per key.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import ttnn

E = ttnn.experimental

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
READER_KERNEL = str(KERNEL_DIR / "reader_rope_interleaved.cpp")
WRITER_KERNEL = str(KERNEL_DIR / "writer_rope_interleaved.cpp")
COMPUTE_KERNEL = str(KERNEL_DIR / "compute_rope.cpp")

TILE = 32
TILE_BYTES_BF16 = 2048  # tt::tile_size(Float16_b): every tensor is bf16 (validated)
MIN_IDLE_RATIO_FOR_HEAD_SPLIT = 4  # the factory's kMinIdleRatioForHeadSplit
RANGE_ARGS = ["batch_start", "batch_end", "seq_t_start", "seq_t_end", "head_start", "head_end"]
COMPUTE_ARGS = ["batch_start", "batch_end", "seq_t_start", "seq_t_end", "n_heads"]

# TT_ROPE_KC1=1 (default off), read once per process like ttnn's rope_kc1_enabled(): the first character must be '1'.
KC1_ENABLED = os.environ.get("TT_ROPE_KC1", "")[:1] == "1"

_PROGRAMS = {}  # _key -> SimpleNamespace(spec, run_args, plan)
_ROUTES = {}  # _key -> True when the call takes the KC1 path (interleaved factory, RELOAD_IMPL == 1)


def rotary_embedding_llama_prefill(x, cos, sin, trans_mat, memory_config=None):
    """ttnn.experimental.rotary_embedding_llama(x, cos, sin, trans_mat, is_decode_mode=False): this module's op when
    TT_ROPE_KC1=1 and the call takes the KC1 path, else ttnn's (module doc)."""
    if KC1_ENABLED:
        out_mem = x.memory_config() if memory_config is None else memory_config
        key = _key(x, cos, sin, trans_mat, out_mem)
        route = _ROUTES.get(key)
        if route is None:
            route = _ROUTES[key] = _takes_kc1_path(x, cos, sin, trans_mat)
        if route:
            return _run(key, x, cos, sin, trans_mat, out_mem)
    return ttnn.experimental.rotary_embedding_llama(
        x, cos, sin, trans_mat, is_decode_mode=False, memory_config=memory_config
    )


def rotary_embedding_llama_kc1(x, cos, sin, trans_mat, memory_config=None):
    """The KC1 prefill rotary embedding (module doc), whatever TT_ROPE_KC1 says. Returns a new bf16 TILE tensor of x's
    shape in memory_config (default: x's)."""
    out_mem = x.memory_config() if memory_config is None else memory_config
    return _run(_key(x, cos, sin, trans_mat, out_mem), x, cos, sin, trans_mat, out_mem)


def plan(grid_x, grid_y, input_padded_shape, cos_padded_shape, sin_padded_shape):
    """RotaryEmbeddingLlamaMultiCore::create_program_artifacts' work split and RELOAD_IMPL choice for a grid_x x grid_y
    compute grid and the padded shapes: (batch, n_heads, Ht, Wt, cos_Ht, sin_Ht, rotary_Ht, freq_per_head, reload) and
    the per-core (batch, sequence tile, head) ranges in grid_to_cores order (idle cores all zero)."""
    batch, n_heads, s, w = (int(d) for d in input_padded_shape)
    Ht, Wt = s // TILE, w // TILE
    cos_Ht, sin_Ht = int(cos_padded_shape[2]) // TILE, int(sin_padded_shape[2]) // TILE
    rotary_Ht = min(Ht, cos_Ht, sin_Ht)
    freq_per_head = int(cos_padded_shape[1]) == n_heads
    assert batch > 0 and Ht > 0, f"empty input {list(input_padded_shape)}"

    num_cores = grid_x * grid_y
    bpf = min(batch, num_cores)
    spf = min(num_cores // bpf, Ht)
    batch_per_core = -(-batch // bpf)
    seq_per_core = -(-Ht // spf)
    idle_ratio = num_cores // (bpf * spf)
    hpf = min(n_heads, idle_ratio) if idle_ratio >= MIN_IDLE_RATIO_FOR_HEAD_SPLIT else 1
    heads_per_core = -(-n_heads // hpf)
    num_rows_per_core = -(-Ht // spf) * heads_per_core
    reload = num_rows_per_core > 8 or freq_per_head

    ranges = [(0, 0, 0, 0, 0, 0)] * num_cores
    for b in range(bpf):
        b0, b1 = b * batch_per_core, min(b * batch_per_core + batch_per_core, batch)
        for q in range(spf):
            s0, s1 = q * seq_per_core, min(q * seq_per_core + seq_per_core, Ht)
            for h in range(hpf):
                h0, h1 = h * heads_per_core, min(h * heads_per_core + heads_per_core, n_heads)
                if s0 >= Ht or b0 >= batch or h0 >= n_heads:
                    continue  # (no work: the core must not wait on cos / sin that never come)
                ranges[(b * spf + q) * hpf + h] = (b0, b1, s0, s1, h0, h1)
    return SimpleNamespace(
        batch=batch,
        n_heads=n_heads,
        Ht=Ht,
        Wt=Wt,
        cos_Ht=cos_Ht,
        sin_Ht=sin_Ht,
        rotary_Ht=rotary_Ht,
        freq_per_head=freq_per_head,
        reload=reload,
        heads_per_core=heads_per_core,
        seq_per_core=seq_per_core,
        ranges=ranges,
    )


def _tensor_key(t):
    mc = t.memory_config()
    return (tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, mc.buffer_type, mc.memory_layout)


def _key(x, cos, sin, trans_mat, out_mem):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    return (
        (device.id(), grid.x, grid.y),
        _tensor_key(x),
        _tensor_key(cos),
        _tensor_key(sin),
        _tensor_key(trans_mat),
        (out_mem.buffer_type, out_mem.memory_layout),
    )


def _is_height_sharded(t):
    return t.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED


def _takes_kc1_path(x, cos, sin, trans_mat):
    """Whether ttnn under TT_ROPE_KC1=1 runs this prefill call with ROPE_KC1 active: the interleaved factory (no
    HEIGHT_SHARDED cos / trans_mat) with RELOAD_IMPL == 1, for the configuration this op ports (module doc)."""
    if _is_height_sharded(cos) or _is_height_sharded(trans_mat):
        return False
    if cos.padded_shape[1] != 1 or x.padded_shape[1] <= 1:
        return False
    grid = x.device().compute_with_storage_grid_size()
    return plan(grid.x, grid.y, x.padded_shape, cos.padded_shape, sin.padded_shape).reload


def _run(key, x, cos, sin, trans_mat, out_mem):
    out = ttnn.empty(list(x.shape), dtype=x.dtype, layout=ttnn.TILE_LAYOUT, device=x.device(), memory_config=out_mem)
    entry = _PROGRAMS.get(key)
    if entry is None:
        entry = _PROGRAMS[key] = _build(key, x, cos, sin, trans_mat, out, out_mem)
    entry.run_args.tensor_args = {"input": x, "cos": cos, "sin": sin, "trans_mat": trans_mat, "output": out}
    try:
        return E.generic_op([x, cos, sin, trans_mat, out], entry.spec, entry.run_args)
    finally:
        entry.run_args.tensor_args = {}  # (the cache keeps no tensor alive)


def _validate(x, cos, sin, trans_mat, out_mem):
    """RotaryEmbeddingLlamaDeviceOperation::validate_on_program_cache_miss (prefill mode), plus this op's scope."""
    did = x.device().id()
    for name, t in (("input", x), ("cos", cos), ("sin", sin), ("trans_mat", trans_mat)):
        assert t.storage_type() == ttnn.StorageType.DEVICE, f"{name} must be on device"
        assert t.device().id() == did, f"{name} must be on the input's device"
        assert t.layout == ttnn.TILE_LAYOUT, f"{name} must be tilized"
        assert t.dtype == ttnn.bfloat16, f"{name} must be bfloat16, got {t.dtype}"
        assert (
            t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        ), f"{name} must be interleaved (a HEIGHT_SHARDED cos / sin / trans_mat is ttnn's prefill-sharded factory, not ported)"
    assert (
        out_mem.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    ), "the output must be interleaved, as the input (prefill mode)"
    head_dim = x.shape[-1]
    assert head_dim <= 256, "head dim must be at most 256"
    assert list(cos.shape) == list(sin.shape), "cos and sin dims must match"
    assert cos.shape[0] == 1 and cos.shape[-1] == head_dim, f"cos dims must match the input: {list(cos.shape)}"
    assert cos.shape[1] == 1, (
        f"only cos / sin broadcast over heads (cos.shape[1] == 1) is ported, got {cos.shape[1]} "
        "(per-head cos / sin is ttnn's freq_per_head path)"
    )
    assert x.shape[1] > 1, "one head makes cos / sin per head (freq_per_head): not ported"
    ts = list(trans_mat.shape)
    assert (
        ts[0] == 1 and ts[1] == 1 and ts[-2] == TILE and ts[-1] == TILE
    ), f"trans_mat must be [1, 1, 32, 32], got {ts}"


def _build(key, x, cos, sin, trans_mat, out, out_mem):
    """Validate the call and build its ProgramSpec and ProgramRunArgs (the factory's, RELOAD_IMPL == 1, ROPE_KC1)."""
    _validate(x, cos, sin, trans_mat, out_mem)
    (_, grid_x, grid_y) = key[0]
    p = plan(grid_x, grid_y, x.padded_shape, cos.padded_shape, sin.padded_shape)
    assert p.reload, (
        f"RELOAD_IMPL == 0 for input {list(x.padded_shape)} on a {grid_x}x{grid_y} grid ({p.heads_per_core} heads x "
        f"{p.seq_per_core} sequence tiles per core): that call never takes the KC1 path (use ttnn's "
        "rotary_embedding_llama, as rotary_embedding_llama_prefill does)"
    )
    Wt = p.Wt
    tile = TILE_BYTES_BF16

    def dfb(name, entries):
        return E.DataflowBufferSpec(
            unique_id=name, entry_size=tile, num_entries=entries, data_format_metadata=ttnn.bfloat16
        )

    def bind(name, endpoint):
        return E.DFBBinding(dfb_spec_name=name, accessor_name=name, endpoint_type=endpoint)

    P, C = E.DFBEndpointType.PRODUCER, E.DFBEndpointType.CONSUMER
    # RELOAD_IMPL == 1: input / cos / sin / out double-buffer one row (Wt tiles); one trans_mat tile; Wt-tile interms
    dataflow_buffers = [
        dfb("input", 2 * Wt),
        dfb("cos", 2 * Wt),
        dfb("sin", 2 * Wt),
        dfb("trans_mat", 1),
        dfb("rotated_interm", Wt),
        dfb("cos_interm", Wt),
        dfb("sin_interm", Wt),
        dfb("out", 2 * Wt),
    ]
    # the writer's zero-fill staging (rows past rotary_Ht), Wt output tiles
    scratchpads = [E.ScratchpadSpec(unique_id="zero", size_per_node=tile * Wt)]
    tensors = (("input", x), ("cos", cos), ("sin", sin), ("trans_mat", trans_mat), ("output", out))
    tensor_parameters = [E.TensorParameter(unique_id=name, spec=t.spec) for name, t in tensors]

    defines = {"RELOAD_IMPL": "1", "ROPE_KC1": "1"}
    reader = E.KernelSpec(
        unique_id="reader",
        source=READER_KERNEL,
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
        dfb_bindings=[bind("input", P), bind("cos", P), bind("sin", P), bind("trans_mat", P)],
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name=name, accessor_name=name)
            for name in ("input", "cos", "sin", "trans_mat")
        ],
        compile_time_args={
            "n_heads": p.n_heads,
            "Ht": p.Ht,
            "Wt": Wt,
            "freq_per_head": int(p.freq_per_head),
            "cos_Ht": p.cos_Ht,
            "sin_Ht": p.sin_Ht,
            "rotary_Ht": p.rotary_Ht,
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=RANGE_ARGS),
        # explicit reserve / push on its DFBs: the implicit-sync ISR off (ignored on WH / BH), as the factory
        hw_config=E.create_reader_datamovement_config(disable_dfb_implicit_sync_for_all=True),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=WRITER_KERNEL,
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines),
        dfb_bindings=[bind("out", C)],
        scratchpad_bindings=[E.ScratchpadBinding(scratchpad_spec_name="zero", accessor_name="zero")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        compile_time_args={"n_heads": p.n_heads, "Wt": Wt, "Ht": p.Ht, "rotary_Ht": p.rotary_Ht},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=RANGE_ARGS),
        hw_config=E.create_writer_datamovement_config(disable_dfb_implicit_sync_for_all=True),
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=COMPUTE_KERNEL,
        compiler_options=E.KernelSpec.CompilerOptions(defines=defines, opt_level=E.KernelBuildOptLevel.O3),
        dfb_bindings=[
            bind("input", C),
            bind("cos", C),
            bind("sin", C),
            bind("trans_mat", C),
            bind("out", P),
            # intermediates: compute is the only toucher (producer and consumer)
            bind("rotated_interm", P),
            bind("rotated_interm", C),
            bind("cos_interm", P),
            bind("cos_interm", C),
            bind("sin_interm", P),
            bind("sin_interm", C),
        ],
        compile_time_args={"Wt": Wt, "rotary_Ht": p.rotary_Ht},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=COMPUTE_ARGS),
        # the rotary_embedding_llama default: HiFi4, no fp32 dest (no compute_kernel_config given by any gpt-oss call);
        # the rest at ComputeHardwareConfig's defaults, as the factory builds it
        hw_config=E.ComputeHardwareConfig(fpu_math_fidelity=ttnn.MathFidelity.HiFi4, enable_32_bit_dest=False),
    )

    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))])
    spec = E.ProgramSpec(
        name="gpt_oss_rotary_embedding_llama_kc1",
        kernels=[reader, writer, compute],
        dataflow_buffers=dataflow_buffers,
        scratchpads=scratchpads,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "writer", "compute"], target_nodes=all_cores)],
    )

    # per-core args, grid_to_cores(num_cores, grid_x, grid_y, row_major = true) order: x fastest
    cores = [ttnn.CoreCoord(i % grid_x, i // grid_x) for i in range(grid_x * grid_y)]
    range_values = {name: {} for name in RANGE_ARGS}
    compute_values = {name: {} for name in COMPUTE_ARGS}
    for core, (b0, b1, s0, s1, h0, h1) in zip(cores, p.ranges):
        for name, v in zip(RANGE_ARGS, (b0, b1, s0, s1, h0, h1)):
            range_values[name][core] = v
        for name, v in zip(COMPUTE_ARGS, (b0, b1, s0, s1, h1 - h0)):
            compute_values[name][core] = v
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=range_values),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=range_values),
            E.KernelRunArgs(kernel="compute", runtime_arg_values=compute_values),
        ],
        tensor_args={name: t for name, t in tensors},
    )
    return SimpleNamespace(spec=spec, run_args=run_args, plan=p)
