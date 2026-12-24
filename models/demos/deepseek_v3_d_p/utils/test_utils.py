# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import save_file

import ttnn
from models.demos.deepseek_v3.utils.hf_model_utils import dequantize_state_dict as _fp8_dequantize_state_dict

# Wormhole B0 worker-L1 override for ring MLA tests. On Blackhole we use the platform default.
WH_WORKER_L1_SIZE = 1344544


def read_sharded_rows(tensor_dir: Path, key: str, start: int, end: int) -> torch.Tensor:
    """Read rows [start:end] of `key` from a chunked_group_a_v1 shard directory, concatenating the
    rows_<s>_<e>.safetensors shards that overlap the range (partial read, natural order)."""
    parts = []
    for shard in sorted(tensor_dir.glob("rows_*.safetensors")):
        s, e = (int(x) for x in shard.stem.split("_")[1:3])
        if e <= start or s >= end:
            continue
        with safe_open(shard, framework="pt") as f:
            parts.append(f.get_slice(key)[max(start, s) - s : min(end, e) - s].to(torch.float32))
    assert parts, f"no shards overlap rows [{start}:{end}] in {tensor_dir}"
    return torch.cat(parts, dim=0)


def write_sharded_rows(tensor_dir: Path, key: str, start: int, rows: torch.Tensor) -> None:
    """Write `rows` as rows [start, start + len(rows)) of `key`: one rows_<s>_<e>.safetensors shard that
    read_sharded_rows reads back. Rejects a shard that overlaps another (re-writing the same range replaces it)."""
    end = start + rows.shape[0]
    tensor_dir.mkdir(parents=True, exist_ok=True)
    for shard in tensor_dir.glob("rows_*.safetensors"):
        s, e = (int(x) for x in shard.stem.split("_")[1:3])
        assert (s, e) == (start, end) or e <= start or s >= end, f"rows [{start}:{end}] overlap {shard}"
    save_file({key: rows.contiguous()}, str(tensor_dir / f"rows_{start:08d}_{end:08d}.safetensors"))


def interleave_pe(pe: torch.Tensor) -> torch.Tensor:
    """HF half-split k_pe basis -> device Meta-interleaved basis. pe: [N, d]."""
    d = pe.shape[-1]
    return torch.stack([pe[:, : d // 2], pe[:, d // 2 :]], dim=-1).reshape(-1, d)


def gather_cache_tp0(tt_cache, mesh_device, sp_axis: int = 0) -> torch.Tensor:
    """Gather a caller-owned KV/indexer cache (SP-sharded on dim 2 over ``sp_axis``, TP-replicated) to host
    float32, keeping TP replica 0. Returns [num_slots, seq_len_cache, head_dim] (still block-cyclic rotated)."""
    dims = (2, 1) if sp_axis == 0 else (1, 2)
    cache_full = ttnn.to_torch(
        tt_cache,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=dims, mesh_shape=mesh_device.shape),
    ).to(torch.float32)[
        :, :1
    ]  # [num_slots, 1, seq_len_cache, head_dim]
    return cache_full[:, 0]


def gather_cache_natural(tt_cache, mesh_device, tp_shard_kv: bool = False, sp_axis: int = 0):
    """Gather a KV/indexer cache to host float32 in shard-major (block-cyclic) order, returning
    ``(cache [num_slots, seq_len_cache, head_dim], stripe_count)`` for the caller to un-rotate.
    An ``MlaKvCache`` is decoded to logical [latent || RoPE] rows (incl. packed scaled FP8).

    The sequence is sharded along mesh axis ``sp_axis`` and TP runs along the other one.
    TP-sharded, every tp-coord holds a distinct slice, so flatten into linear chip order (sp_coord*tp +
    tp_coord) over sp*tp stripes. Mirrors sparse_mla/test_sparse_mla.py::_cache_natural."""
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCache, striped_cache_to_host

    tp_axis = 1 - sp_axis
    sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[tp_axis]
    is_mla_cache = isinstance(tt_cache, MlaKvCache)
    storage = tt_cache.storage if is_mla_cache else tt_cache
    if tp_shard_kv:
        cache = striped_cache_to_host(storage, mesh_device, sp_axis)  # [num_slots, seq_len_cache, head_dim]
        stripes = sp * tp
    else:
        dims = [None, None]
        dims[sp_axis], dims[tp_axis] = 2, 1  # sequence along SP, TP replicas on dim 1
        # [num_slots, seq_dim, head_dim]: any TP replica
        cache = ttnn.to_torch(
            storage,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(dims), mesh_shape=mesh_device.shape),
        )[:, 0]
        stripes = sp
    if is_mla_cache:
        cache = tt_cache.unpack_host(cache)
    return cache.to(torch.float32), stripes


def packed_index_plane(index: ttnn.Tensor, mesh_shape: tuple[int, int], plane: int) -> torch.Tensor:
    """Snapshot one plane of a short tiled index cache, including each BFP8_B tile's shared exponents."""
    assert index.dtype == ttnn.bfloat8_b and index.layout == ttnn.TILE_LAYOUT
    assert 0 <= plane < index.shape[0]
    # to_torch decodes BFP8_B. The host buffer exposes the original bytes in tile order.
    host = index.cpu().host_buffer()
    shards = []
    for row in range(mesh_shape[0]):
        for col in range(mesh_shape[1]):
            shard = host.get_shard(ttnn.MeshCoordinate(row, col))
            assert shard is not None
            data = torch.from_dlpack(shard)
            assert data.dtype == torch.uint8 and data.numel() > 0
            shards.append(data.view(index.shape[0], -1)[plane])
    return torch.stack(shards)


def tp_stripe_major_cache(linear_chip_order: torch.Tensor, sp: int, tp: int) -> torch.Tensor:
    """[seq, D] in linear chip order -> [tp, seq/tp, D]: a dims[sp]=2, dims[tp]=1 mapper then puts rank
    s*tp+t on chip (s, t). Inverse of gather_cache_natural(tp_shard_kv=True)."""
    seq, head_dim = linear_chip_order.shape
    local = seq // (sp * tp)
    return linear_chip_order.reshape(sp, tp, local, head_dim).permute(1, 0, 2, 3).reshape(tp, seq // tp, head_dim)


def preload_cache(host_tensor, storage) -> None:
    """Copy a host-staged cache onto device, keeping the cache's declared topology (the copy would replace it)."""
    topology = storage.tensor_topology()
    ttnn.copy_host_to_device_tensor(host_tensor, storage)
    storage.update_tensor_topology(topology)


def unrotate_cache_layer(cache_slot: torch.Tensor, positions: torch.Tensor, total_len: int) -> torch.Tensor:
    """Un-rotate one slot's block-cyclic cache rows [seq_len_cache, head_dim] to natural order and slice the
    valid region. `positions` = blockcyclic_positions(sp, chunk, seq_len_cache)."""
    nat = torch.empty_like(cache_slot)
    nat[positions] = cache_slot
    return nat[:total_len]


def cache_halves(
    golden: torch.Tensor, dev: torch.Tensor, split: int, pe_interleave: bool
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """The two (golden, device) halves of a [N, head_dim] cache block, in the device's basis. The first `split`
    columns compare directly; the rest compare directly unless `pe_interleave`, where the golden's HF half-split
    RoPE is re-based to the device Meta interleave. This is the single home for the cache-compare convention:
    KVPE = [nope | pe] (split=kv_lora, pe_interleave=True); indexer-K = [rope | nope] (split=index_head_dim//2,
    pe_interleave=False -- GLM indexer RoPE is natively interleaved)."""
    ref_second = golden[:, split:]
    if pe_interleave:
        ref_second = interleave_pe(ref_second)
    return (golden[:, :split], dev[:, :split]), (ref_second, dev[:, split:])


def cache_half_pccs(golden: torch.Tensor, dev: torch.Tensor, split: int, pe_interleave: bool) -> tuple[float, float]:
    """PCC of the two `cache_halves` of a [N, head_dim] cache block vs golden: (pcc_first, pcc_second)."""
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    first, second = cache_halves(golden, dev, split, pe_interleave)
    return comp_pcc(*first)[1], comp_pcc(*second)[1]


def print_buffers(device, name, buffer_type):
    buffers = ttnn._ttnn.reports.get_buffers(device)
    filtered_buffers = [buf for buf in buffers if buf.buffer_type == buffer_type]
    for i, buf in enumerate(filtered_buffers):
        logger.warning(
            f"{buffer_type} [{name}] Buffer {i}: addr={buf.address}, "
            f"size={buf.max_size_per_bank}, layout={buf.buffer_layout}"
        )


def print_l1_buffers(device, name):
    print_buffers(device, name, ttnn.BufferType.L1)


def print_l1_small_buffers(device, name):
    print_buffers(device, name, ttnn.BufferType.L1_SMALL)


def adjust_shapes_for_testing(config, mesh_device, tile_align_width: bool = True):
    """Scale TP dimension for smaller meshes. sp_dim (per-device seq len) is always correct.

    The TP extent is read along config.ccl_config["TP_AXIS"] (mesh axis 1 by default). Only a TP
    extent below 4 scales the dim down; a wider one (TP=8, the 8x4 Galaxy with SP on axis 1) keeps
    the model's real dim and splits it finer.

    `tile_align_width` rounds the model dim up so the per-device width (config.dim / n_tp_devices) is
    a multiple of 32. An L1-sharded gate input needs that -- a shard width must be whole tiles -- so
    it is the default, and it is a no-op for every model whose per-device width already is (only
    GPT-OSS is not: 2880 -> 720/device, 22.5 tiles). Pass False when the input is DRAM-interleaved,
    where TILE_LAYOUT padding covers the ragged width and the test can hold the deployed dim exactly.
    """
    n_tp_devices = mesh_device.shape[config.ccl_config.get("TP_AXIS", 1)]
    if n_tp_devices < 4:
        config.dim = config.dim // (4 // n_tp_devices)
    if tile_align_width:
        tile_multiple = 32 * n_tp_devices
        config.dim = ((config.dim + tile_multiple - 1) // tile_multiple) * tile_multiple


def get_input_mem_config(config, mesh_shape):
    shard_height = (config.sp_dim + config.num_cores - 1) // config.num_cores
    shard_height = ((shard_height + 31) // 32) * 32
    n_tp_devices = mesh_shape[config.ccl_config.get("TP_AXIS", 1)]
    shard_width = (config.dim + n_tp_devices - 1) // n_tp_devices
    return ttnn.create_sharded_memory_config(
        shape=(shard_height, shard_width),
        core_grid=config.core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def save_intermediate_output(
    tensor: torch.Tensor,
    name: str,
    test_params: dict,
    output_dir: Optional[Union[str, Path]] = None,
):
    """
    Save intermediate output tensor to timestamped .pt file.

    Args:
        tensor: Output tensor to save
        name: Name/type of output (e.g., "norm", "lm_head")
        test_params: Dict with all test parameters (mesh_shape, isl_total, num_layers, etc.)
        output_dir: Output directory (default: /tmp/{name}_outputs or {NAME}_OUTPUT_DIR env var)
    """
    # Get output directory
    if output_dir is None:
        env_var = f"{name.upper()}_OUTPUT_DIR"
        default_dir = f"/tmp/{name}_outputs"
        output_dir = Path(os.getenv(env_var, default_dir))
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename with timestamp and params
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Sanitize string values
    input_source = test_params.get("input_source", "unknown").replace("/", "_").replace(".", "_")
    gate_mode = test_params.get("gate_fallback_mode")
    gate_str = gate_mode.value if hasattr(gate_mode, "value") else str(gate_mode)

    # Build filename
    mesh_shape = test_params["mesh_shape"]
    filename = (
        f"{name}_{timestamp}_"
        f"mesh{mesh_shape[0]}x{mesh_shape[1]}_"
        f"isl{test_params['isl_total']}_"
        f"L{test_params['num_layers']}_"
        f"e{test_params['n_routed_experts']}_"
        f"dbcf{test_params['dispatch_buffer_capacity_factor']}_"
        f"gate{gate_str}_"
        f"{'pretrained' if test_params.get('use_pretrained') else 'random'}_"
        f"{input_source}.pt"
    )

    save_path = output_dir / filename

    # Save tensor with metadata
    torch.save(
        {
            f"{name}_output": tensor,
            "metadata": test_params,
        },
        save_path,
    )

    logger.info(f"✓ Saved {name} output to: {save_path}")
    logger.info(f"  Shape: {tensor.shape}, Mean: {tensor.mean():.6f}, Std: {tensor.std():.6f}")

    return save_path


def detect_language_model_prefix(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Detect the multimodal LM-submodule key prefix of a checkpoint.

    Multimodal checkpoints (e.g. Kimi K2.7-Code's ``KimiK25ForConditionalGeneration``) nest the
    language model under ``language_model.`` alongside ``vision_tower.``; text-only or
    already-dequantized checkpoints use bare ``model.`` keys. Returns the prefix to prepend so
    the rest of the pipeline can address weights with bare ``model.``/``lm_head.`` keys.
    """
    for probe in ("language_model.model.embed_tokens.weight", "language_model.model.norm.weight"):
        if probe in state_dict:
            return "language_model."
    return ""


def _get_quantization_config_dict(hf_config: Any) -> dict | None:
    """Return the ``quantization_config`` dict from an hf_config."""
    qc = getattr(hf_config, "quantization_config", None)
    if qc is None:
        text_cfg = getattr(hf_config, "text_config", None)
        if text_cfg is not None:
            qc = getattr(text_cfg, "quantization_config", None)
    return qc


def _find_int4_weight_group(quantization_config: Any) -> dict | None:
    """Return the ``weights`` config of the first pack-quantized group with ``num_bits == 4``, else ``None``.

    ``is_pack_quantized_int4`` and ``_pack_quant_params`` both resolve the authoritative INT4 group
    through this helper so they can never disagree on *which* config group is being read -- the INT4
    group is not necessarily ``group_0`` (e.g. a checkpoint may put a different precision in ``group_0``).
    """
    if not isinstance(quantization_config, dict):
        return None
    if quantization_config.get("quant_method") not in (None, "compressed-tensors"):
        return None
    for group in (quantization_config.get("config_groups") or {}).values():
        weights = (group or {}).get("weights") or {}
        if weights.get("num_bits") == 4:
            return weights
    return None


def is_pack_quantized_int4(quantization_config: Any) -> bool:
    """True for compressed-tensors pack-quantized INT4 (a config group with num_bits == 4)."""
    return _find_int4_weight_group(quantization_config) is not None


def _pack_quant_params(quantization_config: dict) -> tuple[int, int, bool]:
    """Extract and validate ``(num_bits, group_size, symmetric)`` for the pack-quantized weight group."""
    weights_cfg = _find_int4_weight_group(quantization_config)
    if weights_cfg is None:
        raise ValueError("quantization_config has no pack-quantized INT4 weight group (num_bits == 4).")
    num_bits = int(weights_cfg["num_bits"])
    group_size = int(weights_cfg["group_size"])
    symmetric = bool(weights_cfg.get("symmetric", True))
    weight_type = weights_cfg.get("type", "int")
    strategy = weights_cfg.get("strategy", "group")
    actorder = weights_cfg.get("actorder")
    if weight_type != "int" or strategy != "group" or actorder or not symmetric:
        raise NotImplementedError(
            "Pure-torch pack-quant dequant supports symmetric group-wise int weights without "
            f"activation reordering; got type={weight_type!r}, strategy={strategy!r}, "
            f"actorder={actorder!r}, symmetric={symmetric}."
        )
    return num_bits, group_size, symmetric


def _dequantize_packed_int4_weight(
    packed: torch.Tensor,
    scale: torch.Tensor,
    shape: torch.Tensor | Sequence[int],
    *,
    group_size: int,
    num_bits: int = 4,
    symmetric: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize one compressed-tensors pack-quantized INT weight to ``dtype`` (pure torch).

    Self-contained INT counterpart to the shared fp8 ``dequantize_weight_tensor``, so the INT4
    path used by compressed-tensors INT4 checkpoints needs no external quant library.

    Layout:
      * ``packed`` is an int32 tensor holding ``32 // num_bits`` little-endian ``num_bits``-wide
        lanes per word along the input dim: input column ``c`` lives in word ``c // pack_factor``,
        lane ``c % pack_factor`` (lane ``j`` occupies bits ``[num_bits*j, num_bits*(j+1))``).
      * Symmetric int weights are stored offset-binary: ``stored = value + 2**(num_bits-1)``.
      * ``scale`` carries one fp scale per ``group_size`` contiguous input columns.
      * ``shape`` is the logical ``[out_features, in_features]``.
    """
    if 32 % num_bits != 0:
        raise ValueError(f"num_bits must divide 32 for int32 packing, got num_bits={num_bits}.")
    if not symmetric:
        raise NotImplementedError("Only symmetric INT pack-quantization is supported.")

    out_features, in_features = int(shape[0]), int(shape[1])
    pack_factor = 32 // num_bits
    mask = (1 << num_bits) - 1

    # Unpack little-endian num_bits-wide lanes from each int32 word along the input dim.
    words = packed.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(pack_factor, dtype=torch.int64, device=words.device) * num_bits
    lanes = (words.unsqueeze(-1) >> shifts) & mask  # [out_features, n_words, pack_factor]
    levels = lanes.reshape(out_features, -1)[:, :in_features].to(torch.float32)
    levels -= float(1 << (num_bits - 1))  # offset-binary storage -> signed level

    # Broadcast the per-group scale across each contiguous block of ``group_size`` columns.
    scale_full = scale.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :in_features]
    return (levels * scale_full).to(dtype).contiguous()


def _dequantize_pack_quantized_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    quantization_config: dict,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Dequantize a (sub-)state_dict whose quantized tensors are pack-quantized INT4 triplets.

    ``X.weight_packed`` anchors emit ``X.weight``; ``_scale``/``_shape`` companions are
    consumed with their anchor. Non-quantized tensors pass through with their source dtype
    preserved -- notably the fp32 ``e_score_correction_bias`` that feeds the router top-k,
    which must not be downcast to bf16.
    """
    params = None  # (num_bits, group_size, symmetric); parsed lazily on the first packed anchor
    out: dict[str, torch.Tensor] = {}
    n_dequantized = 0  # count of pack-quantized weights actually unpacked (for the summary log)
    for name in sorted(state_dict.keys()):
        if name.endswith(("_scale", "_shape")):
            continue  # consumed alongside the matching _packed anchor
        if name.endswith("_packed"):
            base = name[: -len("_packed")]  # "...gate_proj.weight"
            scale_name = base + "_scale"
            shape_name = base + "_shape"
            if scale_name not in state_dict or shape_name not in state_dict:
                raise ValueError(f"INT4 anchor '{name}' is missing companion(s) '{scale_name}'/'{shape_name}'.")
            if params is None:
                params = _pack_quant_params(quantization_config)
            num_bits, group_size, symmetric = params
            out[base] = _dequantize_packed_int4_weight(
                state_dict[name],
                state_dict[scale_name],
                state_dict[shape_name],
                group_size=group_size,
                num_bits=num_bits,
                symmetric=symmetric,
                dtype=dtype,
            )
            n_dequantized += 1
            continue
        tensor = state_dict[name]
        if tensor is None:
            raise ValueError(f"Expected tensor {name} to exist in state_dict but it was None")
        out[name] = tensor.contiguous().clone()  # passthrough: preserve source dtype
    if n_dequantized:
        num_bits, group_size, _ = params
        logger.info(
            f"compressed-tensors INT4: dequantized {n_dequantized} packed weight tensor(s) "
            f"(num_bits={num_bits}, group_size={group_size})"
        )
    return out


def is_per_tensor_fp8(quantization_config: Any) -> bool:
    """True for fp8 checkpoints scaled per tensor rather than per [128,128] block.

    The signature is ``quant_method == "fp8"`` with no ``weight_block_size``.
    The block-wise dequantizer cannot express this because it asserts
    ``tensor.ndim == inv_scale.ndim`` and a block shape of matching rank, and per-tensor scales are
    rank-0 scalars (dense) or ``[E, 1, 1]`` (stacked experts).
    """
    if not isinstance(quantization_config, dict):
        return False
    if quantization_config.get("quant_method") != "fp8":
        return False
    return not quantization_config.get("weight_block_size")


def _scale_to(tensor: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``(tensor * scale).to(dtype)``, without promoting the whole tensor to fp32 at once.

    A stacked-expert weight is huge -- a ``mlp.experts.gate_up_proj`` is
    [128, 4096, 4096] = 2.1G elements -- so the one-expression form costs ~21 GB of transient
    host RAM (8.6 fp32 input + 8.6 fp32 product + 4.3 bf16 output) for a single tensor, on a
    box that loads these layer by layer precisely to stay within RAM. When the scale has one
    entry per leading slice, fill the output slice by slice instead: same arithmetic, same
    result, but the fp32 transient is one expert (67 MB) rather than the whole stack.
    """
    if scale.ndim == tensor.ndim and tensor.ndim > 0 and tensor.shape[0] > 1:
        out = torch.empty(tensor.shape, dtype=dtype)
        for i in range(tensor.shape[0]):
            out[i] = (tensor[i].float() * scale[i].float()).to(dtype)
        return out
    return (tensor.float() * scale.float()).to(dtype).contiguous()


def _dequantize_per_tensor_fp8_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Dequantize per-tensor fp8 weights: ``w = w_fp8.float() * scale_inv``.

    Handles both scale ranks the format uses, with one expression, because torch broadcasting
    already does the right thing:

      * dense weights -- rank-0 scalar scale against an ``[out, in]`` weight;
      * stacked experts -- ``[E, 1, 1]`` scale against an ``[E, out, in]`` weight, i.e. one scale
        per expert.

    ``*_activation_scale`` entries are inputs to a static activation-quantization scheme, not weight
    scales; they are dropped rather than emitted as weights.
    """
    out: dict[str, torch.Tensor] = {}
    n_dequantized = 0
    for name in sorted(state_dict.keys()):
        if name.endswith("_scale_inv") or name.endswith("activation_scale"):
            continue
        tensor = state_dict[name]
        if tensor is None:
            raise ValueError(f"Expected tensor {name} to exist in state_dict but it was None")
        scale = state_dict.get(f"{name}_scale_inv")
        if scale is None:
            if tensor.dtype == torch.float8_e4m3fn:
                raise ValueError(f"Found float8 tensor '{name}' without matching inverse scale '{name}_scale_inv'.")
            out[name] = tensor.to(dtype).contiguous() if tensor.is_floating_point() else tensor.clone()
            continue
        if scale.ndim not in (0, tensor.ndim):
            raise ValueError(
                f"per-tensor fp8 scale for '{name}' has ndim {scale.ndim}; expected 0 (one scale per "
                f"tensor) or {tensor.ndim} (one per leading slice), tensor shape {tuple(tensor.shape)}"
            )
        out[name] = _scale_to(tensor, scale, dtype)
        n_dequantized += 1
    if n_dequantized:
        logger.info(f"per-tensor fp8: dequantized {n_dequantized} weight tensor(s)")
    return out


def dequantize_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    hf_config: Any,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Dequantize an HF (sub-)state_dict for the d_p pipeline.

    Three schemes are in play: compressed-tensors pack-quantized INT4,
    per-tensor fp8, and DeepSeek's block-wise fp8 (delegated unchanged to the shared deepseek_v3
    dequantizer).
    """
    quant_cfg = _get_quantization_config_dict(hf_config)
    if is_pack_quantized_int4(quant_cfg):
        return _dequantize_pack_quantized_state_dict(state_dict, quant_cfg, dtype=dtype)
    if is_per_tensor_fp8(quant_cfg):
        return _dequantize_per_tensor_fp8_state_dict(state_dict, dtype=dtype)
    return _fp8_dequantize_state_dict(state_dict, hf_config, dtype)


def passthrough_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Materialize an already-dequantized (sub-)state_dict, preserving each tensor's source dtype.

    Both dequantizers need quantization metadata before they can touch a single tensor (fp8 reads
    `weight_block_size`, INT4 reads its config group), so a checkpoint that carries none needs this
    separate route rather than a no-op trip through `dequantize_state_dict`.

    Source dtypes are preserved for the same reason `_dequantize_pack_quantized_state_dict` preserves
    them on its non-quantized tensors: the fp32 `e_score_correction_bias` feeding the router top-k must
    not be downcast to bf16. A dequantized checkpoint already stores the dtypes the model expects
    (Kimi K2.7-Code: bf16 weights, fp32 router bias), so there is nothing to convert.
    """
    out: dict[str, torch.Tensor] = {}
    for name in sorted(state_dict.keys()):
        # A dequantized checkpoint carries no quantized payload. If one turns up, the weights are
        # quantized but config.json lost its metadata -- say so instead of emitting garbage tensors.
        if name.endswith(("_scale_inv", "_packed")):
            raise ValueError(
                f"Found quantized tensor '{name}' in a checkpoint whose config has no `quantization_config`. "
                "The dequantization metadata is missing from config.json."
            )
        tensor = state_dict[name]
        if tensor is None:
            raise ValueError(f"Expected tensor {name} to exist in state_dict but it was None")
        if tensor.dtype == torch.float8_e4m3fn:
            raise ValueError(
                f"Found float8 tensor '{name}' in a checkpoint whose config has no `quantization_config`. "
                "The dequantization metadata is missing from config.json."
            )
        out[name] = tensor.contiguous().clone()  # passthrough: preserve source dtype
    return out


_LOGGED_CONVERSION_MODES: set[str] = set()


def _log_conversion_mode(message: str) -> None:
    """Log the quantized/dequantized conclusion once per process; repeats drop to debug.

    `convert_state_dict` runs per module and per layer (60+ times for a full checkpoint), so logging at
    info every time would bury the rest of the weight-load output.
    """
    if message in _LOGGED_CONVERSION_MODES:
        logger.debug(message)
        return
    _LOGGED_CONVERSION_MODES.add(message)
    logger.info(message)


def convert_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    hf_config: Any,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Convert an HF (sub-)state_dict, dequantizing only when the checkpoint is actually quantized.

    Every model here ships as both a quantized and a dequantized checkpoint behind one loading path,
    and only `hf_config.quantization_config` tells them apart: present means quantized weights, so hand
    off to `dequantize_state_dict` (Kimi INT4 pack-quant or DeepSeek fp8 block-wise); absent means the
    checkpoint is already dequantized, so pass the weights through untouched.
    """
    quant_cfg = _get_quantization_config_dict(hf_config)

    if quant_cfg is None:
        _log_conversion_mode(
            "No `quantization_config` found in hf_config -> checkpoint is already dequantized; "
            "passing weights through without dequantization."
        )
        return passthrough_state_dict(state_dict)

    quant_method = quant_cfg.get("quant_method") if isinstance(quant_cfg, dict) else None
    _log_conversion_mode(
        f"Found `quantization_config` in hf_config (quant_method={quant_method!r}) -> checkpoint is "
        "quantized; dequantizing weights."
    )
    return dequantize_state_dict(state_dict, hf_config, dtype)


def token_normalized(t: torch.Tensor) -> torch.Tensor:
    """Per-token RMS-normalized copy: each position's feature vector divided by its own RMS.

    Raw PCC on late-layer hidden states of a model with massive activations (an attention-sink
    effect: a few channels carry values orders of magnitude larger than the rest) is dominated by
    those channels and measures almost nothing about the other thousands. Normalizing PER TOKEN --
    not globally -- makes the metric insensitive to them while still catching a genuine regression,
    because a real error moves the whole feature vector rather than rescaling it.
    """
    x = t.float()
    return x / x.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()


def write_scaled_fp8_cache_from_host(tt_kvpe_cache, cache_host, mesh_device, mesh_mapper):
    """Pack a host [latent || RoPE] cache on device into the scaled-FP8 cache (packing on host via
    ttnn.from_torch corrupts scale/RoPE bytes that look like FP8 NaNs)."""
    latent_dim = tt_kvpe_cache.geometry.latent_dim
    latent, rope = (
        ttnn.from_torch(
            half.contiguous(),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mesh_mapper,
        )
        for half in (cache_host[..., :latent_dim], cache_host[..., latent_dim:])
    )
    packed = tt_kvpe_cache.pack(latent, rope)
    ttnn.deallocate(latent)
    ttnn.deallocate(rope)
    # The staging mapper splits dimensions 2 and 1. Prefix gathering needs both mesh axes
    # declared on dimension 2, as allocated. A device copy propagates the source topology.
    storage = tt_kvpe_cache.storage
    topology = storage.tensor_topology()
    ttnn.copy(packed, storage)
    storage.update_tensor_topology(topology)
    ttnn.deallocate(packed)
