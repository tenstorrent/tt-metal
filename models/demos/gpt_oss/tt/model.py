# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os

import torch
from loguru import logger

import ttnn
from models.common.sampling.generator import SamplingGenerator
from models.common.utility_functions import nearest_32
from models.demos.gpt_oss.config import MeshConfig, Mode, ModeConfig
from models.demos.gpt_oss.tt.topo import ring_topology as _ring_topology
from models.demos.gpt_oss.utils.general_utils import get_cache_file_name, get_default_num_links
from models.demos.gpt_oss.utils.substate import substate
from models.tt_transformers.tt.common import copy_host_to_device, rope_scaling_model_factory
from models.tt_transformers.tt.rope import RotarySetup

from .batched_prefill import gather_users, last_token_rows, partition_users
from .fused_decode.config import fused_decode_supported
from .fused_decode.inputs import DecodeInputs
from .fused_decode.terminal import DecodeTerminal, FusedSamplingGenerator
from .host_readback import DecodeHostReadback, DecodeHostRows
from .layer import DecoderLayer, prefill_residual_bf16
from .rms_norm import RMSNorm
from .stream_prefill_linear import StreamPrefillLinear, resplit_vocab
from .weight_source import dense_rounded_tag

# (batched DFlash) a model built while this is set uses this device embedding table instead of loading its own copy
SHARED_EMBEDDING = None

# Sequence-parallel prefill (Model._forward_layers_and_head, DecoderLayer._prefill_forward_sp): on by default
# where every layer supports it; GPT_OSS_PREFILL_SP=0 keeps the residual stream replicated.
PREFILL_SP_ENV = "GPT_OSS_PREFILL_SP"
# Shortest prefill (tokens) that runs sequence-parallel. Measured vs replicated (TTFT ms, BH 1x4, L11):
# 128 45.2 -> 45.8, 1K 66.0 -> 65.7, 8K 281.6 -> 270.2, 32K 1247.6 -> 1203.0, 64K 2891.3 -> 2800.2; below 1K the
# extra partition / gather ops cost more than the S / TP-row norms and adds save.
PREFILL_SP_MIN_SEQ = 1024


def compute_per_device_vocab(vocab_size, num_tp):
    """Compute per-device vocab width: tile-aligned then rounded to next power of 2.

    The power-of-2 rounding enables ttnn.topk's multi-core path (bitonic sort
    requires power-of-2 width). Without it, topk falls back to single-core.

    This must be used consistently for both lm_head weight padding and sampling
    args so device shard boundaries match TTSampling device offset strides.
    """
    per_device = (((vocab_size + num_tp - 1) // num_tp + 31) // 32) * 32
    return 1 << (per_device - 1).bit_length()  # next power of 2


def create_rope_setup(
    mesh_device,
    hf_config,
    max_local_batch_size=1,
    users_row_sharded=False,
    datatype=ttnn.bfloat16,
    shard_batch_to_mesh_dim=0,
    use_qk_fused=False,
):
    """
    Create and return a RotarySetup instance for the GPT-OSS model.

    This function extracts the rope setup logic from the Model class to allow
    for independent testing and comparison with HuggingFace reference implementations.

    Args:
        mesh_device: TTNN mesh device for computation
        hf_config: HuggingFace model configuration containing rope_scaling, rope_theta, etc.
        max_local_batch_size: Maximum local batch size (default: 1)
        users_row_sharded: Whether users are row-sharded across devices (default: False)
        datatype: TTNN data type for tensors (default: ttnn.bfloat16)
        shard_batch_to_mesh_dim: Mesh dimension to shard batch to (default: 0)

    Returns:
        RotarySetup: Configured rotary setup instance with cos/sin matrices
    """
    max_seq_len = getattr(hf_config, "max_position_embeddings", 131072)
    rope_scaling = rope_scaling_model_factory(hf_config.rope_scaling)
    batch_size = max_local_batch_size * mesh_device.shape[0] if users_row_sharded else max_local_batch_size

    rope_setup = RotarySetup(
        device=mesh_device,
        batch_size=batch_size,
        head_dim=hf_config.head_dim,
        max_seq_len=max_seq_len,
        rope_theta=getattr(hf_config, "rope_theta", 150000.0),
        rope_scaling=rope_scaling,
        datatype=datatype,
        shard_batch_to_mesh_dim=shard_batch_to_mesh_dim,
        use_qk_fused=use_qk_fused,
    )

    return rope_setup


def last_tile_rows(rows, tile_start, cluster_axis=None):
    """The 32 rows tile_start .. tile_start + 31 (tile_start a multiple of 32) of rows [1, 1, S, H] (replicated) or, with
    cluster_axis, of the sequence-parallel rows [1, 1, S / N, H] (device d holding rows d * S / N onward) -> [1, 1, 32, H].

    A one-hot selection matmul (exact, as batched_prefill.last_token_rows) whose position is data, not a ttnn.slice whose
    start is a program attribute: a slice compiles a new program for every prompt-end tile, and a program first built
    after a trace is captured gets its kernel binaries allocated where that trace's replay can overwrite them (garbage
    output from the vLLM server; flagged by TT_METAL_TRACE_ALLOC_TRACKING=1)."""
    mesh_device = rows.device()
    local = rows.shape[-2]
    assert tile_start % ttnn.TILE_SIZE == 0 and local % ttnn.TILE_SIZE == 0, f"tile_start {tile_start}, rows {local}"
    num_dev = 1 if cluster_axis is None else mesh_device.shape[cluster_axis]
    d, off = divmod(tile_start, local)
    sel = torch.zeros(num_dev, 1, ttnn.TILE_SIZE, local, dtype=torch.float32)
    sel[d, 0, torch.arange(ttnn.TILE_SIZE), off + torch.arange(ttnn.TILE_SIZE)] = 1.0
    sel_tt = ttnn.from_torch(
        sel,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0)
        if num_dev > 1
        else ttnn.ReplicateTensorToMesh(mesh_device),
    )
    out = select_tile_rows(rows, sel_tt, cluster_axis if num_dev > 1 else None)
    sel_tt.deallocate(True)
    return out


def select_tile_rows(rows, sel_tt, cluster_axis=None):
    """rows [1, 1, S_local, H] -> sel_tt @ rows ([1, 1, 32, H]; sel_tt one-hot [1, 1, 32, S_local]), summed over the
    sequence-parallel devices with cluster_axis (only the device holding the tile selects non-zero rows). Exact."""
    picked = ttnn.matmul(
        sel_tt,
        rows,
        dtype=rows.dtype,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
        ),
    )
    if cluster_axis is None:
        return picked
    out = ttnn.all_reduce(
        picked, topology=_ring_topology(), cluster_axis=cluster_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    picked.deallocate(True)
    return out


class Model:
    """
    GPT-OSS TTNN Model Implementation

    This class implements the GPT-OSS model using TTNN tensors and operations.
    It supports both prefill and decode modes with sliding window attention.

    Key Features:
    - MoE (Mixture of Experts) architecture with router and experts
    - Sliding window attention for efficient long sequences
    - Paged attention support for memory efficiency
    - Compatible with tt_transformers generator interface
    """

    # Generator opt-in (models/tt_transformers/tt/generator.py prefill_forward_text): a batched prefill passes the
    # per-user last-token indices as get_last_token, the forward runs the final norm and LM head on those rows only,
    # and process_output_prefill_rows reads the logits back once for all users. With on-device sampling the generator
    # batches through extract_last_tokens_batched_prefill and _apply_norm_and_lm_head instead.
    batched_prefill_last_token_rows = True

    def __init__(
        self,
        mesh_device,
        hf_config,
        state_dict,
        ccl_manager,
        dtype=ttnn.bfloat16,
        tensor_cache_path=None,
        paged_attention_config=None,
        mesh_config=None,
        create_kv_cache=True,
        max_local_batch_size=1,
        users_row_sharded=False,
        use_throughput_experts=False,
    ):
        """
        Initialize GPT-OSS model

        Args:
            mesh_device: TTNN mesh device for computation
            hf_config: HuggingFace model configuration
            state_dict: Model weights dictionary
            ccl_manager: Collective communication manager
            dtype: Data type for tensors (default: bfloat16)
            tensor_cache_path: Path for tensor caching
            paged_attention_config: Configuration for paged attention
            mesh_config: Mesh configuration for parallelization
        """
        self.mesh_device = mesh_device
        self.prefill_residual_bf16 = prefill_residual_bf16()  # layer.py: the embedding and the layers read one value
        # Runtime bounds for the post-prefill tail's slice. Allocated here, before any trace
        # exists: created lazily on first use they would themselves be stranded across replays.
        self._tail_slice_start = ttnn.from_torch(
            torch.zeros(4, dtype=torch.int32),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        self._tail_slice_end = ttnn.from_torch(
            torch.zeros(4, dtype=torch.int32),
            device=mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        # Traced batch-1 prefill: the last token's tile is selected inside the trace (one-hot rows of a persistent
        # [1, 1, 32, S] selection per trace length, written before each replay; _trace_tile_select) so the final norm
        # and LM head run on 32 rows instead of all S (the LM head reads the decode stream: 1K, 1024 rows ~9 ms).
        self._trace_last_token = None  # set by the generator before a traced prefill (set_prefill_trace_last_token)
        self._trace_tile_sel = {}  # trace length S -> persistent selection tensor
        self._trace_tile_seq = None  # S of the traced prefill being prepared / replayed, else None
        self.vocab_size = hf_config.vocab_size
        self.hf_config = hf_config
        # gpt-oss-20b (32 experts) on a Blackhole 1x4 mesh (QuietBox 2) selects a prefill's last-token tile with the
        # exact one-hot matmul of last_tile_rows, whose position is data; other models and meshes keep ttnn.slice.
        self.select_last_tile_by_matmul = (
            hf_config.num_local_experts == 32
            and tuple(mesh_device.shape) == (1, 4)
            and ttnn.device.is_blackhole(mesh_device)
        )
        self.core_grid = ttnn.CoreCoord(8, 8)
        self.head_dim = hf_config.head_dim
        self.max_local_batch_size = max_local_batch_size
        self.users_row_sharded = users_row_sharded

        self.ccl_manager = ccl_manager

        # Use mode-aware MeshConfig (stores separate configs for prefill and decode)
        # Decode: EP=rows for expert parallelism, SP=1
        # Prefill: EP=1, SP=rows for sequence parallelism (auto-defaults)
        self.mesh_config = mesh_config or MeshConfig(
            mesh_device.shape, decode=ModeConfig(tp=mesh_device.shape[1], ep=mesh_device.shape[0], sp=1)
        )

        # Fused decode layers (fused_decode/): decode carries the flat replicated residual of
        # fused_decode/boundary.py through the layers (each layer boundary all-reduces + adds + applies the next norm,
        # the last one the final norm) and rotates Q and K in one op.
        self.fused_decode = fused_decode_supported(
            mesh_device, self.mesh_config, hf_config, use_throughput_experts, max_local_batch_size
        )

        # Setup RoPE using tt-transformers RotarySetup (handles cos/sin matrices and transformation matrices)
        # Force datatype to bfloat16 since rotary_embedding_llama requires bfloat16
        self.rope_setup = create_rope_setup(
            mesh_device=mesh_device,
            hf_config=hf_config,
            max_local_batch_size=max_local_batch_size,
            users_row_sharded=users_row_sharded,
            datatype=ttnn.bfloat16,
            shard_batch_to_mesh_dim=0,
            # Fused decode layers rotate Q and K in one op (rotary_embedding_llama_fused_qk): cos/sin and the
            # decode transformation matrix are laid out for 2 x batch cores (Q users, then K users).
            use_qk_fused=self.fused_decode,
        )

        # Keep references for compatibility
        self.cos_matrix = self.rope_setup.cos_matrix
        self.sin_matrix = self.rope_setup.sin_matrix
        self.transformation_mats = self.rope_setup.get_both_trans_mats()
        # Prefill rope slices, keyed by sequence length. See prepare_inputs_prefill: the slice is a device
        # op, so recomputing it per call allocates -- and on a traced prefill it allocates with the trace
        # live, then throws the result away (the replay uses the matrices bound at capture time).
        self._prefill_rope_slices = {}

        if state_dict:
            embedding_weight = substate(state_dict, "model.embed_tokens")["weight"]
            embedding_weight = embedding_weight.unsqueeze(0).unsqueeze(0)
        else:
            embedding_weight = None

        self.embedding_weight = (
            SHARED_EMBEDDING
            if SHARED_EMBEDDING is not None
            else ttnn.as_tensor(
                embedding_weight,
                dtype=ttnn.bfloat16,
                device=mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                cache_file_name=get_cache_file_name(tensor_cache_path, "model.embed_tokens.weight"),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        # Fused decode: the token's embedding row and the Q/K RoPE rows come from one op (fused_decode/inputs.py).
        self.decode_inputs = (
            DecodeInputs(mesh_device, self.embedding_weight, self.rope_setup, hf_config.hidden_size)
            if self.fused_decode
            else None
        )
        self.layers = [
            DecoderLayer(
                mesh_device,
                hf_config,
                substate(state_dict, f"model.layers.{layer_idx}"),
                layer_idx,
                ccl_manager,
                dtype=dtype,
                tensor_cache_path=get_cache_file_name(tensor_cache_path, f"model.layers.{layer_idx}"),
                paged_attention_config=paged_attention_config,
                mesh_config=self.mesh_config,
                create_kv_cache=create_kv_cache,
                transformation_mats=self.transformation_mats,
                max_local_batch_size=max_local_batch_size,
                users_row_sharded=users_row_sharded,
                use_throughput_experts=use_throughput_experts,
                tokens_per_device=max_local_batch_size,
            )
            for layer_idx in range(hf_config.num_hidden_layers)
        ]
        self.norm = RMSNorm(
            mesh_device,
            hf_config,
            substate(state_dict, "model.norm"),
            tensor_cache_path=get_cache_file_name(tensor_cache_path, "norm"),
            mesh_config=self.mesh_config,
        )
        if self.fused_decode:
            for i, layer in enumerate(self.layers):
                last = i + 1 == len(self.layers)
                layer.set_decode_next_norm(
                    self.norm if last else self.layers[i + 1].input_layernorm, last, lm_head_fused=last
                )
            # Decode terminal path (fused_decode/terminal.py): the last layer's boundary (+ final norm) runs inside the
            # streamed LM head, which writes folded logits for the split sampler. Prefill keeps the LM head below.
            self.decode_terminal = DecodeTerminal(
                mesh_device,
                hf_config,
                (lambda lm: lm.get("weight_decode", lm["weight"]))(substate(state_dict, "lm_head"))
                if state_dict
                else None,
                tensor_cache_path,
            )
        else:
            self.decode_terminal = None
        # Pad lm_head vocab dimension to padded_vocab_size BEFORE column-parallel sharding.
        # TTSampling._create_indices_tensors uses padded_per_device as the stride for device
        # offset calculation: global_idx = device_id * padded_per_device + local_idx.
        # If we shard at unpadded boundaries and pad after, the offsets are wrong for devices 1+.
        # Pre-sharding padding ensures device shard boundaries match the offset stride.
        # Round per-device width to next power of 2 so ttnn.topk can use its multi-core path
        # (bitonic sort requires power-of-2 width). Without this, topk falls back to single-core
        # and takes ~14ms instead of being parallelized across many cores.
        sampling_splits = mesh_device.shape[1]
        per_device_padded = compute_per_device_vocab(self.vocab_size, sampling_splits)
        padded_vocab_size = per_device_padded * sampling_splits
        self.prefill_vocab_per_device = per_device_padded  # the prefill logits' width per device
        # Batch-1 fused model: the decode LM-head stream (fused_decode/terminal.py, vocab split evenly: device d holds
        # ids [d * vd, (d + 1) * vd)) is the only LM-head weight. Prefill multiplies by it directly into logits
        # zero-padded to per_device_padded columns and moves them to this split (device d: ids
        # [d * per_device_padded, ...)) with _stream_lm_head.
        self._lm_head_op = None
        if self.decode_terminal is not None:
            term = self.decode_terminal
            assert term.tp == sampling_splits and term.vd <= per_device_padded, (term.tp, term.vd, per_device_padded)
            self._lm_head_op = StreamPrefillLinear(mesh_device, term.hidden, term.vd)
        if self._lm_head_op is not None:
            lm_head_weight = None
        elif state_dict:
            lm_head_weight = substate(state_dict, "lm_head")["weight"].transpose(0, 1)  # [hidden, vocab]
            if lm_head_weight.shape[1] < padded_vocab_size:
                lm_head_weight = torch.nn.functional.pad(
                    lm_head_weight, (0, padded_vocab_size - lm_head_weight.shape[1]), "constant", 0
                )
        else:
            lm_head_weight = None
        self.lm_head_weight = None
        if self._lm_head_op is None:
            self.lm_head_weight = ttnn.as_tensor(
                lm_head_weight,
                device=mesh_device,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat8_b,
                cache_file_name=get_cache_file_name(
                    tensor_cache_path, f"lm_head_padded_pow2{dense_rounded_tag()}.weight"
                ),
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mesh_config.column_parallel(mesh_device),
            )

        # Initialize on-device sampling (supported when padded per-device vocab fits in 64K)
        self._supports_on_device_sampling = per_device_padded <= 64 * 1024
        self._prefill_sampling_active = False
        # sampling_dp: number of independent sampling groups (one per mesh row for row-sharded users)
        self.sampling_dp = mesh_device.shape[0] if users_row_sharded else 1
        if self._supports_on_device_sampling:
            # tt_ccl=None makes TTSampling fall back to ttnn.all_gather() which works on [4,8] meshes
            sampling_args = self.args if hasattr(self, "args") else self._make_sampling_args(hf_config, mesh_device)
            if self.decode_terminal is not None:
                self.sampling = FusedSamplingGenerator(
                    args=sampling_args, mesh_device=mesh_device, tt_ccl=None, terminal=self.decode_terminal
                )
            else:
                self.sampling = SamplingGenerator(args=sampling_args, mesh_device=mesh_device, tt_ccl=None)
            # Hook reset_sampling_params to set prefill flag — Generator calls this
            # before prefill forward; tells _forward_layers_and_head to skip TP all-gather
            _orig_reset = self.sampling.reset_sampling_params

            def _reset_with_flag(params, _orig=_orig_reset, **kwargs):
                _orig(params, **kwargs)
                self._prefill_sampling_active = True

            self.sampling.reset_sampling_params = _reset_with_flag
            logger.info(f"On-device sampling initialized (vocab_size={self.vocab_size}, splits={sampling_splits})")
        else:
            self.sampling = None

        # Slice programs and their persistent destinations must precede all
        # prefill, decode, and sampling traces, including device-only warmup.
        decode_tp = self.mesh_config.get_config(Mode.DECODE).tp
        self._host_readback = DecodeHostReadback(
            mesh_device,
            max_local_batch_size,
            per_device_padded,
            mesh_device.get_num_devices() // decode_tp if users_row_sharded else 1,
        )
        # The model's own resident L1 (its persistent decode buffers) starts here: the prefill L1 budgets (the routed
        # experts' L1 transient caps) are sized with this much L1 held (see set_prefill_l1_end).
        self._resident_l1_low = mesh_device.lowest_occupied_compute_l1_address() or 0

    def _make_sampling_args(self, hf_config, mesh_device):
        """Create a minimal args object for SamplingGenerator/TTSampling."""

        class _SamplingArgs:
            pass

        args = _SamplingArgs()
        args.vocab_size = hf_config.vocab_size
        num_tp = mesh_device.shape[1]
        per_device_vocab = compute_per_device_vocab(args.vocab_size, num_tp)
        args.padded_vocab_size = per_device_vocab * num_tp
        args.cluster_shape = tuple(mesh_device.shape)
        args.sampling_all_gather_axis = 1
        args.num_devices = mesh_device.get_num_devices()
        args.is_galaxy = mesh_device.shape[0] > 1
        args.model_config = {}  # No SAMPLING_AG_CONFIG → regular sampling path always used
        # sampling_dp: number of independent sampling groups (one per mesh row)
        # Only use row-sharded sampling when users_row_sharded is active
        args.sampling_dp = self.sampling_dp
        args.use_topk_logprobs = True
        return args

    def _increment_decode_positions_device(self, current_pos, rot_mat_idxs):
        """On-device position increment for traced decode loops with sampling."""
        ttnn.plus_one(current_pos, skip_negative_entries=True)
        ttnn.plus_one(rot_mat_idxs)

    @classmethod
    def create_transformer_compatible(
        cls,
        args,
        dtype,
        mesh_device,
        state_dict,
        tensor_cache_path,
        paged_attention_config=None,
        use_paged_kv_cache=False,
        attention_class=None,
        rope_setup_class=None,
        mesh_config=None,
        create_kv_cache=True,
        users_row_sharded=False,
        use_throughput_experts=False,
    ):
        """Constructor compatible with tt_transformers.Transformer interface"""
        # Create a dummy CCL manager for GPT-OSS
        from models.demos.gpt_oss.tt.ccl import CCLManager

        ccl_manager = CCLManager(mesh_device, num_links=get_default_num_links(mesh_device))

        # Create instance using direct initialization
        instance = cls.__new__(cls)
        instance.__init__(
            mesh_device=mesh_device,
            hf_config=args.hf_config,
            state_dict=state_dict,
            ccl_manager=ccl_manager,
            dtype=dtype,
            tensor_cache_path=tensor_cache_path,
            paged_attention_config=paged_attention_config,
            mesh_config=mesh_config,
            create_kv_cache=create_kv_cache,
            max_local_batch_size=args.max_local_batch_size,
            users_row_sharded=users_row_sharded,
            use_throughput_experts=use_throughput_experts,
        )

        # Add tt_transformers compatible attributes
        instance.args = args
        instance.vocab_size = args.vocab_size
        instance.n_layers = args.n_layers
        instance.dtype = dtype

        return instance

    def switch_mode(self, mode: Mode):
        # No-op; required by tt_transformers generator interface.
        return None

    def _forward_layers_and_head(
        self,
        hidden_states,
        rope_mats,
        current_pos,
        page_table,
        kv_cache,
        get_last_token=-1,
        is_decode=True,
        user_id=0,
        batch_size=1,
        skip_lm_head=False,
        page_tables_per_layer=None,
    ):
        """
        Shared forward pass through decoder layers and final projection.

        Args:
            hidden_states: Input tensor
            rope_mats: RoPE rotation matrices [cos, sin]
            current_pos: Current position (for decode) or None (for prefill)
            page_table: Single page table; used for every layer when
                ``page_tables_per_layer`` is None (legacy / uniform attention).
            kv_cache: KV cache list per layer.
            page_tables_per_layer: Optional list of per-layer page tables, one
                entry per decoder layer. When set, each layer's attention
                receives ``page_tables_per_layer[i]`` instead of ``page_table``.
                vLLM's hybrid kv cache manager produces this list so
                sliding-window layers can index a smaller paged pool than
                full-attention layers (KV cache groups). When None, behavior is
                byte-equivalent to the pre-hybrid path.

        Returns:
            logits: Output logits
        """
        # Determine mode based on current_pos presence
        mode = Mode.DECODE if current_pos is not None else Mode.PREFILL

        if page_tables_per_layer is not None and len(page_tables_per_layer) != len(self.layers):
            raise ValueError(
                f"page_tables_per_layer has {len(page_tables_per_layer)} entries "
                f"but model has {len(self.layers)} layers"
            )

        # Sequence-parallel prefill (DecoderLayer._prefill_forward_sp): the residual stream stays split over the mesh
        # row by sequence rows, so the residual adds and RMSNorms run on S / TP rows per device instead of all S rows.
        # A batched prefill (batch_size > 1: B users' rows stacked by user, batched_prefill.py) gates on the per-user
        # length, so that every user runs the same path as its batch-1 prefill.
        batched_last_tokens = isinstance(get_last_token, (list, tuple))
        user_seq_len = hidden_states.shape[-2] // batch_size
        trace_sel = None
        if not is_decode and batch_size == 1 and get_last_token == -1 and self._trace_tile_seq == user_seq_len:
            trace_sel = self._trace_tile_sel.get(user_seq_len)
        sequence_parallel = (
            not is_decode
            and os.getenv(PREFILL_SP_ENV, "1") == "1"
            and user_seq_len >= PREFILL_SP_MIN_SEQ
            and len(self.layers) > 0
            and all(layer.prefill_sequence_parallel_supported(hidden_states, batch_size) for layer in self.layers)
        )
        if sequence_parallel:
            sp_axis = self.layers[0].self_attn.mesh_config.tp_axis
            full = hidden_states
            hidden_states = partition_users(full, batch_size, sp_axis)
            full.deallocate(True)

        # Process through decoder layers
        for i, decoder_layer in enumerate(self.layers):
            layer_kv_cache = kv_cache[i] if kv_cache is not None else None
            layer_page_table = page_tables_per_layer[i] if page_tables_per_layer is not None else page_table
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=rope_mats,
                position_idx=current_pos,
                page_table=layer_page_table,
                kv_cache=layer_kv_cache,
                is_decode=is_decode,
                user_id=user_id,
                batch_size=batch_size,
                sequence_parallel=sequence_parallel,
            )
        if batched_last_tokens:
            # Batched prefill, get_last_token = each user's last token index: the head runs on those B rows only
            # ([1, 1, B padded to 32, H]; row b = user b).
            rows = hidden_states
            hidden_states = last_token_rows(
                rows,
                get_last_token,
                user_seq_len,
                self.mesh_device,
                cluster_axis=sp_axis if sequence_parallel else None,
            )
            rows.deallocate(True)
            get_last_token = -1
        elif sequence_parallel:
            if batch_size > 1:
                assert get_last_token == -1, "a batched sequence-parallel prefill selects rows via a per-user list"
                rows = hidden_states
                # (all_gather_async on the persistent CCL semaphores: a ttnn.all_gather program per (B, S) keeps
                # L1_SMALL semaphores for good)
                hidden_states = gather_users(rows, batch_size, sp_axis, self.ccl_manager)
                rows.deallocate(True)
            elif trace_sel is not None:
                # Traced: the last token's tile by the persistent selection (device d takes its S / N columns of it;
                # last_tile_rows' sum over the devices, the same exact one-hot matmul as the untraced path)
                rows = hidden_states
                hidden_states = select_tile_rows(rows, ttnn.mesh_partition(trace_sel, 3, cluster_axis=sp_axis), sp_axis)
                rows.deallocate(True)
            else:
                hidden_states = self._gather_prefill_rows(
                    hidden_states, get_last_token, sp_axis, self.select_last_tile_by_matmul
                )
            if get_last_token != -1:
                get_last_token = -1  # already the [1, 1, 32, H] tile of the last token
        elif trace_sel is not None:
            rows = hidden_states
            if len(rows.shape) == 3:
                rows = ttnn.unsqueeze(rows, dim=1)
            hidden_states = select_tile_rows(rows, trace_sel, None)
            rows.deallocate(True)
        logits = hidden_states

        if get_last_token != -1:
            if len(logits.shape) == 3:
                logits = ttnn.unsqueeze(logits, dim=1)
            if batch_size > 1:
                # Batch>1: tokens are concatenated [1,1,B*S,H]. Extract each user's 32-token tile.
                per_user_seq = logits.shape[2] // batch_size
                tiles = []
                for b in range(batch_size):
                    start = b * per_user_seq + get_last_token
                    tile = ttnn.slice(logits, (0, 0, start, 0), (1, 1, start + 32, logits.shape[-1]))
                    tiles.append(tile)
                logits.deallocate(True)
                logits = ttnn.concat(tiles, dim=2)  # [1, 1, B*32, H]
                for t in tiles:
                    t.deallocate(True)
            else:
                if self.select_last_tile_by_matmul:
                    logits_sliced = last_tile_rows(logits, get_last_token)
                else:
                    logits_sliced = ttnn.slice(
                        logits, (0, 0, get_last_token, 0), (1, 1, get_last_token + 32, logits.shape[-1])
                    )
                logits.deallocate(True)
                logits = logits_sliced
            hidden_states = logits

        if skip_lm_head:
            return hidden_states

        if self.fused_decode and mode == Mode.DECODE:
            # The last fused decode layer returns its pending boundary (MoE all-reduce + residual + final norm); the
            # streamed LM head runs it and writes the folded logits of the split sampler (fused_decode/terminal.py).
            pending = hidden_states
            logits = self.decode_terminal.lm_head(
                pending, sampling=self._decode_sampling, current_pos=current_pos, rot_idxs=self._decode_rot_idxs
            )
            pending.x.deallocate(True)
            pending.residual.deallocate(True)
            pending.residual_out.deallocate(True)
            self._prefill_sampling_active = False
            return logits

        # Final norm and lm_head
        if mode == Mode.DECODE and getattr(self.layers[-1], "batched_decode", False):
            # Batched decode: the residual is width-sharded (batched_decode.py); norm on its shards. The LM head reads
            # a BF8 DRAM-interleaved input, as the unsharded path hands it over: the auto-configured LM head matmul
            # takes ~1.2 ms from an L1 input and ~0.52 ms from DRAM.
            normed = self.norm.forward_sharded(hidden_states)
            hidden_states.deallocate(True)
            hidden_states = ttnn.to_memory_config(normed, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat8_b)
            normed.deallocate(True)
            logits = ttnn.matmul(hidden_states, self.lm_head_weight, dtype=ttnn.bfloat8_b)
            hidden_states.deallocate(True)
            self._prefill_sampling_active = False
        else:
            logits = self._apply_norm_and_lm_head(hidden_states)
        # TP all-gather is deferred to process_output_prefill / process_output_decode
        # (outside trace capture) since all_gather_async writes to device,
        # which is forbidden during trace capture.

        return logits

    def set_prefill_l1_end(self, l1_end):
        """Prefill ops whose circular buffers would otherwise claim nearly all of L1 (the routed-expert MoE, the 2D
        QKV / o_proj configs) fit them below l1_end instead (0: the whole L1). Called by a caller that keeps buffers
        resident in L1 across prefills (DFlash: dflash/runner.py) with the lowest resident address."""
        grid = self.mesh_device.compute_with_storage_grid_size()
        # L1 the caller holds below the model's own resident buffers, over all L1 banks of a device: the routed
        # experts' interleaved L1 transients get that much less room
        held = max(0, self._resident_l1_low - l1_end) * grid.x * grid.y if l1_end and self._resident_l1_low else 0
        for layer in self.layers:
            layer.self_attn.program_config.prefill_l1_end = l1_end
            if layer.mlp.routed_prefill is not None:
                layer.mlp.routed_prefill.l1_end = l1_end
                layer.mlp.routed_prefill.l1_held = held

    def _apply_norm_and_lm_head(self, x):
        """Final norm + vocab-sharded LM head (logits [..., vocab / TP] per device, bf8). x: replicated [..., H].
        Also the generator's batched on-device sampling hook (after extract_last_tokens_batched_prefill)."""
        normed = self.norm(x)
        if self._lm_head_op is not None:
            logits = self._stream_lm_head(normed)
        else:
            logits = ttnn.matmul(normed, self.lm_head_weight, dtype=ttnn.bfloat8_b)
        normed.deallocate(True)
        self._prefill_sampling_active = False
        return logits

    def _stream_lm_head(self, normed):
        """Batch-1 fused model: the prefill LM head on the decode LM-head stream itself (StreamPrefillLinear, with the
        stream's bias tiles: 0 for real vocab ids, -1e30 for ids past the vocab, as decode). Each device's logits come
        out in the decode vocab split, zero-padded to the prefill width per device (the rows the caller passes: the
        last tokens' tile, or all rows); stream_prefill_linear.resplit_vocab moves them to the prefill split by
        tile-aligned copies."""
        term, width = self.decode_terminal, self.prefill_vocab_per_device
        logits = self._lm_head_op(normed, term.weights, ttnn.bfloat8_b, out_width=width)
        return resplit_vocab(logits, term.tp, term.vd, width, self.mesh_config.tp_axis)

    def extract_last_tokens_batched_prefill(
        self, hidden_states, last_token_idx_list, padded_batch, prefill_seq_len, target_batch=None
    ):
        """Generator hook (batched prefill with on-device sampling): hidden_states = the final residual of the batched
        forward ([padded_batch, 1, S, H] view of the [1, 1, B*S, H] rows, replicated, see ttnn_prefill_forward) ->
        [1, 1, target_batch, H], row b = user b's last token, zero rows after padded_batch. On device: the same
        one-hot selection (last_token_rows, exact) as the non-sampling batched path, so _apply_norm_and_lm_head gives
        the same logits."""
        target_batch = padded_batch if target_batch is None else target_batch
        assert hidden_states.shape[-1] == self.hf_config.hidden_size, (
            f"extract_last_tokens_batched_prefill needs the final residual (width {self.hf_config.hidden_size}), got "
            f"width {hidden_states.shape[-1]}: the batched forward ran the LM head (skip_lm_head not passed; traced "
            f"batched prefill with on-device sampling is not supported)"
        )
        assert len(last_token_idx_list) == padded_batch <= target_batch, (len(last_token_idx_list), target_batch)
        rows = ttnn.reshape(hidden_states, [1, 1, padded_batch * prefill_seq_len, hidden_states.shape[-1]])
        picked = last_token_rows(rows, last_token_idx_list, prefill_seq_len, self.mesh_device)
        hidden_states.deallocate(True)
        if picked.shape[-2] < target_batch:
            padded = ttnn.pad(picked, padding=[(0, 0), (0, 0), (0, target_batch - picked.shape[-2]), (0, 0)], value=0.0)
            picked.deallocate(True)
            picked = padded
        assert picked.shape[-2] == target_batch, (tuple(picked.shape), target_batch)
        return picked

    @staticmethod
    def _gather_prefill_rows(rows, get_last_token, cluster_axis, by_matmul=False):
        """End of a sequence-parallel prefill: rows is this device's [1, 1, S / N, H] share of the final residual
        (device d: rows d * S / N onward). get_last_token == -1: all-gather all S rows. Otherwise return the 32-row tile
        at get_last_token (tile-aligned), [1, 1, 32, H] on every device: with by_matmul, last_tile_rows; else every
        device slices its local rows at get_last_token % (S / N), an all-gather of those tiles gives [1, 1, 32 N, H], and
        the tile of device get_last_token // (S / N) is the one."""
        if get_last_token == -1:
            full = ttnn.all_gather(rows, 2, cluster_axis=cluster_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            rows.deallocate(True)
            return full
        if by_matmul:
            out = last_tile_rows(rows, get_last_token, cluster_axis)
            rows.deallocate(True)
            return out
        local = rows.shape[-2]
        assert get_last_token % 32 == 0 and local % 32 == 0, f"get_last_token {get_last_token}, rows {local}"
        off = get_last_token % local
        # A slice covering the whole tensor (one tile of rows per device) aliases its input: no slice then.
        tile = rows if local == 32 else ttnn.slice(rows, (0, 0, off, 0), (1, 1, off + 32, rows.shape[-1]))
        tiles = ttnn.all_gather(tile, 2, cluster_axis=cluster_axis, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if tile is not rows:
            tile.deallocate(True)
        rows.deallocate(True)
        d = get_last_token // local
        out = ttnn.slice(tiles, (0, 0, 32 * d, 0), (1, 1, 32 * d + 32, tiles.shape[-1]))
        tiles.deallocate(True)
        return out

    def _page_table_mesh_mapper(self, B):
        """Mesh mapper for per-layer page tables, matching the layout that
        :meth:`prepare_decode_inputs_host` uses for the legacy single
        ``page_table`` kwarg: shard the batch dim across mesh axis 0 when
        ``users_row_sharded`` (and ``B>1``), replicate otherwise. The
        hybrid bridge chunks the global page table per-DP before
        reaching this submesh, so ``B`` is the per-DP batch — same as
        what the legacy path sees on entry to
        ``prepare_decode_inputs_host``.
        """
        if self.users_row_sharded and B > 1:
            return ttnn.ShardTensor2dMesh(self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape)
        return ttnn.ReplicateTensorToMesh(self.mesh_device)

    def _page_tables_to_ttnn(self, page_tables_per_layer):
        """Resolve a per-layer torch list to *persistent* ttnn device
        tensors (allocate-only) — see
        :meth:`Transformer._page_tables_to_ttnn` for the trace-capture
        rationale. Same pattern: lazy alloc on first call, updates happen
        from outside the traced forward via
        :meth:`update_persistent_per_layer_page_tables`.
        """
        if page_tables_per_layer is None:
            return None
        persistent = getattr(self, "_persistent_per_layer_page_tables", None)
        n = len(page_tables_per_layer)
        if persistent is None or len(persistent) != n:
            persistent = []
            for pt in page_tables_per_layer:
                if pt is None:
                    persistent.append(None)
                    continue
                if isinstance(pt, ttnn.Tensor):
                    persistent.append(pt)
                    continue
                persistent.append(
                    ttnn.from_torch(
                        pt,
                        device=self.mesh_device,
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=self._page_table_mesh_mapper(pt.shape[0]),
                    )
                )
            self._persistent_per_layer_page_tables = persistent
        return persistent

    def update_persistent_per_layer_page_tables(self, page_tables_per_layer):
        """Update content of persistent per-layer page_table device
        tensors in place — see
        :meth:`Transformer.update_persistent_per_layer_page_tables`.
        """
        if page_tables_per_layer is None:
            return
        persistent = getattr(self, "_persistent_per_layer_page_tables", None)
        if persistent is None or len(persistent) != len(page_tables_per_layer):
            return
        for i, pt in enumerate(page_tables_per_layer):
            if pt is None or persistent[i] is None or isinstance(pt, ttnn.Tensor):
                continue
            host_pt = ttnn.from_torch(
                pt,
                device=None,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=self._page_table_mesh_mapper(pt.shape[0]),
            )
            ttnn.copy_host_to_device_tensor(host_pt, persistent[i])

    def ttnn_decode_forward(
        self,
        tokens,
        current_pos,
        rot_mat_idxs=None,
        page_table=None,
        kv_cache=None,
        on_device_logits=False,
        page_tables_per_layer=None,
    ):
        if page_tables_per_layer is None:
            # vLLM hybrid path: the bridge stashes the per-layer list on the
            # model object before calling Generator.decode_forward, since the
            # generator's many internal ttnn_decode_forward sites can't all
            # plumb the new kwarg cleanly. Pick it up here when present.
            page_tables_per_layer = getattr(self, "_active_page_tables_per_layer", None)
        page_tables_per_layer = self._page_tables_to_ttnn(page_tables_per_layer)
        """
        Decode forward pass - processes single tokens.
        Matches tt-transformers interface where rot_mat_idxs are used for on-device RoPE lookup.
        """
        if self.decode_inputs is not None:
            # Fused decode (one user): the embedding row (BF16 row-major, which the first layer boundary copies in) and
            # the Q/K RoPE rows in one op.
            input_embeds, rope_mats = self.decode_inputs(tokens, self.get_tt_pos_idx(rot_mat_idxs))
        else:
            # For non-row-sharded b<32, token buffer is padded to 32 — only embed real tokens
            actual_batch = current_pos.shape[-1]
            if not self.users_row_sharded and tokens.shape[-1] > actual_batch:
                tokens_for_embed = tokens[:, :, :, :actual_batch]
            else:
                tokens_for_embed = tokens
            input_embeds = ttnn.embedding(
                tokens_for_embed,
                self.embedding_weight,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat8_b,
            )
            input_embeds = ttnn.unsqueeze(input_embeds, 0)
            # Get RoPE embeddings via on-device embedding lookup (matches tt-transformers)
            rope_mats = self.rope_setup.get_rot_mats(self.get_tt_pos_idx(rot_mat_idxs))

        # The fused decode LM head also produces the sampler candidates and advances the positions when sampling on
        # device (fused_decode/terminal.py).
        self._decode_sampling = on_device_logits
        self._decode_rot_idxs = rot_mat_idxs
        # Forward through layers and head (shared with prefill)
        out = self._forward_layers_and_head(
            hidden_states=input_embeds,
            rope_mats=rope_mats,
            current_pos=current_pos,
            page_table=page_table,
            kv_cache=kv_cache,
            is_decode=True,
            page_tables_per_layer=page_tables_per_layer,
        )
        # Drop the per-call stash (an eager call's input tensors must not outlive the call).
        self._decode_rot_idxs = None

        if on_device_logits:
            assert self.sampling is not None, (
                "decode forward got on_device_logits=True but no on-device sampling "
                "module exists (self.sampling is None)."
            )
            # Pad logits batch to 32 (TTSampling requirement) before sampling
            batch_dim = out.shape[-2]
            if batch_dim < 32:
                out = ttnn.pad(out, padding=[(0, 0), (0, 0), (0, 32 - batch_dim), (0, 0)], value=0.0)
            if not (self.decode_terminal is not None and self.decode_terminal.advances_positions):
                self._increment_decode_positions_device(current_pos, rot_mat_idxs)
            return out

        # Host sampling consumes row-major logits. Untilize in the decode
        # trace so each host conversion does not repeat the tile reordering.
        out = ttnn.untilize(out, use_multicore=True)
        return out, None

    def ttnn_prefill_forward(
        self,
        x,
        rot_mats_global=None,
        rot_mats_local=None,
        user_id=0,
        page_table=None,
        chunk_page_table=None,
        chunk_start_idx=None,
        get_last_token=-1,
        kv_cache=None,
        batch_size=1,
        skip_lm_head=False,
        page_tables_per_layer=None,
    ):
        if page_tables_per_layer is None:
            # See ttnn_decode_forward: the bridge stashes per-layer page tables
            # on the model when in vLLM hybrid mode, since Generator's prefill
            # path doesn't thread the kwarg.
            page_tables_per_layer = getattr(self, "_active_page_tables_per_layer", None)
        page_tables_per_layer = self._page_tables_to_ttnn(page_tables_per_layer)
        """Prefill forward pass - processes full sequences"""
        # Use provided rotation matrices or slice from rope_setup (matches tt-transformers)
        seq_len = x.shape[-2]
        if rot_mats_global is not None:
            rope_mats = rot_mats_global
        else:
            # Slice cos/sin matrices for prefill sequence length (matches tt-transformers model.py lines 156-159)
            rope_mats = [
                self.rope_setup.cos_matrix_prefill[:, :, :seq_len, :],
                self.rope_setup.sin_matrix_prefill[:, :, :seq_len, :],
            ]

        # The generator's batched prefill with on-device sampling passes skip_lm_head explicitly
        # (prefill_forward_single_user_text batched_skip_lm_head): the forward returns the final residual of all B*S
        # rows, and extract_last_tokens_batched_prefill + _apply_norm_and_lm_head run the head on one row per user.
        # Every other batched call with get_last_token == -1 (e.g. traced batched prefill) gets logits of all rows.

        # A resumed prompt (prefix cache hit, chunk_start_idx = the cached length S > 0): the rows are positions
        # S .. S + seq_len - 1 (RoPE at those positions); the attention fills the cache through chunk_page_table and
        # attends the cached prefix through the paged cache (attention/prefill.py CHUNK)
        from .attention import prefill as _apf

        S0 = int(chunk_start_idx) if isinstance(chunk_start_idx, int) else 0
        if S0 > 0:
            assert batch_size == 1 and chunk_page_table is not None and page_table is not None
            # RoPE rows by index (ttnn.embedding over row-major tables) and the SDPA start from a device tensor: no
            # programme depends on S0 (a slice or the int start would compile per offset and re-capture the round trace)
            import torch as _torch

            # (DFLASH_APC_FRESH, default: built per hit and freed after it. A device tensor that outlives the call and is
            # first allocated after a trace was recorded can sit in the trace's scratch memory: every replay then
            # overwrites it and every later hit emits garbage)
            fresh = os.environ.get("DFLASH_APC_FRESH", "1") == "1"
            pin = getattr(self, "_pft_in", None)  # (a traced resumed prefill: persistent inputs, dflash/vllm_batched)
            if pin is not None:
                fresh = False
            rg = pin["rg"] if pin is not None else (None if fresh else getattr(self, "_rope_rm", None))
            if rg is None:
                rg = tuple(
                    ttnn.to_layout(m, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    for m in (self.rope_setup.cos_matrix_prefill, self.rope_setup.sin_matrix_prefill)
                )
                if not fresh:
                    self._rope_rm = rg
            top = self.rope_setup.cos_matrix_prefill.shape[2]
            rep_ = ttnn.ReplicateTensorToMesh(self.mesh_device)
            idx = (
                pin["idx"]
                if pin is not None
                else ttnn.from_torch(
                    _torch.clamp(_torch.arange(S0, S0 + seq_len, dtype=_torch.int32), max=top - 1)[None],
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh_device,
                    mesh_mapper=rep_,
                )
            )
            _n0 = self.mesh_device.num_program_cache_entries()
            rope_mats = [
                ttnn.reshape(ttnn.embedding(idx, m, layout=ttnn.TILE_LAYOUT), [1, 1, seq_len, m.shape[-1]]) for m in rg
            ]
            _apf.PCD["rope"] = self.mesh_device.num_program_cache_entries() - _n0
            if pin is None:
                idx.deallocate(True)
            # (one persistent device tensor, rewritten in place: SDPA keys its programme on the tensor attribute)
            host_t = (
                None
                if pin is not None
                else ttnn.from_torch(
                    _torch.tensor([S0], dtype=_torch.int32),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=rep_,
                )
            )
            start_t = pin["start"] if pin is not None else (None if fresh else getattr(self, "_chunk_start_t", None))
            if pin is not None:
                pass
            elif start_t is None:
                start_t = ttnn.to_device(host_t, self.mesh_device)
                if not fresh:
                    self._chunk_start_t = start_t
            else:
                ttnn.copy_host_to_device_tensor(host_t, start_t)
            self._apc_fresh = (rg + (start_t,)) if fresh else None
            # (the flexible SDPA sizes its programme from the page table's width: pad it to the fixed maximum, -1 past
            # the user's blocks, as the generator's traced prefix-cache path does)
            W = int(os.environ.get("DFLASH_APC_PT_BLOCKS", "2048"))
            w = int(page_table.shape[-1])
            pt_pad = None
            if w < W:
                h = getattr(self, "_host_page_table", None)
                if h is not None and tuple(h.shape) == (1, w):
                    h = h.to(_torch.int32)
                else:
                    h = ttnn.to_torch(ttnn.get_device_tensors(page_table)[0]).reshape(1, w).to(_torch.int32)
                self._host_page_table = None
                pt_pad = ttnn.from_torch(
                    _torch.cat([h, _torch.full((1, W - w), -1, dtype=_torch.int32)], dim=1),
                    dtype=page_table.dtype,
                    layout=page_table.layout,
                    device=self.mesh_device,
                    mesh_mapper=rep_,
                )
            _apf.CHUNK = (chunk_page_table, S0, start_t, pt_pad)
        _apf.FRESH_ON = bool(_apf.FRESH_OT) and S0 == 0 and seq_len >= _apf.FRESH_OT
        _apf.NOPAD_REAL = (
            get_last_token + 32
            if _apf.NOPAD
            and S0 == 0
            and chunk_page_table is None
            and batch_size == 1
            and isinstance(get_last_token, int)
            and 0 <= get_last_token < seq_len
            else None
        )
        if (S0 > 0 or _apf.FRESH_ON) and _apf.OPTIME:
            import time as _tm

            ttnn.synchronize_device(self.mesh_device)
            _opt0 = _tm.perf_counter()
        _opp = None
        if S0 > 0 and os.environ.get("DFLASH_OPPROF", "0") == "1":
            from . import opprof as _opprof

            _opp = _opprof.start(self.mesh_device, seq_len)
        try:
            # Forward through layers and head (shared with decode)
            logits = self._forward_layers_and_head(
                hidden_states=x,
                rope_mats=rope_mats,
                current_pos=None,  # No current_pos for prefill
                page_table=page_table,
                kv_cache=kv_cache,
                get_last_token=get_last_token,
                is_decode=False,
                user_id=user_id,
                batch_size=batch_size,
                skip_lm_head=skip_lm_head,
                page_tables_per_layer=page_tables_per_layer,
            )
        finally:
            if _opp is not None:
                _opprof.stop(_opp)
            _apf_pt = _apf.CHUNK[3] if _apf.CHUNK is not None else None
            _apf.CHUNK = None
            _apf.NOPAD_REAL = None
            if (S0 > 0 or _apf.FRESH_ON) and _apf.OPTIME:
                from loguru import logger as _lg

                ttnn.synchronize_device(self.mesh_device)
                _lg.info(
                    f"DFLASH_OPTIME S0 {S0} seq {seq_len}: total {(_tm.perf_counter() - _opt0) * 1e3:.1f} ms "
                    + " ".join(f"{k} {v:.1f}" for k, v in _apf.OPT_ACC.items())
                )
                _apf.OPT_ACC.clear()
            if S0 > 0 and any(_apf.PCD.values()):
                from loguru import logger as _lg

                _lg.info(f"DFLASH_PCD S0 {S0} seq {seq_len}: {_apf.PCD}")
            _apf.PCD.clear()
            if S0 > 0:
                rope_mats[0].deallocate(True)
                rope_mats[1].deallocate(True)
                if _apf_pt is not None:
                    _apf_pt.deallocate(True)
                for t in getattr(self, "_apc_fresh", None) or ():
                    t.deallocate(True)
                self._apc_fresh = None

        return logits

    def process_logits_after_prefill_trace(self, logits, last_token_idx):
        """
        Post-process traced prefill output to the 32-token tile containing `last_token_idx`.

        Unlike tt_transformers `Transformer`, GPT-OSS `ttnn_prefill_forward` already
        applies final norm + lm_head, so this method only slices logits.
        """
        get_last_token = (last_token_idx // 32) * 32
        seq_len = int(logits.shape[-2])
        if seq_len == 32 and self.select_last_tile_by_matmul:
            return logits  # the trace selected the last token's tile (set_prefill_trace_last_token)
        # Pass the offset at runtime rather than as a compile-time attribute. With literal bounds
        # every distinct prompt offset compiles its own slice program, and this runs after the
        # prefill traces are captured, so each one is stranded across trace replays. Warmup cannot
        # cover it either: it only sees bucket-length mock prompts, and real prompts are shorter.
        #
        # The tensor-args path needs a tile-aligned slice, which this already is - 32 rows starting
        # at a multiple of 32 - so num_devices = seq_len // 32 selects exactly that window and the
        # program keys on the prefill bucket instead of the offset.
        if seq_len % 32 == 0:
            for device_tensor, values in (
                (self._tail_slice_start, [0, 0, get_last_token, 0]),
                (self._tail_slice_end, [1, 1, get_last_token + 32, int(logits.shape[-1])]),
            ):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        torch.tensor(values, dtype=torch.int32),
                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                    ),
                    device_tensor,
                )
            return ttnn.slice(
                input_tensor=logits,
                starts=self._tail_slice_start,
                ends=self._tail_slice_end,
                slice_dim=2,
                num_devices=seq_len // 32,
            )

        logits = ttnn.slice(
            logits,
            (0, 0, get_last_token, 0),
            (1, 1, get_last_token + 32, logits.shape[-1]),
        )
        return logits

    def prepare_row_sharded_prefill_iter(
        self, tokens, page_table, prompt_lens, iter_idx, max_padded_len, max_num_blocks, users_per_row_per_iter=1
    ):
        """Prepare one iteration of row-sharded batched prefill.

        Packs users_per_row_per_iter (upr) users per mesh row into the seq dim so a
        single forward pass processes num_rows * upr users. tokens tensor comes back
        shaped (num_rows, upr * max_padded_len); page_table is stacked at batch dim
        as (num_rows * upr, max_num_blocks) for per-user paged_fill_cache.
        """
        num_rows = self.mesh_device.shape[0]
        users_per_row_total = len(prompt_lens) // num_rows
        user_indices = []
        for row in range(num_rows):
            for u in range(users_per_row_per_iter):
                flat_uid = row * users_per_row_total + iter_idx * users_per_row_per_iter + u
                user_indices.append(flat_uid if flat_uid < len(prompt_lens) else row * users_per_row_total)
        tokens_list, pt_list, last_idxs = [], [], []
        for uid in user_indices:
            plen = int(prompt_lens[uid])
            toks = torch.cat(
                [tokens[uid : uid + 1, :plen], torch.zeros(1, max_padded_len - plen, dtype=tokens.dtype)], dim=-1
            )
            tokens_list.append(toks)
            pt_list.append(page_table[uid : uid + 1, :max_num_blocks])
            last_idxs.append(plen - 1)
        # tokens: (num_rows*upr, max_padded_len) -> (num_rows, upr*max_padded_len) packed along seq
        tokens_packed = torch.cat(tokens_list, dim=0).reshape(num_rows, -1)
        pt_stacked = torch.cat(pt_list, dim=0)
        return tokens_packed, pt_stacked, last_idxs, user_indices

    def run_row_sharded_prefill_forward(
        self, tokens_iter, pt_iter, kv_cache, fixed_glt, skip_lm_head=False, batch_size=1
    ):
        """Run one non-traced row-sharded prefill iteration."""
        host_out = self.prepare_inputs_prefill(tokens_iter, page_table=pt_iter, batched_prefill=True)
        return self.ttnn_prefill_forward(
            host_out[0],
            rot_mats_global=host_out[1],
            rot_mats_local=host_out[2],
            user_id=0,
            page_table=host_out[3],
            get_last_token=fixed_glt,
            kv_cache=kv_cache,
            batch_size=batch_size,
            skip_lm_head=skip_lm_head,
        )

    def extract_prefill_logits_to_host(
        self, tt_logits, last_idxs, user_indices, fixed_glt, output_tensor, users_per_row_per_iter=1
    ):
        """Extract per-row TP-gathered logits to host output_tensor.

        When users_per_row_per_iter > 1, each row's device tensor holds upr users'
        logits concatenated along seq. With get_last_token != -1 the forward already
        sliced out a 32-token tile per user, so user u's logit sits at index
        u*32 + (last_idx % 32); with get_last_token == -1 no slicing was done and
        user u's logit is at u*max_padded_len + last_idx.
        """
        device_tensors = ttnn.get_device_tensors(tt_logits)
        nc = self.mesh_device.shape[1]
        num_rows = self.mesh_device.shape[0]
        for row_idx in range(num_rows):
            device_base = row_idx * nc
            row_logits = [ttnn.to_torch(device_tensors[device_base + col]) for col in range(nc)]
            torch_output = torch.cat(row_logits, dim=-1)
            per_user_stride = 32 if fixed_glt != -1 else torch_output.shape[-2] // users_per_row_per_iter
            for u in range(users_per_row_per_iter):
                flat_idx = row_idx * users_per_row_per_iter + u
                uid = user_indices[flat_idx]
                if uid >= output_tensor.shape[0]:
                    continue
                pos_within = last_idxs[flat_idx] % 32 if fixed_glt != -1 else last_idxs[flat_idx]
                global_pos = u * per_user_stride + pos_within
                output_tensor[uid, 0] = torch_output[..., global_pos, : self.vocab_size].view(-1)

    def clear_kv_caches(self):
        """Clear all KV caches (guard against None for vLLM)."""
        for layer_obj in self.layers:
            lp = getattr(layer_obj.self_attn, "layer_past", None)
            if lp is not None:
                ttnn.mul(lp[0], 0, output_tensor=lp[0])
                ttnn.mul(lp[1], 0, output_tensor=lp[1])

    def row_sharded_batched_prefill(
        self,
        tokens,
        page_table,
        kv_cache,
        prompt_lens,
        prefill_seq_lens,
        enable_trace=True,
        sampling_params=None,
        model_args=None,
        trace_cache=None,
        empty_slots=None,
    ):
        """Row-parallel batched prefill: 1 user per row per iteration.


        Allocation only -- do not compile from here. Compiling a decode program at this point makes the
        capture below deadlock in the MoE dispatch, and compiling one before any prefill has run deadlocks
        in the MoE combine's global-semaphore setup instead. That is why the rest of decode trace setup
        still happens later, in the decode loop, with this trace already live.

        ``empty_slots``: optional list of decoder slot ids, one per input user.
        If supplied, users are first reordered so that array-index ``i`` lands
        on the same row that ``empty_slots[i]`` will decode on
        (``target_row = slot // max_local_batch_size``). Required for
        users_row_sharded models whose prefill array-index routing must match
        decode's row mapping. See tenstorrent/tt-metal#44746. The output is
        inverse-permuted back to the caller-supplied user order before
        returning.
        """
        from models.tt_transformers.tt.common import copy_host_to_device, get_block_size, num_blocks_in_seq

        mesh_device = self.mesh_device
        num_rows = mesh_device.shape[0]
        original_n = len(prompt_lens)

        # Row-aware reorder. Group users by their target decode row, pad each
        # row group to the same upr-aligned length with duplicates so the
        # flattened batch is contiguous per row at the iter stride
        # prepare_row_sharded_prefill_iter uses (users_per_row = batch_size //
        # num_rows). Padding each row to a multiple of upr at this stage
        # avoids the later global-pad step inserting filler users at the end
        # of the tensor that would land in the wrong row group when
        # max_per_row is not itself a multiple of upr (Codex review on
        # PR #45633).
        new_order = None
        if empty_slots is not None:
            max_local_batch_size = getattr(model_args, "max_local_batch_size", None) or max(original_n // num_rows, 1)
            users_by_row = [[] for _ in range(num_rows)]
            for local_idx, slot in enumerate(list(empty_slots)[:original_n]):
                target_row = min(int(slot) // max_local_batch_size, num_rows - 1)
                users_by_row[target_row].append(local_idx)
            real_users_per_row = [len(group) for group in users_by_row]
            max_per_row = max(real_users_per_row, default=1) or 1
            fallback = users_by_row[0][0] if users_by_row[0] else 0
            for r in range(num_rows):
                if not users_by_row[r]:
                    users_by_row[r] = [fallback]
            # Mirror the upr decision below so the per-row stride lines up
            # with users_per_row * upr after the global-align no-op step.
            _max_seq = max(prefill_seq_lens) if prefill_seq_lens else 128
            _post_reorder_batch = num_rows * max_per_row
            _upr_for_pad = 8 if (_max_seq <= 128 and _post_reorder_batch > 16) else 1
            _max_per_row_padded = ((max_per_row + _upr_for_pad - 1) // _upr_for_pad) * _upr_for_pad
            for r in range(num_rows):
                while len(users_by_row[r]) < _max_per_row_padded:
                    users_by_row[r].append(users_by_row[r][0])
            new_order = []
            for r in range(num_rows):
                new_order.extend(users_by_row[r])
            tokens = tokens[new_order]
            prompt_lens_list = list(prompt_lens)
            prompt_lens = [prompt_lens_list[i] for i in new_order]
            prefill_seq_lens_list = list(prefill_seq_lens)
            prefill_seq_lens = [prefill_seq_lens_list[i] for i in new_order]
            if page_table is not None:
                page_table = page_table[new_order]
                # Lanes allocate block IDs independently. A padding copy from another
                # row can therefore overwrite a live request in this row. Keep its
                # tokens for the fixed execution shape, but disable its cache writes.
                for row, real_count in enumerate(real_users_per_row):
                    start = row * _max_per_row_padded + real_count
                    end = (row + 1) * _max_per_row_padded
                    page_table[start:end] = -1

        batch_size = len(prompt_lens)
        actual_batch_size = batch_size
        # upr (users-per-row-per-iter): pack 8 short-prompt users per row per
        # iter to amortise trace cost; long-prompt batches already saturate the
        # device so packing would exhaust DRAM. Below 16 users total it is not
        # worth padding up to 32 just to use upr=8.
        max_seq = max(prefill_seq_lens) if prefill_seq_lens else 128
        upr = 8 if (max_seq <= 128 and batch_size > 16) else 1
        # Pad batch up to multiple of (num_rows * upr) so num_iters is integer.
        align = num_rows * upr
        if batch_size % align != 0:
            pad_count = align - (batch_size % align)
            tokens = torch.cat([tokens, torch.zeros(pad_count, tokens.shape[1], dtype=tokens.dtype)], dim=0)
            prompt_lens = list(prompt_lens) + [int(prompt_lens[0])] * pad_count
            prefill_seq_lens = list(prefill_seq_lens) + [prefill_seq_lens[0]] * pad_count
            if page_table is not None:
                padding_pages = torch.full_like(page_table[:1].expand(pad_count, -1), -1)
                page_table = torch.cat([page_table, padding_pages], dim=0)
            batch_size += pad_count
        users_per_row = batch_size // num_rows
        num_iters = users_per_row // upr

        max_padded_len = max(prefill_seq_lens)
        block_size = get_block_size(kv_cache)
        max_num_blocks = num_blocks_in_seq(max_padded_len, block_size)
        if page_table is not None:
            # Only a prompt's real blocks belong to this request. Reused vLLM
            # table rows can retain old block IDs beyond that valid prefix.
            page_table = page_table[:, :max_num_blocks].clone()
            for uid, prompt_len in enumerate(prompt_lens):
                valid_blocks = num_blocks_in_seq(int(prompt_len), block_size)
                page_table[uid, valid_blocks:] = -1
        all_last_idxs = [int(prompt_lens[uid]) - 1 for uid in range(batch_size)]
        fixed_glt = (min(all_last_idxs) // 32) * 32
        if (max(all_last_idxs) // 32) * 32 != fixed_glt:
            fixed_glt = -1
        skip_lm = sampling_params is not None

        vocab_size = model_args.vocab_size if model_args else self.vocab_size
        output_tensor = torch.zeros(batch_size, 1, vocab_size)
        trace_key = "rsbp_" + str(max_padded_len) + "_upr" + str(upr) + ("_nolm" if skip_lm else "_lm")
        # Only trace short sequences; longer prefills are one-shot per call so trace
        # capture cost is not amortised, and capture itself can blow trace memory.
        enable_trace_current = (
            enable_trace and max_padded_len <= 4096 and model_args.can_enable_trace(max_padded_len, 0)
        )

        tc_ids = trace_cache["ids"]
        tc_inputs = trace_cache["inputs"]
        tc_outputs = trace_cache["outputs"]

        if enable_trace_current:
            if tc_ids[trace_key] is None:
                # Compile
                t0, p0, l0, u0 = self.prepare_row_sharded_prefill_iter(
                    tokens, page_table, prompt_lens, 0, max_padded_len, max_num_blocks, users_per_row_per_iter=upr
                )
                ho = self.prepare_inputs_prefill(t0, page_table=p0, trace_enabled=True, batched_prefill=True)
                rot_g, rot_l = ho[1], ho[2]
                hi = (ho[0], ho[3], ho[4])
                di = copy_host_to_device(hi, mesh_device=mesh_device)
                tr = self.transform_and_embed_prefill_inputs_device(*di)
                tt_out = self.ttnn_prefill_forward(
                    tr[0],
                    rot_mats_global=rot_g,
                    rot_mats_local=rot_l,
                    user_id=0,
                    page_table=tr[1],
                    get_last_token=fixed_glt,
                    kv_cache=kv_cache,
                    batch_size=upr,
                    skip_lm_head=skip_lm,
                )
                if not skip_lm:
                    self.extract_prefill_logits_to_host(
                        tt_out, l0, u0, fixed_glt, output_tensor, users_per_row_per_iter=upr
                    )
                ttnn.synchronize_device(mesh_device)
                self.clear_kv_caches()
                # Capture trace
                ho = self.prepare_inputs_prefill(t0, page_table=p0, trace_enabled=True, batched_prefill=True)
                hi = (ho[0], ho[3], ho[4])
                di = copy_host_to_device(hi, mesh_device=mesh_device)
                tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                tr = self.transform_and_embed_prefill_inputs_device(*di)
                tt_out = self.ttnn_prefill_forward(
                    tr[0],
                    rot_mats_global=rot_g,
                    rot_mats_local=rot_l,
                    user_id=0,
                    page_table=tr[1],
                    get_last_token=fixed_glt,
                    kv_cache=kv_cache,
                    batch_size=upr,
                    skip_lm_head=skip_lm,
                )
                ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                ttnn.synchronize_device(mesh_device)
                tc_ids[trace_key] = tid
                tc_inputs[trace_key] = di
                tc_outputs[trace_key] = tt_out
                self.clear_kv_caches()

            for iter_idx in range(num_iters):
                ti, pi, li, ui = self.prepare_row_sharded_prefill_iter(
                    tokens,
                    page_table,
                    prompt_lens,
                    iter_idx,
                    max_padded_len,
                    max_num_blocks,
                    users_per_row_per_iter=upr,
                )
                ho = self.prepare_inputs_prefill(ti, page_table=pi, trace_enabled=True, batched_prefill=True)
                hi = (ho[0], ho[3], ho[4])
                copy_host_to_device(hi, device_tensors=tc_inputs[trace_key], mesh_device=mesh_device)
                ttnn.execute_trace(mesh_device, tc_ids[trace_key], cq_id=0, blocking=False)
                if not skip_lm:
                    self.extract_prefill_logits_to_host(
                        tc_outputs[trace_key], li, ui, fixed_glt, output_tensor, users_per_row_per_iter=upr
                    )
        else:
            for iter_idx in range(num_iters):
                ti, pi, li, ui = self.prepare_row_sharded_prefill_iter(
                    tokens,
                    page_table,
                    prompt_lens,
                    iter_idx,
                    max_padded_len,
                    max_num_blocks,
                    users_per_row_per_iter=upr,
                )
                tt_out = self.run_row_sharded_prefill_forward(
                    ti, pi, kv_cache, fixed_glt, skip_lm_head=skip_lm, batch_size=upr
                )
                if not skip_lm:
                    self.extract_prefill_logits_to_host(
                        tt_out, li, ui, fixed_glt, output_tensor, users_per_row_per_iter=upr
                    )

        ttnn.synchronize_device(mesh_device)

        # If we reordered, the output is in row-major order over new_order. Build
        # an inverse permutation back to the caller-supplied user order and trim
        # padded duplicates so the caller sees exactly ``original_n`` users.
        if new_order is not None:
            inverse_order = [-1] * original_n
            for new_pos, orig_idx in enumerate(new_order):
                if 0 <= orig_idx < original_n and inverse_order[orig_idx] == -1:
                    inverse_order[orig_idx] = new_pos
            assert all(p >= 0 for p in inverse_order), "internal: not all original users covered by new_order"
            select_idx = torch.as_tensor(inverse_order, dtype=torch.long)
        else:
            select_idx = None

        if sampling_params is not None:
            # GPT-OSS always emits <|channel|> (token 200005) as the first generated token
            # regardless of prompt content. Skipping lm_head and returning this hardcoded
            # token saves ~100ms/user by avoiding the 201K-vocab matmul. vLLM device
            # sampling accepts this as a pre-sampled token ID.
            CHANNEL_TOKEN_ID = 200005
            out_n = original_n if new_order is not None else actual_batch_size
            return torch.full((out_n, 1), CHANNEL_TOKEN_ID, dtype=torch.int64), torch.zeros(
                out_n, 1, dtype=torch.float32
            )

        out = output_tensor[:actual_batch_size]
        if select_idx is not None:
            out = out[select_idx]
        return out

    def prepare_inputs_decode(self, tokens, current_pos, page_table=None):
        """
        Prepare inputs for decode mode - matches tt_transformers interface (4 values).
        Returns: tokens, current_pos, rope_idxs, page_table

        Note: rope_idxs are position indices that will be used with get_rot_mats()
        for on-device RoPE embedding lookup.
        """
        host_inputs = self.prepare_decode_inputs_host(tokens, current_pos, page_table)
        device_inputs = copy_host_to_device(host_inputs, mesh_device=self.mesh_device)
        # Return 4 values to match tt_transformers interface:
        # tokens, current_pos, rope_idxs, page_table
        return (
            device_inputs[0],  # tokens
            device_inputs[1],  # current_pos
            device_inputs[2],  # rope_idxs - position indices for embedding lookup
            device_inputs[3],  # page_table
        )

    def get_tt_pos_idx(self, current_pos):
        if isinstance(current_pos, ttnn.Tensor):
            return current_pos
        else:
            # Ensure position indices are non-negative (matches tt-transformers)
            B = current_pos.shape[0]
            rot_current_pos = torch.maximum(current_pos, torch.tensor(0, dtype=torch.int64))
            rot_current_pos = rot_current_pos.reshape(1, B)  # [1, batch]
            assert rot_current_pos.shape == (1, B), "rot_current_pos must be a [1, batch] tensor"
            if self.rope_setup.use_qk_fused:
                # One cos/sin row per Q user followed by one per K user (fused QK RoPE).
                rot_current_pos = rot_current_pos.repeat(1, 2)
            assert torch.min(rot_current_pos) >= 0, "rot_current_pos must be non-negative"
            # Add padding if needed
            n = rot_current_pos.shape[-1]
            pad_size = nearest_32(n) - n
            rot_current_pos = torch.nn.functional.pad(rot_current_pos, (0, pad_size), "constant", 0)
            mesh_mapper = (
                ttnn.ShardTensor2dMesh(self.mesh_device, dims=(-1, None), mesh_shape=self.mesh_device.shape)
                if self.users_row_sharded
                else ttnn.ReplicateTensorToMesh(self.mesh_device)
            )
            rope_idxs = ttnn.as_tensor(
                rot_current_pos,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=mesh_mapper,
            )

            return rope_idxs

    def prepare_decode_inputs_host(self, tokens, current_pos, page_table=None):
        """
        Prepare decode inputs on host before transferring to device.
        Matches tt-transformers Transformer.prepare_decode_inputs_host (model.py lines 204-252).

        Args:
            tokens: torch.Tensor of shape [batch] with token ids
            current_pos: torch.Tensor of shape [batch] with current positions
            page_table: Optional page table for paged attention

        Returns:
            Tuple of (tokens, current_pos_tt, rope_idxs, page_table) all as ttnn tensors on host
        """
        B = tokens.shape[0]
        if current_pos.dim() == 0:
            current_pos = current_pos.unsqueeze(0)
        assert current_pos.shape[0] == B, "Batch size mismatch"

        # Pad token buffer to 32 for non-row-sharded b<32 (TTSampling requirement)
        if not self.users_row_sharded and tokens.view(-1).shape[-1] < 32:
            tokens = torch.nn.functional.pad(tokens.view(-1), (0, 32 - len(tokens.view(-1))), "constant", 0)
        if self.users_row_sharded:
            mesh_mapper = ttnn.ShardTensor2dMesh(self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape)
        else:
            mesh_mapper = ttnn.ReplicateTensorToMesh(self.mesh_device)
        tokens = ttnn.from_torch(tokens.squeeze(), device=None, dtype=ttnn.uint32, mesh_mapper=mesh_mapper)
        tokens = ttnn.unsqueeze_to_4D(tokens)

        rope_idxs = self.get_tt_pos_idx(current_pos)

        # Prepare current position tensor
        current_pos_tt = ttnn.from_torch(current_pos, device=None, dtype=ttnn.int32, mesh_mapper=mesh_mapper)

        # Prepare page table if provided
        if page_table is not None:
            page_table = ttnn.from_torch(page_table, device=None, dtype=ttnn.int32, mesh_mapper=mesh_mapper)

        return tokens, current_pos_tt, rope_idxs, page_table

    def set_prefill_trace_last_token(self, last_token_idx):
        """Generator hook, before a traced prefill: the prompt's last token index (relative to the traced chunk), or
        None (batched / unknown: the trace computes logits of all rows). prepare_prefill_inputs_trace, which the
        generator calls before the compile pass, the capture and every replay, writes its tile into the selection.
        gpt-oss-20b on a Blackhole 1x4 mesh only (select_last_tile_by_matmul): other models and meshes ignore it, and
        their traces compute the logits of all rows as before."""
        self._trace_last_token = last_token_idx if self.select_last_tile_by_matmul else None

    def _trace_tile_select(self, seq_len, batch_size):
        """Point the traced forward at the last token's tile (_trace_last_token) of a seq_len prefill: write the
        one-hot rows into the persistent selection of this length (allocated on first use, in the generator's prepare
        phase, as its own trace inputs are)."""
        last = self._trace_last_token
        self._trace_tile_seq = None
        if last is None or batch_size != 1 or seq_len % ttnn.TILE_SIZE or not 0 <= last < seq_len:
            return
        tile = (last // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        sel = torch.zeros(1, 1, ttnn.TILE_SIZE, seq_len, dtype=torch.float32)
        sel[0, 0, torch.arange(ttnn.TILE_SIZE), tile + torch.arange(ttnn.TILE_SIZE)] = 1.0
        host = ttnn.from_torch(
            sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device)
        )
        dev = self._trace_tile_sel.get(seq_len)
        if dev is None:
            self._trace_tile_sel[seq_len] = ttnn.to_device(
                host, self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        else:
            ttnn.copy_host_to_device_tensor(host, dev)
        self._trace_tile_seq = seq_len

    def prefill_trace_state(self):
        """Generator hook, right after prepare_prefill_inputs_trace: the tile selection of the trace just prepared (its
        length, or None: all rows). The generator keeps it with the prepared trace and hands it back
        (restore_prefill_trace_state) before a deferred capture, which runs after other buckets were prepared and does
        not prepare the inputs again, so the capture records the path the compile pass compiled."""
        return self._trace_tile_seq

    def restore_prefill_trace_state(self, state):
        """Generator hook, before capturing a prepared trace: see prefill_trace_state."""
        self._trace_tile_seq = state

    def prepare_prefill_inputs_trace(
        self, tokens, start_pos=0, page_table=None, chunk_page_table=None, last_token_idx=None, **kwargs
    ):
        """Prepare inputs on host so we later send them to device"""
        self._trace_tile_select(int(tokens.shape[-1]), int(kwargs.get("batch_size", 1)))
        host_inputs = self.prepare_inputs_prefill(
            tokens,
            start_pos=start_pos,
            page_table=page_table,
            chunk_page_table=chunk_page_table,
            trace_enabled=True,
            last_token_idx=last_token_idx,
            **kwargs,
        )
        return host_inputs

    def transform_and_embed_prefill_inputs_device(
        self,
        tokens,
        tt_page_table,
        tt_chunk_page_table,
        tt_chunk_start_idx=None,
    ):
        """Transform and embed tokens on device"""
        tokens_embd = ttnn.embedding(
            tokens,
            self.embedding_weight,
            layout=ttnn.TILE_LAYOUT,
            dtype=ttnn.bfloat16 if self.prefill_residual_bf16 else ttnn.bfloat8_b,
        )
        # Keep `tokens` allocated: trace replay updates this same device buffer via copy_host_to_device.
        # Deallocating it here breaks prefill trace replay with "Buffer must be allocated on device".
        if len(tokens_embd.shape) == 3:
            tokens_embd = ttnn.unsqueeze_to_4D(tokens_embd)
        return tokens_embd, tt_page_table, tt_chunk_page_table, tt_chunk_start_idx

    def prepare_inputs_prefill(
        self,
        tokens,
        start_pos=0,
        page_table=None,
        chunk_page_table=None,
        trace_enabled=False,
        last_token_idx=None,
        global_user_id=None,
        batch_size=1,
        user_id=0,
        batched_prefill=False,
        chunk_start_idx=None,
        **kwargs,
    ):
        """Prepare inputs for prefill mode

        Args:
            batched_prefill: If True, tokens is [num_rows, seq_len] and will be
                sharded across mesh rows. Each row processes a different user.
        """
        # Embed the tokens
        device = None if trace_enabled else self.mesh_device
        if not trace_enabled:
            self._trace_tile_seq = None  # an untraced forward computes the rows its caller asks for

        if batched_prefill:
            # Row-parallel batched prefill: tokens is [num_rows, seq_len]
            # Shard across mesh rows so each row gets one user's tokens [1, seq_len]
            num_rows = tokens.shape[0]
            seq_len_per_user = tokens.shape[1]
            tokens = tokens.reshape(num_rows, 1, 1, seq_len_per_user)
            tokens = ttnn.from_torch(
                tokens,
                device=device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape),
            )
        else:
            if tokens.dim() == 2:
                tokens = tokens.reshape(1, 1, 1, -1)
            tokens = ttnn.from_torch(tokens, device=device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

        if not trace_enabled:
            tokens_embd = ttnn.embedding(
                tokens,
                self.embedding_weight,
                layout=ttnn.TILE_LAYOUT,
                dtype=ttnn.bfloat16 if self.prefill_residual_bf16 else ttnn.bfloat8_b,
            )
            tokens.deallocate(True)

            # Ensure proper 4D shape
            if len(tokens_embd.shape) == 3:
                tokens_embd = ttnn.unsqueeze_to_4D(tokens_embd)

        # Prepare rotation matrices (slice from rope_setup like tt-transformers model.py lines 156-159).
        # Cached per sequence length: the slice runs on device, so recomputing it allocates. On a traced
        # prefill that allocation happens with the trace live -- and is then discarded, since the replay
        # uses the matrices that were bound when the trace was captured.
        # A batched prefill (batch_size users flattened into one row) rotates every user from position 0.
        seq_len = self.args.max_seq_len if trace_enabled else tokens_embd.shape[-2] // batch_size
        rot_mats_global = self._prefill_rope_slices.get(seq_len)
        if rot_mats_global is None:
            rot_mats_global = [
                self.rope_setup.cos_matrix_prefill[:, :, :seq_len, :],
                self.rope_setup.sin_matrix_prefill[:, :, :seq_len, :],
            ]
            self._prefill_rope_slices[seq_len] = rot_mats_global
        rot_mats_local = None

        # Prepare page tables if provided
        tt_page_table = None
        tt_chunk_page_table = None
        if page_table is not None:
            if self.users_row_sharded and page_table.shape[0] > 1:
                # Multi-user prefill: shard page table across rows
                tt_page_table = ttnn.from_torch(
                    page_table,
                    device=device,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape
                    ),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            elif self.users_row_sharded and page_table.shape[0] == 1:
                # Single-user prefill with row-sharding: create page table with valid entries
                # only on the target row to prevent KV cache corruption on other rows
                assert (
                    global_user_id is not None
                ), "global_user_id is required for single-user row-sharded prefill to target the correct mesh row"
                num_rows = self.mesh_device.shape[0]
                users_per_row = getattr(self.args, "max_local_batch_size", self.args.max_batch_size // num_rows)
                target_row = global_user_id // users_per_row

                # Create page table with -1 (invalid) for all rows except target
                full_page_table = torch.full((num_rows, page_table.shape[1]), -1, dtype=page_table.dtype)
                full_page_table[target_row] = page_table[0]

                tt_page_table = ttnn.from_torch(
                    full_page_table,
                    device=device,
                    mesh_mapper=ttnn.ShardTensor2dMesh(
                        self.mesh_device, dims=(0, None), mesh_shape=self.mesh_device.shape
                    ),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            else:
                # Single-user prefill or non-row-sharded: replicate page table
                tt_page_table = ttnn.from_torch(
                    page_table,
                    device=device,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
                    dtype=ttnn.int32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )

        # (a resumed prompt: ttnn_prefill_forward pads this table from the host copy, not by reading the device's back:
        # that read waits for every queued device op and idles the device while the rest of the prefill is dispatched)
        self._host_page_table = (
            page_table
            if (chunk_page_table is not None and page_table is not None and page_table.shape[0] == 1)
            else None
        )
        if chunk_page_table is not None:
            tt_chunk_page_table = ttnn.from_torch(
                chunk_page_table, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT
            )

        if chunk_start_idx is not None:
            tt_chunk_start_idx = ttnn.from_torch(
                torch.tensor([chunk_start_idx], dtype=torch.int32),
                device=device,
                dtype=ttnn.int32,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        else:
            tt_chunk_start_idx = None

        return (
            tokens if trace_enabled else tokens_embd,
            rot_mats_global,
            rot_mats_local,
            tt_page_table,
            tt_chunk_page_table,
            tt_chunk_start_idx,
        )

    def read_output_decode(self, tt_out, sample_rows, blocking=True):
        """Read a prepared slot range without compiling or allocating device buffers."""
        terminal = getattr(self, "decode_terminal", None)  # absent on host-only stand-ins of the model
        if terminal is not None and terminal.is_folded(tt_out):
            # Folded logits of the fused decode terminal path hold one user (row 0) spread over all 32 rows, so
            # there is no per-user row to select: read the whole tensor; process_output_decode unfolds it.
            if list(sample_rows) != [0]:
                raise ValueError(f"Fused decode serves one user (row 0); got sample rows {sample_rows}")
            return tt_out.cpu(blocking=blocking, cq_id=0)
        return self._host_readback.read(tt_out, sample_rows, blocking=blocking)

    def process_output_decode(self, tt_out, B, S=1, is_tokens=False, is_log_probs=False, sample_rows=None):
        """Process decode output and convert to torch tensors.

        Host-side TP gather for logits: the generator moves output to CPU
        before calling this method, so on-device allgather is not possible.
        """
        if is_tokens or is_log_probs:
            concat_out = self.concat_device_output(tt_out)
            # Token IDs or log probs: shape [1, 1, B] or [1, 1, 1, B] -> [B]
            return concat_out.reshape(-1)[:B]

        terminal = getattr(self, "decode_terminal", None)  # absent on host-only stand-ins of the model
        if terminal is not None and list(tt_out.shape) == [1, 1, ttnn.TILE_SIZE, terminal.width]:
            # Folded logits of the fused decode terminal path (one user).
            if sample_rows is not None and list(sample_rows) != [0]:
                raise ValueError(f"Fused decode serves one user (row 0); got sample rows {sample_rows}")
            device_tensors = ttnn.get_device_tensors(tt_out)[: terminal.tp]
            logits = terminal.unfold_host([ttnn.to_torch(t) for t in device_tensors])
            return logits.reshape(1, S, -1)[:B]

        # Host-side TP gather: concatenate TP shards per row, then DP rows.
        config = self.mesh_config.get_config(Mode.DECODE)
        if isinstance(tt_out, DecodeHostRows):
            if sample_rows is None or tuple(sample_rows) != tt_out.sample_rows:
                raise ValueError(f"Sampling rows {sample_rows} differ from readback rows {tt_out.sample_rows}")
            sample_rows = [
                (row // tt_out.batch_per_row) * tt_out.tensor.shape[-2] + row % tt_out.batch_per_row - tt_out.row_start
                for row in sample_rows
            ]
            tt_out = tt_out.tensor
        if config.tp > 1:
            device_tensors = ttnn.get_device_tensors(tt_out)
            tp = config.tp
            # Assemble the real vocabulary once. Per-row concatenations followed
            # by a DP concatenation copy the padded logits twice, including shards
            # containing only padding. EP replicas still use just the first row.
            num_rows = len(device_tensors) // tp if self.users_row_sharded else 1
            if sample_rows is not None:
                batch_per_row = device_tensors[0].shape[-2]
                if (
                    not sample_rows
                    or len(sample_rows) != B
                    or len(set(sample_rows)) != B
                    or any(row < 0 or row >= num_rows * batch_per_row for row in sample_rows)
                ):
                    raise ValueError(f"Invalid compact sampling rows {sample_rows} for batch {B}")
                first_row = sample_rows[0] // batch_per_row
                first = self._decode_host_shard(device_tensors[first_row * tp])
                width = first.shape[-1]
                shape = list(first.shape)
                shape[-2], shape[-1] = B, self.vocab_size
                # vLLM samples in FP32. Cast while copying the selected shards
                # instead of writing and then converting a full BF16 buffer.
                torch_out = torch.empty(shape, dtype=torch.float32, device=first.device)
                for r in range(num_rows):
                    selected = [
                        (i, row % batch_per_row) for i, row in enumerate(sample_rows) if row // batch_per_row == r
                    ]
                    if not selected:
                        continue
                    output_rows = [i for i, _ in selected]
                    local_rows = [row for _, row in selected]
                    contiguous_rows = output_rows == list(
                        range(output_rows[0], output_rows[0] + len(output_rows))
                    ) and local_rows == list(range(local_rows[0], local_rows[0] + len(local_rows)))
                    for c in range((self.vocab_size + width - 1) // width):
                        shard = (
                            first if r == first_row and c == 0 else self._decode_host_shard(device_tensors[r * tp + c])
                        )
                        start = c * width
                        valid = min(width, self.vocab_size - start)
                        if contiguous_rows:
                            torch_out[..., output_rows[0] : output_rows[-1] + 1, start : start + valid].copy_(
                                shard[..., local_rows[0] : local_rows[-1] + 1, :valid]
                            )
                        else:
                            torch_out[..., output_rows, start : start + valid] = shard[..., local_rows, :valid].to(
                                torch_out.dtype
                            )
                return torch_out.reshape(B, S, self.vocab_size)
            first = self._decode_host_shard(device_tensors[0])
            shard_width = first.shape[-1]
            batch_per_row = first.shape[-2]
            output_shape = list(first.shape)
            output_shape[-2] *= num_rows
            output_shape[-1] = self.vocab_size
            torch_out = torch.empty(output_shape, dtype=first.dtype, device=first.device)
            for r in range(num_rows):
                for c in range((self.vocab_size + shard_width - 1) // shard_width):
                    shard = first if r == 0 and c == 0 else self._decode_host_shard(device_tensors[r * tp + c])
                    start = c * shard_width
                    width = min(shard_width, self.vocab_size - start)
                    torch_out[..., r * batch_per_row : (r + 1) * batch_per_row, start : start + width].copy_(
                        shard[..., :width]
                    )
        else:
            torch_out = self.concat_device_output(tt_out)
            if sample_rows is not None:
                torch_out = torch_out[..., sample_rows, :]
        # Trim vocabulary padding after TP gather, preserving the returned rows.
        # B is the serving limit; a bucketed decode can return fewer rows.
        return torch_out[:, :, :B, : self.vocab_size].reshape(-1, S, self.vocab_size)

    @staticmethod
    def _decode_host_shard(tensor):
        # The aligned row-major host buffer already has Torch's layout. Borrow
        # that storage while assembling the independently owned output; the
        # sampler must never mutate a TT host buffer through this temporary view.
        if (
            tensor.layout == ttnn.ROW_MAJOR_LAYOUT
            and tensor.storage_type() == ttnn.StorageType.HOST
            and tuple(tensor.shape) == tuple(tensor.padded_shape)
            and tensor.shape[-1] % 32 == 0
        ):
            return tensor.to_torch_with_padded_shape()
        return ttnn.to_torch(tensor)

    def concat_device_output(self, tt_out):
        """Convert multi-device tensor to torch tensor"""
        if self.users_row_sharded:
            tt_output_tensor = ttnn.get_device_tensors(tt_out)[:: self.mesh_device.shape[1]]
            return torch.concat([ttnn.to_torch(t) for t in tt_output_tensor], dim=-2)
        else:
            tt_output_tensor = ttnn.get_device_tensors(tt_out)[0]
            tt_output_tensor = tt_output_tensor.cpu(blocking=True, cq_id=0)
            return ttnn.to_torch(tt_output_tensor)

    def process_output_prefill(self, tt_out, last_token_idx):
        """Process prefill output and extract last token logits.

        Host-side TP gather: the generator moves logits to CPU before calling
        this method, so on-device allgather is not possible here.
        """
        config = self.mesh_config.get_config(Mode.PREFILL)
        if config.tp > 1:
            # Select the rows on each vocab shard first, then concatenate only those: the same values as indexing the
            # concatenated [..., 32, vocab] tile. Row-major host shards are borrowed (_decode_host_shard), and the
            # concat copies the selected rows out of them. Measured on host, 4 x [1, 1, 32, 65536] bf16, one row:
            # 2.10 -> 0.02 ms (ttnn.to_torch of every shard + concat of all 32 rows).
            device_tensors = ttnn.get_device_tensors(tt_out)
            rows = [self._decode_host_shard(device_tensors[i])[..., last_token_idx, :] for i in range(config.tp)]
            return torch.cat(rows, dim=-1)[..., : self.vocab_size]
        torch_output = ttnn.to_torch(ttnn.get_device_tensors(tt_out)[0])
        result = torch_output[..., last_token_idx, : self.vocab_size]
        return result

    def process_output_prefill_rows(self, tt_out, rows):
        """Logits of a batched prefill whose forward ran the head on one row per slot ([1, 1, B padded to 32,
        vocab / TP] per device, row b = slot b): one untilize and readback, then [1, 1, vocab] for each slot in rows
        (the per-user value process_output_prefill returns)."""
        host = ttnn.untilize(tt_out, use_multicore=True).cpu()
        tt_out.deallocate(True)
        out = self.process_output_prefill(host, last_token_idx=slice(None))  # [1, 1, B, vocab]
        return [out[..., int(r) : int(r) + 1, :].reshape(1, 1, -1) for r in rows]

    def process_output_prefill_batched(self, tt_out, last_token_idxs, users_per_row=1, seq_len_per_user=None):
        """Process row-parallel batched prefill output.

        Extracts logits from one device per row (first device of each row).
        Supports multiple users per row when users_per_row > 1.

        Args:
            tt_out: Multi-device output tensor
            last_token_idxs: List of last_token_idx per user (length = num_rows * users_per_row)
            users_per_row: Number of users per mesh row per iteration
            seq_len_per_user: Per-user sequence length (required when users_per_row > 1)

        Returns:
            List of per-user logit tensors (one per user)
        """
        num_cols = self.mesh_device.shape[1]
        device_tensors = ttnn.get_device_tensors(tt_out)
        results = []
        num_rows = self.mesh_device.shape[0]
        for row in range(num_rows):
            device_idx = row * num_cols
            dev_out = device_tensors[device_idx]
            if users_per_row > 1:
                # Batch all user slices on device, single D2H per row
                slices = []
                for u in range(users_per_row):
                    user_flat_idx = row * users_per_row + u
                    last_idx = last_token_idxs[user_flat_idx] if isinstance(last_token_idxs, list) else last_token_idxs
                    global_idx = u * seq_len_per_user + last_idx
                    sl = ttnn.slice(dev_out, (0, 0, global_idx, 0), (1, 1, global_idx + 1, dev_out.shape[-1]))
                    slices.append(sl)
                batched = ttnn.concat(slices, dim=2)
                for sl in slices:
                    sl.deallocate(True)
                torch_out = ttnn.to_torch(batched)
                batched.deallocate(True)
                for u in range(users_per_row):
                    results.append(torch_out[..., u, : self.vocab_size])
            else:
                last_idx = last_token_idxs[row] if isinstance(last_token_idxs, list) else last_token_idxs
                token_logit = ttnn.slice(dev_out, (0, 0, last_idx, 0), (1, 1, last_idx + 1, dev_out.shape[-1]))
                result = ttnn.to_torch(token_logit)[..., : self.vocab_size]
                token_logit.deallocate(True)
                results.append(result)
        return results
