# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace

import pytest
import torch

import ttnn
from models.ttt_compat.tt.common import Mode
from models.ttt_compat.tt.model_config import (
    ModelArgs,
    TensorGroup,
    batched_prefill_uses_per_user_kernels,
    compute_galaxy_padded_vocab_size,
    compute_galaxy_width_shard_cores,
    compute_padded_vocab_size,
    create_galaxy_ff1_out_reduce_scatter_memcfg,
    determine_device_name,
    disables_batched_prefill,
    should_pad_sampling_logits_to_power_of_2,
)


@torch.no_grad()
def test_native_phi3_reference_decoder_supplies_position_embeddings():
    from transformers import DynamicCache, Phi3Config, Phi3ForCausalLM

    config = Phi3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        original_max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Phi3ForCausalLM(config).eval()
    generator = torch.Generator().manual_seed(0)

    args = SimpleNamespace(
        reference_transformer=lambda wrap, load_checkpoint: model,
        head_dim=config.hidden_size // config.num_attention_heads,
        base_model_name="Phi-3-mini-128k-instruct",
        use_hf_rope=False,
    )

    for batch_size, seq_len in ((32, 1), (1, 128)):
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size, generator=generator)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = model.model.rotary_emb(hidden_states, position_ids)
        expected = model.model.layers[0](
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_values=DynamicCache(),
            use_cache=True,
        )
        expected = expected[0] if isinstance(expected, tuple) else expected

        reference_decoder = ModelArgs.reference_decoder(args)
        actual = reference_decoder(hidden_states, start_pos=0, freqs_cis_i=None)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("seq_len", [128, 4096])
def test_qwen_t3k_prefill_matmul_configs_match_across_batching(monkeypatch, seq_len):
    args = SimpleNamespace(
        base_model_name="Qwen3-32B",
        device_name="T3K",
        num_devices=8,
        max_grid_size=ttnn.CoreGrid(x=8, y=7),
        mlp2_grid=lambda _: (8, 8),
    )
    args.use_minimal_prefill_matmul = MethodType(ModelArgs.use_minimal_prefill_matmul, args)
    args.use_minimal_qkv_prefill_matmul = MethodType(ModelArgs.use_minimal_qkv_prefill_matmul, args)
    monkeypatch.setattr("models.ttt_compat.tt.model_config.is_blackhole", lambda: False)

    assert args.use_minimal_prefill_matmul(seq_len)
    assert args.use_minimal_qkv_prefill_matmul(seq_len)
    qkv = ModelArgs.get_attn_qkv_program_config.__wrapped__(args, Mode.PREFILL, seq_len)
    ff2 = ModelArgs.get_mlp_ff2_prg_config.__wrapped__(args, Mode.PREFILL, seq_len)
    assert isinstance(qkv, ttnn.MinimalMatmulConfig)
    assert isinstance(ff2, ttnn.MinimalMatmulConfig)


@pytest.mark.parametrize("users", [2, 4, 8])
def test_batched_prefill_ff2_follows_the_per_user_length(users):
    # Batched prefill flattens its users into one row dimension. FF2 must pick the kernel a single user of the
    # same length gets, or the prompt's logits depend on what it was batched with.
    args = object.__new__(ModelArgs)
    args.model_name, args.device_name, args.num_devices = "Qwen3-0.6B", "P150", 1
    args.cluster_shape, args.is_galaxy, args.prefill_len_cutoff = (1, 1), False, 512
    args.dim, args.hidden_dim, args.dram_shard_grid_width = 1024, 3072, 8
    args.max_grid_size = ttnn.CoreGrid(x=8, y=8)
    args.mlp2_grid = lambda _: (8, 8)

    def ff2(seq_len, per_user_seq_len=None):
        return ModelArgs.get_mlp_ff2_prg_config.__wrapped__(
            args, Mode.PREFILL, seq_len, None, per_user_seq_len=per_user_seq_len
        )

    alone = ff2(128)
    batched = ff2(users * 128, per_user_seq_len=128)
    assert isinstance(alone, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig)
    assert type(batched) is type(alone)
    assert batched.in0_block_w == alone.in0_block_w
    assert isinstance(ff2(users * 128), ttnn.MinimalMatmulConfig)


@pytest.mark.parametrize("users", [32])
def test_batched_prefill_qkv_block_follows_the_rows_of_one_matmul_call(users):
    # Attention.forward_prefill slices inputs longer than MAX_QKV_MM_SEQ_LEN rows, so per_core_M is sized for one
    # slice; sized for the whole batch it overflows L1.
    args = object.__new__(ModelArgs)
    args.model_name, args.device_name, args.num_devices = "Llama-3.1-8B-Instruct", "P150", 1
    args.cluster_shape, args.is_galaxy, args.dram_shard_grid_width = (1, 1), False, 8
    args.qkv_size, args.mesh_device = 6144, None

    config = ModelArgs.get_attn_qkv_program_config.__wrapped__(
        args, Mode.PREFILL, users * 128, None, per_user_seq_len=128
    )
    assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig)
    assert config.per_core_M == 2048 // ttnn.TILE_SIZE // 8


@pytest.mark.parametrize(
    "model_name,device_name,galaxy_row,qkv_minimal",
    [
        ("Qwen3-32B", "TG", False, False),
        ("Qwen3-32B", "P150x4", False, False),
        ("Llama-3.1-8B", "T3K", False, False),
        ("Llama-3.1-8B", "T3K", True, True),
    ],
)
def test_other_short_prefill_matmul_policies_are_preserved(model_name, device_name, galaxy_row, qkv_minimal):
    args = SimpleNamespace(
        base_model_name=model_name, device_name=device_name, is_galaxy_8_device_row_submesh=galaxy_row
    )
    args.use_minimal_prefill_matmul = MethodType(ModelArgs.use_minimal_prefill_matmul, args)
    assert not args.use_minimal_prefill_matmul(128)
    assert ModelArgs.use_minimal_qkv_prefill_matmul(args, 128) is qkv_minimal


@pytest.mark.parametrize(
    ("vocab_size", "num_devices", "expected"),
    [
        (151936, 1, 151936),
        (151936, 4, 151936),
        (151936, 8, 152064),
        (151936, 32, 152576),
        (32001, 2, 32064),
    ],
)
def test_compute_padded_vocab_size(vocab_size, num_devices, expected):
    padded_vocab_size = compute_padded_vocab_size(vocab_size, num_devices)

    assert padded_vocab_size == expected
    assert padded_vocab_size >= vocab_size
    assert padded_vocab_size % (32 * num_devices) == 0
    assert (padded_vocab_size // num_devices) % 32 == 0


def test_compute_padded_vocab_size_rejects_invalid_num_devices(expect_error):
    with expect_error(ValueError, "num_devices must be >= 1"):
        compute_padded_vocab_size(32000, 0)


@pytest.mark.parametrize(
    "optimizations",
    [
        "precision_cfg = {ff1_3: bfp8}",
        "fidelity_cfg = {li_ff1_3: hifi4}",
        "precision_cfg = {ff1_3: bfp8, wqkv: bf16}, fidelity_cfg = {li_ff1_3: hifi4}",
    ],
)
def test_parse_optimizations_accepts_either_section(optimizations):
    from models.ttt_compat.tt.model_config import parse_optimizations

    assert callable(parse_optimizations(optimizations))


@pytest.mark.parametrize(
    ("vocab_size", "num_devices", "expected"),
    [
        (128256, 32, 128 * 1024),
        (151936, 32, 152576),
        (152064, 32, 152576),
    ],
)
def test_compute_galaxy_padded_vocab_size(vocab_size, num_devices, expected):
    padded_vocab_size = compute_galaxy_padded_vocab_size(vocab_size, num_devices)

    assert padded_vocab_size == expected
    assert padded_vocab_size >= vocab_size
    assert padded_vocab_size % (32 * num_devices) == 0


@pytest.mark.parametrize(
    ("width", "expected"),
    [
        (768, 24),
        (1024, 32),
        (1280, 20),
        (2048, 32),
        (3584, 28),
        (4096, 32),
    ],
)
def test_compute_galaxy_width_shard_cores(width, expected):
    num_cores = compute_galaxy_width_shard_cores(width)

    assert num_cores == expected
    assert (width // num_cores) % 32 == 0


@pytest.mark.parametrize(
    ("hidden_dim", "expected_cores", "expected_shard_width"),
    [
        # Galaxy is 8x4. The reduce-scatter OUTPUT width is
        # hidden_dim // mesh_rows // mesh_cols -- the op computes the shape itself as
        # input_shape[dim] / ring_size, so this config describes the scattered width.
        # Llama-70B: 28672 // 8 // 4 = 896 = 28 * 32, so the 7x4 grid is exact.
        pytest.param(28672, 28, 32, id="llama-70b"),
        # Qwen-72B padded: 32768 // 8 // 4 = 1024, which 28 cores cannot tile-align; 32 can.
        pytest.param(32768, 32, 32, id="qwen-72b-padded"),
        # 14336 // 8 // 4 = 448, which 28 cores cannot fill at tile granularity, so the
        # shard rounds up to one tile and the grid over-covers (28 * 32 = 896 >= 448) --
        # the same padding the demo applies when it covers 896 with 30 * 32 = 960.
        pytest.param(14336, 28, 32, id="llama-8b-padded"),
    ],
)
def test_galaxy_ff1_out_reduce_scatter_memory_config(hidden_dim, expected_cores, expected_shard_width):
    memory_config = create_galaxy_ff1_out_reduce_scatter_memcfg(hidden_dim, mesh_rows=8, mesh_cols=4)

    assert memory_config.shard_spec.grid.num_cores() == expected_cores
    assert memory_config.shard_spec.shape == [32, expected_shard_width]


@pytest.mark.parametrize("hidden_dim", [28672, 32768])
def test_galaxy_ff1_shard_grid_exactly_covers_the_scattered_width(hidden_dim):
    """The shard grid must cover the reduce-scatter output width exactly, no more."""
    memory_config = create_galaxy_ff1_out_reduce_scatter_memcfg(hidden_dim, mesh_rows=8, mesh_cols=4)

    scattered_width = hidden_dim // 8 // 4
    covered = memory_config.shard_spec.grid.num_cores() * memory_config.shard_spec.shape[1]
    assert covered == scattered_width
    assert memory_config.shard_spec.shape[1] % 32 == 0


def test_galaxy_ff1_matches_the_validated_demo_ratio():
    """Cross-check against models/demos/llama3_70b_galaxy: 3840 in, 960 out, ratio 4."""
    memory_config = create_galaxy_ff1_out_reduce_scatter_memcfg(28672, mesh_rows=8, mesh_cols=4)

    covered = memory_config.shard_spec.grid.num_cores() * memory_config.shard_spec.shape[1]
    per_device_width = 28672 // 8
    assert covered == per_device_width // 4 == 896
    assert covered <= 960  # the demo's 30-core layout pads 896 up to 960


def test_compute_galaxy_width_shard_cores_rejects_non_positive_width(expect_error):
    with expect_error(ValueError, "positive multiple"):
        compute_galaxy_width_shard_cores(0)


@pytest.mark.parametrize(
    ("grid_x", "grid_y", "n_tiles", "expected"),
    [
        (11, 10, 48, (3, 8)),  # Qwen2.5-1.5B dim on a p150b
        (11, 10, 72, (4, 9)),  # Gemma-2-2B dim on a p150b
        (12, 10, 48, (2, 12)),
        (13, 10, 48, (2, 12)),
    ],
)
def test_find_grid_fits_the_blackhole_device_grid(monkeypatch, grid_x, grid_y, n_tiles, expected):
    monkeypatch.setattr("models.ttt_compat.tt.model_config.is_wormhole_b0", lambda: False)
    args = SimpleNamespace(max_grid_size=ttnn.CoreGrid(x=grid_x, y=grid_y))
    rows, cols = ModelArgs.find_grid(args, n_tiles)
    assert (rows, cols) == expected
    assert rows <= grid_y and cols <= grid_x
    assert n_tiles % (rows * cols) == 0


@pytest.mark.parametrize("num_chunks", [1, 2, 3, 4])
@pytest.mark.parametrize("num_devices", [1, 2, 4, 8])
@pytest.mark.parametrize(
    ("grid_x", "grid_y", "wormhole"), [(8, 8, True), (11, 10, False), (12, 10, False), (13, 10, False)]
)
def test_xattn_kv_prefill_mem_cfg_fits_the_device_grid(monkeypatch, grid_x, grid_y, wormhole, num_devices, num_chunks):
    monkeypatch.setattr("models.ttt_compat.tt.model_config.is_wormhole_b0", lambda: wormhole)
    args = SimpleNamespace(
        max_grid_size=ttnn.CoreGrid(x=grid_x, y=grid_y), n_kv_heads=8, num_devices=num_devices, head_dim=128
    )
    args.find_grid = MethodType(ModelArgs.find_grid, args)
    seq_len = num_chunks * 1632
    mem_cfg = ModelArgs.get_xattn_kv_prefill_mem_config(args, seq_len)
    shard_spec = mem_cfg.shard_spec
    size = shard_spec.grid.bounding_box().grid_size()
    assert size.x <= grid_x and size.y <= grid_y
    rows = max(1, 8 // num_devices) * seq_len
    assert shard_spec.shape[0] * shard_spec.grid.num_cores() == rows


@pytest.mark.parametrize(
    ("base_model_name", "padded_vocab_size", "sampling_splits", "expected"),
    [
        ("Llama-3.1-70B", 128256, 4, True),
        ("Llama-3.1-70B", 131072, 4, False),
        ("Llama-3.1-8B", 128256, 4, True),
    ],
)
def test_should_pad_sampling_logits_to_power_of_2(base_model_name, padded_vocab_size, sampling_splits, expected):
    assert should_pad_sampling_logits_to_power_of_2(base_model_name, padded_vocab_size, sampling_splits) is expected


def test_should_pad_sampling_logits_to_power_of_2_rejects_invalid_sampling_splits(expect_error):
    with expect_error(ValueError, "sampling_splits must be >= 1"):
        should_pad_sampling_logits_to_power_of_2("Llama-3.1-70B", 128256, 0)


@pytest.mark.parametrize(
    ("base_model_name", "device_name", "expected"),
    [
        ("Llama-3.1-8B", "P100", True),
        ("Llama-3.1-8B", "P150", False),
        ("Llama-3.1-8B", "P300", True),
        ("Llama-3.1-8B", "P150x4", True),
        ("Llama-3.1-8B", "P150x8", True),
        ("Llama-3.1-8B", "N150", False),
        ("Llama-3.1-8B", "T3K", False),
        ("Llama-3.2-1B", "P100", True),
        ("Llama-3.2-1B", "P150", True),
        ("Llama-3.2-1B", "N150", False),
        ("Qwen3-0.6B", "P100", True),
        ("Qwen3-0.6B", "P150", False),
        ("Qwen3-0.6B", "N150", False),
        ("Qwen3-32B", "P150x4", True),
        ("Qwen3-32B", "P150", False),
    ],
)
def test_disables_batched_prefill(base_model_name, device_name, expected):
    assert disables_batched_prefill(base_model_name, device_name) is expected


@pytest.mark.parametrize(
    ("base_model_name", "device_name", "expected"),
    [
        ("Llama-3.1-8B", "P150", True),
        ("Qwen3-0.6B", "P150", True),
        ("Llama-3.2-1B", "P150", False),
        ("Qwen3-1.7B", "P150", False),
        ("Llama-3.1-8B", "P100", False),
        ("Llama-3.1-8B", "P150x4", False),
        ("Llama-3.1-8B", "N150", False),
    ],
)
def test_batched_prefill_uses_per_user_kernels(base_model_name, device_name, expected):
    assert batched_prefill_uses_per_user_kernels(base_model_name, device_name) is expected


@pytest.mark.parametrize(
    "num_devices, expected",
    [(1, "P150"), (2, "P300"), (4, "P150x4"), (8, "P150x8"), (32, "BHGLX")],
)
def test_quasar_takes_the_blackhole_device_names(num_devices, expected):
    mesh_device = SimpleNamespace(
        arch=lambda: ttnn.device.Arch.QUASAR,
        get_num_devices=lambda: num_devices,
        dram_grid_size=lambda: SimpleNamespace(x=2),
    )
    assert determine_device_name(mesh_device) == expected


def _llama_model_args(device_name="P150"):
    args = object.__new__(ModelArgs)
    args.model_name = "Llama-3.1-8B-Instruct"
    args.device_name = device_name
    args.dram_grid_size = SimpleNamespace(x=8)
    return args


@pytest.mark.parametrize(
    ("tensor_group", "n"),
    [
        (TensorGroup.WQKV, 6144),
        (TensorGroup.WO, 4096),
        (TensorGroup.FF2, 4096),
        (TensorGroup.FF1_FF3, 14336),
    ],
)
def test_llama31_8b_p150_uses_projection_specific_dram_reader_counts(tensor_group, n):
    args = _llama_model_args()

    assert args.get_dram_sharded_matmul_num_workers(tensor_group, n) == 2


def test_llama31_8b_p150_uses_one_dram_reader_when_padded_shards_cannot_split_evenly():
    args = _llama_model_args()

    # PAD_MLP_CORES=9 pads the gate/up width to 14,400, or 57 tiles per P150 DRAM bank.
    assert args.get_dram_sharded_matmul_num_workers(TensorGroup.FF1_FF3, 14400) == 1


def test_llama31_8b_dram_reader_counts_remain_default_on_unvalidated_devices():
    args = _llama_model_args(device_name="P300")

    for tensor_group in (TensorGroup.WQKV, TensorGroup.WO, TensorGroup.FF1_FF3, TensorGroup.FF2):
        assert args.get_dram_sharded_matmul_num_workers(tensor_group, 14336) == 1


@pytest.mark.parametrize(
    "device_name,model_name,seq_len,expected_override",
    [
        ("N150", "Llama-3.1-8B", 480, None),
        ("N150", "Llama-3.1-8B", 512, 4),
        ("N150", "Llama-3.1-8B", 1024, 4),
        ("N150", "Llama-3.1-8B", 2048, 4),
        ("N150", "Llama-Krikri-8B-Base", 512, 4),
        ("N150", "Llama-3.2-3B", 512, None),
        ("P100", "Llama-3.1-8B", 480, None),
        ("P100", "Llama-3.1-8B", 512, 4),
        ("P100", "Llama-3.1-8B", 2048, 4),
        ("P150", "Llama-3.1-8B", 512, None),
        ("T3K", "Llama-3.1-8B", 512, None),
    ],
)
def test_llama8_n150_prefill_k_block_scope(device_name, model_name, seq_len, expected_override):
    args = _llama_model_args(device_name)
    args.model_name = model_name
    args.dim = 4096
    args.hidden_dim = 14336
    args.cluster_shape = (1, 1)
    args.prefill_len_cutoff = 512
    args.dram_shard_grid_width = 8
    args.is_galaxy = False
    args.mlp1_3_grid = lambda seq_len: (8, 8)
    overrides = []

    def matmul_config(**kwargs):
        overrides.append(kwargs["in0_block_w"])
        return ModelArgs.matmul_config(args, **kwargs)

    args.matmul_config = matmul_config
    config = args.get_mlp_ff1_3_prg_config(Mode.PREFILL, seq_len)
    assert overrides == [expected_override]
    assert config.in0_block_w == (4 if expected_override else 8)
    assert (args.dim // ttnn.TILE_SIZE) % config.in0_block_w == 0


@pytest.mark.parametrize("key", ["hidden_act", "hidden_activation"])
def test_gelu_pytorch_tanh_maps_to_gelu_tanh(key):
    activation = ModelArgs._get_hidden_activation_type(None, {key: "gelu_pytorch_tanh"})
    assert activation.op_type == ttnn.UnaryOpType.GELU_TANH


@pytest.mark.parametrize(
    ("mesh_shape", "dim", "distributed_prefill_norm", "mode", "expected"),
    [
        ((1, 2), 4096, False, Mode.PREFILL, False),  # default: dim 4096 gathers the full width for the prefill norm
        ((1, 2), 4096, True, Mode.PREFILL, True),  # opted in
        ((1, 2), 4096, True, "prefill", True),  # string modes (Transformer.process_hidden_states_after_prefill_trace)
        ((1, 2), 4096, True, Mode.DECODE, False),  # decode is unchanged
        ((1, 1), 4096, True, Mode.PREFILL, False),  # nothing to distribute on one device
        ((1, 2), 5120, False, Mode.PREFILL, True),  # dim > 4096 always distributes it
    ],
)
def test_distributed_prefill_norm_is_opt_in_for_dim_4096_and_below(
    mesh_shape, dim, distributed_prefill_norm, mode, expected
):
    args = object.__new__(ModelArgs)
    args.mesh_device = SimpleNamespace(shape=mesh_shape)
    args.is_multichip = mesh_shape[0] * mesh_shape[1] > 1
    args.dim = dim
    args.distributed_prefill_norm = distributed_prefill_norm

    assert args.is_distributed_norm(mode) is expected
