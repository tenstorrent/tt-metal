# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
GPT-OSS demo using tt_transformers generation pipeline

Integrates GPT-OSS with tt_transformers infrastructure for:
- Paged attention support
- Sophisticated generation loop with sampling
- Performance profiling and benchmarking
- Multi-user batch generation capability

Updated to use refactored TestFactory and MeshConfig patterns:
- Uses parametrize_mesh_with_fabric() for consistent mesh setup
- Uses TestFactory.setup_test() for unified configuration
- Passes mesh_config to create_tt_model for proper sharding
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.sampling import SamplingParams
from models.common.utility_functions import is_blackhole, is_quasar
from models.experimental.ops.quasar.gpt_oss.tests.test_factory import TestFactory, parametrize_mesh_with_fabric

# Import GPT-OSS components using our refactored patterns
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.tt.common import create_tt_model
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import throughput_experts_supported_on_arch
from models.demos.utils.device_sku import get_current_device_sku_name
from models.demos.utils.llm_demo_utils import create_benchmark_data, verify_perf
from models.demos.utils.model_targets import resolve_perf_targets
from models.perf.benchmarking_utils import BenchmarkProfiler
from models.ttt_compat.demo.simple_text_demo import create_tt_page_table, load_inputs
from models.ttt_compat.tt.common import PagedAttentionConfig, get_padded_prefill_len, preprocess_inputs_prefill

# Import specific utilities from tt_transformers
from models.ttt_compat.tt.generator import Generator, create_submeshes
from models.ttt_compat.tt.model_config import determine_device_name

# Decode steps recorded when ttnn logging (graph capture) is on -- see the cap in the demo body.
_CAPTURE_MAX_GENERATED_TOKENS = 8


def create_long_context_page_table(
    global_batch_size: int,
    mesh_rows: int,
    paged_attention_config: PagedAttentionConfig,
    long_context_user_per_row: int = 0,
) -> torch.Tensor:
    """Create page table where one user per row gets all blocks.

    For long-context scenarios (e.g., 128k tokens), we want a single user per row
    to have access to the entire page table for that row, while other users
    (padding for decode batch size) have empty page tables.

    Args:
        global_batch_size: Total batch size across all rows (e.g., 128)
        mesh_rows: Number of rows in the mesh (e.g., 4 for 4x8)
        paged_attention_config: Paged attention configuration with block info
        long_context_user_per_row: Which user index (0-31) gets full allocation

    Returns:
        Page table tensor [global_batch_size, blocks_per_row]
    """
    users_per_row = global_batch_size // mesh_rows
    blocks_per_row = paged_attention_config.max_num_blocks

    # Initialize with -1 (invalid) for all users
    page_table = torch.full((global_batch_size, blocks_per_row), -1, dtype=torch.int32)

    for row in range(mesh_rows):
        # User index that gets the full page table for this row
        long_user_idx = row * users_per_row + long_context_user_per_row
        # Assign all blocks sequentially to this user
        page_table[long_user_idx, :] = torch.arange(blocks_per_row, dtype=torch.int32)

    return page_table


def prepare_gpt_oss_generator_args(
    num_devices,
    data_parallel,
    mesh_device,
    global_batch_size,
    optimizations,
    max_seq_len,
    page_params,
    paged_attention,
    mesh_config=None,
    state_dict=None,
    users_row_sharded=False,
    long_context_mode=False,
):
    """Prepare generator args using GPT-OSS create_tt_model (clean version)

    Args:
        long_context_mode: If True, allocate all page blocks to user 0 of each row
                          for single-user long-context (e.g., 128k) scenarios.
                          Also disables throughput experts since single-user prefill
                          is not compatible with all_to_all dispatch/combine.
    """
    submesh_devices = create_submeshes(mesh_device, data_parallel)

    # Hybrid requires a model per submesh
    model_args = []
    model = []
    tt_kv_cache = []

    paged_attention_config = (
        PagedAttentionConfig(
            block_size=page_params["page_block_size"],
            max_num_blocks=page_params["page_max_num_blocks_per_dp"],
        )
        if paged_attention
        else None
    )

    # Quasar bring-up knob: build only the first N decoder layers. Each layer's experts cost
    # ~448 MB (down_proj is 32 x 2880 x 2880 at bf4 = 149 MB, gate_up twice that), so the full
    # 24-layer gpt-oss-20b needs ~10.7 GB of expert weights alone and a 1x1 mesh runs out of DRAM
    # on the last layer. On Quasar, where the model uses bfloat16, each layer's experts cost ~1.6 GB.
    # ModelArgs stamps n_layers into the weight-cache metadata
    # (model_config.py:349), so a partial build cannot be mistaken for a full one. Generated text
    # is meaningless with N < n_layers -- this is for getting ops to run, not for accuracy.
    n_layers_override = os.getenv("QSR_N_LAYERS")
    num_layers = int(n_layers_override) if n_layers_override else None
    if num_layers is not None:
        logger.info(f"QSR_N_LAYERS={num_layers}: building only the first {num_layers} decoder layers")

    for submesh in submesh_devices:
        # Use GPT-OSS create_tt_model directly!
        use_throughput = mesh_device.shape[0] > 1 and global_batch_size > 1 and throughput_experts_supported_on_arch()
        logger.info(f"Creating GPT-OSS model for submesh {submesh} with throughput experts: {use_throughput}")
        logger.info(
            "Prefetch: PREFETCH_WITH_SPARSE_MATMUL="
            f"{os.environ.get('PREFETCH_WITH_SPARSE_MATMUL', '0')} "
            "PREFETCH_WITH_EXPERIMENTAL_MATMUL="
            f"{os.environ.get('PREFETCH_WITH_EXPERIMENTAL_MATMUL', '0')}"
        )
        model_args_i, model_i, tt_kv_cache_i, state_dict = create_tt_model(
            submesh,
            num_layers=num_layers,
            max_batch_size=global_batch_size // data_parallel,
            optimizations=optimizations,
            max_seq_len=max_seq_len,
            paged_attention_config=paged_attention_config,
            dtype=ttnn.bfloat8_b,
            state_dict=state_dict,
            mesh_config=mesh_config,  # Pass mesh config for proper sharding
            users_row_sharded=users_row_sharded,
            use_throughput_experts=use_throughput,
        )
        model_args.append(model_args_i)
        model.append(model_i)
        tt_kv_cache.append(tt_kv_cache_i)

    # Page table will be created using tt-transformers infrastructure after input preprocessing
    if paged_attention:
        if long_context_mode and users_row_sharded:
            # Long-context mode: one user per row gets all blocks
            page_table = create_long_context_page_table(
                global_batch_size,
                mesh_device.shape[0],
                paged_attention_config,
                long_context_user_per_row=0,
            )
        elif users_row_sharded:
            # If users are sharded on rows of mesh, we need a separate page table for each row
            page_tables = [
                create_tt_page_table(
                    global_batch_size // mesh_device.shape[0],
                    data_parallel,
                    paged_attention_config,
                )
                for _ in range(mesh_device.shape[0])
            ]
            # Concat the separate page tables into a single page table
            page_table = torch.concat(page_tables, dim=0) if page_tables else None
        else:
            page_table = create_tt_page_table(
                global_batch_size,
                data_parallel,
                paged_attention_config,
            )
    else:
        page_table = None

    # Host code, safe to reuse tokenizer from the 1st model
    tokenizer = model_args[0].tokenizer
    processor = model_args[0].processor
    return model_args, model, page_table, tt_kv_cache, tokenizer, processor, paged_attention_config


# run_in_ci=True selects the variants that fire under CI=true; everything else
# is skipped in setup. Long-sequence prefill variants (prefill_1k / 64k / 128k)
# are kept out of CI because runner availability is limited and we only want
# the canonical prefill_128 sanity to run on every push. Local / release
# invocations can still target them explicitly with -k.
# DEMO_TIMEOUT_S overrides the 2 h limit, for slow targets such as the Quasar emulator.
@pytest.mark.timeout(int(os.getenv("DEMO_TIMEOUT_S", "7200")))
@pytest.mark.parametrize(
    "input_prompts, data_parallel, batch_size, repeat_batches, max_seq_len, max_generated_tokens, page_params, sampling_params, enable_decode_trace, enable_prefill_trace, warmup_prefill, users_row_sharded, long_context_mode, stop_at_eos, run_in_ci",
    [
        (
            "models/experimental/ops/quasar/gpt_oss/demo/sample_prompts/input_data_questions_prefill_128.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            4 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 4 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding),
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            True,  # stop_at_eos
            True,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_1k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            4 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 4 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            True,  # stop_at_eos
            False,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_4k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            4 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 4 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            True,  # stop_at_eos
            False,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_8k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            8 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 8 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            False,  # stop_at_eos
            False,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_16k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            16 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 16 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            False,  # stop_at_eos
            False,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_32k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            32 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 32 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            False,  # stop_at_eos
            False,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_64k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            64 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 64 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding),
            True,  # enable_decode_trace
            False,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            False,  # stop_at_eos
            False,  # run_in_ci
        ),
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_128k.json",  # input_prompts
            1,  # data_parallel
            1,  # batch_size
            1,  # repeat_batches
            128 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 128 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding),
            True,  # enable_decode_trace
            False,  # enable_prefill_trace
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            False,  # stop_at_eos
            False,  # run_in_ci
        ),
        # Batch 128
        (
            "models/experimental/ops/quasar/gpt_oss/demo/sample_prompts/input_data_questions_prefill_128.json",  # input_prompts
            1,  # data_parallel
            128,  # batch_size
            1,  # repeat_batches
            128 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 128 * 1024 // 64},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            True,  # users_row_sharded
            False,  # long_context_mode
            True,  # stop_at_eos
            True,  # run_in_ci
        ),
        # Batch 128 with logprobs (top-5)
        (
            "models/experimental/ops/quasar/gpt_oss/demo/sample_prompts/input_data_questions_prefill_128.json",  # input_prompts
            1,  # data_parallel
            128,  # batch_size
            1,  # repeat_batches
            128 * 1024,  # max_seq_len
            200,  # max_generated_tokens
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 128 * 1024 // 64},  # page_params
            {
                "temperature": 0,
                "top_p": 0.08,
                "enable_log_probs": True,
                "num_logprobs": 5,
            },  # sampling_params with logprobs
            True,  # enable_decode_trace
            True,  # enable_prefill_trace
            False,  # warmup_prefill
            True,  # users_row_sharded
            False,  # long_context_mode
            True,  # stop_at_eos
            False,  # run_in_ci
        ),
        # Long-context mode: 1 user per row with 128k tokens, batch=128 for decode throughput
        (
            "models/ttt_compat/demo/sample_prompts/input_data_long_128k.json",  # input_prompts (128k prompt)
            1,  # data_parallel
            128,  # batch_size (32 per row, but only 1 real user per row)
            1,  # repeat_batches
            128 * 1024,  # max_seq_len (128k tokens)
            50,  # max_generated_tokens (reduced for long context)
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 128 * 1024 // 64},  # 2048 blocks for 128k
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            False,  # enable_prefill_trace
            False,  # warmup_prefill
            True,  # users_row_sharded
            True,  # long_context_mode - single user per row gets all page blocks
            True,  # stop_at_eos
            False,  # run_in_ci
        ),
        # Long-context mode: short prefill, long decode
        (
            "models/experimental/ops/quasar/gpt_oss/demo/sample_prompts/input_data_questions_prefill_128.json",  # input_prompts (128 token prompt)
            1,  # data_parallel
            128,  # batch_size (32 per row, but only 1 real user per row)
            1,  # repeat_batches
            128 * 1024,  # max_seq_len (128k tokens)
            130000,  # max_generated_tokens (reduced for long context)
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 128 * 1024 // 64},  # 2048 blocks for 128k
            {"temperature": 0, "top_p": 0.08},  # sampling_params (greedy decoding)
            True,  # enable_decode_trace
            False,  # enable_prefill_trace
            False,  # warmup_prefill
            True,  # users_row_sharded
            True,  # long_context_mode - single user per row gets all page blocks
            False,  # stop_at_eos
            False,  # run_in_ci
        ),
        # Seqlen sweep: 1k-128k context lengths, one step per seqlen (on single-row meshes, >64k steps are skipped)
        (
            [
                "models/ttt_compat/demo/sample_prompts/input_data_long_1k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_2k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_4k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_8k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_16k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_32k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_64k.json",
                "models/ttt_compat/demo/sample_prompts/input_data_long_128k.json",
            ],  # input_prompts: list of 8 files, one per sweep step
            1,  # data_parallel
            1,  # batch_size
            8,  # repeat_batches (one per seqlen step)
            128 * 1024,  # max_seq_len (single-row meshes cap at 64k via is_seqlen_sweep guard)
            32,  # max_generated_tokens (minimal decode to verify prefill works)
            {"page_block_size": 64, "page_max_num_blocks_per_dp": 2048},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params
            True,  # enable_decode_trace
            False,  # enable_prefill_trace (avoid trace memory issues at 128k)
            False,  # warmup_prefill
            False,  # users_row_sharded
            False,  # long_context_mode
            True,  # stop_at_eos
            # run_in_ci=False: the GPT-OSS e2e pipeline runs this demo file without a -k filter, so a
            # CI-enabled seqlen-sweep case would be collected by the regular e2e job and fail. GPT-OSS is
            # descoped from the sweep pipeline pending #48533; keep this case out of CI until re-scoped
            # (the sweep pipeline will select it explicitly via -k "seqlen-sweep").
            False,  # run_in_ci
        ),
    ],
    ids=[
        "prefill_128",
        "prefill_1k",
        "prefill_4k",
        "prefill_8k",
        "prefill_16k",
        "prefill_32k",
        "prefill_64k",
        "prefill_128k",
        "batch128",
        "batch128_logprobs",
        "long_context_128k",
        "long_context_short_prefill_long_decode",
        "seqlen-sweep",
    ],
)
@parametrize_mesh_with_fabric()
def test_gpt_oss_demo(
    mesh_device,
    device_params,
    input_prompts,
    data_parallel,
    batch_size,
    repeat_batches,
    max_seq_len,
    max_generated_tokens,
    page_params,
    sampling_params,
    enable_decode_trace,
    enable_prefill_trace,
    warmup_prefill,
    users_row_sharded,
    long_context_mode,
    stop_at_eos,
    run_in_ci,
    is_ci_env,
    request,
    state_dict,
):
    """GPT-OSS demo using full tt_transformers generation pipeline"""
    # Slow dispatch cannot record or replay a device trace: its command queue rejects trace capture and replay.
    if os.getenv("TT_METAL_SLOW_DISPATCH_MODE") is not None and (enable_decode_trace or enable_prefill_trace):
        logger.info("Slow dispatch mode: running without device trace capture, which slow dispatch does not support")
        enable_decode_trace = False
        enable_prefill_trace = False
    # ttnn logging and device trace capture are mutually exclusive: with enable_logging on, every op
    # calls ttnn.synchronize_device and the python I/O recorder reads tensors back to host, both
    # hard-fatal inside a trace region ("Event Synchronization / Reads are not supported during
    # trace capture"). A graph-capture run therefore gives up device tracing; the ops it records are
    # the eager calls a traced run would replay.
    if ttnn.CONFIG.enable_logging:
        if enable_decode_trace or enable_prefill_trace:
            logger.info("ttnn logging is enabled: running without device trace capture so graph capture can complete")
            enable_decode_trace = False
            enable_prefill_trace = False
        # Without device trace, decode runs eagerly and every op of every step is recorded. Each
        # step repeats the same ops, so a handful covers the decode surface while 200 steps only
        # multiply the record count -- a 200-token capture of a comparable model produced ~750k
        # records and 5 GB. Fewer steps make `count` in a generated suite smaller, not the set of
        # captured calls narrower. Gated on enable_graph_report, not enable_logging: only a run
        # writing a report has a capture to keep small, and enable_logging alone is a diagnostics
        # flag that must not quietly shorten a long-generation debug run.
        if ttnn.CONFIG.enable_graph_report and max_generated_tokens > _CAPTURE_MAX_GENERATED_TOKENS:
            logger.info(
                f"ttnn graph reporting is enabled: generating {_CAPTURE_MAX_GENERATED_TOKENS} tokens instead of "
                f"{max_generated_tokens} to keep the capture readable"
            )
            max_generated_tokens = _CAPTURE_MAX_GENERATED_TOKENS

    # DEMO_MAX_TOKENS overrides the number of generated tokens, for slow targets such as the Quasar emulator.
    if os.getenv("DEMO_MAX_TOKENS"):
        max_generated_tokens = int(os.getenv("DEMO_MAX_TOKENS"))
        # The decode metrics leave out decode iteration 0 (compile) and divide by the rest.
        if max_generated_tokens < 2:
            raise ValueError("DEMO_MAX_TOKENS must be at least 2: the decode metrics leave out the first iteration")
        logger.info(f"DEMO_MAX_TOKENS: generating {max_generated_tokens} tokens")
    # DEMO_NO_PROGRAM_CACHE=1 builds every op's program again on each call. On the Quasar emulator models, DRAM
    # above the 64 MiB each channel stores wraps around, so host-built tables that a cached program keeps in DRAM
    # (e.g. the tiled reshape's page map) get overwritten before the next cache hit reuses them.
    if os.getenv("DEMO_NO_PROGRAM_CACHE") == "1":
        mesh_device.disable_and_clear_program_cache()
        logger.info("DEMO_NO_PROGRAM_CACHE: program cache disabled")
        # Trace capture cannot load a program that is not already in the program cache.
        if enable_decode_trace or enable_prefill_trace:
            logger.info("DEMO_NO_PROGRAM_CACHE: running without device trace capture, which needs the program cache")
            enable_decode_trace = False
            enable_prefill_trace = False

    # Without zero-sync op-signal ordering, prefetch waits for sparsity masks with a host synchronize,
    # which trace capture rejects. With zero_sync_enabled() (PR #68015 signals + persistent mask slots),
    # traced decode is supported over prefetcher pipes.
    if (
        (prefetch.sparse_matmul_prefetch_enabled() or prefetch.experimental_matmul_prefetch_enabled())
        and not prefetch.zero_sync_enabled()
        and (enable_decode_trace or enable_prefill_trace)
    ):
        logger.info("Prefetch zero-sync disabled: running without device trace capture")
        enable_decode_trace = False
        enable_prefill_trace = False

    mesh_shape = tuple(mesh_device.shape)
    test_id = request.node.callspec.id if hasattr(request.node, "callspec") else request.node.name
    is_seqlen_sweep = "seqlen-sweep" in test_id
    # On single-row meshes (T3K, LoudBox), cap max_seq_len at 64k for seqlen-sweep so steps >64k are skipped
    actual_max_seq_len = min(max_seq_len, 64 * 1024) if (is_seqlen_sweep and mesh_shape[0] == 1) else max_seq_len
    if mesh_shape[0] == 1:
        if batch_size > 1 and not (is_quasar() and batch_size <= ttnn.TILE_SIZE):
            pytest.skip(
                f"Batch size = {batch_size} demo skipped for mesh shape {mesh_shape}. "
                "Single-row meshes support batch_size == 1 (or up to 32 on Quasar)."
            )
        elif max_seq_len > 64 * 1024 and not is_seqlen_sweep:
            # Seqlen sweep uses actual_max_seq_len (capped at 64k) for execution; skip only non-sweep tests
            pytest.skip(f"Long context demo with >64k tokens skipped for mesh shape {mesh_shape} due to OOM.")
    if is_blackhole() and batch_size > 1:
        pytest.skip(
            f"Batch size {batch_size} demo skipped on Blackhole: throughput experts are not supported, "
            "only batch=1 low-latency experts run on this arch."
        )
    if long_context_mode:
        assert batch_size >= mesh_shape[0], "Long-context mode requires batch_size >= number of mesh rows"
    if os.environ.get("CI", None) and not run_in_ci:
        config_id = request.node.callspec.id if hasattr(request.node, "callspec") else request.node.name
        pytest.skip(f"This test configuration is skipped in CI: {config_id}")

    # Use our refactored TestFactory for consistent setup
    setup = TestFactory.setup_test(mesh_device, use_real_weights=False)
    config = setup["config"]
    mesh_config = setup["mesh_config"]

    logger.debug(f"Using mesh config: {mesh_config}, model config: {config}")

    # Configuration matching tt_transformers defaults
    num_devices = mesh_device.get_num_devices()
    paged_attention = True  # Always use paged attention for GPT-OSS
    global_batch_size = batch_size * data_parallel  # Total batch across all devices

    # Validate data parallel configuration (like tt-transformers)
    if data_parallel > num_devices or num_devices % data_parallel != 0:
        raise ValueError(f"Invalid number of DP groups: {data_parallel}, for {num_devices} devices")

    logger.info(f"Running GPT-OSS demo with tt_transformers generation pipeline")

    # Setup profiler like tt_transformers
    profiler = BenchmarkProfiler()
    profiler.start("run")
    batch_idx = 0

    # GPT-OSS doesn't support any performance optimizations
    optimizations = None

    # For long_context_mode, we only have 1 real user per row
    # The rest are padding users with empty prompts
    num_real_users = mesh_device.shape[0] if long_context_mode else global_batch_size
    users_per_row = global_batch_size // mesh_device.shape[0]

    seqlen_sweep_files = None
    if is_seqlen_sweep:  # seqlen-sweep: list of file paths, loaded per step during repeat_batch_prompts construction
        seqlen_sweep_files = input_prompts
        real_prompts = None  # not used; each step loads its own prompts
    elif isinstance(input_prompts, list) and len(input_prompts) == 1:  # Manual input
        real_prompts = input_prompts * num_real_users
    elif isinstance(input_prompts, str):  # Inputs from file
        real_prompts, _ = load_inputs(input_prompts, num_real_users, instruct=False)
    else:
        raise ValueError(
            f"Invalid input prompts: {input_prompts}. Expected a list of prompts, a single-item list, or a string path to a json file."
        )

    try:
        # Prepare GPT-OSS with tt_transformers infrastructure
        profiler.start(f"generator_setup", iteration=batch_idx)
        (
            model_args,
            model,
            page_table,
            tt_kv_cache,
            tokenizer,
            processor,
            paged_attention_config,
        ) = prepare_gpt_oss_generator_args(
            num_devices=num_devices,
            data_parallel=data_parallel,
            mesh_device=mesh_device,
            global_batch_size=global_batch_size,
            optimizations=optimizations,
            max_seq_len=actual_max_seq_len,
            page_params=page_params,
            paged_attention=paged_attention,
            mesh_config=mesh_config,  # Pass our refactored mesh config
            state_dict=state_dict,
            users_row_sharded=users_row_sharded,
            long_context_mode=long_context_mode,
        )

        # Create generator (match tt-transformers pattern)
        generator = Generator(model, model_args, mesh_device, processor=processor, tokenizer=tokenizer)

        profiler.end(f"generator_setup", iteration=batch_idx)

        # Create on-device sampling params
        SAMPLING_BATCH_SIZE = 32
        greedy = sampling_params["temperature"] == 0
        enable_log_probs = sampling_params.get("enable_log_probs", False)
        num_logprobs = sampling_params.get("num_logprobs", 0)
        device_sampling_params = SamplingParams(
            temperature=[sampling_params["temperature"]] * SAMPLING_BATCH_SIZE,
            top_k=[1] * SAMPLING_BATCH_SIZE if greedy else [40] * SAMPLING_BATCH_SIZE,
            top_p=[1.0] * SAMPLING_BATCH_SIZE if greedy else [sampling_params["top_p"]] * SAMPLING_BATCH_SIZE,
            enable_log_probs=[enable_log_probs] * SAMPLING_BATCH_SIZE,
            num_logprobs=[num_logprobs] * SAMPLING_BATCH_SIZE,
        )

        # On-device sampling is disabled when per-device padded vocab exceeds the 64K
        # cap (e.g. tp=1 on a single Blackhole card → 262K-padded vocab). In that case
        # fall back to host-side sampling. Only greedy is supported for the fallback.
        on_device_sampling_supported = all(getattr(m, "sampling", None) is not None for m in model)
        if not on_device_sampling_supported:
            assert greedy, (
                "On-device sampling is unavailable on this mesh (per-device vocab > 64K) "
                "and the host-side fallback only supports greedy decoding. "
                f"Got temperature={sampling_params['temperature']}."
            )
            assert not enable_log_probs, "Host-side sampling fallback does not support logprobs."
            logger.info("On-device sampling unavailable; using host-side greedy argmax for decode.")

        # Prepare input prompts
        logger.info(f"Reading inputs...")
        profiler.start("loading_inputs")

        if long_context_mode:
            # Expand to full batch: 1 real user + (users_per_row - 1) padding users per row
            # Padding users get minimal prompts (single token)
            padding_prompt = "."  # Minimal prompt for padding users
            input_prompts = []
            for row in range(mesh_device.shape[0]):
                input_prompts.append(real_prompts[row])  # User 0 of each row gets real prompt
                input_prompts.extend([padding_prompt] * (users_per_row - 1))  # Padding users
            logger.info(
                f"Long-context mode: {num_real_users} real users with 128k context, "
                f"{global_batch_size - num_real_users} padding users"
            )
        elif users_row_sharded and len(real_prompts) < global_batch_size:
            # Randomize prompt order per row to help debug bad output patterns
            # This ensures each row gets the same prompts but in different order
            import random

            random.seed(42)  # Fixed seed for reproducibility
            input_prompts = []
            num_prompts = len(real_prompts)
            for row in range(mesh_device.shape[0]):
                # Create a shuffled copy of prompts for this row
                row_prompts = real_prompts.copy()
                random.shuffle(row_prompts)
                # Repeat if needed to fill users_per_row slots
                row_prompts_extended = (row_prompts * ((users_per_row // num_prompts) + 1))[:users_per_row]
                input_prompts.extend(row_prompts_extended)
            logger.info(f"Row-sharded mode: randomized {num_prompts} prompts per row (seed=42)")
        else:
            input_prompts = real_prompts

        profiler.end("loading_inputs")

        # Create repeat batches (like tt-transformers)
        repeat_batch_prompts = []
        if is_seqlen_sweep:
            # Load each seqlen step from its own file; skip steps exceeding the mesh's seqlen cap.
            # Extract target seqlen from filename (e.g. "input_data_long_16k.json" -> "16k" -> 16384).
            from pathlib import Path

            for sweep_file in seqlen_sweep_files:
                label = Path(sweep_file).stem.split("_")[-1]  # e.g. "16k"
                if not (label.endswith("k") and label[:-1].isdigit()):
                    continue
                step_len = int(label[:-1]) * 1024
                if step_len > actual_max_seq_len:
                    logger.info(
                        f"Seqlen sweep step ({step_len // 1024}k) skipped: "
                        f"exceeds mesh cap of {actual_max_seq_len // 1024}k"
                    )
                    continue
                step_prompts, _ = load_inputs(sweep_file, num_real_users, instruct=False)
                repeat_batch_prompts.append(step_prompts)
        else:
            for i in range(repeat_batches):
                repeat_batch_prompts.append(
                    [input_prompts[(j + i) % len(input_prompts)] for j in range(len(input_prompts))]
                )

        num_tokens_generated_decode = []

        logger.info("Starting inference...")
        logger.debug(f"Page table: {page_table}")

        # Main inference loop for repeat batches (like tt-transformers)
        for batch_idx, input_prompts_batch in enumerate(repeat_batch_prompts):
            logger.info(f"Processing batch {batch_idx}")

            # Preprocess inputs (reusing tt_transformers function)
            profiler.start(f"preprocess_prefill_inputs", iteration=batch_idx)
            (
                input_tokens_prefill_pt,
                encoded_prompts,
                decoding_pos,
                prefill_lens,
            ) = preprocess_inputs_prefill(
                input_prompts_batch,
                tokenizer,
                model_args,
                instruct=False,
                max_generated_tokens=max_generated_tokens,
                max_prefill_len=max_seq_len,
            )

            input_tokens_prefill_pt = torch.stack(input_tokens_prefill_pt).view(global_batch_size, -1)
            profiler.end(f"preprocess_prefill_inputs", iteration=batch_idx)

            logger.info(f"Input prompt: {input_prompts_batch[0]}")
            logger.info(f"Encoded length: {prefill_lens[0]} tokens")

            # Clear KV caches for repeat batches (like tt-transformers)
            if batch_idx != 0:
                # Fix for ND hangs with multiple repeat batches
                generator.prev_page_table = None

                for i in range(len(model)):
                    for layer in model[i].layers:
                        k_cache, v_cache = layer.self_attn.layer_past
                        k_cache = ttnn.mul(k_cache, 0, output_tensor=k_cache)
                        v_cache = ttnn.mul(v_cache, 0, output_tensor=v_cache)

            # Prefill phase
            if long_context_mode:
                # Long-context mode: prefill only the real users (user 0 of each row)
                # Other users are padding and don't need prefill
                logger.info(f"Long-context prefill: processing {num_real_users} real users...")
                profiler.start(f"compile_prefill", iteration=batch_idx)

                prefilled_token = torch.zeros(global_batch_size, dtype=torch.long)
                real_user_indices = [row * users_per_row for row in range(mesh_device.shape[0])]

                model_id = 0  # data_parallel=1, single model

                for i, user_id in enumerate(real_user_indices):
                    user_prefill_len = prefill_lens[user_id]
                    padded_len = get_padded_prefill_len(user_prefill_len)

                    # Pad tokens to required length (multiple of 32 / power of 2)
                    user_tokens_raw = input_tokens_prefill_pt[user_id : user_id + 1, :user_prefill_len]
                    user_tokens = torch.cat(
                        [user_tokens_raw, torch.zeros(1, padded_len - user_prefill_len, dtype=torch.long)], dim=-1
                    )
                    user_page_table = page_table[user_id : user_id + 1]

                    logger.info(
                        f"Prefilling user {user_id} (row {i}) with {user_prefill_len} tokens "
                        f"(padded to {padded_len})..."
                    )

                    # Use single-user prefill
                    # Note: user_id=0 because page_table is already sliced for this user
                    # (batch_idx for fill_cache should be 0 since page_table has shape [1, blocks]).
                    # global_user_id tells the model which mesh row to target for KV cache filling.
                    logits = generator.prefill_forward_single_user_text(
                        user_tokens,
                        page_table=user_page_table,
                        user_id=0,
                        last_token_idx=user_prefill_len - 1,
                        kv_cache=tt_kv_cache[model_id],
                        model_id=model_id,
                        global_user_id=user_id,  # Pass actual global user_id for mesh row targeting
                    )
                    # Convert ttnn.Tensor to torch.Tensor for argmax
                    # For multi-device tensors, extract from device 0 first
                    if not isinstance(logits, torch.Tensor):
                        tt_output_tensor = ttnn.get_device_tensors(logits)[0]
                        logits = ttnn.to_torch(tt_output_tensor)
                    # Logits shape may be [batch_per_row, vocab_size], select user 0 of the row
                    if logits.dim() > 1 and logits.shape[0] > 1:
                        logits = logits[0]  # Select first user's logits
                    prefilled_token[user_id] = torch.argmax(logits.view(-1)).item()

                profiler.end(f"compile_prefill", iteration=batch_idx)

                # Skip second timing pass for long-context mode - it's too expensive
                # Just copy compile time as inference time for metrics
                profiler.start(f"inference_prefill", iteration=batch_idx)
                profiler.end(f"inference_prefill", iteration=batch_idx)

                # For padding users, generate a dummy token (they won't be used meaningfully)
                for user_id in range(global_batch_size):
                    if user_id not in real_user_indices:
                        prefilled_token[user_id] = tokenizer.eos_token_id

                logger.info(f"Prefill finished for {num_real_users} real users")
            elif users_row_sharded:
                # Row-parallel batched prefill through generator infrastructure
                logger.info("Starting row-parallel batched prefill through generator...")
                profiler.start(f"compile_prefill", iteration=batch_idx)
                generator.prefill_forward_text(
                    input_tokens_prefill_pt,
                    page_table=page_table,
                    kv_cache=tt_kv_cache,
                    prompt_lens=decoding_pos,
                    enable_trace=enable_prefill_trace,
                    warmup_prefill=warmup_prefill,
                    sampling_params=device_sampling_params,
                )
                profiler.end(f"compile_prefill", iteration=batch_idx)
                logger.info("Row-parallel prefill compilation done")

                # Clear KV caches before timed run
                for i in range(len(model)):
                    for layer_obj in model[i].layers:
                        k_cache, v_cache = layer_obj.self_attn.layer_past
                        ttnn.mul(k_cache, 0, output_tensor=k_cache)
                        ttnn.mul(v_cache, 0, output_tensor=v_cache)

                profiler.start(f"inference_prefill", iteration=batch_idx)
                prefill_result = generator.prefill_forward_text(
                    input_tokens_prefill_pt,
                    page_table=page_table,
                    kv_cache=tt_kv_cache,
                    prompt_lens=decoding_pos,
                    enable_trace=enable_prefill_trace,
                    warmup_prefill=False,
                    sampling_params=device_sampling_params,
                )
                if isinstance(prefill_result, tuple):
                    prefilled_token = prefill_result[0].squeeze(-1)
                else:
                    prefilled_token = torch.argmax(prefill_result, dim=-1)
                profiler.end(f"inference_prefill", iteration=batch_idx)
                logger.info("Row-parallel batched prefill finished")

            else:
                # Standard sequential prefill (batch_size < num_rows)
                # DEMO_SKIP_COMPILE_PREFILL=1 skips the compile-only prefill, for slow targets such as the Quasar
                # emulator. The reported prefill time then includes kernel compile time.
                if os.environ.get("DEMO_SKIP_COMPILE_PREFILL", "0") != "1":
                    logger.info("Starting prefill warmup...")
                    profiler.start(f"compile_prefill", iteration=batch_idx)
                    generator.prefill_forward_text(
                        input_tokens_prefill_pt[:1],
                        page_table=page_table,
                        kv_cache=tt_kv_cache,
                        prompt_lens=decoding_pos,
                        enable_trace=enable_prefill_trace,
                        warmup_prefill=warmup_prefill,
                    )
                    profiler.end(f"compile_prefill", iteration=batch_idx)
                    logger.info("Finished prefill warmup")
                else:
                    logger.info("Skipping compile-only prefill (DEMO_SKIP_COMPILE_PREFILL=1)")
                    profiler.start(f"compile_prefill", iteration=batch_idx)
                    profiler.end(f"compile_prefill", iteration=batch_idx)

                logger.info(f"Starting prefill...")
                profiler.start(f"inference_prefill", iteration=batch_idx)
                logits = generator.prefill_forward_text(
                    input_tokens_prefill_pt,
                    page_table=page_table,
                    kv_cache=tt_kv_cache,
                    prompt_lens=decoding_pos,
                    enable_trace=enable_prefill_trace,
                    warmup_prefill=warmup_prefill,
                )
                prefilled_token = torch.argmax(logits, dim=-1)
                profiler.end(f"inference_prefill", iteration=batch_idx)
                logger.info(f"Prefill finished")

            logger.info(f"First generated token: '{tokenizer.decode(prefilled_token[0])}'")

            # Initialize generation state like tt_transformers
            all_outputs = [encoded_prompts[b][: prefill_lens[b]] for b in range(global_batch_size)]
            for user in range(global_batch_size):
                user_tok = int(prefilled_token[user].item())
                all_outputs[user].append(user_tok)

            user_done = [False] * global_batch_size
            current_pos = torch.tensor([decoding_pos[b] for b in range(global_batch_size)])
            out_tok = prefilled_token

            # Define real_user_indices for long_context_mode (user 0 of each row)
            real_user_indices = set(row * users_per_row for row in range(mesh_device.shape[0]))

            # In long_context_mode, mark padding users as done immediately
            if long_context_mode:
                for user in range(global_batch_size):
                    if user not in real_user_indices:
                        user_done[user] = True

            # Generation loop (matching tt_transformers structure)
            logger.info(f"Starting decode loop...")
            iteration = 0
            users_decoding = True

            profiler.start(f"inference_decode", iteration=batch_idx)
            while users_decoding and iteration < max_generated_tokens:
                if iteration == 0:
                    profiler.start(f"compile_decode", iteration=batch_idx)
                else:
                    profiler.start(f"inference_decode_time_{iteration}", iteration=batch_idx)

                # Decode forward — on-device sampling when available, host-side
                # greedy argmax otherwise (1×1 Blackhole, etc.)
                if on_device_sampling_supported:
                    reload_decode_inputs = iteration == 0 or not enable_decode_trace
                    out_tok, _ = generator.decode_forward(
                        out_tok,
                        current_pos,
                        enable_trace=enable_decode_trace,
                        page_table=page_table,
                        kv_cache=tt_kv_cache,
                        sampling_params=device_sampling_params,
                        reload_inputs=reload_decode_inputs,
                        reload_page_table=False,
                        reload_sampling_params=True,
                        reset_sampling_state=iteration == 0,
                    )
                else:
                    # decode_forward returns (logits, log_probs) when sampling_params=None.
                    logits, _ = generator.decode_forward(
                        out_tok,
                        current_pos,
                        enable_trace=enable_decode_trace,
                        page_table=page_table,
                        kv_cache=tt_kv_cache,
                        sampling_params=None,
                        reload_inputs=True,
                        reload_page_table=False,
                        reload_sampling_params=False,
                        reset_sampling_state=False,
                    )
                    out_tok = torch.argmax(logits, dim=-1).view(-1)

                if iteration == 0:
                    profiler.end(f"compile_decode", iteration=batch_idx)
                    decode_iteration_time = profiler.get_duration("compile_decode", iteration=batch_idx)
                else:
                    profiler.end(f"inference_decode_time_{iteration}", iteration=batch_idx)
                    decode_iteration_time = profiler.get_duration(
                        f"inference_decode_time_{iteration}", iteration=batch_idx
                    )

                # Print perf after every iteration
                tokens_per_second_per_user = 1 / decode_iteration_time
                logger.debug(
                    f"Iteration {iteration}: {1000*decode_iteration_time:.0f}ms @ "
                    f"{tokens_per_second_per_user:.1f} tok/s/user "
                    f"({global_batch_size*tokens_per_second_per_user:.1f} tok/s throughput)"
                )

                current_pos += 1

                # Save output token
                for user in range(global_batch_size):
                    user_tok = out_tok[user].item()
                    if user_tok != tokenizer.eos_token_id and user_done[user] == False:
                        all_outputs[user].append(user_tok)
                    elif stop_at_eos:
                        user_done[user] = True
                        logger.debug(f"User {user} finished decoding at iteration {iteration}")
                        if all(user_done):
                            users_decoding = False
                    else:
                        all_outputs[user].append(user_tok)

                iteration += 1

            profiler.end(f"inference_decode", iteration=batch_idx)

            # Final output for this batch (like tt_transformers)
            logger.info("Finished decoding, printing the final outputs...\n")
            for i, (output, prompt) in enumerate(zip(all_outputs, input_prompts_batch)):
                # In long_context_mode, skip printing padding users
                if long_context_mode and i not in real_user_indices:
                    continue

                text = tokenizer.decode(output)
                prompt_including_assistant_tags = tokenizer.decode(model_args[0].encode_prompt(prompt))
                text_after_prompt = text.replace(prompt_including_assistant_tags, "", 1)
                short_prompt = (
                    (prompt[:100] + "\n<long prompt not printed in full>\n" + prompt[-100:])
                    if len(prompt) > 200
                    else prompt
                )
                user_label = f"USER {i} (row {i // max(users_per_row,1)})" if long_context_mode else f"USER {i}"
                logger.info(
                    f"\n==REPEAT BATCH {batch_idx}\n=={user_label} - PROMPT\n{short_prompt} "
                    f"\n=={user_label} - OUTPUT\n{text_after_prompt.strip()}\n"
                )

            num_tokens_generated_decode.append(iteration)  # Save the number of tokens generated for each repeat batch

        # Performance metrics calculation (like tt-transformers)
        profiler.end("run")
    finally:
        prefetch.stop(mesh_device)

    # Calculate performance metrics for the first batch only
    compile_prefill_time = profiler.get_duration("compile_prefill")
    compile_decode_time = profiler.get_duration("compile_decode")

    total_inference_prefill_time = profiler.get_duration("inference_prefill")
    total_inference_decode_time = 0
    for i in range(1, num_tokens_generated_decode[0]):  # Iteration 0 is the compile time
        total_inference_decode_time += profiler.get_duration(f"inference_decode_time_{i}")

    # Calculate TTFT and t/s/u metrics (like tt-transformers)
    # For long_context_mode, only count real users for metrics
    effective_batch_size = num_real_users if long_context_mode else global_batch_size
    avg_time_to_first_token = total_inference_prefill_time / effective_batch_size  # TTFT per user
    avg_decode_iteration_time = total_inference_decode_time / (num_tokens_generated_decode[0] - 1)

    prefill_tok_s = prefill_lens[0] / total_inference_prefill_time * effective_batch_size
    decode_tok_s_user = (num_tokens_generated_decode[0] - 1) / total_inference_decode_time  # t/s/u
    decode_tok_s = (
        (num_tokens_generated_decode[0] - 1) / total_inference_decode_time * effective_batch_size
    )  # total t/s

    measurements = {
        # Required measurements
        "compile_prefill": compile_prefill_time,
        "compile_decode": compile_decode_time,
        "inference_prefill": total_inference_prefill_time,
        "inference_decode": total_inference_decode_time,
        "prefill_time_to_token": avg_time_to_first_token,
        "prefill_t/s": prefill_tok_s,  # tokens/s
        "decode_t/s/u": decode_tok_s_user,  # tokens/s/u
        "decode_t/s": decode_tok_s,  # tokens/s
        # Optional measurements
        "Total compile time": compile_prefill_time + compile_decode_time,
        "Full demo runtime": profiler.get_duration("run"),
    }

    # Performance logging (like tt-transformers)
    logger.info("")
    logger.info(f"=== Performance metrics ===")
    logger.info(f"Prefill compile time: {round(compile_prefill_time, 2)}s")
    logger.info(f"Decode compile time: {round(compile_decode_time, 2)}s")
    logger.info("")
    logger.info(f"Average Time to First Token (TTFT): {round(avg_time_to_first_token * 1000, 2)}ms")
    logger.info(
        f"Average decode speed: {round(avg_decode_iteration_time * 1000, 2)}ms @ {round(decode_tok_s_user, 2)} tok/s/user ({round(decode_tok_s, 2)} tok/s throughput)"
    )
    logger.info(f"Data parallel: {data_parallel}, Global batch size: {global_batch_size}")

    logger.info("GPT-OSS demo completed successfully!")

    if is_ci_env:
        tt_device_name = determine_device_name(mesh_device)  # submesh device should not decide performance target
        tt_device_name = "GLX" if tt_device_name == "TG" else tt_device_name  # TG is old nomenclature of 4U galaxy.
        model_name = model_args[0].model_name
        model_device_key = f"{tt_device_name}_{model_name}"
        sku = get_current_device_sku_name()
        targets = {}
        resolved_perf_targets = resolve_perf_targets(
            model_name=model_name,
            sku=sku,
            batch_size=global_batch_size,
            seq_len=max(prefill_lens),
        )
        if resolved_perf_targets:
            if resolved_perf_targets.get("prefill_t/s") is not None:
                targets["prefill_t/s"] = float(resolved_perf_targets["prefill_t/s"])
            if resolved_perf_targets.get("decode_t/s") is not None:
                targets["decode_t/s"] = float(resolved_perf_targets["decode_t/s"])
            if resolved_perf_targets.get("decode_t/s/u") is not None:
                targets["decode_t/s/u"] = float(resolved_perf_targets["decode_t/s/u"])
            if not targets:
                logger.warning(
                    f"No centralized perf targets found for {model_device_key} "
                    f"(batch={global_batch_size}, seq_len={max(prefill_lens)})"
                )
        else:
            logger.warning(
                f"No centralized perf targets found for {model_device_key} "
                f"(batch={global_batch_size}, seq_len={max(prefill_lens)})"
            )
        # Instead of running warmup iterations, the demo profiles the initial compile iteration
        bench_n_warmup_iter = {"inference_prefill": 0, "inference_decode": 1}
        benchmark_data = create_benchmark_data(profiler, measurements, bench_n_warmup_iter, targets)

        # Save the decode performance of every iteration for plotting in superset
        for i in range(1, num_tokens_generated_decode[0]):
            benchmark_data.add_measurement(
                profiler,
                0,
                "inference_decode",
                f"time_to_token_{i}",
                profiler.get_duration(f"inference_decode_time_{i}") * 1000,
                step_warm_up_num_iterations=None,
                target=None,
            )

        # Also save the avg decode performance for the 128 iterations (excluding the compile time)
        num_iterations_for_avg = min(128, num_tokens_generated_decode[0])
        inference_decode_time_first_128 = sum(
            profiler.get_duration(f"inference_decode_time_{i}") for i in range(1, num_iterations_for_avg)
        )
        benchmark_data.add_measurement(
            profiler,
            0,
            "inference_decode",
            "avg_decode_time_first_128",
            inference_decode_time_first_128 * 1000 / max(1, num_iterations_for_avg - 1),
            step_warm_up_num_iterations=None,
            target=None,
        )
        benchmark_data.save_partial_run_json(
            profiler,
            run_type="demo_perf",
            ml_model_name=model_args[0].base_model_name,
            ml_model_type="llm",
            device_name=tt_device_name,
            num_layers=model_args[0].n_layers,
            batch_size=global_batch_size,
            config_params={"data_parallel": data_parallel, "tensor_parallel": num_devices // data_parallel},
            input_sequence_length=max(prefill_lens),
            output_sequence_length=num_tokens_generated_decode[0],
        )

        if targets:
            verify_perf(
                measurements,
                expected_measurements={k: True for k in ("prefill_t/s", "decode_t/s", "decode_t/s/u") if k in targets},
                model_name=model_name,
                sku=sku,
                batch_size=global_batch_size,
                seq_len=max(prefill_lens),
            )
        else:
            logger.info(
                "Skipping in-demo verify_perf checks for GPT-OSS due to missing centralized SKU/targets. "
                "Performance validation remains enforced by centralized target validation in CI."
            )
