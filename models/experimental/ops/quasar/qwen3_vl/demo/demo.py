# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from datetime import datetime

import pytest
import torch
from loguru import logger
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

import ttnn
from models.common.sampling import SamplingParams
from models.experimental.ops.quasar.qwen3_vl.tt.common import (
    PagedAttentionConfig,
    get_hf_visual,
    get_pad_embedding,
    merge_vision_tokens_single_user_ttnn,
    multimodal_rope_single_user_from_hf,
    preprocess_inputs_prefill_single_user_ttnn,
    sample_host,
)
from models.experimental.ops.quasar.qwen3_vl.tt.generator import Generator
from models.experimental.ops.quasar.qwen3_vl.tt.model import DropInVisionTransformer, Transformer
from models.experimental.ops.quasar.qwen3_vl.tt.quasar_config import model_args_classes, truncate_hf_config
from models.demos.utils.llm_demo_utils import create_benchmark_data, verify_perf
from models.demos.utils.model_targets import resolve_perf_targets
from models.demos.utils.trace_region_sizes import TRACE_MODEL_KEY_PARAM
from models.common.utility_functions import is_quasar
from models.perf.benchmarking_utils import BenchmarkProfiler
from models.tt_transformers.tt.model_config import DecodersPrecision, ModelArgs, parse_decoder_json


def create_tt_page_table(paged_attention_config, tt_model_args):
    if paged_attention_config is None:
        return None

    # Implied shuffling of blocks
    permutation = torch.randperm(paged_attention_config.max_num_blocks)
    # Page table which maps virtual blocks to physical
    reverse_permutation = torch.argsort(permutation)
    return reverse_permutation.reshape(
        tt_model_args.max_batch_size, paged_attention_config.max_num_blocks // tt_model_args.max_batch_size
    )


def create_tt_model(
    mesh_device,
    instruct,
    max_batch_size,
    optimizations,
    max_seq_len,
    page_params,
    dtype=ttnn.bfloat8_b,
    use_paged_kv_cache=False,
    args_cls=ModelArgs,
    n_layers=None,
):
    tt_model_args = args_cls(
        mesh_device,
        instruct=instruct,
        max_batch_size=max_batch_size,
        optimizations=optimizations,
        max_seq_len=max_seq_len,
    )
    if n_layers is not None:
        tt_model_args.n_layers = n_layers
    # NOTE: no warm-ttnn-cache skip here -- this fork always loads the real weights.
    # The skip was gated on text_only, but every caller builds the vision tower, so the branch was
    # unreachable and the model never actually saved anything. Enabling it needs the multimodal
    # weight set identified first: the "a placeholder is safe because the vision path uses a
    # separate live HF reference" reasoning was disproved on qwen36, where the same comment held and
    # vision_demo.py still generated token soup from a dataless state_dict (CI run 31503881448) --
    # the multimodal splice reads weights the placeholder cannot supply. Until the equivalent weight
    # here is found and sidecarred (as gemma3-vision does), cold-load. (#45400 review)
    state_dict = tt_model_args.load_state_dict()

    paged_attention_config = (
        PagedAttentionConfig(
            block_size=page_params["page_block_size"],
            max_num_blocks=page_params["page_max_num_blocks"],
        )
        if use_paged_kv_cache
        else None
    )

    model = Transformer(
        args=tt_model_args,
        mesh_device=mesh_device,
        dtype=dtype,
        state_dict=state_dict,
        weight_cache_path=tt_model_args.weight_cache_path(dtype),
        paged_attention_config=paged_attention_config,
    )

    tt_kv_cache = [l.attention.layer_past for l in model.layers] if use_paged_kv_cache else None

    return tt_model_args, model, paged_attention_config, tt_kv_cache


# List of supported Parameters for demo.py
#
# input_prompts (string): input json file with prompts to process. See models/tt_transformers/demo/*.json for list of input files
# instruct (bool): Whether to use instruct weights or general weights
# repeat_batches (int): Number of consecutive batches of users to run (default: 1)
# max_seq_len (int): Maximum context length supported by the model (Llama3.1 and Llama3.2 models have a maximum context length of 128k, i.e., 128 * 1024)
# batch_size (int): Number of users in a batch (Supports 1/2/4/8/16/32 batches)
# max_generated_tokens (int): Maximum number of tokens to generate for each user (Note that the users will stop generation before this limit if they reach a EoS token)
# paged_attention (bool): Whether to use paged attention or default attention (vLLM requires paged attention)
# page_params (dict): Page parameters for paged attention (block_size, max_num_blocks) For smaller context lengths use block_size=32 and max_num_blocks=1024, for larger context use block_size=64 and max_num_blocks=2048
# sampling_params (dict): Sampling parameters for decoding (temperature, top_p). If temperature is set to 0, argmax (greedy decode) is used.
# stop_at_eos (bool): Whether to stop decoding when the model generates an EoS token
#
# optimization (ModelOptimizations): Optimization level to use for the model (performance or accuracy)
# MESH_DEVICE (str): Fake device to use for testing (N150, N300, T3K, TG). Usage: `export MESH_DEVICE=N150`, will enable running a single-chip demo on a multi-chip system.
@pytest.mark.parametrize(
    "input_prompts, instruct, repeat_batches, max_seq_len, batch_size, max_generated_tokens, paged_attention, page_params, sampling_params, stop_at_eos, ci_only",
    [
        (  # Batch-1 run (Latency) - single user, small prompt
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/demo.json",  # single qwen demo prompt
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users (batch_size=1) with the same prompt
            4096,  # max_seq_len, allow for image tokens
            1,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 32, "page_max_num_blocks": 1024},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            False,  # ci_only
        ),
        (  # Batch-32 run (Throughput) - 32 users, small prompts
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/multi_prompts_32.json",
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users with the same prompt
            4096,  # max_seq_len, allow for image tokens
            32,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 32, "page_max_num_blocks": 4096},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            False,  # ci_only
        ),
        (  # Batch-1 run with full model for more stable BERTScore checks (CI only)
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/test_bert_score.json",
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users with the same prompt
            4096,  # max_seq_len, allow for image tokens
            32,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 32, "page_max_num_blocks": 4096},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            True,  # ci_only
        ),
        (  # Batch-1 run with text only prompts hence skipping vision model (CI only)
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/text_only.json",
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users with the same prompt
            4096,  # max_seq_len, allow for image tokens
            1,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 32, "page_max_num_blocks": 4096},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            False,  # stop_at_eos
            True,  # ci_only
        ),
        (  # Batch-4 run with 300 dpi scanned document (Latency) - 16k long context, real-world test
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/demo_300dpi.json",  # single qwen demo prompt
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users (batch_size=1) with the same prompt
            16384,  # max_seq_len, allow for image tokens
            4,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 64, "page_max_num_blocks": 1024},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            False,  # ci_only
        ),
        (  # Batch-2 run with 300 dpi scanned document (Latency) - 32k long context, real-world test
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/demo_300dpi.json",  # single qwen demo prompt
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users (batch_size=1) with the same prompt
            32768,  # max_seq_len, allow for image tokens
            2,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 64, "page_max_num_blocks": 1024},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            False,  # ci_only
        ),
        (  # Batch-1 run with 300 dpi scanned document (Latency) - 64k long context, real-world test
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/demo_300dpi.json",  # single qwen demo prompt
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users (batch_size=1) with the same prompt
            65536,  # max_seq_len, allow for image tokens
            1,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 64, "page_max_num_blocks": 1024},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            False,  # ci_only
        ),
        (  # Batch-1 run with 300 dpi scanned document (Latency) - 128k long context, real-world test
            "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/demo_300dpi.json",  # single qwen demo prompt
            True,  # instruct mode
            2,  # repeat_batches to simulate multiple users (batch_size=1) with the same prompt
            131072,  # max_seq_len, allow for image tokens
            1,  # batch_size -- samples to load from the prompt JSON
            200,  # max_generated_tokens
            True,  # paged_attention
            {"page_block_size": 64, "page_max_num_blocks": 2048},  # page_params
            {"temperature": 0, "top_p": 0.08},  # sampling_params (argmax)
            True,  # stop_at_eos
            False,  # ci_only
        ),
    ],
    ids=[
        "batch-1",  # latency
        "batch-32",  # 32 users (special because it fills tile size)
        "ci-only-bert-score",  # ci_only batch-bert-score for testing coverage in CI pipelines
        "ci-only-text-only",  # ci_only batch-text-only for testing coverage in CI pipelines
        "long-context-16k",  # real-world test for 300DPI scanned document with 16k long context
        "long-context-32k",  # real-world test for 300DPI scanned document with 32k long context
        "long-context-64k",  # real-world test for 300DPI scanned document with 64k long context
        "long-context-128k",  # real-world test for 300DPI scanned document with 128k long context
    ],
)
@pytest.mark.parametrize(
    "optimizations",
    [
        lambda model_args: DecodersPrecision.performance(model_args.n_layers, model_args.model_name),
    ],
    ids=[
        "performance",
    ],
)
@pytest.mark.parametrize(
    "device_params",
    [{"fabric_config": True, TRACE_MODEL_KEY_PARAM: "qwen3-vl", "num_command_queues": 1}],
    indirect=True,
)
@pytest.mark.parametrize(
    "mesh_device",
    [
        {"N150": (1, 1), "N300": (1, 2), "T3K": (1, 8), "TG": (8, 4), "P150": (1, 1), "P150x8": (1, 8)}.get(
            os.environ.get("MESH_DEVICE"), len(ttnn.get_device_ids())
        )
    ],
    indirect=True,
)
def test_demo(
    input_prompts,
    instruct,
    repeat_batches,
    max_seq_len,
    batch_size,
    max_generated_tokens,
    paged_attention,
    page_params,
    sampling_params,
    optimizations,
    stop_at_eos,
    mesh_device,
    is_ci_env,
    ci_only,
    reset_seeds,
    request,
    monkeypatch,
):
    """
    Simple demo with limited dependence on reference code.
    """
    test_id = request.node.callspec.id
    if is_ci_env and (("accuracy" in test_id) or not ci_only):
        pytest.skip("CI only runs the CI-only tests")
    if not is_ci_env and ci_only:
        pytest.skip("CI only runs the CI-only tests")
    # Quasar replaces each case's prompt and sizes with its cut-down run (below) but keeps the batch size, so the
    # other cases either fail the paged-KV size check or repeat batch-1.
    if is_quasar() and not test_id.endswith("batch-1"):
        pytest.skip("Quasar runs the batch-1 case only")

    # TODO: Remove this once all batch sizes are supported on TG
    if os.environ.get("MESH_DEVICE") == "TG" and batch_size not in [1, 32]:
        pytest.skip("TG only supports batch 1 and 32")

    logger.info(f"mesh_device: {mesh_device}")
    use_tt_vision = True
    enable_trace = True  # Use tracing for better perf
    print_to_file = False  # Enable this flag to print the output of all users to a file

    # Override parameters from command line if they are provided
    input_prompts = request.config.getoption("--input_prompts") or input_prompts
    if request.config.getoption("--instruct") in [
        0,
        1,
    ]:  # If the flag is provided, use it. Take an int instead of bool due to parser limitations
        instruct = request.config.getoption("--instruct")
    repeat_batches = request.config.getoption("--repeat_batches") or repeat_batches
    max_seq_len = request.config.getoption("--max_seq_len") or max_seq_len
    batch_size = request.config.getoption("--batch_size") or batch_size
    max_generated_tokens = request.config.getoption("--max_generated_tokens") or max_generated_tokens
    paged_attention = request.config.getoption("--paged_attention") or paged_attention
    page_params = request.config.getoption("--page_params") or page_params
    cli_sampling_params = request.config.getoption("--sampling_params")
    if cli_sampling_params:
        # Merge onto the parametrized defaults so a partial override (e.g. only
        # temperature) keeps the remaining keys the demo indexes unconditionally.
        sampling_params = {**sampling_params, **cli_sampling_params}
    if request.config.getoption("--stop_at_eos") in [
        0,
        1,
    ]:  # If the flag is provided, use it. Take an int instead of bool due to parser limitations
        stop_at_eos = request.config.getoption("--stop_at_eos")
    json_config_file = request.config.getoption("--decoder_config_file")

    if json_config_file:
        optimizations = parse_decoder_json(json_config_file)
    else:
        optimizations = request.config.getoption("--optimizations") or optimizations

    on_quasar = is_quasar()
    num_layers = request.config.getoption("--num_layers")
    vision_depth = request.config.getoption("--vision_depth")
    deepstack_at = request.config.getoption("--deepstack_at")
    weight_dtype = ttnn.bfloat8_b
    if on_quasar:
        # Quasar: bf16 only (no block floats), no trace, host sampling (on-device argmax is unchecked on Quasar),
        # and the op workarounds the e2e uses (tests/e2e/op_overrides.py). Its 2 GiB of DRAM holds a few layers
        # only, so unless given on the command line: 2 vision blocks, 2 text layers, the small prompt (256x256
        # image, 78 tokens) in one batch, and 2 generated tokens. Deepstack keeps the model's own taps that fall
        # inside the vision depth (none at 2 blocks, [5] at 6, [5, 11] at 12, all from 18); --deepstack_at N
        # puts a single tap at block N, e.g. 0 to run a deepstack merger in a 2-block run.
        from models.experimental.ops.quasar.qwen3_vl.tests.e2e.op_overrides import OverrideSession

        def cli_or(name, default):
            value = request.config.getoption(name)
            return default if value is None else value

        num_layers = cli_or("--num_layers", 2)
        vision_depth = cli_or("--vision_depth", 2)
        input_prompts = cli_or(
            "--input_prompts", "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/demo_tiny.json"
        )
        max_generated_tokens = cli_or("--max_generated_tokens", 2)
        max_seq_len = cli_or("--max_seq_len", 256)
        repeat_batches = cli_or("--repeat_batches", 1)
        enable_trace = False
        weight_dtype = ttnn.bfloat16
        optimizations = None  # QuasarModelArgs fills in its bf16 precision
        monkeypatch.setenv("TT_QWEN_FORCE_HOST_SAMPLING", "1")
        # KV cache: max_seq_len tokens for each user in the batch.
        page_params = {
            **page_params,
            "page_max_num_blocks": batch_size * -(-max_seq_len // page_params["page_block_size"]),
        }
        OverrideSession(mesh_device, host_ops=(), disable_wa=()).install(monkeypatch)
    text_args_cls, vision_args_cls = model_args_classes()

    if paged_attention:
        page_cache_max_seq_len = page_params["page_block_size"] * page_params["page_max_num_blocks"] / batch_size
        assert (
            max_seq_len <= page_cache_max_seq_len
        ), f"max_seq_len ({max_seq_len}) needs to be <= than page_cache_max_seq_len ({page_cache_max_seq_len})"

    if not stop_at_eos:
        logger.info(f"The decode generation will only stop at the max_generated_tokens limit == {max_generated_tokens}")

    if print_to_file:
        # Creat batch output file
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_directory = "models/experimental/ops/quasar/qwen3_vl/demo/output"
        os.makedirs(output_directory, exist_ok=True)
        output_filename = f"{output_directory}/llama_text_demo_output_{timestamp}.txt"
        # 0o600 is owner read/write. A directory needs the execute bit to be entered, so the restriction
        # goes on the output file rather than the directory.
        with open(output_filename, "a"):
            pass
        os.chmod(output_filename, 0o600)

    # Start profiler
    logger.info(f"Start profiler")
    profiler = BenchmarkProfiler()
    profiler.start("run")

    logger.info(f"Reading inputs...")
    profiler.start("loading_inputs")
    input_prompts = load_inputs(input_prompts, batch_size)
    profiler.end("loading_inputs")
    assert (
        len(input_prompts) >= batch_size
    ), f"Loaded {len(input_prompts)} input prompts, expected at least {batch_size}"
    if len(input_prompts) > batch_size:
        input_prompts = input_prompts[:batch_size]
    logger.info(f"Loaded {batch_size} input prompts")

    # To simulate a deployment environment, the demo supports repeating batched prompts.
    # This loop will rotate the prompts between the users for each batch, to simulate users sending different requests
    # If batch_size=1, the same prompt is repeated for each batch
    repeat_batch_prompts = []
    for i in range(repeat_batches):
        repeat_batch_prompts.append([input_prompts[(j + i) % len(input_prompts)] for j in range(len(input_prompts))])

    model_args, model, paged_attention_config, tt_kv_cache = create_tt_model(
        mesh_device,
        instruct=instruct,
        max_batch_size=batch_size,
        optimizations=optimizations,
        max_seq_len=max_seq_len,
        page_params=page_params,
        dtype=weight_dtype,
        use_paged_kv_cache=paged_attention,
        args_cls=text_args_cls,
        n_layers=num_layers,
    )

    processor = model_args.processor
    tokenizer = model_args.tokenizer

    # We dont use qk fused ops for qwen3_vl
    model_args.use_qk_fused = False
    generator = Generator(model, model_args, mesh_device, processor=processor, tokenizer=tokenizer)

    # Load vision model and processor
    # reduce the number of layers to 1 for fast ci runs (also useful for debugging)
    from transformers import logging as transformers_logging

    # Set logging level to ERROR to suppress warnings about unexpected keys
    ref_model_name = model_args.CKPT_DIR  # allows for local model loading as well
    transformers_logging.set_verbosity_error()
    config = Qwen3VLForConditionalGeneration.config_class.from_pretrained(ref_model_name)
    run_depth = vision_depth or config.vision_config.depth
    truncate_hf_config(config, run_depth, model_args.n_layers, deepstack_at)
    # Without --deepstack_at, keep the model's own taps that a cut-down vision tower still reaches (the TT vision
    # model drops the others too), so the reference and TT models agree and a shallow run has no deepstack.
    config.vision_config.deepstack_visual_indexes = [
        i for i in config.vision_config.deepstack_visual_indexes if i < run_depth
    ]
    logger.info(
        f"Vision depth {run_depth}, text layers {model_args.n_layers}, "
        f"deepstack taps {config.vision_config.deepstack_visual_indexes}"
    )
    reference_model = Qwen3VLForConditionalGeneration.from_pretrained(
        ref_model_name, config=config, torch_dtype="auto", device_map="auto"
    )
    if use_tt_vision:
        # Create the TorchVisionTransformer wrapper using the original vision model as reference
        vision_model_args = vision_args_cls(
            mesh_device,
            max_batch_size=batch_size,
            max_seq_len=max_seq_len,
            optimizations=None if on_quasar else DecodersPrecision.accuracy(config.vision_config.depth, ref_model_name),
        )
        vision_model_args.hf_config.vision_config.depth = config.vision_config.depth
        vision_model_args.hf_config.vision_config.deepstack_visual_indexes = list(
            config.vision_config.deepstack_visual_indexes
        )
        visual_model = DropInVisionTransformer(
            get_hf_visual(reference_model), vision_model_args, debug=False
        )  # show PCC
    else:
        visual_model = get_hf_visual(reference_model)
    processor = AutoProcessor.from_pretrained(ref_model_name)
    num_tokens_generated_decode = []
    num_image_tokens = []

    text_outputs = []
    text_outputs_all_users_all_batches = []
    logger.info("Starting inference...")
    vision_model_traced = False
    for batch_idx, input_prompts in enumerate(repeat_batch_prompts):
        logger.info(f"Processing batch {batch_idx}")

        # Create new page table for each batch
        page_table = create_tt_page_table(paged_attention_config, model_args)

        profiler.start(f"preprocess_prefill_inputs", iteration=batch_idx)
        text = processor.apply_chat_template(input_prompts, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(input_prompts)
        inputs = processor(
            text=text,  # [INFO] Qwen3VLProcessor handles the case where text is a string or a list of strings
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        if image_inputs:
            merge_length = processor.image_processor.merge_size**2
            num_image_tokens.append([inputs.image_grid_thw[i].prod().item() // merge_length for i in range(batch_size)])
            logger.info(f"num_image_tokens: {num_image_tokens[-1]}")
        else:
            # text-only
            num_image_tokens.append([0] * batch_size)

        # Single loop over users: vision → text embed → merge → preprocess → prefill
        # This reduces memory pressure by processing and deallocating each user's data before moving to next
        pad_token_id = tokenizer.pad_token_id
        pad_embedding_tt = get_pad_embedding(reference_model, pad_token_id, model_args)

        # Check if we have images
        has_images = "pixel_values" in inputs

        # Track pixel value offset for extracting per-user images
        pixel_offset = 0

        # Output storage
        output_logits = torch.zeros(batch_size, 1, model_args.vocab_size)
        all_decoding_pos = []
        all_prefill_lens = []
        all_rope_deltas = []

        profiler.end(f"preprocess_prefill_inputs", iteration=batch_idx)

        # Single loop: process each user completely before moving to next
        profiler.start("inference_prefill", iteration=batch_idx)
        for user_id in range(batch_size):
            logger.info(f"Processing user {user_id + 1}/{batch_size} for batch {batch_idx}")

            # Get this user's input_ids and attention_mask
            user_input_ids = inputs.input_ids[user_id]
            user_attention_mask = inputs.attention_mask[user_id]

            # === VISION MODEL ===
            profiler.start(f"vision_model_prefill_user_{user_id}", iteration=batch_idx)
            if has_images and image_inputs and user_id < len(image_inputs) and image_inputs[user_id] is not None:
                # Get this user's grid_thw
                user_grid_thw = inputs.image_grid_thw[user_id]

                # Calculate number of pixels for this user's image
                num_pixels = user_grid_thw.prod().item()

                # Extract this user's pixel_values
                user_pixel_values = inputs.pixel_values[pixel_offset : pixel_offset + num_pixels]
                pixel_offset += num_pixels

                # Warmup vision model on first user of first batch
                if not vision_model_traced and not on_quasar:  # warmup only; on Quasar it doubles a slow vision run
                    _ = visual_model.forward_single_user(user_pixel_values, grid_thw=user_grid_thw)
                    vision_model_traced = True

                # Run vision model for this single user
                image_embeds, deepstack_visual_embeds = visual_model.forward_single_user(
                    user_pixel_values, grid_thw=user_grid_thw
                )
            else:
                # Text-only user
                image_embeds = ttnn.from_torch(
                    torch.tensor([], dtype=torch.bfloat16), device=model_args.mesh_device, dtype=ttnn.bfloat16
                )
                deepstack_visual_embeds = None
                user_grid_thw = None
            profiler.end(f"vision_model_prefill_user_{user_id}", iteration=batch_idx)

            # === TEXT EMBEDDINGS ===
            user_text_embeds = reference_model.model.language_model.embed_tokens(user_input_ids.unsqueeze(0))
            user_text_embeds_tt = ttnn.from_torch(
                user_text_embeds.squeeze(0),  # Remove batch dim for single-user processing
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    model_args.mesh_device, dims=(None, 1), mesh_shape=model_args.cluster_shape
                ),
            )

            # === MERGE VISION TOKENS ===
            input_embeds, deepstack_visual_embeds = merge_vision_tokens_single_user_ttnn(
                user_input_ids,
                user_text_embeds_tt,
                image_embeds,
                reference_model.config,
                deepstack_visual_embeds,
                model_args,
            )
            ttnn.deallocate(user_text_embeds_tt)
            ttnn.deallocate(image_embeds)

            # === PREPROCESS ===
            (
                input_prefill,
                deepstack_visual_embeds_processed,
                decoding_pos,
                prefill_len,
            ) = preprocess_inputs_prefill_single_user_ttnn(
                input_embeds,
                model_args,
                user_attention_mask,
                pad_embedding=pad_embedding_tt,
                deepstack_visual_embeds=deepstack_visual_embeds,
            )

            # Store decoding position and prefill length
            all_decoding_pos.append(decoding_pos)
            all_prefill_lens.append(prefill_len)

            # === COMPUTE ROPE ===
            cos, sin, rope_deltas = multimodal_rope_single_user_from_hf(
                user_input_ids,
                user_grid_thw.unsqueeze(0) if user_grid_thw is not None else None,
                reference_model,
                model_args,
                pad_token_id=pad_token_id,
            )
            all_rope_deltas.append(rope_deltas)

            # === PREFILL ===
            # Get page table for this user
            if page_table is not None:
                page_table_user = generator._ttt_generator._get_prefill_user_page_table(
                    page_table, tt_kv_cache, decoding_pos
                )
            else:
                page_table_user = None

            # Run prefill for this user (timed per-user)
            profiler.start(f"inference_prefill_user_{user_id}", iteration=batch_idx)
            logits = generator.prefill_forward_single_user_text(
                ttnn.unsqueeze(input_prefill, 0),
                page_table=page_table_user,
                user_id=user_id,
                last_token_idx=decoding_pos - 1,
                rot_mats=(cos, sin),
                kv_cache=tt_kv_cache,
                deepstack_visual_embeds=deepstack_visual_embeds_processed,
            )
            profiler.end(f"inference_prefill_user_{user_id}", iteration=batch_idx)
            output_logits[user_id] = logits

            # === DEALLOCATE === (free memory before next user)
            ttnn.deallocate(input_prefill)
            if deepstack_visual_embeds_processed is not None:
                for dsve in deepstack_visual_embeds_processed:
                    ttnn.deallocate(dsve)
        profiler.end("inference_prefill", iteration=batch_idx)

        # Update rope deltas for decode
        generator.update_rope_deltas([rd.squeeze(0).item() for rd in all_rope_deltas])
        prefilled_token = torch.argmax(output_logits, dim=-1)

        # Use the per-user results for decoding
        decoding_pos = all_decoding_pos
        prefill_lens = all_prefill_lens

        # Deallocate pad embedding
        ttnn.deallocate(pad_embedding_tt)
        logger.info(f"Prefill finished for all {batch_size} users")

        # Initial positions continuing from prefill, no need to offset by rope_deltas
        current_pos = torch.tensor([decoding_pos[b] for b in range(batch_size)])

        # Start decoding
        iteration = 0
        # Diagnostic A/B toggle (#48037). The actual gibberish fix is on the model side
        # (Transformer in tt/model.py: force-argmax sampling path + always-refresh + eager sampling),
        # which keeps on-device sampling. Setting TT_QWEN_FORCE_HOST_SAMPLING=1 forces host argmax
        # instead: a known-good reference (correct output) but slower (per-step logits read-back),
        # useful to compare against the on-device path locally.
        force_host_sampling = os.environ.get("TT_QWEN_FORCE_HOST_SAMPLING", "0") == "1"
        argmax_on_device = model._supports_on_device_sampling and not force_host_sampling
        if argmax_on_device:
            device_sampling_params = SamplingParams(temperature=0.0, top_k=-1, top_p=1.0)
        else:
            device_sampling_params = None

        users_decoding = True
        user_done = [False] * batch_size  # Keeps track when a user reaches EoD token
        # Keep track of generated outputs to print out every iteration
        all_outputs = [
            [] for _ in range(batch_size)
        ]  # we don't know how much of the prompt was prefilled because some will be image tokens
        for user in range(batch_size):
            user_tok = int(prefilled_token[user].item())
            all_outputs[user].append(user_tok)

        out_tok = prefilled_token

        logger.info(f"Starting decode loop...")

        # Log total inference (accounting for compile_decode as well)
        profiler.start(f"inference_decode", iteration=batch_idx)
        while users_decoding:
            if iteration == 0:  # First iteration also accounts for compile time
                profiler.start(f"compile_decode", iteration=batch_idx)
            else:
                profiler.start(f"inference_decode_time_{iteration}", iteration=batch_idx)

            # Run decode forward
            logits, log_probs = generator.decode_forward(
                out_tok,
                current_pos,
                enable_trace=enable_trace,
                page_table=page_table,
                kv_cache=tt_kv_cache,
                sampling_params=device_sampling_params,
                # Qwen3-VL does not feed sampling output into the traced token
                # input, so the demo supplies the current token every step.
                reload_inputs=True,
                reload_page_table=False,
                reload_sampling_params=device_sampling_params is not None,
                reset_sampling_state=device_sampling_params is not None and iteration == 0,
            )

            # Get the next token
            if argmax_on_device:
                out_tok = logits.unsqueeze(1)
            else:
                # TODO Fix use case with temperature > 0
                _, out_tok = sample_host(
                    logits,
                    None,
                    temperature=sampling_params["temperature"],
                    top_p=sampling_params["top_p"],
                    on_host=True,
                )
                # Normalize to the device-path feedback shape [batch, 1] so the next decode_forward and
                # the out_tok[user].item() reads below behave identically to the on-device path.
                out_tok = out_tok.reshape(batch_size, 1)

            if iteration == 0:  # First iteration will account the compile time
                profiler.end(f"compile_decode", iteration=batch_idx)
                decode_iteration_time = profiler.get_duration("compile_decode", iteration=batch_idx)
            else:
                profiler.end(f"inference_decode_time_{iteration}", iteration=batch_idx)
                decode_iteration_time = profiler.get_duration(f"inference_decode_time_{iteration}", iteration=batch_idx)

            # Always print perf after every iteration
            tokens_per_second_per_user = 1 / decode_iteration_time
            logger.info(
                f"Iteration {iteration}: {1000*decode_iteration_time:.0f}ms @ {tokens_per_second_per_user:.1f} tok/s/user ({batch_size*tokens_per_second_per_user:.1f} tok/s throughput)"
            )

            current_pos += 1

            # Save output token to print out later
            for user in range(batch_size):
                user_tok = out_tok[user].item()
                if (
                    user_tok not in tokenizer.stop_tokens and user_done[user] == False
                ):  # Read until an eos token (e.g. <|eot_id|>); create_tokenizer adds stop_tokens to HF tokenizers
                    all_outputs[user].append(user_tok)
                else:
                    if (
                        stop_at_eos
                    ):  # For performance gathering in CI, we want to sometimes force decoding for a fixed number of iterations
                        user_done[user] = True
                        logger.trace(f"[User {user}] Finished decoding at iteration {iteration}")
                        if all(user_done):
                            users_decoding = False

            # Print out generated outputs for each user at the end of every iteration
            if not is_ci_env:
                for user in range(batch_size):
                    text = "".join(tokenizer.decode(all_outputs[user]))
                    if len(text) > 100:
                        text = "..." + text[-97:]
                    text = text.replace("\n", " ")
                    logger.info("[User {}] {}".format(user, text))

            iteration += 1

            # Upper limit of generated tokens for each user
            if iteration >= max_generated_tokens:
                users_decoding = False

            # Final print
            if not users_decoding:
                profiler.start(f"log_saving_file", iteration=batch_idx)
                logger.info("Finished decoding, printing the final outputs...\n")
                for i, (output, prompt) in enumerate(zip(all_outputs, input_prompts)):
                    text = tokenizer.decode(output)
                    prompt_including_assistant_tags = tokenizer.decode(
                        model_args.encode_prompt(prompt, instruct=instruct)
                    )
                    text_after_prompt = text.replace(prompt_including_assistant_tags, "", 1)
                    if print_to_file:
                        with open(output_filename, "a") as f:
                            f.write(
                                f"\nbatch: {batch_idx} user: {i}\nprompt: {prompt} \noutput:\n{text_after_prompt}\n"
                            )
                    else:
                        # Strip leading newlines from output when sent to terminal
                        short_prompt = (
                            (prompt[:100] + "\n<long prompt not printed in full>\n" + prompt[-100:])
                            if len(prompt) > 200
                            else prompt
                        )
                        logger.info(
                            f"\n==REPEAT BATCH {batch_idx}\n==USER {i} - PROMPT\n{short_prompt} \n==USER {i} - OUTPUT\n{text_after_prompt.strip()}\n"
                        )
                    text_outputs_all_users_all_batches.append(text_after_prompt)

                profiler.end(f"log_saving_file", iteration=batch_idx)

        num_tokens_generated_decode.append(iteration)  # Save the number of tokens generated for each repeat batch

        profiler.end(f"inference_decode", iteration=batch_idx)

        # when doing repeating batches, set kv-caches to zero, to avoid context leaking
        logger.info("KV cache reset after warmup to prevent interference between users")
        if batch_idx != 0:
            for layer in model.layers:
                k_cache, v_cache = layer.attention.layer_past
                k_cache = ttnn.mul(k_cache, 0, output_tensor=k_cache)
                v_cache = ttnn.mul(v_cache, 0, output_tensor=v_cache)

        text_outputs.append(text_after_prompt)

    # Finish profiling at the end of inference for all repeated batches
    profiler.end("run")

    if is_ci_env and "bert-score" in test_id:
        expected_output = load_expected_text(model_args.base_model_name)
        import bert_score.utils as _bert_score_utils
        from bert_score import score as bert_score

        # transformers 5.x leaves some tokenizers' model_max_length at the VERY_LARGE_INTEGER sentinel
        # (~1e30); bert_score forwards it straight into the fast tokenizer's truncation, which overflows
        # the Rust usize ("OverflowError: int too big to convert"). Clamp to the model's real limit so the
        # metric runs (deberta-xlarge-mnli supports 512 positions; demo outputs are far shorter, so this
        # never actually truncates).
        _orig_sent_encode = _bert_score_utils.sent_encode

        def _sent_encode_clamped(tokenizer, sent):
            if getattr(tokenizer, "model_max_length", 0) and tokenizer.model_max_length > 1_000_000:
                tokenizer.model_max_length = 512
            return _orig_sent_encode(tokenizer, sent)

        _bert_score_utils.sent_encode = _sent_encode_clamped

        candidates = text_outputs_all_users_all_batches
        references = [expected_output] * len(candidates)
        P0, R0, F10 = bert_score(
            candidates,
            references,
            lang="en",
            model_type="microsoft/deberta-xlarge-mnli",
            rescale_with_baseline=False,
            batch_size=64,
        )
        for i, (p, r, f) in enumerate(zip(P0, R0, F10)):
            logger.debug(
                f"BERTScore (rescaled) P/R/F1 for sample {i % batch_size} of batch {i // batch_size}: "
                f"{p.item():.3f}/{r.item():.3f}/{f.item():.3f}"
            )
        logger.info(f"Mean BERTScore F1 (raw): {F10.mean().item():.3f}")
        assert F10.mean().item() > 0.70, f"BERTScore F1 (raw) is lower than expected."

    # Prepare profile benchmark metrics for the last repeat batch only -- batch_idx'th batch
    compile_decode_time = profiler.get_duration("compile_decode", iteration=batch_idx)

    # Sum up per-user prefill times (excludes vision model time)
    total_inference_prefill_time = sum(
        profiler.get_duration(f"inference_prefill_user_{i}", iteration=batch_idx) for i in range(batch_size)
    )
    total_inference_decode_time = 0
    for i in range(1, iteration):  # i == 0 is the compile time
        total_inference_decode_time += profiler.get_duration(f"inference_decode_time_{i}", iteration=batch_idx)

    # Average prefill time for each user (text prefill only, excludes vision)
    avg_time_to_first_token = total_inference_prefill_time / (batch_size)
    # Average decode time per batch iteration
    avg_decode_iteration_time = total_inference_decode_time / (iteration - 1)

    prefill_tok_s = prefill_lens[0] / total_inference_prefill_time * (batch_size)
    decode_tok_s_user = (num_tokens_generated_decode[0] - 1) / total_inference_decode_time  # Remove the compile time
    decode_tok_s = (
        (num_tokens_generated_decode[0] - 1) / total_inference_decode_time * batch_size
    )  # Remove the compile time

    # Sum up per-user vision model times
    vision_model_time = sum(
        profiler.get_duration(f"vision_model_prefill_user_{i}", iteration=batch_idx) for i in range(batch_size)
    )
    vision_model_time_per_user = vision_model_time / batch_size
    vision_model_t_s = sum(num_image_tokens[0]) / vision_model_time if vision_model_time > 0 else 0
    vision_model_t_u_s = vision_model_t_s / batch_size

    measurements = {
        # Required measurements
        "vision_model_prefill": vision_model_time,
        "vision_model_prefill time per user": vision_model_time_per_user,
        "vision_model_prefill time per user per token": vision_model_t_u_s,
        "compile_decode": compile_decode_time,
        "inference_prefill": total_inference_prefill_time,
        "inference_prefill time per user": avg_time_to_first_token,
        "inference_decode": total_inference_decode_time,
        "prefill_time_to_token": avg_time_to_first_token,
        "prefill_t/s": prefill_tok_s,  # tokens/s
        "decode_t/s/u": decode_tok_s_user,  # tokens/s/u
        "decode_t/s": decode_tok_s,  # tokens/s
        # Optional measurements
        "Full demo runtime": profiler.get_duration("run"),
    }

    # Decode performance for some specific tokens
    tok_1_perf = profiler.get_duration(
        f"inference_decode_time_{1}", iteration=batch_idx
    )  # inference_decode_time_0 includes compile time
    tok_128_perf = profiler.get_duration(f"inference_decode_time_{127}", iteration=batch_idx) if 127 < iteration else 0
    tok_1024_perf = (
        profiler.get_duration(f"inference_decode_time_{1023}", iteration=batch_idx) if 1023 < iteration else 0
    )
    tok_4096_perf = (
        profiler.get_duration(f"inference_decode_time_{4095}", iteration=batch_idx) if 4095 < iteration else 0
    )

    if not stop_at_eos:
        logger.info(f"Please note that 'stop_at_eos' is disabled. Output repetition is expected.")

    logger.info("")
    logger.info(f"=== Performance metrics ===")
    logger.info(
        f"1st token decode time: {tok_1_perf*1000:.2f}ms [{round(1/tok_1_perf, 2)} t/s/u, {round((1/tok_1_perf)*batch_size, 2)} t/s]"
    )
    if tok_128_perf > 0:
        logger.info(
            f"128th token decode time: {tok_128_perf*1000:.2f}ms [{round(1/tok_128_perf, 2)} t/s/u, {round((1/tok_128_perf)*batch_size, 2)} t/s]"
        )
    if tok_1024_perf > 0:
        logger.info(
            f"1024th token decode time: {tok_1024_perf*1000:.2f}ms [{round(1/tok_1024_perf, 2)} t/s/u, {round((1/tok_1024_perf)*batch_size, 2)} t/s]"
        )
    if tok_4096_perf > 0:
        logger.info(
            f"4096th token decode time: {tok_4096_perf*1000:.2f}ms [{round(1/tok_4096_perf, 2)} t/s/u, {round((1/tok_4096_perf)*batch_size, 2)} t/s]"
        )

    # Print some of the perf metrics
    logger.info("==")
    logger.info(f"Decode compile time: {round(compile_decode_time, 2)}s")
    logger.info("")
    logger.info(f"Vision model prefill time: {round(vision_model_time, 2)}s")
    logger.info(
        f"Vision model prefill speed: {round(vision_model_t_u_s, 2)} tok/s/user ({round(vision_model_t_s, 2)} tok/s)"
    )
    logger.info("")
    logger.info(f"Text model average Time to First Token (TTFT): {round(avg_time_to_first_token*1000, 2)}ms")
    logger.info(
        f"Text model average speed: {round(avg_decode_iteration_time * 1000, 2)}ms @ {round(decode_tok_s_user, 2)} tok/s/user ({round(decode_tok_s, 2)} tok/s throughput)"
    )

    tt_device_name = model_args.device_name
    resolved_perf_targets = resolve_perf_targets(
        model_name=model_args.base_model_name,
        sku=tt_device_name,
        batch_size=batch_size,
        seq_len=max(prefill_lens),
    )
    targets = {}
    if resolved_perf_targets:
        if resolved_perf_targets.get("prefill_t/s") is not None:
            targets["prefill_t/s"] = float(resolved_perf_targets["prefill_t/s"])
        if resolved_perf_targets.get("decode_t/s/u") is not None:
            targets["decode_t/s/u"] = float(resolved_perf_targets["decode_t/s/u"])
        if resolved_perf_targets.get("decode_t/s") is not None:
            targets["decode_t/s"] = float(resolved_perf_targets["decode_t/s"])
        elif "decode_t/s/u" in targets:
            targets["decode_t/s"] = targets["decode_t/s/u"] * batch_size
    else:
        logger.warning(
            f"No centralized perf targets for model={model_args.base_model_name}, sku={tt_device_name}, "
            f"batch={batch_size}, seq_len={max(prefill_lens)}"
        )

    # Save benchmark data for CI dashboard
    if is_ci_env:
        # Instead of running warmup iterations, the demo profiles the initial compile iteration
        bench_n_warmup_iter = {"inference_prefill": 0, "inference_decode": 1}
        benchmark_data = create_benchmark_data(profiler, measurements, bench_n_warmup_iter, targets)

        # Save the decode performance of every iteration for plotting in superset
        for i in range(1, iteration):
            benchmark_data.add_measurement(
                profiler,
                0,
                "inference_decode",
                f"time_to_token_{i}",
                profiler.get_duration(f"inference_decode_time_{i}", iteration=batch_idx) * 1000,
                step_warm_up_num_iterations=None,
                target=None,
            )

        # Also save the avg decode performance for the 128 iterations (excluding the compile time).
        # With stop_at_eos the last batch can end before 128 iterations; average over the ones that ran.
        num_iterations_for_avg = min(128, iteration)
        inference_decode_time_first_128 = sum(
            profiler.get_duration(f"inference_decode_time_{i}", iteration=batch_idx)
            for i in range(1, num_iterations_for_avg)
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
            ml_model_name=model_args.base_model_name,
            ml_model_type="llm",
            device_name=tt_device_name,
            num_layers=model_args.n_layers,
            batch_size=batch_size,
            config_params={"data_parallel": 1, "tensor_parallel": mesh_device.get_num_devices()},
            input_sequence_length=max(prefill_lens),
            output_sequence_length=num_tokens_generated_decode[0],
        )
        if targets:
            verify_perf(
                measurements,
                expected_measurements={k: True for k in ("prefill_t/s", "decode_t/s", "decode_t/s/u") if k in targets},
                model_name=model_args.base_model_name,
                sku=tt_device_name,
                batch_size=batch_size,
                seq_len=max(prefill_lens),
            )


def load_inputs(input_file, batch_size):
    with open(input_file, "r") as f:
        user_input = json.load(f)
    if len(user_input) < batch_size:
        logger.warning(
            f"Number of users in the file {input_file} is less than the provided batch={batch_size}. Repeating the prompts to match the batch size."
        )
        user_input = user_input * batch_size
    return user_input


def load_expected_text(model_name):
    if "Qwen3-VL-32B" in model_name:
        input_file = "models/experimental/ops/quasar/qwen3_vl/demo/sample_prompts/expected_text_32B.txt"
    else:
        raise ValueError(f"Model {model_name} not supported")

    with open(input_file, "r") as f:
        expected_text = f.read()

    return expected_text
