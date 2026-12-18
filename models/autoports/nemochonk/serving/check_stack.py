# SPDX-License-Identifier: Apache-2.0
"""CPU-only admission check for the installed vLLM, tokenizer and TT plugin."""

import os
import sys
import tempfile

from .launch import ARCH, BASE, TARGET, command, options


def check(scratch):
    env, argv = command(options(["--standin"]), scratch)
    assert env["VLLM_SERVER_DEV_MODE"] == "0" and env["NEMO_KV_TOKENS"] == "524288"
    # Suppress automatic hardware probing, including in registry subprocesses.
    os.environ.update({**env, "VLLM_PLUGINS": "", "PYTHONDONTWRITEBYTECODE": "1", "VLLM_NO_USAGE_STATS": "1"})
    sys.modules["ttnn"] = None
    import vllm.platforms
    from vllm_tt_plugin.platform import TTPlatform

    vllm.platforms.current_platform = TTPlatform()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.tokenizers.mistral import MistralTokenizer, validate_request_params
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(argv[3:])
    validate_parsed_serve_args(args)
    tokenizer = MistralTokenizer.from_pretrained(args.tokenizer)
    assert (tokenizer.version, tokenizer.vocab_size, tokenizer.bos_token_id, tokenizer.eos_token_id) == (
        15,
        262144,
        1,
        2,
    )
    messages = [{"role": "user", "content": "What is five plus three?"}]
    prompts = [tokenizer.apply_chat_template(messages, reasoning_effort=x) for x in ("low", "high", "max")]
    print("Reasoning effort prompts", prompts, flush=True)
    assert len(set(map(tuple, prompts))) == 3
    for effort, expected in zip((None, "low", "high", "max"), (prompts[0], *prompts), strict=True):
        request = ChatCompletionRequest(messages=messages, reasoning_effort=effort)
        validate_request_params(request)
        params = request.build_chat_params(None, "auto").with_defaults(args.default_chat_template_kwargs)
        assert tokenizer.apply_chat_template(messages, **params.chat_template_kwargs) == expected
        assert request.reasoning_effort == effort and request.chat_template_kwargs is None
    cfg = AsyncEngineArgs.from_cli_args(args).create_engine_config()
    assert cfg.model_config.hf_config.architectures == [f"TT{ARCH}"]
    assert cfg.scheduler_config.enable_chunked_prefill and cfg.scheduler_config.async_scheduling
    assert not cfg.cache_config.enable_prefix_caching
    assert cfg.cache_config.block_size == 32
    assert cfg.model_config.get_diff_sampling_param()["min_p"] == 0.005
    cls, _ = ModelRegistry.resolve_model_cls([f"TT{ARCH}"], model_config=cfg.model_config)
    assert f"{cls.__module__}:{cls.__name__}" == TARGET
    print("TT config and tokenizer OK", cls)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=BASE) as scratch:
        os.environ.update(TMPDIR=scratch, VLLM_CACHE_ROOT=scratch, VLLM_CONFIG_ROOT=scratch, XDG_CACHE_HOME=scratch)
        check(scratch)
