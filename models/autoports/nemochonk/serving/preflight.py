# SPDX-License-Identifier: Apache-2.0
"""Check the pinned checkpoint and patched plugin on CPU in a fresh process."""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from .launch import DEFAULT_PATH, SPEC, command, options

CAPABILITIES = {
    "async_decode": {"device_sampler_full_vocab"},
    "mixed_sampling": {"device_seeded_companions", "device_prefill_min_p", "device_sampler_full_vocab"},
    "model_runner": {
        "supports_logprob_token_ids",
        "host_resume_sampling_history",
        "device_prefill_min_p",
        "device_sampler_full_vocab",
    },
}


def check_weights(path, manifest, full=False):
    """Check file lengths and exact pinned headers before optionally streaming all payloads."""
    if (manifest["model"], manifest["revision"]) != (SPEC["hf_model"], SPEC["hf_revision"]):
        raise ValueError("The snapshot manifest does not match run_spec.json")
    for name, digest in manifest["metadata"].items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checkpoint metadata in {name}")
    total = 0
    for name, expected in manifest["shards"].items():
        shard = path / name
        size = shard.stat().st_size
        if size != expected["bytes"]:
            raise ValueError(f"{name} needs {expected['bytes']} bytes, found {size}")
        with shard.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if (
                not 0 < length <= min(size - 8, 8 << 20)
                or hashlib.sha256(f.read(length)).hexdigest() != expected["header_sha256"]
            ):
                raise ValueError(f"Unexpected safetensors header in {name}")
            if full:
                f.seek(0)
                if hashlib.file_digest(f, "sha256").hexdigest() != expected["sha256"]:
                    raise ValueError(f"SHA-256 mismatch in {name}")
        total += size
    return dict(revision=manifest["revision"], shards=len(manifest["shards"]), bytes=total, full_sha256=full)


def capability_calls(package):
    """Confirm that the installed runner consumes the flags without importing device modules."""
    for stem, needed in CAPABILITIES.items():
        path = package / f"{stem}.py"
        if not path.is_file():
            raise ValueError(f"Missing plugin module {path}. See the plugin revision in README.md")
        found = {
            node.args[1].value
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "get_model_capability_flag"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
        }
        if missing := needed - found:
            raise ValueError(f"{path} lacks required capability calls {sorted(missing)}. See README.md")


def check_plugin():
    import torch
    from vllm_tt_plugin.config import get_model_capability_flag
    from vllm_tt_plugin.input_batch import SamplingInputBatch
    from vllm_tt_plugin.mixed_sampling import selected_plan
    from vllm_tt_plugin.model_input import TTSamplingParams

    from .adapter import NemoChonkForCausalLM

    for capability in set.union(*CAPABILITIES.values()):
        if not get_model_capability_flag(NemoChonkForCausalLM, capability):
            raise ValueError(f"Missing adapter capability {capability}")
    # Two requests scheduled out of slot order. The second needs host
    # sampling because of a top-k restriction. Keep the first seed and min_p.
    sampling = SimpleNamespace(
        bad_words_token_ids={},
        has_active_logitsprocs=lambda ignore_min_p: not ignore_min_p,
        decode_min_p=lambda n: [0.01, 0.005][:n],
    )
    sampling.prefill_min_p = partial(SamplingInputBatch.prefill_min_p, sampling)
    runner = SimpleNamespace(
        model=NemoChonkForCausalLM,
        input_batch=SimpleNamespace(no_allowed_token_ids=True, sampling=sampling),
        tt_data_parallel_size=1,
        _num_speculative_tokens=0,
        _output_tokens_per_step=1,
        sample_on_device_mode="all",
        seeded_sampling_policy="auto",
        model_config=SimpleNamespace(logits_processors=None),
        host_sampler=SimpleNamespace(logprobs_mode="raw_logprobs"),
        vocab_size=262144,
    )
    params = TTSamplingParams(
        temperature=torch.ones(2),
        seed=torch.tensor([7, 11]),
        top_k=torch.tensor([-1, 40]),
        top_p=torch.ones(2),
        presence_penalty=torch.zeros(2),
        frequency_penalty=torch.zeros(2),
        repetition_penalty=torch.ones(2),
    )
    plan = selected_plan(runner, params, [1, 0], None, False, -1)
    if (
        plan is None
        or plan.rows != (0,)
        or plan.policy.seed[0] != 7
        or plan.policy.min_p[0] != float(torch.tensor(0.005))
    ):
        raise ValueError("The installed plugin did not preserve the scheduled seed and min_p")
    if selected_plan(runner, params, [1, 0], torch.tensor([True, False]), False, -1) is not None:
        raise ValueError("An intermediate prompt chunk would consume a seeded draw")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=os.environ.get("NEMO_MODEL_PATH", DEFAULT_PATH))
    parser.add_argument(
        "--full", action="store_true", help="Read all 63 GB to verify the complete shard SHA-256 digests"
    )
    args = parser.parse_args()
    # This process never serves. Disable plugin discovery before importing
    # vLLM data classes, and fail closed on transitive device imports.
    sys.modules["ttnn"] = None
    try:
        manifest = json.loads(Path(__file__).with_name("text").joinpath("snapshot.json").read_text())
        report = check_weights(args.path, manifest, args.full)
        spec = importlib.util.find_spec("vllm_tt_plugin")
        if not spec or not spec.origin:
            raise ImportError("Install the editable vllm-tt-plugin checkout described in README.md")
        package = Path(spec.origin).parent
        capability_calls(package)
        with tempfile.TemporaryDirectory(prefix="nemochonk-preflight-") as scratch:
            env, _ = command(options(["--path", str(args.path)]), scratch)
            os.environ.update(
                {
                    **env,
                    "VLLM_PLUGINS": "",
                    "VLLM_NO_USAGE_STATS": "1",
                    "VLLM_CACHE_ROOT": scratch,
                    "VLLM_CONFIG_ROOT": scratch,
                    "XDG_CACHE_HOME": scratch,
                }
            )
            check_plugin()
    except (OSError, ValueError, ImportError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(checkpoint=report, plugin=str(package), seeded_plan="passed"), indent=2))


if __name__ == "__main__":
    main()
