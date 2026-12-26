# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The server launch of one tier (env + ``vllm serve`` argv) in one place, so a window runs the command that the CPU test checked.

``python -m models.demos.blackhole.qwen4_35b_a3b.ttnn.server.launch 4`` prints ``export`` lines and the command for B = 4 (any of 4 / 8 / 16);
``--off`` prints the all-levers-off bisect entry, ``--va`` the verdict-advance catalog entry (S4, not S1-S3), ``--vlm`` the image entry (qwen4_vlm_b4; its V3 device tower by default, ``--vision-tower=host`` the host tower V2).
K-F option: ``--dfl-k=K`` (the K-draft verify, DFLASH2_PLAN 3.7: ``num_speculative_tokens`` = K and ``QWEN4_DFL_K=K`` in the server env; ``--dfl-kbr=4:7,8:3`` = the per-concurrency draft caps); unset = the width-2 line, byte-identical.
S4 options: ``--max-model-len=N`` (the context tier, N <= adapter.max_servable_context() = 16000, or 1048576 with QWEN4_PF_QSA_ROWS=1 where a tier above 16384 is a multiple of 4096; the width buckets follow), ``--interleave-prefill-steps=K`` (plugin decode interleave).
tests/server/test_launch.py feeds it through vLLM's own parser and engine-config build (mock cluster, no chips).
"""

from __future__ import annotations

import contextlib
import json
import shlex
import sys
from pathlib import Path

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import levers, wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import ADMITTED_B, DEFAULT_ROOT

BLACKHOLE_DIR = (
    Path(__file__).resolve().parents[3]
)  # models/demos/blackhole: the PARENT dir the plugin scans for vllm_metadata.json
REPO_ROOT = BLACKHOLE_DIR.parents[2]
MODEL_DIR = "/home/ttuser/ssinghal/serving/model_dir"  # real files: config, tokenizer + remote code, tokenizer-compat/
SERVED_NAME = "Qwen/Qwen4-35B-A3B"
ARCH = "Qwen4MoeForConditionalGeneration"  # the checkpoint's architecture = vllm_metadata.json "arch"
ADAPTER = (
    "models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter:Qwen4MTPForCausalLM"  # = vllm_metadata.json "main_class"
)
VLM_ADAPTER = "models.demos.blackhole.qwen4_35b_a3b.ttnn.server.vlm:Qwen4MTPForConditionalGeneration"  # the image entry (qwen4_vlm_b4): same adapter + SupportsMultiModal + the Qwen3-VL processor
VISION_ROOT = "/home/ttuser/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"  # HF snapshot dir: config + the shards that hold model.visual.* (both towers)
VISION_DEVICE_SDPA_CHUNK = "128"  # V3 (device tower) q / k chunk of its windowed SDPA, exported by the default (device) image entry (audit F1; 64 is the fallback)
MM_LIMITS = {
    "image": 16,
    "video": 4,
}  # the API-level caps; the real bounds are the context (vision.build refuses an over-context prompt) and the tower ladder (16384 patches per item)
MM_PROCESSOR_KWARGS = {
    "size": {"longest_edge": 1048576, "shortest_edge": 65536}
}  # S4: <= 1024 merged image tokens (the supported form of max_pixels 1,048,576).  The host tower costs 0.7 s at 140 tokens, 1.9 s at 300 (both served, vision window V0), 13.0 s at 1,024 (offline, 2 threads) and runs synchronously on the engine thread (every lane waits); the S3 value 4,194,304 (4096 tokens, ~110 s [E]) is withdrawn.  Larger images are silently downscaled by the processor.
MAX_MODEL_LEN = 8192  # D-330 6
WIDTH_BUCKETS = "128,256,512,1024,2048,4096"  # D-343: the SP4 chunk widths ever built (powers of two: padding waste < 2x above 128 rows)


def width_buckets_for(max_model_len: int) -> str:
    """The widths of one context tier.  Up to 12288 the six launch widths plan every prompt inside its slot; above it the last chunk of a 4-chunk prompt (n - 12288 tokens, up to max_model_len - 1 - 12288) padded to 4096 would
    end past the slot (S4 b, ``s4/s4_bucket_search.py``: 16000 needs exactly ONE extra width, ``max_model_len - 12288`` = 3712): 7 widths x 256 B = 1792 B/bank of L1_SMALL, inside the 8 widths measured (D-342).
    """
    extra, base = max_model_len - 3 * 4096, WIDTH_BUCKETS.split(",")
    return (
        WIDTH_BUCKETS
        if extra <= 0 or extra >= 4096 or str(extra) in base
        else ",".join(sorted([*base, str(extra)], key=int))
    )


TT_CONFIG = {
    "trace_mode": "decode_only",  # NOT "none": the plugin only passes trace_region_size to the mesh for "all" / "decode_only" (worker.py device_params_from_tt_config)
    "trace_region_size": 1 << 30,  # 1024 MB: the validated MTP V2 value (the plugin default is 50 MB)
    "l1_small_size": 4096,  # the validated value (D-110 / D-111: never raise it to fit a kernel)
    "sample_on_device_mode": "all",
}
SPECULATIVE_CONFIG = {
    "method": "custom_class",
    "model": "vllm_tt_plugin.model_owned_drafter",
    "num_speculative_tokens": 1,
}


def dfl_env(k: int | None, kbr: str | None = None) -> dict:
    """The K-F flag (adapter ``wide.py``): the env the K-draft adapter reads; {} when ``k`` is None (the default launch)."""
    if k is None:
        return {}
    return {wide.ENV: str(int(k))} | ({} if kbr is None else {wide.ENV_KBR: kbr})


def serve_env(
    B: int,
    *,
    dfl_k: int | None = None,
    dfl_kbr: str | None = None,
    weights_root: str = DEFAULT_ROOT,
    off: bool = False,
    va: bool = False,
    vlm: bool = False,
    max_model_len: int = MAX_MODEL_LEN,
    vision_tower: str = "device",
) -> dict:
    """Everything the server process needs from the environment; every lever explicit (D-330 5), VA 0 unless ``va``."""
    if B not in ADMITTED_B:
        raise ValueError(f"B={B}: served tiers are {ADMITTED_B}")
    env = {
        "PYTHONPATH": str(REPO_ROOT),
        "EXTRA_MODELS_DIR": str(BLACKHOLE_DIR),
        "TT_VLLM_BUILTIN_MODELS": "0",
        "VLLM_PLUGINS": "tt,tt_model_registry",
        "MESH_DEVICE": "(1,4)",
        "ARCH_NAME": "blackhole",
        "QWEN4_WEIGHTS_ROOT": weights_root,
        # S1 audit F1: the engine-ready handshake (worker init + model load + warmups) defaults to 600 s; a cold-cache boot is 5-10 min (the S2 cap is 15)
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        # S2 window 1 (D-335): Qwen4MoeForConditionalGeneration is unknown to upstream vLLM 0.34, so ModelConfig falls back to the Transformers backend (architecture
        # "TransformersMultiModalMoEForCausalLM") and TTWorker.get_kv_cache_spec looked up "TT" + THAT.  The plugin's own override registers the bare name AND the TT name
        # to our class (model_registry.register_tt_models, every process): the singular ModelConfig.architecture stays our name and the TT prefix lands on it.
        "TT_MODEL_CLASS_OVERRIDES": f"{ARCH}={VLM_ADAPTER if vlm else ADAPTER}",
        # S2 window 2 (D-337): the SP4 prefill SDPA (QsaPrefill, hd 256) at the default 256 / 256 chunks has static CBs ending at 1,318,848 B, above the lowest persistent decode L1 buffer (873,216: ple_rows2,
        # then the committer / taps tiles): TT_THROW 'static circular buffers clash with L1 buffers' at the first prefill of n >= 256 (n = 128 runs the op's default 32 / 32 chunks, CB end 299,072: the demo and
        # every 32-token acceptance prompt never saw it).  Measured CB ends on the mock P150 (the 256 / 256 value reproduces the silicon number to the byte): causal 64 / 64 479,296, masked 64 / 64 491,456,
        # against 917,568 for causal 128 / 128 at n >= 256 (b6's 128 windows set QWEN4_GDN_RING_DRAM=1, which lifts the floor by the taps' 245,760 B; the decode catalog keeps its taps in L1).
        # S2 window 3 (D-339): vLLM's `--shutdown-timeout` defaults to 0 = abort, and the process manager then force-kills the EngineCore in the same second as its SIGTERM ('Process manager: force killing remaining
        # process EngineCore'), so TTWorker.shutdown -> TTModelRunner.shutdown -> release_persistent_capture -> close_mesh_device never ran (0 'release_persistent_capture' lines in both logs); the plugin's own docstring says a
        # mesh left open can wedge the board's ethernet cores for the next process.  A set VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS is the grace window the process manager gives the EngineCore for exactly that (vllm/v1/engine/utils.py).
        "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": "60",
        "QWEN4_PF_SDPA_CHUNK": "64",
        "QWEN4_PF_MASK_CHUNKS": "64,64",
        # S2 window 5 (D-342 / D-343, SP4_L1SMALL.md): every NEW padded chunk width pins 256 B/bank of L1_SMALL (the 2 global semaphores of each width-shaped all_gather) until the engine dies; the 4096 B region holds ~8 of
        # the 32 widths n <= 8192 can have (the 9th, n = 1025, killed window 5 with TT_FATAL).  Every SP4 chunk is padded UP to one of these 6 built widths (driver.plan_chunks, at most 2x the rows for n > 128; a prompt of
        # n > 4096 = a 4096 chunk + a chunk padded to a bucket): 6 widths x 256 B = 1536 B/bank for every n, the warmup builds exactly these.  Unset = the plain 128-aligned widths (the lever's code default).
        "QWEN4_PF_WIDTH_BUCKETS": width_buckets_for(max_model_len),
    }
    # S1 audit F5: QWEN4_PREFILL_STRICT=1 (a post-capture allocation raises instead of logging) is deliberately NOT here: a raise would kill a production engine; the S2 window script sets it.
    if vlm:
        env["QWEN4_VISION_ROOT"] = VISION_ROOT
        if vision_tower not in ("host", "device"):
            raise ValueError(f"vision_tower is 'device' (V3, default) or 'host' (V2), got {vision_tower!r}")
        if (
            vision_tower == "device"
        ):  # D-419: the default; 'host' = the old launch line (neither export), the launch lines of every other entry are unchanged
            env["QWEN4_VISION_TOWER"] = "device"
            # V3 audit F1 (D-372): the tower's stock 256 / 256 windowed SDPA (rows >= 2048) has static CBs ending at 1,239,040 B, above the decode persistent L1 floor 873,216 B/bank (TT_THROW 'static circular buffers clash' at the prewarm of
            # bucket 2048, i.e. at boot).  128 / 128 ends at 550,912 B, 64 / 64 at 305,152 B (mock P150, which reproduces the silicon CB numbers to the byte).  64 is the fallback if the V3 cell shows 128 too thin or numerically off.
            env["QWEN4_VISION_SDPA_CHUNK"] = VISION_DEVICE_SDPA_CHUNK
    return env | levers.catalog_env(B, off=off, va=va) | dfl_env(dfl_k, dfl_kbr)


def serve_argv(
    B: int,
    *,
    model_dir: str = MODEL_DIR,
    port: int = 8000,
    vlm: bool = False,
    max_model_len: int = MAX_MODEL_LEN,
    interleave_prefill_steps: int | None = None,
    dfl_k: int | None = None,
) -> list:
    """``vllm serve``: greedy only (generation_config temperature overridden to 0), prefix cache and chunked prefill off.
    ``--chat-template`` is required by vLLM 0.34 and its text is ignored by the Qwen4 tokenizer (it renders with its own encoder, exact ids).
    """
    if B not in ADMITTED_B:
        raise ValueError(f"B={B}: served tiers are {ADMITTED_B}")
    if dfl_k is not None and not 1 <= dfl_k <= wide.k_max(B):
        raise ValueError(
            f"dfl_k={dfl_k}: B={B} x (1 + K) rows must fit the {wide.rows_limit()}-row tile limit (K <= {wide.k_max(B)})"
        )
    spec = (
        SPECULATIVE_CONFIG if dfl_k is None else SPECULATIVE_CONFIG | {"num_speculative_tokens": dfl_k}
    )  # the plugin's requested_k must be >= the adapter's K (spec_plan rejects less)
    return [
        "vllm", "serve", model_dir,
        "--trust-remote-code",
        "--served-model-name", SERVED_NAME,
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(B),
        "--max-num-batched-tokens", str(max_model_len),
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--block-size", "64",
        "--override-generation-config", json.dumps({"temperature": 0}),
        "--chat-template", f"{model_dir}/tokenizer-compat/chat_template.jinja",
        "--tool-call-parser", "qwen3_coder",
        "--enable-auto-tool-choice",
        "--reasoning-parser", "qwen3",
        "--speculative-config", json.dumps(spec),
        "--additional-config", json.dumps({"tt": TT_CONFIG | ({} if interleave_prefill_steps is None else {"decode_interleave_prefill_steps": interleave_prefill_steps})}),
        "--port", str(port),
    ] + (["--limit-mm-per-prompt", json.dumps(MM_LIMITS), "--mm-processor-kwargs", json.dumps(MM_PROCESSOR_KWARGS)] if vlm else [])  # fmt: skip


def shell_lines(B: int, **kw) -> list:
    env_kw = {k: kw[k] for k in ("dfl_k", "dfl_kbr") if k in kw}
    env_kw |= {k: kw.pop(k) for k in ("off", "va", "weights_root") if k in kw}
    kw.pop("dfl_kbr", None)
    vlm, tower = kw.get("vlm", False), kw.pop("vision_tower", "device")
    return [
        f"export {k}={shlex.quote(v)}"
        for k, v in serve_env(
            B, vlm=vlm, vision_tower=tower, max_model_len=kw.get("max_model_len", MAX_MODEL_LEN), **env_kw
        ).items()
    ] + [shlex.join(serve_argv(B, **kw))]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    with contextlib.redirect_stdout(
        sys.stderr
    ):  # apply_lever_defaults prints a "levers on" line: keep stdout = shell lines only, so it can be eval'd
        opt = {
            a.split("=", 1)[0]: int(a.split("=", 1)[1])
            for a in sys.argv[1:]
            if a.startswith(("--max-model-len=", "--interleave-prefill-steps=", "--dfl-k="))
        }
        kbr = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--dfl-kbr=")), None)
        tower = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--vision-tower=")), "device")
        lines = shell_lines(
            int(args[0]), off="--off" in sys.argv, va="--va" in sys.argv, vlm="--vlm" in sys.argv, vision_tower=tower,
            **({"max_model_len": opt["--max-model-len"]} if "--max-model-len" in opt else {}),
            **({"interleave_prefill_steps": opt["--interleave-prefill-steps"]} if "--interleave-prefill-steps" in opt else {}),
            **({"dfl_k": opt["--dfl-k"], "dfl_kbr": kbr} if "--dfl-k" in opt else {}),
        )  # fmt: skip
    print("\n".join(lines))
