# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (serving venv, mock cluster, no chips): the server launch of ``ttnn/server/launch.py`` against vLLM 0.34's own argument parser and
engine-config build with the tt plugin and our adapter class.  Needs the prepared model dir (QWEN4_SERVING_MODEL_DIR) and TT_METAL_MOCK_CLUSTER_DESC_PATH
(the child process must never open a real device)."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip("vllm")

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import launch, levers

MODEL_DIR = Path(os.environ.get("QWEN4_SERVING_MODEL_DIR", launch.MODEL_DIR))
needs_model_dir = pytest.mark.skipif(
    not (MODEL_DIR / "tiktoken.model").is_file(), reason=f"no model dir at {MODEL_DIR}"
)

CHILD = r"""
import json, sys
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

ns = make_arg_parser(FlexibleArgumentParser()).parse_args(json.loads(sys.argv[1]))
ns.model = ns.model_tag  # what `vllm serve` does
cfg = AsyncEngineArgs.from_cli_args(ns).create_engine_config()
ac = cfg.additional_config
import types
from vllm_tt_plugin.worker import TTWorker
from vllm_tt_plugin.config import get_tt_decode_interleave_config
mc = cfg.model_config
w = types.SimpleNamespace(model_config=mc, vllm_config=cfg, parallel_config=cfg.parallel_config, cache_config=cfg.cache_config, uses_token_kv_cache=True)
w._try_get_spec_from_model_hook = lambda: TTWorker._try_get_spec_from_model_hook(w)
w._build_default_kv_cache_spec = lambda: TTWorker._build_default_kv_cache_spec(w)
kv = TTWorker.get_kv_cache_spec(w)  # the call that failed in S2 window 1 (D-335)
print("RESULT " + json.dumps(dict(
    architecture=mc.architecture, kv_layers=sorted(kv), kv_block=[v.block_size for v in kv.values()],
    plan={k: list(v) if isinstance(v, tuple) else v for k, v in ac["_tt_spec_plan"].items()},
    tt=ac["tt"],
    sched=[cfg.scheduler_config.max_num_seqs, cfg.scheduler_config.max_num_batched_tokens, cfg.scheduler_config.enable_chunked_prefill, cfg.scheduler_config.async_scheduling],
    cache=[cfg.cache_config.block_size, cfg.cache_config.enable_prefix_caching],
    spec=[cfg.speculative_config.model, cfg.speculative_config.num_speculative_tokens],
    arch=cfg.model_config.architectures,
    max_len=cfg.model_config.max_model_len,
    interleave=list(get_tt_decode_interleave_config(cfg)),
    sampling=cfg.model_config.get_diff_sampling_param(),
)))
"""


@pytest.mark.parametrize("B", [4, 8, 16])
def test_the_catalog_env_passes_the_drift_guard_with_va_off_and_every_lever_listed(B):
    env = launch.serve_env(B)
    assert levers.check_levers(B, env) == []
    assert env["QWEN4_VERDICT_ADVANCE"] == "0"  # D-330 4
    assert set(env) >= set(levers.lever_names()) - levers.PARAMS
    assert env["VLLM_ENGINE_READY_TIMEOUT_S"] == "3600"  # S1 audit F1: cold boot 5-10 min vs the 600 s default
    assert (
        env["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"] == "60"
    )  # D-339: the EngineCore gets a grace window to run TTWorker.shutdown (release_persistent_capture + close the mesh)
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    with mock.patch.dict(
        os.environ, {"VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS": env["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"]}
    ):
        assert (
            get_engine_process_shutdown_timeout(0, 0) == 60.0
        )  # --shutdown-timeout 0 (abort) with the env set: the process manager waits 60 s before force-killing
    with mock.patch.dict(os.environ):
        os.environ.pop("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", None)
        assert (
            get_engine_process_shutdown_timeout(0, 0) == 0
        )  # without it: SIGTERM and kill in the same second (S2 window 3)
    assert "QWEN4_PREFILL_STRICT" not in env  # S1 audit F5: window-only, never a production default
    # D-343 (SP4_L1SMALL): the lever is ON in serve_env (OFF in code): 6 bucket widths x 256 B/bank of L1_SMALL for every prompt length, inside the 4096 B region with the decode's own ~2 KB [E] and 2 spare widths
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as pdrv

    assert env["QWEN4_PF_WIDTH_BUCKETS"] == "128,256,512,1024,2048,4096"
    with mock.patch.dict(os.environ, {"QWEN4_PF_WIDTH_BUCKETS": env["QWEN4_PF_WIDTH_BUCKETS"]}):
        assert pdrv.width_buckets() == (128, 256, 512, 1024, 2048, 4096)
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter

        adapter.check_width_buckets(launch.MAX_MODEL_LEN)  # every admissible prompt plans inside its slot
        assert len(pdrv.width_buckets()) * 256 + 2048 <= launch.TT_CONFIG["l1_small_size"] - 2 * 256
    meta = json.loads((launch.BLACKHOLE_DIR / "qwen4_35b_a3b" / "vllm_metadata.json").read_text())
    assert (meta["arch"], meta["main_class"]) == (launch.ARCH, launch.ADAPTER)
    assert (
        env["TT_MODEL_CLASS_OVERRIDES"] == f"{launch.ARCH}={launch.ADAPTER}"
    )  # D-335: bare name + TT name -> our class
    # D-337: SDPA chunks whose static CB end sits below the lowest persistent decode L1 buffer.  Measured on the mock P150 (CB end in bytes, causal / masked): 64 / 64 479,296 / 491,456; 128 / 128 917,568 /
    # 847,808 (causal clashes at n >= 256); the old defaults 256 / 256 and 256 / 128 1,318,848 / 1,118,144 (the silicon message of S2 window 2, reproduced to the byte).
    floor = 872_448  # model.ple_rows2 (mock; silicon 873,216)
    ends = {
        ("64", "64,64"): (479_296, 491_456),
        ("128", "128,128"): (917_568, 847_808),
        ("256", "256,128"): (1_318_848, 1_118_144),
    }
    assert max(ends[(env["QWEN4_PF_SDPA_CHUNK"], env["QWEN4_PF_MASK_CHUNKS"])]) < floor
    off = launch.serve_env(B, off=True)
    assert all(off[n] == "0" for n in levers.lever_names() if n not in levers.PARAMS)  # the bisect entry


def test_the_command_line_prints_only_shell_lines():
    """``eval "$(python -m ...launch 4)"``: the decode's own "levers on" print must not reach stdout."""
    run = subprocess.run(
        [sys.executable, "-m", "models.demos.blackhole.qwen4_35b_a3b.ttnn.server.launch", "4"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-500:]
    lines = run.stdout.splitlines()
    assert lines and all(line.startswith(("export ", "vllm serve ")) for line in lines), lines[:3]
    assert lines[-1].startswith("vllm serve ") and "--max-num-seqs 4 " in lines[-1]
    assert "export VLLM_ENGINE_READY_TIMEOUT_S=3600" in lines


def test_other_batches_are_not_served(expect_error):
    for B in (1, 2, 5, 12, 24, 32):
        with expect_error(ValueError, "served tiers"):
            launch.serve_argv(B)


def test_s4_tiers_default_argv_is_unchanged_and_the_tier_and_interleave_options_land_where_they_should():
    """S4 (b, c): ``serve_argv`` / ``serve_env`` with no option are byte-identical to the S3 launch; a context tier changes --max-model-len, --max-num-batched-tokens and the width buckets (16000: one extra width), the
    interleave option adds exactly one key to the tt additional-config."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter

    base = launch.serve_argv(8)
    assert (
        base[base.index("--max-model-len") + 1] == "8192" and base[base.index("--max-num-batched-tokens") + 1] == "8192"
    )
    assert json.loads(base[base.index("--additional-config") + 1]) == {"tt": launch.TT_CONFIG}
    assert launch.serve_env(8)["QWEN4_PF_WIDTH_BUCKETS"] == "128,256,512,1024,2048,4096"
    t = launch.serve_argv(8, max_model_len=16000, interleave_prefill_steps=1)
    assert t[t.index("--max-model-len") + 1] == "16000" and t[t.index("--max-num-batched-tokens") + 1] == "16000"
    assert json.loads(t[t.index("--additional-config") + 1]) == {
        "tt": launch.TT_CONFIG | {"decode_interleave_prefill_steps": 1}
    }
    drop = [
        i for i, a in enumerate(base) if a in ("--max-model-len", "--max-num-batched-tokens", "--additional-config")
    ]
    assert [a for i, a in enumerate(base) if i not in {j + k for j in drop for k in (0, 1)}] == [
        a for i, a in enumerate(t) if i not in {j + k for j in drop for k in (0, 1)}
    ]  # nothing else moves
    assert launch.serve_env(8, max_model_len=16000)["QWEN4_PF_WIDTH_BUCKETS"] == "128,256,512,1024,2048,3712,4096"
    assert launch.serve_env(8, max_model_len=12288)["QWEN4_PF_WIDTH_BUCKETS"] == launch.WIDTH_BUCKETS
    assert (
        launch.serve_env(8, max_model_len=12416)["QWEN4_PF_WIDTH_BUCKETS"] == launch.WIDTH_BUCKETS
    )  # extra width 128 is already a bucket
    for ctx in (
        8192,
        12288,
        12416,
        13312,
        14336,
        15360,
        15872,
        16000,
    ):  # the generated buckets plan EVERY prompt of the tier and pass the QSA chunk preconditions
        with mock.patch.dict(
            os.environ, {"QWEN4_PF_WIDTH_BUCKETS": launch.serve_env(8, max_model_len=ctx)["QWEN4_PF_WIDTH_BUCKETS"]}
        ):
            adapter.check_width_buckets(ctx)
            adapter.check_context_admissible(ctx)
            assert (
                len(launch.serve_env(8, max_model_len=ctx)["QWEN4_PF_WIDTH_BUCKETS"].split(",")) <= 7
            )  # <= 7 widths x 256 B (8 fit, D-342)
    assert launch.shell_lines(4, max_model_len=16000)[-1].count("--max-model-len 16000") == 1


@needs_model_dir
@pytest.mark.parametrize("B", [4, 16])
def test_vllm_accepts_the_launch_and_the_plugin_admits_the_speculative_plan(B, tmp_path):
    mock = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not mock:
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set: the child would open real devices")
    argv = launch.serve_argv(B, model_dir=str(MODEL_DIR))
    env = os.environ | launch.serve_env(B) | {"HF_HUB_OFFLINE": "1", "TT_METAL_MOCK_CLUSTER_DESC_PATH": mock}
    run = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(argv[2:])],  # argv[:2] is "vllm serve"
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-1500:]
    got = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert got["plan"]["effective_k"] == 1 and got["plan"]["lanes_per_request"] == 2
    assert got["plan"]["accept_modes"] == ["argmax_ids"] and got["plan"]["supports_narrow_decode"] is False
    assert got["tt"] == launch.TT_CONFIG and got["tt"]["trace_region_size"] == 1 << 30
    assert (
        got["architecture"] == launch.ARCH
    )  # D-335: not the Transformers fallback arch (the TT prefix must land on OUR name)
    assert got["kv_layers"] == ["foo"] and got["kv_block"] == [
        64
    ]  # TTWorker.get_kv_cache_spec resolves our class and takes the single-spec default
    assert got["tt"]["trace_mode"] in (
        "all",
        "decode_only",
    )  # "none" would leave the mesh without a trace region (plugin worker.py)
    assert got["sched"] == [B, 8192, False, False]  # chunked prefill off, async scheduling turned off by the class
    assert got["cache"] == [64, False]
    assert got["spec"] == [launch.SPECULATIVE_CONFIG["model"], 1]
    assert got["arch"] == ["Qwen4MoeForConditionalGeneration"] and got["max_len"] == 8192
    assert got["interleave"] == [True, 2, 1]  # the plugin default (S4 c: 2 prefill steps, then 1 decode step)
    assert (
        got["sampling"]["temperature"] == 0
    )  # greedy by default; top_k / top_p come along and are ignored at temperature 0


@needs_model_dir
def test_vllm_accepts_the_16000_tier_and_the_plugin_reads_the_interleave_knob(tmp_path):
    """S4: vLLM's own engine-config build with max_model_len 16000 (token budget = max_model_len, chunked prefill off) and the plugin's decode-interleave config (1 prefill step, default 1 decode step)."""
    mock = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not mock:
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set: the child would open real devices")
    argv = launch.serve_argv(8, model_dir=str(MODEL_DIR), max_model_len=16000, interleave_prefill_steps=1)
    env = (
        os.environ
        | launch.serve_env(8, max_model_len=16000)
        | {"HF_HUB_OFFLINE": "1", "TT_METAL_MOCK_CLUSTER_DESC_PATH": mock}
    )
    run = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(argv[2:])],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-1500:]
    got = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert got["sched"] == [8, 16000, False, False] and got["max_len"] == 16000
    assert got["interleave"] == [True, 1, 1]
    assert got["tt"] == launch.TT_CONFIG | {"decode_interleave_prefill_steps": 1}


@needs_model_dir
def test_the_real_runner_and_scheduler_walk_the_startup_and_serve_four_requests_with_the_adapter(tmp_path):
    """S2 window 1 died in get_kv_cache_spec; this walks everything after it on CPU (sizing, planner, KV allocation, warmup, prefill + MTP decode) with the real plugin runner and scheduler."""
    mock = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not mock:
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set: the child would open real devices")
    argv = launch.serve_argv(4, model_dir=str(MODEL_DIR))
    env = os.environ | launch.serve_env(4) | {"HF_HUB_OFFLINE": "1", "TT_METAL_MOCK_CLUSTER_DESC_PATH": mock}
    run = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("runner_walk_child.py")), json.dumps(argv[2:])],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2500:]
    got = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert (
        got["n_tt"] == got["planner_blocks"] == 516
    )  # (4 x 8192 + 4 x 64) / 64: the upstream planner reconstructs the plugin's block count
    assert (
        got["max_num_blocks_per_req"] == 128 and got["kv_caches"] == 40
    )  # one sentinel entry per attention layer, handed back to the adapter
    assert got["lens"] == [20] * 4 and all(
        got["equal"]
    ), got  # prefill + MTP decode through the real runner equal the toy reference chain


BARE = r"""
import sys
from vllm import ModelRegistry
from vllm.config import ModelConfig
ModelRegistry.register_model("Qwen4MoeForConditionalGeneration", "models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter:Qwen4MTPForCausalLM")
mc = ModelConfig(model=sys.argv[1], trust_remote_code=True, runner="generate", max_model_len=8192)
print("RESULT " + mc.runner_type)
"""


@needs_model_dir
def test_modelconfig_accepts_runner_generate_when_the_adapter_is_the_registered_class():
    """b8's route (bare architecture -> the adapter, no plugins): ModelConfig must not refuse ``--runner generate`` (vLLM's is_vllm_model / is_text_generation_model on the class).  The launch itself never resolves the bare name to the adapter (the bundle registers only the TT-prefixed one; ModelConfig then uses vLLM's own architecture, the TT name replaces it in check_and_update_config)."""
    mock = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not mock:
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set: the child would open real devices")
    env = os.environ | {
        "VLLM_PLUGINS": "",
        "HF_HUB_OFFLINE": "1",
        "TT_METAL_MOCK_CLUSTER_DESC_PATH": mock,
        "PYTHONPATH": str(launch.REPO_ROOT),
    }
    run = subprocess.run(
        [sys.executable, "-c", BARE, str(MODEL_DIR)], capture_output=True, text=True, timeout=600, env=env
    )
    assert run.returncode == 0 and "RESULT generate" in run.stdout, (run.stdout + run.stderr)[-800:]


@pytest.mark.parametrize("B", [4, 8, 16])
def test_the_vlm_entry_differs_from_the_text_entry_only_in_class_vision_root_and_mm_flags(B):
    """qwen4_vlm_b4 / b8 / b16 (``launch B --vlm``): the lever catalog (VA 0, every lever listed) is the text entry's; only the class the bare arch resolves to, the tower's checkpoint dir and the processor flags change
    (plus, with the default device tower of D-419, its two exports; ``--vision-tower=host`` = none)."""
    t, v = launch.serve_env(B), launch.serve_env(B, vlm=True, vision_tower="host")
    assert {k for k in v if v[k] != t.get(k)} == {"TT_MODEL_CLASS_OVERRIDES", "QWEN4_VISION_ROOT"}
    d = launch.serve_env(B, vlm=True)
    assert {k for k in d if d[k] != t.get(k)} == {
        "TT_MODEL_CLASS_OVERRIDES",
        "QWEN4_VISION_ROOT",
        "QWEN4_VISION_TOWER",
        "QWEN4_VISION_SDPA_CHUNK",
    }
    assert (
        v["TT_MODEL_CLASS_OVERRIDES"] == f"{launch.ARCH}={launch.VLM_ADAPTER}"
        and v["QWEN4_VISION_ROOT"] == launch.VISION_ROOT
    )
    assert v["QWEN4_VERDICT_ADVANCE"] == "0" and levers.check_levers(B, v) == []
    ta, va = launch.serve_argv(B), launch.serve_argv(B, vlm=True)
    assert va[: len(ta)] == ta and va[len(ta) :] == [
        "--limit-mm-per-prompt", '{"image": 1, "video": 0}', "--mm-processor-kwargs",
        '{"size": {"longest_edge": 1048576, "shortest_edge": 65536}}',
    ]  # fmt: skip
    lines = launch.shell_lines(B, vlm=True)
    assert (
        lines[-1].startswith("vllm serve ")
        and "--limit-mm-per-prompt" in lines[-1]
        and f"export QWEN4_VISION_ROOT={launch.VISION_ROOT}" in lines
    )
    assert launch.shell_lines(B)[-1] == shlex.join(ta)  # the text entry is unchanged
    assert f"--max-num-seqs {B}" in lines[-1] and va[va.index("--max-num-seqs") + 1] == str(
        B
    )  # the lane count follows B


CHILD_VLM = r"""
import json, sys, types
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

ns = make_arg_parser(FlexibleArgumentParser()).parse_args(json.loads(sys.argv[1]))
ns.model = ns.model_tag
cfg = AsyncEngineArgs.from_cli_args(ns).create_engine_config()
mc = cfg.model_config
from vllm.model_executor.models.registry import ModelRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.tokenizers import cached_tokenizer_from_config
cls, arch = ModelRegistry.resolve_model_cls(mc.architectures, mc)
proc = MULTIMODAL_REGISTRY.create_processor(mc, tokenizer=cached_tokenizer_from_config(mc))
print("RESULT " + json.dumps(dict(
    architecture=mc.architecture, cls=cls.__name__, multimodal=mc.is_multimodal_model, uses_mrope=mc.uses_mrope,
    limits={k: getattr(v, "count", v) for k, v in mc.multimodal_config.limit_per_prompt.items()}, mm_kwargs=mc.multimodal_config.mm_processor_kwargs, processor=type(proc).__name__,
    info_limits=dict(proc.info.get_supported_mm_limits()), hf_processor=type(proc.info.get_hf_processor()).__name__,
    sched=[cfg.scheduler_config.max_num_seqs, cfg.scheduler_config.max_num_batched_tokens, cfg.scheduler_config.enable_chunked_prefill],
    cache=cfg.cache_config.enable_prefix_caching, spec=cfg.speculative_config.num_speculative_tokens,
)))
"""


@needs_model_dir
@pytest.mark.parametrize("B", [4, 8, 16])
def test_vllm_resolves_the_image_class_and_the_qwen3vl_processor_for_the_vlm_entry(tmp_path, B):
    """The b8 V1b route through the real launch: the bare arch resolves to the image class (SupportsMultiModal), the processor is Qwen3VLMultiModalProcessor with our info (checkpoint's Qwen4VLProcessor, image 1 / video 0)."""
    mock = os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    if not mock:
        pytest.skip("TT_METAL_MOCK_CLUSTER_DESC_PATH not set: the child would open real devices")
    argv = launch.serve_argv(B, model_dir=str(MODEL_DIR), vlm=True)
    env = (
        os.environ
        | launch.serve_env(B, vlm=True)
        | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TT_METAL_MOCK_CLUSTER_DESC_PATH": mock}
    )
    run = subprocess.run(
        [sys.executable, "-c", CHILD_VLM, json.dumps(argv[2:])],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-1500:]
    got = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("RESULT "))[7:])
    assert got["architecture"] == launch.ARCH and got["cls"] == "Qwen4MTPForConditionalGeneration"
    assert got["multimodal"] and got["uses_mrope"]
    assert got["limits"] == {"image": 1, "video": 0} and got["info_limits"] == {"image": 1, "video": 0}
    assert (
        got["mm_kwargs"] == launch.MM_PROCESSOR_KWARGS
        and got["processor"] == "Qwen3VLMultiModalProcessor"
        and got["hf_processor"] == "Qwen4VLProcessor"
    )
    assert got["sched"] == [B, 8192, False] and got["cache"] is False and got["spec"] == 1
