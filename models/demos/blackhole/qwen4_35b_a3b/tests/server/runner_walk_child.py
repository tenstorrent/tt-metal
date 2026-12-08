# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Child of test_launch.py (serving venv, mock cluster, no chips): the plugin's startup walk after get_kv_cache_spec with the REAL TTModelRunner and TTScheduler and our adapter over the
fake_mtp toy model: block sizing -> upstream KV planner -> initialize_kv_cache -> warmup_model -> 4 requests (prefill + MTP decode) -> finished streams equal the toy reference chain.
argv[1] = json launch argv (without "vllm serve")."""

import json
import random
import sys
import types

import fake_mtp as fk
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.sampling_params import SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402

ns = make_arg_parser(FlexibleArgumentParser()).parse_args(json.loads(sys.argv[1]))
ns.model = ns.model_tag
cfg = AsyncEngineArgs.from_cli_args(ns).create_engine_config()
B, CTX = cfg.scheduler_config.max_num_seqs, cfg.model_config.max_model_len

from vllm_tt_plugin.model_runner import TTModelRunner  # noqa: E402
from vllm_tt_plugin.scheduler import TTScheduler  # noqa: E402
from vllm_tt_plugin.worker import (  # noqa: E402
    TTWorker,
    _available_kv_cache_memory_bytes_for_num_blocks,
    _fit_block_output_max_model_len,
    get_num_available_blocks_tt,
)

w = types.SimpleNamespace(
    model_config=cfg.model_config,
    vllm_config=cfg,
    parallel_config=cfg.parallel_config,
    cache_config=cfg.cache_config,
    uses_token_kv_cache=True,
)
w._try_get_spec_from_model_hook = lambda: TTWorker._try_get_spec_from_model_hook(w)
w._build_default_kv_cache_spec = lambda: TTWorker._build_default_kv_cache_spec(w)
spec = TTWorker.get_kv_cache_spec(w)
n_tt = get_num_available_blocks_tt(cfg, 4)  # init_device -> _init_kv_pool
_fit_block_output_max_model_len(cfg, n_tt)
cfg.cache_config.num_gpu_blocks_override = n_tt  # determine_available_memory
avail = _available_kv_cache_memory_bytes_for_num_blocks(cfg, spec, n_tt)
cfg.cache_config.kv_cache_layout = "LBNHC"  # what the engine core resolves from the worker's supported layouts
[kvc] = get_kv_cache_configs(cfg, [spec], [avail], get_global_kv_cache_groups(cfg, [spec]))
cfg.cache_config.num_gpu_blocks = kvc.num_blocks
BS = cfg.cache_config.block_size
sched = TTScheduler(
    vllm_config=cfg,
    kv_cache_config=kvc,
    block_size=BS,
    hash_block_size=BS,
    log_stats=True,
    structured_output_manager=StructuredOutputManager(cfg),
)
tt = cfg.additional_config["tt"]
runner = TTModelRunner(
    vllm_config=cfg, mesh_device=None, trace_mode=tt["trace_mode"], enable_model_warmup=True, num_devices=4
)
model = fk.FakeMtp(B, CTX)
ms = type("MS", (), {"reset_programs": classmethod(lambda cls: None)})
runner.model = ad.Qwen4MTPForCausalLM(
    model, fk.FakeDriver(model), type("IO", (), {"sync": lambda self: None})(), B, CTX, mrope=True, ms_cls=ms
)
runner.initialize_kv_cache(kvc)  # -> adapter.allocate_kv_cache sentinel
runner.warmup_model()  # phase 1 eager + phase 2 decode trace, adapter warmup_model_prefill/decode
init_none_hash(sha256)
reqs = {}
for i, plen in enumerate((30, 200, 1000, CTX - 192)[:B]):  # the longest prompt leaves room for the 20 new tokens
    rng = random.Random(i)
    sp = SamplingParams(max_tokens=20, ignore_eos=True, temperature=0.0)
    sp.update_from_generation_config({}, eos_token_id=2)
    req = Request(
        request_id=f"r{i}",
        prompt_token_ids=[rng.randrange(5, fk.VOCAB) for _ in range(plen)],
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
    )
    reqs[req.request_id] = req
    sched.add_request(req)
steps = 0
while sched.has_requests() and steps < 400:
    out = sched.schedule()
    res = runner.execute_model(out)
    if res is None:
        res = runner.sample_tokens(None)
    if hasattr(res, "get_output"):
        res = res.get_output()
    sched.update_from_output(out, res)
    drafts = runner.take_draft_token_ids()
    if drafts is not None:
        sched.update_draft_token_ids(drafts)
    steps += 1
print(
    "RESULT "
    + json.dumps(
        dict(
            n_tt=n_tt,
            planner_blocks=kvc.num_blocks,
            max_num_blocks_per_req=runner.max_num_blocks_per_req,
            kv_caches=len(runner.kv_caches),
            steps=steps,
            lens=[len(r.output_token_ids) for r in reqs.values()],
            equal=[list(r.output_token_ids) == list(fk.chain(list(r.prompt_token_ids), 20)) for r in reqs.values()],
        )
    )
)
