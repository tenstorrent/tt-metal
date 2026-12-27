# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only scheduler probe. Refuse all TT runtime imports in this process."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    # Isolate the CPU platform and the runtime import guard to this CLI.
    sys.modules["ttnn"] = None
    sys.modules["tt_metal"] = None
    os.environ.update(VLLM_PLUGINS="", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2")

    import torch
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms.current_platform = CpuPlatform()
    from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    from ..tt.generator_vllm import CascadeForCausalLM
    from .scheduler import CascadeScheduler

    physical_pages = CascadeForCausalLM.get_max_tokens_all_users() // 128 + CascadeForCausalLM.MAX_USERS

    def scheduler(interleave):
        root = Path(os.environ.get("TT_METAL_HOME") or Path(__file__).resolve().parents[4])
        default = (
            root.parent
            / "hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c782af4bf77e1648df08cbfd219b99dcf1"
        )
        checkpoint = Path(os.environ.get("CASCADE_CHECKPOINT", default))
        model = ModelConfig(
            model=str(checkpoint), dtype="bfloat16", skip_tokenizer_init=True, seed=42, trust_remote_code=True
        )
        model.max_model_len = 1048576
        settings = SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=1024 if interleave else 4096,
            max_model_len=1048576,
            enable_chunked_prefill=True,
            async_scheduling=True,
            is_encoder_decoder=False,
        )
        cache = CacheConfig(block_size=128, enable_prefix_caching=True)
        policy = {"prefill_chunk_alignment": 128}
        if interleave:
            policy.update(decode_interleave_prefill_steps=1, decode_interleave_decode_steps=interleave)
        v = VllmConfig(
            model_config=model,
            scheduler_config=settings,
            cache_config=cache,
            parallel_config=ParallelConfig(),
            device_config=DeviceConfig(device="cpu"),
            additional_config={"tt": policy},
        )
        # The CPU platform turns async off. Restore the TT scheduler's live settings.
        v.scheduler_config.async_scheduling = True
        cache.kv_cache_layout = KVCacheLayout.LBNHC.name
        cache.num_gpu_blocks = physical_pages
        cache.mamba_cache_mode = "none"
        cache.mamba_block_size = 1048576
        pages = KVCacheConfig(
            num_blocks=physical_pages,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    [f"layer{i}" for i in range(6)],
                    FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16),
                )
            ],
        )
        return CascadeScheduler(
            vllm_config=v,
            kv_cache_config=pages,
            block_size=128,
            log_stats=True,
            structured_output_manager=StructuredOutputManager(v),
        )

    def request(i, prompt, limit, shared=False):
        params = SamplingParams(max_tokens=limit, ignore_eos=True)
        params.update_from_generation_config({}, eos_token_id=2)
        return Request(
            request_id=str(i),
            prompt_token_ids=[1000 if shared else 1000 + i] * prompt,
            sampling_params=params,
            pooling_params=None,
            block_hasher=get_request_block_hasher(128, sha256),
        )

    def probe(s, mode, interleave):
        init_none_hash(sha256)
        for i in range(16):
            s.add_request(request(i, 128, 512 if i == 0 and mode == "stagger" else 1024))
        peak = 0
        prefill = []
        late_decodes = []
        interrupted = 0
        # With a 1024-token budget the 16 initial prompts arrive in two groups
        # of eight. The second group starts after one decode burst.
        arrival = 15 if interleave else 1
        abort = 20 if interleave else 5
        for t in range(1800):
            if t == arrival:
                s.add_request(request(16, 32768, 128))
            out = s.schedule()
            step = out.num_scheduled_tokens
            rows = list(step)
            peak = max(peak, len(s.running))
            assert len(s.running) <= 16
            if out.preempted_req_ids:
                raise AssertionError(f"Unexpected preemption at {t}: {out.preempted_req_ids}")
            if "16" in rows and step["16"] > 1:
                prefill.append((t, step["16"]))
                assert len(rows) == 1
            if prefill and sum(n for _, n in prefill) < 32768 and len(rows) > 1:
                late_decodes.append(t)
            ids = [[] if s.requests[r].is_prefill_chunk else [42] for r in rows]
            result = ModelRunnerOutput(
                req_ids=rows,
                req_id_to_index={r: i for i, r in enumerate(rows)},
                sampled_token_ids=ids,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
            if mode == "cancel" and t == abort:
                assert "8" in rows
                s.finish_requests(["8"], RequestStatus.FINISHED_ABORTED)
                interrupted += 1
            s.update_from_output(out, result)
            if t == arrival:
                print(mode, "arrival", len(rows), "waiting", len(s.waiting), "active", len(s.running))
            if not s.running and not s.waiting:
                break
        else:
            raise AssertionError("No scheduler progress")
        starts = (
            {"full": 1025, "stagger": 513, "cancel": 21} if interleave else {"full": 1024, "stagger": 512, "cancel": 6}
        )
        expected_start = starts[mode]
        assert peak == 16
        assert prefill[0][0] == expected_start
        if interleave:
            assert [n for _, n in prefill] == [1024] * 32
            # In the equal-length control the second group finishes after
            # one final burst. The staggered cases keep all 15 remaining rows.
            bursts = 1 if mode == "full" else 31
            assert late_decodes == [
                expected_start + k * (interleave + 1) + i for k in range(bursts) for i in range(1, interleave + 1)
            ]
        else:
            assert [n for _, n in prefill] == [4096] * 8
            assert late_decodes == ([] if mode == "full" else [expected_start + i for i in (2, 5, 8)])
        print(
            mode,
            "prefill",
            len(prefill),
            "interleaved",
            len(late_decodes),
            "peak",
            peak,
            "steps",
            t + 1,
            "interrupts",
            interrupted,
        )

    for interleave in (0, 12, 4, 3):
        print("Policy", f"1 prefill, {interleave} decode" if interleave else "plugin default")
        for mode in ("full", "stagger", "cancel"):
            s = scheduler(interleave)
            assert s.max_num_running_reqs == s.max_num_active_reqs == 16
            assert s.scheduler_config.async_scheduling
            assert s.scheduler_config.max_num_batched_tokens == (1024 if interleave else 4096)
            probe(s, mode, interleave)

    def sweep(s, length, batch, limit):
        init_none_hash(sha256)
        for i in range(batch):
            s.add_request(request(i, length, limit))
        peak = 0
        prefills = decodes = 0
        for i in range(24000):
            out = s.schedule()
            rows = list(out.num_scheduled_tokens)
            if not rows or out.preempted_req_ids:
                raise AssertionError(f"Insufficient capacity at {i}: {out.preempted_req_ids}")
            peak = max(peak, len(s.running))
            ids = [[] if s.requests[row].is_prefill_chunk else [42] for row in rows]
            if any(n > 1 for n in out.num_scheduled_tokens.values()):
                prefills += 1
            else:
                decodes += 1
            result = ModelRunnerOutput(
                req_ids=rows,
                req_id_to_index={r: i for i, r in enumerate(rows)},
                sampled_token_ids=ids,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
            s.update_from_output(out, result)
            if not s.running and not s.waiting:
                break
        else:
            raise AssertionError("Sweep scheduler failed to drain")
        print("Sweep", length, batch, limit, "peak active", peak, "prefills", prefills, "decodes", decodes, flush=True)

        return prefills, decodes

    if "--sweep" in sys.argv:
        for length, batch, limit in ((131072, 16, 128), (1048448, 16, 128), (1048575, 1, 1)):
            sweep(scheduler(4), length, batch, limit)
            sweep(scheduler(3), length, batch, limit)

    if "--capacity" in sys.argv:
        from .check_capacity import check_capacity

        check_capacity(scheduler, request, physical_pages)

    from .check_page_origin import audit, audit_isolated, audit_pressure

    audit(scheduler(3), None)
    audit_isolated(scheduler, request)
    audit_pressure(scheduler, request)
    if "--teacher" in sys.argv:
        audit(scheduler(3), Path(sys.argv[sys.argv.index("--teacher") + 1]))

    if "--bursts" in sys.argv:
        from unittest.mock import patch

        with patch.dict(os.environ):
            os.environ.pop("CASCADE_SHORT_BURST", None)
            assert scheduler(3).short_burst
            assert not scheduler(4).short_burst

        for length, expected in [(4096, (307, 307)), (32768, (1567, 2032)), (131072, (2032, 2032))]:
            for policy, decodes in enumerate(expected):
                with patch.dict(os.environ, CASCADE_SHORT_BURST=str(policy)):
                    s = scheduler(3)
                    assert s.short_burst == bool(policy)
                    assert sweep(s, length, 16, 128) == (16 * length // 1024, decodes)
