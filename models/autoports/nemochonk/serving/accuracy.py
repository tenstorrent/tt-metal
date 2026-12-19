# SPDX-License-Identifier: Apache-2.0
"""Force reference token IDs through the plugin's actual TT prefill and decode entry points."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn

from ..reference.fp32 import snapshot_path
from ..reference.score import score
from ..tt.cache_size import CacheSize, conversation_pool, prefix_features
from ..tt.dispatch import DEFAULT_TRACE_BYTES, ring_option, worker_l1_size
from ..tt.page_order import check_order, cold_table, page_option
from ..tt.prefill import Prefill
from .adapter import NemoChonkForCausalLM
from .session import fixed, horizon_tail, session, trajectory
from .trajectory import load_turns, options


def load(directory, key):
    return torch.load(directory / (key + ".pt"), map_location="cpu", mmap=True, weights_only=True)


def initialize(mesh, capacity, context, cache_dir, pool=None, *, before_capture=None):
    os.environ["NEMO_MODEL_PATH"] = str(snapshot_path())
    if cache_dir is not None:
        os.environ["NEMO_CACHE_DIR"] = str(cache_dir)
    hf = SimpleNamespace(max_position_embeddings=1048576, vocab_size=262144)
    model = NemoChonkForCausalLM.initialize_vllm_model(hf, mesh, capacity, context)
    blocks = (context + 31) // 32
    pool = pool or blocks
    assert pool >= blocks and pool >= capacity
    cache = model.allocate_kv_cache((1 + pool, 1, 32, 256), torch.bfloat16, 8)
    model.warmup_model_prefill(cache, model.model_capabilities["device_prefill_min_p"], False)
    if before_capture is not None:
        before_capture(model)
    for capture in (False, True):
        print("decode warmup", model.buckets, "capture", capture, flush=True)
        model.warmup_model_decode(cache, capacity, blocks, True, capture)
    return model


def admit(model, tokens, table, start, end, final=True):
    return model.prefill_forward(
        tokens=tokens[:end][None],
        start_pos=[start],
        prompt_lens=[end],
        page_table=table,
        kv_cache=model.cache,
        enable_trace=False,
        prefill_sampling_mask=[final],
        empty_slots=[0],
    )[0, 0]


def decode(model, tokens, table, pos):
    return model.decode_forward(
        tokens=tokens[pos : pos + 1].reshape(1, 1),
        start_pos=[pos],
        page_table=table,
        kv_cache=model.cache,
        enable_trace=True,
        read_from_device=True,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
    )[0, 0]


def run(model, directory, chunk, limit, prefix=None, *, carry_dir=None):
    ref = load(directory, "logits")
    data = load(directory, "tokens")
    tokens = data["input_ids"]
    if carry_dir is not None:
        from ..tt.gdp.check_carry import Observer

        observer = Observer(carry_dir, tokens)
    positions = ref["positions"]
    first = int(positions[0])
    start = first if prefix is None else prefix
    stop = min(start + limit, first + len(positions))
    assert first <= start < stop and torch.equal(positions, torch.arange(first, first + len(positions)))
    table = cold_table(model.generator.pages)
    wall = time.monotonic()
    t0 = wall
    if start:
        for i in range(0, start, chunk):
            end = min(i + chunk, start)
            admit(model, tokens, table, i, end, False)
            if carry_dir is not None:
                observer.at(model, end)
            if end % 4096 == 0:
                model.generator.runtime.sync()
                print("prefix", end, time.monotonic() - t0, flush=True)
    model.generator.runtime.sync()
    print("prefilled", start, time.monotonic() - wall, flush=True)
    measured = torch.empty(stop - start, 262144, dtype=torch.float32)
    for i in range(start, stop):
        # Admit the first prompt token through the prefill API. Every
        # subsequent forced token reloads the trace with the teacher ID.
        measured[i - start] = admit(model, tokens, table, 0, 1) if i == 0 else decode(model, tokens, table, i)
        if carry_dir is not None:
            observer.at(model, i + 1)
        if (i + 1 - start) % 128 == 0:
            print("read", i + 1, round(time.monotonic() - t0, 3), flush=True)
    model.release_request(0)
    reference = {k: ref[k][start - first : stop - first] for k in ("positions", "logits")}
    candidate = {"positions": torch.arange(start, stop), "logits": measured}
    metrics = score(reference, candidate, data["score_mask"])
    print("accuracy", directory.name, start, json.dumps(metrics), flush=True)
    torch.save(candidate, f"teacher_{directory.name}_{start}.pt")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directories", type=Path, nargs="*")
    p.add_argument(
        "--session", action="store_true", help="Check cold and restored exact logits for the same teacher tokens"
    )
    p.add_argument(
        "--bf16-head", action="store_true", help="Diagnostic control with the entire vocabulary projection in BF16"
    )
    p.add_argument(
        "--horizon-tail",
        action="store_true",
        help="End prefill at 245631 on the original 245248 teacher and test the last 130 rows",
    )
    p.add_argument(
        "--check-buckets",
        action="store_true",
        help="Replay a long session through every physical batch with short companions",
    )
    p.add_argument("--compare", type=Path, help="Directory with accepted session_*.pt teacher logits")
    p.add_argument("--kv-tokens", type=int, help="Total requested pool, excluding per-user output guards")
    options(p)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--carry-dir", type=Path, help="Optional GDP diagnostics from reference/carry.py on one teacher prompt"
    )
    p.add_argument("--concurrent", type=Path, help="Replay all teachers simultaneously against this solo log directory")
    p.add_argument("--capacity", type=int, default=16)
    p.add_argument("--context", type=int, default=33792)
    p.add_argument("--limit", type=int, default=512)
    p.add_argument(
        "--compare-ingress",
        type=int,
        choices=range(1, 9),
        help="Compare a one-token prefix, inspecting this many largest-KL decode positions",
    )
    p.add_argument(
        "--check-inline",
        action="store_true",
        help="Compare page-boundary state and terminal logits through the prefix cache",
    )
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--sizes", type=int, nargs="+", default=Prefill.buckets)
    p.add_argument("--mode", type=int, default=Prefill.gdp_mode)
    ring_option(p)
    p.add_argument("--trace-bytes", type=int, default=DEFAULT_TRACE_BYTES)
    prefix_features(p)
    page_option(p)
    a = p.parse_args()
    if a.compare_ingress and not (
        a.session
        and a.directories
        and not (a.check_inline or a.check_buckets or a.load_log or a.prefix_generated)
        and all((d / "layer_70.pt").is_file() for d in a.directories)
    ):
        p.error("--compare-ingress requires fixed prompt-only sessions and per-layer FP32 goldens")
    if a.horizon_tail and not (a.check_buckets and a.context == 245760 and a.limit == 512):
        p.error("--horizon-tail requires full extended-context bucket validation")
    if a.check_buckets and not (
        a.session
        and len(a.directories) == 1
        and a.capacity == 16
        and not (a.load_log or a.check_inline or a.prefix_generated or a.prefix_tail)
    ):
        p.error("--check-buckets requires one B16 teacher session with full-page prompt snapshots")
    if a.check_inline and not (
        a.session
        and len(a.directories) == 1
        and not (a.compare or a.load_log)
        and os.getenv("NEMO_PREFIX_INLINE") == "1"
    ):
        p.error("--check-inline requires one teacher with inline checkpoints in a session")
    if a.bf16_head:
        from ..tt.model import Model

        Model.head_precision = "bf16"
    if a.page_order:
        os.environ["NEMO_PAGE_ORDER"] = a.page_order
    check_order(os.getenv("NEMO_PAGE_ORDER"), a.capacity, a.context)
    if not a.directories and not a.load_log:
        p.error("Pass a reference directory or --load-log")
    if (a.load_log or a.compare or a.prefix_tail or a.prefix_generated) and not a.session:
        p.error("Use --session for trajectory, comparison and snapshot options")
    if a.carry_dir is not None and (a.session or len(a.directories) != 1):
        p.error("--carry-dir needs a single teacher prompt without --session")
    if a.concurrent and (a.session or a.carry_dir):
        p.error("Concurrent replay uses ordinary cold teacher windows")
    if a.limit < 1 or a.chunk < 1:
        p.error("Use positive chunk and score lengths")
    if any(n not in (128, 256, 512, 1024, 2048, 4096) for n in a.sizes):
        p.error("Choose supported physical prefill bucket sizes")
    Prefill.buckets = tuple(sorted(set(a.sizes)))
    Prefill.gdp_mode = a.mode
    print(
        "Physical prompt sizes", Prefill.buckets, "GDP mode", Prefill.gdp_mode, "admission chunk", a.chunk, flush=True
    )
    pool = None
    if a.kv_tokens is not None:
        if a.kv_tokens < a.context:
            p.error("KV pool must hold a complete prompt")
        pool = CacheSize(a.kv_tokens, a.capacity).slots // 32 - 1
    cases = []
    if a.session:
        slots = int(os.environ.get("NEMO_PREFIX_SLOTS", "16"))
        if slots < 1:
            p.error("Session replay requires at least one prefix slot")
        if os.getenv("NEMO_CONVERSATION_POOL") == "1":
            conversation_pool(a.kv_tokens, a.capacity, a.context).check_prefix(slots, a.chunk)
        else:
            CacheSize(a.kv_tokens or a.context, a.capacity).check_prefix(slots, a.chunk)
        if a.chunk % 32:
            p.error("Use block-aligned session chunks")
        os.environ["NEMO_PREFIX_SLOTS"] = str(slots)
        os.environ["NEMO_PREFIX_TAIL"] = str(int(a.prefix_tail))
        os.environ["NEMO_PREFIX_GENERATED"] = str(int(a.prefix_generated))
        for directory in a.directories:
            case = fixed(directory.name, load(directory, "tokens"), load(directory, "logits"), a.limit)
            if a.horizon_tail:
                case = horizon_tail(case)
            cases.append(([case], True))
        if a.load_log:
            turns = load_turns(a.load_log, a.task_id, a.turn_count)
            if len(turns) < 2:
                p.error("Select at least two agent turns for a session restore")
            cases.append((trajectory(turns, a.limit), False))
        if any(len(c.inputs) > a.context for group, _ in cases for c in group):
            p.error("Increase --context to fit the recorded prompts and forced continuations")
    torch.set_num_threads(5)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=a.trace_bytes,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(a.ring_kib),
    )
    try:
        model = initialize(mesh, a.capacity, a.context, a.cache, pool=pool)
        try:
            if a.bf16_head:
                head = model.generator.model.head
                if any(stripe.bfp8 for stripe in head.stripes) or any(w.dtype != ttnn.bfloat16 for w in head.weights):
                    raise AssertionError("Vocabulary control contains a reduced precision stripe")
                print("Verified BF16 vocabulary weights on all", len(head.stripes), "streams", flush=True)
            if a.concurrent:
                from .concurrent import replay

                replay(model, a.directories, a.concurrent, a.chunk)
                return
            if a.session:
                import vllm_tt_plugin

                if model.prefix_slots != slots or model.generator.prefix.store.capacity != slots:
                    raise AssertionError("Session snapshot capacity differs from launcher")
                if a.check_inline:
                    from .check_inline import check

                    check(model, load(a.directories[0], "tokens")["input_ids"], a.chunk, vllm_tt_plugin.prefix_hit_clip)
                    return
                for case_index, (group, prime) in enumerate(cases):
                    session(model, group, a.chunk, accepted=a.compare, clip=vllm_tt_plugin.prefix_hit_clip, prime=prime)
                    if a.compare_ingress:
                        from .ingress import check as inspect_inputs

                        inspect_inputs(model, a.directories[case_index], group[0], a.chunk, a.compare_ingress)
                    if a.check_buckets:
                        from .check_buckets import verify

                        verify(model, group[0], vllm_tt_plugin.prefix_hit_clip, a.chunk, Path("."))
                return
            for directory in a.directories:
                run(model, directory, a.chunk, a.limit, carry_dir=a.carry_dir)
                if directory.name == "short":
                    run(model, directory, a.chunk, a.limit, prefix=128, carry_dir=a.carry_dir)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
