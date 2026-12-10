# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview behind ``vllm serve``: the model class the Tenstorrent vLLM plugin loads. It is the ENGINE
on the device and nothing else. Select it with

    TT_MODEL_CLASS_OVERRIDES="TTHYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine"

(``serve_vllm.sh`` with HY4_VLLM_CLASS=sched does).

Who owns what.
    vLLM            the HTTP side, the chat template and the tokenizer, the parsers, streaming, a request's stop
                    conditions and its life cycle.
    the plugin      the serving loop (``vllm_tt_plugin.hy4``: the scheduler, the policy, the store's books, the prefix
                    reuse on the prefill grid, the rows, the park rule, the pass queued ahead): which step the device
                    runs next, for whom. Its ``vllm_loop.ServingLoop`` wraps what this class builds and steps it once
                    per engine step of vLLM.
    this class      the steps themselves: ``board_engine.BoardEngine`` (the prefill pass in the workbench, the copies,
                    the table write, the decode pass and its walk, the model's switches and books) on the mesh the
                    plugin opened. The line between the two is the plugin's docs/HY4_SERVING_INTERFACE.md; the
                    declaration below (``model_capabilities["device_step_engine"]``) is how the plugin knows.

Environment (the launch's; the loop's own, HY4_VLLM_SERVE / HY4_VLLM_ADMIN_PORT / HY4_VLLM_OUT, is read in the plugin):
    HY4_VLLM_MODEL_ARGS   JSON: BoardEngine.open's arguments (PrefillDecodeModel's: layers, shared_layers,
                          check_every, draft_steps, shard_tables, prefill_grid, pool_frames ("auto"), ...; pass_clock,
                          sync_before_read, spin_wait). max_positions defaults to --max-model-len rounded up to frames.
    HY4_VLLM_MODEL        module:Class of the model factory (default PrefillDecodeModel; scripted_pool's stand-in
                          for proofs without a device).
    HY4_PREPARE_ON_IMPORT 1: the import of this module checks the prepared expert files of HY4_VLLM_MODEL_ARGS and
                          builds what is missing (prepare_on_start.py); unset: the import does nothing of the kind.
The mesh is the PLUGIN's: what PrefillDecodeModel.open() chooses itself for a standalone server is the LAUNCH's here.
The one value that follows the form is the trace region (serve_vllm.sh TRACE_REGION -> the plugin's
``trace_region_size``): ``trace_region_note`` says at the build what the mesh has against what open() would take.
"""

from __future__ import annotations

import importlib
import json
import os
import time

from loguru import logger

from models.experimental.hy4_preview.fused.serve import prepare_on_start
from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
from models.experimental.hy4_preview.fused.serve.generator_vllm import MODEL_ARGS_ENV, MODEL_ENV, mesh_fabric

# The prepared expert files, built here when they are missing, ONLY with HY4_PREPARE_ON_IMPORT=1 (the model spec of
# tt-inference-server sets it; otherwise this import does nothing at all): prepare_on_start.py, HY4_PREPARE_EXPERTS=0
# only checks. The plugin imports this module (TTPlatform.check_and_update_config -> get_model_architecture) in
# vLLM's front process before the engine process exists. With vLLM's default fork the engine process does not run
# this line again: its worker relies on the files having been built or checked in the front.
prepare_on_start.on_import()

DEFAULT_MODEL = "models.experimental.hy4_preview.fused.model.prefill_decode_model:PrefillDecodeModel"
FRAME = 8192


def on_mock() -> bool:
    return bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def mock_bench(mesh_device, layers: int, max_positions: int, level: int):
    """On the mock mesh PrefillDecodeModel builds no prefill stack and takes the workbench from its caller
    (``stores=``): two tensors of the stack's layout for one slot (serve/tests/test_board_engine.py mock_bench;
    level: 1 with the stack's MTP level, HY4_PROMPT_ENTRIES=1 on the draft form)."""
    from models.experimental.hy4_preview.fused.kv_store import device as kv_device
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    full = sum(PP.is_full(n) for n in range(layers))
    lat = fr.Kind("latent", layers + level, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full + level, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    return tuple(
        kv_device.allocate(mesh_device, fr.Store(kind, 1, max_positions // FRAME).geometry, 1) for kind in (lat, idx)
    )


def trace_region_note(mesh_device, args: dict) -> str:
    """The trace region of the mesh the plugin opened against PrefillDecodeModel.open()'s own choice for the prefill
    stacks asked for (prefill_decode_model.trace_region_bytes: by the stack count and HY4_PF_FUSE). A region too
    small is refused by the model's build before a later stack's capture; one too large is DRAM the pool does not
    get (a pool frame is 13.6 MB a chip at 78 layers). Never the reason a build fails: a line of the log."""
    try:
        from models.experimental.hy4_preview.fused.model import prefill_decode_model as pdm

        short = pdm._ints(args.get("prefill_short") or os.environ.get("HY4_PREFILL_SHORT", ""))
        long = args.get("prefill_long", "prefill_short" in args or os.environ.get("HY4_PREFILL_LONG", "1") != "0")
        stacks = len(short) + 1 if short and long else 1
        want = pdm.trace_region_bytes(stacks) >> 20
        have = pdm.trace_region_mb(mesh_device)
        if have is None:
            return f"the device does not say; open() takes {want} MB a chip for {stacks} prefill stack(s)"
        verdict = (
            "the same"
            if have[1] == want
            else f"NOT THE SAME: launch with TRACE_REGION={want << 20} for the standalone server's region"
        )
        return (
            f"the mesh has {have[1]} MB a chip ({have[0]} used); PrefillDecodeModel.open() takes {want} MB for "
            f"{stacks} prefill stack(s) with HY4_PF_FUSE={os.environ.get('HY4_PF_FUSE', '')!r}: {verdict}"
        )
    except Exception as error:
        return f"not known ({type(error).__name__}: {error})"


class HYV4BoardEngine(BoardEngine):
    # Read by the plugin before the model is built (TTPlatform.check_and_update_config) and at run time.
    model_capabilities = {
        "device_step_engine": True,  # the plugin's serving loop chooses every device pass and drives this engine
        "fabric_config": mesh_fabric(),  # (None: the plugin's hardware default)
    }

    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        """The plugin's factory (loader.py): the engine on the mesh the PLUGIN opened and will close. The thread
        that calls this is the device's: every step must come from it."""
        assert tt_data_parallel == 1, f"one model on the whole mesh; tt_data_parallel={tt_data_parallel}"
        module, _, name = os.environ.get(MODEL_ENV, DEFAULT_MODEL).partition(":")
        factory = importlib.import_module(module)
        for part in name.split("."):
            factory = getattr(factory, part)
        args = json.loads(os.environ.get(MODEL_ARGS_ENV, "{}"))
        args.setdefault("max_positions", -(-int(max_seq_len) // FRAME) * FRAME)
        if on_mock() and MODEL_ENV not in os.environ:
            draft = args.get("draft_steps") is not None
            level = int(os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1" and draft)
            args.setdefault(
                "stores", mock_bench(mesh_device, int(args.get("layers", 78)), args["max_positions"], level)
            )
            args["shared_layers"] = ()  # (the mock loads no shared expert tensors)
        if MODEL_ENV not in os.environ:  # (the real model: its stacks' and captures' traces live in the region)
            logger.info(f"HY4_VLLM trace region: {trace_region_note(mesh_device, args)}")
        t0 = time.perf_counter()
        engine = cls.on_mesh(mesh_device, factory, **args)
        logger.info(
            f"HY4_VLLM engine: built in {time.perf_counter() - t0:.0f} s: pool {engine.pool_frames} frames, "
            f"workbench {engine.bench_frames} frames, {engine.max_context} positions a conversation, prefill grid "
            f"{engine.grid}, blocks up to {getattr(engine, 'max_block', 1)}, walk {engine.walk}; arguments "
            f"{ {k: v for k, v in args.items() if k != 'stores'} }"
        )
        return engine
