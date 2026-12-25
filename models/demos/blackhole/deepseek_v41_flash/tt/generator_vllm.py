# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""vLLM (tt-vllm-plugin) adapter of DeepSeek-V4.1-Flash on the 4x8 Blackhole galaxy.

Registered with the plugin as ``TTDeepseekV41ForCausalLM`` through ``../vllm_metadata.json`` (``arch`` DeepseekV41ForCausalLM -> ``TT`` prefix added by the plugin;
``EXTRA_MODELS_DIR`` must point at ``models/demos/blackhole`` so that the plugin finds the bundle folder ``deepseek_v41_flash``). Contract implemented
(vllm-tt-plugin ``docs/MODEL_CAPABILITIES.md``, ``docs/DECODE_RELOAD_CONTRACT.md``): ``initialize_vllm_model``, ``get_max_tokens_all_users``, ``allocate_kv_cache``,
``prefill_forward``, ``decode_forward``, ``warmup_model_prefill`` / ``warmup_model_decode``, ``release_request`` and the class level ``model_capabilities``.

How the vLLM concepts map onto the model
  * KV pool. The model owns ONE paged pool per mesh row (``tt/paged_ops.PagedKVPool``: 128-token pages = vLLM ``block_size 128``, bf16 or fp8 rows, plus per-user
    window rings, compressor state and index keys) and its own page allocator / page table, user b living on mesh row b // U. vLLM's block ids therefore do NOT address
    device memory: ``allocate_kv_cache`` returns inert placeholders and the ``page_table`` argument of prefill / decode is not read. The vLLM blocks only do the admission
    accounting (``get_max_tokens_all_users`` = max_model_len x max_num_seqs tokens, the capacity the model pool is built for, so vLLM never admits more than the
    pool holds); a request keeps its model user (physical slot) for its whole life, whatever blocks vLLM gave it.
  * Request -> user. The plugin's state-slot protocol is used: ``empty_slots`` of ``prefill_forward`` is the free logical slot of every new request, ``slot_remap`` of
    ``decode_forward`` is the permutation the plugin applies to the logical slots between steps, ``release_request(slot)`` frees a finished request. Device state never
    moves; ``tt/vllm_state.SlotTable`` keeps logical -> physical (model user) on the host.
  * Batch. The model decodes ``B = 4 x U`` users per step (U = ceil(max_num_seqs / 4), at most 32; max_num_seqs 128 -> U 32): the plugin pads its decode batch to
    max_num_seqs, the adapter pads further to a multiple of 4 and feeds unused users token 0 at position 0 (a decode step costs the same for any occupancy).
  * Interleaved / chunked prefill (``DSV41_VLLM_INTERLEAVE=1``, opt-in; ``model_capabilities['supports_chunked_prefill']`` follows it; INTERLEAVE_NOTES.md). New requests
    arrive while others decode: ``prefill_forward`` (``prompt_lens`` = END position of the scheduled chunk, ``start_pos`` its start, ``tokens`` the prompt from position 0)
    runs ``Model.prefill_interleaved``: the prompt is computed in windows of one model chunk (``DSV41_VLLM_CHUNK``, a multiple of 128; set the vLLM chunk budget /
    ``long_prefill_token_threshold`` to it) by replaying the captured chunk trace, with the other users masked: the decode state of the running requests (pool pages,
    rings, ``prev_cs``, decode index keys) is untouched (bit-exact, device test) and nothing is recomputed. ``DSV41_PREFILL_UP`` (users per mesh row of the prefill trace,
    default = users per row; 1 recommended for serving) shrinks the trace so that a chunk step costs Up x C instead of U x C row-tokens; the decode trace is not
    released between steps; S_pad is fixed (``DSV41_VLLM_S_PAD`` = longest prompt, a larger one re-captures the traces); a request in prefill is parked at its end
    position in the decode batch. Without the flag the older behaviour below applies.
  * Prefill (flag off). ``Model.prefill_forward`` prefills the whole B-user batch in traced chunks. For continuous batching the new requests are prefilled with ``active``
    masking (``dsv41_model.Model.prefill_forward(active=...)``): the users that are decoding keep their pages / rings / compressor state / Engram history. The cost of
    a prefill call is that of ALL B users at the longest new prompt (the model computes filler rows for the others). While the decode indexer is on (contexts beyond
    512 / 1024 tokens) the index-key slabs are shared by the users of a mesh row, so a prefill while other requests are live re-prefills those from their token history
    (prompt + generated tokens): exact in the model's own terms but costly; when nothing is live (a burst of requests) it is a plain prefill.
  * Sampling (``sample_on_device_mode all``). Every decode step and every speculative verify row is sampled INSIDE the trace (tt/device_sampler.py): the plugin's per-request temperature /
    top_k / top_p are uploaded with the step (one [rows, 32] fp32 tile per sampler: 1 / temperature, top_k, top_p, a uniform draw u, a greedy flag) and the trace returns the token ids; greedy
    rows (temperature 0 or top_k 1) are the exact argmax. The uniform of a row comes from the request's own ``torch.Generator`` (seeded with the request ``seed``, so a seeded request is
    reproducible whatever slot / bucket it runs in; unseeded rows share the server generator): the seed state stays on the host, the draw (threshold search for top-k / top-p over the full
    vocabulary and the inverse CDF at u) runs on the device. No candidate read, no full-row fallback. The first token of a SAMPLED request is drawn on the host from the prefill's logits row
    (one row per request). Decode steps and verify rows are sampled with the shared tt_transformers sampler by default (tt/shared_sampler.py, DSV41_SHARED_SAMPLER=1: top-k clamped to 32,
    "no top_k" = top-32, same per-request seeds); speculative launches too (verify trace S, DSV41_SHARED_SAMPLER_SPEC=1). Logprobs requests are not supported (a clear error). Prefix caching, async scheduling are off; chunked prefill is on (INTERLEAVE_NOTES.md).
  * Traces. Decode and prefill run traced. The decode trace is released before every prefill (prefill and decode traces share DRAM and the page table / state are
    rewritten) and recaptured by the first decode afterwards. One ISL range per process: a prefill with a longer S_pad than the captured one tears the prefill trace
    down and re-captures it (see ``vllm_state.s_pad_bucket``; a second, much longer ISL can run out of DRAM).
"""

import json
import os
import sys
import time

import torch
from loguru import logger

import models.demos.blackhole.deepseek_v41_flash.tt.hostloop as HLP
import models.demos.blackhole.deepseek_v41_flash.tt.hostloop_tl as HTL
from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS
from models.demos.blackhole.deepseek_v41_flash.tt import host1, hostopt
from models.demos.blackhole.deepseek_v41_flash.tt import image_keys as IK
from models.demos.blackhole.deepseek_v41_flash.tt import lazy_draft as LZ
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import specso as SO
from models.demos.blackhole.deepseek_v41_flash.tt import srv292 as SRV
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS
from models.demos.blackhole.deepseek_v41_flash.tt.prefill_waves import (
    cont_first_on,
    protect_partial_on,
    resume_record_on,
    sliver_extend_on,
)

_PAD_TOKEN = 0

try:  # image input (tt/vision_vllm.py): the class is a vLLM multimodal model with its own processor (the checkpoint ships no HF processor)
    from vllm.model_executor.models.interfaces import SupportsMultiModal
    from vllm.multimodal import MULTIMODAL_REGISTRY

    from models.demos.blackhole.deepseek_v41_flash.tt.vision_vllm import (
        DSV41DummyInputsBuilder,
        DSV41MultiModalProcessor,
        DSV41ProcessingInfo,
    )

    _register_mm = MULTIMODAL_REGISTRY.register_processor(
        DSV41MultiModalProcessor, info=DSV41ProcessingInfo, dummy_inputs=DSV41DummyInputsBuilder
    )
except ImportError:  # no vLLM in this environment (demo / unit tests)
    SupportsMultiModal = object

    def _register_mm(cls):
        return cls


def _interleave_on():
    """Interleaved / chunked prefill (INTERLEAVE_NOTES.md) is the DEFAULT of the vLLM interface: a prefill call costs ``DSV41_PREFILL_UP`` users per mesh row instead of the whole padded batch, the decode
    trace stays captured across prefills and live requests are not re-prefilled. ``DSV41_VLLM_INTERLEAVE=0`` selects the older whole-batch path; a server launched with ``--speculative-config`` uses it too
    (the drafter seeding needs whole-prompt prefill hand-off states). Read at import time (the capability dict below), from the server's own command line.
    """
    v = os.environ.get("DSV41_VLLM_INTERLEAVE")
    if v is not None:
        return v == "1"
    return True  # (also with --speculative-config: the drafter is seeded lazily at the first verify round of a request, see ``_spec_seed_active``)


def _apc_on():
    """Automatic prefix caching (APC_CHUNKED_PREFILL_PLAN.md M3): ``DSV41_APC=1`` (code default OFF; every shipped 262,144 / 524,288 / 1M runtime spec and catalog entry sets it, together with ``enable-prefix-caching``) flips ``model_capabilities['supports_prefix_caching']`` (vLLM then keeps its block-level prefix cache and reports
    hits as ``start_pos`` of new requests) and builds the model's snapshot store (tt/prefix_cache.py); needs the interleaved prefill. Read at import time like ``_interleave_on``.
    """
    if os.environ.get("DSV41_APC", "0") != "1" or not _interleave_on() or _cli_prefix_caching_off():
        return False
    if _apc_needs_bf16_pool_but_fp8():
        logger.warning(
            "DSV41 prefix caching OFF: DSV41_PF_PAGED=read with DSV41_PF_PAGED_FP8=1 keeps an fp8 KV pool, APC on the paged prefill needs the bf16 pool (drop DSV41_PF_PAGED_FP8=1)"
        )
        return False
    return True


def PC_literal():
    """``DSV41_APC_LITERAL=1``: the prefix caches bypass only requests that really have images (not any prompt containing the image token id)"""
    return os.environ.get("DSV41_APC_LITERAL", "0") == "1"


def _apc_paged_on():
    """``DSV41_APC_PAGED=1`` (default off): the device-resident block-paged prefix cache (tt/apc_paged_model.py) on top of ``_apc_on()``. Read at import time. The model may still refuse it at build
    (``enable_apc_paged``: needs the single chunk trace, chunk 512, one prefill slot per user): the capability then stays ``model`` with no hook, i.e. hit 0 and the host snapshot tier.
    """
    return _apc_on() and os.environ.get("DSV41_APC_PAGED", "0") == "1"


def _apc_needs_bf16_pool_but_fp8():
    """read mode + fp8 pool (DSV41_PF_PAGED_FP8=1 with DSV41_POOL_DTYPE=fp8): ``read_pool_latents`` (tt/prefix_cache.py) asserts a bf16 pool at the first snapshot, so APC must be off."""
    return (
        os.environ.get("DSV41_FP8_SERVING", "0")
        != "1"  # (an fp8 pool is an APC format with it: snapshots use paged_gather_rows)
        and os.environ.get("DSV41_PF_PAGED", "read") == "read"
        and os.environ.get("DSV41_PF_PAGED_FP8", "0") == "1"
        and os.environ.get("DSV41_POOL_DTYPE", "bf16") == "fp8"
    )


def _cli_prefix_caching_off():
    """True when the server's command line turns vLLM's prefix caching off (``--no-enable-prefix-caching``, ``--enable-prefix-caching=false``): the shipped runtime specs carry DSV41_APC=1 AND
    ``enable-prefix-caching``, so an operator who passes ``--no-enable-prefix-caching`` gets APC off cleanly (no capability, no snapshot store, no host budget, no snapshot cost) instead of snapshots that
    nothing could hit. Same source as ``configured_spec_k``: the loader hands the model no vLLM config, sys.argv survives the engine-core spawn. Later flags win.
    """
    off = False
    argv = list(sys.argv)
    for i, a in enumerate(argv):
        flag, eq, val = a.partition("=")
        flag = flag.replace("_", "-")
        if flag == "--no-enable-prefix-caching":
            off = True
        elif flag == "--enable-prefix-caching":
            nxt = val if eq else (argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "true")
            off = nxt.strip().lower() in ("false", "0", "no", "off")
    return off


def _chunked_prefill_capabilities():
    """``prefill_chunk_alignment`` (the traced chunk, ``DSV41_VLLM_CHUNK`` default 512) and ``max_partial_prefills`` of the plugin's scheduler (see ``model_capabilities``); empty without interleaved
    prefill (the whole-batch path does not split prompts). Read at import time like ``_interleave_on``."""
    if not _interleave_on():
        return {}
    chunk = int(os.environ.get("DSV41_VLLM_CHUNK", "512"))
    if chunk <= 0 or chunk % 128:
        raise ValueError(f"DSV41_VLLM_CHUNK={chunk} must be a positive multiple of 128")
    up = int(os.environ.get("DSV41_PREFILL_UP", "1"))
    cap = int(os.environ.get("DSV41_VLLM_MAX_PARTIAL", str(VS.MESH_ROWS * up - 1)))
    caps = {"prefill_chunk_alignment": chunk, "max_partial_prefills": max(cap, 0)}
    # NO admission window (user decision): the plugin of record starts a prefill step as soon as a request arrives, vLLM's natural step-by-step admission applies. The capability stays at 0 for plugins that
    # read it (``DSV41_PREFILL_ADMIT_MS`` / ``TT_PREFILL_ADMIT_WINDOW_MS`` in the environment can still turn the hold on for experiments).
    caps["prefill_admission_window_ms"] = float(os.environ.get("DSV41_PREFILL_ADMIT_MS", "0"))
    # the first prefill step of an idle engine is capped at one chunk (plugin TTScheduler._schedule_prefill_only): requests that arrive a few ms later share the NEXT step instead of trailing a lone request
    # that took the whole token budget (a 5 s head start at budget 8192); nothing is held. ``DSV41_PREFILL_FIRST_STEP`` overrides (tokens, 0 = no cap).
    caps["prefill_first_step_tokens"] = int(os.environ.get("DSV41_PREFILL_FIRST_STEP", str(chunk)))
    if os.environ.get("DSV41_PF_LOOKAHEAD", "1") == "1":
        # plugin capability prefill_lookahead: every prefill step carries the whole sequence of each request (``prompt_lens`` still marks the end of the piece) and the plugin says which rows END their
        # sequence in the step (``prefill_final``); ``Model.prefill_interleaved`` builds the Engram inputs of the next piece's first window while the device replays the last window of this piece and a
        # step with no final row returns once its windows are enqueued. Image launches too: the vision book only reads ``tokens[:end]`` of a row (lookahead inputs are never built for image prompts).
        caps["prefill_lookahead"] = True
    # pone (DSV41_PONE=1, tt/pone_driver.py): one P chunk per prefill step, no partial cap, request ids on every call
    if PD.enabled():
        caps.update(PD.plugin_capabilities(chunk))
    if _apc_on():
        # the scheduler rounds vLLM's prefix-cache hits down to the grid of the snapshot policy (a hit the model cannot resume from would make it recompute the whole prompt in one call)
        caps["prefix_cache_hit_policy"] = os.environ.get(
            "DSV41_APC_POLICY", "all" if os.environ.get("DSV41_APC_GRID", "0") not in ("", "0") else "pow2"
        )  # (APC M0': the model snapshots tip / divergence points of the 512 grid, the scheduler may round hits to any multiple of 512)
        if _apc_paged_on():
            caps[
                "prefix_cache_hit_policy"
            ] = "model"  # the scheduler asks the model's block index (vllm_tt_plugin.prefix_hooks)
    return caps


def _resolve_weights_dir(hf_config):
    """Checkpoint directory: DSV41_CKPT, else the config's _name_or_path / MODEL_WEIGHTS_DIR / HF_MODEL when it is a directory."""
    if os.environ.get("DSV41_CKPT"):
        return os.environ["DSV41_CKPT"]
    for cand in (
        os.environ.get("MODEL_WEIGHTS_DIR"),
        os.environ.get("HF_MODEL"),
        getattr(hf_config, "_name_or_path", None),
    ):
        if (
            cand
            and os.path.isdir(os.path.expanduser(cand))
            and os.path.exists(os.path.join(os.path.expanduser(cand), "config.json"))
        ):
            return os.path.expanduser(cand)
    return None


def _sampling_capabilities():
    """Sampling part of the capability dict (read at import time, from the server's own command line). The in-trace sampler is built unless DSV41_INTRACE_SAMPLE=0: without it ``max_device_top_k = 1``
    makes the plugin sample any request with temperature > 0 on the host (full logits). A speculative launch declares ``supports_sampled_verify`` (the plugin then offers drafts to sampled requests too
    and passes their sampling params on verify calls) unless DSV41_VLLM_SPEC_SAMPLED=0 (greedy-only verify: ``max_device_top_k = 1``).
    """
    sampler = os.environ.get("DSV41_INTRACE_SAMPLE", "1") == "1"
    if not any(a.startswith("--speculative") for a in sys.argv):
        return {} if sampler else {"max_device_top_k": 1}
    if sampler and os.environ.get("DSV41_VLLM_SPEC_SAMPLED", "1") == "1":
        return {"supports_sampled_verify": True}
    return {"max_device_top_k": 1}


def _struct_mask_on():
    return os.environ.get("DSV41_STRUCTURED_SPEC", "0") == "1" or os.environ.get("DSV41_STRUCT_MASK", "0") == "1"


def _idle_park_on():
    """DSV41_IDLE_POS_NEG=1 (default off; read per call): rows NOT in a verify call that belong to a prompt in progress (the plugin's chunked prefill, ``inprog.parked()``)
    run the verify block at their parked position ``end`` (like the plain decode step, vllm_state.build_decode_inputs), not at position 0. At base 0 the block's
    KV writes land on positions 0..k of that user's ALREADY PREFILLED pages / key slab / ring / Engram row (pone audit-base E2 [M a2b8L0]); at ``end`` they land on
    positions >= end, which the prompt's next prefill window rewrites. Rows of users that are neither live nor in progress keep base 0 (their own idle pages).
    """
    return os.environ.get("DSV41_IDLE_POS_NEG", "0") == "1"


def _prebind_park_on():
    """DSV41_ADMIT_PREBIND_PARK=1 (default off; read per call): a user pre-bound at its APC hit h (pone ``PPrefill.prebind``) and not
    live in a verify call runs the block at h, as ``_idle_park_on`` does for prompts in progress. At base 0 the block's writes land on
    positions 0..k of the user's key slab / pages / ring, which the bind restored and the deferred view rebuild reads; at h they land
    on positions the request's first P chunk rewrites."""
    return os.environ.get("DSV41_ADMIT_PREBIND_PARK", "0") == "1"


def prebound_parked(pp):
    """{physical user: bound position} of the users pone pre-bound that have not run a chunk yet (``pp``: PPrefill or None)"""
    out = {}
    for u in list(getattr(pp, "_prebound", {}) or {}):
        pos = pp.position(u)
        if pos is not None:
            out[int(u)] = int(pos)
    return out


def park_idle_rows(base, live_rows, parked, row_of=None):
    """In place: base[row] = parked end for every in-progress user whose runner row is not live in this call. ``live_rows``: runner rows in the call; ``parked``:
    {physical user: end}; ``row_of``: {physical user: runner row} of a bucket runner (None = identity). -> list of (user, row, end) parked.
    """
    out = []
    live = {int(r) for r in live_rows}
    for p, end in (parked or {}).items():
        r = int(p) if row_of is None else row_of.get(int(p))
        if r is None or r in live or r >= int(base.shape[0]):
            continue
        base[r] = int(end)
        out.append((int(p), r, int(end)))
    return out


@_register_mm
class DeepseekV41ForCausalLM(SupportsMultiModal):
    """tt-vllm-plugin model class (see the module docstring)."""

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return "<｜deepseek_image｜>"
        raise ValueError("Only image modality is supported")

    model_capabilities = {
        "supports_prefix_caching": _apc_on(),
        # a split prompt resumes only at a multiple of the traced chunk (``pf_resume``), and a mesh row holds ONE carried prefill state per prefill slot (``DSV41_PREFILL_UP``): the plugin's scheduler
        # ends every non-final prefill piece on a multiple of the chunk and keeps at most (rows x Up - 1) prompts part-way through prefill (a new prompt of a row takes the slot of the one in progress)
        # (``DSV41_VLLM_MAX_PARTIAL`` overrides the cap, 0 = no cap). APC_CHUNKED_PREFILL_PLAN.md section 2.
        **_chunked_prefill_capabilities(),
        # chunked prefill / interleaving of prefill with decode (INTERLEAVE_NOTES.md): only with DSV41_VLLM_INTERLEAVE=1
        "supports_chunked_prefill": _interleave_on(),
        "supports_async_decode": False,
        "supports_sample_on_device": True,
        # the vLLM page table of a prefill / decode call is never read (module docstring: the model owns its pool and page table); the
        # plugin's DSV41_SRV292_PREP passes a shared zero table to decode steps instead of building one per step
        "page_table_unread": True,
        # temperature / top-k / top-p sampling runs inside the decode / verify traces (module docstring): no ``max_device_top_k`` restriction. A speculative launch declares
        # ``supports_sampled_verify`` (the plugin then offers drafts to sampled requests too and passes their sampling params on verify calls: every verify row draws its own token in the trace;
        # an accepted draft = the row's own sample equals it, the first mismatch's sample is the residual / bonus token: exactly the non-speculative law for point-mass drafts). DSV41_VLLM_SPEC_SAMPLED=0
        # declares the greedy-only verify (``max_device_top_k = 1``: sampled requests use the plugin's host sampler).
        **_sampling_capabilities(),
        "supports_device_penalties": False,
        # structured outputs on the speculative verify round (MODEL_MASK_NOTES.md, plugin interface STRUCTURED_SPEC_INTERFACE.md): the plugin hands a packed grammar bitmask to the verify call;
        # needs DSV41_STRUCTURED_SPEC=1 (default off) and a speculative launch
        "supports_verify_grammar_bitmask": _struct_mask_on(),
        # DSV41_SPECSO=1 (default off, needs DSV41_STRUCTURED_SPEC=1): the plugin's mode m3 hands a mask provider instead; masks follow the drafts this model verifies (tt/specso.py)
        "supports_verify_grammar_draft_masks": _struct_mask_on() and SO.specso_on(),
        # speculative decoding through the plugin's model-owned drafter contract (``speculative_config`` method custom_class): see ``spec_plan`` and the SPECULATIVE DECODING section
        "supports_spec_decode": True,
        "spec_requirements": ["device_propose"],
        "spec_hidden_handoff": [],
    }

    # ---- construction ------------------------------------------------------------------------------------------------------------------------
    @classmethod
    def initialize_vllm_model(
        cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kwargs
    ):
        """Build the 40-layer (``DSV41_LAYERS``) model on the 4x8 mesh for ``max_batch_size`` (= max_num_seqs) requests of up to ``max_seq_len`` tokens."""
        mesh = tuple(mesh_device.shape)
        if mesh != (VS.MESH_ROWS, 8):
            raise ValueError(f"DeepSeek-V4.1-Flash needs the (4, 8) Blackhole galaxy mesh, got {mesh}")
        if tt_data_parallel != 1:
            raise ValueError("DeepSeek-V4.1-Flash does not support data parallelism (tt_data_parallel must be 1)")
        B = VS.padded_batch(max_batch_size)
        if PD.enabled():  # pone: the composed P-only flags (tt/pone_wire.py) before the model reads its build-time ones
            from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as _pw

            _pw.compose_env(log=logger.info)
        ckpt = _resolve_weights_dir(hf_config)
        if ckpt is not None:
            os.environ.setdefault(
                "DSV41_CKPT", ckpt
            )  # tt/model_args.py reads it at import time: set before the model modules are imported
        if _interleave_on():
            os.environ["DSV41_VLLM_INTERLEAVE"] = "1"
            os.environ.setdefault(
                "DSV41_PREFILL_UP", "1"
            )  # prefill slots per mesh row: 4 prompts per replay, no filler cost
            os.environ.setdefault("DSV41_VLLM_CHUNK", "512")
            os.environ.setdefault(
                "DSV41_MO_OVERLAP", "0"
            )  # the sub-device MoE overlap loads / clears a sub-device manager inside the chunk forward: not capturable as ONE trace (the automatic default turns it on for B 16..32 and max_model_len <= 16384)
            os.environ.setdefault(
                "DSV41_PF_UMASK", "1"
            )  # carried prefill state of users outside a replay stays intact (read when the prefill trace is built)
            if os.environ.get("DSV41_PREFILL_DYN", "1") == "0":
                raise ValueError("DSV41_VLLM_INTERLEAVE needs the traced chunk prefill (DSV41_PREFILL_DYN != 0)")
        # Decode mode of the vLLM interface: PLAIN unless the server runs with a ``speculative_config`` (method custom_class = the plugin's model-owned drafter): then the model is built with a
        # spec-capable pool (DSV41_RING_ROWS=288, chosen by tt/spec_policy at build time) and ONE fixed-k SpecRunner is built before any trace exists. The catalog entry need not carry DSV41_SPEC;
        # an env value is overridden (the interface never uses the demo's adaptive default). MoE compute precision defaults to what the tt-metal demo measurements use.
        spec_k = cls.configured_spec_k()
        if os.environ.get("DSV41_SPEC", "0") not in ("", "0", str(spec_k)):
            logger.warning(
                f"DSV41_SPEC={os.environ['DSV41_SPEC']} ignored by the vLLM interface (decode mode: {'spec k=%d' % spec_k if spec_k else 'plain'})"
            )
        os.environ["DSV41_SPEC"] = str(spec_k)
        os.environ.setdefault(
            "DSV41_IDX_SWITCH", "262144"
        )  # spec and plain decode alike: the spec verify needs the matmul indexer backend, which the default switch (65536 entries) drops at max_model_len >= 64k (indexer layers with ratio 1); a plain-decode server on the fused backend at 16 users (U = 4 per mesh row) answered the 8-shot GSM8K prompts wrongly (85.67 % at 131072 tokens, 80.59 % at 262144)
        # Plain decode traces sample with the shared tt_transformers sampler (tt/shared_sampler.py, top-32 candidates, ~4x faster than ours; DSV41_SHARED_SAMPLER=0 selects our full-vocabulary one).
        # Speculative launches too (DSV41_SHARED_SAMPLER_SPEC: the verify trace S, 24 rows per mesh row at 16 users: 1.85 ms against 8.5 ms full-vocabulary): one law (top-32) for every step of a request.
        os.environ.setdefault("DSV41_SHARED_SAMPLER", "1")
        os.environ.setdefault("DSV41_SHARED_SAMPLER_SPEC", "1")
        # Sampling is done INSIDE the decode / verify traces (tt/device_sampler.py: temperature, top-k, top-p over the full vocabulary, per-row parameters and uniform draws uploaded with the step):
        # no device top-k candidates, no host draw, no full-row fallback (DSV41_DEV_CAND_K / DSV41_SPEC_CAND_K stay 0).
        os.environ.setdefault("MOE_COMPUTE_FP32_ACC", "1")
        os.environ.setdefault("MOE_COMPUTE_BFP8_WEIGHTS", "1")
        max_seq_len = cls.bounded_max_seq_len(max_seq_len, B)
        if _interleave_on():
            # ONE traced prefill chunk (tt/prefill_single.py) replayed for every chunk of every prompt, instead of a chunk trace per padded prompt width (+ the DSV41_PF_SMALL_BUCKET contexts). Decided here,
            # before the prefill state is built, and never flipped afterwards.
            from models.demos.blackhole.deepseek_v41_flash.tt import prefill_single as _ps

            on_, why_ = _ps.resolve_server_default(os.environ.get("DSV41_VLLM_CHUNK", "512"), max_seq_len)
            if on_:
                logger.info(f"DSV4.1 vLLM: single-trace chunked prefill ON ({why_}); no per-width prefill contexts")
            else:
                logger.warning(
                    f"DSV4.1 vLLM: single-trace chunked prefill OFF ({why_}): per-S_pad chunk traces / small contexts as before"
                )
        from models.demos.blackhole.deepseek_v41_flash.tt.common import create_tt_model, default_page_params
        from models.demos.blackhole.deepseek_v41_flash.tt.generator import Generator
        from models.tt_transformers.tt.common import PagedAttentionConfig

        a, _, b = os.environ.get("DSV41_LAYERS", "0-39").partition("-")
        layer_ids = list(range(int(a), int(b or a) + 1))
        if _interleave_on():
            # the prefill windows cover positions up to S_pad (a multiple of the chunk) and the RoPE tables of the model reach max_ctx + 128: round the model context up
            chunk = int(os.environ.get("DSV41_VLLM_CHUNK", "512"))
            max_seq_len = -(-int(max_seq_len) // chunk) * chunk
        U = B // VS.MESH_ROWS
        page_params = default_page_params(max_seq_len, U)
        if _apc_paged_on():  # the idle pages of the users live outside the block index (tt/apc_paged_model.py)
            from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as _apm

            page_params["page_max_num_blocks_per_dp"] += _apm.extra_pool_pages(U)
        paged = PagedAttentionConfig(
            block_size=page_params["page_block_size"], max_num_blocks=page_params["page_max_num_blocks_per_dp"]
        )
        logger.info(
            f"DSV4.1 vLLM: building {len(layer_ids)} layers, max_num_seqs {max_batch_size} -> batch {B} (U={U}), max_seq_len {max_seq_len}"
        )
        if (
            spec_k
        ):  # speculative verify needs the matmul indexer backend: set it before the indexers are built (tt/spec_policy.force_matmul_backend)
            from models.demos.blackhole.deepseek_v41_flash.tt import spec_policy as _sp

            _sp.force_matmul_backend(max_seq_len)
        args, model, _pool, _ = create_tt_model(
            mesh_device, B, max_seq_len, paged, layer_ids=layer_ids, log=lambda m: logger.info(m)
        )
        generator = Generator([model], [args], mesh_device, tokenizer=args.tokenizer)
        if spec_k:
            from models.demos.blackhole.deepseek_v41_flash.tt import spec_policy

            adapt_ks = cls.adaptive_ks(spec_k, B)
            if adapt_ks:
                generator.spec_choice = spec_policy.SpecChoice(
                    "adaptive",
                    max(adapt_ks),
                    adapt_ks,
                    False,
                    "vLLM speculative_config (model-owned drafter), adaptive verification length (DSV41_VLLM_SPEC_ADAPT)",
                    True,
                    ring_rows=spec_policy.RING_ROWS_SPEC,
                )
            else:
                generator.spec_choice = spec_policy.SpecChoice(
                    "fixed",
                    spec_k,
                    [],
                    False,
                    "vLLM speculative_config (model-owned drafter)",
                    True,
                    ring_rows=spec_policy.RING_ROWS_SPEC,
                )
            # BEFORE any prefill / decode trace exists: persistent tensors allocated after a captured trace can sit on its scratch memory (demo DSV41_SPEC_EARLY)
            generator.enable_spec(spec_k)
            if adapt_ks:
                from models.demos.blackhole.deepseek_v41_flash.tt.spec_adapt import AdaptiveVerify

                generator.spec = AdaptiveVerify(generator.spec, log=lambda m: logger.info(m))
            # compile pass of the verify round NOW, before any trace exists: it creates every lazily built persistent tensor (packed inputs, Engram rows, per-T constants); the lazy first use
            # in ``_spec_seed`` ran it after the prefill trace was captured: a persistent tensor allocated under a live trace is clobbered by its replays (hang on the first request)
            sp = generator.spec
            pm_ = getattr(generator.m, "prefill_model", None)
            if pm_ is not None and os.environ.get("DSV41_VLLM_EARLY_TEARDOWN", "1") == "1":
                # the build-time prefill state (~401 MiB/bank at 1M) is released by ``warm_serving`` anyway before the chunk trace is captured: free it BEFORE the verify compile pass, whose 16 MiB/bank
                # temporaries otherwise do not fit next to a bf16 KV pool (paged read mode: +161 MiB/bank at B=4 / 1M; "Out of Memory ... 67 MB" in SpecRunner.prepare). A no-op later.
                pm_.teardown_dyn()
            generator.m._admit_idle()  # every user owns a page (the verify round's pool.ensure grows all of them)
            if adapt_ks:  # every runner of the adaptive set is compiled before ANY trace exists
                sp.prepare(torch.full((B,), 130, dtype=torch.long))
            else:
                sp.prepare(torch.zeros(B, sp.n, dtype=torch.long), torch.full((B,), 130, dtype=torch.long))
            generator.spec_buckets = {}
            dr = sp.seedr.drafter_root if adapt_ks else sp.drafter_root
            if adapt_ks and getattr(dr, "G", 1) > 1:
                raise ValueError(
                    "DSV41_VLLM_SPEC_ADAPT needs one drafter chunk (4 users per drafter pass: batch 4); a batch with decode buckets runs the fixed-k verify (DSV41_VLLM_SPEC_ADAPT=0)"
                )
            if os.environ.get("DSV41_VLLM_BUCKETING", "1") == "1" and getattr(dr, "G", 1) > 1:
                # decode buckets of the verify round (VLLM_BUCKETS_NOTES.md): the users u < Ub of every mesh row, Ub a multiple of the drafter chunk (4): one runner per bucket sharing the
                # weights, the pool and the drafter rings; every runner is COMPILED here, before any trace exists (the traces are captured after each seeding)
                from models.demos.blackhole.deepseek_v41_flash.tt.spec_model import SpecRunner

                for g in range(1, dr.G):
                    Ub = dr.Uc * g
                    br = SpecRunner(generator.m, sp.k, drafter=dr.first(g), Ub=Ub)
                    br.prepare(
                        torch.zeros(VS.MESH_ROWS * Ub, br.n, dtype=torch.long),
                        torch.full((VS.MESH_ROWS * Ub,), 130, dtype=torch.long),
                    )
                    generator.spec_buckets[Ub] = br
                    logger.info(f"DSV4.1 vLLM: spec decode bucket B'={VS.MESH_ROWS * Ub} compiled")
            generator.spec_bucket_sets = {}
            if os.environ.get("DSV41_LOAD_TRACES", "0") == "1":
                # load-based decode traces (DSV41_LOAD_TRACES=1, default off): next to the full trace, one adaptive runner set per bucket of Ub < U users per mesh row (DSV41_LOAD_TRACE_BUCKETS, default
                # 1,2 = B=4 / B=8 at B=16; at B=8: 1). A round runs the smallest set that covers the live users (``_spec_verify``); every runner shares the weights, the pool, the rings and
                # the drafter caches of the full ones (DSparkDrafter.view_users). Every runner is COMPILED here, before any trace exists.
                from models.demos.blackhole.deepseek_v41_flash.tt.spec_model import SpecRunner

                if not adapt_ks:
                    raise ValueError(
                        "DSV41_LOAD_TRACES needs the adaptive verification length (DSV41_VLLM_SPEC_ADAPT=1)"
                    )
                if getattr(dr, "G", 1) != 1:
                    raise ValueError("DSV41_LOAD_TRACES needs the single-chunk drafter (4 users per mesh row at most)")
                for Ub in sorted({int(x) for x in os.environ.get("DSV41_LOAD_TRACE_BUCKETS", "1,2").split(",") if x}):
                    if Ub >= B // VS.MESH_ROWS:
                        continue
                    dview = dr.view_users(Ub)
                    rset = {}
                    lt_ks = [int(x) for x in os.environ.get("DSV41_LOAD_TRACE_KS", "").split(",") if x]
                    # DSV41_QW292_LT_KS="1:3;2:3,5" (default off): the k's per bucket, overriding DSV41_LOAD_TRACE_KS for the buckets
                    # it names (each runner costs DRAM and trace region, so the budget is spent where the bucket runs most)
                    for part_ in [p for p in os.environ.get("DSV41_QW292_LT_KS", "").split(";") if p.strip()]:
                        ub_, _, ks_ = part_.partition(":")
                        if int(ub_) == Ub:
                            lt_ks = [int(x) for x in ks_.split(",") if x.strip()]
                    for k_ in [
                        q for q in sp.ks if not lt_ks or q in lt_ks
                    ]:  # DSV41_LOAD_TRACE_KS: the k's of the bucket runners (default all: DRAM ~14 MiB/bank per runner)
                        br = SpecRunner(generator.m, k_, drafter=dview, Ub=Ub)
                        br.prepare(
                            torch.zeros(VS.MESH_ROWS * Ub, br.n, dtype=torch.long),
                            torch.full((VS.MESH_ROWS * Ub,), 130, dtype=torch.long),
                        )
                        rset[k_] = br
                    generator.spec_bucket_sets[Ub] = rset
                    logger.info(
                        f"DSV4.1 vLLM: load-based decode bucket B'={VS.MESH_ROWS * Ub} compiled (k in {sorted(rset)})"
                    )
            logger.info(f"DSV4.1 vLLM: speculative decoding ON, {generator.spec_choice.describe()}")
        self = cls(generator, max_batch_size, max_seq_len)
        if os.environ.get("DSV41_VISION", "0") == "1":
            self.init_vision(hf_config)
            if (
                self.pp is not None
            ):  # pone: P's image rows straight from rel7's tower on the device (VisionP.attach_tower), before any capture
                from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as _pw

                _pw.attach_vision(self)
        if (self.bucketing or (self.spec is not None and self.interleave)) and os.environ.get(
            "DSV41_VLLM_WARM", "1"
        ) == "1":
            self.warm_serving()
        if self.vision is not None and os.environ.get("DSV41_VISION_TRACE", "1") == "1":
            # the tower's trunk as one trace per patch bucket (1.5x faster than eager for the common images of <= 2048 patches, bit-identical): captured LAST, after every persistent
            # tensor of the process exists and every other trace was captured (tt/vision.py ``capture_traces``)
            t1 = time.perf_counter()
            self.vision.capture_traces()
            logger.info(f"DSV4.1 vLLM: vision tower traces captured in {time.perf_counter() - t1:.1f} s")
            if hasattr(self.m, "mem_report"):
                self.m.mem_report("after the vision traces (end of the build)")
        if (
            self.pp is not None
        ):  # pone: store lever 1's rebuild traces, after rel7's LAST capture (whatever PONE_P_TRACE_RUN is)
            from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as _pw

            getattr(_pw.inner_of(self.pp.backend), "capture_store_traces", lambda: 0)()
        if (
            self.pp is not None and os.environ.get("PONE_P_TRACE_RUN", "0") == "1"
        ):  # pone: P's chunk traces, after rel7's LAST capture
            from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as _pw

            _pw.inner_of(self.pp.backend).capture_traces(
                int(os.environ.get("PONE_WIRE_WARM_USER", str(int(self.m.B) - 1)))
            )
        # instrumentation only: the served host gap between verify rounds (tt/hostloop_tl.py)
        if os.environ.get("DSV41_HOSTLOOP_TL", "0") == "1":
            from models.demos.blackhole.deepseek_v41_flash.tt import hostloop_tl

            hostloop_tl.install(self, log=logger.info)
        return self

    def warm_serving(self):
        """Allocate / compile / capture everything before the first request (``Model.warm_serving``): the prefill chunk trace at a FIXED S_pad (``DSV41_VLLM_S_PAD`` tokens, default the model
        context) and the decode traces of every bucket, so that serving only replays traces (no device allocation while a trace is captured).
        """
        chunk = self._interleave_chunk()
        fixed = os.environ.get("DSV41_VLLM_S_PAD", "")
        s_pad = int(fixed) if fixed.isdigit() else int(self.m.max_ctx)
        s_pad = -(-s_pad // chunk) * chunk
        s_pad = min(s_pad, int(self.m.max_ctx) + 128)
        self.s_pad_policy = str(s_pad)
        self.s_pad_cur = s_pad
        logger.info(f"DSV4.1 vLLM: warm-up (chunk {chunk}, S_pad {s_pad}, decode buckets U' {self.bucket_users})")
        t0 = time.perf_counter()
        extra = []
        if (
            not fixed.isdigit()
            and os.environ.get("DSV41_PF_SINGLE", "0")
            != "1"  # (the single chunk trace serves every width: no small context)
            and os.environ.get("DSV41_PF_SMALL_BUCKET", "1") == "1"
            and self.m.max_ctx >= int(os.environ.get("DSV41_PF_SMALL_MIN_CTX", "524288"))
        ):
            # DEFAULT ON for max context >= 524288 (DSV41_PF_SMALL_BUCKET=0 disables; verified at 4 users / 1M with the 16384 context + lean mask): prompts whose first call is certainly the whole prompt replay a chunk
            # trace of a SMALL S_pad (default 32768) instead of the max-context one (``Model.prefill_interleaved``)
            sm = int(os.environ.get("DSV41_PF_SMALL_SPAD", "16384"))
            sm = -(-sm // chunk) * chunk
            if sm < s_pad:
                extra = [sm]
                # what the build needs to fit the DRAM next to the second context (read at call time): tile-native key export, bf16 decode score mask
                os.environ.setdefault("DSV41_KEY_EXPORT_FILL", "1")
                os.environ.setdefault("DSV41_MASK_LEAN", "1")
        self.m.warm_serving(chunk, s_pad, [u for u in self.bucket_users if u < self.U], extra)
        if self.spec is not None:
            # every spec runner was compiled at load (before any trace exists): capture their traces NOW, after the prefill chunk trace and the decode traces, and never release them:
            # no prefill / decode call allocates device memory afterwards, so nothing needs a recapture per request
            import ttnn
            from models.demos.blackhole.deepseek_v41_flash.tt.decode_buckets import corruptible

            capture_list = self._spec_runners() + self._bucket_runners()
            if os.environ.get("DSV41_VLLM_SPEC_CAPTURE_ORDER") == "desc":
                capture_list = capture_list[::-1]  # (debugging: capture the largest k first)
            selftest = os.environ.get("DSV41_VLLM_SPEC_SELFTEST") == "1"

            def _st(
                tag, r_, pos=130
            ):  # one round of the runner on an idle block, state restored: the argmax of row 0 of every user (all users hold the same block)
                X_ = torch.zeros(r_.B, r_.n, dtype=torch.long)
                X_[:, 0] = 1000
                a_, m_, _ = r_._round(X_, torch.full((r_.B,), pos, dtype=torch.long), torch.zeros(r_.B))
                r_.dec.restore_states(r_.snaps)
                logger.info(
                    f"SPECSELFTEST {tag} k={r_.k} pos={pos} bucket={r_.bucket_for(pos + r_.n + 1)}: argmax row0 {a_[:, 0].tolist()} row1 {a_[:, 1].tolist()} accepted {m_.tolist()}"
                )

            for r_ in capture_list:
                with corruptible(self.m.md):
                    r_.snaps = r_.dec.snapshot_states()
                    r_.capture_trace()
                    if self.spec_adapt is not None and int(os.environ.get("DSV41_SPEC_CALIB", "3")) > 0:
                        # round time of every runner (the adaptive choice scores E[tokens] / round time): replays of the captured block on the idle model, state restored
                        r_.calibrate(
                            torch.zeros(r_.B, r_.n, dtype=torch.long),
                            torch.full((r_.B,), 130, dtype=torch.long),
                            int(os.environ.get("DSV41_SPEC_CALIB", "3")),
                        )
                    if selftest:
                        _st("after own capture", r_)
                    if os.environ.get("DSV41_VLLM_SPEC_ABCOMPARE") == "1":
                        r_._addr_capture = self._spec_addrs(r_)
                if selftest:
                    continue  # (snapshots kept until every runner is captured: second pass below)
                for (
                    _,
                    snap,
                ) in (
                    r_.snaps
                ):  # (restore point of the capture only: do not keep a buffer allocated after the prefill trace was captured)
                    if snap is not None:
                        ttnn.deallocate(snap)
                r_.snaps = None
            if selftest:
                for r_ in capture_list:
                    _st("after all captures", r_)
                for pos_ in [int(x) for x in os.environ.get("DSV41_VLLM_SPEC_SELFTEST_POS", "").split(",") if x]:
                    for r_ in capture_list:
                        _st("position sweep", r_, pos_)
                for r_ in capture_list:
                    for _, snap in r_.snaps:
                        if snap is not None:
                            ttnn.deallocate(snap)
                    r_.snaps = None
            if self.spec_adapt is not None:
                self.spec._after_seed()
                for (
                    Ub_,
                    rs_,
                ) in self.spec_bucket_sets.items():  # per-bucket round-time tables (the calibration of each capture)
                    if all(r_.round_ms is not None for r_ in rs_.values()):
                        self.spec.set_bucket_times(Ub_, {k_: r_.round_ms for k_, r_ in rs_.items()})
                if self.spec_bucket_sets:
                    logger.info(
                        f"spec adapt: per-bucket round-time tables (ms) {dict((Ub_, dict(sorted(t_.items()))) for Ub_, t_ in sorted(self.spec.btimes.items()))}"
                    )
            logger.info(
                f"DSV4.1 vLLM: spec traces captured ({len(self._spec_runners()) + len(self._bucket_runners())} runner(s))"
            )
        if (
            hasattr(self.m, "warm_requests")
            and os.environ.get("DSV41_WARM_REQUESTS", "1") == "1"
            and os.environ.get("DSV41_PF_SINGLE", "0") == "1"
        ):
            # one synthetic multi-window request with the prefix cache on (also in a speculative launch: ``warmup_model_decode`` never runs one there), after every trace exists
            dt_, dn_ = self.m.warm_requests(chunk)
            logger.info(f"DSV4.1 vLLM: synthetic warm-up request took {dt_:.1f} s ({dn_} new program(s))")
        pa_ = self.m.__dict__.get("apc_paged") if hasattr(self.m, "__dict__") else None
        if pa_ is not None:
            pa_.warm_xrow_late()
        self._warm = True
        logger.info(f"DSV4.1 vLLM: warm-up done in {time.perf_counter() - t0:.1f} s")
        if hasattr(self.m, "mem_report"):
            self.m.mem_report("after the vLLM warm-up (spec traces captured)")
        if os.environ.get("DSV41_VLLM_BUCKET_BENCH", "0") == "1":
            for k, v in self.m.bench_buckets().items():
                logger.info(f"DSV4.1 bucket bench: {k}: {v:.2f} ms per step (host loop, replay + token read)")
        if os.environ.get("DSV41_VLLM_BUCKET_SELFTEST", "0") == "1":
            self.bucket_selftest()

    def bucket_selftest(self, n_users_per_row=2, steps=8, prompt_len=2600):
        """Startup self-test (DSV41_VLLM_BUCKET_SELFTEST=1) on the idle model: prefill a few users (users u < n_users_per_row of every mesh row), decode ``steps`` steps in the SMALLEST bucket
        with the greedy tokens fed back (logits of every step kept), re-prefill the same prompts and replay the same fed tokens through the FULL-batch decode: the logits of the two paths must
        agree (bf16 noise: PCC ~ 1) and the greedy tokens mostly. Logs one line per step."""
        m, U = self.m, self.U
        if hasattr(m, "selftest_key_export"):
            logger.info(f"DSV4.1 {m.selftest_key_export()}")
        small = [u for u in self.bucket_users if u < U]
        if not small:
            return
        Ub = small[0]
        assert n_users_per_row <= Ub
        rows = VS.MESH_ROWS
        phys = [r * U + u for r in range(rows) for u in range(n_users_per_row)]
        g = torch.Generator().manual_seed(1234)
        chunk = self._interleave_chunk()
        prompts = {p: torch.randint(1000, 100000, (prompt_len + 7 * i,), generator=g) for i, p in enumerate(phys)}

        def prefill():
            items = [(p, prompts[p], 0, int(prompts[p].numel())) for p in phys]
            res = m.prefill_interleaved(items, chunk, s_pad_max=self.s_pad_cur, want_logits=False)
            return {p: int(res[p][0]) for p in phys}

        def pcc(a, b):
            a, b = a.float().flatten(), b.float().flatten()
            a, b = a - a.mean(), b - b.mean()
            return float((a @ b) / (a.norm() * b.norm() + 1e-12))

        fill = m.decode_filler()

        def run(Ubx, tokens_in=None):
            """re-prefill the users, then ``steps`` decode steps at Ubx users per row (Ubx = U: the full model); teacher-forced with ``tokens_in`` (list of {p: token fed at step k}) or free-running
            greedy (returns the fed tokens). -> (fed, logits [{p: [vocab]}], greedy tokens [{p: int}])"""
            for p in phys:
                m.release_user(p)
            fp = prefill()
            fed = tokens_in if tokens_in is not None else [fp]
            logs, toks = [], []
            if Ubx < U:
                bph = torch.tensor([(i // Ubx) * U + i % Ubx for i in range(rows * Ubx)], dtype=torch.long)
                rof = {int(q): i for i, q in enumerate(bph.tolist())}
            for k in range(steps):
                if Ubx < U:
                    tok = fill[bph].clone()
                    pos = torch.zeros(rows * Ubx, dtype=torch.long)
                    for p in phys:
                        tok[rof[p]], pos[rof[p]] = fed[k][p], int(prompts[p].numel()) + k
                    out = m.decode_forward_bucket(Ubx, tok, pos, bph)
                    lg = m.read_logits_bucket(Ubx).float()
                    logs.append({p: lg[rof[p]].clone() for p in phys})
                    toks.append({p: int(out[rof[p]]) for p in phys})
                else:
                    tok = fill.clone()
                    pos = torch.zeros(self.B, dtype=torch.long)
                    for p in phys:
                        tok[p], pos[p] = fed[k][p], int(prompts[p].numel()) + k
                    out = m.decode_forward(tok, pos, enable_trace=True, reload_inputs=True)
                    lg = m.read_logits().float()
                    logs.append({p: lg[p].clone() for p in phys})
                    toks.append({p: int(out[p]) for p in phys})
                if tokens_in is None:
                    fed.append(toks[-1])
            return fed, logs, toks

        paths = (
            [Ub] + [u for u in small if u != Ub and u >= n_users_per_row] + [U, Ub, U]
        )  # smallest bucket, the other buckets, the full model, then repeats (determinism controls)
        fed, base_logs, base_toks = run(paths[0])
        worst0 = 1.0
        for idx, Ubx in enumerate(paths[1:], start=1):
            _, lg2, tk2 = run(Ubx, tokens_in=fed)
            per_step = [min(pcc(lg2[k][p], base_logs[k][p]) for p in phys) for k in range(steps)]
            mean = sum(pcc(lg2[k][p], base_logs[k][p]) for k in range(steps) for p in phys) / (steps * len(phys))
            agree = sum(tk2[k][p] == base_toks[k][p] for k in range(steps) for p in phys)
            if idx < len(paths) - 2:
                worst0 = min(worst0, min(per_step))
            logger.info(
                f"DSV4.1 bucket self-test: path {idx} (B'={rows * Ubx}{' = full' if Ubx == U else ''}) vs path 0 (B'={rows * paths[0]}): PCC per step min {[round(x, 4) for x in per_step]}, mean {mean:.5f}, greedy equal {agree}/{steps * len(phys)}"
            )
        for p in phys:
            m.release_user(p)
            self.book.clear(p)
        logger.info(
            f"DSV4.1 bucket self-test done ({len(phys)} users, buckets B' {[rows * u for u in paths]}); the repeats of a path (last two entries) show the run-to-run noise"
        )

    # ---- speculative decoding: configuration ----------------------------------------------------------------------------------------------
    @staticmethod
    def adaptive_ks(spec_k, batch):
        """Candidate verification lengths of the adaptive speculative decode (tt/spec_adapt.py), [] = the fixed-k runner of today. ``DSV41_VLLM_SPEC_ADAPT``: unset = on for ``num_speculative_tokens`` >= 5 at
        batch 4 (one drafter chunk), 1 = on, 0 = off (exactly the fixed-k path). ``DSV41_VLLM_SPEC_KS`` (default 3,5): the candidates below the plugin's draft length, which always is one of them.
        """
        env = os.environ.get("DSV41_VLLM_SPEC_ADAPT")
        on = (spec_k >= 5 and int(batch) == 4) if env in (None, "") else env == "1"
        if not on or spec_k < 2:
            return []
        ks = {int(x) for x in os.environ.get("DSV41_VLLM_SPEC_KS", "3,5").split(",") if x.strip()}
        ks = sorted({k for k in ks if 0 < k < spec_k} | {spec_k})
        return ks if len(ks) > 1 else []

    def _spec_runners(self):
        """every SpecRunner of the launch (the adaptive set, or the one fixed-k runner)."""
        return self.spec.all_runners() if self.spec_adapt is not None else [self.spec]

    def _bucket_runners(self):
        """every runner of the decode buckets: the legacy one-runner buckets and the load-based adaptive sets."""
        return list(self.spec_buckets.values()) + [
            r for Ub in sorted(self.spec_bucket_sets) for r in self.spec_bucket_sets[Ub].values()
        ]

    def _load_bucket(self):
        """users per mesh row of the trace the next round runs in (None = the full trace): the smallest load-based bucket that covers the live users."""
        if not self.spec_bucket_sets:
            return None
        sw = os.environ.get("DSV41_LOAD_TRACES_FILE")
        if (
            sw
        ):  # live switch (A/B of the two modes inside one boot): a file holding 0 forces the full trace, anything else / a missing file = the load-based pick
            try:
                with open(sw) as f_:
                    if f_.read().strip() == "0":
                        return None
            except OSError:
                pass
        need = VS.pick_bucket(self.slots.users_needed(self.U), sorted(self.spec_bucket_sets) + [self.U])
        return need if need < self.U else None

    @staticmethod
    def configured_spec_k():
        """Draft length of the server's ``speculative_config`` (0 = plain decode). The loader hands ``initialize_vllm_model`` no vLLM config (``get_current_vllm_config`` is the default one in the
        engine process), so the server's own command line is read (sys.argv survives the engine-core spawn); DSV41_VLLM_SPEC_K is an explicit override for scripts / tests.
        """
        env = os.environ.get("DSV41_VLLM_SPEC_K")
        if env:
            return int(env)
        import json

        argv = sys.argv
        for i, a in enumerate(argv):
            flag, eq, val = a.partition("=")
            if flag.replace("_", "-") != "--speculative-config":
                continue
            if not eq:
                val = argv[i + 1] if i + 1 < len(argv) else "{}"
            try:
                cfg = json.loads(val)
            except ValueError:
                return 0
            if cfg.get("method") == "custom_class":
                return int(cfg.get("num_speculative_tokens", 0))
        return 0

    @classmethod
    def spec_plan(cls, vllm_config, max_num_seqs, requested_k):
        """Plugin admission of ``speculative_config`` (docs/SPEC_DECODE_CONTRACT.md section 2). One verify round runs T = U (1 + k) token rows per mesh row (U = users per mesh row = ceil(B / 4)),
        and the mHC / router kernels support at most 32: U = 8 (B = 32) -> k <= 3, U <= 4 -> k <= 5 (the drafter proposes 5 tokens). B >= 64 is refused (the demo's default is plain there too). The
        spec runners' DRAM cost bounds the context (tt/spec_policy.SPEC_MAX_CTX). A build with a longer max_model_len than the measured cap is refused, serve it plain.
        """
        from vllm_tt_plugin.spec_decode import SpecPlan, SpecReject

        from models.demos.blackhole.deepseek_v41_flash.tt import spec_policy

        B = VS.padded_batch(int(max_num_seqs))
        U = B // VS.MESH_ROWS
        ks = tuple(k for k in range(1, 6) if U * (1 + k) <= 32)
        if not ks:
            return SpecReject(
                f"batch {B} (U={U} users per mesh row): a verify round needs U*(1+k) <= 32 token rows per mesh row; use max_num_seqs <= 32 for speculative decoding",
                (),
            )
        ctx = getattr(getattr(vllm_config, "model_config", None), "max_model_len", None)
        lim = spec_policy.spec_max_ctx(U)  # DSV41_SPEC_MAX_CTX, when set, is the final word (no second switch needed)
        if ctx is not None and int(ctx) > lim and os.environ.get("DSV41_VLLM_SPEC_GUARD", "1") != "0":
            return SpecReject(
                f"max_model_len {ctx} exceeds the context the spec runners fit in DRAM at B={B} ({lim}). beyond that serve with plain decode (no speculative_config)",
                ks,
            )
        if int(requested_k) < 1:
            return SpecReject("num_speculative_tokens must be >= 1", ks)
        return SpecPlan(
            effective_k=min(int(requested_k), max(ks)),
            lanes_per_request=1,
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=("argmax_ids",),
            drafter_state="internal",
            supports_narrow_decode=True,
        )

    # Longest context the model is built for per padded batch size (the KV pool + index-key slabs + prefill tables must fit DRAM). Measured (40 layers, fp8 pool): B=128 at 65536 runs out of DRAM while building
    # the prefill-sparse tables (PrefillKV, 2.2 GB request with 145 MB/bank free); the longest validated B=128 context is 33280 (the default tt-inference-server sweep needs 32768 + 128).
    # DSV41_VLLM_MAX_CTX overrides (a larger value is at the caller's risk). Prompts longer than the bound fail loudly in prefill_forward.
    MAX_CTX_BY_BATCH = {128: 33280}

    @classmethod
    def bounded_max_seq_len(cls, max_seq_len, padded_batch):
        env = os.environ.get("DSV41_VLLM_MAX_CTX")
        cap = int(env) if env else min((v for k, v in cls.MAX_CTX_BY_BATCH.items() if padded_batch >= k), default=None)
        if cap is not None and int(max_seq_len) > cap:
            logger.warning(
                f"DSV4.1 vLLM: max_model_len {max_seq_len} > {cap} (the longest context validated for batch {padded_batch}); the model is built for {cap} and longer prompts are rejected"
            )
            return cap
        return int(max_seq_len)

    def __init__(self, generator, max_num_seqs, max_seq_len, *, vllm_config=None):
        self.generator = generator  # tt/generator.Generator (auto_chunk); the model is generator.m
        self.m = generator.m
        self.max_num_seqs, self.max_seq_len = int(max_num_seqs), int(max_seq_len)
        self.B = int(self.m.B)
        self.slots = VS.SlotTable(self.max_num_seqs, self.B)
        self.book = VS.TokenBook(self.B, self.max_seq_len + 1024)
        self.interleave = _interleave_on()
        if _apc_on() and hasattr(self.m, "enable_apc"):
            apc = self.m.enable_apc(
                int(float(os.environ.get("DSV41_APC_GB", "50")) * 2**30), os.environ.get("DSV41_APC_POLICY", "pow2")
            )
            if apc is not None:  # (None: the model refused, e.g. read mode with an fp8 pool)
                logger.info(
                    f"DSV4.1 prefix caching ON: snapshot policy {apc.policy}, host budget {apc.store.budget / 2**30:.1f} GiB"
                )
        if PD.enabled():  # pone: the composed P-only flags (tt/pone_wire.py) before the APC and the P backend read them
            from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as _pw

            _pw.compose_env(log=logger.info)
        self.paged = None
        if _apc_paged_on() and hasattr(self.m, "enable_apc_paged"):
            self.paged = self.m.enable_apc_paged(free_fn=self._free_users_of_row)
            if self.paged is not None:
                try:
                    from vllm_tt_plugin import prefix_hooks as _ph

                    _ph.set_prefix_hook(self.paged.hook)
                    logger.info(
                        "DSV4.1 paged prefix cache ON: the scheduler asks the model's block index (prefix_cache_hit_policy=model)"
                    )
                except ImportError:
                    logger.warning(
                        "DSV4.1 paged prefix cache: the plugin has no prefix_hooks module: no hits (commits only)"
                    )
        self.inprog = VS.PrefillTracker()  # users prefilled in chunks and not decoding yet (interleave mode)
        self.pp = PD.build(self)  # pone (DSV41_PONE=1): the P-only prefill driver, else None
        if AS.Q is not None:
            AS.Q.log = logger.info
            logger.info(
                f"DSV4.1 admit shadow on: prehash={AS.prehash_on()} prebind={AS.shadow_prebind_on()} budget cap {AS.Q.cap} ms guard {AS.Q.guard} ms "
                f"prebind in budget={AS.Q.must_in_budget}"
            )
        # DSV41_PREFILL_ROW_AWARE=1 (default off; only effective with few prefill slots per mesh row, DSV41_PREFILL_UP < users per row): place a new prompt only into a mesh row without an
        # in-progress prompt, bind the continuations of a call before claiming users for its new prompts (the plugin shifts state slots when the first finisher starts decoding), and tell the
        # plugin how many prompts the rows can still hold (``prefill_row_capacity``). Off = the shipped placement, unchanged.
        self.row_aware = os.environ.get("DSV41_PREFILL_ROW_AWARE", "0") == "1"
        # DSV41_PIECE_LAG=1 (default off): a prefill piece that does not end its prompt is cut back to a chunk boundary (and before an image span); vLLM's next piece (it believes the piece
        # reached its own end) resumes at the model's carried end instead of recomputing the whole prompt from position 0 (IMAGE_CUT_NOTES.md)
        self.piece_lag = os.environ.get("DSV41_PIECE_LAG", "0") == "1"
        # DSV41_PROTECT_PARTIAL=1 (default off, live DSV41_PROTECT_PARTIAL_FILE; tt/prefill_waves.protect_partial_on): partly prefilled prompts keep their carried state (T24, see _full_rows, _free_users_of_row,
        # _lag_start, the hit extension in _prefill_interleaved and prefill_waves.slot_alloc(cheapest=True))
        self.protect = protect_partial_on()
        self.protect_stats = {
            "extended_hits": 0,
            "ahead_resumes": 0,
            "record_resumes": 0,
            "record_resume_tokens": 0,
            "record_misses": 0,
        }
        self.resume_record = resume_record_on()
        self.sliver = sliver_extend_on()
        self.final_seen = False  # the plugin sent prefill_final flags at least once
        self.pf_done = (
            set()
        )  # users whose last prefill piece ended their prompt (decoding / about to decode): their prefill slot holds nothing to protect
        self.row_stats = {"placed": 0, "conflicts": 0}
        self.s_pad_cur = 0
        self.s_pad_policy = os.environ.get("DSV41_VLLM_S_PAD", "bucket")
        self.kv_cache = None
        self.spec = getattr(
            generator, "spec", None
        )  # fixed-k SpecRunner / AdaptiveVerify (speculative_config) or None (plain decode)
        self.spec_adapt = None
        self.lazy_draft = (
            os.environ.get("DSV41_LAZY_DRAFT", "0") == "1"
        )  # (needs DSV41_SPLIT_TAIL=1: without a pending split tail every proposal is eager)
        self.spec_k = self.spec.k if self.spec is not None else 0
        self.spec_bucket_calls = {}
        self.spec_buckets = dict(
            getattr(generator, "spec_buckets", {}) or {}
        )  # {users per mesh row: SpecRunner of that bucket}
        # load-based decode traces (DSV41_LOAD_TRACES=1): {users per mesh row Ub: {k: SpecRunner}} next to the full adaptive set
        self.spec_bucket_sets = dict(getattr(generator, "spec_bucket_sets", {}) or {})
        if self.spec is not None:
            self.spec_drafts = torch.zeros(
                self.B, self.spec.k, dtype=torch.int32
            )  # next proposal per physical slot (the last round / the seeding)
            self.spec_adapt = (
                self.spec if hasattr(self.spec, "runner_for") else None
            )  # adaptive verification length (tt/spec_adapt.py)
            self.spec_conf = torch.zeros(
                self.B, self.spec.k
            )  # the draft head's acceptance probability of each of those drafts (adaptive choice)
            self.choose_hist = {}
            self.spec_last = torch.full((self.B,), -1, dtype=torch.long)  # the committed token those drafts continue
            self.spec_has = torch.zeros(self.B, dtype=torch.bool)
            # speculation applies to requests with ISL <= DSV41_VLLM_SPEC_ISL_MAX: longer requests of the same server run plain (draftless rounds / ordinary decode steps). Default: no limit below the
            # context of the build (the server only starts speculating when max_model_len fits the spec runners; it used to be 32768, so every deeper prompt decoded plain: 66-74 ms per token at
            # 32k-250k and 98 ms at 1M, while speculating takes ~31 ms at 32k-250k)
            self.spec_ok = torch.ones(self.B, dtype=torch.bool)
            self.spec_isl_max = int(os.environ.get("DSV41_VLLM_SPEC_ISL_MAX", str(1 << 30)))
            self.spec_stats = {"rounds": 0, "accepted": 0, "rows": 0}
        self.sample_stats = {"rows": 0}
        # the plugin reads this once at runner init: True = every verify runner of the launch holds the persistent grammar mask buffer + masked sampler trace (else M0 behaviour)
        self.verify_grammar_enabled = bool(
            self.spec is not None
            and _struct_mask_on()
            and all(
                getattr(r, "mask_on", False)
                for r in (self.spec.all_runners() if hasattr(self.spec, "all_runners") else [self.spec])
                + list(self.spec_buckets.values())
                + [r_ for rs_ in self.spec_bucket_sets.values() for r_ in rs_.values()]
            )
        )
        # M2: per-position masks (a restricted row may carry drafts; column j = the grammar state after j drafts): the plugin reads this next to ``verify_grammar_enabled``
        self.verify_grammar_positions = bool(
            self.verify_grammar_enabled and os.environ.get("DSV41_STRUCTURED_M2", "0") == "1"
        )
        self.verify_grammar_draft_masks = bool(self.verify_grammar_enabled and SO.specso_on())
        self.vision = self.vbook = None  # image input (init_vision, DSV41_VISION=1)
        self.gens = {}  # seeded per-request generators by model user
        self.rng = torch.Generator().manual_seed(int(os.environ.get("DSV41_VLLM_SAMPLE_SEED", "9472")))
        self.timing = {}
        self._warm = False
        self._calls = {"prefill": 0, "decode": 0}
        # decode buckets (VLLM_BUCKETS_NOTES.md): a step runs at the smallest supported batch 4 x U' (users u < U' of every mesh row) that covers the live requests
        self.U = int(getattr(self.m, "U", self.B // VS.MESH_ROWS))
        self.bucketing = (
            os.environ.get("DSV41_VLLM_BUCKETING", "1") == "1"
            and self.interleave
            and self.spec is None
            and hasattr(self.m, "warm_serving")
        )
        self.bucket_users = (
            VS.decode_buckets(self.U, spec=os.environ.get("DSV41_VLLM_BUCKETS")) if self.bucketing else [self.U]
        )
        self.bucket_calls = {}
        # compaction (DSV41_VLLM_COMPACT=1, default off): a straggler at a high in-row index pins a big bucket after the other requests finished; once the live set would fit a smaller
        # bucket for COMPACT_STEPS consecutive decode steps its context is re-prefilled into a free low user (cost: one prefill of the context, the request's state is then the prefill's)
        self.compact = os.environ.get("DSV41_VLLM_COMPACT", "0") == "1" and self.bucketing
        self.compact_steps = int(os.environ.get("DSV41_VLLM_COMPACT_STEPS", "32"))
        self.compact_ctx = int(os.environ.get("DSV41_VLLM_COMPACT_CTX", "4096"))
        self._compact_wait = 0
        self.compact_moves = 0

    def _free_users_of_row(self, row):
        """model users of mesh row ``row`` that no request occupies (scheduler thread, via the paged index: a user it reserves for a hit)"""
        U = self.U
        for _ in range(3):
            try:
                live = set(self.slots.live)
                break
            except RuntimeError:  # (the model thread changed the set while it was copied)
                continue
        else:
            return []
        free = [p for p in range(row * U, (row + 1) * U) if p not in live]
        if not self.protect_on_sched():
            return free
        return self._protect_free(free, row)

    def protect_on_sched(self):
        """DSV41_PROTECT_PARTIAL as seen by the scheduler thread (the live switch file is read here too)"""
        self.protect = protect_partial_on()
        return getattr(self, "protect", False)

    def _in_progress_users(self):
        """users whose prompt is in progress with an INTACT carried state (their prefill slot holds it): the model's ``pf_resume`` equals the recorded end and the last piece did not end the prompt"""
        resume = self.m.__dict__.get("pf_resume", {})
        out = set()
        for _ in range(3):
            try:
                for p, (end, _t) in tuple(self.inprog.users.items()):
                    if p not in self.pf_done and resume.get(p) == end:
                        out.add(p)
                return out
            except RuntimeError:
                out.clear()
        return out

    def _full_rows(self, extra=()):
        """mesh rows whose ``Up`` prefill slots all hold a prompt in progress (``extra``: users that will hold one in the current call): a NEW prompt (or a hit) placed there evicts one of them"""
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        if not (U and Up and Up < U):
            return set()
        cnt = {}
        for p in self._in_progress_users() | set(extra):
            cnt[p // U] = cnt.get(p // U, 0) + 1
        return {r for r, c in cnt.items() if c >= Up}

    def _protect_free(self, free, row):
        """free users of ``row`` that may take a NEW prompt without evicting a prompt in progress: none when the row's prefill slots are all taken (the scheduler's home-row hold / busy-row loss then
        applies to a prefix hit on that row); users already reserved for a hit take a slot each"""
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        if not (U and Up and Up < U) or self.paged is None:
            return free
        taken = len({p for p in self._in_progress_users() if p // U == row})
        reserved = [p for p in self.paged.idx.reserved_all() if p // U == row]
        left = Up - taken - len([p for p in reserved if p not in self._in_progress_users()])
        res_free = [p for p in free if p in reserved]
        return res_free + [p for p in free if p not in reserved][: max(left, 0)]

    def init_vision(self, hf_config):
        """Image input (DSV41_VISION=1): the device vision tower on the model's mesh / CCL (built BEFORE the warm-up captures any trace: its weights are persistent tensors) and the per-request
        image state. ``DSV41Vision.warmup`` compiles the tower's programs for every padded image length."""
        from models.demos.blackhole.deepseek_v41_flash.tt.vision import DSV41Vision
        from models.demos.blackhole.deepseek_v41_flash.tt.vision_args import vision_args_of
        from models.demos.blackhole.deepseek_v41_flash.tt.vision_state import VisionBook

        if not self.interleave:
            raise ValueError("image input needs the interleaved prefill (DSV41_VLLM_INTERLEAVE=1, the default)")
        va = vision_args_of(hf_config)
        if getattr(self.m, "apc", None) is not None:
            self.m.apc.image_token_id = (
                va.image_token_id
            )  # prompts with image placeholder tokens never use / feed the prefix cache (the key would have to cover the pixels)
        if self.paged is not None:
            self.paged.image_token_id = (
                va.image_token_id
            )  # image prompts never take part in the paged cache (host snapshot path)
        t0 = time.perf_counter()
        # The tower uses the MODEL's CCL manager. A second ``CCLManager`` created now (after the model's persistent L1 buffers) puts its global semaphores in the middle of L1 (1.51 MB; the
        # model's sit right under the L1_SMALL region at 1.556 MB) where they get overwritten: its all-reduces return corrupted data (the replicas of a mesh row differ, errors up to 14), so the
        # tower's rows varied from run to run and the same image gave different answers. Verified: with the model's manager the replicas agree and the tower is bit-identical run to run.
        self.vision = DSV41Vision(self.m.md, self.m.mc, self.m.ccl, args=va, log=lambda m: logger.info(m))
        self.vbook = VisionBook(self.vision, va.image_token_id)
        self.vision.warmup()  # every program of the tower, so that no request pays a compile
        logger.info(f"DSV4.1 vLLM: image input ON (vision tower built + warmed in {time.perf_counter() - t0:.1f} s)")

    # vLLM inspects this protocol (``is_text_generation_model``: __init__(vllm_config), embed_input_ids, forward(input_ids, positions), compute_logits) to resolve
    # ``--runner generate`` while building the ModelConfig, BEFORE the TT plugin loads the model; the architecture is the TT-only ``TTDeepseekV41ForCausalLM`` (no upstream
    # class), so without these stubs ModelConfig fails with "This model does not support `--runner generate`". Execution is through prefill_forward / decode_forward.
    def embed_input_ids(self, input_ids):
        raise NotImplementedError("Use the TT plugin prefill_forward/decode_forward interface")

    def forward(self, input_ids, positions):
        raise NotImplementedError("Use the TT plugin prefill_forward/decode_forward interface")

    def compute_logits(self, hidden_states):
        raise NotImplementedError("The DSV4.1 generator owns the LM head and the (greedy) sampling")

    @classmethod
    def get_max_tokens_all_users(
        cls, model_name="", num_devices=1, tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **kwargs
    ):
        """Token capacity of the model pool: every user may reach max_model_len (the pool is built for exactly that, ``tt.common.default_page_params``). The plugin adds one
        block per user on top. DSV41_VLLM_MAX_TOKENS_ALL_USERS lowers it for admission tests (the model pool is NOT shrunk).
        """
        env = os.environ.get("DSV41_VLLM_MAX_TOKENS_ALL_USERS")
        if env:
            return int(env)
        return int(max_model_len or 65536) * int(max_num_seqs or 1)

    # ---- KV cache ----------------------------------------------------------------------------------------------------------------------------
    def allocate_kv_cache(self, kv_cache_shape, dtype, num_layers):
        """vLLM asks for [num_blocks, kv_heads, 128, head] per layer. The pool is already allocated by the model (``PagedKVPool``, 128-token pages): hand back inert
        placeholders and keep the shape for validation. The blocks are not addressed (module docstring)."""
        num_blocks, heads, block, head = kv_cache_shape
        if block != VS.PAGE_TOKENS:
            raise ValueError(
                f"the DSV4.1 paged pool uses {VS.PAGE_TOKENS}-token pages; vLLM block_size is {block} (set block_size=128)"
            )
        need = -(-(self.max_seq_len * self.max_num_seqs) // VS.PAGE_TOKENS)
        if num_blocks < min(need, -(-self.max_seq_len // VS.PAGE_TOKENS)):
            raise ValueError(f"vLLM allocated only {num_blocks} blocks, fewer than one request of max_model_len needs")
        logger.info(
            f"DSV4.1 vLLM: kv_cache_shape {tuple(kv_cache_shape)} x {num_layers} layers is accounting only; the model pool "
            f"({self.m.num_pages} pages/mesh row, {self.m.pool.dtype}) was built at load time"
        )
        self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in range(num_layers)]
        return self.kv_cache

    # ---- prefill -----------------------------------------------------------------------------------------------------------------------------
    def _chunk(self, max_len):
        return self.generator.prefill_chunk or self.generator.auto_chunk(max_len)

    def prefill_forward(
        self,
        tokens,
        page_table=None,
        kv_cache=None,
        prompt_lens=None,
        empty_slots=None,
        enable_trace=True,
        sampling_params=None,
        start_pos=None,
        **kwargs,
    ):
        """Prefill N new requests. tokens [N, L] right padded, prompt_lens [N], empty_slots [N] (logical slots; default: the lowest free ones).
        (DSV41_HOSTOPT_WARM: the pinned round thread and its idle spinner are released for the duration of a prefill call; the next round re-arms them)
        Returns the first generated tokens [N] (int32, greedy on device) when ``sampling_params`` is given, else fp32 logits [N, 1, vocab] for host sampling.
        """
        if AS.TL:
            AS.tl_mark("pf_enter")
        if AS.ON:
            AS.flush_must(
                self._admit_sync
            )  # (a pre-bind queued at the step before binds ahead of this step's pieces, as it would have before that step's forward)
        hostopt.PF.bump()
        self._resolve_tail()
        if host1.GC.active:
            host1.GC.set_phase("other")
            host1.GC.guard()
        if hostopt.ACTIVE["WARM"]:
            hostopt.warm_stop()
        if kwargs.get("page_tables_per_layer") is not None:
            raise ValueError("hybrid per-layer page tables are not used by DeepSeek-V4.1-Flash")
        N = int(tokens.shape[0])
        lens = (
            [int(x) for x in (prompt_lens.tolist() if hasattr(prompt_lens, "tolist") else prompt_lens)]
            if prompt_lens is not None
            else [int(tokens.shape[1])] * N
        )
        device_sampling = sampling_params is not None
        if device_sampling:
            if VS.wants_logprobs(sampling_params):
                raise ValueError(
                    "logprobs are not supported by the DSV4.1 adapter (no on-device logprobs); request without logprobs"
                )
            if not VS.sampling_wants_greedy(sampling_params) and (
                not self.interleave or getattr((self.spec or self.m), "samp", None) is None
            ):
                raise ValueError(
                    "temperature > 0 with device sampling needs the interleaved prefill and the in-trace sampler (DSV41_INTRACE_SAMPLE=1, the default); max_device_top_k=1 selects host sampling otherwise"
                )
        if max(lens) + 1 > self.max_seq_len:
            raise ValueError(f"prompt of {max(lens)} tokens does not fit max_model_len {self.max_seq_len}")
        mm = {
            k: kwargs.get(k)
            for k in (
                "pixel_values",
                "image_grid_thw",
                "mm_cache_salt",
                "mm_pin",
                "mm_placeholder_offsets",
                "mm_placeholder_lengths",
                "mm_identifiers",
            )
        }
        if self.pp is not None:  # pone (DSV41_PONE=1): every prefill piece runs on P (tt/pone_driver.py)
            return PD.prefill_forward(
                self,
                tokens,
                lens,
                empty_slots,
                start_pos,
                device_sampling,
                sampling_params,
                mm,
                kwargs.get("prefill_final"),
                kwargs.get("prefill_total"),
                kwargs.get("request_ids"),
            )
        if self.interleave:
            return self._prefill_interleaved(
                tokens,
                lens,
                empty_slots,
                start_pos,
                device_sampling,
                enable_trace,
                sampling_params,
                mm=mm,
                prefill_final=kwargs.get("prefill_final"),
                prefill_total=kwargs.get("prefill_total"),
                request_ids=kwargs.get("request_ids"),
            )
        if any(self._mm_row(mm, i)[0] is not None for i in range(N)):
            raise ValueError("image input needs the interleaved prefill (DSV41_VLLM_INTERLEAVE=1)")
        if start_pos is not None and any(
            int(x) != 0 for x in (start_pos.tolist() if hasattr(start_pos, "tolist") else start_pos)
        ):
            raise ValueError(
                "prefill with a start position (chunked prefill / prefix caching) needs DSV41_VLLM_INTERLEAVE=1"
            )
        if empty_slots is None:
            used = {self.slots.phys[s] for s in range(self.max_num_seqs) if self.slots.phys[s] in self.slots.live}
            free = [s for s in range(self.max_num_seqs) if self.slots.phys[s] not in used]
            if len(free) < N:
                raise RuntimeError(f"{N} prefills but only {len(free)} free slots")
            empty_slots = free[:N]
        empty_slots = [int(s) for s in empty_slots]
        t0 = time.perf_counter()
        if (
            self.spec_buckets or self.spec_bucket_sets
        ):  # lowest in-row index first: the live set stays inside the smallest verify bucket
            load, phys_new = {}, []
            for s_ in empty_slots:
                phys_new.append(self.slots.claim_packed(int(s_), load, self.U))
            load.clear()
        else:
            phys_new = self.slots.claim(empty_slots)
        live_other = sorted(self.slots.live - set(phys_new))
        live_other = [p for p in live_other if int(self.book.n[p]) > 0]
        # shared index-key slabs: re-prefill the live users too (module docstring). With speculative decoding ALWAYS: the drafter is seeded from a prefill hand-off state of every row
        refill = bool(live_other) and (self.m.use_indexer or self.spec is not None)
        ctx = {p: self.book.context(p) for p in live_other} if refill else None
        toks_B, lens_B, active_B, index_of = VS.build_prefill_batch(self.B, phys_new, tokens.reshape(N, -1), lens, ctx)
        S = int(lens_B.max())
        chunk = self._chunk(S)
        s_pad = VS.s_pad_bucket(S, chunk, self.s_pad_policy)
        want_logits = not device_sampling
        self.m.release_trace()  # decode trace: recaptured by the next decode step
        if self.spec is not None:
            self.spec.release()  # spec trace(s): a prefill replay (or its allocations) must not clobber it; re-captured by the seeding below
            for b_ in self._bucket_runners():
                b_.release()
        self._first_decode_after_prefill = True
        logger.info(
            f"DSV4.1 prefill: {N} new request(s) in slots {empty_slots} (users {phys_new}), lens max {S}, chunk {chunk}, S_pad {s_pad}, "
            f"{'re-prefill of ' + str(len(live_other)) + ' live users, ' if refill else ''}{'host sampling' if want_logits else 'device sampling'}"
        )
        first, logits = self.m.prefill_forward(
            toks_B,
            lens_B,
            chunk=chunk,
            max_new_tokens=0,
            want_logits=want_logits,
            enable_trace=bool(enable_trace),
            s_pad_max=s_pad,
            active=active_B,
        )
        for i, p in enumerate(phys_new):
            self.book.set_prompt(p, tokens[i, : lens[i]].reshape(-1))
        if self.spec is not None:
            self._spec_seed(toks_B, lens_B, active_B, first)
        rows = torch.tensor(phys_new, dtype=torch.long)
        self.timing["prefill"] = time.perf_counter() - t0
        self._calls["prefill"] += 1
        logger.info(f"DSV4.1 prefill done in {self.timing['prefill']:.2f} s (model: {self.m.timing})")
        if device_sampling:
            return first[rows].to(torch.int32).reshape(N)
        return logits[rows].float().reshape(N, 1, -1)

    def _resume_from_record(self, i, rid, row_tokens, total, st, p_old, mm=None, avoid=()):
        """DSV41_RESUME_FROM_RECORD: the carried prefill state of the continuation of request ``rid`` at ``st`` is gone (its slot was taken, a trace was re-captured). Instead of recomputing from position 0
        the block index is asked for the deepest record of the request's OWN prefix at or below ``st`` (its committed blocks + the halo record at that boundary are still resident unless evicted): the old
        user is given back and the request is planned / bound like a prefix hit (reservation -> ``prepare_hits`` -> restore). -> (user, hit tokens) or None (no record: recompute from 0).
        """
        paged = self.paged
        if paged is None or rid is None or total is None or st <= 0:
            return None
        if mm is not None and self._mm_row(mm, i)[0] is not None:  # (images: the key tokens would need the vision book)
            return None
        if p_old is not None:  # (its state is gone anyway: pages, index binding, tracker)
            if hasattr(self.m, "release_user"):
                self.m.release_user(p_old)
            self.inprog.drop(p_old)
            self.pf_done.discard(p_old)
            self.slots.live.discard(p_old)
        try:
            plan = paged.idx.plan_hit(rid, row_tokens, int(total), max_hit=int(st))
        except Exception:  # noqa: BLE001 - never worse than the recompute
            logger.exception("DSV4.1 resume from record: plan_hit failed")
            plan = None
        if p_old is not None:
            self.slots.live.add(p_old)  # (restored below unless the plan took another user)
        if plan is None or plan.hit_tokens <= 0 or plan.user < 0:
            self.protect_stats["record_misses"] += 1
            return None
        if plan.user in avoid or (plan.user in self.slots.live and plan.user != p_old):
            paged.idx.cancel(rid)
            self.protect_stats["record_misses"] += 1
            return None
        if p_old is not None and plan.user != p_old:
            self.slots.live.discard(p_old)
        self.protect_stats["record_resumes"] += 1
        self.protect_stats["record_resume_tokens"] += int(plan.hit_tokens)
        logger.info(
            f"DSV4.1 resume from record: request {rid} lost its carried state at {st}: resumes at {plan.hit_tokens} (record) on user {plan.user} instead of 0 ({st - plan.hit_tokens} tokens recomputed)"
        )
        return plan.user, int(plan.hit_tokens)

    def _lag_start(self, p, st, e=None):
        """start of the continuation piece of user ``p`` that vLLM reports at ``st``: ``st`` when the carried state is at ``st``, the model's carried end when the previous piece was cut back
        (piece lag: tokens [end, st) are computed now), else None (the carried state is gone: recompute from position 0).
        """
        r = self.m.__dict__.get("pf_resume", {}).get(p)
        if r == st:
            return st
        if self.piece_lag and p in self.inprog.users:
            end = self.inprog.users[p][0]
            if r == end < st == self.inprog.reported.get(p, end):
                return end
            if (
                getattr(self, "protect", False) or getattr(self, "sliver", False)
            ) and r == end > st == self.inprog.reported.get(p, end):
                self.protect_stats["ahead_resumes"] += 1
                return end  # (the model is one chunk ahead of vLLM's piece start: a prefix hit extended to a chunk; the piece may end before ``end``: skipped by the caller)
        return None

    def _busy_rows(self):
        """Mesh rows that hold the carried state of a prompt in progress (one prefill slot per row: another prompt prefilled in such a row evicts it). A user counts while its
        carried state is intact (the model's ``pf_resume`` equals its recorded end) and its last piece did not end its prompt.
        """
        U = self.U
        resume = self.m.__dict__.get("pf_resume", {})
        return {
            p // U for p, (end, _) in tuple(self.inprog.users.items()) if p not in self.pf_done and resume.get(p) == end
        }

    def prefill_row_capacity(self):
        """Prompts the mesh rows can still take into prefill right now: rows without an in-progress prompt that have a free user. None when the row-aware placement is off (the plugin's
        scheduler then keeps its static cap)."""
        if self.pp is not None:  # pone: P keeps no per-row prefill slot (spread mode; TODO(D1) row-local)
            return self.pp.capacity().rows_free
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        if not (self.row_aware and U and Up and Up < U):
            return None
        if (
            not self.final_seen
        ):  # (without the plugin's prefill_final flags a finished prompt cannot be told from one in progress: no limit rather than a wrong one)
            return None
        busy = self._busy_rows()
        free_rows = {p // U for p in range(self.B) if p not in self.slots.live}
        return len(free_rows - busy)

    def _place_row_aware(self, toks, starts, ends, empty_slots, request_ids=None, avoid=(), totals=None, mm=None):
        """Users of the rows of one prefill call (DSV41_PREFILL_ROW_AWARE=1, few prefill slots per mesh row): first every continuation finds its carried user and is bound to the state slot the
        plugin gave it (the plugin shifts the slots of the continuing prompts when a request leaves the prefill batch, so the logical slot of a NEW prompt can still map to the user of a
        continuation that comes later in the call); then each new prompt takes a free user of a mesh row without an in-progress prompt (fewest live users first, so that the decoders spread
        over the rows too). A row with an in-progress prompt is the last resort (evicts it: counted in ``row_stats``). -> (items, phys) in call order.
        """
        N, U = len(ends), self.U
        resume = self.m.__dict__.get("pf_resume", {})
        eff, chosen = list(starts), [None] * N
        self.hit_rows_last = hit_rows = set()
        for i in range(N):
            st = starts[i]
            if st <= 0:
                continue
            rid_i = request_ids[i] if request_ids is not None and i < len(request_ids) else None
            if self.paged is not None and rid_i is not None:
                # a prefix hit of the paged cache (start > 0 of a NEW request): the scheduler reserved a free user on the row that holds the blocks; the request runs on THAT user and keeps its start
                # (the model restores the cached state and computes only [start, end)). Without this the start was reset to 0 below: a full recompute per hit.
                plan = self.paged.idx.reservation(rid_i)
                if (
                    plan is not None
                    and plan.hit_tokens == st
                    and plan.user not in self.slots.live
                    and plan.user not in chosen
                ):
                    chosen[i] = plan.user
                    self.slots.bind(empty_slots[i], plan.user)
                    self.slots.live.add(plan.user)
                    hit_rows.add(i)
                    continue
            p = self.inprog.find(
                st,
                toks[i, :st],
                exclude=[c for c in chosen if c is not None],
                lag=self.piece_lag,
                ahead=(getattr(self, "protect", False) or getattr(self, "sliver", False)),
            )
            r_ = None if p is None else self._lag_start(p, st)
            if p is not None:
                self.slots.bind(
                    empty_slots[i], p
                )  # (also when its carried state is gone: it recomputes in its own user, no second user is claimed)
                self.slots.live.add(p)
                chosen[i] = p
            if r_ is not None:
                eff[i] = r_
            else:
                rr = None
                if getattr(self, "resume_record", False):
                    rr = self._resume_from_record(
                        i,
                        rid_i,
                        toks[i],
                        None if totals is None or i >= len(totals) else totals[i],
                        st,
                        p,
                        mm,
                        avoid=list(avoid) + [c for c in chosen if c is not None and c != p],
                    )
                if rr is not None:
                    chosen[i] = rr[0]
                    self.slots.bind(empty_slots[i], rr[0])
                    self.slots.live.add(rr[0])
                    eff[i] = rr[1]
                    hit_rows.add(i)
                    continue
                (logger.info if getattr(self.m, "apc", None) is not None else logger.warning)(
                    f"DSV4.1 chunk continuation at {st} without carried state: recomputing from position 0"
                )
                eff[i] = 0
        busy = self._busy_rows() | {p // U for p in chosen if p is not None}
        for i in range(N):
            if chosen[i] is not None:
                continue
            p, clean = self.slots.claim_rowaware(
                empty_slots[i],
                busy,
                U,
                avoid,
                full_rows=(
                    self._full_rows([c for c in chosen if c is not None]) if getattr(self, "protect", False) else ()
                ),
            )
            self.row_stats["placed"] += 1
            if not clean:
                self.row_stats["conflicts"] += 1
                logger.warning(
                    f"DSV4.1 prefill placement: no mesh row without an in-progress prompt for the new prompt of slot {empty_slots[i]}: user {p} (row {p // U}) evicts the prompt there"
                )
            busy.add(p // U)
            chosen[i] = p
            self.pf_done.discard(p)
        items = [(chosen[i], toks[i], eff[i], ends[i]) for i in range(N)]
        return items, list(chosen)

    def _interleave_chunk(self):
        c = (
            int(os.environ.get("DSV41_VLLM_CHUNK", "0")) or self.generator.prefill_chunk or 512
        )  # (initialize_vllm_model rounds the model context up to it)
        if c % 128:
            raise ValueError(f"prefill chunk {c} must be a multiple of 128")
        return c

    def _gen_for(self, p):
        """torch generator of model user p: the request's own (seeded) one, else the server-wide one."""
        return self.gens.get(p, self.rng)

    @staticmethod
    def _mm_row(mm, i):
        """(patches [n, 588], grids [n_images, 3]) of the images of prefill row ``i`` from the plugin's multimodal kwargs (per row: a list with one tensor per image, or None; vLLM attaches
        empty placeholders to text requests), (None, None) without images."""
        pv, gr = (mm or {}).get("pixel_values"), (mm or {}).get("image_grid_thw")
        if not pv or i >= len(pv) or pv[i] is None or gr is None or gr[i] is None:
            return None, None
        pairs = [(a, b) for a, b in zip(pv[i], gr[i]) if a is not None and getattr(a, "numel", lambda: 0)() > 0]
        if not pairs:
            return None, None
        return torch.cat([a for a, _ in pairs]), torch.stack([torch.as_tensor(b).reshape(3) for _, b in pairs])

    @staticmethod
    def _mm_spans(mm, i):
        """[(offset, length, identifier)] of the image placeholders of prefill row ``i`` (plugin kwargs ``mm_placeholder_offsets`` / ``_lengths`` / ``mm_identifiers``); [] for a text request."""
        off, ln = (mm or {}).get("mm_placeholder_offsets"), (mm or {}).get("mm_placeholder_lengths")
        ids = (mm or {}).get("mm_identifiers")
        if not off or i >= len(off) or not off[i] or ln is None or i >= len(ln) or not ln[i]:
            return []
        idr = ids[i] if ids and i < len(ids) and ids[i] else [None] * len(off[i])
        return [(int(o), int(l), x) for o, l, x in zip(off[i], ln[i], idr) if o is not None and l is not None]

    @staticmethod
    def _mm_salt(mm, i):
        """the request's cache_salt of prefill row ``i`` (plugin kwarg ``mm_cache_salt``: one entry per item), or None."""
        v = (mm or {}).get("mm_cache_salt")
        if not v or i >= len(v) or not v[i]:
            return None
        return next((x for x in v[i] if x), None)

    @staticmethod
    def _mm_pin(mm, i):
        """the request's pin hint of prefill row ``i`` in seconds (plugin kwarg ``mm_pin``, DSV41_TIER=1: one entry per item), or None."""
        v = (mm or {}).get("mm_pin")
        if not v or i >= len(v) or not v[i]:
            return None
        return next((x for x in v[i] if x), None)

    def _prefill_interleaved(
        self,
        tokens,
        ends,
        empty_slots,
        start_pos,
        device_sampling,
        enable_trace,
        sampling_params=None,
        mm=None,
        prefill_final=None,
        prefill_total=None,
        request_ids=None,
    ):
        """Prefill of the new requests / prompt chunks while other requests keep decoding (``Model.prefill_interleaved``): tokens [N, >= max end] (every prompt from
        position 0), ``ends`` the end position of this chunk of every row (= the prompt length for a whole prompt), ``start_pos`` the start (0 for a new request).
        A row with start > 0 is a continuation chunk of a request that is prefilled over several steps; the first token returned for a chunk that is not the last one
        of its prompt is meaningless (the plugin discards it). Positions [start, end) are computed in windows of one chunk (a model-wide constant).
        """
        N = len(ends)
        self.protect = protect_partial_on()
        self.resume_record = resume_record_on()
        self.sliver = sliver_extend_on()
        _pf = os.environ.get(
            "DSV41_PIECE_LAG_FILE"
        )  # live switch (A/B in one boot): the file holds 0 or 1; absent file = the env default
        if _pf and os.path.exists(_pf):
            try:
                self.piece_lag = open(_pf).read().strip() == "1"
            except OSError:
                pass
        starts = (
            [int(x) for x in (start_pos.tolist() if hasattr(start_pos, "tolist") else start_pos)]
            if start_pos is not None
            else [0] * N
        )
        toks = tokens.reshape(N, -1)
        if empty_slots is None:
            used = {self.slots.phys[s] for s in range(self.max_num_seqs) if self.slots.phys[s] in self.slots.live}
            free = [s for s in range(self.max_num_seqs) if self.slots.phys[s] not in used]
            if len(free) < N:
                raise RuntimeError(f"{N} prefills but only {len(free)} free slots")
            empty_slots = free[:N]
        empty_slots = [int(s) for s in empty_slots]
        t0 = time.perf_counter()
        items, phys = [], []
        U, Up = getattr(self.m, "U", None), getattr(self.m, "Up", None)
        balanced = bool(U and Up and Up < U)  # few prefill slots per mesh row: spread concurrent prompts over the rows
        load = {}
        for p_ in self.inprog.users:
            load[p_ // U if U else 0] = load.get(p_ // U if U else 0, 0) + 1
        rowaware = self.row_aware and balanced
        hit_rows = (
            set()
        )  # rows that start on a user reserved for a prefix hit of the paged cache (NEW requests that begin at start > 0)
        avoid = (
            self.paged.idx.reserved_all() if self.paged is not None else ()
        )  # users reserved for hits of OTHER requests: a new prompt must not claim them
        if rowaware:
            for i in range(N):
                if not 0 <= starts[i] < ends[i]:
                    raise ValueError(f"chunk [{starts[i]}, {ends[i]}) of row {i} is empty or reversed")
            items, phys = self._place_row_aware(
                toks,
                starts,
                ends,
                empty_slots,
                request_ids,
                avoid,
                totals=prefill_total if prefill_total is not None and len(prefill_total) == N else None,
                mm=mm,
            )
            hit_rows |= self.hit_rows_last
        # DSV41_CONT_FIRST=1 (default off): continuations are bound before NEW prompts claim a user (the row-aware placement does this already). Without it a new prompt that comes first in the call
        # claims the user its logical slot maps to, which is the carried user of a continuation later in the call (the plugin shifts the state slots when the first finisher starts decoding):
        # that continuation then finds its user taken and recomputes from position 0, and so does every continuation after it (T25: Up = U = 4, 34-43 % of a c16 wave).
        cont_first = cont_first_on()
        order = sorted(range(N), key=lambda i: starts[i] <= 0) if cont_first and not rowaware else range(N)
        by_i = {}
        for i in order:
            if rowaware:
                break
            st, e, slot = starts[i], ends[i], empty_slots[i]
            if not 0 <= st < e:
                raise ValueError(f"chunk [{st}, {e}) of row {i} is empty or reversed")
            p = None
            rid_i = request_ids[i] if request_ids is not None and i < len(request_ids) else None
            if st > 0 and self.paged is not None and rid_i is not None:
                # a prefix hit of the paged cache: the scheduler reserved a free user on the row that holds the blocks; this request must run on THAT user
                plan = self.paged.idx.reservation(rid_i)
                if (
                    plan is not None
                    and plan.hit_tokens == st
                    and plan.user not in self.slots.live
                    and plan.user not in phys
                ):
                    p = plan.user
                    self.slots.bind(slot, p)
                    self.slots.live.add(p)
                    hit_rows.add(i)
            if st > 0 and p is None:
                p = self.inprog.find(
                    st,
                    toks[i, :st],
                    exclude=phys,
                    lag=self.piece_lag,
                    ahead=(getattr(self, "protect", False) or getattr(self, "sliver", False)),
                )  # (prompts with the same prefix have the same carried state: each continuation takes a distinct one)
                r_ = None if p is None else self._lag_start(p, st)
                p_old = p
                if p is not None and r_ is None:
                    p = None  # its carried prefill state was lost (re-captured trace / unmasked trace): recompute from position 0
                rr = None
                if p is None and getattr(self, "resume_record", False):
                    rr = self._resume_from_record(
                        i,
                        rid_i,
                        toks[i],
                        int(prefill_total[i]) if prefill_total is not None and len(prefill_total) == N else None,
                        st,
                        p_old,
                        mm,
                        avoid=list(avoid) + list(phys),
                    )
                if rr is not None:
                    p, st = rr
                    self.slots.bind(slot, p)
                    self.slots.live.add(p)
                    hit_rows.add(i)
                elif p is not None:
                    st = r_  # (the previous piece was cut back: resume at the model's carried end)
                    self.slots.bind(slot, p)
                    self.slots.live.add(p)
                else:
                    if (
                        os.environ.get("DSV41_STATE_DEBUG", "0") == "1"
                    ):  # (T25: why is the carried state gone? who took the user / what does the tracker say)
                        taken_ = [(j, q) for j, q in enumerate(phys)]
                        logger.info(
                            f"DSV4.1 state debug: row {i} (slot {slot}, start {st}) lost: find -> user {p_old}, pf_resume {self.m.__dict__.get('pf_resume', {}).get(p_old)}, "
                            f"tracker {None if p_old is None else self.inprog.users.get(p_old, (None,))[0]}, reported {self.inprog.reported.get(p_old)}, "
                            f"users claimed so far in this call {taken_}, call starts {list(starts)}, slot map phys[slot]={self.slots.phys[slot]}, live={sorted(self.slots.live)}"
                        )
                    # (with prefix caching vLLM reports hits of its own block cache for NEW requests: the model's snapshot store decides what is reused, see Model.prefill_interleaved)
                    (logger.info if getattr(self.m, "apc", None) is not None else logger.warning)(
                        f"DSV4.1 chunk continuation at {st} without carried state: recomputing from position 0"
                    )
                    st = 0
            if p is None:
                if cont_first:  # (a user of this call is never claimed by a second prompt)
                    avoid = list(avoid) + [q for q in phys if q not in avoid]
                fr_ = self._full_rows(phys) if getattr(self, "protect", False) else ()
                if (self.bucketing or (hasattr(self.m, "slot_buckets_active") and self.m.slot_buckets_active())) and U:
                    p = self.slots.claim_packed(
                        slot, load, U, avoid, full_rows=fr_
                    )  # lowest in-row index: the live set stays inside the smallest decode bucket (and, DSV41_PREFILL_SLOT_BUCKETS, the prefilling users inside the smallest slot bucket)
                else:
                    p = (
                        self.slots.claim_balanced(slot, load, U, avoid, full_rows=fr_)
                        if balanced
                        else self.slots.claim([slot], avoid)[0]
                    )
            by_i[i] = (p, toks[i], st, e)
            phys.append(p)
        if by_i:
            items = [by_i[i] for i in range(N)]
            phys = [it[0] for it in items]
        if len(set(phys)) != N:
            raise ValueError(f"duplicate prefill slots {empty_slots}")
        # a piece must not END INSIDE an image span (the vision splice needs whole images): vLLM rolls a piece back before an image only while the image's encoder output is not cached, a repeat of an
        # image request gets pieces cut by the budget / first-step cap anywhere. Such a piece is shortened to the chunk boundary below the span (nothing to compute when that is not past its start); the
        # request's next piece then finds no carried state and recomputes from position 0 (vision_state.cut_end).
        ends = [int(e) for e in ends]
        rep_ends = list(ends)  # the ends vLLM reported (its next piece of a request starts there)
        skipped = set()
        if self.piece_lag and prefill_final is not None and len(prefill_final) == N:
            # a piece that does not end its prompt must end on a chunk boundary: the model resumes only from one (an unaligned end would make the next piece recompute from position 0). The rest
            # of the piece is computed with the next piece (the tracker keeps vLLM's end as ``reported``).
            C_ = self._interleave_chunk()
            for i, (p, t, st, e) in enumerate(items):
                a_ = e // C_ * C_
                if prefill_final[i]:
                    continue
                if (
                    getattr(self, "protect", False) or getattr(self, "sliver", False)
                ) and e <= st:  # (the model is already ahead of this piece: the one-chunk extension of a prefix hit below)
                    skipped.add(i)
                    continue
                if a_ >= e:
                    continue
                tot_i = int(prefill_total[i]) if prefill_total is not None and len(prefill_total) == N else None
                if (
                    (getattr(self, "sliver", False) or (getattr(self, "protect", False) and i in hit_rows))
                    and a_ <= st
                    and st % C_ == 0
                    and tot_i is not None
                    and st + C_ < tot_i
                    and toks.shape[1] >= st + C_
                ):
                    # a prefix hit whose first piece is shorter than a chunk (the step budget ran out): skipping it would lose the hit (nothing registered, the next piece finds no carried state and recomputes
                    # the whole prompt from 0). The hit is restored and ONE chunk computed; the model then runs one chunk ahead of vLLM's piece start (``PrefillTracker.find(ahead)``).
                    items[i], ends[i] = (p, t, st, st + C_), st + C_
                    self.protect_stats["extended_hits"] += 1
                    logger.info(
                        f"DSV4.1 prefill (interleave): prefix hit piece [{st}, {e}) of user {p} is shorter than a chunk: restore + one chunk computed ([{st}, {st + C_})), vLLM continues at {e}"
                    )
                    continue
                if a_ <= st:
                    skipped.add(i)
                    logger.info(
                        f"DSV4.1 prefill (interleave): piece [{st}, {e}) of user {p} ends inside a chunk: nothing to compute before {a_}, continued with the next piece"
                    )
                else:
                    items[i], ends[i] = (p, t, st, a_), a_
        mm_sp = (
            {}
        )  # user -> the plugin's image placeholder spans [(offset, length, identifier)] of ALL images of the request (also the ones whose pixels vLLM stripped: inside its prefix hit)
        if PC_literal():
            for i, (p, _, st, e) in enumerate(items):
                mm_sp[p] = self._mm_spans(mm, i)
                if getattr(self.m, "apc", None) is not None:
                    self.m.apc.set_mm(p, mm_sp[p])  # ([] = a text-only request, see PrefixCache.set_mm)
                if self.paged is not None:
                    self.m.apc_paged.set_info(
                        p,
                        mm_sp[p],
                        self._mm_salt(mm, i),
                        request_ids[i] if request_ids is not None and i < len(request_ids) else None,
                    )
        if (
            self.paged is not None and getattr(self.m.apc_paged, "tier", None) is not None
        ):  # DSV41_TIER=1: the request's pin hint (seconds) reaches the model's index
            for i in range(len(items)):
                pin = self._mm_pin(mm, i)
                if pin and request_ids is not None and i < len(request_ids):
                    self.m.apc_paged.set_pin(request_ids[i], pin)
        if self.vbook is not None:
            for i, (p, t, st, e) in enumerate(items):
                if i in skipped:
                    continue
                pv_, gr_ = self._mm_row(mm, i)
                if pv_ is None:
                    continue
                if mm_sp.get(p):  # spans from vLLM: no token search (a literal in the text is not an image)
                    cut = IK.cut_end_spans(mm_sp[p], e, align=self._interleave_chunk())
                else:
                    cut = self.vbook.cut_end(toks[i], e, gr_, align=self._interleave_chunk())
                if cut < e:
                    logger.warning(
                        f"DSV4.1 prefill (interleave): piece [{st}, {e}) of user {p} ends inside an image span: {'nothing to compute before the image' if cut <= st else f'shortened to [{st}, {cut})'}; {'the next piece resumes at the carried end (piece lag)' if self.piece_lag else 'the request recomputes from 0 at its next piece'}"
                    )
                    if cut <= st:
                        skipped.add(i)
                    else:
                        items[i], ends[i] = (p, t, st, cut), cut
        eff = [
            it[2] for it in items
        ]  # effective starts: a request whose reported start (a vLLM prefix hit) had no carried state is a NEW request (start 0)
        S = max(ends)
        chunk = self._interleave_chunk()
        self.s_pad_cur = max(self.s_pad_cur, VS.s_pad_bucket(S, chunk, self.s_pad_policy))
        samp = VS.row_sampling(sampling_params, N) if device_sampling else None
        sampled = [] if samp is None else [i for i in range(N) if not VS.row_is_greedy(samp[0][i], samp[1][i])]
        if samp is not None:
            for i, p in enumerate(phys):  # per-request seed: its own generator, advanced by every draw of this request
                if samp[3][i] is not None and (eff[i] == 0 or i in hit_rows):
                    self.gens[p] = torch.Generator().manual_seed(int(samp[3][i]))
                elif eff[i] == 0 or i in hit_rows:
                    self.gens.pop(p, None)
        want_logits = (not device_sampling) or bool(
            sampled
        )  # sampled rows: the first token is drawn on the host from the full logits row (one row per request)
        logger.info(
            f"DSV4.1 prefill (interleave): chunks {[(it[2], it[3]) for it in items]} in slots {empty_slots} (users {phys}), chunk {chunk}, "
            f"S_pad {self.s_pad_cur}, {'host sampling' if want_logits else 'device sampling'}"
        )
        if (
            os.environ.get("DSV41_STATE_DEBUG", "0") == "1"
        ):  # one line per call: what vLLM asked, what the tracker / model hold for every user of the call (T24, state-loss hunt)
            res_ = self.m.__dict__.get("pf_resume", {})
            logger.info(
                "DSV4.1 state debug call: "
                + "; ".join(
                    f"row {i} user {phys[i]} vllm [{starts[i]}, {rep_ends[i]}) planned [{items[i][2]}, {items[i][3]}){' SKIPPED' if i in skipped else ''}{' HIT' if i in hit_rows else ''}"
                    f" tracker {self.inprog.users.get(phys[i], (None,))[0]}/{self.inprog.reported.get(phys[i])} pf_resume {res_.get(phys[i])} reserved {self.paged.idx.reservation(request_ids[i]) is not None if self.paged is not None and request_ids is not None and i < len(request_ids) else None}"
                    for i in range(N)
                )
                + f" | bucket {getattr(self.m, 'slot_buckets_active', lambda: None)()} final {list(prefill_final) if prefill_final is not None else None} total {list(prefill_total) if prefill_total is not None else None}"
            )
        vis = None
        rows_mm = [self._mm_row(mm, i) for i in range(N)]
        if any(pv is not None for pv, _ in rows_mm) and self.vbook is None:
            raise ValueError("a request carries images but the server was started without image input (DSV41_VISION=1)")
        if self.vbook is not None and PC_literal():
            for (
                i
            ) in (
                hit_rows
            ):  # (a prefix hit starts the request at start > 0: the vision state of the user's previous request must not survive)
                if i < len(items) and items[i][2] > 0 and phys[i] not in self.inprog.users:
                    self.vbook.drop(phys[i])
        if self.vbook is not None:
            seqs = self.vbook.update_many(
                [
                    (p, toks[i], e, rows_mm[i][0], rows_mm[i][1], st, self._mm_salt(mm, i))
                    for i, (p, _, st, e) in enumerate(items)
                    if i not in skipped
                ],
                mm_spans=mm_sp or None,
            )  # the images of the whole call are encoded together (up to 4 at a time over the mesh rows)
            vis = {p: seq for p, seq in seqs.items() if seq is not None}
            if vis:
                logger.info(
                    f"DSV4.1 prefill (interleave): images in users {sorted(vis)} ({sum(len(v.spans) for v in vis.values())} spans)"
                )
        run = [it for i, it in enumerate(items) if i not in skipped]
        rid_map = None
        if self.paged is not None and request_ids is not None and len(request_ids) == N:
            rid_map = {phys[i]: request_ids[i] for i in range(N) if i not in skipped}
        final_map = None
        if (
            prefill_final is not None and len(prefill_final) == N
        ):  # (plugin capability prefill_lookahead: which rows end their sequence in this step)
            final_map = {phys[i]: bool(prefill_final[i]) for i in range(N) if i not in skipped}
        total_map = None
        if (
            prefill_total is not None and len(prefill_total) == N
        ):  # (plugin capability prefill_lookahead: the whole length of every request's sequence: bounded replay, DSV41_PF_REPLAY)
            total_map = {phys[i]: int(prefill_total[i]) for i in range(N) if i not in skipped}
        t_call0 = time.perf_counter()
        res = (
            self.m.prefill_interleaved(
                run,
                chunk,
                s_pad_max=self.s_pad_cur,
                want_logits=want_logits,
                vis=vis or None,
                **({} if final_map is None else {"final": final_map}),
                **({} if total_map is None else {"totals": total_map}),
                **({} if rid_map is None else {"rids": rid_map}),
            )
            if run
            else {}
        )
        t_call1 = time.perf_counter()
        for i in skipped:  # (the scheduler discards the token of a piece that does not finish its prompt)
            res[phys[i]] = (0, None)
            if self.piece_lag:
                self.inprog.bump(
                    phys[i], rep_ends[i]
                )  # (its next piece resumes at the carried end; vLLM reports rep_ends[i] as the start)
        for i, p in enumerate(phys):
            if i in skipped:
                continue
            self.book.set_prompt(p, toks[i, : ends[i]].reshape(-1))
            self.inprog.update(p, ends[i], toks[i], reported=rep_ends[i])
            if self.row_aware:
                self.final_seen = self.final_seen or final_map is not None
                if final_map is not None and final_map.get(p):
                    self.pf_done.add(p)
                else:
                    self.pf_done.discard(p)
            if self.spec is not None:
                self.spec_has[
                    p
                ] = False  # the drafter is seeded when the plugin asks for the first drafts of this request (propose_draft_tokens)
                if eff[i] == 0 or i in hit_rows:
                    self.spec_ok[p] = True
                if ends[i] > self.spec_isl_max:
                    self.spec_ok[p] = False  # ISL beyond the speculative range: this request decodes plain
        self.timing["prefill"] = time.perf_counter() - t0
        self._calls["prefill"] += 1
        if isinstance(self.m.timing, dict):  # (call timeline: adapter work before / after the model call)
            self.m.timing["adapter_pre_s"] = round(t_call0 - t0, 4)
            self.m.timing["adapter_post_s"] = round(time.perf_counter() - t_call1, 4)
        logger.info(f"DSV4.1 prefill (interleave) done in {self.timing['prefill']:.2f} s (model: {self.m.timing})")
        if device_sampling:
            first = [int(res[p][0]) for p in phys]
            for i in sampled:
                lg = res[phys[i]][1]
                if lg is not None:
                    first[i] = VS.sample_from_logits(
                        lg.float(), samp[0][i], samp[1][i], samp[2][i], self._gen_for(phys[i])
                    )
            return torch.tensor(first, dtype=torch.int32).reshape(N)
        vocab = next((int(res[p][1].numel()) for p in phys if res[p][1] is not None), 0)
        return (
            torch.stack([res[p][1] if res[p][1] is not None else torch.zeros(vocab) for p in phys])
            .float()
            .reshape(N, 1, -1)
        )

    # ---- decode ------------------------------------------------------------------------------------------------------------------------------
    def _fresh_rows_via_spec(self, tokens, start_pos, args, kwargs):
        """The first decode step after a prefill, when no row of the step carries a draft (the plugin's narrow ``[B, 1]`` decode: a whole wave of new requests): the rows are stepped by the
        speculative runner's forced single-token round instead of the plain decode trace, so that the drafter is seeded from the prefill's taps (a few tens of ms, ``_spec_seed_taps``) and the
        round drafts the next tokens: a plain step would leave the drafter without the stream rows of the position it fed (no taps), and the next ``propose_draft_tokens`` would replay the
        prompt tail through the verify trace (seconds). The round commits exactly one token per row (accept count forced to 0): the same result as the plain step. -> the plain step's output
        ``[W, 1]`` int32, or None when the step is not of that kind (ordinary decode of rows that are not fresh, host sampling, rows beyond the speculative range).
        """
        sp = kwargs.get("sampling_params")
        if args or sp is None or self.m.sink.taps is None:
            return None
        W = int(tokens.shape[0])
        remap = kwargs.get("slot_remap")  # (applied by ``_spec_verify`` / the plain step; only looked through here)
        phys = self.slots.phys if remap is None else [self.slots.phys[int(r)] for r in remap]
        rows = []
        for i in range(W):
            pos = int(start_pos[i])
            if pos < 0:
                continue
            p = phys[i]
            if (
                p not in self.slots.live
                or not bool(self.spec_ok[p])
                or bool(self.spec_has[p])
                or int(self.book.n[p]) != pos
                or self.m.tap_n.get(p) != pos
            ):
                return None
            rows.append(i)
        if not rows:
            return None
        K = self.spec.k
        block = torch.zeros(W, K + 1, dtype=tokens.dtype)
        block[:, 0] = tokens.reshape(W, -1)[:, 0]
        out = self._spec_verify(
            block,
            torch.as_tensor(start_pos).reshape(W, 1),
            num_valid_drafts=torch.zeros(W, dtype=torch.int32),
            spec_mode="argmax_ids",
            slot_remap=kwargs.get("slot_remap"),
            sampling_params=sp,
        )
        return out.argmax_ids[:, :1].to(torch.int32).reshape(W, 1)

    def _apc_dec_poll(self, ps):
        """DSV41_APC_DECODE=1: tell the prefix cache how far each stepped user has got (halo capture when a chunk multiple was crossed)"""
        apc = getattr(self.m, "apc", None)
        if apc is None or not apc.decode:
            return
        for p in ps:
            apc.decode_poll(int(p), int(self.book.n[int(p)]))

    def _flush_keys(self, why):
        fl = getattr(self.m, "flush_key_exports", None)  # (a model without the lazy key hand-off has nothing pending)
        if fl is not None:
            fl(why=why)

    def decode_forward(self, tokens, start_pos, *args, **kwargs):
        if (
            getattr(self, "_tail_pending", None) is not None
            and not args
            and kwargs.get("num_valid_drafts") is not None
            and kwargs.get("slot_remap") is None
            and self.spec is not None
            and HLP.on("PREWAIT")
        ):
            # (B2 still runs: the verify's page growth goes here instead of after the wait below)
            HLP.prewait_ensure(self, tokens, start_pos)
        plan = None
        early = False  # (a KLAG part 0 was enqueued behind the drafter: the device is busy, no write-through read this step)
        if (
            getattr(self, "_tail_pending", None) is not None
            and not args
            and kwargs.get("num_valid_drafts") is not None
            and kwargs.get("slot_remap") is None
            and self.spec is not None
            and HLP.on("PREFEED")
        ):
            if not HLP.on("PREWAIT"):  # (PREWAIT ran it above)
                HLP.prewait_ensure(
                    self, tokens, start_pos
                )  # (PREFEED writes positions before the wait: their pages first)
            ks, klag, t_pf = None, False, time.perf_counter()
            if HLP.on("KLAG") and getattr(self, "_lazy_offer", None) is not None and self.spec_adapt is not None:
                ks, klag = [self._klag_choose()], True
            elif (
                os.environ.get("DSV41_HOSTLOOP_PREFEED_KS", "last") == "last"
                and getattr(self, "_pf_last_k", None) is not None
            ):
                ks = [
                    self._pf_last_k
                ]  # (the k of the last choice: the rule's hysteresis keeps it most rounds; another k -> stock path)
            plan = self._prefeed_plan(tokens, start_pos, kwargs, ks=ks) if (klag or self._pf_go()) else None
            if plan is not None:
                c = 1e3 * (time.perf_counter() - t_pf)
                self._pf_cost_ema = (
                    c if getattr(self, "_pf_cost_ema", None) is None else 0.8 * self._pf_cost_ema + 0.2 * c
                )
            if plan is not None and klag and not self.m.__dict__.get("_kx_pending"):
                # KLAG: k is known, so part 0 goes now, behind the drafter (no key hand-off pending that must precede it)
                blk = plan[ks[0]]
                blk["started"] = blk["runner"].pf_start(blk["base"], blk["cfg"] is not None, allow_tail=True)
                early = bool(blk["started"])
        self._resolve_tail()
        if not early:
            # DSV41_TIER=1: the write-through slice. After the lazy tail of the last verify round (drafter trace B2, DSV41_SPLIT_TAIL=1) is resolved the device is idle and this round is not enqueued yet:
            # the one point between two verify rounds with no replay in flight (the end of a step has the NEXT round's tail pending, which is why a tick there never ran: t7a, flush ticks 0)
            self._tier_tick(start_pos)
        if getattr(self, "_lazy_kk", None) is not None:
            self._pf_last_k = self._lazy_kk
        if plan is not None:
            blk = plan.get(getattr(self, "_lazy_kk", None))
            if blk is not None:
                self._pf_ready = blk
            else:
                self.spec_stats["prefeed_miss"] = self.spec_stats.get("prefeed_miss", 0) + 1
        self._flush_keys(
            "decode"
        )  # the key hand-off of the prompts that finished (recorded by Model.prefill_interleaved, lazily) runs before the first step that reads the decode key slab
        if AS.TL:
            AS.tl_mark("dec_enter")
        if self.spec is not None and kwargs.get("spec_mode") is None and kwargs.get("num_valid_drafts") is None:
            out = self._fresh_rows_via_spec(tokens, start_pos, args, kwargs)
            if out is not None:
                if AS.ON:
                    AS.flush_must(self._admit_sync)
                self._tier_tick(start_pos)
                return out
        out = self._decode_forward_impl(tokens, start_pos, *args, **kwargs)
        if self.spec is not None and kwargs.get("spec_mode") is None and kwargs.get("num_valid_drafts") is None:
            # a draftless ordinary step advanced the model but not the drafter: the stepped rows are reseeded when the plugin asks for their next drafts (propose_draft_tokens)
            for i in range(int(tokens.shape[0])):
                if int(start_pos[i]) < 0:
                    continue
                p = self.slots.physical(i)
                self.spec_has[p] = False
                self.spec_last[p] = int(out[i, 0]) if out.dim() == 2 and out.dtype in (torch.int32, torch.int64) else -1
        if AS.ON:
            AS.flush_must(
                self._admit_sync
            )  # (a pre-bind this step's round did not run: before the rebuild pieces, as without the shadow)
        if AS.TL and "pf_exit" in AS._TL:
            AS.tl_mark("dec_exit")
            m = AS.tl_take()
            logger.info(
                f"DSV4.1 ADMIT_TL model {json.dumps({k: round(v, 6) for k, v in m.items()}, separators=(',', ':'))}"
            )
        # pone (store lever 4): a deferred rebuild's next pieces between D's replays (no-op without one)
        if getattr(self, "pp", None) is not None:
            self.pp.rebuild_tick()
        self._tier_tick(start_pos)
        return out

    def _tier_tick(self, start_pos=None):
        """DSV41_TIER=1: the write-through of the committed blocks (``PagedApc.tier_tick``: a bounded, paced device-to-host read) at the end of a decode step, on the model thread, with the step's output
        already read back and no deferred tail in flight (no replay is running). Nothing happens without a tier (two attribute reads).
        """
        pa = getattr(self.m, "apc_paged", None)
        if pa is None or getattr(pa, "tier", None) is None or getattr(self, "_tail_pending", None) is not None:
            return
        idle = False
        if start_pos is not None:
            try:
                idle = not bool((start_pos >= 0).any())
            except Exception:  # noqa: BLE001
                idle = False
        pa.tier_tick(idle=idle)

    def _decode_forward_impl(
        self,
        tokens,
        start_pos,
        page_table=None,
        kv_cache=None,
        enable_trace=True,
        read_from_device=True,
        sampling_params=None,
        slot_remap=None,
        **kwargs,
    ):
        """One decode step of the running requests. tokens [W, 1] (W = the plugin's padded width), start_pos [W] (position of the fed token, -1 = padding row),
        slot_remap [max_num_seqs] optional permutation of the logical slots. Returns the next tokens [W, 1] (int32, greedy on device) when ``sampling_params`` is
        given, else the fp32 logits [W, 1, vocab] of the step (host sampling)."""
        device_sampling = sampling_params is not None
        if kwargs.get("spec_mode") is not None or kwargs.get("num_valid_drafts") is not None:
            if self.spec is None:
                raise ValueError(
                    "a speculative verify call arrived but the server runs plain decode (no speculative_config)"
                )
            return self._spec_verify(
                tokens, start_pos, slot_remap=slot_remap, sampling_params=sampling_params, **kwargs
            )
        # an ordinary [B, 1] decode step in a speculative launch (the plugin's narrow decode: no row carries a draft): the plain decode path below, through the plain decode traces
        if slot_remap is not None:
            self.slots.apply_remap(slot_remap)
        W = int(tokens.shape[0])
        if self.compact:
            self._maybe_compact()
        parked = self.inprog.parked() if self.interleave else None
        Ub, phys = self.U, None
        if self.bucketing:
            # every LIVE user (decoding, or prefilled and parked) must be inside the bucket: a step also rewrites the padding rows of the compressor state tile
            Ub = VS.pick_bucket(self.slots.users_needed(self.U, extra=(parked or {}).keys()), self.bucket_users)
        if Ub < self.U:
            tok_B, pos_B, rows, phys = VS.build_decode_inputs_bucket(
                self.U, Ub, self.slots, tokens, start_pos, parked=parked, filler=self.m.decode_filler()
            )
            rows_p = [(i, int(phys[r]), pos) for i, r, pos in rows]  # (logical row, model user, position)
        else:
            tok_B, pos_B, rows = VS.build_decode_inputs(self.B, self.slots, tokens, start_pos, parked=parked)
            rows_p = rows
        for _, p, _ in rows_p:
            self.inprog.drop(p)  # decoding now
        if device_sampling:
            if VS.wants_logprobs(sampling_params, [i for i, _, _ in rows]):
                raise ValueError(
                    "logprobs are not supported by the DSV4.1 adapter (no on-device logprobs); request without logprobs"
                )
            if (
                not VS.sampling_wants_greedy(sampling_params, [i for i, _, _ in rows])
                and getattr(self.m, "samp", None) is None
            ):
                raise ValueError(
                    "temperature > 0 needs the in-trace sampler (DSV41_INTRACE_SAMPLE=1, the default); max_device_top_k=1 selects host sampling otherwise"
                )
        if not rows:
            return (
                torch.zeros(W, 1, dtype=torch.int32) if device_sampling else torch.zeros(W, 1, self.m.args.vocab_size)
            )
        for i, p, pos in rows_p:
            if pos >= self.m.max_ctx:
                raise ValueError(f"position {pos} reaches the model context {self.m.max_ctx}")
            if (
                p not in self.slots.live
            ):  # a request decoded without a prefill in this process (plugin restarted its slots): nothing to read
                raise RuntimeError(f"decode of logical slot {i} (user {p}) that was never prefilled")
        t0 = time.perf_counter()
        self.m.admit_idle_users()  # idle / released users own no pages: pool.ensure would fail (KeyError) stepping all B users
        t_in = time.perf_counter()
        samp_args = self._plain_sample_args(sampling_params, W, rows, rows_p, tok_B.numel())
        if phys is None:
            out = self.m.decode_forward(
                tok_B, pos_B, enable_trace=bool(enable_trace), reload_inputs=True, samp=samp_args
            )
            for i, p, pos in rows_p:
                self.book.note_fed(p, pos, int(tok_B[p]))
        else:
            out = self.m.decode_forward_bucket(Ub, tok_B, pos_B, phys, enable_trace=bool(enable_trace), samp=samp_args)
            for (i, r, pos), (_, p, _) in zip(rows, rows_p):
                self.book.note_fed(p, pos, int(tok_B[r]))
        self._apc_dec_poll([p for _, p, _ in rows_p])
        self.bucket_calls[Ub] = self.bucket_calls.get(Ub, 0) + 1
        self.timing["decode"] = time.perf_counter() - t0
        self._calls["decode"] += 1
        t_out = time.perf_counter()
        if self.__dict__.pop(
            "_first_decode_after_prefill", False
        ):  # includes the decode trace re-capture (released before every prefill)
            logger.info(
                f"DSV4.1 first decode after prefill: {t_out - t_in:.2f} s (trace re-capture included; model: { {k: round(v * 1e3, 1) for k, v in self.m.timing.items() if k.startswith('decode')} } ms)"
            )
        else:
            self._decode_stats(t_in, t_out, Ub)
        if device_sampling:  # greedy and sampled rows alike were drawn inside the trace
            return VS.scatter_rows(out.reshape(-1, 1).to(torch.int32), rows, W)
        logits = (
            self.m.read_logits_bucket(Ub).float() if self.bucketing else self.m.read_logits().float()
        )  # [B', vocab] host
        return VS.scatter_rows(logits.reshape(logits.shape[0], 1, -1), rows, W)

    def _plain_sample_args(self, sampling_params, W, rows, rows_p, nrows):
        """Per-row sampling parameters of a plain decode step for the in-trace sampler (``DSV41DeviceSampler.set_params``): (1 / temperature, top_k, top_p, u, greedy) over the ``nrows`` rows of the
        step's batch (row index = ``idx`` of ``rows``), ``u`` the uniform draw of the request's own generator (seeded requests keep their stream whatever slot / bucket they run in; the others
        share the server generator). None when every row of the step is greedy: the step then replays the step trace only (the sampler is its own trace, replayed after it by a step with
        sampled rows; its greedy rows are the exact argmax).
        """
        if sampling_params is None:
            return None
        samp = VS.row_sampling(sampling_params, W)
        if all(VS.row_is_greedy(samp[0][i], samp[1][i]) for i, _, _ in rows):
            return None
        from models.demos.blackhole.deepseek_v41_flash.tt.device_sampler import sampling_rows

        temps, ks, ps = [0.0] * nrows, [0] * nrows, [1.0] * nrows
        gens = [self.rng] * nrows
        for (i, idx, _), (_, p, _) in zip(rows, rows_p):
            temps[idx], ks[idx], ps[idx], gens[idx] = samp[0][i], samp[1][i], samp[2][i], self._gen_for(p)
        self.sample_stats["rows"] += sum(1 for t in temps if float(t) > 0.0)
        return sampling_rows(temps, ks, ps, gens, nrows)

    def _maybe_compact(self):
        """Move stragglers into the lowest free users when the live set fits a smaller decode bucket (see ``compact``). At most one user per mesh row per call."""
        U, slots = self.U, self.slots
        parked = set(self.inprog.parked())
        live = sorted(slots.live)
        need = VS.pick_bucket(slots.users_needed(U, extra=parked), self.bucket_users)
        want = VS.pick_bucket(-(-max(len(live), 1) // VS.MESH_ROWS), self.bucket_users)
        if need <= want:
            self._compact_wait = 0
            return
        self._compact_wait += 1
        if self._compact_wait < self.compact_steps:
            return
        movers = [p for p in live if p % U >= want and p not in parked and 0 < int(self.book.n[p]) <= self.compact_ctx]
        done_rows = set()
        chunk = self._interleave_chunk()
        for p in movers:
            if p // U in done_rows:
                continue
            free = [q for q in range(self.B) if q not in slots.live and q % U < want]
            if not free:
                break
            live_row = {}
            for q in slots.live:
                live_row[q // U] = live_row.get(q // U, 0) + 1
            q = min(free, key=lambda x: (x % U, live_row.get(x // U, 0), x))
            ctx = self.book.context(p).clone()
            n = int(ctx.numel())
            t0 = time.perf_counter()
            self.m.prefill_interleaved([(q, ctx, 0, n)], chunk, s_pad_max=self.s_pad_cur, want_logits=False)
            j = slots.phys.index(p)
            slots.live.add(q)
            slots.bind(j, q)  # logical slot j now maps to the new user (the slot that mapped to q gets p)
            slots.live.discard(p)
            self.book.set_prompt(q, ctx)
            self.book.clear(p)
            self.m.release_user(p)
            self.inprog.drop(q)
            self.compact_moves += 1
            done_rows.add(p // U)
            logger.info(
                f"DSV4.1 compaction: user {p} (in-row {p % U}) -> user {q} (in-row {q % U}) by re-prefill of {n} tokens in {time.perf_counter() - t0:.2f} s; live {len(slots.live)}, bucket users {need} -> {want}"
            )
        self._compact_wait = 0

    def _decode_stats(self, t_in, t_out, bucket=None):
        """Every DSV41_VLLM_STATS_EVERY (default 256) decode calls log the mean adapter time per call (host prep + device step + read, ``model:`` breakdown) next to the mean wall time
        BETWEEN calls (plugin scheduling / sampling / output processing), to separate device time from serving overhead.
        """
        st = self.__dict__.setdefault("_dstat", {"n": 0, "in": 0.0, "gap": 0.0, "last_out": None, "gn": 0})
        st["n"] += 1
        st["in"] += t_out - t_in
        if st["last_out"] is not None and t_in - st["last_out"] < 2.0:  # skip idle gaps (no running request)
            st["gap"] += t_in - st["last_out"]
            st["gn"] += 1
        st["last_out"] = t_out
        every = int(os.environ.get("DSV41_VLLM_STATS_EVERY", "256"))
        if every > 0 and st["n"] % every == 0:
            n, gn = st["n"], max(st["gn"], 1)
            logger.info(
                f"DSV4.1 decode stats over {n} calls (bucket B'={4 * (bucket or self.U)}, calls per bucket {dict(self.bucket_calls)}, sampled rows {self.sample_stats['rows']}): in-adapter {1e3 * st['in'] / n:.1f} ms/call, between-calls (plugin/scheduler/sampling) {1e3 * st['gap'] / gn:.1f} ms/call, "
                f"last model timing { {k: round(v * 1e3, 1) for k, v in self.m.timing.items() if k.startswith('decode')} }"
            )
            st.update(n=0, **{"in": 0.0, "gap": 0.0, "gn": 0})

    # ---- request lifecycle / warmup ---------------------------------------------------------------------------------------------------------
    def reset_prefix_cache(self):
        """The plugin forwards vLLM's reset_prefix_cache: drop every snapshot of the model."""
        if hasattr(self.m, "reset_prefix_cache"):
            self.m.reset_prefix_cache()

    def _admit_sync(self):
        """DSV41_ADMIT_SHADOW_ORDERED: the device sync in front of a queued pre-bind (admit_shadow.flush_must)"""
        import ttnn

        md = getattr(getattr(self, "spec", None), "md", None) or getattr(getattr(self, "m", None), "md", None)
        if md is not None:
            ttnn.synchronize_device(md)

    def pone_prebind(self, rid, user, hit, total):
        """pone (store lever 4 pre-bind; sched's plugin runner hand_prebinds, before the forward): tt/pone_driver.prebind_hook.
        DSV41_ADMIT_SHADOW=1: queued instead, and run in this step's decode round after its traces are enqueued (admit_shadow); a step
        without a round runs it at the end of its forward, a prefill forward before anything else."""
        if AS.Q is not None and AS.shadow_prebind_on():
            AS.Q.add(("prebind", rid), "prebind", lambda: PD.prebind_hook(self, rid, user, hit, total), must=True)
            return None
        return PD.prebind_hook(self, rid, user, hit, total)

    def pone_prebind_cancel(self, rid, why="cancel"):
        """pone (pre-bind cancel from the plugin's runner, model thread): tt/pone_driver.prebind_cancel. A pre-bind still queued
        (DSV41_ADMIT_SHADOW) never bound anything: it is dropped."""
        if AS.Q is not None and AS.Q.drop(("prebind", rid)):
            return False
        return PD.prebind_cancel(self, rid, why)

    def release_request(self, slot):
        """The plugin finished / preempted the request of logical ``slot``: free its pages (the model user is reused by the next prefill into that slot)."""
        hostopt.PF.bump()  # (DSV41_HOSTOPT_PREFETCH: a prefetched feed of the old live set is stale)
        self._resolve_tail()
        if host1.GC.active:
            host1.GC.guard()
        p = self.slots.release(int(slot))
        if p is not None:
            # pone: P's host plan of the user goes (finish / abort / preempt); pages + APC binding below
            if self.pp is not None:
                self.pp.abort(p)
            apc = getattr(self.m, "apc", None)
            if (
                apc is not None and apc.decode
            ):  # DSV41_APC_DECODE=1: snapshot of the decode state before its pages are released
                apc.decode_finish(p, self.book.context(p))
            if hasattr(self.m, "release_user"):
                self.m.release_user(
                    p
                )  # frees the pages, keeps the user admitted with one page (the decode loop grows the pages of every user)
            else:
                self.m.pool.release(p)
            self.book.clear(p)
            if self.vbook is not None:
                self.vbook.drop(p)
            self.gens.pop(p, None)
            if self.spec is not None:
                self.spec_has[p] = False
            self.inprog.drop(p)
            self.pf_done.discard(p)
            if self.pp is not None:
                PD.idle_check_after_release(
                    self
                )  # (pone, DSV41_PONE_IDLE_CHECK=1: the APC idle check when no request holds a model user)

    def warmup_model_prefill(self, kv_cache=None, enable_trace=True, *args, **kwargs):
        """No-op: the prefill trace is keyed by the (chunk, S_pad) of the first prompt and cannot be captured without one. The first request compiles and captures
        it (``DSV41_VLLM_WARMUP_ISL=<tokens>`` runs one synthetic prefill + decode at load time instead, see ``warmup_model_decode``).
        """
        return

    # ---- speculative decoding (plugin model-owned drafter contract) ---------------------------------------------------------------------------
    # Design (docs: /mnt/tt-data/ssinghal/vllm-tt-plugin/docs/SPEC_DECODE_CONTRACT.md):
    #  * method ``custom_class`` + ``--no-async-scheduling``; this class declares supports_spec_decode / device_propose, NO narrow decode: every decode step is a verify ``[B, 1 + K]``.
    #  * The device does a whole round in ONE traced step (tt/spec_model.SpecRunner): verify the block rows, greedy argmax of every row, accept count m (leading drafts equal to the
    #    argmax), state commit of m, and the NEXT 5 drafts of the drafter. ``_spec_verify`` runs that round on the block the plugin sent (its drafts are the ones ``propose_draft_tokens`` returned
    #    from the previous round) and returns ``argmax_ids`` (column j = the model's choice at position j, column K the bonus: the plugin's own greedy walk reaches the same m as the device).
    #    The round's new drafts are kept per physical slot and handed out by ``propose_draft_tokens`` (permission of contract section 4a: the result is computed in the verify call).
    #  * A row with ``num_valid_drafts == 0`` (a request's first step after the prefill) runs the same round with the accept count FORCED to 0 (``SpecDecoder.set_force``): one token is
    #    committed, exactly what the plugin credits. Partial counts 0 < nv < K cannot be expressed on the device and are refused (the proposal always offers all K or none).
    #  * Drafter state: the PREFILL leaves the taps the drafter needs (stream means at layers 37-39 of the last 128 prompt positions, written inside the traced prefill chunk, tt/prefill_taps.py).
    #    A new request's drafter is seeded from them at its first verify round / first ``propose_draft_tokens`` (``_spec_seed_taps``: eager, ~20-40 ms for all rows), and the first decode step of a
    #    wave of new requests (the plugin's narrow draftless step) runs the forced single-token verify round (``_fresh_rows_via_spec``) so that no row reaches the drafter without taps. Only a
    #    row whose context is no longer what its prefill left (a draftless ordinary step, a mismatch, a re-prefill of a live row in the non-interleaved path) falls back to
    #    ``SpecRunner.seed``'s replay of the last 128 tokens through the verify trace (seconds), which also needs the hand-off state of the row.
    #  * Rejection needs no rollback: a speculative round writes K/V rows of the block into pages / window rings of the user (rejected rows are overwritten by the next round: the ring has
    #    288 rows) and commits the compressor state only for the accepted count ``m`` on the device.
    def _spec_seed(self, toks_B, lens_B, active_B, first):
        """After a (whole-batch) prefill: seed the drafter of EVERY active row (new requests and re-prefilled live ones: ``SpecRunner.seed``, from the prefill taps) and keep its first proposal.
        Idle rows get one dummy token."""
        B, K = self.B, self.spec.k
        tokens, lens, firstB = toks_B.clone(), lens_B.clone(), first.clone().long()
        idle = ~active_B
        tokens[idle] = 0
        lens[idle] = 1
        firstB[idle] = 0
        firstB[firstB < 0] = 0
        t0 = time.perf_counter()
        self.spec.seed(tokens, lens, firstB)  # compile + trace capture on first use after every release
        for (
            b_
        ) in (
            self._bucket_runners()
        ):  # the bucket runners are compiled (init): only the capture, which executes nothing, with the post-seeding compressor state as the restore point
            b_.snaps = b_.dec.snapshot_states()
            b_.capture_trace()
        d = self.spec.d_final
        act = active_B.nonzero().reshape(-1)
        self.spec_drafts[act] = d[act, :K].to(torch.int32)
        self._stash_conf(act)
        self.spec_last[act] = firstB[act]
        self.spec_has[act] = True
        self.spec_has[idle.nonzero().reshape(-1)] = False
        bad = int((self.spec.dev_first[act] != firstB[act]).sum())
        logger.info(
            f"DSV4.1 spec seeding of {len(act)} rows took {time.perf_counter() - t0:.2f} s (replayed first token != prefill first token on {bad} rows)"
        )

    def _stash_conf(self, rows):
        """keep the draft head's acceptance probabilities [B, 5] (``conf_final`` of the seeding) of the drafts just stored for the physical slots ``rows`` (the adaptive choice of the next round reads them)."""
        if self.spec_adapt is not None and getattr(self.spec, "conf_final", None) is not None:
            self.spec_conf[rows] = self.spec.conf_final[rows].float()

    def _spec_seed_taps(self, need, draft=True):
        """Seed the drafter of the users ``need`` {model user: the token fed now} from the taps their PREFILL left (tt/prefill_taps.py): the drafter's ring rows of the last 128 prompt
        positions are computed eagerly from the stream means the prefill captured at layers 37-39, and the first 5 drafts are drafted from them (``SpecRunner.seed_from_prefill``): a few
        tens of ms, whatever the number of rows, no verify round. Only for users whose prompt is exactly what the stash holds (no token committed since the prefill). -> False (nothing
        done) when some user of ``need`` has no valid taps: the caller replays instead."""
        B, K = self.B, self.spec.k
        lens = torch.zeros(B, dtype=torch.long)
        first = torch.zeros(B, dtype=torch.long)
        for p, tok in need.items():
            n = int(self.book.n[p])
            if n <= 0 or self.m.tap_n.get(p) != n:
                logger.info(
                    f"DSV4.1 spec seeding: no valid prefill taps for user {p} (history {n}, taps hold {self.m.tap_n.get(p)}): replay"
                )
                return False
            lens[p], first[p] = n, int(tok)
        users = sorted(need)
        if not self.spec.taps_ready(lens, users):
            logger.info("DSV4.1 spec seeding: the speculative runner has no prefill taps: replay")
            return False
        t0 = time.perf_counter()
        self.spec.seed_from_prefill(lens, first, users, draft=draft)
        act = torch.tensor(users, dtype=torch.long)
        if draft:
            self.spec_drafts[act] = self.spec.d_final[act, :K].to(torch.int32)
            self._stash_conf(act)
            self.spec_has[act] = True
        self.spec_last[act] = first[act]
        logger.info(
            f"DSV4.1 spec seeding of {len(users)} rows from the prefill taps took {time.perf_counter() - t0:.3f} s"
        )
        return True

    def _replay_hits_images(self, items):
        """True when the replay of the last 128 tokens of some user of ``items`` [(user, context length, fed token)] would run over image positions."""
        for p, pos, _ in items:
            vs = self.vbook.get(p)
            if vs is not None and bool((vs.types[max(0, pos - 130) : pos] >= 0).any()):
                return True
        return False

    def _spec_seed_active(self, items, need=None, draft=True):
        """Interleaved prefill + speculative decode: seed the drafter at the FIRST verify round of a request. ``need`` {model user: token fed now}: the rows that need seeding; they are seeded
        from their prefill's taps (``_spec_seed_taps``) when those are valid. Otherwise (a reseed after a draftless step / a mismatch: no taps for the current context) ``items`` [(model user,
        position of the fed token, the token fed now)] of every row of the step: the prompt / history of each (``TokenBook``) is replayed through the captured verify trace (last 128 tokens,
        forced accepts: idempotent for the users that already decode, which keeps their state; idle rows replay one dummy token), and the proposals of the replay are kept (a few seconds).
        """
        hostopt.PF.bump()
        self._resolve_tail()
        if need and self._spec_seed_taps(need, draft):
            return
        if self.vbook is not None and self._replay_hits_images(items):
            # the replay embeds token ids: a live user whose last 128 positions hold image tokens would get its state overwritten with the image placeholder's embeddings. The rows that
            # needed seeding decode plain instead (no drafts), everything else is left untouched.
            logger.warning(
                f"DSV4.1 spec seeding: a replay would cross image tokens of a live request: users {sorted(need or {})} decode without drafts"
            )
            for p in need or {}:
                self.spec_ok[p] = False
                self.spec_has[p] = False
            return
        B, K = self.B, self.spec.k
        L = max(pos for _, pos, _ in items)
        tokens = torch.zeros(B, max(L, 1), dtype=torch.long)
        lens = torch.ones(B, dtype=torch.long)
        first = torch.zeros(B, dtype=torch.long)
        for p, pos, tok in items:
            ctx = self.book.context(p)
            assert int(ctx.numel()) == pos, f"user {p}: {int(ctx.numel())} tokens in the history, verify position {pos}"
            tokens[p, :pos] = ctx
            lens[p] = pos
            first[p] = tok
        t0 = time.perf_counter()
        self.spec.seed(tokens, lens, first)
        d = self.spec.d_final
        act = torch.tensor([p for p, _, _ in items], dtype=torch.long)
        self.spec_drafts[act] = d[act, :K].to(torch.int32)
        self._stash_conf(act)
        self.spec_last[act] = first[act]
        self.spec_has[act] = True
        logger.info(
            f"DSV4.1 spec seeding of {len(items)} rows (interleaved prefill) took {time.perf_counter() - t0:.2f} s"
        )

    def _grammar_for_runner(self, block, runner, rows, nv_l, B, n):
        """The plugin's packed mask block [W, n_plugin, 4040] -> the runner's int32 [B * n, 4040] (row ``r * n + j``), or None when no live row is restricted.
        M1: a restricted row must carry no drafts (nv = 0: the round commits the masked sample of column 0 only; the device mask applies at column 0).
        M2 (DSV41_STRUCTURED_M2=1): per-position masks, a restricted row may carry drafts; columns j = the grammar state after j drafts.
        """
        from models.demos.blackhole.deepseek_v41_flash.tt import grammar_mask as GM

        if not getattr(runner, "mask_on", False):
            raise ValueError(
                "grammar_bitmask on a verify call, but DSV41_STRUCTURED_SPEC is off / the runner has no mask buffer"
            )
        live = [x[0] for x in rows]
        if not GM.has_structured_row(block, live):
            return None
        m2 = os.environ.get("DSV41_STRUCTURED_M2", "0") == "1"
        if not m2:
            for i in live:
                if bool((block[i, 0] != GM.ALL_ONES).any()) and int(nv_l[i]) != 0:
                    raise ValueError(f"row {i}: a structured row offered {nv_l[i]} drafts (M1 verifies it with none)")
        return GM.permute_to_runner(block, [(x[0], x[3]) for x in rows], B, n, kv=n - 1, column0_only=not m2)

    def _spec_verify(
        self,
        tokens,
        start_pos,
        num_valid_drafts=None,
        accepted_counts=None,
        spec_mode=None,
        slot_remap=None,
        sampling_params=None,
        grammar_bitmask=None,
        **kwargs,
    ):
        from vllm_tt_plugin.spec_decode import VerifyOutput

        self._resolve_tail()  # (DSV41_SPLIT_TAIL: drafts of the previous lazy round, normally collected by propose_draft_tokens already)
        t_enter = time.perf_counter()
        if HTL.ON:
            HTL.mark("sv")
        if spec_mode != "argmax_ids":
            raise ValueError(f"DSV4.1 verifies in argmax_ids mode only, got {spec_mode!r}")
        if slot_remap is not None:
            self.slots.apply_remap(slot_remap)
        pf = self.__dict__.pop("_pf_ready", None)
        if pf is not None and not (
            pf["tokens"] is tokens and pf["start_pos"] is start_pos and slot_remap is None and grammar_bitmask is None
        ):
            pf = None  # (not the call the prefeed was built for: the stock path below; its upload rewrites the prefed ctrl)
        if pf is not None:
            # DSV41_HOSTLOOP_PREFEED: the block of the chosen k was built before the drafter's event and its ctrl is on the device (drafts copied
            # there by the device); part 0 goes first, the host's own copy of the block (drafts from the read-back) follows under it
            W, n, K, kv, B, Ub = pf["W"], pf["n"], self.spec.k, pf["kv"], pf["B"], pf["Ub"]
            runner, base_runner, row_of = pf["runner"], pf["base_runner"], pf["row_of"]
            X, base, force, rows, nv_l, trimmed, cfg = (
                pf["X"],
                pf["base"],
                pf["force"],
                pf["rows"],
                pf["nv_l"],
                pf["trimmed"],
                pf["cfg"],
            )
            tokens, lz_users, lazy_kk = pf["tokens_n"], pf["lz_users"], pf["lazy_kk"]
            self._lazy_users, self._lazy_kk = set(), None
            so_prov = so_pre = None  # (a structured round never takes the prefeed)
            if host1.GC.active:
                host1.GC.pre_round()
            started = pf["started"] if "started" in pf else runner.pf_start(base, cfg is not None)
            if lazy_kk is not None:
                HLP.fill_block(X, [x for x in rows if x[1] in lz_users], self.spec_drafts, nv_l, n)
            if pf["nvr"] is not None:
                runner.spec2_nv = pf["nvr"]
            if pf["hot"]:
                self.spec_stats["sampled_rows"] = self.spec_stats.get("sampled_rows", 0) + pf["hot"]
            gpk = None
            runner._prefed = True
            self.spec_stats["prefeed"] = self.spec_stats.get("prefeed", 0) + 1
            self.spec_stats["prefeed_part0"] = self.spec_stats.get("prefeed_part0", 0) + int(started)
            if self.spec_stats["prefeed"] % 1024 == 0:
                ss_ = self.spec_stats
                logger.info(
                    f"DSV4.1 prefeed (cumulative): {ss_['prefeed']} fed rounds, part 0 enqueued early in {ss_.get('prefeed_part0', 0)}, "
                    f"k moved off the fed one {ss_.get('prefeed_miss', 0)} times, KLAG choices {ss_.get('klag', 0)}, "
                    f"rounds not fed (host late) {ss_.get('prefeed_skipped', 0)}, wait EMA {getattr(self, '_pf_wait_ema', 0.0) or 0.0:.2f} ms, "
                    f"feed cost EMA {getattr(self, '_pf_cost_ema', 0.0) or 0.0:.2f} ms"
                )
        else:
            W, n = int(tokens.shape[0]), int(tokens.shape[1])
            K = self.spec.k
            if n != K + 1:
                raise ValueError(f"verify block width {n} != 1 + K ({1 + K})")
            vpre = HLP.on("VPRE")
            nv_l = num_valid_drafts.reshape(-1).tolist()
            sp_l = start_pos.reshape(W, -1)[:, 0].tolist()
            lz_users, self._lazy_users = getattr(self, "_lazy_users", set()), set()
            lazy_kk, self._lazy_kk = getattr(self, "_lazy_kk", None), None
            if lz_users:
                if lazy_kk is None:
                    lazy_kk = self.spec.k
                # (the scheduler counted K placeholder drafts for these users; the round verifies the k chosen at entry)
                if vpre:  # (LZ.effective_nv inline)
                    kk_, ph_ = int(lazy_kk), self.slots.phys
                    nv_l = [
                        (min(int(x), kk_) if int(x) > 0 else 0) if ph_[i] in lz_users else x for i, x in enumerate(nv_l)
                    ]
                else:
                    nv_l = [
                        LZ.effective_nv([x], lazy_kk)[0] if self.slots.phys[i] in lz_users else x
                        for i, x in enumerate(nv_l)
                    ]
            else:
                lazy_kk = None
            base_runner = self.spec
            kv = K  # drafts verified by this round
            if self.spec_adapt is not None:
                # adaptive verification length: the block the plugin built is [W, 1 + K] (K = the largest candidate), the offered rows carry the k that ``propose_draft_tokens`` chose (batch-uniform); the
                # runner of k verifies the first k + 1 columns and the plugin walks its accept trimmed to the width answered (argmax_ids of width k + 1)
                kv, base_runner = self.spec.runner_for(max([nv for nv, pos in zip(nv_l, sp_l) if pos >= 0] or [0]))
                n = kv + 1
                tokens = tokens[:, :n]
            runner, Ub = base_runner, self.U
            if self.spec_buckets:
                need = VS.pick_bucket(self.slots.users_needed(self.U), sorted(self.spec_buckets) + [self.U])
                if need < self.U:
                    runner, Ub = self.spec_buckets[need], need
            elif self.spec_bucket_sets:
                need = self._load_bucket()
                if need is not None:
                    rs_ = self.spec_bucket_sets[need]
                    from models.demos.blackhole.deepseek_v41_flash.tt.spec_adapt import bucket_route

                    kb = bucket_route(rs_, kv)
                    if kb is None:
                        # the block was offered at a k the bucket does not hold (propose_draft_tokens ran on the full trace with more users live; the live set has shrunk into the bucket since): this round runs on the
                        # full trace, which has every k. The offered drafts are intact (no truncation, no engine error).
                        if not getattr(self, "_bucket_reroute_logged", False):
                            self._bucket_reroute_logged = True
                            logger.warning(
                                f"DSV4.1 load traces: block k={kv} is longer than the runners of bucket B'={VS.MESH_ROWS * need} (k in {sorted(rs_)}): the round runs on the full trace (logged once)"
                            )
                        self.bucket_reroutes = getattr(self, "bucket_reroutes", 0) + 1
                    else:
                        if (
                            kb != kv
                        ):  # a shorter block: padded up to the bucket's runner (a pad draft is only accepted when it equals the target's own token)
                            kv = kb
                            n = kv + 1
                            tokens = (
                                tokens[:, :n]
                                if tokens.shape[1] >= n
                                else torch.nn.functional.pad(tokens, (0, n - tokens.shape[1]))
                            )
                        runner, Ub = rs_[kv], need
            B = VS.MESH_ROWS * Ub if runner is not base_runner else self.B
            row_of = None if runner is base_runner else {int(q): r for r, q in enumerate(runner.phys.tolist())}
            X = torch.zeros(B, n, dtype=torch.long)
            base = torch.zeros(B, dtype=torch.long)
            force = torch.zeros(B)  # idle users: commit nothing beyond the (dummy) first token
            rows = []
            tok0 = tokens[:, 0].tolist()
            for i in range(W):
                pos = sp_l[i]
                if pos < 0:
                    continue
                p = self.slots.phys[i]
                if p not in self.slots.live:
                    raise RuntimeError(f"verify of logical slot {i} (user {p}) that was never prefilled")
                nv = int(nv_l[i])
                if self.spec_adapt is None:
                    if nv not in (0, K):
                        raise ValueError(
                            f"row {i}: {nv} valid drafts of {K}: the device round verifies all K or forces 0 accepted"
                        )
                elif nv > kv:
                    raise ValueError(f"row {i}: {nv} valid drafts of a block verified at k={kv}")
                rows.append((i, p, pos, p if row_of is None else row_of[p], nv))
            rt_ = None
            if rows and vpre:  # (one index tensor: logical row, runner row, position, valid drafts)
                rt_ = torch.tensor([(x[0], x[3], x[2], x[4]) for x in rows], dtype=torch.long)
                X[rt_[:, 1]] = tokens[rt_[:, 0]].long().clamp(min=0)
                base[rt_[:, 1]] = rt_[:, 2]
                force[rt_[:, 1]] = torch.where(rt_[:, 3] > 0, -1.0, 0.0)
            elif rows:
                ii, rr = torch.tensor([x[0] for x in rows]), torch.tensor([x[3] for x in rows])
                X[rr] = tokens[ii].long().clamp(min=0)
                base[rr] = torch.tensor([x[2] for x in rows])
                force[rr] = torch.tensor([-1.0 if x[4] > 0 else 0.0 for x in rows])
            if _prebind_park_on():
                parked = self.inprog.parked() if _idle_park_on() and getattr(self, "inprog", None) is not None else {}
                parked = {**parked, **prebound_parked(getattr(self, "pp", None))}
                if parked:
                    park_idle_rows(base, [x[3] for x in rows], parked, row_of)
            elif _idle_park_on() and getattr(self, "inprog", None) is not None:
                park_idle_rows(base, [x[3] for x in rows], self.inprog.parked(), row_of)
            if lazy_kk is not None:
                (HLP.fill_block if vpre or HLP.on("FILL") else LZ.fill_block)(
                    X, [x[:4] for x in rows if x[1] in lz_users], self.spec_drafts, nv_l, n
                )
            trimmed = [
                (x[1], x[4]) for x in rows if 0 < x[4] < kv
            ]  # (user, valid drafts): a row whose offer the scheduler cut (context room): natural accept, X beyond nv is the plugin's filler
            if (
                getattr(runner, "s2", None) is not None
            ):  # spec2 Stage B: the drafts each runner row really carries (the rest is filler)
                nvr = torch.zeros(B, dtype=torch.long)
                if rt_ is not None:
                    nvr[rt_[:, 1]] = rt_[:, 3]
                else:
                    for x in rows:
                        nvr[x[3]] = int(x[4])
                runner.spec2_nv = nvr
            rows = [x[:4] for x in rows]
            ok_l, has_l = self.spec_ok.tolist(), self.spec_has.tolist()
            need_ = {p: int(tok0[i]) for i, p, pos, _ in rows if ok_l[p] and not has_l[p]}
            if AS.TL:
                AS.tl_mark("sv_enter", t_enter)
            if need_:
                self._spec_seed_active(
                    [(p, pos, int(tok0[i])) for i, p, pos, _ in rows], need_, draft=False
                )  # (safety net: propose_draft_tokens seeds before a request's first verify; the round below drafts, so from the taps only the ring rows are written)
                if AS.TL:
                    AS.tl_mark("sv_seeded")
            cfg = None
            sp = sampling_params
            if sp is not None:
                samp = VS.row_sampling(sp, W)
                hot = [(i, p, r) for i, p, pos, r in rows if not VS.row_is_greedy(samp[0][i], samp[1][i])]
                if hot:
                    if runner.samp is None:
                        raise ValueError(
                            "temperature > 0 needs the in-trace sampler (DSV41_INTRACE_SAMPLE=1, the default); max_device_top_k=1 selects host sampling otherwise"
                        )
                    # per runner row (n block rows per user: SpecRunner repeats the entry, every block row draws its own uniform): the request's parameters and generator; idle rows are greedy
                    temps, ks, ps, gens = [0.0] * B, [0] * B, [1.0] * B, [self.rng] * B
                    for i, p, r in hot:
                        temps[r], ks[r], ps[r], gens[r] = samp[0][i], samp[1][i], samp[2][i], self._gen_for(p)
                    cfg = dict(temperature=temps, top_k=ks, top_p=ps, gens=gens)
                    self.spec_stats["sampled_rows"] = self.spec_stats.get("sampled_rows", 0) + len(hot)
            if cfg is None and rows and runner.split_tail and runner.samp is not None and SRV.gsplit_on():
                cfg = SRV.greedy_cfg(self, B)  # (DSV41_SRV292_GSPLIT: the all-greedy round takes the split round)
                self.spec_stats["gsplit_rounds"] = self.spec_stats.get("gsplit_rounds", 0) + 1
            if os.environ.get("DSV41_VLLM_SPEC_LOG_ROUNDS") == "1":
                logger.info(
                    f"SPECROUND k={kv} n={n} bucket={runner.bucket_for(int(base.max()) + n + 1) if hasattr(runner, 'bucket_for') else None} "
                    f"rows(logical,user,pos,runner_row,nv)={[(i, p, pos, r, nv_l[i]) for i, p, pos, r in [x[:4] for x in rows]]} force={force.tolist()} base={base.tolist()} X={X.tolist()}"
                )
            if (
                os.environ.get("DSV41_VLLM_SPEC_ABCOMPARE") == "1"
                and self.spec_adapt is not None
                and rows
                and not getattr(self, "_ab_done", False)
                and int(base.max()) >= int(os.environ.get("DSV41_VLLM_SPEC_ABCOMPARE_MINPOS", "60000"))
            ):
                self._ab_done = True
                self._ab_compare(tokens, base, rows)
            gpk = None
            so_prov = grammar_bitmask if SO.is_provider(grammar_bitmask) else None
            so_pre = None
            if so_prov is not None:
                gpk, so_pre = self._specso_plan(so_prov, runner, rows, X, nv_l, B, n)
            elif grammar_bitmask is not None:
                t_gm = time.perf_counter()
                gpk = self._grammar_for_runner(grammar_bitmask, runner, rows, nv_l, B, n)
                if gpk is not None:
                    self.spec_stats["masked_rounds"] = self.spec_stats.get("masked_rounds", 0) + 1
                    self.spec_stats["perm_ms"] = self.spec_stats.get("perm_ms", 0.0) + 1e3 * (
                        time.perf_counter() - t_gm
                    )
            if host1.GC.active:
                host1.GC.pre_round()  # (a one-time GC freeze outside the timed round: the adaptive-k table must not see it)
        t0 = time.perf_counter()
        runner.sample_cfg = cfg  # None = greedy rows (the traced sampler then holds / gets greedy parameters)
        if (
            getattr(runner.dec, "cap", None) is not None
        ):  # a row whose offer was cut (0 < nv < kv): never accept the filler beyond its valid drafts (no reseed of the drafter afterwards)
            cut = [(x[3], int(nv_l[x[0]])) for x in rows if 0 < int(nv_l[x[0]]) < kv]
            if cut:
                cap = torch.full((B,), 99.0)
                for r_, nv_ in cut:
                    cap[r_] = float(nv_)
                runner.accept_cap = cap
            else:
                runner.accept_cap = None
        if so_pre:
            runner.accept_cap = SO.merge_caps(runner.accept_cap, so_pre, rows, B)
        runner.grammar_packed = gpk  # None = the unmasked rounds; else the masked trace S (DSV41_STRUCTURED_SPEC=1)
        try:
            a, mm, d = runner._round(X, base, force, lazy_tail=runner.split_tail)
        finally:
            runner.sample_cfg = None
            runner.grammar_packed = None
            runner.spec2_nv = None
        t1 = time.perf_counter()
        lazy = (
            d is None
        )  # (split tail: a / mm are in, the drafter of trace B2 still runs: its drafts / confidences are collected by ``_resolve_tail``)
        if lazy:
            self._tail_pending = dict(
                runner=runner,
                kv=kv,
                t0=t0,
                t1=t1,
                ms=host1.GC.round_ms(t0, t1),
                bucket=None if runner is base_runner else Ub,
                pp=None if not rows else torch.tensor([x[1] for x in rows]),
                rr=None if not rows else torch.tensor([x[3] for x in rows]),
            )
        elif self.spec_adapt is not None:
            self.spec.note_round(kv, host1.GC.round_ms(t0, t1), bucket=None if runner is base_runner else Ub)
        self.timing["decode"] = t1 - t0
        self._calls["decode"] += 1
        if rows:
            pp, rr = torch.tensor([x[1] for x in rows]), torch.tensor([x[3] for x in rows])
            pos_t, m_t = torch.tensor([x[2] for x in rows]), mm[rr].long()
            if os.environ.get("DSV41_VLLM_SPEC_LOG_ROUNDS") == "1":
                logger.info(
                    f"SPECROUND result accepted={m_t.tolist()} next_tokens={a[rr, m_t].tolist()} first_argmax={a[rr, 0].tolist()}"
                )
            if int((pos_t + m_t).max()) >= self.book.tok.shape[1]:
                raise ValueError(
                    f"position {int((pos_t + m_t).max())} exceeds the history capacity {self.book.tok.shape[1]}"
                )
            for j in range(n):  # fed to the model: the committed token and the accepted drafts
                sel = m_t >= j
                if bool(sel.any()):
                    self.book.tok[pp[sel], pos_t[sel] + j] = X[rr[sel], j].to(torch.int32)
            self.book.n[pp] = pos_t + m_t + 1
            self._apc_dec_poll(pp.tolist())
            if not lazy:
                self.spec_drafts[pp] = d[rr, :K].to(torch.int32)
            if self.spec_adapt is not None:
                if not lazy and runner.conf is not None:
                    self.spec_conf[pp] = runner.conf[rr].float()
                for (
                    p_,
                    nv_,
                ) in (
                    trimmed
                ):  # a device accept beyond the offered count (a filler token equal to the model's choice) would leave the drafter ahead of the plugin: reseed that row
                    if int(mm[p_ if row_of is None else row_of[p_]]) > nv_:
                        logger.warning(
                            f"DSV4.1 spec: user {p_} accepted {int(mm[p_])} > offered {nv_} drafts: reseeding"
                        )
                        self.spec_has[p_] = False
            self.spec_last[pp] = a[rr, m_t]
            self.spec_has[pp] = self.spec_ok[pp]
            self.spec_stats["accepted"] += int(m_t.sum())
            ver = force[rr] < 0  # a verified row (not the forced single-token first round of a request)
            self.spec_stats["acc_verified"] = self.spec_stats.get("acc_verified", 0) + int(m_t[ver].sum())
            self.spec_stats["rows_verified"] = self.spec_stats.get("rows_verified", 0) + int(ver.sum())
        self.spec_stats["rounds"] += 1
        self.spec_stats["rows"] += len(rows)
        st = self._sstat_dict()
        st["n"] += 1
        st["t"] += t1 - t0
        if os.environ.get("DSV41_QW292_STATS", "0") == "1":
            # per-trace round time and live rows (diagnostics): key (users per mesh row of the trace, k)
            bk_ = st.setdefault("qw", {}).setdefault((Ub, kv), [0, 0.0, 0])
            bk_[0] += 1
            bk_[1] += t1 - t0
            bk_[2] += len(rows)
        st["pre"] += t0 - t_enter
        if st["p1"] is not None and t_enter - st["p1"] < 2.0:
            st["pv"] += t_enter - st["p1"]
        if st["last"] is not None and t0 - st["last"] < 2.0:
            st["g"] += t0 - st["last"]
        st["last"] = t1
        every = int(os.environ.get("DSV41_VLLM_STATS_EVERY", "256"))
        if every > 0 and st["n"] % every == 0:
            ss = self.spec_stats
            logger.info(
                f"DSV4.1 spec stats over {st['n']} rounds: round {1e3 * st['t'] / st['n']:.1f} ms, between rounds {1e3 * st['g'] / st['n']:.1f} ms (adapter: verify pre {1e3 * st['pre'] / st['n']:.2f} + post {1e3 * st['post'] / st['n']:.2f}, propose {1e3 * st['prop'] / st['n']:.2f} ms per round; plugin: verify-return -> propose {1e3 * st['rp'] / st['n']:.2f}, propose-end -> next verify {1e3 * st['pv'] / st['n']:.2f} ms per round), "
                f"{ss['accepted'] / max(ss['rows'], 1):.2f} accepted drafts per row-round, {ss.get('acc_verified', 0) / max(ss.get('rows_verified', 0), 1):.3f} per VERIFIED row-round ({ss.get('rows_verified', 0)} of {ss['rows']} row-rounds; the others are the forced single-token first round of a request) (k={K if self.spec_adapt is None else 'adaptive k rounds ' + str(dict(sorted(self.spec.k_hist.items(), key=lambda kv_: str(kv_[0])))) + ' chosen ' + str(dict(sorted(self.choose_hist.items(), key=lambda kv_: str(kv_[0]))))}; cumulative since start; rounds per bucket {dict(self.spec_bucket_calls)}; sampled rows {ss.get('sampled_rows', 0)}, masked (grammar) rounds {ss.get('masked_rounds', 0)}"
                + (f", greedy split rounds {ss['gsplit_rounds']}" if ss.get("gsplit_rounds") else "")
                + ")"
            )
            if ss.get("tail_resolved"):
                logger.info(
                    f"DSV4.1 split tail (cumulative): {ss['tail_resolved']} lazy rounds, host waited for the drafter {ss.get('tail_waited_ms', 0.0) / ss['tail_resolved']:.2f} ms per round (drafter estimate {getattr(self, '_drafter_ms', None)} ms)"
                )
            if hostopt.on("PREFETCH"):
                pfs = hostopt.PF.st
                logger.info(
                    f"DSV4.1 feed prefetch (cumulative): submitted {pfs['submit']}, hit {pfs['hit']}, miss {pfs['miss']}, stale {pfs['stale']}, skipped {pfs['skipped']}, errors {pfs['err']}; "
                    f"helper {pfs['job_ms'] / max(pfs['submit'], 1):.2f} ms per job, round thread waited {pfs['wait_ms'] / max(pfs['submit'], 1):.3f} ms per job"
                )
            if st.get("qw"):
                logger.info(
                    "DSV4.1 qw292 rounds per trace (Ub, k): "
                    + "; ".join(
                        f"{u_},{k_}: {n_} rounds {1e3 * t_ / n_:.2f} ms {r_ / n_:.2f} live rows"
                        for (u_, k_), (n_, t_, r_) in sorted(st["qw"].items())
                    )
                )
                st["qw"] = {}
            st.update(n=0, t=0.0, g=0.0, pre=0.0, post=0.0, prop=0.0, rp=0.0, pv=0.0)
            if ss.get("masked_rounds"):
                ms = [getattr(r.dec, "mask_stats", None) for r in self._spec_runners() + self._bucket_runners()]
                ms = [m for m in ms if m]
                tot = (
                    {k: sum(m[k] for m in ms) for k in ("calls", "skipped", "partial", "full", "shards", "ms")}
                    if ms
                    else {}
                )
                if tot.get("calls"):
                    logger.info(
                        f"DSV4.1 grammar mask (cumulative): {ss['masked_rounds']} masked rounds, permute {ss.get('perm_ms', 0.0) / ss['masked_rounds']:.2f} ms/round, "
                        f"draft masks (DSV41_SPECSO, under trace A) {ss.get('so_ms', 0.0) / max(ss.get('so_rounds', 0), 1):.2f} ms/round, upload {tot['ms'] / tot['calls']:.2f} ms/round "
                        f"(unchanged-skipped {tot['skipped']}, partial {tot['partial']}, full {tot['full']}; device shards written {tot['shards'] / tot['calls']:.1f} per round of {int(os.environ.get('DSV41_MASK_SHARDS', '32'))}; mode {os.environ.get('DSV41_MASK_UPLOAD', 'diff')})"
                    )
        out = torch.zeros(W, n, dtype=torch.int32)
        if rows:
            out[torch.tensor([x[0] for x in rows])] = a.to(torch.int32)[rr]
        self.spec_bucket_calls[Ub] = self.spec_bucket_calls.get(Ub, 0) + 1
        st["ret"] = time.perf_counter()
        st["post"] += st["ret"] - t1
        ids_out = out.reshape(W, n)
        if lazy_kk is not None:
            LZ.attach_verified(ids_out, LZ.verified_block(X, rows, W, n))
            self.spec_stats["lazy_rounds"] = self.spec_stats.get("lazy_rounds", 0) + 1
        if so_prov is not None:
            ids_out = SO.attach_caps(ids_out, so_prov.caps)
        return VerifyOutput(spec_mode="argmax_ids", argmax_ids=ids_out)

    def _verify_block(self, tokens, start_pos, num_valid_drafts, sampling_params, lz_users, lazy_kk):
        """DSV41_HOSTLOOP_PREFEED: the block ``_spec_verify`` builds for ``lazy_kk`` (its pre, VPRE form), without its side effects and with the
        draft columns as the plugin sent them (the drafts come later: from the device for the ctrl, from the read-back for the host copy).
        -> dict, or None where the stock path must run (a row the verify rejects, a row that needs seeding, a bucket reroute, no lazy k).
        """
        W, n = int(tokens.shape[0]), int(tokens.shape[1])
        K = self.spec.k
        if n != K + 1 or not lz_users or lazy_kk is None:
            return None
        nv_l = num_valid_drafts.reshape(-1).tolist()
        sp_l = start_pos.reshape(W, -1)[:, 0].tolist()
        kk_, ph_ = int(lazy_kk), self.slots.phys
        nv_l = [(min(int(x), kk_) if int(x) > 0 else 0) if ph_[i] in lz_users else x for i, x in enumerate(nv_l)]
        base_runner = self.spec
        kv = K
        if self.spec_adapt is not None:
            kv, base_runner = self.spec.runner_for(max([nv for nv, pos in zip(nv_l, sp_l) if pos >= 0] or [0]))
            n = kv + 1
            tokens = tokens[:, :n]
        runner, Ub = base_runner, self.U
        if self.spec_buckets:
            need = VS.pick_bucket(self.slots.users_needed(self.U), sorted(self.spec_buckets) + [self.U])
            if need < self.U:
                runner, Ub = self.spec_buckets[need], need
        elif self.spec_bucket_sets:
            need = self._load_bucket()
            if need is not None:
                from models.demos.blackhole.deepseek_v41_flash.tt.spec_adapt import bucket_route

                rs_ = self.spec_bucket_sets[need]
                kb = bucket_route(rs_, kv)
                if kb is None:
                    return None
                if kb != kv:
                    kv = kb
                    n = kv + 1
                    tokens = (
                        tokens[:, :n]
                        if tokens.shape[1] >= n
                        else torch.nn.functional.pad(tokens, (0, n - tokens.shape[1]))
                    )
                runner, Ub = rs_[kv], need
        B = VS.MESH_ROWS * Ub if runner is not base_runner else self.B
        row_of = None if runner is base_runner else {int(q): r for r, q in enumerate(runner.phys.tolist())}
        X = torch.zeros(B, n, dtype=torch.long)
        base = torch.zeros(B, dtype=torch.long)
        force = torch.zeros(B)
        rows = []
        live = self.slots.live
        for i in range(W):
            pos = sp_l[i]
            if pos < 0:
                continue
            p = ph_[i]
            if p not in live:
                return None
            nv = int(nv_l[i])
            if self.spec_adapt is None:
                if nv not in (0, K):
                    return None
            elif nv > kv:
                return None
            rows.append((i, p, pos, p if row_of is None else row_of[p], nv))
        nvr = None
        if rows:
            rt_ = torch.tensor([(x[0], x[3], x[2], x[4]) for x in rows], dtype=torch.long)
            X[rt_[:, 1]] = tokens[rt_[:, 0]].long().clamp(min=0)
            base[rt_[:, 1]] = rt_[:, 2]
            force[rt_[:, 1]] = torch.where(rt_[:, 3] > 0, -1.0, 0.0)
        if _prebind_park_on():
            parked = self.inprog.parked() if _idle_park_on() and getattr(self, "inprog", None) is not None else {}
            parked = {**parked, **prebound_parked(getattr(self, "pp", None))}
            if parked:
                park_idle_rows(base, [x[3] for x in rows], parked, row_of)
        elif _idle_park_on() and getattr(self, "inprog", None) is not None:
            park_idle_rows(base, [x[3] for x in rows], self.inprog.parked(), row_of)
        trimmed = [(x[1], x[4]) for x in rows if 0 < x[4] < kv]
        if getattr(runner, "s2", None) is not None:
            nvr = torch.zeros(B, dtype=torch.long)
            if rows:
                nvr[rt_[:, 1]] = rt_[:, 3]
        rows4 = [x[:4] for x in rows]
        ok_l, has_l = self.spec_ok.tolist(), self.spec_has.tolist()
        if any(ok_l[p] and not has_l[p] for _i, p, _pos, _r in rows4):
            return None  # (seeding before the round: device work of its own)
        cfg, hot_n = None, 0
        sp = sampling_params
        if sp is not None:
            samp = VS.row_sampling(sp, W)
            hot = [(i, p, r) for i, p, pos, r in rows4 if not VS.row_is_greedy(samp[0][i], samp[1][i])]
            if hot:
                if runner.samp is None:
                    return None
                temps, ks, ps, gens = [0.0] * B, [0] * B, [1.0] * B, [self.rng] * B
                for i, p, r in hot:
                    temps[r], ks[r], ps[r], gens[r] = samp[0][i], samp[1][i], samp[2][i], self._gen_for(p)
                cfg = dict(temperature=temps, top_k=ks, top_p=ps, gens=gens)
                hot_n = len(hot)
        if cfg is None and rows4 and runner.split_tail and runner.samp is not None and SRV.gsplit_on():
            cfg = SRV.greedy_cfg(self, B)
        return dict(
            W=W, n=n, kv=kv, B=B, Ub=Ub, runner=runner, base_runner=base_runner, row_of=row_of, X=X, base=base, force=force,
            rows=rows4, nv_l=nv_l, trimmed=trimmed, nvr=nvr, cfg=cfg, hot=hot_n, tokens_n=tokens, lz_users=lz_users, lazy_kk=lazy_kk,
        )  # fmt: skip

    def _pf_go(self):
        """DSV41_HOSTLOOP_PREFEED_ADAPT (default 1; 0 = feed every round): feed only while the host still waits for the drafter. The feed
        moves host work in front of the wait; once the host reaches the drafter's event after it ended (wait EMA below the margin
        DSV41_HOSTLOOP_PREFEED_MARGIN ms, default 0.15) that work lands on the device's idle time instead, so the rounds go back to the stock
        path until the wait could hold the feed again (wait EMA > feed cost EMA + margin). Chooses a path only: same values either way.
        """
        if os.environ.get("DSV41_HOSTLOOP_PREFEED_ADAPT", "1") != "1":
            return True
        m = float(os.environ.get("DSV41_HOSTLOOP_PREFEED_MARGIN", "0.15"))
        w = getattr(self, "_pf_wait_ema", None)
        if w is None:
            return True
        on = getattr(self, "_pf_on", True)
        on = w > m if on else w > (getattr(self, "_pf_cost_ema", None) or 0.7) + m
        self._pf_on = on
        if not on:
            self.spec_stats["prefeed_skipped"] = self.spec_stats.get("prefeed_skipped", 0) + 1
        return on

    def _klag_choose(self):
        """DSV41_HOSTLOOP_KLAG: the lazy offer's k chosen before the drafter's read-back, from the confidences already read (one round
        older than ``_resolve_tail``'s choice; same rule, same round-time table). Clears the offer so ``_resolve_tail`` keeps this k.
        """
        lo, self._lazy_offer = self._lazy_offer, None
        op = torch.tensor(lo)
        K = self.spec.k
        kk = self.spec.choose(
            self.spec_conf[op],
            torch.ones(len(lo), dtype=torch.bool),
            max_pos=int(self.book.n[op].max()) + K + 1,
            bucket=self._load_bucket(),
        )
        self.choose_hist[kk] = self.choose_hist.get(kk, 0) + 1
        self._lazy_kk = kk
        self.spec_stats["klag"] = self.spec_stats.get("klag", 0) + 1
        return kk

    def _prefeed_plan(self, tokens, start_pos, kwargs, ks=None):
        """DSV41_HOSTLOOP_PREFEED, before the drafter's event: the block of every k the lazy offer can choose, each runner's ctrl uploaded
        with the plugin's tokens and the drafts copied on the device from the pack the drafter writes (hostloop.prefeed_copy). -> {k: block}
        (the one ``_resolve_tail`` chooses is used by ``_spec_verify``), or None (stock path)."""
        pend = getattr(self, "_tail_pending", None)
        lo = getattr(self, "_lazy_offer", None)
        if (
            pend is None
            or (lo is None and ks is None)
            or kwargs.get("grammar_bitmask") is not None
            or self.spec_adapt is None
        ):
            return None
        src = pend["runner"]
        pack = getattr(src, "_tail_pack", None)
        if pack is None or pend["pp"] is None:
            return None
        lz = set(getattr(self, "_lazy_users", set()))
        src_row = dict(zip(pend["pp"].tolist(), pend["rr"].tolist()))
        plan, done = {}, {}
        for k in ks or self.spec.ks:
            blk = self._verify_block(
                tokens, start_pos, kwargs.get("num_valid_drafts"), kwargs.get("sampling_params"), lz, k
            )
            if blk is None:
                return None
            r = blk["runner"]
            if not getattr(r, "pf_ready", lambda: False)() or not HLP.prefeed_ok(
                r.dec.ctrl, pack, r.pf_params, r.U, blk["n"], src.U
            ):
                return None
            # (rows of every mesh row: source = the user's row in the drafter's runner, copy = its valid drafts when it is a lazy row)
            U_src, U_dst, n = src.U, r.U, blk["n"]
            params = torch.zeros(r.rows * U_dst, 2, dtype=torch.int32)
            for _i, p, _pos, rr in blk["rows"]:
                m = min(int(blk["nv_l"][_i]), n - 1) if p in lz else 0
                if m <= 0:
                    continue
                s = src_row.get(p)
                if s is None or s // U_src != rr // U_dst:
                    return None
                params[rr] = torch.tensor([s % U_src, m], dtype=torch.int32)
            key = id(r)
            if key in done:  # (two k's on one runner: a bucket that holds one k only)
                if not (torch.equal(done[key][0], blk["X"]) and torch.equal(done[key][1], blk["base"])):
                    return None
                plan[k] = blk
                continue
            done[key] = (blk["X"], blk["base"])
            plan[k] = (blk, r, params, pack, U_src)
        for k, v in list(plan.items()):
            if isinstance(v, tuple):
                blk, r, params, pack_, U_src = v
                r.pf_upload(blk["X"], blk["base"], params, pack_, U_src, src_runner=src)
                plan[k] = blk
        for blk in plan.values():
            blk["tokens"], blk["start_pos"] = tokens, start_pos
        return plan

    def _specso_plan(self, prov, runner, rows, X, nv_l, B, n):
        """DSV41_SPECSO: (deferred mask or None, caps before the round) of a verify whose plugin sent a mask provider. Masked round iff a live structured row
        is restricted now (the M1 / M2 rule); unrestricted rows only get caps."""
        if not getattr(runner, "mask_on", False):
            raise ValueError(
                "a grammar mask provider on a verify call, but DSV41_STRUCTURED_SPEC is off / the runner has no mask buffer"
            )
        drafts = SO.drafts_by_row(X, rows, nv_l, n)
        pre = prov.free_caps(drafts)
        gpk = None
        if prov.active_rows([x[0] for x in rows]):
            self.spec_stats["masked_rounds"] = self.spec_stats.get("masked_rounds", 0) + 1
            gpk = SO.mask_thunk(prov, drafts, rows, B, n, runner, self.spec_stats)
        return gpk, pre

    def _resolve_tail(self):
        """DSV41_SPLIT_TAIL=1: collect the drafts / confidences of the last verify round (trace B2, the drafter, ran while the host did its post-processing) and book the round time. Called at the top of
        every entry that reads or rewrites the drafter bookkeeping or enqueues device work of its own (propose, verify, seeding, prefill, release, plain decode).
        """
        pend = getattr(self, "_tail_pending", None)
        if pend is None:
            return
        self._tail_pending = None
        r = pend["runner"]
        tr0 = time.perf_counter()
        d = r.finish_tail()
        tr1 = time.perf_counter()
        waited = (
            tr1 - tr0 > 3e-4
        )  # (the host had to wait: the device finished at ~tr1, so tr1 - t1 is the drafter's duration)
        if pend["pp"] is not None:
            pp, rr = pend["pp"], pend["rr"]
            self.spec_drafts[pp] = d[rr, : self.spec.k].to(torch.int32)
            if self.spec_adapt is not None and r.conf is not None:
                self.spec_conf[pp] = r.conf[rr].float()
        if self.spec_adapt is not None:
            # the adaptive-k table holds FULL round times (verify + accept + draft, like the single trace): the drafter's share is measured when the host waited for it, else the last measured value
            dm = getattr(self, "_drafter_ms", None)
            if waited:
                x = 1e3 * (tr1 - pend["t1"])
                dm = x if dm is None else 0.8 * dm + 0.2 * x
                self._drafter_ms = dm
            ms = pend["ms"] + (dm if dm is not None else 0.0)
            self.spec.note_round(pend["kv"], ms, bucket=pend["bucket"])
        lo = getattr(self, "_lazy_offer", None)
        if lo is not None:
            # the k of the round that verifies these drafts, chosen now that their confidences are in (propose_draft_tokens did not know them)
            self._lazy_offer = None
            op = torch.tensor(lo)
            K = self.spec.k
            kk = K
            if self.spec_adapt is not None:
                kk = self.spec.choose(
                    self.spec_conf[op],
                    torch.ones(len(lo), dtype=torch.bool),
                    max_pos=int(self.book.n[op].max()) + K + 1,
                    bucket=self._load_bucket(),
                )
                self.choose_hist[kk] = self.choose_hist.get(kk, 0) + 1
            self._lazy_kk = kk
        self.spec_stats["tail_resolved"] = self.spec_stats.get("tail_resolved", 0) + 1
        x_ = 1e3 * (tr1 - tr0) if waited else 0.0  # (the drafter wait: what a prefeed can hide its work in)
        self._pf_wait_ema = x_ if getattr(self, "_pf_wait_ema", None) is None else 0.8 * self._pf_wait_ema + 0.2 * x_
        if waited:
            self.spec_stats["tail_waited_ms"] = self.spec_stats.get("tail_waited_ms", 0.0) + 1e3 * (tr1 - tr0)
        if HTL.ON:
            HTL.mark("rt")

    def _spec_addrs(self, r):
        """DEBUG: {name: (device-0 buffer address, shape)} of every device tensor the verify views / decoder of runner ``r`` and the model's own attention objects / pool / indexers hold."""
        import ttnn

        out = {}

        def grab(prefix, obj):
            for name, v in list(vars(obj).items()):
                if isinstance(v, ttnn.Tensor):
                    try:
                        out[f"{prefix}.{name}"] = (
                            ttnn.get_device_tensors(v)[0].buffer_address() if v.is_allocated() else None,
                            tuple(v.shape),
                        )
                    except Exception as e:  # noqa: BLE001
                        out[f"{prefix}.{name}"] = (f"err {e!r}"[:30], None)

        grab("dec", r.dec)
        for L, lv, _ in r.dec.layers:
            grab(f"view{L}", lv.attention)
            ix = getattr(lv.attention, "indexer", None)
            if ix is not None:
                grab(f"view{L}.idx", ix)
            a = self.m.attns.get(L) if hasattr(self.m.attns, "get") else self.m.attns[L]
            grab(f"model{L}", a)
            if getattr(a, "indexer", None) is not None:
                grab(f"model{L}.idx", a.indexer)
        grab("pool", self.m.pool)
        return out

    def _ab_logits_check(self, r, k, runner_rows):
        """DEBUG: host argmax of the logits row 0 of the users in ``runner_rows`` (every column shard read back) against the device ``sample_global`` result of the same round and against a second run of that op
        on the same logits tensor."""
        import ttnn

        lg = r.dec.dbg_logits
        cols, shard = r.cols, 129280 // r.cols
        out = []
        again = r.dec.head.sample_global(lg, r.dec.mesh_config, r.dec.ccl)
        for q in runner_rows:
            mr = q // r.U
            row = (q % r.U) * r.n
            parts = [
                ttnn.to_torch(ttnn.get_device_tensors(lg)[mr * cols + c]).float().reshape(r.U * r.n, -1)[row]
                for c in range(cols)
            ]
            full = torch.cat(parts)
            top = full.topk(3)
            shard_len = parts[0].shape[0]
            out.append(
                dict(
                    user_row=q,
                    host_argmax=int(top.indices[0]),
                    host_top3=[(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)],
                    shard_len=shard_len,
                    nan=bool(full.isnan().any()),
                    col_max=[round(float(p_.max()), 2) for p_ in parts],
                    col_arg=[int(p_.argmax()) for p_ in parts],
                    sample_global_again=int(
                        ttnn.to_torch(ttnn.get_device_tensors(again)[mr * cols]).reshape(-1).long()[row]
                    ),
                )
            )
        logger.info(f"ABCMP logits check k={k} (eager): {out}")

    def _ab_compare(self, tokens, base, rows):
        """DEBUG (DSV41_VLLM_SPEC_ABCOMPARE=1, once, the first round at a long position): the SAME block (column 0 of the step, drafts zero) through the eager verify of the k=5 runner, the k=3 runner and the k=5
        runner again, from the same state (compressor state snapshots restored in between): per layer, the stream rows of the first token of every participating user compared (cosine, max |diff|). The first layer
        where k=3 departs from k=5 by more than the k=5 run-to-run noise is where the k=3 runner differs."""
        X = torch.zeros(self.B, self.spec.n, dtype=torch.long)
        runner_rows = []
        for i, p, pos, r in rows:
            X[r, 0] = int(tokens[i, 0])
            runner_rows.append(r)
        self._ab_run(X, base, runner_rows)

    def _ab_run(self, X, base, runner_rows):
        import ttnn

        k_big = max(self.spec.ks)
        for k in sorted(self.spec.runners):
            r = self.spec.runners[k]
            now, was = self._spec_addrs(r), getattr(r, "_addr_capture", {})
            changed = {n: (was.get(n), now.get(n)) for n in set(now) | set(was) if was.get(n) != now.get(n)}
            logger.info(
                f"ABCMP buffer addresses of runner k={k}: {len(now)} tensors, {len(changed)} changed since the warm-up capture: {dict(sorted(changed.items())[:60])}"
            )
        res, eager_out, traced_out = [], [], []
        for k in (k_big, min(self.spec.ks), k_big):
            r = self.spec.runners[k]
            Xk = torch.zeros(self.B, r.n, dtype=torch.long)
            Xk[:, 0] = X[:, 0]
            r._ensure(base)
            r.set_bucket(r.bucket_for(int(base.max()) + r.n + 1))
            snaps = r.dec.snapshot_states()
            r.dec.dbg_store = []
            r.dec.set_force(0)
            r._feed(Xk, base)
            r.dec.forward()
            ttnn.synchronize_device(r.md)
            store, r.dec.dbg_store = r.dec.dbg_store, None
            self._ab_logits_check(r, k, runner_rows)
            ea, em, _ = r._readback(pack=r.dec.pack)
            eager_out.append((k, ea[runner_rows, 0].tolist()))
            if r.dec.top2 is not None:  # (DSV41_SPEC_TOP2=1 only)
                v2 = torch.cat(
                    [
                        ttnn.to_torch(ttnn.get_device_tensors(r.dec.top2)[row * r.cols]).reshape(r.U * r.n, -1)
                        for row in range(r.rows)
                    ]
                ).float()
                t2 = v2.topk(2, dim=-1).values.reshape(self.B, r.n, 2)
                logger.info(
                    f"ABCMP eager k={k} top1/top2 logit of row 0 per user row {[[round(float(t2[q, 0, 0]), 3), round(float(t2[q, 0, 1]), 3)] for q in runner_rows]}, "
                    f"rows 1..{r.n - 1} top1 {[[round(float(t2[q, j, 0]), 2) for j in range(1, r.n)] for q in runner_rows]}, nan in logits {bool(v2.isnan().any())}, shard width {v2.shape[1]}"
                )
            r.dec.restore_states(snaps)
            for _, sn in snaps:
                if sn is not None:
                    ttnn.deallocate(sn)
            r.set_bucket(None)
            res.append((k, store, r.n))
        for k in (k_big, min(self.spec.ks)):  # the captured traces from the same state
            r = self.spec.runners[k]
            Xk = torch.zeros(self.B, r.n, dtype=torch.long)
            Xk[:, 0] = X[:, 0]
            snaps = r.dec.snapshot_states()
            ta, tm, _ = r._round(Xk, base, torch.zeros(self.B))
            traced_out.append((k, ta[runner_rows, 0].tolist(), r.cur_bucket))
            r.dec.restore_states(snaps)
            for _, sn in snaps:
                if sn is not None:
                    ttnn.deallocate(sn)
        logger.info(f"ABCMP argmax of row 0 per user row: eager {eager_out} traced {traced_out}")
        (ka, sa, na), (kb, sb, nb), (kc, sc, nc) = res
        first = None
        for (tag, ta), (_, tb), (_, tc) in zip(sa, sb, sc):
            line = []
            for u_row in runner_rows:
                mr = u_row // self.U
                i_a, i_b = (u_row % self.U) * na, (u_row % self.U) * nb
                a, b, c = ta[mr][i_a], tb[mr][i_b], tc[mr][i_a]
                cos = lambda p, q: float((p * q).sum() / (p.norm() * q.norm()).clamp(min=1e-12))
                line.append(
                    (
                        round(cos(a, b), 5),
                        round(float((a - b).abs().max()), 3),
                        round(cos(a, c), 5),
                        round(float((a - c).abs().max()), 3),
                    )
                )
            logger.info(f"ABCMP {tag:12s} (cos k{ka}-k{kb}, maxdiff, cos k{ka}-k{ka}', maxdiff) per user row: {line}")
        logger.info("ABCMP done")

    def _sstat_dict(self):
        """Per-round timing accumulators of the spec stats line (cumulative between two log lines): round, gap between rounds, adapter pre / post / propose time, and the plugin's share of the gap split at
        the propose call (verify return -> propose start, propose end -> next verify start)."""
        return self.__dict__.setdefault(
            "_sstat",
            {
                "n": 0,
                "t": 0.0,
                "g": 0.0,
                "last": None,
                "pre": 0.0,
                "post": 0.0,
                "prop": 0.0,
                "rp": 0.0,
                "pv": 0.0,
                "ret": None,
                "p1": None,
            },
        )

    def _seed_items(self, extra):
        """Rows of a drafter seeding round: EVERY live user with a history (the replay writes the verify block of all rows: a user left out would get a dummy block at position 0). ``extra``
        {user: next token} of the rows that need seeding; every other live row continues from its last committed token (``spec_last``).
        """
        items = []
        for p in sorted(self.slots.live):
            n = int(self.book.n[p])
            if n == 0:
                continue
            if p in extra:
                first = int(extra[p])
            elif int(self.spec_last[p]) >= 0:
                first = int(self.spec_last[p])
            else:
                continue
            items.append((p, n, first))
        return items

    def _prefetch_next_feed(self, offer, ids, kk, lastd):
        """DSV41_HOSTOPT_PREFETCH=1: the block the plugin will build for the next verify is [committed token, offered drafts] of every offered row at position ``book.n`` (everything else idle). Hand it
        to the helper thread, which computes the host half of that round's feed while the engine schedules; ``SpecRunner._feed`` takes it only if the real block is identical (else computes as before).
        """
        try:
            if not (hostopt.on("ENGRAM") and hostopt.on("PACK")) or self.spec is None:
                return
            if self.spec_buckets or (self.spec_bucket_sets and self._load_bucket() is not None):
                hostopt.PF.st["skipped"] += 1  # (a load-trace bucket runner serves the round: not predicted)
                return
            if self.spec_adapt is not None:
                kv, runner = self.spec.runner_for(kk)
            else:
                kv, runner = self.spec.k, self.spec
            if (
                getattr(runner.dec, "dev_rows", None) is not None
                or runner.phys is not None
                or runner.m.host_rows is None
            ):
                return
            n, B = kv + 1, runner.B
            if n != runner.n or ids.shape[1] < kv:
                return
            X = torch.zeros(B, n, dtype=torch.long)
            base = torch.zeros(B, dtype=torch.long)
            last, nn = lastd, self.book.n
            for i, p in offer:
                X[p, 0] = int(last[i])
                X[p, 1:] = ids[i, :kv].long()
                base[p] = int(nn[p])
            if _prebind_park_on():
                parked = self.inprog.parked() if _idle_park_on() and getattr(self, "inprog", None) is not None else {}
                parked = {**parked, **prebound_parked(getattr(self, "pp", None))}
                if parked:
                    park_idle_rows(base, [p for _, p in offer], parked)
            elif _idle_park_on() and getattr(self, "inprog", None) is not None:
                park_idle_rows(base, [p for _, p in offer], self.inprog.parked())
            hostopt.PF.submit(runner, X, base)
        except Exception as e:  # noqa: BLE001  (an optimisation hint must never fail the step)
            hostopt.PF.st["err"] += 1
            logger.warning(f"DSV4.1 prefetch hint failed: {e!r}")

    def propose_draft_tokens(self, num_drafts, committed_tokens, committed_positions, accepted_counts, hidden=None):
        """Hand out the drafts of the last round / seeding. A row is offered drafts only if it is inside the speculative range (ISL <= DSV41_VLLM_SPEC_ISL_MAX) and the token its drafts continue is the
        token the plugin committed. A row whose drafter state is not current (its prefill just finished, a draftless ordinary decode step, a mismatch) is SEEDED here (from its prefill's taps, else a replay of its last 128 tokens through
        the captured verify trace), so its first decode step is a real verify, not a forced single-token round."""
        from vllm_tt_plugin.spec_decode import DraftOutput

        # DSV41_LAZY_DRAFT=1: while the drafter of the last verify (trace B2) still runs, the offer is decided from what the host already has (committed token == the drafter's seed token) and answered with
        # placeholder drafts; the real drafts are read back at the next verify (or at any other entry that needs them). A proposal that needs seeding replays through the device: not lazy.
        lazy_ok = bool(self.lazy_draft and getattr(self, "_tail_pending", None) is not None)
        if not lazy_ok:
            self._resolve_tail()
            self._flush_keys("draft seeding")  # (a replay seeding reads the decode key slab)
        t_prop = time.perf_counter()
        K = self.spec.k
        W = int(committed_tokens.shape[0])
        ids = torch.zeros(W, int(num_drafts), dtype=torch.int32)
        nv = torch.zeros(W, dtype=torch.int32)
        offer, need, lastd = [], {}, {}
        cpos, ctok, cnt = committed_positions[:, 0].tolist(), committed_tokens.tolist(), accepted_counts.tolist()
        ok_l, has_l, last_l, n_l = (
            self.spec_ok.tolist(),
            self.spec_has.tolist(),
            self.spec_last.tolist(),
            self.book.n.tolist(),
        )
        for i in range(W):
            if cpos[i] < 0:
                continue
            p = self.slots.phys[i]
            if p not in self.slots.live:
                continue
            last = int(ctok[i][int(cnt[i]) - 1])
            lastd[i] = last
            if last < 0:
                continue
            if not ok_l[p]:
                self.spec_last[p] = last  # (kept for a later reseed of the other rows)
                continue
            if has_l[p] and last == int(last_l[p]):
                offer.append((i, p))
                continue
            if has_l[p]:
                logger.warning(
                    f"DSV4.1 spec: row {i} (user {p}) committed token {last} != the drafter's {int(last_l[p])}: reseeding"
                )
            if int(n_l[p]) > 0:
                need[p] = last
                offer.append((i, p))
        if need and lazy_ok:
            lazy_ok = False
            self._resolve_tail()
            self._flush_keys("draft seeding")
        if lazy_ok and offer:
            ids, nv = LZ.placeholder_offer(W, num_drafts, offer, K)
            self._lazy_users = getattr(self, "_lazy_users", set()) | {x[1] for x in offer}
            self._lazy_offer = sorted(self._lazy_users)
            self.spec_stats["lazy_proposals"] = self.spec_stats.get("lazy_proposals", 0) + 1
            st = self._sstat_dict()
            if st["ret"] is not None and t_prop - st["ret"] < 2.0:
                st["rp"] += t_prop - st["ret"]
            st["p1"] = time.perf_counter()
            st["prop"] += st["p1"] - t_prop
            return DraftOutput(draft_token_ids=ids, num_valid=nv)
        if lazy_ok:  # (nothing offered: nothing to be lazy about; the drafts of this round are still collected)
            self._resolve_tail()
        if need:
            self._spec_seed_active(self._seed_items(need), need)
            offer = [
                x for x in offer if bool(self.spec_ok[x[1]])
            ]  # (rows that could not be seeded safely now decode plain)
        if offer:
            oi, op = torch.tensor([x[0] for x in offer]), torch.tensor([x[1] for x in offer])
            ids[oi, :K] = self.spec_drafts[op]
            kk = K
            if self.spec_adapt is not None:
                # adaptive verification length: ONE k for the whole next round (the device block has one width), from the confidence of the drafts of the offered rows and the profiled round times
                pos_hi = int(self.book.n[op].max()) + K + 1
                kk = self.spec.choose(
                    self.spec_conf[op],
                    torch.ones(len(offer), dtype=torch.bool),
                    max_pos=pos_hi,
                    bucket=self._load_bucket(),
                )
                self.choose_hist[kk] = self.choose_hist.get(kk, 0) + 1
            nv[oi] = min(kk, int(num_drafts))
        if offer and hostopt.on("PREFETCH"):
            self._prefetch_next_feed(offer, ids, kk, lastd)
        st = self._sstat_dict()
        if st["ret"] is not None and t_prop - st["ret"] < 2.0:
            st["rp"] += t_prop - st["ret"]
        st["p1"] = time.perf_counter()
        st["prop"] += st["p1"] - t_prop
        return DraftOutput(draft_token_ids=ids, num_valid=nv)

    def warmup_model_decode(self, *args, **kwargs):
        """Optional synthetic warm-up (DSV41_VLLM_WARMUP_ISL tokens, one request): compiles the prefill chunk programs and the decode trace before the first request.
        Skipped by default: with the ISL unknown it would capture a prefill trace for the wrong S_pad."""
        isl = int(os.environ.get("DSV41_VLLM_WARMUP_ISL", "0"))
        if self._warm or isl <= 0 or not kwargs.get("enable_trace", True) or self.spec is not None:
            return
        self._warm = True
        t0 = time.perf_counter()
        sp = type("SP", (), {"temperature": [0.0], "top_k": [1], "enable_log_probs": [False]})()
        toks = torch.randint(1000, 100000, (1, isl), dtype=torch.int32)
        first = self.prefill_forward(toks, prompt_lens=[isl], empty_slots=[0], enable_trace=True, sampling_params=sp)
        self.decode_forward(first.reshape(1, 1), torch.tensor([isl]), sampling_params=sp, enable_trace=True)
        self.release_request(0)
        logger.info(f"DSV4.1 vLLM warm-up (ISL {isl}) took {time.perf_counter() - t0:.1f} s")
