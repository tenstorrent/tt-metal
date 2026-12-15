# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Traced-vs-eager numerical equivalence for ``TtPrefillRuntime.prefill_chunk`` (#55126).

The llama4 query temperature is invisible to the existing coverage. Suppressing it moves the traced
reference gate's asserted layers from 0.989719 to 0.981986, against a 0.96 bar, so that test passes
with the bug present; it asserts layers 0..10 and the temperature compounds with depth. So this test
measures its own sensitivity. Three passes on one traced runtime into disjoint KV slots -- traced,
eager, and eager with the temperature suppressed -- and the control is asserted first.

Six chunks (30,720 tokens): chunk 0's scale is exactly 1.0, chunk 2 is the first uniform non-unity
value and chunk 5 a second, and two distinct values separate "refreshed per chunk" from "built once".

The comparison is the KV cache, since on a single rank prefill_chunk returns no activation. Layer 0
is temperature-independent and acts as the control for whether the two paths agree at all.

test_ml4_prefill_chunk_traced_matches_eager runs the same traced-vs-eager comparison for Mistral Large 4 on its 4x4
pipeline stages with real weights, byte for byte, with a determinism repeat (see its section below).
"""
import gc
import math
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.mistral_small_4_config import MistralSmall4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS
from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_tp0, unrotate_cache_layer
from tt_py_test_utils_common.utils_for_testing import comp_pcc

CHUNK = PREFILL_CHUNK_TOKENS  # 5120

# Six chunks = 30,720 tokens. See the module docstring for why fewer proves nothing.
N_CHUNKS = 6
TOTAL_LEN = N_CHUNKS * CHUNK

# Disjoint user slots: compile() and capture_trace() both write real KV into slot 0.
SLOT_WARMUP = 0  # written by compile() / capture_trace()'s warm forwards; never compared
SLOT_TRACED = 1
SLOT_EAGER = 2
SLOT_CONTROL = 3  # eager with the temperature suppressed; the sensitivity control
NUM_USERS = 4

# An agreement bar, not an accuracy bar: traced and eager run the same ops on the same device and
# measure exactly 1.000000. 0.999 leaves room for a bf8 tie, not for a bug.
TRACED_VS_EAGER_KV_PCC = 0.999


def _packed_metadata_msg(mesh_device, slot_id: int, actual_start: int, actual_end: int) -> ttnn.Tensor:
    """The packed [1,1,1,3] uint32 record the traced path reads on-device.

    In serving this comes off the H2D socket; prefill_chunk only copies it into its own persistent
    buffer, so any tensor of this shape works and the test needs no socket. Words are
    (slot_id, actual_start, actual_end).
    """
    return ttnn.from_torch(
        torch.tensor([slot_id, actual_start, actual_end], dtype=torch.int64).reshape(1, 1, 1, 3),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _chunk_token_ids(num_chunks: int, vocab_size: int) -> list[list[int]]:
    """Deterministic in-vocab ids. No golden is needed or wanted: every comparison here is device
    against device, so the ids only have to be identical across passes and legal for the embedding."""
    g = torch.Generator().manual_seed(55126)
    ids = torch.randint(0, vocab_size, (num_chunks * CHUNK,), generator=g, dtype=torch.int64)
    return [ids[c * CHUNK : (c + 1) * CHUNK].tolist() for c in range(num_chunks)]


def _read_slots(
    kvpe_cache, mesh_device, sp: int, slots: list[int], num_layers: int, seq_len_cache: int
) -> list[list[torch.Tensor]]:
    """Per-layer KV for each requested slot, un-rotated out of the block-cyclic device layout and
    trimmed to the tokens actually written. Slot layout is user-major (``slot * num_layers + layer``),
    the same linearisation ``update_padded_kv_cache`` computes on device.

    Takes every slot at once because gather_cache_tp0 composes the WHOLE cache off the device: one
    gather for three slots instead of three gathers of the same unchanged cache.
    """
    cache_full = gather_cache_tp0(kvpe_cache.storage, mesh_device)
    pos = blockcyclic_positions(sp, CHUNK, seq_len_cache)
    return [
        [unrotate_cache_layer(cache_full[slot * num_layers + i], pos, TOTAL_LEN) for i in range(num_layers)]
        for slot in slots
    ]


def _per_layer_pcc(a: list[torch.Tensor], b: list[torch.Tensor]) -> dict[int, float]:
    out = {}
    for i, (x, y) in enumerate(zip(a, b)):
        _, pcc = comp_pcc(x, y)
        out[i] = float(pcc)
    return out


def _expected_scale(pos: int) -> float:
    beta = MistralSmall4Config.LLAMA4_SCALING_BETA
    orig_max = MistralSmall4Config.ROPE_SCALING_ORIGINAL_MAX_POSITION_EMBEDDINGS
    return 1.0 + beta * math.log(1.0 + pos // orig_max)


def _build(
    mesh_device, hf_config, weight_cache_path, num_layers, num_links, use_trace, model="mistral_small_4", **stage
):
    """Build a runtime through the production adapter rather than assembling TtPrefillRuntimeConfig
    here, so this test exercises the same construction serving does and does not drift from it.
    ``stage`` overrides PrefillRunParams fields (a pipeline rank's layer range, window, users, axes)."""
    adapter = get_adapter(model)
    fields = dict(
        mesh_shape=tuple(mesh_device.shape),
        num_layers=num_layers,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=TOTAL_LEN,
        chunk_size=CHUNK,
        num_users=NUM_USERS,
        capacity_factor=8,  # PREFILL_CAPACITY_FACTOR default; 1 undersizes the MoE dispatch buffers
        num_links=num_links,
        gate_mode_name=adapter.default_gate_mode,
        # Load-bearing for a traced single-rank build: False runs the forward into norm + lm_head, whose
        # readback records an event, which is illegal inside a capture.
        kv_only_last_layer=True,
        weight_cache_path=weight_cache_path,
        use_trace=use_trace,
    )
    fields.update(stage)
    params = PrefillRunParams(**fields)
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    kv_caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    return runtime, kv_caches


def _run_traced(runtime, kv_caches, mesh_device, token_ids, slot):
    for c, ids in enumerate(token_ids):
        msg = _packed_metadata_msg(mesh_device, slot, c * CHUNK, (c + 1) * CHUNK)
        # Real ints and the packed message, as prefill_runner._compute_and_send calls it. The traced
        # path reads the scalars on-device; the host ints select this chunk's query-scale buffer.
        runtime.prefill_chunk(
            runtime.make_chunk_input(ids),
            kv_caches,
            slot_id=slot,
            actual_start=c * CHUNK,
            actual_end=(c + 1) * CHUNK,
            request_id=c,
            metadata_msg=msg,
        )
        ttnn.deallocate(msg)
    ttnn.synchronize_device(mesh_device)


def _run_eager_reference(runtime, kv_caches, mesh_device, token_ids, slot):
    """Eager reference on a traced runtime, calling the model directly.

    prefill_chunk dispatches on config.use_trace, so a traced runtime cannot be its own eager
    reference through it. Mirrors prefill_chunk's eager branch, metadata unset so ttMLA takes its
    host-scalar path.
    """
    for c, ids in enumerate(token_ids):
        inp = runtime.make_chunk_input(ids)
        runtime.model.forward(
            inp,
            kv_caches.kvpe,
            actual_isl=CHUNK,
            actual_start=c * CHUNK,
            actual_end=(c + 1) * CHUNK,
            cache_user_id=slot,
            index_kv_cache=kv_caches.index,
        )
        ttnn.deallocate(inp)
    ttnn.synchronize_device(mesh_device)


# 8 layers. The temperature reaches K/V only through the previous layer's attention, so its effect
# compounds then saturates: at 4 layers the control sits above the bar and the comparison cannot see
# a wrong temperature. 8 puts it 10x clear.
@pytest.mark.parametrize("num_layers", [8], ids=["L8"])
@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=MistralSmall4Config.FABRIC_PAYLOAD_SIZE,
                l1_small_size=768,
                trace_region_size=256 * 1024 * 1024,
            ),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["mistral_small_4"], indirect=True, ids=["mistral4"])
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Small 4 prefill requires Blackhole")
@pytest.mark.timeout(0)
def test_prefill_chunk_traced_matches_eager(
    variant, config_only, mesh_device, device_params, weight_cache_path, num_layers, num_links
):
    """Traced prefill_chunk must write the same KV as eager across 6 chunks (30,720 tokens).

    Three passes on one runtime so the leg pays one weight load: traced -> slot 1, eager -> slot 2,
    eager with _llama4_beta suppressed -> slot 3. Same weights and device state, so the only
    difference between slots 2 and 3 is the temperature.
    """
    if weight_cache_path is None:
        pytest.skip(f"pretrained weights unavailable (set {variant.ttnn_cache_env} + {variant.env_var})")
    assert num_layers >= 2, (
        "layer 0's KV is computed from the embeddings and is identical under any query temperature, "
        "so a 1-layer run cannot see the scale at all; layers >= 1 carry the signal"
    )

    hf_config = config_only
    hf_config.max_seq_len = TOTAL_LEN
    sp, tp = tuple(mesh_device.shape)
    # The fixture returns the cache root; the per-mesh files live under "{sp}x{tp}". Passing the root
    # makes TtPrefillRuntime report an incomplete cache.
    weight_cache_path = weight_cache_path / f"{sp}x{tp}"
    token_ids = _chunk_token_ids(N_CHUNKS, hf_config.vocab_size)

    for c in range(N_CHUNKS):
        lo, hi = c * CHUNK, (c + 1) * CHUNK - 1
        s_lo, s_hi = _expected_scale(lo), _expected_scale(hi)
        logger.info(
            f"chunk {c}: positions {lo}..{hi}  llama4 scale "
            f"{s_lo:.5f}..{s_hi:.5f}{'  (uniform)' if s_lo == s_hi else '  (mixed)'}"
        )

    runtime, kv_caches = _build(mesh_device, hf_config, weight_cache_path, num_layers, num_links, use_trace=True)
    try:
        runtime.compile(kv_caches)
        runtime.capture_trace(kv_caches)

        programs_after_capture = mesh_device.num_program_cache_entries()
        _run_traced(runtime, kv_caches, mesh_device, token_ids, SLOT_TRACED)
        # compile() warms the query-scale copy each traced call runs: a program compiled after the capture can land
        # on trace memory.
        new_programs = mesh_device.num_program_cache_entries() - programs_after_capture
        logger.info(f"programs cached at capture {programs_after_capture}, compiled by the traced calls {new_programs}")
        assert programs_after_capture > 0, "the program cache is off; the compile count below would be vacuous"
        assert new_programs == 0, f"{new_programs} program(s) compiled by the traced calls after the capture"
        _run_eager_reference(runtime, kv_caches, mesh_device, token_ids, SLOT_EAGER)

        betas = [layer.mla._llama4_beta for layer in runtime.model.layers]
        assert all(b is not None for b in betas), "llama_4_scaling_beta is not reaching ttMLA; the control is inert"
        for layer in runtime.model.layers:
            layer.mla._llama4_beta = None
        try:
            _run_eager_reference(runtime, kv_caches, mesh_device, token_ids, SLOT_CONTROL)
        finally:
            for layer, b in zip(runtime.model.layers, betas):
                layer.mla._llama4_beta = b

        traced, eager, control = _read_slots(
            kvpe_cache=kv_caches.kvpe,
            mesh_device=mesh_device,
            sp=sp,
            slots=[SLOT_TRACED, SLOT_EAGER, SLOT_CONTROL],
            num_layers=num_layers,
            seq_len_cache=TOTAL_LEN,
        )
    finally:
        # Required before the mesh_device fixture closes the device: the captured MeshTraceBuffers live
        # inside the MoE-overlap SubDeviceManagers, and closing with both registered segfaults.
        runtime.release_trace()
        del runtime
        gc.collect()

    agree = _per_layer_pcc(traced, eager)
    sens = _per_layer_pcc(eager, control)
    for i in sorted(agree):
        logger.info(f"  KV layer {i}: traced-vs-eager {agree[i]:.6f}   eager-vs-temperature-1.0 {sens[i]:.6f}")

    # Sensitivity first: if the comparison cannot see a wrong temperature, the agreement numbers below
    # mean nothing.
    assert sens[0] >= TRACED_VS_EAGER_KV_PCC, (
        f"KV layer 0 moved ({sens[0]:.6f}) when only the query temperature changed. Layer 0's KV is "
        "computed from the embeddings and must be temperature-independent; if it moved, the control "
        "perturbed something other than the temperature and proves nothing"
    )
    sens_deep = min(v for i, v in sens.items() if i >= 1)
    assert sens_deep < TRACED_VS_EAGER_KV_PCC, (
        f"suppressing the llama4 query temperature left KV layers 1..{num_layers - 1} at PCC "
        f"{sens_deep:.6f}, still above the {TRACED_VS_EAGER_KV_PCC} bar this test asserts for "
        "agreement. The comparison would therefore PASS with a wrong temperature and is not evidence "
        "for #55126. Fix the comparison (more layers, or compare hidden states) before trusting it"
    )
    logger.info(
        f"sensitivity OK: temperature 1.0 drives KV layers 1..{num_layers - 1} to {sens_deep:.6f}, "
        f"under the {TRACED_VS_EAGER_KV_PCC} bar -- the comparison below can see a wrong temperature"
    )

    assert agree[0] >= TRACED_VS_EAGER_KV_PCC, (
        f"KV layer 0 traced-vs-eager PCC {agree[0]:.6f} < {TRACED_VS_EAGER_KV_PCC}. Layer 0's KV comes "
        "from the embeddings and cannot be affected by the query temperature, so this is a general "
        "trace-replay divergence, not the llama4 scale"
    )
    agree_deep = min(v for i, v in agree.items() if i >= 1)
    assert agree_deep >= TRACED_VS_EAGER_KV_PCC, (
        f"KV min PCC over layers 1..{num_layers - 1} is {agree_deep:.6f} < {TRACED_VS_EAGER_KV_PCC} "
        f"while layer 0 agrees ({agree[0]:.6f}). That is the signature of a wrong per-chunk query "
        f"temperature on the traced path: layer 0 is temperature-independent, deeper layers are not. "
        f"For scale, temperature 1.0 drives the same layers to {sens_deep:.6f}"
    )


# ---------------------------------------------------------------------------------------------------------------
# Mistral Large 4: traced == eager, bit for bit, on its 4x4 stages with real weights
# ---------------------------------------------------------------------------------------------------------------
#
# The same comparison on the model's own serving path: prefill_chunk on a 4x4 tray-half stage (SP on axis 0, the
# weight cache's real layers), against runtime.model.forward on the same runtime. ML4 adds seams a capture must
# carry: the SSMax position terms gathered from the replay's start, the KV-sharing record passed from source to
# consumer within the stage, full-to-shared indexer top-k handoff and NoPE layers.
#
# Rows (one (first layer, layer count) stage each):
# * L0-3: the first stage's layers: the embedding, dense layer 0, MoE layers 1-3, NoPE layer 3, full indexers.
# * L35-39: the second stage's first layers on the vLLM trace's layer-35 input: the KV source 35 (NoPE), full-indexer
#   layer 36, shared-indexer layers 37 and 38 on 36's top-k, and KV consumer 39 on 35's record.
#
# Every stage replays twice and runs eager twice, each pass into its own KV slot, so the same checks give traced ==
# eager and run-to-run determinism: every KV and indexer-key slot and every chunk's output activation, byte for byte. Traced and eager run the same programs on the same device; the traced ones read the per-chunk scalars
# and the SSMax terms from device buffers, so any difference is a capture or staging fault, not rounding.

ML4_CHUNK = 2560  # the 4x4 manifest's PREFILL_CHUNK_SIZE
# A fresh request, then a prefix continuation at a tile boundary inside an SP block. Its second
# chunk has a 311-token tail like the serving failure. The preceding request populated the prefix.
# (start, end, source shift): shift only the resumed suffix by one row so a missed KV write
# cannot pass by leaving the first request's identical rows in the slot.
ML4_CHUNKS = [(0, 2560, 0), (2560, 5120, 0), (5120, 7680, 0), (3616, 6176, 1), (6176, 6487, 1)]
# A multiple of the chunk whose 16 TP-deduped stripes start every slot on DRAM bank 0 (check_binding).
ML4_MAX_SEQ_LEN = 20480
ML4_NUM_LINKS = 1  # the prefill runtime's default
ML4_SLOT_WARMUP = 0  # written by compile() / capture_trace(); never compared
ML4_TRACED_SLOTS = (1, 2)
ML4_EAGER_SLOTS = (3, 4)
ML4_NUM_USERS = 5
ML4_TRACE_REGION_SIZE = 256 * 1024 * 1024  # the runner's PREFILL_TRACE_REGION_SIZE default
ML4_STAGES = {"L0-3": (0, 4), "L35-39": (35, 5)}


def _ml4_device_params():
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
    from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
    from models.demos.deepseek_v3_d_p.tests.test_mla import _ML4_FABRIC_PAYLOAD

    return torus_x_device_params(
        fabric_payload_size=_ML4_FABRIC_PAYLOAD,
        l1_small_size=MistralLarge4Config.L1_SMALL_SIZE,
        trace_region_size=ML4_TRACE_REGION_SIZE,
    )


def _ml4_bytes(t: ttnn.Tensor, mesh_device) -> torch.Tensor:
    """Every chip's shard of ``t`` (host or device), back to back, as raw bytes."""
    host = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    return host.contiguous().reshape(-1).view(torch.uint8)


def _ml4_slots(cache: ttnn.Tensor, mesh_device, num_slots: int) -> list[torch.Tensor]:
    """Per user slot, that slot's layers of ``cache`` on every chip, as raw bytes (the caches are user-major:
    ``slot * layers + layer`` on dim 0, on every chip)."""
    host = ttnn.to_torch(cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=1))
    assert host.shape[0] % num_slots == 0, f"cache dim 0 {host.shape[0]} is not {num_slots} slots"
    per_slot = host.shape[0] // num_slots
    return [host[s * per_slot : (s + 1) * per_slot].contiguous() for s in range(num_slots)]


def _ml4_layer_slot(cache_slot: torch.Tensor, layer: int) -> torch.Tensor:
    return cache_slot[layer].contiguous().reshape(-1).view(torch.uint8)


def _ml4_run_stage(mesh_device, hf_config, cache_path, first: int, n: int, chunk_inputs: list, cache_format) -> dict:
    """Build stage [first, first + n) traced, replay its chunks twice and run them eager twice (each pass into its own
    KV slot), then release it. ``chunk_inputs[c]`` is an input maker returning a fresh device tensor. Returns per slot,
    per chunk, the output activation as a host tensor, and the KVPE / indexer-key cache slots."""
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import STAGE_SP_AXIS

    runtime, caches = _build(
        mesh_device,
        hf_config,
        cache_path,
        n,
        ML4_NUM_LINKS,
        True,
        model="mistral_large_4",
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=False,
        max_seq_len=ML4_MAX_SEQ_LEN,
        chunk_size=ML4_CHUNK,
        num_users=ML4_NUM_USERS,
        kv_only_last_layer=False,
        sp_axis=STAGE_SP_AXIS,
        tp_axis=1 - STAGE_SP_AXIS,
        tp_shard_kv=True,
        sparse_kv_cache_format=cache_format,
    )
    model = runtime.model
    label = f"[ml4 traced L{first}-{first + n - 1}]"
    try:
        mesh_device.enable_program_cache()
        t0 = time.perf_counter()
        runtime.compile(caches)
        runtime.capture_trace(caches)
        logger.info(f"{label} compiled and captured in {time.perf_counter() - t0:.1f}s")
        programs_after_capture = mesh_device.num_program_cache_entries()
        first_call_programs = None
        outputs = {}
        for slot in ML4_TRACED_SLOTS:
            outputs[slot] = []
            for c, make_input in enumerate(chunk_inputs):
                start, end, _ = ML4_CHUNKS[c]
                msg = _packed_metadata_msg(mesh_device, slot, start, end)
                out = runtime.prefill_chunk(
                    make_input(runtime),
                    caches,
                    slot_id=slot,
                    actual_start=start,
                    actual_end=end,
                    request_id=c,
                    metadata_msg=msg,
                )
                ttnn.deallocate(msg)
                if first_call_programs is None:
                    first_call_programs = mesh_device.num_program_cache_entries() - programs_after_capture
                # The persistent buffer the next replay overwrites: copied to the host now.
                outputs[slot].append({"activation": ttnn.from_device(out)})
            logger.info(f"{label} traced pass into slot {slot} done ({time.perf_counter() - t0:.1f}s)")
        ttnn.synchronize_device(mesh_device)
        # A program compiled after capture can land on trace memory. Even a new prefix offset
        # must replay the same captured SSMax lookup without compiling a program.
        new_programs = mesh_device.num_program_cache_entries() - programs_after_capture
        logger.info(f"{label} programs compiled by the first traced call {first_call_programs}, by all {new_programs}")
        assert first_call_programs == 0, f"{label} {first_call_programs} program(s) compiled by the first traced call"
        assert (
            new_programs == first_call_programs
        ), f"{label} {new_programs - first_call_programs} program(s) compiled by later replays"

        # Eager reference on the same runtime: prefill_chunk dispatches on config.use_trace, so mirror its eager branch
        # (the model with host scalars).
        for slot in ML4_EAGER_SLOTS:
            outputs[slot] = []
            for c, make_input in enumerate(chunk_inputs):
                start, end, _ = ML4_CHUNKS[c]
                x = make_input(runtime)
                out = model.forward(
                    x,
                    caches.kvpe,
                    actual_isl=end - start,
                    actual_start=start,
                    actual_end=end,
                    cache_user_id=slot,
                    index_kv_cache=caches.index,
                )
                ttnn.deallocate(x)
                outputs[slot].append({"activation": ttnn.from_device(out)})
                ttnn.deallocate(out)
            logger.info(f"{label} eager pass into slot {slot} done ({time.perf_counter() - t0:.1f}s)")
        ttnn.synchronize_device(mesh_device)

        num_slots = runtime.config.cache_num_users
        kvpe = _ml4_slots(caches.kvpe.storage, mesh_device, num_slots)
        index = _ml4_slots(caches.index, mesh_device, num_slots) if caches.index is not None else None
    finally:
        # Before the next stage builds: one captured runtime on the mesh at a time.
        runtime.release_trace()
        ttnn.deallocate(caches.kvpe.storage)
        if caches.index is not None:
            ttnn.deallocate(caches.index)
        del runtime, model
        gc.collect()
    return {"outputs": outputs, "kvpe": kvpe, "index": index}


def _ml4_check_stage(first: int, n: int, result: dict, mesh_device) -> list[str]:
    """Bitwise: every compared slot against the first traced one (the other replay, both eager passes), per layer of
    each cache and per chunk of each output."""
    ref = ML4_TRACED_SLOTS[0]
    failures = []
    for name in ("kvpe", "index"):
        slots = result[name]
        if slots is None:
            continue
        for layer in range(slots[ref].shape[0]):
            want = _ml4_layer_slot(slots[ref], layer)
            if not want.any():
                failures.append(f"L{first}+{layer} {name}: traced slot {ref} is empty")
            for slot in (*ML4_TRACED_SLOTS[1:], *ML4_EAGER_SLOTS):
                got = _ml4_layer_slot(slots[slot], layer)
                if not torch.equal(got, want):
                    failures.append(
                        f"L{first}+{layer} {name}: slot {slot} differs from traced slot {ref} in "
                        f"{(got != want).sum().item()} of {want.numel()} bytes"
                    )
    outputs = result["outputs"]
    for c, want_chunk in enumerate(outputs[ref]):
        for key, want_t in want_chunk.items():
            want = _ml4_bytes(want_t, mesh_device)
            if key == "activation":
                host = ttnn.to_torch(want_t, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).float()
                if not torch.isfinite(host).all() or not host.any():
                    failures.append(f"L{first}-{first + n - 1} chunk {c}: traced activation is not finite or is zero")
            for slot in (*ML4_TRACED_SLOTS[1:], *ML4_EAGER_SLOTS):
                got = _ml4_bytes(outputs[slot][c][key], mesh_device)
                if not torch.equal(got, want):
                    failures.append(
                        f"L{first}-{first + n - 1} chunk {c} {key}: slot {slot} differs from traced slot {ref} in "
                        f"{(got != want).sum().item()} of {want.numel()} bytes"
                    )
    return failures


ML4_MESH = pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 4),
            _ml4_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=True,
)


@ML4_MESH
def test_ml4_ssmax_traced_positions(mesh_device, device_params, monkeypatch):
    """Expose the exact query-scale operand at the model boundary, using the real compile, capture
    and chunk staging. Cover both reported offsets and a return to zero after a long request."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import (
        MistralLarge4Config,
        mistral_large_4_hf_config,
    )
    from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, ssmax_position_terms_host
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MAX_KV_TOKENS
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig

    def build_probe(runtime, state_dict):
        runtime.model = SimpleNamespace(
            rope_setup=RotarySetup(runtime.hf_config, mesh_device),
            set_trace_controller=lambda controller: None,
            forward=lambda *args, metadata, **kwargs: metadata.llama4_scale,
        )
        runtime.model_built = True

    monkeypatch.setattr(TtPrefillRuntime, "_build_model", build_probe)
    config = TtPrefillRuntimeConfig(
        num_layers=1,
        mesh_shape=tuple(mesh_device.shape),
        chunk_size=ML4_CHUNK,
        max_seq_len=MAX_KV_TOKENS,
        model_cfg=MistralLarge4Config,
        use_trace=True,
        is_last_rank=False,
    )
    runtime = TtPrefillRuntime(mesh_device, mistral_large_4_hf_config(max_seq=MAX_KV_TOKENS), {}, config)
    caches = SimpleNamespace(kvpe=None, index=None)
    sp, tp = config.sp_factor, config.tp_factor
    local = ML4_CHUNK // sp
    try:
        runtime.compile(caches)
        runtime.capture_trace(caches)
        for start, end in [
            (32, 79),
            (2560, 5120),
            (31936, 32247),
            (32192, 32503),
            (MAX_KV_TOKENS - ML4_CHUNK - 32, MAX_KV_TOKENS - 33),
            # A runtime call can also pad beyond the cache, even though the common runner never does.
            (MAX_KV_TOKENS - 32, MAX_KV_TOKENS),
            (0, 1),
        ]:
            msg = _packed_metadata_msg(mesh_device, 1, start, end)
            out = runtime.prefill_chunk(
                runtime.make_chunk_input([0] * ML4_CHUNK), caches, 1, start, end, metadata_msg=msg
            )
            ttnn.deallocate(msg)
            shards = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
            expected = ssmax_position_terms_host(start, sp, local).view(sp, 1, local, 2)
            assert torch.equal(shards.view(sp, tp, local, 2), expected.expand(-1, tp, -1, -1)), start
    finally:
        runtime.release_trace()


@ML4_MESH
@pytest.mark.parametrize("stages", list(ML4_STAGES), ids=list(ML4_STAGES))
@pytest.mark.skipif(not is_blackhole(), reason="Mistral Large 4 targets Blackhole 4x4 stages")
@pytest.mark.timeout(1200)
def test_ml4_prefill_chunk_traced_matches_eager(monkeypatch, mesh_device, device_params, stages):
    """Mistral Large 4 stages with real weights: traced prefill_chunk replays == eager, and each twice == itself, byte
    for byte, across a fresh request and a partial continuation using the vLLM trace's tokens."""
    import json

    from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
    from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_dense_lm_head import MOCK, TRACE_DIR, _trace
    from models.demos.deepseek_v3_d_p.tests.test_mistral_large_4_trace import _cache_path, _to_mesh
    from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as W
    from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

    if MOCK:
        pytest.skip("device test")
    # Short stages of the model's layers: check_binding admits only the model's two stages.
    monkeypatch.setattr(mistral_large_4, "is_galaxy_stage", lambda first, count, model_layers: True)
    if not (TRACE_DIR / "metadata.json").is_file():
        pytest.skip(f"no golden trace at {TRACE_DIR}")
    hf_config = mistral_large_4_hf_config(max_seq=ML4_MAX_SEQ_LEN)
    cache = _cache_path()
    first, n = ML4_STAGES[stages]
    for layer in range(first, first + n):
        if not W.layer_cache_complete(cache, layer, mesh_device, hf_config):
            pytest.skip(f"layer {layer} is not in the weight cache {cache}")

    tokens = max(end + shift for _, end, shift in ML4_CHUNKS)
    if first == 0:
        md = json.loads((TRACE_DIR / "metadata.json").read_text())
        token_ids = (list(md["token_ids"]) + list(md["completion_token_ids"]))[:tokens]
        assert len(token_ids) == tokens
    else:
        hidden = _trace().get_decoder_input(first, rows=slice(0, tokens)).float()

    # Rotate both token ids and downstream activations as the runner does. Invalid rows are zero.
    sp = mesh_device.shape[mistral_large_4.STAGE_SP_AXIS]
    chunk_inputs = []
    for start, end, shift in ML4_CHUNKS:
        positions = torch.tensor(rotated_chunk_positions(start, sp, ML4_CHUNK // sp)).flatten()
        if first == 0:
            ids = [token_ids[p + shift] if p < end else 0 for p in positions.tolist()]
            chunk_inputs.append(lambda rt, ids=ids: rt.make_chunk_input(ids))
        else:
            rows = torch.zeros(ML4_CHUNK, hidden.shape[-1])
            rows[positions < end] = hidden[positions[positions < end] + shift]
            chunk_inputs.append(lambda rt, rows=rows: _to_mesh(mesh_device, rows))

    formats = [MlaKvCacheFormat.SCALED_FP8]
    if first == 0:
        formats.append(MlaKvCacheFormat.BF16_RM)  # prefix reuse in the serving report
    for cache_format in formats:
        result = _ml4_run_stage(mesh_device, hf_config, cache, first, n, chunk_inputs, cache_format)
        failures = _ml4_check_stage(first, n, result, mesh_device)
        assert not failures, f"{cache_format}: {len(failures)} mismatch(es):\n" + "\n".join(failures)
