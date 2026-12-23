# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 four-stage placement on device: the tier-1 reduced stack (tests/glm54_weights.py) as one
TtGlm54Runtime per stage on one 8x4 mesh, chained in process the way the runner chains ranks over D2D:

    G0 L0 | G1 L1 L2 pass 1 + gate 1 | G2 L1 L2 pass 2 + gate 2 (own weights, bank-A copy) | G3 L3

plus the undivided runtime (all four layers, both passes) the stages are compared with. The reduced schedule is
the 106-pass one in small: 6 positions, split (0,1) (1,2) (3,2) (5,1) by ``pass_schedule``.

Pass 2 is the two-bank attention (tt/glm54/two_bank_index.py) on both the stages and the undivided runtime, and the stages
carry nothing but the activation and the loop handoff (G1 -> G2: pass 1's KVPE rows and top-k sets), so every stage
equals the undivided run block for block.

Checks, two chunks (a full one, then a partial one reading the first from cache), eager:

* The stages are the undivided model: every block output (G0 L0; G1 L1 L2 pass 1; G2 L1 L2 pass 2; G3 L3)
  bit-identical to the undivided runtime's same block, on both chunks.
* Each stage runs its own gate: G1's output fits damp gate 1 on (G1 input, G1's last block output)
  under the gate bars (``accuracy.BARS``) and not gate 2's weights; G2's output fits gate 2 and not gate 1's weights.
* Handoff: the KVPE rows G1 sends, written at the chunk's metadata into a fresh copy, equal G1's whole cache after
  every chunk; on chunk 0 the chunk's rows of G2's cache just before its forward equal the rows G1 sent (bank A,
  written by the runtime into G2's pass-1 cache); G2 receives G1's top-k sets.
* Layer acks: G0 0, G1 1 2, G2 5 6 (layer + 4: pass 2's own ids), G3 3; the undivided runtime 0 1 2 5 6 3.
* Finite outputs; a second eager chain is bit-identical (caches compared after the last chunk).

Traced: each stage rebuilt with use_trace alone on the mesh (one traced runtime per mesh, as on a rank), captured,
replayed twice for the same two chunks (records as the runner forwards them), fed the previous stage's outputs;
G0-G2 outputs equal to the eager chain's on the valid rows, G0-G2
repeat-identical and G2 finite, G1's traced send of the KVPE rows bit-exact against its cache, acks as above, and every
stage's caches (KVPE and index) after both chunks bit-identical to the eager chain's.

This is the looped stack's owner of determinism and trace replay; pass 2 across user slots is test_glm54_two_bank's.
"""

import gc
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import damp_gate_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule, stage_indexer_types
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    model_fabric_payload,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check
from models.demos.deepseek_v3_d_p.tests.glm54_weights import (
    GLM54ReducedConfig,
    glm54_moe_impl,
    glm54_reduced_config,
    glm54_tier1_weights,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig
from models.demos.deepseek_v3_d_p.tt.loop_handoff import LoopHandoffSender, write_kvpe_copy
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache

SP = 8
CHUNK = PREFILL_CHUNK_TOKENS_PER_CHIP * SP
CHUNKS = [(0, CHUNK), (CHUNK, CHUNK + 3008)]  # (start, end): full, then partial reading the first from cache
SEQ = 8 * CHUNK  # cache length: a multiple of the chunk and of 8192 (KV slots start on DRAM bank 0)
FORMAT = MlaKvCacheFormat.SCALED_FP8
# The runner's L1_SMALL plus 64 B: this test keeps five runtimes (U, G0..G3) on one mesh, each with its own copy of a
# gate's 16 B/bank collective semaphores, where production holds one runtime a mesh. At GLM54Adapter.l1_small_size the
# third runtime ran out compiling gate 1's norm all_gather; measured at 16384 B the test peaks at 5824 B a bank
# (2026-12-09).
STAGE_TEST_L1_SMALL_SIZE = GLM54Adapter.l1_small_size + 64
TOKEN_SEED = 11
STAGES = {"G0": (0, 1), "G1": (1, 2), "G2": (3, 2), "G3": (5, 1)}  # pass positions
ACKS = {"U": [0, 1, 2, 5, 6, 3], "G0": [0], "G1": [1, 2], "G2": [5, 6], "G3": [3]}


def _stage(msg: str, t0: float, mesh=None) -> None:
    """A timestamped stage line; with ``mesh``, its L1_SMALL use (the evidence for STAGE_TEST_L1_SMALL_SIZE)."""
    if mesh is not None:
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
        msg += f" - L1_SMALL {view.total_bytes_allocated_per_bank} of {view.total_bytes_per_bank} B a bank"
    logger.info(f"[{time.perf_counter() - t0:7.1f}s] {msg}")


def _raw(t: ttnn.Tensor) -> list[torch.Tensor]:
    """Per-device host copies in mesh order, bit-exact. Read through a mesh composer: single-device to_torch rejects
    FP8 (the KVPE caches)."""
    mesh = t.device()
    whole = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    return list(torch.chunk(whole, mesh.get_num_devices(), dim=0))


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern, so NaN payloads compare too."""
    width = {4: torch.int32, 2: torch.int16}.get(t.element_size(), torch.uint8)
    return t.contiguous().view(width)


def _same(a: list, b: list) -> bool:
    return len(a) == len(b) and all(torch.equal(_bits(x), _bits(y)) for x, y in zip(a, b))


def _cache_bits(caches: MlaKvCaches, model) -> list[torch.Tensor]:
    """Every device's copy of a stage's caches: KVPE, then the index cache if the stage has one."""
    bits = _raw(caches.kvpe.storage) + ([] if caches.index is None else _raw(caches.index))
    if model.sliding_window_cache is not None:
        bits.extend(_raw(model.sliding_window_cache.saved_kv))
    return bits


def _host(mesh_device, t: ttnn.Tensor) -> torch.Tensor:
    """[rows, hidden] fp32: rows concatenated over SP, hidden over TP (row order is the chips' order; the gate is
    row-wise, so it needs none)."""
    h = ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(-2, -1), mesh_shape=tuple(mesh_device.shape))
    )
    return h.reshape(-1, h.shape[-1]).float()


def _token_rows(mesh_device, per_dev: list) -> torch.Tensor:
    """[chunk rows, hidden] fp32 in token order from per-device copies: SP chips hold contiguous row blocks (a chunk is
    not load-balanced), hidden is split over TP."""
    rows, cols = mesh_device.shape
    grid = [torch.cat(per_dev[r * cols : (r + 1) * cols], dim=-1) for r in range(rows)]
    h = torch.cat(grid, dim=-2)
    return h.reshape(-1, h.shape[-1]).float()


class _AckSink:
    def __init__(self):
        self.layers = []

    def layers_completed(self, start, end, *_):
        self.layers += list(range(start, end))


class _Rig:
    """One runtime per stage (and the undivided one) on the mesh, with its caches, taps and ack sink."""

    def __init__(
        self,
        mesh_device,
        device_params,
        num_links,
        config,
        weights,
        *,
        use_trace: bool,
        names: list,
        width: int = 1,
        users: int = 1,
        observe_outputs: bool = False,
        mtp: bool = False,
    ):
        self.mesh, self.config, self.use_trace = mesh_device, config, use_trace
        schedule = pass_schedule(config)
        self.rt, self.caches, self.sinks, self.taps = {}, {}, {}, {}
        for name in names:
            first_pos, n_pos = (0, len(schedule)) if name == "U" else STAGES[name]
            rs = schedule.rank_slice(first_pos, n_pos)
            loop_passes = None if name == "U" else rs.loop_passes
            rt_config = TtGlm54RuntimeConfig(
                num_layers=rs.num_layers,
                max_seq_len=SEQ,
                mesh_shape=tuple(mesh_device.shape),
                sp_axis=SP_AXIS,
                tp_axis=TP_AXIS,
                chunk_size=PREFILL_CHUNK_TOKENS_PER_CHIP * mesh_device.shape[SP_AXIS],
                forward_tokens_budget=width * PREFILL_CHUNK_TOKENS_PER_CHIP * mesh_device.shape[SP_AXIS],
                num_users=users,
                num_links=num_links,
                topology=per_axis_topology(device_params["fabric_config"]),
                capacity_factor=8,
                gate_fallback_mode=GateComputeMode.DEVICE_FP32,
                model_cfg=GLM54ReducedConfig,
                moe_impl=glm54_moe_impl(),
                routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
                sparse_kv_cache_format=FORMAT,
                use_trace=use_trace,
                tp_shard_kv=True,
                first_layer_idx=rs.first_layer,
                is_first_rank=first_pos == 0,
                is_last_rank=not observe_outputs and first_pos + n_pos == len(schedule),
                loop_passes=loop_passes,
                loop_gates=weights.gates,
                mtp_levels=int(mtp),
                mtp_decode_levels=4 if mtp else 0,
            )
            sd = weights.state_dict
            state_dict = {
                "embed_weight": sd["embed_weight"],
                "layers": sd["layers"][rs.first_layer : rs.first_layer + rs.num_layers],
            }
            runtime_cls = TtGlm54Runtime
            if mtp:
                from models.demos.deepseek_v3_d_p.tests.test_glm_prefill_multiuser import (
                    _attach_mtp_tail,
                    _RandomMTPRuntime,
                )

                assert name == "U"
                # The synthetic decoder shares the coda's full-indexer weights. The list is a
                # slice, so adding and removing a decoder does not mutate the shared fixture.
                state_dict["layers"].append(state_dict["layers"][-1])
                state_dict, decoder, decoder_cfg = _attach_mtp_tail(config, 1, state_dict)

                class WithMTP(TtGlm54Runtime, _RandomMTPRuntime):
                    mtp_state = decoder
                    mtp_cfg = decoder_cfg

                runtime_cls = WithMTP
            rt = runtime_cls(mesh_device, config, state_dict, rt_config)
            types = stage_indexer_types(config, loop_passes or ())
            n_index = sum(1 for t in types[rs.first_layer : rs.first_layer + rs.num_layers + int(mtp)] if t == "full")
            slots = rt_config.cache_num_users
            # Pass-2 stages defer the alignment check until migration export.
            cache_seq = rt.model.kv_cache_seq_len
            aligned = not rt.model._pass2_layers
            self.caches[name] = MlaKvCaches(
                kvpe=init_mla_kv_cache(
                    cache_format=FORMAT,
                    hf_config=config,
                    mesh_device=mesh_device,
                    seq_len=cache_seq,
                    mesh_shape=list(mesh_device.shape),
                    sp_axis=SP_AXIS,
                    tp_axis=TP_AXIS,
                    num_kvpe_cache_layers=rs.num_layers + int(mtp),
                    num_users=slots,
                    bank_aligned=aligned,
                ),
                index=(
                    None
                    if n_index == 0
                    else init_kvpe_cache(
                        kvpe_cache_head_dim=config.index_head_dim,
                        mesh_device=mesh_device,
                        seq_len=cache_seq,
                        mesh_shape=list(mesh_device.shape),
                        sp_axis=SP_AXIS,
                        tp_axis=TP_AXIS,
                        num_kvpe_cache_layers=n_index,
                        num_users=slots,
                        dtype=ttnn.bfloat8_b,
                        bank_aligned=aligned,
                    )
                ),
            )
            rt.compile(self.caches[name])
            self.sinks[name] = _AckSink()
            if not mtp and (not use_trace or width == 1):
                rt.set_layer_completion_sink(self.sinks[name])
            if use_trace:
                rt.capture_trace(self.caches[name])
            elif not observe_outputs and not mtp:
                taps = self.taps[name] = []
                rt._on_layer_hidden = lambda layer, x, taps=taps: taps.append((layer, _raw(x)))
            self.rt[name] = rt

    def release(self):
        for rt in self.rt.values():
            rt.release_trace()
            rt.model.release_sub_device_managers()
        self.rt.clear()
        self.caches.clear()
        gc.collect()


def _record(rt, slot, start, end):
    return rt._meta_words_dev((slot, start, end))


def _check_sliding_window_ownership(rig):
    full = rig.rt["U"].model.sliding_window_cache
    g2 = rig.rt["G2"].model.sliding_window_cache
    assert all(rig.rt[name].model.sliding_window_cache is None for name in ("G0", "G1", "G3"))
    assert full.active_kv.buffer_address() == g2.active_kv.buffer_address()
    assert full.saved_kv.buffer_address() != g2.saved_kv.buffer_address()


def _check_g2_completion(rig):
    """Inspect the live slot at the actual eager ack and enforce ack before FFN."""
    from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import active_kv_rows, cache_bytes

    model = rig.rt["G2"].model
    window = model.sliding_window_cache
    sink = rig.sinks["G2"]
    complete = sink.layers_completed
    pending = []

    def check_saved_kv(first, last, slot, start, end):
        assert not pending and last == first + 1
        layer = ACKS["G2"].index(first)
        owner, base = window.layout.entry(slot, layer)
        saved = cache_bytes(window.saved_kv)
        active = cache_bytes(window.active_kv)
        current = torch.arange(end - 128, end)
        assert_equal(
            active[active_kv_rows(start, current)],
            saved[owner, base + current % 128],
            name=f"saved KV slot {slot} layer {layer} end {end}",
        )
        if layer == 0 and start:
            owner, base = window.layout.entry(slot, 1)
            carry = torch.arange(start - 127, start)
            assert_equal(
                saved[owner, base + carry % 128],
                active[active_kv_rows(start, carry)],
                name=f"restored KV slot {slot} layer 1 start {start}",
            )
        pending.append(first)
        complete(first, last, slot, start, end)

    sink.layers_completed = check_saved_kv
    for block, ack in zip(model.layers, ACKS["G2"], strict=True):

        def checked_ffn(*args, expected=ack, run=block._ffn_half, **kwargs):
            assert pending == [expected]
            pending.clear()
            return run(*args, **kwargs)

        block._ffn_half = checked_ffn


@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"), l1_small_size=STAGE_TEST_L1_SMALL_SIZE
            ),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(0)
def test_glm54_stages_on_device(mesh_device, device_params, num_links):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    t0 = time.perf_counter()
    mesh_device.enable_program_cache()
    config = glm54_reduced_config(SEQ)
    weights = glm54_tier1_weights(config)
    tokens = torch.randint(0, config.vocab_size, (SEQ,), generator=torch.Generator().manual_seed(TOKEN_SEED)).tolist()
    _stage("weights generated", t0)
    failures = []

    # ---------------- eager ----------------
    rig = _Rig(mesh_device, device_params, num_links, config, weights, use_trace=False, names=["U", *STAGES])
    rt = rig.rt
    _stage("eager runtimes built and compiled", t0, mesh_device)
    _check_sliding_window_ownership(rig)
    _check_g2_completion(rig)
    g2_forward = rt["G2"].model.forward
    g2_bank_a = {}

    def g2_forward_snapshot(*args, **kwargs):
        # The chunk's rows of G2's cache, read back the way G1 read its own (bank A is written by now).
        if "before" not in g2_bank_a:
            r = rt["G2"]
            md = r._loop_metadata_dev(kwargs["cache_user_id"], kwargs["actual_start"], kwargs["actual_end"])
            probe = LoopHandoffSender(
                mesh_device, r._loop_handoff, index_sets=r.model.loop_index_sets, **r._loop_kv_layers
            )
            probe.collect(rig.caches["G2"].kvpe.storage, md)
            g2_bank_a["before"] = _raw(probe.kvpe_packed[0])
        return g2_forward(*args, **kwargs)

    rt["G2"].model.forward = g2_forward_snapshot
    sent_sets, got_sets = [], []
    shadow = init_mla_kv_cache(
        cache_format=FORMAT,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=SEQ,
        mesh_shape=list(mesh_device.shape),
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        num_kvpe_cache_layers=2,
        num_users=rig.rt["G2"].config.cache_num_users,
        bank_aligned=True,
    )

    def eager_chain(tag: str) -> dict:
        outs = {}
        for name in rig.sinks:
            rig.sinks[name].layers.clear()
            rig.taps[name].clear()
        for c, (start, end) in enumerate(CHUNKS):
            chunk_tokens = tokens[start:end] + [0] * (CHUNK - (end - start))
            kw = dict(slot_id=0, actual_start=start, actual_end=end)
            rt["U"].prefill_chunk(rt["U"].make_chunk_input(chunk_tokens), rig.caches["U"], **kw)
            x0 = rt["G0"].prefill_chunk(rt["G0"].make_chunk_input(chunk_tokens), rig.caches["G0"], **kw)
            outs[f"G0.{c}"] = _raw(x0)
            x0_host = _host(mesh_device, x0)
            g1 = rt["G1"].prefill_chunk(x0, rig.caches["G1"], **kw)
            x1, kvpe_rows, *sets = g1
            outs[f"G1.{c}"] = _raw(x1)
            outs[f"G1.cache.{c}"] = _raw(rig.caches["G1"].kvpe.storage)
            outs[f"G1.rows.{c}"] = _raw(kvpe_rows)
            sent_sets.append([_raw(t) for t in sets])
            x1_host = _host(mesh_device, x1)
            md = tuple(rt["G1"]._meta1_dev(v) for v in (0, start, end))
            write_kvpe_copy(shadow.storage, kvpe_rows, md, rt["G1"]._loop_handoff, first_kv_layer=0, num_kv_layers=2)
            outs[f"shadow.{c}"] = _raw(shadow.storage)
            x2 = rt["G2"].prefill_chunk(x1, rig.caches["G2"], loop_handoff=[kvpe_rows, *sets], **kw)
            # What G2's pass 2 read: its model's own sets, which the runtime copied the received ones into.
            got_sets.append([_raw(t) for t in rt["G2"].model.loop_index_sets])
            outs[f"G2.{c}"] = _raw(x2)
            x2_host = _host(mesh_device, x2)
            rt["G3"].prefill_chunk(x2, rig.caches["G3"], **kw)
            ttnn.synchronize_device(mesh_device)
            outs[f"gate1.{c}"] = (x0_host, rig_last_tap_host(rig, "G1"), x1_host)
            outs[f"gate2.{c}"] = (x1_host, rig_last_tap_host(rig, "G2"), x2_host)
            outs[f"taps.{c}"] = {name: list(rig.taps[name]) for name in rig.taps}
            for name in rig.taps:
                rig.taps[name].clear()
        outs["acks"] = {name: list(s.layers) for name, s in rig.sinks.items()}
        _stage(f"eager chain {tag} done", t0, mesh_device)
        return outs

    def rig_last_tap_host(rig, name):
        # The stage's last block output (its pass output h_k), from the per-device raw copies.
        return _token_rows(mesh_device, rig.taps[name][-1][1])

    first = eager_chain("1")
    rt["G2"].model.forward = g2_forward  # one bank-A snapshot (chunk 0) is enough
    second = eager_chain("2")

    # Acks: every pass once per chunk, pass 2 under its own ids.
    for name, ids in ACKS.items():
        if first["acks"][name] != ids * len(CHUNKS):
            failures.append(f"{name} acked {first['acks'][name]}, expected {ids} per chunk")
    for c in range(len(CHUNKS)):
        taps = first[f"taps.{c}"]
        # Every stage block equals the undivided model's, bit for bit. U's taps run in pass order:
        # L0, L1 L2 (pass 1), L1 L2 (pass 2), L3.
        u = taps["U"]
        for name, first_tap in (("G0", 0), ("G1", 1), ("G2", 3), ("G3", 5)):
            for i, (layer, h) in enumerate(taps[name]):
                if not (_same(h, u[first_tap + i][1]) and layer == u[first_tap + i][0]):
                    failures.append(f"chunk {c}: {name} block {i} (L{layer}) differs from the undivided block")
        # Each stage's own gate.
        for k, own, other in ((1, 0, 1), (2, 1, 0)):
            x_prev, h, x_k = first[f"gate{k}.{c}"]
            if not all(torch.isfinite(t).all() for t in (x_prev, h, x_k)):
                failures.append(f"chunk {c}: gate {k} inputs/outputs not finite")
                continue
            for w, must_pass in ((weights.gates[own], True), (weights.gates[other], False)):
                ref, _ = damp_gate_reference(x_prev, h, **{k: v.float() for k, v in w.items()}, eps=config.rms_norm_eps)
                (m_x, f_x), (m_u, f_u) = (
                    check("x_k", ref, x_k, BARS["gate.x_k"]),
                    check("update", ref - x_prev, x_k - x_prev, BARS["gate.update"]),
                )
                ok = not (f_x or f_u)
                label = f"gate-{1 + (w is weights.gates[1])} weights"
                logger.info(f"chunk {c} stage gate {k} vs reference with {label}: x_k {m_x}, update {m_u}")
                if ok != must_pass:
                    failures.append(f"chunk {c}: stage gate {k} {'misses' if must_pass else 'fits'} {label}")
        # Handoff.
        if not _same(first[f"shadow.{c}"], first[f"G1.cache.{c}"]):
            failures.append(f"chunk {c}: KVPE rows G1 sends do not rebuild its cache")
        if len(got_sets[c]) != len(sent_sets[c]) or not all(_same(a, b) for a, b in zip(got_sets[c], sent_sets[c])):
            failures.append(f"chunk {c}: G2 received other top-k sets than G1 sent")
    if not _same(g2_bank_a["before"], first["G1.rows.0"]):
        failures.append("chunk 0: G2's bank A rows before its forward differ from the rows G1 sent")
    # Determinism. Caches only after the last chunk: the second chain's chunk 0 writes into caches that still hold the
    # first chain's later rows.
    last = len(CHUNKS) - 1
    for key, val in first.items():
        cumulative = key.startswith(("G1.cache.", "shadow."))
        if cumulative and not key.endswith(f".{last}"):
            continue
        if key.startswith(("G", "shadow")) and not _same(val, second[key]):
            failures.append(f"eager {key} differs between two chains")
        if key.startswith("G2.") and not all(torch.isfinite(t.float()).all() for t in val):
            failures.append(f"{key} not finite")
    # Each stage's caches after both chunks, for the traced runs to match.
    # The undivided stage alternates the pass-1 and pass-2 planner ranges in
    # one trace. All inboxes must survive invalidate() and be reused on replay.
    cache_stages = (*STAGES, "U")
    eager_caches = {name: _cache_bits(rig.caches[name], rig.rt[name].model) for name in cache_stages}
    assert all(any(t.any() for t in c) for c in eager_caches.values()), "an eager stage left its caches empty"
    _stage(f"eager checks done ({len(failures)} failures so far): {failures}", t0)
    rig.release()
    del rig, rt, shadow
    gc.collect()

    # ---------------- traced ----------------
    # One traced runtime on the mesh at a time, as on a rank: each stage is built, captured and replayed alone, fed
    # the previous stage's outputs, held on host: a device buffer allocated after a capture can sit on the trace's
    # scratch, which the next replay overwrites. The next stage's prefill_chunk copies an upload into its persistent
    # buffers before its replay.
    traced, traced_acks, traced_caches = {}, {}, {}
    feed = {}  # chunk -> the next stage's inputs

    def _upload(host: ttnn.Tensor) -> ttnn.Tensor:
        return ttnn.to_device(host, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def run_traced(name, step):
        rig = _Rig(mesh_device, device_params, num_links, config, weights, use_trace=True, names=[name])
        rig.sinks[name].layers.clear()  # acks of the warm-up and capture passes
        _stage(f"traced {name} built, compiled, captured", t0, mesh_device)
        nxt = {}
        for rep in range(2):
            for c, (start, end) in enumerate(CHUNKS):
                out = step(rig.rt[name], rig.caches[name], c, start, end, rep)
                if out:
                    traced[f"{name}.{c}.{rep}"] = _raw(out[0])
                if rep == 0:
                    nxt[c] = [ttnn.from_device(t) for t in out]
                ttnn.synchronize_device(mesh_device)
        traced_acks[name] = list(rig.sinks[name].layers)
        traced_caches[name] = _cache_bits(rig.caches[name], rig.rt[name].model)
        rig.release()
        feed.clear()
        feed.update(nxt)
        gc.collect()

    def g0_step(r, cache, c, start, end, rep):
        chunk_tokens = tokens[start:end] + [0] * (CHUNK - (end - start))
        x0 = r.prefill_chunk(
            r.make_chunk_input(chunk_tokens), cache, None, None, None, metadata_msg=_record(r, 0, start, end)
        )
        return [x0]

    def g1_step(r, cache, c, start, end, rep):
        x1, kvpe_rows, *sets = r.prefill_chunk(
            _upload(feed[c][0]), cache, None, None, None, metadata_msg=_record(r, 0, start, end)
        )
        if c == 0 and rep == 0:  # before chunk 1's rows reach the cache
            shadow = init_mla_kv_cache(
                cache_format=FORMAT,
                hf_config=config,
                mesh_device=mesh_device,
                seq_len=SEQ,
                mesh_shape=list(mesh_device.shape),
                sp_axis=SP_AXIS,
                tp_axis=TP_AXIS,
                num_kvpe_cache_layers=2,
                num_users=r.config.cache_num_users,
                bank_aligned=True,
            )
            md = tuple(r._meta1_dev(v) for v in (0, start, end))
            write_kvpe_copy(shadow.storage, kvpe_rows, md, r._loop_handoff, first_kv_layer=0, num_kv_layers=2)
            if not _same(_raw(shadow.storage), _raw(cache.kvpe.storage)):
                failures.append(f"traced chunk {c}: G1's traced KVPE send does not rebuild its cache")
            del shadow
        return [x1, kvpe_rows, *sets]

    def g2_step(r, cache, c, start, end, rep):
        x1, *handoff = feed[c]
        x2 = r.prefill_chunk(
            _upload(x1),
            cache,
            None,
            None,
            None,
            metadata_msg=_record(r, 0, start, end),
            loop_handoff=[_upload(t) for t in handoff],
        )
        return [x2]

    def g3_step(r, cache, c, start, end, rep):
        r.prefill_chunk(_upload(feed[c][0]), cache, None, None, None, metadata_msg=_record(r, 0, start, end))
        return []  # the last stage's output is its cache

    def undivided_step(r, cache, c, start, end, rep):
        chunk_tokens = tokens[start:end] + [0] * (CHUNK - (end - start))
        r.prefill_chunk(
            r.make_chunk_input(chunk_tokens), cache, None, None, None, metadata_msg=_record(r, 0, start, end)
        )
        return []

    run_traced("U", undivided_step)
    for name, step in (("G0", g0_step), ("G1", g1_step), ("G2", g2_step), ("G3", g3_step)):
        run_traced(name, step)
    for c in range(len(CHUNKS)):
        # Traced vs eager: equal on the chunk's valid rows (a partial chunk's tail is padding), finite. Measured
        # bit-identical through the MoE at this stage layout (2026-11-30), so exact: a tolerance here would hide a
        # traced/eager divergence that the repeat checks cannot see.
        n_valid = CHUNKS[c][1] - CHUNKS[c][0]
        for name in ("G0", "G1", "G2"):
            got, want = (_token_rows(mesh_device, d)[:n_valid] for d in (traced[f"{name}.{c}.0"], first[f"{name}.{c}"]))
            try:
                assert_equal(want, got, name=f"traced {name} chunk {c} vs eager")
            except AssertionError as error:
                failures.append(str(error))
        for name in ("G0", "G1", "G2"):
            if not _same(traced[f"{name}.{c}.0"], traced[f"{name}.{c}.1"]):
                failures.append(f"traced {name} chunk {c} differs between two replays")
        if not all(torch.isfinite(t.float()).all() for t in traced[f"G2.{c}.0"]):
            failures.append(f"traced G2 chunk {c} not finite")
    for name in cache_stages:
        if not _same(traced_caches[name], eager_caches[name]):
            failures.append(f"traced {name} caches after both chunks differ from the eager chain's")
    for name, ids in ACKS.items():
        if name != "U" and traced_acks[name] != ids * 2 * len(CHUNKS):
            failures.append(f"traced {name} acked {traced_acks[name]}, expected {ids} per chunk")
    _stage(f"traced checks done ({len(failures)} failures)", t0)
    assert not failures, failures


# The same mesh compiles both widths, then replays a new stage in each role.
PACKED_MESH = pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(fabric_payload_size=model_fabric_payload("glm_5_4"), l1_small_size=8192),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        pytest.param(
            (4, 4),
            torus_x_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"),
                l1_small_size=8192,
                trace_region_size=512 * 1024 * 1024,
            ),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)


@PACKED_MESH
@pytest.mark.timeout(0)
def test_glm54_packed_stages(mesh_device, device_params, num_links):
    """One stage at a time, observing both gates and the coda as non-terminal outputs.

    Transfer the actual stage segments via host memory. Check Bank A and top-k again on the
    consumer. The oracle runs one request at a time, always in slot zero.
    """
    if not is_blackhole():
        pytest.skip("GLM DSA ops are Blackhole-only")
    t0 = time.perf_counter()
    mesh_device.enable_program_cache()
    config = glm54_reduced_config(SEQ)
    weights = glm54_tier1_weights(config)
    _stage("packed weights generated", t0)
    size = PREFILL_CHUNK_TOKENS_PER_CHIP * mesh_device.shape[SP_AXIS]
    rng = torch.Generator().manual_seed(TOKEN_SEED)
    prompts = [
        torch.randint(0, config.vocab_size, (n,), generator=rng).tolist() for n in (CHUNK, CHUNK + 256, 512, 2 * CHUNK)
    ]
    # (request, chunk number, slot). B continues in position zero after A leaves,
    # C reuses A's slot, then D issues two consecutive chunks in the same forward.
    # Hold token IDs, lengths and slot assignments fixed as the per-stage chunk size halves.
    ratio = CHUNK // size
    packed = [[(0, i, 0), (1, i, 1)] for i in range(ratio)]
    packed.append([(1, ratio, 1), (2, 0, 0)])
    packed.extend([[(3, i, 0), (3, i + 1, 0)] for i in range(0, 2 * ratio, 2)])
    packed.append([(2, 0, 0)])
    isolated = [[(r, i, 0)] for r, tokens in enumerate(prompts) for i in range((len(tokens) + size - 1) // size)]
    expected = {}
    failures = []

    def run_stage(name, width, trace, plan, inputs):
        rig = _Rig(
            mesh_device,
            device_params,
            num_links,
            config,
            weights,
            use_trace=trace,
            names=[name],
            width=width,
            users=2,
            observe_outputs=True,
        )
        rt, cache = rig.rt[name], rig.caches[name]
        _stage(f"{name} width={width} trace={trace} ready", t0, mesh_device)
        outputs = []
        for step, batch in enumerate(plan):
            chunks, tokens = [], []
            for req, i, slot in batch:
                start = size * i
                ids = prompts[req][start : start + size]
                chunks.append(PrefillChunk(slot, start, start + len(ids)))
                tokens.append(ids + [0] * (size - len(ids)))
            if len(batch) < width:
                chunks.append(EMPTY_CHUNK)
                tokens.append([0] * size)

            if name == "G0":
                x = rt.make_forward_input(tokens, [c.actual_start for c in chunks])
                extras = []
            else:
                x, *extras = [
                    ttnn.to_device(t, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in inputs[step]
                ]
            sent = [_raw(t) for t in extras]
            rig.sinks[name].layers.clear()
            if width == 1:
                c = chunks[0]
                out = rt.prefill_chunk(x, cache, c.slot_id, c.actual_start, c.actual_end, loop_handoff=extras or None)
            else:
                out = rt.prefill_forward(x, cache, chunks, loop_handoff=extras or None)
            if not trace:
                assert rig.sinks[name].layers == [l for l in ACKS[name] for _ in batch]
            if extras:
                probe = rt._new_loop_sender(rt.model.loop_index_sets)
                for k, c in enumerate(chunks[: len(batch)]):
                    md = rt._loop_metadata_dev(c.slot_id, c.actual_start, c.actual_end)
                    probe.collect(cache.kvpe.storage, md, k)
                    received = _raw(probe.kvpe_packed[k])
                    if step == 0 and width == 2:
                        # A wrong slot must fail under the very same receiver comparison.
                        assert not _same(sent[1 - k], received), "indistinguishable slot prefixes"
                    assert _same(sent[k], received), (step, k, "Bank A")
                for src, dst in zip(sent[width:], rt.model.loop_index_sets, strict=True):
                    assert _same(src, _raw(dst)), (step, "top-k")

            segments = out if isinstance(out, list) else [out]
            outputs.append([ttnn.from_device(t) for t in segments])
            hidden = _host(mesh_device, segments[0]).reshape(
                mesh_device.shape[SP_AXIS], width, PREFILL_CHUNK_TOKENS_PER_CHIP, -1
            )
            for k, (req, i, _) in enumerate(batch):
                count = chunks[k].actual_end - chunks[k].actual_start
                rows = hidden[:, k].reshape(size, -1)[:count]
                key = (name, req, i)
                if width == 1:
                    expected[key] = rows.clone()
                    continue
                for n in [128, count] if i else [count]:
                    label = f"{key} trace={trace} step={step} rows=[{i*size},{i*size+n})"
                    metrics, errors = check(label, expected[key][:n], rows[:n], BARS["ref.chunked_vs_single"])
                    logger.info(f"{label} {metrics}")
                    failures.extend(errors)
        rig.release()
        return outputs

    for width, trace, plan in [(1, False, isolated), (2, False, packed), (2, True, packed)]:
        inputs = []
        for name in STAGES:
            inputs = run_stage(name, width, trace, plan, inputs)
            gc.collect()
    assert not failures, failures


@PACKED_MESH
@pytest.mark.timeout(0)
def test_glm54_packed_mtp(mesh_device, device_params, num_links):
    """A whole reduced GLM-5.4 stack with one MTP block and four decode aliases.

    Compare valid, unrotated final KV rows against isolated execution. A full chunk with
    a following token takes the provided path. The partial final chunk requires generation.
    """
    from itertools import zip_longest

    from models.demos.deepseek_v3_d_p.tests.test_glm_prefill_multiuser import (
        DISTINCT_USERS_MAX_PCC,
        PACKED_MTP_LEVEL_KV_PCC,
        _mtp_chunk_inputs,
        _read_real_rows,
        _token_ids,
    )

    if not is_blackhole():
        pytest.skip("GLM DSA ops are Blackhole-only")
    mesh_device.enable_program_cache()
    sp = mesh_device.shape[SP_AXIS]
    chunk = PREFILL_CHUNK_TOKENS_PER_CHIP * sp
    config = glm54_reduced_config(SEQ)
    weights = glm54_tier1_weights(config)
    lengths = [CHUNK + 1, CHUNK - 1]
    tokens = _token_ids(config, 2, max(lengths))
    requests = [
        [PrefillChunk(slot, start, min(start + chunk, length)) for start in range(0, length, chunk)]
        for slot, length in enumerate(lengths)
    ]
    t0 = time.perf_counter()

    def run(width, trace):
        rig = _Rig(
            mesh_device,
            device_params,
            num_links,
            glm54_reduced_config(SEQ),
            weights,
            use_trace=trace,
            names=["U"],
            width=width,
            users=2,
            mtp=True,
        )
        try:
            r, cache = rig.rt["U"], rig.caches["U"]
            _stage(f"MTP width={width} trace={trace} ready", t0, mesh_device)
            plan = (
                [[c] for request in requests for c in request]
                if width == 1
                else [list(pair) for pair in zip_longest(*requests, fillvalue=EMPTY_CHUNK)]
            )
            for chunks in plan:
                inputs = [_mtp_chunk_inputs(c, tokens, lengths, chunk, sp, 1) for c in chunks]
                levels = [v for _, _, v in inputs]
                x = r.make_forward_input([ids for ids, _, _ in inputs], [c.actual_start for c in chunks])
                mtp = r.make_forward_mtp_tokens([block for _, block, _ in inputs])
                if width == 1:
                    c = chunks[0]
                    r.prefill_chunk(
                        x, cache, c.slot_id, c.actual_start, c.actual_end, mtp_tokens=mtp, provided_levels=levels[0]
                    )
                else:
                    r.prefill_forward(x, cache, chunks, mtp_tokens=mtp, provided_levels=levels)
            rows = _read_real_rows(cache.kvpe, mesh_device, config.num_hidden_layers + 1, chunk, lengths)
            return [layers[-1].clone() for layers in rows]
        finally:
            rig.release()

    reference = run(1, False)
    overlap = check(
        "different requests", reference[0][: chunk - 1], reference[1][: chunk - 1], BARS["ref.chunked_vs_single"]
    )[0]
    assert overlap["pcc"] < DISTINCT_USERS_MAX_PCC
    for trace in (False, True):
        actual = run(2, trace)
        for slot, (ref, got) in enumerate(zip(reference, actual, strict=True)):
            for c in requests[slot]:
                start, end = c.actual_start, c.actual_end
                label = f"MTP slot={slot} trace={trace} rows=[{start},{end})"
                metrics, errors = check(label, ref[start:end], got[start:end], BARS["ref.chunked_vs_single"])
                logger.info(f"{label} {metrics}")
                assert not errors, errors
                assert metrics["pcc"] >= PACKED_MTP_LEVEL_KV_PCC[0]
