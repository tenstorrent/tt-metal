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
* Layer acks: G0 0, G1 1 2, G2 3 4, G3 5. The undivided runtime reports 0 through 5.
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
from models.demos.common.prefill.runners.runner_utils import MTP_PAD_TOKEN_ID, SP_AXIS, TP_AXIS, num_mtp_tokens
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import damp_gate_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.mrope import MediaSpan, frequencies, position_ids
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule, stage_indexer_types
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check
from models.demos.deepseek_v3_d_p.tests.glm54.rotary_tables import check_rotations
from models.demos.deepseek_v3_d_p.tests.glm54_weights import (
    GLM54ReducedConfig,
    glm54_moe_impl,
    glm54_reduced_config,
    glm54_tier1_weights,
)
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import sp_tp_rows
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import MediaGrid, MediaPositions
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig
from models.demos.deepseek_v3_d_p.tt.loop_handoff import LoopHandoffSender, write_kvpe_copy
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache
from tt_py_test_utils_common.measure.accuracy import assert_equal

SP = 8
CHUNK = PREFILL_CHUNK_TOKENS_PER_CHIP * SP
CHUNKS = [(0, CHUNK), (CHUNK, CHUNK + 3008)]  # (start, end): full, then partial reading the first from cache
SEQ = 8 * CHUNK  # cache length: a multiple of the chunk and of 8192 (KV slots start on DRAM bank 0)
FORMAT = MlaKvCacheFormat.SCALED_FP8
TOKEN_SEED = 11
STAGES = {"G0": (0, 1), "G1": (1, 2), "G2": (3, 2), "G3": (5, 1)}  # pass positions
ACKS = {"U": [0, 1, 2, 3, 4, 5], "G0": [0], "G1": [1, 2], "G2": [3, 4], "G3": [5]}


def _stage(msg: str, t0: float, mesh=None) -> None:
    """Log elapsed time and, when a mesh is supplied, L1_SMALL usage per bank."""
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


def _slot_bits(bits: list[torch.Tensor], slot: int) -> list[torch.Tensor]:
    """One slot of a two-slot ``_cache_bits``: KVPE and index planes lead with the slot, saved KV stacks slots by row."""
    return [t.chunk(2, dim=0 if len(t) > 1 else 2)[slot] for t in bits]


def _host(mesh_device, t: ttnn.Tensor) -> torch.Tensor:
    """[rows, hidden] fp32: rows concatenated over SP, hidden over TP (row order is the chips' order; the gate is
    row-wise, so it needs none)."""
    return sp_tp_rows(mesh_device, t, SP_AXIS, CHUNK).float()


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
        self.records = []

    def layers_completed(self, start, end, *key):
        self.records.extend((layer, *key) for layer in range(start, end))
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
        num_users: int = 1,
        plan=None,
        model_cfg=GLM54ReducedConfig,
        mtp_levels: int = 0,
    ):
        self.mesh, self.config, self.use_trace = mesh_device, config, use_trace
        schedule = pass_schedule(config)
        self.rt, self.caches, self.sinks, self.taps = {}, {}, {}, {}
        for name in names:
            if isinstance(name, int):
                rs = plan.rank_slice(name)
                first, last = name == 0, name + 1 == plan.num_stages
            else:
                first_pos, n_pos = (0, len(schedule)) if name == "U" else STAGES[name]
                rs = schedule.rank_slice(first_pos, n_pos)
                first, last = first_pos == 0, first_pos + n_pos == len(schedule)
            loop_passes = None if name == "U" else rs.loop_passes
            rt_config = TtGlm54RuntimeConfig(
                num_layers=rs.num_layers,
                max_seq_len=SEQ,
                mesh_shape=tuple(mesh_device.shape),
                sp_axis=SP_AXIS,
                tp_axis=TP_AXIS,
                chunk_size=CHUNK,
                num_users=num_users,
                num_links=num_links,
                topology=per_axis_topology(device_params["fabric_config"]),
                capacity_factor=8,
                gate_fallback_mode=GateComputeMode.DEVICE_FP32,
                model_cfg=model_cfg,
                moe_impl=glm54_moe_impl(),
                routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
                sparse_kv_cache_format=FORMAT,
                use_trace=use_trace,
                tp_shard_kv=True,
                first_layer_idx=rs.first_layer,
                is_first_rank=first,
                is_last_rank=last,
                visit_plan=plan if isinstance(name, int) else None,
                loop_passes=loop_passes,
                loop_gates=weights.gates,
                mtp_levels=mtp_levels,
            )
            sd = weights.state_dict
            state_dict = {
                **{k: v for k, v in sd.items() if k in ("norm_weight", "lm_head_weight")},
                "embed_weight": sd["embed_weight"],
                "layers": sd["layers"][rs.first_layer : rs.first_layer + rs.num_layers],
            }
            rt = TtGlm54Runtime(mesh_device, config, state_dict, rt_config)
            types = stage_indexer_types(config, loop_passes or ())
            n_mtp = mtp_levels if last else 0  # MTP's layer takes the slots after the stage's own.
            n_index = sum(1 for t in types[rs.first_layer : rs.first_layer + rs.num_layers + n_mtp] if t == "full")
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
                    num_kvpe_cache_layers=rs.num_layers + n_mtp,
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
            rt.set_layer_completion_sink(self.sinks[name])
            if use_trace:
                rt.capture_trace(self.caches[name])
            elif "U" in names:
                taps = self.taps[name] = []
                for view in rt._visits.values() or [rt]:
                    view._on_layer_hidden = lambda layer, x, taps=taps: taps.append((layer, _raw(x)))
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


def _mesh_8x4(l1_small_size):
    return pytest.mark.parametrize(
        "mesh_device, device_params, num_links",
        [
            pytest.param(
                (8, 4),
                torus_xy_device_params(
                    fabric_payload_size=model_fabric_payload("glm_5_4"), l1_small_size=l1_small_size
                ),
                2,
                marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
                id="torus-xy-8x4",
            )
        ],
        indirect=["mesh_device", "device_params"],
    )


_stage_mesh = _mesh_8x4(GLM54Adapter.l1_small_size)


def _upload(mesh_device, host: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.to_device(host, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _stage_inputs(mesh_device):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    t0 = time.perf_counter()
    mesh_device.enable_program_cache()
    config = glm54_reduced_config(SEQ)
    weights = glm54_tier1_weights(config)
    tokens = torch.randint(0, config.vocab_size, (SEQ,), generator=torch.Generator().manual_seed(TOKEN_SEED)).tolist()
    _stage("weights generated", t0)
    return t0, config, weights, tokens


@_stage_mesh
@pytest.mark.timeout(0)
def test_glm54_stages_on_device(mesh_device, device_params, num_links):
    t0, config, weights, tokens = _stage_inputs(mesh_device)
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
            g2_bank_a["before"] = _raw(probe.kvpe_packed)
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
            _upload(mesh_device, feed[c][0]), cache, None, None, None, metadata_msg=_record(r, 0, start, end)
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
            _upload(mesh_device, x1),
            cache,
            None,
            None,
            None,
            metadata_msg=_record(r, 0, start, end),
            loop_handoff=[_upload(mesh_device, t) for t in handoff],
        )
        return [x2]

    def g3_step(r, cache, c, start, end, rep):
        r.prefill_chunk(
            _upload(mesh_device, feed[c][0]), cache, None, None, None, metadata_msg=_record(r, 0, start, end)
        )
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
        # Compare valid rows exactly. Repeated replays alone cannot detect a consistent difference from eager.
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


@_stage_mesh
@pytest.mark.timeout(0)
def test_glm54_media_stages(mesh_device, device_params, num_links):
    """One capture per stage. The two requests share table addresses but own separate physical KV rows."""
    t0, config, weights, tokens = _stage_inputs(mesh_device)
    a, other = MediaGrid(5024, 16, 24), MediaGrid(5024, 12, 32)
    tail = 2 * CHUNK + 287
    phases = {}
    for grid in (None, a, other):
        media = [] if grid is None else [MediaSpan(grid.start, grid.end, grid.height, grid.width)]
        phases[grid] = frequencies(position_ids(tail, media)[0])

    # First run the same text and media requests in isolation. Slot B then overwrites A's first
    # slab with text between A's chunks. Finally change only the grid and reset to fresh text.
    schedule = [
        ("text", 1, 0, None),
        ("alone0", 0, 0, a),
        ("alone1", 0, CHUNK, a),
        ("alone2", 0, 2 * CHUNK, a),
        ("a0", 0, 0, a),
        ("b", 1, 0, None),
        ("a1", 0, CHUNK, a),
        ("a2", 0, 2 * CHUNK, a),
        ("other0", 0, 0, other),
        ("other1", 0, CHUNK, other),
        ("fresh", 0, 0, None),
    ]

    def run_stage(name, rig, feed, expected):
        rt, cache = rig.rt[name], rig.caches[name]
        nxt = {}
        for rep in range(2):
            baseline = not rig.use_trace and rep == 0
            outputs = {}
            for tag, slot, start, grid in schedule:
                end = min(start + CHUNK, tail)
                positions = None
                if grid is not None:
                    positions = MediaPositions(grids=(grid,)) if start < grid.end else MediaPositions(grid.offset)
                record = (slot, start, end)
                kwargs = {}
                if rig.use_trace:
                    kwargs["metadata_msg"] = _record(rt, *record)
                    if grid is None:
                        record = (None, None, None)  # existing text path knows only the device record
                if name == "G0":
                    x = rt.make_chunk_input(tokens[start:end] + [0] * (start + CHUNK - end))
                else:
                    x, *extra = [_upload(mesh_device, t) for t in feed[tag]]
                    if extra:
                        kwargs["loop_handoff"] = extra
                out = rt.prefill_chunk(x, cache, *record, media_positions=positions, **kwargs)
                if rep == 0:
                    check_rotations(rt, start, end, phases[grid], CHUNK, SP)
                    if tag == "fresh" and rig.use_trace:
                        check_rotations(rt, CHUNK, 2 * CHUNK, phases[None], CHUNK, SP)
                        check_rotations(rt, 2 * CHUNK, tail, phases[None], CHUNK, SP)
                if out is not None:
                    segments = out if isinstance(out, list) else [out]
                    if rep == 0:
                        nxt[tag] = segments = [ttnn.from_device(t) for t in segments]
                    rows = _host(mesh_device, segments[0])[: end - start].clone()
                    assert torch.isfinite(rows).all()
                    outputs[tag] = rows
                    if baseline:
                        expected[tag] = rows
                    else:
                        assert _same([expected[tag]], [rows]), (name, tag, rig.use_trace, rep)
                if tag in ("alone2", "b", "a2", "other1", "fresh"):
                    snapshot = _cache_bits(cache, rt.model)
                    if tag == "b":
                        b_cache = [t.clone() for t in _slot_bits(snapshot, 1)]
                    if tag == "alone2":
                        isolated = [t.clone() for t in _slot_bits(snapshot, 0)]
                    if tag == "a2":
                        assert _same(isolated, _slot_bits(snapshot, 0)), name
                    if tag in ("a2", "other1", "fresh"):
                        assert _same(b_cache, _slot_bits(snapshot, 1)), name
                        key = f"cache.{tag}"
                        if baseline:
                            expected[key] = snapshot
                        else:
                            assert _same(expected[key], snapshot), (name, tag, rig.use_trace, rep)
            if outputs:
                for tag in ("b", "fresh"):
                    assert _same([outputs["text"]], [outputs[tag]]), f"{name} {tag} differs from text"
                for i in range(3):
                    assert _same([outputs[f"alone{i}"]], [outputs[f"a{i}"]]), f"{name} interleaved chunk {i} differs"
                for tag in ("a0", "other0"):
                    same = _same([outputs["text"][: a.start]], [outputs[tag][: a.start]])
                    assert same, f"{name} {tag} changes the text before the media"
                assert not torch.equal(outputs["a0"][a.start :], outputs["text"][a.start :])
                assert not torch.equal(outputs["a1"][:320], outputs["other1"][:320])
            _stage(f"{name} media schedule trace={rig.use_trace} rep={rep}", t0, mesh_device)
        return nxt

    feeds = {False: {}, True: {}}
    for name in STAGES:
        expected = {}
        for trace in (False, True):
            rig = _Rig(
                mesh_device, device_params, num_links, config, weights, use_trace=trace, names=[name], num_users=2
            )
            _stage(f"{name} media runtime trace={trace} ready", t0, mesh_device)
            try:
                feeds[trace] = run_stage(name, rig, feeds[trace], expected)
            finally:
                rig.release()


class _VisitConfig(GLM54ReducedConfig):
    NUM_LAYERS = 8
    LOOP_FIRST_LAYER = 2
    LOOP_LAST_LAYER = 5
    INDEX_TOPK_PATTERN = "FSFFSFFS"  # The third stage starts inside the loop's second top-k group.


def _random_mtp(monkeypatch, tmp_path, config, model_cfg, state_dict):
    """Seeded MTP weights for every runtime built after this, and the tail MTP needs on the last stage."""
    from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_norm_weight, glm_random_layer_state_dict
    from models.demos.deepseek_v3_d_p.tests.mtp_prefill.conftest import random_mtp_state_dict
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.mtp_config import MTPConfig
    from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import enable_mtp_indexer_slot
    from models.demos.deepseek_v3_d_p.tt.runners import weight_categories

    layer = enable_mtp_indexer_slot(config)
    mtp = MTPConfig.from_hf_config(config, num_levels=1)
    assert mtp.mtp_layer_idx == layer
    moe = state_dict["layers"][-1]
    weights = {
        "mtp": random_mtp_state_dict(mtp),
        "layer": glm_random_layer_state_dict(
            config, model_cfg, layer, TOKEN_SEED, experts=(moe["routed_expert_weights"], moe["shared_expert_weights"])
        ),
    }
    state_dict.update(
        norm_weight=glm_norm_weight(config.hidden_size, TOKEN_SEED), lm_head_weight=state_dict["embed_weight"]
    )
    build = TtGlm54Runtime._build_mtp_predictor

    def build_predictor(self):
        # The builder derives MTP's cache from the trunk's, which these stages do not have.
        self.config.weight_cache_path = tmp_path / "trunk"
        try:
            build(self)
        finally:
            self.config.weight_cache_path = None

    monkeypatch.setattr(TtGlm54Runtime, "_build_mtp_predictor", build_predictor)
    monkeypatch.setattr(TtGlm54Runtime, "_mtp_config_and_cache", lambda self, k: (mtp, tmp_path / "mtp"))
    monkeypatch.setattr(TtGlm54Runtime, "_can_build_missing_cache", lambda self: True)
    monkeypatch.setattr(weight_categories, "load_mtp_state_dict", lambda *args: weights)


def _mtp_planes(rig, name, chunks) -> list[torch.Tensor]:
    """MTP's KV and index keys in every slot, on every chip: the last layer plane of each user."""
    caches, users = rig.caches[name], 1 + max(slot for slot, _, _ in chunks)
    planes = []
    for t in _raw(caches.kvpe.storage) + _raw(caches.index):
        t = _bits(t)
        layers = t.shape[0] // users
        planes += [t[slot * layers + layers - 1] for slot in range(users)]
    return planes


# Several models with MTP share this mesh, which takes more semaphores than the one model a serving mesh holds.
@_mesh_8x4(2 * GLM54Adapter.l1_small_size)
@pytest.mark.timeout(0)
def test_glm54_visits_on_device(mesh_device, device_params, num_links, monkeypatch, tmp_path):
    """Every eager block and MTP's KV match U. Replay both visits on one model after another lane used the same scratch."""
    from models.demos.common.prefill.runners.visit_plan import owner_visits, streamed
    from models.demos.deepseek_v3_d_p.tests.glm54_weights import Glm54Weights
    from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict

    if not is_blackhole():
        pytest.skip("GLM DSA ops are Blackhole-only")
    cfg = _VisitConfig
    t0 = time.perf_counter()
    mesh_device.enable_program_cache()
    config = glm54_reduced_config(SEQ)
    config.num_hidden_layers = cfg.NUM_LAYERS
    config.loop_first_layer, config.loop_last_layer = cfg.LOOP_FIRST_LAYER, cfg.LOOP_LAST_LAYER
    config.indexer_types = cfg.indexer_types()
    # As in glm54_pp8, a chunk every two rounds returns to a loop stage five rounds later, so three share the loop.
    plan = streamed(owner_visits(pass_schedule(config), config.indexer_types, (2, 4, 6)), 2, (0, 1, 2, 6, 7, 8))
    assert plan.depth == 3
    stages = plan.num_stages
    weights = Glm54Weights(
        glm_random_transformer_state_dict(config, cfg, 8, seed=TOKEN_SEED, share_experts=True),
        GLM54Adapter().loop_gate_weights(config),
    )
    _random_mtp(monkeypatch, tmp_path, config, cfg, weights.state_dict)
    _stage("visit weights ready", t0)
    chunks = [(0, 0, CHUNK), (1, 0, CHUNK), (0, CHUNK, 2 * CHUNK), (0, 2 * CHUNK, 2 * CHUNK + 3008), (0, 0, CHUNK)]
    gen = torch.Generator().manual_seed(TOKEN_SEED)
    tokens = [
        torch.randint(0, config.vocab_size, (end - start,), generator=gen).tolist() + [0] * (CHUNK - end + start)
        for _, start, end in chunks
    ]
    # Each chip's last rows predict from ids past its block, the last chip's from past the chunk. A partial chunk has
    # none: MTP then takes the token the trunk generates.
    levels = [int(end - start == CHUNK) for _, start, end in chunks]
    ahead = [
        (
            torch.randint(0, config.vocab_size, (num_mtp_tokens(1),), generator=gen).tolist()
            if provided
            else [MTP_PAD_TOKEN_ID] * num_mtp_tokens(1)
        )
        for provided in levels
    ]
    # The visits in the order of their rounds. The last chunk reuses slot 0, so it waits for the others in a new epoch.
    epochs = [range(0, 4), range(4, 5)]
    operations = [
        (i, n % plan.depth, epoch[n])
        for epoch in epochs
        for _, i, n in sorted(
            (n * plan.interval + t, i, n) for n in range(len(epoch)) for i, t in enumerate(plan.starts)
        )
    ]
    args = (mesh_device, device_params, num_links, config, weights)
    opts = dict(plan=plan, num_users=2, model_cfg=cfg, mtp_levels=1)
    feeds, expected, caches = {}, {}, {}

    def inputs(rt, i, c):
        if not i:
            view = rt._visits[0] if rt._visits else rt
            return [view.make_chunk_input(tokens[c]), view.make_mtp_tokens_input(tokens[c] + ahead[c])]
        return [_upload(mesh_device, x) for x in feeds[i - 1, c]]

    # U runs its normal pre-sends. Every cut must preserve its attention grid.
    rig = _Rig(*args, use_trace=False, names=["U", *range(stages)], **opts)
    try:
        _stage("eager visit owners compiled", t0, mesh_device)
        undivided = rig.rt["U"]
        for c, key in enumerate(chunks):
            ids, mtp_tokens = inputs(undivided, 0, c)
            undivided.prefill_chunk(ids, rig.caches["U"], *key, mtp_tokens=mtp_tokens, provided_levels=levels[c])
            expected[c] = list(rig.taps["U"])
            rig.taps["U"].clear()
        for i, lane, c in operations:
            v = plan.visits[i]
            s = v.stage
            rt = rig.rt[s]
            out = rt.run_visit(i, lane, inputs(rt, i, c), rig.caches[s], *chunks[c], provided_levels=levels[c])
            feeds[i, c] = [ttnn.from_device(t) for t in out]
            taps = rig.taps[s]
            assert len(taps) == v.stop - v.start
            for pos, (layer, h) in enumerate(taps, v.start):
                ref_layer, ref = expected[c][pos]
                assert layer == ref_layer
                for chip, (got, want) in enumerate(zip(h, ref, strict=True)):
                    assert_equal(
                        want, got, name=f"visit {i} chunk {c} pos {pos} layer {layer} chip {chip}", bitwise=True
                    )
                assert all(torch.isfinite(t.float()).all() for t in h), (i, c, pos)
            taps.clear()
        for s in range(stages):
            assert all(x is None for x in rig.rt[s]._live)
            caches[s] = _cache_bits(rig.caches[s], rig.rt[s].model)
        for got, want in zip(*(_mtp_planes(rig, name, chunks) for name in (stages - 1, "U")), strict=True):
            assert want.any() and torch.equal(got, want), "MTP's KV differs from the undivided model's"
    finally:
        rig.release()
    del rig, rt, undivided, out
    expected.clear()
    gc.collect()
    _stage("eager visits match every block", t0)
    # Give one traced owner the mesh at a time. Feed it the actual eager wire tensors in schedule order.
    for s in range(stages):
        rig = _Rig(*args, use_trace=True, names=[s], **opts)
        try:
            rt = rig.rt[s]
            _stage(f"stage {s} visits captured", t0, mesh_device)
            rig.sinks[s].records.clear()
            acks = []
            own = [op for op in operations if plan.visits[op[0]].stage == s]
            waiting = {}
            for n, (i, lane, c) in enumerate(own):
                v = plan.visits[i]
                # The next chunk of the stage's other visit waits in that visit's input buffers meanwhile.
                for j, _, d in own[n + 1 :]:
                    if j != i and j not in waiting:
                        waiting[j] = d
                        for src, dst in zip(inputs(rt, j, d), rt.visit_inputs(j), strict=True):
                            ttnn.copy(src, dst)
                last = i + 1 == len(plan.visits)  # MTP completes at the position after the schedule.
                acks.extend((pos, *chunks[c]) for pos in range(v.start, v.stop + last))
                arrived = waiting.pop(i, None) == c
                out = rt.run_visit(
                    i,
                    lane,
                    rt.visit_inputs(i) if arrived else inputs(rt, i, c),
                    rig.caches[s],
                    *chunks[c],
                    provided_levels=levels[c],
                )
                assert len(out) == len(feeds[i, c])
                for j, (got, ref) in enumerate(zip(out, feeds[i, c])):
                    want = _upload(mesh_device, ref)
                    assert _same(_raw(got), _raw(want)), (i, c, j)
                    del want
                for j, d in waiting.items():
                    for k, (got, want) in enumerate(zip(rt.visit_inputs(j), inputs(rt, j, d), strict=True)):
                        assert _same(_raw(got), _raw(want)), f"visit {i} changed input {k} of visit {j}, chunk {d}"
            assert rig.sinks[s].records == acks
            assert _same(caches[s], _cache_bits(rig.caches[s], rt.model)), s
            del rt, out
        finally:
            rig.release()
        gc.collect()
