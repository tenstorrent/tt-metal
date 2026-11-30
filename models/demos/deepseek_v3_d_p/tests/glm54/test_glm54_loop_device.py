# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 loop schedule and damp gates on device: the tier-1 reduced stack (tests/glm54_weights.py) as one
TtGlm54Transformer on the 8x4 mesh, running

    L0 prelude | L1 L2 (pass 1) | gate 1 | L1 L2 again, the same blocks (pass 2) | gate 2 | L3 coda

Pass 2 runs the two-bank attention (q171.2.5/q171.2.6: pass-1 KVPE at the pass-1 group's top-k plus its own
window); its CPU step is ``glm54_pass2_layer_reference`` on the pass-1 step's KVPE and top-k. The run is one chunk.
What this test owns is the schedule, the gates and the pass-2 wiring: which tensor each step reads, that pass 2
reruns the pass-1 weights on pass 1's top-k, and the gate math.

Checks, all on rows < ROWS (below index_topk every causal key is selected and a row depends on nothing after it,
so the CPU reference needs only those rows):

* Teacher-forced, per step: each CPU step on the device's own input against the device's output. Gates: the
  gate bars (``accuracy.BARS``) on x_k, the update x_k - x_{k-1} and the per-token beta implied by the update
  (scale checks: NRMSE and the update's gain). Layers: the layer's contribution (output - input) under the
  contribution bar (PCC 0.95, the load bar, plus NRMSE and gain).
  The block after each gate (pass-2 entry, coda entry) must also fit the gate output better than either gate
  input (attribution: catches a skipped gate, which the contribution bar alone misses after gate 2).
* Negative controls: the checks against wiring faults computed on CPU (pass 2 on another layer's weights; gate 2
  with gate 1's weights or reading x0; gate 1 reading its pass output) must fail, or they could not see them.
* Free-running over these rows: the device chain against the CPU chain of these steps, reported only. The
  free-running bar is ``test_glm54_stack_free_running_on_device``'s, against ``glm54_stack_reference``.

This is the one owner of layer loading on device. Determinism and trace replay of the looped stack are
``test_glm54_loop_chunks_on_device``'s (its first chunk is this test's chunk).
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_positions
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import glm_decoder_layer_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import (
    LoopPass2MLAReference,
    damp_gate_reference,
    glm54_pass2_layer_reference,
    loop_schedule,
    pass1_indices,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_4.loop import ffn_weight_kwargs, mla_weights_with_indexer
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import (
    BARS,
    LAYER0_GAIN_GAP,
    check,
    expect_known_failures,
    pearson,
)
from models.demos.deepseek_v3_d_p.tests.glm54.stack_floor import (
    FREE_CHUNKS,
    STREAM_TAPS,
    free_running_inputs,
    free_running_tokens,
    reference_streams,
    run_reference,
    site_errors,
    step_names,
    teacher_forced,
)
from models.demos.deepseek_v3_d_p.tests.glm54_weights import (
    GLM54ReducedConfig,
    glm54_reduced_config,
    glm54_tier1_weights,
)
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.glm54.transformer import TtGlm54Transformer
from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat, init_kvpe_cache, init_mla_kv_cache

ROWS = 512
BETA_MAX_ABS_ERR = 0.01  # as test_glm54_damp_gate
SP = 8
CHUNK = PREFILL_CHUNK_TOKENS_PER_CHIP * SP
TOKEN_SEED = 5


def _stage(msg: str, t0: float) -> None:
    logger.info(f"[stage +{time.perf_counter() - t0:7.1f}s] {msg}")


def _step_names(config) -> list[tuple[str, object]]:
    """(intermediate name, LoopStep) in execution order: the device forward's names for the reference schedule."""
    names = []
    for s in loop_schedule(
        config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, config.loop_count
    ):
        if s.kind == "gate":
            names.append((f"gate{s.loop_pass}", s))
        else:
            names.append((f"layer_{s.layer}" if s.loop_pass <= 1 else f"layer_{s.layer}.pass{s.loop_pass}", s))
    return names


class _CpuSteps:
    """CPU steps on ROWS rows. Every pass-1 layer call gets a fresh MLA reference (one chunk) and records it with the
    top-k it attended at; a pass-2 call attends that pass-1 KVPE at that top-k plus its own window (A2-A6). Shared
    layers take the preceding full layer's top-k."""

    def __init__(self, config, weights):
        self.config, self.layers, self.gates = config, weights.state_dict["layers"], weights.gates
        self.pass1 = {}  # layer -> (its pass-1 MLA reference, the top-k it attended at)

    def _mla(self, idx: int):
        w = self.layers[idx]
        return SparseMLAReference(self.config, mla_weights_with_indexer(self.config, w["mla_weights"]), seq_len=ROWS)

    def layer(self, idx: int, x: torch.Tensor, topk=None, *, weights_of: int | None = None, loop_pass: int = 1):
        if loop_pass >= 2:
            return self._pass2_layer(idx, x, weights_of=weights_of), topk
        w = self.layers[idx if weights_of is None else weights_of]
        mla = self._mla(idx if weights_of is None else weights_of)
        shared = self.config.indexer_types[idx] == "shared"
        out, _, tk = glm_decoder_layer_reference(
            self.config,
            None,
            w["attn_norm_weight"],
            w["ffn_norm_weight"],
            x.unsqueeze(0).to(torch.bfloat16),
            ROWS,
            indexer_topk=topk if shared else None,
            return_indexer_topk=True,
            mla_ref=mla,
            **ffn_weight_kwargs(w),
        )
        used = topk if shared else tk
        if weights_of is None:
            self.pass1[idx] = (mla, used)
        return out[0].float(), used

    def _pass2_layer(self, idx: int, x: torch.Tensor, *, weights_of: int | None = None) -> torch.Tensor:
        """Pass 2 of layer idx on pass 1's KVPE and top-k of idx; `weights_of` swaps in another layer's weights."""
        bank_a, topk = self.pass1[idx]
        w_idx = idx if weights_of is None else weights_of
        w = self.layers[w_idx]
        attention = LoopPass2MLAReference(
            bank_a if weights_of is None else self._mla(w_idx),
            window=self.config.loop_window_size,
            latent_dim=self.config.kv_lora_rank,
        )
        res = glm54_pass2_layer_reference(
            self.config,
            attention,
            w["attn_norm_weight"],
            w["ffn_norm_weight"],
            x.unsqueeze(0).to(torch.bfloat16),
            kvpe_a=bank_a.kvpe_cache,
            indices_a=pass1_indices(topk, 0, self.config.index_topk),
            **ffn_weight_kwargs(w),
        )
        return res.output[0].float()

    def gate(self, k: int, x_prev: torch.Tensor, h: torch.Tensor, *, weights_of: int | None = None):
        g = self.gates[(k if weights_of is None else weights_of) - 1]
        out, beta = damp_gate_reference(
            x_prev,
            h,
            norm_weight=g["norm_weight"],
            proj_weight=g["proj_weight"],
            proj_bias=g["proj_bias"],
            eps=self.config.rms_norm_eps,
        )
        return out.to(torch.bfloat16).float(), beta


def _free_reference(cpu: _CpuSteps, names, x: torch.Tensor) -> dict:
    """Free-running CPU chain of the schedule, named as the device's steps."""
    out, topk, pass_in = {}, None, None
    for name, s in names:
        if s.kind == "gate":
            x, _ = cpu.gate(s.loop_pass, pass_in, x)
            pass_in = None
        else:
            if s.loop_pass and pass_in is None:
                pass_in = x
            x, topk = cpu.layer(s.layer, x, topk, loop_pass=s.loop_pass)
        out[name] = x
    return out


def _implied_beta(x_prev, h, x_k):
    """Per-token scalar beta that best explains x_k - x_prev = beta * (h - x_prev) (least squares) [rows, 1]."""
    d = h - x_prev
    return ((x_k - x_prev) * d).sum(-1, keepdim=True) / (d * d).sum(-1, keepdim=True)


def _gate_check(dev_in, dev_h, dev_out, ref_out, ref_beta) -> tuple[dict, list]:
    """A gate step under the gate bars: x_k, the update x_k - x_{k-1}, and the per-token beta implied by the
    update (scale), plus beta's largest absolute error."""
    results = {
        "x_k": check("x_k", ref_out, dev_out, BARS["gate.x_k"]),
        "update": check("update", ref_out - dev_in, dev_out - dev_in, BARS["gate.update"]),
        "beta": check("implied beta", ref_beta, _implied_beta(dev_in, dev_h, dev_out), BARS["gate.beta"]),
    }
    scores = {k: m for k, (m, _) in results.items()}
    failures = [f for _, fails in results.values() for f in fails]
    scores["beta_max_abs_err"] = float((_implied_beta(dev_in, dev_h, dev_out) - ref_beta).abs().max())
    if scores["beta_max_abs_err"] > BETA_MAX_ABS_ERR:
        failures.append(f"implied beta max abs err {scores['beta_max_abs_err']:.3e} > {BETA_MAX_ABS_ERR}")
    return scores, failures


def _layer_check(dev_in, dev_out, ref_out) -> tuple[dict, list]:
    """A layer step under the contribution bar: the layer's contribution (output - input) on the device's input."""
    metrics, failures = check("contribution", ref_out - dev_in, dev_out - dev_in, BARS["layer.contribution"])
    return {"contribution": metrics}, failures


def _build(mesh_device, device_params, num_links, config, weights, num_slots: int = 1, max_seq: int = CHUNK):
    """The stack and its caches: num_slots user slots of max_seq pass-1 positions (the cache adds the window ring)."""
    sp_axis, tp_axis = 0, 1
    n = config.num_hidden_layers
    transformer = TtGlm54Transformer(
        mesh_device=mesh_device,
        config=config,
        model_cfg=GLM54ReducedConfig,
        state_dict={**weights.state_dict, "loop_gates": weights.gates},
        num_layers=n,
        seq_len=CHUNK,
        dispatch_buffer_capacity_factor=8,
        num_links=num_links,
        topology=per_axis_topology(device_params["fabric_config"]),
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        gate_fallback_mode=GateComputeMode.DEVICE_FP32,
        is_chunked=True,
        slot_num=num_slots,
        max_seq_len=max_seq,
        routing_use_l1_small_for_semaphores=GLM53Adapter.routing_use_l1_small_for_semaphores,
        tp_shard_kv=True,
        sparse_kv_cache_format=MlaKvCacheFormat.BF16_RM,
    )
    # Pass 2 keeps its window in a ring past each slot's pass-1 positions: the transformer names the cache length.
    kvpe_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.BF16_RM,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=transformer.kv_cache_seq_len,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        num_kvpe_cache_layers=n,
        num_users=num_slots,
    )
    index_kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=config.index_head_dim,
        mesh_device=mesh_device,
        seq_len=transformer.kv_cache_seq_len,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        num_kvpe_cache_layers=full_indexer_rank(config, n),
        num_users=num_slots,
        dtype=ttnn.bfloat8_b,
    )
    return transformer, kvpe_cache, index_kv_cache


def _scalar(mesh_device, val: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([val], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _cache_tensors(kvpe_cache, index_kv_cache) -> list[ttnn.Tensor]:
    """Every device tensor the forward writes caches into (KVPE storage and the index-key cache)."""
    return [kvpe_cache.storage, index_kv_cache]


def _raw_host(t: ttnn.Tensor) -> list[torch.Tensor]:
    """Per-device host copies, bit-exact (no composition or dtype conversion beyond to_torch)."""
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _loop_config(max_seq: int):
    config = glm54_reduced_config(max_seq)
    config.loop_window_format = "bf16"  # the window lives in the KVPE cache, which this test keeps in BF16_RM
    return config


def loop_accuracy(config, weights, dev: dict) -> list[str]:
    """test_glm54_loop_on_device's CPU checks on its device step outputs ``dev`` (rows < ROWS, natural order): the
    teacher-forced step checks, the negative controls and the free-running report (module docstring), on the tier-1
    ``weights`` the device ran. Returns every failure."""
    t0 = time.perf_counter()
    names = _step_names(config)
    failures = []
    cpu = _CpuSteps(config, weights)
    report, prev, pass_in, topk, gate_inputs = {}, "embed", None, None, None
    for name, s in names:
        if s.kind == "gate":
            ref_out, ref_beta = cpu.gate(s.loop_pass, dev[pass_in], dev[prev])
            scores, fails = _gate_check(dev[pass_in], dev[prev], dev[name], ref_out, ref_beta)
            gate_inputs = {"pass output (gate skipped)": prev, "pass input": pass_in}
            pass_in = None
        else:
            if s.loop_pass and pass_in is None:
                pass_in = prev
            ref_out, topk_out = cpu.layer(s.layer, dev[prev], topk, loop_pass=s.loop_pass)
            scores, fails = _layer_check(dev[prev], dev[name], ref_out)
            if gate_inputs is not None:
                # Attribution: the block after a gate must match the CPU step on the gate output better than on
                # either gate input. The contribution bar alone cannot tell gate 2's output from its pass output
                # (beta2 ~0.9 makes them close; CPU-measured PCC 0.975 for the fault, above the contribution bar).
                own_pcc = pearson(ref_out - dev[prev], dev[name] - dev[prev])
                for label, alt in gate_inputs.items():
                    alt_ref = cpu.layer(s.layer, dev[alt], topk, loop_pass=s.loop_pass)[0]
                    alt_pcc = pearson(alt_ref - dev[prev], dev[name] - dev[prev])
                    scores[f"vs {label}"] = alt_pcc
                    if alt_pcc >= own_pcc:
                        fails.append(f"output fits input '{alt}' ({alt_pcc:.5f}) as well as '{prev}'")
                gate_inputs = None
            topk = topk_out
        report[name] = scores
        failures += [f"{name}: {f}" for f in fails]
        prev = name
    for name, scores in report.items():
        logger.info(f"teacher-forced {name}: {scores}")
    _stage("teacher-forced checks done", t0)

    # Negative controls (CPU): each fault must fail the check above that owns it.
    controls = {
        "pass 2 on another layer's weights (L3)": _layer_check(
            dev["gate1"], dev["layer_1.pass2"], cpu.layer(1, dev["gate1"], weights_of=3, loop_pass=2)[0]
        ),
        "gate 2 with gate 1's weights": _gate_check(
            dev["gate1"],
            dev["layer_2.pass2"],
            dev["gate2"],
            *cpu.gate(2, dev["gate1"], dev["layer_2.pass2"], weights_of=1),
        ),
        "gate 2 reads x0": _gate_check(
            dev["gate1"], dev["layer_2.pass2"], dev["gate2"], *cpu.gate(2, dev["layer_0"], dev["layer_2.pass2"])
        ),
    }
    beta_h = cpu.gate(1, dev["layer_2"], dev["layer_2"])[1]
    controls["gate 1 beta reads its pass output"] = _gate_check(
        dev["layer_0"],
        dev["layer_2"],
        dev["gate1"],
        (dev["layer_0"] + beta_h * (dev["layer_2"] - dev["layer_0"])).to(torch.bfloat16).float(),
        beta_h,
    )
    for name, (scores, fails) in controls.items():
        logger.info(f"control '{name}': {scores}")
        if not fails:
            failures.append(f"control '{name}' passes: the checks cannot see it")
    _stage("negative controls done", t0)

    # Free-running, reported only.
    free_ref = _free_reference(cpu, names, dev["embed"])
    logger.info(
        "free-running device vs reference PCC: "
        + ", ".join(f"{name} {pearson(free_ref[name], dev[name]):.5f}" for name, _ in names)
    )
    _stage("free-running reference done", t0)
    return failures


@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=moe_fabric_payload(GLM54ReducedConfig), l1_small_size=GLM53Adapter.l1_small_size
            ),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(0)
def test_glm54_loop_on_device(mesh_device, device_params, num_links):
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    t0 = time.perf_counter()
    sp = mesh_device.shape[0]
    assert sp == SP
    chunk_local = PREFILL_CHUNK_TOKENS_PER_CHIP
    config = _loop_config(CHUNK)
    assert ROWS <= config.index_topk
    weights = glm54_tier1_weights(config)
    assert all(g["proj_weight"].shape[0] == 1 for g in weights.gates), "tier 1 uses scalar gates"
    logger.info(f"tier-1 provenance: {weights.provenance}")
    _stage("weights ready", t0)
    transformer, kvpe_cache, index_kv_cache = _build(mesh_device, device_params, num_links, config, weights)
    names = _step_names(config)
    assert [(s.kind, s.loop_pass, s.layer) for s in transformer.steps] == [
        (s.kind, s.loop_pass, s.layer) for _, s in names
    ], "device schedule differs from the reference schedule"
    _stage("transformer built", t0)

    tokens = torch.randint(0, config.vocab_size, (CHUNK,), generator=torch.Generator().manual_seed(TOKEN_SEED))
    tt_tokens = ttnn.from_torch(
        torch.tensor(pack_forward_tokens([tokens.tolist()], [0], sp), dtype=torch.int64).reshape(sp, 1, chunk_local),
        device=mesh_device,
        dtype=ttnn.uint32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, 0)
        ),
    )
    positions = rotated_chunk_positions(0, sp, chunk_local)
    order = torch.tensor([positions[c][r] for c in range(sp) for r in range(chunk_local)])

    def natural(h: torch.Tensor) -> torch.Tensor:
        h = h.to(torch.float32)[0]
        nat = torch.empty_like(h)
        nat[order] = h
        return nat

    def eager():
        out = transformer.forward(
            tt_tokens,
            kvpe_cache,
            actual_isl=CHUNK,
            actual_start=0,
            actual_end=CHUNK,
            cache_user_id=0,
            return_intermediates=True,
            index_kv_cache=index_kv_cache,
        )
        ttnn.synchronize_device(mesh_device)
        return {k: natural(v) for k, v in out.items()}

    planner = transformer.layers[config.loop_first_layer].mla._push
    before = dict(planner.pushes)
    first = eager()
    pushes = {k: planner.pushes[k] - before.get(k, 0) for k in ("ALL", "PREFIX", "REST")}
    _stage("eager forward done", t0)
    failures = []
    # Sparse-KV pushes per forward of the FFSF stack (loop L1..L2, L2 reuses L1's top-k): pass 1's L1 pre-sends L2's
    # prefix and L2 pushes the rest; pass 2's L1 pushes all its rows and pre-sends L2's bank A (q171.3.18), L2 pushes
    # its ring rows. Without the pass-2 pre-send it would be ALL 2, PREFIX 1, REST 1.
    if pushes != {"ALL": 1, "PREFIX": 2, "REST": 2}:
        failures.append(f"sparse-KV pushes per forward {pushes}, expected ALL 1, PREFIX 2, REST 2")
    for name, _ in [("embed", None)] + names:
        assert torch.isfinite(first[name]).all(), f"{name} not finite"

    # --- accuracy on rows < ROWS: teacher-forced on the device's own step inputs (``loop_accuracy``).
    failures += loop_accuracy(config, weights, {k: v[:ROWS] for k, v in first.items()})
    assert not failures, failures


# (slot, start, end) of a two-slot, multi-chunk request mix: boundaries at 5120 (slot 0) and 96 (slot 1, rotated).
CHUNKS_SCHEDULE = [(0, 0, CHUNK), (1, 0, 96), (0, CHUNK, 2 * CHUNK), (1, 96, 96 + CHUNK)]


@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=moe_fabric_payload(GLM54ReducedConfig), l1_small_size=GLM53Adapter.l1_small_size
            ),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(0)
def test_glm54_loop_chunks_on_device(mesh_device, device_params, num_links):
    """The looped stack with real pass 2 over several chunks of two user slots (CHUNKS_SCHEDULE): every step finite;
    one capture on the trace-safe metadata path, replayed chunk by chunk across the boundaries and slots, matches the
    same metadata forward run eagerly bit for bit on every block output and on the whole KVPE and index caches; and
    the last chunk's forward is deterministic (check_determinism: eager repeats, replays, replay vs eager). Accuracy
    across chunks (the carried window vs a single-shot reference) is test_glm54_two_bank's."""
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    t0 = time.perf_counter()
    sp = mesh_device.shape[0]
    chunk_local = PREFILL_CHUNK_TOKENS_PER_CHIP
    max_seq = 3 * CHUNK
    config = _loop_config(max_seq)
    weights = glm54_tier1_weights(config)
    _stage("weights ready", t0)
    transformer, kvpe_cache, index_kv_cache = _build(
        mesh_device, device_params, num_links, config, weights, num_slots=2, max_seq=max_seq
    )
    names = [name for name, _ in _step_names(config)]
    _stage("transformer built", t0)

    g = torch.Generator().manual_seed(TOKEN_SEED)
    prompts = {slot: torch.randint(0, config.vocab_size, (2 * CHUNK,), generator=g) for slot in (0, 1)}

    def tokens(slot, start, end):
        chunk = torch.zeros(CHUNK, dtype=torch.int64)
        chunk[: end - start] = prompts[slot][start:end]
        return ttnn.from_torch(
            torch.tensor(pack_forward_tokens([chunk.tolist()], [start], sp), dtype=torch.int64).reshape(
                sp, 1, chunk_local
            ),
            device=mesh_device,
            dtype=ttnn.uint32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, 0)
            ),
        )

    def eager_schedule():
        outs = []
        for slot, start, end in CHUNKS_SCHEDULE:
            out = transformer.forward(
                tokens(slot, start, end),
                kvpe_cache,
                actual_isl=end - start,
                actual_start=start,
                actual_end=end,
                cache_user_id=slot,
                return_intermediates=True,
                index_kv_cache=index_kv_cache,
            )
            ttnn.synchronize_device(mesh_device)
            outs.append(out)
        return outs

    failures = []
    for (slot, start, end), out in zip(CHUNKS_SCHEDULE, eager_schedule()):
        for name in ["embed"] + names:
            assert torch.isfinite(out[name]).all(), f"slot {slot} chunk {start}: {name} not finite"
    _stage("eager schedule done", t0)

    metadata = ChunkMetadata(*(_scalar(mesh_device, v) for v in CHUNKS_SCHEDULE[0]))
    p_tokens = tokens(*CHUNKS_SCHEDULE[0])
    taps: list[ttnn.Tensor] = []

    def set_chunk(slot, start, end):
        for dst, v in zip(metadata.scalars, (slot, start, end)):
            ttnn.copy(_scalar(mesh_device, v), dst)
        ttnn.copy(tokens(slot, start, end), p_tokens)

    def meta_forward():
        taps.clear()
        transformer.forward(
            p_tokens,
            kvpe_cache,
            # As TtPrefillRuntime's traced forward: the full chunk turns the MoE's padding awareness on, and the real
            # bound comes from the metadata on device. None would capture a padding-unaware MoE (q171.2.11).
            actual_isl=CHUNK,
            actual_start=None,
            actual_end=None,
            cache_user_id=0,
            index_kv_cache=index_kv_cache,
            metadata=metadata,
            on_layer_hidden=lambda _layer, x: taps.append(x),
        )
        return list(taps)

    def snapshot(blocks):
        return [_raw_host(t) for t in blocks], [_raw_host(t) for t in _cache_tensors(kvpe_cache, index_kv_cache)]

    # One metadata pass first, so the reference pass and the traced pass start from a state the same path wrote: rows
    # of chunks later in the schedule are still the previous pass's when a chunk's caches are compared.
    for chunk in CHUNKS_SCHEDULE:
        set_chunk(*chunk)
        meta_forward()
    meta_eager = []
    for chunk in CHUNKS_SCHEDULE:
        set_chunk(*chunk)
        meta_eager.append(snapshot(meta_forward()))
    ttnn.synchronize_device(mesh_device)
    _stage("metadata eager schedule done", t0)
    set_chunk(*CHUNKS_SCHEDULE[0])
    with TracedStep(
        mesh_device,
        meta_forward,
        attach=transformer.set_trace_controller,
        detach=lambda: transformer.set_trace_controller(None),
    ) as traced:
        traced.capture()
        _stage(f"trace captured ({traced.controller.num_segments} segments)", t0)
        for chunk, expect in zip(CHUNKS_SCHEDULE, meta_eager):
            set_chunk(*chunk)
            traced.replay()
            got = snapshot(traced.output)
            for kind, a, b in (("block output", got[0], expect[0]), ("cache", got[1], expect[1])):
                if len(a) != len(b) or not all(all(torch.equal(x, y) for x, y in zip(p, q)) for p, q in zip(a, b)):
                    failures.append(f"traced replay of slot {chunk[0]} chunk {chunk[1]}: {kind}s differ from eager")
            logger.info(f"traced replay slot {chunk[0]} chunk {chunk[1]}-{chunk[2]} checked")
    _stage("traced replays checked", t0)
    # Determinism of one chunk's forward (the schedule's last, which rewrites its own rows with the same values):
    # eager repeats, trace replays and replay vs eager, every block output.
    set_chunk(*CHUNKS_SCHEDULE[-1])
    determinism = check_determinism(
        mesh_device,
        meta_forward,
        lambda: TracedStep(
            mesh_device,
            meta_forward,
            attach=transformer.set_trace_controller,
            detach=lambda: transformer.set_trace_controller(None),
        ),
    )
    if determinism:
        failures.append(f"last chunk {CHUNKS_SCHEDULE[-1]}: {determinism}")
    _stage("determinism checked", t0)
    assert not failures, failures


@pytest.mark.parametrize(
    "mesh_device, device_params, num_links",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                fabric_payload_size=moe_fabric_payload(GLM54ReducedConfig), l1_small_size=GLM53Adapter.l1_small_size
            ),
            2,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(0)
def test_glm54_stack_free_running_on_device(mesh_device, device_params, num_links):
    """The model-level bar: the tier-1 looped stack runs free on device (each step fed the device's previous output)
    over one slot's prompt in FREE_CHUNKS, against ``glm54_stack_reference`` on the same weights and tokens, chunked
    the same way, over all rows. Two bars, from one composition (stack_floor.py):

    * Sites (``accuracy.BARS["stack.site.<step>"]``): every step teacher-forced over the whole context (the CPU step
      fed the device's input of that step and chunk, ``teacher_forced``): a layer's contribution and a gate's update
      within the error the floor's noise assumes at that site.
    * Taps (``accuracy.BARS["stack.free.<tap>"]``, STREAM_TAPS: prelude out, pass-1 out, gate 1, pass-2 out, gate 2,
      coda out): PCC above, NRMSE below, and fitted gain within a band around, the reference's own drift when every
      site carries its error (worst of the seeds, with a margin).

    Per-chunk PCC is reported. The input is checked first: the device's embedding rows equal the reference's input.
    Known deviations (``accuracy.EXPECTED_FAILURES``: layer 0's gain at long context) make it an expected failure
    only when exactly they fail."""
    if not is_blackhole():
        pytest.skip("GLM DSA ops (indexer / sparse SDPA) are Blackhole-only")
    t0 = time.perf_counter()
    sp = mesh_device.shape[0]
    assert sp * PREFILL_CHUNK_TOKENS_PER_CHIP == CHUNK
    chunk_local = PREFILL_CHUNK_TOKENS_PER_CHIP
    config, weights, x, chunk = free_running_inputs()
    assert chunk == CHUNK
    tokens = free_running_tokens(config)
    _stage("weights ready", t0)
    transformer, kvpe_cache, index_kv_cache = _build(
        mesh_device, device_params, num_links, config, weights, max_seq=FREE_CHUNKS[-1][1]
    )
    _stage("transformer built", t0)

    steps = step_names(config)
    device = {name: [] for name in ["embed", *steps]}
    for start, end in FREE_CHUNKS:
        padded = torch.zeros(CHUNK, dtype=torch.int64)
        padded[: end - start] = tokens[start:end]
        tt_tokens = ttnn.from_torch(
            torch.tensor(pack_forward_tokens([padded.tolist()], [start], sp), dtype=torch.int64).reshape(
                sp, 1, chunk_local
            ),
            device=mesh_device,
            dtype=ttnn.uint32,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device, mesh_shape=tuple(mesh_device.shape), dims=mesh_shard_dims(0, 0)
            ),
        )
        out = transformer.forward(
            tt_tokens,
            kvpe_cache,
            actual_isl=end - start,
            actual_start=start,
            actual_end=end,
            cache_user_id=0,
            return_intermediates=True,
            index_kv_cache=index_kv_cache,
        )
        ttnn.synchronize_device(mesh_device)
        positions = rotated_chunk_positions(start, sp, chunk_local)
        offsets = torch.tensor([positions[c][r] - start for c in range(sp) for r in range(chunk_local)])
        for name in device:
            rows = out[name].to(torch.float32)[0]
            natural = torch.empty_like(rows)
            natural[offsets] = rows
            device[name].append(natural[: end - start])
        _stage(f"device chunk {start}-{end} done", t0)
    device = {name: torch.cat(rows) for name, rows in device.items()}
    assert torch.equal(device["embed"], x[0].float()), "the device embedding differs from the reference's input"

    reference = reference_streams(run_reference(config, weights, x, chunk))
    _stage("reference stack done", t0)
    with teacher_forced(config, device, FREE_CHUNKS) as forced:
        run_reference(config, weights, x, chunk)
    _stage("teacher-forced steps done", t0)
    sites, failures = site_errors(config, device, forced, {name: BARS[f"stack.site.{name}"] for name in steps})
    for name, metrics in sites.items():
        logger.info(f"teacher-forced site {name}: {metrics}")
    for name in STREAM_TAPS:
        metrics, fails = check(f"free-running {name}", reference[name], device[name], BARS[f"stack.free.{name}"])
        per_chunk = [pearson(reference[name][s:e], device[name][s:e]) for s, e in FREE_CHUNKS]
        logger.info(f"free-running {name}: {metrics}; per-chunk PCC {[round(p, 5) for p in per_chunk]}")
        failures += fails
    # Every bar holds except exactly the named known deviations (any other failure, or one of those passing, fails).
    known = expect_known_failures(failures)
    if known:
        pytest.xfail(f"{LAYER0_GAIN_GAP}: {known}")
