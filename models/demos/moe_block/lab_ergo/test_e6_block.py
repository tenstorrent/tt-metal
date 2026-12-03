# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E6: the whole MoE block (head -> dispatch -> experts + combine -> tail) on the QuietBox (1 x 4 mesh, TP ring).

Reuses models/demos/moe_block/tests/test_moe_block_models.py (its setup, accuracy, determinism and perf bodies) and
registers lab models / the QB mesh into block_cases at import (no shared file edited).

Run (all 4 chips: the plain runner):
  TT_MESH_GRAPH_DESC_PATH=$PWD/models/demos/moe_block/lab_ergo/qb_1x4_ring_mgd.textproto \\
    scripts/run_safe_pytest.sh models/demos/moe_block/lab_ergo/test_e6_block.py::test_e6_accuracy -s
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests/ttnn/unit_tests/operations/experimental/moe_block"))
sys.path.insert(0, str(REPO / "models/demos/moe_block/tests"))
import block_cases as bc  # noqa: E402
import test_moe_block_models as tm  # noqa: E402
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config  # noqa: E402
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params  # noqa: E402


class GLM53E64Config(GLM53Config):
    """GLM-5.3 with 64 routed experts: on the QB 1 x 4 the 4 x 4 Galaxy stage's per-chip load at 4 x the chunk."""

    NUM_ROUTED_EXPERTS = 64

    @staticmethod
    def moe_block_dims():
        import ttnn

        mb = ttnn.experimental.moe_block
        silu = mb.ExpertActivation(kind=mb.ExpertActivationKind.Silu)
        return (
            mb.MoEModelDims(
                num_experts=64,
                top_k=8,
                emb_dim=6144,
                routed_expert_hidden_dim=2048,
                routed_expert_activation=silu,
                router=mb.RouterSpec(score_func=mb.RouterScoreFunc.Sigmoid, route_scale=2.5),
                shared_expert_hidden_dim=2048,
                shared_expert_activation=silu,
            ),
            "silu",
        )


def _glm_weights(chips, K):
    import torch

    g = torch.Generator().manual_seed(3)
    gate = bc._bf16_gate(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, g)
    routed = bc._bf16_experts(K.NUM_ROUTED_EXPERTS, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)
    shared = bc._bf16_experts(1, K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, g)[0]
    return {"gate_weights": gate, "routed_expert_weights": routed, "shared_expert_weights": shared}


def _glm_reference(x, sd, K):
    return bc.glm_moe_reference(
        x.reshape(1, *x.shape),
        gate_weights=sd["gate_weights"],
        routed_expert_weights=sd["routed_expert_weights"],
        shared_expert_weights=sd["shared_expert_weights"],
        emb_dim=K.EMB_SIZE,
        num_experts_per_tok=K.NUM_EXPERTS_PER_TOKEN,
        n_group=K.NUM_EXPERT_GROUPS,
        topk_group=K.NUM_LIMITED_GROUPS,
        routed_scaling_factor=K.ROUTE_SCALE,
    ).float().reshape(x.shape)


bc.MODELS.setdefault(
    "glm53_e64",
    bc.BlockModel(
        "glm53_e64",
        GLM53E64Config,
        lambda chips: _glm_weights(chips, GLM53E64Config),
        lambda x, sd: _glm_reference(x, sd, GLM53E64Config),
        pcc=0.982,
        layer=6,
        x_scale=0.5,
    ),
)
bc.MESHES.setdefault("1x4-x", ((1, 4), torus_x_device_params, "mesh-1x4"))

# ---------------------------------------------------------------------------------------------------------------- Ergo
# The fabric payload the block's mesh opens with: a row + 32 B, at most the Blackhole maximum (H 8192 rows go as pieces)
_payload = bc.moe_block_fabric_payload
bc.moe_block_fabric_payload = lambda width: min(_payload(width), int(os.environ.get("E6_PAYLOAD", "12288")))


class ErgoE64Config(GLM53Config):
    """Amazon Ergo's MoE with 64 routed experts (16 a chip on the QB 1 x 4: the 4 x 4 stage's per-chip load at T / 4):
    sigmoid top-8, renormalized x sqrt(8); routed experts relu(x up)^2 down (non-gated, I 4096); the per-route output
    RMSNorm x g[e]; a shared expert relu2 (Is 8192) + RMSNorm x g_s. H 8192."""

    EMB_SIZE = 8192
    MOE_INTERMEDIATE_SIZE = 4096
    SHARED_INTERMEDIATE_SIZE = int(os.environ.get("E6_SHARED_IS", "8192"))  # (lab: a smaller shared expert to probe)
    NUM_ROUTED_EXPERTS = 64
    NUM_EXPERTS_PER_TOKEN = 8
    NUM_EXPERT_GROUPS = 1
    NUM_LIMITED_GROUPS = 1
    ROUTE_SCALE = 2.8284271247461903

    @staticmethod
    def moe_block_dims():
        import ttnn

        mb = ttnn.experimental.moe_block
        return (
            mb.MoEModelDims(
                num_experts=64,
                top_k=8,
                emb_dim=8192,
                routed_expert_hidden_dim=4096,
                # (the routed experts are non-gated through the flat expert's FLAT_LAB_NONGATED: the kind is unused)
                routed_expert_activation=mb.ExpertActivation(kind=mb.ExpertActivationKind.Silu),
                router=mb.RouterSpec(score_func=mb.RouterScoreFunc.Sigmoid, route_scale=2.8284271247461903),
                shared_expert_hidden_dim=ErgoE64Config.SHARED_INTERMEDIATE_SIZE,
                # non-gated relu(x up)^2 (the head's non_gated mode; E6_SE_GLU=1: relu(gate) x up with gate = up)
                shared_expert_activation=mb.ExpertActivation(
                    kind=mb.ExpertActivationKind.Relu if os.environ.get("E6_SE_GLU") == "1" else mb.ExpertActivationKind.Relu2
                ),
            ),
            "silu",
        )


def _ergo_weights(chips, K=ErgoE64Config):
    import torch

    g = torch.Generator().manual_seed(11)
    H, I, Is, E = K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, K.SHARED_INTERMEDIATE_SIZE, K.NUM_ROUTED_EXPERTS
    bf = lambda *s, sc: (torch.randn(*s, generator=g) * sc).to(torch.bfloat16)  # noqa: E731
    routed = []
    for e in range(E):
        up = bf(I, H, sc=H**-0.5)
        # (each expert's output scaled by a power of two, 1/4 .. 4 - exact on the bf4 grid: the per-route norm removes it,
        # so a missing / wrong norm shows in the accuracy)
        routed.append({"gate_proj": up, "up_proj": up, "down_proj": bf(H, I, sc=I**-0.5 * 2.0 ** (e % 5 - 2))})
    sup = bf(Is, H, sc=H**-0.5)
    return {
        "gate_weights": bc._bf16_gate(E, H, g),
        "routed_expert_weights": routed,
        "shared_expert_weights": {"gate_proj": sup, "up_proj": sup, "down_proj": bf(H, Is, sc=Is**-0.5)},
        "route_norm": (1 + 0.5 * torch.randn(E, H, generator=g)).float(),  # g[e]
        "shared_norm": (1 + 0.1 * torch.randn(H, generator=g)).float(),  # g_s
    }


def _rms(y, eps=1e-6):
    import torch

    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)


def _ergo_reference(x, sd, K=ErgoE64Config, norms=None):
    """[S, H] -> [S, H] fp32, the HF ErgoMoE forward on the state dict (norms: the two RMSNorms; default E6_NORMS)."""
    import torch

    mode = os.environ.get("E6_REF_NORMS", os.environ.get("E6_NORMS", "1")) if norms is None else ("1" if norms else "0")
    route_norm, shared_norm = mode == "1", mode in ("1", "shared")
    x = x.float()
    gw = sd["gate_weights"]
    scores = torch.sigmoid(x @ gw["weight"].float().T)
    idx = (scores + gw["e_score_correction_bias"].float()).topk(K.NUM_EXPERTS_PER_TOKEN, dim=-1).indices
    w = scores.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * K.ROUTE_SCALE
    out = torch.zeros_like(x)
    for e in range(K.NUM_ROUTED_EXPERTS):
        tok, slot = (idx == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        ex = sd["routed_expert_weights"][e]
        y = torch.relu(x[tok] @ ex["up_proj"].float().T).square() @ ex["down_proj"].float().T
        if route_norm:
            y = _rms(y) * sd["route_norm"][e]
        out.index_add_(0, tok, y * w[tok, slot].unsqueeze(-1))
    s = sd["shared_expert_weights"]
    sh = torch.relu(x @ s["up_proj"].float().T).square() @ s["down_proj"].float().T
    if shared_norm:
        sh = _rms(sh) * sd["shared_norm"]
    return out + sh


bc.MODELS.setdefault(
    "ergo_e64",
    bc.BlockModel("ergo_e64", ErgoE64Config, _ergo_weights, _ergo_reference, pcc=0.97, layer=1, x_scale=1.0),
)
def _enable_route_norm():
    """LAB: the combine plans the route norm's CBs (a placeholder address until the adapter sets the g table's)."""
    import ttnn

    on = os.environ.get("E6_NORMS", "1") == "1"
    ttnn._ttnn.operations.experimental.moe_block._lab_set_route_norm(1 if on else 0)


_setup_orig = tm._setup


def _setup_ergo(case, mesh_device, *a, **kw):
    if case.model.startswith("ergo"):
        _enable_route_norm()
        if os.environ.get("E6_NORMS", "1") != "1":  # (the state dict without g: the adapter makes no g table)
            m = bc.MODELS[case.model]
            R, C = tuple(mesh_device.shape)
            sd = m.weights(R * C)
            sd.pop("route_norm")
            if os.environ.get("E6_NORMS") == "0":
                sd.pop("shared_norm")
            kw["sd"] = sd
    return _setup_orig(case, mesh_device, *a, **kw)


tm._setup = _setup_ergo
if any(c.startswith("ergo") for c in os.environ.get("E6_CASES", "").split(",")):
    # the routed experts non-gated (flat expert lab switches); a one-expert down ring (I 4096 slices are 590 KB a core)
    os.environ.setdefault("FLAT_LAB_NONGATED", "1")
    _chunks = [int(c.split(":")[1]) for c in os.environ.get("E6_CASES", "").split(",") if c.startswith("ergo")]
    if max(_chunks) <= 1280 and os.environ.get("E6_LAYOUT", "split") == "split":
        # E6b: 48 up cores (3, 3, 2 tiles a weight slot) + 43 down x 6 columns = 91 balanced math cores (vs 64), a
        # 1.5-expert down ring, x ring 12 and 6 x pieces in flight a snake hop (the x feed binds at 3); the combine A 10
        # with its landing rings on the flat cells. Chunk 1280: experts + combine 2024 -> 1822 us (slowest chip)
        os.environ.setdefault("FLAT_LAB_NG_SPLIT", "3,3,2")
        os.environ.setdefault("FLAT_LAB_ND_MAX", "48")
        os.environ.setdefault("FLAT_LAB_DRING", "1.5")
        os.environ.setdefault("FLAT_LAB_XSLOTS", "12")
        os.environ.setdefault("FLAT_LAB_XDEPTH", "6")
    else:
        # (E6_LAYOUT=old, or a chunk > 1280: with A 10 its fp32 sums do not fit and the chunk splits) 32 up cores x 4
        # tiles (x ring 8) + 43 down x 6: leaves the combine A 26
        os.environ.setdefault("FLAT_LAB_DRING", "1.0")
        os.environ.setdefault("FLAT_LAB_GU_PER", "4")
        os.environ.setdefault("FLAT_LAB_XSLOTS", "8")
    # gate/up 64-row sub-blocks in a full-sync DST (E1b), handed to the down side as 32-row sub-blocks (E4 v1): 3 h
    # buffers beside the one-expert down ring - experts + combine 2588 -> 2029 us at chunk 1280
    os.environ.setdefault("FLAT_LAB_GU_FULL_SYNC", "1")
    os.environ.setdefault("FLAT_LAB_MTD", "1")
    # the shared expert's weights bf4 (the head's weight stream binds: 1298 -> 642 us at 1280; PCC 0.9915 -> 0.985)
    os.environ.setdefault("MOE_LAB_SHARED_WEIGHTS", "bfloat4_b")
    # (the route norm, E6c: g x y and each row's partial sum of squares on the down cores - the planner then takes >= 43
    # down cores, <= 6 columns each; the combine's reader sums the partials and computes the scale)
    # the tail's staging 192 KB (96 default): ~2 us at chunk 640 (the tail's fixed latency dominates there)
    os.environ.setdefault("MOE_LAB_TAIL_STAGE_KB", "192")

CASES = [tm.BlockCase(m, "1x4-x", int(c)) for m, c in (x.split(":") for x in os.environ.get("E6_CASES", "glm53_e64:1280").split(","))]
PARAMS = pytest.mark.parametrize("case, mesh_device, device_params", tm._params(CASES), indirect=["mesh_device", "device_params"])


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_accuracy(case, mesh_device, device_params):
    tm.test_moe_block_accuracy(case, mesh_device, device_params)


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_determinism(case, mesh_device, device_params):
    """case.calls eager calls + case.calls traced replays, every output bit-identical (the combine's snap on)."""
    tm.test_moe_block_determinism(case, mesh_device, device_params)


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_eager_time(case, mesh_device, device_params):
    tm.test_moe_block_eager_time(case, mesh_device, device_params)


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_perf(case, mesh_device, device_params):
    """Per-op device time (measured only): eager and traced replays, each op's slowest chip, median of PERF_RUNS."""
    import ttnn
    from loguru import logger

    run = tm._setup(case, mesh_device)
    ttnn.deallocate(run())

    def eager():
        for _ in range(tm.PERF_RUNS):
            ttnn.deallocate(run())

    te = tm.op_device_times(mesh_device, eager)
    logger.info(f"E6 PERF {case.id} eager: " + tm._spread(te))
    t = tm._traced_times(run, mesh_device)
    logger.info(f"E6 PERF {case.id} traced: " + tm._spread(t))


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_profile(case, mesh_device, device_params):
    """Eager forwards for the tracy device profiler (--profile): e6_parse.py reads each op's slowest chip."""
    import json

    import ttnn

    run = tm._setup(case, mesh_device)
    if os.environ.get("E6_DUMP_ROLES") == "1":  # (the flat roles' virtual coords, for e6_timeline.py)
        lay = run.ffn._routed_layout(run.ffn._block(case.chunk))

        def virt(c):
            v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(int(c[0]), int(c[1])))
            return [v.x, v.y]

        roles = {r: [virt(c) for c in lay[r]] for r in ("gu", "down", "relays")}
        out = Path(os.environ.get("TT_METAL_PROFILER_DIR", "generated/profiler")) / f"e6_roles_{case.id}.json"
        out.write_text(json.dumps(roles))
    for _ in range(int(os.environ.get("E6_CALLS", "6"))):
        ttnn.deallocate(run(eager=True))
        ttnn.synchronize_device(mesh_device)


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_headplan(case, mesh_device, device_params):
    """The head planner's view (host only after the block is made): predicted us and cost parts of its layouts."""
    from loguru import logger

    run = tm._setup(case, mesh_device)
    blk = run.ffn._block(case.chunk)
    fit = blk.head_fit

    def lay(p):
        L = p.layout
        return (f"cols {L.engine_columns} rows {L.engine_rows} row_tiles {L.row_tiles_per_core} row_chunks {L.row_chunks}"
                f" k_step {L.k_step_tiles}")

    for i, p in enumerate(list(fit.planned)[:3]):
        logger.info(f"E6 HEAD {case.id} planned[{i}]: {lay(p)} arena {p.arena >> 10} KB predicted {p.predicted_us:.0f} us"
                    f" parts {dict(p.parts)} note {p.note}")
    u = fit.unconstrained
    logger.info(f"E6 HEAD {case.id} unconstrained: {lay(u) if hasattr(u, 'layout') else u} | note {fit.note} | "
                f"row_blocks {fit.row_blocks}")


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_detdiag(case, mesh_device, device_params):
    """LAB: which rows / columns differ between eager calls (E6_DET_SNAP=0: no combine snap), and by how much."""
    import torch
    import ttnn
    from loguru import logger

    snap = None if os.environ.get("E6_DET_SNAP", "1") == "0" else tm.COMBINE_SNAP
    run = tm._setup(case, mesh_device, combine_snap=snap)
    H = tm.MODELS[case.model].cfg.EMB_SIZE
    ys = []
    for _ in range(int(os.environ.get("E6_CALLS", "6"))):
        y = run(eager=True)
        ys.append(tm._to_host(y, mesh_device, case.chunk, H, case))
        ttnn.deallocate(y)
    if os.environ.get("E6_DET_TRACE") == "1":  # (then traced replays, each read back blocking)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        y_tr = run()
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        for _ in range(3):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            ys.append(tm._to_host(y_tr, mesh_device, case.chunk, H, case))
        ttnn.release_trace(mesh_device, tid)
    y0 = ys[0]
    q = case.chunk // 4
    for i, y in enumerate(ys[1:], 1):
        d = (y - y0).abs()
        rows = (d > 0).any(dim=1).nonzero().flatten()
        cols = (d > 0).any(dim=0).nonzero().flatten()
        by_chip = [int(((d[c * q:(c + 1) * q] > 0).any(dim=1)).sum()) for c in range(4)]
        rel = float(d.max() / y0.abs().max())
        logger.info(f"E6 DETDIAG {case.id} call {i}: {len(rows)} rows ({by_chip} by home chip), {len(cols)} cols, "
                    f"max |d| {float(d.max()):.4g} (rel {rel:.3g}), first rows {rows[:8].tolist()} cols {cols[:8].tolist()}"
                    f" col tiles {sorted(set((cols // 32).tolist()))[:20]}")


@PARAMS
@pytest.mark.timeout(3600)
def test_e6_layout(case, mesh_device, device_params):
    """LAB: the block's routed experts + combine layout (flat plan roles, the combine's L1 plan) and a grid map."""
    import ttnn
    from loguru import logger

    run = tm._setup(case, mesh_device)
    blk = run.ffn._block(case.chunk)
    lay = run.ffn._routed_layout(blk)
    keys = ("np", "mt", "mt_d", "rg", "nu", "ng", "nk_gu", "nd", "pcds", "hbuf", "x_slots", "gu_pieces", "d_ch", "n_rd",
            "n_rd_sg", "wd_rot_tiles", "arena_bytes", "static_l1_bytes")
    logger.info(f"E6 LAYOUT {case.id} flat: " + " ".join(f"{k}={lay[k]}" for k in keys if k in lay))
    logger.info(f"E6 LAYOUT {case.id} roles: gu {len(lay['gu'])} down {len(lay['down'])} relays {len(lay['relays'])}"
                f" coords {len(lay['coords'])}")
    mb = ttnn.experimental.moe_block
    l1 = mb.routed_experts_combine_l1_plan(blk.resources, max_tokens_per_expert=blk.expert_kw["max_tokens_per_expert"],
                                           layout=blk.expert_kw["layout"], combine=blk.combine,
                                           dispatch_group=blk.plan.l1.dispatch_group)
    logger.info(f"E6 LAYOUT {case.id} combine: " + " ".join(f"{k}={v}" for k, v in l1.items() if k != "layout"))
    grid = {}
    for role, ch in (("gu", "U"), ("down", "D"), ("relays", "r")):
        for c in lay[role]:
            grid[(int(c[0]), int(c[1]))] = ch
    gx = max(x for x, _ in grid) + 1 if grid else 11
    gy = max(y for _, y in grid) + 1 if grid else 10
    rows = ["".join(grid.get((x, y), ".") for x in range(max(gx, 11))) for y in range(max(gy, 10))]
    logger.info(f"E6 LAYOUT {case.id} grid (U up/gate-up, D down, r relay, . other: combine cells / ports / idle):\n" +
                "\n".join(rows))
