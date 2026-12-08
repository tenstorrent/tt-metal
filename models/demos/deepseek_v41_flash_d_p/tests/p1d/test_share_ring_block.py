# pone share track, step 1 (relpf/pone/audit_share2.md): P's prefill MoE block (moe_head -> sparse_dispatch_2d ->
# routed_experts_combine -> moe_tail; DeepSeek-V4.1-Flash dims, P's block settings as tt/moe_block_v2_adapter.py builds
# them) with the routed experts read in place from rel7's moe_compute ring-40 tensors (FlatLayoutOptions.ring_source=40:
# ttnn.experimental.prepare_w0_w1 / w2_tensor_for_moe_compute + quantize_weights_via_host at MOE_COMPUTE_RING=40, the
# tensors rel7's decode reads) vs P's own flat layout (weights_nk, bfloat4_b): the same experts, whose values are exact
# in both bfp4 layouts (every 16-value group along K and along N holds one value of the largest exponent), the same
# input. Per arm: PCC vs the fp32 reference, then traced replays timed (ms per block call = MoE ms per layer per chunk).
# Then PCC ring vs own. One process, both arms (the routing and the input are the same).
# Arm ring_rc: rel7's ring tensors with DSV41_MOE_RC's 12 + R slots a chip (R more distinct experts after the 12 home
# experts, never routed by P): bit-equal to ring when P strides w2 by the tensor's slots.
# Env:
#   SHARE_ARMS      "own,ring"   arms in order (own: P's layout; ring: rel7's ring tensors in place; ring_rc: 12 + R
#                                slots)
#   SHARE_RC_SLOTS  2            ring_rc: R, the replica slots a chip
#   SHARE_CHUNK     5120         chunk tokens (the block's)
#   SHARE_PAYLOAD   5184         fabric payload (p7demo / P-in-rel7)
#   SHARE_L1_SMALL  20480        l1_small (P-in-rel7)
#   SHARE_REPS      400          traced calls timed per arm (windows of SHARE_SYNC, median)
#   SHARE_SYNC      50           calls between host syncs
#   SHARE_DATA      exact        exact: the exact-value experts (PCC); none: uninitialised weights (timing / mock)
#   PFAB_MODE       device       mock: build + enqueue only (G0m, TT_METAL_MOCK_CLUSTER_DESC_PATH)
#   PFAB_OUT        /tmp         where the result json and the outputs go
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn

TT = Path(os.environ.get("TT_METAL_HOME", "/home/container_app_user/tt-metal"))
sys.path.insert(0, str(TT / "tests/ttnn/unit_tests/operations/experimental/moe_block"))
from block_cases import MODELS, DeepSeekV41FlashConfig, _bf16_experts, _bf16_gate, _dsv41_reference  # noqa: E402

from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric_1d_device_params  # noqa: E402

R, C = 4, 8
K = DeepSeekV41FlashConfig
H, I, E = K.EMB_SIZE, K.MOE_INTERMEDIATE_SIZE, K.NUM_ROUTED_EXPERTS
ARMS = [a for a in os.environ.get("SHARE_ARMS", "own,ring").split(",") if a]
CHUNK = int(os.environ.get("SHARE_CHUNK", "5120"))
REPS = int(os.environ.get("SHARE_REPS", "400"))
SYNC = int(os.environ.get("SHARE_SYNC", "50"))
DATA = os.environ.get("SHARE_DATA", "exact")
MODE = os.environ.get("PFAB_MODE", "device")
RC_SLOTS = int(os.environ.get("SHARE_RC_SLOTS", "2"))
RING = 40
M = MODELS["dsv41_flash"]


def _params():
    mp = M.mesh_params(trace_region=(96 << 20) * max(1, len(ARMS)))
    mp["fabric_payload_size"] = int(os.environ.get("SHARE_PAYLOAD", "5184"))
    mp["l1_small_size"] = int(os.environ.get("SHARE_L1_SMALL", "20480"))
    p = fabric_1d_device_params(**mp)
    p["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING
    return p


ID = f"share-{R}x{C}-1d_ring-{CHUNK}-{'_'.join(ARMS)}-{DATA}-{MODE}"


def exact_matrix(rows, cols, g, scale=2.0**-8):
    """[rows, cols] bf16 of k x scale, k in -7..7, exact in bfloat4_b along either dim: every 16-aligned run of a row or a
    column holds one entry with |k| in 4..7 (at (r + c) % 16 == 0), so every group's shared exponent is the same and its
    3-bit mantissas hold k exactly (the RNE / max-exponent packer and P's [N, K] tiles alike)."""
    k = torch.randint(-7, 8, (rows, cols), generator=g)
    big = torch.randint(4, 8, (rows, cols), generator=g) * (torch.randint(0, 2, (rows, cols), generator=g) * 2 - 1)
    diag = (torch.arange(rows).view(-1, 1) + torch.arange(cols).view(1, -1)) % 16 == 0
    k = torch.where(diag, big, k)
    return (k.float() * scale).to(torch.bfloat16)


def host_weights(epc, perm):
    """(state dict for _dsv41_reference, the epc base experts): 12 distinct exact-value experts, the same on every chip
    by slot (chip i slot j holds the block's expert 12 i + j = checkpoint expert perm[12 i + j] := base[j]); router and
    shared expert random bf16 (block_cases)."""
    g = torch.Generator().manual_seed(17)
    base = [
        {"gate_proj": exact_matrix(I, H, g), "up_proj": exact_matrix(I, H, g), "down_proj": exact_matrix(H, I, g)}
        for _ in range(epc)
    ]
    routed = [None] * E
    for b in range(E):
        routed[int(perm[b])] = base[b % epc]
    gate = _bf16_gate(E, H, g)
    shared = _bf16_experts(1, H, K.SHARED_EXPERT_INTERMEDIATE_SIZE, g)[0]
    return {"gate_weights": gate, "routed_expert_weights": routed, "shared_expert_weights": shared}, base


def replica_experts(n):
    """n exact-value experts unlike the base ones: what a replica slot holds (another chip's expert in rc)."""
    g = torch.Generator().manual_seed(29)
    return [
        {"gate_proj": exact_matrix(I, H, g), "up_proj": exact_matrix(I, H, g), "down_proj": exact_matrix(H, I, g)}
        for _ in range(n)
    ]


@pytest.mark.parametrize(
    "mesh_device, device_params", [pytest.param((R, C), _params(), id=ID)], indirect=["mesh_device", "device_params"]
)
@pytest.mark.timeout(0)
def test_share_ring_block(mesh_device, device_params):
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import _fork_ops

    with _fork_ops():
        _run(mesh_device)


def _block(mesh, mb, dims, layout):
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import COMBINE_SNAP, LINKS, _ForkMoEBlock

    cfg = mb.MoEBlockConfig(chunk_tokens=CHUNK, num_links=LINKS, persist_l1_small=True)
    cfg.combine_snap = COMBINE_SNAP
    dtypes = mb.MoEDtypes()
    dtypes.routed_weights = ttnn.bfloat4_b
    dtypes.shared_fidelity = ttnn.MathFidelity.LoFi
    res = mb.MoEBlockResources(mesh, dims, cfg, dtypes)
    blk = _ForkMoEBlock(mesh, res, dtypes=dtypes, max_tokens_per_expert=max(CHUNK, 256), layout=layout)
    return blk


def _plan(mesh, mb, blk, epc):
    kw = blk.expert_kw
    return mb.flat_routed_expert_plan(
        mesh, H, I, epc, E, kw["max_tokens_per_expert"], weights_bf8=False, pin=1, layout=kw["layout"]
    ).as_dict()


def _own_weights(mesh, lay, base, fw):
    """P's flat layout ([N, K] tiles, bfp4): the adapter's packing (flat_weight_regions nk, bank_sharded)."""
    if DATA != "exact":
        shapes = fw.flat_weight_shapes(H, I, len(base), lay)
        return tuple(
            fw.uninitialized_bank_sharded(*shapes[n], lay["dram_banks"], ttnn.bfloat4_b, mesh) for n in ("w_gu", "w_d")
        )
    W_l = [(b["gate_proj"].float(), b["up_proj"].float(), b["down_proj"].float()) for b in base]
    regions, dregs = fw.flat_weight_regions(W_l, lay, nk=True)
    banks = lay["dram_banks"]
    w_gu = fw.bank_sharded([regions], banks, ttnn.bfloat4_b, mesh, replicate=True)
    w_d = fw.bank_sharded([dregs], banks, ttnn.bfloat4_b, mesh, replicate=True)
    return w_gu, w_d


def _ring_weights(mesh, base):
    """rel7's ring-40 expert tensors (models/common/moe/tt_moe_decode.py:_init_total_expert_weights_impl): the C++
    packers on the device, then quantize_weights_via_host to bfloat4_b under get_weight_mem_configs (HEIGHT_SHARDED)."""
    os.environ["MOE_COMPUTE_RING"] = str(RING)
    epc = len(base)
    wmc = ttnn.experimental.get_weight_mem_configs(
        mesh, num_layers=1, experts_per_device=epc, hidden_size=H, intermediate_size=I, has_bias=False
    )
    if DATA != "exact":
        out = []
        for mc in (wmc.w0_w1, wmc.w2):
            sh = mc.shard_spec.shape
            out.append(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, sh[0] * 8, sh[1]]), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, mc
                )
            )
        return tuple(out)

    def up(t):
        return ttnn.from_torch(
            t.contiguous(),
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    w0 = up(torch.stack([b["gate_proj"].T for b in base])[None])  # [1, E, H, I] ([in, out])
    w1 = up(torch.stack([b["up_proj"].T for b in base])[None])
    w2 = up(torch.stack([b["down_proj"].T for b in base])[None])  # [1, E, I, H]
    p01 = ttnn.experimental.prepare_w0_w1_tensor_for_moe_compute(w0, w1, L=1, E=epc, K=H, N=I)
    p2 = ttnn.experimental.prepare_w2_tensor_for_moe_compute(w2, L=1, E=epc, N=I, K=H)
    for t in (w0, w1, w2):
        ttnn.deallocate(t)
    w_gu = ttnn.experimental.quantize_weights_via_host(p01, dtype=ttnn.bfloat4_b, memory_config=wmc.w0_w1)
    ttnn.deallocate(p01)
    w_d = ttnn.experimental.quantize_weights_via_host(p2, dtype=ttnn.bfloat4_b, memory_config=wmc.w2)
    ttnn.deallocate(p2)
    return w_gu, w_d


def _run(mesh_device):
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_adapter import expert_permutation
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_main_adapter import x_min_piece_bytes
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import _apply_core_cap, _flat_weights_module, _mb
    from models.demos.moe_block.tt.moe_block import MoEBlockWeights

    mb, fw = _mb(), _flat_weights_module()
    _apply_core_cap(mesh_device)  # (FIX.15: the block's programs inside P's core cap, as the adapter)
    epc = E // (R * C)
    perm = expert_permutation(R, C, epc)
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_v2_adapter import block_dims

    cfg = SimpleNamespace(
        swiglu_limit=K.SWIGLU_LIMIT,
        n_experts=E,
        topk_experts=K.NUM_EXPERTS_PER_TOKEN,
        dim=H,
        inter=I,
        route_scale=K.ROUTE_SCALE,
    )
    dims, _ = block_dims(cfg)
    t0 = time.time()
    sd, base = host_weights(epc, perm)
    logger.info(f"SHARE {ID}: host weights {time.time() - t0:.1f} s; core cap {mb.max_grid()}")
    x = (torch.randn(CHUNK, H, generator=torch.Generator().manual_seed(7)) * M.x_scale).to(torch.bfloat16)
    dims_mesh = (2, 3)  # (S over the mesh rows, H over the columns: SP axis 0)
    x_tt = ttnn.from_torch(
        x.reshape(1, 1, CHUNK, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=dims_mesh),
    )
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(R, C), dims=dims_mesh)
    gids = torch.arange(E, dtype=torch.int32).reshape(R * C, 1, epc)
    gidx = ttnn.from_torch(
        gids,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=0),
    )
    ref = None
    if MODE == "device" and DATA == "exact":
        t0 = time.time()
        ref = _dsv41_reference(x, sd)
        logger.info(f"SHARE {ID}: fp32 reference {time.time() - t0:.1f} s")
    xmp = x_min_piece_bytes()
    out_dir = os.environ.get("PFAB_OUT", "/tmp")
    os.makedirs(out_dir, exist_ok=True)
    results, outs = {}, {}
    for arm in ARMS:
        t0 = time.time()
        if arm == "own":
            layout = mb.FlatLayoutOptions(weights_nk=True, x_min_piece_bytes=xmp)
        elif arm in ("ring", "ring_rc"):
            layout = mb.FlatLayoutOptions(x_min_piece_bytes=xmp, ring_source=RING)
        else:
            raise ValueError(arm)
        blk = _block(mesh_device, mb, dims, layout)
        lay = _plan(mesh_device, mb, blk, epc)
        logger.info(
            f"SHARE {ID} [{arm}]: block built {time.time() - t0:.1f} s, arena "
            f"{blk.arena_spec.memory_config.shard_spec.shape[0] * 64 >> 10} KB a core, flat plan: "
            + ", ".join(
                f"{k} {lay.get(k)}"
                for k in (
                    "gate_up_pairs_per_core",
                    "units_per_core",
                    "column_groups_per_weight_slot",
                    "row_tiles_per_sub_block",
                    "down_core_count",
                    "down_columns_per_core",
                    "down_h_buffers",
                    "gate_up_block_pieces",
                    "arena_bytes",
                    "ring_source",
                    "gate_up_core_pairs",
                )
            )
        )
        t1 = time.time()
        if arm == "own":
            w_gu, w_d = _own_weights(mesh_device, lay, base, fw)
        else:
            w_gu, w_d = _ring_weights(mesh_device, base + (replica_experts(RC_SLOTS) if arm == "ring_rc" else []))
        t2 = time.time()
        g = sd["gate_weights"]
        s = sd["shared_expert_weights"]
        host = lambda t: ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32)  # noqa: E731
        head = mb.prepare_moe_head_weights(
            host(s["gate_proj"]),
            host(s["up_proj"]),
            host(s["down_proj"]),
            None,
            host(g["weight"].float()[perm]),
            host(g["e_score_correction_bias"].float()[perm]),
            resources=blk.resources,
            dtypes=blk.dtypes,
            accumulators=blk.accumulators,
        )
        weights = MoEBlockWeights(head=head, expert_ids=gidx, gate_up=w_gu, down=w_d)
        logger.info(f"SHARE {ID} [{arm}]: routed weights {t2 - t1:.1f} s, head weights {time.time() - t2:.1f} s")
        y = blk(x_tt, weights)
        logger.info(f"SHARE {ID} [{arm}]: first forward built + enqueued in {time.time() - t0:.1f} s")
        if MODE == "mock":
            results[arm] = {"build": "ok"}
            ttnn.deallocate(y)
            continue
        yh = ttnn.to_torch(y, mesh_composer=composer).float().reshape(CHUNK, H)
        ttnn.deallocate(y)
        r = {"finite": bool(torch.isfinite(yh).all())}
        if ref is not None:
            a, b = ref.flatten().double(), yh.flatten().double()
            r["pcc_ref"] = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
            r["rel_ref"] = float((yh - ref).norm() / ref.norm())
        outs[arm] = yh
        # eager wall (synced each call)
        for _ in range(2):
            ttnn.deallocate(blk(x_tt, weights))
        ttnn.synchronize_device(mesh_device)
        ew = []
        for _ in range(5):
            t = time.perf_counter()
            ttnn.deallocate(blk(x_tt, weights))
            ttnn.synchronize_device(mesh_device)
            ew.append((time.perf_counter() - t) * 1e3)
        # traced replays: windows of SYNC calls, pipelined (sync at each window's end)
        tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        yt = blk(x_tt, weights)
        ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        for _ in range(3):
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh_device)
        win = []
        for _ in range(max(1, REPS // SYNC)):
            t = time.perf_counter()
            for _ in range(SYNC):
                ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            win.append((time.perf_counter() - t) * 1e3 / SYNC)
        yth = ttnn.to_torch(yt, mesh_composer=composer).float().reshape(CHUNK, H)
        r["trace_eq_eager"] = bool(torch.equal(yth, yh))
        ttnn.release_trace(mesh_device, tid)
        med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
        r.update(
            eager_ms_med=med(ew),
            eager_ms_min=min(ew),
            traced_ms_med=med(win),
            traced_ms_min=min(win),
            traced_ms_max=max(win),
            traced_windows=len(win),
        )
        results[arm] = r
        logger.info(f"SHARE_ARM {ID} [{arm}]: {json.dumps(r)}")
        for t in (w_gu, w_d):
            ttnn.deallocate(t)
    if "own" in outs and "ring" in outs:
        a, b = outs["own"].flatten().double(), outs["ring"].flatten().double()
        results["ring_vs_own"] = {
            "pcc": float(torch.corrcoef(torch.stack([a, b]))[0, 1]),
            "max_abs": float((outs["own"] - outs["ring"]).abs().max()),
            "bit_equal": bool(torch.equal(outs["own"], outs["ring"])),
        }
        if "traced_ms_med" in results.get("own", {}) and "traced_ms_med" in results.get("ring", {}):
            results["ring_vs_own"]["traced_delta_pct"] = 100.0 * (
                results["ring"]["traced_ms_med"] / results["own"]["traced_ms_med"] - 1.0
            )
    if "ring" in outs and "ring_rc" in outs:
        results["ring_rc_vs_ring"] = {
            "slots": len(base) + RC_SLOTS,
            "max_abs": float((outs["ring"] - outs["ring_rc"]).abs().max()),
            "bit_equal": bool(torch.equal(outs["ring"], outs["ring_rc"])),
        }
        if "traced_ms_med" in results.get("ring", {}) and "traced_ms_med" in results.get("ring_rc", {}):
            results["ring_rc_vs_ring"]["traced_delta_pct"] = 100.0 * (
                results["ring_rc"]["traced_ms_med"] / results["ring"]["traced_ms_med"] - 1.0
            )
    line = json.dumps(results)
    logger.info(f"SHARE_RESULT {ID}: {line}")
    print(f"SHARE_RESULT {ID}: {line}", flush=True)
    with open(os.path.join(out_dir, f"share_{ID}.json"), "w") as f:
        f.write(line)
    if MODE == "device" and DATA == "exact":
        for arm in ARMS:
            assert results[arm]["finite"] and results[arm]["pcc_ref"] >= M.pcc, f"{arm}: {results[arm]}"
        if "ring_rc_vs_ring" in results:
            assert results["ring_rc_vs_ring"]["bit_equal"], results["ring_rc_vs_ring"]
