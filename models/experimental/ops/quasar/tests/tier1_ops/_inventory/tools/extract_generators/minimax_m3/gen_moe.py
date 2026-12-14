# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import math
from lib import *
from gen_galaxy import g, rs, ccl, P, U, CFGF

TOPK = P + "tt/topk.py"
MOE = P + "tt/moe/tt_minimax_moe.py"
MLPF = P + "tt/mlp.py"
DMF = P + "tt/dense_mlp.py"
RED = P + "tt/moe/tt_reduce.py"
DS = "models/demos/deepseek_v3_d_p/tt/moe/"
MAXW, BUDGET = 16, 384


def dd(n, cap=None):
    return [d for d in range(min(n, cap or n), 0, -1) if n % d == 0]


def cbt(w, obh, obw, k, fp32):
    return (2 if k > w else 1) * (obh + obw) * w + (3 if fp32 else 1) * obh * obw


def cost(k, M, N, obh, obw, w):
    return M * N * k / 2 + k * (M * (N // obw) + N * (M // obh)) + 64 * (k // w) * (N // obw) * (M // obh)


def blocks(gx, gy, m, k, n, fp32=False):
    best = None
    m0, n0 = math.ceil(m / gy), math.ceil(n / gx)
    for M in range(m0, m0 + 3):
        for N in range(n0, n0 + 2):
            for obh in dd(M):
                for obw in dd(N):
                    for w in dd(k, MAXW):
                        if cbt(w, obh, obw, k, fp32) > BUDGET:
                            continue
                        c = cost(k, M, N, obh, obw, w)
                        if best is None or c < best[0]:
                            best = (c, M, N, obh, obw, w)
                        break
    _, M, N, obh, obw, w = best
    sub = max(
        ((h, s) for h in dd(obh) for s in dd(obw) if h * s <= (4 if fp32 else 8)), key=lambda hw: (hw[0] * hw[1], hw[1])
    )
    return CFG(
        "MatmulMultiCoreReuseMultiCastProgramConfig",
        compute_with_storage_grid_size=[gx, gy],
        in0_block_w=w,
        out_subblock_h=sub[0],
        out_subblock_w=sub[1],
        out_block_h=obh,
        out_block_w=obw,
        per_core_M=M,
        per_core_N=N,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


S = 128
H = 6144
SI = 768  # shared intermediate 3072 / tp 4
ROUTER_CCK = CFG(
    "ComputeKernelConfig(init_device_compute_kernel_config, BH)",
    math_fidelity="HiFi4",
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=True,
)


def shared(r, sub):
    if sub:
        gcfg = blocks(12, 9, S // 32, H // 32, SI // 32)
        dcfg = blocks(12, 9, S // 32, SI // 32, H // 32)
        kw = {
            "dtype": D("BFLOAT16"),
            "compute_kernel_config": L(None),
            "sub_device_id": L("shared sub-device (id 1, rows 1..9 of 12x10)"),
        }
        for ln in (122, 123):
            g(
                "ttnn.linear",
                DMF + f":{ln}",
                r,
                [T([1, 1, S, H]), T([1, 1, H, SI])],
                dict(kw, program_config=gcfg),
                [T([1, 1, S, SI])],
                conf="inferred",
                notes="shared expert gate/up on its own sub-device, concurrent with dispatch (overlap_shared); program config = shared_overlap.matmul_2d_config re-implemented in pure python over a (12,9) grid (assumes 12x10 BH grid, DISPATCH_ROWS=1)",
            )
        g(
            "ttnn.multiply",
            P + "tt/moe/activation.py:76",
            r,
            [T([1, 1, S, SI]), T([1, 1, S, SI])],
            {
                "input_tensor_a_activations": UP_SPANS,
                "input_tensor_b_activations": GATE_SPANS,
                "sub_core_grids": L("CoreRangeSet{(0,1)-(11,9)}"),
            },
            [T([1, 1, S, SI])],
            conf="inferred",
            notes="fused swigluoai confined to shared sub-device cores",
        )
        g(
            "ttnn.linear",
            DMF + ":127",
            r,
            [T([1, 1, S, SI]), T([1, 1, SI, H])],
            dict(kw, program_config=dcfg),
            [T([1, 1, S, H])],
            conf="inferred",
            notes="shared expert down on sub-device",
        )
    else:
        for ln in (104, 105):
            g(
                "ttnn.linear",
                DMF + f":{ln}",
                r,
                [T([1, 1, S, H]), T([1, 1, H, SI])],
                {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
                [T([1, 1, S, SI])],
                notes="shared expert gate/up (full grid)",
            )
        g(
            "ttnn.multiply",
            P + "tt/moe/activation.py:76",
            r,
            [T([1, 1, S, SI]), T([1, 1, S, SI])],
            {"input_tensor_a_activations": UP_SPANS, "input_tensor_b_activations": GATE_SPANS},
            [T([1, 1, S, SI])],
        )
        g(
            "ttnn.linear",
            DMF + ":109",
            r,
            [T([1, 1, S, SI]), T([1, 1, SI, H])],
            {"dtype": D("BFLOAT16"), "compute_kernel_config": L(None)},
            [T([1, 1, S, H])],
            notes="shared expert down (partial)",
        )


def moe_forward(r, overlap, fuse):
    scheduled = overlap or fuse
    if not scheduled:
        shared(r, False)
        rs(
            r,
            T([1, 1, S, H]),
            T([1, 1, S, 1536]),
            3,
            1,
            src=DMF + ":142",
            notes="shared expert TP reduce-scatter (unscheduled)",
        )
    g("ttnn.reshape", TOPK + ":239", r, [T([1, 1, S, H]), L([-1, H])], {}, [T([S, H])])
    g(
        "ttnn.linear",
        TOPK + ":244",
        r,
        [T([S, H]), T([H, 128])],
        {"dtype": D("FLOAT32"), "memory_config": M(L1), "compute_kernel_config": ROUTER_CCK},
        [T([S, 128], "FLOAT32", mem=L1)],
        notes="router logits; tokens<=128 -> L1 output; weight [6144,128] bf16 replicated",
    )
    g(
        "ttnn.experimental.deepseek_prefill.moe_grouped_topk",
        TOPK + ":70",
        r,
        [T([S, 128], "FLOAT32", mem=L1), T([S, 128], "FLOAT32")],
        {
            "n_groups": L(1),
            "summed_experts_per_group": L(1),
            "topk_groups": L(1),
            "n_activated_experts": L(4),
            "route_scale": L(2.0),
            "stable_sort": L(True),
            "epsilon": L(1e-20),
            "padding_config": L(None),
        },
        [T([S, 4]), T([S, 4], "UINT16")],
        conf="inferred",
        notes="sigmoid+bias top-4; returns (weights bf16 TILE, indices uint16 TILE); chunks=None -> padding_config None",
    )
    g("ttnn.squeeze", MLPF + ":256", r, [T([1, 1, S, H]), L(0)], {}, [T([1, S, H])])
    g(
        "ttnn.experimental.deepseek_prefill.masked_bincount",
        DS + "tt_moe_routing_setup.py:262",
        r,
        [T([S, 4], "UINT16"), L(32), L(128), L(4)],
        {},
        [E("expert histogram [1, 128] uint32")],
        conf="unresolved",
        notes="experts_in_dispatch_group = 4 experts/chip x 8 chips (EP=32, dispatch group along SP axis 0); output shape not derived",
    )
    g(
        "ttnn.experimental.deepseek_prefill.offset_cumsum",
        DS + "tt_moe_routing_setup.py:271",
        r,
        [E("expert histogram [1,128] uint32")],
        {
            "cluster_axis": L(0),
            "num_links": L(2),
            "experts_per_chip": L(4),
            "memory_config": M(),
            "use_l1_small_for_semaphores": L(False),
        },
        [],
        ccl=ccl(0, 0),
        conf="unresolved",
        notes="cross-chip prefix sums over the dispatch group (internal all-gather along SP axis); ccl.dim nominal",
    )
    for nm in ("indices", "scores"):
        dt = "UINT16" if nm == "indices" else "BFLOAT16"
        g("ttnn.to_layout", MOE + ":267", r, [T([S, 4], dt), LAY("ROW_MAJOR")], {}, [RM([S, 4], dt)])
        g("ttnn.reshape", MOE + ":270", r, [RM([S, 4], dt), L([1, S, 4])], {}, [RM([1, S, 4], dt)])
    g(
        "ttnn.experimental.deepseek_prefill.dispatch",
        DS + "tt_dispatch.py:281",
        r,
        [],
        {
            "input_tensor": T([1, S, H]),
            "indices_tensor": RM([1, S, 4], "UINT16"),
            "expert_offsets_tensor": E("global_dispatch_offsets (offset_cumsum out)"),
            "expert_dispatch_table_tensor": E("expert dispatch table (setup, from_torch)"),
            "padding_config": L(None),
            "scales_tensor": L(None),
            "fp8_scaled_input": L(False),
            "dispatch_group_size": L(8),
            "experts_per_chip": L(4),
            "num_routed_experts": L(128),
            "num_experts_per_tok": L(4),
            "metadata_len": L(3),
            "max_dispatch_buffer_token_size": L(4192),
            "cluster_axis": L(0),
            "num_links": L(2),
            "topology": L("Linear"),
            "fp8_output": L(False),
            "subdevice_id": L("dispatch sub-device (id 0, row 0)" if overlap else None),
            "num_workers_per_sender": E("TtDispatchModule default"),
        },
        [E("dispatched buffer [1,1,4192,6144] per chip (layout ROW_MAJOR bf16 assumed)"), E("dispatch metadata")],
        ccl=ccl(0, 1),
        conf="unresolved",
        notes="EP=32 dispatch over the SP axis; constants from deepseek init_helpers.compute_constants (seq 128/chip): max_tok 1024/expert, buffer 4192 rows",
    )
    if scheduled:
        shared(r, overlap)
    for nm, dt in (("scores", "BFLOAT16"), ("indices", "UINT16")):
        g("ttnn.to_memory_config", MOE + ":317", r, [RM([1, S, 4], dt), M()], {}, [RM([1, S, 4], dt)])
    g(
        "ttnn.experimental.deepseek_prefill.unified_routed_expert_moe",
        DS + "tt_routed_expert.py:771",
        r,
        [
            E("dispatched buffer squeezed [4192, 6144] (ROW_MAJOR bf16 -> tilized/bf8-packed internally)"),
            E("expert_region_offsets [1,128]"),
            E("expert_token_counts [1,128]"),
            E("global_expert_idx_table"),
            T([4, 6144, 3072], "BFLOAT8_B"),
            T([4, 6144, 3072], "BFLOAT8_B"),
            T([4, 3072, 6144], "BFLOAT8_B"),
        ],
        {
            "max_dispatched_tokens_per_expert": L(1024),
            "compute_kernel_config": E("routed-expert compute config"),
            "activation": E("clamped swigluoai"),
            "gate_biases": L(None),
            "up_biases": L(None),
            "down_biases": L(None),
            "min_active_tokens": L(0),
        },
        [E("expert outputs, same shape as dispatched buffer, bf8 TILE")],
        conf="unresolved",
        notes="BH fused composite routed-expert path (expert_weight_dtype bf8 -> hybrid threshold None); 4 local experts x (w1,w3,w2) bf8; exact weight tensor layout not derived",
    )
    g(
        "ttnn.experimental.deepseek_prefill.combine",
        DS + "tt_combine.py:144",
        r,
        [E("expert outputs"), E("dispatch metadata"), E("expert_token_counts"), E("expert_region_offsets")],
        {
            "dispatch_group_size": L(8),
            "experts_per_chip": L(4),
            "num_experts_per_tok": L(4),
            "seq_len_per_chip": L(128),
            "cluster_axis": L(0),
            "num_links": L(2),
            "topology": L("Linear"),
            "memory_config": M(),
            "init_zeros": E("TtCombineModule default"),
            "use_fp8_combine": L(False),
        },
        [E("combine output [1, 128, 4, 6144] per chip (assumed)")],
        ccl=ccl(0, 1),
        conf="unresolved",
        notes="EP combine back to source chips along SP axis",
    )
    g(
        "ttnn.experimental.deepseek_prefill.post_combine_reduce",
        RED + ":86",
        r,
        [E("combine output")],
        {
            "weights": E("topk weights (unsqueezed)"),
            "indices": RM([1, S, 4], "UINT16"),
            "dispatch_table": E("expert dispatch table"),
            "expert_dim": L(3),
            "output_memory_config": M(),
        },
        [T([1, S, H])],
        conf="unresolved",
        notes="weighted top-k sum on device",
    )
    if fuse:
        g(
            "ttnn.add",
            RED + ":122",
            r,
            [T([1, S, H]), T([1, 1, S, H])],
            {"dtype": D("BFLOAT16"), "memory_config": M()},
            [T([1, S, H])],
            conf="inferred",
            notes="fuse_shared_rs: shared-expert partial added before the routed reduce-scatter (addend reshaped to summed.shape at :121)",
        )
        g("ttnn.reshape", RED + ":121", r, [T([1, 1, S, H]), L([1, S, H])], {}, [T([1, S, H])], conf="inferred")
    rs(
        r,
        T([1, S, H]),
        T([1, S, 1536]),
        2,
        1,
        src=MLPF + ":179; " + CFGF + ":164",
        notes="routed MoE TP reduce-scatter (moe_reduce_scatter lambda -> MeshConfig.reduce_scatter, dim resolved = last)",
    )
    g("ttnn.squeeze", MOE + ":346", r, [T([1, S, 1536]), L(0)], {}, [T([S, 1536])], conf="inferred")
    g(
        "ttnn.unsqueeze",
        MLPF + ":278",
        r,
        [T([S, 1536]), L(0)],
        {},
        [T([1, S, 1536])],
        conf="inferred",
        notes="rank bookkeeping (squeeze/unsqueeze pairs around reduce)",
    )
    if overlap and not fuse:
        rs(
            r,
            T([1, 1, S, H]),
            T([1, 1, S, 1536]),
            3,
            1,
            src=DMF + ":142",
            notes="shared expert TP reduce-scatter after MoE (shared_expert.reduce)",
        )
    g(
        "ttnn.add",
        MLPF + ":293",
        r,
        [T([1, 1, S, 1536]), T([1, 1, S, 1536])],
        {},
        [T([1, 1, S, 1536])],
        conf="inferred",
        notes="routed + shared (unless fused into reduce)",
    ) if not fuse else None


r0 = [
    U + "test_ep_moe_vs_ref.py::test_ep_moe_vs_ref[s128-8x4]",
    U + "test_ep_moe_vs_ref.py::test_ep_moe_overlap_release_recreate[s128-8x4]",
]
g(
    "ttnn.repeat",
    TOPK + ":154",
    r0,
    [T([1, 128], "FLOAT32"), L([128, 1])],
    {},
    [T([128, 128], "FLOAT32")],
    phase="setup",
    notes="score bias widened once at router build",
)
moe_forward(r0, True, True)
for pid, (ov, fu) in (("overlap", (True, False)), ("fuse_rs", (False, True)), ("overlap_fuse_rs", (True, True))):
    r = [U + f"test_ep_moe_vs_ref.py::test_ep_moe_shared_schedule[{pid}-s128-8x4]"]
    g(
        "ttnn.repeat",
        TOPK + ":154",
        r,
        [T([1, 128], "FLOAT32"), L([128, 1])],
        {},
        [T([128, 128], "FLOAT32")],
        phase="setup",
    )
    moe_forward(r, ov, fu)
    moe_forward(r, False, False)
