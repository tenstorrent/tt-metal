# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SwiGLU MLP: down(silu(gate(x)) * up(x)).

9B (single device): dense matmuls, full weights.
27B TP (1,4 mesh): w1/w3 column-parallel, w2 row-parallel; tt_all_reduce
reduce-scatters on meshes with a dim-1 shape (e.g. P150x4), fracturing hidden.
"""
import os
from dataclasses import dataclass

import ttnn
from models.demos.blackhole.qwen36.tt.prefill_matmul import SWIGLU_ROWS_MIN
from models.demos.blackhole.qwen36.tt.prefill_matmul import enabled as prefill_matmul_enabled
from models.demos.blackhole.qwen36.tt.prefill_matmul import fuses_silu, prefill_linear, prefill_swiglu, swiglu_enabled


@dataclass(frozen=True)
class MLPWeights:
    w1: ttnn.Tensor  # gate_proj [in, out], bfloat4_b
    w2: ttnn.Tensor  # down_proj [in, out], bfloat8_b
    w3: ttnn.Tensor  # up_proj [in, out], bfloat4_b
    w_gate_up: ttnn.Tensor = None  # TP prefill: tile-pair-interleaved packed [gate|up] for fused-swiglu AGMM
    # TP decode on DRAM-sharded matmuls (mlp_decode_ds): per-device [gate | up] in the gate/up dtype; w1 and w3 are None
    # then.
    w_gu_ds: ttnn.Tensor = None


def _build_gate_up(gate_w, up_w, mesh, tp, cache_path, dtype=ttnn.bfloat4_b):
    """Packed [gate|up] weight for all_gather_swiglu_prefill: prepare_for_fused_swiglu tile-pair
    interleave, then column-parallel shard on the 2N dim so each device holds its interleaved slice."""
    import torch

    from models.demos.blackhole.qwen36.tt import tp_common as tpc
    from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

    def pack(gate):
        # Runs only on a tensor-cache miss (as_tensor preprocess), so a cached load never reads
        # the checkpoint tensors.
        gk = gate.to(torch.bfloat16).T.contiguous()  # [K=dim, N=hidden]
        uk = up_w.to(torch.bfloat16).T.contiguous()
        packed = torch.cat([gk, uk], dim=-1)  # [dim, 2*hidden], gate first
        return prepare_for_fused_swiglu(packed, ndev=tp, gate_is_first=True)  # [dim, 2*hidden]

    return ttnn.as_tensor(
        gate_w,
        preprocess=pack,
        dtype=dtype,
        device=mesh,
        mesh_mapper=tpc.tp_shard_mapper(mesh, -1),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def mlp_decode_ds(args, use_gateup_agmm):
    """True when a TP layer's decode MLP runs on DRAM-sharded matmuls (args.mlp_decode_ds, Qwen36ModelArgs).

    Its gate and up weights then load only as the packed decode weight and the prefill AGMM weight, so the layer needs
    the prefill AGMM (a dense layer: the MoE shared expert has use_gateup_agmm=False) and no short-prefill path that
    reads separate gate and up weights (args.prefill_small_m_max)."""
    from models.demos.blackhole.qwen36.tt import tp_common as tpc

    return (
        getattr(args, "mlp_decode_ds", False)
        and use_gateup_agmm
        and tpc.mlp_gateup_agmm_enabled(args.num_devices)
        and getattr(args, "prefill_small_m_max", 0) <= 0
    )


def _build_gate_up_ds(gate_w, up_w, mesh, tp, cache_path, memory_config, dtype=ttnn.bfloat4_b):
    """Packed DRAM-sharded decode weight: each device holds [gate_d | up_d] ([dim, 2 * hidden / tp], gate first), so
    one matmul gives a row's gate and up columns side by side."""
    import torch

    from models.demos.blackhole.qwen36.tt import tp_common as tpc

    def pack(gate):
        # Runs only on a tensor-cache miss. [K, tp, N] gate and up blocks -> [K, tp, 2N] -> [K, tp * 2N], sharded on -1.
        gk = gate.to(torch.bfloat16).T.contiguous()
        uk = up_w.to(torch.bfloat16).T.contiguous()
        k = gk.shape[0]
        return torch.cat([gk.reshape(k, tp, -1), uk.reshape(k, tp, -1)], dim=-1).reshape(k, -1).contiguous()

    return ttnn.as_tensor(
        gate_w,
        preprocess=pack,
        dtype=dtype,
        device=mesh,
        mesh_mapper=tpc.tp_shard_mapper(mesh, -1),
        layout=ttnn.TILE_LAYOUT,
        memory_config=memory_config,
        cache_file_name=cache_path,
    )


def load_mlp_weights(
    mesh_device, state_dict, tensor_cache_path=None, args=None, use_gateup_agmm=True, gateup_dtype=ttnn.bfloat4_b
) -> MLPWeights:
    """Per-layer MLP state: gate_proj, down_proj, up_proj weights. gateup_dtype: gate/up (w1, w3, packed gate_up)."""
    tp = getattr(args, "num_devices", 1) if args is not None else 1

    if tp > 1:
        # TP: w1/w3 column-parallel (shard out dim), w2 row-parallel (shard in dim).
        # DRAM-sharded memcfgs from args.
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        # w1/w3 DRAM-WIDTH_SHARDED for decode (M=1 tile, ~+10% tok/s); w2 interleaved.
        # Cache uses `.dramshard` suffix — layout incompatible with interleaved cache
        # (as_tensor ignores requested memcfg on reload). Fallback if memcfgs absent.
        # 1D-decode (default) uses interleaved weights (its mcast decode matmul needs them).
        dram_sharded = (
            args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not getattr(args, "mlp_1d_decode", False)
        )

        def cache(name, tag=""):
            return str(tensor_cache_path / f"mlp.{name}.weight{tag}.tp") if tensor_cache_path else None

        # Prefill-only packed [gate|up] AGMM weight (decode keeps w1/w3; extra DRAM ~w1+w3/layer).
        wgu = (
            _build_gate_up(
                state_dict["gate_proj.weight"],
                state_dict["up_proj.weight"],
                mesh_device,
                tp,
                cache("gate_up", ".swiglu"),
                dtype=gateup_dtype,
            )
            if tpc.mlp_gateup_agmm_enabled(tp) and use_gateup_agmm
            else None
        )

        if mlp_decode_ds(args, use_gateup_agmm):
            # Decode reads the packed gate | up and the DRAM-sharded down; prefill reads w_gate_up (AGMM) and the same
            # down. w1 and w3 are not loaded, so the DRAM use is that of the 1D decode weights.
            return MLPWeights(
                w1=None,
                w3=None,
                w2=tpc.shard_w(
                    state_dict["down_proj.weight"],
                    mesh_device,
                    dim=0,
                    memory_config=args.mlp_ds_w2_weight_memcfg,
                    cache_path=cache("down_proj", ".ds"),
                    dtype=ttnn.bfloat8_b,
                ),
                w_gate_up=wgu,
                w_gu_ds=_build_gate_up_ds(
                    state_dict["gate_proj.weight"],
                    state_dict["up_proj.weight"],
                    mesh_device,
                    tp,
                    cache("gate_up", ".ds_packed"),
                    args.mlp_ds_gateup_weight_memcfg,
                    dtype=gateup_dtype,
                ),
            )

        if dram_sharded:
            return MLPWeights(
                w1=tpc.shard_w(
                    state_dict["gate_proj.weight"],
                    mesh_device,
                    dim=-1,
                    memory_config=args.mlp_w1_weight_memcfg,
                    cache_path=cache("gate_proj", ".dramshard"),
                    dtype=gateup_dtype,
                ),
                w3=tpc.shard_w(
                    state_dict["up_proj.weight"],
                    mesh_device,
                    dim=-1,
                    memory_config=args.mlp_w3_weight_memcfg,
                    cache_path=cache("up_proj", ".dramshard"),
                    dtype=gateup_dtype,
                ),
                w2=tpc.shard_w(
                    state_dict["down_proj.weight"],
                    mesh_device,
                    dim=0,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    cache_path=cache("down_proj"),
                    dtype=ttnn.bfloat8_b,
                ),
                w_gate_up=wgu,
            )

        # Default: INTERLEAVED DRAM shards; ttnn.linear works for decode and prefill.
        return MLPWeights(
            w1=tpc.shard_w(
                state_dict["gate_proj.weight"],
                mesh_device,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("gate_proj"),
                dtype=gateup_dtype,
            ),
            w3=tpc.shard_w(
                state_dict["up_proj.weight"],
                mesh_device,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("up_proj"),
                dtype=gateup_dtype,
            ),
            w2=tpc.shard_w(
                state_dict["down_proj.weight"],
                mesh_device,
                dim=0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("down_proj"),
                dtype=ttnn.bfloat8_b,
            ),
            w_gate_up=wgu,
        )

    def load(name, dtype):
        return ttnn.as_tensor(
            state_dict[f"{name}.weight"],
            preprocess=lambda t: t.T.contiguous(),  # [in, out] for ttnn.linear; cache-miss only
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=(tensor_cache_path / f"mlp.{name}.weight") if tensor_cache_path else None,
        )

    # gate/up: gateup_dtype (BFP4 when the caller passes none; the model config defaults to BFP8); down: bfloat8_b
    # (accuracy).
    return MLPWeights(
        w1=load("gate_proj", gateup_dtype),
        w2=load("down_proj", ttnn.bfloat8_b),
        w3=load("up_proj", gateup_dtype),
    )


def _rows(x):
    m = 1
    for d in list(x.shape)[:-1]:
        m *= d
    return m


class Qwen36MLP:
    """SwiGLU feed-forward network for Qwen3.5."""

    def __init__(self, mesh_device, state_dict, tensor_cache_path=None, args=None, tt_ccl=None, use_gateup_agmm=True):
        self.device = mesh_device
        self.args = args
        self.tt_ccl = tt_ccl
        self.num_devices = getattr(args, "num_devices", 1) if args is not None else 1
        # 1D-decode (default): small-grid 1D matmuls beat the ~80-core DRAM-sharded grid on the
        # bandwidth-bound skinny decode MLP matmuls (see test_mlp_matmul_sweep). Forces interleaved weights.
        self._mlp_1d_decode = args is not None and getattr(args, "mlp_1d_decode", False)
        # Match load_mlp_weights dram_sharded condition for layout consistency.
        self._dram_sharded = (
            self.num_devices > 1
            and args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not self._mlp_1d_decode
        )
        # Prefill fused-swiglu AGMM (ff_norm skips its AG; layer.py sets _fuse_ff_agmm to match).
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        self._fuse_gateup_agmm = tpc.mlp_gateup_agmm_enabled(self.num_devices) and use_gateup_agmm
        self._decode_ds = self.num_devices > 1 and mlp_decode_ds(args, use_gateup_agmm)
        # Dense MLP (use_gateup_agmm; the MoE shared expert passes False and keeps BFP4 + LoFi): the model config's
        # precision, args.mlp_gateup_dtype / args.mlp_math_fidelity (default BFP8 + HiFi2 when QWEN36_MLP_GATEUP_DTYPE is
        # unset; None = BFP4 gate/up, LoFi).
        dense = use_gateup_agmm and args is not None
        gateup_dtype = (getattr(args, "mlp_gateup_dtype", None) if dense else None) or ttnn.bfloat4_b
        fid = (getattr(args, "mlp_math_fidelity", None) if dense else None) or ttnn.MathFidelity.LoFi
        self.weights = load_mlp_weights(
            mesh_device,
            state_dict,
            tensor_cache_path,
            args=args,
            use_gateup_agmm=use_gateup_agmm,
            gateup_dtype=gateup_dtype,
        )
        # prefill_options.mlp_l1_acc: packer L1 accumulation for the dense prefill MLP matmuls (down + fused gate/up
        # AGMM), as the GDN / attention projections use (COMPUTE_HIFI2).
        _l1acc = dense and tpc.prefill_options(args).mlp_l1_acc
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=_l1acc
        )
        # fuse_swiglu AGMM: fp32 acc (subblock_w=4) to match GDN/attn in-proj.
        self.compute_kernel_config_agmm = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=_l1acc
        )
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self.compute_kernel_config_ds = None
        if self._decode_ds:
            from models.demos.blackhole.qwen36.tt import model_config as mc

            self.compute_kernel_config_ds = self.compute_kernel_config_decode
            if mc.MLP_DS_MATH_FIDELITY is not None:
                self.compute_kernel_config_ds = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=getattr(ttnn.MathFidelity, mc.MLP_DS_MATH_FIDELITY),
                    fp32_dest_acc_en=True,
                    packer_l1_acc=True,
                )

    def _gate_up_fused(self):
        """Tile-pair-interleaved [gate|up] weight for the fused SwiGLU prefill matmul (single chip); built once.
        Call it before a trace capture: the first call allocates the weight."""
        if getattr(self, "_gate_up_fused_w", None) is None:
            import torch

            from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

            w = self.weights
            gate = ttnn.to_torch(w.w1)
            up = ttnn.to_torch(w.w3)
            packed = prepare_for_fused_swiglu(torch.cat([gate, up], dim=-1), 1, gate_is_first=True)
            self._gate_up_fused_w = ttnn.from_torch(
                packed,
                dtype=w.w1.dtype,
                layout=w.w1.layout,
                device=self.device,
                memory_config=w.w1.memory_config(),
            )
        return self._gate_up_fused_w

    def forward(self, x, mode=None, decode_ar=None):
        # mode is unused (accepted only for a uniform signature with Qwen36MoE, which needs an
        # explicit decode/prefill mode); the dense MLP still infers its path from the input shape.
        # decode_ar: a decode_allreduce.ResidualAllReduce (TP decode on the replicated residual) that sums the
        # down-projection partials and adds the residual, instead of the reduce-scatter.
        if self.num_devices > 1:
            return self._forward_tp(x, decode_ar)
        w = self.weights
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config
        mc = ttnn.L1_MEMORY_CONFIG if T <= 512 else ttnn.DRAM_MEMORY_CONFIG
        silu_in_mul = False
        if T > 1 and swiglu_enabled() and _rows(x) >= SWIGLU_ROWS_MIN:
            hidden = prefill_swiglu(x, self._gate_up_fused(), ckc, memory_config=mc)
            return self._down(hidden, T, ckc, mc)
        if T > 1:
            silu_in_mul = not fuses_silu(x, w.w1)
            w1_out = prefill_linear(x, w.w1, ckc, activation=None if silu_in_mul else "silu", memory_config=mc)
            w3_out = prefill_linear(x, w.w3, ckc, memory_config=mc)
        else:
            w1_out = ttnn.linear(x, w.w1, activation="silu", compute_kernel_config=ckc, memory_config=mc)
            w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, memory_config=mc)
        if silu_in_mul:
            hidden = ttnn.mul(w1_out, w3_out, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=mc)
        else:
            hidden = ttnn.mul(w1_out, w3_out, memory_config=mc)
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)
        return self._down(hidden, T, ckc, mc)

    def _down(self, hidden, T, ckc, mc):
        w = self.weights
        down_pc = None
        if (
            T > 1
            and getattr(self.args, "prefill_progcfg", None) is not None
            and os.environ.get("QWEN9B_MLP_DOWN_AUTO") != "1"
        ):
            down_pc = self.args.prefill_progcfg(T, hidden.shape[-1], w.w2.shape[-1])
        if T > 1 and (down_pc is None or prefill_matmul_enabled()):
            output = prefill_linear(hidden, w.w2, ckc, memory_config=mc)
        else:
            output = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, memory_config=mc, program_config=down_pc)
        ttnn.deallocate(hidden)
        return output

    def _forward_tp(self, x, decode_ar=None):
        """TP forward: replicated input; reduce-scatter output fractured on hidden dim (with decode_ar: the
        replicated residual plus the all-reduced output)."""
        from models.demos.blackhole.qwen36.tt import tp_common as tpc
        from models.tt_transformers.tt.ccl import tt_all_reduce

        w = self.weights
        args = self.args
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config

        mc = ttnn.DRAM_MEMORY_CONFIG
        _silu_fused = False
        # Prefill: x is K-sharded (ff_norm skipped AG); fused AG + [gate|up] + SwiGLU
        _fused_gu = self._fuse_gateup_agmm and x.shape[-2] > ttnn.TILE_SIZE and w.w_gate_up is not None
        if _fused_gu and self._mlp_1d_decode and tpc.use_small_m(args, x.shape[-2]):
            # Short S (args.prefill_small_m_max): the fused AGMM has a ~100 us floor, a separate all-gather + two 1D-mcast
            # matmuls (SILU fused into the gate one, as the decode path; w1/w3 are interleaved under mlp_1d_decode) +
            # mul is faster. `hidden` matches the AGMM swiglu output: [1,1,S,hidden/tp] bf16 DRAM. x stays the
            # caller's (as in the AGMM helper): only the bf8 cast and the gather are freed here.
            S = x.shape[-2]
            x4 = ttnn.reshape(x, (1, 1, S, x.shape[-1]))
            x8 = x4
            if getattr(args, "prefill_agmm_bf8", False) and x4.dtype != ttnn.bfloat8_b:
                x8 = ttnn.typecast(x4, ttnn.bfloat8_b, memory_config=x4.memory_config())
            xg = tpc.tp_all_gather(
                x8,
                self.tt_ccl,
                dim=3,
                memory_config=tpc.prefill_act_mem(S, ttnn.L1_MEMORY_CONFIG),
                topology=args.ccl_topology(),
            )
            if x8 is not x4:
                ttnn.deallocate(x8)
            _gw = getattr(args, "decode_grid_w", 8)
            _act_mc = tpc.prefill_act_mem(S, ttnn.L1_MEMORY_CONFIG)
            gate = tpc.small_m_matmul(
                xg,
                w.w1,
                S,
                args.dim,
                w.w1.shape[-1],
                num_cores=44,
                compute_cfg=self.compute_kernel_config_agmm,
                grid_w=_gw,
                fused_activation=ttnn.UnaryOpType.SILU,
                memory_config=_act_mc,
            )
            up = tpc.small_m_matmul(
                xg,
                w.w3,
                S,
                args.dim,
                w.w3.shape[-1],
                num_cores=44,
                compute_cfg=self.compute_kernel_config_agmm,
                grid_w=_gw,
                memory_config=_act_mc,
            )
            ttnn.deallocate(xg)
            hidden = ttnn.mul(gate, up, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(gate)
            ttnn.deallocate(up)
            _silu_fused = True
        elif _fused_gu:
            hidden = tpc.all_gather_swiglu_prefill(
                x,
                w.w_gate_up,
                self.tt_ccl,
                self.compute_kernel_config_agmm,
                args.ccl_topology(),
                act_bf8=getattr(args, "prefill_agmm_bf8", False),
                config_override=tpc.agmm_config_override(args, x.shape[-2], "mlp_gateup"),
            )
            _silu_fused = True
        elif self._decode_ds and x.shape[-2] <= ttnn.TILE_SIZE:
            # One DRAM-sharded matmul for gate and up, read from the RES40 shards (the MTP verify's norm output is
            # RES40 already; a reshard would hand out a second handle to its buffer). Its width-sharded output is
            # interleaved, split into gate and up, and SiLU(gate) * up is written as the down matmul's input shards.
            res = args.mlp_ds_res_memcfg
            x_res = x if x.memory_config() == res else ttnn.to_memory_config(x, res)
            gu = ttnn.linear(
                x_res,
                w.w_gu_ds,
                compute_kernel_config=self.compute_kernel_config_ds,
                program_config=args.mlp_ds_gateup_progcfg,
                memory_config=args.mlp_ds_gateup_out_memcfg,
                dtype=ttnn.bfloat16,
            )
            if x_res is not x:
                ttnn.deallocate(x_res)
            gu_il = ttnn.to_memory_config(gu, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(gu)
            n_h = gu_il.shape[-1] // 2
            w1_out, w3_out = gu_il[..., :n_h], gu_il[..., n_h:]
            hidden = ttnn.mul(
                w1_out,
                w3_out,
                input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
                memory_config=args.mlp_ds_down_in_memcfg,
            )
            ttnn.deallocate(w1_out)
            ttnn.deallocate(w3_out)
            ttnn.deallocate(gu_il)
            _fused_gu = True  # `hidden` is ready: skip the gate * up below
        elif getattr(self, "_dram_sharded", False) and x.shape[-2] <= ttnn.TILE_SIZE:
            # DRAM-WIDTH_SHARDED w1/w3 decode (M=1 tile). Prefill uses fused AGMM above.
            x_sh = ttnn.to_memory_config(x, args.act_shard_hidden)
            w1_out = ttnn.linear(
                x_sh,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.mlp_w1_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_sh,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.mlp_w3_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_sh)
            # Keep gate/up in L1 for mul → w2 (avoid L1→DRAM→L1).
            w1_out = ttnn.to_memory_config(w1_out, ttnn.L1_MEMORY_CONFIG)
            w3_out = ttnn.to_memory_config(w3_out, ttnn.L1_MEMORY_CONFIG)
        elif self._mlp_1d_decode and x.shape[-2] <= ttnn.TILE_SIZE:
            # 1D mcast decode matmuls on a small explicit grid, silu fused in the w1 progcfg.
            # mcast_in0 needs interleaved in0, but ff-norm hands us a width-shard -> interleave first.
            x_il = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            w1_out = ttnn.linear(
                x_il,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.mlp_w1_decode_1d_progcfg,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_il,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.mlp_w3_decode_1d_progcfg,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_il)
            _silu_fused = True
        elif x.shape[-2] > ttnn.TILE_SIZE:
            # Prefill (M>1 tile, compute-bound): FPU-tuned 2D config (grid width -> 1x4 subblock,
            # in0_block_w=4) beats ttnn-auto's 1x1 stall ~2.7x (test_mlp_matmul_sweep_prefill). SILU fused.
            seq = x.shape[-2]
            # max_cols = device worker-grid width (11 on BH): wide grid (gate/up -> 9x10) vs old 8-wide.
            _gw = getattr(args, "decode_grid_w", 8)
            # TP-selected prefill tuning; absent (single-device 9B) => frozen TP=4 behavior.
            _pt = getattr(args, "prefill_tuning", None)
            pc_gate = tpc.create_prefill_mlp_matmul_program_config(
                seq, args.dim, w.w1.shape[-1], fused_activation=ttnn.UnaryOpType.SILU, max_cols=_gw, tuning=_pt
            )
            pc_up = tpc.create_prefill_mlp_matmul_program_config(
                seq, args.dim, w.w3.shape[-1], max_cols=_gw, tuning=_pt
            )
            # L1 output (gate/up outputs; down output via mc_out below): +FPU, avoids the DRAM round-trip
            # (test_mlp_matmul_sweep_prefill *_outL1). The [seq,N] tensors fit L1 up to S=2048; DRAM above.
            _act_mc = tpc.prefill_act_mem(seq, ttnn.L1_MEMORY_CONFIG)
            w1_out = ttnn.linear(x, w.w1, compute_kernel_config=ckc, program_config=pc_gate, memory_config=_act_mc)
            w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, program_config=pc_up, memory_config=_act_mc)
            _silu_fused = True
        else:
            # Interleaved weights: auto matmul program for decode and prefill.
            w1_out = ttnn.linear(x, w.w1, activation="silu", compute_kernel_config=ckc, memory_config=mc)
            w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, memory_config=mc)
            _silu_fused = True

        # gated activation (down-proj INPUT): L1 in decode, DRAM in prefill. The L1 win is OUTPUT-only;
        # keeping both down input (hidden) and output (partial) in L1 at seq 2048 overflows L1.
        _prefill_tuned = x.shape[-2] > ttnn.TILE_SIZE and _silu_fused
        # gate * up (skipped when _fused_gu already produced `hidden` with SwiGLU in-kernel).
        if not _fused_gu:
            mc_out = ttnn.L1_MEMORY_CONFIG if x.shape[-2] <= ttnn.TILE_SIZE else mc
            # Standalone silu only on DRAM-sharded decode path (SILU not fused there).
            if _silu_fused:
                hidden = ttnn.mul(w1_out, w3_out, memory_config=mc_out)
                ttnn.deallocate(w1_out)
            else:
                w1_act = ttnn.silu(w1_out, memory_config=mc_out)
                ttnn.deallocate(w1_out)
                hidden = ttnn.mul(w1_act, w3_out, memory_config=mc_out)
                ttnn.deallocate(w1_act)
            ttnn.deallocate(w3_out)
        # Prefill w2: 2D progcfg on (8,10); decode (M<=32) keeps ttnn-auto.
        w2_pc = None
        if self._mlp_1d_decode and hidden.shape[-2] <= ttnn.TILE_SIZE:
            # 1D mcast decode down-proj on a small explicit grid (~16 cores).
            w2_pc = args.mlp_w2_decode_1d_progcfg
        elif hidden.shape[-2] > ttnn.TILE_SIZE:
            # Prefill down-proj: subblock-tuned 2D config with the wide grid (max_cols=device width),
            # off the generic 8-wide prefill_progcfg. Output L1 via mc_w2_out below.
            w2_pc = tpc.create_prefill_mlp_matmul_program_config(
                hidden.shape[-2],
                hidden.shape[-1],
                w.w2.shape[-1],
                max_cols=getattr(args, "decode_grid_w", 8),
                tuning=getattr(args, "prefill_tuning", None),
            )
        # down-proj OUTPUT in L1 for the tuned prefill path (DRAM input `hidden` + L1 output = the
        # validated sweep outL1 config; tt_all_reduce already consumes an L1 partial).
        # (L1 only up to S=2048: at 3072 the [S, dim] partial clashes with the w2 matmul's CBs.)
        mc_w2_out = (
            tpc.prefill_act_mem(x.shape[-2], ttnn.L1_MEMORY_CONFIG)
            if (x.shape[-2] <= ttnn.TILE_SIZE or _prefill_tuned)
            else mc
        )
        ds_down = self._decode_ds and hidden.shape[-2] <= ttnn.TILE_SIZE
        if ds_down:
            # Width-sharded partial: the RES40 all-reduce reshards it, tt_all_reduce takes it interleaved (below).
            partial = ttnn.linear(
                hidden,
                w.w2,
                compute_kernel_config=self.compute_kernel_config_ds,
                program_config=args.mlp_ds_down_progcfg,
                memory_config=args.mlp_ds_down_out_memcfg,
                dtype=ttnn.bfloat16,
            )
        else:
            partial = ttnn.linear(
                hidden, w.w2, compute_kernel_config=ckc, memory_config=mc_w2_out, program_config=w2_pc
            )
        ttnn.deallocate(hidden)

        if decode_ar is not None:
            return decode_ar.all_reduce(partial)
        if x.shape[-2] > ttnn.TILE_SIZE:  # prefill
            return tpc.tp_reduce_scatter(
                partial, self.device, self.tt_ccl, args, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        if ds_down:
            interleaved = ttnn.to_memory_config(partial, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(partial)
            partial = interleaved
        # tt_all_reduce on (1,4) mesh reduce-scatters to hidden dim (dim=3).
        out = tt_all_reduce(
            partial,
            self.device,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return out
