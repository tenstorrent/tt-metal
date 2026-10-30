# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SwiGLU MLP: down(silu(gate(x)) * up(x)).

9B (single device): dense matmuls, full weights.
27B TP (1,4 mesh): w1/w3 column-parallel, w2 row-parallel; tt_all_reduce
reduce-scatters on meshes with a dim-1 shape (e.g. P150x4), fracturing hidden.
"""
import os
from dataclasses import dataclass

import torch

import ttnn


@dataclass(frozen=True)
class MLPWeights:
    w1: ttnn.Tensor  # gate_proj [in, out], bfloat8_b (bfloat4_b if QWEN36_MLP_GATEUP_BFP8=0, dense only)
    w2: ttnn.Tensor  # down_proj [in, out], bfloat8_b (bfloat4_b if QWEN36_BFP4_MLP_DOWN=1, dense only)
    w3: ttnn.Tensor  # up_proj [in, out], bfloat8_b (bfloat4_b if QWEN36_MLP_GATEUP_BFP8=0, dense only)
    w_gate_up: ttnn.Tensor = None  # TP prefill: tile-pair-interleaved packed [gate|up] for fused-swiglu AGMM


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


def mlp_decode_dshard_active(args, num_devices, use_gateup_agmm=True):
    """QWEN36_MLP_DECODE_DSHARD applies to the dense TP MLP at TP=4 only (measured on QB2; TP=8 decode grids are tuned separately). Requires the packed w_gate_up prefill weight
    (use_gateup_agmm: MoE shared experts, which run w1/w3 in prefill, are excluded), no small-M prefill
    (args.prefill_small_m_max > 0 runs the interleaved w1/w3 in prefill, see tpc.use_small_m) and the DRAM-sharded
    decode configs in args. A non-qualifying MLP (single device, MoE shared expert, small-M prefill) silently keeps the
    interleaved layout."""
    from models.demos.blackhole.qwen36.tt import tp_common as tpc

    if not tpc.mlp_decode_dshard_enabled():
        return False
    return (
        num_devices == 4
        and use_gateup_agmm
        and not tpc.use_small_m(args, 1)
        and tpc.mlp_gateup_agmm_enabled(num_devices)
        and args is not None
        and getattr(args, "num_devices", None) == 4
        and getattr(args, "mlp_w1_dsh_progcfg", None) is not None
    )


def load_mlp_weights(
    mesh_device, state_dict, tensor_cache_path=None, args=None, use_gateup_agmm=True, down_dtype=None, gateup_dtype=None
) -> MLPWeights:
    """Per-layer MLP state: gate_proj, down_proj, up_proj weights.

    down_dtype=None: dense MLP, w2 dtype from QWEN36_BFP4_MLP_DOWN (default bfloat8_b). The MoE shared expert
    passes ttnn.bfloat8_b explicitly."""
    from models.demos.blackhole.qwen36.tt import tp_common as _tpc

    down_dtype = _tpc.resolve_mlp_down_dtype(down_dtype)
    gateup_dtype = _tpc.resolve_mlp_gateup_dtype(gateup_dtype)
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
                gateup_dtype,
            )
            if tpc.mlp_gateup_agmm_enabled(tp) and use_gateup_agmm
            else None
        )

        if mlp_decode_dshard_active(args, tp, use_gateup_agmm):
            # Decode-only DRAM-sharded gate/up, padded per device to args.mlp_dsh_n_padded (zero columns: the padded
            # outputs are silu(0)*0 = 0 and cropped before w2). REPLACES the interleaved w1/w3 (single copy): prefill
            # runs the packed w_gate_up AGMM above and never reads w1/w3. Distinct cache name (.dsh3).
            def dsh_w(key, name):
                w = state_dict[key]
                return tpc.ensure_memory_config(
                    ttnn.as_tensor(
                        w,
                        preprocess=lambda t: tpc.pad_cols_per_device(
                            t.to(torch.bfloat16).T.contiguous(), tp, args.mlp_dsh_n_padded
                        ),
                        dtype=gateup_dtype,
                        device=mesh_device,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=-1),
                        layout=ttnn.TILE_LAYOUT,
                        memory_config=args.mlp_dsh_w_memcfg,
                        cache_file_name=cache(name, ".dsh3"),
                    ),
                    args.mlp_dsh_w_memcfg,
                )

            return MLPWeights(
                w1=dsh_w("gate_proj.weight", "gate_proj"),
                w3=dsh_w("up_proj.weight", "up_proj"),
                w2=tpc.shard_w(
                    state_dict["down_proj.weight"],
                    mesh_device,
                    dim=0,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    cache_path=cache("down_proj"),
                    dtype=down_dtype,
                ),
                w_gate_up=wgu,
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
                    dtype=down_dtype,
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
                dtype=down_dtype,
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

    # gate/up: bfloat8_b (QWEN36_MLP_GATEUP_BFP8=0 -> bfloat4_b); down: bfloat8_b (QWEN36_BFP4_MLP_DOWN=1 -> bfloat4_b).
    return MLPWeights(
        w1=load("gate_proj", gateup_dtype),
        w2=load("down_proj", down_dtype),
        w3=load("up_proj", gateup_dtype),
    )


class Qwen36MLP:
    """SwiGLU feed-forward network for Qwen3.5."""

    def __init__(
        self,
        mesh_device,
        state_dict,
        tensor_cache_path=None,
        args=None,
        tt_ccl=None,
        use_gateup_agmm=True,
        down_dtype=None,
        gateup_dtype=None,
    ):
        self.device = mesh_device
        self.args = args
        self.tt_ccl = tt_ccl
        self.num_devices = getattr(args, "num_devices", 1) if args is not None else 1
        # 1D-decode (default): small-grid 1D matmuls beat the ~80-core DRAM-sharded grid on the
        # bandwidth-bound skinny decode MLP matmuls (see test_mlp_matmul_sweep). Forces interleaved weights.
        self._mlp_1d_decode = args is not None and getattr(args, "mlp_1d_decode", False)
        self._dsh_decode = mlp_decode_dshard_active(args, self.num_devices, use_gateup_agmm)
        # Match load_mlp_weights dram_sharded condition for layout consistency.
        self._dram_sharded = (
            self.num_devices > 1
            and args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not self._mlp_1d_decode
            and not self._dsh_decode
        )
        # Prefill fused-swiglu AGMM (ff_norm skips its AG; layer.py sets _fuse_ff_agmm to match).
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        self._fuse_gateup_agmm = tpc.mlp_gateup_agmm_enabled(self.num_devices) and use_gateup_agmm
        # Dense MLP: the model config's precision (args.mlp_gateup_dtype / mlp_math_fidelity; None = the qwen36 default).
        # The MoE shared expert passes its own dtypes and stays LoFi.
        dense = down_dtype is None
        if dense and gateup_dtype is None:
            gateup_dtype = getattr(args, "mlp_gateup_dtype", None)
        self.weights = load_mlp_weights(
            mesh_device,
            state_dict,
            tensor_cache_path,
            args=args,
            use_gateup_agmm=use_gateup_agmm,
            down_dtype=down_dtype,
            gateup_dtype=gateup_dtype,
        )
        # Dense MLP: args.mlp_math_fidelity, else QWEN36_MLP_FIDELITY (default hifi2). MoE shared expert stays LoFi.
        fid = tpc.mlp_fidelity(getattr(args, "mlp_math_fidelity", None) if dense else ttnn.MathFidelity.LoFi)
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        # fuse_swiglu AGMM: fp32 acc (subblock_w=4) to match GDN/attn in-proj.
        self.compute_kernel_config_agmm = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, fp32_dest_acc_en=True, packer_l1_acc=True
        )

    def forward(self, x, mode=None, decode_ar=None):
        # mode is unused (accepted only for a uniform signature with Qwen36MoE, which needs an
        # explicit decode/prefill mode); the dense MLP still infers its path from the input shape.
        # decode_ar: tp_common.DecodeResidualAllReduce (QWEN36_DECODE_ALLREDUCE=1, decode only; TP only).
        if self.num_devices > 1:
            return self._forward_tp(x, decode_ar=decode_ar)
        w = self.weights
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config
        mc = ttnn.L1_MEMORY_CONFIG if T <= 512 else ttnn.DRAM_MEMORY_CONFIG
        p150_pcs = getattr(self.args, "p150_decode_mlp_progcfgs", None)
        if p150_pcs is not None and T <= 1 and x.shape[-2] <= ttnn.TILE_SIZE:
            return self._forward_p150_decode(x, ckc, p150_pcs)
        w1_out = ttnn.linear(x, w.w1, activation="silu", compute_kernel_config=ckc, memory_config=mc)
        w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, memory_config=mc)
        hidden = ttnn.mul(w1_out, w3_out, memory_config=mc)
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)
        down_pc = None
        if (
            T > 1
            and getattr(self.args, "prefill_progcfg", None) is not None
            and os.environ.get("QWEN9B_MLP_DOWN_AUTO") != "1"
        ):
            down_pc = self.args.prefill_progcfg(T, hidden.shape[-1], w.w2.shape[-1])
        output = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, memory_config=mc, program_config=down_pc)
        ttnn.deallocate(hidden)
        return output

    def _forward_p150_decode(self, x, ckc, progcfgs):
        """Single-P150 decode: 1D mcast matmuls on explicit grids; needs interleaved in0.

        SiLU runs as the multiply's pre-activation: fused into the gate matmul it cost ~8 us more."""
        up_pc, down_pc = progcfgs
        w = self.weights
        x_il = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG) if x.is_sharded() else x
        mc = ttnn.L1_MEMORY_CONFIG
        w1_out = ttnn.linear(x_il, w.w1, compute_kernel_config=ckc, program_config=up_pc, memory_config=mc)
        w3_out = ttnn.linear(x_il, w.w3, compute_kernel_config=ckc, program_config=up_pc, memory_config=mc)
        if x_il is not x:
            ttnn.deallocate(x_il)
        hidden = ttnn.mul(w1_out, w3_out, input_tensor_a_activations=[ttnn.UnaryOpType.SILU], memory_config=mc)
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)
        output = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, program_config=down_pc, memory_config=mc)
        ttnn.deallocate(hidden)
        return output

    def _forward_tp(self, x, decode_ar=None):
        """TP forward: replicated input; reduce-scatter output fractured on hidden dim
        (decode_ar: all-reduce -> replicated RES40 output instead)."""
        from models.demos.blackhole.qwen36.tt import tp_common as tpc
        from models.tt_transformers.tt.ccl import tt_all_reduce

        w = self.weights
        args = self.args
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config

        mc = ttnn.DRAM_MEMORY_CONFIG
        _silu_fused = False
        _hidden_done = False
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
        elif self._dsh_decode and x.shape[-2] <= ttnn.TILE_SIZE:
            # QWEN36_MLP_DECODE_DSHARD: DRAM-sharded gate/up (3 readers/bank, 40 cores), padded N. Input: the
            # ff_norm layout (act_shard_hidden, 32 cores) -> 40-core width shard (one L1->L1 reshard; no-op if the
            # input already has that layout). gate keeps the fused SiLU; the mul runs on the padded L1-sharded
            # outputs (pad columns are 0), then one L1-interleaved move + crop to the true width feeds w2.
            x_sh = ttnn.to_memory_config(x, args.mlp_dsh_act_memcfg)
            w1_out = ttnn.linear(
                x_sh,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.mlp_w1_dsh_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_sh,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.mlp_w3_dsh_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            if not tpc.aliases(x_sh, x):
                ttnn.deallocate(x_sh)
            hidden = ttnn.mul(w1_out, w3_out, memory_config=w1_out.memory_config())
            ttnn.deallocate(w1_out)
            ttnn.deallocate(w3_out)
            hidden = ttnn.to_memory_config(hidden, ttnn.L1_MEMORY_CONFIG)
            if hidden.shape[-1] != args.mlp_dsh_n:
                _h = hidden
                hidden = ttnn.slice(_h, [0, 0, 0, 0], [*list(_h.shape)[:-1], args.mlp_dsh_n])
                ttnn.deallocate(_h)
            _silu_fused = True
            _hidden_done = True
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
            assert not self._dsh_decode, "QWEN36_MLP_DECODE_DSHARD: w1/w3 are decode-only; prefill needs w_gate_up AGMM"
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
        if not _fused_gu and not _hidden_done:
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
        partial = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, memory_config=mc_w2_out, program_config=w2_pc)
        ttnn.deallocate(hidden)

        if decode_ar is not None:
            return decode_ar.all_reduce(partial)

        if x.shape[-2] > ttnn.TILE_SIZE:  # prefill
            return tpc.tp_reduce_scatter(
                partial, self.device, self.tt_ccl, args, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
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
