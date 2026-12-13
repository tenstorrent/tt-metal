# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pi0.7 minimal variant on one Blackhole chip (TTNN). Mirrors reference/torch_pi07.py.

    vision   pi0.5 SigLIP tower (448 px) -> 2x2 pool (block-diagonal matmul) -> RMSNorm -> 1152->2560
    prefix   [images | text | state], Gemma3-4B 34 layers, host-built block mask, per-layer K/V kept on device
    expert   34 adaRMS layers on 64 rows (50 actions + pad), joint attention over prefix K/V + own K/V
    denoise  5 Euler steps on device; per-step adaRMS modulations precomputed at init (fixed time schedule)

Everything after the host input prep is device-only, so the whole forward can be captured in one trace.

On a 1xN mesh (N = 2, 4 or 8; at N = 8 each pair of chips shares one KV head):
    vision   data parallel, one camera per chip, image tokens all-gathered
    prefix   tensor parallel: QKV/gate/up column-sharded, o/down row-sharded + all-reduce (reduce-scatter + all-gather)
    K/V      all-gathered over heads once after each prefix layer
    expert   replicated (it is op-count bound; TP collectives would only add latency)
"""

import math
import os
from functools import partial

import torch
import ttnn

from models.experimental.pi0_7.tt.fused_ex_attn import fused_ex_attn
from models.experimental.pi0_7.tt.fused_geglu import fused_geglu
from models.experimental.pi0_7.tt.fused_upgate_geglu import fused_upgate_geglu, shard_upgate
from models.experimental.pi0_7.tt.fused_down import fused_down, shard_down
from models.experimental.pi0_7.tt.fused_res_norm import fused_res_norm
from models.experimental.pi0_7.tt import fused_mm64
from models.experimental.pi0_7.tt.fused_pmlp import fused_gate_up_geglu, prefetch_spec, shard_gate_up
from models.experimental.pi0_7.tt.fused_sp_down import fused_sp_down, shard_sp_down
from models.experimental.pi0_7.tt.fused_qk_norm_rope import fused_qk_norm_rope, signed_sin

from models.experimental.pi0_7.reference.torch_pi07 import (
    Pi07Config,
    Pi07Reference,
    make_att_2d,
    rope_cos_sin,
    window_mask,
)

SUFFIX_ROWS = 64  # 50 action tokens padded to two tiles
NEG = -1e9
# Sequence-parallel prefix (160 rows per chip): best 1D multicast config per weight shape (K, N) -> (per_core_N,
# in0_block_w), from a one-chip sweep (post_mortem.md, "sequence-parallel prefix"): qkv 76 -> 47 us, o 62 -> 32,
# down 274 -> 124; gate/up stays ~96 (the config is kept so GELU can be fused into it).
_SP_MM = {(2560, 4096): (2, 8), (2048, 2560): (1, 16), (2560, 10240): (4, 2), (10240, 2560): (2, 16)}


def _matmul_cfg(fidelity=ttnn.MathFidelity.HiFi2, fp32_acc=False):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32_acc, packer_l1_acc=True
    )


# PI07_PMLP_BF4 (comma list of gate_up,down): those prefix MLP weights in bfp4 (half the DRAM bytes of bf8)
_PMLP_W = {n: ttnn.bfloat4_b for n in os.environ.get("PI07_PMLP_BF4", "").split(",") if n}


def _ccl_kwargs(kind=None):
    """kind: "rs" / "ag" / "kv" picks the per-op worker count (PI07_RS_WORKERS / PI07_AG_WORKERS / PI07_KV_WORKERS);
    L1 output via PI07_CCL_L1. The sequence-parallel K/V gather defaults to 2 workers per link (130 -> 85 us) and
    chunks_per_sync=4 (PI07_KV_CHUNKS; 77 -> 63 us per bf8 [1,4,160,256] gather on 1x8)."""
    # ring CCLs when the fabric wraps the 8-chip rows (open_decode_16_mesh(fabric_config=FABRIC_2D_TORUS_Y)): the
    # K/V all-gather on row 0 164 -> 95 us (the line's end links carry 7 of the 8 shards, a ring's at most 4)
    torus = ttnn.get_fabric_config() in (ttnn.FabricConfig.FABRIC_2D_TORUS_Y, ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
    topo = ttnn.Topology.Ring if torus else ttnn.Topology.Linear
    kw = {"num_links": int(os.environ.get("PI07_CCL_LINKS", "2")), "topology": topo}
    env = {"rs": "PI07_RS_WORKERS", "ag": "PI07_AG_WORKERS", "kv": "PI07_KV_WORKERS"}.get(kind, "")
    workers = os.environ.get(env, "2" if kind == "kv" else "")
    if workers:
        kw["num_workers_per_link"] = int(workers)
    chunks = os.environ.get("PI07_KV_CHUNKS", "4") if kind == "kv" else ""
    if chunks and chunks != "0":
        kw["chunks_per_sync"] = int(chunks)
    if os.environ.get("PI07_CCL_BUFFERS"):
        kw["num_buffers_per_channel"] = int(os.environ["PI07_CCL_BUFFERS"])
    if kind and os.environ.get("PI07_CCL_L1") == "1":
        kw["memory_config"] = ttnn.L1_MEMORY_CONFIG
    return kw


def siglip_tower(cfg, w, device):
    """The pi0.5 SigLIP tower on device, with pi0.7's accuracy settings (see post_mortem.md, vision entry)."""
    os.environ.setdefault("PI0_SIGLIP_GELU_APPROX", "0")
    os.environ.setdefault("PI0_SIGLIP_GELU", "tanh")  # SigLIP's trained activation; 1 ms faster than exact
    os.environ.setdefault("PI0_SIGLIP_ACT_DTYPE", "bf16")
    os.environ.setdefault("PI0_SIGLIP_LN_FP32", "1")
    os.environ.setdefault("PI0_SDPA_HIFI", "4")
    os.environ.setdefault("PI0_SIGLIP_QKV_IL", "1")  # QKV -> L1 interleaved, O-proj reads concat heads as is
    from models.experimental.pi0_5.common.configs import SigLIPConfig
    from models.experimental.pi0_5.tt import ttnn_siglip as sg
    from models.experimental.pi0_5.tt.ttnn_siglip import SigLIPVisionTowerTTNN

    # ttnn_siglip reads these knobs once, at import, and the 16-chip mesh setup imports it before this runs: apply
    # them again so the settings above hold however the module was first imported
    e = os.environ.get
    sg._SIGLIP_ACT_DTYPE = ttnn.bfloat16 if e("PI0_SIGLIP_ACT_DTYPE", "bf8") == "bf16" else ttnn.bfloat8_b
    sg._SIGLIP_W_DTYPE = ttnn.bfloat16 if e("PI0_SIGLIP_W_DTYPE", "bf8") == "bf16" else ttnn.bfloat8_b
    sg._SIGLIP_GELU_APPROX = e("PI0_SIGLIP_GELU_APPROX", "1") != "0"
    sg._SIGLIP_GELU_ACT = (
        ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU_TANH)
        if e("PI0_SIGLIP_GELU") == "tanh"
        else (ttnn.UnaryOpType.GELU, sg._SIGLIP_GELU_APPROX)
    )
    sg._SIGLIP_FIDELITY = ttnn.MathFidelity.HiFi4 if e("PI0_SIGLIP_HIFI4") == "1" else ttnn.MathFidelity.HiFi2
    sg._SIGLIP_LN_CFG = (
        ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        if e("PI0_SIGLIP_LN_FP32") == "1"
        else sg._RMS_NORM_COMPUTE_CONFIG
    )
    sg._SIGLIP_QKV_IL = e("PI0_SIGLIP_QKV_IL") == "1"
    from models.experimental.pi0_7.common.vision import interp_pos

    vw = {"vision_model." + k[len("vision.") :]: v for k, v in w.items() if k.startswith("vision.")}
    key = "vision_model.embeddings.position_embedding.weight"
    vw[key] = interp_pos(vw[key], cfg.image_size)
    scfg = SigLIPConfig(
        hidden_size=cfg.vision_width,
        intermediate_size=4304,
        num_hidden_layers=27,
        num_attention_heads=16,
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
    )
    return SigLIPVisionTowerTTNN(scfg, vw, device)


class TtPi07:
    def __init__(
        self,
        device,
        cfg: Pi07Config,
        weights,
        num_cams=4,
        text_len=63,
        num_subgoals=0,
        w_dtype=ttnn.bfloat8_b,
        prefix=True,
        expert_layers=None,
        expert_l1_mlp=False,
        history=1,
        num_states=1,
        cfg_rows=0,
        rtc=False,
        mem_quad=False,
        l1_per_pass=False,
    ):
        """prefix=False builds no vision/backbone weights; expert_layers (default all, [] for none) picks the expert
        layers this instance owns, so a pipeline stage can hold a slice of the expert (see tt/pipeline_16.py).
        expert_l1_mlp keeps the expert's [up | gate] weights in L1 (fits when a chip holds only a few expert layers).
        num_subgoals: subgoal images after the cameras (same encoder, 256 tokens each); in the prefix they form a second
        bidirectional block that sees the cameras but is not seen by them. images then carry num_cams + num_subgoals
        views; set self.subgoal_valid ([num_subgoals] bool) before host_inputs to hide some (pad masks, same shapes).
        history: MEM frames per camera (tt/mem_vision.py), oldest first. With history > 1 on a 1 x 2*num_cams mesh each
        camera's frames are split over a chip pair, images carry num_cams * history camera frames (camera-major) then
        the subgoal views, and the subgoal views are encoded apart (encode_subgoals: cached, they change every ~4 s).
        num_states: state tokens after the text (paper: one per history frame, oldest first); set self.state_valid
        ([num_states] bool) to hide dropped frames' states.
        cfg_rows: rows for CFG's unconditional tail (paper VII: the uncond prompt drops the episode metadata). The uncond
        prompt shares the cond prompt's first self.cfg_head text tokens (BOS, task, subtask); what follows the metadata
        (control mode, then the states) is appended as cfg_rows extra rows that see the shared rows and themselves,
        never the metadata or the cond tail, at their uncond positions. tokens then carry text_len cond ids followed by
        cfg_rows - num_states uncond tail ids. One prefix pass serves both; the expert runs a cond and an uncond pass
        (inputs suffix_* and suffix_*_u).
        rtc: training-time RTC (arXiv 2512.05964): the adaRMS modulations become per row, so the first d action rows
        (the committed actions, kept fixed) get the clean time's (t = 0) scale / shift / gate; set_rtc_delay(d)."""
        self.device, self.cfg, self.num_cams, self.text_len = device, cfg, num_cams, text_len
        self.num_subgoals, self.subgoal_valid = num_subgoals, None
        self.num_states, self.state_valid = num_states, None
        self.cfg_rows, self.cfg_head = cfg_rows, None
        assert cfg_rows == 0 or cfg_rows > num_states, (cfg_rows, num_states)
        self.rtc, self.rtc_delay = rtc, 0
        self.num_images = num_cams + num_subgoals
        # Head split / merge parallelize only over tile rows by default (2 cores for the expert's 64 rows); these
        # tt-metal knobs (π0.5's production settings, read when the program is built) also split over heads:
        # expert create_qkv_heads 38 -> ~8 us, concat_heads 19 -> ~4 us (pure data movement, exact).
        for k in ("QWEN_NLP_CREATE_HEADS_HEAD_SPLIT", "QWEN_NLP_CONCAT_HEADS_HEAD_SPLIT", "PI0_MQA_HEAD_SPLIT"):
            os.environ.setdefault(k, "1")
        self.tp = device.get_num_devices() if hasattr(device, "get_num_devices") else 1
        assert cfg.num_kv_heads % self.tp == 0 or self.tp % cfg.num_kv_heads == 0, self.tp
        self.history = history
        if history > 1:
            assert self.tp == 2 * num_cams and num_subgoals <= self.tp, "MEM: one chip pair per camera"
        else:
            assert self.tp == 1 or self.num_images <= self.tp, "vision runs one image per chip"
        self.prefix_len = self.num_images * cfg.tokens_per_image + text_len + num_states + cfg_rows
        assert self.prefix_len % 32 == 0, self.prefix_len
        # Prefix parallelism on a mesh: "seq" (default) gives each chip 1/tp of the tokens and a full copy of the
        # backbone weights, so a layer's only collective is the K/V all-gather (the expert needs every K/V anyway);
        # "tp" is Megatron tensor parallelism (one query head per chip, 2 all-reduces per layer).
        self.sp = self.tp > 1 and os.environ.get("PI07_PREFIX_PAR", "seq") == "seq"
        self.sp_rows = -(-self.prefix_len // (32 * self.tp)) * 32 if self.sp else self.prefix_len  # rows per chip
        self.sp_l1 = os.environ.get("PI07_SP_L1", "1") == "1"
        self.w_dtype = w_dtype
        # mem_quad: the MEM layout comes from outside (set_mem_layout): each camera's frames over chips of both rows
        self.mem_quad, self.mem_sel = mem_quad, None
        # l1_per_pass: the expert's up|gate shards live in DRAM and are copied into L1 for each denoise pass
        # (load_l1_weights / free_l1_weights), so the chip's L1 is free in between (MEM frames on the denoise chips)
        self.l1_per_pass = l1_per_pass
        self.expert_l1_mlp = expert_l1_mlp
        # Expert residual stream width-sharded over an 8x5 grid (PI07_EX_SHARD, default on): 1216 = 38 tiles has no
        # rectangular grid, so the stream is zero-padded to 1280 = 40 tiles (one tile per core). Padded weight
        # rows/columns are zero, so the pad columns stay 0; RMSNorm then averages over 1280 columns, which the
        # norms undo exactly with eps * 1216/1280 and weights * sqrt(1216/1280). o/down write their output sharded,
        # the norms and residual adds run on 40 cores instead of 2 (half-layer microbench 67.6 -> 47.9 us attn,
        # 94.4 -> 84.6 us mlp).
        E = cfg.expert_width
        self.ex_shard = os.environ.get("PI07_EX_SHARD", "1") == "1"
        self.ex_w = 1280 if self.ex_shard else E
        assert not self.ex_shard or E <= 1280, E
        self.ex_f = math.sqrt(E / self.ex_w)  # RMSNorm weight correction for the zero pad columns
        self.ex_eps = cfg.eps * E / self.ex_w
        if self.ex_shard:
            self.ex_ws = ttnn.create_sharded_memory_config(
                (SUFFIX_ROWS, 32),
                core_grid=ttnn.CoreGrid(x=8, y=5),
                strategy=ttnn.ShardStrategy.WIDTH,
                orientation=ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )
            self.ex_lnpc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=(8, 5), subblock_w=1, block_h=SUFFIX_ROWS // 32, block_w=1, inplace=False
            )
        self._pc_cache = {}
        # Gemma3's residual carries outliers up to ~3e5; PI07_RESID=fp32 keeps the prefix residual stream in fp32
        self.resid_dtype = ttnn.float32 if os.environ.get("PI07_RESID") == "fp32" else ttnn.bfloat16
        # matmul accuracy: bf16 accumulation over K=2560/10240 is the main source of prefix K/V drift
        fid = getattr(ttnn.MathFidelity, os.environ.get("PI07_MM_FIDELITY", "HiFi2"))
        self.mm_cfg = _matmul_cfg(fid, os.environ.get("PI07_MM_FP32ACC", "1") == "1")
        # PI07_EX_MM_FIDELITY: the expert's 64-row matmuls (weights, QK^T, PV). LoFi: denoise step 8.96 -> 8.80 ms,
        # velocity PCC 0.9961 -> 0.9956 (these matmuls are per-core compute-bound, not DRAM-bound)
        # PI07_FUSED_QK: expert head split + q/k RMSNorm + RoPE (+ K/V suffix write) in one generic_op kernel
        # (tt/fused_qk_norm_rope.py; 71.7 -> 15.5 us per layer in a traced micro-benchmark, PCC 0.99999 vs torch)
        self.fused_qk = os.environ.get("PI07_FUSED_QK", "1") == "1"
        self.fused_geglu = os.environ.get("PI07_FUSED_GEGLU", "1") == "1"  # tt/fused_geglu.py
        # tt/fused_upgate_geglu.py: [up | gate] matmul + geglu in one kernel on core-local weight shards (L1 only)
        self.fused_ugg = expert_l1_mlp and os.environ.get("PI07_FUSED_UGG", "1") == "1"
        # tt/fused_down.py: the expert down matmul split over K on the whole grid, its weights read into L1 by the
        # fused up|gate kernel just before it (both NoCs, round-robin banks), from a per-core DRAM layout
        self.fused_down = self.fused_ugg and self.ex_shard and os.environ.get("PI07_FUSED_DOWN", "1") == "1"
        self.fused_resnorm = os.environ.get("PI07_FUSED_RESNORM", "1") == "1"  # tt/fused_res_norm.py
        # ... also where a denoise stage starts: interleaved x -> sharded x + first pre norm (fused_res_norm(xi=...))
        self.fused_norm_in = self.fused_resnorm and os.environ.get("PI07_FUSED_NORM_IN", "1") == "1"
        # tt/fused_pmlp.py: sequence-parallel prefix gate|up + GELU-multiply in one kernel streaming the weights from DRAM
        # (GELU-tanh and the multiply run on the pack thread's SFPU, overlapping the next block's matmul)
        # (x stays in L1 on every core: 160 rows x 2560 bf16 = 819 KB; at 256 rows (subgoals) x comes in bf8, 696 KB)
        self.fused_pmlp = self.sp and self.sp_rows <= 256 and os.environ.get("PI07_FUSED_PMLP", "1") == "1"
        self.pmlp_x_dtype = ttnn.bfloat16 if self.sp_rows <= 160 else ttnn.bfloat8_b
        # ... and the first PI07_PMLP_PF K chunks (of 10) of each core's first weight pair read into its ring CB by the
        # prefix attention kernel before it, while attention leaves DRAM idle (0 = off)
        # (the attention's own CBs sit inside the x-sized dummy region before the landing CB; at 256 rows, bf8 x,
        # PI07_PMLP_PF256 chunks: 6 of 10 is the best, row 0 39.9 -> 38.5 ms; 10 chunks outlast the attention)
        self.pmlp_pf = (
            int(os.environ.get("PI07_PMLP_PF", "10") if self.sp_rows <= 160 else os.environ.get("PI07_PMLP_PF256", "6"))
            if self.fused_pmlp
            else 0
        )
        self._pmlp_landed = None  # (chunks, dummy CB bytes) prefetched for the next fused_gate_up_geglu
        # sequence-parallel prefix: residual stream width-sharded ([160, 32] per core on 10 x 8) and each post norm +
        # residual add + next pre norm one fused_res_norm (2 x 26 us of norms / layout conversions / adds per layer)
        self.sp_resnorm = (
            self.sp and self.resid_dtype == ttnn.bfloat16 and os.environ.get("PI07_SP_RESNORM", "1") == "1"
        )
        # tt/fused_sp_down.py: the prefix down matmul split over K on the whole grid, writing the sharded residual stream
        self.fused_spdown = self.fused_pmlp and self.sp_resnorm and os.environ.get("PI07_FUSED_SPDOWN", "1") == "1"
        # tt/fused_mm64.py: expert qkv of layers 1.. with its weights read into L1 by the fused_down and norm programs
        # before it; PI07_QKV_PF_FRAC of each core's tiles by fused_down, the rest by the norm
        self.fused_qkv = self.fused_down and self.fused_resnorm and os.environ.get("PI07_FUSED_QKV", "1") == "1"
        # expert qkv matmul + head split + q/k norm + RoPE in one kernel (needs the prefetched qkv and the fused q/k kernel)
        self.fused_mmqk = self.fused_qkv and self.fused_qk and os.environ.get("PI07_FUSED_MMQK", "1") == "1"
        self.ugg_bf8_h = self.fused_ugg and os.environ.get("PI07_UGG_BF8_H", "1") == "1"
        # set by the 16-chip pipeline on chips whose layer-0 qkv weights it prefetches (prefetch_qkv0) before the hop
        self.qkv0_pf = False
        self.qkv_pf_frac = float(os.environ.get("PI07_QKV_PF_FRAC", "0.75"))
        # bf8 inputs to the 160-row prefix o / down matmuls (their in0 multicast, not the weights, bounds them)
        self.sp_act_dtype = (
            ttnn.bfloat8_b if self.sp and os.environ.get("PI07_SP_BF8_ACT", "1") == "1" else ttnn.bfloat16
        )
        # expert QK^T + softmax + PV + head concat in one key-split kernel (tt/fused_ex_attn.py; 58 -> ~34 us per layer)
        self.fused_attn = os.environ.get("PI07_FUSED_ATTN", "1") == "1"
        # sequence-parallel prefix attention with the same kernel on the gathered (untrimmed) K/V, exact exp
        # (tt/fused_ex_attn.py; 152 -> 74 us per layer with the head concat, PCC vs torch 0.99977 -> 0.99994)
        self.fused_pattn = os.environ.get("PI07_FUSED_PATTN", "1") == "1"
        # K and V of the sequence-parallel prefix in one tensor, gathered by one all-gather (needs the fused kernels)
        self.kv_merged = self.sp and self.fused_qk and self.fused_pattn and os.environ.get("PI07_KV_MERGED", "1") == "1"
        # PI07_PREFIX_KV_BF8=1: the sequence-parallel prefix writes its K/V in bf8: the gather, the attention and the
        # 16-chip K/V sends move half the bytes (16-chip 60.3 -> 59.3 ms, actions PCC 0.99920 -> 0.99921)
        self.prefix_kv_dtype = ttnn.bfloat8_b if os.environ.get("PI07_PREFIX_KV_BF8", "1") == "1" else ttnn.bfloat16
        self.ex_mm_cfg = _matmul_cfg(getattr(ttnn.MathFidelity, os.environ.get("PI07_EX_MM_FIDELITY", "LoFi")), True)
        self.norm_cfg = _matmul_cfg(ttnn.MathFidelity.HiFi2, True)
        self.norm_ex_cfg = _matmul_cfg(ttnn.MathFidelity.HiFi2, True)
        self.sdpa_cfg = _matmul_cfg(getattr(ttnn.MathFidelity, os.environ.get("PI07_SDPA_FIDELITY", "HiFi4")), True)
        # PI07_MLP_FIDELITY: backbone gate/up matmuls (compute-bound at 160 rows); down keeps PI07_MM_FIDELITY
        self.mlp_cfg = _matmul_cfg(getattr(ttnn.MathFidelity, os.environ.get("PI07_MLP_FIDELITY", fid.name)), True)
        self.ref = Pi07Reference(cfg, weights)  # host helpers: masks, ropes, time condition
        w = self.ref.w

        if prefix:
            self._init_vision(w)
            self.embed = ttnn.from_torch(
                w["lm.embed_tokens.weight"].to(torch.bfloat16),
                ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
            )
            self.state_w = self._lin(w["state_proj.weight"], ttnn.bfloat16)
            self.state_b = self._vec(w["state_proj.bias"])
            self.lm = [self._layer(w, f"lm.layers.{i}.", ada=False) for i in range(cfg.depth)]
            if self.sp:  # chip c's rows of the prefix: one-hot [sp_rows, prefix_len] per chip (rows past the end are 0)
                sel = torch.zeros(self.tp * self.sp_rows, self.prefix_len)
                sel[torch.arange(self.prefix_len), torch.arange(self.prefix_len)] = 1.0
                self.sel = self._shard_rows(sel[None, None])
        self.ex_layers = list(range(cfg.depth) if expert_layers is None else expert_layers)
        self.ex = [self._layer(w, f"expert.layers.{i}.", ada=True) for i in self.ex_layers]
        self.has_act_in = 0 in self.ex_layers
        self.has_act_out = cfg.depth - 1 in self.ex_layers
        if self.has_act_in:
            self.act_in_w = self._lin(self._pad(w["action_in_proj.weight"], 0), ttnn.bfloat16)
            self.act_in_b = self._vec(self._pad(w["action_in_proj.bias"]))
        if self.has_act_out:
            self.act_out_w = self._lin(self._pad(w["action_out_proj.weight"]), ttnn.bfloat16)
            self.act_out_b = self._vec(w["action_out_proj.bias"])
        if self.ex:
            self._init_modulations(w)

    # ------------------------------------------------------------ weight upload
    def _lin(self, wt, dtype=None, shard_dim=None, mem=None):
        """torch [out, in] -> device [in, out]; shard_dim -1 = column parallel, -2 = row parallel"""
        mapper = ttnn.ShardTensorToMesh(self.device, dim=shard_dim) if shard_dim is not None and self.tp > 1 else None
        return ttnn.from_torch(
            wt.T.contiguous(),
            dtype or self.w_dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            mesh_mapper=mapper,
            memory_config=mem,
        )

    def _vec(self, v):
        return ttnn.from_torch(v.view(1, 1, -1), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _pad(self, t, dim=-1):
        """zero-pad an expert-width dim to self.ex_w"""
        n = self.ex_w - t.shape[dim]
        if n == 0:
            return t
        shape = list(t.shape)
        shape[dim] = n
        return torch.cat([t, torch.zeros(shape, dtype=t.dtype)], dim)

    def _layer(self, w, p, ada):
        a = p + "self_attn."
        tp = 1 if (ada or self.sp) else self.tp  # backbone tensor parallel unless sequence parallel; expert replicated
        col, row = (-1, -2) if tp > 1 else (None, None)
        # fused QKV laid out per chip: [q heads of chip c | k head(s) of chip c | v head(s) of chip c];
        # with more chips than KV heads, chips 2j and 2j+1 both compute KV head j
        q = w[a + "q_proj.weight"].chunk(tp, 0)
        k, v = (w[a + n + "_proj.weight"].chunk(min(tp, self.cfg.num_kv_heads), 0) for n in ("k", "v"))
        rep = max(1, tp // self.cfg.num_kv_heads)
        qkv = torch.cat([torch.cat([q[c], k[c // rep], v[c // rep]], 0) for c in range(tp)], 0)
        # expert: [out, in] weights reading the residual stream get zero input columns, writers zero output rows
        pin, pout = (self._pad, lambda t: self._pad(t, 0)) if ada else (lambda t: t, lambda t: t)
        # PI07_L1_EXW (comma list of qkv,o,down): with expert_l1_mlp, also keep these in L1 (4-5 layers per denoise chip)
        # qkv in L1: 18 -> 12 us per layer; qkv + o + down do not fit next to the L1 K/V on the 5-layer chips
        # the fused up|gate kernel's per-core weight shards take that L1, so its default keeps qkv in DRAM
        dflt = "none" if self.fused_ugg else "qkv"
        l1w = os.environ.get("PI07_L1_EXW", dflt).split(",") if ada and self.expert_l1_mlp else []
        exw = lambda n: ttnn.L1_MEMORY_CONFIG if n in l1w else None  # noqa: E731
        L = {
            "tp": tp,
            "qkv": self._lin(pin(qkv), shard_dim=col, mem=exw("qkv")),
            "o": self._lin(pout(w[a + "o_proj.weight"]), shard_dim=row, mem=exw("o")),
            "q_norm": self._vec(1 + w[a + "q_norm.weight"]),
            "k_norm": self._vec(1 + w[a + "k_norm.weight"]),
            "gate": None if ada or self.fused_pmlp else self._lin(w[p + "mlp.gate_proj.weight"], shard_dim=col),
            "up": None if ada or self.fused_pmlp else self._lin(w[p + "mlp.up_proj.weight"], shard_dim=col),
            "upgate": None,  # expert: set below
            "down": None,  # set below
        }
        if not ada and self.fused_pmlp:  # pairs of (gate, up) weight columns, contiguous per pair in DRAM
            wg, wu = w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]
            L["gate_up_sh"] = shard_gate_up(
                wg.T.contiguous(), wu.T.contiguous(), self.device, dtype=_PMLP_W.get("gate_up", self.w_dtype)
            )
            L["gate_up_n"] = wg.shape[0]
        if not ada and self.fused_spdown:  # each core's (2 columns, k third) weight block contiguous in one bank
            L["down_spd"] = shard_sp_down(
                w[p + "mlp.down_proj.weight"].T.contiguous(), self.device, dtype=_PMLP_W.get("down", self.w_dtype)
            )
        elif ada and self.fused_down:
            L["down_sd"] = shard_down(
                pout(w[p + "mlp.down_proj.weight"]).T.contiguous(), self.device, dtype=self.w_dtype
            )
        else:
            L["down"] = self._lin(pout(w[p + "mlp.down_proj.weight"]), shard_dim=row, mem=exw("down"))
        if ada and self.fused_qkv:  # layer 0 of the chip keeps L["qkv"]: no fused_down runs before it
            wq = pin(qkv).T.contiguous()
            if self.fused_mmqk:  # each core then owns the RoPE partner tiles (j, j + 4) of one head
                wq = fused_mm64.head_pair_perm(wq, self.cfg.head_dim)
            L["qkv_sd"] = fused_mm64.shard_cols(wq, self.device, dtype=self.w_dtype)
        if ada:  # expert: one [up | gate] matmul feeding geglu (= up * gelu(gate)), fused into one kernel if in L1
            ug = pin(torch.cat([w[p + "mlp.up_proj.weight"], w[p + "mlp.gate_proj.weight"]], 0))
            if self.fused_ugg and self.l1_per_pass:
                L["upgate_home"], L["upgate_mc"] = shard_upgate(
                    ug.T.contiguous(), self.device, dtype=self.w_dtype, home=True
                )
                L["upgate_sh"] = None  # load_l1_weights
            elif self.fused_ugg:
                L["upgate_sh"] = shard_upgate(ug.T.contiguous(), self.device, dtype=self.w_dtype)
            else:
                L["upgate"] = self._lin(ug, mem=ttnn.L1_MEMORY_CONFIG if self.expert_l1_mlp else None)
        if not ada:  # the expert's post norms carry its adaRMS gate, so they live in self.mods
            L["post_attn"] = self._vec(1 + w[p + "post_attention_layernorm.weight"])
            L["post_ffw"] = self._vec(1 + w[p + "post_feedforward_layernorm.weight"])
            L["in_norm"] = self._vec(1 + w[p + "input_layernorm.weight"])
            L["pre_ffw"] = self._vec(1 + w[p + "pre_feedforward_layernorm.weight"])
        return L

    def _init_vision(self, w):
        cfg = self.cfg
        self.tower = siglip_tower(cfg, w, self.device)
        if self.history > 1:
            self._init_mem()
        # 2x2 average pool of the 32x32 patch grid as one block-diagonal matmul over all cameras
        side = cfg.image_size // cfg.patch_size
        out_side = int(cfg.tokens_per_image**0.5)
        k = side // out_side
        pool = torch.zeros(cfg.tokens_per_image, side * side)
        for r in range(side):
            for c in range(side):
                pool[(r // k) * out_side + c // k, r * side + c] = 1.0 / (k * k)
        pool = torch.block_diag(*[pool] * (1 if self.tp > 1 else self.num_images))
        self.pool = ttnn.from_torch(pool[None, None], ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        self.soft_norm = self._vec(1 + w["proj.mm_soft_emb_norm.weight"])
        self.mm_proj = ttnn.from_torch(
            w["proj.mm_input_projection_weight"], ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device
        )

    def _init_mem(self):
        from models.experimental.pi0_7.full_variant.torch_pi07_full import Pi07FullConfig
        from models.experimental.pi0_7.tt.mem_vision import TtMemVision

        m, pairs = self.device, []
        for c in range(self.num_cams if not self.mem_quad else 0):  # chip 2c (older half) -> chip 2c + 1, 2 links
            conns = [
                ttnn.SocketConnection(
                    ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 2 * c), ttnn.CoreCoord(k, 9)),
                    ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 2 * c + 1), ttnn.CoreCoord(k, 9)),
                )
                for k in range(2)
            ]
            # direct-write sockets use the FIFO only for the handshake, but send_direct_async caps its fabric packets
            # at the FIFO size: 4352 B = 4 bf8 tiles per packet (2 KB: one 1088 B tile, the K/V sends 7.0 -> 2.5 ms).
            # Every socket's FIFO takes L1 at the same address on all 8 chips; 4 x 16 KB pushed the prefix kernels'
            # circular buffers into L1 tensors
            mem = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, int(os.environ.get("PI07_MEM_FIFO", "4352")))
            pairs.append(ttnn.create_socket_pair(m, m, ttnn.SocketConfig(conns, mem)))
        self.mem_cfg = Pi07FullConfig(image_size=self.cfg.image_size, patch_size=self.cfg.patch_size)
        self.mem = None if self.mem_quad else TtMemVision(self.tower, self.mem_cfg, self.history, m, pairs=pairs)
        if self.num_subgoals:  # the cached subgoal tokens the prefix reads (encode_subgoals writes them)
            n = self.num_subgoals * self.cfg.tokens_per_image
            self.sg_img = ttnn.from_torch(
                torch.zeros(1, 1, n, self.cfg.width), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m
            )

    def _mod_host(self, w, d=0):
        """adaRMS (1+scale, shift, gate) per step and layer as host tensors: [1, E] rows, or with RTC [64, E] (rows < d
        at the clean time t = 0, the rest at the step's time). -> (per step: [per layer {norm: (sc, sh, g)}],
        per step: (sc, sh) of the final norm)"""
        cfg, F = self.cfg, torch.nn.functional
        t0 = self.ref.time_cond(torch.tensor([0.0]))
        mods, finals = [], []
        for s in range(cfg.num_steps):
            cond = self.ref.time_cond(torch.tensor([1.0 - s / cfg.num_steps]))
            if self.rtc:
                cond = torch.cat([t0.expand(d, -1), cond.expand(SUFFIX_ROWS - d, -1)])
            per_layer = []
            for i in self.ex_layers:
                p = f"expert.layers.{i}."
                m = {}
                # the gate multiplies the plain post norm's output, so fold it into that norm's weight:
                # x + g * (norm(a) * w) == x + norm(a) * (w * g)
                for n, post in (
                    ("input_layernorm", "post_attention_layernorm"),
                    ("pre_feedforward_layernorm", "post_feedforward_layernorm"),
                ):
                    sc, sh, g = F.linear(cond, w[p + n + ".dense.weight"], w[p + n + ".dense.bias"]).chunk(3, -1)
                    f, pad = self.ex_f, self._pad
                    m[n] = (pad((1 + sc) * f), pad(sh), pad((1 + w[p + post + ".weight"]) * g * f))
                per_layer.append(m)
            mods.append(per_layer)
            sc, sh = F.linear(cond, w["expert.norm.dense.weight"], w["expert.norm.dense.bias"]).chunk(2, -1)
            finals.append((self._pad((1 + sc) * self.ex_f), self._pad(sh)))
        return mods, finals

    def _mod_dev(self, t):
        if not self.rtc:
            return self._vec(t)
        return ttnn.from_torch(t[None, None], ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _init_modulations(self, w):
        """adaRMS modulations on device: constants, since the time schedule is fixed (with RTC: until set_rtc_delay)."""
        mods, finals = self._mod_host(w)
        self.mods = [[{n: tuple(map(self._mod_dev, v)) for n, v in m.items()} for m in per] for per in mods]
        self.final_mods = [tuple(map(self._mod_dev, v)) for v in finals]

    def set_rtc_delay(self, d):
        """RTC: the first d action rows are the committed actions (clean time). Rewrites the per-row modulations in
        place (the traces read the same buffers); only needed when d changes."""
        cfg = self.cfg
        assert self.rtc and 0 <= d <= 12 and d < cfg.action_horizon, d
        if d == self.rtc_delay:
            return
        mods, finals = self._mod_host(self.ref.w, d)
        up = lambda t, dev_t: ttnn.copy_host_to_device_tensor(  # noqa: E731
            ttnn.from_torch(t[None, None], ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), dev_t
        )
        for per, per_d in zip(mods, self.mods):
            for m, m_d in zip(per, per_d):
                for n in m:
                    for t, dt in zip(m[n], m_d[n]):
                        up(t, dt)
        for v, v_d in zip(finals, self.final_mods):
            for t, dt in zip(v, v_d):
                up(t, dt)
        self.rtc_delay = d

    # ------------------------------------------------------------ host input prep
    def host_inputs(self, images, tokens, token_mask, state, noise):
        """Torch tensors for every model input. Masks (additive, (local, global) pairs: the prefix is longer than
        Gemma3's 1024 sliding window, so local layers see less) and RoPE tables depend on the prompt padding."""
        cfg = self.cfg
        n_tok = self.text_len + (self.cfg_rows - self.num_states if self.cfg_rows else 0)
        assert tokens.shape == (1, n_tok) and token_mask.shape == (1, n_tok), (tokens.shape, n_tok)
        B = 1
        att, pre_pos, passes = self._layout(token_mask[0].bool())
        att, pre_pos = att[None], pre_pos[None]
        pre_masks = (att & window_mask(pre_pos, pre_pos, cfg.sliding_window), att)
        H = cfg.action_horizon
        S = SUFFIX_ROWS

        def suffix(m):  # pad rows/keys to 64: pad action rows copy row 0's visibility; pad action keys are hidden
            full = torch.zeros(B, S, self.prefix_len + S, dtype=torch.bool)
            full[:, :H, : self.prefix_len + H] = m
            full[:, H:] = full[:, :1]
            return full.repeat(1, cfg.num_heads // cfg.num_kv_heads, 1)  # rows per stacked head

        def additive(m):
            return torch.where(m, 0.0, NEG)[:, None].to(torch.bfloat16)

        def ropes(pos):
            return [
                rope_cos_sin(pos, cfg.head_dim, base, scale)
                for base, scale in ((cfg.rope_local_base, 1.0), (cfg.rope_global_base, cfg.rope_global_scale))
            ]

        x0 = torch.zeros(B, 1, S, cfg.action_dim)
        x0[:, 0, :H] = noise
        out = {
            "pixels": images[0].float(),
            "tokens": tokens,
            "state": self.state_host(state),
            "noise": x0,
            "prefix_mask": [additive(m) for m in pre_masks],
            "prefix_rope": ropes(pre_pos),
        }
        for sfx, (ok, n) in zip(("", "_u"), passes):  # expert passes: cond, then uncond (CFG)
            # action rows see the prefix rows of their prompt and every action row
            sa = torch.cat([ok[None, None].expand(B, H, -1), torch.ones(B, H, H, dtype=torch.bool)], 2)
            sp = n + torch.arange(H)[None]
            sfx_masks = (sa & window_mask(sp, torch.cat([pre_pos, sp], 1), cfg.sliding_window), sa)
            sp = torch.cat([sp, sp[:, -1:] + 1 + torch.arange(S - H)[None]], 1)
            out["suffix_mask" + sfx] = [additive(suffix(m)) for m in sfx_masks]
            out["suffix_rope" + sfx] = ropes(sp)
            out["suffix_rope_fused" + sfx] = [(c, signed_sin(s)) for c, s in ropes(sp)]  # fused q/k norm + RoPE
        return out

    def state_host(self, state):
        """[1, state_dim] or [1, num_states, state_dim] (oldest first) -> [1, 1, num_states, state_dim]"""
        st = state.float().reshape(1, 1, -1, self.cfg.state_dim)
        assert st.shape[2] == self.num_states, (st.shape, self.num_states)
        return st

    def _layout(self, tm):
        """Prefix [cameras | subgoals | text | states | uncond tail (CFG)] for the text mask tm (cond text, then the
        uncond tail tokens). -> attention [P, P] bool, positions [P], and per expert pass (cond, uncond with CFG) the
        prefix rows its action rows see [P] and the number of them (the first action position).
        Cond rows follow make_att_2d (cameras one bidirectional block; subgoals a second one that sees the cameras;
        text and states causal). The uncond tail (its control-mode tokens, then the states again) sees the shared rows
        (cameras, subgoals, the first cfg_head text tokens) and itself causally, at the positions it has in the
        uncond prompt."""
        cfg, T = self.cfg, self.cfg.tokens_per_image
        Ni, Lt, Kh, U, P = self.num_cams * T, self.text_len, self.num_states, self.cfg_rows, self.prefix_len
        bool_ = lambda v, n: torch.ones(n, dtype=torch.bool) if v is None else torch.as_tensor(v, dtype=torch.bool)
        gv = bool_(self.subgoal_valid, self.num_subgoals).repeat_interleave(T)
        sv = bool_(self.state_valid, Kh)
        sg_ar = torch.zeros(gv.shape[0], dtype=torch.bool)
        if gv.shape[0]:
            sg_ar[0] = True
        pad = torch.cat([torch.ones(Ni, dtype=torch.bool), gv, tm[:Lt], sv])
        ar = torch.cat([torch.zeros(Ni, dtype=torch.bool), sg_ar, torch.ones(Lt + Kh, dtype=torch.bool)])
        Pc = pad.shape[0]
        att = torch.eye(P, dtype=torch.bool)  # padding rows see only themselves (finite softmax)
        att[:Pc, :Pc] = make_att_2d(pad[None], ar[None])[0]
        pos = torch.zeros(P, dtype=torch.long)
        pos[:Pc] = torch.cumsum(pad.long(), 0) - 1
        ok_c = torch.zeros(P, dtype=torch.bool)
        ok_c[:Pc] = pad
        passes = [(ok_c, int(pad.sum()))]
        if U:
            assert self.cfg_head is not None, "set cfg_head (shared text tokens) before host_inputs"
            sh = Ni + gv.shape[0] + self.cfg_head
            pu = torch.cat([tm[Lt:], sv])
            assert pu.shape[0] == U, (pu.shape, U)
            att[Pc:, :sh] = pu[:, None] & pad[None, :sh]
            att[Pc:, Pc:] |= torch.ones(U, U, dtype=torch.bool).tril() & pu[:, None] & pu[None]
            ns = int(pad[:sh].sum())
            pos[Pc:] = ns + torch.cumsum(pu.long(), 0) - 1
            ok_u = torch.zeros(P, dtype=torch.bool)
            ok_u[:sh] = pad[:sh]
            ok_u[Pc:] = pu
            passes.append((ok_u, ns + int(pu.sum())))
        return att, pos, passes

    @staticmethod
    def upload(t, dev, dtype=ttnn.bfloat16):
        """torch -> device (tile layout, bf16 by default), recursing through lists/tuples"""
        if isinstance(t, (list, tuple)):
            return type(t)(TtPi07.upload(x, dev, dtype) for x in t)
        return ttnn.from_torch(t, dtype, layout=ttnn.TILE_LAYOUT, device=dev)

    def input_dtype(self, key):
        """The fused expert attention reads the additive suffix masks (cond, and uncond with CFG: suffix_mask_u) as bf4
        (0 and -1e9 survive block floats)."""
        return ttnn.bfloat4_b if key in ("suffix_mask", "suffix_mask_u") and self.fused_attn else ttnn.bfloat16

    def _shard_rows(self, t, dtype=ttnn.bfloat16):
        """[1, 1, tp*sp_rows, n] host tensor -> chip c holds rows [c*sp_rows, (c+1)*sp_rows) (tile layout)."""
        return ttnn.from_torch(
            t,
            dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            mesh_mapper=ttnn.ShardTensorToMesh(self.device, dim=2),
        )

    def _sp_inputs(self, h):
        """Sequence-parallel prefix masks / RoPE: pad to tp*sp_rows query rows (pad rows see what row 0 sees; keys stay
        at prefix_len because the gathered K/V are trimmed before attention), then give each chip its query rows."""
        P, S = self.tp * self.sp_rows, self.prefix_len
        out = {}
        masks, fa = [], []
        for m in h["prefix_mask"]:  # [1,1,S,S] additive
            full = torch.empty((1, 1, P, S), dtype=m.dtype)
            full[:, :, :S] = m
            full[:, :, S:] = m[:, :, :1]
            masks.append(self._shard_rows(full))
            if self.fused_pattn:  # keys over the whole gather (P), padding keys hidden; bf4 (0 / NEG survive)
                fa.append(self._shard_rows(torch.nn.functional.pad(full, (0, P - S), value=NEG), ttnn.bfloat4_b))
        out["prefix_mask"] = masks
        if self.fused_pattn:
            out["prefix_mask_fa"] = fa
        ropes = []
        for cos, sin in h["prefix_rope"]:  # [1,1,S,d]
            pad = lambda t: torch.cat([t, t[:, :, -1:].expand(-1, -1, P - S, -1)], 2)
            ropes.append([self._shard_rows(pad(cos)), self._shard_rows(pad(sin))])
        out["prefix_rope"] = ropes
        if self.fused_qk:  # signed-sin tables for the fused q/k norm + RoPE kernel
            out["prefix_rope_fused"] = [
                [r[0], self._shard_rows(signed_sin(pad(sin)))] for r, (_, sin) in zip(ropes, h["prefix_rope"])
            ]
        return out

    def prepare_inputs(self, images, tokens, token_mask, state, noise):
        """Host tensors -> dict of device tensors."""
        h = self.host_inputs(images, tokens, token_mask, state, noise)
        dev = self.device
        sp_keys = ("prefix_mask", "prefix_rope") if self.sp else ()
        out = {
            k: self.upload(v, dev, self.input_dtype(k)) for k, v in h.items() if k not in ("pixels", "tokens", *sp_keys)
        }
        if self.sp:
            out.update(self._sp_inputs(h))
        if self.history > 1:
            nc = self.num_cams * self.history
            out["pixels"] = self._pixels(self.mem_frames(h["pixels"][:nc]))
            if self.num_subgoals:
                out["sg_pixels"] = self._pixels(h["pixels"][nc:], pad=True)
        else:
            out["pixels"] = self._pixels(h["pixels"])
        out["tokens"] = ttnn.from_torch(
            h["tokens"].to(torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
        )
        return out

    def set_mem_layout(self, layout, sel):
        """mem_quad: this mesh's part of the MEM layout (mem_vision.MemLayout); sel: indices into the cameras' frames
        (camera-major, K per camera) of the frames this mesh's chips encode, in device order."""
        from models.experimental.pi0_7.tt.mem_vision import TtMemVision

        self.mem = TtMemVision(self.tower, self.mem_cfg, self.history, self.device, layout=layout)
        self.mem_sel = list(sel)

    def mem_frames(self, px):
        """the cameras' history frames ([num_cams * K, ...], camera-major) -> the ones this mesh encodes"""
        return px if self.mem_sel is None else px[self.mem_sel]

    def load_l1_weights(self):
        """l1_per_pass: the expert's up|gate shards into L1 (one DRAM read, ~45 MB on a 5-layer chip)"""
        for L in self.ex:
            if "upgate_home" in L:
                L["upgate_sh"] = ttnn.to_memory_config(L["upgate_home"], L["upgate_mc"])

    def free_l1_weights(self):
        for L in self.ex:
            if L.get("upgate_home") is not None and L["upgate_sh"] is not None:
                ttnn.deallocate(L["upgate_sh"])
                L["upgate_sh"] = None

    def _pixels(self, px, host=False, pad=None):
        """Images -> patches unfolded on the host ([N, 1024, 608]); the tower then skips its device permutes.
        host=True: a row-major host tensor only (host tilizing is ~18 ms for 8 cameras; tilize it on the device)."""
        pe = self.tower.patch_embed
        px = pe.host_patches(px, self.cfg.patch_size, pe.in_features_padded)
        kw = {"layout": ttnn.ROW_MAJOR_LAYOUT} if host else {"layout": ttnn.TILE_LAYOUT, "device": self.device}
        if host:
            px = px.bfloat16()
        if self.tp == 1:
            return ttnn.from_torch(px, ttnn.bfloat16, **kw)
        if pad if pad is not None else self.history == 1:  # pad cameras to one per chip
            px = torch.cat([px, px[:1].expand(self.tp - px.shape[0], -1, -1)])
        return ttnn.from_torch(px, ttnn.bfloat16, mesh_mapper=ttnn.ShardTensorToMesh(self.device, dim=0), **kw)

    def to_host(self, t):
        """First chip's copy as a float torch tensor (all outputs are replicated)."""
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

    # ------------------------------------------------------------ device forward
    def _all_reduce(self, x):
        x = ttnn.reduce_scatter(x, 3, **_ccl_kwargs("rs"))
        return ttnn.all_gather(x, 3, **_ccl_kwargs("ag"))

    # The expert's 64-row activations live in L1 and its matmuls use tuned 1D configs (see post_mortem.md);
    # 64 rows identifies the suffix, every other activation is either 832 rows (prefix) or a single tile.
    def _mc(self, x):
        if x.shape[-2] == SUFFIX_ROWS or (self.sp and self.sp_l1 and x.shape[-2] == self.sp_rows):
            return ttnn.L1_MEMORY_CONFIG  # sequence-parallel prefix: 160-row activations fit in L1 too
        return ttnn.DRAM_MEMORY_CONFIG

    def _pc64(self, k, n, max_cores=40, grid=None):
        """1D multicast config for [64, k] x [k, n]: wide in0 blocks, ~40 cores along N (sweep in post_mortem.md)."""
        key = (k, n, max_cores, grid)
        if key not in self._pc_cache:
            kt, nt = k // 32, n // 32
            pcn = next(d for d in range(1, nt + 1) if nt % d == 0 and nt // d <= max_cores)
            ibw = max(d for d in range(1, 17) if kt % d == 0)
            g = self.device.compute_with_storage_grid_size()
            self._pc_cache[key] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=grid or (g.x, g.y),
                in0_block_w=ibw,
                out_subblock_h=1,
                out_subblock_w=max(d for d in (1, 2, 4) if pcn % d == 0),
                per_core_M=SUFFIX_ROWS // 32,
                per_core_N=pcn,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=True,
            )
        return self._pc_cache[key]

    def _pc_pv(self, scores):
        """[kv_heads, 128, S] x [kv_heads, S, 256]: one core per 32 score rows with the whole head_dim (49 -> 20 us)"""
        key = ("pv", scores.shape[-1])
        if key not in self._pc_cache:
            kt = scores.shape[-1] // 32
            g = self.device.compute_with_storage_grid_size()
            self._pc_cache[key] = ttnn.MatmulMultiCoreReuseProgramConfig(
                compute_with_storage_grid_size=(g.x, g.y),
                in0_block_w=max(d for d in (1, 2, 4) if kt % d == 0),
                out_subblock_h=1,
                out_subblock_w=4,
                per_core_M=1,
                per_core_N=self.cfg.head_dim // 32,
            )
        return self._pc_cache[key]

    def _pc1d(self, m, k, n, pcn, ibw, act=None, grid=None):
        key = ("1d", m, k, n, pcn, ibw, act, grid)
        if key not in self._pc_cache:
            g = self.device.compute_with_storage_grid_size()
            self._pc_cache[key] = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=grid or (g.x, g.y),
                in0_block_w=ibw,
                out_subblock_h=1,
                out_subblock_w=max(d for d in (1, 2, 4) if pcn % d == 0),
                per_core_M=m // 32,
                per_core_N=pcn,
                fuse_batch=True,
                fused_activation=ttnn.UnaryWithParam(act) if act is not None else None,
                mcast_in0=True,
            )
        return self._pc_cache[key]

    def _linear(self, x, w, b=None, act=None, ck=None, ex_mm=False):
        """act: a ttnn.UnaryOpType fused into the matmul (only on the sequence-parallel prefix shapes)."""
        pc = None
        kn = (w.shape[-2], w.shape[-1])
        mc = self._mc(x)
        if ex_mm and b is None and self.ex_shard and w.shape[-1] == self.ex_w:
            pc, mc = self._pc64(w.shape[-2], w.shape[-1], 40, grid=(8, 5)), self.ex_ws  # o / down: sharded stream
        elif ex_mm and b is None:  # weights read from L1 like more cores (48 vs 40)
            l1 = w.memory_config().buffer_type == ttnn.BufferType.L1
            pc = self._pc64(w.shape[-2], w.shape[-1], 48 if l1 else 40)
        elif self.sp_resnorm and x.shape[-2] == self.sp_rows and b is None and kn in ((2048, 2560), (10240, 2560)):
            # o / down into the width-sharded residual stream: 80 cores (10 x 8), one output column each (o 25.0 ->
            # 22.8 us, down 99.1 -> 93.7 us vs 80 / 40 cores interleaved + the layout conversion; identical output)
            pc, mc = self._pc1d(self.sp_rows, *kn, 1, 16, grid=(10, 8)), self._sp_ws()[0]
        elif self.sp and x.shape[-2] == self.sp_rows and b is None and kn in _SP_MM:
            pc, act = self._pc1d(self.sp_rows, *kn, *_SP_MM[kn], act=act), None
        y = ttnn.linear(
            x,
            w,
            bias=b,
            program_config=pc,
            compute_kernel_config=ck or (self.ex_mm_cfg if ex_mm else self.mm_cfg),
            dtype=ttnn.bfloat16,
            memory_config=mc,
        )
        if act is not None:  # not fused: only GELU_TANH is used
            y = ttnn.gelu(y, variant=ttnn.GeluVariant.Tanh, memory_config=self._mc(x))
        return y

    def _norm(self, x, weight, bias=None):
        if self.sp and bias is None and x.shape[-2] == self.sp_rows and x.shape[-1] == self.cfg.width:
            return self._norm_sharded(x, weight)
        return ttnn.rms_norm(
            x,
            weight=weight,
            bias=bias,
            epsilon=self.cfg.eps,
            compute_kernel_config=self.norm_ex_cfg if x.shape[-2] == SUFFIX_ROWS else self.norm_cfg,
            memory_config=self._mc(x),
        )

    def _ex_norm(self, x, weight, bias=None, sharded_out=False, dtype=None):
        """Expert RMSNorm on the width-sharded stream; interleaved L1 output (for the next matmul, in dtype if given)
        unless sharded_out."""
        if not self.ex_shard:
            return self._norm(x, weight, bias)
        y = ttnn.rms_norm(
            x,
            weight=weight,
            bias=bias,
            epsilon=self.ex_eps,
            compute_kernel_config=self.norm_ex_cfg,
            program_config=self.ex_lnpc,
            memory_config=self.ex_ws,
        )
        return y if sharded_out else ttnn.to_memory_config(y, ttnn.L1_MEMORY_CONFIG, dtype=dtype)

    def _norm_sharded(self, x, weight):
        """Sequence-parallel prefix: interleaved RMSNorm on 160 rows uses one core per tile row (5 cores, 32 us);
        block-sharded over an 8x5 grid it is 7.5 us, 14.7 us with both layout conversions (same output)."""
        if "norm" not in self._pc_cache:
            mt, wt = self.sp_rows // 32, self.cfg.width // 32
            gx = max(d for d in range(1, 9) if wt % d == 0)
            mem = ttnn.create_sharded_memory_config(
                (1, 1, self.sp_rows, self.cfg.width),
                core_grid=ttnn.CoreGrid(y=mt, x=gx),
                strategy=ttnn.ShardStrategy.BLOCK,
            )
            bw = wt // gx
            pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=(gx, mt),
                subblock_w=max(d for d in (1, 2, 4) if bw % d == 0),
                block_h=1,
                block_w=bw,
                inplace=False,
            )
            self._pc_cache["norm"] = (mem, pc)
        mem, pc = self._pc_cache["norm"]
        y = ttnn.rms_norm(
            ttnn.to_memory_config(x, mem),
            weight=weight,
            epsilon=self.cfg.eps,
            compute_kernel_config=self.norm_cfg,
            program_config=pc,
            memory_config=mem,
        )
        return ttnn.to_memory_config(y, self._mc(x))

    def _project(self, feats):
        n, p, c = feats.shape
        feats = ttnn.reshape(feats, (1, 1, n * p, c))
        pooled = ttnn.matmul(self.pool, feats, compute_kernel_config=self.norm_cfg)
        return ttnn.matmul(self._norm(pooled, self.soft_norm), self.mm_proj, compute_kernel_config=self.mm_cfg)

    def encode_subgoals(self, sg_pixels):
        """MEM layout: the subgoal views (one per chip, padded) through the plain tower, into the cached tokens the
        prefix reads. Run when the subgoals change (eagerly, outside the prefix trace)."""
        cfg = self.cfg
        img = ttnn.all_gather(self._project(self.tower.forward(sg_pixels)), 2, **_ccl_kwargs())
        img = ttnn.slice(img, (0, 0, 0, 0), (1, 1, self.num_subgoals * cfg.tokens_per_image, cfg.width))
        ttnn.copy(img, self.sg_img)

    def _embed_mem(self, pixels):
        """MEM: camera c's features come out of chip 2c + 1 (the newer half of its frames)."""
        cfg, T = self.cfg, self.cfg.tokens_per_image
        img = ttnn.all_gather(self._project(self.mem.forward(pixels)), 2, **_ccl_kwargs())  # [1, 1, tp * T, W]
        img = ttnn.reshape(img, (1, self.num_cams, 2 * T, cfg.width))
        img = ttnn.slice(img, (0, 0, T, 0), (1, self.num_cams, 2 * T, cfg.width))
        img = ttnn.reshape(img, (1, 1, self.num_cams * T, cfg.width))
        if self.num_subgoals:
            img = ttnn.concat([img, self.sg_img], dim=2)
        return img

    def embed_images(self, pixels):
        cfg = self.cfg
        if self.history > 1:
            return self._embed_mem(pixels)
        n = pixels.shape[0]
        if n > 3:  # the SigLIP tower's circular buffers clash with L1 at batch 4: run it in batches of 2
            parts = [
                self.tower.forward(ttnn.slice(pixels, (i, 0, 0), (i + 2, *list(pixels.shape)[1:])))
                for i in range(0, n, 2)
            ]
            feats = ttnn.concat(parts, dim=0)
        else:
            feats = self.tower.forward(pixels)  # [N, 1024, 1152]
        n, p, c = feats.shape
        feats = ttnn.reshape(feats, (1, 1, n * p, c))
        pooled = ttnn.matmul(self.pool, feats, compute_kernel_config=self.norm_cfg)
        img = ttnn.matmul(self._norm(pooled, self.soft_norm), self.mm_proj, compute_kernel_config=self.mm_cfg)
        if self.tp > 1:  # one camera per chip -> all cameras on every chip, drop the padding cameras
            img = ttnn.all_gather(img, 2, **_ccl_kwargs())
            img = ttnn.slice(img, (0, 0, 0, 0), (1, 1, self.num_images * cfg.tokens_per_image, cfg.width))
        return img

    def embed_prefix(self, inp):
        cfg = self.cfg
        img = self.embed_images(inp["pixels"])  # [1,1,256*cams,2560]
        txt = ttnn.embedding(inp["tokens"], self.embed, layout=ttnn.ROW_MAJOR_LAYOUT)  # [1,T,2560]
        txt = ttnn.multiply(txt, math.sqrt(cfg.width))
        st = self._linear(inp["state"], self.state_w, self.state_b)  # [1,1,num_states,2560]
        n_tok = inp["tokens"].shape[-1]
        txt = ttnn.reshape(txt, (1, 1, n_tok, cfg.width))
        st = ttnn.to_layout(st, ttnn.ROW_MAJOR_LAYOUT)
        if n_tok == self.text_len:
            parts = [txt, st]
        else:  # CFG: [cond text | states | uncond tail tokens | states]
            Lt, W = self.text_len, cfg.width
            parts = [
                ttnn.slice(txt, (0, 0, 0, 0), (1, 1, Lt, W)),
                st,
                ttnn.slice(txt, (0, 0, Lt, 0), (1, 1, n_tok, W)),
                st,
            ]
        tail = ttnn.to_layout(ttnn.concat(parts, dim=2), ttnn.TILE_LAYOUT)
        x = ttnn.concat([img, tail], dim=2)
        if self.sp:  # this chip's rows (exact: one-hot rows, fp32 accumulation)
            x = ttnn.matmul(self.sel, x, compute_kernel_config=self.norm_cfg, memory_config=self._mc(self.sel))
        return x

    def _attention(self, x, L, rope, mask, kv_prefix=None, kv_only=False, qkv_prefetched=False):
        cfg = self.cfg
        is_ex = kv_prefix is not None
        mmqk = qkv_prefetched and is_ex and self.fused_mmqk
        if mmqk:
            qkv = None
        elif qkv_prefetched:
            qkv = fused_mm64.fused_mm64(x, L["qkv_sd"])
        else:
            qkv = self._linear(x, L["qkv"], ex_mm=is_ex)
        mc = self._mc(x)
        if is_ex and self.fused_qk:  # one kernel: head split + q/k norm + RoPE, K/V suffix rows written in place
            fill = kv_prefix[0].shape[2] == self.prefix_len + x.shape[-2]
            # not fill: the suffix K/V are concatenated to the prefix's, so they take its dtype
            out = dict(k_out=kv_prefix[0], v_out=kv_prefix[1], row_off=self.prefix_len) if fill else {}
            out = out or dict(kv_dtype=kv_prefix[0].dtype)
            q, k, v = (partial(fused_mm64.fused_mm64_qk, x, L["qkv_sd"]) if mmqk else partial(fused_qk_norm_rope, qkv))(
                L["q_norm"],
                L["k_norm"],
                *rope,
                n_q=cfg.num_heads,
                n_kv=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                eps=cfg.eps,
                **out,
            )
            kv = (k, v)
            if not fill:
                k = ttnn.concat([kv_prefix[0], k], dim=2, memory_config=mc)
                v = ttnn.concat([kv_prefix[1], v], dim=2, memory_config=mc)
        elif self.sp and self.fused_qk:  # sequence-parallel prefix: same kernel on 160 rows (16 heads x 5 tile rows)
            q, k, v = fused_qk_norm_rope(
                qkv,
                L["q_norm"],
                L["k_norm"],
                *rope,
                n_q=cfg.num_heads,
                n_kv=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                eps=cfg.eps,
                kv_dtype=self.prefix_kv_dtype,
                kv_merged=self.kv_merged,
            )
            kt = -(-self.prefix_len // (12 * 32)) * 12  # attended key tiles: 12 chunks over the real keys (36 of 40)
            fused = self.fused_pattn and self.tp * self.sp_rows >= kt * 32 and q.shape[2] in (5 * 32, 8 * 32)
            # the fused attention writes the trimmed K / V itself (kv_out): no slices (2 x 10 us per layer)
            kvout = fused and self.kv_merged and not kv_only and os.environ.get("PI07_ATTN_KVOUT", "1") == "1"
            if self.kv_merged:  # k is v: one [1, 2 * n_kv, 160, Dh] tensor, gathered in one op
                kv, kg = self._gather_kv_merged(k, trim=not kvout)
                vg = kg
            else:
                kv, (kg, vg) = self._gather_kv(k, v, untrimmed=True)
            if kv_only:
                return None, kv
            if kvout:
                spec = ttnn.TensorSpec(
                    (1, cfg.num_kv_heads, self.prefix_len, cfg.head_dim),
                    kg.dtype,
                    ttnn.TILE_LAYOUT,
                    ttnn.TensorMemoryLayout.INTERLEAVED,
                    None,
                    ttnn.BufferType.DRAM,
                )
                kv = tuple(ttnn.allocate_tensor_on_device(spec, self.device) for _ in (0, 1))
            # 2 row blocks per kv head; at 256 rows (subgoals) 8 output tiles per combiner keep the combiners within C
            if fused:
                pf = None
                if self.pmlp_pf and "gate_up_sh" in L:
                    m_, k_ = q.shape[2], cfg.width
                    pf = prefetch_spec(
                        L["gate_up_sh"], self.device, m_, k_, L["gate_up_n"], self.pmlp_x_dtype, chunks=self.pmlp_pf
                    )
                a = fused_ex_attn(
                    q,
                    kg,
                    vg,
                    mask,
                    scale=cfg.query_pre_attn_scalar**-0.5,
                    C=12,
                    kt=kt,
                    split=2,
                    nj=4 if q.shape[2] == 5 * 32 else 8,
                    exp_approx=False,
                    out_dtype=self.sp_act_dtype,
                    v_head0=cfg.num_kv_heads if self.kv_merged else 0,
                    memory_config=mc,
                    prefetch=pf,
                    pf_split=0.4,
                    kv_out=kv if kvout else None,
                )
                if pf is not None:
                    self._pmlp_landed = (self.pmlp_pf, pf[1])
                return self._linear(a, L["o"]), kv
            k, v = kv
        else:
            q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                qkv,
                num_heads=cfg.num_heads // L["tp"],
                num_kv_heads=max(1, cfg.num_kv_heads // L["tp"]),
                transpose_k_heads=False,
                memory_config=mc,
            )
            q, k = self._norm(q, L["q_norm"]), self._norm(k, L["k_norm"])
            g = self.device.compute_with_storage_grid_size()
            if (q.shape[1] + k.shape[1]) * (q.shape[-2] // 32) <= g.x * g.y:  # one core per head tile row
                # q and k RoPE in one program (expert: 26.4 -> 15.3 us per layer, bit-identical)
                q, k = ttnn.experimental.rotary_embedding_fused_qk(q, k, *rope, memory_config=mc)
            else:
                q = ttnn.experimental.rotary_embedding(q, *rope)
                k = ttnn.experimental.rotary_embedding(k, *rope)
            if self.sp and kv_prefix is None:
                k, v = self._gather_kv(k, v)  # every chip's keys and values, in token order
            kv = (k, v)
            if kv_only:
                return None, kv
            if kv_prefix is not None and kv_prefix[0].shape[2] == self.prefix_len + k.shape[2]:
                # [prefix | suffix] K/V buffers (16-chip pipeline, PI07_KV_FILL): write this step's suffix rows in place
                # instead of concatenating the prefix K/V every step (2 x 3.8 vs 2 x 6.2 us per layer)
                for buf, t in zip(kv_prefix, (k, v)):
                    ttnn.fill_cache(buf, t, 0, update_idx=self.prefix_len)
                k, v = kv_prefix
            elif kv_prefix is not None:
                k = ttnn.concat([kv_prefix[0], k], dim=2, memory_config=mc)
                v = ttnn.concat([kv_prefix[1], v], dim=2, memory_config=mc)
        kc = next((c for c in (9, 12, 10) if k.shape[2] % (c * 32) == 0), None)  # key chunks of whole tiles
        if kv_prefix is not None and self.fused_attn and kc:
            # 9 chunks (72 cores, 4 key tiles each for 1152 keys) and 4 output tiles per combiner: 27.2 -> 21.1 us vs
            # 12 chunks / 2 tiles (traced micro-benchmark, same PCC); 12 chunks at 1920 keys (subgoals)
            a = fused_ex_attn(q, k, v, mask, scale=cfg.query_pre_attn_scalar**-0.5, C=kc, nj=4, memory_config=mc)
            return self._linear(a, L["o"], ex_mm=True), kv
        if kv_prefix is not None:
            # expert: 64 query rows can't spread SDPA over cores; stack each KV head's 2 query heads as 128 rows and
            # run QK^T -> fused scale+mask softmax -> PV as batched matmuls (80 vs 114 us, same PCC)
            rep_ = cfg.num_heads // cfg.num_kv_heads
            qs = ttnn.reshape(q, (1, cfg.num_kv_heads, rep_ * q.shape[-2], cfg.head_dim))
            sc = ttnn.matmul(qs, k, transpose_b=True, compute_kernel_config=self.ex_mm_cfg, memory_config=mc)
            # same math as attention_softmax_(head_size=...), 62 -> 57 us for the QK^T/softmax/PV block
            sc = ttnn.scale_mask_softmax_in_place(sc, cfg.query_pre_attn_scalar**-0.5, mask)
            a = ttnn.matmul(
                sc, v, program_config=self._pc_pv(sc), compute_kernel_config=self.ex_mm_cfg, memory_config=mc
            )
            a = ttnn.reshape(a, (1, cfg.num_heads, q.shape[-2], cfg.head_dim))
            o = self._linear(ttnn.experimental.nlp_concat_heads(a, memory_config=mc), L["o"], ex_mm=True)
            return o, kv
        sdpa = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.device.compute_with_storage_grid_size(),
            q_chunk_size=32 if self.sp else 64,
            k_chunk_size=64,
            exp_approx_mode=False,
        )
        a = ttnn.transformer.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=False,
            scale=cfg.query_pre_attn_scalar**-0.5,
            program_config=sdpa,
            compute_kernel_config=self.sdpa_cfg,
            memory_config=mc,
        )
        o = self._linear(ttnn.experimental.nlp_concat_heads(a, memory_config=mc), L["o"])
        return (self._all_reduce(o) if L["tp"] > 1 else o), kv

    def _gather_kv(self, k, v, untrimmed=False):
        """Sequence-parallel prefix: all-gather K and V over the sequence (bandwidth-bound: merging K and V into one
        op or sending bf8 didn't help, see post_mortem.md). untrimmed: also return the gathered K/V with the padding."""
        dram = ttnn.DRAM_MEMORY_CONFIG  # 34 layers of gathered K/V (~180 MB) live in DRAM
        gm = ttnn.L1_MEMORY_CONFIG if untrimmed and os.environ.get("PI07_KV_GATHER_L1", "1") == "1" else dram
        kv = tuple(ttnn.all_gather(t, 2, memory_config=gm, **_ccl_kwargs("kv")) for t in (k, v))
        # drop the padding keys (rows past prefix_len) before attention; the expert reads these K/V as they are
        end = lambda t: (1, t.shape[1], self.prefix_len, t.shape[3])  # noqa: E731
        trimmed = tuple(ttnn.slice(t, (0, 0, 0, 0), end(t), memory_config=dram) for t in kv)
        return (trimmed, kv) if untrimmed else trimmed

    def _gather_kv_merged(self, kv, trim=True):
        """_gather_kv(untrimmed=True) for K and V in one [1, 2 * n_kv, rows, Dh] tensor: one all-gather instead of two
        (113 vs 2 x 63 us on 1x8). Returns ((K, V) trimmed to the prefix in DRAM, the gathered [K | V] tensor);
        trim=False: (None, the gathered tensor)."""
        dram = ttnn.DRAM_MEMORY_CONFIG
        gm = ttnn.L1_MEMORY_CONFIG if os.environ.get("PI07_KV_GATHER_L1", "1") == "1" else dram
        g = ttnn.all_gather(kv, 2, memory_config=gm, **_ccl_kwargs("kv"))
        if not trim:
            return None, g
        n, d = self.cfg.num_kv_heads, self.cfg.head_dim
        trimmed = tuple(ttnn.slice(g, (0, h, 0, 0), (1, h + n, self.prefix_len, d), memory_config=dram) for h in (0, n))
        return trimmed, g

    def _geglu(self, x, mc):
        """up * gelu(gate) from the expert's [up | gate] matmul output"""
        if self.fused_geglu:  # one kernel with the expert's tanh GELU (23.8 -> 8.1 us in a traced micro-benchmark)
            return fused_geglu(x, memory_config=mc)
        return ttnn.geglu(x, memory_config=mc)

    def _mlp(self, x, L, qkv_next=None):
        mc = self._mc(x)
        if "down_sd" in L:  # the up|gate kernel also reads the down weights into the CB fused_down then uses
            hs = fused_upgate_geglu(
                x, L["upgate_sh"], sharded_out=True, out_dtype=ttnn.bfloat8_b, prefetch=L["down_sd"]
            )
            pf = dict(prefetch=qkv_next, prefetch_frac=self.qkv_pf_frac) if qkv_next is not None else {}
            return fused_down(hs, L["down_sd"], self.ex_ws, prefetched=True, **pf)
        if "upgate_sh" in L:
            return self._linear(fused_upgate_geglu(x, L["upgate_sh"], memory_config=mc), L["down"], ex_mm=True)
        if L["upgate"] is not None:
            return self._linear(self._geglu(self._linear(x, L["upgate"], ex_mm=True), mc), L["down"], ex_mm=True)
        if "gate_up_sh" in L:
            pf, self._pmlp_landed = self._pmlp_landed or (0, 0), None
            if pf[0]:  # the landing CB sits right after a CB the size of x's (fused_pmlp lists x's CB first)
                assert pf[1] == (x.shape[-2] // 32) * (x.shape[-1] // 32) * (2048 if x.dtype == ttnn.bfloat16 else 1088)
            h = fused_gate_up_geglu(
                x, L["gate_up_sh"], n_out=L["gate_up_n"], out_dtype=self.sp_act_dtype, pf_chunks=pf[0]
            )
            if "down_spd" in L:
                return fused_sp_down(h, L["down_spd"], self._sp_ws()[0])
            return self._linear(h, L["down"])
        g = self._linear(x, L["gate"], act=ttnn.UnaryOpType.GELU_TANH, ck=self.mlp_cfg)  # Gemma3: gelu_pytorch_tanh
        h = ttnn.multiply(g, self._linear(x, L["up"], ck=self.mlp_cfg), memory_config=mc, dtype=self.sp_act_dtype)
        d = self._linear(h, L["down"])
        return self._all_reduce(d) if L["tp"] > 1 else d

    def backbone_layer(self, x, i, inp, kv_only=False):
        L, rd = self.lm[i], self.resid_dtype
        rope = inp["prefix_rope_fused" if self.sp and self.fused_qk else "prefix_rope"][self.cfg.is_global(i)]
        g = self.cfg.is_global(i)
        mask = inp["prefix_mask_fa" if "prefix_mask_fa" in inp else "prefix_mask"][g]
        a, kv = self._attention(self._norm(x, L["in_norm"]), L, rope, mask, kv_only=kv_only)
        if kv_only:
            return None, kv
        x = ttnn.add(x, self._norm(a, L["post_attn"]), dtype=rd, memory_config=self._mc(x))
        m = self._mlp(self._norm(x, L["pre_ffw"]), L)
        return ttnn.add(x, self._norm(m, L["post_ffw"]), dtype=rd, memory_config=self._mc(x)), kv

    def prefix_forward(self, x, inp, need_x=True):
        """need_x=False: the caller only wants the K/V (the 16-chip pipeline), so the last layer stops after its K/V
        projection (its attention, o, norms and MLP only feed the unused output x, which is then None)."""
        if self.sp_resnorm and x.shape[-2] == self.sp_rows:
            return self._prefix_forward_rn(x, inp, need_x)
        kvs = []
        if self.resid_dtype != ttnn.bfloat16:
            x = ttnn.typecast(x, self.resid_dtype)
        for i in range(self.cfg.depth):
            x, kv = self.backbone_layer(x, i, inp, kv_only=not need_x and i == self.cfg.depth - 1)
            if self.tp > 1 and not self.sp:  # the replicated expert needs every KV head
                kv = tuple(self._dedup_heads(ttnn.all_gather(t, 1, **_ccl_kwargs())) for t in kv)
            kvs.append(kv)
        return kvs, x

    def _sp_ws(self):
        """(width-sharded [160, 32]-per-core memory config on 10 x 8, zero norm bias) for the prefix residual stream"""
        if "ws" not in self._pc_cache:
            g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 7))])
            assert self.cfg.width == 80 * 32
            ws = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(g, [self.sp_rows, 32], ttnn.ShardOrientation.ROW_MAJOR),
            )
            self._pc_cache["ws"] = (ws, self._vec(torch.zeros(self.cfg.width)))
        return self._pc_cache["ws"]

    def _prefix_forward_rn(self, x, inp, need_x):
        """prefix_forward with the residual stream width-sharded (one tile column per core) so each post norm +
        residual add + next pre norm is one fused_res_norm (its h output is interleaved L1 for the next matmul)."""
        cfg, n, mc0 = self.cfg, self.cfg.depth, x.memory_config()
        ws, zero = self._sp_ws()
        kvs = []
        h = self._norm(x, self.lm[0]["in_norm"])
        x = ttnn.to_memory_config(x, ws)
        for i in range(n):
            L, g = self.lm[i], cfg.is_global(i)
            rope = inp["prefix_rope_fused" if self.fused_qk else "prefix_rope"][g]
            mask = inp["prefix_mask_fa" if "prefix_mask_fa" in inp else "prefix_mask"][g]
            kv_only = not need_x and i == n - 1
            a, kv = self._attention(h, L, rope, mask, kv_only=kv_only)
            kvs.append(kv)
            if kv_only:
                return kvs, None
            hd = self.pmlp_x_dtype if self.fused_pmlp else ttnn.bfloat16
            x, h = fused_res_norm(x, a, L["post_attn"], L["pre_ffw"], zero, eps=cfg.eps, h_dtype=hd)  # a: o's output
            m = self._mlp(h, L)
            nxt = (self.lm[i + 1]["in_norm"], zero) if i + 1 < n else ()
            x, h = fused_res_norm(x, m, L["post_ffw"], *nxt, eps=cfg.eps)
        return kvs, ttnn.to_memory_config(x, mc0)

    def _dedup_heads(self, t):
        """[1, tp, S, d] gathered with each KV head on 2 chips -> [1, kv_heads, S, d] (keep heads 0, 2, 4, ...)"""
        nkv = self.cfg.num_kv_heads
        if self.tp <= nkv:
            return t
        _, h, S, d = t.shape
        t = ttnn.reshape(t, (1, nkv, (h // nkv) * S, d))
        return ttnn.slice(t, (0, 0, 0, 0), (1, nkv, S, d))

    def velocity(self, x_t, step, kvs, inp):
        """Expert layers this instance owns. kvs[j] is the prefix K/V of self.ex_layers[j]. Starts from x_t when it owns
        layer 0 (else from the previous stage's hidden state) and ends with the action head when it owns the last."""
        cfg = self.cfg
        x = self._linear(x_t, self.act_in_w, self.act_in_b) if self.has_act_in else x_t
        L1 = ttnn.L1_MEMORY_CONFIG
        xm = self.ex_ws if self.ex_shard else L1  # residual stream memory
        if self.ex_shard and self.fused_resnorm and self.fused_norm_in:  # x stays interleaved: see _velocity_fused
            return self._velocity_fused(x, step, kvs, inp, x_in=True)
        if self.ex_shard:
            x = ttnn.to_memory_config(x, xm)
        if self.ex_shard and self.fused_resnorm:
            return self._velocity_fused(x, step, kvs, inp)
        for j, (i, L) in enumerate(zip(self.ex_layers, self.ex)):
            m = self.mods[step][j]
            rope = inp["suffix_rope_fused" if self.fused_qk else "suffix_rope"][cfg.is_global(i)]
            sc, sh, g = m["input_layernorm"]
            mask = inp["suffix_mask"][cfg.is_global(i)]
            a, _ = self._attention(self._ex_norm(x, sc, sh), L, rope, mask, kv_prefix=kvs[j])
            x = ttnn.add(x, self._ex_norm(a, g, sharded_out=True), memory_config=xm)  # g = post-attn weight * gate
            sc, sh, g = m["pre_feedforward_layernorm"]
            f = self._mlp(self._ex_norm(x, sc, sh), L)
            x = ttnn.add(x, self._ex_norm(f, g, sharded_out=True), memory_config=xm)
        if not self.has_act_out:  # hidden state for the next pipeline stage: [1, 1, 64, ex_w] interleaved L1
            return ttnn.to_memory_config(x, L1) if self.ex_shard else x
        sc, sh = self.final_mods[step]
        return self._linear(self._ex_norm(x, sc, sh), self.act_out_w, self.act_out_b)

    def prefetch_qkv0(self):
        """read layer 0's qkv weights into the fused_mm64 landing CB (see qkv0_pf)"""
        fused_mm64.prefetch(self.ex[0]["qkv_sd"])

    def _velocity_fused(self, x, step, kvs, inp, x_in=False):
        """velocity() with each post norm + residual add + the following pre norm in one kernel (tt/fused_res_norm.py):
        x, h = x + norm(a) * g, norm(x + norm(a) * g) * sc + sh; h (interleaved L1) feeds the next matmul."""
        cfg, mods = self.cfg, self.mods[step]
        n = len(self.ex_layers)
        pf0 = self.fused_qkv and self.qkv0_pf  # layer 0's qkv weights prefetched: bf8 h for fused_mm64
        if x_in:  # x interleaved (the received hidden state): sharded copy + first pre norm in one kernel
            x, h = fused_res_norm(
                None,
                None,
                None,
                *mods[0]["input_layernorm"][:2],
                eps=self.ex_eps,
                h_dtype=ttnn.bfloat8_b if pf0 else ttnn.bfloat16,
                xi=x,
                mem=self.ex_ws,
            )
        else:
            h = self._ex_norm(x, *mods[0]["input_layernorm"][:2], dtype=ttnn.bfloat8_b if pf0 else None)
        for j, (i, L) in enumerate(zip(self.ex_layers, self.ex)):
            g = cfg.is_global(i)
            rope = inp["suffix_rope_fused" if self.fused_qk else "suffix_rope"][g]
            a, _ = self._attention(
                h, L, rope, inp["suffix_mask"][g], kv_prefix=kvs[j], qkv_prefetched=self.fused_qkv and (j > 0 or pf0)
            )
            ffw = mods[j]["pre_feedforward_layernorm"]
            hdt = dict(h_dtype=ttnn.bfloat8_b) if self.ugg_bf8_h else {}  # the up|gate kernel multicasts less
            x, h = fused_res_norm(x, a, mods[j]["input_layernorm"][2], *ffw[:2], eps=self.ex_eps, **hdt)
            # the next layer's qkv weights: read into L1 by fused_down and the norm after it (bf8 h for fused_mm64)
            qn = self.ex[j + 1]["qkv_sd"] if j + 1 < n and self.fused_qkv else None
            f = self._mlp(h, L, qkv_next=qn)
            if j + 1 < n:
                nxt = mods[j + 1]["input_layernorm"][:2]
            elif self.has_act_out:
                nxt = self.final_mods[step]
            else:
                nxt = (None, None)
            pf = {}
            if qn is not None:
                t0 = int(fused_mm64.landing_cb(self.device, qn, 0)[0] * self.qkv_pf_frac)
                pf = dict(h_dtype=ttnn.bfloat8_b, prefetch=(qn, t0))
            x, h = fused_res_norm(x, f, ffw[2], *nxt, eps=self.ex_eps, **pf)
        if not self.has_act_out:  # hidden state for the next pipeline stage: [1, 1, 64, ex_w] interleaved L1
            return ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        return self._linear(h, self.act_out_w, self.act_out_b)

    def forward(self, inp):
        """-> actions [1,1,64,32] on device (first 50 rows valid)"""
        cfg = self.cfg
        kvs, _ = self.prefix_forward(self.embed_prefix(inp), inp)
        x, dt = inp["noise"], -1.0 / cfg.num_steps
        for s in range(cfg.num_steps):
            x = ttnn.add(x, ttnn.multiply(self.velocity(x, s, kvs, inp), dt))
        return x
