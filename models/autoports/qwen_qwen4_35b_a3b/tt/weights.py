# SPDX-License-Identifier: Apache-2.0
"""Per-chip device weights for Qwen4-35B-A3B on a 1x2 mesh (TP=2), in the DESIGN.md formats.

Every tensor is built once from the bf16 checkpoint (zero-copy mmap), converted on the host (bfp8 / bf16 / fp32,
TILE), written to a ttnn tensor cache file, and from then on loaded from that file. Per-chip tensors that differ
between the chips are built as [chip0 ; chip1] concatenated on dim 0 and sharded on dim 0 over the mesh, so every
chip holds exactly the per-chip shape listed in DESIGN.md. Replicated tensors hold the same per-chip shape.

Formats (per chip c; [K, N] = W^T; "row-0 vector" = TILE [32, N] bf16 with row 0 = the vector, rows 1..31 zero):
  HC (attn_hc / mlp_hc of each layer, and the final mixer):
    nw  [32, 8192] bf16 row-0 vector of (1 + hc_norm.weight)
    Wd  [8192, 288] bfp8 = [input_mix_weight_down^T (256) | block_inject_weight^T (4) | 0 (28)]
    Wu  [256, 8192] bfp8 = input_mix_weight_up^T
  GDN: Wqkvzab [2048, 6176] bfp8 = local q(1024) | k(1024) | v(2048) | z(2048) | b(16) | a(16)
       conv_w [4096, 4] bf16 TILE (local q, k, v channels); A_log, dt_bias [32, 16] fp32 row-0 vectors (local);
       norm_w [32, 128] bf16 row-0 vector (plain weight, not 1+w); Wout [2048, 2048] bfp8 (row-parallel)
  QSA: Wqkvi [2048, 5248] bfp8 = 8 local heads x [q 256 | gate 256] | k 256 | v 256 | indexer q 512 + k 128
       q_norm, k_norm [32, 256] and idx_q_norm, idx_k_norm [32, 128] bf16 row-0 vectors of (1 + w);
       Wo [2048, 2048] bfp8 row-parallel
  MoE: Wr [2048, 288] bf16 = [gate^T (256) | shared_expert_gate^T (1) | 0]; Wsgu [2048, 512] bfp8 = [gate^T local
       256 | up^T local 256]; Wsd [256, 2048] bfp8; Wegu [256, 2048, 512] bfp8 (per expert [gate local | up local]);
       Wed [256, 256, 2048] bfp8
  LM head [2048, 124160] bfp8 (vocab split)
  PLE (layer 1; not in DESIGN.md, replicated): Wk [2048, 8192] bfp8 = key_proj^T, Wv [2048, 2048] bfp8 =
       value_proj^T, norm_key / norm_query / norm_conv [32, 8192] bf16 row-0 vectors of (1 + w), conv_w [8192, 4]
       bf16 TILE.
Prefill-only extras (small, derived; not read by decode): conv taps as rows ([4, 4096] / [4, 8192] fp32 TILE),
-exp(A_log) [32, 16] fp32 row-0, per-group slices of HC nw / PLE norms are taken on device at load.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))
from qwen4_ref import DEFAULT_CKPT, LM, Cfg, SafetensorsMMap  # noqa: E402

CACHE_DIR = os.environ.get("QWEN4_TT_CACHE", "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_tt")
FORMAT_VERSION = "v1"
TP = 2

BF16, BFP8, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
_DT_NAME = {BF16: "bf16", BFP8: "bfp8", FP32: "fp32"}


def load_cfg(ckpt=DEFAULT_CKPT) -> Cfg:
    tc = json.load(open(os.path.join(ckpt, "config.json")))
    return Cfg.from_hf_text_config(tc.get("text_config", tc))


def row0(v: torch.Tensor) -> torch.Tensor:
    """[N] -> [32, N] with row 0 = v."""
    out = torch.zeros(32, v.shape[-1], dtype=torch.float32)
    out[0] = v.float()
    return out


class WeightLoader:
    """Builds / caches / uploads tensors. All tensors land in DRAM, TILE, interleaved."""

    def __init__(self, mesh, ckpt=DEFAULT_CKPT, cache_dir=CACHE_DIR):
        self.mesh = mesh
        self.ckpt = ckpt
        self.cache_dir = os.path.join(cache_dir, FORMAT_VERSION)
        os.makedirs(self.cache_dir, exist_ok=True)
        self._w = None
        self.cfg = load_cfg(ckpt)
        self.stats = {"hit": 0, "miss": 0, "convert_s": 0.0, "load_s": 0.0, "bytes": 0}

    @property
    def w(self):
        if self._w is None:
            self._w = SafetensorsMMap(self.ckpt)
        return self._w

    def raw(self, name):
        return self.w.get(name if name.startswith("lm_head") else LM + name)

    def put(self, key, build, dtype, shard: bool, layout=ttnn.TILE_LAYOUT):
        """build() -> torch tensor: per-chip shape when replicated, [chip0 ; chip1] on dim 0 when shard."""
        path = os.path.join(self.cache_dir, f"{key}.{_DT_NAME[dtype]}.{'sh' if shard else 'rep'}.tensorbin")
        # one device copy per weight: several programs (decode buckets, layer variants) share it
        memo = self.__dict__.setdefault("_dev_memo", {})
        if path in memo:
            return memo[path]
        t0 = time.time()
        if os.path.exists(path):
            host = ttnn.load_tensor(path)
            self.stats["hit"] += 1
        else:
            src = build()
            mapper = ttnn.ShardTensorToMesh(self.mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(self.mesh)
            host = ttnn.from_torch(src, dtype=dtype, layout=layout, mesh_mapper=mapper)
            tmp = path + f".{os.getpid()}.tmp.tensorbin"
            ttnn.dump_tensor(tmp, host)
            os.replace(tmp, path)
            self.stats["miss"] += 1
            self.stats["convert_s"] += time.time() - t0
        t1 = time.time()
        dev = ttnn.to_device(host, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.stats["load_s"] += time.time() - t1
        memo[path] = dev
        return dev


def _chips(fn):
    """Stack per-chip tensors fn(c) for c in 0..TP-1 on dim 0."""
    return torch.cat([fn(c) for c in range(TP)], 0)


@dataclass
class HCW:
    nw: object
    Wd: object
    Wu: object
    nw_s: list = field(default_factory=list)  # 4 x [32, 2048] slices of nw (prefill rms_norm gammas)


def load_hc(L: WeightLoader, pfx: str, key: str, with_inject=True) -> HCW:
    c = L.cfg
    H4 = c.hc * c.hidden

    def b_nw():
        return row0(1.0 + L.raw(pfx + "hc_norm.weight").float())

    def b_wd():
        wd = torch.zeros(H4, 288)
        wd[:, :256] = L.raw(pfx + "input_mix_weight_down.weight").float().T
        if with_inject:
            wd[:, 256:260] = L.raw(pfx + "block_inject_weight.weight").float().T
        return wd

    def b_wu():
        return L.raw(pfx + "input_mix_weight_up.weight").float().T.contiguous()

    h = HCW(
        nw=L.put(f"{key}.nw", b_nw, BF16, False),
        Wd=L.put(f"{key}.Wd", b_wd, BFP8, False),
        Wu=L.put(f"{key}.Wu", b_wu, BFP8, False),
    )
    h.nw_s = [ttnn.slice(h.nw, [0, s * c.hidden], [32, (s + 1) * c.hidden]) for s in range(c.hc)]
    return h


def load_gdn(L: WeightLoader, li: int) -> dict:
    c = L.cfg
    pf = f"layers.{li}.linear_attn."
    kd, vd = c.lk_dim, c.lv_dim
    nk, nv = c.lk_heads // TP, c.lv_heads // TP  # 8, 16 local

    def qkv_rows(ch):
        q = torch.arange(ch * nk * kd, (ch + 1) * nk * kd)
        k = c.lk_heads * kd + q
        v = torch.arange(2 * c.lk_heads * kd + ch * nv * vd, 2 * c.lk_heads * kd + (ch + 1) * nv * vd)
        return torch.cat([q, k, v])

    def b_qkvzab(ch):
        wqkv = L.raw(pf + "in_proj_qkv.weight")
        wz = L.raw(pf + "in_proj_z.weight")
        wb = L.raw(pf + "in_proj_b.weight")
        wa = L.raw(pf + "in_proj_a.weight")
        rows = [
            wqkv[qkv_rows(ch)],
            wz[ch * nv * vd : (ch + 1) * nv * vd],
            wb[ch * nv : (ch + 1) * nv],
            wa[ch * nv : (ch + 1) * nv],
        ]
        return torch.cat(rows, 0).float().T.contiguous()  # [2048, 6176]

    def b_conv(ch):
        return L.raw(pf + "conv1d.weight")[:, 0, :][qkv_rows(ch)].float()  # [4096, 4]

    def b_taps(ch):
        return b_conv(ch).T.contiguous()  # [4, 4096]

    def b_vec(name, fn=lambda x: x):
        return lambda ch: row0(fn(L.raw(pf + name).float()[ch * nv : (ch + 1) * nv]))

    def b_out(ch):
        return L.raw(pf + "out_proj.weight").float().T[ch * nv * vd : (ch + 1) * nv * vd].contiguous()

    def b_dec_cw(ch):  # decode: tap i of the conv weight in row 0 of tile row i -> [4*32, 4096]
        out = torch.zeros(4 * 32, nk * kd * 2 + nv * vd)
        w = b_conv(ch)
        for i in range(4):
            out[i * 32] = w[:, i]
        return out

    def b_dec_adt(ch):  # decode: [32, 64] fp32, row 0: [16:32] dt_bias, [48:64] -exp(A_log) (local heads)
        out = torch.zeros(32, 64)
        out[0, 16:32] = L.raw(pf + "dt_bias").float()[ch * nv : (ch + 1) * nv]
        out[0, 48:64] = -L.raw(pf + "A_log").float()[ch * nv : (ch + 1) * nv].exp()
        return out

    key = f"L{li}.gdn"
    return dict(
        dec_cw=L.put(f"{key}.dec_cw", lambda: _chips(b_dec_cw), BF16, True),
        dec_adt=L.put(f"{key}.dec_adt", lambda: _chips(b_dec_adt), FP32, True),
        Wqkvzab=L.put(f"{key}.Wqkvzab", lambda: _chips(b_qkvzab), BFP8, True),
        conv_w=L.put(f"{key}.conv_w", lambda: _chips(b_conv), BF16, True),
        conv_taps=L.put(f"{key}.conv_taps", lambda: _chips(b_taps), FP32, True),
        A_log=L.put(f"{key}.A_log", lambda: _chips(b_vec("A_log")), FP32, True),
        neg_A=L.put(f"{key}.negA", lambda: _chips(b_vec("A_log", lambda x: -x.exp())), FP32, True),
        dt_bias=L.put(f"{key}.dt_bias", lambda: _chips(b_vec("dt_bias")), FP32, True),
        norm_w=L.put(f"{key}.norm_w", lambda: row0(L.raw(pf + "norm.weight").float()), BF16, False),
        Wout=L.put(f"{key}.Wout", lambda: _chips(b_out), BFP8, True),
    )


def load_qsa(L: WeightLoader, li: int) -> dict:
    c = L.cfg
    pf = f"layers.{li}.self_attn."
    hd = c.head_dim
    nq = c.n_heads // TP  # 8 local q heads; kv head = chip

    def b_qkvi(ch):
        wq = L.raw(pf + "q_proj.weight")[ch * nq * 2 * hd : (ch + 1) * nq * 2 * hd]
        wk = L.raw(pf + "k_proj.weight")[ch * hd : (ch + 1) * hd]
        wv = L.raw(pf + "v_proj.weight")[ch * hd : (ch + 1) * hd]
        wi = L.raw(pf + "indexer.index_qk_proj.weight")
        return torch.cat([wq, wk, wv, wi], 0).float().T.contiguous()  # [2048, 5248]

    def b_wo(ch):
        return L.raw(pf + "o_proj.weight").float().T[ch * nq * hd : (ch + 1) * nq * hd].contiguous()

    def b_1p(name):
        return lambda: row0(1.0 + L.raw(pf + name).float())

    key = f"L{li}.qsa"
    return dict(
        Wqkvi=L.put(f"{key}.Wqkvi", lambda: _chips(b_qkvi), BFP8, True),
        q_norm=L.put(f"{key}.q_norm", b_1p("q_norm.weight"), BF16, False),
        k_norm=L.put(f"{key}.k_norm", b_1p("k_norm.weight"), BF16, False),
        idx_q_norm=L.put(f"{key}.idx_q_norm", b_1p("indexer.q_layernorm.weight"), BF16, False),
        idx_k_norm=L.put(f"{key}.idx_k_norm", b_1p("indexer.k_layernorm.weight"), BF16, False),
        Wo=L.put(f"{key}.Wo", lambda: _chips(b_wo), BFP8, True),
    )


def load_moe(L: WeightLoader, li: int, experts=True) -> dict:
    c = L.cfg
    pf = f"layers.{li}.mlp."
    I = c.moe_inter // TP  # 256 local
    IS = c.shared_inter // TP

    def b_router():
        wr = torch.zeros(c.hidden, 288)
        wr[:, : c.n_experts] = L.raw(pf + "gate.weight").float().T
        wr[:, c.n_experts] = L.raw(pf + "shared_expert_gate.weight").float()[0]
        return wr

    def b_sgu(ch):
        g = L.raw(pf + "shared_expert.gate_proj.weight")[ch * IS : (ch + 1) * IS]
        u = L.raw(pf + "shared_expert.up_proj.weight")[ch * IS : (ch + 1) * IS]
        return torch.cat([g, u], 0).float().T.contiguous()  # [2048, 512]

    def b_sd(ch):
        return L.raw(pf + "shared_expert.down_proj.weight").float().T[ch * IS : (ch + 1) * IS].contiguous()

    def b_egu(ch):
        gu = L.raw(pf + "experts.gate_up_proj")  # [E, 2I, H] bf16
        g = gu[:, ch * I : (ch + 1) * I]
        u = gu[:, c.moe_inter + ch * I : c.moe_inter + (ch + 1) * I]
        return torch.cat([g, u], 1).transpose(1, 2).contiguous()  # [E, H, 2*I_local] bf16

    def b_ed(ch):
        dn = L.raw(pf + "experts.down_proj")  # [E, H, I]
        return dn[:, :, ch * I : (ch + 1) * I].transpose(1, 2).contiguous()  # [E, I_local, H] bf16

    key = f"L{li}.moe"
    d = dict(
        Wr=L.put(f"{key}.Wr", b_router, BF16, False),
        Wsgu=L.put(f"{key}.Wsgu", lambda: _chips(b_sgu), BFP8, True),
        Wsd=L.put(f"{key}.Wsd", lambda: _chips(b_sd), BFP8, True),
    )
    if experts:
        d["Wegu"] = L.put(f"{key}.Wegu", lambda: _chips(b_egu), BFP8, True)
        d["Wed"] = L.put(f"{key}.Wed", lambda: _chips(b_ed), BFP8, True)
    return d


def load_ple(L: WeightLoader, li: int) -> dict:
    pf = f"layers.{li}.ple."

    def b_1p(name):
        return lambda: row0(1.0 + L.raw(pf + name).float())

    key = f"L{li}.ple"
    d = dict(
        Wk=L.put(f"{key}.Wk", lambda: L.raw(pf + "key_proj.weight").float().T.contiguous(), BFP8, False),
        Wv=L.put(f"{key}.Wv", lambda: L.raw(pf + "value_proj.weight").float().T.contiguous(), BFP8, False),
        norm_key=L.put(f"{key}.norm_key", b_1p("norm_key.weight"), BF16, False),
        norm_query=L.put(f"{key}.norm_query", b_1p("norm_query.weight"), BF16, False),
        norm_conv=L.put(f"{key}.norm_conv", b_1p("norm_conv.weight"), BF16, False),
        conv_w=L.put(f"{key}.conv_w", lambda: L.raw(pf + "conv1d.weight")[:, 0, :].float(), BF16, False),
        conv_taps=L.put(
            f"{key}.conv_taps", lambda: L.raw(pf + "conv1d.weight")[:, 0, :].float().T.contiguous(), FP32, False
        ),
    )
    H = L.cfg.hidden
    for n in ("norm_key", "norm_query", "norm_conv"):
        d[n + "_s"] = [ttnn.slice(d[n], [0, s * H], [32, (s + 1) * H]) for s in range(L.cfg.hc)]
    return d


@dataclass
class LayerW:
    li: int
    kind: str  # "gdn" | "qsa"
    attn_hc: HCW
    mlp_hc: HCW
    attn: dict
    moe: dict
    ple: dict | None = None


class Qwen4Weights:
    """Device weights. load_layer(li) for layer tests, load_all() for the full model."""

    def __init__(self, mesh, ckpt=DEFAULT_CKPT, cache_dir=CACHE_DIR):
        self.L = WeightLoader(mesh, ckpt, cache_dir)
        self.cfg = self.L.cfg
        self.mesh = mesh
        self.layers: dict[int, LayerW] = {}
        self.final_hc: HCW | None = None
        self.lm_head = None

    def load_layer(self, li: int, experts=True) -> LayerW:
        c = self.cfg
        L = self.L
        kind = "gdn" if c.layer_types[li] == "linear_attention" else "qsa"
        lw = LayerW(
            li=li,
            kind=kind,
            attn_hc=load_hc(L, f"layers.{li}.attn_hyper_connection.", f"L{li}.attn_hc"),
            mlp_hc=load_hc(L, f"layers.{li}.mlp_hyper_connection.", f"L{li}.mlp_hc"),
            attn=load_gdn(L, li) if kind == "gdn" else load_qsa(L, li),
            moe=load_moe(L, li, experts),
            ple=load_ple(L, li) if li in c.ple_layers else None,
        )
        self.layers[li] = lw
        return lw

    def load_head(self):
        c = self.cfg
        L = self.L
        self.final_hc = load_hc(L, "hyper_connection_mixer.", "final_hc", with_inject=False)
        V = c.vocab_size // TP

        def b_lm(ch):
            return L.raw("lm_head.weight")[ch * V : (ch + 1) * V].float().T.contiguous()  # [2048, V/2]

        # the LM head is converted one chip at a time to bound host RAM ([2048, 124160] fp32 = 1 GB per chip)
        self.lm_head = L.put("lm_head", lambda: _chips(b_lm), BFP8, True)
        return self.lm_head

    def load_all(self, layers=None, experts=True, verbose=True):
        t0 = time.time()
        layers = range(self.cfg.n_layers) if layers is None else layers
        for li in layers:
            self.load_layer(li, experts)
            if verbose:
                print(f"[weights] layer {li} loaded ({time.time() - t0:.1f}s, {self.L.stats})", flush=True)
        self.load_head()
        self.load_s = time.time() - t0
        return self


def dram_used_per_chip(mesh):
    """(allocated, total) DRAM bytes per chip (the mesh allocator is lock-step: same on both chips)."""
    mv = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return mv.num_banks * mv.total_bytes_allocated_per_bank, mv.num_banks * mv.total_bytes_per_bank


def load_embed(L: WeightLoader):
    """Token embedding [vocab, 2048] bf16 ROW_MAJOR, replicated (decode layer 0 gathers rows on device)."""
    return L.put(
        "embed_tokens_rm", lambda: L.raw("embed_tokens.weight").bfloat16(), ttnn.bfloat16, False, ttnn.ROW_MAJOR_LAYOUT
    )
