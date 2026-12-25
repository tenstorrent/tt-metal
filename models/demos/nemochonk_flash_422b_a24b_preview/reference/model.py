# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU reference of the NemoChonk-Flash-422B-A24B-Preview text decoder (Mistral 5, model_type
mistral_large5), written against reference/_bringup_interface.py.

The decoder uses a block graph with chunked-prefill state:

    residual: 3 wide streams per token; a boundary holding them ([in], [h_mid], [out]) is [S * 3, H], token-major
              (row t * 3 + s), the HF decoder layer output flattened to [-1, H]
    read:     RMSNorm(sum_s sigmoid(read_logit_s) * stream_s) * w
    write:    stream_s * (1 - 0.1 * sigmoid(-retention_logit_s)) + 2 * sigmoid(write_logit_s) * update
    GDP ("M", linear attention): q, k_1..3, v_1..3 = SiLU(causal depthwise conv4(W x)); q, k L2-normalised,
              q * 128^-0.5; per head S <- exp(g) S, then S <- S + beta_j (v_j - S k_j) k_j^T for j = 1..3; o = S q;
              out = wo(gated group RMSNorm(o * SiLU(wo_gate x)) * o_norm)
    DSA ("*", sparse MQA, NoPE): indexer top-2048 causal keys (all of them while <= 2048), one K/V head of 256,
              32 query heads, softmax(q k / 16) over the selected keys
    FFN:      dense clamped-ReLU^2 MLP (layers 0, 1, 50, 51), none, or latent MoE: routed experts on the
              down-projected *block input* (shortcut), sigmoid router with logit-space bias for selection only,
              weights renormalised x 3.16, latent RMSNorm, up-projection; plus a shared clamped-ReLU^2 expert on
              the FFN read.

Dtypes: weights are held in ``weight_dtype(spec)`` (bf16, the checkpoint's own numbers; routed experts dequantized
from MXFP4 exactly), compute is ``dtype`` (fp32); the router bias stays fp32 as stored. State (fp32):
DSA layers ``key`` [n, 256], ``value`` [n, 256], ``index_key`` [n, 128] for positions [0, n); GDP layers the
fixed-size ``conv_state`` [28160, 3] (the last three pre-conv q|k|v inputs, oldest first) and ``gdp_state``
[40, 64, 128] (per value head, value_dim x key_dim).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._bringup_interface import Ctx, Step, as_compute, noop, run_block, weight_dtype
from .weights import Checkpoint, RoutedExperts, mem_available_bytes

GDP_TYPE = "linear_attention"
DSA_TYPES = ("deepseek_sparse_attention", "indexed_attention")
ROW_BLOCK = 256  # query rows per indexer / attention block, aligned to absolute positions (chunking-invariant)
VOCAB_BLOCK = 32768  # LM-head rows cast to the compute dtype at a time
EXPERT_PAD = 32  # rows of each expert's token group are zero-padded to a multiple of this (MKL M-dependence)


def fp8_roundtrip(x: torch.Tensor, amax_floor: float = 0.0) -> torch.Tensor:
    """Diagnostic E4M3FN quantization with power-of-two scales per 128 channels.

    Mirrors the group sizes and upward rounding of the indexer and sparse MQA
    cache in Mistral5-NemoChonk-Preview at 16916ca8d880. This isolates storage
    loss from GEMM and accumulation differences.
    """
    rounded, scale = scaled_fp8_groups(x, amax_floor=amax_floor)
    return (rounded.float() * scale).reshape_as(x)


def scaled_fp8_groups(x: torch.Tensor, *, amax_floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3FN groups and FP32 scales for a host-side cache record."""
    if x.shape[-1] % 128 or amax_floor < 0:
        raise ValueError("Invalid FP8 group size or amax floor")
    groups = x.float().reshape(*x.shape[:-1], -1, 128)
    scale = groups.abs().amax(dim=-1, keepdim=True).clamp_min(amax_floor) / 448.0
    # Use the FP32 exponent to avoid log2 rounding just above powers of two.
    scale = ((scale.contiguous().view(torch.int32) + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    scale = torch.where(scale == 0, 1.0, scale)
    return (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def stable_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Select the earliest absolute keys on equal scores, independent of padded suffix width."""
    threshold = scores.topk(k, dim=-1).values.min(dim=-1, keepdim=True).values
    above = scores > threshold
    tied = scores == threshold
    remaining = k - above.sum(-1, keepdim=True)
    selected = above | (tied & (tied.cumsum(-1, dtype=torch.int32) <= remaining))
    return selected.nonzero(as_tuple=True)[1].reshape(scores.shape[0], k)


def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.linear(x, as_compute(w, x))


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """vLLM rms_norm: fp32 statistics, cast to the weight's (compute) dtype, times the weight."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf.to(dtype) * as_compute(w, xf.to(dtype))


def l2norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    c = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype) if clamp and clamp > 0 else x
    return torch.relu(c).square()


def layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps).to(x.dtype)


class GDPState:
    def __init__(self, channels: int, kernel: int, nv: int, dv: int, dk: int) -> None:
        self.conv = torch.zeros(channels, kernel - 1)
        self.rec = torch.zeros(nv, dv, dk)

    def reset(self) -> None:
        self.conv.zero_()
        self.rec.zero_()


class DSAState:
    def __init__(self, max_seq: int, head_dim: int, v_dim: int, index_dim: int) -> None:
        self.key = torch.zeros(max_seq, head_dim)
        self.value = torch.zeros(max_seq, v_dim)
        self.index_key = torch.zeros(max_seq, index_dim)


class State:
    def __init__(self, layers: dict) -> None:
        self.layers = layers


class NemoChonkReference:
    def __init__(self, spec, layers=None, dtype=torch.float32, hf_dir: str | None = None) -> None:
        self.spec = spec
        self.dtype = dtype
        self.wdtype = weight_dtype(spec)
        self.ckpt = Checkpoint(hf_dir or spec.get("paths.hf"))
        c = self.cfg = self.ckpt.config
        self.layer_ids = list(range(c["num_hidden_layers"])) if layers is None else list(layers)
        self.H = c["hidden_size"]
        self.S = c["num_residual_streams"]
        self.eps = c["rms_norm_eps"]
        self.max_forget = c["wide_residual_max_forget"]
        self.clamp = c["activation_tanh_clamp_scale"]
        # GDP
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.nh, self.kernel = c["linear_num_householder"], c["linear_conv_kernel_dim"]
        self.lower_bound = c["linear_decay_lower_bound"]
        self.l2_eps = c["linear_l2norm_eps"]
        assert self.nk == self.nv, "GDP with n_qk_heads != n_v_heads"
        self.q_dim, self.k_dim = self.nk * self.dk, self.nk * self.nh * self.dk
        self.v_dim = self.nv * self.nh * self.dv
        # DSA
        self.n_heads, self.head_dim, self.v_head_dim = c["num_attention_heads"], c["head_dim"], c["v_head_dim"]
        self.topk = c["index_topk"]
        self.ix_heads, self.ix_dim, self.ix_eps = c["index_n_heads"], c["index_head_dim"], c["indexer_norm_eps"]
        self.fp8_diagnostic = bool(spec.get("reference.fp8_diagnostic", False))
        self.fp8_index = self.fp8_diagnostic and c.get("dsa_fp8_indexer", False)
        self.fp8_kv = self.fp8_diagnostic and c.get("dsa_fp8_kv_cache", False)
        for flag in ("emulate_fp8_indexer", "emulate_fp8_kv_cache", "emulate_mxfp8_activations"):
            assert not c.get(flag), f"{flag} is not modelled"
        assert not c.get("trunk_quantization"), "an MXFP8 trunk (Nano) is not modelled"
        # MoE
        self.n_experts, self.top_k = c["n_routed_experts"], c["num_experts_per_tok"]
        self.routed_scale, self.bias_space = c["routed_scaling_factor"], c["router_bias_space"]
        assert c["scoring_func"] == "sigmoid" and c["norm_topk_prob"], "only NORMALIZED_SIGMOID routing"

        moe = [i for i in self.layer_ids if c["ffn_layer_types"][i] == "moe"]
        per_layer = 2 * self.n_experts * c["moe_intermediate_size"] * c["moe_latent_size"] * self.wdtype.itemsize
        self.dense_experts = (
            spec.get("reference.dense_experts", False) and len(moe) * per_layer <= 0.6 * mem_available_bytes()
        )
        self.w = {i: self._load_layer(i) for i in self.layer_ids}
        self._embed = self._head = None
        self._graphs = {}

    # ------------------------------------------------------------------ weights
    def _get(self, name: str) -> torch.Tensor:
        return self.ckpt.get(name, self.wdtype)

    def _load_layer(self, i: int) -> dict:
        c = self.cfg
        mi, fi = c["block_sublayer_indices"][i]
        lt, ft = c["layer_types"][i], c["ffn_layer_types"][i]
        p = f"layers.{mi}."
        w = {"layer_type": lt, "ffn_type": ft}
        names = [
            "attention_norm.weight",
            "attention_connection.reader.read_logit",
            "attention_connection.writer.write_logit",
            "attention_connection.writer.discount.retention_logit",
        ]
        if lt == GDP_TYPE:
            names += [
                f"attention.{n}"
                for n in (
                    "wq.weight",
                    "wk.weight",
                    "wv.weight",
                    "wo_gate.weight",
                    "w_decay.weight",
                    "w_beta.weight",
                    "q_conv1d.weight",
                    "k_conv1d.weight",
                    "v_conv1d.weight",
                    "decay.A_log",
                    "decay.dt_bias",
                    "o_norm.weight",
                    "wo.weight",
                )
            ]
        elif lt in DSA_TYPES:
            assert c["indexer_types"][i] == "full", f"layer {i}: indexer {c['indexer_types'][i]!r} not modelled"
            names += [f"attention.{n}" for n in ("wq.weight", "wk.weight", "wv.weight", "wo.weight")]
            names += [
                f"attention.indexer.{n}"
                for n in (
                    "q_input_norm.weight",
                    "q_input_norm.bias",
                    "wq_b.weight",
                    "wk.weight",
                    "k_norm.weight",
                    "k_norm.bias",
                    "weights_proj.weight",
                )
            ]
        else:
            raise ValueError(f"layer {i}: unknown layer type {lt!r}")
        for n in names:
            w[n] = self._get(p + n)
        conn = [
            "ffn_norm.weight",
            "ffn_connection.reader.read_logit",
            "ffn_connection.writer.write_logit",
            "ffn_connection.writer.discount.retention_logit",
        ]
        if ft == "dense":
            q = f"layers.{fi}."
            for n in conn + ["ffn.ffn.w1.weight", "ffn.ffn.w2.weight"]:
                w[n] = self._get(q + n)
        elif ft == "moe":
            for n in conn + [
                "shortcut_moe_pre_norm.weight",
                "shortcut_moe_reader.read_logit",
                "gate.weight",
                "routed_expert_down_proj.weight",
                "routed_expert_norm.weight",
                "routed_expert_up_proj.weight",
                "shared_experts.w1.weight",
                "shared_experts.w2.weight",
            ]:
                w[n] = self._get(p + n)
            # the load-balancing bias is fp32 in the checkpoint and used in fp32 upstream: kept as stored
            w["router_biases"] = self.ckpt[p + "router_biases"].float()
            w["experts"] = RoutedExperts(self.ckpt, p.rstrip("."), self.n_experts, self.wdtype, self.dense_experts)
        elif ft != "none":
            raise ValueError(f"layer {i}: unknown FFN type {ft!r}")
        if lt == GDP_TYPE:
            a = w
            a["conv_w"] = torch.cat(
                [a["attention.q_conv1d.weight"], a["attention.k_conv1d.weight"], a["attention.v_conv1d.weight"]], 0
            )
            for n in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                del a[f"attention.{n}"]
        return w

    def embed_weight(self) -> torch.Tensor:
        if self._embed is None:
            self._embed = self._get("tok_embeddings.weight")
        return self._embed

    def head_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._head is None:
            self._head = (
                self._get("wide_residual_readout.read_logit"),
                self._get("norm.weight"),
                self._get("output.weight"),
            )
        return self._head

    # ------------------------------------------------------------------ interface
    def new_state(self, max_seq: int) -> State:
        out = {}
        for i in self.layer_ids:
            if self.cfg["layer_types"][i] == GDP_TYPE:
                out[i] = GDPState(self.q_dim + self.k_dim + self.v_dim, self.kernel, self.nv, self.dv, self.dk)
            else:
                out[i] = DSAState(max_seq, self.head_dim, self.v_head_dim, self.ix_dim)
        return State(out)

    def state_tensors(self, state: State, layer: int, length: int) -> dict:
        st = state.layers[layer]
        if isinstance(st, GDPState):
            return {"conv_state": st.conv.clone(), "gdp_state": st.rec.clone()}
        return {
            "key": st.key[:length].clone(),
            "value": st.value[:length].clone(),
            "index_key": st.index_key[:length].clone(),
        }

    def load_state(self, state: State, layer: int, tensors: dict, length: int) -> None:
        st = state.layers[layer]
        if isinstance(st, GDPState):
            st.conv.copy_(tensors["conv_state"])
            st.rec.copy_(tensors["gdp_state"])
            return
        for n in ("key", "value", "index_key"):
            getattr(st, n)[:length] = tensors[n][:length]

    def chunk_context(self, layer: int, start: int, length: int, state: State) -> Ctx:
        return Ctx(layer, start, length, state.layers[layer] if state is not None else None)

    def block_graph(self, layer: int) -> list[Step]:
        lt, ft = self.cfg["layer_types"][layer], self.cfg["ffn_layer_types"][layer]
        key = (lt, ft)
        if key in self._graphs:
            return self._graphs[key]
        steps = [Step("attn_norm", ("in",), "attn_norm", "norm")]
        if ft == "moe":
            steps.append(Step("shortcut_norm", ("in",), "shortcut", "norm"))
        if lt == GDP_TYPE:
            steps.append(Step("attention", ("attn_norm",), "attn_out", "attention", stateful=True))
        else:
            steps.append(Step("indexer", ("attn_norm",), "topk", "indexer", stateful=True))
            steps.append(Step("attention", ("attn_norm", "topk"), "attn_out", "attention", stateful=True))
        last = ft == "none"
        steps.append(Step("attn_residual", ("in", "attn_out"), "out" if last else "h_mid", "residual"))
        if ft == "dense":
            steps += [
                Step("ffn_norm", ("h_mid",), "ffn_norm", "norm"),
                Step("mlp", ("ffn_norm",), "mlp_out", "mlp"),
                Step("ffn_residual", ("h_mid", "mlp_out"), "out", "residual"),
            ]
        elif ft == "moe":
            steps += [
                Step("ffn_norm", ("h_mid",), "ffn_norm", "norm"),
                Step("router", ("shortcut",), "router", "router"),
                Step("latent_down", ("shortcut",), "latent", "op"),
                Step("experts", ("latent", "router"), "experts_out", "moe"),
                Step("latent_up", ("experts_out",), "routed_out", "op"),
                Step("shared_mlp", ("ffn_norm",), "shared_out", "mlp"),
                Step("ffn_residual", ("h_mid", "routed_out", "shared_out"), "out", "residual"),
            ]
        self._graphs[key] = steps
        return steps

    def component(self, layer: int, name: str):
        w = self.w[layer]
        table = {
            "attn_norm": lambda ctx, h: self._read(
                h, w["attention_connection.reader.read_logit"], w["attention_norm.weight"]
            ),
            "attn_residual": lambda ctx, h, u: self._write(h, u, "attention_connection", w),
        }
        if w["layer_type"] == GDP_TYPE:
            table["attention"] = lambda ctx, x: self._gdp(w, ctx, x)
        else:
            table["indexer"] = lambda ctx, x: self._indexer(w, ctx, x)
            table["attention"] = lambda ctx, x, top: self._mqa(w, ctx, x, top)
        if w["ffn_type"] in ("dense", "moe"):
            table["ffn_norm"] = lambda ctx, h: self._read(
                h, w["ffn_connection.reader.read_logit"], w["ffn_norm.weight"]
            )
        if w["ffn_type"] == "dense":
            table["mlp"] = lambda ctx, x: self._mlp(x, w["ffn.ffn.w1.weight"], w["ffn.ffn.w2.weight"])
            table["ffn_residual"] = lambda ctx, h, f: self._write(h, f, "ffn_connection", w)
        elif w["ffn_type"] == "moe":
            table.update(
                {
                    "shortcut_norm": lambda ctx, h: self._read(
                        h, w["shortcut_moe_reader.read_logit"], w["shortcut_moe_pre_norm.weight"]
                    ),
                    "router": lambda ctx, sc: self._router(w, sc),
                    "latent_down": lambda ctx, sc: lin(sc, w["routed_expert_down_proj.weight"]),
                    "experts": lambda ctx, z, r: self._experts(w, z, r),
                    "latent_up": lambda ctx, acc: lin(
                        rms_norm(acc.to(self.dtype), w["routed_expert_norm.weight"], self.eps, self.dtype),
                        w["routed_expert_up_proj.weight"],
                    ),
                    "shared_mlp": lambda ctx, y: self._mlp(
                        y, w["shared_experts.w1.weight"], w["shared_experts.w2.weight"]
                    ),
                    "ffn_residual": lambda ctx, h, r, s: self._write(
                        h, (r.float() + s.float()).to(self.dtype), "ffn_connection", w
                    ),
                }
            )
        if name not in table:
            raise KeyError(f"layer {layer}: no step {name!r}")
        return table[name]

    def embed_chunk(self, tokens, rec=noop):
        tokens = torch.as_tensor(tokens).long().reshape(-1)
        T = tokens.shape[0]
        emb = F.embedding(tokens, self.embed_weight()).to(self.dtype)
        rec("embed", emb)
        return emb.unsqueeze(1).expand(T, self.S, self.H).reshape(T * self.S, self.H).contiguous()

    def forward_layer(self, i, h, start, state, rec=noop):
        ctx = self.chunk_context(i, start, h.shape[0] // self.S, state)
        return run_block(self.block_graph(i), lambda n: self.component(i, n), ctx, h, rec, prefix=f"L{i}.")

    def readout_chunk(self, h, rec=noop, logits_last_n=0):
        out = self.final_norm(h)
        rec("final_norm", out)
        logits = None
        if logits_last_n:
            logits = self.logits(out[-logits_last_n:])
            rec("logits", logits)
        return out, logits

    @torch.no_grad()
    def forward_chunk(self, tokens, start, state, rec=noop, logits_last_n=0):
        h = self.embed_chunk(tokens, rec)
        for i in self.layer_ids:
            h = self.forward_layer(i, h, start, state, rec)
        return self.readout_chunk(h, rec, logits_last_n)

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        readout, norm_w, _ = self.head_weights()
        return self._read(h, readout, norm_w)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """fp32 LM head (head_dtype float32), cast block by block."""
        _, _, out_w = self.head_weights()
        x = x.float()
        return torch.cat(
            [F.linear(x, out_w[v : v + VOCAB_BLOCK].float()) for v in range(0, out_w.shape[0], VOCAB_BLOCK)], -1
        )

    # ------------------------------------------------------------------ wide residual
    def _streams(self, h: torch.Tensor) -> torch.Tensor:
        return h.reshape(-1, self.S, self.H)

    def _read(self, h: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
        """RMSNorm(sum_s sigmoid(read_logit_s) stream_s); the factor rounded to the stream dtype first."""
        streams = self._streams(h)
        f = torch.sigmoid(read_logit.float()).to(streams.dtype).float()
        x = torch.einsum("s,tsh->th", f, streams.float()).to(self.dtype)
        return rms_norm(x, norm_w, self.eps, self.dtype)

    def _write(self, h: torch.Tensor, u: torch.Tensor, conn: str, w: dict) -> torch.Tensor:
        streams = self._streams(h)
        write = 2.0 * torch.sigmoid(w[f"{conn}.writer.write_logit"].float())
        retention = 1.0 - self.max_forget * torch.sigmoid(-w[f"{conn}.writer.discount.retention_logit"].float())
        out = streams.float() * retention[:, None] + u.float().unsqueeze(-2) * write[:, None]
        return out.to(streams.dtype).reshape(h.shape)

    # ------------------------------------------------------------------ FFN
    def _mlp(self, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        return lin(clamped_relu2(lin(x, w1), self.clamp), w2)

    def _router(self, w: dict, sc: torch.Tensor) -> torch.Tensor:
        """Dense routing weights [S, E] fp32: sigmoid scores of the top-k (selected on logit + bias), renormalised
        and scaled by routed_scaling_factor; zero elsewhere."""
        logits = F.linear(sc.float(), w["gate.weight"].float())
        scores = torch.sigmoid(logits)
        bias = w["router_biases"]
        keys = logits + bias if self.bias_space == "logit" else scores + bias
        ids = torch.topk(keys, k=self.top_k, dim=-1).indices
        wt = scores.gather(1, ids)
        wt = wt / wt.sum(-1, keepdim=True) * self.routed_scale
        return torch.zeros_like(scores).scatter_(1, ids, wt)

    def _experts(self, w: dict, z: torch.Tensor, r: torch.Tensor, *, observe=None) -> torch.Tensor:
        """sum_k weight_k * expert_k(z) over the selected experts, fp32 [S, latent]."""
        ex = w["experts"]
        r = r.float()
        sel = r != 0
        acc = torch.zeros(z.shape, dtype=torch.float32)
        e_ids, rows = sel.t().nonzero(as_tuple=True)  # by expert, then row (ascending)
        if e_ids.numel() == 0:
            return acc
        counts = torch.bincount(e_ids, minlength=self.n_experts).tolist()
        off = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            rr = rows[off : off + n]
            off += n
            npad = -(-n // EXPERT_PAD) * EXPERT_PAD
            zin = z.new_zeros(npad, z.shape[1])
            zin[:n] = z[rr]
            pre = lin(zin, ex.weight(e, "w1"))
            hdn = clamped_relu2(pre, self.clamp)
            y = lin(hdn, ex.weight(e, "w2"))[:n]
            weighted = y.float() * r[rr, e, None]
            if observe is not None:
                observe(e, rr, pre[:n], hdn[:n], weighted)
            acc.index_add_(0, rr, weighted)
        return acc

    # ------------------------------------------------------------------ GDP linear attention
    def gdp_inputs(self, w: dict, ctx: Ctx, x: torch.Tensor):
        """Project and convolve a chunk. Return unnormalized Q/K and pre-sigmoid beta."""
        st: GDPState = ctx.state
        if ctx.start == 0:
            st.reset()
        T, dt = x.shape[0], self.dtype
        a = "attention."
        qkv = torch.cat([lin(x, w[a + "wq.weight"]), lin(x, w[a + "wk.weight"]), lin(x, w[a + "wv.weight"])], -1)
        qkv = qkv.to(dt)
        # depthwise causal conv (kernel 4, no bias) over [conv_state; chunk], tap K-1 on the newest input
        full = torch.cat([st.conv.t().to(qkv.dtype), qkv], 0).float()  # [K-1+T, C]
        cw = w["conv_w"].float()  # [C, K]
        conv = full[0:T] * cw[:, 0]
        for j in range(1, self.kernel):
            conv = conv + full[j : j + T] * cw[:, j]
        st.conv.copy_(full[-(self.kernel - 1) :].t())
        conv = F.silu(conv).to(dt)
        q, k, v = conv.split([self.q_dim, self.k_dim, self.v_dim], -1)
        g = -torch.exp(w[a + "decay.A_log"].float()) * F.softplus(
            lin(x, w[a + "w_decay.weight"]).float() + w[a + "decay.dt_bias"].float()
        )
        if self.lower_bound is not None:
            g = g.clamp_min(self.lower_bound)
        beta = lin(x, w[a + "w_beta.weight"]).float().reshape(T, self.nv, self.nh)
        return (
            q.reshape(T, self.nk, self.dk),
            k.reshape(T, self.nk, self.nh, self.dk),
            v.reshape(T, self.nv, self.nh, self.dv).float(),
            g,
            beta,
        )

    def _gdp(self, w: dict, ctx: Ctx, x: torch.Tensor) -> torch.Tensor:
        T, dt, a, st = x.shape[0], self.dtype, "attention.", ctx.state
        q, k, v, g, beta_logits = self.gdp_inputs(w, ctx, x)
        beta = beta_logits.sigmoid()
        q = l2norm(q.reshape(T, self.nk, self.dk), self.l2_eps).to(dt).float() * self.dk**-0.5
        k = l2norm(k.reshape(T, self.nk, self.nh, self.dk), self.l2_eps).to(dt).float()
        o = self._delta_product(st.rec, q, k, v, torch.exp(g), beta).to(dt)  # [T, nv, dv]
        gate = lin(x, w[a + "wo_gate.weight"]).float().reshape(T, self.nv, self.dv)
        y = o.float() * F.silu(gate)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (y.reshape(T, self.nv * self.dv) * w[a + "o_norm.weight"].float()).to(dt)
        return lin(y, w[a + "wo.weight"])

    def _delta_product(self, S, q, k, v, decay, beta) -> torch.Tensor:
        """Token-by-token gated DeltaProduct recurrence on S [nv, dv, dk] (fp32, updated in place):
        S <- decay_t S; for j: S <- S + beta_j (v_j - S k_j) k_j^T; o_t = S q_t."""
        T = q.shape[0]
        k = k.permute(0, 2, 1, 3).contiguous()  # [T, nh, nv, dk]
        v = v.permute(0, 2, 1, 3).contiguous()  # [T, nh, nv, dv]
        beta = beta.permute(0, 2, 1).contiguous().unsqueeze(-1)  # [T, nh, nv, 1]
        qc = q.unsqueeze(-1).contiguous()  # [T, nv, dk, 1]
        dcy = decay[:, :, None, None].contiguous()
        out = torch.empty(T, self.nv, self.dv)
        for t in range(T):
            S.mul_(dcy[t])
            for j in range(self.nh):
                kj = k[t, j]
                pred = torch.bmm(S, kj.unsqueeze(-1)).squeeze(-1)
                u = (v[t, j] - pred).mul_(beta[t, j])
                S.baddbmm_(u.unsqueeze(-1), kj.unsqueeze(1))
            out[t] = torch.bmm(S, qc[t]).squeeze(-1)
        return out

    # ------------------------------------------------------------------ DSA sparse MQA
    def _blocks(self, start: int, T: int):
        """Query row blocks [r0, r1) (chunk-relative), cut at absolute multiples of ROW_BLOCK."""
        r0 = 0
        while r0 < T:
            p = start + r0
            r1 = min(T, (p // ROW_BLOCK + 1) * ROW_BLOCK - start)
            yield r0, r1
            r0 = r1

    def _indexer(self, w: dict, ctx: Ctx, x: torch.Tensor) -> torch.Tensor:
        """Top-k key positions per query, int32 [S, index_topk], ascending, -1 padded: every causal position while
        a query sees at most index_topk keys, else the index_topk best of sum_h w_h relu(q_h . k)."""
        st: DSAState = ctx.state
        T, start = x.shape[0], ctx.start
        end = start + T
        a = "attention.indexer."
        k = layer_norm(lin(x, w[a + "wk.weight"]), w[a + "k_norm.weight"], w[a + "k_norm.bias"], self.ix_eps)
        st.index_key[start:end] = fp8_roundtrip(k, 1e-10) if self.fp8_index else k.float()
        pos = torch.arange(start, end)
        top = torch.full((T, self.topk), -1, dtype=torch.int32)
        ar = torch.arange(self.topk, dtype=torch.int32)
        dense_rows = (pos < self.topk).nonzero().flatten()  # position p sees p + 1 <= index_topk keys
        if dense_rows.numel():
            p = pos[dense_rows, None].to(torch.int32)
            top[dense_rows] = torch.where(ar[None] <= p, ar[None].expand(len(dense_rows), -1), torch.full_like(p, -1))
        first = int(dense_rows.numel())  # rows [first, T) select by score
        scores = None  # the per-key scores the top-k ranked ([T, end], -inf where masked and on dense rows): the
        # component gate uses them to treat keys tied with the k-th score as interchangeable (ReLU'd scores tie at 0)
        if first < T:
            if ctx.extra.get("record_scores", False):
                scores = torch.full((T, end), float("-inf"))
            xs = x[first:]
            qn = layer_norm(xs, w[a + "q_input_norm.weight"], w[a + "q_input_norm.bias"], self.ix_eps)
            qi = lin(qn, w[a + "wq_b.weight"]).float().reshape(-1, self.ix_heads, self.ix_dim)
            if self.fp8_index:
                qi = fp8_roundtrip(qi, 1e-10)
            wi = lin(xs, w[a + "weights_proj.weight"]).float() * (self.ix_dim**-0.5 * self.ix_heads**-0.5)
            for r0, r1 in self._blocks(start + first, T - first):
                p0, p1 = start + first + r0, start + first + r1  # absolute query positions [p0, p1)
                kk = st.index_key[:p1]
                b = r1 - r0
                sc = torch.matmul(qi[r0:r1].reshape(b * self.ix_heads, self.ix_dim), kk.t())
                sc = sc.view(b, self.ix_heads, p1).relu_().mul_(wi[r0:r1, :, None]).sum(1)  # [b, p1]
                causal = torch.arange(p1)[None, :] <= torch.arange(p0, p1)[:, None]
                sc = sc.masked_fill_(~causal, float("-inf"))
                if scores is not None:
                    scores[first + r0 : first + r1, :p1] = sc
                idx = stable_topk(sc, self.topk)
                top[first + r0 : first + r1] = idx.to(torch.int32)
        if scores is not None:
            ctx.extra["index_scores"] = scores
        return top

    def _mqa(self, w: dict, ctx: Ctx, x: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        """softmax(q k^T / sqrt(head_dim)) v over each query's selected keys; one shared K/V head, no RoPE."""
        st: DSAState = ctx.state
        T, start = x.shape[0], ctx.start
        end = start + T
        a = "attention."
        q = lin(x, w[a + "wq.weight"]).reshape(T, self.n_heads, self.head_dim).float()
        st.key[start:end] = lin(x, w[a + "wk.weight"]).float()
        st.value[start:end] = lin(x, w[a + "wv.weight"]).float()
        if self.fp8_kv:
            for storage in (st.key, st.value):
                storage[start:end] = fp8_roundtrip(storage[start:end])
        top = top.long()
        out = torch.empty(T, self.n_heads, self.v_head_dim)
        scale = self.head_dim**-0.5
        for r0, r1 in self._blocks(start, T):
            idx = top[r0:r1]
            width = int((idx >= 0).sum(-1).max())  # ids are left-packed: columns past this are all padding
            idx = idx[:, :width]
            valid = idx >= 0
            safe = idx.clamp_min(0)
            ks, vs = st.key[safe], st.value[safe]  # [b, width, D]
            s = torch.bmm(q[r0:r1], ks.transpose(1, 2)) * scale  # [b, heads, width]
            s = s.masked_fill_(~valid[:, None, :], float("-inf"))
            out[r0:r1] = torch.bmm(torch.softmax(s, -1), vs)
        return lin(out.to(self.dtype).reshape(T, self.n_heads * self.v_head_dim), w[a + "wo.weight"])
