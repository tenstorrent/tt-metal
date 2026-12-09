# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-VL prefill on one (1, 4) Blackhole column: host embeddings + mRoPE, device vision tower, paged text prefill.

`ColumnPrefill.prefill()` fills the paged KV cache for one request and returns the last-row logits; `kv_host()` reads
that request's K/V back in the HF cache layout ([layers, n, kv_heads, head_dim], K post k_norm + mRoPE in HF
rotate-half order) for a decoder that takes a host KV hand-off.
"""
import time
from types import SimpleNamespace

import torch

import ttnn
from models.demos.qwen3_vl.tt.common import PagedAttentionConfig
from models.demos.qwen3_vl.tt.generator import Generator
from models.demos.qwen3_vl.tt.model import Transformer
from models.ttt_compat.tt.load_checkpoints import convert_rope_style_hf_to_meta
from models.ttt_compat.tt.model_config import (
    DecodersPrecision,
    MathFidelitySetting,
    ModelArgs,
    ModelOptimizations,
    OpGroup,
    PrecisionSetting,
    TensorGroup,
)

BLOCK = 64


def column_profile(model_name):
    """BFP8 weights, HiFi2 fp32-acc projections, HiFi4 SDPA, BF16 KV cache (the 9B column recipe)."""
    return ModelOptimizations(
        {
            "TensorPrecision": {
                TensorGroup.FF1_FF3: PrecisionSetting.BFP8,
                TensorGroup.FF2: PrecisionSetting.BFP8,
                TensorGroup.WQKV: PrecisionSetting.BFP8,
                TensorGroup.WO: PrecisionSetting.BFP8,
                TensorGroup.KV_CACHE: PrecisionSetting.BF16,
            },
            "OpFidelity": {
                OpGroup.LI_FF1_FF3: MathFidelitySetting.HIFI2,
                OpGroup.LI_FF2: MathFidelitySetting.HIFI2,
                OpGroup.LI_QKV_PREFILL: MathFidelitySetting.HIFI2,
                OpGroup.LI_O_PREFILL: MathFidelitySetting.HIFI2,
                OpGroup.SDPA_PREFILL: MathFidelitySetting.HIFI4,
                OpGroup.LI_QKV_DECODE: MathFidelitySetting.HIFI2,
                OpGroup.LI_O_DECODE: MathFidelitySetting.HIFI2,
                OpGroup.SDPA_DECODE: MathFidelitySetting.HIFI4,
            },
        }
    )


def make_profile(name):
    """`accuracy` (stock ttt_compat) or `column`; returns the callable ModelArgs takes as `optimizations`."""

    def f(model_args):
        n_layers, model_name = model_args.n_layers, model_args.model_name
        if name == "accuracy":
            return DecodersPrecision.accuracy(n_layers, model_name)
        inst = DecodersPrecision(n_layers, model_name, column_profile(model_name))
        inst.__name__ = "column"
        return inst

    return f


def make_exact(model):
    """HiFi4 fp32-acc RMSNorms (incl. q/k norms) and LM head. Returns the number of RMSNorms patched."""
    from models.common.rmsnorm import RMSNorm

    hifi4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    seen, n = set(), 0
    stack = [model]
    while stack:
        m = stack.pop()
        if id(m) in seen or not hasattr(m, "__dict__"):
            continue
        seen.add(id(m))
        if isinstance(m, RMSNorm):
            m.compute_kernel_config_hifi2 = hifi4
            n += 1
        for v in vars(m).values():
            if isinstance(v, (list, tuple)):
                stack.extend(x for x in v if hasattr(x, "__dict__"))
            elif (
                hasattr(v, "__dict__")
                and not isinstance(v, (ttnn.Tensor, torch.Tensor))
                and type(v).__module__.startswith("models")
            ):
                stack.append(v)
    model.lm_head.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    return n


def pad_len(n, q=0):
    """Prefill length bucket: next power of two (>= 128), or the next multiple of q when q > 0.

    Prefill reshapes rows into 512-row chunks in the MLP (Blackhole prefill_len_cutoff) and 1024-row chunks in the
    attention output above 1024, so lengths past 512 round to multiples of 512, and past 1024 to multiples of 1024.
    """
    if q:
        step = q if n <= 512 else (512 if n <= 1024 else 1024)
        return max(q, -(-n // step) * step)
    return max(128, 1 << (n - 1).bit_length())


def mrope_cos_sin(hf_text_config, position_ids, s_pad):
    """cos/sin [1, 1, s_pad, head_dim] (meta layout) from HF mRoPE position ids [3, S]; pad rows continue the text."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

    S = position_ids.shape[-1]
    nxt = position_ids.max() + 1
    pad = torch.arange(nxt, nxt + s_pad - S).expand(3, -1)
    pos = torch.cat([position_ids, pad], dim=-1)[:, None, :]  # [3, 1, s_pad]
    rot = Qwen3VLTextRotaryEmbedding(hf_text_config)
    cos, sin = rot(SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32), pos)
    return convert_rope_style_hf_to_meta(cos.unsqueeze(1), sin.unsqueeze(1))


def rope_index(hf_config, input_ids, mm_token_type_ids=None, image_grid_thw=None):
    """HF Qwen3-VL mRoPE position ids [3, S] and rope delta (next position - S) for one prompt."""
    import inspect

    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    kw = {}
    if "mm_token_type_ids" in inspect.signature(Qwen3VLModel.get_rope_index).parameters:
        if mm_token_type_ids is None:
            mm_token_type_ids = (input_ids == hf_config.image_token_id).int()
        kw["mm_token_type_ids"] = mm_token_type_ids.reshape(1, -1)
    # get_rope_index needs only the config and its sibling helpers: bind it to a config-only stand-in class.
    owner = type(
        "_RopeIndex",
        (),
        {
            k: getattr(Qwen3VLModel, k)
            for k in ("get_rope_index", "get_vision_position_ids")
            if hasattr(Qwen3VLModel, k)
        },
    )
    stand_in = owner()
    stand_in.config = hf_config
    pos, delta = stand_in.get_rope_index(
        input_ids=input_ids.reshape(1, -1),
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        **kw,
    )
    return pos[:, 0], int(torch.as_tensor(delta).reshape(-1)[0])


class ColumnPrefill:
    """One request at a time on a (1, 4) mesh: the KV cache keeps the last prefilled request (identity page table)."""

    def __init__(self, mesh_device, max_seq=8192, topology=None, vision=True, vision_dtype=ttnn.bfloat8_b):
        from models.demos.qwen3_vl.tt.model_config import VisionModelArgs

        self.mesh_device, self.max_seq = mesh_device, max_seq
        args = ModelArgs(
            mesh_device, instruct=True, max_batch_size=1, optimizations=make_profile("column"), max_seq_len=max_seq
        )
        if topology is not None:
            args.ccl_topology = lambda: topology
        args.use_qk_fused = False
        state_dict = args.load_state_dict()
        self.embed = state_dict["tok_embeddings.weight"].float().clone()
        self.model = Transformer(
            args=args,
            mesh_device=mesh_device,
            dtype=ttnn.bfloat8_b,
            state_dict=state_dict,
            weight_cache_path=args.weight_cache_path(ttnn.bfloat8_b),
            paged_attention_config=PagedAttentionConfig(block_size=BLOCK, max_num_blocks=max_seq // BLOCK),
        )
        del state_dict
        make_exact(self.model)
        self.args = args
        self.kv_cache = [layer.attention.layer_past for layer in self.model.layers]
        self.gen = Generator(self.model, args, mesh_device)
        self.page_table = torch.arange(max_seq // BLOCK, dtype=torch.int32).reshape(1, -1)
        self.hf_config = args.hf_config
        self.text_config = getattr(self.hf_config, "text_config", self.hf_config)
        self.composer = ttnn.ConcatMeshToTensor(mesh_device, dim=-1)
        self.vision = None
        if vision:
            from transformers import Qwen3VLForConditionalGeneration

            from models.demos.qwen3_vl.tt.common import get_hf_visual
            from models.demos.qwen3_vl.tt.model import DropInVisionTransformer

            hf = Qwen3VLForConditionalGeneration.from_pretrained(args.CKPT_DIR, dtype=torch.float32)
            hf_visual = get_hf_visual(hf).eval()
            del hf
            vargs = VisionModelArgs(
                mesh_device,
                max_batch_size=1,
                max_seq_len=max_seq * 4,
                optimizations=DecodersPrecision.accuracy(self.hf_config.vision_config.depth, args.CKPT_DIR),
            )
            if topology is not None:
                vargs.ccl_topology = lambda: topology
            self.vision = DropInVisionTransformer(hf_visual, vargs, dtype=vision_dtype)

    def _to_dev(self, t, dim):
        return ttnn.from_torch(
            t.to(torch.bfloat16),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, dims=(None, dim), mesh_shape=self.args.cluster_shape),
        )

    def prefill(self, input_ids, n=None, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None, q=128):
        """Prefill rows [0, n) of the prompt (default all). Returns (logits of row n-1 [V] fp32, rope_delta, info).

        Positions and the rope delta come from the whole prompt (HF get_rope_index), so a decoder can continue at
        row n with RoPE position n + rope_delta.
        """
        t0 = time.perf_counter()
        ids = input_ids.reshape(-1)
        n = ids.shape[0] if n is None else n
        pos, delta = rope_index(self.hf_config, ids, mm_token_type_ids, image_grid_thw)
        s_pad = pad_len(n, q)
        assert s_pad <= self.max_seq, f"{n} rows pad to {s_pad} > {self.max_seq}"
        x = self.embed[ids[:n]]
        ds_tt, info = None, {"n": n, "s_pad": s_pad}
        if pixel_values is not None:
            img = ids == self.hf_config.image_token_id
            tt_img, tt_ds = self.vision.forward(pixel_values.float(), image_grid_thw)  # per image
            emb = ttnn.to_torch(tt_img, mesh_composer=self.composer).float()
            ds = [ttnn.to_torch(t, mesh_composer=self.composer).float() for t in tt_ds]
            assert int(img.sum()) == emb.shape[0], f"{int(img.sum())} image tokens vs {emb.shape[0]} embeds"
            img = img[:n]
            x[img] = emb[: int(img.sum())]
            ds_tt = []
            for d in ds:
                full = torch.zeros(s_pad, x.shape[-1])
                full[:n][img] = d[: int(img.sum())]
                ds_tt.append(self._to_dev(full, 1))
            info["n_image_tokens"] = int(img.sum())
            info["vision_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        x = torch.cat([x, torch.zeros(s_pad - n, x.shape[-1])])
        cos, sin = mrope_cos_sin(self.text_config, pos[:, :n], s_pad)
        pt = self.gen._ttt_generator._get_prefill_user_page_table(self.page_table, self.kv_cache, n)
        logits = self.gen.prefill_forward_single_user_text(
            self._to_dev(x.unsqueeze(0), 2),
            page_table=pt,
            user_id=0,
            last_token_idx=n - 1,
            rot_mats=(cos, sin),
            kv_cache=self.kv_cache,
            deepstack_visual_embeds=ds_tt,
        )
        info["text_s"] = time.perf_counter() - t1  # the logits read back to host, so the device is done
        return logits.float().reshape(-1), delta, info

    def kv_host(self, n):
        """K, V of rows [0, n) as bf16 [layers, n, kv_heads, head_dim] in HF layout (K un-permuted from meta pairs).

        Each of K and V is gathered on device (every layer's first blocks, concatenated) and read back once.
        """
        nb = -(-n // BLOCK)
        cat = ttnn.ConcatMeshToTensor(self.mesh_device, dim=1)
        out = []
        for which in (0, 1):
            parts = []
            for kv in self.kv_cache:
                t = kv[which]
                parts.append(ttnn.slice(t, [0, 0, 0, 0], [nb, t.shape[1], t.shape[2], t.shape[3]]))
            joined = ttnn.concat(parts, dim=0)  # [layers * nb, local kv heads, BLOCK, hd] per chip
            for t in parts:
                ttnn.deallocate(t)
            h = ttnn.to_torch(joined, mesh_composer=cat)  # [layers * nb, kv_heads, BLOCK, hd]
            ttnn.deallocate(joined)
            L = len(self.kv_cache)
            h = h.reshape(L, nb, h.shape[1], BLOCK, h.shape[-1]).permute(0, 1, 3, 2, 4)
            out.append(h.reshape(L, nb * BLOCK, h.shape[3], h.shape[4])[:, :n])
        k, v = out
        k = torch.cat([k[..., 0::2], k[..., 1::2]], dim=-1)  # meta interleaved pairs -> HF rotate-half
        return k.to(torch.bfloat16).contiguous(), v.to(torch.bfloat16).contiguous()
