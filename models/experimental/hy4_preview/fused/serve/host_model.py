# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A host model with the ``DecodeModel`` interface (decode_loop.py) over the pure-torch reference
(``models/experimental/hy4_preview/reference``), fp32, on the first ``layers`` layers of the real checkpoint with the
real embedding, stream-collapsing head, final norm and LM head. CPU only; no device, no ttnn, no transformers.

What it is for: proving the serving path (template, token ids, positions, rows, stop conditions, detokenising) on a
real forward function. A stack cut to a few layers is NOT the model: its text is not meant to make sense. The whole
78 layers run at about 10 s per token on this host (REFERENCE_HEALTH.md: 3,865 s for an 83-token prompt and 350
tokens), which a prompt fed one token per pass cannot afford.

A pass runs the active rows one after another; a row is the reference's own decode step per layer
(``reference/attention_decode.py`` ``Hy4AttentionDecode.step``: the token's latent and index key appended to the row's
cache, the indexer's selection on a full layer, the picks of the full layer below on a shared one, attention over the
selected rows), iHC around both sublayers, the FFN / MoE, then the head on the row's streams and an argmax.

``reference_logits`` / ``reference_generate`` are the comparison: the reference's PREFILL form
(``reference/decoder.py`` ``Hy4DecoderStack``: the whole sequence at once, dense causal attention, no cache, no
indexer; exact up to 2,048 tokens) on the same weights. They share no state with the rows.

RoPE: the checkpoint's pairing is "interleaved" (REFERENCE_HEALTH.md); the reference reads ``HY4_ROPE_PAIRING`` at
every call, so this module sets it for the process and refuses a process that asks for another one.

Memory: the routed experts stay BF16 as stored (memory-mapped, 19 GB of page cache per MoE layer) and an expert is
cast to fp32 when a token picks it (the arithmetic is the fp32 reference's: BF16 -> fp32 is exact); the casts are
kept for the ``expert_cache`` most recently used experts (150 MB each).
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import time
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from models.experimental.hy4_preview.checkpoint import checkpoint
from models.experimental.hy4_preview.reference import hf_harness
from models.experimental.hy4_preview.reference.attention import ROPE_PAIRING_ENV, configs, rms_norm
from models.experimental.hy4_preview.reference.attention_decode import DecodeCache, Hy4AttentionDecode
from models.experimental.hy4_preview.reference.decoder import Hy4DecoderLayer, Hy4DecoderStack
from models.experimental.hy4_preview.reference.ihc import IHCHead, ihc_expand
from models.experimental.hy4_preview.reference.indexer import Hy4Indexer, full_layers, picks_source
from models.experimental.hy4_preview.reference.lm_head import Hy4LMHead, LMHeadConfig

_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
EXPERT_NAMES = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")


class _Shards:
    """Tensors of the checkpoint memory-mapped in their stored dtype (safetensors: 8-byte header length, a JSON
    header with dtype / shape / data_offsets per tensor, then the data)."""

    def __init__(self, root: Path):
        self.root = root
        self.weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self._open = {}

    def tensor(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        if shard not in self._open:
            f = open(self.root / shard, "rb")
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
            self._open[shard] = (mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), header, 8 + n)
        mm, header, base = self._open[shard]
        info = header[name]
        dtype = _DTYPES[info["dtype"]]
        begin, end = info["data_offsets"]
        count = 1
        for d in info["shape"]:
            count *= d
        assert end - begin == count * torch.empty(0, dtype=dtype).element_size(), (name, info)
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the buffer is read-only; nothing here writes to it
            return torch.frombuffer(mm, dtype=dtype, count=count, offset=base + begin).view(info["shape"])


class HostDecodeModel:
    def __init__(
        self,
        layers: int = 2,
        rows: int = 8,
        max_positions: int = 2048,
        model_dir: Optional[str] = None,
        threads: int = 16,
        expert_cache: int = 48,
    ):
        pairing = os.environ.setdefault(ROPE_PAIRING_ENV, "interleaved")
        assert pairing == "interleaved", f"{ROPE_PAIRING_ENV}={pairing!r}: this checkpoint is interleaved"
        assert max_positions <= 2048, "the prefill-form comparison is exact up to index_topk = 2048 tokens only"
        torch.set_num_threads(int(threads))
        t0 = time.perf_counter()
        self.rows, self.max_positions, self.num_layers = int(rows), int(max_positions), int(layers)
        self.root = hf_harness.model_dir(model_dir)
        # the reference configured for the checkpoint it reads (latent eps 1e-5 on tencent/Hy4, 1e-6 on the preview)
        self.configs = configs(checkpoint(self.root))
        self.cfg = self.configs.decoder
        with torch.no_grad():
            self._load(expert_cache)
        self._caches = [None] * self.rows
        self.passes = 0
        self.step_s = 0.0
        self.load_s = time.perf_counter() - t0

    def _load(self, expert_cache: int) -> None:
        self._shards = _Shards(self.root)
        self._experts = OrderedDict()  # (layer, expert) -> (gate_up fp32, down fp32)
        self._expert_cache = int(expert_cache)
        self.expert_casts = 0

        def tensors(names):
            return hf_harness.checkpoint_tensors(names, str(self.root), torch.float32)

        self.embedding = self._shards.tensor("model.embed_tokens.weight")  # stored dtype; a row is cast when read
        self.types = full_layers(self.num_layers)
        self.source = picks_source(self.types)
        self.layers, self.decode = [], []
        for index in range(self.num_layers):
            dense = self.cfg.is_dense(index)
            layer = Hy4DecoderLayer(self.cfg, dense, init=False).eval()
            prefix = f"model.layers.{index}."
            names = [n for n in layer.parameter_names if n not in EXPERT_NAMES]
            for name, value in zip(names, tensors([prefix + n for n in names])):
                layer.load_one(name, value)
            if not dense:
                self._lazy_experts(layer, index)
            indexer = None
            if self.types[index] == "full":
                indexer = Hy4Indexer(self.configs.indexer).eval()
                inames = list(Hy4Indexer.CHECKPOINT_NAMES.values())
                values = tensors([f"{prefix}self_attn.indexer.{n}" for n in inames])
                indexer.load_weights(dict(zip(inames, values)))
            self.layers.append(layer)
            self.decode.append(Hy4AttentionDecode(layer.self_attn, indexer))
        fn, base, scale, norm_w, head_w = tensors(
            ["model.hc_head.hc_head_fn", "model.hc_head.hc_head_base", "model.hc_head.hc_head_scale",
             "model.norm.weight", "lm_head.weight"]
        )  # fmt: skip
        self.hc_head = IHCHead(self.cfg.ihc).eval()
        self.hc_head.fn.copy_(fn), self.hc_head.base.copy_(base), self.hc_head.scale.copy_(scale.reshape(1))
        self.lm = Hy4LMHead(LMHeadConfig(), init=False).eval()
        self.lm.norm_weight.copy_(norm_w)
        self.lm.weight = torch.nn.Parameter(head_w, requires_grad=False)
        self.stack = Hy4DecoderStack(self.cfg, 0)  # the prefill form over the SAME layer objects
        self.stack.layers = torch.nn.ModuleList(self.layers)

    # ---- weights -------------------------------------------------------------------------------------------------
    def _lazy_experts(self, layer: Hy4DecoderLayer, index: int) -> None:
        """The layer's routed experts stay in the shards; ``mlp.expert`` casts the one it is asked for."""
        mlp = layer.mlp
        gate_up = self._shards.tensor(f"model.layers.{index}.mlp.experts.gate_up_proj")
        down = self._shards.tensor(f"model.layers.{index}.mlp.experts.down_proj")
        assert gate_up.shape == mlp.gate_up_proj.shape and down.shape == mlp.down_proj.shape
        # the two fp32 parameters are never read: drop their (untouched) storage
        mlp.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        mlp.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)

        def expert(x: torch.Tensor, e: int) -> torch.Tensor:
            key = (index, int(e))
            hit = self._experts.get(key)
            if hit is None:
                hit = (gate_up[e].float(), down[e].float())
                self.expert_casts += 1
                self._experts[key] = hit
                while len(self._experts) > self._expert_cache:
                    self._experts.popitem(last=False)
            else:
                self._experts.move_to_end(key)
            return F.linear(mlp.swiglu(F.linear(x, hit[0])), hit[1])

        mlp.expert = expert

    def embed(self, ids: Sequence[int]) -> torch.Tensor:
        return self.embedding[torch.as_tensor(list(ids), dtype=torch.long)].float()

    def head(self, streams: torch.Tensor) -> torch.Tensor:
        """streams [S, n, hidden] -> logits [S, vocab]."""
        return self.lm(self.hc_head(streams.unsqueeze(0))[0])

    # ---- the DecodeModel interface ---------------------------------------------------------------------------------
    supports_logits = True
    supports_rewind = True

    @classmethod
    def on_mesh(cls, mesh_device, **kw):
        """The model "on" a mesh the caller opened: the host model has no use for one and keeps it as ``mesh``."""
        model = cls(**kw)
        model.mesh = mesh_device
        return model

    def reset_row(self, row: int, keep: int = 0) -> None:
        """keep = 0: the row starts empty. keep = k: the row keeps its first k positions (every layer's cache is cut
        to k rows) and its next position is k."""
        if keep:
            caches = self._caches[row]
            assert caches is not None and 0 < keep <= len(caches[0]), (row, keep)
            for cache in caches:
                cache.latent = cache.latent[:keep].clone()
                if cache.index_keys is not None:
                    cache.index_keys = cache.index_keys[:keep].clone()
            return
        a, ix = self.cfg.attention, self.configs.indexer
        self._caches[row] = [
            DecodeCache(torch.zeros(0, a.latent_dim), torch.zeros(0, ix.head_dim) if kind == "full" else None)
            for kind in self.types
        ]

    def _row_step(self, row: int, token: int, position: int) -> torch.Tensor:
        """The row's logits [vocab] for the token at ``position``."""
        caches = self._caches[row]
        assert caches is not None, f"row {row} is stepped before its first reset"
        assert position == len(caches[0]), f"row {row}: position {position}, the row holds {len(caches[0])} tokens"
        x = ihc_expand(self.embed([token]).unsqueeze(0), self.cfg.ihc.n)  # [1, 1, n, hidden]
        picked = {}
        for index, (layer, decode) in enumerate(zip(self.layers, self.decode)):
            h, post = layer.hc_attn.hc_pre(x)
            xn = rms_norm(h[0], layer.input_layernorm, self.cfg.norm_eps)
            if decode.is_full:
                out = decode.step(xn, caches[index], position=position)
                picked[index] = (out.picks, out.valid)
            else:
                picks, valid = picked[self.source[index]]
                out = decode.step(xn, caches[index], picks=picks, valid=valid, position=position)
            x = layer.hc_attn.hc_post(out.out.unsqueeze(0), x, post)
            h, post = layer.hc_mlp.hc_pre(x)
            x = layer.hc_mlp.hc_post(layer.mlp_sublayer(h[0]).unsqueeze(0), x, post)
        return self.head(x[0])[0]

    @torch.no_grad()
    def step(self, tokens, positions, want_logits: bool = False):
        """One pass. Returns the ids; with ``want_logits`` (ids, logits [rows, vocab] fp32, zeros on idle rows)."""
        assert len(tokens) == self.rows and len(positions) == self.rows
        t0 = time.perf_counter()
        out = [None] * self.rows
        logits = torch.zeros(self.rows, self.lm.cfg.vocab_size) if want_logits else None
        for row, (token, position) in enumerate(zip(tokens, positions)):
            if token is not None:
                assert position < self.max_positions, (row, position)
                row_logits = self._row_step(row, int(token), int(position))
                out[row] = int(row_logits.argmax())
                if want_logits:
                    logits[row] = row_logits
        self.passes += 1
        self.step_s += time.perf_counter() - t0
        return (out, logits) if want_logits else out

    # ---- the comparison: the reference's prefill form on the same weights ------------------------------------------
    @torch.no_grad()
    def reference_logits(self, ids: Sequence[int]) -> torch.Tensor:
        """Logits [S, vocab] of the whole sequence at once: dense causal attention, no cache, no indexer."""
        return self.head(self.stack(self.embed(ids)))

    @torch.no_grad()
    def reference_next(self, ids: Sequence[int]) -> int:
        streams = self.stack(self.embed(ids))
        return int(self.head(streams[-1:])[0].argmax())

    def reference_generate(self, ids: Sequence[int], max_new: int, eos_id: Optional[int] = None) -> list:
        """Greedy generation, the whole sequence run again for every new token. Returns the new ids (EOS included
        when it ends the text)."""
        ids, out = list(ids), []
        for _ in range(max_new):
            token = self.reference_next(ids)
            out.append(token)
            if token == eos_id:
                break
            ids.append(token)
        return out
