# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Selective CPU reads from the official GLM-5.4 BF16 and MXFP8 checkpoints."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from models.demos.deepseek_v3_d_p.utils.checkpoint import checkpoint_keys, load_tensors


class GLM54Checkpoint:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        config = json.loads((self.path / "config.json").read_text())
        quant = config.get("quantization_config")
        is_bf16 = quant is None and config.get("text_config", {}).get("dtype") == "bfloat16"
        is_mxfp8 = isinstance(quant, dict) and (
            quant.get("quant_method"),
            quant.get("scale_fmt"),
            quant.get("weight_block_size"),
        ) == ("mxfp8", "ue8m0", [1, 32])
        if config.get("model_type") != "glm_loop" or not (is_bf16 or is_mxfp8):
            raise ValueError(f"Expected a GLM-5.4 BF16 or MXFP8 (1 x 32, UE8M0) checkpoint at {self.path}")
        self.config = config["text_config"]
        self.quantization_config = quant
        self.keys = checkpoint_keys(self.path)
        if is_bf16 and any(key.endswith("_scale_inv") for key in self.keys):
            raise ValueError(f"Unexpected quantization scales in GLM-5.4 BF16 checkpoint at {self.path}")

    def _source_files(self) -> set[str]:
        index = self.path / "model.safetensors.index.json"
        return {"config.json", index.name, *json.loads(index.read_text())["weight_map"].values()}

    def _digest(self, name: str) -> str:
        path = self.path / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def generation(self) -> dict:
        """Bind a cache to the contents of config, index and all shards, with cheap local generation checks."""
        names = sorted(self._source_files())
        files = {}
        for name in names:
            stat = (self.path / name).stat()
            files[name] = [stat.st_ino, stat.st_ctime_ns, stat.st_size]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, digest in zip(names, pool.map(self._digest, names)):
                files[name].append(digest)
        return {"version": 1, "filesystem": os.statvfs(self.path).f_fsid, "files": files}

    def assert_generation(self, record: dict) -> None:
        """Check file generations on the same mount; verify content hashes on copied snapshots."""
        if record.get("version") != 1 or set(record.get("files", {})) != self._source_files():
            raise ValueError("GLM-5.4 checkpoint files differ from the prepared cache")
        same_fs = record["filesystem"] == os.statvfs(self.path).f_fsid
        changed = []
        for name, (inode, ctime, size, _) in record["files"].items():
            stat = (self.path / name).stat()
            if stat.st_size != size:
                raise ValueError(f"GLM-5.4 checkpoint {name} differs from the prepared cache")
            if not same_fs or (stat.st_ino, stat.st_ctime_ns) != (inode, ctime):
                changed.append(name)
        # A copied checkpoint can retain the download metadata and original mtime even if
        # bytes have since changed. Only actual digests establish cross-filesystem equivalence.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, digest in zip(changed, pool.map(self._digest, changed)):
                if digest != record["files"][name][3]:
                    raise ValueError(f"GLM-5.4 checkpoint {name} differs from the prepared cache")

    def tensors(self, names: dict[str, str], *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Preserve native dtypes unless a cast is requested. Only MXFP8 weights need scales."""
        if self.quantization_config is None:
            weights = load_tensors(self.path, names)
            for alias, key in names.items():
                weight = weights[alias]
                # The BF16 release keeps the MoE router correction biases in FP32.
                is_router_bias = key.endswith(".gate.e_score_correction_bias") and weight.dtype == torch.float32
                if weight.dtype != torch.bfloat16 and not is_router_bias:
                    raise ValueError(f"{key}: unexpected {weight.dtype} in GLM-5.4 BF16 checkpoint")
                if dtype is not None:
                    weights[alias] = weight.to(dtype)
            return weights

        scales = {
            alias + "_scale_inv": key + "_scale_inv" for alias, key in names.items() if key + "_scale_inv" in self.keys
        }
        raw = load_tensors(self.path, names | scales)
        result = {}
        for alias, key in names.items():
            weight = raw.pop(alias)
            scale = raw.pop(alias + "_scale_inv", None)
            if weight.dtype == torch.float8_e4m3fn:
                if (
                    weight.ndim != 2
                    or weight.shape[1] % 32
                    or scale is None
                    or scale.dtype != torch.uint8
                    or scale.shape != (weight.shape[0], weight.shape[1] // 32)
                ):
                    raise ValueError(f"{key}: expected one UE8M0 byte per row and group of 32 FP8 values")
                # UE8M0 encodes exponent + 127; 0xff is NaN.
                factors = torch.exp2(scale.float() - 127).masked_fill_(scale == 255, float("nan"))
                weight = (
                    (weight.float().view(*scale.shape, 32) * factors.unsqueeze(-1))
                    .view_as(weight)
                    .to(dtype or torch.bfloat16)
                )
            elif scale is not None:
                raise ValueError(f"{key}: unexpected MXFP8 scales for {weight.dtype}")
            elif dtype is not None:
                weight = weight.to(dtype)
            result[alias] = weight
        return result

    def nonrouted_weights(self, layer_idx: int) -> dict[str, torch.Tensor]:
        base = f"model.language_model.layers.{layer_idx}.mlp."
        return self.tensors(
            {
                "router_weight": base + "gate.weight",
                "router_bias": base + "gate.e_score_correction_bias",
                **{p: base + f"shared_experts.{p}_proj.weight" for p in ("gate", "up", "down")},
            },
            dtype=torch.float32,
        )

    def layer(self, layer_idx: int) -> dict:
        """Read a decoder or MTP layer in the shared TtPrefillBlock writer's layout."""
        prefix = f"model.language_model.layers.{layer_idx}."
        attn = prefix + "self_attn."
        attention = {
            name + ".weight": attn + name + ".weight"
            for name in (
                "q_a_proj",
                "q_a_layernorm",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_a_layernorm",
                "kv_b_proj",
                "o_proj",
            )
        }
        # The shared writer also has a cache-only path that uses placeholders. Request the
        # required keys explicitly so a malformed checkpoint can never select that path.
        if layer_idx == self.config["num_hidden_layers"] or self.config["indexer_types"][layer_idx] == "full":
            for name in ("wq_b", "wk", "k_norm", "weights_proj"):
                attention[f"indexer.{name}.weight"] = attn + f"indexer.{name}.weight"
            attention["indexer.k_norm_bias.weight"] = attn + "indexer.k_norm.bias"
        layer = self.tensors(
            {
                "attn_norm_weight": prefix + "input_layernorm.weight",
                "ffn_norm_weight": prefix + "post_attention_layernorm.weight",
            }
        )
        layer["mla_weights"] = self.tensors(attention)
        mlp = prefix + "mlp."
        projections = ("gate_proj", "up_proj", "down_proj")
        if layer_idx < self.config["first_k_dense_replace"]:
            layer["ffn_weights"] = self.tensors({p: mlp + p + ".weight" for p in projections})
        else:
            shared = self.nonrouted_weights(layer_idx)
            layer["gate_weights"] = {
                "weight": shared["router_weight"],
                "e_score_correction_bias": shared["router_bias"],
            }
            layer["shared_expert_weights"] = {p + "_proj": shared[p].to(torch.bfloat16) for p in ("gate", "up", "down")}
            layer["routed_expert_weights"] = [
                self.tensors({p: mlp + f"experts.{expert}.{p}.weight" for p in projections})
                for expert in range(self.config["n_routed_experts"])
            ]
        return layer
