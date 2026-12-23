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
        scales = {
            alias + "_scale_inv": key + "_scale_inv" for alias, key in names.items() if key + "_scale_inv" in self.keys
        }
        raw = load_tensors(self.path, names | scales)
        result = {}
        for alias, key in names.items():
            weight = raw.pop(alias)
            scale = raw.pop(alias + "_scale_inv", None)
            if self.quantization_config is None and weight.dtype != torch.bfloat16:
                # Only the MoE router correction biases are FP32 in the BF16 release.
                if weight.dtype != torch.float32 or not key.endswith(".gate.e_score_correction_bias"):
                    raise ValueError(f"{key}: unexpected {weight.dtype} in GLM-5.4 BF16 checkpoint")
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
                compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                factors = torch.exp2(scale.to(compute_dtype) - 127).masked_fill_(scale == 255, float("nan"))
                weight = (
                    (weight.to(compute_dtype).view(*scale.shape, 32) * factors.unsqueeze(-1))
                    .view_as(weight)
                    .to(dtype or torch.bfloat16)
                )
            elif scale is not None:
                raise ValueError(f"{key}: unexpected MXFP8 scales for {weight.dtype}")
            elif dtype is not None:
                weight = weight.to(dtype)
            result[alias] = weight
        return result

    def nonrouted_weights(self, layer_idx: int, *, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        base = f"model.language_model.layers.{layer_idx}.mlp."
        return self.tensors(
            {
                "router_weight": base + "gate.weight",
                "router_bias": base + "gate.e_score_correction_bias",
                **{p: base + f"shared_experts.{p}_proj.weight" for p in ("gate", "up", "down")},
            },
            dtype=dtype,
        )

    def layer(self, layer_idx: int, *, dtype: torch.dtype | None = None, lazy_experts: bool = False) -> dict:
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
            },
            dtype=dtype,
        )
        layer["mla_weights"] = self.tensors(attention, dtype=dtype)
        mlp = prefix + "mlp."
        projections = ("gate_proj", "up_proj", "down_proj")
        if layer_idx < self.config["first_k_dense_replace"]:
            layer["ffn_weights"] = self.tensors({p: mlp + p + ".weight" for p in projections}, dtype=dtype)
        else:
            shared = self.nonrouted_weights(layer_idx, dtype=dtype or torch.float32)
            layer["gate_weights"] = {
                "weight": shared["router_weight"],
                "e_score_correction_bias": shared["router_bias"],
            }
            layer["shared_expert_weights"] = {
                p + "_proj": shared[p].to(dtype or torch.bfloat16) for p in ("gate", "up", "down")
            }

            def load_expert(expert: int) -> dict:
                return self.tensors({p: mlp + f"experts.{expert}.{p}.weight" for p in projections}, dtype=dtype)

            if lazy_experts:
                layer["load_expert"] = load_expert
            else:
                layer["routed_expert_weights"] = [load_expert(e) for e in range(self.config["n_routed_experts"])]
        return layer

    def text_config(self, max_seq: int):
        """Reject incompatible nested configs before allocating either the CPU or device stack."""
        from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config, glm_5_4_hf_config

        config = glm_5_4_hf_config(max_seq=max_seq)
        fields = (
            "num_hidden_layers",
            "num_nextn_predict_layers",
            "index_share_for_mtp_iteration",
            "indexer_types",
            "vocab_size",
            "hidden_size",
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "index_n_heads",
            "index_head_dim",
            "index_topk",
            "rms_norm_eps",
            "first_k_dense_replace",
            "n_routed_experts",
            "intermediate_size",
        )
        expected = {name: getattr(config, name) for name in fields}
        expected.update(
            model_type="glm_loop_text",
            loop_prelude_layers=config.loop_first_layer,
            loop_layers=config.loop_last_layer - config.loop_first_layer + 1,
            loop_cycles=config.loop_count,
            loop_swa_window=config.loop_window_size,
            rope_interleave=True,
            indexer_rope_interleave=True,
            num_experts_per_tok=GLM54Config.NUM_EXPERTS_PER_TOKEN,
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            topk_method="noaux_tc",
            norm_topk_prob=True,
            routed_scaling_factor=GLM54Config.ROUTE_SCALE,
        )
        bad = [name for name, value in expected.items() if self.config.get(name) != value]
        rope = self.config.get("rope_parameters", {})
        if rope.get("rope_theta") != config.rope_theta or rope.get("rope_type") != "default":
            bad.append("rope_parameters")
        if bad:
            raise ValueError(f"Incompatible GLM-5.4 text_config: {bad}")
        # The release applies parameter-free torch RMSNorm with its opmath dtype's default epsilon.
        config.loop_gate_eps = torch.finfo(torch.float32).eps
        config.model_type = self.config["model_type"]
        config.num_experts_per_tok = self.config["num_experts_per_tok"]
        config.routed_scaling_factor = self.config["routed_scaling_factor"]
        config.quantization_config = self.quantization_config
        return config

    def mtp_weights(self, *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import MTP_TENSOR_SUFFIXES

        prefix = f"model.language_model.layers.{self.config['num_hidden_layers']}."
        return self.tensors({alias: prefix + suffix for suffix, alias in MTP_TENSOR_SUFFIXES.items()}, dtype=dtype)

    def loop_gates(self, *, dtype: torch.dtype | None = None) -> list[dict]:
        gates = []
        for cycle in range(self.config["loop_cycles"]):
            prefix = f"loop_region_gate_1_{cycle}"
            gate = self.tensors({"proj_weight": prefix + ".weight", "proj_bias": prefix + ".bias"}, dtype=dtype)
            gate["norm_weight"] = torch.ones_like(gate["proj_weight"][0])
            gates.append(gate)
        return gates
