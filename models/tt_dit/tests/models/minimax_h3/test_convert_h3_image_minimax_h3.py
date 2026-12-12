# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""`convert_h3_image.py` on a tiny synthetic release snapshot (CPU only, no real weights): key renames, the fused QKV
split, the gated-FFN half swap, dropped tensors, the PDD heads, the ViT2D VAE config, the dtype and closed-form
`rope.inv_freq` guards, the few-layer mode and the side files.

The converter is loaded by file path: it needs only torch and safetensors, while importing it through the package
would pull in ttnn.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_CONVERTER = Path(__file__).resolve().parents[3] / "pipelines" / "minimax_h3" / "convert_h3_image.py"
_spec = importlib.util.spec_from_file_location("convert_h3_image", _CONVERTER)
conv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conv)

HEADS, HEAD_DIM, HIDDEN, FFN = 2, 4, 8, 6
ROPE_LEN, PDD_STEPS, PATCH_OUT = 4, 6, 16
VAE_HEADS, VAE_HEAD_DIM, VAE_FFN_MULT, VAE_REGISTERS = 2, 4, 4, 4
VAE_DIM = VAE_HEADS * VAE_HEAD_DIM


def _interleaved_qkv(heads: int, head_dim: int, cols: int) -> torch.Tensor:
    """A release-layout fused QKV `[h0: q k v, h1: q k v, ...]` whose row r of q/k/v in head h is recognisable: value
    `64 * which + 8 * h + r`, exact in bf16 (which: q=0, k=1, v=2) in every column."""
    rows = [
        torch.full((head_dim, cols), 64.0 * which + 8.0 * h) + torch.arange(head_dim)[:, None]
        for h in range(heads)
        for which in range(3)
    ]
    return torch.cat(rows)


def _expected_split(heads: int, head_dim: int, cols: int) -> list[torch.Tensor]:
    """to_q / to_k / to_v as diffusers stores them: each `[heads * head_dim, cols]`, head-major."""
    return [
        torch.cat(
            [
                torch.full((head_dim, cols), 64.0 * which + 8.0 * h) + torch.arange(head_dim)[:, None]
                for h in range(heads)
            ]
        )
        for which in range(3)
    ]


def _gated(rows: int, cols: int) -> torch.Tensor:
    """`[gate; value]` with gate rows 1.0 and value rows 2.0."""
    return torch.cat([torch.ones(rows, cols), 2 * torch.ones(rows, cols)])


def _rope_inv_freq(theta: float = 10000.0) -> torch.Tensor:
    return 1.0 / theta ** (torch.arange(0, 2 * ROPE_LEN, 2, dtype=torch.float32) / (2 * ROPE_LEN))


def _transformer_tensors() -> dict[str, torch.Tensor]:
    bf16 = torch.bfloat16
    state = {"rope.inv_freq": _rope_inv_freq()}
    for i in range(2):
        state[f"blocks.{i}.attn.qkv_proj.weight"] = _interleaved_qkv(HEADS, HEAD_DIM, HIDDEN).to(bf16)
        state[f"blocks.{i}.attn.q_norm.weight"] = torch.ones(HEAD_DIM, dtype=bf16)
        state[f"blocks.{i}.attn.k_norm.weight"] = torch.ones(HEAD_DIM, dtype=bf16)
        state[f"blocks.{i}.attn.out_proj.weight"] = torch.zeros(HIDDEN, HIDDEN, dtype=bf16)
        state[f"blocks.{i}.mlp.fc1.weight"] = _gated(FFN, HIDDEN).to(bf16)
        state[f"blocks.{i}.mlp.fc2.weight"] = torch.zeros(HIDDEN, FFN, dtype=bf16)
        state[f"blocks.{i}.adaln_proj.linear.weight"] = torch.zeros(6 * 3 * HIDDEN, 4, dtype=bf16)
    state["token_refiner.blocks.0.mlp.fc1.weight"] = _gated(FFN, HIDDEN).to(bf16)
    state["time_embedder.proj_in.weight"] = torch.zeros(HIDDEN, 4)
    state["time_embedder.proj_out.weight"] = torch.zeros(4, HIDDEN)
    state["video_patch_proj.weight"] = torch.zeros(HIDDEN, 16)
    state["condition_proj.weight"] = torch.zeros(HIDDEN, HIDDEN, dtype=bf16)
    state["final_layer.norm.weight"] = torch.ones(HIDDEN, dtype=bf16)
    state["final_layer.adaln_proj.linear.weight"] = torch.zeros(2 * HIDDEN, 4, dtype=bf16)
    state["final_layer.video_out.weight"] = torch.zeros(PATCH_OUT, HIDDEN)
    return state


def _vae_tensors() -> dict[str, torch.Tensor]:
    prefix = "decoder.transformer_blocks.0"
    return {
        "decoder.mask_token": torch.zeros(1, 1, VAE_DIM),
        "decoder.register_tokens": torch.zeros(1, VAE_REGISTERS, VAE_DIM),
        "decoder.x_embedder.weight": torch.zeros(VAE_DIM, 24),
        f"{prefix}.attn.to_qkv.weight": _interleaved_qkv(VAE_HEADS, VAE_HEAD_DIM, VAE_DIM),
        f"{prefix}.attn.to_out.weight": torch.zeros(VAE_DIM, VAE_DIM),
        f"{prefix}.ff.w1.weight": _gated(VAE_FFN_MULT * VAE_DIM, VAE_DIM),
        f"{prefix}.ff.w2.weight": torch.zeros(VAE_DIM, VAE_FFN_MULT * VAE_DIM),
        "encoder.down.0.block.0.conv1.weight": torch.zeros(4, 3, 3, 3),
        "encoder.down.0.block.0.nin_shortcut.weight": torch.zeros(4, 3, 1, 1),
        "encoder.down.1.downsample.conv.weight": torch.zeros(4, 4, 3, 3),
    }


def _write_snapshot(root: Path, transformer: dict[str, torch.Tensor] | None = None) -> Path:
    """A minimal H3-Image release snapshot: two transformer shards + index, the fused PDD heads, the VAE, and the side
    files every mode copies."""
    src = root / "release"
    (src / "transformer").mkdir(parents=True)
    (src / "vae").mkdir()
    state = _transformer_tensors() if transformer is None else transformer
    keys = sorted(state)
    shards = {"model-00001.safetensors": keys[: len(keys) // 2], "model-00002.safetensors": keys[len(keys) // 2 :]}
    for name, shard_keys in shards.items():
        save_file({k: state[k] for k in shard_keys}, str(src / "transformer" / name))
    index = {"weight_map": {k: name for name, shard_keys in shards.items() for k in shard_keys}}
    (src / "transformer" / "model.safetensors.index.json").write_text(json.dumps(index))
    (src / "transformer" / "config.json").write_text(
        json.dumps(
            {
                "audio_enabled": False,
                "num_attention_heads": HEADS,
                "attention_head_dim": HEAD_DIM,
                "hidden_size": HIDDEN,
                "num_layers": 2,
                "token_refiner_num_layers": 1,
                "ffn_hidden_size": FFN,
                "latents_dim": 4,
                "audio_latents_dim": 2,
                "patch_size": [1, 2, 2],
                "text_dim": HIDDEN,
                "timestep_input_dim": 4,
                "time_embed_hidden_size": HIDDEN,
                "time_embed_dim": 4,
                "rope_inv_freq_len": ROPE_LEN,
                "norm_eps": 1e-6,
                "qk_norm_eps": 1e-6,
                "final_norm_eps": 1e-6,
            }
        )
    )
    save_file(
        {
            "video_out.weight": torch.arange(PDD_STEPS * PATCH_OUT * HIDDEN, dtype=torch.float32).reshape(
                PDD_STEPS, PATCH_OUT, HIDDEN
            ),
            "video_out.bias": torch.arange(PDD_STEPS * PATCH_OUT, dtype=torch.float32).reshape(PDD_STEPS, PATCH_OUT),
        },
        str(src / "pdd_fused_heads.safetensors"),
    )
    save_file(_vae_tensors(), str(src / "vae" / "diffusion_pytorch_model.safetensors"))
    (src / "vae" / "config.json").write_text(
        json.dumps(
            {
                "vit_decoder_2d": True,
                "vit_decoder_kwargs": {
                    "heads": VAE_HEADS,
                    "dim_head": VAE_HEAD_DIM,
                    "num_layers": 1,
                    "rope_theta": 100.0,
                    "rope_dim_ratio": 0.5,
                    "qk_norm_affine": False,
                    "ffn_use_gated": True,
                },
                "latent_channels": 24,
                "latents_mean": [0.0] * 24,
                "latents_std": [1.0] * 24,
                "vae_tile_size": 256,
                "vae_tile_overlap_min": 32,
            }
        )
    )
    (src / "pdd_config.json").write_text("{}")
    (src / "model_index.json").write_text("{}")
    for name in ("processor", "tokenizer", "examples"):
        (src / name).mkdir()
        (src / name / "marker.txt").write_text(name)
    return src


def _read_converted(tdir: Path) -> dict[str, torch.Tensor]:
    index = json.loads((tdir / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for name in sorted(set(index.values())):
        with safe_open(str(tdir / name), framework="pt") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    assert set(out) == set(index), "the index and the shards disagree"
    return out


def _read(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def test_convert_all(tmp_path):
    src = _write_snapshot(tmp_path)
    assert conv.is_release_snapshot(str(src)) and not conv.is_converted(str(src))
    out = tmp_path / "converted"
    conv.convert(str(src), str(out), "all")
    assert conv.is_converted(str(out))

    state = _read_converted(out / "transformer")
    assert "rope.inv_freq" not in state
    for i in range(2):
        block = f"transformer_blocks.{i}"
        for name, expected in zip(("to_q", "to_k", "to_v"), _expected_split(HEADS, HEAD_DIM, HIDDEN)):
            assert torch.equal(state[f"{block}.attn.{name}.weight"].float(), expected), name
        assert torch.equal(state[f"{block}.ff.net.0.proj.weight"].float(), torch.flip(_gated(FFN, HIDDEN), [0]))
        for key in ("attn.norm_q.weight", "attn.norm_k.weight", "attn.to_out.0.weight", "ff.net.2.weight"):
            assert f"{block}.{key}" in state, key
        assert f"{block}.adaln_proj.linear.weight" in state
    assert "token_refiner.refiner_blocks.0.ff.net.0.proj.weight" in state
    for key in (
        "time_embedder.linear_1.weight",
        "time_embedder.linear_2.weight",
        "proj_in.weight",
        "context_embedder.weight",
        "norm_out.norm.weight",
        "norm_out.linear.weight",
        "proj_out.weight",
    ):
        assert key in state, key
    assert not any(k.startswith(("blocks.", "final_layer.", "video_patch_proj.")) for k in state)
    config = json.loads((out / "transformer" / "config.json").read_text())
    assert config["num_layers"] == 2 and config["audio_enabled"] is False and config["rope_freq_dim"] == ROPE_LEN

    heads = _read(out / "transformer" / "pdd_heads.safetensors")
    fused = _read(src / "pdd_fused_heads.safetensors")
    assert torch.equal(heads["pdd_heads.weight"], fused["video_out.weight"])
    assert torch.equal(heads["pdd_heads.bias"], fused["video_out.bias"])

    vae = _read(out / "vae" / "diffusion_pytorch_model.safetensors")
    prefix = "decoder.transformer_blocks.0"
    assert "decoder.mask_token" not in vae
    for name, expected in zip(("to_q", "to_k", "to_v"), _expected_split(VAE_HEADS, VAE_HEAD_DIM, VAE_DIM)):
        assert torch.equal(vae[f"{prefix}.attn.{name}.weight"], expected), name
    assert torch.equal(vae[f"{prefix}.ff.net.0.proj.weight"], torch.flip(_gated(VAE_FFN_MULT * VAE_DIM, VAE_DIM), [0]))
    for key in (
        f"{prefix}.attn.to_out.0.weight",
        f"{prefix}.ff.net.2.weight",
        "decoder.proj_in.weight",
        "encoder.down_blocks.0.resnets.0.conv1.weight",
        "encoder.down_blocks.0.resnets.0.conv_shortcut.weight",
        "encoder.down_blocks.1.downsamplers.0.conv.weight",
    ):
        assert key in vae, key
    vae_config = json.loads((out / "vae" / "config.json").read_text())
    assert vae_config["decoder_rope_num_axes"] == 2 and vae_config["decoder_patch_size_t"] == 1
    assert vae_config["decoder_ffn_mult"] == VAE_FFN_MULT
    assert vae_config["decoder_num_register_tokens"] == VAE_REGISTERS
    assert vae_config["decoder_rope_dim_ratio"] == 0.5

    for name in ("pdd_config.json", "model_index.json"):
        assert (out / name).is_file(), name
    for name in ("processor", "tokenizer", "examples"):
        assert (out / name / "marker.txt").read_text() == name


def test_convert_few_layers(tmp_path):
    src = _write_snapshot(tmp_path)
    out = tmp_path / "converted"
    conv.convert(str(src), str(out), "transformer-layers=1")
    state = _read_converted(out / "transformer")
    assert any(k.startswith("transformer_blocks.0.") for k in state)
    assert not any(k.startswith("transformer_blocks.1.") for k in state)
    assert json.loads((out / "transformer" / "config.json").read_text())["num_layers"] == 1
    assert not (out / "vae").exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.update({"audio_patch_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}), "audio tensor"),
        (lambda s: s.update({"rope.inv_freq": _rope_inv_freq(theta=500.0)}), "rope.inv_freq"),
        (lambda s: s.update({"video_patch_proj.weight": torch.zeros(HIDDEN, 16, dtype=torch.bfloat16)}), "expected"),
        (lambda s: s.update({"blocks.0.mlp.fc2.weight": torch.zeros(HIDDEN, FFN)}), "expected"),
    ],
    ids=["audio_tensor", "rope_theta", "fp32_source_in_bf16", "bf16_source_in_fp32"],
)
def test_convert_rejects(tmp_path, change, message):
    state = _transformer_tensors()
    change(state)
    src = _write_snapshot(tmp_path, transformer=state)
    with pytest.raises(ValueError, match=message):
        conv.convert(str(src), str(tmp_path / "converted"), "transformer")


@pytest.mark.parametrize("mode", ["everything", "transformer-layers=0", "transformer-layers=x"])
def test_unknown_mode(tmp_path, mode):
    with pytest.raises(ValueError, match="unknown conversion mode"):
        conv.convert(str(tmp_path / "missing"), str(tmp_path / "out"), mode)
    assert not (tmp_path / "out").exists()
