# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 prefill KV golden for a prompt with one image, on CPU.

The prompt is text from a golden trace with one image in it: <|begin_of_image|>, the image's tokens, <|end_of_image|>.
The image's rows are HF's vision tower on the checkpoint's weights (bf16, as the tower ships). The stack is the GLM-5.4
CPU reference (glm_5_4/loop.py) at the image's M-RoPE positions, over the whole prompt at once, with one layer's
weights in memory at a time.

Output, in the layout prefill_kv_validation reads, P the layer pass (0..105, the device's order):
    metadata.json                          token_ids, the image's span and grid, the layouts below, the sources
    media/image_rows.safetensors           image_rows [image tokens, 6144] bf16
    positions.safetensors                  position_ids [3, prompt length]
    kv_cache/layer_P.safetensors           kv_post_transform_layer_P [prompt length, 576], RoPE columns half-split
    dsa/indexer_k_layer_P/rows_*.safetensors   indexer_k_layer_P [L, 128], interleaved; passes with an indexer
    SHA256SUMS

A run saves its state after every step under <out>/state and resumes from it; the state is removed at the end.

    python3 -m models.demos.deepseek_v3_d_p.scripts.glm54_image_golden --checkpoint <GLM-5.4-BF16> \\
        --image <image> --text-trace <trace dir with metadata.json> --out <dir>
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import torch
from loguru import logger
from PIL import Image
from safetensors.torch import load_file, save_file

from models.demos.common.prefill.runners.runner_utils import load_trace_token_ids
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import SparseMLAReference
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import glm_decoder_layer_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import mrope
from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
from models.demos.deepseek_v3_d_p.reference.glm_5_4.loop import (
    LoopPass2MLAReference,
    ffn_weight_kwargs,
    glm54_pass2_layer_reference,
    mla_weights_with_indexer,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import damp_gate_reference, pass1_indices
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_schedule
from models.demos.deepseek_v3_d_p.tt.mla.rope import interleaved_to_halfsplit_perm
from models.demos.deepseek_v3_d_p.utils.test_utils import write_sharded_rows
from models.demos.glm53_flash.multimodal.media import GLM54Media
from models.demos.glm53_flash.tt.mm_inputs import IMAGE_END_ID, IMAGE_START_ID, IMAGE_TOKEN_ID
from models.demos.glm53_flash.tt.vision import load_vision_weights


def image_rows(checkpoint: Path, image: Path) -> tuple[torch.Tensor, tuple[int, int]]:
    """HF's tower rows of image [tokens, 6144] bf16, and its token grid (rows, columns)."""
    from models.demos.glm53_flash.tests.test_vision import build_hf_vision, hf_vision_config

    media = GLM54Media(json.loads((checkpoint / "config.json").read_text()))
    item = media.prepare_image(Image.open(image))
    pixels, grid = media.pixel_values(item)
    tower = build_hf_vision(hf_vision_config(checkpoint), load_vision_weights(checkpoint), torch.bfloat16)
    with torch.no_grad():
        rows = tower(pixels.to(torch.bfloat16), grid_thw=grid).pooler_output
    assert rows.shape[0] == item.n_tokens, f"{rows.shape[0]} rows for {item.n_tokens} image tokens"
    return rows.to(torch.bfloat16), item.token_grid


def prompt(text: list, image_start: int, n_image: int, length: int) -> list:
    """text with the image's tokens at [image_start, image_start + n_image), cut to length."""
    ids = text[: image_start - 1] + [IMAGE_START_ID] + [IMAGE_TOKEN_ID] * n_image + [IMAGE_END_ID]
    ids += text[image_start - 1 :]
    if image_start < 1 or len(ids) < length or image_start + n_image >= length:
        raise ValueError(f"{len(text)} text tokens and an image at {image_start} do not fill a {length}-token prompt")
    return ids[:length]


def half_split(kvpe: torch.Tensor, kv_lora: int) -> torch.Tensor:
    """KVPE rows with the interleaved RoPE columns of the CPU reference in HF's half-split order."""
    return torch.cat([kvpe[:, :kv_lora], kvpe[:, kv_lora + interleaved_to_halfsplit_perm(kvpe.shape[1] - kv_lora)]], -1)


def save_state(obj, path: Path) -> None:
    """torch.save, but a run stopped mid-write leaves the previous file, not a truncated one."""
    torch.save(obj, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="GLM-5.4 BF16 checkpoint directory")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text-trace", type=Path, required=True, help="trace directory whose token ids fill the text")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=10240)
    parser.add_argument("--image-start", type=int, help="first image token; by default the image straddles length / 2")
    args = parser.parse_args()
    torch.set_num_threads(os.cpu_count())

    os.environ["GLM54_HF_MODEL"] = str(args.checkpoint)
    os.environ["PREFILL_MAX_SEQ_LEN"] = str(args.length)
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

    adapter, checkpoint = GLM54Adapter(), GLM54Checkpoint(args.checkpoint)
    config = adapter.load_hf_config()
    gates = adapter.loop_gate_weights(config)
    out, state_dir = args.out, args.out / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    if not (out / "metadata.json").exists():
        rows, (height, width) = image_rows(args.checkpoint, args.image)
        start = args.image_start if args.image_start is not None else (args.length - rows.shape[0]) // 2
        end = start + rows.shape[0]
        ids = prompt(load_trace_token_ids(args.text_trace), start, rows.shape[0], args.length)
        positions, _ = mrope.position_ids(args.length, [mrope.MediaSpan(start, end, height, width)])
        (out / "media").mkdir(exist_ok=True)
        save_file({"image_rows": rows.contiguous()}, out / "media/image_rows.safetensors")
        save_file({"position_ids": positions}, out / "positions.safetensors")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        metadata = {
            "token_ids": ids,
            "image": {"file": args.image.name, "sha256": sha256(args.image), "start": start, "end": end},
            "image_grid_thw": [1, height, width],
            "kv_pe_layout": "half_split",
            "index_rope_layout": "interleaved",
            "checkpoint": str(args.checkpoint),
            "text_trace": str(args.text_trace),
            "generator_commit": commit,
        }
        (out / "metadata.json").write_text(json.dumps(metadata))
    metadata = json.loads((out / "metadata.json").read_text())
    positions = load_file(out / "positions.safetensors")["position_ids"]
    freqs = mrope.frequencies(positions)
    L, kv_lora = args.length, config.kv_lora_rank
    steps = loop_schedule(config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, config.loop_count)

    done = sorted(int(p.stem.split("_")[1]) for p in state_dir.glob("step_*.pt"))
    if done:
        state = torch.load(state_dir / f"step_{done[-1]}.pt")
        first_step = done[-1] + 1
    else:
        embed = checkpoint.tensors({"w": "model.language_model.embed_tokens.weight"})["w"]
        x = embed[torch.tensor(metadata["token_ids"])].unsqueeze(0)
        del embed
        x[0, metadata["image"]["start"] : metadata["image"]["end"]] = load_file(out / "media/image_rows.safetensors")[
            "image_rows"
        ]
        state, first_step = {"x": x, "pass_in": None, "full_topk": None}, 0

    (out / "kv_cache").mkdir(exist_ok=True)
    layer_pass = sum(s.kind == "layer" for s in steps[:first_step])
    for k in range(first_step, len(steps)):
        step, t0 = steps[k], time.time()
        x = state["x"]
        if step.kind == "gate":
            g = gates[step.loop_pass - 1]
            gated, _ = damp_gate_reference(
                state["pass_in"],
                x,
                norm_weight=g["norm_weight"],
                proj_weight=g["proj_weight"],
                proj_bias=g["proj_bias"],
                eps=config.loop_gate_eps,
            )
            state["x"] = gated.to(x.dtype)
        else:
            i, p = step.layer, layer_pass
            if i == config.loop_first_layer:
                state["pass_in"] = x
            w = checkpoint.layer(i)
            mla = SparseMLAReference(
                config, mla_weights_with_indexer(config, w["mla_weights"]), seq_len=L, rotary_freqs=freqs
            )
            if step.loop_pass == 2:
                bank_a = torch.load(state_dir / f"pass1_L{i}.pt")
                indices_a = bank_a["topk"].to(torch.int64) & 0xFFFFFFFF  # int32 on disk: the sentinel reads as -1
                state["x"], _, kvpe = glm54_pass2_layer_reference(
                    config,
                    LoopPass2MLAReference(mla, window=config.loop_window_size, latent_dim=kv_lora),
                    w["attn_norm_weight"],
                    w["ffn_norm_weight"],
                    x,
                    kvpe_a=bank_a["kvpe"],
                    indices_a=indices_a,
                    **ffn_weight_kwargs(w),
                )
            else:
                state["x"], kvpe, topk = glm_decoder_layer_reference(
                    config,
                    None,
                    w["attn_norm_weight"],
                    w["ffn_norm_weight"],
                    x,
                    L,
                    indexer_topk=state["full_topk"] if config.indexer_types[i] == "shared" else None,
                    return_indexer_topk=True,
                    mla_ref=mla,
                    **ffn_weight_kwargs(w),
                )
                state["full_topk"], kvpe = topk, kvpe[0, 0]
                if config.indexer_types[i] == "full":
                    key = f"indexer_k_layer_{p}"
                    write_sharded_rows(out / "dsa" / key, key, 0, mla.index_cache[0])
                if step.loop_pass == 1:
                    topk1 = pass1_indices(topk, 0, config.index_topk).to(torch.int32)
                    save_state({"kvpe": kvpe.clone(), "topk": topk1}, state_dir / f"pass1_L{i}.pt")
            save_file(
                {f"kv_post_transform_layer_{p}": half_split(kvpe.float(), kv_lora).to(torch.bfloat16).contiguous()},
                out / "kv_cache" / f"layer_{p}.safetensors",
            )
            layer_pass += 1
            del w, mla
        save_state(state, state_dir / f"step_{k}.pt")
        for old in state_dir.glob("step_*.pt"):
            if old.stem != f"step_{k}":
                old.unlink()
        logger.info(f"step {k + 1}/{len(steps)} {step} done in {time.time() - t0:.0f} s")

    assert layer_pass == sum(s.kind == "layer" for s in steps)
    for f in state_dir.iterdir():
        f.unlink()
    state_dir.rmdir()
    files = sorted(f for f in out.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(f)}  {f.relative_to(out)}\n" for f in files))
    logger.info(f"golden of {layer_pass} layer passes in {out}")


if __name__ == "__main__":
    main()
