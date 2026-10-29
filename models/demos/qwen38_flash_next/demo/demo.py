# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run Qwen3.8-Flash-Next on a Blackhole Galaxy (8x4): up to 8 prompts, one per mesh row, greedy generation.

From the tt-metal root, python_env active, HF_MODEL pointing at the checkpoint (local dir or hub id):

  python models/demos/qwen38_flash_next/demo/demo.py --prompt "The capital of France is" --max-new-tokens 32
  python models/demos/qwen38_flash_next/demo/demo.py --prompts-file prompts.json --chat --n-layers 4

--prompts-file: a JSON list of strings. Fewer than 8 prompts fill the remaining mesh rows with copies (their output
is not printed). Bring-up limits (tt/model.py): prompts are left-padded to one length, a multiple of 128, and the
padding is attended to (no mask yet), so very short prompts see a run of pad tokens first; prompt + generated
tokens <= --max-seq-len (default 2048; above 2048 the attention layers run QSA sparse attention). The first run
converts the weights and caches them under the model cache path.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen36.tt.model_config import GDN_CONV1D_L1_SMALL_SIZE
from models.demos.qwen38_flash_next.sim import install_ordered_deallocate
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK

MESH_SHAPE = (8, 4)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt", action="append", default=[], help="a prompt (repeatable, up to 8)")
    p.add_argument("--prompts-file", type=Path, help="JSON list of prompts")
    p.add_argument("--chat", action="store_true", help="wrap each prompt in the chat template")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=None, help="first n decoder layers only (default: all 48)")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the device-weight cache")
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="KV cache length: prompt + new tokens must fit in it (QSA sparse attention above 2048)",
    )
    args = p.parse_args()
    prompts = list(args.prompt)
    if args.prompts_file:
        prompts += json.loads(args.prompts_file.read_text())
    if not prompts:
        p.error("give --prompt and/or --prompts-file")
    if len(prompts) > MESH_SHAPE[0]:
        p.error(f"at most {MESH_SHAPE[0]} prompts (one per mesh row), got {len(prompts)}")
    return args, prompts


def tokenize(tokenizer, prompts, rows, chat):
    """Left-padded token ids [rows, T], T a multiple of PREFILL_CHUNK; missing rows repeat the last prompt."""
    if chat:
        prompts = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
    ids = [tokenizer(p, add_special_tokens=False).input_ids for p in prompts]
    ids += [ids[-1]] * (rows - len(ids))
    length = -(-max(len(i) for i in ids) // PREFILL_CHUNK) * PREFILL_CHUNK
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return torch.tensor([[pad] * (length - len(i)) + i for i in ids], dtype=torch.long)


def open_galaxy():
    os.environ.setdefault(
        "TT_MESH_GRAPH_DESC_PATH",
        str(
            Path(__file__).resolve().parents[4]
            / "tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto"
        ),
    )
    install_ordered_deallocate()  # no-op on hardware
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
    return ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH_SHAPE), l1_small_size=GDN_CONV1D_L1_SMALL_SIZE)


def main():
    args, prompts = parse_args()
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    from transformers import AutoTokenizer

    mesh = open_galaxy()
    try:
        t0 = time.time()
        generator = Qwen38FlashNextGenerator.from_pretrained(
            mesh, n_layers=args.n_layers, max_seq_len=args.max_seq_len, use_cache=not args.no_cache
        )
        print(f"Model ({generator.model.n_layers} layers) loaded in {time.time() - t0:.1f} s")
        tokenizer = AutoTokenizer.from_pretrained(generator.model.args.CKPT_DIR)
        tokens = tokenize(tokenizer, prompts, generator.batch_size, args.chat)
        if tokens.shape[1] + args.max_new_tokens > args.max_seq_len:
            raise SystemExit(
                f"prompt ({tokens.shape[1]} padded) + {args.max_new_tokens} new tokens > {args.max_seq_len}"
            )

        result = generator.generate(tokens, args.max_new_tokens)

        for i, prompt in enumerate(prompts):
            text = tokenizer.decode(result.row(i), skip_special_tokens=True)
            print(f"\n=== user {i} ===\n{prompt}\n--- output ---\n{text}")
        steps = result.decode_steps
        print(f"\nprefill {tokens.shape[1]} tokens x {generator.batch_size} users: {result.prefill_s:.2f} s")
        if steps:
            print(
                f"decode {steps} steps: {result.decode_s / steps * 1000:.1f} ms/step, "
                f"{steps * generator.batch_size / result.decode_s:.2f} tok/s over {generator.batch_size} users"
            )
        if steps + 1 < args.max_new_tokens:
            print(f"stopped after {steps + 1} of {args.max_new_tokens} tokens: every row reached an EOS")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
