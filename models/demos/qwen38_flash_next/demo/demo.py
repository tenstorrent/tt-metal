# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run Qwen3.8-Flash-Next on a Blackhole Galaxy (8x4): up to 32 prompts, one user per chip, greedy generation.

From the tt-metal root, python_env active, HF_MODEL pointing at the checkpoint (local dir or hub id):

  python models/demos/qwen38_flash_next/demo/demo.py --prompt "The capital of France is" --max-new-tokens 32
  python models/demos/qwen38_flash_next/demo/demo.py --prompts-file prompts.json --chat --n-layers 4

--prompts-file: a JSON list of strings. The model is the one the vLLM server runs (Qwen38FlashNextModel with
slot_users, tt/generator.py): each prompt is its own user on its own chip, of any length (no padding), prefilled
together with the others and decoded at its own position; a user that reaches an EOS stops. Every prompt + generated
tokens must fit --max-seq-len (default 2048; above 2048 tokens the attention layers run QSA sparse attention; beyond
262,144 the YaRN RoPE, the default; QWEN38_HF_OVERRIDES=none runs config.json's plain RoPE). The first run converts the weights and caches them under the model cache path.

Decode replays captured traces, as the vLLM server does: before generating, generator.warm_up() compiles every prefill
variant and captures the decode trace of every QSA width (reported as the startup time, not as prefill). --no-trace
decodes op by op instead, for debugging.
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
from models.demos.qwen38_flash_next.tt.run_config import RunConfig, command_queues, fabric_payload_bytes
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.sparse_moe import fabric2d_router_config

MESH_SHAPE = (8, 4)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt", action="append", default=[], help="a prompt (repeatable, up to 32)")
    p.add_argument("--prompts-file", type=Path, help="JSON list of prompts")
    p.add_argument("--chat", action="store_true", help="wrap each prompt in the chat template")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=None, help="first n decoder layers only (default: all 48)")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the device-weight cache")
    p.add_argument("--no-trace", action="store_true", help="decode op by op instead of replaying captured traces")
    p.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
        help="positions per user: prompt + new tokens must fit in it (QSA sparse attention above 2048)",
    )
    args = p.parse_args()
    prompts = list(args.prompt)
    if args.prompts_file:
        prompts += json.loads(args.prompts_file.read_text())
    if not prompts:
        p.error("give --prompt and/or --prompts-file")
    users = MESH_SHAPE[0] * MESH_SHAPE[1]
    if len(prompts) > users:
        p.error(f"at most {users} prompts (one user per chip), got {len(prompts)}")
    return args, prompts


def tokenize(tokenizer, prompts, chat):
    """One list of token ids per prompt (its own length)."""
    if chat:
        prompts = [
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
    return [torch.tensor(tokenizer(p, add_special_tokens=False).input_ids, dtype=torch.long) for p in prompts]


def open_galaxy():
    os.environ.setdefault(
        "TT_MESH_GRAPH_DESC_PATH",
        str(
            Path(__file__).resolve().parents[4]
            / "tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto"
        ),
    )
    install_ordered_deallocate()  # no-op on hardware
    payload_bytes = fabric_payload_bytes()  # override, e.g. to measure the packet size alone
    if payload_bytes is not None:
        router_config = ttnn.FabricRouterConfig()
        router_config.max_packet_payload_size_bytes = payload_bytes
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, router_config=router_config)
    elif RunConfig.from_env().sparse_fabric2d:
        # The same switch turns on args.moe_sparse_fabric2d (MoEConfig.sparse_fabric2d), whose ops need larger fabric
        # packets, set before the mesh opens.
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, router_config=fabric2d_router_config())
    else:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
    return ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(*MESH_SHAPE),
        l1_small_size=GDN_CONV1D_L1_SMALL_SIZE,
        trace_region_size=TRACE_REGION_SIZE,
        # A second queue when a speculative step reads on it (run_config.SPEC_READ_CQ_ENV), else one.
        num_command_queues=command_queues(),
    )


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
        tokens = tokenize(tokenizer, prompts, args.chat)
        for i, t in enumerate(tokens):
            if t.numel() + args.max_new_tokens > args.max_seq_len:
                raise SystemExit(
                    f"prompt {i} ({t.numel()} tokens) + {args.max_new_tokens} new tokens > {args.max_seq_len}"
                )
        if not args.no_trace:
            generator.trace = True
            startup = generator.warm_up()
            print(
                f"Startup in {startup['seconds']:.1f} s: prefill variants compiled, decode traces of QSA widths "
                f"{startup['decode']['widths']} captured"
            )

        result = generator.generate(tokens, args.max_new_tokens)

        for i, prompt in enumerate(prompts):
            text = tokenizer.decode(result.row(i), skip_special_tokens=True)
            print(f"\n=== user {i} ===\n{prompt}\n--- output ---\n{text}")
        steps = result.decode_steps
        lengths = [t.numel() for t in tokens]
        print(
            f"\nprefill of {len(tokens)} users ({min(lengths)}..{max(lengths)} tokens, {sum(lengths)} in all): "
            f"{result.prefill_s:.2f} s"
        )
        if steps:
            generated = sum(len(result.row(i)) for i in range(len(tokens)))
            print(
                f"decode {steps} steps ({'traced' if generator.trace else 'op by op'}): "
                f"{result.decode_s / steps * 1000:.1f} ms/step, "
                f"{generated / (result.prefill_s + result.decode_s):.2f} generated tok/s over {len(tokens)} users"
            )
        if steps + 1 < args.max_new_tokens:
            print(f"stopped after {steps + 1} of {args.max_new_tokens} tokens: every user reached an EOS")
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
