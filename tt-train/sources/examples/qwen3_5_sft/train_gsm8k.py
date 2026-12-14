# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Full-parameter SFT of an HF Qwen3.5 checkpoint on GSM8K with FSDP on one host. See README.md.

    export TT_MESH_GRAPH_DESC_PATH=$TT_METAL_RUNTIME_ROOT/tt-train/configs/mgd/bh_1_8_line_line.textproto
    python train_gsm8k.py --model Qwen/Qwen3.5-9B --mesh 1 8 --seq 1024 --pack --block-reduce bf16 --steps 0
"""

from __future__ import annotations

import argparse
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import ttml
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer
from ttml.common.schedulers import warmup_cosine_lambda
from ttml.common.utils import build_mesh
from ttml.datasets import InMemoryDataloader, sft_collate_fn
from ttml.models import RunnerType
from ttml.models.qwen3_5 import export_hf_model, from_pretrained, resolve_checkpoint_dir
from ttml.models.qwen3_5.packing import pack, packed_collate
from ttml.trainers import SFTConfig, SFTTrainer

import ttnn

PRECISION = {
    # fp32 master weights and AdamW moments (~20 GB per chip for the 9B on 8 Blackhole chips). Gradient sums are fp32
    # unless overridden: --block-reduce (default bf16) for the decoder layers, bf16 for an untied embedding and head.
    "fp32-master": {"master_dtype": "float32", "reduce_dtype": "float32"},
    # bf16 weights and moments, with stochastic rounding in AdamW (estimated ~18 GB per chip for the 9B on 4 chips).
    # Gradient sums follow --block-reduce for the decoder layers; an untied embedding and LM head reduce in bf16.
    "bf16": None,
}


def format_example(question: str, answer: str) -> tuple[str, str]:
    return f"Question: {question.strip()}\nAnswer:", " " + answer.strip()


def tokenize(split, tokenizer):
    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    return [tuple(ids(t) for t in format_example(row["question"], row["answer"])) for row in split]


def sft_example(prompt: list[int], answer: list[int], *, eos_id: int, seq: int) -> dict[str, list[int]]:
    """One unpacked example for ``sft_collate_fn``: loss on the answer and EOS only.

    An over-long prompt keeps its end (the question's last part and "Answer:"), as ``pack`` does.
    """
    answer = list(answer) + [eos_id]
    budget = seq - len(answer)
    prompt = list(prompt)[max(0, len(prompt) - budget) :] if budget > 0 else []
    ids = (prompt + answer)[:seq]
    start = max(len(prompt) - 1, 0)  # label space: position t predicts t + 1
    labels = [-100] * start + ids[start + 1 :] + [-100]
    return {"input_ids": ids, "labels": labels}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="HF hub id or local checkpoint directory")
    ap.add_argument("--data", type=Path, help="local GSM8K saved with datasets' save_to_disk (default: openai/gsm8k)")
    ap.add_argument("--mesh", nargs=2, type=int, default=[1, 8], help="mesh shape; the batch is sharded over FSDP")
    ap.add_argument("--seq", type=int, default=1024, help="sequence length, a multiple of 64")
    ap.add_argument("--pack", action="store_true", help="pack several examples per sequence (see packing.py)")
    ap.add_argument("--steps", type=int, default=0, help="optimizer steps; 0 = one epoch")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr-floor", type=float, default=0.1, help="cosine decay ends at lr * lr_floor")
    ap.add_argument("--precision", choices=sorted(PRECISION), default="fp32-master")
    ap.add_argument(
        "--block-reduce",
        choices=["fp32", "bf16"],
        default="bf16",
        help="dtype of the decoder layers' FSDP gradient reduce-scatter",
    )
    ap.add_argument("--eval-interval", type=int, default=20)
    ap.add_argument("--eval-examples", type=int, default=256)
    ap.add_argument("--save", action="store_true", help="export an HF checkpoint at the end of training")
    ap.add_argument("--out", type=Path, default=Path("runs/qwen3_5_gsm8k"))
    args = ap.parse_args()
    if args.seq % 64:
        ap.error("--seq must be a multiple of 64 (chunk_gated_delta_rule works on 64-token chunks)")

    n_dev = args.mesh[0] * args.mesh[1]
    mesh = build_mesh(
        SimpleNamespace(mesh_shape=args.mesh, enable_ddp=False, enable_fsdp=n_dev > 1, enable_tp=False, enable_cp=False)
    )
    ttml.open_device_mesh(mesh, None)
    ttml.manual_seed(0)
    mapper = mesh.axis_mapper("fsdp", tdim=0) if n_dev > 1 else None

    t0 = time.time()
    precision = PRECISION[args.precision]
    model, cfg = from_pretrained(
        args.model,
        args.seq,
        runner_type=RunnerType.MemoryEfficient,
        precision=precision,
        fsdp=n_dev > 1,
        block_reduce_dtype=ttnn.DataType.BFLOAT16 if args.block_reduce == "bf16" else None,
    )
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)

    ckpt_dir = resolve_checkpoint_dir(args.model)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    eos = tokenizer.eos_token_id
    ds = load_from_disk(str(args.data)) if args.data else load_dataset("openai/gsm8k", "main")
    train = tokenize(ds["train"], tokenizer)
    test = tokenize(ds["test"].select(range(min(args.eval_examples, len(ds["test"])))), tokenizer)

    batch = n_dev  # one sequence per device (chunk_gated_delta_rule's causal conv takes one sequence per device)
    if args.pack:
        train_items, test_items = pack(train, args.seq, seed=0), pack(test, args.seq, seed=0)
        col = partial(packed_collate, eos_id=eos, seq=args.seq, mapper=mapper)
        print(
            f"packed {len(train)} examples into {len(train_items)} sequences ({len(train) / len(train_items):.1f} each)"
        )
    else:
        train_items = [sft_example(p, a, eos_id=eos, seq=args.seq) for p, a in train]
        test_items = [sft_example(p, a, eos_id=eos, seq=args.seq) for p, a in test]
        # chunk_gated_delta_rule: T % 64 == 0
        col = partial(sft_collate_fn, max_seq_len=args.seq, pad_token_id=eos, mapper=mapper, pad_to_multiple=64)
    steps = args.steps or len(train_items) // batch
    if len(test_items) < batch:  # the eval loader drops incomplete batches: an empty eval would report nan
        ap.error(f"--eval-examples gives {len(test_items)} eval sequences, fewer than one batch of {batch}")

    def save(trainer, _path):
        out = args.out / f"hf_step_{trainer.step}"
        export_hf_model(model, cfg, out, hf_source_dir=ckpt_dir)
        print(f"saved {out}", flush=True)

    trainer = SFTTrainer(
        model=model,
        train_dataloader=InMemoryDataloader(train_items, col, batch, shuffle=True, drop_last=True, seed=0),
        eval_dataloader=InMemoryDataloader(test_items, col, batch, shuffle=False, drop_last=True),
        config=SFTConfig(
            max_steps=steps,
            eval_interval=args.eval_interval,
            save_interval=steps if args.save else 0,
            max_seq_len=args.seq,
            seed=0,
        ),
        optimizer={
            "type": "AdamW",
            "lr": args.lr,
            "beta1": 0.9,
            "beta2": 0.95,
            "epsilon": 1e-8,
            "weight_decay": 0.0,
            "stochastic_rounding": precision is None,
        },
        precision=precision,
        lr_lambda=warmup_cosine_lambda(args.warmup, steps, args.lr_floor),
        checkpoint_saver=save,
    )
    length = f"{args.seq}" if args.pack else f"up to {args.seq} (padded to a multiple of 64)"
    print(f"training: {steps} steps x {batch} sequences x {length} tokens", flush=True)
    trainer.train()


if __name__ == "__main__":
    main()
