# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Offline controls and full-vocabulary teacher forcing through the serving adapter."""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..serving.launch import CHECKPOINT
from ..tt.configuration import SMALL_L1, TRACE_BYTES, WORKER_L1
from ..tt.generator_vllm import VOCAB, Inkling2ForCausalLM
from ..tt.hybrid import Inkling2ForCausalLM as Hybrid
from .history import History
from .served import controls


def select(args):
    rows = []
    for line in args.replies.read_text().splitlines():
        row = json.loads(line)
        task = row["task_id"]
        if args.task and task not in args.task:
            continue
        if (
            row["status"] != 200
            or row.get("error")
            or (row["stream"] and not row["stream_done"])
            or not row["finish_reason"]
        ):
            raise ValueError(f"Incomplete reply for task {task}")
        for key, count in (("prompt_token_ids", "prompt_tokens"), ("token_ids", "completion_tokens")):
            ids = row.get(key)
            if not ids or len(ids) != row["usage"][count] or not all(type(i) is int and 0 <= i < VOCAB for i in ids):
                raise ValueError(f"Missing or invalid {key} for task {task}")
        if len(row["prompt_token_ids"]) + len(row["token_ids"]) > args.context:
            raise ValueError(f"Insufficient context for task {task}")
        rows.append({key: row[key] for key in ("task_id", "response_id", "prompt_token_ids", "token_ids")})
    if not rows or set(args.task or []).difference(row["task_id"] for row in rows):
        raise ValueError("Missing selected trajectories")
    return rows


def first_token(logits, seed):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite prefill logits")
    if seed is None:
        return logits.argmax().item()
    # The plugin samples the first token on the host using the native vLLM
    # temperature-one exponential race, with one CPU generator per request.
    noise = torch.empty_like(logits, dtype=torch.float32).exponential_(generator=torch.Generator().manual_seed(seed))
    return (logits.float().softmax(-1) / noise).argmax().item()


def score(reference, candidate):
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise FloatingPointError("Nonfinite logit row")
    p, q = reference.double().log_softmax(-1), candidate.double().log_softmax(-1)
    expected, got = reference.argmax().item(), candidate.argmax().item()
    return dict(kl=(p.exp() * (p - q)).sum().item(), expected=expected, got=got, top1=expected == got)


def run(model, kv, history, args, records):
    def prefill(prompt):
        ids = torch.tensor(prompt, dtype=torch.int32)
        for start in range(0, len(ids), args.chunk):
            end = min(start + args.chunk, len(ids))
            logits = model.prefill_forward(
                tokens=ids[None, :end],
                start_pos=[start],
                prompt_lens=[end],
                kv_cache=kv,
                **history.inputs([start], [end]),
            )
            print("Prefilled", end, "of", len(ids), flush=True)
        return logits[0, 0]

    def decode(token, pos, params=None, initial=False):
        return model.decode_forward(
            tokens=torch.tensor([[token]], dtype=torch.int32),
            start_pos=torch.tensor([pos], dtype=torch.int32),
            kv_cache=kv,
            **history.inputs([pos], [pos + 1]),
            enable_trace=True,
            read_from_device=True,
            sampling_params=params,
            reload_inputs=params is None or initial,
            reload_page_table=params is not None and not initial and pos % 128 == 0,
            reload_sampling_params=initial,
            reset_sampling_state=initial,
        )[0, 0]

    if args.controls:
        for req in controls(args.profile):
            ids = [first_token(prefill(req.prompt), req.seed)]
            params = SimpleNamespace(
                temperature=[float(req.seed is not None)], top_k=[VOCAB], top_p=[1.0], seed=[req.seed]
            )
            while len(ids) < req.count:
                ids.append(decode(ids[-1], len(req.prompt) + len(ids) - 1, params, len(ids) == 1).item())
            print(req.name, ids, flush=True)
            (args.output / (req.name + ".json")).write_text(json.dumps(dict(request=asdict(req), token_ids=ids)))
        return dict(profile=args.profile, controls=True)

    kl = []
    matches = n = 0
    with (args.output / "positions.jsonl").open("x") as out:
        for index, row in enumerate(records):
            prompt, tokens = row["prompt_token_ids"], row["token_ids"]
            filename = f"{index:05}.npy"
            shape = (len(tokens), VOCAB)
            if args.accepted:
                store = np.load(args.accepted / filename, mmap_mode="c", allow_pickle=False)
                if store.shape != shape or store.dtype != np.float32:
                    raise ValueError("Invalid reference shape or dtype")
            else:
                store = np.lib.format.open_memmap(args.output / filename, mode="w+", dtype=np.float32, shape=shape)
            logits = prefill(prompt)
            for step, token in enumerate(tokens):
                pos = len(prompt) + step - 1
                if step:
                    logits = decode(tokens[step - 1], pos)
                if logits.shape != (VOCAB,) or not torch.isfinite(logits).all():
                    raise ValueError(f"Invalid logits for reply {index} at {pos}")
                detail = dict(
                    task=row["task_id"],
                    reply=index,
                    response_id=row["response_id"],
                    position=pos,
                    target=token,
                    got=logits.argmax().item(),
                )
                if args.accepted:
                    comparison = score(torch.from_numpy(store[step]), logits)
                    detail.update(comparison)
                    kl.append(comparison["kl"])
                    matches += comparison["top1"]
                else:
                    store[step] = logits.float().numpy()
                out.write(json.dumps(detail) + "\n")
                n += 1
                if step % 64 == 0:
                    print("Reply", index, "generated positions", step + 1, "of", len(tokens), flush=True)
            if not args.accepted:
                store.flush()
            del store
    summary = dict(replies=len(records), scored=n, accepted=str(args.accepted) if args.accepted else None)
    if args.accepted:
        summary.update(kl_mean=float(np.mean(kl)), kl_p95=float(np.quantile(kl, 0.95)), top1=matches / n)
    return summary


def execute(args, records):
    import ttnn

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=SMALL_L1, worker_l1_size=WORKER_L1, trace_region_size=TRACE_BYTES
    )
    try:
        config = SimpleNamespace(inkling_checkpoint=str(CHECKPOINT), vocab_size=VOCAB, inkling_standin=False)
        model = (Hybrid if args.hybrid else Inkling2ForCausalLM).initialize_vllm_model(config, mesh, 16, args.context)
        try:
            history = History(args.context, args.chunk, hybrid=args.hybrid)
            pages = history.count
            kv = history.allocate(model)
            model.warmup_model_prefill(kv_cache=kv, can_sample_on_device=False, enable_trace=False)
            for trace in (False, True):
                model.warmup_model_decode(
                    kv_cache=kv, max_batch_size=16, num_blocks=pages, can_sample_on_device=True, enable_trace=trace
                )
            return run(model, kv, history, args, records)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--replies", type=Path)
    p.add_argument("--hybrid", action="store_true", help="Replay using the grouped KV adapter")
    p.add_argument("--task", action="append")
    p.add_argument("--profile", choices=("smoke", "full"), default="full")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--accepted", type=Path)
    args = p.parse_args()
    if args.chunk <= 0 or (args.controls and (args.accepted or args.task)):
        p.error("Use a positive chunk size. --task and --accepted require --replies.")
    records = select(args) if args.replies else []
    args.output.mkdir(parents=True, exist_ok=False)
    if records:
        manifest = dict(records=records, vocab=VOCAB)
        if args.accepted:
            baseline = json.loads((args.accepted / "summary.json").read_text())
            if baseline["accepted"] or json.loads((args.accepted / "inputs.json").read_text()) != manifest:
                raise ValueError("Require a completed reference with identical input IDs and response IDs")
        else:
            space = sum(len(r["token_ids"]) for r in records) * VOCAB * 4
            if space + (1 << 30) > shutil.disk_usage(args.output).free:
                raise ValueError(f"Reference requires {space} bytes plus disk reserve")
        (args.output / "inputs.json").write_text(json.dumps(manifest))
    torch.set_num_threads(4)
    summary = execute(args, records)
    summary.update(snapshot=Path.cwd().name, context=args.context, chunk=args.chunk, hybrid=args.hybrid)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
