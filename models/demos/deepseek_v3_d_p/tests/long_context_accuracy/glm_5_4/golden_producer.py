# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline, one layer at a time. Restart from the last completed visit with the identical invocation."""

import argparse
import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

from models.demos.common.prefill.long_context_accuracy import fp64_golden as registry
from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
from models.demos.deepseek_v3_d_p.reference.glm_5_4.fp64 import decoder, mtp_cache
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import damp_gate_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_schedule
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import (
    Glm54Golden,
    identity,
    open_reference,
    products,
)


def log(action: str, **fields) -> None:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    print(
        json.dumps(
            dict(
                time=datetime.now(timezone.utc).isoformat(),
                action=action,
                rss_kib=usage.ru_maxrss,
                cpu_s=usage.ru_utime + usage.ru_stime,
                read_blocks=usage.ru_inblock,
                written_blocks=usage.ru_oublock,
                **fields,
            )
        ),
        flush=True,
    )


def shifted_ids(ids: torch.Tensor, lookahead: int) -> torch.Tensor:
    return torch.cat((ids[1:], ids.new_tensor([lookahead])))


def save(path: Path, value) -> None:
    registry.publish(lambda temp: torch.save(value, temp), path)


def load(path: Path):
    return torch.load(path, mmap=True, weights_only=True)


@torch.inference_mode()
def produce(
    checkpoint: GLM54Checkpoint,
    source: dict,
    ids: torch.Tensor,
    golden_id: str,
    *,
    retain_prefix: bool = False,
    block: int = 128,
    prefix_id: str | None = None,
    hidden_rows: int = 0,
) -> Glm54Golden:
    checkpoint.assert_generation(source)
    n = len(ids)
    cfg = checkpoint.text_config(n)
    if not 0 < n <= checkpoint.config["max_position_embeddings"] or ids.ndim != 1 or ids.dtype != torch.int64:
        raise ValueError("expected nonempty 1-D int64 prompt within the context limit")
    if ids.min() < 0 or ids.max() >= cfg.vocab_size or Path(golden_id).name != golden_id or golden_id in ("", ".."):
        raise ValueError("invalid vocabulary id or golden id")
    root = registry.golden_root() / golden_id
    fields = products(cfg, n, retain_prefix, hidden_rows)
    expected = dict(
        golden_id=golden_id,
        producer=Glm54Golden.producer,
        producer_version=Glm54Golden.producer_version,
        identity=identity(source, ids, retain_prefix=retain_prefix),
        rows=n,
        segment=n,
        token_ids_sha256=registry.token_ids_sha256(ids),
        threads=torch.get_num_threads(),
        block=block,
        products={
            name: dict(kind="sampled_row", start=start, shape=[width], dtype="float64")
            for name, (start, width) in fields.items()
        },
    )
    if hidden_rows:
        expected["identity"]["hidden_rows"] = hidden_rows
        if prefix_id:
            raise ValueError("hidden rows need a complete stack run")
    prefix, offset = None, 0
    if prefix_id:
        prior = registry.open_golden(prefix_id)
        prior_ids = prior.token_ids()
        prefix = open_reference(prefix_id, cfg, source, prior_ids)
        offset = min(prior.rows, n)
        if not prefix.identity["retain_prefix"] or not torch.equal(ids[:offset], prior_ids[:offset]):
            raise ValueError("a compatible complete prefix is required")
        expected["parent"] = prefix_id
    manifest = registry.start_or_resume(root, expected, ids, segments=1)
    if manifest["segments"]:
        return open_reference(golden_id, cfg, source, ids)

    def store(name: str, data: torch.Tensor) -> None:
        lo, width = fields[name]
        sample = data[lo:]
        if data.shape != (n, width) or data.dtype != torch.float64 or not sample.isfinite().all():
            raise ValueError(f"{name} invalid data")
        save(root / f"{name}.pt", sample.clone())

    def read(names: dict) -> dict:
        return checkpoint.tensors(names, dtype=torch.float64)

    restart = root / "restart.pt"
    first = cfg.loop_first_layer
    schedule = loop_schedule(cfg.num_hidden_layers, first, cfg.loop_last_layer, cfg.loop_count)
    gates = checkpoint.loop_gates(dtype=torch.float64)
    embedding = "model.language_model.embed_tokens.weight"
    if offset == n:
        for name in fields:
            if name.startswith("L"):
                store(name, prefix.field(name, 0, n))
        done, x, previous, selection = len(schedule), None, None, None
    elif restart.exists():
        done, x, previous, selection = load(restart)
    else:
        done, x, previous, selection = 0, read({"embed": embedding})["embed"][ids[offset:]], None, None
    log("start", rows=n, done=done, golden_id=golden_id)
    for number, step in enumerate(schedule[done:], done + 1):
        start = time.monotonic()
        i = step.layer
        remove = []
        if step.kind == "gate":
            x, _ = damp_gate_reference(previous, x, **gates[step.loop_pass - 1], eps=cfg.loop_gate_eps)
            previous, selection = None, None
        else:
            if i == first:
                previous = x
            full = cfg.indexer_types[i] == "full"
            bank_path = root / f"bank-{i}.pt"
            selection_path = root / f"selected-{i}.pt"
            bank = None
            if step.loop_pass == 2:
                bank = load(bank_path)
                remove.append(bank_path)
                if full:
                    selection = load(selection_path)
                    remove.append(selection_path)
            elif full:
                selection = None
            if not full and selection is None:
                raise ValueError(f"missing shared selection for L{i}")
            kwargs = {"lazy_experts": True} if offset and n - offset < 32 else {}
            layer = checkpoint.layer(i, dtype=torch.float64, **kwargs)
            past = {}
            if offset:
                kind = "window" if step.loop_pass == 2 else "kv"
                past["prefix_kv"] = prefix.field(f"L{i}.{kind}")
                if selection is None:
                    past["prefix_keys"] = prefix.field(f"L{i}.index")
            loaded = time.monotonic()
            log("loaded", step=number, layer=i, seconds=loaded - start)
            x, kv, keys, selection = decoder(cfg, layer, x, first_bank=bank, shared=selection, block=block, **past)
            del layer, bank
            log("computed", step=number, layer=i, seconds=time.monotonic() - loaded)
            if step.loop_pass == 2:
                store(f"L{i}.window", kv)
            else:
                store(f"L{i}.kv", kv)
                if full:
                    store(f"L{i}.index", keys)
                if step.loop_pass == 1:
                    save(bank_path, kv)
                    if full:
                        save(selection_path, selection)
            del kv, keys
            if hidden_rows:
                store(f"H{i}.pass{step.loop_pass}", x)
        if not x.isfinite().all():
            raise ValueError(f"nonfinite output from step {number}")
        save(restart, (number, x, previous, selection))
        for path in remove:
            path.unlink()
        log("visit", step=number, layer=i, cycle=step.loop_pass, seconds=time.monotonic() - start)
    weights = read({"norm": "model.language_model.norm.weight", "head": "lm_head.weight"})
    hidden = rms_norm(x, weights["norm"], cfg.rms_norm_eps) if x is not None else None
    if prefix is not None:
        prior = prefix.field("normalized", 0, offset)
        hidden = prior if hidden is None else torch.cat((prior, hidden))
    if retain_prefix:
        store("normalized", hidden)
    del x, previous, selection
    logits = weights["head"] @ hidden[-1]
    del weights
    if not logits.isfinite().all():
        raise ValueError("nonfinite LM head")
    token = int(logits.argmax())
    values, indices = logits.topk(2)
    manifest.update(lookahead=token, top2_ids=indices.tolist(), top2_logits=values.tolist())
    embeds = read({"embed": embedding})["embed"][shifted_ids(ids, token)]
    mtp = checkpoint.mtp_weights(dtype=torch.float64)
    layer = checkpoint.layer(cfg.num_hidden_layers, dtype=torch.float64, lazy_experts=True)
    chunks = [mtp_cache(cfg, mtp, layer, embeds[j : j + 5120], hidden[j : j + 5120], j) for j in range(0, n, 5120)]
    for name, tensors in zip(("mtp.kv", "mtp.index"), zip(*chunks)):
        store(name, torch.cat(tensors))
    checkpoint.assert_generation(source)
    manifest["segments"] = [{"start": 0, "end": n}]
    registry.write_manifest(root, manifest)
    result = open_reference(golden_id, cfg, source, ids)
    restart.unlink(missing_ok=True)
    log("complete", token=token, rows=n)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "cache", "trace"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--golden-id", required=True)
    parser.add_argument("--prefix-id", help="Reuse a complete retained CPU prefix for shorter or extended prompts")
    parser.add_argument("--retain-prefix", action="store_true")
    parser.add_argument(
        "--hidden-rows",
        type=int,
        default=0,
        help="Retain the last N FP64 output rows of each trunk visit for eager comparisons",
    )
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    ids = load_file(args.trace / "input/prompt_token_ids.safetensors")["prompt_token_ids"].long().flatten()
    if not 0 < args.rows <= len(ids):
        parser.error("prompt does not cover requested rows")
    produce(
        GLM54Checkpoint(args.checkpoint),
        json.loads((args.cache / "source.json").read_text()),
        ids[: args.rows],
        args.golden_id,
        retain_prefix=args.retain_prefix,
        prefix_id=args.prefix_id,
        hidden_rows=args.hidden_rows,
    )


if __name__ == "__main__":
    main()
