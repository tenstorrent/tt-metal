# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced metrics and replay on the vLLM adapter's logits path."""

import argparse
import json
import os
from pathlib import Path

import torch


def compare(logits, golden, bucket_size=128, *, aggregate=False):
    """KL(fp32 || candidate) in nats and exact top-1 agreement per position bucket."""
    ref = golden["logits"]
    if logits.shape != ref.shape or logits.ndim != 2:
        raise ValueError(f"Logit shape mismatch: {logits.shape}, expected {ref.shape}")
    mask = golden["score_mask"]
    positions = golden.get("positions", torch.arange(len(mask)))
    if mask.shape != (len(ref),) or mask.dtype != torch.bool or not mask.any():
        raise ValueError("Invalid next-token score mask")
    kl, agree = [], []
    for r, t in zip(ref.split(16), logits.split(16), strict=True):
        p, q = r.double().log_softmax(-1), t.double().log_softmax(-1)
        kl.append((p.exp() * (p - q)).sum(-1))
        agree.append(p.argmax(-1) == q.argmax(-1))
    kl = torch.cat(kl)
    agree = torch.cat(agree)
    if not torch.isfinite(kl).all():
        raise ArithmeticError("Nonfinite distribution")
    rows = []
    if aggregate:
        totals = dict(
            count=int(mask.sum()),
            kl_mean=float(kl[mask].mean()),
            kl_p95=float(kl[mask].quantile(0.95)),
            top1=float(agree[mask].double().mean()),
            matches=int(agree[mask].sum()),
        )
    # Include the prefill boundary in the first bucket.
    bucket = (positions - positions[0]) // bucket_size
    for i in torch.unique(bucket):
        selected = (bucket == i) & mask
        if selected.any():
            rows.append(
                dict(
                    first=int(positions[selected].min()),
                    last=int(positions[selected].max()),
                    count=int(selected.sum()),
                    kl_mean=float(kl[selected].mean()),
                    kl_p95=float(kl[selected].quantile(0.95)),
                    top1=float(agree[selected].double().mean()),
                )
            )
    if aggregate:
        return dict(overall=totals, buckets=rows)
    return rows


def replay(adapter, cache, golden, chunk=4096, resume_at=None, *, restore=0, sequential=False):
    """Return the last prefill logit and all following decode logits."""
    tokens = golden["tokens"].int().reshape(1, -1)
    positions = golden.get("positions", torch.arange(tokens.numel()))
    start = int(positions[0])
    if not torch.equal(positions, torch.arange(start, tokens.numel())):
        raise ValueError("Replay requires a contiguous suffix of next-token logits")
    pages = (tokens.numel() + 127) // 128
    table = torch.arange(1, pages + 1, dtype=torch.int32).reshape(1, -1)
    if not 0 <= restore <= start or (restore and resume_at is not None):
        raise ValueError("Invalid prefix restore range")
    pos = restore
    if resume_at is not None and not 0 < resume_at <= start:
        raise ValueError("Resume position must be inside the prefill")
    if sequential and (resume_at or restore):
        raise ValueError("Sequential probe requires a cold start")
    prefill = 1 if sequential else start + 1
    for boundary in ([resume_at] if resume_at is not None else []) + [prefill]:
        while pos < boundary:
            end = min(boundary, pos + chunk)
            out = adapter.prefill_forward(
                tokens[:, :end],
                [pos],
                [end],
                table,
                cache,
                empty_slots=[0],
                original_prompt_lens=[start + 1],
                prefill_sampling_mask=[end == start + 1],
            )
            pos = end
            print(f"Prefill through {pos} of {start + 1}", flush=True)
    rows = [out[0, 0].float().clone()] if pos > start else []
    for i in range(pos, tokens.numel()):
        item = adapter.decode_forward(tokens[:, i : i + 1], torch.tensor([i], dtype=torch.int32), table, cache)
        if i >= start:
            rows.append(item[0, 0].float().clone())
        if i % 128 == 0:
            print(f"Decode position {i}", flush=True)
    adapter.release_request(0)
    return torch.stack(rows)


def main():
    from transformers import AutoConfig

    import ttnn

    from ..tt.generator_vllm import CachedCascadeForCausalLM, CascadeForCausalLM, PromptCascadeForCausalLM
    from ..tt.layer import Weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", nargs="+", type=Path)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Use the cached adapter and replay each eligible prefix via a second request",
    )
    parser.add_argument("--logits-dir", type=Path, help="Save logits for per-position analysis")
    parser.add_argument(
        "--exact-directory",
        type=Path,
        help="Require every logit to equal a previous --logits-dir run, including tool rows",
    )
    parser.add_argument("--serial-probe", action="store_true", help="Additionally replay using only one prompt token")
    args = parser.parse_args()
    if args.exact_directory and not args.exact_directory.is_dir():
        parser.error("Expected an existing replay directory")
    if args.logits_dir and args.exact_directory and args.logits_dir.resolve() == args.exact_directory.resolve():
        parser.error("Choose a separate output directory for candidate logits")
    if args.logits_dir:
        args.logits_dir.mkdir(parents=True, exist_ok=True)

    def record(path, mode, logits):
        name = f"{path.stem}-{mode}.pt"
        if args.logits_dir:
            torch.save(logits, args.logits_dir / name)
        if args.exact_directory:
            previous = args.exact_directory / name
            expected = torch.load(previous, mmap=True, weights_only=True)
            torch.testing.assert_close(logits, expected, rtol=0, atol=0)
            print(f"Exact replay of {previous} ({logits.numel()} logits)", flush=True)

    if args.chunk <= 0:
        parser.error("Chunk size must be positive")
    torch.set_num_threads(4)
    cfg = AutoConfig.from_pretrained(Weights().path, local_files_only=True)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=192000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        # Mirror serving/serve.sh --prefix. Incomplete chunks omit the
        # vocabulary projection. Final chunks request full host logits.
        cached_type = (
            PromptCascadeForCausalLM if os.getenv("CASCADE_DEVICE_PREFILL", "1") == "1" else CachedCascadeForCausalLM
        )
        adapter_type = cached_type if args.cached else CascadeForCausalLM
        print(f"Replay adapter {adapter_type.__name__}", flush=True)
        adapter = adapter_type.initialize_vllm_model(cfg, mesh, 16, 1048576)
        pages = adapter_type.get_max_tokens_all_users() // 128 + 16
        cache = adapter.allocate_kv_cache((pages, 1, 128, 128), None, 6)
        adapter.generator.prepare_traces([1], sample=False)
        for path in args.trajectories:
            golden = torch.load(path, mmap=True, weights_only=True)
            cold = replay(adapter, cache, golden, args.chunk)
            record(path, "cold", cold)
            print(json.dumps(dict(input=str(path), cold=compare(cold, golden, aggregate=True))), flush=True)
            if "positions" not in golden:
                continue
            start = int(golden["positions"][0])
            if args.cached:
                # The preceding request released its row. Retain the same
                # attention pages, just as vLLM would on a cache hit.
                prefix = adapter.generator.prefix
                split = prefix.clip(golden["tokens"], start)
                if split != (start // 128) * 128:
                    raise AssertionError(f"Expected aligned snapshot ending at {start//128*128}, got {split}")
                if not split:
                    continue
                hits = prefix.hits
                resumed = replay(adapter, cache, golden, args.chunk, restore=split)
                if prefix.hits != hits + 1:
                    raise AssertionError("No physical Mamba restore on the second request")
            else:
                split = start // 2
                if not split:
                    continue
                resumed = replay(adapter, cache, golden, args.chunk, split)
            record(path, "cached" if args.cached else "resumed", resumed)
            delta = (resumed - cold).abs().max().item()
            print(
                json.dumps(
                    dict(
                        input=str(path),
                        resume_at=split,
                        cached=args.cached,
                        resumed=compare(resumed, golden, aggregate=True),
                        max_delta=delta,
                    )
                ),
                flush=True,
            )
            if args.cached:
                torch.testing.assert_close(resumed, cold, rtol=0, atol=0)
            if args.serial_probe:
                serial = replay(adapter, cache, golden, args.chunk, sequential=True)
                record(path, "serial", serial)
                print(
                    json.dumps(
                        dict(
                            input=str(path),
                            serial=compare(serial, golden, aggregate=True),
                            max_delta=(serial - cold).abs().max().item(),
                        )
                    ),
                    flush=True,
                )
        adapter.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
