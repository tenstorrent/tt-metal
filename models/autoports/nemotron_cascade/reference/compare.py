# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced metrics and replay on the vLLM adapter's logits path."""

import argparse
import json
from pathlib import Path

import torch


def compare(logits, golden, bucket_size=128):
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
    return rows


def replay(adapter, cache, golden, chunk=4096, resume_at=None):
    """Return the last prefill logit and all following decode logits."""
    tokens = golden["tokens"].int().reshape(1, -1)
    positions = golden.get("positions", torch.arange(tokens.numel()))
    start = int(positions[0])
    if not torch.equal(positions, torch.arange(start, tokens.numel())):
        raise ValueError("Replay requires a contiguous suffix of next-token logits")
    pages = (tokens.numel() + 127) // 128
    table = torch.arange(1, pages + 1, dtype=torch.int32).reshape(1, -1)
    pos = 0
    if resume_at is not None and not 0 < resume_at <= start:
        raise ValueError("Resume position must be inside the prefill")
    for boundary in ([resume_at] if resume_at is not None else []) + [start + 1]:
        while pos < boundary:
            end = min(boundary, pos + chunk)
            out = adapter.prefill_forward(tokens[:, :end], [pos], [end], table, cache, empty_slots=[0])
            pos = end
            print(f"Prefill through {pos} of {start + 1}", flush=True)
    rows = [out[0, 0].float().clone()]
    for i in range(pos, tokens.numel()):
        item = adapter.decode_forward(tokens[:, i : i + 1], torch.tensor([i], dtype=torch.int32), table, cache)
        rows.append(item[0, 0].float().clone())
        if i % 128 == 0:
            print(f"Decode position {i}", flush=True)
    adapter.release_request(0)
    return torch.stack(rows)


def main():
    from transformers import AutoConfig

    import ttnn

    from ..tt.generator_vllm import CascadeForCausalLM
    from ..tt.layer import Weights

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", nargs="+", type=Path)
    parser.add_argument("--chunk", type=int, default=4096)
    args = parser.parse_args()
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
        adapter = CascadeForCausalLM.initialize_vllm_model(cfg, mesh, 16, 1048576)
        cache = adapter.allocate_kv_cache((8193, 1, 128, 128), None, 6)
        adapter.generator.prepare_traces([1], sample=False)
        for path in args.trajectories:
            golden = torch.load(path, mmap=True, weights_only=True)
            cold = replay(adapter, cache, golden, args.chunk)
            print(json.dumps(dict(input=str(path), cold=compare(cold, golden))), flush=True)
            if "positions" in golden:
                split = int(golden["positions"][0]) // 2
                if split:
                    resumed = replay(adapter, cache, golden, args.chunk, split)
                    delta = (resumed - cold).abs().max().item()
                    print(
                        json.dumps(dict(input=str(path), resumed=compare(resumed, golden), max_delta=delta)), flush=True
                    )
        adapter.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
