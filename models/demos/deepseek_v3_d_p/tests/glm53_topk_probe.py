# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 PoC. Sample actual sparse MLA input selections and compare query-wise sets offline."""

import argparse
import csv
from pathlib import Path

import torch
from safetensors.torch import load_file

from models.demos.common.prefill.long_context_accuracy.topk_selection import topk_hits, topk_recall

CHUNK = 5120
K = 2048
WINDOWS = (11, 25, 50, 100, 204)
ARMS = ("baseline", "rounded", "bfp4")


def capture_topk(monkeypatch, mesh, root, windows):
    """Read only after the indexer overlap joins, before sparse attention consumes the IDs."""
    from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.kimi_k3_1.blocks import device_selection, topk_rows
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer

    captured = set()
    original = TtIndexer.finalize_distribution

    def read(indexer, local_indices, state):
        indices = original(indexer, local_indices, state)
        assert state.topk_valid_length is not None
        ordinal, remainder = divmod(state.topk_valid_length, CHUNK)
        assert remainder == 0
        if ordinal in windows:
            layer = indexer.layer_idx
            assert (ordinal, layer) not in captured
            ids = device_selection(topk_rows(mesh, indices, CHUNK, indexer.sp_axis))
            assert ids.shape == (CHUNK, K)
            torch.save(ids.int().as_subclass(torch.Tensor), root / f"topk_{ordinal}_{layer}.pt")
            captured.add((ordinal, layer))
        return indices

    monkeypatch.setattr(TtIndexer, "finalize_distribution", read)
    return captured


def validated(ids, ordinal):
    """Only full probe windows, with at least K real keys at every query."""
    assert ids.dtype in (torch.int32, torch.int64) and ids.shape == (CHUNK, K)
    ordered = ids.sort(dim=1).values
    positions = torch.arange((ordinal - 1) * CHUNK, ordinal * CHUNK)
    assert (ordered[:, 0] >= 0).all() and (ordered[:, -1] <= positions).all(), "invalid or non-causal IDs"
    assert (ordered[:, 1:] > ordered[:, :-1]).all(), "duplicate IDs"
    return ids.long().contiguous()


def recall(got, want):
    return topk_recall(topk_hits(got, want), want)


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def check_cache(root, full, ordinal, layer):
    for tree in (root, full):
        assert (tree / str(ordinal) / "DONE").is_file(), tree
    for kind, size in (("index", 128), ("kv", 576)):
        name = Path(str(ordinal)) / f"{kind}_{layer}.pt"
        tensor = read(root / name)
        assert tensor.shape == (CHUNK, size)
        assert torch.equal(tensor, read(full / name)), f"L3 does not reproduce L78 at {root/name}"


def compare(root, full, trace, output):
    """Compare either a trace directory with terminal vLLM selections or the standalone PyTorch prompt."""
    has_reference = trace.is_dir()
    if has_reference:
        windows = WINDOWS
        tokens = load_file(trace / "input/prompt_token_ids.safetensors")["prompt_token_ids"]
    else:
        from models.demos.deepseek_v3_d_p.tests.glm53_pytorch_ids import PYTORCH_WINDOWS, load_pytorch_ids

        windows = PYTORCH_WINDOWS
        tokens = load_pytorch_ids(trace)
    assert tokens.shape == (CHUNK * windows[-1],)
    for arm in ARMS:
        for tree in (root, full):
            assert torch.equal(read(tree / arm / "tokens.pt"), tokens), tree / arm
    rows, per_query = [], {}
    for ordinal in windows:
        for layer in range(3):
            selections = {}
            for arm in ARMS:
                check_cache(root / arm, full / arm, ordinal, layer)
                ids = read(root / arm / f"topk_{ordinal}_{layer}.pt")
                selections[arm] = validated(ids, ordinal)
            pairs = [("rounded", "baseline"), ("bfp4", "baseline"), ("rounded", "bfp4")]
            if has_reference and ordinal == windows[-1]:
                key = f"dsa_topk_indices_layer_{layer}"
                ids = load_file(trace / "dsa" / key / "rows_00000000_00005120.safetensors")[key]
                selections["vllm"] = validated(ids, ordinal)
                pairs.extend((arm, "vllm") for arm in ARMS)
            for arm, ref in pairs:
                values = recall(selections[arm], selections[ref])
                per_query[(ordinal, layer, arm, ref)] = values
                row = dict(
                    end=ordinal * CHUNK,
                    layer=layer,
                    arm=arm,
                    reference=ref,
                    mean=values.mean().item(),
                    minimum=values.min().item(),
                    p01=values.quantile(0.01).item(),
                    median=values.quantile(0.5).item(),
                    exact_fraction=(values == 1).float().mean().item(),
                )
                rows.append(row)
                print(row, flush=True)
    torch.save(per_query, output.with_suffix(".pt"))
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="L3 captures")
    parser.add_argument("full", type=Path, help="L78 captures")
    parser.add_argument("trace", type=Path, help="Golden trace directory or standalone GLM PyTorch .npy token file")
    parser.add_argument("output", type=Path, help="Paired recall CSV")
    args = parser.parse_args()
    compare(args.root, args.full, args.trace, args.output)
