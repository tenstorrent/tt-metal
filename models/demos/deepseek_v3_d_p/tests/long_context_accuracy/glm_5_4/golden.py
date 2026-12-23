# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One sampled tail per request. Each physical cache has its own absolute row interval."""

import hashlib
import json
from pathlib import Path

import torch

from models.demos.common.prefill.long_context_accuracy import fp64_golden as registry
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import loop_schedule


def identity(source: dict, ids: torch.Tensor, *, retain_prefix: bool) -> dict:
    hashes = {k: v[3] for k, v in source["files"].items()}
    return {
        "model": "glm_5_4",
        "token_source": registry.token_ids_sha256(ids),
        "weights_sha256": {"checkpoint": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()},
        "config_sha256": hashes["config.json"],
        "precision": "float64",
        "start": 0,
        "end": len(ids),
        "layout": "absolute-natural",
        "retain_prefix": retain_prefix,
        "mtp_levels": 1,
        "decode_levels": 4,
    }


def products(config, rows: int, retain_prefix: bool = False, hidden_rows: int = 0) -> dict[str, tuple[int, int]]:
    """Map each sampled field to (start, width). The pass-2 window is resident only at the end."""
    # The boundary pilot must retain position zero as well as both sides of 5,120.
    lo = 0 if retain_prefix or rows <= 5121 else rows - 5120
    width = config.kv_lora_rank + config.qk_rope_head_dim
    fields = {"mtp.kv": (lo, width), "mtp.index": (lo, config.index_head_dim)}
    if retain_prefix:
        fields["normalized"] = (0, config.hidden_size)
    for i, mode in enumerate(config.indexer_types[: config.num_hidden_layers]):
        fields[f"L{i}.kv"] = lo, width
        if mode == "full":
            fields[f"L{i}.index"] = lo, config.index_head_dim
        if config.loop_first_layer <= i <= config.loop_last_layer:
            fields[f"L{i}.window"] = (0 if retain_prefix else max(0, rows - config.loop_window_size)), width
    if hidden_rows:
        if not 0 < hidden_rows <= rows:
            raise ValueError("bad hidden extent")
        steps = loop_schedule(
            config.num_hidden_layers, config.loop_first_layer, config.loop_last_layer, config.loop_count
        )
        for step in steps:
            if step.kind == "layer":
                fields[f"H{step.layer}.pass{step.loop_pass}"] = (rows - hidden_rows, config.hidden_size)
    return fields


class Glm54Golden(registry.Fp64Golden):
    producer = "glm54-mtp-text"
    producer_version = 1

    def field(self, name: str, start: int | None = None, end: int | None = None) -> torch.Tensor:
        spec = self.manifest["products"][name]
        tensor = torch.load(self.path / f"{name}.pt", mmap=True, weights_only=True)
        lo = spec["start"]
        if tensor.dtype != torch.float64 or list(tensor.shape) != [self.rows - lo, *spec["shape"]]:
            raise registry.GoldenInvalid(f"wrong shape or precision for {name}")
        start = lo if start is None else start
        end = self.rows if end is None else end
        if not lo <= start < end <= self.rows:
            raise ValueError(f"{name} does not cover [{start}, {end})")
        return tensor[start - lo : end - lo]

    def read_sampled(self, end: int | None = None) -> dict[str, torch.Tensor]:
        return {
            name: self.field(name, end=end)
            for name, spec in self.manifest["products"].items()
            if end is None or spec["start"] < end
        }


def open_reference(golden_id: str, config, source: dict, ids: torch.Tensor, *, root: Path | None = None) -> Glm54Golden:
    ref = registry.open_golden(golden_id, root, reader=Glm54Golden)
    keep = ref.identity.get("retain_prefix", False)
    expected = products(config, len(ids), keep, ref.identity.get("hidden_rows", 0))
    expected_id = identity(source, ids, retain_prefix=keep)
    if "hidden_rows" in ref.identity:
        expected_id["hidden_rows"] = ref.identity["hidden_rows"]
    ref.require(identity=expected_id, products=expected)
    if not torch.equal(ref.token_ids(), ids) or ref.rows != len(ids):
        raise registry.GoldenMismatch("wrong prompt")
    for name, (start, width) in expected.items():
        spec = ref.manifest["products"][name]
        if spec != {"kind": "sampled_row", "start": start, "dtype": "float64", "shape": [width]}:
            raise registry.GoldenInvalid(f"wrong interval or schema for {name}")
        ref.field(name)
    token = ref.manifest.get("lookahead")
    if type(token) is not int or not 0 <= token < config.vocab_size:
        raise registry.GoldenInvalid("missing or invalid greedy lookahead")
    return ref
