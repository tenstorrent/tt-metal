# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Resolve indexed checkpoint snapshots without importing the device runtime."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class _Shard:
    size: int
    sha256: str
    first_4k_sha256: str


@dataclass(frozen=True)
class _Release:
    root: Path
    metadata: dict[str, str]
    shards: dict[str, _Shard]


# deepseek-ai/DeepSeek-V4.1-Flash-1017 @ 1bae0e1088993b9b82de08f59de5be5a34e42170.
# Register only the shards needed by the current consumer. Shard digests are HF LFS object IDs.
_RELEASES = {
    ("deepseek-v4.1-flash", "1017"): _Release(
        Path("/mnt/weka/model-weights/llm/deepseek-ai/DeepSeek-V4.1-Flash-1017-1bae0e10"),
        metadata={
            "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
            "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
            "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
        },
        shards={
            "model-00047-of-00048.safetensors": _Shard(
                101535150936,
                "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5",
                "cd64a81d589435af01ca9c583fabc1ca0eab256892ff0692c88f0bec63b18890",
            ),
            "model-00048-of-00048.safetensors": _Shard(
                101537926640,
                "9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd",
                "23f0887c86a57dcc1e95ddca818361917f7b65cf8654a0d3800e4a6673b7e071",
            ),
        },
    ),
}


def resolve_checkpoint(model: str, version: str, *, tensors: tuple[str, ...], root: str | Path | None = None) -> Path:
    """Resolve a registered release or a partial mirror with its original metadata and SHA256SUMS.

    Provisioning verifies full shard checksums. At startup, compare that manifest with the pinned
    digests and check actual sizes and first pages to detect mixed mirrors without scanning weights.
    This does not detect arbitrary corruption beyond the sampled pages.
    """
    release = _RELEASES.get((model, version))
    if release is None:
        raise ValueError(f"Unknown checkpoint: {model} {version}")
    if not tensors:
        raise ValueError("Specify required checkpoint tensors")
    root = release.root if root is None else Path(root)
    for name, digest in release.metadata.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Wrong {model} {version} metadata: {root / name}")

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    checksums = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name] = digest
    for name in {index[tensor] for tensor in tensors}:
        shard = release.shards.get(name)
        if shard is None or checksums.get(name) != shard.sha256:
            raise ValueError(f"Unverified {model} {version} shard: {name}")
        path = root / name
        with path.open("rb") as f:
            if path.stat().st_size != shard.size or hashlib.sha256(f.read(4096)).hexdigest() != shard.first_4k_sha256:
                raise ValueError(f"Wrong {model} {version} shard: {path}")
    return root
