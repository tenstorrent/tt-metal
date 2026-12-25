# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the ML4-length Flash performance request from the GLM-5.3 CI text."""

import argparse
import hashlib
import json
from pathlib import Path

REQUEST_TOKENS = 1_044_480


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def convert_prompt(source_ids, source, flash, vocab_size, *, count=REQUEST_TOKENS):
    """Share the underlying text across models and preserve its full unpadded prefix."""
    if not source_ids or count <= 0:
        raise ValueError("The benchmark requires a nonempty source and a positive token count")
    text = source.decode(source_ids, skip_special_tokens=False)
    if source.encode(text, add_special_tokens=False).ids != source_ids:
        raise ValueError("Source trace does not round trip with its tokenizer")
    encoded = flash.encode(text, add_special_tokens=False).ids
    if len(encoded) < count:
        raise ValueError(f"Source produced {len(encoded)} Flash tokens, need {count}")
    ids = encoded[:count]
    if min(ids) < 0 or max(ids) >= vocab_size:
        raise ValueError("Flash token outside the checkpoint vocabulary")
    return {
        "model_id": "mistral_5_flash",
        "perf_only": True,
        "n_prompt_tokens": count,
        "token_ids": ids,
        "derived_from": {
            "source_ids_sha256": token_hash(source_ids),
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "flash_token_count": len(encoded),
            "token_ids_sha256": token_hash(ids),
        },
    }


def main():
    import tokenizers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="GLM-5.3 CI trace directory containing metadata.json")
    parser.add_argument("tokenizer", type=Path, help="GLM-5.3 tokenizer.json")
    parser.add_argument("checkpoint", type=Path, help="Flash checkpoint directory")
    parser.add_argument("destination", type=Path, help="New directory for the Flash metadata")
    args = parser.parse_args()
    source = json.loads((args.trace / "metadata.json").read_text())["token_ids"]
    if len(source) != REQUEST_TOKENS:
        parser.error(f"Expected {REQUEST_TOKENS} source tokens, got {len(source)}")
    flash = args.checkpoint / "tokenizer.json"
    metadata = convert_prompt(
        source,
        tokenizers.Tokenizer.from_file(str(args.tokenizer)),
        tokenizers.Tokenizer.from_file(str(flash)),
        json.loads((args.checkpoint / "config.json").read_text())["vocab_size"],
    )
    metadata["derived_from"].update(
        source_tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        flash_tokenizer_sha256=hashlib.sha256(flash.read_bytes()).hexdigest(),
        tokenizers=tokenizers.__version__,
    )
    args.destination.mkdir(parents=True)
    (args.destination / "metadata.json").write_text(json.dumps(metadata, separators=(",", ":")))
    print(json.dumps(metadata["derived_from"], indent=2))


if __name__ == "__main__":
    main()
