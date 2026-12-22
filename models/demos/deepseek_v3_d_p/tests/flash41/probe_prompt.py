# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Prepare the SC1 prompt on the host before opening a Galaxy."""

import hashlib
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

CODE_DEBUG = Path(
    "/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/"
    "glm53-1020k-last5120/input/infinitebench_code_debug_1M.txt"
)
WIKITEXT = Path(
    "/mnt/models/agentic-prefill-goldens/deepseek-ai/DeepSeek-V4.1-Flash/" "wikitext-2-raw-v1-train.tokens.safetensors"
)
COUNT = 1044480
DIGESTS = {
    "code_debug": "ca6e99b66ed5a9a81d49d3a0f3de9151ce51be638c02a02b3d2840a1f201dc5a",
    "wikitext": "c31094afc13efe0bf0821d234da5b3ffe7904b9ef050ff664e641086e78cd912",
}


def verify(prompt, ids):
    """Hash the exact prompt, independent of the container header."""
    if prompt not in DIGESTS or ids.shape != (COUNT,) or ids.dtype != np.dtype("<i4"):
        raise ValueError(f"Invalid Flash probe input {prompt}: {ids.shape}, {ids.dtype}")
    digest = hashlib.sha256(ids.tobytes()).hexdigest()
    if digest != DIGESTS[prompt]:
        raise ValueError(f"Unexpected {prompt} token SHA256 {digest}")
    return digest


def tokenize():
    from tokenizers import Tokenizer

    raw = Path(os.getenv("FLASH_SC1_CODE_DEBUG", CODE_DEBUG)).read_bytes()
    if hashlib.sha256(raw).hexdigest() != "48ef1d70bd8d10d5c4c996ec9120ae04d120c0b5069d936f4c8e00d3b5657bc8":
        raise ValueError("Unexpected InfiniteBench code_debug source")
    tokenizer = Tokenizer.from_file(str(Path(os.environ["DSV41_HF"]) / "tokenizer.json"))
    return np.asarray(tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids[:COUNT], dtype="<i4")


if __name__ == "__main__":
    prompt = os.getenv("FLASH_SC1_PROMPT", "code_debug")
    path = os.getenv("FLASH_SC1_PROBE_IDS")
    if path or prompt == "wikitext":
        path = Path(path or WIKITEXT)
        verify(prompt, load_file(path)["token_ids"][:COUNT])
    else:
        path = Path(os.environ["FLASH_SC1_METRICS_DIR"]) / "infinitebench_code_debug.tokens.safetensors"
        ids = tokenize()
        verify(prompt, ids)
        save_file({"token_ids": ids}, path)
    print(path.resolve())
