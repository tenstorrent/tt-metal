# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 Flash text prefill inputs, before device placement."""

import ctypes
import json
import mmap
import sys
from pathlib import Path

import numpy as np
import torch
from sympy import nextprime
from tokenizers import Regex, Tokenizer, normalizers

from models.demos.deepseek_v3_d_p.tt.v4.weights import load_checkpoint_tensors


def _compressed_ids(tokenizer: Tokenizer) -> torch.Tensor:
    # Match training's first-seen numbering. Preserve a single whitespace token
    # through Strip, and distinguish incomplete UTF-8 sequences by their raw token.
    sentinel = "\ue000"
    normalize = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    seen = {}
    ids = []
    for i in range(tokenizer.get_vocab_size()):
        text = tokenizer.decode([i], skip_special_tokens=False)
        key = tokenizer.id_to_token(i) if "\ufffd" in text else (normalize.normalize_str(text) or text)
        ids.append(seen.setdefault(key, len(seen)))
    return torch.tensor(ids, dtype=torch.long)


def _advise_sparse_reads(tensor: torch.Tensor) -> None:
    # Linux read-ahead on these random lookups can read tens of GB per
    # chunk. safetensors exposes the mapped storage only as a tensor, so
    # advise libc directly, limiting the hint to whole pages inside it.
    if sys.platform != "linux" or not tensor.is_contiguous() or tensor.device.type != "cpu":
        return
    page = mmap.PAGESIZE
    ptr = tensor.data_ptr()
    start = (ptr + page - 1) // page * page
    end = (ptr + tensor.nbytes) // page * page
    if start < end:
        ctypes.CDLL(None).madvise(ctypes.c_void_p(start), ctypes.c_size_t(end - start), mmap.MADV_RANDOM)


class EngramInputs:
    """Share one checkpoint across requests. Only the caller owns request history."""

    def __init__(self, checkpoint_dir: Path):
        config = json.loads((checkpoint_dir / "config.json").read_text())["text_config"]
        self._token_map = _compressed_ids(Tokenizer.from_file(str(checkpoint_dir / "tokenizer.json")))
        vocab = int(self._token_map.max()) + 1
        if vocab != config["engram_compressed_vocab_size"]:
            raise ValueError(f"Engram compressed vocabulary mismatch, got {vocab}")
        self._vocab = vocab
        pad = config["engram_pad_token_id"]
        if not 0 <= pad < len(self._token_map):
            raise ValueError("Invalid Engram pad token")
        self._pad = int(self._token_map[pad])
        self._layers = config["engram_layer_ids"]
        order, heads = config["engram_max_ngram_size"], config["engram_n_heads"]
        dim = config["engram_head_dim"]
        if order != 4 or heads <= 0 or dim <= 0 or dim % 32:
            raise ValueError("Expected four-gram Engram with 32-element scale groups")

        # Consecutive primes across all layers, but row offsets restart per table.
        prime = config["engram_vocab_size"] - 1
        primes = []
        multipliers = []
        bound = (np.iinfo(np.int64).max // vocab) // 2
        for layer in self._layers:
            for _ in range((order - 1) * heads):
                prime = int(nextprime(prime))
                primes.append(prime)
            rng = np.random.default_rng(10007 * layer)
            multipliers.append(2 * rng.integers(bound, size=order, dtype=np.int64) + 1)
        self._multipliers = torch.from_numpy(np.stack(multipliers))
        self._primes = torch.tensor(primes).view(len(self._layers), order - 1, heads)
        sizes = self._primes.flatten(1)
        self._offsets = sizes.cumsum(1) - sizes
        counts = sizes.sum(1).tolist()
        if counts != config["engram_num_embeddings"]:
            raise ValueError("Engram bucket sizes disagree with checkpoint")

        self._tables = {}
        for layer, count in zip(self._layers, counts):
            prefix = f"layers.{layer}.engram.embed"
            weight, scale = f"{prefix}.weight", f"{prefix}.scale"
            tensors = load_checkpoint_tensors(checkpoint_dir, [weight, scale])
            w, s = tensors[weight], tensors[scale]
            if (
                w.shape != (count, dim)
                or s.shape != (count, dim // 32)
                or w.dtype != torch.float8_e4m3fn
                or s.dtype != torch.float8_e8m0fnu
            ):
                raise ValueError(f"Expected {prefix} FP8 [{count}, {dim}] with one E8M0 scale per 32 columns")
            _advise_sparse_reads(w)
            _advise_sparse_reads(s)
            # Byte views support CPU indexing and retain the safetensors mappings.
            self._tables[layer] = w.view(torch.uint8), s.view(torch.uint8)

    def _hashes(self, sequence: torch.Tensor) -> torch.Tensor:
        # [valid, layer, lookback], current token first. A missing predecessor
        # also blocks every earlier token from the n-gram.
        windows = sequence.unfold(0, 4, 1).flip(1)
        windows.masked_fill_((windows == -1).cummax(1).values, self._pad)
        products = windows[:, None, :] * self._multipliers
        rolling = products[..., 0]
        hashes = []
        for i, prime in enumerate(self._primes.unbind(1), start=1):
            rolling = rolling ^ products[..., i]
            hashes.append(rolling.unsqueeze(-1) % prime)
        return torch.cat(hashes, dim=-1) + self._offsets

    def __call__(
        self, tokens: torch.Tensor, *, valid: int, history: torch.Tensor | None = None
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Prepare one natural-order CPU token vector, consuming only its first valid entries.

        Return BF16 [chunk, width] per layer, zero beyond valid, and the next
        three compressed ids (oldest first, -1 for missing). Pass the returned
        history to continue this request, or None to start a new request.
        """
        if (
            tokens.ndim != 1
            or tokens.device.type != "cpu"
            or tokens.dtype not in (torch.int32, torch.int64, torch.uint32)
        ):
            raise ValueError("Expected a CPU vector of integer token ids")
        if not 0 <= valid <= len(tokens):
            raise ValueError("Invalid token count")
        if history is None:
            history = torch.full((3,), -1, dtype=torch.long)
        if (
            history.shape != (3,)
            or history.dtype != torch.long
            or history.device.type != "cpu"
            or ((history < -1) | (history >= self._vocab)).any()
        ):
            raise ValueError("Expected three compressed ids or -1 for missing history")
        ids = tokens[:valid].long()
        if ((ids < 0) | (ids >= len(self._token_map))).any():
            raise ValueError("Token outside Engram vocabulary")
        sequence = torch.cat([history, self._token_map[ids]])
        rows = {}
        if valid:
            hashes = self._hashes(sequence)
        for i, layer in enumerate(self._layers):
            weight, scale = self._tables[layer]
            output = torch.zeros(len(tokens), self._offsets.size(1) * weight.size(1), dtype=torch.bfloat16)
            if valid:
                indices = hashes[:, i]
                values = weight[indices].view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
                scales = scale[indices].view(torch.float8_e8m0fnu).float()
                output[:valid] = (values * scales.unsqueeze(-1)).flatten(1)
            rows[layer] = output
        return rows, sequence[-3:].clone()
