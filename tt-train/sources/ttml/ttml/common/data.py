# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import logging
import os
import sys

import numpy as np
from datasets import load_dataset

# Redirect datasets library logging to stdout (non-error) / stderr (error)
# to avoid all messages going to stderr by default.
_datasets_logger = logging.getLogger("datasets")
_datasets_logger.handlers.clear()
_datasets_logger.propagate = False
_ds_stdout_handler = logging.StreamHandler(sys.stdout)
_ds_stdout_handler.setLevel(logging.DEBUG)
_ds_stdout_handler.addFilter(lambda r: r.levelno < logging.ERROR)
_ds_stderr_handler = logging.StreamHandler(sys.stderr)
_ds_stderr_handler.setLevel(logging.ERROR)
_datasets_logger.addHandler(_ds_stdout_handler)
_datasets_logger.addHandler(_ds_stderr_handler)


def load_shakespeare_text():
    root = os.environ["TT_METAL_HOME"]
    # A tt-metal build downloads the file to data/, a standalone tt-train build to tt-train/data/.
    path = f"{root}/data/shakespeare.txt"
    if not os.path.isfile(path):
        path = f"{root}/tt-train/data/shakespeare.txt"
    ds = load_dataset("text", data_files={"train": path})
    text = "\n".join(ds["train"]["text"])
    return text


PAD_TOKEN = "<PAD>"
BEGIN_TOKEN = "<BEG>"
END_TOKEN = "<END>"


class CharTokenizer:
    def __init__(
        self,
        text: str,
        add_padding_token: bool = True,
        add_begin_end_tokens: bool = True,
    ):
        # Sorted stable alphabet for reproducibility (matching C++ std::set order)
        chars = sorted(list(set(text)))

        self.stoi = {}
        self.itos = []

        if add_padding_token:
            self.stoi[PAD_TOKEN] = 0
            self.itos.append(PAD_TOKEN)

        for ch in chars:
            if ch in self.stoi:
                continue
            self.stoi[ch] = len(self.itos)
            self.itos.append(ch)

        if add_begin_end_tokens:
            self.stoi[BEGIN_TOKEN] = len(self.itos)
            self.itos.append(BEGIN_TOKEN)
            self.stoi[END_TOKEN] = len(self.itos)
            self.itos.append(END_TOKEN)

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, s: str):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


def get_batch(split_ids: np.ndarray, seq_len: int, batch_size: int):
    n = len(split_ids) - seq_len - 1
    ix = np.random.randint(0, n, size=(batch_size,))
    x = np.stack([split_ids[i : i + seq_len] for i in ix], axis=0)  # [B, T]
    y = np.stack([split_ids[i + 1 : i + seq_len + 1] for i in ix], axis=0)  # [B, T] next-token targets
    return x.astype(np.uint32), y.astype(np.uint32)
