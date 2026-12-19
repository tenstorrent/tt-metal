# SPDX-License-Identifier: Apache-2.0
"""Host counterpart of packed_kv::BankOrder, used only for cache diagnostics."""


def slots(tokens):
    """Keep 32-row physical pages intact and vary the bank per page."""
    return tokens ^ (((tokens >> 5) ^ (tokens >> 9)) & 7)


def permute(data):
    """Self-inverse. Input and result are in physical-page order."""
    import torch

    if data.ndim != 2 or data.shape[0] % 32 or data.shape[1] != 512 or data.dtype != torch.bfloat16:
        raise ValueError("Expected complete physical pages of BF16 KV rows")
    ids = slots(torch.arange(len(data), device=data.device))
    return data.index_select(0, ids)
