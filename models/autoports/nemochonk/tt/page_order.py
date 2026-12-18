# SPDX-License-Identifier: Apache-2.0
"""Logical to physical page permutations for B1 at one million slots."""

LAYOUTS = ("linear", "transpose", "xor", "interleave", "scramble")


def index_pages(order, pages):
    """Map 32768 full pages. Keep padding and any extra blocks in place."""
    import torch

    assert pages >= 32768
    ids = torch.arange(pages)
    p = ids[:32768]
    if order == "transpose":
        # Rank owns 8192 pages. Exchange worker and within-stripe indices.
        new = (p & ~8191) | ((p & 127) << 6) | ((p >> 7) & 63)
    elif order == "xor":
        new = p ^ (p >> 7)
    elif order == "interleave":
        # Eight workers visit adjacent blocks. Keep the other bits fixed.
        new = (p & ~1023) | ((p & 127) << 3) | ((p >> 7) & 7)
    elif order == "scramble":
        new = (p * 13513 + ((p & 127) << 8)) & 32767
    elif order == "linear":
        return ids
    else:
        raise ValueError(order)
    assert new[0] == 0 and torch.equal(new.sort().values, p)
    p.copy_(new)
    return ids


def page_option(parser):
    parser.add_argument(
        "--page-order",
        choices=LAYOUTS,
        help="Experimental physical page permutation for a one-user million-token arena",
    )


def check_order(order, capacity, context):
    if order and (order not in LAYOUTS or capacity != 1 or context != 1048576):
        raise ValueError("Page ordering requires a supported layout, one user and context 1048576")


def cold_table(pages, *, linear=False):
    """Scheduler IDs for the cold timing probe, before any model mapping."""
    import torch

    if linear:
        return torch.arange(1, pages, dtype=torch.int32)[None]
    return (1 + torch.randperm(pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
