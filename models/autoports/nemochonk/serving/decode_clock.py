# SPDX-License-Identifier: Apache-2.0
"""One record per completed sampled decode. Words are transferred in the existing token readback."""

MASK = (1 << 32) - 1


def observe(stream, submitted, count, words):
    if not 1 <= count <= 16 or words.numel() != 32:
        raise ValueError("Expected one padded token page")
    magic, begin, batch, b_inv, end, e_inv = (int(x) & MASK for x in words.flatten()[24:30].tolist())
    if (
        magic != 0x4E454D4F
        or batch != 1 << (count - 1).bit_length()
        or (begin ^ b_inv) != MASK
        or (end ^ e_inv) != MASK
    ):
        raise ValueError(f"Damaged hardware clock record, batch {batch} requested {count}")
    stream.write(f"{submitted} {batch} {begin} {end}\n")
