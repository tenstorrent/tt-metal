# SPDX-License-Identifier: Apache-2.0
"""Cache layouts for the optional BFP8_B K/V and tiled BF16 index keys."""

import ttnn

TIES_EVEN = False
TILED_INDEX = False
KV_PHASE = False


def pack_index(keys, tiled=None):
    """Map a logical BF16 index page to four physical half-tile pairs."""
    if not (TILED_INDEX if tiled is None else tiled):
        return keys
    assert keys.shape[0] % 32 == 0 and keys.shape[1] == 128
    tiles = keys.reshape(-1, 2, 16, 4, 2, 16).permute(0, 3, 1, 4, 2, 5)
    return tiles.reshape(-1, 8, 4, 128).transpose(1, 2).reshape_as(keys).contiguous()


def unpack_index(keys):
    """Recover logical token rows for bytewise cache checks."""
    if not TILED_INDEX:
        return keys
    banks = keys.reshape(-1, 4, 8, 128).transpose(1, 2)
    return banks.reshape(-1, 4, 2, 2, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape_as(keys)


def allocate(mesh, pages, block_size):
    """Each pair of slots occupies one raw 1088-byte packer tile."""
    assert block_size % 2 == 0
    return ttnn.empty(
        [pages * block_size // 2, 272],
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def configure(kv, cores, buffers, tiles, peer=None):
    if kv.shape[-1] == 512:
        assert kv.dtype == ttnn.bfloat16
        if KV_PHASE:
            assert kv.shape[0] % 32 == 0
            return [("NEMO_KV_PHASE", "1")]
        return []
    assert not KV_PHASE
    assert kv.shape[-1] == 272 and kv.dtype == ttnn.int32
    for index, count in ((45, 1), (46, 1), (47, tiles), (48, 1)):
        packed = index in (46, 47)
        page = 1088 if packed else 2048
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index, data_format=ttnn.bfloat8_b if packed else ttnn.bfloat16, page_size=page
        )
        formats = [fmt]
        if index == 47 and peer is not None:
            formats.append(ttnn.CBFormatDescriptor(buffer_index=peer, data_format=ttnn.bfloat8_b, page_size=page))
        buffers.append(ttnn.CBDescriptor(total_size=count * page, core_ranges=cores, format_descriptors=formats))
    options = [("BFP8_CACHE", "1"), ("PRECISE_BFP8", "1")]
    if TIES_EVEN:
        options.append(("KV_TIES_EVEN", "1"))
    return options
