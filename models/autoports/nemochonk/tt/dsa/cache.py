# SPDX-License-Identifier: Apache-2.0
"""Optional two-row BFP8_B cache layout for the 1M context arena."""

import ttnn

# Eight layers use 5.625 GiB at this boundary. Includes space for a
# 16-user 32K arena with page guards while keeping full-precision cache rows.
BF16_SLOTS = 576 * 1024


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


def configure(kv, cores, buffers, tiles):
    if kv.shape[-1] == 512:
        assert kv.dtype == ttnn.bfloat16
        return []
    assert kv.shape[-1] == 272 and kv.dtype == ttnn.int32
    for index, count in ((45, 1), (46, 1), (47, tiles), (48, 1)):
        packed = index in (46, 47)
        page = 1088 if packed else 2048
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index, data_format=ttnn.bfloat8_b if packed else ttnn.bfloat16, page_size=page
        )
        buffers.append(ttnn.CBDescriptor(total_size=count * page, core_ranges=cores, format_descriptors=[fmt]))
    return [("BFP8_CACHE", "1"), ("PRECISE_BFP8", "1")]
