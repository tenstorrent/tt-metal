import pytest
import torch

from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk
from models.demos.qwen38_flash_next.tt.slots import SKIP


def test_prefill_chunk_metadata():
    valid = torch.tensor([[128, 65], [0, 96]])
    ends = torch.tensor([[False, True], [False, True]])

    result = PrefillChunk._values(0, 128, valid, ends, 4)
    actual_valid, actual_ends, rows, blocks, tail, keep = result

    assert torch.equal(actual_valid, valid)
    assert torch.equal(actual_ends, ends)
    assert rows.tolist() == [[0, 0], [SKIP, 0]]
    assert blocks.tolist() == [[0, 0], [SKIP, 0]]

    assert tail.shape == (2, 2, 1, 128)
    assert tail[0, 1, 0, 64] == 1
    assert tail[0, 1, 0, 65] == 0
    assert tail[1, 1].sum() == 0  # 96 tokens form complete 4-token blocks
    assert tail[0, 0].sum() == 0

    assert keep[0, 0, 0, 0] == 1
    assert keep[0, 1, 0, 0] == 0
    assert keep[1, 0, 0, 0] == 1
    assert keep[1, 1, 0, 0] == 0


@pytest.mark.parametrize(
    "valid,ends",
    [
        ([[129]], [[False]]),
        ([[0]], [[True]]),
        ([[-1]], [[False]]),
    ],
)
def test_prefill_chunk_rejects_invalid_metadata(valid, ends, expect_error):
    with expect_error(ValueError, ".*"):
        PrefillChunk._values(0, 128, torch.tensor(valid), torch.tensor(ends), 4)
