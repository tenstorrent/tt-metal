# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Guard the native Flash 1017 reference against a different checkpoint with identical shard metadata."""

from pathlib import Path

from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint


def check_flash_reference(root: Path) -> None:
    FlashCheckpoint(root).verify_revision()


if __name__ == "__main__":
    import sys

    check_flash_reference(Path(sys.argv[1]))
    print("Flash reference sentinels match")
