# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The first rank's media embedding reader for an MLA adapter that takes media (Mistral Large 4): Kimi-K3's and
MiniMax-M3's contract, so a deployment's settings carry over."""

from __future__ import annotations

import os
from types import ModuleType


def open_media_reader(params, hidden: int, media_format: ModuleType):
    """The image-embedding reader, or None when this run takes no media.

    With ``params.media_max_refs`` (PREFILL_MEDIA_MAX_REFS) > 0 on the first rank: the Mooncake reader when
    PREFILL_MEDIA_STORE_MASTER is set, else the shared stub reader (values in ``media_format``, rows of width
    ``hidden``) when PREFILL_MEDIA_STUB_EMBEDDINGS=1, else refuse.
    """
    if not (params.is_first_rank and params.media_max_refs):
        return None
    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

    media_store_config = MediaEmbeddingStoreConfig.from_env()
    if media_store_config is not None:  # imports Mooncake only when the store is on
        from models.common.multimedia_store.mooncake_store import MooncakeEmbeddingReader

        return MooncakeEmbeddingReader.open(media_store_config)
    if os.environ.get("PREFILL_MEDIA_STUB_EMBEDDINGS") == "1":
        from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader

        return StubEmbeddingReader(media_format, hidden)
    raise ValueError(
        "PREFILL_MEDIA_MAX_REFS > 0 needs the media embedding store (PREFILL_MEDIA_STORE_MASTER) "
        "or PREFILL_MEDIA_STUB_EMBEDDINGS=1"
    )
