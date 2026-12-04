# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""How prefill reads the media embeddings the encoder service stored for this host."""

from typing import NamedTuple, Protocol, Sequence


class Missing(KeyError):
    """No value is stored under the media key."""


class StoreUnavailable(RuntimeError):
    """The embedding store cannot serve the request; StoreUnreachable when it is down as a whole."""


class StoreUnreachable(StoreUnavailable):
    """The whole store is down, e.g. its master is unreachable, so no value can be read."""


class ReadBufferUnavailable(StoreUnavailable):
    """The reader cannot register a read buffer large enough for the batch's reads from other hosts, so none of them
    can be read."""


class FetchRequest(NamedTuple):
    """Bytes [offset, offset + length) of the value under media_key; length -1 runs to the end of the value."""

    media_key: bytes
    """Any bytes, e.g. the 32-byte SHA-256 the encoder service returns."""
    offset: int = 0
    length: int = -1


class EmbeddingReader(Protocol):
    """Reads media embeddings by media key.

    Fetches return borrowed, read-only views, not copies. A view may point into the store's own memory, which stays
    put only for a while after the fetch (with Mooncake, the lookup's lease, then the writer's soft pin), or into a
    buffer the reader reuses, which the next fetch overwrites. close() can invalidate either kind. So copy what you
    need (e.g. to device staging) right after a fetch and before the next one, and keep no view past that."""

    def fetch(self, media_key: bytes) -> memoryview:
        """The stored value under media_key, in the model's format, as a borrowed view (see the class docstring).
        Raises Missing, StoreUnavailable, or ValueError for a key the store rejects."""

    def fetch_batch(self, requests: Sequence[FetchRequest]) -> list[memoryview | Exception]:
        """For each request, in order, its bytes as a borrowed view (see the class docstring), or the error that
        failed that request alone: Missing, StoreUnavailable (ReadBufferUnavailable for a read from another host),
        or ValueError for a request the store rejects. Raises only what fails the whole batch: StoreUnreachable, or
        StoreUnavailable."""

    def size(self, media_key: bytes) -> int:
        """Bytes stored under media_key, e.g. to size a staging buffer before fetching. Raises Missing,
        StoreUnavailable, or ValueError for a key the store rejects."""

    def close(self) -> None:
        """Leaves the store; later reads raise StoreUnavailable. Views a fetch returned may be invalid afterwards."""
