# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read files ahead of their use so they are in the page cache when the loader asks for them.

A weight load reads one file and then uploads it, so storage and the upload take turns. Reading
the next few files from a small thread pool while the current one uploads hides whichever is
shorter. Reads go through the page cache, so the loader's later read of the same file is a memory
copy. Errors are swallowed: a failed prefetch only means the loader reads the file itself.
"""

import os
from concurrent.futures import Future, ThreadPoolExecutor

_CHUNK = 8 << 20


class FilePrefetcher:
    """Keeps up to ``ahead`` files of ``paths`` read in advance of the one being consumed.

    Use as a context manager and call ``wait(i)`` before loading ``paths[i]``. Several files are
    read at once, one per worker, which suits network storage better than splitting one file.
    """

    def __init__(self, paths, ahead: int = 8, workers: int = 8):
        self._paths = list(paths)
        self._ahead = ahead
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prefetch")
        self._futures: dict[int, Future] = {}
        self._next = 0
        self._submit_until(ahead)

    def _read(self, path):
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            mv = memoryview(bytearray(_CHUNK))
            off = 0
            while (n := os.preadv(fd, [mv], off)) > 0:
                off += n
        except OSError:
            pass
        finally:
            os.close(fd)

    def _submit_until(self, end):
        while self._next < min(end, len(self._paths)):
            self._futures[self._next] = self._pool.submit(self._read, self._paths[self._next])
            self._next += 1

    def wait(self, i: int):
        """Blocks until ``paths[i]`` has been read and starts reading further ahead."""
        self._submit_until(i + 1 + self._ahead)
        fut = self._futures.pop(i, None)
        if fut is not None:
            fut.result()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for fut in self._futures.values():
            fut.cancel()
        self._pool.shutdown(wait=True)
        return False
