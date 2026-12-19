"""Evict our weight cache's pages from the host page cache (posix_fadvise DONTNEED; files unchanged).

Why: every whole-model load reads ~117 GB of weight cache (/home/ttuser/bringup-nemochonk-claude/cache); with the
other files of this host the page cache cannot hold it, so each load re-reads pages the previous load's pages had
pushed out. Those workingset refaults are memory stalls: loads pushed the session's memory pressure to 25-55 %
(memmon.log, 14:05Z 55 % for 30 s), and systemd-oomd kills the session at 50 % for 20 s. Invalidated pages leave no
workingset shadow, so the next load reads from disk (NVMe ~4.8 GB/s, measured) without refault stalls, and free
memory is high when it starts. devjob.sh runs this before every whole-board job.
"""
import os
import sys

DONTNEED = os.POSIX_FADV_DONTNEED
total = 0
for root in sys.argv[1:]:
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                if os.path.islink(p):
                    continue
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, DONTNEED)
                    total += os.fstat(fd).st_size
                finally:
                    os.close(fd)
            except OSError:
                pass
print(f"[drop_cache] fadvise DONTNEED over {total / 1e9:.1f} GB", flush=True)
