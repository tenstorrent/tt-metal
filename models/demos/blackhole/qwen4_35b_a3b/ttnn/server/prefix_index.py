# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Page-granular, content-keyed prefix index of ONE DP pair's page pool (P3h; pure Python, no ttnn / vllm).

A node is one 128-token page, keyed by the CHAINED hash of its tokens (key_j = H(key_{j-1}, tokens of page j), salted with the weights / KV-format stamp), so a key fixes the whole prefix [0, 128 (j + 1)) and two
requests with equal prefixes meet at equal keys.  The node owns a page id of the pair's ``SharedPairPool`` (``pool.hold``): the page outlives the request that wrote it, any number of lanes may map it (refcount in the pool,
nothing is copied), and while no lane maps it the page is EVICTABLE: leaf first (a node with an indexed child is never evicted: a cached prefix is truncated from its tail, never from the middle), least recently used among
the leaves.  Pages are immutable once indexed (they lie below the prompt end: decode writes at >= n), so a hit never rewrites a shared page.

The index knows nothing about records (GDN / PLE state): ``Node.record`` is an opaque slot of the owner (``prefix_cache``), ``on_evict(node)`` tells it that the node left.  Same-pair rule: one index per pair, page ids are
pair-local (a hit on the other pair is a miss).

IDX contract (the paged compressed-index path of agent C): KV page id == index page id; a page id is never freed or reused while the index holds it or a lane maps it, so an index tile addressed by it is retained for free.
"""

from __future__ import annotations

import hashlib
import heapq
from typing import Callable, Sequence

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE


def page_keys(tokens: Sequence[int], salt: bytes) -> list[bytes]:
    """Chained 128-bit keys of the FULL pages of ``tokens`` (a partial last page has no key).  ``salt`` = weights / checkpoint / KV-format / page-size stamp: a different model never meets these keys."""
    t = np.asarray(tokens, dtype="<i4")
    h = hashlib.blake2b(bytes(salt), digest_size=16, person=b"qwen4-prefix-v1").digest()
    out = []
    for j in range(len(t) // PAGE):
        h = hashlib.blake2b(h + t[j * PAGE : (j + 1) * PAGE].tobytes(), digest_size=16).digest()
        out.append(h)
    return out


class Node:
    __slots__ = ("key", "parent", "page", "children", "last_use", "record")

    def __init__(self, key: bytes, parent: bytes | None, page: int, last_use: int):
        self.key, self.parent, self.page, self.children, self.last_use = key, parent, int(page), 0, last_use
        self.record = None  # owner-defined (prefix_cache): the record slot hanging on this page, or None


class PrefixIndex:
    def __init__(self, pool, on_evict: Callable[[Node], None] | None = None):
        """``pool`` = this pair's ``SharedPairPool`` (the index installs its reclaim / reference hooks)."""
        self.pool, self.on_evict = pool, on_evict
        self.nodes: dict[bytes, Node] = {}
        self.page_node: dict[int, Node] = {}
        self.heap: list = []  # (last_use, seq, key) of leaf nodes; lazily validated at pop
        self.tick = self.seq = 0
        self.n_unref = 0  # held pages no lane maps (a superset of what eviction can free: a node under a referenced child is stuck until that child's lane is done)
        self.evicted = self.inserted = self.adopted = 0
        self.ver, self._free_ver, self._free = (
            0,
            -1,
            set(),
        )  # ``ver``: bumped by every change of structure or references; ``_free`` = evictable_keys(), valid for ``_free_ver``
        pool.reclaim, pool.evictable, pool.on_ref, pool.on_unref = (
            self.evict,
            lambda: len(self.evictable_keys()),
            self._on_ref,
            self._on_unref,
        )

    # ------------------------------------------------------------------------------------------------------------------ read
    def match(self, keys: Sequence[bytes]) -> list[Node]:
        """The longest resident chain of ``keys`` from the root (pure: nothing is touched, pinned or counted)."""
        out = []
        with self.pool.lock:
            for k in keys:
                n = self.nodes.get(k)
                if n is None:
                    break
                out.append(n)
        return out

    def touch(self, nodes: Sequence[Node]) -> None:
        """LRU: these nodes were just used (a hit pinned them)."""
        with self.pool.lock:
            self.tick += 1
            for n in nodes:
                n.last_use = self.tick
                if n.children == 0 and self.pool.lane_refs[n.page] == 0:
                    self._push(n)  # the old heap entry is stale now

    def evictable_keys(self) -> set:
        """B-2: the nodes eviction can really free = unreferenced AND with no referenced descendant (it frees leaves, so a node under a referenced child is stuck until that child's lane is done).  Exact; recomputed after
        any change (``ver``), so the admission gate's promise ``free + evictable`` is a number the pool can keep.  A node's ancestors are mapped by every lane that maps it (a hit maps the whole chain, a commit
        indexes a lane's own pages under parents on pages the lane maps, or moves the parent onto them: ``insert``), so a tail only gets stuck under a parent another lane still maps, never under a free one.
        """
        with self.pool.lock:
            if self._free_ver != self.ver:
                refs, stuck = self.pool.lane_refs, set()
                for n in self.nodes.values():
                    if refs[n.page] > 0:
                        k = n.parent
                        while k is not None and k not in stuck:
                            a = self.nodes[k]
                            if refs[a.page] > 0:
                                break  # its own walk (it is a node too) covers the ancestors above
                            stuck.add(k)
                            k = a.parent
                self._free = {k for k, n in self.nodes.items() if refs[n.page] == 0 and k not in stuck}
                self._free_ver = self.ver
            return self._free

    @property
    def evictable(self) -> int:
        return len(self.evictable_keys())

    def __len__(self) -> int:
        return len(self.nodes)

    # ------------------------------------------------------------------------------------------------------------------ write
    def insert(self, keys: Sequence[bytes], pages: Sequence[int], lo: int, hi: int) -> list[Node]:
        """Index ``pages[j]`` (page ids of a lane's table, which maps them) under ``keys[j]`` for j in [lo, hi).  A key that is already indexed KEEPS its node (one copy of a prefix; the lane's own page for it
        is freed when the lane releases it).  Needs the parent chain: node j - 1 must exist (j = 0: the root) by the time j is inserted.  Returns the new nodes.
        """
        if not 0 <= lo <= hi <= len(keys) or hi > len(pages):
            raise ValueError(f"insert [{lo}, {hi}) of {len(keys)} keys / {len(pages)} pages")
        new = []
        with self.pool.lock:
            self.tick += 1
            self.ver += 1
            for j in range(lo, hi):
                k = keys[j]
                if k in self.nodes:
                    node = self.nodes[k]
                    if node.page != pages[j] and self.pool.lane_refs[node.page] == 0:
                        self._adopt(
                            node, pages[j]
                        )  # B-2: nobody maps the node's page, the lane maps its own copy: the node moves to the lane's page
                    continue
                parent = keys[j - 1] if j else None
                if parent is not None and parent not in self.nodes:
                    raise ValueError(f"page {j} of the chain has no indexed parent")
                self.pool.hold(
                    pages[j]
                )  # the lane maps it, so it is referenced: it becomes evictable at the lane's release (on_unref)
                n = Node(k, parent, pages[j], self.tick)
                self.nodes[k], self.page_node[n.page] = n, n
                if parent is not None:
                    self.nodes[parent].children += 1
                new.append(n)
            self.inserted += len(new)
        return new

    def _adopt(self, node: Node, page: int) -> None:
        """The lane that computed ``node``'s prefix again maps ``page``; the node's old page is mapped by no lane (a twin that finished first, or a chain that was truncated and is being rebuilt): the node takes the lane's page
        and the old one goes back to the free list.  Content is the same by hit == cold; what changes is that every parent of a tail the lane commits is on a page the lane maps.
        """
        old = node.page
        del self.page_node[old]
        self.n_unref -= 1  # the old page was an unreferenced held page; the new one is mapped by the lane
        self.pool.drop(old)
        self.pool.hold(page)
        node.page = int(page)
        self.page_node[node.page] = node
        self.adopted += 1

    def evict(self, k: int) -> int:
        """Free up to ``k`` pages: unreferenced leaves, least recently used first (a freed leaf may expose its parent).  Returns how many pages went back to the pool."""
        freed = 0
        with self.pool.lock:
            while freed < k:
                n = self._victim()
                if n is None:
                    break
                self._remove(n)
                freed += 1
        return freed

    def _remove(self, n: Node) -> None:
        del self.nodes[n.key], self.page_node[n.page]
        self.n_unref -= 1
        self.evicted += 1
        self.ver += 1
        if n.parent is not None:
            p = self.nodes[n.parent]
            p.children -= 1
            if p.children == 0 and self.pool.lane_refs[p.page] == 0:
                self._push(p)
        self.pool.drop(n.page)
        if self.on_evict is not None:
            self.on_evict(n)

    # ------------------------------------------------------------------------------------------------------------------ eviction order
    def _push(self, n: Node) -> None:
        self.seq += 1
        heapq.heappush(self.heap, (n.last_use, self.seq, n.key))
        if (
            len(self.heap) > 4 * len(self.nodes) + 64
        ):  # stale entries pile up between evictions: rebuild from the eligible nodes
            pool = self.pool
            self.heap = [
                (m.last_use, i, m.key)
                for i, m in enumerate(self.nodes.values())
                if m.children == 0 and pool.lane_refs[m.page] == 0
            ]
            self.seq = len(self.heap)
            heapq.heapify(self.heap)

    def _victim(self) -> Node | None:
        while self.heap:
            lu, _, key = heapq.heappop(self.heap)
            n = self.nodes.get(key)
            if n is None or n.last_use != lu or n.children or self.pool.lane_refs[n.page]:
                continue  # stale entry: gone, touched since, grew a child, or mapped again
            return n
        return None

    def _on_ref(self, page: int) -> None:
        self.n_unref -= 1  # a held page that no lane mapped is mapped now
        self.ver += 1

    def _on_unref(self, page: int) -> None:
        n = self.page_node.get(page)
        if n is None:
            raise RuntimeError(f"page {page} is held but has no node")
        self.n_unref += 1
        self.ver += 1
        self.tick += 1
        n.last_use = (
            self.tick
        )  # LRU clock: the moment a page becomes evictable (the sim stamps a request's pages at its end)
        if n.children == 0:
            self._push(n)

    # ------------------------------------------------------------------------------------------------------------------ audit
    def check(self) -> None:
        """Index invariants from scratch (tests / debug); raises AssertionError."""
        pool = self.pool
        assert len(self.page_node) == len(self.nodes) and {n.page for n in self.nodes.values()} == set(self.page_node)
        kids = {}
        for n in self.nodes.values():
            assert pool.held[n.page], f"node page {n.page} is not held"
            if n.parent is not None:
                assert n.parent in self.nodes, "a node outlived its parent"
                kids[n.parent] = kids.get(n.parent, 0) + 1
        for n in self.nodes.values():
            assert n.children == kids.get(n.key, 0), "children count"
        assert int(pool.held[pool.reserved :].sum()) == len(self.nodes), "held pages != nodes"
        assert self.n_unref == sum(
            1 for n in self.nodes.values() if pool.lane_refs[n.page] == 0
        ), "unreferenced counter"
        busy = (
            set()
        )  # a node is free iff neither it nor any descendant is referenced: from scratch, every referenced node marks itself and all its ancestors
        for n in self.nodes.values():
            if pool.lane_refs[n.page] > 0:
                k = n.key
                while k is not None and k not in busy:
                    busy.add(k)
                    k = self.nodes[k].parent
        assert self.evictable_keys() == set(self.nodes) - busy, "evictable set"
        assert pool.evictable() == len(self.evictable_keys()), "the pool's evictable hook is not the exact set"
        pool.check()
