# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-tier prefix cache (Strata S1, option C — pending the user's pick): snapshots of a decode slot's state at
prefix lengths that are multiples of BLOCK tokens, kept in host memory under an LRU byte budget.

An entry's key is the hash chain of the prefix's BLOCK-token blocks (block i's key hashes block i - 1's key and its
tokens, as vLLM's prefix caching does), so a lookup walks the prompt's blocks and stops at the first miss. The value
is whatever the engine stores for that prefix — ResidentModel.snapshot_to_host(snapshot_slot(s, n_tokens=h)) — and
its size in bytes. A hit h restores the snapshot into the request's slot (restore_slot), then PPPrefill.load_prefix /
run_from prefill only the rest (h is a multiple of BLOCK = 1,024: every PP chunk size divides it).
"""
import ctypes
import hashlib
import os
from collections import OrderedDict

BLOCK = 1024
# (Strata (나)) host entries given up hand their pages back to the OS: glibc keeps freed memory in its heap, and an LRU
# over entries of changing sizes, built through temporary host buffers on several threads, fragments it (its dynamic
# mmap threshold climbs to the pieces' size after the first frees) — rc-20261128c's W2 (24 x 128K, 77 evictions)
# took the container to 63.4 GiB for a 55.7 GB tier. MALLOC_MMAP_THRESHOLD_ = 1 MB kept it at 56.4 GiB but put
# every large allocation of the decode loop through mmap (speculating steps at 4 users 51.5 vs 42.5 ms). Instead,
# malloc_trim(0) once at least TRIM_GB of entries were given up (on the store path, after the evictions; ~50 ms per
# 2.5 GB in a CPU probe). 0 = never.
TRIM_GB = float(os.environ.get("RESIDENT_HOST_TRIM_GB", "1"))


class _Trim:
    """bytes of host entries given up since the last trim; trim() hands them back once they reach TRIM_GB"""

    def __init__(self):
        self.freed, self.calls = 0, 0
        try:
            self.fn = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):  # (not glibc: nothing to hand back this way)
            self.fn = None

    def note(self, nbytes):
        self.freed += int(nbytes)

    def trim(self):
        """(after the given-up entries' last references are gone: a store's _drop has returned)"""
        if self.fn is not None and TRIM_GB > 0 and self.freed >= TRIM_GB * 1e9:
            self.fn(0)
            self.calls += 1
            self.freed = 0


TRIM = _Trim()


def block_keys(tokens, block=BLOCK, start=0, prev=b""):
    """the hash chain keys of the prompt's whole blocks: keys[i] covers tokens[: (start + i + 1) * block]; start /
    prev continue a chain (prev = the key of tokens[: start * block])"""
    keys = []
    for i in range(start, len(tokens) // block):
        h = hashlib.sha256(prev)
        h.update(b",".join(str(int(t)).encode() for t in tokens[i * block : (i + 1) * block]))
        prev = h.digest()
        keys.append(prev)
    return keys


class _Shared:
    """(Strata (나)) bytes of parts several entries of one store hold as the same objects — the KV pieces an entry built
    on its parent's (ResidentModel.entry_from / snapshot_slot(parent=)) — counted once per store: a part's bytes come
    in with its first holder and leave with its last. shared: [(part object, bytes)] whose bytes the entry's nbytes
    include; the object is kept here while counted (its id stays unique)."""

    def __init__(self):
        self.refs = {}  # id(part) -> [part, holders, bytes]

    def add(self, shared):
        """the entry's shared parts in; returns the bytes this store did not hold yet"""
        new = 0
        for obj, nb in shared:
            ref = self.refs.get(id(obj))
            if ref is None:
                self.refs[id(obj)] = [obj, 1, int(nb)]
                new += int(nb)
            else:
                ref[1] += 1
        return new

    def drop(self, shared):
        """the entry's shared parts out; returns the bytes no entry holds any more"""
        freed = 0
        for obj, _ in shared:
            ref = self.refs[id(obj)]
            ref[1] -= 1
            if not ref[1]:
                freed += ref[2]
                del self.refs[id(obj)]
        return freed


class HostTier:
    """(Strata (나)) one host-RAM budget over several stores (the prefix cache and the swap store): their entries' bytes
    with every shared part counted once across them; past the budget the stores give up entries in their order —
    the first store's least recently used first (the prefix cache: an optional entry), the last store's only when
    the ones before it are empty (the swap store: a dropped entry costs its request a whole re-prefill). Each store
    keeps its own budget too."""

    def __init__(self, budget_bytes):
        self.budget, self.bytes = int(budget_bytes), 0
        self.shared = _Shared()
        self.stores = []  # (eviction order)
        self.stats = dict(evictions=0)

    def attach(self, store):
        self.stores.append(store)
        store.tier = self
        return store

    def add(self, own, shared):
        self.bytes += own + self.shared.add(shared)

    def drop(self, own, shared):
        self.bytes -= own + self.shared.drop(shared)

    def make_room(self, need=0, upto=None):
        """entries given up in the stores' order until `need` more bytes fit the budget; upto: the last store that may
        give one up (None: any) -> whether they fit"""
        stores = self.stores if upto is None else self.stores[: self.stores.index(upto) + 1]
        while self.bytes + need > self.budget:
            st = next((x for x in stores if len(x)), None)
            if st is None:
                TRIM.trim()
                return False
            st._drop(next(iter(st._entries)))
            st.stats["evictions"] += 1
            self.stats["evictions"] += 1
        TRIM.trim()
        return True

    def reserve(self, store, nbytes):
        """room for an entry of nbytes made before it is built (its host copies would otherwise sit on top of a full
        budget until its insert evicts): `store`'s own budget first (its least recently used), then the tier's,
        giving up entries of `store` and of the stores before it only (a prefix entry never costs a swap entry) ->
        whether the entry fits (False: skip building it)"""
        if nbytes > store.budget:
            return False
        while store.bytes + nbytes > store.budget and len(store):
            store._drop(next(iter(store._entries)))
            store.stats["evictions"] += 1
        return self.make_room(nbytes, upto=store)  # (trims)


class PrefixCache:
    """LRU over prefix snapshots: insert(tokens, h, value, nbytes) for a prefix of h tokens (h % block == 0),
    lookup(tokens) -> (h, value) of the longest cached prefix that leaves at least one token to prefill (h <
    len(tokens)), or (0, None). Entries past the byte budget are evicted least recently used first (a hit or an insert
    refreshes an entry); an entry larger than the whole budget is not kept. insert's shared [(part, bytes)]: parts of the
    value (included in nbytes) that other entries may hold as the same objects, counted once (_Shared)."""

    def __init__(self, budget_bytes, block=BLOCK):
        self.budget, self.block = int(budget_bytes), block
        self._entries = OrderedDict()  # key -> (h, value, own bytes, its chain keys, shared parts)
        self._shared = _Shared()
        self.tier = None  # (a HostTier this store's bytes also count in: HostTier.attach)
        self._chains = {}  # every stored entry's chain keys -> the entries through them (split prompts' lookups)
        self.bytes = 0
        self.stats = dict(lookups=0, hits=0, hit_tokens=0, inserts=0, evictions=0)

    def __len__(self):
        return len(self._entries)

    def lookup(self, tokens):
        self.stats["lookups"] += 1
        keys = block_keys(tokens[: len(tokens) - 1], self.block)  # (a hit leaves at least one token to prefill)
        best = None
        for k in keys:
            if k not in self._entries:
                continue  # (a shorter entry may be missing while a longer one is kept: keep walking)
            best = k
        if best is None:
            return 0, None
        self._entries.move_to_end(best)
        h, value = self._entries[best][:2]
        self.stats["hits"] += 1
        self.stats["hit_tokens"] += h
        return h, value

    def peek(self, tokens):
        """the prefix lookup() would restore (0: none), without counting it or touching the LRU order"""
        keys = block_keys(tokens[: len(tokens) - 1], self.block)
        return max((self._entries[k][0] for k in keys if k in self._entries), default=0)

    def insert(self, tokens, h, value, nbytes, shared=()):
        assert h > 0 and h % self.block == 0 and h <= len(tokens), h
        chain = block_keys(tokens[:h], self.block)
        key = chain[-1]
        if key in self._entries:
            self._drop(key)
        if nbytes > self.budget:
            TRIM.trim()
            return False
        shared = list(shared)
        own = int(nbytes) - sum(int(nb) for _, nb in shared)
        self._entries[key] = (h, value, own, chain, shared)
        for k in chain:
            self._chains[k] = self._chains.get(k, 0) + 1
        self.bytes += own + self._shared.add(shared)
        if self.tier is not None:
            self.tier.add(own, shared)
        self.stats["inserts"] += 1
        while self.bytes > self.budget:
            self._drop(next(iter(self._entries)))
            self.stats["evictions"] += 1
        if self.tier is not None:
            self.tier.make_room()
        TRIM.trim()
        return key in self._entries

    def _drop(self, key):
        _, _, own, chain, shared = self._entries.pop(key)
        freed = own + self._shared.drop(shared)
        self.bytes -= freed
        TRIM.note(freed)
        if self.tier is not None:
            self.tier.drop(own, shared)
        for k in chain:
            self._chains[k] -= 1
            if not self._chains[k]:
                del self._chains[k]

    def extends(self, chain_key):
        """whether a stored entry's prefix runs through the prefix whose chain key this is (a split prompt's span:
        keep deferring while it does)"""
        return chain_key in self._chains

    def boundaries(self, n_tokens):
        """the prefix lengths worth snapshotting for a prompt of n_tokens: its last whole block (the prompt's end
        rounded down), the point a re-sent prompt or the next turn of the conversation hits"""
        h = (n_tokens // self.block) * self.block
        return [h] if h else []


class SwapStore:
    """Strata S3: preempted users' decode states in host memory, LRU under a byte budget. vLLM's preemption frees a
    running request's blocks and later resumes it by prefilling prompt + output again (recompute); a model that kept
    the state restores it instead. An entry: the tokens the state consumed (positions < q), the next token (position
    q: the device's draw, or the host's when it saw it), the host snapshot. A resumed prompt replays either exactly the
    q tokens (its next token is the entry's) or the q tokens and the next one (one decode step from the state); any
    other prompt is not a match (a plain prefill). The next token may be unknown (None): then only a replay that
    carries it matches. A replay may also carry up to EXTRA more tokens past the next (a speculative step in flight
    at the preemption committed them after the state was kept): the adapter feeds them one decode step each."""

    EXTRA = 4  # (a verify step's commits: K = 3 drafts + 1)

    def __init__(self, budget_bytes):
        self.budget = int(budget_bytes)
        self._entries = OrderedDict()  # key -> (tokens, next token, value, own bytes, shared parts)
        self._shared = _Shared()
        self.tier = None  # (a HostTier this store's bytes also count in: HostTier.attach)
        self.bytes = 0
        self.stats = dict(inserts=0, hits=0, hit_tokens=0, evictions=0, refused=0)

    def __len__(self):
        return len(self._entries)

    @staticmethod
    def _key(tokens):
        return hashlib.sha256(b",".join(str(int(t)).encode() for t in tokens)).digest()

    def insert(self, tokens, nxt, value, nbytes, shared=()):
        tokens = tuple(int(t) for t in tokens)
        key = self._key(tokens)
        if key in self._entries:
            self._drop(key)
        if nbytes > self.budget:
            self.stats["refused"] += 1
            TRIM.trim()
            return False
        shared = list(shared)
        own = int(nbytes) - sum(int(nb) for _, nb in shared)
        self._entries[key] = (tokens, None if nxt is None else int(nxt), value, own, shared)
        self.bytes += own + self._shared.add(shared)
        if self.tier is not None:
            self.tier.add(own, shared)
        self.stats["inserts"] += 1
        while self.bytes > self.budget:
            self._drop(next(iter(self._entries)))
            self.stats["evictions"] += 1
        if self.tier is not None:
            self.tier.make_room()
        TRIM.trim()
        return key in self._entries

    def _drop(self, key):
        _, _, _, own, shared = self._entries.pop(key)
        freed = own + self._shared.drop(shared)
        self.bytes -= freed
        TRIM.note(freed)
        if self.tier is not None:
            self.tier.drop(own, shared)

    def candidate(self, prefix, total):
        """whether a resumed prompt of `total` tokens whose first tokens are `prefix` (a split prompt's first span) may
        replay an entry (decided at its last span by match())"""
        prefix = tuple(int(t) for t in prefix)
        n = len(prefix)
        return any(
            total - 1 - self.EXTRA <= len(tok) <= total and n <= len(tok) and tok[:n] == prefix
            for tok, _, _, _, _ in self._entries.values()
        )

    def match(self, ids):
        """the entry the prompt `ids` replays, as (key, q, next token), or None (not removed: take() does)"""
        ids = tuple(int(t) for t in ids)
        for q in range(len(ids), max(0, len(ids) - 1 - self.EXTRA) - 1, -1):
            if q <= 0:
                continue
            key = self._key(ids[:q])
            e = self._entries.get(key)
            if e is None or e[0] != ids[:q]:
                continue
            if (q == len(ids) and e[1] is not None) or (q < len(ids) and e[1] in (None, ids[q])):
                return key, q, e[1]
        return None

    def take(self, key):
        """remove and return an entry's host snapshot (its state goes back into a slot once)"""
        tokens, _, value, own, shared = self._entries.pop(key)
        freed = own + self._shared.drop(shared)
        self.bytes -= freed
        TRIM.note(freed)  # (the caller frees the value after its restore: the next store's trim hands it back)
        if self.tier is not None:
            self.tier.drop(own, shared)
        self.stats["hits"] += 1
        self.stats["hit_tokens"] += len(tokens)
        return value
