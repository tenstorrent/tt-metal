# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host state of the images of one request (DeepSeek-V4.1-Flash image input): which prompt positions are inside an image span and the embedding rows of those
positions (the vision encoder's output, ``tt/vision.py``). The prefill takes windows of it (``window``); it is kept for the lifetime of the request because a
re-prefill (a live user is prefilled again next to a new request) rebuilds the prompt from the token ids, which carry only the image placeholder id.
"""

import torch

TEXT = -1


class VisionSeq:
    def __init__(self, types, spans, keys=None, ckeys=None):
        """``types`` [L] int (TEXT = -1 outside image spans, >= 0 inside: ``image_processor`` token types); ``spans`` [(start position, rows [n, dim] bf16)] (the
        rows of the whole span, delimiters included); ``keys``: the content hash (hex) of each span's image (prefix caching keys: tt/prefix_cache.py ``key_tokens``) or None.
        """
        self.types = torch.as_tensor(types, dtype=torch.int64)
        self.spans = [(int(s), r) for s, r in spans]
        self.keys = None if keys is None else list(keys)
        assert self.keys is None or len(self.keys) == len(self.spans)
        # ``ckeys``: the UNSALTED content key of each span's image (the tower's device rows, P_VIS: vision_p.VisionP.wave_sink)
        self.ckeys = None if ckeys is None else list(ckeys)
        assert self.ckeys is None or len(self.ckeys) == len(self.spans)
        for s, r in self.spans:
            assert bool((self.types[s : s + r.shape[0]] >= 0).all()), f"span at {s} is not inside image tokens"
        self.dim = self.spans[0][1].shape[1] if self.spans else 0

    def window(self, s0, n):
        """positions [s0, s0 + n) -> (image mask [n] bool, embedding rows [n, dim] bf16 (zero outside the image positions))."""
        L = self.types.numel()
        m = torch.zeros(n, dtype=torch.bool)
        k = max(0, min(n, L - s0))
        if k:
            m[:k] = self.types[s0 : s0 + k] >= 0
        emb = torch.zeros(n, self.dim, dtype=torch.bfloat16)
        for s, r in self.spans:
            lo, hi = max(s, s0), min(s + r.shape[0], s0 + n)
            if lo < hi:
                emb[lo - s0 : hi - s0] = r[lo - s : hi - s]
        return m, emb


def locate_spans(tokens, span_lens, image_token_id, first=0):
    """Positions of the image spans in the prompt ``tokens`` (1-D): span j starts at the first ``image_token_id`` at or after the end of span j - 1 and has ``span_lens[j]`` tokens.
    -> list of starts for the spans fully inside ``tokens`` (a span that starts inside but does not fit raises: a scheduler chunk must not split an image).
    """
    t = torch.as_tensor(tokens).reshape(-1)
    starts, pos = [], first
    for n in span_lens:
        hit = (t[pos:] == image_token_id).nonzero()
        if hit.numel() == 0:
            break
        s = pos + int(hit[0])
        if s + n > t.numel() or not bool((t[s : s + n] == image_token_id).all()):
            raise ValueError(
                f"image span of {n} tokens at {s} is not contained in the {t.numel()} prompt tokens given (an image must not be split across prefill chunks)"
            )
        starts.append(s)
        pos = s + n
    return starts


def cut_end(tokens, span_lens, image_token_id, end, align=1):
    """Largest piece end <= ``end`` (a multiple of ``align``) that does not cut an image span: the scheduler (vLLM) rolls a piece back before an image only while the image's encoder output is
    not cached; a repeat of a request whose images are still in the encoder cache gets a piece that ENDS INSIDE the span (found with the first-step cap / budget / threshold of the production
    scheduler: A, B, B again -> ``image span ... is not contained`` killed the server). ``tokens``: the prompt tokens [>= end]; ``span_lens``: tokens per image of the request (all images).
    The piece is then shortened to the chunk boundary at or below the span's first token; the next piece of the request finds no carried state at its start and recomputes from position 0 (always correct).
    """
    t = torch.as_tensor(tokens).reshape(-1)[:end]
    pos, spans = 0, []
    for n in span_lens:
        hit = (t[pos:] == image_token_id).nonzero()
        if hit.numel() == 0:
            break
        s = pos + int(hit[0])
        spans.append((s, n))
        pos = s + n
    # a piece end strictly inside a span is moved to the chunk boundary at or below the span's first token; that boundary may itself fall inside an EARLIER span (images closer than a chunk): repeat
    # until no span contains the end (the span at positions 32203..32397 vs a boundary of 32256 killed the server)
    c, again = int(end), True
    while again:
        again = False
        for s, n in spans:
            if s < c < s + n:
                c, again = s // align * align, True
    return c


class VisionBook:
    """Images of the live requests, per model user: the encoder rows computed so far and the spans located so far. ``update_many`` is called at every prefill call (the first chunk and every
    continuation chunk of each request in it); ``pixel_values`` / ``grids`` hold ALL images of the request (vLLM's multimodal kwargs), the spans of the images whose tokens are already in
    the prompt are located, and each image is encoded once. The images that still need the tower (of all the requests of the call) are encoded TOGETHER: ``DSV41Vision.encode_many`` puts
    up to 4 of them on the 4 mesh rows at once."""

    def __init__(self, vision, image_token_id, cache_images=None):
        self.vision, self.image_token_id = vision, image_token_id
        self.seqs, self._rows, self._ikeys = {}, {}, {}  # _ikeys: user -> {image index -> content hash}
        self._ck = {}  # user -> {image index -> unsalted content hash} (P_VIS: the tower's device rows by content)
        # encoder rows of recent images by content (an image that comes again, e.g. a shared system image or a retry, skips the tower): LRU of DSV41_VISION_CACHE entries (~10 MB each), 0 = off
        import collections
        import os

        self.cache_max = int(os.environ.get("DSV41_VISION_CACHE", "32")) if cache_images is None else cache_images
        self._cache = collections.OrderedDict()
        self.hits = 0

    def drop(self, p):
        self.seqs.pop(p, None)
        self._rows.pop(p, None)
        self._ikeys.pop(p, None)
        self._ck.pop(p, None)

    def get(self, p):
        return self.seqs.get(p)

    def cut_end(self, tokens, end, grids, align=1):
        """``cut_end`` for the request's images ``grids`` [n, 3] (all images of the request)."""
        a = self.vision.a
        g = torch.as_tensor(grids).reshape(-1, 3)
        llm = [(-(-int(x[1]) // a.ratio), -(-int(x[2]) // a.ratio)) for x in g]
        return cut_end(tokens, [h * (w + 1) + 2 for h, w in llm], self.image_token_id, end, align)

    @staticmethod
    def _key(patches, h, w):
        import hashlib

        return hashlib.sha1(patches.contiguous().view(torch.int16).numpy().tobytes() + f"{h}x{w}".encode()).hexdigest()

    @staticmethod
    def _salted(key, salt):
        import hashlib

        return hashlib.sha1((key + "|salt:" + str(salt)).encode()).hexdigest()

    def update(self, p, tokens, end, pixel_values, grids, start):
        """-> the user's ``VisionSeq`` for positions < end (None: no image in the prompt so far)."""
        return self.update_many([(p, tokens, end, pixel_values, grids, start)])[p]

    def update_many(self, requests, mm_spans=None):
        """requests [(user, prompt tokens, end, pixel_values, grids, start[, cache_salt])] -> {user: ``VisionSeq`` for positions < end or None}. ``cache_salt`` (optional) is folded into the
        content hash of the request's images (``VisionSeq.keys``: prefix cache keys). ``mm_spans`` (optional, user -> [(offset, length, identifier)] of ALL images of the request, vLLM's placeholder
        ranges): the spans are placed there instead of searching the tokens for the image token id (a literal in the text is not an image), and the images whose pixels vLLM stripped (inside its prefix
        hit: the leading spans) get no rows; they only mark ``types``."""
        from models.demos.blackhole.deepseek_v41_flash.tt import vision_prompt as VP

        a = self.vision.a
        plans, jobs = {}, {}  # jobs: key -> (patches, h, w, types) of the images that need the tower
        for p, tokens, end, pixel_values, grids, start, *salt in requests:
            salt = salt[0] if salt else None
            if start == 0:
                self.drop(p)
            if pixel_values is None or grids is None or len(grids) == 0:
                continue
            grids = torch.as_tensor(grids).reshape(-1, 3)
            pv = torch.as_tensor(pixel_values)
            vit = [(int(g[1]), int(g[2])) for g in grids]
            llm = [(-(-h // a.ratio), -(-w // a.ratio)) for h, w in vit]
            span_lens = [h * (w + 1) + 2 for h, w in llm]
            spans_ = None if mm_spans is None else mm_spans.get(p)
            k = len(spans_) - len(span_lens) if spans_ else -1
            if spans_ and k >= 0 and all(int(spans_[k + j][1]) == span_lens[j] for j in range(len(span_lens))):
                # (stripped items are the leading ones: they lie inside the prefix hit)
                starts = [int(o) for o, n, *_ in spans_[k:] if int(o) + int(n) <= end]
            else:
                if (
                    spans_
                ):  # (vLLM's placeholder lengths do not match the image grids: never trust half a mapping, search the tokens as before)
                    import logging

                    logging.getLogger(__name__).warning(
                        f"image spans from vLLM {[(o, n) for o, n, *_ in spans_]} do not match the image grids {span_lens}: locating the spans by token search"
                    )
                    spans_ = None
                starts = locate_spans(torch.as_tensor(tokens).reshape(-1)[:end], span_lens, self.image_token_id)
            offs = [0]
            for h, w in vit:
                offs.append(offs[-1] + h * w)
            rows = self._rows.setdefault(p, {})
            ikeys = self._ikeys.setdefault(p, {})
            todo = {}
            for j in range(len(starts)):
                if j in rows:
                    continue
                h, w = vit[j]
                patches = pv[offs[j] : offs[j + 1]].reshape(h * w, 3, a.patch, a.patch)
                key = self._key(patches, h, w)
                ikeys[j] = key if not salt else self._salted(key, salt)
                self._ck.setdefault(p, {})[j] = key
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self.hits += 1
                    rows[j] = self._cache[key]
                else:
                    todo[j] = key
                    jobs.setdefault(key, (patches, h, w, VP._ip.image_token_types(*llm[j])))
            plans[p] = (
                end,
                starts,
                llm,
                todo,
                [] if not spans_ else [(int(o), int(n)) for o, n, *_ in spans_[:k] if int(o) + int(n) <= end],
            )
        if jobs:
            keys = list(jobs)
            self.vision.wave_keys = (
                keys  # (the tower hands each wave's device rows to its wave_sink by these keys, P_VIS)
            )
            try:
                spans = self.vision.image_rows_many([jobs[k] for k in keys])
            finally:
                self.vision.wave_keys = None
            done = dict(zip(keys, spans))
            if self.cache_max > 0:
                for k, rows_ in done.items():
                    self._cache[k] = rows_
                while len(self._cache) > self.cache_max:
                    self._cache.popitem(last=False)
            for p, (end, starts, llm, todo, _pre) in plans.items():
                for j, key in todo.items():
                    self._rows[p][j] = done[key]
        out = {}
        for p, tokens, end, pixel_values, grids, start, *_salt in requests:
            if p not in plans or not plans[p][1]:
                out[p] = self.seqs.get(p)
                continue
            end, starts, llm, _, pre = plans[p]
            types = torch.full((end,), TEXT, dtype=torch.int64)
            for o, n in pre:
                types[o : o + n] = 0  # (images inside the prefix hit: no rows, they are only masked)
            spans = []
            for j, s in enumerate(starts):
                t = VP._ip.image_token_types(*llm[j])
                types[s : s + t.numel()] = t
                spans.append((s, self._rows[p][j]))
            ck = self._ck.get(p, {})
            self.seqs[p] = VisionSeq(
                types, spans, [self._ikeys[p][j] for j in range(len(starts))], [ck.get(j) for j in range(len(starts))]
            )
            out[p] = self.seqs[p]
        return out
