# SPDX-License-Identifier: Apache-2.0
"""Independent short prompts sharing only the token-local projection programs."""

import os

import torch


def join_projections(windows):
    """Bind one callable per four-user group with one fewer program at each boundary.

    The first group computes its own input. Every later group receives its
    projected rows from the preceding output program. Only the attention
    bodies know the per-request lengths and page tables.
    """
    if len(windows) not in (2, 4):
        raise ValueError("Joined attention requires 8 or 16 packed requests")

    def group(before, attention, after):
        def run():
            if before is not None:
                before()
            attention()
            after()

        return run

    groups = []
    for i, window in enumerate(windows):
        up, body, down = window.parts
        finish = window.overlap() if i + 1 < len(windows) else down
        groups.append(group(up if i == 0 else None, body, finish))
    return groups


class Packed:
    segment = 128
    pack_gdp = os.getenv("NEMO_PACK_GDP") == "1"
    pack_head = os.getenv("NEMO_PACK_HEAD") == "1"
    pack_dsa = os.getenv("NEMO_PACK_DSA") == "1"
    pack_join = os.getenv("NEMO_PACK_JOIN") == "1"
    cold = ()
    pack_mixed = os.getenv("NEMO_PACK_MIXED") == "1"

    def __init__(self, model, cache, width, *, fallback=False):
        from .gdp.mixer import ProjectionPair

        prompt = model.prompt
        rows = width * self.segment
        if width not in (4, 8, 16) or rows > prompt.sizes[-1] or width > model.capacity:
            raise ValueError("Packing needs 4, 8 or 16 lanes within the allocated prompt workspace")
        self.width = width
        self.fallback = Packed(model, cache, 4, fallback=True) if width > 4 else None
        self.rt = rt = prompt.rt
        self.tokens = prompt.tokens
        self.host = prompt.host_tokens
        self.trace = None
        # One (state slot, valid rows) pair per 128-token segment. The
        # four-user fallback stays on the original serial mixer schedule.
        self.gdp = rt.zeros(1, 32) if self.pack_gdp and not fallback else None
        # The segmented attention body consumes just four page IDs per
        # segment, irrespective of the maximum context of the server.
        self.cold = [(rt.zeros(1, 32), rt.zeros(1, 32)) for _ in range(width // 4)] if self.pack_dsa else []
        self.metadata = [rt.zeros(1, 32) for _ in range(width)]
        self.tables = [rt.zeros(*prompt.table.shape) for _ in range(width)]
        self.final = [rt.zeros(1, 32) for _ in range(width)]
        self.outputs = []
        x = prompt.residuals
        exchange = prompt.exchange
        # A 1024-row binding only supplies embedding and feed-forward
        # programs. Keep it out of the single-prompt bucket/trace list.
        binding = prompt.bindings.get(rows)
        if binding is None:
            binding = prompt.bind(model, cache, rows)
        base = binding.programs
        ops = [base[0]]
        self.boundaries = []
        for i, (kind, layer) in enumerate(zip(model.pattern, model.layers, strict=True)):
            if kind in ("E", "-"):
                # Original full-bucket kernels and weights. No mixing across tokens.
                ops.append(base[i + 1])
            else:
                mode = prompt.gdp_mode
                if prompt.later_gdp_mode is not None and i >= prompt.ordered_layers:
                    mode = prompt.later_gdp_mode
                pair = ProjectionPair(layer, mode=mode if kind == "M" else 0)
                src, dst = x[i % 3], x[(i + 1) % 3]
                activation = exchange.scratch("mixer_input", rows, 3072)
                update = exchange.scratch("mixer_update", rows, 3072)
                segmented = self.gdp is not None and kind == "M"
                if self.cold and kind == "*":
                    windows = []
                    join = self.pack_join and len(self.cold) > 1
                    if join:
                        pair.stage.overlap_projections = True
                        pair.stage.pull_rows = 8
                    for group, (meta, pages) in enumerate(self.cold):
                        op, _, _, _ = pair.bind(
                            activation,
                            512,
                            wide=(exchange, src, update, dst),
                            metadata=meta,
                            cache=cache[i],
                            table=pages,
                            row_offset=group * 512,
                            attention_offset=0,
                            cold_segments=True,
                        )
                        windows.append(op)
                    ops.extend(join_projections(windows) if join else windows)
                    self.boundaries.append(len(ops))
                    continue
                for lane in range(1 if segmented else width):
                    # Physical token rows are disjoint. Recurrent state and
                    # attention position both start from zero for this user.
                    op, _, _, _ = pair.bind(
                        activation,
                        rows if segmented else self.segment,
                        wide=(exchange, src, update, dst),
                        metadata=self.gdp if segmented else self.metadata[lane],
                        packed_gdp=segmented,
                        cache=cache[i],
                        table=self.tables[lane],
                        row_offset=lane * self.segment,
                        start=0,
                        attention_offset=0,
                    )
                    ops.append(op)
            self.boundaries.append(len(ops))
        if self.pack_head:
            head, self.outputs = model.head.bind_segments(prompt.last, self.final, model.head_scratch)
            ops.append(head)
        else:
            for metadata in self.final:
                head, logits = model.head.bind(prompt.last, scratch=model.head_scratch, metadata=metadata)
                ops.append(head)
                self.outputs.append(logits)
        self.ops = tuple(ops)
        warm = torch.zeros(width, prompt.table.shape[-1], dtype=torch.int32)
        warm[:, 0] = torch.arange(1, width + 1)
        self.inputs([[1]] * width, list(range(width)), warm)
        self.forward()
        rt.sync()

    def select(self, count):
        # The segmented GDP program can replace two whole groups and
        # one or more additional users. Keep the original occupancy
        # threshold when either experimental feature is disabled.
        minimum = 9 if self.width == 16 and self.pack_gdp and self.pack_mixed else self.width - 2
        if self.width > 4 and count < minimum:
            return self.fallback.select(count)
        return self if count >= 3 else None

    def gather(self, first, chunks, starts, ends, original, final):
        """Pick only independent cold final prompts in scheduler order."""
        indices = []
        for i in range(first, len(chunks)):
            if starts[i] or ends[i] > original[i] or not final[i] or not 4 < len(chunks[i]) <= self.segment:
                if not self.pack_mixed or not indices:
                    break
                continue
            indices.append(i)
            if len(indices) == self.width:
                break
        group = self.select(len(indices))
        return (group, indices[: group.width]) if group is not None else (None, [])

    def inputs(self, chunks, lanes, table):
        self.host.zero_()
        page = torch.zeros(1, 32, dtype=torch.int32)
        for i, (tokens, lane) in enumerate(zip(chunks, lanes, strict=True)):
            n = len(tokens)
            assert 0 < n <= self.segment
            offset = self.segment * i
            self.host.view(-1)[offset : offset + n] = torch.as_tensor(tokens, dtype=torch.int32)
            self.rt.put(self.tables[i], table[i : i + 1])
            page[0, 1:3] = torch.tensor([lane, n], dtype=torch.int32)
            self.rt.put(self.metadata[i], page.clone())
            page[0, 2] = offset + n
            self.rt.put(self.final[i], page.clone())
        for i in range(len(chunks), self.width):
            # Zero valid rows suppresses all DSA cache writes and GDP
            # history updates. Use reserved page zero and leave the head
            # on an in-bounds dummy row. Its logits never leave the chip.
            self.rt.put(self.tables[i], torch.zeros_like(table[:1]))
            self.rt.put(self.metadata[i], torch.zeros_like(page))
            page.zero_()
            page[0, 2] = i * self.segment + 1
            self.rt.put(self.final[i], page.clone())
        if self.gdp is not None:
            self.rt.put(self.gdp, self.segment_table(chunks, lanes))
        for group, (meta, pages) in enumerate(self.cold):
            first = group * 4
            lengths, ids = self.attention_pages(chunks[first : first + 4], table[first : first + 4])
            self.rt.put(meta, lengths)
            self.rt.put(pages, ids)
        self.rt.put(self.tokens, self.host)

    @staticmethod
    def attention_pages(chunks, table):
        assert len(chunks) <= 4 and len(table) >= len(chunks) and table.dtype == torch.int32
        assert table.ndim == 2 and table.shape[1] >= 4
        meta = torch.zeros(1, 32, dtype=torch.int32)
        ids = torch.zeros_like(meta)
        meta[0, 2] = 512
        used = set()
        for j, chunk in enumerate(chunks):
            assert 0 < len(chunk) <= Packed.segment
            meta[0, 3 + j] = len(chunk)
            pages = (len(chunk) + 31) // 32
            for page in table[j, :pages].tolist():
                if page <= 0 or page in used:
                    raise ValueError("Cold attention requires exclusive nonzero page IDs")
                used.add(page)
            ids[0, 4 * j : 4 * j + pages] = table[j, :pages]
        return meta, ids

    @staticmethod
    def segment_table(chunks, lanes):
        # All active slot indices are supplied by the scheduler and the
        # empty suffix must never write slot zero or any other cache line.
        assert len(chunks) == len(lanes) <= 16 and len(set(lanes)) == len(lanes)
        table = torch.zeros(1, 32, dtype=torch.int32)
        for i, (tokens, lane) in enumerate(zip(chunks, lanes, strict=True)):
            assert 0 <= lane < 16 and 0 < len(tokens) <= Packed.segment
            table[0, 2 * i] = int(lane)
            table[0, 2 * i + 1] = len(tokens)
        return table

    def forward(self):
        for op in self.ops:
            op()

    def capture(self):
        if self.fallback is not None:
            self.fallback.capture()
        if self.trace is None:
            self.trace = self.rt.capture(self.forward)

    def release(self):
        if self.fallback is not None:
            self.fallback.release()
        if self.trace is not None:
            self.rt.release(self.trace)
            self.trace = None

    def run(self, chunks, lanes, table):
        assert self.trace is not None and len(chunks) == len(lanes) == len(table) <= self.width
        assert self.select(len(chunks)) is self
        self.inputs(chunks, lanes, table)
        self.rt.replay(self.trace)
        return self.outputs[: len(chunks)]
