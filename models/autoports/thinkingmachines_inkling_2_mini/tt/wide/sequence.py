# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic prompt traces for sequences spanning several physical page tables."""

import logging

import torch

import ttnn

from ..hybrid_layout import GROUPS
from ..tail import LOCAL
from .graph import Prompt, correction_buffer
from .lengths import EXTRA_WIDTHS, select

log = logging.getLogger(__name__)

WIDTHS = (32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048)


def choose(remaining, widths):
    """Use at most 31 padded rows, preserving every physical attention bound."""
    if remaining < 1:
        raise ValueError(remaining)
    for width in reversed(widths):
        if remaining > width - 32:
            return width, min(width, remaining)
    return 16, min(16, remaining)


class Sequence:
    def __init__(self, backbone, cache, context, variant, *, hybrid=False, widths=WIDTHS):
        self.net = backbone
        self.hybrid = hybrid
        self.widths = tuple(n for n in sorted(set(widths)) if n <= context)
        compact = "INK_PROMPT_SLOTS" in variant
        self.choose = select if compact and 32 in self.widths else choose
        if not set(self.widths).issubset((*WIDTHS, *EXTRA_WIDTHS) if compact else WIDTHS):
            raise ValueError(widths)
        # Every live replay output must predate the first capture.
        # Allocate one exact shape per possible packed tail projection.
        self.packed_logits = {}
        if "INK_PACK_PROMPTS" in variant:
            self.packed_logits = {b: backbone.tail.allocate(b, LOCAL) for b in range(1, 17)}
        # Prompt traces run one at a time on the same command queue.
        # No state in this scratch buffer is live between calls.
        byte_workspace = None
        if "INK_BYTE_WINDOW" in variant and any(w % 512 == 0 for w in self.widths):
            byte_workspace = correction_buffer(backbone.mesh)
        self.prompts = {
            width: Prompt(
                backbone,
                cache,
                width,
                context,
                dynamic=True,
                variant=variant,
                hybrid=hybrid,
                byte_workspace=byte_workspace,
            )
            for width in self.widths
        }

    def warm(self, blocks):
        for width, prompt in self.prompts.items():
            n = (width + 127) // 128
            groups = GROUPS if self.hybrid else 1
            if n * groups >= blocks:
                raise ValueError("Insufficient scratch pages for prompt warmup")
            table = torch.arange(1, 1 + n * groups, dtype=torch.int32)
            if self.hybrid:
                table = table.reshape(groups, n)
            prompt.update(torch.zeros(width, dtype=torch.int32), 0, table)
            prompt.run(exact=True, project_last=False)
            ttnn.synchronize_device(self.net.mesh)
            log.info("Warmed dynamic prompt width %d", width)

    def capture(self):
        for prompt in self.prompts.values():
            if prompt.trace is None:
                prompt.capture(exact=True, project_last=False)

    def forward(self, ids, start, table, narrow, output):
        """Process one suffix at its original absolute positions, then project its last row."""
        if ids.ndim != 1 or not ids.numel():
            raise ValueError(ids.shape)
        cursor = 0
        while cursor < len(ids):
            width, n = self.choose(len(ids) - cursor, self.widths)
            part = ids[cursor : cursor + n]
            at = start + cursor
            if width == 16:
                plan = narrow
                plan.update(part, torch.arange(at, at + n, dtype=torch.int32), table[None])
                if plan.trace is None:
                    plan.eager(project=False)
                else:
                    plan.execute()
            else:
                plan = self.prompts[width]
                plan.update(part, at, table)
                if plan.trace is None:
                    plan.run(exact=True, project_last=False)
                else:
                    plan.replay()
            cursor += n
        self.net.tail.project(plan.final, 1, out=output, last_indices=[n - 1])
        return self.net.tail.to_host(output)

    def forward_packed(self, tokens, lengths, pages):
        """Run independent fresh requests in one trace and project each last row."""
        from .segments import concatenate

        out = self.packed_logits[len(lengths)]
        ids, table, indices = concatenate(tokens, lengths, pages)
        plan = self.prompts[len(ids)]
        plan.update(ids, 0, table, segments=lengths)
        if plan.trace is None:
            plan.run(exact=True, project_last=False)
        else:
            plan.replay()
        output = self.net.tail.project(plan.final, len(lengths), out=out, last_indices=indices)
        return self.net.tail.to_host(output)

    def forward_batch(self, tokens, starts, ends, pages, narrow, output):
        """Keep resumptions in order, grouping disjoint rows only when a packed trace fits."""
        from .segments import batches

        outputs = []
        for i, j in batches(starts, ends, pages, self.widths):
            if j == i + 1:
                start = starts[i]
                part = self.forward(tokens[i, start : ends[i]], start, pages[i], narrow, output)
            else:
                part = self.forward_packed(tokens[i:j], ends[i:j], pages[i:j])
            outputs.append(part)
        return torch.cat(outputs)

    def close(self):
        for prompt in self.prompts.values():
            prompt.close()
