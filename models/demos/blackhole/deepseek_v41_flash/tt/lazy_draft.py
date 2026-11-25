# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_LAZY_DRAFT=1 helpers (pure torch, CPU-testable).

``propose_draft_tokens`` answers BEFORE the drafter's tokens are read back: the offered rows get ``K`` placeholder draft ids (token 0) and ``num_valid = K``, the engine schedules the next verify while
trace B2 (the draft) still runs, and the adapter fills the real drafts into the verify block at ``_spec_verify`` entry (``fill_block``), after choosing the adaptive k from the confidences that are
then available. The plugin's accept walk compares against the drafts the model really verified (``attach_verified``: attribute ``verified_drafts`` of the returned id tensor) and trims the valid count to the
verified width.
"""

import torch

PLACEHOLDER = (
    0  # (a valid vocabulary id: the plugin range-checks proposals; never compared, the walk takes ``verified_drafts``)
)


def placeholder_offer(W, num_drafts, offer, K):
    """DraftOutput fields of a lazy proposal: ids [W, num_drafts] int32 (all PLACEHOLDER), num_valid [W] int32 (min(K, num_drafts) on the offered logical rows)."""
    ids = torch.full((W, int(num_drafts)), PLACEHOLDER, dtype=torch.int32)
    nv = torch.zeros(W, dtype=torch.int32)
    if offer:
        nv[torch.tensor([i for i, _ in offer])] = min(int(K), int(num_drafts))
    return ids, nv


def effective_nv(nv_l, kk):
    """Per-row valid drafts of a verify whose k was chosen at entry: the scheduler's count (K placeholders, or less where the context left less room) trimmed to the chosen k."""
    return [min(int(x), int(kk)) if int(x) > 0 else 0 for x in nv_l]


def fill_block(X, rows, spec_drafts, nv_eff, n):
    """Write the real drafts into the verify block: ``rows`` [(logical i, user p, pos, runner_row)], X [B, n] long. Columns 1..nv_eff[i] of a row get that user's drafts; columns beyond keep the plugin's
    filler (a row whose offer was cut never accepts beyond its valid drafts)."""
    for i, p, _pos, r in rows:
        m = min(int(nv_eff[i]), n - 1)
        if m > 0:
            X[r, 1 : 1 + m] = spec_drafts[p][:m].long()


def verified_block(X, rows, W, n):
    """[W, n - 1] int32: the drafts of every logical row as verified (zeros for rows that are not live), the tensor the plugin's walk compares the answers against."""
    out = torch.zeros(W, max(n - 1, 0), dtype=torch.int32)
    for i, _p, _pos, r in rows:
        out[i] = X[r, 1:n].to(torch.int32)
    return out


def attach_verified(ids, verified):
    """Hang the verified drafts on the returned id tensor (the plugin reads ``getattr(ids, 'verified_drafts', None)``)."""
    ids.verified_drafts = verified
    return ids
