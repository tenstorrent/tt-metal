# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Yes/No answer parsing shared by the BoolQ training and accuracy scripts."""

from __future__ import annotations

import re
from typing import Optional


def match_yes_no(text: str) -> Optional[str]:
    """Return "yes" or "no" if that whole word starts the text, ignoring punctuation before it, else None."""
    # Compare the whole first word: "not sure" must not count as "no".
    word = re.match(r"\W*(yes|no)\b", text.lower())
    return word.group(1) if word is not None else None
