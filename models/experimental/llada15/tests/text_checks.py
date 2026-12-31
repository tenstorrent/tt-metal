# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Checks that a generated answer is a usable upsampled prompt: complete, on topic, not repeating itself."""

import re
from collections import Counter

from models.experimental.llada15.tt.sampler import MASK_TOKEN_ID

# The user's short prompts, with the words an answer has to keep (any one of each group).
PROMPTS = {
    "a cat sleeping on a windowsill": [("cat",), ("windowsill", "window sill")],
    "an astronaut riding a horse on mars": [("astronaut",), ("horse",), ("mars", "martian")],
    "a busy night market in the rain": [("market",), ("night",), ("rain",)],
    "a lighthouse in a storm, cinematic": [("lighthouse",), ("storm",)],
    "two kids building a sandcastle at sunset": [("kids", "children"), ("sandcastle", "sand castle"), ("sunset",)],
    "a robot chef cooking pancakes in a tiny kitchen": [("robot",), ("pancake",), ("kitchen",)],
    "a hummingbird drinking from a red flower, slow motion": [("hummingbird",), ("red",), ("flower",)],
    "an old library with floating books": [("library",), ("book",)],
}

MIN_WORDS = 60
REPEAT_WORDS = 8
MAX_REPEATS = 2


def text_defects(user: str, token_ids: list[int], text: str) -> list[str]:
    """What is wrong with the answer to ``user``; empty when it is usable. ``text`` is the decoded answer."""
    defects = []
    if MASK_TOKEN_ID in token_ids:
        defects.append(f"{token_ids.count(MASK_TOKEN_ID)} mask tokens left")
    words = text.lower().split()
    if len(words) < MIN_WORDS:
        defects.append(f"only {len(words)} words")
    if not text.rstrip().endswith((".", "!", "?", '"', "”")):
        defects.append("does not end with a full sentence")
    missing = [group[0] for group in PROMPTS[user] if not any(word in text.lower() for word in group)]
    if missing:
        defects.append(f"does not mention {', '.join(missing)}")
    sentence, count = Counter(re.split(r"(?<=[.!?])\s+", text.strip())).most_common(1)[0]
    if count > 1:
        defects.append(f"repeats a whole sentence {count} times: {sentence!r}")
    phrases = Counter(tuple(words[i : i + REPEAT_WORDS]) for i in range(len(words) - REPEAT_WORDS + 1))
    phrase, count = max(phrases.items(), key=lambda item: item[1], default=((), 0))
    if count > MAX_REPEATS:
        defects.append(f"says {' '.join(phrase)!r} {count} times")
    return defects
