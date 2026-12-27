# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Parse profiler ATTRIBUTES cells.

The cell is a Python dict literal. Commas may have been stored as semicolons;
the caller turns those back into commas before parsing. Only a bounded literal
is accepted: a short string, and dicts, lists, and tuples nested at most a few
levels. A huge or deeply nested cell is rejected instead of being expanded.
"""

_MAX_ATTRIBUTES_CHARS = 8192
_MAX_DEPTH = 4


class _Parser:
    def __init__(self, text):
        self.text = text
        self.n = len(text)
        self.i = 0

    def parse(self, depth):
        if depth > _MAX_DEPTH:
            raise ValueError("attributes are nested too deeply")
        self._skip()
        if self.i >= self.n:
            raise ValueError("unexpected end of attributes")
        char = self.text[self.i]
        if char == "{":
            return self._mapping(depth)
        if char == "[":
            return self._sequence(depth, "[", "]", list)
        if char == "(":
            return self._sequence(depth, "(", ")", tuple)
        if char in "'\"":
            return self._string()
        if char == "-" or char.isdigit():
            return self._number()
        return self._name()

    def finish(self):
        self._skip()
        if self.i != self.n:
            raise ValueError("trailing data in attributes")

    def _skip(self):
        while self.i < self.n and self.text[self.i].isspace():
            self.i += 1

    def _take(self, expected):
        self._skip()
        if self.i >= self.n or self.text[self.i] != expected:
            raise ValueError(f"expected {expected!r} in attributes")
        self.i += 1

    def _mapping(self, depth):
        self._take("{")
        result = {}
        self._skip()
        if self.i < self.n and self.text[self.i] == "}":
            self.i += 1
            return result
        while True:
            key = self.parse(depth + 1)
            self._take(":")
            result[key] = self.parse(depth + 1)
            self._skip()
            if self.i < self.n and self.text[self.i] == ",":
                self.i += 1
                self._skip()
                if self.i < self.n and self.text[self.i] == "}":
                    self.i += 1
                    return result
                continue
            self._take("}")
            return result

    def _sequence(self, depth, opener, closer, build):
        self._take(opener)
        self._skip()
        if self.i < self.n and self.text[self.i] == closer:
            self.i += 1
            return build()
        items = []
        while True:
            items.append(self.parse(depth + 1))
            self._skip()
            if self.i < self.n and self.text[self.i] == ",":
                self.i += 1
                self._skip()
                if self.i < self.n and self.text[self.i] == closer:
                    self.i += 1
                    return build(items)
                continue
            self._take(closer)
            return build(items)

    def _string(self):
        quote = self.text[self.i]
        self.i += 1
        chars = []
        while self.i < self.n:
            char = self.text[self.i]
            self.i += 1
            if char == quote:
                return "".join(chars)
            if char != "\\":
                chars.append(char)
                continue
            if self.i >= self.n:
                break
            escaped = self.text[self.i]
            self.i += 1
            chars.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"'}.get(escaped, escaped))
        raise ValueError("unterminated string in attributes")

    def _number(self):
        start = self.i
        if self.text[self.i] == "-":
            self.i += 1
        saw_digit = False
        while self.i < self.n and self.text[self.i].isdigit():
            saw_digit = True
            self.i += 1
        is_float = False
        if self.i < self.n and self.text[self.i] == ".":
            is_float = True
            self.i += 1
            while self.i < self.n and self.text[self.i].isdigit():
                saw_digit = True
                self.i += 1
        if self.i < self.n and self.text[self.i] in "eE":
            is_float = True
            self.i += 1
            if self.i < self.n and self.text[self.i] in "+-":
                self.i += 1
            while self.i < self.n and self.text[self.i].isdigit():
                saw_digit = True
                self.i += 1
        if not saw_digit:
            raise ValueError("invalid number in attributes")
        token = self.text[start : self.i]
        return float(token) if is_float else int(token)

    def _name(self):
        start = self.i
        while self.i < self.n and (self.text[self.i].isalnum() or self.text[self.i] == "_"):
            self.i += 1
        token = self.text[start : self.i]
        if token == "True":
            return True
        if token == "False":
            return False
        if token == "None":
            return None
        raise ValueError(f"unexpected token {token!r} in attributes")


def parse_attribute_dict(text):
    """Return the dict stored in one ATTRIBUTES cell, or raise ValueError."""
    if not isinstance(text, str) or len(text) > _MAX_ATTRIBUTES_CHARS:
        raise ValueError("attributes string is missing or longer than the allowed size")
    parser = _Parser(text)
    value = parser.parse(0)
    parser.finish()
    if not isinstance(value, dict):
        raise ValueError("attributes must be a dict")
    return value
