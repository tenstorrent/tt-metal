# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Fixed token sequences for the fp32 reference, rendered with the model's own chat template (reasoning_effort high).

  python texts.py            writes <goldens>/<name>/tokens.npy, roles.npy, model_mask.npy, score_mask.npy

roles: 0 template/system, 1 user, 2 assistant (thinking, answer, tool calls, closing token), 3 tool output.
model_mask = roles == 2: the assistant's tokens (written by hand here, not by the model). score_mask = roles != 3 (tool output is unpredictable).
A mask is over *target* tokens: logits at position i predict token i + 1, so score logits[i] where mask[i + 1].
"""
import json
import os
import subprocess

import numpy as np

SNAP = os.environ.get(
    "HY_SNAPSHOT",
    "/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/"
    "e08355106a4203e212bc512c809912a28d2509ff",
)
GOLD = os.environ.get("HY_GOLDENS", "/home/ttuser/bringup-hy41-opus56/work/goldens")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
BASE = "57d4ca8d9112119828b9c47dbc014116b570aa8c"  # upstream commit the repo files are read from (git show)
LONG = 32768 + 384

REASON_Q = """A uniform solid cylinder of mass M = 2.0 kg and radius R = 0.10 m is released from rest at the top of an incline \
of length L = 3.0 m that makes an angle of 30 degrees with the horizontal. The coefficient of static friction is 0.25 and the \
coefficient of kinetic friction is 0.20. (a) Does the cylinder roll without slipping? (b) Find its speed at the bottom. \
(c) After the incline it moves onto a horizontal surface with the same friction coefficients and meets a spring of stiffness \
k = 400 N/m attached to a frictionless axle through its centre. Find the maximum compression, assuming that it keeps rolling \
without slipping, and check whether that assumption is valid. Use g = 9.8 m/s^2."""

REASON_T = """Let me set up the problem carefully.

Solid cylinder, moment of inertia I = (1/2) M R^2. Incline angle θ = 30°.

Part (a): rolling without slipping on an incline. Equations:

M a = M g sin θ − f
I α = f R, with α = a / R

So f = I a / R^2 = (1/2) M a.
Then M a = M g sin θ − (1/2) M a, so a = (2/3) g sin θ.
f = (1/2) M a = (1/3) M g sin θ.

The normal force is N = M g cos θ. The required coefficient is f / N = (1/3) tan θ.

tan 30° = 0.57735, so (1/3) tan θ = 0.19245.

Since 0.19245 < 0.25, static friction is sufficient. So it rolls without slipping.

Part (b): a = (2/3)(9.8)(0.5) = 3.2667 m/s^2.
v^2 = 2 a L = 2 × 3.2667 × 3.0 = 19.6, so v = 4.427 m/s.

Check with energy: M g h = (1/2) M v^2 + (1/2) I ω^2 = (3/4) M v^2. h = L sin θ = 1.5 m. v^2 = (4/3) g h = (4/3)(9.8)(1.5) = 19.6. Yes, v = 4.43 m/s.

Part (c): On the horizontal surface, the cylinder rolls at constant speed, no friction needed. Then it meets the spring attached to the axle. If it keeps rolling without slipping, the total kinetic energy (3/4) M v^2 is converted to spring energy (1/2) k x^2.

(3/4)(2.0)(19.6) = 29.4 J.
(1/2)(400) x^2 = 29.4, so x^2 = 0.147, x = 0.3834 m.

Now check the assumption. With the spring force F = k x acting at the centre, opposing the motion:

M a = −k x + f (take f positive in the direction of motion)
The torque: the cylinder must slow its rotation, so friction must act forward (in the direction of motion) at the contact point. Let me verify: rolling forward (to the right), the rotation is clockwise. The friction force on the bottom, if it points right (forward), has torque about the centre: r = (0, −R), F = (f, 0). Torque z = r_x F_y − r_y F_x = 0 − (−R)(f) = R f, positive = counterclockwise. That opposes the clockwise rotation, so it slows the rotation. Good, consistent.

I α = f R where α is the angular deceleration = |a| / R. So f = (1/2) M |a|.
M |a| = k x − f = k x − (1/2) M |a|, so |a| = (2/3) k x / M, and f = (1/3) k x.

Maximum static friction: μ_s M g = 0.25 × 2.0 × 9.8 = 4.9 N.
f = (1/3) k x ≤ 4.9 gives x ≤ 14.7 / 400 = 0.03675 m.

So slipping starts at x = 0.0368 m, well before the maximum compression of 0.383 m. At the maximum compression the required friction would be (1/3)(400)(0.3834) = 51.1 N, which is far more than 4.9 N. So the assumption is not valid.

Hmm, so what is the real maximum compression? The question says "assuming that it keeps rolling without slipping, and check whether that assumption is valid". So the answer: x = 0.383 m under the assumption, but the assumption is not valid. It would be helpful to give the real compression as well. Let me compute it.

Phase 1: rolling until x1 = 0.03675 m. The energy at x1: (3/4) M v1^2 = 29.4 − (1/2)(400)(0.03675)^2 = 29.4 − 200 × 0.00135056 = 29.4 − 0.27011 = 29.1299 J. So v1^2 = 29.1299 / 1.5 = 19.4199, v1 = 4.4068 m/s.

Phase 2: slipping, with kinetic friction. The centre is slowed by the spring more than the rotation is slowed by friction, so the bottom of the cylinder slips backward relative to the ground (ω R > v). Kinetic friction on the cylinder therefore points forward, f_k = 0.20 × 19.6 = 3.92 N. So the centre obeys M a = −k x + f_k.

Work-energy for the translation of the centre: (1/2) M v1^2 = (1/2) k (x^2 − x1^2) − f_k (x − x1).
Left: 0.5 × 2 × 19.4199 = 19.4199 J.
200 x^2 − 0.27011 − 3.92 x + 0.14406 = 19.4199
200 x^2 − 3.92 x − 19.54595 = 0
x = [3.92 + sqrt(15.3664 + 15636.76)] / 400 = [3.92 + sqrt(15652.13)] / 400
sqrt(15652.13) = 125.108
x = 129.028 / 400 = 0.32257 m.

So the real maximum compression is about 0.32 m. Does the slipping continue in the same direction the whole time? The rotation decelerates with α = f_k R / I = 2 f_k / (M R), so ω R decreases at 2 f_k / M = 3.92 m/s^2, while v decreases much faster (k x / M is up to 64 m/s^2). So ω R > v throughout, and the direction of friction does not change before the maximum compression. Good.

Let me now write the answer."""

REASON_A = """**(a) Rolling condition**

For a solid cylinder, I = ½MR². Newton's second law for translation and rotation gives

- Mg sin θ − f = Ma
- fR = Iα = ½MR·a

so a = ⅔ g sin θ and f = ⅓ Mg sin θ. The friction coefficient needed is

f/N = ⅓ tan 30° ≈ 0.19 < μₛ = 0.25.

The cylinder **rolls without slipping**.

**(b) Speed at the bottom**

Energy conservation with h = L sin 30° = 1.5 m:

Mgh = ½Mv² + ½Iω² = ¾Mv²

v = √(4gh/3) = √19.6 ≈ **4.4 m/s**

**(c) Compression of the spring**

If the cylinder keeps rolling without slipping, all of its kinetic energy goes into the spring:

¾Mv² = 29.4 J = ½kx² → x ≈ **0.38 m**

*Check of the assumption.* While the spring slows the axle, friction has to slow the rotation. Rolling requires f = ⅓kx. The largest static friction available is μₛMg = 4.9 N, which is reached at

x = 3(4.9 N)/(400 N/m) ≈ 0.037 m.

At x = 0.38 m the required friction would be about 51 N. The assumption is therefore **not valid**: the cylinder starts to slip after about 3.7 cm. With kinetic friction (3.9 N, directed forward) acting from then on, the work–energy theorem for the centre of mass gives a real maximum compression of about **0.32 m**, and the cylinder is still spinning at that moment."""

CODE_Q = """Write a Python module with an LRU cache that also supports a per-entry time to live. Requirements: O(1) get and put, \
thread safe, an injectable clock for tests, and statistics (hits, misses, evictions, expirations). Do not use OrderedDict or \
functools. Add a few pytest tests."""

CODE_T = """The user wants an LRU cache with TTL. Implement with a dict plus a doubly linked list with sentinel nodes. Thread safety with a lock (RLock is simple). Injectable clock: `clock: Callable[[], float] = time.monotonic`.

Design decisions:
- Expired entries: remove lazily on get, and on put when the cache is full? If an entry is expired but not the least recently used, evicting the LRU entry instead of the expired one is acceptable for O(1). I'll document this.
- `put(key, value, ttl=None)`: ttl None means use the default ttl; the default may be None meaning no expiry. To allow an explicit "no expiry" when a default exists, use a sentinel object.
- `__len__` counts the stored entries, including those that are expired but not yet collected. Provide `purge()` which is O(n).
- Validation: capacity >= 1, ttl > 0.

Statistics: a small dataclass. Return a copy so that callers can't modify the internals.

An expired get counts as a miss and an expiration.

Let me write it, then the tests with a fake clock."""

CODE_A = '''Here is the module. It uses a dictionary for lookup and a doubly linked list with two sentinel nodes for the recency order, so `get` and `put` are both O(1).

```python
"""Thread-safe LRU cache with an optional time to live per entry."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Generic, Hashable, Optional, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")

_DEFAULT = object()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0


class _Node:
    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: Any = None, value: Any = None, expires_at: Optional[float] = None):
        self.key = key
        self.value = value
        self.expires_at = expires_at
        self.prev: "_Node" = self
        self.next: "_Node" = self


class TTLCache(Generic[K, V]):
    def __init__(
        self,
        capacity: int,
        default_ttl: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._check_ttl(default_ttl)
        self._capacity = capacity
        self._default_ttl = default_ttl
        self._clock = clock
        self._lock = threading.RLock()
        self._map: dict[K, _Node] = {}
        self._head = _Node()  # most recently used side
        self._tail = _Node()  # least recently used side
        self._head.next = self._tail
        self._tail.prev = self._head
        self._stats = CacheStats()

    @staticmethod
    def _check_ttl(ttl: Optional[float]) -> None:
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive")

    def _unlink(self, node: _Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node) -> None:
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node
        self._head.next = node

    def _is_expired(self, node: _Node, now: float) -> bool:
        return node.expires_at is not None and now >= node.expires_at

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        with self._lock:
            node = self._map.get(key)
            if node is None:
                self._stats.misses += 1
                return default
            if self._is_expired(node, self._clock()):
                self._unlink(node)
                del self._map[key]
                self._stats.expirations += 1
                self._stats.misses += 1
                return default
            self._unlink(node)
            self._push_front(node)
            self._stats.hits += 1
            return node.value

    def put(self, key: K, value: V, ttl: Any = _DEFAULT) -> None:
        if ttl is _DEFAULT:
            ttl = self._default_ttl
        self._check_ttl(ttl)
        with self._lock:
            expires_at = None if ttl is None else self._clock() + ttl
            node = self._map.get(key)
            if node is not None:
                node.value = value
                node.expires_at = expires_at
                self._unlink(node)
                self._push_front(node)
                return
            if len(self._map) >= self._capacity:
                lru = self._tail.prev
                self._unlink(lru)
                del self._map[lru.key]
                self._stats.evictions += 1
            node = _Node(key, value, expires_at)
            self._map[key] = node
            self._push_front(node)

    def purge(self) -> int:
        """Remove every expired entry (O(n)) and return how many were removed."""
        with self._lock:
            now = self._clock()
            expired = [n for n in self._map.values() if self._is_expired(n, now)]
            for node in expired:
                self._unlink(node)
                del self._map[node.key]
            self._stats.expirations += len(expired)
            return len(expired)

    def stats(self) -> CacheStats:
        with self._lock:
            return replace(self._stats)

    def __len__(self) -> int:
        with self._lock:
            return len(self._map)
```

And the tests:

```python
import pytest

from ttl_cache import TTLCache


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_evicts_least_recently_used():
    cache = TTLCache(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.stats().evictions == 1


def test_entry_expires():
    clock = FakeClock()
    cache = TTLCache(capacity=4, default_ttl=10, clock=clock)
    cache.put("a", 1)
    clock.now = 9.9
    assert cache.get("a") == 1
    clock.now = 10.0
    assert cache.get("a") is None
    assert cache.stats().expirations == 1


def test_explicit_none_disables_the_default_ttl():
    clock = FakeClock()
    cache = TTLCache(capacity=4, default_ttl=1, clock=clock)
    cache.put("a", 1, ttl=None)
    clock.now = 1e9
    assert cache.get("a") == 1


@pytest.mark.parametrize("capacity", [0, -1])
def test_rejects_bad_capacity(capacity):
    with pytest.raises(ValueError):
        TTLCache(capacity=capacity)
```

Two things to know:

- Expired entries are removed when they are read, or when you call `purge()`. A full cache evicts the least recently used entry even if another entry has already expired, because finding expired entries would not be O(1).
- `len(cache)` counts stored entries, so it can include entries that have expired but have not been collected yet.'''

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the repository and return its output.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The command to run."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file. Lines are numbered from 1.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start": {"type": "integer", "description": "First line."},
                    "end": {"type": "integer", "description": "Last line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact string in a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["path", "old", "new"],
            },
        },
    },
]


def call(name, i, **args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args}}


def tool(i, text):
    return {"role": "tool", "tool_call_id": f"call_{i}", "content": text}


AGENT = [
    {
        "role": "system",
        "content": "You are a software engineering agent. Work in the repository at /workspace/ledger. Use the tools to "
        "inspect the code, make the smallest correct change and run the tests before you answer.",
    },
    {
        "role": "user",
        "content": "`parse_amount` fails on amounts like \"(1,234.50)\", which should be negative. Please fix it and "
        "make sure that the tests pass.",
    },
    {
        "role": "assistant",
        "reasoning_content": "Let me look at the repository first and find parse_amount.",
        "content": "",
        "tool_calls": [call("bash", 1, command="cd /workspace/ledger && git status --short && grep -rn \"parse_amount\" .")],
    },
    tool(
        1,
        "./ledger/parsing.py:12:def parse_amount(text: str) -> Decimal:\n./ledger/importer.py:5:from ledger.parsing import "
        "parse_amount\n./ledger/importer.py:31:            amount = parse_amount(row[\"amount\"])\n./tests/test_parsing.py:4:"
        "from ledger.parsing import parse_amount\n./tests/test_parsing.py:8:    assert parse_amount(\"12.30\") == "
        "Decimal(\"12.30\")\n",
    ),
    {
        "role": "assistant",
        "reasoning_content": "",
        "content": "",
        "tool_calls": [
            call("read_file", 2, path="/workspace/ledger/ledger/parsing.py"),
            call("read_file", 3, path="/workspace/ledger/tests/test_parsing.py"),
        ],
    },
    tool(
        2,
        '1\t"""Parsing helpers for bank statement exports."""\n2\timport re\n3\tfrom decimal import Decimal, '
        "InvalidOperation\n4\t\n5\t_CURRENCY = re.compile(r\"[$€£]|USD|EUR|GBP\")\n6\t\n7\t\n8\tclass AmountError(ValueError):"
        '\n9\t    """The text is not an amount."""\n10\t\n11\t\n12\tdef parse_amount(text: str) -> Decimal:\n13\t    '
        '"""Return the amount in `text`, ignoring currency symbols and thousands separators."""\n14\t    cleaned = '
        '_CURRENCY.sub("", text).replace(",", "").strip()\n15\t    try:\n16\t        return Decimal(cleaned)\n17\t    except '
        'InvalidOperation as exc:\n18\t        raise AmountError(f"not an amount: {text!r}") from exc\n',
    ),
    tool(
        3,
        "1\tfrom decimal import Decimal\n2\t\n3\timport pytest\n4\tfrom ledger.parsing import parse_amount\n5\t\n6\t\n7\tdef "
        'test_plain():\n8\t    assert parse_amount("12.30") == Decimal("12.30")\n9\t\n10\t\n11\tdef test_currency_and_commas():'
        '\n12\t    assert parse_amount("$1,234.50") == Decimal("1234.50")\n13\t\n14\t\n15\tdef test_garbage():\n16\t    with '
        'pytest.raises(ValueError):\n17\t        parse_amount("n/a")\n',
    ),
    {
        "role": "assistant",
        "reasoning_content": "The accounting format puts negative amounts in parentheses. After cleaning, the text is "
        '"(1234.50)", and Decimal raises InvalidOperation. I need to detect the parentheses after removing the currency '
        "symbol, because both \"$(1,234.50)\" and \"($1,234.50)\" occur in practice. What about \"(-5)\"? That is ambiguous; "
        "a double negative should be rejected rather than guessed. Decimal(\"-5\") would parse, and negating it would give 5. "
        "I'll raise AmountError in that case.\n\nAn unbalanced parenthesis such as \"(5\" still goes to Decimal and raises, "
        "which is right.",
        "content": "The cleaned text still contains the parentheses, so `Decimal` rejects it. I'll handle the accounting "
        "format explicitly.",
        "tool_calls": [
            call(
                "edit_file",
                4,
                path="/workspace/ledger/ledger/parsing.py",
                old='    cleaned = _CURRENCY.sub("", text).replace(",", "").strip()\n    try:\n        return '
                "Decimal(cleaned)\n",
                new='    cleaned = _CURRENCY.sub("", text).replace(",", "").strip()\n    negative = cleaned.startswith("(") '
                'and cleaned.endswith(")")\n    if negative:\n        cleaned = cleaned[1:-1].strip()\n        if '
                'cleaned.startswith(("-", "+")):\n            raise AmountError(f"not an amount: {text!r}")\n    try:\n        '
                "amount = Decimal(cleaned)\n        return -amount if negative else amount\n",
            ),
            call(
                "edit_file",
                5,
                path="/workspace/ledger/tests/test_parsing.py",
                old="def test_garbage():\n",
                new='@pytest.mark.parametrize("text", ["(1,234.50)", "$(1,234.50)", "($1,234.50)", "( 1234.50 )"])\ndef '
                'test_parentheses_are_negative(text):\n    assert parse_amount(text) == Decimal("-1234.50")\n\n\n'
                '@pytest.mark.parametrize("text", ["(5", "5)", "(-5)", "()"])\ndef test_bad_parentheses(text):\n    with '
                "pytest.raises(ValueError):\n        parse_amount(text)\n\n\ndef test_garbage():\n",
            ),
        ],
    },
    tool(4, "Edited /workspace/ledger/ledger/parsing.py"),
    tool(5, "Edited /workspace/ledger/tests/test_parsing.py"),
    {
        "role": "assistant",
        "reasoning_content": "Now run the tests.",
        "content": "",
        "tool_calls": [call("bash", 6, command="cd /workspace/ledger && python -m pytest -q 2>&1 | tail -15")],
    },
    tool(6, "...........                                                              [100%]\n11 passed in 0.06s\n"),
    {
        "role": "assistant",
        "reasoning_content": "All 11 tests pass. The importer uses parse_amount directly, so it benefits from the fix without "
        "changes. Summarize briefly.",
        "content": "`parse_amount` now treats amounts in parentheses as negative, so `\"(1,234.50)\"` returns "
        "`Decimal(\"-1234.50\")`. All 11 tests pass.\n\n- The change is in `ledger/parsing.py`. It works with the currency "
        "symbol inside or outside the parentheses.\n- Unbalanced parentheses, empty parentheses and a sign inside parentheses "
        "(`\"(-5)\"`) still raise `AmountError`, because their meaning is unclear.\n- I added tests for both groups in "
        "`tests/test_parsing.py`. `importer.py` calls this function directly and needed no change.",
    },
]

# ---- long text ------------------------------------------------------------------------------------------------------
LONG_FILES = [  # (path, first line, last line, the assistant's thought before reading it)
    ("tech_reports/tensor_layouts/tensor_layouts.md", 1, 140, "I'll start with how tensors are laid out in memory, because everything else depends on it."),
    ("tech_reports/data_formats/data_formats.md", 1, 120, "Next, the data formats. I want to know how block floating point shares exponents."),
    ("tt_metal/impl/data_format/blockfloat_common.cpp", 30, 330, "The document describes the format. Let me check the conversion code to see how mantissas are rounded."),
    ("tech_reports/matrix_engine/matrix_engine.md", 1, 160, "Now the matrix engine: which fidelity phases exist and what they cost."),
    ("ttnn/ttnn/operations/matmul.py", 1, 220, "Let me see how the Python side exposes matmul and its program configs."),
    ("tech_reports/LLMs/llms.md", 1, 420, "The guide on LLMs should explain how these pieces are used in practice."),
    ("models/demos/deepseek_v3/tt/mlp/mlp.py", 1, 420, "I'll read a feed-forward implementation to compare it with the guide."),
    ("models/demos/glm53_flash/tt/mlp.py", 1, 260, "And a second one, to see whether the choice of data formats and fidelities is the same."),
    ("models/common/rmsnorm.py", 1, 200, "The normalisation layer is short. I'll check how it is distributed."),
    ("tech_reports/Programming_Mesh_of_Devices/Programming_Mesh_of_Devices_with_TT-NN.md", 1, 300, "Finally, how work is spread over several devices."),
    ("METALIUM_GUIDE.md", 1, 400, "The general guide may fill in the remaining gaps about kernels and circular buffers."),
    ("tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md", 1, 300, "Let me also check how tracing and several command queues are used."),
    ("tests/ttnn/unit_tests/operations/matmul/test_matmul.py", 1, 400, "Some tests will show which configurations are exercised."),
]  # fmt: skip

LONG_T = """I have read enough to answer. Let me organise what I found.

1. Tensor layout. A tensor is stored either in row-major layout or in tile layout. A tile is 32×32 values, split into four 16×16 faces. The compute engine works on tiles, so matrix operations need tile layout. Shapes that are not a multiple of 32 are padded.

2. Data formats. bfloat16 uses 16 bits for each value. The block formats share one 8-bit exponent between 16 values: one row of a face. bfloat8_b keeps a sign and 7 bits of mantissa for each value, bfloat4_b a sign and 3 bits. So for a tile of 1024 values:
- bfloat16: 2048 bytes
- bfloat8_b: 1024 + 64 = 1088 bytes
- bfloat4_b: 512 + 64 = 576 bytes

The conversion code takes the largest exponent of the 16 values, shifts every mantissa by the difference and rounds to the nearest value, ties to even. A value that is much smaller than the largest value in its block loses precision or becomes zero.

3. Which direction is shared? The 16 values are consecutive along a row of the tile. For a weight matrix stored as [inputs, outputs], this means that 16 output features share an exponent for a given input feature.

4. Fidelity. The multipliers take only some of the mantissa bits in each pass. LoFi is one pass, HiFi2 two passes, HiFi4 four passes. With bfloat4_b weights, LoFi is normally enough, since there are only a few mantissa bits to multiply. With bfloat8_b weights, HiFi2 is the usual choice.

5. Practical consequences. In decode, the time for a step is mostly limited by how fast the weights can be read from DRAM. Halving the bits of a weight almost halves that time. In prefill, the compute engine is the limit, so the fidelity matters more than the size of the weights.

The user asked for a recommendation: which weights may use bfloat4_b, and how to verify it. I should be careful to say what is supported by the files I read and what is my own judgment. Feed-forward weights usually tolerate a lower precision than attention weights, but that is my judgment and has to be measured for each model.

For the verification, comparing the final logits with a full-precision reference is better than comparing only intermediate correlations, because a small uniform error can hide behind a high correlation. I would suggest the KL divergence of the next-token distributions and the top-1 agreement, at short and long positions.

I'll write the answer with a short table and a procedure."""

LONG_A = """## Summary

The weights of the feed-forward layers are the best candidates for `bfloat4_b`. Keep the attention weights and the output head in `bfloat8_b`, and keep normalisation weights in `bfloat16`. Confirm the choice against a full-precision reference before you use it.

## What the formats store

| Format | Bits per value | Bytes per 32×32 tile | Shared exponent |
|---|---|---|---|
| `bfloat16` | 16 | 2048 | no |
| `bfloat8_b` | 8 + exponent | 1088 | one per 16 values |
| `bfloat4_b` | 4 + exponent | 576 | one per 16 values |

The 16 values that share an exponent are neighbours along a row of a tile face. The largest value in the group sets the exponent, and the other mantissas are shifted to match and rounded to the nearest value. A group with one large value therefore loses the detail of the small ones.

## Why it matters for speed

- **Decode** reads almost all active weights from DRAM for every token. A smaller format reduces that time nearly in proportion.
- **Prefill** is limited by the matrix engine. There, the math fidelity matters more: `LoFi` needs one pass and `HiFi2` needs two.

## How to verify the choice

1. Run the original weights in full precision on a CPU for a few fixed texts, and save the logits.
2. Run the same texts on the device with the reduced formats.
3. Compare the next-token distributions with the KL divergence, and count how often the most likely token agrees.
4. Repeat the comparison at long positions, because errors can grow with the context.

Do not rely on the correlation of intermediate tensors alone. A small uniform error can pass such a test and still change the output."""


def repo_file(path):
    r = subprocess.run(["git", "-C", REPO, "show", f"{BASE}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


class Tok:
    def __init__(self):
        from transformers import PreTrainedTokenizerFast

        self.t = PreTrainedTokenizerFast(tokenizer_file=f"{SNAP}/tokenizer.json")
        self.template = open(f"{SNAP}/chat_template.jinja").read()

    def render(self, messages, tools=None):
        s = self.t.apply_chat_template(messages, tools=tools, chat_template=self.template, tokenize=False)
        return np.array(self.t.encode(s, add_special_tokens=False), dtype=np.int64)

    def roles(self, ids):
        v = lambda n: self.t.convert_tokens_to_ids(f"<｜hy_{n}:opensource｜>")
        start, mid, end = v("start"), v("middle"), v("end")
        code = {"system": 0, "user": 1, "assistant": 2, "tool": 3}
        out = np.zeros(len(ids), np.int8)
        i = 0
        while i < len(ids):
            assert ids[i] == start, i
            m = i + int(np.argmax(ids[i:] == mid))
            r = code[self.t.decode(ids[i + 1 : m])]
            ends = np.nonzero(ids[m:] == end)[0]
            e = m + int(ends[0]) + 1 if len(ends) else len(ids)
            out[m + 1 : e] = r  # the closing token of an assistant turn is written by the model
            if r != 2:
                out[e - 1] = 0
            i = e
        return out


def long_messages(tok, total):
    msgs = [
        {"role": "system", "content": "You are a research assistant with access to a source repository at /workspace/tt-metal."},
        {
            "role": "user",
            "content": "Read the documentation and code on data formats, the matrix engine and the transformer models in this "
            "repository. Then recommend which weights of a language model may be stored as bfloat4_b, explain why, and tell me "
            "how to verify the choice.",
        },
    ]
    last = {"role": "assistant", "reasoning_content": LONG_T, "content": LONG_A}
    files = [(p, a, b, t, repo_file(p)) for p, a, b, t in LONG_FILES]
    missing = [f[0] for f in files if f[4] is None]
    files = [f for f in files if f[4] is not None]
    if missing:
        print("not in the base commit, skipped:", missing)

    def turn(i, p, a, text, thought):
        lines = text.split("\n")
        body = "\n".join(f"{a + j}\t{x}" for j, x in enumerate(lines))
        args = dict(path=f"/workspace/tt-metal/{p}", start=a, end=a + len(lines) - 1)
        return [
            {"role": "assistant", "reasoning_content": thought, "content": "", "tool_calls": [call("read_file", i, **args)]},
            tool(i, body),
        ]

    size = lambda m: len(tok.render(m + [last], TOOLS))
    for i, (p, a, b, thought, text) in enumerate(files):
        lines = text.split("\n")[a - 1 : b]
        t = turn(i, p, a, "\n".join(lines), thought)
        if size(msgs + t) <= total:
            msgs += t
            continue
        lo, hi = 1, len(lines)  # the largest part of this file that still fits
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if size(msgs + turn(i, p, a, "\n".join(lines[:mid]), thought)) <= total:
                lo = mid
            else:
                hi = mid - 1
        msgs += turn(i, p, a, "\n".join(lines[:lo]), thought)
        break
    else:
        raise RuntimeError(f"the long text is too short: {size(msgs)}")
    gap = total - size(msgs)
    body = msgs[-1]["content"]
    for n in range(4 * gap + 8):  # pad the last tool output to the exact length
        msgs[-1]["content"] = body + "\n" + "=" * n if n else body
        extra = " ok" * max(0, gap - 1)
        for filler in ("", extra):
            msgs[-1]["content"] = body + ("\n" + "=" * n if n else "") + filler
            if size(msgs) == total:
                return msgs + [last]
    raise RuntimeError(f"cannot reach {total} tokens, gap {gap}")


def build():
    tok = Tok()
    out = {
        "reason": tok.render(
            [{"role": "user", "content": REASON_Q}, {"role": "assistant", "reasoning_content": REASON_T, "content": REASON_A}]
        ),
        "code": tok.render(
            [{"role": "user", "content": CODE_Q}, {"role": "assistant", "reasoning_content": CODE_T, "content": CODE_A}]
        ),
        "agentic": tok.render(AGENT, TOOLS),
        "long32k": tok.render(long_messages(tok, LONG), TOOLS),
    }
    assert len(out["long32k"]) == LONG
    out["mixed4k"] = out["long32k"][:4096]  # T > index_topk: the sparse selection really drops groups here
    return tok, out


def main():
    tok, texts = build()
    for name, ids in texts.items():
        r = tok.roles(ids)
        d = f"{GOLD}/{name}"
        os.makedirs(d, exist_ok=True)
        np.save(f"{d}/tokens.npy", ids)
        np.save(f"{d}/roles.npy", r)
        np.save(f"{d}/model_mask.npy", r == 2)
        np.save(f"{d}/score_mask.npy", r != 3)
        open(f"{d}/text.txt", "w").write(tok.t.decode(ids))
        print(json.dumps({"text": name, "T": len(ids), "model": int((r == 2).sum()), "tool": int((r == 3).sum()),
                          "model in last 640": int((r[-640:] == 2).sum())}))  # fmt: skip


if __name__ == "__main__":
    main()
