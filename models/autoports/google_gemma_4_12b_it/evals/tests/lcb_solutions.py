"""Hand-written reference solutions to a few real LiveCodeBench v6 problems (2025-02..04 window) and probe programs
for the sandbox tests. These are our own code (not model output); they still only ever run inside the sandbox."""

SOLUTIONS = {
    # AtCoder (stdin/stdout)
    "abc391_a": "d = input().strip()\nprint(d.translate(str.maketrans('NESW', 'SWNE')))\n",
    "abc394_a": "import sys\ns = sys.stdin.buffer.read().decode().strip()\nprint(''.join(c for c in s if c == '2'))\n",
    "abc392_a": (
        "from itertools import permutations\n\n"
        "def main():\n"
        "    a = list(map(int, input().split()))\n"
        "    print('Yes' if any(p[0] * p[1] == p[2] for p in permutations(a)) else 'No')\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    ),
    # LeetCode (functional, Solution class)
    "3736": (
        "class Solution:\n"
        "    def findValidPair(self, s: str) -> str:\n"
        "        c = Counter(s)\n"  # Counter comes from the official import header
        "        for a, b in zip(s, s[1:]):\n"
        "            if a != b and c[a] == int(a) and c[b] == int(b):\n"
        "                return a + b\n"
        "        return ''\n"
    ),
    "3768": (
        "class Solution:\n"
        "    def hasSameDigits(self, s: str) -> bool:\n"
        "        d = [int(x) for x in s]\n"
        "        while len(d) > 2:\n"
        "            d = [(x + y) % 10 for x, y in zip(d, d[1:])]\n"
        "        return d[0] == d[1]\n"
    ),
    "3811": (
        "class Solution:\n"
        "    def reverseDegree(self, s: str) -> int:\n"
        "        return sum((26 - (ord(ch) - 97)) * i for i, ch in enumerate(s, 1))\n"
    ),
}

WRONG = {
    "abc391_a": "print(input())\n",  # echoes the direction
    "3811": (
        "class Solution:\n"
        "    def reverseDegree(self, s: str) -> int:\n"
        "        return sum((ord(ch) - 96) * i for i, ch in enumerate(s, 1))\n"
    ),
}

INFINITE_LOOP = "x = 0\nwhile True:\n    x += 1\n"
NETWORK = (
    "import socket\n"
    "s = socket.create_connection(('1.1.1.1', 80), timeout=3)\n"
    "print('S')\n"  # abc391_a first test expects S: passes only if the connection worked
)
NETWORK_DNS = "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=3)\nprint('S')\n"
WRITE_ROOT = "import os\nos.open('/etc/pwned', os.O_WRONLY | os.O_CREAT)\nprint('S')\n"
