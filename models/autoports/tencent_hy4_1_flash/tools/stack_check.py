"""Worst-case stack of built kernels against the local memory that is left for it (host only, no ttnn).

  python tools/stack_check.py [-m MARGIN] [-v] ELF_OR_FOLDER ...     folders are searched for {brisc,ncrisc,trisc0-2}.elf

Local memory of a RISC (8 KB data movement, 4 KB compute) holds, from below, the firmware's data, the kernel's .data and .bss, then the
stack, which grows down from the top. An overflow is not detected by anything: it overwrites the last variables of the kernel's .bss.
The depth is read from the linked code (after LTO), not from the compiler's reports: every path of every function is followed with the
value of sp, a call adds the callee's depth at the place where it happens, a jump into another function is just followed. The firmware's
frames up to its call of the kernel come from the firmware's ELF in the same cache, by the same walk.
A static walk cannot bound: calls through a pointer, recursion, frames of a size computed at run time. Each is named and marks the row '?'.
A switch by table is bounded: every place of the function counts as its target. Not covered: an array written past its end.
Columns: room = lowest byte below the firmware's frames less the end of .bss; depth = the kernel's worst case; left = room - depth."""
import collections, glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

RISCS = ("brisc", "ncrisc", "trisc0", "trisc1", "trisc2")
ROOT = os.path.abspath(__file__).split("/models/autoports/")[0]
BIN = next((b for b in (r + "/runtime/sfpi/compiler/bin/riscv-tt-elf-" for r in (ROOT, os.environ.get("TT_METAL_HOME", ""), os.path.expanduser("~/bringup-hy41-opus56/tt-metal"))) if os.path.exists(b + "nm")), None)
REGS = {"zero", "ra", "sp", "gp", "tp", *(f"t{i}" for i in range(7)), *(f"s{i}" for i in range(12)), *(f"a{i}" for i in range(8))}
KEPT = {"sp", "gp", "tp", *(f"s{i}" for i in range(12))}  # by a callee
BRANCH = {"beq", "bne", "blt", "bge", "bltu", "bgeu"}
STORE = {"sw", "sh", "sb", "fsw", "fsh"}
M32 = 0xFFFFFFFF


def signed(v):
    v &= M32
    return v - (1 << 32) if v >> 31 else v


class Elf:
    def __init__(self, path):
        self.path, self.sym, self.funcs = path, {}, []
        for l in subprocess.run([BIN + "nm", "-n", "-S", "-C", path], capture_output=True, text=True, check=True).stdout.splitlines():
            m = re.match(r"([0-9a-f]+) (?:([0-9a-f]+) )?(\S) (.*)", l)
            if not m:
                continue
            a, n = int(m[1], 16), int(m[2] or "0", 16)
            self.sym.setdefault(m[4], a)
            if m[3] in "tTwW" and n:
                self.funcs.append((a, a + n, m[4]))
            if m[3] in "bBdDgGsS" and n:
                self.data = getattr(self, "data", []) + [(a, n, m[4])]
        self.code = {}
        for l in subprocess.run([BIN + "objdump", "-d", "-M", "no-aliases", "--no-show-raw-insn", path], capture_output=True, text=True, check=True).stdout.splitlines():
            m = re.match(r"\s*([0-9a-f]+):\t(\S+)\s*(.*)", l)
            if m:
                o = re.sub(r"\s*[<#].*", "", m[3])
                self.code[int(m[1], 16)] = (m[2], [x.strip() for x in o.split(",")] if o else [])
        self.next = dict(zip(sorted(self.code), sorted(self.code)[1:]))
        self.start = self.sym.get("_start")

    def name(self, a):
        return next((n for s, e, n in self.funcs if s <= a < e), hex(a))

    def func(self, a):
        return next(((s, e) for s, e, n in self.funcs if s <= a < e), None)


class Walk:
    """depth of every function that can be reached; notes: what a static sum does not cover"""

    def __init__(self, elf):
        self.e, self.memo, self.open, self.notes, self.indirect, self.top, self.at_call = elf, {}, [], [], [], None, None

    def depth(self, f):
        """-> bytes below sp at entry, [(function, its sp at the call)] of the deepest path"""
        if f in self.memo:
            return self.memo[f]
        if f in self.open:
            self.note("recursion through " + self.e.name(f))
            return 0, []
        if f not in self.e.code:
            self.note(f"call of {hex(f)}, outside this ELF")
            return 0, []
        self.open.append(f)
        r = self.walk(f, {"sp": ("s", 0)})
        self.open.pop()
        self.memo[f] = r
        return r

    def note(self, t):
        if t not in self.notes:
            self.notes.append(t)

    def walk(self, f, regs):
        e, best, path = self.e, 0, []
        seen, todo = {}, [(f, regs)]

        def go(a, r):
            old = seen.get(a)
            if old is not None:
                if old.get("sp") != r.get("sp"):
                    if (a, r.get("sp")) in both:
                        return
                    both.add((a, r.get("sp")))  # two depths at one place: both are followed
                    todo.append((a, r))
                    return
                m = {k: v for k, v in old.items() if r.get(k) == v}
                if m == old:
                    return
                r = m
            seen[a] = r
            todo.append((a, r))

        both = set()
        seen[f] = regs
        while todo:
            a, r = todo.pop()
            if a not in e.code:
                self.note(f"{e.name(f)} runs into {hex(a)}, no code")
                continue
            op, o = e.code[a]
            op = op[2:] if op.startswith("c.") else op
            r = dict(r)
            sp = r.get("sp")
            here = -sp[1] if sp and sp[0] == "s" else 0
            if here > best:
                best, path = here, []
            nxt = e.next.get(a)
            if op in BRANCH:
                go(int(o[2], 16), r)
                go(nxt, r)
                continue
            if op in ("jal", "jalr"):
                if op == "jal":
                    rd, t = (o[0], int(o[1], 16)) if len(o) == 2 else ("ra", int(o[0], 16))
                else:
                    rd = o[0]
                    m = re.match(r"(-?\d+)\((\w+)\)", o[1]) if len(o) == 2 else None
                    b, k = (m[2], int(m[1])) if m else (o[1], int(o[2]))
                    v = r.get(b)
                    t = (v[1] + k) & M32 if v and v[0] == "c" else None
                    if rd == "zero" and b == "ra" and t is None:
                        continue  # return
                if rd == "zero":
                    if t is not None:
                        go(t, r)
                        continue
                    g = e.func(a)  # a jump by table (switch): all code of the function that is not reached otherwise, from this depth on, taken as its targets
                    for x in sorted(e.code):
                        if g and g[0] <= x < g[1] and x not in seen:
                            go(x, dict(sp=sp) if sp else {})
                    continue
                if t is None and e.name(a) == "memset":
                    pass  # the library's own jump into its row of stores, without a frame
                elif t is None:
                    self.indirect.append((a, here, sp))
                    self.note(f"call through a pointer in {e.name(a)} at {hex(a)}")
                else:
                    if self.at_call:
                        self.at_call(t, here)
                    d, p = self.depth(t)
                    if here + d > best:
                        best, path = here + d, [(t, here)] + p
                r = {k: v for k, v in r.items() if k in KEPT}
                go(nxt, r)
                continue
            if op in ("ebreak", "mret"):
                continue
            rd = o[0] if o and o[0] in REGS and op not in STORE else None
            if rd and rd != "zero":
                val = lambda x: ("c", 0) if x == "zero" else r.get(x)
                new = None
                if op == "addi":
                    v = val(o[1])
                    new = v and (v[0], signed(v[1] + int(o[2], 0)))
                elif op == "lui":
                    new = ("c", signed(int(o[1], 0) << 12))
                elif op == "auipc":
                    new = ("c", signed(a + (int(o[1], 0) << 12)))
                elif op in ("add", "sub"):
                    x, y = val(o[1]), val(o[2])
                    if x and y and y[0] == "c":
                        new = (x[0], signed(x[1] + (y[1] if op == "add" else -y[1])))
                    elif x and y and x[0] == "c" and op == "add":
                        new = (y[0], signed(x[1] + y[1]))
                if rd == "sp" and new is None:
                    self.note(f"frame of a size known only at run time in {e.name(a)} at {hex(a)}")
                    new = sp
                r[rd] = new
                if new is None:
                    del r[rd]
                if rd == "sp" and new and new[0] == "c":  # firmware sets it to the top
                    self.top, r["sp"] = new[1] & M32, ("s", 0)
            go(nxt, r)
        return best, path


FW = {}


def pointer_calls(e, f, at=0, trail=()):
    """how far below the top sp is at the deepest call through a pointer in f and what it calls; f entered `at` bytes below the top"""
    sites, best = {}, None

    class Sites(Walk):
        def depth(self, t):
            return 0, []

    w = Sites(e)
    w.at_call = lambda t, here: sites.__setitem__(t, max(here, sites.get(t, 0)))
    w.walk(f, {"sp": ("s", 0)})
    for _, here, _ in w.indirect:
        best = max(best or 0, at + here)
    for t, here in sites.items():
        if t in e.code and t not in trail:
            b = pointer_calls(e, t, at + here, trail + (f,))[0]
            best = b if best is None else best if b is None else max(best, b)
    return best, w.top


def firmware(path):
    """-> {risc: sp when a kernel of this build is entered}"""
    m = re.search(r"(.*/tt-metal-cache(\d+))/kernels/", path)
    if m[1] not in FW:
        out = {}
        for r in RISCS:
            fs = [p for p in (f"{BIN.split('/runtime/')[0]}/tt_metal/pre-compiled/{m[2]}/{r}/{r}.elf", f"{m[1]}/firmware/{r}/{r}.elf") if os.path.exists(p)]
            assert fs, f"no firmware for {m[1]}"
            e = Elf(fs[0])
            n, top = pointer_calls(e, e.start)
            assert n is not None and top == 0xFFB00000 + (4096 if r.startswith("trisc") else 8192), fs[0]
            out[r] = top - n
        FW[m[1]] = out
    return FW[m[1]]


def check(path):
    risc = os.path.basename(path)[:-4]
    e = Elf(path)
    w = Walk(e)
    d, p = w.depth(e.start)
    end = e.sym["__ldm_bss_end"]
    size = 4096 if risc.startswith("trisc") else 8192
    sp = firmware(path)[risc]
    room = sp - end
    data = sorted(getattr(e, "data", []))
    own = [x for x in data if x[0] >= e.sym["__ldm_data_start"]]
    last = [f"{n} ({s} B)" for a, s, n in own[::-1][:3]]
    m = re.search(r"/kernels/([^/]+)/([^/]+)/", path)
    return dict(path=path, kernel=m[1] if m else path, id=m[2] if m else "", risc=risc, size=size, static=end - e.sym["__ldm_data_start"], fw=0xFFB00000 + size - sp, room=room, depth=d, left=room - d, notes=w.notes, chain=[("_start", 0)] + [(e.name(a), at) for a, at in p], last=last)


def table(rows, margin):
    print(f"{'kernel':16s} {'risc':7s} {'memory':>6s} {'static':>6s} {'fw':>4s} {'room':>5s} {'depth':>5s} {'left':>6s}")
    for r in sorted(rows, key=lambda r: r["left"]):
        t = "OVERFLOW" if r["left"] < 0 else f"UNDER {margin}" if r["left"] < margin else ""
        print(f"{r['kernel']:16s} {r['risc']:7s} {r['size']:6d} {r['static']:6d} {r['fw']:4d} {r['room']:5d} {r['depth']:5d} {r['left']:6d}{'?' if r['notes'] else ' '} {t}{'  ' + str(r['n']) + ' builds' if r.get('n', 1) > 1 else ''}{'  below the stack: ' + ', '.join(r['last']) if t else ''}")


def report(rows, margin, verbose):
    worst = {}
    for r in rows:  # one row per kernel and RISC: the build with the least left
        k = (r["kernel"], r["risc"])
        n = worst.get(k, dict(n=0))["n"] + 1
        if k not in worst or r["left"] < worst[k]["left"]:
            worst[k] = r
        worst[k]["n"] = n
    table(worst.values(), margin)
    for r in sorted(worst.values(), key=lambda r: r["left"]):
        if r["left"] < margin or r["notes"] or verbose:
            print(f"\n{r['kernel']} {r['risc']} left {r['left']}: " + " > ".join(f"{n[:60]} at {at}" for n, at in r["chain"]))
            print("  " + r["path"])
            for t in r["notes"]:
                print("  ? " + t)
    bad = sum(r["left"] < 0 for r in worst.values())
    print(f"\n{len(rows)} ELFs, {len(worst)} kernels x RISCs, {bad} overflow, {sum(0 <= r['left'] < margin for r in worst.values())} with less than {margin} B left")
    return bool(bad)


def files(args):
    for a in args:
        if a.endswith(".elf"):
            yield a
        else:
            for r in RISCS:
                yield from glob.glob(f"{a}/**/{r}.elf", recursive=True)


def main():
    a = sys.argv[1:]
    margin, verbose = 128, "-v" in a
    if "-m" in a:
        i = a.index("-m")
        margin = int(a[i + 1])
        del a[i : i + 2]
    fs = [os.path.abspath(f) for f in files([x for x in a if x != "-v"]) if "/firmware/" not in f]
    if not fs:
        sys.exit("no ELF found")
    for f in {f.split('/kernels/')[0]: f for f in fs}.values():
        firmware(f)
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(check, fs))
    sys.exit(report(rows, margin, verbose))


if __name__ == "__main__":
    main()
