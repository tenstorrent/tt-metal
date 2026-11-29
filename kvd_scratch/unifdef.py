"""Minimal unifdef: resolve #if/#ifdef/#ifndef/#elif/#else/#endif blocks whose conditions depend only on known macros.
usage: unifdef.py -D NAME[=VAL] ... -U NAME ... file...   (in place)
Unknown macros keep their conditional (simplified where possible is NOT attempted: an unknown condition keeps the whole
group verbatim, but known-false/true branches inside it are still resolved recursively)."""
import re
import sys

D, U = {}, set()
files = []
args = sys.argv[1:]
i = 0
while i < len(args):
    a = args[i]
    if a == "-D":
        k, _, v = args[i + 1].partition("=")
        D[k] = v if v else "1"
        i += 2
    elif a == "-U":
        U.add(args[i + 1])
        i += 2
    else:
        files.append(a)
        i += 1

UNK = object()


def tok(s):
    return re.findall(r"defined\s*\(\s*\w+\s*\)|defined\s+\w+|\w+|&&|\|\||==|!=|>=|<=|[()!<>]", s)


def ev(expr):
    """tri-state: True, False, UNK"""
    t = tok(expr)
    pos = [0]

    def peek():
        return t[pos[0]] if pos[0] < len(t) else None

    def nxt():
        x = t[pos[0]]
        pos[0] += 1
        return x

    def value(name):
        if name in D:
            try:
                return int(D[name].rstrip("u"), 0)
            except ValueError:
                return UNK
        if name in U:
            return 0
        if re.fullmatch(r"\d+u?", name):
            return int(name.rstrip("u"))
        return UNK

    def prim():
        x = nxt()
        if x == "(":
            v = orx()
            nxt()
            return v
        if x == "!":
            v = prim()
            return UNK if v is UNK else (not v)
        if x.startswith("defined"):
            n = re.search(r"defined\s*\(?\s*(\w+)", x).group(1)
            if n in D:
                return True
            if n in U:
                return False
            return UNK
        v = value(x)
        if peek() in ("==", "!=", ">=", "<=", "<", ">"):
            op = nxt()
            w = value(nxt())
            if v is UNK or w is UNK:
                return UNK
            return {"==": v == w, "!=": v != w, ">=": v >= w, "<=": v <= w, "<": v < w, ">": v > w}[op]
        return UNK if v is UNK else bool(v)

    def andx():
        v = prim()
        while peek() == "&&":
            nxt()
            w = prim()
            if v is False or w is False:
                v = False
            elif v is UNK or w is UNK:
                v = UNK
            else:
                v = True
        return v

    def orx():
        v = andx()
        while peek() == "||":
            nxt()
            w = andx()
            if v is True or w is True:
                v = True
            elif v is UNK or w is UNK:
                v = UNK
            else:
                v = False
        return v

    try:
        r = orx()
        if pos[0] != len(t):
            return UNK
        return r
    except Exception:
        return UNK


def strip_comment(s):
    s = re.sub(r"//.*", "", s)
    s = re.sub(r"/\*.*?\*/", "", s)
    return s.strip()


def process(lines):
    out = []
    # stack entries: dict(mode: 'keep' (unknown group, emit directives), 'resolved'), taking: bool emit lines now,
    # done: a branch already taken (resolved groups), parent_emit
    stack = []

    def emitting():
        return all(e["emit"] for e in stack)

    for line in lines:
        m = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", line)
        if not m:
            if emitting():
                out.append(line)
            continue
        d, rest = m.group(1), strip_comment(m.group(2))
        if d in ("ifdef", "ifndef", "if"):
            if d == "ifdef":
                c = ev(f"defined({rest})")
            elif d == "ifndef":
                c = ev(f"!defined({rest})")
            else:
                c = ev(rest)
            parent = emitting()
            if c is UNK:
                e = dict(mode="keep", emit=True, done=False, unk_open=True)
                stack.append(e)
                if parent:
                    out.append(line)
            else:
                stack.append(dict(mode="resolved", emit=bool(c), done=bool(c)))
        elif d == "elif":
            e = stack[-1]
            c = ev(rest)
            parent = all(x["emit"] for x in stack[:-1])
            if e["mode"] == "resolved":
                if e["done"]:
                    e["emit"] = False
                elif c is UNK:
                    # turn into an unknown group starting here
                    e.update(mode="keep", emit=True, done=False)
                    if parent:
                        out.append(re.sub(r"#\s*elif", "#if", line, count=1))
                else:
                    e["emit"] = bool(c)
                    e["done"] = bool(c)
            else:  # keep group
                if e["done"]:
                    e["emit"] = False
                elif c is True:
                    # this branch always taken: becomes #else
                    e["emit"] = True
                    e["done"] = True
                    if parent:
                        out.append(re.sub(r"#\s*elif.*", "#else", line.rstrip("\n")) + "\n")
                elif c is False:
                    e["emit"] = False
                else:
                    e["emit"] = True
                    if parent:
                        out.append(line)
        elif d == "else":
            e = stack[-1]
            parent = all(x["emit"] for x in stack[:-1])
            if e["mode"] == "resolved":
                e["emit"] = not e["done"]
                e["done"] = True
            else:
                if e["done"]:
                    e["emit"] = False
                else:
                    e["emit"] = True
                    if parent:
                        out.append(line)
        elif d == "endif":
            e = stack.pop()
            if e["mode"] == "keep" and emitting():
                out.append(line)
    assert not stack, "unbalanced"
    return out


for f in files:
    lines = open(f).readlines()
    new = process(lines)
    open(f, "w").writelines(new)
