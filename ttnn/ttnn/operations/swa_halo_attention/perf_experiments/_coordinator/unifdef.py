"""Minimal unifdef: resolve #if/#elif on chosen macros, keep everything else verbatim.
usage: unifdef.py in out -D A -D B=6 -U C ...   (only macros given via -D/-U are resolved)"""
import re, sys

args = sys.argv[1:]
src, dst = args[0], args[1]
D, U = {}, set()
i = 2
while i < len(args):
    if args[i] == "-D":
        k, _, v = args[i + 1].partition("=")
        D[k] = v or "1"
    else:
        U.add(args[i + 1])
    i += 2
known = set(D) | U


def ev(expr):
    """Return True/False if resolvable, else None."""
    names = set(re.findall(r"defined\s*\(\s*(\w+)\s*\)", expr)) | set(
        re.findall(r"\b([A-Z_][A-Z0-9_]*)\b", re.sub(r"defined\s*\(\s*\w+\s*\)", "", expr))
    )
    if not names or not names <= known:
        return None
    e = re.sub(r"defined\s*\(\s*(\w+)\s*\)", lambda m: "True" if m.group(1) in D else "False", expr)
    e = re.sub(r"\b([A-Z_][A-Z0-9_]*)\b", lambda m: D.get(m.group(1), "0"), e)
    e = e.replace("&&", " and ").replace("||", " or ").replace("!", " not ").replace(" not =", "!=")
    return bool(eval(e))


out = []
# stack entries: [resolved(bool), emitting_branch(bool), taken(bool), parent_emit(bool)]
stack = []
emit = True
for line in open(src):
    m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
    if m:
        d, rest = m.group(1), m.group(2).strip()
        rest = re.sub(r"//.*", "", rest).strip()
        if d in ("if", "ifdef", "ifndef"):
            expr = rest if d == "if" else (f"defined({rest})" if d == "ifdef" else f"!defined({rest})")
            r = ev(expr)
            if r is None:
                stack.append([False, None, None, emit])
                if emit:
                    out.append(line)
            else:
                stack.append([True, r, r, emit])
                emit = emit and r
            continue
        top = stack[-1]
        if d == "elif":
            if not top[0]:
                if top[3]:
                    out.append(line)
                continue
            r = ev(rest)
            assert r is not None, line
            top[1] = (not top[2]) and r
            top[2] = top[2] or r
            emit = top[3] and top[1]
            continue
        if d == "else":
            if not top[0]:
                if top[3]:
                    out.append(line)
                continue
            top[1] = not top[2]
            top[2] = True
            emit = top[3] and top[1]
            continue
        if d == "endif":
            stack.pop()
            if not top[0] and top[3]:
                out.append(line)
            emit = top[3]
            continue
    if emit:
        out.append(line)
open(dst, "w").write("".join(out))
