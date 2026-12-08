#!/bin/bash
# astproof1487.sh <old head> <new head>: for every file under models/tt_dit/pipelines that differs between the two
# commits, compare ast.dump of both versions (python -I; comments are not in it). Exit 0 only when all read equal.
# Run in a tree that has both commits. Reads only.
A=${1:?old head}; B=${2:?new head}; rc=0
echo "files that differ $A..$B:"; git diff --name-only $A $B | sed 's/^/  /'
for f in $(git diff --name-only $A $B -- models/tt_dit/pipelines); do
  python3 -I -c 'import ast, subprocess, sys
a, b, f = sys.argv[1:]
d = [ast.dump(ast.parse(subprocess.check_output(["git", "show", f"{r}:{f}"]))) for r in (a, b)]
print(f, "ast.dump equal" if d[0] == d[1] else "AST DIFFERS", f"({len(d[0])} characters)")
sys.exit(d[0] != d[1])' $A $B $f || rc=1
done
exit $rc
