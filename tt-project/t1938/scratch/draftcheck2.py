"""t1938: second pass. A sentence the draft moved to a block's shared lines must be in every old item of that block.
usage: python3 -I draftcheck2.py <draft dir>"""
import sys, re, json, collections
sys.argv = [sys.argv[0], sys.argv[1], '/dev/null']
src = open(__file__.replace('draftcheck2.py', 'draftcheck.py')).read()
src = src.split("# new text that is in no old item")[0]
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(src)
byblock = collections.defaultdict(list)
for it in items:
    for n in bymap.get(it['line'], []): byblock[n].append(it)
n_shared = 0
for k, ls in blocks.items():
    if k[0] != 'E': continue
    excl = [l for l in ls if re.search(r'Exception to B\d', l)]
    if len(excl) < 2: continue
    olds = [i for i in byblock[k] if i['kind'] == 'exc']
    for l in ls:
        if re.search(r'Exception to B\d', l) and l is not ls[0]: continue
        l2 = re.sub(r'Exception to B\d+(?:, B\d+)*[:,]? ?.*', '', l) if l is ls[0] else l
        for s_ in sents(re.sub(r'^\s*', '', l2)):
            if s_.startswith('Until'): continue
            s2 = re.sub(r'^\([^)]*(?:#\d|PST|PDT|msg)[^)]*\) ?', '', s_)
            if not s2: continue
            n_shared += 1
            lack = [i['line'] for i in olds if s2.lower() not in ws(i['text']).lower()]
            if lack: print(f"{k}: SHARED BUT NOT IN OLD L{lack}: {s2[:230]}")
print('shared sentences checked', n_shared)
# Until lines: where each old one went, and Until lines per new block
for it in items:
    if it['text'].startswith('Until'): print('L%d %s -> %s' % (it['line'], it['text'][:60], bymap.get(it['line'])))
