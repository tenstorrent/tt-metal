"""t1938: my own check of ttproject's draft restrictions.md against the old printed block.
usage: python3 -I draftcheck.py <draft dir> <out file>
Reads only; executes nothing of the draft."""
import sys, re, json, collections
D, OUT = sys.argv[1], sys.argv[2]
ws = lambda s: re.sub(r'\s+', ' ', s).strip()
old = open(D + '/src/restrictions.orig.md').read().split('\n')
new = open(D + '/restrictions.md').read().split('\n')
mp = json.load(open(D + '/map.restrictions.json'))
# --- new blocks
blocks, cur = collections.OrderedDict(), None
for l in new:
    if l.startswith('## Retirement candidates'): break
    m = re.match(r'- ([BER]\d+)\b ?(.*)', l)
    if m:
        cur = m.group(1); blocks[cur] = [m.group(2)]
    elif l.startswith('## ') or l.startswith('Limits quoted'):
        cur = None
    elif cur and l.strip():
        blocks[cur].append(l)
btext = {k: ws(' '.join(v)) for k, v in blocks.items()}
bans = {k: v for k, v in btext.items() if k[0] == 'B'}
def new_lines(e):
    """(banset, text) of each line of block e that carries 'Exception to B..'"""
    out = []
    for l in blocks[e]:
        m = re.search(r'Exception to (B\d+(?:, B\d+)*)[:,]? ?(.*)', l)
        if m: out.append((set(m.group(1).split(', ')), ws(m.group(2)), ws(l)))
    return out
# --- old items
PFX = re.compile(r'^- Exception to (each ban quoted below|"(?P<ban>.*)" \((?P<lab>Restrictions[^"]*?)\)), which holds everywhere except inside this scope, where this item wins: (?P<text>.*)$')
items = []  # dict(line, kind, bans[(ban,label)], text)
for i, l in enumerate(old, 1):
    if not l.strip(): continue
    if l.startswith('  - '):
        m = re.match(r'^  - "(.*)" \((Restrictions[^"]*)\)$', l)
        if not m: print('UNPARSED sub', i, l[:80]); continue
        items[-1]['bans'].append((m.group(1), m.group(2))); continue
    m = PFX.match(l)
    if m:
        it = dict(line=i, kind='exc', bans=[], text=m.group('text'))
        if m.group('ban'): it['bans'].append((m.group('ban'), m.group('lab')))
    else:
        if l.startswith('- Exception to'): print('UNPARSED exc', i, l[:120])
        it = dict(line=i, kind='plain', bans=[], text=l)
    items.append(it)
def ban_id(q):
    q = ws(q); hits = [k for k, v in bans.items() if q in v]
    if len(hits) > 1:  # prefer the one whose quoted text equals q
        ex = [k for k in hits if ('"' + q + '"') in bans[k] and (bans[k].endswith('"' + q + '"') or k in ('B1',))]
        hits = ex or hits
    return hits
def sents(t):
    return [s for s in re.split(r"(?<=[.!?])['\"]?\s+(?=[A-Z(`'\"])", ws(t)) if len(s) > 3]
bymap = {e['old_line']: e['new'] for e in mp['items']}
rep, stats = [], collections.Counter()
grp = collections.defaultdict(lambda: dict(lines=[], bans=set(), new=set(), unk=[]))
for it in items:
    nw = bymap.get(it['line'])
    if nw is None:
        rep.append(f"L{it['line']}: NOT IN MAP: {it['text'][:100]}"); stats['unmapped'] += 1; continue
    tgt = ' '.join(btext.get(n, '') for n in nw)
    t = ws(it['text'])
    if it['kind'] == 'plain' and t.startswith('- '): t = t[2:]
    if t in tgt: stats['whole'] += 1
    else:
        miss = []
        tl = tgt.lower()
        for s in sents(t):
            pcs = []
            m = re.match(r'^(\([^)]*\)) ?(.*)$', s)
            if m and re.search(r'#\d|PST|PDT', m.group(1)): pcs.append(m.group(1)); s = m.group(2)
            s = re.sub(r'^Exception[:.] ?', '', s)
            if s: pcs.append(s)
            for p in pcs:
                if p.lower() not in tl:
                    # a cite may be split: every #id and date of it must be in the block
                    if p.startswith('(') and all(x.lower() in tl for x in re.findall(r'#\d+|\d{4}-\d\d-\d\d|\d\d:\d\d', p)): continue
                    miss.append(p)
        if miss:
            stats['missing-sentences'] += 1
            for s in miss: rep.append(f"L{it['line']} -> {','.join(nw)}: MISSING: {s}")
        else: stats['all-sentences'] += 1
    if it['kind'] == 'exc':
        g = grp[(tuple(nw), t)]; g['lines'].append(it['line']); g['new'] |= set(nw)
        for q, lab in it['bans']:
            h = ban_id(q)
            if len(h) == 1: g['bans'].add(h[0])
            else: g['unk'].append((q[:70], lab, h))
for (nw, t), g in grp.items():
    cands = [x for n in nw for x in new_lines(n)]
    key = max(sents(t), key=len)
    hit = [c for c in cands if key in c[2] or key in btext[nw[0]] and len(cands) == 1]
    t0 = re.sub(r'^Exception[:.] ?', '', re.sub(r'^\([^)]*\) ?', '', t))
    hit2 = [c for c in cands if t0[:70].lower() in c[1].lower()]
    use = hit2 or hit
    tag = f"L{g['lines']} -> {','.join(nw)}"
    if g['unk']: rep.append(f"{tag}: BAN NOT IDENTIFIED: {g['unk']}"); stats['ban-unknown'] += 1
    if len(use) != 1:
        rep.append(f"{tag}: NEW LINE NOT UNIQUE ({len(use)}): {t[:80]}"); stats['line-ambiguous'] += 1; continue
    # finer: each sentence must be in the matched line itself or in the block's shared lines (not only in a sibling line)
    shared = ws(' '.join(l for n in nw for l in blocks[n] if not re.search(r'Exception to B\d', l)))
    own = (use[0][2] + ' ' + shared).lower()
    for s_ in sents(t):
        s_ = re.sub(r'^Exception[:.] ?', '', re.sub(r'^\([^)]*(?:#\d|PST|PDT)[^)]*\) ?', '', s_))
        if s_ and s_.lower() not in own:
            rep.append(f"{tag}: ONLY IN A SIBLING LINE: {s_}"); stats['sibling-only'] += 1
    if use[0][0] != g['bans']:
        rep.append(f"{tag}: BANS DIFFER old={sorted(g['bans'])} new={sorted(use[0][0])}: {t[:80]}"); stats['bans-differ'] += 1
    else: stats['bans-equal'] += 1
# new text that is in no old item (added wording)
oldall = ws(' '.join(old))
added = []
for k, v in blocks.items():
    for l in v:
        l2 = re.sub(r'^\s*-? ?', '', l); l2 = re.sub(r'^Exception to B\d+(?:, B\d+)*[:,]? ?', '', l2)
        for s in sents(l2):
            if s not in oldall: added.append(f"{k}: ADDED: {s}")
open(OUT, 'w').write('\n'.join(rep) + '\n\n# new wording not in the old block\n' + '\n'.join(added) + '\n')
print(dict(stats), 'old top-level items', len(items), 'groups', len(grp), 'new blocks', len(blocks), 'added', len(added), 'report lines', len(rep))
