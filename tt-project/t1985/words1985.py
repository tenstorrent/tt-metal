"""Task 1985: the reader's rows of the arms, one line a label. python3 words1985.py"""
import glob, json
rows = {}
for f in sorted(glob.glob('/home/smarton/fasth3/data/t1981/reads/t1985-*/read.jsonl')):
    for l in open(f):
        r = json.loads(l); rows[r['label']] = r
for k in sorted(rows):
    r = rows[k]; clip = k.split('--')[0]; base = rows.get(clip + '--raw')
    same = None if base is None else (r.get('text') == base.get('text'))
    print(k, '| werr', r.get('word_err'), '| words', r.get('words'), '| prob', r.get('word_prob'), 'min', r.get('min_word_prob'), '| flat', r.get('flat_03_8k'), '| lufs', r['lufs'], '| same text as raw:', same, '|', (r.get('text') or '')[:60] if not same else '')
print(len(rows), 'rows')
