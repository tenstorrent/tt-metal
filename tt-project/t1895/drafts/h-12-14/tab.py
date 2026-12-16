import json,sys
A='/home/smarton/fasth3/data/flash-sol/a-fl-acceptance'
CASES=[f'{sc}-s{s}' for sc in ('ex4','ex2','ex5') for s in (45,46)]
STATS=("F_full","F_worst","P_full","P_worst")
def load(c): return json.load(open(f'{A}/rows-v2/{c}.json'))
def gates(d):
    out=[]
    for rep in ('lossless','delivered'):
        for m in ('joint','strict'):
            r=d['rows'].get(rep,{}).get(m)
            for st in STATS:
                g=(r or {}).get('gates',{}).get(st)
                al=(r or {}).get(st+'_aligned_diff_no_pass_line') if st.endswith('worst') else None
                out.append((rep,m,st,g,al))
    return out
if __name__=='__main__':
    for c in CASES:
        d=load(c)
        print(c,d['case_temporal'],'joint',d['masks']['joint']['blocks'],'strict',d['masks']['strict']['blocks'],'rule',d.get('rule_sha256','')[:8],'own L',round(d['own']['lossless']['dense'],4),round(d['own']['lossless']['arm'],4),'own Dl',round(d['own']['delivered']['dense'],4),round(d['own']['delivered']['arm'],4))
        for rep,m,st,g,al in gates(d):
            print(f"  {rep:9} {m:6} {st:7} D {g['dense']:.4f} A {g['arm']:.4f} A-D {g['arm_minus_dense']:+.4f} ratio {g['ratio']:.3f} eps {g['epsilon']} {'pass' if g['pass'] else 'MISS'}"+(f" samewin {al:+.4f}" if al is not None else ''))
