import json, sys
P='/home/smarton/fasth3/private/flash-sparse-schedule/'
for seed in sys.argv[1:]:
    for arm in ('M234','N','NE'):
        try: r=json.load(open(P+f'rows-{arm}-s{seed}.json'))
        except FileNotFoundError: continue
        F=r['F']
        st=max(F[k][w]['ratio'] for k in ('static_bg','static_bg_left','static_bg_right') for w in F[k])
        g=lambda k:'/'.join(f"{F[k][w]['ratio']:.3f}" for w in ('1-242','last48')) if isinstance(F[k],dict) else 'n/a'
        L=r['lamps']
        lamp=' '.join(f"{k} {L[k]['bias_mean_grey']:+.2f}g off{L[k]['frames_off_dense']}" for k in L)
        rest={k:(v if not isinstance(v,(dict,list)) else (v if len(str(v))<160 else str(v)[:160])) for k,v in r.items() if k not in ('F','lamps','arm','seed','against')}
        print(f"{arm} s{seed}: static max x{st:.3f} fail_static {r['fail_static']} face {g('face')} detail {g('detail')} whole {g('whole')} | {lamp}")
        print('   ', {k:v for k,v in rest.items() if k!='fail_static'})
