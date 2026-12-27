# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Calibration texts for gptq.py: replies of the served model to 26 prompts and the beginnings of two short SWE-bench Pro runs. None is part of
a scored text or of a gated eval. Needs the server on port 8000; writes work/ref/calib2.json."""
import json,urllib.request,concurrent.futures as cf,glob
from transformers import AutoTokenizer
SP='/tmp/claude-1000/s/195958105413/scratchpad/'; B='/home/ttuser/bringup-muse-opus56/'
Q=["A ball is thrown at 14 m/s at 38 degrees from a 22 m cliff. Find the range, the time of flight and the speed at impact, with and without a quadratic drag of k = 0.01 per metre.",
"Prove that there are infinitely many primes congruent to 3 mod 4, then explain why the same argument fails for 1 mod 4 and give one that works.",
"A buffer is made of 0.12 M lactic acid and 0.09 M sodium lactate. What is its pH, and what is it after 5 mmol of HCl are added to 250 mL?",
"Explain how a retrotransposon differs from a DNA transposon and which experiments told them apart.",
"A 58-year-old has chest pain, a widened mediastinum and unequal arm pressures. Reason through the differential diagnosis and the next steps.",
"Compare the causes of the 1929 and the 2008 financial crises as an economic historian would.",
"What does consideration mean in English contract law, and how did promissory estoppel change it?",
"Write a Rust function that merges overlapping intervals from an iterator, with tests, and explain the ownership choices.",
"Write a TypeScript debounce with cancel, flush and correct typing of `this`. Then point out two bugs people usually make.",
"Write a Go worker pool that stops cleanly on context cancellation and returns the first error.",
"This SQL is slow: SELECT * FROM orders o JOIN items i ON i.order_id=o.id WHERE date(o.created)=CURRENT_DATE. Explain why, and rewrite it.",
"Design a lock-free single-producer single-consumer ring buffer in C++20 and justify every memory order.",
"Erkläre auf Deutsch, warum der Himmel blau und der Sonnenuntergang rot ist, mit einer Abschätzung der Streuung.",
"Explique en français la différence entre l'imparfait et le passé composé, avec dix exemples commentés.",
"用中文解释快速排序的平均时间复杂度，并给出推导。",
"Напиши короткий рассказ о смотрителе маяка и потом объясни его структуру.",
"日本の茶道の歴史を簡潔に説明し、千利休の役割を述べてください。",
"Write a sonnet about a broken bicycle and then critique its metre line by line.",
"Three switches outside a closed room, one bulb inside, one visit. Solve it, then generalise to n switches and k visits.",
"Compute the eigenvalues and eigenvectors of [[2,1,0],[1,3,1],[0,1,2]] by hand and check them.",
"Estimate how many piano tuners work in Chicago and discuss which assumption matters most.",
"Summarise the plot of a well-known Greek tragedy and discuss hamartia in it.",
"Fix this bash script and explain each fault: for f in $(ls *.txt); do cat $f | grep foo > $f; done",
"Derive the Black-Scholes equation from a hedging argument and state each assumption.",
"A game: two players remove 1, 3 or 4 stones from a pile of n. Who wins for each n? Prove it.",
"Describe how CRISPR base editors work and how they differ from prime editors, with their limits."]
def ask(q):
    b=dict(model="meta-models/Muse-Glimmer-1.5-30B",messages=[dict(role="user",content=q)],max_tokens=1100,temperature=1.0,top_p=0.95,top_k=64,seed=7,return_token_ids=True)
    r=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600).read())
    c=r["choices"][0]; return list(r["prompt_token_ids"])+list(c["token_ids"])
with cf.ThreadPoolExecutor(8) as ex: T=list(ex.map(ask,Q))
import os
tok=AutoTokenizer.from_pretrained(glob.glob(B+'hf/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*')[0])
for f in sorted(glob.glob(B+'work/evals/results/swe-bench-pro-short/b15/job/*/agent/mini-swe-agent.trajectory.json')):
    m=json.load(open(f))['messages']; out=[]
    for x in m:
        if x.get('role') in ('system','user','assistant','tool'):
            y={k:v for k,v in x.items() if k in('role','content','tool_calls','tool_call_id','reasoning_content','reasoning')}
            if y.get('tool_calls'):
                for t in y['tool_calls']:
                    if isinstance(t['function']['arguments'],str): t['function']['arguments']=json.loads(t['function']['arguments'])
            out.append(y)
    s=tok.apply_chat_template(out,tokenize=False); ids=tok(s,add_special_tokens=False).input_ids; print(f.split('/')[-3],len(m),len(ids)); T.append(ids[:7000])
json.dump(T,open('/home/ttuser/bringup-muse-opus56/work/ref/calib2.json','w')); print(len(T),sum(map(len,T)),[len(t) for t in T]); print(tok.decode(T[0][:60]),'...',tok.decode(T[0][-60:])); print(tok.decode(T[-1][3000:3150]))
