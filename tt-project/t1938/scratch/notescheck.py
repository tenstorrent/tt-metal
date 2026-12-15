import sys,re,os
d=sys.argv[1]; tot=[0,0]
for i in range(1,29):
    o=open('%s/old/%02d.md'%(d,i)).read(); n=open('%s/new/%02d.md'%(d,i)).read()
    tot[0]+=len(o.encode()); tot[1]+=len(n.encode())
    ws=lambda s: re.sub(r'\s+',' ',s)
    nn=ws(n); miss=[]
    if o.split('\n')[0]!=n.split('\n')[0]: miss.append('HEADING')
    for t in dict.fromkeys(re.findall(r'`[^`]+`',o)):
        if ws(t) not in nn: miss.append(t)
    for t in dict.fromkeys(re.findall(r"'[^']{12,}'|\"[^\"]{12,}\"",ws(o))):
        if t not in nn: miss.append('Q:'+t[:70])
    for t in dict.fromkeys(re.findall(r'(?:correction|corrections|user msg|msgs?|message id|order|ask) #?\d+',o)):
        if t not in nn: miss.append('C:'+t)
    for t in dict.fromkeys(re.findall(r'\b\d+(?:\.\d+)? ?(?:s|min|h|MB|GB|G|KiB/s|%|characters|lines|rows|workers|tokens|days|turns|runs|steps)\b',o)):
        if t not in nn: miss.append('N:'+t)
    if miss: print('%02d'%i, ' | '.join(miss)[:600])
print(tot)
