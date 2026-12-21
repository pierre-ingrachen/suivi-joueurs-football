import csv, collections, math, sys
r=list(csv.DictReader(open(sys.argv[1])))
N=int(sys.argv[2]) if len(sys.argv)>2 else 1500
g=collections.defaultdict(list)
for x in r: g[int(x['id'])].append(x)
S={}
for i,v in g.items():
    v.sort(key=lambda x:int(x['frame']))
    S[i]=dict(a=int(v[0]['frame']),b=int(v[-1]['frame']),n=len(v),team=v[0]['equipe'],
      p0=(float(v[0]['x_ref']),float(v[0]['y_ref'])),p1=(float(v[-1]['x_ref']),float(v[-1]['y_ref'])),
      hors=sum(x['sur_terrain']=='0' for x in v))
for i,s in sorted(S.items(), key=lambda kv:kv[1]['a']):
    if s['a']<=5 and s['b']>=N-6: continue   # piste complète
    ends=f"fin {s['b']}" if s['b']<N-6 else "fin clip"
    nxt=[(S[j]['a']-s['b'], math.dist(s['p1'],S[j]['p0']), j) for j in S if j!=i and S[j]['team']==s['team'] and S[j]['a']>s['b']-15 and S[j]['a']-s['b']<400]
    nxt.sort()
    pr=[(s['a']-S[j]['b'], math.dist(S[j]['p1'],s['p0']), j) for j in S if j!=i and S[j]['team']==s['team'] and S[j]['b']<s['a']+15 and s['a']-S[j]['b']<400]
    pr.sort()
    print(f"id{i:4d} {s['team'][:3]} {s['a']:4d}-{s['b']:4d} n={s['n']:4d} hors={s['hors']:3d} | suivant: {[(g_,round(d),j) for g_,d,j in nxt[:2]]} | précédent: {[(g_,round(d),j) for g_,d,j in pr[:2]]}")
