import json, sys, glob
seen=set(); n=0; short03=0; odd05=0; ok=0; odd03=0
for fn in sys.argv[1:]:
    for line in open(fn):
        try: r=json.loads(line)
        except Exception: continue
        if r['isosig'] in seen: continue
        seen.add(r['isosig']); n+=1
        if r.get('geo_status')!='ok': continue
        ok+=1
        g=r['geo']
        if any(x[0]<0.3 for x in g): short03+=1
        if any(x[0]<0.5 and x[2]%2!=0 for x in g): odd05+=1
        if any(x[0]<0.3 and x[2]%2!=0 for x in g): odd03+=1
print(f'distinct rows {n}, with geodesics {ok}, geodesic<0.3: {short03}, odd<0.5: {odd05}, odd<0.3: {odd03}')
