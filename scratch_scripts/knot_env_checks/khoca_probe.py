import time, random
from khoca import InteractiveCalculator
KH = InteractiveCalculator()
print(KH)
for br in [(1,1,1), (1,-2,1,-2), (1,1,1,1,1)]:
    t=time.perf_counter(); res, mess = KH(br, print_messages=True)
    print(br, round((time.perf_counter()-t)*1000,2),'ms', mess[:6])
rng=random.Random(3)
for L in [10,15,20,25]:
    times=[]
    for _ in range(5):
        n=3; w=tuple(rng.choice([1,-1])*rng.randint(1,n-1) for _ in range(L))
        t=time.perf_counter()
        try:
            res,mess=KH(w, print_messages=True); times.append(time.perf_counter()-t)
        except Exception as e: print('err',L,str(e)[:80]); break
    if times: print('braid len',L,'mean ms',round(1000*sum(times)/len(times),2))
