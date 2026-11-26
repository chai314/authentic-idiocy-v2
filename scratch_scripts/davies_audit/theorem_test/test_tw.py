"""Check the exact tw() search against a slow brute-force search on 400 random complex lengths (expects bad 0)."""
import sys, random
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from tk_common import *
rng = random.Random(1)
bad = 0
for i in range(400):
    re = 10 ** rng.uniform(-1.5, 0.2); im = rng.uniform(-3.14, 3.14)
    a = tw(re, im); b = tw_bruteforce(re, im, PMAX=int(2*pi/re)+20, QMAX=int(2*pi/re*3.2/ (2*pi) * 1)+400)
    if a != b:
        bad += 1; print('DIFF', re, im, a, b)
print('bad', bad)
print(tw(0.05, 0.5), tw(0.5, 3.0), tw(1.0, 0.0))
print([ (kappa(p,q)) for p,q in [(2,1),(4,1),(6,1),(2,3),(4,3),(8,3)]])
