"""Sum the generator's counters over several run logs (the last '[...s] new=...' progress line of each log, or the
final 'DONE' line when present). Usage: python sum_stats.py LOG1 LOG2 ..."""
import sys, re, json, collections

tot = collections.Counter()
per = []
for fn in sys.argv[1:]:
    last = None
    done = None
    for line in open(fn, errors="ignore"):
        if line.startswith("DONE"):
            done = line
        elif re.match(r"\[\s*\d+s\] new=", line):
            last = line
    d = collections.Counter()
    if done:
        d.update(json.loads(done.split(" ", 2)[2]))
        d["new"] = int(done.split()[1])
    elif last:
        m = re.match(r"\[\s*(\d+)s\] (.*)", last)
        for kv in m.group(2).split(" "):
            k, _, v = kv.partition("=")
            if v.lstrip("-").isdigit():
                d[k] = int(v)
        per.append((fn, int(m.group(1))))
    tot.update(d)
for k, v in sorted(tot.items(), key=lambda kv: -kv[1]):
    print(f"{k:70s} {v}")
print("logs:", per)
