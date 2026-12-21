"""Métriques de fragmentation des pistes : eval_tracks.py positions.csv"""
import csv, sys, collections
r = list(csv.DictReader(open(sys.argv[1])))
fr = collections.defaultdict(list)
for x in r: fr[int(x["id"])].append(int(x["frame"]))
n = {i: len(v) for i, v in fr.items()}
pf = collections.Counter(int(x["frame"]) for x in r)
v = [pf.get(i, 0) for i in range(1500)]
gaps = sum(1 for f in fr.values() for a, b in zip(sorted(f), sorted(f)[1:]) if b - a > 1)
print(f"ids joueurs: {len(fr)} | >=5s: {sum(c>=125 for c in n.values())} | <1s: {sum(c<25 for c in n.values())} | "
      f"joueurs/frame moy {sum(v)/1500:.1f} min {min(v)} max {max(v)} | trous dans les pistes: {gaps}")
