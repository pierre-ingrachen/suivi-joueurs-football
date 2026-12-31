"""Compare une ou deux feuilles calculées à la feuille officielle : comparer.py OFFICIELLE.csv METHODE1.csv [METHODE2.csv]
Par équipe : la qualité de la détection. Par joueur : elle dépend en plus des identités. L'écart par joueur est la somme des différences."""
import csv
import sys


def load(f):
    r = list(csv.reader(open(f, encoding="utf-8-sig"), delimiter=";"))
    return r[0][2:], {(q[0], q[1]): [int(v) for v in q[2:]] for q in r[1:]}


cols, ref = load(sys.argv[1])
for k, f in enumerate(sys.argv[2:], 1):
    _c, got = load(f)
    print(f"\n=== {f}")
    print(f"{'':30}{'calculé / officiel':>20}   écart cumulé par joueur")
    for t in dict.fromkeys(q[0] for q in ref):
        for i, c in enumerate(cols):
            diff = sum(abs(got.get(q, [0] * 9)[i] - ref.get(q, [0] * 9)[i]) for q in set(ref) | set(got) if q[0] == t and q[1] not in ("TOTAL", "(non identifié)"))
            lost = got.get((t, "(non identifié)"), [0] * 9)[i]
            print(f"{t:6}{c:28}{got[t, 'TOTAL'][i]:4} / {ref[t, 'TOTAL'][i]:<4}{diff:12}" + (f"   ({lost} sans nom)" if lost else ""))
