"""Raccorde les numéros d'un morceau à ceux du morceau précédent, grâce aux secondes traitées dans les deux.

Usage : relier.py PRECEDENT DOSSIER --decalage S [--couture S]      (après suivi22.py --no-video ; relancer ensuite suivi22.py)
--decalage : début de DOSSIER moins début de PRECEDENT (s) ; --couture : instant, dans DOSSIER, où l'on passe de l'un à l'autre.
Sorties : DOSSIER/numeros.csv (relu par suivi22.py, qui reprend ces numéros) et liaison.json (numéros raccordés sans preuve).

Les mêmes images sont traitées deux fois : deux boîtes au même endroit sont le même joueur. On choisit, équipe par équipe,
l'appariement qui recouvre le plus de boîtes, surtout près de la couture. Un joueur hors champ à ce moment est relié par sa position.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("avant")
ap.add_argument("folder")
ap.add_argument("--decalage", type=float, required=True)
ap.add_argument("--couture", type=float, default=2.0)
a = ap.parse_args()
A, B = Path(a.avant), Path(a.folder)
S = json.loads((B / "meta.json").read_text())["stride"]
shift = round(a.decalage * 25)
assert shift % S == 0, "le décalage doit tomber sur une image traitée"


def load(D):
    out = defaultdict(dict)          # frame -> numéro -> boîte
    for r in csv.DictReader(open(D / "positions22.csv")):
        out[int(r["frame"])][r["numero"]] = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
    return out


def iou(p, q):
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - w * h)


pa, pb = load(A), load(B)
Ma, Mb = np.load(A / "cam.npy"), np.load(B / "cam.npy")
seam = round(a.couture * 25 / S) * S
common = [f for f in sorted(pb) if f + shift in pa]
vote, plain = defaultdict(float), defaultdict(int)
for f in common:
    weight = math.exp(-abs(f - seam) / 25 / 3)
    for n, p in pb[f].items():
        for o, q in pa[f + shift].items():
            if (int(n) - 1) // 10 == (int(o) - 1) // 10 and iou(p, q) > 0.5:
                vote[n, o] += weight
                plain[n, o] += 1

# position à la couture, dans le repère du nouveau morceau : dernière vue dans l'ancien, première vue dans le nouveau
j = min(seam // S, len(Mb) - 1)
to_new = Mb[j] @ np.linalg.inv(Ma[min(j + shift // S, len(Ma) - 1)]) if common else None


def place(P, M, n, frames, move=None):
    for f in frames:
        if n in P[f] and f // S < len(M):
            b = P[f][n]
            p = M[f // S] @ np.array([(b[0] + b[2]) / 2, b[3], 1.0])
            p = move @ p if move is not None else p
            return p[:2], b[3] - b[1]
    return None


before = {str(o): place(pa, Ma, str(o), [f for f in sorted(pa, reverse=True) if f <= seam + shift], to_new) for o in range(1, 21)} if common else {}
after = {str(n): place(pb, Mb, str(n), [f for f in sorted(pb) if f >= seam]) for n in range(1, 21)}


def score(n, o):
    if vote[n, o] > 0:
        return 1 + vote[n, o]
    p, q = before.get(o), after.get(n)
    if p is None or q is None:
        return 0.0
    return 0.9 / (1 + np.linalg.norm(p[0] - q[0]) / max(q[1], 1))


def assign(new, old):
    """appariement de meilleur total (programmation dynamique sur les anciens numéros déjà pris)."""
    best = {0: (0.0, ())}
    for n in new:
        nxt = {}
        for used, (total, path) in best.items():
            for k, o in enumerate(old):
                if not used >> k & 1:
                    t = total + score(n, o)
                    if used | 1 << k not in nxt or t > nxt[used | 1 << k][0]:
                        nxt[used | 1 << k] = (t, path + (o,))
        best = nxt
    return dict(zip(new, max(best.values())[1]))


link = {"21": "21", "22": "22"}
for lo in (1, 11):
    ids = [str(i) for i in range(lo, lo + 10)]
    link.update(assign(ids, ids))
present = {n for f in pb for n in pb[f]}
unsure = sorted((link[n] for n in present if int(n) <= 20 and plain[n, link[n]] < 5), key=int)
with open(B / "numeros.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "numero", "x1", "y1"])
    for g in sorted(pb):
        w.writerows([g, link[n], b[0], b[1]] for n, b in pb[g].items())
(B / "liaison.json").write_text(json.dumps(dict(lien=link, incertains=unsure)))
print(f"{len(common)} images communes ; numéros raccordés sans boîte commune : {' '.join(unsure) or 'aucun'}")
