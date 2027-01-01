"""Moments où deux coéquipiers ont pu échanger leurs numéros dans un morceau.

Un numéro est une suite de bouts de piste. Deux cas douteux :
- relais : deux coéquipiers changent de bout de piste presque en même temps et l'enchaînement inverse était presque aussi court ;
- croisement : leurs boîtes se recouvrent nettement pendant un moment, le suivi a pu repartir avec l'autre.
doubts(DOSSIER) -> [(début, fin, numéro a, numéro b, motif)] en secondes du morceau."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def doubts(folder, marge=1.5, vitesse=5.0):
    D = Path(folder)
    S = json.loads((D / "meta.json").read_text())["stride"]
    M = np.load(D / "cam.npy")
    raw = {(r["frame"], r["x1"], r["y1"]): r["id"] for r in csv.DictReader(open(D / "raw.csv"))}
    at, piece = defaultdict(dict), defaultdict(list)
    for r in csv.DictReader(open(D / "positions22.csv")):
        n, f = int(r["numero"]), int(r["frame"])
        if n > 20 or f // S >= len(M):
            continue
        b = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        at[f][n] = b
        m = M[f // S]
        size = (b[3] - b[1]) * math.sqrt(abs(np.linalg.det(m[:2, :2])))
        p = (m @ np.array([(b[0] + b[2]) / 2, b[3], 1.0]))[:2]
        i, L = raw.get((r["frame"], r["x1"], r["y1"]), "?"), piece[n]
        if L and L[-1]["id"] == i and f - L[-1]["f1"] <= 12:
            L[-1].update(f1=f, p1=p)
        else:
            L.append(dict(id=i, f0=f, f1=f, p0=p, p1=p, h=size))
    links = defaultdict(list)       # équipe -> relais (numéro, avant, après)
    for n, L in piece.items():
        for a, b in zip(L, L[1:]):
            links[(n - 1) // 10].append((n, a, b))
    out = []
    dist = lambda a, b: np.linalg.norm(a["p1"] - b["p0"]) / a["h"]
    wait = lambda a, b: max(b["f0"] - a["f1"], 0) / 25
    for L in links.values():
        for i, (n, a, b) in enumerate(L):
            for m, c, d in L[i + 1:]:
                if m == n or d["f0"] < a["f1"] - 8 or b["f0"] < c["f1"] - 8:
                    continue
                if max(dist(a, d) - 1.5 - vitesse * wait(a, d), dist(c, b) - 1.5 - vitesse * wait(c, b)) > 0:
                    continue            # échange impossible : trop loin
                if dist(a, d) + dist(c, b) < dist(a, b) + dist(c, d) + marge:
                    out.append((min(a["f1"], c["f1"]) / 25, max(b["f0"], d["f0"]) / 25, *sorted((n, m)), "relais"))
    run = Counter()
    for f in sorted(at):
        now = set()
        items = sorted(at[f].items())
        for i, (n, b) in enumerate(items):
            for m, q in items[i + 1:]:
                if (n - 1) // 10 == (m - 1) // 10:
                    w, h = min(b[2], q[2]) - max(b[0], q[0]), min(b[3], q[3]) - max(b[1], q[1])
                    if w > 0 and h > 0 and w * h > 0.5 * min((b[2] - b[0]) * (b[3] - b[1]), (q[2] - q[0]) * (q[3] - q[1])):
                        now.add((n, m))
        for p in list(run):
            if p not in now:
                if run[p] >= 5:
                    out.append(((f - run[p] * S) / 25, f / 25, *p, "croisement"))
                del run[p]
        for p in now:
            run[p] += 1
    return sorted(out)
