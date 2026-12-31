"""Couleur des deux gardiens, mesurée une fois pour le match et ajoutée à match_colors.json (clé "G").

Usage : calib_gardiens.py VIDEO=DOSSIER VIDEO=DOSSIER ... [--colors match_colors.json]      (extraits déjà passés par track_raw.py)

Un gardien est peu visible sur un extrait donné, mais son maillot ne change pas. On prend les pistes que le modèle dit « gardien »,
on écarte celles qui ont la couleur d'une équipe ou de l'arbitre, et on garde les deux couleurs présentes dans le plus d'extraits.
"""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from colors import shirt_lab

ap = argparse.ArgumentParser()
ap.add_argument("clips", nargs="+")
ap.add_argument("--colors", default="match_colors.json")
ap.add_argument("--proche", type=float, default=18, help="écart Lab sous lequel deux couleurs sont la même")
a = ap.parse_args()
match = json.load(open(a.colors))
known = [np.array(c, float) for k in ("J", "S", "R") for c in match[k]]


def tracks(clip):
    """couleur médiane de chaque piste « gardien » d'au moins 1 s (12 images par piste, vidéo lue une seule fois)."""
    video, folder = clip.rsplit("=", 1)
    T, need, lab = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(folder + "/raw.csv")):
        if r["classe"] == "goalkeeper":
            T[r["id"]].append(r)
    for i, l in T.items():
        if len(l) >= 13:
            for r in l[:: max(1, len(l) // 12)]:
                need[int(r["frame"])].append((i, tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))))
    cap = cv2.VideoCapture(video)
    for f in range(max(need, default=-1) + 1):
        if f not in need:
            cap.grab()
            continue
        ok, img = cap.read()
        for i, box in need[f] if ok else ():
            c = shirt_lab(img, box)
            if c is not None:
                lab[i].append(c)
    return [np.median(v, axis=0) for v in lab.values()]


with ThreadPoolExecutor(4) as pool:
    found = list(pool.map(tracks, a.clips))
far = [(k, c) for k, l in enumerate(found) for c in l if all(np.linalg.norm(c - q) > 1.4 * a.proche for q in known)]
out = []
while far and len(out) < 2:
    votes = lambda c: len({k for k, d in far if np.linalg.norm(c - d) < a.proche})
    best = max((c for _k, c in far), key=votes)
    n = votes(best)
    if n < 2:       # vue dans un seul extrait : stadier, ramasseur, reflet
        break
    center = np.median([d for _k, d in far if np.linalg.norm(best - d) < a.proche], axis=0)
    out.append(center.round(1).tolist())
    print("gardien", out[-1], "vu dans", n, "extraits sur", len(found))
    far = [(k, d) for k, d in far if np.linalg.norm(center - d) >= 1.5 * a.proche]
match["G"] = out
json.dump(match, open(a.colors, "w"), indent=1, ensure_ascii=False)
