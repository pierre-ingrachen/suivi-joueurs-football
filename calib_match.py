"""Couleurs d'un match, mesurées une seule fois au coup d'envoi (joueurs immobiles, chaque équipe dans son camp).

Usage : calib_match.py VIDEO --model MODELE [--time 0] [--out match_colors.json]
equipe_1 = l'équipe à gauche à l'image au moment choisi, equipe_2 = celle à droite. Les gardiens ne sont pas visibles
dans ce plan : leur couleur reste apprise sur chaque extrait.
"""
import argparse
import json

import cv2
import numpy as np
from ultralytics import YOLO

from colors import shirt_lab

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--model", required=True)
ap.add_argument("--time", type=float, default=0.0, help="instant du coup d'envoi (s)")
ap.add_argument("--out", default="match_colors.json")
args = ap.parse_args()

model = YOLO(args.model)
cap = cv2.VideoCapture(args.video)
fps = cap.get(cv2.CAP_PROP_FPS)
start = int(args.time * fps)
players, refs = [], []   # (couleur, x)
for n in range(start, start + int(2 * fps), 5):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, frame = cap.read()
    if not ok:
        break
    for b in model.predict(frame, imgsz=1920, conf=0.5, verbose=False)[0].boxes:
        box = b.xyxy[0].tolist()
        lab = shirt_lab(frame, box)
        name = model.names[int(b.cls)]
        if lab is not None and name in ("player", "referee"):
            (players if name == "player" else refs).append((lab, (box[0] + box[2]) / 2))

labs = np.array([p[0] for p in players], np.float32)
xs = np.array([p[1] for p in players])
cv2.setRNGSeed(0)
_c, lbl, cen = cv2.kmeans(labs, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5), 10, cv2.KMEANS_PP_CENTERS)
lbl = lbl.ravel()
left, right = sorted((0, 1), key=lambda i: np.median(xs[lbl == i]))
mid = (np.median(xs[lbl == left]) + np.median(xs[lbl == right])) / 2
side_ok = float(np.mean((xs < mid) == (lbl == left)))
out = {"video": args.video, "time": args.time, "R": [np.median([r[0] for r in refs], axis=0).tolist()] if refs else []}
for key, i in (("J", left), ("S", right)):
    out[key] = [cen[i].tolist()]
json.dump(out, open(args.out, "w"), indent=1)
print(f"joueurs {len(players)} (gauche {int((lbl == left).sum())}, droite {int((lbl == right).sum())}), arbitres {len(refs)}")
print(f"couleur et camp concordent pour {100 * side_ok:.0f} % des joueurs")
for k in ("J", "S", "R"):
    print(k, [[int(v) for v in c] for c in out[k]])
