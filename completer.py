"""Récupère les joueurs vus par YOLO mais écartés par le suivi. Usage : completer.py DOSSIER   (après track_raw.py, avant postprocess.py)
Le suivi (BoT-SORT) n'écrit que ses pistes confirmées : un joueur bien détecté mais dont la piste vient de casser disparaît de raw.csv.
det.csv garde toutes les détections. Celles qui ne recouvrent aucune boîte suivie sont enchaînées d'une image à l'autre (un joueur ne
va pas loin en 0,08 s, mouvement de caméra retiré), et ces bouts de piste sont ajoutés à raw.csv ; postprocess.py les rend au joueur perdu.
raw_suivi.csv garde la version d'origine : le script peut être relancé."""
import argparse, csv, json, shutil
from collections import defaultdict
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("folder")
p.add_argument("--conf", type=float, default=0.25, help="confiance minimale moyenne d'un bout de piste")
p.add_argument("--min", type=float, default=0.3, help="durée minimale (s)")
p.add_argument("--trou", type=float, default=0.5, help="absence tolérée dans un bout de piste (s)")
a = p.parse_args()
D = Path(a.folder); stride = json.loads((D / "meta.json").read_text())["stride"]; dt = stride / 25
if not (D / "raw_suivi.csv").exists():
    shutil.copy(D / "raw.csv", D / "raw_suivi.csv")
base = list(csv.DictReader(open(D / "raw_suivi.csv")))
B = ("x1", "y1", "x2", "y2")
raw, det = defaultdict(dict), defaultdict(list)
for r in base: raw[int(r["frame"])][r["id"]] = np.array([float(r[k]) for k in B])
for r in csv.DictReader(open(D / "det.csv")): det[int(r["frame"])].append((np.array([float(r[k]) for k in B]), float(r["conf"]), r["classe"]))


def cover(b, o):   # part de la plus petite des deux boîtes couverte par l'autre
    w, h = min(b[2], o[2]) - max(b[0], o[0]), min(b[3], o[3]) - max(b[1], o[1])
    return max(w, 0) * max(h, 0) / min((b[2] - b[0]) * (b[3] - b[1]), (o[2] - o[0]) * (o[3] - o[1]))


def iou(b, o):
    i = max(min(b[2], o[2]) - max(b[0], o[0]), 0) * max(min(b[3], o[3]) - max(b[1], o[1]), 0)
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (o[2] - o[0]) * (o[3] - o[1]) - i)


feet = lambda b: np.array([(b[0] + b[2]) / 2, b[3]])
live, done, last = [], [], {}
for f in range(0, max(det) + 1, stride):
    # une boîte suivie explique au plus une détection : deux joueurs qui se croisent ne doivent pas en effacer un
    new = sorted(det[f], key=lambda q: -q[1]); used = set()
    for t, b in raw[f].items():
        k = max(range(len(new)), key=lambda i: iou(new[i][0], b), default=None)
        if k is not None and iou(new[k][0], b) > 0.3: used.add(k)
    keep = []
    for i, q in enumerate(new):
        if i not in used and all(cover(q[0], b) < 0.6 for b in raw[f].values()) and all(cover(q[0], o[0]) < 0.6 for o in keep): keep.append(q)
    mv = [feet(b) - feet(last[t]) for t, b in raw[f].items() if t in last]
    cam = np.median(mv, axis=0) if len(mv) >= 5 else np.zeros(2)
    for T in live: T["at"] = T["at"] + cam + T["v"]
    pairs = sorted((np.linalg.norm(feet(q[0]) - T["at"]) / (q[0][3] - q[0][1]), i, j) for i, T in enumerate(live) for j, q in enumerate(keep))
    ti, tj = set(), set()
    for d, i, j in pairs:
        T = live[i]; gap = (f - T["f"][-1]) / stride
        if d < 0.25 + 0.12 * gap and i not in ti and j not in tj:   # hauteurs de joueur ; 0,12 h par image = 2,7 m/s d'écart à la vitesse prévue
            ti.add(i); tj.add(j)
            T["v"] = 0.7 * T["v"] + 0.3 * (T["v"] + (feet(keep[j][0]) - T["at"]) / gap); T["at"] = feet(keep[j][0])
            T["f"].append(f); T["q"].append(keep[j])
    for T in live:
        if f - T["f"][-1] > a.trou / dt * stride: done.append(T)
    live = [T for T in live if f - T["f"][-1] <= a.trou / dt * stride]
    live += [dict(f=[f], q=[q], at=feet(q[0]), v=np.zeros(2)) for j, q in enumerate(keep) if j not in tj]
    last = raw[f]
good = [T for T in done + live if len(T["f"]) >= a.min / dt and np.mean([q[1] for q in T["q"]]) >= a.conf]
nid = max(int(r["id"]) for r in base) + 1
out = [(int(r["frame"]), int(r["id"]), *(r[k] for k in B), r["conf"], r.get("classe", "")) for r in base]
for T in good:
    out += [(f, nid, *np.round(q[0], 1), q[1], q[2]) for f, q in zip(T["f"], T["q"])]
    nid += 1
with open(D / "raw.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["frame", "id", *B, "conf", "classe"]); w.writerows(sorted(out, key=lambda r: (r[0], r[1])))
print(f"{len(good)} bouts de piste récupérés, {sum(len(T['f']) for T in good)} boîtes ({sum(len(T['f']) for T in good) / len(raw):.2f} par image)")
