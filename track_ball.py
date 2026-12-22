"""Balle, étape 2 : choix de la trajectoire parmi les candidats de ball_detect.py.

Usage : track_ball.py DOSSIER [--no-video]
Entrées : DOSSIER/ball_raw.csv, cam.npy, meta.json (+ tracking.mp4 pour la vidéo)
Sorties : DOSSIER/ball.csv (frame, t, x, y, x_ref, y_ref, conf, etat) et DOSSIER/ball_tracking.mp4

Principe : programmation dynamique (Viterbi) sur les candidats. Chaque candidat a un gain (confiance YOLO) ; passer d'un
candidat à un autre coûte la distance (dans le repère compensé de la caméra) et les frames sans détection ; au-delà d'une
vitesse max ou d'un trou max, la trajectoire est coupée. Les trous courts sont interpolés (etat = interpolee), les autres
frames sont « perdue ». La balle peut sortir du terrain et revenir : aucun filtrage sur la position, seulement la continuité.
"""
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--raw", default="ball_raw.csv")
ap.add_argument("--min-conf", type=float, default=0.02, help="confiance minimale d'un candidat")
ap.add_argument("--vmax", type=float, default=110.0, help="vitesse max (px de repère de référence par frame échantillonnée)")
ap.add_argument("--max-gap", type=int, default=50, help="trou max (frames échantillonnées) entre deux détections reliées (~4 s à stride 2)")
ap.add_argument("--sigma", type=float, default=45.0)
ap.add_argument("--gap-cost", type=float, default=0.05, help="coût par frame sans détection")
ap.add_argument("--static-frames", type=int, default=60, help="un point fixe du terrain (point de penalty, marques) revu dans >= N frames, en au moins 2 passages, n'est pas la balle")
ap.add_argument("--static-radius", type=float, default=20.0)
ap.add_argument("--out-cost", type=float, default=0.1, help="pénalité (par px) pour un candidat au-delà des limites du terrain, après une marge de 10 px")
ap.add_argument("--out-max", type=float, default=5.0)
ap.add_argument("--start-cost", type=float, default=1.5, help="coût pour démarrer une nouvelle trajectoire")
a = ap.parse_args()
folder = Path(a.folder)
meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {"stride": 1}
S = meta["stride"]
M = np.load(folder / "cam.npy")
NS = len(M)
LINES = json.loads((folder / "lines.json").read_text()) if (folder / "lines.json").exists() else None


def outside(j, x, y):
    """distance verticale (px) au-delà des limites du terrain détectées (0 si dedans ou inconnu)."""
    if LINES is None:
        return 0.0
    top, bot, goal = LINES[j]
    o = 0.0
    if top is not None:
        o = max(o, (top[0] * x + top[1]) - y)
    if bot is not None:
        o = max(o, y - (bot[0] * x + bot[1]))
    if goal is not None:
        o = max(o, -goal[2] * (y - (goal[0] * x + goal[1])))
    return o

cands = defaultdict(list)   # j -> [(x, y, xr, yr, conf)]
for r in (rr for f_ in a.raw.split(",") if (folder / f_).exists() for rr in csv.DictReader(open(folder / f_))):
    c = float(r["conf"])
    j = int(r["frame"]) // S
    if c < a.min_conf or j >= NS:
        continue
    x, y = float(r["x"]), float(r["y"])
    xr, yr = (M[j] @ np.array([x, y, 1.0]))[:2]
    cands[j].append((x, y, float(xr), float(yr), c))
# doublons (même position, plein cadre + tuiles) : on garde le plus confiant
for j, lst in cands.items():
    lst.sort(key=lambda q: -q[4])
    keep = []
    for q in lst:
        if all(math.hypot(q[0] - k[0], q[1] - k[1]) > 6 for k in keep):
            keep.append(q)
    cands[j] = keep

# points fixes du terrain pris pour la balle (point de penalty...) : amas de candidats immobiles dans le repère compensé
allc = [(j, q) for j in cands for q in cands[j]]
order = sorted(range(len(allc)), key=lambda i: -allc[i][1][4])
taken = [False] * len(allc)
n_static = 0
drop = set()
for i in order:
    if taken[i]:
        continue
    xi, yi = allc[i][1][2], allc[i][1][3]
    mem = [m for m in range(len(allc)) if not taken[m] and math.hypot(allc[m][1][2] - xi, allc[m][1][3] - yi) < a.static_radius]
    for m in mem:
        taken[m] = True
    frs = sorted({allc[m][0] for m in mem})
    visits = 1 + sum(1 for u, v in zip(frs, frs[1:]) if v - u > 25)
    if len(frs) >= a.static_frames and (visits >= 2 or len(frs) >= 150):
        n_static += 1
        drop.update(id(allc[m][1]) for m in mem)
        print(f"point fixe écarté : ref=({xi:.0f},{yi:.0f}) vu dans {len(frs)} frames, {visits} passages")
for j in list(cands):
    cands[j] = [q for q in cands[j] if id(q) not in drop]

gain = lambda c: math.log(c / 0.06)   # >0 au-dessus de 6 % de confiance
nodes = [(j, k) for j in range(NS) for k in range(len(cands[j]))]
best, back = {}, {}
for j in range(NS):
    for k, (x, y, xr, yr, c) in enumerate(cands[j]):
        g = gain(c) - min(a.out_max, a.out_cost * max(0.0, outside(j, x, y) - 10))
        bs, bp = g - a.start_cost, None
        for jp in range(max(0, j - a.max_gap), j):
            gap = j - jp
            for kp, (_x, _y, xp, yp, cp) in enumerate(cands[jp]):
                d = math.hypot(xr - xp, yr - yp)
                if d > a.vmax * gap ** 0.7:
                    continue
                s = best[(jp, kp)] + g - 0.5 * (d / a.sigma) ** 2 / gap - a.gap_cost * (gap - 1)
                if s > bs:
                    bs, bp = s, (jp, kp)
        best[(j, k)], back[(j, k)] = bs, bp

# meilleure fin ; la trajectoire est ensuite complétée en remontant les départs : une seule trajectoire globale par
# programmation dynamique ne couvre pas les coupures, on enchaîne donc plusieurs segments sur le temps restant
used = set()
segs = []
while True:
    free = [n for n in best if n not in used]
    if not free:
        break
    end = max(free, key=lambda n: best[n])
    if best[end] <= 0:
        break
    path, n = [], end
    while n is not None and n not in used:
        path.append(n); n = back[n]
    path.reverse()
    if len(path) < 3:
        used.update(path); continue
    segs.append(path); used.update(path)
    # on interdit les candidats qui chevauchent ce segment dans le temps
    j0, j1 = path[0][0], path[-1][0]
    used.update(n for n in best if j0 <= n[0] <= j1)

track = {}   # j -> (x, y, xr, yr, conf, etat)
for path in segs:
    pts = [(j, cands[j][k]) for j, k in path]
    for (j, q) in pts:
        track[j] = (*q, "detectee")
    for (j0, q0), (j1, q1) in zip(pts, pts[1:]):
        for j in range(j0 + 1, j1):
            f = (j - j0) / (j1 - j0)
            track[j] = tuple(q0[i] + f * (q1[i] - q0[i]) for i in range(4)) + (0.0, "interpolee")

Minv = [np.linalg.inv(m) for m in M]
with open(folder / "ball.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["frame", "t", "x", "y", "x_ref", "y_ref", "conf", "etat"])
    fps = 25.0
    for j in range(NS):
        if j in track:
            x, y, xr, yr, c, e = track[j]
            if e == "interpolee":   # position image recalculée depuis le repère de référence
                x, y = (Minv[j] @ np.array([xr, yr, 1.0]))[:2]
            w.writerow([j * S, round(j * S / fps, 3), round(x, 1), round(y, 1), round(xr, 1), round(yr, 1), round(c, 3), e])
        else:
            w.writerow([j * S, round(j * S / fps, 3), "", "", "", "", "", "perdue"])
st = [track[j][5] for j in track]
print(f"{len(segs)} segments | detectee {st.count('detectee')} | interpolee {st.count('interpolee')} | perdue {NS - len(track)} / {NS} frames échantillonnées")
if not a.no_video:
    import cv2
    cap = cv2.VideoCapture(str(folder / "tracking.mp4"))
    fps_v = cap.get(cv2.CAP_PROP_FPS); W, H = int(cap.get(3)), int(cap.get(4))
    wr = cv2.VideoWriter(str(folder / "ball_tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (W, H))
    j = 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        if j in track:
            x, y, _a, _b, c, e = track[j]
            col = (0, 0, 255) if e == "detectee" else (0, 165, 255)
            cv2.circle(fr, (int(x), int(y)), 16, col, 2)
            cv2.putText(fr, "balle" + ("" if e == "detectee" else " ?"), (int(x) + 18, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        wr.writerow if False else wr.write(fr)
        j += 1
    wr.release()
