"""Cage du but, image par image : pieds et hauteur des deux poteaux. Usage : cage.py DOSSIER   (après passes.py, qui écrit but.json)
Les poteaux sont cherchés sur la ligne de but (but.py) : deux traits verticaux blancs de 2,44 m reliés par une barre blanche. La hauteur
en pixels vient de la taille des joueurs à cet endroit de l'image (1,8 m). La cage ne bouge pas : sa position est ensuite lissée dans le
repère compensé du mouvement de caméra. Résultat : DOSSIER/cage.json, [x1, y1, h1, x2, y2, h2, côté] ou null par image traitée."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HAUT = 2.44 / 1.8        # hauteur de la cage en hauteurs de joueur
LARGE = 7.32 / 1.8


def height_model(boxes):
    """taille d'un joueur (px) selon sa hauteur dans l'image : droite ajustée sur les boîtes (médiane des écarts, sans les couchés)."""
    b = np.array([(y2, y2 - y1) for x1, y1, x2, y2 in boxes if y2 - y1 > 1.3 * (x2 - x1)])
    if len(b) < 8:
        return None
    k = np.ones(len(b), bool)
    for _ in range(3):
        p = np.polyfit(b[k, 0], b[k, 1], 1)
        r = np.abs(np.polyval(p, b[:, 0]) - b[:, 1])
        k = r <= max(2.0, 2 * np.median(r))
    return p


def find(img, line, hm, sure=True, touch=None):
    """meilleure cage posée sur la ligne de but (a, b, côté) -> (score, x1, y1, h1, x2, y2, h2) ou None."""
    H, W = img.shape[:2]
    g = img.min(2).astype(np.float32)                                        # blanc : les trois couleurs sont claires
    thin = lambda k: np.maximum(g - cv2.erode(cv2.dilate(cv2.morphologyEx(g, cv2.MORPH_OPEN, k), None), None), 0)
    c = 0.25 * float(np.percentile(g[::8, ::8], 99) - np.percentile(g[::8, ::8], 20))   # contraste de l'image : plus faible dans la fumée
    c = min(max(c, 15), 50)
    v = np.clip(thin(np.ones((1, 11), np.uint8)) / c, 0, 1)                 # trait plus étroit que 11 px en largeur : poteau
    u = np.clip(thin(np.ones((11, 1), np.uint8)) / c, 0, 1)                 # ... en hauteur : barre
    v, u = cv2.dilate(v, np.ones((1, 3))), cv2.dilate(u, np.ones((3, 1)))
    a, b = line[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = cv2.erode(cv2.inRange(hsv, (30, 25, 30), (90, 255, 255)), np.ones((5, 5), np.uint8)) > 0
    x = np.arange(8, W - 8, 2)
    best = None
    for off in (range(-10, 11, 2) if sure else [line[2] * o for o in range(0, 90, 3)]):   # ligne décalée de quelques pixels, ou seulement le bord de la pelouse derrière elle
        y = a * x + b + off
        h = np.clip(HAUT * np.polyval(hm, y), 15, 250)
        ok = (y < H - 14) & (y - h > 2) & (y > 2)
        ok[ok] &= grass[(y[ok] + 10).astype(int), x[ok]]                    # le poteau est planté dans l'herbe
        if ok.sum() < 20:
            continue
        xs, ys, hs = x[ok], y[ok], h[ok]
        t = np.linspace(0.05, 1, 16)
        post = v[np.rint(ys[:, None] - t * hs[:, None]).astype(int), xs[:, None]].mean(1)
        top = np.argsort(-post)[:40]
        top = top[post[top] > 0.35]
        s = np.linspace(0.03, 0.97, 24)
        e = np.array([[-4], [-2], [0], [2], [4]])
        for i in top:
            for k in top:
                d = xs[k] - xs[i]
                m = (hs[i] + hs[k]) / 2 / HAUT
                if not 0.9 * m < d < LARGE * m:                              # vue en biais : la largeur est raccourcie, jamais allongée
                    continue
                if touch is not None and abs(a - touch[0]) > 0.05:           # cage à 30 m du coin du terrain (4 largeurs, moins avec la perspective)
                    xc = (touch[1] - b) / (a - touch[0])
                    if min(abs(xs[i] - xc), abs(xs[k] - xc)) < 2 * d:
                        continue
                bx, by = xs[i] + s * d, (ys[i] - hs[i]) * (1 - s) + (ys[k] - hs[k]) * s
                bar = float(u[np.clip(np.rint(by + e).astype(int), 0, H - 1), np.rint(bx).astype(int)].mean(1).max())
                sc = post[i] + post[k] + 1.5 * bar
                if bar > 0.35 and (best is None or sc > best[0]):
                    best = (float(sc), float(xs[i]), float(ys[i]), float(hs[i]), float(xs[k]), float(ys[k]), float(hs[k]))
    return best


def cage(folder, step=4):
    folder = Path(folder)
    cache = folder / "cage.json"
    if cache.exists():
        return json.loads(cache.read_text())
    S = json.loads((folder / "meta.json").read_text())["stride"]
    goal = json.loads((folder / "but.json").read_text())
    lines = json.loads((folder / "lines.json").read_text())
    M = np.load(folder / "cam.npy")
    n = len(goal)
    boxes = defaultdict(list)
    for name in ("positions22.csv", "arbitres.csv"):
        for r in csv.DictReader(open(folder / name)):
            boxes[int(r["frame"]) // S].append(tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")))
    cap = cv2.VideoCapture(str(folder / "tracking.mp4"))
    raw = [None] * n
    for j in range(n):
        line = goal[j] or lines[j][2]
        if j % step or line is None:
            cap.grab()
            continue
        ok, img = cap.read()
        hm = height_model([b for k in range(j - 5, j + 6) for b in boxes.get(k, [])])
        if ok and hm is not None:
            raw[j] = find(img, line, hm, goal[j] is not None, lines[j][0])
            if raw[j]:
                raw[j] = (*raw[j], line[2])
    cap.release()
    ref = lambda j, x, y: M[j][:2, :2] @ (x, y) + M[j][:2, 2]
    img_ = lambda j, q: np.linalg.solve(M[j][:2, :2], q - M[j][:2, 2])
    sc = lambda j: float(np.sqrt(abs(np.linalg.det(M[j][:2, :2]))))
    out = [None] * n
    m = min(n, len(M))
    for j in range(m):
        side = (goal[j] or lines[j][2] or [0, 0, None])[2]
        near = [k for k in range(max(0, j - 38), min(m, j + 39)) if raw[k] and (side is None or raw[k][7] == side)]
        if len(near) < 4:
            continue
        q = np.array([[*ref(k, *raw[k][1:3]), raw[k][3] * sc(k), *ref(k, *raw[k][4:6]), raw[k][6] * sc(k)] for k in near])
        med = np.median(q, axis=0)
        size = max(med[2], 1)
        good = np.abs(q - med).max(1) < 0.35 * size                          # la même cage, au même endroit, dans la plupart des images
        if good.sum() < max(4, 0.5 * len(near)):
            continue
        med = np.median(q[good], axis=0)
        p1, p2 = img_(j, med[:2]), img_(j, med[3:5])
        out[j] = [round(float(v), 1) for v in (*p1, med[2] / sc(j), *p2, med[5] / sc(j))] + [int(np.sign(raw[near[0]][7]))]
    # image sans cage trouvée : celle de l'image la plus proche (4 s au plus), déplacée comme la caméra, si le même but est en vue
    have = [j for j in range(m) if out[j]]
    for j in range(m):
        k = min(have, key=lambda q: abs(q - j), default=None)
        line = goal[j] or lines[j][2]
        if out[j] or k is None or abs(k - j) > 100 / S or (line and np.sign(line[2]) != out[k][6]):
            continue
        q = out[k]
        e = sc(k) / sc(j)
        p1, p2 = img_(j, ref(k, *q[:2])), img_(j, ref(k, *q[3:5]))
        out[j] = [round(float(v), 1) for v in (*p1, q[2] * e, *p2, q[5] * e)] + [q[6]]
    cache.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    r = cage(sys.argv[1])
    print(f"{sys.argv[1]} : cage trouvée sur {sum(v is not None for v in r)} images sur {len(r)}")
