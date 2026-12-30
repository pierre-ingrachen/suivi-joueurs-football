"""Marques peintes (point de penalty, point central) prises pour la balle. Une marque est immobile dans le repère compensé
de la caméra et aplatie par la perspective ; une balle, même arrêtée, reste à peu près ronde."""
import math

import cv2
import numpy as np


def shape(gray, x, y, r=14):
    """(largeur, hauteur) de la tache claire la plus proche de (x, y), ou None."""
    x, y = int(round(x)), int(round(y))
    crop = gray[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1]
    if min(crop.shape) < r:
        return None
    mask = (crop > np.median(crop) + 25).astype(np.uint8)
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    near = [(math.hypot(cent[i][0] - min(x, r), cent[i][1] - min(y, r)), i) for i in range(1, n) if stats[i][4] >= 4]
    if not near or min(near)[0] > 7:
        return None
    s = stats[min(near)[1]]
    return int(s[2]), int(s[3])


def marks(video, cands, stride_frames=1, radius=8.0, min_frames=5, flat=2.2, height=None):
    """positions (repère compensé) des marques peintes parmi cands : {j: [(x, y, x_ref, y_ref, conf)]}.
    video : une image par échantillon j (DOSSIER/tracking.mp4).
    height(j, y) : hauteur d'un joueur à cet endroit. Un point peint fait 22 cm, soit 0,12 joueur ; une tache de plus de 0,3
    joueur est un morceau de ligne blanche, à côté duquel passe peut-être la balle : elle n'écarte rien."""
    allc = sorted(((j, q) for j in cands for q in cands[j]), key=lambda c: -c[1][4])
    xy = np.array([(q[2], q[3]) for _j, q in allc])
    free = np.ones(len(allc), bool)
    groups = []
    for i in range(len(allc)):
        if not free[i]:
            continue
        mem = np.flatnonzero(free & (np.hypot(*(xy - xy[i]).T) < radius))
        free[mem] = False
        if len({allc[m][0] for m in mem}) >= min_frames:
            groups.append(mem)
    need = {}
    for g, mem in enumerate(groups):
        for m in mem:
            need.setdefault(allc[m][0], []).append((g, allc[m][1]))
    sizes = [[] for _ in groups]
    cap = cv2.VideoCapture(str(video))
    for j in range(max(need, default=-1) + 1):
        ok, img = cap.read()
        if not ok:
            break
        if j in need:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for g, q in need[j]:
                s = shape(gray, q[0], q[1])
                if s:
                    sizes[g].append(s)
    out = []
    for g, mem in enumerate(groups):
        if len(sizes[g]) >= min_frames:
            w, h = np.median(np.array(sizes[g]), axis=0)
            tall = np.median([height(allc[m][0], allc[m][1][1]) for m in mem]) if height else np.inf
            if 6 <= w <= 0.3 * tall and w / max(h, 1) >= flat:
                out.append((tuple(np.median(xy[mem], axis=0)), len(mem), float(w), float(h)))
    return out
