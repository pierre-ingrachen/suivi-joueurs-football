"""Ligne de but blanche, image par image. lines.json ne donne que le bord de la pelouse derrière le but, un à quatre mètres
derrière la ligne : insuffisant pour voir un corner ou un but. Résultat mis en cache dans DOSSIER/but.json."""
import json

import cv2
import numpy as np


def find(img, goal, top):
    """(a, b, côté intérieur) de la ligne blanche la plus extérieure à l'intérieur du bord goal, ou None.
    top = (a, b) : limite haute du terrain, au-dessus de laquelle il n'y a pas de ligne."""
    H, W = img.shape[:2]
    a0, b0, side = goal
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255)) > 0
    hat = cv2.morphologyEx(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.MORPH_TOPHAT, np.ones((13, 1), np.uint8)) > 18
    on_grass = np.zeros_like(hat)
    on_grass[9:-9] = hat[9:-9] & grass[:-18] & grass[18:]   # trait clair avec de l'herbe au-dessus et au-dessous
    mask = cv2.dilate(on_grass.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
    x = np.arange(0, W, 4)
    ye = a0 * x + b0
    ok = (ye >= 0) & (ye < H)
    if top is not None:
        ok &= ye > top[0] * x + top[1] + 5
    if ok.sum() < 60:
        return None
    x = x[ok]
    c = float(x.mean())
    d, da = np.arange(2, 130, 2), np.arange(-0.16, 0.161, 0.004)
    y = np.rint(a0 * x + b0 + side * d[:, None, None] + da[None, :, None] * (x - c)).astype(int)
    valid = (y >= 0) & (y < H)
    if top is not None:
        valid &= y > top[0] * x + top[1] + 5
    hit = mask[np.clip(y, 0, H - 1), x] & valid
    score = np.where(valid.sum(2) > 60, hit.sum(2) / np.maximum(valid.sum(2), 1), 0)
    best = score.max(1)
    if best.max() < 0.4:
        return None
    first = int(np.argmax(best >= max(0.4, 0.7 * best.max())))
    i = first + int(np.argmax(best[first:first + 6]))
    k = int(np.argmax(score[i]))
    return float(a0 + da[k]), float(b0 + side * d[i] - da[k] * c), side


def goalline(folder, lines, stride):
    cache = folder / "but.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cap = cv2.VideoCapture(str(folder / "tracking.mp4"))
    out = []
    for edge, _bot, goal in lines:
        ok, img = cap.read()
        out.append(find(img, goal, edge) if ok and goal is not None else None)
    cap.release()
    # image sans ligne trouvée : celle de l'image la plus proche (1 s au plus), déplacée comme la caméra
    if (folder / "cam.npy").exists():
        M = [np.vstack([m[:2, :3], [0, 0, 1]]) for m in np.load(folder / "cam.npy")]
        seen = [j for j, r in enumerate(out) if r is not None and j < len(M)]
        for j in range(min(len(out), len(M))):
            near = min(seen, key=lambda k: abs(k - j), default=None)
            if out[j] is None and near is not None and abs(near - j) <= 25 / stride:
                a, b, side = out[near]
                p = np.linalg.inv(M[j]) @ M[near] @ np.array([[0, 1900], [b, 1900 * a + b], [1, 1]])
                a = (p[1, 1] - p[1, 0]) / (p[0, 1] - p[0, 0])
                out[j] = (float(a), float(p[1, 0] - a * p[0, 0]), side)
    cache.write_text(json.dumps(out))
    return out
