"""Ligne de touche blanche du haut, image par image. lines.json ne donne que le bord de la pelouse, plusieurs mètres
derrière la ligne : insuffisant pour savoir si la balle est sortie. Résultat mis en cache dans DOSSIER/touche.json."""
import json

import cv2
import numpy as np


def find(img, edge):
    """(a, b) de la ligne blanche la plus haute sous le bord de pelouse edge = (a, b), ou None."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255)) > 0
    hat = cv2.morphologyEx(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.MORPH_TOPHAT, np.ones((11, 1), np.uint8)) > 18
    on_grass = np.zeros_like(hat)
    on_grass[8:-8] = hat[8:-8] & grass[:-16] & grass[16:]   # fin trait clair avec de l'herbe au-dessus et au-dessous
    mask = cv2.dilate(on_grass.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
    x = np.arange(0, W, 4)
    d, da = np.arange(4, 160, 2), np.arange(-0.03, 0.031, 0.003)
    y = np.rint(edge[0] * x + edge[1] + d[:, None, None] + da[None, :, None] * (x - W / 2)).astype(int)
    valid = (y >= 0) & (y < H)
    hit = mask[np.clip(y, 0, H - 1), x] & valid
    score = np.where(valid.sum(2) > len(x) / 3, hit.sum(2) / np.maximum(valid.sum(2), 1), 0)
    best = score.max(1)
    if best.max() < 0.35:
        return None
    first = int(np.argmax(best >= max(0.35, 0.6 * best.max())))
    i = first + int(np.argmax(best[first:first + 5]))
    k = int(np.argmax(score[i]))
    return float(edge[0] + da[k]), float(edge[1] + d[i] - da[k] * W / 2)


def touchline(folder, lines, stride):
    cache = folder / "touche.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cap = cv2.VideoCapture(str(folder / "tracking.mp4"))
    out = []
    for edge, _bot, _goal in lines:
        ok, img = cap.read()
        out.append(find(img, edge) if ok and edge is not None else None)
    cache.write_text(json.dumps(out))
    return out
