"""Page où l'on clique sur les joueurs pour dire qui est qui. Un seul fichier HTML, à ouvrir dans un navigateur.

Usage : annotation.py SORTIE VIDEO --joueurs joueurs.json --out annotation.html
Méthode 1 : une image au début de la période, puis une à chaque engagement. Méthode 2 : en plus, un contrôle par minute, déjà rempli.
"""
import argparse
import base64
import json
from pathlib import Path

import cv2

from periode import FPS, Periode

ap = argparse.ArgumentParser()
ap.add_argument("sortie")
ap.add_argument("video")
ap.add_argument("--joueurs", default="joueurs.json")
ap.add_argument("--out", required=True)
ap.add_argument("--controle", type=float, default=60, help="secondes entre deux contrôles de la méthode 2")
a = ap.parse_args()
P = Periode(a.sortie)
cap = cv2.VideoCapture(a.video)
S = json.loads((P.chunks[0]["dir"] / "meta.json").read_text())["stride"]
cache = {}


def locate(t):
    """(morceau, frame du morceau) pour un instant de la vidéo."""
    c = next((c for c in P.chunks if c["debut"] <= t < c["fin"]), None)
    if c is None:
        c = min(P.chunks, key=lambda c: min(abs(t - c["debut"]), abs(t - c["fin"])))
        t = min(max(t, c["debut"]), c["fin"] - 0.2)
    if c["nom"] not in cache:
        cache.clear()
        cache[c["nom"]] = P.boxes(c)
    return c, round((t - c["origine"]) * FPS / S) * S, cache[c["nom"]]


def grab(c, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(c["origine"] * FPS) + f)
    ok, img = cap.read()
    return img if ok else None


def jpg(img, q):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()


def point(t, kind, offsets, label):
    images, crops = [], {}
    for o in offsets:
        c, f, B = locate(t + o)
        img = grab(c, f)
        if img is None:
            continue
        box = {n: [round(v) for v in b] for n, b in B.get(f, {}).items() if int(n) <= 20}
        images.append(dict(t=c["origine"] + f / FPS, src=jpg(img, 82), box=box))
    # vignettes agrandies de chaque joueur dans les secondes qui suivent, quand aucun autre ne le cache
    for o in (0, 2.5, 5, 7.5):
        c, f, B = locate(t + o)
        img, now = grab(c, f), B.get(f, {})
        for n, b in now.items() if img is not None else ():
            clear = all(m == n or min(b[2], q[2]) - max(b[0], q[0]) < 0 or min(b[3], q[3]) - max(b[1], q[1]) < 0 for m, q in now.items())
            if int(n) <= 20 and clear:
                w, h = b[2] - b[0], b[3] - b[1]
                x0, y0 = max(0, int(b[0] - 0.35 * w)), max(0, int(b[1] - 0.12 * h))
                z = img[y0:int(b[3] + 0.08 * h), x0:int(b[2] + 0.35 * w)]
                if z.size:
                    crops.setdefault(n, []).append(jpg(cv2.resize(z, None, fx=170 / z.shape[0], fy=170 / z.shape[0], interpolation=cv2.INTER_CUBIC), 85))
    return dict(t=t, type=kind, titre=label, images=images, vignettes=crops)


clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
pts = [point(P.param["debut"] + 0.5, "depart", (0, 3, 6, 10), "Début de la période")]
for g in P.goals:
    if g["place"] < P.param["fin"]:
        note = " (engagement non reconnu : image prise 75 s après le but)" if g["estime"] else ""
        pts.append(point(g["place"], "engagement", (0, 3, -3, 8), f"Engagement après le but de {clock(g['t'])}{note}"))
for t in P.other_kicks:
    if t - P.param["debut"] > 40:
        pts.append(point(t, "engagement", (0, 3, -3, 8), "Joueurs replacés comme pour un engagement, sans but reconnu"))
doubts, starts = P.doubts(), [p["t"] for p in pts]
t = P.param["debut"] + a.controle
while t < P.param["fin"] - 5:
    if min(abs(t - s) for s in starts) > 20 and not any(g["t"] < t < g["reprise"] for g in P.goals):
        pts.append(point(t, "controle", (0, 4), "Contrôle"))
    t += a.controle
pts.sort(key=lambda p: p["t"])
for i, p in enumerate(pts):
    p["titre"] = f"{clock(p['t'])} - {p['titre']}"
    since = pts[i - 1]["t"] if i else -1
    p["douteux"] = sorted({n for d, who in doubts if since < d <= p["t"] for n in who}, key=int) if p["type"] == "controle" else []
data = dict(cle=f"{Path(a.sortie).name}_{P.param['debut']}_{P.param['fin']}", points=pts, joueurs=json.load(open(a.joueurs)),
            buts=[clock(g["t"]) for g in P.goals])
page = (Path(__file__).parent / "annotation_modele.html").read_text(encoding="utf-8")
Path(a.out).write_text(page.replace("/*DONNEES*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
print(f"{a.out} : {sum(p['type'] != 'controle' for p in pts)} coup(s) d'envoi à remplir, {sum(p['type'] == 'controle' for p in pts)} contrôle(s), {Path(a.out).stat().st_size / 1e6:.0f} Mo")
