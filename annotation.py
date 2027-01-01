"""Page où l'on clique sur les joueurs pour dire qui est qui. Un seul fichier HTML, à ouvrir dans un navigateur.

Usage : annotation.py SORTIE VIDEO --joueurs joueurs.json --out annotation.html
Méthode 1 : une image au début de la période, puis une à chaque engagement. Méthode 2 : en plus, un extrait vidéo à
chaque moment où deux coéquipiers ont pu être confondus, et un contrôle par minute sinon ; les noms sont déjà remplis.
"""
import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

import cv2

from periode import FPS, Periode

ap = argparse.ArgumentParser()
ap.add_argument("sortie")
ap.add_argument("video")
ap.add_argument("--joueurs", default="joueurs.json")
ap.add_argument("--out", required=True)
ap.add_argument("--controle", type=float, default=60, help="secondes entre deux contrôles de la méthode 2")
ap.add_argument("--reprendre", help="annotations déjà exportées : leurs coups d'envoi sont remplis d'avance")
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


def clip(t0, t1, who=None, width=960):
    """extrait vidéo muet, recadré sur les joueurs en question, avec la position de chaque boîte à chaque image."""
    t0, t1 = max(t0, P.chunks[0]["debut"]), min(t1, P.chunks[-1]["fin"] - 0.1)
    frames = []
    t = t0
    while t < t1:
        c, f, B = locate(t)
        frames.append((int(c["origine"] * FPS) + f, {n: b for n, b in B.get(f, {}).items() if int(n) <= 20}))
        t += S / FPS
    X0, Y0, X1, Y1 = 0, 0, 1920, 1080
    zone = [b for _f, B in frames for n, b in B.items() if who and n in who]
    if zone:
        x0, y0, x1, y1 = min(b[0] for b in zone) - 60, min(b[1] for b in zone) - 60, max(b[2] for b in zone) + 60, max(b[3] for b in zone) + 50
        w = min(1920, max(x1 - x0, (y1 - y0) * 16 / 9, 560))
        h = w * 9 / 16
        X0 = min(max((x0 + x1 - w) / 2, 0), 1920 - w)
        Y0 = min(max((y0 + y1 - h) / 2, 0), 1080 - h)
        X1, Y1 = X0 + w, Y0 + h
    height = width * 9 // 16
    with tempfile.TemporaryDirectory() as tmp:
        out = f"{tmp}/c.mp4"
        pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS / S), "-i", "-",
                                 "-c:v", "libx264", "-preset", "fast", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        at = None
        for f, _B in frames:
            if at is None or not 0 <= f - at < 50:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                at = f
            while at < f:
                cap.grab()
                at += 1
            ok, img = cap.read()
            at += 1
            if not ok:
                break
            pipe.stdin.write(cv2.resize(img[int(Y0):int(Y1), int(X0):int(X1)], (width, height), interpolation=cv2.INTER_AREA).tobytes())
        pipe.stdin.close()
        pipe.wait()
        src = "data:video/mp4;base64," + base64.b64encode(Path(out).read_bytes()).decode()
    k, j = 1000 / (X1 - X0), 1000 / (Y1 - Y0)       # boîtes en millièmes de l'image recadrée
    boxes = [{n: [round((b[0] - X0) * k), round((b[1] - Y0) * j), round((b[2] - X0) * k), round((b[3] - Y0) * j)] for n, b in B.items()
              if b[2] > X0 and b[0] < X1 and b[3] > Y0 and b[1] < Y1} for _f, B in frames]
    return dict(src=src, ips=FPS / S, box=boxes, debut=t0)


clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
pts = [point(P.param["debut"] + 0.5, "depart", (0, 3, 6, 10), "Début de la période")]
for g in P.goals:
    if g["place"] < P.param["fin"]:
        pts.append(point(g["place"], "engagement", (0, 3, -3, 8), f"Engagement après le but de {clock(g['t'])}"))
for g in P.a_confirmer:         # jamais décidé seul : question à l'utilisateur, et l'engagement seulement s'il répond oui
    pts.append(dict(t=g["t"], type="but", titre="Est-ce un but ?", images=[], vignettes={}, video=clip(g["t"] - 5, g["t"] + 12), equipe=g["equipe"]))
    if g["place"] < P.param["fin"]:
        pts.append(dict(point(g["place"], "engagement", (0, 3, -3, 8, 15), f"Engagement après le but de {clock(g['t'])} (image prise 75 s après)"), si=g["t"]))
for t in P.other_kicks:
    if t - P.param["debut"] > 40:
        pts.append(point(t, "controle", (0, 3, -3, 8), "Joueurs replacés comme pour un engagement, sans but reconnu"))
for a0, b0, who in P.doubts():
    # l'extrait montre les joueurs avant, pendant et après ; les noms corrigés valent depuis le premier échange possible
    p = point(b0 + 1.5, "doute", (), f"Qui est qui après ce passage ? (numéros {', '.join(who)})")
    p.update(video=clip(a0 - 3, b0 + 2.5, who), douteux=who, depuis=a0, titre="Les noms suivent-ils les bons joueurs ?")
    pts.append(p)
busy = [p["t"] for p in pts]
t = P.param["debut"] + a.controle
while t < P.param["fin"] - 5:
    if min(abs(t - s) for s in busy) > 15 and not P.stopped(t):
        pts.append(point(t, "controle", (0, 4), "Contrôle"))
    t += a.controle
pts.sort(key=lambda p: p["t"])
for i, p in enumerate(pts):
    p["titre"] = f"{clock(p['t'])} - {p['titre']}"
    p.setdefault("douteux", [])
ready = {}
if a.reprendre:
    for q in json.load(open(a.reprendre))["points"]:
        for p in pts:
            if p["type"] in ("depart", "engagement") and abs(p["t"] - q["t"]) < 1:
                ready[f"{p['type']}{p['t']:.2f}"] = q["noms"]
data = dict(depart=ready, cle=f"{Path(a.sortie).name}_{P.param['debut']}_{P.param['fin']}", points=pts, joueurs=json.load(open(a.joueurs)),
            buts=[clock(g["t"]) for g in P.goals])
page = (Path(__file__).parent / "annotation_modele.html").read_text(encoding="utf-8")
Path(a.out).write_text(page.replace("/*DONNEES*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
kinds = [p["type"] for p in pts]
print(f"{a.out} : {kinds.count('depart') + kinds.count('engagement')} coup(s) d'envoi, {kinds.count('but')} but(s) à confirmer, "
      f"{kinds.count('doute')} doute(s) en vidéo, {kinds.count('controle')} contrôle(s), {Path(a.out).stat().st_size / 1e6:.0f} Mo")
