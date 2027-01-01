"""Tirs et buts à partir des sorties existantes (aucun nouveau tracking).

Usage : tirs.py DOSSIER [--detail]      (après passes.py et cage.py)
Entrées : positions22.csv, non_assignes.csv, ball_score.csv, ball.csv, cage.json, cam.npy, lines.json, possessions.csv, arrets.csv, passes.csv
Sorties : DOSSIER/tirs.csv (une ligne par tir) et buts.json (instant du but, reprise à l'engagement)

Méthode :
1. tir = ballon qui part vite des pieds d'un attaquant vers la cage (bouche élargie, un tir peut passer à côté), vu sur au moins
   3 images de sa ligne droite. On cherche parmi tous les candidats du ballon : le tir est trop rapide pour le suivi ;
2. écarté si le jeu est arrêté ou si un coéquipier reçoit le ballon (c'était une passe ou un centre) ;
3. but = célébration : dans les secondes qui suivent, des attaquants courent vers le bord du terrain pendant que les défenseurs
   marchent. Le ballon au fond du filet est rarement visible, la célébration l'est toujours sur ce plan large. Une
   célébration sans tir vu donne quand même un but, attribué au dernier attaquant près du ballon ;
4. sinon : « arrete » (ballon au gardien), « contre » (vol coupé par un défenseur), « a_cote » (le reste) ;
5. après un but, rien ne compte jusqu'à l'engagement : chaque équipe dans sa moitié de terrain et ballon remis en jeu.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from cote import OTHER, left_team

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--vitesse", type=float, default=6.0, help="vitesse minimale d'un tir (m/s, apparente)")
ap.add_argument("--large", type=float, default=1.0, help="largeur ajoutée de chaque côté de la cage, en largeurs de cage")
ap.add_argument("--portee", type=float, default=20.0, help="distance maximale à la cage (m, apparente)")
ap.add_argument("--note", type=float, default=2.2, help="part du vol vue x images vues : en dessous, vol non prouvé")
ap.add_argument("--bord", type=float, default=2.0, help="attaquants au bord du terrain pendant une célébration")
ap.add_argument("--course", type=float, default=1.5, help="vitesse des attaquants / vitesse des défenseurs pendant une célébration")
ap.add_argument("--allure", type=float, default=1.2, help="vitesse minimale des attaquants pendant une célébration (m/s)")
ap.add_argument("--engagement", action="store_true", help="cherche aussi un engagement sur tout l'extrait (engagement.json), pour un match traité par morceaux")
ap.add_argument("--detail", action="store_true")
a = ap.parse_args()
D = Path(a.folder)
S = json.loads((D / "meta.json").read_text())["stride"]
DT = S / 25.0
read = lambda f: list(csv.DictReader(open(D / f))) if (D / f).exists() else []
M, CAGE, LINES = np.load(D / "cam.npy"), json.loads((D / "cage.json").read_text()), json.loads((D / "lines.json").read_text())
N = min(len(M), len(CAGE), len(LINES))
SC = [math.sqrt(abs(np.linalg.det(m[:2, :2]))) for m in M]
ref = lambda j, x, y: M[j][:2, :2] @ (x, y) + M[j][:2, 2]
left = left_team(D)

box = defaultdict(dict)       # image -> joueur -> (équipe, x1, y1, x2, y2, sur_terrain)
for r in read("positions22.csv") + read("non_assignes.csv"):
    j = int(r["frame"]) // S
    if j < N:
        t = {"gardien_gauche": "gg", "gardien_droit": "gd"}.get(r["equipe"], r["equipe"])
        box[j][r.get("numero") or "?" + r["id"]] = (t, *(float(r[c]) for c in ("x1", "y1", "x2", "y2")), r["sur_terrain"] == "1")
cand = defaultdict(list)
for r in read("ball_score.csv"):
    if int(r["frame"]) // S < N:
        cand[int(r["frame"]) // S].append((float(r["x"]), float(r["y"]), float(r["score"])))
track = {int(r["frame"]) // S: (float(r["x"]), float(r["y"])) for r in read("ball.csv") if r["etat"] == "detectee"}
poss = [(float(p["debut_s"]), float(p["fin_s"]), p["joueur"], p["equipe"]) for p in read("possessions.csv")]
given = [(float(p["depart_s"]), float(p["arrivee_s"]), p["equipe_de"]) for p in read("passes.csv") if p["resultat"] == "reussie"]
stops = [(float(s["debut_s"]), float(s["reprise_s"]) if s["reprise_s"] else 1e9) for s in read("arrets.csv")]


def attackers(j):
    """équipe qui attaque la cage visible, et numéro du gardien qui la défend."""
    if not CAGE[j] or len(box[j]) < 6:
        return None, None
    g = CAGE[j]
    is_left = (g[0] + g[3]) / 2 < np.mean([(b[1] + b[3]) / 2 for b in box[j].values()])
    return (OTHER[left], "21") if is_left else (left, "22")


def gap(b, x, y):
    return math.hypot(max(b[1] - x, 0, x - b[3]), max(b[2] - y, 0, y - b[4])) / (b[4] - b[2])


def flights():
    out = []
    for j in range(N - 8):
        att, keeper = attackers(j)
        if att is None or not cand[j]:
            continue
        g, h = CAGE[j], float(np.median([b[4] - b[2] for b in box[j].values()]))
        size = h * SC[j]
        A, B = ref(j, g[0], g[1] - g[2] / 2), ref(j, g[3], g[4] - g[5] / 2)
        A, B = A - a.large * (B - A), B + a.large * (B - A)
        for x, y, s in cand[j]:
            near = min(((gap(b, x, y), w) for w, b in box[j].items() if b[0] == att), default=(9, None))
            if s < -3 or near[0] > 0.7:
                continue
            p = ref(j, x, y)
            for k in range(j + 2, min(j + 6, N)):
                for x2, y2, s2 in cand[k]:
                    v = (ref(k, x2, y2) - p) / (k - j)
                    speed = np.linalg.norm(v) / size * 1.8 / DT
                    if s2 < -1 or not a.vitesse < speed < 45:
                        continue
                    E = np.array([v, A - B]).T
                    if abs(np.linalg.det(E)) < 1e-6:
                        continue
                    n, u = np.linalg.solve(E, A - p)
                    if not (0 <= u <= 1 and 0 < n * DT <= 1.4) or n * DT * speed > a.portee:
                        continue
                    seen, total, last = 0, 0, j
                    for m in range(j + 1, min(j + 1 + int(min(n, 14)), N)):
                        q = p + v * (m - j)
                        e = min((np.linalg.norm(ref(m, *c[:2]) - q) / size for c in cand[m] if c[2] > -2), default=9)
                        total += 1
                        if e < 0.3 * (1 + 0.15 * (m - j)):
                            seen, last = seen + 1, m
                    if seen >= 3:
                        out.append(dict(note=seen / max(3, total) * min(seen, 6), j=j, qui=near[1], equipe=att, gardien=keeper, v=speed,
                                        u=u * (1 + 2 * a.large) - a.large, arrivee=j + n, fin=last, p=p, d=v, taille=size))
    out.sort(key=lambda o: -o["note"])
    keep = []
    for o in out:
        if all(abs(o["j"] - k["j"]) * DT > 1 for k in keep):
            keep.append(o)
    return sorted(keep, key=lambda o: o["j"])


def party(j0, att, t0=4.0, t1=9.0):
    """(attaquants au bord, vitesse attaquants, vitesse défenseurs) entre t0 et t1 secondes après j0."""
    V, edge = defaultdict(list), []
    step = round(0.48 / DT)
    for j in range(j0 + round(t0 / DT), min(N - step, j0 + round(t1 / DT)), 3):
        c = 0
        _top, bot, goal = LINES[j]
        for w, q in box[j].items():
            if q[0] not in OTHER:
                continue
            x, y, h = (q[1] + q[3]) / 2, q[4], q[4] - q[2]
            if q[0] == att:
                e = min((bot[0] * x + bot[1] - y) / h if bot else 9, goal[2] * (y - goal[0] * x - goal[1]) / h if goal else 9)
                c += not q[5] or e < 1.5
            if w in box[j + step]:
                r = box[j + step][w]
                V[q[0]].append(np.linalg.norm(ref(j + step, (r[1] + r[3]) / 2, r[4]) - ref(j, x, y)) / (h * SC[j]) * 1.8 / 0.48)
        edge.append(c)
    if len(edge) < 10 or not V[att] or not V[OTHER[att]]:
        return None
    return float(np.median(edge)), float(np.median(V[att])), float(np.median(V[OTHER[att]]))


def is_party(p):
    return p is not None and p[0] >= a.bord and p[1] >= a.allure and p[1] >= a.course * p[2]


F = flights()
fetes = []                    # [début, fin, équipe] : instants suivis d'une célébration
for j in range(0, N, round(0.4 / DT)):
    att, _k = attackers(j)
    if att and is_party(party(j, att)):
        if fetes and j - fetes[-1][1] <= 2 / DT and fetes[-1][2] == att:
            fetes[-1][1] = j
        else:
            fetes.append([j, j, att])
if a.detail:
    print("célébrations", [(round(b * DT, 1), round(e * DT, 1), t) for b, e, t in fetes])
    for o in F:
        p = party(o["j"], o["equipe"])
        print("  vol %.1f par %s v%.0f note %.1f bouche %.2f" % (o["j"] * DT, o["qui"], o["v"], o["note"], o["u"]), p and [round(x, 1) for x in p])


def origin(o):
    """vrai départ du vol : on remonte sa ligne droite tant que le ballon y est vu, puis (équipe, joueur) le plus proche."""
    first, miss = o["j"], 0
    for m in range(o["j"] - 1, max(-1, o["j"] - round(1.2 / DT)), -1):
        q = o["p"] + o["d"] * (m - o["j"])
        e = min((np.linalg.norm(ref(m, *c[:2]) - q) / o["taille"] for c in cand[m] if c[2] > -1), default=9)
        if e < 0.3 * (1 + 0.15 * (o["j"] - m)):
            first, miss = m, 0
        else:
            miss += 1
            if miss > 4:
                break
    q = o["p"] + o["d"] * (first - o["j"])
    x, y = np.linalg.solve(M[first][:2, :2], q - M[first][:2, 2])
    g, w = min(((gap(b, x, y), w) for w, b in box[first].items()), default=(9, None))
    return first, g, w, x, y


def from_corner(j, x, y, reach=2.0):
    """le ballon part-il du poteau de corner (croisement de la ligne de but et d'une ligne de touche) ?"""
    top, bot, goal = LINES[j]
    h = float(np.median([b[4] - b[2] for b in box[j].values()]))
    for line in (top, bot):
        if goal and line and abs(goal[0] - line[0]) > 1e-3:
            cx = (line[1] - goal[1]) / (goal[0] - line[0])
            if math.hypot(cx - x, line[0] * cx + line[1] - y) < reach * h:
                return True
    return False


def elsewhere(o):
    """le suivi voit-il nettement le ballon loin du départ supposé (candidat bien noté, hors de portée du tireur et à plus de 1,3 hauteur) ?"""
    j = o["j"]
    if j not in track:
        return False
    score = max((c[2] for c in cand[j] if math.hypot(c[0] - track[j][0], c[1] - track[j][1]) < 4), default=-9)
    return score > 3 and gap(box[j][o["qui"]], *track[j]) > 0.7 and np.linalg.norm(ref(j, *track[j]) - o["p"]) / o["taille"] > 1.3


def rejected(o):
    """motif pour lequel ce vol n'est pas un tir, ou None."""
    t = o["j"] * DT
    if o["note"] < a.note:
        return "peu vu"
    if elsewhere(o):
        return "ballon vu ailleurs"
    first, g, w, x, y = origin(o)
    if first < o["j"] - 1 and g > 0.7:
        return "vient de plus loin (%.1f s)" % (first * DT)
    if g <= 0.7 and box[first][w][0] == OTHER[o["equipe"]] and first < o["j"] - 1:
        return "joué par un défenseur (%s)" % w
    if any(b - 0.1 <= t < e and team != o["equipe"] for b, e, team in given):
        return "passe adverse"
    if from_corner(first, x, y):
        return "corner"
    if any(b + 0.2 < t < e for b, e in stops):
        return "jeu arrêté"
    if any(b <= t - 0.3 and e >= t + 0.3 and team != o["equipe"] for b, e, _w, team in poss):
        return "ballon à l'adversaire"
    nxt = next((p for p in poss if p[0] > t + 0.2), None)
    if nxt and nxt[3] == o["equipe"] and nxt[2] != o["qui"] and nxt[0] - t < 2.0:
        return "reçu par un coéquipier"
    return None


def outcome(o):
    """arrete / contre / a_cote, d'après la fin du vol."""
    end = o["fin"]
    for j in range(end, min(N, end + round(0.8 / DT))):       # ballon dans les bras ou contre le gardien
        b = box[j].get(o["gardien"])
        if b and any(c[2] > 0 and gap(b, *c[:2]) < 0.25 for c in cand[j]):
            return "arrete"
    if (o["arrivee"] - end) * DT * o["v"] > 3:                # vol interrompu à plus de 3 m de la cage, près d'un défenseur
        q = o["p"] + o["d"] * (end - o["j"])
        for j in range(end, min(N, end + 4)):
            x, y = np.linalg.solve(M[j][:2, :2], q - M[j][:2, 2])
            if any(b[0] == OTHER[o["equipe"]] and gap(b, x, y) < 0.4 for b in box[j].values()):
                return "contre"
    nxt = next((p for p in poss if p[0] > o["j"] * DT + 0.2), None)
    if nxt and nxt[2] == o["gardien"] and nxt[0] - o["j"] * DT < 5 and not any(0 < b - o["j"] * DT < 4 for b, _e in stops):
        return "arrete"
    return "a_cote"


def last_touch(b, e, att):
    """célébration sans tir vu : dernier contact d'un attaquant avec un ballon crédible, le plus près possible de la cage."""
    best = None
    for j in range(b, min(N, e + 1)):
        if not CAGE[j]:
            continue
        g = CAGE[j]
        gx, gy = (g[0] + g[3]) / 2, (g[1] + g[4]) / 2
        for c in cand[j]:
            for w, q in box[j].items():
                if c[2] > -1 and q[0] == att and gap(q, *c[:2]) < 0.3:
                    d = math.hypot(c[0] - gx, c[1] - gy) / (q[4] - q[2])
                    if best is None or d < best[0]:
                        best = (d, j, w)
    return best


def halfway(img):
    """ligne médiane : le plus long trait blanc proche de la verticale, sur la pelouse. Renvoie x = p*y + q, ou None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    white = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, np.ones((1, 15), np.uint8))
    mask = ((white > 35) & (hsv[..., 1] < 130) & (grass > 0)).astype(np.uint8) * 255
    H = img.shape[0]
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, 120, minLineLength=int(H * 0.25), maxLineGap=int(H * 0.05))
    best = max((s for s in (segs.reshape(-1, 4) if segs is not None else []) if abs(s[3] - s[1]) > 2 * abs(s[2] - s[0])),
               key=lambda s: abs(s[3] - s[1]), default=None)
    if best is None:
        return None
    x1, y1, x2, y2 = map(float, best)
    p = (x2 - x1) / (y2 - y1)
    return p, x1 - p * y1


def kickoff(j0, wait=20.0):
    """première image, à partir de `wait` secondes après j0, où chaque équipe est dans sa moitié de terrain pendant 1,5 s : c'est
    l'engagement. Renvoie (équipes placées, première possession qui suit) en secondes."""
    cap, run, step = cv2.VideoCapture(str(D / "tracking.mp4")), 0, round(0.4 / DT)
    for j in range(max(0, j0 + round(wait / DT)), N, step):
        b = [q for q in box[j].values() if q[0] in OTHER and q[5]]
        ok = False
        if min(sum(q[0] == t for q in b) for t in OTHER) >= 8:
            cap.set(cv2.CAP_PROP_POS_FRAMES, j)
            read_ok, img = cap.read()
            line = halfway(img) if read_ok else None
            if line:
                # côté de chaque joueur, avec une hauteur de joueur de tolérance (le tireur et ceux qui attendent sur la ligne)
                off = [((q[1] + q[3]) / 2 - line[0] * q[4] - line[1]) / (q[4] - q[2]) * (-1 if q[0] == left else 1) for q in b]
                ok = sum(o < -1 for o in off) <= 1 and sum(o > 1 for o in off) >= 8
        run = run + 1 if ok else 0
        if run * step * DT >= 1.5:
            t = j * DT
            nxt = next((p for p in poss if p[1] >= t), None)
            return round(t, 2), round(max(t, nxt[0]) if nxt else t, 2)
    return None, None


rows, goals = [], []
for b, e, att in fetes:
    near = [o for o in F if o["equipe"] == att and b - 4 / DT <= o["j"] <= e + 1 / DT and rejected(o) in (None, "peu vu")]
    good = [o for o in near if rejected(o) is None]
    near = good[-1:] or sorted(near, key=lambda o: -o["note"])[:1]
    if near:
        aimed = -0.5 < near[0]["u"] < 1.5      # sinon le ballon vu était la passe décisive : buteur inconnu
        j, who, how = near[0]["j"], near[0]["qui"] if aimed else "", "tir vu" if aimed else "tir non vu"
    else:
        c = last_touch(b, e, att)
        j, who, how = (c[1], c[2], "tir non vu") if c else ((b + e) // 2, "", "tir non vu")
    goals.append(dict(but_s=round(j * DT, 2), equipe=att, reprise_s=kickoff(j)[1]))
    rows.append(dict(t=round(j * DT, 2), joueur=who, equipe=att, resultat="but", vitesse_ms=round(near[0]["v"]) if near else "", preuve=how))
dead = lambda t: any(g["but_s"] - 1 < t < (g["reprise_s"] or 1e9) for g in goals)
last = -9
for o in F:
    t, why = o["j"] * DT, rejected(o)
    if a.detail:
        print("  %.1f par %s : %s" % (t, o["qui"], why or ("après un but" if dead(t) else outcome(o))))
    skip = any(abs(g["but_s"] - t) < 1 for g in goals) if a.engagement else dead(t)      # par morceaux : periode.py confirmera le but
    if why or skip or t - last < 1.5:
        continue
    last = t
    rows.append(dict(t=round(t, 2), joueur=o["qui"], equipe=o["equipe"], resultat=outcome(o), vitesse_ms=round(o["v"]), preuve="tir vu"))
rows.sort(key=lambda r: r["t"])
with open(D / "tirs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["t", "joueur", "equipe", "resultat", "vitesse_ms", "preuve"])
    w.writeheader()
    w.writerows(rows)
(D / "buts.json").write_text(json.dumps(goals))
if a.engagement:
    placed, restart = kickoff(0, 0)
    (D / "engagement.json").write_text(json.dumps(dict(place_s=placed, reprise_s=restart)))
print(D.name, "tirs :", " ; ".join(f"{r['t']} {r['joueur']} {r['resultat']}" for r in rows) or "aucun", "| buts", goals)
