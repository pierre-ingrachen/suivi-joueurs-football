"""Changements de possession et actions défensives, à partir des sorties de passes.py (aucun nouveau tracking).

Usage : defense.py DOSSIER [--video] [--detail]      (après passes.py)
Entrées : DOSSIER/possessions.csv, arrets.csv, ball.csv, positions22.csv, cam.npy (+ passes_tracking.mp4 avec --video)
Sorties : DOSSIER/defense.csv (une ligne par changement d'équipe), defense_joueurs.csv (totaux), possession_equipes.csv
(périodes de possession) et defense_tracking.mp4

Méthode :
1. les touches successives d'une même équipe forment une séquence ; une séquence de moins de --controle secondes est une simple
   déviation (contre, tête, ballon frôlé) : l'autre équipe n'a pas perdu le ballon, rien n'est noté ;
   Une plage où le ballon est vu moins de --vu du temps pendant 3 s (caméra ailleurs, ballon posé ou caché) est « aveugle » : ce
   que dit le suivi n'y vaut rien. Une séquence surtout aveugle est ignorée, et un changement d'équipe séparé par une seconde
   aveugle ou plus est noté « incertain », sans action défensive. De même si, dans les 2 s qui suivent, le ballon reste plus
   souvent près d'un adversaire que nettement au gagnant, si le ballon passe devant le gardien sans être dévié (--droit), ou s'il
   est vu loin du gagnant (--loin) ; un ballon « tenu » 2 s à hauteur de buste n'est pas joué, et un changement d'équipe dans les
   --mains secondes suivantes est un arrêt de jeu ;
2. un changement d'équipe entre deux séquences contrôlées est un gain, sauf si le ballon est sorti entre les deux : c'est alors un
   changement par arrêt de jeu, sans action défensive. Une remise en touche aussitôt perdue reste un gain pour l'adversaire ;
3. chaque gain est classé :
   - gardien : le gardien prend le ballon (ou le ballon disparaît dans ses bras) ;
   - tacle : le perdant avait le ballon et l'adversaire le lui prend au contact, sans que le ballon ait voyagé librement ;
   - interception : tous les autres cas (passe coupée, passe ratée, ballon qui traîne).
Les distances sont en hauteurs de joueur (~1,8 m).
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cote import left_team

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--video", action="store_true")
ap.add_argument("--garder", action="store_true", help="n'efface rien après un but supposé : periode.py décide, une fois l'engagement vu")
ap.add_argument("--detail", action="store_true", help="affiche les séquences et les gains écartés")
ap.add_argument("--controle", type=float, default=0.8, help="durée min (s) d'une séquence pour que l'équipe ait vraiment le ballon")
ap.add_argument("--tenu", type=float, default=0.3, help="durée min (s) pendant laquelle le perdant avait le ballon, pour un tacle")
ap.add_argument("--contact", type=float, default=1.5, help="trajet max du ballon (hauteurs) entre le perdant et le tacleur")
ap.add_argument("--file", type=float, default=8, help="trajet max (hauteurs) du ballon arraché vers un coéquipier du tacleur")
ap.add_argument("--mains", type=float, default=10, help="durée (s) pendant laquelle un ballon tenu dans les mains laisse penser que le jeu est arrêté")
ap.add_argument("--apres", type=float, default=2, help="durée (s) après le gain pendant laquelle le ballon doit encore être vu")
ap.add_argument("--droit", type=float, default=45, help="angle (degrés) sous lequel un ballon qui passe le gardien est dit non dévié")
ap.add_argument("--loin", type=float, default=2, help="distance (hauteurs) à laquelle le ballon n'est plus au joueur")
ap.add_argument("--vif", type=float, default=1.05, help="vitesse médiane (m/s) des joueurs autour du gain sous laquelle le jeu est arrêté")
ap.add_argument("--installe", type=float, default=3, help="durée (s) de contrôle à plusieurs joueurs qui rend un changement d'équipe certain")
ap.add_argument("--aveugle", type=float, default=1.0, help="durée (s) sans voir le ballon autour du gain au-delà de laquelle il est incertain")
ap.add_argument("--prudence", default="", help="de = plus prudent, moins d'actions trouvées : changement incertain si le ballon reste disputé (d) ou si le changement précédent l'était (e)")
ap.add_argument("--bras", type=float, default=0.15, help="distance (hauteurs) entre le vol prolongé et le gardien pour dire qu'il a capté le ballon")
ap.add_argument("--vu", type=float, default=0.3, help="part minimale d'images où le ballon est vu, sur 3 s, pour croire le suivi")
a = ap.parse_args()
D = Path(a.folder)
S = json.loads((D / "meta.json").read_text())["stride"]
FPS = 25.0
DT = S / FPS
TEAMS = ("equipe_1", "equipe_2")
KEEPERS = ("21", "22")

read = lambda name: list(csv.DictReader(open(D / name)))
ball = read("ball.csv")
n = len(ball)
seen = [r["etat"] == "detectee" for r in ball]
xy = [(float(r["x"]), float(r["y"])) if r["x"] else None for r in ball]
boxes = [{} for _ in range(n)]
team_at = [{} for _ in range(n)]
for r in read("positions22.csv"):
    j = int(r["frame"]) // S
    if j < n:
        boxes[j][r["numero"]] = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
        team_at[j][r["numero"]] = r["equipe"]
P = [{"s": round(float(r["debut_s"]) / DT), "e": round(float(r["fin_s"]) / DT), "who": r["joueur"], "team": r["equipe"], "stop": r["arret"] == "1",
      "travel": float(r["trajet_suivant_h"] or 0), "free": int(r["libre_suivant"] or 0)} for r in read("possessions.csv")]
stops = [{"s": round(float(r["debut_s"]) / DT), "e": round(float(r["reprise_s"]) / DT) if r["reprise_s"] else n, "team": r["equipe_remise"],
          "line": r["ligne"]} for r in read("arrets.csv")]
team_of = {p["who"]: p["team"] for p in P}
sec = lambda j: round(j * DT, 2)


def gap(j, box):
    """distance balle-boîte en hauteurs de joueur."""
    x, y = xy[j]
    x1, y1, x2, y2 = box
    return math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2)) / (y2 - y1)


# plages aveugles : ballon trop rarement vu sur 3 s
K = np.ones(round(3 / DT))
dense = np.convolve(np.array(seen, float), K, "same") / np.convolve(np.ones(n), K, "same")
blind = np.r_[0, np.cumsum(dense < a.vu)]
hidden = lambda i, k: DT * float(blind[min(k, n - 1) + 1] - blind[max(i, 0)]) if k >= i else 0.0     # secondes aveugles de i à k

# 1. séquences : touches successives d'une même équipe sans arrêt de jeu
between = lambda i, k: next((q for q in stops if q["s"] <= k and q["e"] > i), None)
# possession coupée par un arrêt : elle finit quand le ballon sort ; commencée pendant l'arrêt et finie après la reprise, c'est
# le tireur (six mètres, corner, coup franc) : elle commence à la reprise
live = []
hands = []      # fin de chaque possession « dans les mains » : jeu arrêté sans ballon sorti (faute, coup franc)


def in_hands(p):
    """ballon gardé plus de 2 s au-dessus de la taille : il est dans les mains (jeu arrêté) ou c'est une main prise pour lui."""
    v = [(boxes[j][p["who"]], xy[j][1]) for j in range(p["s"], min(p["e"] + 1, n)) if seen[j] and p["who"] in boxes[j]]
    high = sum(y < (b[1] + b[3]) / 2 for b, y in v)
    return p["who"] not in KEEPERS and (p["e"] - p["s"]) * DT > 2 and len(v) >= 5 and high >= 0.8 * len(v)


for p in P:
    if in_hands(p):
        hands.append(p["e"])
        if a.detail:
            print(f"   en mains  {sec(p['s']):6.2f}-{sec(p['e']):6.2f}  {p['team']} {p['who']}")
        continue
    x = next((q for q in stops if q["s"] <= p["e"] and q["e"] > p["s"]), None)
    if x and p["s"] < x["s"]:
        p.update(e=x["s"], free=0)
    elif x and p["e"] >= x["e"]:
        p["s"] = x["e"]
    elif x or p["stop"]:
        continue
    live.append(p)
# celui qui a le ballon dans la demi-seconde de la reprise est le lanceur : personne n'a le temps de couper sa remise
for x in stops:
    p = next((p for p in live if 0 <= p["s"] - x["e"] <= round(0.5 / DT)), None)
    if x["team"] and p:
        x["team"] = p["team"]
    # mieux encore : le ballon est vu quitter les mains de quelqu'un, c'est lui le lanceur
    elif x["team"]:
        for j in range(max(0, x["e"] - 4), min(n, x["e"] + 3)):
            c = min(((gap(j, b), w) for w, b in boxes[j].items() if w not in KEEPERS), default=(9, "")) if seen[j] else (9, "")
            if c[0] < 1:
                x["team"] = team_at[j][c[1]]
                break
seqs = []
for p in live:
    q = seqs[-1] if seqs else None
    if q and q["team"] == p["team"] and not between(q["e"], p["s"]):
        q["poss"].append(p)
        q["e"] = p["e"]
    else:
        seqs.append({"team": p["team"], "s": p["s"], "e": p["e"], "poss": [p]})
# une déviation est retirée, et les deux séquences qu'elle coupait n'en font qu'une
held = []
def control(q):
    """temps (s) pendant lequel l'équipe a vraiment le ballon : aux pieds d'un joueur, ou en passe où il est vu libre."""
    c = q["poss"]
    return DT * (sum(p["e"] - p["s"] for p in c) + sum(v["s"] - u["e"] for u, v in zip(c, c[1:]) if u["free"] >= 2))


for q in seqs:
    # un ballon tenu par le gardien n'est pas vu non plus, mais il est bien à lui
    unseen = hidden(q["s"], q["e"]) > 0.5 * DT * (q["e"] - q["s"] + 1) and not any(p["who"] in KEEPERS for p in q["poss"])
    if unseen and control(q) >= a.controle:
        if a.detail:
            print(f"   aveugle   {sec(q['s']):6.2f}-{sec(q['e']):6.2f}  {q['team']} {'>'.join(p['who'] for p in q['poss'])}")
        continue
    q["ok"] = control(q) >= a.controle
    if not q["ok"]:
        if a.detail:
            print(f"   déviation {sec(q['s']):6.2f}-{sec(q['e']):6.2f}  {q['team']} {'>'.join(p['who'] for p in q['poss'])}")
        continue
    if held and held[-1]["team"] == q["team"] and not between(held[-1]["e"], q["s"]):
        held[-1]["poss"] += q["poss"]
        held[-1]["e"] = q["e"]
    else:
        held.append(q)
if a.detail:
    for q in held:
        print(f"   séquence  {sec(q['s']):6.2f}-{sec(q['e']):6.2f}  {q['team']} {'>'.join(p['who'] for p in q['poss'])}")


def caught(i, k, team):
    """gardien de team dans les bras duquel le ballon disparaît entre les images i et k : le dernier vol vu est prolongé d'une
    demi-seconde au plus et doit passer sur sa boîte ; ensuite le ballon n'est plus vu continuer sa course."""
    for j in range(i + 2, min(k + 1, n - 2)):
        if not seen[j] or any(seen[j + 1:j + 5]):
            continue                                   # on cherche la dernière image vue avant une disparition
        u = [m for m in range(max(i, j - 4), j) if seen[m]]
        if len(u) < 2:
            continue
        v = ((xy[j][0] - xy[u[0]][0]) / (j - u[0]), (xy[j][1] - xy[u[0]][1]) / (j - u[0]))
        for m in range(j, min(j + 7, n)):
            p = (xy[j][0] + v[0] * (m - j), xy[j][1] + v[1] * (m - j))
            for w in KEEPERS:
                b = boxes[m].get(w)
                if b and team_of.get(w, side.get(w)) == team:
                    h = b[3] - b[1] if b[3] - b[1] > b[2] - b[0] else b[2] - b[0]     # gardien couché : boîte plus large que haute
                    if math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3])) / h < a.bras:
                        return w, m
    return None


# équipe de chaque gardien : celle dont les joueurs sont en moyenne de son côté
xs = defaultdict(list)
for r in read("positions22.csv"):
    if r["equipe"] in TEAMS:
        xs[r["equipe"]].append(float(r["x_ref"]))
left = left_team(D)
side = {"21": left, "22": TEAMS[1 - TEAMS.index(left)]}


# le perdant masqué par son adversaire n'a plus de boîte, mais il est toujours là : trous de moins de 3 s comblés par interpolation
# dans le repère compensé du mouvement de caméra (sert seulement à juger si le ballon est disputé)
M = np.load(D / "cam.npy")
to_ref = lambda j, x, y: M[j][:2, :2] @ (x, y) + M[j][:2, 2]
to_img = lambda j, q: np.linalg.solve(M[j][:2, :2], q - M[j][:2, 2])
ghost = [dict(b) for b in boxes]
last = {}
for j in range(n):
    for w, b in boxes[j].items():
        i = last.get(w)
        if i is not None and 1 < j - i <= round(3 / DT):
            c = boxes[i][w]
            p, q = to_ref(i, (c[0] + c[2]) / 2, c[3]), to_ref(j, (b[0] + b[2]) / 2, b[3])
            for m in range(i + 1, j):
                t = (m - i) / (j - i)
                x, y = to_img(m, (1 - t) * p + t * q)
                bw, bh = (1 - t) * (c[2] - c[0]) + t * (b[2] - b[0]), (1 - t) * (c[3] - c[1]) + t * (b[3] - b[1])
                ghost[m][w] = (x - bw / 2, y - bh, x + bw / 2, y)
                team_at[m][w] = team_at[i][w]
        last[w] = j


def pace(k):
    """vitesse médiane (m/s) des joueurs de champ sur 2 s autour de l'image k : au pas, le jeu est arrêté (faute, coup franc,
    remplacement, ballon rendu). Une hauteur de joueur vaut 1,8 m ; vitesses mesurées sur 0,8 s."""
    d = round(0.4 / DT)
    v = []
    for j in range(max(d, k - round(1 / DT)), min(n - d, k + round(1 / DT) + 1)):
        for w, b in boxes[j].items():
            u, z = boxes[j - d].get(w), boxes[j + d].get(w)
            if u and z and w not in KEEPERS:
                p, q = (to_ref(i, (c[0] + c[2]) / 2, c[3]) for i, c in ((j - d, u), (j + d, z)))
                h = (b[3] - b[1]) * math.sqrt(abs(float(np.linalg.det(M[j][:2, :2]))))
                v.append(float(np.linalg.norm(q - p)) / h * 1.8 / (2 * d * DT))
    return float(np.median(v)) if len(v) >= 20 else 9.0


def parried(i, k, team):
    """gardien de team qui repousse le ballon entre les images i et k : le ballon arrive vite sur lui, puis perd l'essentiel de sa
    vitesse dans cette direction ; il est vu avant et après."""
    for j in range(i + 1, min(k + 1, n - 1)):
        if xy[j] is None:
            continue
        for w in KEEPERS:
            b = boxes[j].get(w)
            if not b or team_of.get(w, side.get(w)) != team or gap(j, b) > 0.8:
                continue
            u = [m for m in range(max(0, i - 3, j - 8), j + 1) if seen[m]]
            v = [m for m in range(j, min(j + 7, n)) if seen[m]]
            if len(u) < 2 or len(v) < 2:
                continue
            h = max(b[3] - b[1], b[2] - b[0]) * math.sqrt(abs(float(np.linalg.det(M[j][:2, :2]))))
            p, q = ((to_ref(c[-1], *xy[c[-1]]) - to_ref(c[0], *xy[c[0]])) / (c[-1] - c[0]) / h for c in (u, v))
            if np.linalg.norm(p) > 0.3 and float(p @ q) < 0.3 * float(p @ p):
                return w, j
    return None


def disputed(k, team, loser):
    """le ballon est-il resté au moins aussi près des adversaires que de l'équipe team pendant les 2 s qui suivent l'image k ?"""
    ours = theirs = 0
    for j in range(k, min(k + round(2 / DT), n)):
        if xy[j] is None:
            continue
        d = {t: min((gap(j, b) for w, b in {**boxes[j], **{w: b for w, b in ghost[j].items() if w == loser}}.items() if w not in KEEPERS and team_at[j].get(w) == t), default=9.0) for t in TEAMS}
        o = d[TEAMS[1 - TEAMS.index(team)]]
        ours += d[team] < 0.5 and o > d[team] + 0.3
        theirs += o < d[team] and o < 0.5
    return theirs >= ours


def passes_by(k, w):
    """le ballon passe-t-il devant le gardien w à l'image k sans être touché ? vu avant et après, même direction, et déjà à plus de
    2 hauteurs de lui moins d'une seconde plus tard."""
    near = [j for j in range(max(0, k - 3), min(n, k + 4)) if seen[j] and w in boxes[j]]
    if not near:
        return False
    m = min(near, key=lambda j: gap(j, boxes[j][w]))
    pts = {j: to_ref(j, *xy[j]) for j in range(max(0, m - 6), min(n, m + round(1 / DT) + 1)) if seen[j]}
    before, after = [j for j in pts if j < m], [j for j in pts if j > m and w in boxes[j] and gap(j, boxes[j][w]) > 2]
    if not before or not after or m not in pts:
        return False
    u, v = pts[m] - pts[before[0]], pts[after[0]] - pts[m]
    c = float(u @ v) / (float(np.linalg.norm(u) * np.linalg.norm(v)) or 1)
    return c > math.cos(math.radians(a.droit))


def elsewhere(p):
    """possession contredite par l'image : le ballon est vu au moins deux fois à plus de --loin hauteurs du joueur pendant qu'il est
    censé l'avoir (gardien qui repousse un tir, par exemple)."""
    return sum(seen[j] and p["who"] in boxes[j] and gap(j, boxes[j][p["who"]]) > a.loin for j in range(p["s"], min(p["e"] + 1, n))) >= 2


def at_contact(p, q):
    """adversaire au contact du ballon et du perdant au moment de la perte -> (distance, joueur, image) ou None."""
    i = p["e"]
    # ballon arraché qui file vers un coéquipier du tacleur : adversaire au contact de la balle et du perdant au moment de la perte
    best = None
    for j in range(max(0, i - 2), min(n, i + 4)):
        b = ghost[j].get(p["who"])       # le perdant est souvent masqué par le tacleur
        if xy[j] is None or b is None:
            continue
        for w, c in ghost[j].items():
            if team_at[j].get(w) == q["team"] and w not in KEEPERS and abs(c[3] - b[3]) <= 0.8 * (b[3] - b[1]) and gap(j, c) <= 0.15 and gap(j, c) < gap(j, b):
                if best is None or gap(j, c) < best[0]:
                    best = (gap(j, c), w, j)
    return best


def classify(p, q):
    """p : dernière possession du perdant, q : première du gagnant -> (type, joueur, image)."""
    c = caught(p["e"], q["s"], q["team"]) or parried(p["e"], q["s"], q["team"])
    if q["who"] in KEEPERS and not c:
        # ballon perdu de vue avant d'arriver à lui (tir à côté, puis un autre ballon dans les mains) : rien ne le prouve
        far = (q["s"] - p["e"]) * DT > 1.5 and sum(seen[max(p["e"], q["s"] - round(1.5 / DT)):q["s"]]) < 3
        return ("incertain", "", q["s"]) if far else ("gardien", q["who"], q["s"])
    if c:
        return "gardien", c[0], c[1]
    i, k = p["e"], q["s"]
    if (p["e"] - p["s"]) * DT < a.tenu:
        # le perdant n'avait pas encore le ballon : passe coupée ou mal reçue, par l'adversaire au contact s'il y en a un
        best = at_contact(p, q) if p["travel"] > a.contact else None
        return ("interception", best[1], best[2]) if best and p["travel"] <= a.file else ("interception", q["who"], k)
    if p["travel"] <= a.contact and (k - i) * DT <= 1.0:
        # deux joueurs collés se cachent : le contact est cherché sur les images voisines où les deux boîtes existent
        for j in sorted(range(max(0, i - 3), min(k + 4, n)), key=lambda j: abs(j - i)):
            b, c = boxes[j].get(p["who"]), boxes[j].get(q["who"])
            if not (b and c):
                continue
            h = b[3] - b[1]
            dx, dy = max(b[0] - c[2], c[0] - b[2], 0) / h, abs(b[3] - c[3]) / h
            if dx <= 1.2 and dy <= 0.6:
                return "tacle", q["who"], k
            break
        return "interception", q["who"], k
    best = at_contact(p, q)
    if best and p["travel"] <= a.file:
        return "tacle", best[1], best[2]
    return "interception", q["who"], k


def corner(q):
    """ballon repoussé derrière sa propre ligne de but : l'adversaire le garde (corner), ce n'est pas une récupération."""
    x = next((x for x in stops if x["line"] == "but" and 0 <= x["s"] - q["e"] <= round(2.5 / DT)), None)
    if not x or (q["e"] - q["s"]) * DT > 2.5 or any(p["who"] in KEEPERS for p in q["poss"]):
        return False
    j = min(x["s"], n - 1)
    d = {w: gap(j, boxes[j][w]) for w in KEEPERS if w in boxes[j]} if xy[j] else {}
    return bool(d) and team_of.get(min(d, key=d.get), side.get(min(d, key=d.get))) == q["team"]


# 2. gains et changements par arrêt de jeu
events = []
prev, doubt = None, False
for q in held:
    first = q["poss"][0]
    # ballon qui frôle un défenseur et finit chez son gardien : c'est le gardien qui le prend
    if len(q["poss"]) > 1 and q["poss"][1]["who"] in KEEPERS and (first["e"] - first["s"]) * DT < a.tenu and (q["poss"][1]["s"] - first["e"]) * DT < 2:
        first = q["poss"][1]
    if prev and prev["team"] != q["team"] and corner(q):
        if a.detail:
            print(f"   corner    {sec(q['s']):6.2f}-{sec(q['e']):6.2f}  {q['team']}")
        continue
    stop = between(prev["e"], q["s"]) if prev else next((x for x in stops if x["s"] <= q["s"]), None)
    if stop:
        doubt = False        # la reprise dit à qui est le ballon
    if stop and stop["team"] and stop["team"] != q["team"]:
        events.append({"k": first["s"], "type": "gardien" if first["who"] in KEEPERS else "interception", "joueur": first["who"], "equipe": q["team"],
                       "perdu_par": "?", "equipe_perdue": stop["team"], "note": "remise en touche perdue"})
    elif prev and prev["team"] != q["team"]:
        last = prev["poss"][-1]
        if stop:
            events.append({"k": stop["e"], "type": "arret", "joueur": "", "equipe": q["team"], "perdu_par": last["who"], "equipe_perdue": prev["team"],
                           "note": "ballon sorti (" + stop["line"] + ")"})
        elif any(0 <= q["s"] - h <= a.mains / DT for h in hands):
            doubt = False
            events.append({"k": q["s"], "type": "arret", "joueur": "", "equipe": q["team"], "perdu_par": last["who"], "equipe_perdue": prev["team"],
                           "note": "jeu arrêté (ballon dans les mains)"})
        else:
            kind, who, k = classify(last, first)
            if (kind == "gardien" and passes_by(k, who)) or elsewhere(first):
                kind, who, k = "incertain", "", k
            # équipe installée ensuite (plusieurs joueurs, plusieurs secondes) : le changement est sûr même si l'instant n'est pas vu
            solid = len({c["who"] for c in q["poss"]}) >= 2 and control(q) >= a.installe and hidden(q["s"], q["e"]) < 1.0
            if kind not in ("gardien", "incertain") and not solid and ((hidden(prev["e"], q["s"] + round(a.apres / DT)) >= a.aveugle and not (kind == "tacle" and k <= prev["e"] + 4)) or ("d" in a.prudence and disputed(q["s"], q["team"], last["who"])) or ("e" in a.prudence and doubt)):
                kind, who, k = "incertain", "", q["s"]
            # perte non prouvée : si le ballon « revient » ensuite à la même équipe, la reprise ne l'est pas non plus
            doubt = kind == "incertain" and not doubt
            if kind != "gardien" and pace(k) < a.vif:
                events.append({"k": q["s"], "type": "arret", "joueur": "", "equipe": q["team"], "perdu_par": last["who"], "equipe_perdue": prev["team"],
                               "note": "jeu arrêté (joueurs au pas)"})
                doubt, prev = False, q
                continue
            events.append({"k": k, "type": kind, "joueur": who, "equipe": q["team"], "perdu_par": last["who"], "equipe_perdue": prev["team"], "note": ""})
    prev = q
goals = json.loads((D / "buts.json").read_text()) if (D / "buts.json").exists() and not a.garder else []
if goals:      # rien ne compte entre un but et l'engagement
    events = [e for e in events if not any(g["but_s"] < sec(e["k"]) < (g["reprise_s"] or 1e9) for g in goals)]
for e in events:
    e["seconde"] = sec(e["k"])
    for c in ("joueur", "perdu_par"):
        e[c] = "?" if e[c].startswith("?") else e[c]

cols = ["seconde", "type", "joueur", "equipe", "perdu_par", "equipe_perdue", "note"]
with open(D / "defense.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(events)
with open(D / "possession_equipes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["debut_s", "fin_s", "equipe"])
    w.writerows([sec(q["s"]), sec(q["e"]), q["team"]] for q in held)
total = defaultdict(Counter)
for e in events:
    if e["type"] not in ("arret", "incertain"):
        total[(e["equipe"], e["joueur"])][e["type"]] += 1
with open(D / "defense_joueurs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["equipe", "numero", "tacles", "interceptions", "gardien"])
    for key in sorted(total, key=lambda k: (k[0], int(k[1]) if k[1].isdigit() else 99)):
        w.writerow([*key, *(total[key][c] for c in ("tacle", "interception", "gardien"))])
for e in events:
    print(f"{e['seconde']:6.2f} s  {e['type']:<12} {e['joueur']:>2} ({e['equipe']}) sur {e['perdu_par']} ({e['equipe_perdue']})  {e['note']}")
print("total :", dict(Counter(e["type"] for e in events)))

if a.video:
    import cv2

    cap = cv2.VideoCapture(str(D / "passes_tracking.mp4"))
    fps_v, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    wr = cv2.VideoWriter(str(D / "defense_tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (W, H))
    COL = {"equipe_1": (255, 90, 0), "equipe_2": (0, 230, 255)}
    LABEL = {"tacle": "TACLE", "interception": "INTERCEPTION / RECUPERATION", "gardien": "GARDIEN", "arret": "BALLON SORTI", "incertain": "CHANGEMENT INCERTAIN"}
    j = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        cv2.rectangle(img, (0, H - 166), (W, H - 118), (30, 30, 30), -1)
        text = lambda label, x, col: cv2.putText(img, label, (x, H - 132), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        now = next((q for q in reversed(held) if q["s"] <= j), None)
        live = now and not any(q["s"] <= j < q["e"] and q["s"] >= now["s"] for q in stops) \
            and not any(g["but_s"] + 1 < j * DT < (g["reprise_s"] or 1e9) for g in goals)
        text("BALLON : " + (now["team"] if live else "-"), 12, COL[now["team"]] if live else (200, 200, 200))
        for x, t in ((300, "equipe_1"), (740, "equipe_2")):
            c = Counter(e["type"] for e in events if e["equipe"] == t and e["k"] <= j)
            text(f"tacles {c['tacle']}  recup. {c['interception']}  gardien {c['gardien']}", x, COL[t])
        for e in [e for e in events if e["k"] <= j <= e["k"] + int(2.5 * FPS / S)][-1:]:
            text(LABEL[e["type"]] + (f" : {e['joueur']}" if e["joueur"] else ""), 1190, COL[e["equipe"]] if e["type"] != "incertain" else (200, 200, 200))
            b = boxes[j].get(e["joueur"]) if j < n else None
            if b:
                cv2.rectangle(img, (int(b[0]) - 6, int(b[1]) - 6), (int(b[2]) + 6, int(b[3]) + 6), (255, 255, 255), 3)
        wr.write(img)
        j += 1
    wr.release()
