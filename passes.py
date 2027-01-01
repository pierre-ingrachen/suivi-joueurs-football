"""Détection des passes à partir des sorties existantes (aucun nouveau tracking).

Usage : passes.py DOSSIER [--video] [--gauche equipe_1]      (après suivi22.py et track_ball.py)
Entrées : DOSSIER/ball.csv, positions22.csv, non_assignes.csv, meta.json (+ ball_tracking.mp4 avec --video)
Sorties : DOSSIER/passes.csv (une ligne par passe ou perte), passes_joueurs.csv (totaux) et passes_tracking.mp4

Méthode :
1. la trajectoire de la balle est découpée au mieux en vols réguliers séparés par des touches (programmation dynamique). Une
   balle qui survole un joueur sans dévier reste un seul vol ; une vraie touche se voit à la cassure de la trajectoire ;
2. chaque touche va au joueur le plus vraisemblable (distance, pied plutôt que corps, continuité de la possession) ;
3. une passe n'est retenue que si la balle est vue libre, loin des pieds de tout joueur, sur au moins --libre images du
   trajet : un saut du suivi d'une chaussure à une autre ne l'est jamais (« non_prouvee ») ;
4. deux possessions successives : « reussie » si même équipe, « ratee » sinon ; si un coéquipier est au duel avec
   l'adversaire qui touche la balle, c'est lui le destinataire de la passe ratée ; « duel » ou « courte » si la balle a à peine
   bougé ; « incertaine » si elle a été trop longtemps perdue de vue ;
   « tireur_inconnu » si le ballon posé (corner, coup franc) est frappé par un joueur que le suivi n'a pas vu ;
5. ballon mort dès qu'il sort (touche ou but), jusqu'à ce qu'il soit revu libre et en mouvement dans le terrain. Un ballon
   en l'air paraît souvent dehors à cause de la perspective : il doit y ralentir, y rester ou disparaître ensuite.
Les distances sont en hauteurs de joueur (~1,8 m), dans le repère compensé de la caméra : ce ne sont pas des mètres terrain.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cote import left_team

from but import goalline
from touche import touchline

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--video", action="store_true")
ap.add_argument("--gauche", choices=["equipe_1", "equipe_2"], help="équipe qui défend le but de gauche (déduit sinon)")
ap.add_argument("--proche", type=float, default=0.3, help="distance max balle-boîte, en hauteurs de joueur")
ap.add_argument("--trajet", type=float, default=1.5, help="trajet min d'une passe, en hauteurs de joueur")
ap.add_argument("--courte", type=float, default=1.2, help="trajet min entre coéquipiers (0,7 si le receveur garde ensuite la balle 0,5 s)")
ap.add_argument("--duree", type=float, default=5.0, help="durée max (s) entre le départ et la réception")
ap.add_argument("--prise", type=float, default=4.0, help="coût d'une touche : plus il est fort, moins on en voit")
ap.add_argument("--libre", type=int, default=2, help="images où la balle doit être vue loin des pieds de tout joueur pendant une passe")
ap.add_argument("--rebond", type=float, default=7.0, help="coût d'une cassure de trajectoire sans joueur")
ap.add_argument("--cache", type=float, default=3.0, help="surcoût d'une touche à une image où la balle n'est pas vue")
ap.add_argument("--duel", type=int, default=5, help="images avant la touche où un second joueur compte comme au duel")
ap.add_argument("--corps", type=float, default=0.25, help="surcoût (hauteurs) d'une touche du haut du corps, plus rare qu'une touche du pied")
ap.add_argument("--vol", type=float, default=1.0, help="surcoût d'un changement d'équipe")
ap.add_argument("--lisse", type=float, default=0.08, help="bruit de position de la balle, en hauteurs de joueur")
ap.add_argument("--courbe", type=float, default=3.0, help="courbure courante d'un vol (hauteurs/s2 ; la moitié de la pesanteur vaut 2,7)")
ap.add_argument("--torsion", type=float, default=2.0, help="variation courante de cette courbure (hauteurs/s3)")
ap.add_argument("--reste", type=float, default=0.6, help="coût par image d'un ballon resté aux pieds d'un joueur sans être à lui")
ap.add_argument("--colle", type=float, default=0.25, help="vitesse relative (hauteurs par image) sous laquelle le ballon accompagne le joueur")
ap.add_argument("--relance", type=float, default=0.08, help="vitesse (hauteurs par image) au-dessus de laquelle un ballon posé a été joué")
ap.add_argument("--pause", type=float, default=0.55, help="vitesse médiane des joueurs (m/s) sous laquelle le jeu est arrêté : seule la frappe qui met fin à la pause est une passe")
ap.add_argument("--garder", action="store_true", help="n'efface rien après un but supposé : periode.py décide, une fois l'engagement vu")
ap.add_argument("--detail", action="store_true", help="affiche les possessions et les échanges écartés")
a = ap.parse_args()
D = Path(a.folder)
S = json.loads((D / "meta.json").read_text())["stride"]
FPS = 25.0

read = lambda name: list(csv.DictReader(open(D / name)))
pos, extra, ball = read("positions22.csv"), read("non_assignes.csv"), read("ball.csv")

# les gardiens sont rattachés à l'équipe qui défend leur but : celle dont les joueurs sont en moyenne du même côté
xs = defaultdict(list)
for r in pos:
    if r["equipe"].startswith("equipe"):
        xs[r["equipe"]].append(float(r["x_ref"]))
left = a.gauche or left_team(D)
right = "equipe_2" if left == "equipe_1" else "equipe_1"
side = {"gardien_gauche": left, "gardien_droit": right}

players = defaultdict(list)   # frame -> [(joueur, équipe, x1, y1, x2, y2)]
for r in pos + extra:
    who = r.get("numero") or "?" + r["id"]   # boîte sans numéro : le contact compte pour son équipe
    team = side.get(r["equipe"], r["equipe"])
    if team in ("equipe_1", "equipe_2"):
        players[int(r["frame"])].append((who, team, *(float(r[k]) for k in ("x1", "y1", "x2", "y2")), r["sur_terrain"] == "1"))
LINES = json.loads((D / "lines.json").read_text())   # par image traitée : bord de pelouse du haut, ligne du bas, ligne de but
TOUCH = touchline(D, LINES, S)   # ligne blanche du haut
GOAL = goalline(D, LINES, S)     # ligne de but blanche


def inside(j, x, y, margin=5):
    """la balle est-elle dans les limites détectées à l'image traitée j ? (une limite non vue ne filtre rien)"""
    edge, bot, goal = LINES[j]
    top = TOUCH[j] or edge
    goal = GOAL[j] or goal
    return not ((top is not None and top[0] * x + top[1] - y > margin)
                or (bot is not None and y - (bot[0] * x + bot[1]) > margin)
                or (goal is not None and -goal[2] * (y - (goal[0] * x + goal[1])) > margin))

n = len(ball)
DT = S / FPS
seen = [r["etat"] == "detectee" for r in ball]
xy = [np.array([float(r["x"]), float(r["y"])]) if r["x"] else None for r in ball]
ref = [np.array([float(r["x_ref"]), float(r["y_ref"])]) if r["x_ref"] else None for r in ball]
at = [players[int(r["frame"])] for r in ball]


def near_height(j):
    """hauteur d'un joueur à l'endroit de la balle (médiane des 5 boîtes les plus proches en hauteur d'image)."""
    if xy[j] is None or not at[j]:
        return None
    return float(np.median([b[5] - b[3] for b in sorted(at[j], key=lambda b: abs(b[5] - xy[j][1]))[:5]]))


hgt = [near_height(j) for j in range(n)]
known = [h for h in hgt if h]
hgt = [h or float(np.median(known)) for h in hgt]
# même hauteur dans le repère compensé, que les zooms de la caméra agrandissent ou rétrécissent
href = hgt
if (D / "cam.npy").exists():
    M = np.load(D / "cam.npy")
    href = [h * float(np.sqrt(abs(np.linalg.det(M[min(j, len(M) - 1), :2, :2])))) for j, h in enumerate(hgt)]


def speed(j, side):
    """vitesse de la balle (hauteurs de joueur par image traitée) juste avant (side=-1) ou juste après (side=1) j, sur des
    positions vues ; None si la balle n'est pas assez vue."""
    pts = [k for k in (range(j, max(-1, j - 7), -1) if side < 0 else range(j, min(n, j + 7))) if seen[k]][:4]
    if len(pts) < 2:
        return None
    u, v = min(pts), max(pts)
    return (ref[v] - ref[u]) / (v - u) / href[j]


# déviation de la balle à chaque image : une balle en vol va droit, une touche change sa vitesse
kink = np.zeros(n)
for j in range(n):
    u, v = speed(j, -1), speed(j, 1)
    if u is not None and v is not None:
        kink[j] = float(np.linalg.norm(v - u))


def body(j, box):
    """distance balle-boîte en hauteurs de joueur."""
    _w, _t, x1, y1, x2, y2, _on = box
    return math.hypot(max(x1 - xy[j][0], 0, xy[j][0] - x2), max(y1 - xy[j][1], 0, xy[j][1] - y2)) / (y2 - y1)


def gap(j, box):
    """distance balle-joueur en hauteurs de joueur ; aux pieds de préférence, le haut du corps coûte --corps de plus."""
    _w, _t, x1, y1, x2, y2, _on = box
    h = y2 - y1
    x, y = xy[j]
    dx = max(x1 - x, 0, x - x2) / h
    feet = math.hypot(dx, max((y2 - 0.35 * h - y) / h, 0, (y - y2) / h))
    body = math.hypot(dx, max((y1 - y) / h, 0, (y - y2) / h)) + a.corps
    return min(feet, body)


# La trajectoire est découpée au mieux en vols et en touches (programmation dynamique).
#  - vol : entre deux touches la balle suit une courbe régulière ; l'écart à cette courbe coûte. Une balle qui survole un
#    joueur sans dévier reste donc un seul vol, et une vraie touche se voit à la cassure de la courbe ;
#  - touche : coûte un prix fixe et la distance balle-joueur ; changer d'équipe coûte un peu plus ;
#  - conduite : le même joueur garde la balle près de lui d'une image à la suivante ;
#  - rebond : cassure sans joueur (sol, poteau, erreur de suivi), plus chère qu'une touche.
END = (a.lisse / 0.3) ** 2
LONG = round(10.0 / DT)   # durée max d'un vol
where = [{b[0]: b for b in at[j]} for j in range(n)]
H = np.array(href)
P = np.array([r if r is not None else (0.0, 0.0) for r in ref])
W = np.array([float(v) for v in seen])


def flight_costs(i):
    """coût d'un seul vol de l'image i à chaque image i+1, i+2... : écart à une courbe lisse (points vus, extrémités exclues)."""
    m = min(LONG, n - i - 1)
    t = np.arange(1, m + 1) * DT
    w = W[i + 1:i + 1 + m]
    q = P[i + 1:i + 1 + m] - P[i]
    pw = t[:, None] ** np.arange(7) * w[:, None]
    A = np.cumsum(pw, 0)
    B = np.cumsum(pw[:, :4, None] * q[:, None, :], 0)
    C = np.cumsum(w * (q ** 2).sum(1))
    N = np.cumsum(w)
    # la courbe doit aussi passer près des deux extrémités (poids faible : la touche tombe souvent entre deux images)
    we = np.array([END * float(seen[k]) for k in range(i + 1, i + 1 + m)]) - w
    A = A + (t[:, None] ** np.arange(7)) * we[:, None]
    A[:, 0] += END * float(seen[i])
    B = B + (t[:, None] ** np.arange(4) * we[:, None])[:, :, None] * q[:, None, :]
    C = C + we * (q ** 2).sum(1)
    # accélération et sa variation retenues par des poids : la pesanteur et les frottements courbent un vol, pas une touche
    idx = np.add.outer(np.arange(4), np.arange(4))
    G = A[:, idx] + np.diag([1e-6, 1e-6, (a.lisse / a.courbe) ** 2, (a.lisse / a.torsion) ** 2])
    co = np.linalg.solve(G, B)
    out = np.maximum(C - (co * B).sum((1, 2)), 0)
    h = np.cumsum(H[i + 1:i + 1 + m]) / np.arange(1, m + 1)
    out = out / h ** 2 / a.lisse ** 2
    return out   # coût du vol i -> i+1, i+2...


FC = np.full((n, n), np.inf)
for i in range(n - 1):
    c = flight_costs(i)
    FC[i, i + 1:i + 1 + len(c)] = c
    if i + 1 + len(c) < n:      # ballon introuvable plus longtemps qu'un vol : le chemin reste possible, chaque image vue sautée coûte
        FC[i, i + 1 + len(c):] = c[-1] + np.cumsum(W[i + 1 + len(c):])


# un ballon qui reste aux pieds d'un joueur et avance à la même vitesse que lui est à lui : le laisser « en vol » coûte. Un
# ballon qui le frôle va bien plus vite que lui et ne coûte rien.
STAY = np.zeros(n)
for j in range(1, n):
    if xy[j] is None or xy[j - 1] is None:
        continue
    for who, b in where[j].items():
        q = where[j - 1].get(who)
        if q and gap(j, b) < a.proche:
            rel = (xy[j] - xy[j - 1]) - np.array([(b[2] + b[4] - q[2] - q[4]) / 2, b[5] - q[5]])
            if np.linalg.norm(rel) / (b[5] - b[3]) < a.colle:
                STAY[j] = a.reste
CS = np.cumsum(STAY)
for i in range(n - 1):
    FC[i, i + 1:] += np.r_[CS[i], CS[i + 1:n - 1]] - CS[i]     # images strictement entre le départ et l'arrivée


def near(j, who):
    """distance balle-joueur à l'image j, ou à une image voisine (la touche tombe souvent entre deux images)."""
    g = [gap(k, where[k][who]) for k in (j - 1, j, j + 1) if 0 <= k < n and xy[k] is not None and who in where[k]]
    return min(g) if g else 9.0


def hold_cost(j, who):
    b = where[j].get(who)
    if b is None or xy[j] is None:
        return 0.5
    if gap(j, b) > 1.0:
        return np.inf         # balle à plus d'une hauteur de joueur : il ne la conduit plus
    c = 0.3 * (gap(j, b) / a.proche) ** 2
    if seen[j] and seen[j - 1] and who in where[j - 1]:
        q = where[j - 1][who]
        rel = (xy[j] - xy[j - 1]) - np.array([(b[2] + b[4] - q[2] - q[4]) / 2, b[5] - q[5]])
        c += 0.25 * min((float(np.linalg.norm(rel)) / (b[5] - b[3]) / 0.3) ** 2, 6.0)
    return c if seen[j] else 0.6 * c


# joueur sans boîte pendant quelques images : sa position (repère compensé) est interpolée entre ses deux boîtes voisines
spots = defaultdict(dict)
for name in ("positions22.csv", "non_assignes.csv"):
    if (D / name).exists():
        for r in csv.DictReader(open(D / name)):
            who = r.get("numero") or "?" + r["id"]
            spots[who][int(r["frame"]) // S] = (float(r["x_ref"]), float(r["y_ref"]))
hidden = {}
for who, sp in spots.items():
    js = sorted(sp)
    for u, v in zip(js, js[1:]):
        for j in range(u + 1, v):
            f = (j - u) / (v - u)
            hidden[(j, who)] = np.array(sp[u]) * (1 - f) + np.array(sp[v]) * f


def absent_cost(j, who):
    """conduite par un joueur sans boîte à l'image j : possible seulement si la balle reste près de sa position estimée."""
    q = hidden.get((j, who))
    if q is None or ref[j] is None or np.linalg.norm(ref[j] - q) / href[j] > 1.5:
        return np.inf
    return 0.5


U = (1 - W) * a.cache   # un vol qui part d'une image où la balle n'est pas vue (ou y arrive) est moins sûr
TEAMS = ("equipe_1", "equipe_2")
team_of = {}
for j in range(n):
    for b in at[j]:
        team_of[b[0]] = b[1]
known_at = [j for j in range(n) if xy[j] is not None]
J0, J1 = (known_at[0], known_at[-1]) if known_at else (0, n - 1)   # ballon pas encore trouvé au début, ou perdu à la fin
node = [{} for _ in range(n)]             # node[j][qui] = (coût, précédent) ; qui = joueur, ou (None, équipe) pour un rebond
best = {t: np.full(n, np.inf) for t in TEAMS}
arg = {t: [None] * n for t in TEAMS}
for j in range(n):
    if xy[j] is None:
        continue
    free = FC[J0, j] if j > J0 else 0.0
    came = {}
    for t in TEAMS:
        tot = best[t][:j] + U[:j] + FC[:j, j] if j else np.array([np.inf])
        i = int(np.argmin(tot))
        came[t] = (float(tot[i]), (i, arg[t][i]) if np.isfinite(tot[i]) else None)
    for b in at[j]:
        who, t = b[0], b[1]
        if t not in TEAMS:
            continue
        g = near(j, who)
        opts = []
        if g < 1.0:
            other = TEAMS[1 - TEAMS.index(t)]
            touch = a.prise + (g / a.proche) ** 2 + U[j]
            opts += [(free + touch, None), (came[t][0] + touch, came[t][1]), (came[other][0] + touch + a.vol, came[other][1])]
        if j and who in node[j - 1]:
            opts.append((node[j - 1][who][0] + hold_cost(j, who), (j - 1, who)))
        if opts:
            node[j][who] = min(opts, key=lambda q: q[0])
    for who in (node[j - 1] if j else {}):       # joueur sans boîte à cette image : la conduite continue
        if isinstance(who, str) and who not in where[j]:
            node[j][who] = (node[j - 1][who][0] + absent_cost(j, who), (j - 1, who))
    for t in TEAMS:
        node[j][(None, t)] = min((came[t][0] + a.rebond, came[t][1]), (free + a.rebond, None), key=lambda q: q[0])
        c = [(v[0], who) for who, v in node[j].items() if (who[1] if isinstance(who, tuple) else team_of[who]) == t]
        best[t][j], arg[t][j] = min(c, key=lambda q: q[0])
ends = [(best[t][j] + (FC[j, J1] if j < J1 else 0.0), (j, arg[t][j])) for t in TEAMS for j in range(n) if arg[t][j] is not None]
state = [None] * n
cur = min(ends, key=lambda q: q[0])[1] if ends else None
while cur is not None:
    j, who = cur
    if isinstance(who, str):
        state[j] = who
    cur = node[j][who][1]

def thrower(i, k):
    """équipe qui remet en touche : maillot de la personne restée le plus longtemps derrière la ligne pendant l'arrêt (images
    i à k, 10 s au plus). Le suivi écarte les gens hors du terrain : on repart de raw.csv. Trop court ou couleur douteuse : None."""
    colors = Path(__file__).parent / "match_colors.json"
    if not ((D / "raw.csv").exists() and colors.exists()):
        return None
    import cv2

    from colors import shirt_lab

    ref_col = json.loads(colors.read_text())
    out = defaultdict(list)
    for r in csv.DictReader(open(D / "raw.csv")):
        j = int(r["frame"]) // S
        if max(i, k - round(10 / DT)) <= j < min(k, n):
            box = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
            x, y, h = (box[0] + box[2]) / 2, box[3], box[3] - box[1]
            top, bot = TOUCH[j] or LINES[j][0], LINES[j][1]
            far = [(top[0] * x + top[1] - y) / h] if top else []
            far += [(y - bot[0] * x - bot[1]) / h] if bot else []
            if far and -0.05 < max(far) < 0.8:
                out[r["id"]].append((j, box))
    cap = cv2.VideoCapture(str(D / "tracking.mp4"))
    best = None
    for boxes in out.values():
        if len(boxes) < 8:
            continue
        labs = []
        for j, box in boxes[::max(1, len(boxes) // 8)]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, j)
            ok, img = cap.read()
            lab = shirt_lab(img, box) if ok else None
            if lab is not None:
                labs.append(lab)
        if not labs:
            continue
        lab = np.median(labs, axis=0)
        d = {c: min(float(np.linalg.norm(lab - np.array(v))) for v in ref_col[c]) for c in ("J", "S", "R")}
        c = min(d, key=d.get)
        if c != "R" and d[c] < 45 and (best is None or len(boxes) > best[0]):
            best = (len(boxes), {"J": "equipe_1", "S": "equipe_2"}[c])
    cap.release()
    return best[1] if best else None


# arrêts de jeu : balle vue 3 fois au-delà d'une ligne (touche ou but). Un ballon en l'air paraît souvent dehors à cause de la
# perspective : l'arrêt n'est retenu que si la balle y ralentit, y reste 2,5 s, ou disparaît ensuite plus d'une seconde.
outside = [j for j in range(n) if seen[j] and not inside(j, *xy[j])]
runs = []
for j in outside:
    if runs and j - runs[-1][-1] <= round(1.0 / DT):
        runs[-1].append(j)
    else:
        runs.append([j])
def vanish(r):
    """ballon qui franchit une ligne en plein vol et n'est plus revu dans la continuité de sa course : but, ou sortie au-delà
    des panneaux. Il était suivi (3 images vues sur 4), rapide et s'éloignait du terrain. Le vol est prolongé d'une image à l'autre."""
    j = r[-1]
    u = [k for k in range(max(0, j - 4), j) if seen[k]]
    if len(u) < 3 or not inside(u[0], *xy[u[0]]):
        return False
    v = (ref[j] - ref[u[0]]) / (j - u[0])
    if np.linalg.norm(v) / href[j] < 0.3:
        return False
    w = (xy[j] - xy[u[0]]) / (j - u[0])
    if inside(j, *(xy[j] + 3 * w), 5):
        return False
    return not any(seen[k] and np.linalg.norm(ref[k] - ref[j] - v * (k - j)) / href[j] < 0.35 * (k - j) + 0.3 for k in range(j + 1, min(n, j + 5)))


def placed(j, j0):
    """ballon posé puis joué doucement (six mètres ou coup franc court) : immobile une seconde dans les 3 s qui précèdent l'image j."""
    for k in range(max(j0 + 1, j - round(3 / DT)), j - round(1 / DT)):
        q = [m for m in range(k, k + round(1 / DT) + 1) if seen[m]]
        if len(q) >= 9 and max(float(np.linalg.norm(ref[m] - ref[q[0]])) for m in q) < 0.25 * href[k]:
            return True
    return False


def struck(j, j0):
    """image où le ballon, vu libre à l'image j, a été joué : on remonte sa course tant qu'il avance (1 s au plus). Dater la reprise quand il
    est déjà libre effacerait le joueur qui vient de la faire."""
    k = j
    for m in range(j - 1, max(j0, j - round(1 / DT)), -1):
        if seen[m]:
            if k - m > 3 or not inside(m, *xy[m]) or float(np.linalg.norm(ref[k] - ref[m])) / href[m] / (k - m) < a.relance:
                break
            k = m
    return k


dead = [False] * n
last_dead = -1
stops = []
for r in runs:
    gone = vanish(r)
    if (len(r) < 3 and not gone) or r[0] <= last_dead:
        continue
    slow = sum(float(np.linalg.norm(speed(j, 1))) < 0.15 for j in r if speed(j, 1) is not None)
    after = next((k for k in range(r[-1] + 1, n) if seen[k]), n)
    if not (gone or slow >= 3 or (r[-1] - r[0]) * DT >= 2.5 or (after - r[-1]) * DT > 1.0):
        continue
    # reprise : la balle est revue dans le terrain, libre (loin de tout joueur, donc pas une chaussure) et en mouvement,
    # sur au moins 3 images sur 6 (remise en touche, corner, six mètres)
    back_in = n
    for k in range(r[-1] + 1, n - 2):
        win = [q for q in range(k, min(n, k + 6)) if seen[q] and inside(q, *xy[q]) and all(gap(q, b) > 0.4 for b in at[q])]
        pace_ = np.linalg.norm(ref[win[-1]] - ref[win[0]]) / href[k] / (win[-1] - win[0]) if len(win) >= 3 else 0
        if pace_ > 0.15 or (pace_ > a.relance and placed(win[0], r[-1])):
            back_in = win[0]
            break
    back_in = struck(back_in, r[-1]) if back_in < n else n
    stop = max(r[0], 0)
    for k in range(stop, max(back_in - 2, stop + 1) if back_in < n else n):
        dead[k] = True
    last_dead = back_in
    g = GOAL[r[0]] or LINES[r[0]][2]
    x, y = xy[r[0]]
    by_goal = g is not None and -g[2] * (y - (g[0] * x + g[1])) > 0
    team = None if by_goal or back_in >= n else thrower(stop, back_in)
    stops.append({"debut_s": round(stop * DT, 2), "reprise_s": round(back_in * DT, 2) if back_in < n else "", "ligne": "but" if by_goal else "touche",
                  "equipe_remise": team or "", "k": back_in})
    print(f"ballon sorti à {stop * DT:.1f} s ({stops[-1]['ligne']}), " + (f"jeu repris à {back_in * DT:.1f} s" if back_in < n else "jeu non repris")
          + (f", remise en touche de {team}" if team else ""))

# possessions successives, avec la preuve que la balle a été vue sur le joueur
poss = []
for j in range(n):
    if state[j] is None:
        continue
    if poss and poss[-1]["who"] == state[j]:
        poss[-1]["end"] = j
    else:
        poss.append({"who": state[j], "start": j, "end": j})
kept = []
for p in poss:
    js = [j for j in range(p["start"], p["end"] + 1) if p["who"] in where[j]]
    proof = [j for j in range(max(0, p["start"] - 1), min(n, p["end"] + 2))
             if seen[j] and p["who"] in where[j] and gap(j, where[j][p["who"]]) <= 2 * a.proche]
    if not js or not proof:
        continue
    p["team"] = where[js[0]][p["who"]][1]
    p["pitch"] = np.mean([where[j][p["who"]][6] for j in js]) > 0.5
    if kept and kept[-1]["who"] == p["who"] and not any(dead[kept[-1]["end"]:p["start"] + 1]):
        kept[-1]["end"] = p["end"]
    else:
        kept.append(p)
# six mètres, corner, coup franc : le joueur au ballon à l'instant où le jeu reprend est le tireur, même si la trajectoire ne l'a pas retenu
for q in stops:
    k = q["k"]
    if q["equipe_remise"] or k >= n or any(p["start"] <= k + 1 and p["end"] >= k - 1 for p in kept):
        continue
    c = min(((gap(m, b), b) for m in range(max(0, k - 3), k + 1) if seen[m] for b in at[m] if b[6]), key=lambda v: v[0], default=None)
    if c and c[0] <= a.proche:
        kept.append({"who": c[1][0], "team": c[1][1], "start": k, "end": k, "pitch": True})
kept.sort(key=lambda p: p["start"])
# remise en touche : le lanceur est hors du terrain, donc un joueur « en possession » depuis l'arrêt n'avait pas le ballon
throws = [q["k"] for q in stops if q["equipe_remise"]]
poss = [p for p in kept if not any(p["start"] < k <= p["end"] and dead[p["start"]] for k in throws)]
if a.detail:
    for p in poss:
        print(f"   {p['start'] * DT:6.2f}-{p['end'] * DT:6.2f}  {p['who']:>5} {p['team']}" + ("  (arrêt)" if dead[p["start"]] else ""))


def loose(j):
    """balle vue loin des pieds de tout joueur : ce n'est donc pas une chaussure."""
    if not seen[j]:
        return False
    x, y = xy[j]
    for _w, _t, x1, y1, x2, y2, _on in at[j]:
        h = y2 - y1
        if math.hypot(max(x1 - x, 0, x - x2) / h, max((y2 - 0.3 * h - y) / h, 0, (y - y2) / h)) < 0.3:
            return False
    return True


def M_foot(j, b):
    """pieds d'une boîte dans le repère compensé."""
    q = np.array([(b[2] + b[4]) / 2, b[5], 1.0])
    return (M[min(j, len(M) - 1)] @ q)[:2] if (D / "cam.npy").exists() else q[:2]


def travel(i, k):
    """plus grande distance entre la balle et son point de départ pendant le trajet, en hauteurs de joueur."""
    pts = [ref[j] for j in range(i, k + 1) if seen[j]]
    return max((float(np.linalg.norm(q - pts[0])) for q in pts), default=0.0) / float(np.median(href[i:k + 1]))


free_ball = [loose(j) for j in range(n)]
proven = lambda p, q: sum(free_ball[p["end"]:q["start"] + 1]) >= a.libre


def apart(p, q):
    """plus petite distance entre les pieds des deux joueurs pendant l'échange de la balle, en hauteurs de joueur."""
    def foot(j, who):
        b = where[j].get(who)
        return M_foot(j, b) if b else hidden.get((j, who))
    d = [np.linalg.norm(u - v) / href[j] for j in range(p["end"], q["start"] + 1)
         for u, v in [(foot(j, p["who"]), foot(j, q["who"]))] if u is not None and v is not None]
    return float(min(d)) if d else 0.0


def leap(p, q):
    """plus long saut de la balle entre deux images où elle est vue, pendant l'échange, en hauteurs de joueur."""
    js = [j for j in range(p["end"], q["start"] + 1) if seen[j]]
    return max((float(np.linalg.norm(ref[v] - ref[u])) / href[u] for u, v in zip(js, js[1:]) if v - u > 1), default=0.0)


# une possession sans balle vue libre ni avant ni après est un saut du suivi sur des chaussures : on la retire
m = 1
while m < len(poss) - 1:
    p, q, r = poss[m - 1:m + 2]
    out, home = proven(p, q), proven(q, r)
    hop = p["who"] == r["who"] and not (out and home)   # aller-retour éclair : un vrai une-deux se voit dans les deux sens
    # ballon jamais suivi d'un joueur à l'autre, ni à l'aller ni au retour, alors qu'ils étaient éloignés au moins une fois : impossible
    far = p["who"] == r["who"] and not ((out and leap(p, q) < 2) or (home and leap(q, r) < 2)) \
        and max(apart(p, q), apart(q, r)) > 1.5 and not any(dead[p["end"]:r["start"] + 1]) \
        and sum(seen[q["start"]:q["end"] + 1]) < 5     # ballon bien vu sur lui : ce n'est pas un saut
    if far or ((hop or not (out or home)) and (q["end"] - q["start"]) * DT < 1.0):
        poss.pop(m)
        if p["who"] == r["who"]:
            p["end"] = r["end"]
            poss.pop(m)
        m = max(1, m - 1)
    else:
        m += 1


def rival(j, q, team):
    """joueur de l'équipe team au duel avec le joueur q à l'image j : à moins de 0,6 hauteur de la balle et les pieds au même
    endroit du terrain que q (un joueur au premier plan peut couvrir la balle à l'image sans être à côté)."""
    foot = lambda k: where[k][q][5] if q in where[k] else None
    c = [(body(k, b), b[0]) for k in range(max(0, j - a.duel), min(n, j + 2)) if xy[k] is not None
         for b in at[k] if b[1] == team and b[0] != q and not b[0].startswith("?")
         and foot(k) is not None and abs(b[5] - foot(k)) <= 0.4 * hgt[k]]
    return min(c)[1] if c and min(c)[0] <= 0.6 else None


def left_behind(i, k, who):
    """ballon posé (corner, coup franc) : immobile au moins 4 images vues sur 8 après le dernier contact, alors que le joueur
    qui l'a placé n'est plus à côté. Le vrai tireur n'a pas été vu : on ne sait pas qui a fait la passe."""
    for j in range(i + 4, k):
        if ref[j] is None or ref[i] is None or np.linalg.norm(ref[j] - ref[i]) > href[j]:
            continue   # le ballon est parti : s'il ralentit plus loin, c'est la fin de la passe
        q = [m for m in range(max(i + 1, j - 7), j + 1) if seen[m]]
        if seen[j] and len(q) >= 4 and max(float(np.linalg.norm(ref[m] - ref[j])) for m in q) < 0.15 * href[j]:
            if who not in where[j] or gap(j, where[j][who]) > 1.0:
                return True
    return False


events = []
number = lambda w: "?" if w.startswith("?") else w
for m, (p, q) in enumerate(zip(poss, poss[1:])):
    i, k = p["end"], q["start"]
    if any(dead[i:k + 1]):
        continue
    dist = travel(i, k)
    if p["team"] == q["team"] and q["who"] in where[i] and xy[i] is not None:
        dist = max(dist, gap(i, where[i][q["who"]]))   # passe courte : distance du receveur au moment de la frappe
    vu = sum(seen[i:k + 1]) / (k - i + 1)
    to, team_to = q["who"], q["team"]
    same = p["team"] == q["team"]
    if not proven(p, q):
        kind = "non_prouvee"
    elif dist < ((min(a.courte, 0.7) if (q["end"] - q["start"]) * DT >= 0.5 else a.courte) if same else a.trajet):
        kind = "courte" if same else "duel"
    elif vu < 0.3 or (k - i) * DT > 2 * a.duree or ((k - i) * DT > a.duree and vu < 0.5):
        kind = "incertaine"
    elif left_behind(i, k, p["who"]):
        kind = "tireur_inconnu"
    elif not (p["pitch"] and q["pitch"]):
        kind = "hors_terrain"
    elif same:
        # reçue mais aussitôt perdue (sortie ou adversaire) alors qu'un adversaire la dispute : la passe n'a pas abouti
        nxt = poss[m + 2] if m + 2 < len(poss) else None
        lost = (nxt and nxt["team"] != q["team"] and travel(q["end"], nxt["start"]) < a.trajet) or any(dead[q["end"]:min(n, q["end"] + round(2 / DT))])
        brief = (q["end"] - q["start"]) * DT < 0.5
        kind = "ratee" if lost and brief and rival(k, q["who"], "equipe_1" if q["team"] == "equipe_2" else "equipe_2") else "reussie"
    else:
        kind = "ratee"
        mate = rival(k, q["who"], p["team"])   # coéquipier au duel avec l'adversaire : c'est lui qui était visé
        if mate and mate != p["who"]:
            to, team_to = mate, p["team"]
        elif (q["end"] - q["start"]) * DT < 1.0 and any(dead[q["end"]:min(n, q["end"] + round(2 / DT))]):
            kind = "sortie"   # ballon dégagé en touche en passant près d'un adversaire
    events.append({"depart_s": round(i * DT, 2), "arrivee_s": round(k * DT, 2), "de": number(p["who"]), "equipe_de": p["team"],
                   "a": number(to), "equipe_a": team_to, "resultat": kind, "trajet_h": round(dist, 1),
                   "balle_vue_pct": round(100 * vu), "i": i, "k": k})
# jeu arrêté sans que le ballon sorte (faute, hors-jeu, but) : presque tous les joueurs marchent. Ils se rendent le ballon, ce ne
# sont pas des passes ; la dernière frappe de la pause est la remise en jeu, elle compte
walk = defaultdict(dict)
for r in pos:
    walk[r["numero"]][int(r["frame"]) // S] = np.array([float(r["x_ref"]), float(r["y_ref"])])


def pace(j, w=round(0.5 / DT)):
    """vitesse médiane des joueurs autour de l'image j (m/s, une hauteur de joueur valant 1,8 m) ; None si trop peu sont vus."""
    v = [np.linalg.norm(q[j + w] - q[j - w]) for q in walk.values() if j - w in q and j + w in q]
    return float(np.median(v)) / href[j] * 1.8 / (2 * w * DT) if len(v) >= 8 else None


speeds = [pace(j) for j in range(n)]


def paused(j):
    w = [v for v in speeds[max(0, j - round(1 / DT)):j + round(1 / DT) + 1] if v is not None]
    return bool(w) and float(np.median(w)) < a.pause


for e, f_ in zip(events, events[1:]):
    if e["resultat"] in ("reussie", "ratee") and all(paused(j) for j in range(e["i"], f_["i"] + 1, 3)):
        e["resultat"] = "jeu_arrete"
# tirs.py déjà passé : un tir n'est pas une passe, et rien ne compte entre un but et l'engagement
shots = read("tirs.csv") if (D / "tirs.csv").exists() else []
goals = json.loads((D / "buts.json").read_text()) if (D / "buts.json").exists() and not a.garder else []
for e in events:
    if e["resultat"] in ("reussie", "ratee"):
        if any(g["but_s"] + 0.6 < e["depart_s"] < (g["reprise_s"] or 1e9) for g in goals):
            e["resultat"] = "apres_but"
        elif any(abs(float(t["t"]) - e["depart_s"]) <= 0.6 and t["joueur"] == e["de"] and t["preuve"] == "tir vu" for t in shots):
            e["resultat"] = "tir"
if a.detail:
    for e in events:
        if e["resultat"] not in ("reussie", "ratee"):
            print("   écarté", {c: e[c] for c in ("depart_s", "arrivee_s", "de", "a", "resultat", "trajet_h", "balle_vue_pct")})

with open(D / "possessions.csv", "w", newline="") as f:   # touches et conduites successives, lues par defense.py
    w = csv.writer(f)
    w.writerow(["debut_s", "fin_s", "joueur", "equipe", "arret", "trajet_suivant_h", "libre_suivant"])
    for p, q in zip(poss, poss[1:] + [None]):
        w.writerow([round(p["start"] * DT, 2), round(p["end"] * DT, 2), p["who"], p["team"], int(dead[p["start"]]),
                    round(travel(p["end"], q["start"]), 2) if q else "", sum(free_ball[p["end"]:q["start"] + 1]) if q else ""])
with open(D / "arrets.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["debut_s", "reprise_s", "ligne", "equipe_remise"], extrasaction="ignore")
    w.writeheader()
    w.writerows(stops)

cols = ["depart_s", "arrivee_s", "de", "equipe_de", "a", "equipe_a", "resultat", "trajet_h", "balle_vue_pct"]
passes = [e for e in events if e["resultat"] in ("reussie", "ratee")]
with open(D / "passes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(passes)
with open(D / "ecartees.csv", "w", newline="") as f:      # échanges non comptés et pourquoi : proposés à la relecture (relecture.py)
    w = csv.DictWriter(f, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(e for e in events if e["resultat"] not in ("reussie", "ratee"))

tried, good, team_of = Counter(), Counter(), {}
for e in passes:
    key = (e["equipe_de"], e["de"])
    tried[key] += 1
    good[key] += e["resultat"] == "reussie"
with open(D / "passes_joueurs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["equipe", "numero", "tentees", "reussies"])
    for key in sorted(tried, key=lambda k: (k[0], int(k[1]) if k[1].isdigit() else 99)):
        w.writerow([*key, tried[key], good[key]])

print(f"gardien de gauche rattaché à {left}, gardien de droite à {right}")
for e in passes:
    print(f"{e['depart_s']:6.2f} -> {e['arrivee_s']:6.2f} s  {e['de']:>2} ({e['equipe_de']}) -> {e['a']:>2} ({e['equipe_a']})  {e['resultat']}")
for t in ("equipe_1", "equipe_2"):
    print(f"{t} : {sum(good[k] for k in good if k[0] == t)} réussies / {sum(tried[k] for k in tried if k[0] == t)} tentées")
print("écartés :", dict(Counter(e["resultat"] for e in events if e["resultat"] not in ("reussie", "ratee"))))

if a.video:
    import cv2

    cap = cv2.VideoCapture(str(D / "ball_tracking.mp4"))
    fps_v, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    wr = cv2.VideoWriter(str(D / "passes_tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_v, (W, H))
    j = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        # bandeau au-dessus de celui des joueurs : compteur par équipe et passe en cours
        cv2.rectangle(img, (0, H - 118), (W, H - 70), (30, 30, 30), -1)
        text = lambda label, x, col: cv2.putText(img, label, (x, H - 84), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        text("PASSES reussies/tentees", 12, (255, 255, 255))
        for x, (t, col) in zip((440, 720), (("equipe_1", (255, 90, 0)), ("equipe_2", (0, 230, 255)))):
            done = [e for e in passes if e["equipe_de"] == t and e["k"] <= j]
            text(f"{t} : {sum(e['resultat'] == 'reussie' for e in done)}/{len(done)}", x, col)
        for e in [e for e in passes if e["i"] <= j <= e["k"] + int(2 * FPS / S)][-1:]:
            over = j >= e["k"]
            col = (255, 255, 255) if not over else (80, 220, 80) if e["resultat"] == "reussie" else (60, 60, 255)
            text(f"passe {e['de']} -> {e['a']} " + (e["resultat"] if over else "..."), 1100, col)
        for t in [t for t in shots if 0 <= j * DT - float(t["t"]) <= (6 if t["resultat"] == "but" else 2.5)][-1:]:
            label = {"but": "BUT ?" if a.garder else "BUT", "arrete": "TIR ARRETE", "contre": "TIR CONTRE", "a_cote": "TIR A COTE"}[t["resultat"]]
            cv2.rectangle(img, (0, H - 214), (W, H - 166), (30, 30, 30), -1)
            cv2.putText(img, f"{label} : {t['joueur'] or 'buteur inconnu'} ({t['equipe']})", (12, H - 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (80, 220, 80) if t["resultat"] == "but" else (255, 255, 255), 2, cv2.LINE_AA)
        wr.write(img)
        j += 1
    wr.release()
