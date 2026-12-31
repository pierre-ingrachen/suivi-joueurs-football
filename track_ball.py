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
ap.add_argument("--vmax", type=float, default=2.0, help="vitesse max (hauteurs de joueur par frame échantillonnée ; 2,0 = 45 m/s à stride 2)")
ap.add_argument("--max-gap", type=int, default=50, help="trou max (frames échantillonnées) entre deux détections reliées (~4 s à stride 2)")
ap.add_argument("--sigma", type=float, default=0.7, help="déplacement courant (hauteurs de joueur par frame échantillonnée)")
ap.add_argument("--gap-cost", type=float, default=0.05, help="coût par frame sans détection")
ap.add_argument("--static-frames", type=int, default=60, help="un point fixe du terrain (point de penalty, marques) revu dans >= N frames, en au moins 2 passages, n'est pas la balle")
ap.add_argument("--static-radius", type=float, default=20.0)
ap.add_argument("--out-cost", type=float, default=0.1, help="pénalité (par px) pour un candidat au-delà des limites du terrain, après une marge de 10 px")
ap.add_argument("--out-max", type=float, default=5.0)
ap.add_argument("--start-cost", type=float, default=1.5, help="coût pour démarrer une nouvelle trajectoire")
ap.add_argument("--shoes", action="store_true", help="pénalise les candidats pris pour des chaussures (aux pieds d'un joueur) ; lit positions22.csv")
ap.add_argument("--shoe-ref", type=float, default=0.05, help="part d'images avec un candidat aux pieds, pour un joueur sans fausses balles")
ap.add_argument("--shoe-weight", type=float, default=1.0)
ap.add_argument("--keeper", action="store_true", help="balle « dans les mains du gardien » après une prise (modèle fine-tuné : classe goalkeeper dans raw.csv)")
ap.add_argument("--verif", action="store_true", help="utilise ball_score.csv (ball_verif.py) et le suivi à vitesse constante")
ap.add_argument("--neutre", type=float, default=-0.5, help="note du vérificateur à partir de laquelle un candidat est plutôt le ballon")
ap.add_argument("--touche", type=float, default=4.0, help="coût d'un changement de vitesse près d'un joueur")
ap.add_argument("--casse", type=float, default=6.0, help="coût d'un changement de vitesse loin de tout joueur")
ap.add_argument("--acc", type=float, default=0.15, help="écart de vitesse courant d'une image à l'autre (hauteurs de joueur par image)")
ap.add_argument("--chute", type=float, default=0.035, help="changement de vitesse par image dû à la pesanteur et aux frottements (9,8 m/s2 = 0,035 hauteur par image au carré à stride 2)")
ap.add_argument("--depl", type=float, default=1.0, help="poids du coût de déplacement après un changement de vitesse")
ap.add_argument("--memoire", type=int, default=8, help="images sans détection au-delà desquelles la vitesse est oubliée")
a = ap.parse_args()
a.shoes = a.shoes or a.verif     # les boîtes des joueurs servent aussi à dire si le ballon est au contact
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

cands = defaultdict(list)   # j -> [(x, y, xr, yr, conf)], et la note du vérificateur avec --verif
if a.verif:
    for r in csv.DictReader(open(folder / "ball_score.csv")):
        j = int(r["frame"]) // S
        if j < NS and float(r["score"]) > -1.5:
            x, y = float(r["x"]), float(r["y"])
            xr, yr = (M[j] @ np.array([x, y, 1.0]))[:2]
            cands[j].append((x, y, float(xr), float(yr), float(r["conf"]), float(r["score"])))
else:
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

# échelle locale : hauteur d'un joueur (~1,8 m) à la position du candidat. Une même vitesse fait moins de pixels au loin.
def height_model():
    ys, hs, js = [], [], []
    for r in csv.DictReader(open(folder / "raw.csv")):
        ys.append(float(r["y2"])); hs.append(float(r["y2"]) - float(r["y1"])); js.append(int(r["frame"]) // S)
    ys, hs, js = map(np.array, (ys, hs, js))
    out = []
    for j in range(NS):
        m = abs(js - j) <= 5
        ok = m.sum() >= 8 and np.ptp(ys[m]) > 80
        out.append(np.polyfit(ys[m], hs[m], 1) if ok else (out[-1] if out else np.polyfit(ys, hs, 1)))
    return out


HM = height_model()
size = lambda j, y: float(np.clip(HM[j][0] * y + HM[j][1], 25, 160))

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
        # ballon posé (corner, coup franc) : toujours exactement au même endroit et vu presque en continu pendant 5 s. Des
        # chaussures bougent de quelques px ; un point peint est reconnu plus bas à sa forme aplatie.
        pos = np.array([allc[m][1][2:4] for m in mem])
        tight = np.mean(np.hypot(*(pos - np.median(pos, axis=0)).T) < 6)
        hit = np.zeros(NS); hit[frs] = 1
        if tight >= 0.85 and np.convolve(hit, np.ones(round(5 * 25 / S)), "valid").max() >= 0.9 * round(5 * 25 / S):
            print(f"ballon posé gardé : ref=({xi:.0f},{yi:.0f}) vu dans {len(frs)} frames")
            continue
        n_static += 1
        drop.update(id(allc[m][1]) for m in mem)
        print(f"point fixe écarté : ref=({xi:.0f},{yi:.0f}) vu dans {len(frs)} frames, {visits} passages")
for j in list(cands):
    cands[j] = [q for q in cands[j] if id(q) not in drop]

# marques peintes (point de penalty, point central) : immobiles et aplaties, même vues trop peu de temps pour la règle ci-dessus
if (folder / "tracking.mp4").exists():
    from marques import marks
    for (mx, my), count, bw, bh in marks(folder / "tracking.mp4", cands, height=size):
        for j in cands:
            cands[j] = [q for q in cands[j] if math.hypot(q[2] - mx, q[3] - my) >= 12]
        print(f"marque au sol écartée : ref=({mx:.0f},{my:.0f}), tache {bw:.0f}x{bh:.0f}, {count} candidats")

# gardien : prise = balle (conf >= 0,3) qui s'approche puis arrive sur lui, et plus rien de tel sur lui pendant 25 frames (2 s).
# Relâche = 3 frames sur 5 avec une balle sûre (conf >= 0,5), loin de lui et continue. Entre les deux, la balle est au gardien.
held = {}    # j -> (x, y) : haut du corps du gardien
if a.keeper:
    keepers, people = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(folder / "raw.csv")):
        people[int(r["frame"]) // S].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
        if r.get("classe") == "goalkeeper":
            keepers[int(r["frame"]) // S].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))

    def rel(box, q):   # distance du candidat à la boîte, en tailles de gardien
        x1, y1, x2, y2 = box
        return math.hypot(max(x1 - q[0], 0, q[0] - x2), max(y1 - q[1], 0, q[1] - y2)) / max(x2 - x1, y2 - y1)   # plus grand côté : un gardien qui plonge a une boîte couchée

    def ref(j, x, y):
        return (M[j] @ np.array([x, y, 1.0]))[:2]

    def on_box(j, box):
        return any(q[4] >= 0.3 and rel(box, q) <= 0.5 for q in cands.get(j, []))

    j = 0
    while j < NS:
        box = next((b for b in keepers.get(j, []) if on_box(j, b)), None)
        approach = box and any(q[4] >= 0.3 and 0.5 < rel(box, q) <= 2 for i in range(max(0, j - 3), j) for q in cands.get(i, []))
        if not approach:
            j += 1; continue
        pos, i, gone = ref(j, (box[0] + box[2]) / 2, box[1] + 0.4 * (box[3] - box[1])), j + 1, True
        path = {j: (pos, box)}
        while i < NS:   # on suit ce gardien (repère compensé) jusqu'à la relâche
            near = [(np.linalg.norm(ref(i, (b[0] + b[2]) / 2, b[1] + 0.4 * (b[3] - b[1])) - pos), b) for b in keepers.get(i, [])]
            if not near or min(near)[0] >= 100:   # classé « joueur » sur cette frame : on suit la personne au même endroit
                near = [(d, b) for d, b in ((np.linalg.norm(ref(i, (b[0] + b[2]) / 2, b[1] + 0.4 * (b[3] - b[1])) - pos), b) for b in people.get(i, [])) if d < 40]
            if near and min(near)[0] < 100:
                box = min(near)[1]; pos = ref(i, (box[0] + box[2]) / 2, box[1] + 0.4 * (box[3] - box[1]))
            if i - j <= 25 and on_box(i, box):
                gone = False; break      # la balle est toujours visible sur lui : pas une prise
            sure, last = 0, None
            for k in range(i, min(i + 5, NS)):
                far = [q for q in cands.get(k, []) if q[4] >= 0.5 and rel(box, q) > 1 and (last is None or math.hypot(q[2] - last[2], q[3] - last[3]) < 80)]
                if far:
                    sure, last = sure + 1, far[0]
            if i - j > 25 and sure >= 3:
                break
            path[i] = (pos, box); i += 1
        if gone and i - j > 25:
            for k, (pos_k, _b) in path.items():
                if k > j:
                    x, y = (np.linalg.inv(M[k]) @ np.array([*pos_k, 1.0]))[:2]
                    held[k] = (float(x), float(y), float(pos_k[0]), float(pos_k[1]))
                    cands.pop(k, None)
            print(f"prise du gardien : {j * S / 25:.1f}s -> {i * S / 25:.1f}s")
            j = i
        j += 1

# les distances sont mesurées dans le repère compensé, que les zooms de la caméra agrandissent ou rétrécissent
SCALE = np.sqrt(np.abs(np.linalg.det(M[:, :2, :2])))

gain = lambda c: math.log(c / 0.06)   # >0 au-dessus de 6 % de confiance

# chaussures : des chaussures blanches produisent des candidats en permanence, celles des autres joueurs presque jamais. On mesure
# donc pour chaque joueur la part de ses images où un candidat est à ses pieds : plus elle est forte, moins un candidat à ses
# pieds compte. Un ballon conduit par un joueur sans fausses balles reste crédible, même s'il « colle » à ses pieds.
shoe = {}
if a.shoes:
    players = defaultdict(list)
    names = [n for n in ("positions22.csv", "non_assignes.csv", "arbitres.csv") if (folder / n).exists()]
    for name in names:
        for r in csv.DictReader(open(folder / name)):
            who = r.get("numero") or name[0] + r["id"]
            players[int(r["frame"]) // S].append((who, *(float(r[k]) for k in ("x1", "y1", "x2", "y2"))))

    if (folder / "raw.csv").exists():   # personnes détectées mais écartées ou pas encore numérotées : leurs chaussures comptent aussi
        for r in csv.DictReader(open(folder / "raw.csv")):
            j, box = int(r["frame"]) // S, tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            if all(abs(box[0] - b[0]) + abs(box[3] - b[3]) > 4 for _w, *b in players[j]):
                players[j].append(("brut" + r["id"], *box))

    def at_feet(q, box):
        x1, y1, x2, y2 = box
        h = y2 - y1
        return x1 - 0.15 * h <= q[0] <= x2 + 0.15 * h and y2 - 0.3 * h <= q[1] <= y2 + 0.12 * h

    n_img, n_hit = defaultdict(int), defaultdict(int)
    for j, lst in players.items():
        for who, *box in lst:
            n_img[who] += 1
            n_hit[who] += any(q[4] >= 0.1 and at_feet(q, box) for q in cands.get(j, []))
    mean_rate = sum(n_hit.values()) / max(sum(n_img.values()), 1)
    rate = {w: (n_hit[w] + 25 * mean_rate) / (n_img[w] + 25) for w in n_img}   # peu d'images : on tend vers la moyenne
    for j in cands:
        for k, q in enumerate(cands[j]):
            r_ = [rate[who] for who, *box in players[j] if at_feet(q, box)]
            if r_:
                shoe[(j, k)] = a.shoe_weight * math.log(max(r_) / a.shoe_ref)
if a.verif:
    note = lambda v: max(-3.0, min(3.0, 0.8 * (v - a.neutre)))     # apport d'un candidat selon la note du vérificateur
    # Trajectoire par programmation dynamique du 2e ordre : un ballon en vol garde sa vitesse, une chaussure non. Le score d'un
    # enchaînement u -> v dépend donc du déplacement précédent w -> u (écart de vitesse), et changer franchement de vitesse coûte un
    # prix fixe : faible près d'un joueur (touche), fort loin de tous (rebond, erreur). Au-delà de --memoire images sans détection,
    # la vitesse est oubliée.
    def close(j, x, y):
        """distance du point aux boîtes des joueurs, en hauteurs de joueur."""
        return min((math.hypot(max(b[1] - x, 0, x - b[3]), max(b[2] - y, 0, y - b[4])) / max(b[4] - b[2], 1) for b in players[j]), default=9.0)


    N = []           # (j, k)
    first = []       # indice du premier noeud de chaque image
    for j in range(NS):
        first.append(len(N))
        N += [(j, k) for k in range(len(cands[j]))]
    first.append(len(N))
    J = np.array([q[0] for q in N])
    R = np.array([cands[j][k][2:4] for j, k in N]).reshape(-1, 2)
    HH = np.array([size(j, cands[j][k][1]) * SCALE[j] for j, k in N])
    UN = np.array([note(cands[j][k][5]) - min(a.out_max, a.out_cost * max(0.0, outside(j, *cands[j][k][:2]) - 10)) for j, k in N])
    KT = np.array([a.touche if close(j, *cands[j][k][:2]) < 0.4 else a.casse for j, k in N])
    V = np.full(len(N), -np.inf); VB = [None] * len(N)     # meilleur score finissant en v, et l'arête (u, v) qui y mène
    E = [None] * len(N)          # pour v : (prédécesseurs, scores, vitesses, arête précédente)
    for v in range(len(N)):
        j = J[v]
        lo = first[max(0, j - a.max_gap)]
        us = np.arange(lo, first[j])
        V[v] = UN[v] - a.start_cost
        if not len(us):
            E[v] = (us, np.zeros(0), np.zeros((0, 2)), np.zeros(0, int)); continue
        g = j - J[us]
        d = R[v] - R[us]
        dist = np.hypot(d[:, 0], d[:, 1])
        ok = dist <= a.vmax * HH[v] * g ** 0.85
        us, g, d, dist = us[ok], g[ok], d[ok], dist[ok]
        if not len(us):
            E[v] = (us, np.zeros(0), np.zeros((0, 2)), np.zeros(0, int)); continue
        vel = d / g[:, None] / HH[v]
        base = UN[v] - a.gap_cost * (g - 1)
        sc = V[us] - KT[us] - a.depl * 0.5 * (dist / (a.sigma * HH[v])) ** 2 / g
        pr = np.full(len(us), -1)
        for i in np.where(g <= a.memoire)[0]:
            w, s0, v0, _ = E[us[i]]
            if not len(w):
                continue
            g0 = J[us[i]] - J[w]
            near_ = g0 <= a.memoire
            if not near_.any():
                continue
            dv = np.hypot(*(v0[near_] - vel[i]).T)
            noise = np.sqrt(a.acc ** 2 * (0.5 / g0[near_] ** 2 + 0.5 / g[i] ** 2) + (a.chute * (g0[near_] + g[i]) / 2) ** 2)
            c = s0[near_] - 0.5 * (dv / noise) ** 2
            m = int(np.argmax(c))
            if c[m] > sc[i]:
                sc[i], pr[i] = c[m], np.where(near_)[0][m]
        sc = sc + base
        E[v] = (us, sc, vel, pr)
        m = int(np.argmax(sc))
        if sc[m] > V[v]:
            V[v], VB[v] = sc[m], m

    used = np.zeros(len(N), bool)
    segs = []
    while True:
        free = np.where(~used)[0]
        if not len(free):
            break
        end = free[np.argmax(V[free])]
        if V[end] <= 0:
            break
        path, v, e = [], end, VB[end]
        while v is not None and not used[v]:
            path.append(v)
            if e is None:
                break
            us, _s, _v, pr = E[v]
            u, p = us[e], pr[e]
            v, e = u, (VB[u] if p < 0 else p)
        path.reverse()
        if len(path) < 3:
            used[path] = True; continue
        segs.append([N[v] for v in path])
        used[(J >= J[path[0]]) & (J <= J[path[-1]])] = True
else:
    nodes = [(j, k) for j in range(NS) for k in range(len(cands[j]))]
    best, back = {}, {}
    for j in range(NS):
        for k, (x, y, xr, yr, c) in enumerate(cands[j]):
            h = size(j, y) * SCALE[j]
            g = gain(c) - min(a.out_max, a.out_cost * max(0.0, outside(j, x, y) - 10)) - shoe.get((j, k), 0.0)
            bs, bp = g - a.start_cost, None
            for jp in range(max(0, j - a.max_gap), j):
                gap = j - jp
                for kp, (_x, _y, xp, yp, cp) in enumerate(cands[jp]):
                    d = math.hypot(xr - xp, yr - yp)
                    if d > a.vmax * h * gap ** 0.85:
                        continue
                    s = best[(jp, kp)] + g - 0.5 * (d / (a.sigma * h)) ** 2 / gap - a.gap_cost * (gap - 1)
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
        track[j] = (*q[:5], "detectee")
    for (j0, q0), (j1, q1) in zip(pts, pts[1:]):
        for j in range(j0 + 1, j1):
            f = (j - j0) / (j1 - j0)
            track[j] = tuple(q0[i] + f * (q1[i] - q0[i]) for i in range(4)) + (0.0, "interpolee")

for j, q in held.items():
    track[j] = (*q, 0.0, "gardien")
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
            col = {"detectee": (0, 0, 255), "gardien": (255, 0, 255)}.get(e, (0, 165, 255))
            cv2.circle(fr, (int(x), int(y)), 16, col, 2)
            cv2.putText(fr, "balle" + {"detectee": "", "gardien": " (gardien)"}.get(e, " ?"), (int(x) + 18, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        wr.writerow if False else wr.write(fr)
        j += 1
    wr.release()
