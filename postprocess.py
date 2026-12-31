"""Passage 2 : limites du terrain (lignes blanches), rôle (joueur / arbitre) et dessin.

Usage : postprocess.py VIDEO DOSSIER   (DOSSIER contient raw.csv produit par track_raw.py)
Sorties : positions.csv (joueurs + arbitres dans les limites) et tracking.mp4 (cases autour de chaque détection).

Règles (instructions de l'utilisateur) :
- maillot bleu clair  -> arbitre ;
- joueurs = personnes qui restent dans les limites blanches du terrain.
Limites utilisées : touchline du haut et touchline du bas (lignes de touche), détectées à chaque frame.
"""
import csv
import sys
from collections import defaultdict, deque

import cv2
import numpy as np

from colors import shirt_lab

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("folder")
ap.add_argument("--gap", type=int, default=125, help="écart max (frames) pour recoller deux pistes")
ap.add_argument("--dist0", type=float, default=60.0); ap.add_argument("--dist-per-frame", type=float, default=3.0)
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--min-pitch-frac", type=float, default=0.5, help="part minimale de frames avec les pieds sur le terrain pour qu'une piste soit un joueur (écarte stadiers/public)")
ap.add_argument("--stride", type=int, default=None, help="pas d'échantillonnage utilisé par track_raw.py (défaut : lu dans meta.json)")
ap.add_argument("--roster", type=int, default=10, help="joueurs de champ par équipe (les gardiens ont leur propre emplacement) ; 0 = pas de contrainte d'effectif")
ap.add_argument("--link-weight", type=float, default=0.2, help="coût d'un enchaînement de deux pistes, en frames perdues par pixel d'écart")
ap.add_argument("--link-max", type=float, default=80.0, help="coût maximal d'un enchaînement (frames d'origine)")
ap.add_argument("--new-dist", type=float, default=400.0, help="au-delà, une piste qui apparaît est un nouveau joueur (si l'effectif n'est pas complet)")
ap.add_argument("--colors", default=None, help="couleurs du match (calib_match.py) ; sans ce fichier, les équipes sont apprises sur l'extrait")
args = ap.parse_args()
video, folder = args.video, args.folder
from pathlib import Path
folder = Path(folder)
import json
STRIDE = args.stride or (json.loads((folder / "meta.json").read_text())["stride"] if (folder / "meta.json").exists() else 1)
print("stride :", STRIDE)
# Tout le calcul se fait sur les frames échantillonnées (indice n = frame d'origine // STRIDE) ; les seuils exprimés en frames
# sont ramenés à cette échelle, et les CSV réécrivent le numéro de frame d'origine.
args.gap = max(1, round(args.gap / STRIDE))
def sc(v, mini=1):
    return max(mini, round(v / STRIDE))

# ---------------------------------------------------------------- lecture des détections brutes
rows = defaultdict(list)
model_cls = {}   # (frame, id) -> classe donnée par le modèle fine-tuné (vide avec le modèle d'origine)
with open(folder / "raw.csv") as fh:
    for r in csv.DictReader(fh):
        if r.get("classe"):
            model_cls[(int(r["frame"]) // STRIDE, int(r["id"]))] = r["classe"]
        rows[int(r["frame"]) // STRIDE].append((int(r["id"]), *(float(r[k]) for k in ("x1", "y1", "x2", "y2", "conf"))))

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(3)), int(cap.get(4))
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
N_S = -(-N // STRIDE)   # nombre de frames échantillonnées
FPS_S = fps / STRIDE


# ---------------------------------------------------------------- lignes de touche
def touchlines(frame):
    """Renvoie (haut, bas) sous la forme (a, b) de y = a*x + b en pixels plein format, ou None."""
    s = frame[::2, ::2]
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    white = ((th > 28) & (hsv[..., 1] < 110)).astype(np.uint8) * 255
    g = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    g = cv2.dilate(g, np.ones((7, 7), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    m = cv2.morphologyEx(cv2.bitwise_and(white, g), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    raw_green = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    raw_green = cv2.morphologyEx(raw_green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    L = cv2.HoughLinesP(m, 1, np.pi / 360, 80, minLineLength=200, maxLineGap=40)
    if L is None:
        return None, None, None
    hh = s.shape[0]
    top, bot = [], []
    for x1, y1, x2, y2 in np.asarray(L).reshape(-1, 4):
        if x2 == x1:
            continue
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if ang > 14:  # on garde les quasi-horizontales (lignes de touche), pas la médiane ni les lignes de but
            continue
        ym = (y1 + y2) / 2
        seg = (x1, y1, x2, y2)
        xm = int((x1 + x2) / 2)
        if ym < 0.5 * hh:
            # vraie touchline : herbe juste dessous, pas d'herbe juste dessus (sinon bord des panneaux)
            yb, ya = int(min(ym + 8, hh - 1)), int(max(ym - 8, 0))
            if raw_green[yb, xm] and not raw_green[ya, xm]:
                top.append(seg)
        elif ym > 0.4 * hh:
            bot.append(seg)

    def fit(segs, pick):
        if not segs:
            return None
        # on garde le segment le plus haut (top) / le plus bas (bot) avec ses voisins proches
        ys = [(s_[1] + s_[3]) / 2 for s_ in segs]
        ref = pick(ys)
        keep = [s_ for s_, y in zip(segs, ys) if abs(y - ref) < 25]
        pts = np.array([[s_[0], s_[1]] for s_ in keep] + [[s_[2], s_[3]] for s_ in keep], float)
        a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
        return a, b * 2 + 0  # y(x) en plein format : y2 = 2*(a*(x/2)+b) = a*x + 2b

    # ligne du haut : bord supérieur de la pelouse (plus fiable que Hough dans la brume), droite robuste
    # panneaux publicitaires verts (Heineken) = vert plus clair que la pelouse : on borne la luminosité
    turf = cv2.bitwise_and(raw_green, cv2.inRange(hsv, (35, 40, 40), (85, 255, 150)))
    cg = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n_cc, lab, st, _ = cv2.connectedComponentsWithStats(cg)
    top_fit = None
    if n_cc > 1:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        comp = lab == big
        cols = np.where(comp.any(axis=0))[0][::4]
        pts = np.array([[x, np.argmax(comp[:, x])] for x in cols], np.float32)
        pts = pts[(pts[:, 1] > 0.1 * hh) & (pts[:, 0] > 0.3 * s.shape[1])]  # on évite le coin gauche (ligne de but)
        if len(pts) > 20:
            rng = np.random.default_rng(0)  # RANSAC : on garde la droite qui aligne le plus de points (la touche, pas le coin/la foule)
            best_in = None
            for _ in range(300):
                i, j = rng.choice(len(pts), 2, replace=False)
                (xa, ya), (xb, yb) = pts[i], pts[j]
                if abs(xb - xa) < 40:
                    continue
                sl = (yb - ya) / (xb - xa)
                if abs(sl) > 0.27:   # ~15 degrés max
                    continue
                inl = np.abs(pts[:, 1] - (ya + sl * (pts[:, 0] - xa))) < 3
                if best_in is None or inl.sum() > best_in.sum():
                    best_in = inl
            if best_in is None or best_in.sum() < 12:
                best_in = np.ones(len(pts), bool)
            a, b = np.polyfit(pts[best_in, 0], pts[best_in, 1], 1)
            top_fit = (a, 2 * b - 4)  # -4 px : la ligne blanche est juste au-dessus de l'herbe
    bot_fit = None
    if bot:
        xc = s.shape[1] / 2
        cl = []  # (y au centre, longueur totale, segments)
        for sg in sorted(bot, key=lambda q: (q[1] + q[3]) / 2):
            sl = (sg[3] - sg[1]) / (sg[2] - sg[0])
            yc = sg[1] + sl * (xc - sg[0])
            ln = float(np.hypot(sg[2] - sg[0], sg[3] - sg[1]))
            for c in cl:
                if abs(c[0] - yc) < 25:
                    c[1] += ln; c[2].append(sg); break
            else:
                cl.append([yc, ln, [sg]])
        # touchline = cluster le plus haut qui est assez long (>= 35 % de la largeur) ; la ligne de surface de réparation est courte
        good = [c for c in cl if c[1] >= 0.35 * s.shape[1]]
        if good:
            segs = min(good, key=lambda c: c[0])[2]
            pts = np.array([[q[0], q[1]] for q in segs] + [[q[2], q[3]] for q in segs], float)
            a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
            bot_fit = (a, 2 * b)
    top_res = top_fit if top_fit is not None else fit(top, min)
    return top_res, bot_fit, goal_line(L, raw_green, s.shape, top_res)


def goal_line(L, raw_green, shape, top):
    """Ligne de but (ou toute ligne steep qui borde la pelouse) : segments obliques collinéaires, derrière lesquels il n'y a
    plus d'herbe (panneaux / public) à ~120 px. Renvoie (a, b, signe) : y = a*x + b en plein format ; signe*(y - (a*x+b)) > 0 du côté terrain."""
    hh, ww = shape[:2]
    segs = []
    for x1, y1, x2, y2 in np.asarray(L).reshape(-1, 4):
        if x2 == x1:
            continue
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if not (18 < ang < 80 and (y1 + y2) / 2 < 0.65 * hh):
            continue
        if top is not None and any(yy < (top[0] * 2 * xx + top[1]) / 2 + 8 for xx, yy in ((x1, y1), (x2, y2))):
            continue   # au-dessus de la limite haute de la pelouse : gradins, escaliers, pas une ligne du terrain
        if True:
            segs.append((float(x1), float(y1), float(x2), float(y2)))
    if not segs:
        return None
    grass = cv2.morphologyEx(raw_green, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    P = np.array([ww / 2, 0.85 * hh])   # point sûrement dans le terrain (bas du cadre)
    best = None
    for s0 in segs:
        d0 = np.array([s0[2] - s0[0], s0[3] - s0[1]]); L0 = np.hypot(*d0); d0 /= L0
        nrm = np.array([-d0[1], d0[0]])
        if np.dot(P - np.array(s0[:2]), nrm) > 0:
            nrm = -nrm                                    # normale dirigée hors du terrain
        inl = []
        for q in segs:
            m1, m2 = np.array(q[:2]), np.array(q[2:])
            if all(abs(np.dot(pt - np.array(s0[:2]), [-d0[1], d0[0]])) < 6 for pt in (m1, m2)):
                inl.append(q)
        tot = sum(np.hypot(q[2] - q[0], q[3] - q[1]) for q in inl)
        if tot < 150:
            continue
        pts = np.array([[q[0], q[1]] for q in inl] + [[q[2], q[3]] for q in inl])
        t = pts @ d0
        out = 0
        for tt in np.linspace(t.min(), t.max(), 7):
            base = np.array(s0[:2]) + d0 * (tt - np.dot(np.array(s0[:2]), d0))
            x, y = (base + nrm * 60).astype(int)
            if not (0 <= x < ww and 0 <= y < hh) or not grass[y, x]:
                out += 1
        dist_in = float(np.dot(np.array(s0[:2]) - P, nrm))   # distance signée au point P, vers l'extérieur
        if out >= 4 and (best is None or dist_in < best[0]):   # la plus intérieure : la ligne blanche, pas le bord des panneaux
            best = (dist_in, pts)
    if best is None:
        return None
    pts = best[1]
    if np.ptp(pts[:, 0]) < 1:
        return None
    a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
    sgn = 1.0 if P[1] - (a * P[0] + b) > 0 else -1.0
    return a, 2 * b, sgn


# ---------------------------------------------------------------- couleur du maillot
def jersey_feats(frame, box):
    """(jaune, sombre, bleu clair) : fractions de pixels sur le torse central (25-75 % de la largeur, 20-50 % de la hauteur)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    c = frame[max(int(y1 + .2 * h), 0):max(int(y1 + .5 * h), 1), max(int(x1 + .25 * w), 0):max(int(x2 - .25 * w), 1)]
    if c.size == 0:
        return (0.0, 0.0, 0.0, -1.0, None)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (18, 90, 110), (35, 255, 255)).mean() / 255
    dark = float((hsv[..., 2] < 90).mean())
    blue = cv2.inRange(hsv, (85, 40, 130), (110, 255, 255)).mean() / 255
    m = (hsv[..., 1] > 80) & (hsv[..., 2] > 100)
    hue = float(np.median(hsv[..., 0][m])) if m.sum() >= 5 else -1.0
    lab = shirt_lab(frame, box)
    return (float(yel), dark, float(blue), hue, lab)


def det_class(f):
    yel, dark, blue = f[:3]
    if blue > 0.15:
        return "R"
    if yel > 0.5:
        return "J"
    if dark > 0.15 and yel < 0.15:
        return "S"
    return "O"


# Avec le modèle fine-tuné, aucune couleur n'est écrite à l'avance : elles sont apprises sur chaque vidéo (calibrate).
PROTO = {}   # "J" (équipe au maillot le plus clair), "S" (l'autre), "R" (arbitre), "G1"/"G2" (gardiens) -> couleurs Lab
TEAM_RADIUS = {}
SAME_COLOR = 25     # distance Lab sous laquelle deux mesures sont la même couleur
STABLE_LEN, STABLE_FRAC = 75, 0.7   # piste « stable » dans un rôle : >= 3 s (frames d'origine) et >= 70 % de ses détections
GK_MIN = 25   # gardien : le modèle hésite avec « joueur » ; il suffit qu'il le propose 1 s (frames d'origine), la couleur loin des deux équipes tranche
SHIRT_TOL = {}   # écart à la couleur de l'équipe toléré pour une piste entière (plus serré que TEAM_RADIUS, qui vaut par détection)


def dist_to(lab, key):
    return min((float(np.linalg.norm(lab - c)) for c in PROTO.get(key, [])), default=float("inf"))


def calibrate(feats, model_cls):
    players = np.array([f[4] for k, f in feats.items() if model_cls.get(k) == "player" and f[4] is not None], np.float32)
    cv2.setRNGSeed(0)
    _c, lbl, cen = cv2.kmeans(players, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5), 10, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(-cen[:, 0])   # L décroissante : J = maillot clair, S = maillot foncé
    for key, i in zip(("J", "S"), order):
        PROTO[key] = [cen[i]]
        TEAM_RADIUS[key] = float(np.percentile(np.linalg.norm(players[lbl.ravel() == i] - cen[i], axis=1), 95))
    match = json.loads(Path(args.colors).read_text()) if args.colors else None
    if match:   # équipes et arbitre mesurés au coup d'envoi : J = équipe à gauche à ce moment, S = à droite
        for key in ("J", "S"):
            PROTO[key] = [np.float32(match[key][0])]
        # la tolérance vient de l'extrait : en jeu (flou, ombres) les maillots varient bien plus qu'à l'arrêt
        d = np.stack([np.linalg.norm(players - PROTO[k][0], axis=1) for k in ("J", "S")])
        for i, key in enumerate(("J", "S")):
            TEAM_RADIUS[key] = float(np.percentile(d[i][d.argmin(axis=0) == i], 95))
    tracks, where = defaultdict(list), defaultdict(list)
    for (n_, t_), f_ in feats.items():
        where[t_].append(on_pitch[(n_, t_)])
        if f_[4] is not None:
            tracks[t_].append((model_cls.get((n_, t_)), f_[4]))
    pitch = {t_: np.mean(v) for t_, v in where.items()}   # part de la piste passée sur le terrain
    # tolérance par piste : la couleur médiane d'une piste varie bien moins que celle d'une détection isolée, et un gardien
    # pris pour un joueur par le modèle n'élargit pas la tolérance (médiane et écart absolu médian, insensibles aux intrus)
    gaps = {"J": [], "S": []}
    for t_, seq in tracks.items():
        labs = [l for c, l in seq if c == "player"]
        if len(labs) >= sc(STABLE_LEN) * STABLE_FRAC and pitch[t_] >= args.min_pitch_frac:
            med = np.median(labs, axis=0)
            key = min(("J", "S"), key=lambda k: dist_to(med, k))
            gaps[key].append(dist_to(med, key))
    for key, v in gaps.items():
        v = np.array(v if v else [TEAM_RADIUS[key]])
        SHIRT_TOL[key] = float(max(SAME_COLOR, np.median(v) + 4.4 * np.median(np.abs(v - np.median(v))), np.percentile(v, 90)))
    stable = {"referee": [], "goalkeeper": []}
    for t_, seq in tracks.items():
        for role, out in stable.items():
            labs = [l for c, l in seq if c == role]
            if role == "goalkeeper":
                # un stadier, un ramasseur ou un remplaçant (hors du terrain) ne donne pas la couleur d'un gardien
                ok = len(labs) >= sc(GK_MIN) and len(seq) >= sc(STABLE_LEN) * STABLE_FRAC and pitch[t_] >= args.min_pitch_frac
                every, limit = [l for _c, l in seq], SHIRT_TOL
            else:
                ok = len(labs) >= sc(STABLE_LEN) * STABLE_FRAC and len(labs) >= STABLE_FRAC * len(seq)
                every, limit = labs, TEAM_RADIUS
            if ok:
                med = np.median(every, axis=0)
                if all(float(np.linalg.norm(med - PROTO[k][0])) > limit[k] for k in ("J", "S")):
                    out.append((len(labs), med))
    if stable["referee"]:
        # une seule couleur d'arbitre : celle qui rassemble le plus de détections parmi les pistes stables
        ref = max((m for _n, m in stable["referee"]), key=lambda c: sum(n for n, m in stable["referee"] if np.linalg.norm(m - c) < SAME_COLOR))
        PROTO["R"] = [np.median([m for _n, m in stable["referee"] if np.linalg.norm(m - ref) < SAME_COLOR], axis=0)]
    if match and match["R"]:
        PROTO["R"] = [np.float32(match["R"][0])]
    gk = []   # au plus deux couleurs de gardien, les pistes les plus longues d'abord
    for _n, m in sorted(stable["goalkeeper"], key=lambda q: -q[0]):
        if len(gk) < 2 and all(float(np.linalg.norm(m - g)) > SAME_COLOR for g in gk) and dist_to(m, "R") > 15:
            gk.append(m)
    if match and match.get("G"):      # mesurée sur plusieurs extraits du match (calib_gardiens.py) : plus sûre que sur un seul
        gk = [np.float32(c) for c in match["G"]]
    for i, m in enumerate(gk):
        PROTO[f"G{i + 1}"] = [m]
    for k, v in PROTO.items():
        print("couleur apprise", k, "Lab", [[int(x) for x in c] for c in v], "rayon %.0f" % TEAM_RADIUS[k] if k in TEAM_RADIUS else "")


def role_class(f, cls):
    """Classe d'une détection. Sans classe modèle : règles de couleur de ce match. Avec : le modèle propose arbitre (R) ou
    gardien (G) ; si le maillot ressemble davantage à celui d'une équipe qu'à toute autre référence, c'est un joueur."""
    if cls is None:
        return det_class(f)
    lab = f[4]
    if lab is None:
        return "O"
    team = min(("J", "S"), key=lambda k: dist_to(lab, k))
    dt = dist_to(lab, team)
    if cls in ("referee", "goalkeeper"):
        other = min((dist_to(lab, k) for k in ("R", "G1", "G2")), default=float("inf"))
        if dt <= 1.5 * TEAM_RADIUS[team] and dt < other:   # même tolérance que pour un « joueur »
            return team
        if cls == "referee" and PROTO.get("R") and dist_to(lab, "R") > SAME_COLOR and dt < 2 * TEAM_RADIUS[team]:
            return "O"   # ni la couleur de l'arbitre, ni franchement celle d'une équipe : le reste de la piste tranchera
        return "R" if cls == "referee" else "G"
    if min(dist_to(lab, "G1"), dist_to(lab, "G2")) < min(dt, SAME_COLOR) and dt > SHIRT_TOL[team]:
        return "G"   # le modèle prend souvent un gardien pour un joueur : la couleur tranche
    if dt > TEAM_RADIUS[team]:   # maillot éloigné des deux équipes : un « joueur » peut être un gardien ou l'arbitre mal classé
        gk = min(dist_to(lab, "G1"), dist_to(lab, "G2"))
        ref = dist_to(lab, "R")
        if min(gk, ref) < min(dt, SAME_COLOR):
            return "G" if gk < ref else "R"
    return team if dt <= 1.5 * TEAM_RADIUS[team] else "O"


# ---------------------------------------------------------------- passage A : lignes + couleurs + position des pieds
MIN_ON_PITCH = sc(10, 3)  # une piste est "confirmée" (vrai joueur/arbitre) après 10 frames avec les pieds sur le terrain
TOL = -4           # px : pieds franchement à l'intérieur de la ligne (écarte stewards/ramasseurs posés sur la ligne)


def feet_inside(fx, fy, top, bot, goal=None):
    if top is not None and fy < top[0] * fx + top[1] - TOL:
        return False
    if bot is not None and fy > bot[0] * fx + bot[1] + TOL:
        return False
    if goal is not None and goal[2] * (fy - (goal[0] * fx + goal[1])) < -8:   # derrière la ligne de but
        return False
    return True


lines = []
feats = {}
on_pitch = {}                 # (frame, id) -> bool
prev = [None, None, None]
missing = [0, 0, 0]
M = [np.eye(3)]            # M[n] : repère de la frame n -> repère de la frame 0 (compensation du mouvement de caméra)
prev_gray = prev_mask = None
S2, S2i = np.diag([2.0, 2.0, 1.0]), np.diag([0.5, 0.5, 1.0])
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
for n in range(N_S):
    ok, frame = cap.read()
    if not ok:
        break
    for _ in range(STRIDE - 1):
        cap.grab()
    # mouvement de caméra : flot optique épars sur le décor (hors joueurs et foule), similitude robuste
    g_small = cv2.cvtColor(frame[::2, ::2], cv2.COLOR_BGR2GRAY)
    mask = np.full(g_small.shape, 255, np.uint8)
    mask[: g_small.shape[0] // 4] = 0
    for _t, bx1, by1, bx2, by2, _c in rows.get(n, []):
        mask[max(int(by1 / 2) - 4, 0):int(by2 / 2) + 4, max(int(bx1 / 2) - 4, 0):int(bx2 / 2) + 4] = 0
    if prev_gray is not None:
        p0 = cv2.goodFeaturesToTrack(prev_gray, 400, 0.01, 8, mask=prev_mask)
        A3 = np.eye(3)
        if p0 is not None and len(p0) >= 12:
            p1, st, _e = cv2.calcOpticalFlowPyrLK(prev_gray, g_small, p0, None)
            ok_ = st.ravel() == 1
            if ok_.sum() >= 12:
                A, _in = cv2.estimateAffinePartial2D(p1[ok_], p0[ok_], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if A is not None:
                    A3 = S2 @ np.vstack([A, [0, 0, 1]]) @ S2i
        M.append(M[-1] @ A3)
    prev_gray, prev_mask = g_small, mask
    t, b, g_ = touchlines(frame)
    for i, new in enumerate((t, b, g_)):
        if new is not None:
            same = prev[i] is not None and (i < 2 or prev[i][2] == new[2])
            prev[i] = tuple(0.7 * p + 0.3 * q for p, q in zip(prev[i], new)) if same else new
            missing[i] = 0
        else:
            missing[i] += 1
            if missing[i] > sc(10, 3):
                prev[i] = None
    lines.append(tuple(prev))
    for tid, x1, y1, x2, y2, c in rows.get(n, []):
        feats[(n, tid)] = jersey_feats(frame, (x1, y1, x2, y2))
        ins = feet_inside((x1 + x2) / 2, y2, *prev)
        on_pitch[(n, tid)] = ins
    if n % 100 == 0:
        print("passage A", n, flush=True)

if model_cls:
    calibrate(feats, model_cls)

# ---------------------------------------------------------------- découpage des pistes quand la couleur du maillot change
# Le suivi peut échanger deux personnes proches (joueur <-> arbitre, joueur sombre <-> joueur jaune) : on coupe la piste
# là où la couleur change durablement, chaque morceau devient une piste à part (recollée ensuite par l'effectif).
SPLIT_WIN, SPLIT_MIN = sc(7, 2), sc(8, 3)
per_track = defaultdict(list)
for (n_, tid_), f_ in feats.items():
    per_track[tid_].append((n_, role_class(f_, model_cls.get((n_, tid_)))))
sub_of = {}   # (frame, tid) -> sous-piste
n_split = 0
for tid_, seq in per_track.items():
    seq.sort()
    dec = [(n_, c_) for n_, c_ in seq if c_ != "O"]
    segs = []   # (classe lissée, frame de début)
    if dec:
        sm = []
        for i_ in range(len(dec)):
            win = [c_ for _n, c_ in dec[max(0, i_ - SPLIT_WIN):i_ + SPLIT_WIN + 1]]
            sm.append(max(set(win), key=win.count))
        runs = []
        for (n_, _c), c_ in zip(dec, sm):
            if runs and runs[-1][0] == c_:
                runs[-1][2] += 1
            else:
                runs.append([c_, n_, 1])
        merged = []
        for r_ in runs:   # un segment trop court est absorbé par le précédent
            if merged and r_[2] < SPLIT_MIN:
                merged[-1][2] += r_[2]
            else:
                merged.append(r_)
        # joueur -> « arbitre » -> même équipe en moins de 2 s sur une piste continue : c'est la même personne, dont le maillot
        # est brouillé par le fond (panneau publicitaire) ; un double échange avec l'arbitre n'est pas crédible si vite. Dans l'autre
        # sens aussi : arbitre -> « joueur » -> arbitre reste un arbitre
        i_ = 1
        while i_ < len(merged) - 1:
            u_, r_, v_ = merged[i_ - 1:i_ + 2]
            # même chose pour un gardien dont le maillot tire vers celui d'une équipe (fumée, ombre) : gardien -> « joueur » -> gardien
            if u_[0] == v_[0] == "G" and r_[0] in "JS" and v_[1] - r_[1] <= sc(50) and u_[2] + v_[2] > r_[2]:
                u_[2] += r_[2] + v_[2]
                del merged[i_:i_ + 2]
                continue
            if u_[0] == v_[0] != r_[0] and "R" in (r_[0], u_[0]) and "G" not in (r_[0], u_[0]) and v_[1] - r_[1] <= 50 and u_[2] + v_[2] > (1 if u_[0] == "R" else 2) * r_[2]:
                u_[2] += r_[2] + v_[2]
                del merged[i_:i_ + 2]
            else:
                i_ += 1
        segs = [(r_[0], r_[1]) for r_ in merged]
    n_split += max(len(segs) - 1, 0)
    starts = [st for _c, st in segs]
    # ... et après une absence de plus d'une seconde : le suivi peut « ressusciter » un id sur une autre personne
    last_n = None; last_k = None; part = -1
    for n_, _c in seq:
        k_ = max([i_ for i_, st in enumerate(starts) if st <= n_], default=0)
        if k_ != last_k or n_ - last_n > sc(25):
            part += 1
        last_n, last_k = n_, k_
        sub_of[(n_, tid_)] = tid_ * 100 + part
print("coupures de pistes (changement de couleur) :", n_split)

rows2 = defaultdict(list)
for n_, lst in rows.items():
    for tid_, x1, y1, x2, y2, c_ in lst:
        rows2[n_].append((sub_of[(n_, tid_)], x1, y1, x2, y2, c_))
rows = rows2
model_cls = {(n_, sub_of[(n_, t_)]): v_ for (n_, t_), v_ in model_cls.items()}
feats = {(n_, sub_of[(n_, t_)]): f_ for (n_, t_), f_ in feats.items()}
on_pitch = {(n_, sub_of[(n_, t_)]): v_ for (n_, t_), v_ in on_pitch.items()}
blue, yellow = defaultdict(list), defaultdict(list)
on_pitch_count = defaultdict(int)
for (n_, t_), (yl_, dk_, bl_, _h, _lab) in sorted(feats.items()):
    blue[t_].append(bl_); yellow[t_].append(yl_)
    on_pitch_count[t_] += on_pitch[(n_, t_)]
cls_of = {}   # classe de piste : médiane des classes par détection
for t_ in blue:
    cs = [det_class(feats[k_]) for k_ in feats if k_[1] == t_] if False else None
by_t = defaultdict(list)
for (n_, t_), f_ in feats.items():
    by_t[t_].append(role_class(f_, model_cls.get((n_, t_))))
def track_class(cl):
    for want in ("R", "J", "S"):          # priorité aux classes décisives présentes dans au moins 30 % des détections
        if cl.count(want) >= 0.3 * len(cl):
            return want
    return "O"
def model_track_class(cl, fs):
    for want in ("R", "G"):
        if cl.count(want) >= 0.3 * len(cl):
            return "O" if want == "G" else want
    j, s = cl.count("J"), cl.count("S")
    if j != s:
        return "J" if j > s else "S"
    labs = [f[4] for f in fs if f[4] is not None]   # joueur sans couleur nette : équipe la plus proche
    return min(("J", "S"), key=lambda k: dist_to(np.median(labs, axis=0), k)) if labs else "J"
if model_cls:
    fs_t = defaultdict(list)
    for (n_, t_), f_ in feats.items():
        fs_t[t_].append(f_)
    cls_of = {t_: model_track_class(cl, fs_t[t_]) for t_, cl in by_t.items()}
else:
    cls_of = {t_: track_class(cl) for t_, cl in by_t.items()}
hues = defaultdict(list)
for (n_, t_), f_ in feats.items():
    if f_[3] >= 0:
        hues[t_].append(f_[3])
labs_t = defaultdict(list)
for (n_, t_), f_ in feats.items():
    if f_[4] is not None:
        labs_t[t_].append(f_[4])
for t_, c_ in list(cls_of.items()):
    if c_ != "O":   # ni équipe ni arbitre : gardien
        continue
    if model_cls:
        second = bool(labs_t[t_]) and dist_to(np.median(labs_t[t_], axis=0), "G2") < dist_to(np.median(labs_t[t_], axis=0), "G1")
    else:
        second = not (hues[t_] and np.median(hues[t_]) < 25)
    cls_of[t_] = "G2" if second else "G1"
is_ref = {t_: c_ == "R" for t_, c_ in cls_of.items()}
import math
# Personnel : lent (< 25 px/s dans le repère de référence) et collé à une ligne de touche (< 40 px) => steward / photographe.
track_pos = defaultdict(list)
for n_, lst in rows.items():
    for t_, x1, y1, x2, y2, c_ in lst:
        track_pos[t_].append((n_, 0.5 * (x1 + x2), y2))
staff = set()
for t_, pl in track_pos.items():
    pl.sort()
    if len(pl) < sc(100, 20):
        continue
    ref_ = [(n_, *(M[n_] @ np.array([fx_, fy_, 1.0]))[:2]) for n_, fx_, fy_ in pl]
    path_ = sum(math.dist(ref_[k][1:], ref_[k + 1][1:]) for k in range(len(ref_) - 1) if ref_[k + 1][0] - ref_[k][0] <= 2)
    speed_ = path_ / (len(pl) / FPS_S)
    d_ = []
    for n_, fx_, fy_ in pl:
        tp, bt, _gl = lines[n_]
        ds = []
        if tp is not None: ds.append(abs(fy_ - (tp[0] * fx_ + tp[1])))
        if bt is not None: ds.append(abs(fy_ - (bt[0] * fx_ + bt[1])))
        if ds: d_.append(min(ds))
    if speed_ < 25 and d_ and float(np.median(d_)) < 40:
        staff.add(t_)
print("pistes de personnel (immobiles au bord) :", len(staff))
TEAM_NAME = {"J": "equipe_1", "S": "equipe_2", "G1": "gardien_1", "G2": "gardien_2", "R": "arbitre"}   # equipe_1 = maillot le plus clair
n_total = {tid: len(v) for tid, v in blue.items()}
# confirmée : >=10 frames pieds sur le terrain ET >= --min-pitch-frac (50 %) de sa durée sur le terrain
# (un joueur sorti pour une touche reste confirmé ; un steward posé sur la ligne ne l'est pas)
# gardiens (maillot ni jaune ni sombre) : exigence plus forte, des stewards en gilet vert/orange passent sinon pour un gardien -> >= 3 s sur le terrain
# ... sauf si la couleur des gardiens est connue pour ce match et que la piste, toujours sur le terrain, l'a franchement : même exigence qu'un joueur
known_gk = bool(args.colors) and "G" in json.loads(Path(args.colors).read_text())


def sure_keeper(t):
    if not known_gk or not labs_t[t] or on_pitch_count[t] < 0.9 * n_total[t]:
        return False
    m = np.median(labs_t[t], axis=0)
    d = dist_to(m, cls_of[t])
    return d <= 1.2 * SAME_COLOR and d < 0.75 * min(dist_to(m, "J"), dist_to(m, "S"), dist_to(m, "R"))


confirmed = {tid for tid, c in on_pitch_count.items()
             if c >= (sc(75, 10) if cls_of.get(tid) in ("G1", "G2") and not sure_keeper(tid) else MIN_ON_PITCH) and c >= args.min_pitch_frac * n_total[tid]}
staff &= confirmed
print("pistes confirmées :", len(confirmed), "sur", len(blue))

# ---------------------------------------------------------------- recollage des pistes fragmentées
# Un même joueur peut changer d'id (occlusion, détection manquée). On relie la fin d'une piste au début d'une autre si :
# même rôle et même équipe (jaune / sombre), pas de frame en commun, écart <= GAP_MAX frames, positions compatibles.
GAP_MAX, DIST0, DIST_PER_FRAME, OVERLAP_MAX = args.gap, args.dist0, args.dist_per_frame * STRIDE, sc(15, 3)  # OVERLAP_MAX : passage de relais entre deux ids (frames communes tolérées)
info = {}
for tid in confirmed - staff:
    fr = sorted((n, *(M[n] @ np.array([0.5 * (x1 + x2), y2, 1.0]))[:2]) for n in rows for t_, x1, y1, x2, y2, c in rows[n] if t_ == tid)
    info[tid] = dict(frames=set(f[0] for f in fr), pos={f[0]: np.array(f[1:]) for f in fr}, fl=sorted(f[0] for f in fr), a=fr[0][0], b=fr[-1][0],
                     p0=np.mean([f[1:] for f in fr[:3]], 0), p1=np.mean([f[1:] for f in fr[-3:]], 0),
                     ref=bool(is_ref.get(tid)), team=TEAM_NAME[cls_of[tid]])
group = {tid: tid for tid in info}            # id d'origine -> id de groupe
members = {tid: {tid} for tid in info}        # groupe -> ids d'origine
gframes = {tid: set(info[tid]["frames"]) for tid in info}
g_end = {tid: (info[tid]["b"], info[tid]["p1"]) for tid in info}
g_start = {tid: (info[tid]["a"], info[tid]["p0"]) for tid in info}
has_next, has_prev = set(), set()
cands = []
for A in info:
    for B in info:
        if A == B or info[A]["ref"] != info[B]["ref"] or info[A]["team"] != info[B]["team"]:
            continue
        gap = info[B]["a"] - info[A]["b"]
        if not (-OVERLAP_MAX <= gap <= GAP_MAX):
            continue
        d = float(np.linalg.norm(info[A]["p1"] - info[B]["p0"]))
        if d <= DIST0 + DIST_PER_FRAME * max(gap, 0):
            cands.append((d + 2 * STRIDE * max(gap, 0), A, B))
n_links = 0
for cost, A, B in sorted(cands):
    ga, gb = group[A], group[B]
    if ga == gb or A in has_next or B in has_prev or len(gframes[ga] & gframes[gb]) > OVERLAP_MAX:
        continue
    has_next.add(A); has_prev.add(B)
    keep, drop = (ga, gb) if ga < gb else (gb, ga)
    for m in members[drop]:
        group[m] = keep
    members[keep] |= members[drop]; del members[drop]
    gframes[keep] |= gframes[drop]; del gframes[drop]
    n_links += 1
print(f"recollage : {n_links} liens, {len(info)} pistes -> {len(members)} identités")
new_id = {tid: group[tid] for tid in info}
for tid in staff:
    new_id[tid] = -tid   # personnel immobile au bord : jamais fusionné avec un joueur, signalé comme non fiable

# ---------------------------------------------------------------- contrainte d'effectif : 11 joueurs par équipe
def best_chains(items, k, same):
    """Au plus k suites de pistes (une par joueur) qui couvrent le plus de détections, moins le coût des enchaînements.
    Une piste de moins d'une seconde ne compte pas : elle ne doit pas détourner un enchaînement (elle est replacée ensuite).
    Une suite est un chemin dans le temps : c'est un flot de coût minimal, résolu exactement (k plus courts chemins augmentants)."""
    def speed(d, fl):   # vitesse sur une seconde au bout d'une piste (px de référence par frame lue)
        return np.array([np.polyfit(fl, [d["pos"][x][i] for x in fl], 1)[0] for i in (0, 1)]) if len(fl) > 3 else np.zeros(2)
    w = sc(25, 4)
    v0, v1 = [speed(d, d["fl"][:w]) for d in items], [speed(d, d["fl"][-w:]) for d in items]
    N = 2 * len(items) + 2
    src, dst = N - 2, N - 1
    U, V, C, K = [], [], [], []

    def edge(u, v, c):
        U.extend((u, v)); V.extend((v, u)); C.extend((c, -c)); K.extend((1, 0))
    for i, d in enumerate(items):
        edge(src, 2 * i, 0.0); edge(2 * i, 2 * i + 1, -float(d["n"] - sc(25))); edge(2 * i + 1, dst, 0.0)
        for j, e in enumerate(items):
            if i == j or e["b"] <= d["b"] or e["a"] <= d["a"] or e["a"] < d["b"] - OVERLAP_MAX or len(d["frames"] & e["frames"]) > OVERLAP_MAX:
                continue
            if len(d["frames"] & e["frames"]) >= 3 and not same(d, e):
                continue   # visibles en même temps à deux endroits : deux joueurs (sur 1 ou 2 frames, ce peut être une boîte qui glisse)
            gap = STRIDE * max(e["a"] - d["b"], 0)
            guess = d["p1"] + 0.5 * (v1[i] + v0[j]) * min(max(e["a"] - d["b"], 0), sc(50))   # le joueur continue sa course
            dist = float(np.linalg.norm(guess - e["p0"]))
            edge(2 * i + 1, 2 * j, min(args.link_weight * (dist / (1 + 0.02 * gap) + 0.5 * gap), args.link_max) / STRIDE)
    U, V, C, K = np.array(U), np.array(V), np.array(C), np.array(K)
    for _ in range(k):
        dist, via = np.full(N, np.inf), np.full(N, -1)
        dist[src] = 0.0
        for _it in range(N):   # Bellman-Ford : des coûts sont négatifs
            changed = False
            for q in np.flatnonzero(K > 0):
                if dist[U[q]] + C[q] < dist[V[q]] - 1e-9:
                    dist[V[q]], via[V[q]], changed = dist[U[q]] + C[q], q, True
            if not changed:
                break
        if dist[dst] >= 0:
            break
        v = dst
        while v != src:
            q = via[v]
            K[q] -= 1; K[q ^ 1] += 1
            v = U[q]
    nxt = {int(U[q]): int(V[q]) for q in range(0, len(U), 2) if K[q] == 0}
    starts = [int(V[q]) for q in range(0, len(U), 2) if K[q] == 0 and U[q] == src]
    chains = []
    for v in starts:
        chain = []
        while v != dst:
            chain.append(items[v // 2])
            v = nxt[v + 1]
        chains.append(chain)
    return chains


late = set()   # pistes placées dans un emplacement en partie occupé
# Une équipe n'a jamais plus de 11 joueurs. Chaque identité est un « emplacement » : quand une nouvelle piste apparaît,
# c'est forcément l'un des emplacements libres (joueur actuellement hors champ ou masqué), le plus plausible par la position ;
# on ne crée un nouvel emplacement que si l'effectif n'est pas complet et qu'aucun emplacement libre n'est plausible.
if args.roster:
    # L'effectif fait le recollage, mais on garde d'abord les suites évidentes : coupure de moins d'une seconde, reprise tout
    # près, et aucun autre candidat d'un côté comme de l'autre. Sans cela, un joueur isolé peut changer de numéro.
    sure = []
    for A in info:
        for B in info:
            if A == B or info[A]["ref"] or info[B]["ref"] or info[A]["team"] != info[B]["team"]:
                continue
            if min(len(info[A]["frames"]), len(info[B]["frames"])) < sc(25):   # boîte en double ou fragment : pas une preuve
                continue
            gap = info[B]["a"] - info[A]["b"]
            d = float(np.linalg.norm(info[A]["p1"] - info[B]["p0"]))
            if -sc(4) <= gap <= sc(25) and d <= 30 + 4 * STRIDE * max(gap, 0) and len(info[A]["frames"] & info[B]["frames"]) <= OVERLAP_MAX:
                sure.append((d, A, B))
    group = {tid: tid for tid in info}
    n_sure = 0
    for d, A, B in sorted(sure):
        rival = any((a == A) != (b == B) and e <= 2 * d + 40 for e, a, b in sure)
        ga, gb = group[A], group[B]
        fa = set().union(*(info[t]["frames"] for t in info if group[t] == ga))
        fb = set().union(*(info[t]["frames"] for t in info if group[t] == gb))
        if rival or ga == gb or len(fa & fb) > OVERLAP_MAX:
            continue
        for t in info:
            if group[t] == gb:
                group[t] = ga
        n_sure += 1
    print("recollages évidents conservés :", n_sure)
    grp = {}
    for tid, g in group.items():
        d = grp.setdefault(g, dict(a=10**9, b=-1, p0=None, p1=None, ref=info[tid]["ref"], team=info[tid]["team"], mem=[]))
        d["mem"].append(tid)
        d["frames"] = d.get("frames", set()) | info[tid]["frames"]
        d["pos"] = {**d.get("pos", {}), **info[tid]["pos"]}
        d["fl"] = sorted(d["pos"])
        if info[tid]["a"] < d["a"]:
            d["a"], d["p0"] = info[tid]["a"], info[tid]["p0"]
        if info[tid]["b"] > d["b"]:
            d["b"], d["p1"] = info[tid]["b"], info[tid]["p1"]
    gbox = {}
    for n_, lst in rows.items():
        for t_, x1, y1, x2, y2, c_ in lst:
            if t_ in group:
                gbox[(group[t_], n_)] = (x1, y1, x2, y2)

    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

    def duplicate(o, d, g_o, g_d):
        common = [n_ for n_ in range(max(o["a"], d["a"]), min(o["b"], d["b"]) + 1) if (g_o, n_) in gbox and (g_d, n_) in gbox]
        return len(common) >= sc(5, 2) and float(np.mean([iou(gbox[(g_o, n_)], gbox[(g_d, n_)]) for n_ in common])) > 0.4

    def overlap(d, e):
        return float(np.mean([iou(gbox[(d["g"], n_)], gbox[(e["g"], n_)]) for n_ in d["frames"] & e["frames"]])) > 0.2

    slot_of = {}
    n_slots = {}
    for g, d in grp.items():
        d["n"] = sum(n_total[m] for m in d["mem"])
        d["g"] = g

    import bisect

    def conflicts(sl, d):
        """membres de l'emplacement réellement présents aux mêmes frames que d (et qui ne sont pas un doublon de d)."""
        return [o for o in sl["m"] if len(o["frames"] & d["frames"]) > OVERLAP_MAX and not duplicate(o, d, o["g"], d["g"])]

    def link_cost(sl, d):
        """plus petit coût de liaison de d avec les frames voisines de l'emplacement (avant son début / après sa fin)."""
        costs = []
        for o in sl["m"]:
            i = bisect.bisect_right(o["fl"], d["fl"][0])           # dernière frame de o avant le début de d
            if i > 0:
                fo = o["fl"][i - 1]
                gap, dist = max(d["fl"][0] - fo, 0), float(np.linalg.norm(o["pos"][fo] - d["pos"][d["fl"][0]]))
                costs.append(dist / (1.0 + 0.02 * STRIDE * gap) + 0.5 * STRIDE * gap)
            j = bisect.bisect_left(o["fl"], d["fl"][-1])           # première frame de o après la fin de d
            if j < len(o["fl"]):
                fo = o["fl"][j]
                gap, dist = max(fo - d["fl"][-1], 0), float(np.linalg.norm(o["pos"][fo] - d["pos"][d["fl"][-1]]))
                costs.append(dist / (1.0 + 0.02 * STRIDE * gap) + 0.5 * STRIDE * gap)
        return min(costs) if costs else 1e9

    def reachable(sl, d):
        """le joueur de cet emplacement a-t-il pu être là, vu où il est juste avant et juste après ? (course de 16 px/frame au plus)"""
        fl = sorted(set().union(*(o["frames"] for o in sl["m"])) - d["frames"])
        where = {}
        for o in sl["m"]:
            where.update(o["pos"])
        i, j = bisect.bisect_left(fl, d["fl"][0]), bisect.bisect_right(fl, d["fl"][-1])
        ends = ([(fl[i - 1], d["fl"][0])] if i > 0 else []) + ([(fl[j], d["fl"][-1])] if j < len(fl) else [])
        return all(np.linalg.norm(where[u] - d["pos"][v]) <= 60 + 16 * STRIDE * abs(u - v) for u, v in ends)

    def best_slot(slots, d, skip=None):
        best, best_cost = None, None
        for sl in slots:
            if sl is skip or conflicts(sl, d):
                continue
            c = link_cost(sl, d)
            if best_cost is None or c < best_cost:
                best, best_cost = sl, c
        return best, best_cost

    for team, cap_team in (("equipe_1", args.roster), ("equipe_2", args.roster), ("gardien_1", 1), ("gardien_2", 1)):   # gardiens = maillot ni jaune ni sombre
        for g_ in [g for g, d in grp.items() if not d["ref"] and d["team"] == team and all(m in staff for m in d["mem"])]:
            slot_of[g_] = -g_   # personnel : ne prend pas d'emplacement
        # 1) les meilleures suites de pistes, une par joueur, puis les doublons et les restes dans les « trous »
        gs = sorted((g for g, d in grp.items() if not d["ref"] and d["team"] == team and g not in slot_of), key=lambda g: -grp[g]["n"])
        slots = [dict(id=max(c, key=lambda d: d["n"])["g"], m=list(c)) for c in best_chains([grp[g] for g in gs], cap_team, overlap)]
        placed_ = {d["g"] for sl in slots for d in sl["m"]}
        excess = []
        for g in gs:
            if g in placed_:
                continue
            best, _cost = best_slot([sl for sl in slots if reachable(sl, grp[g])], grp[g])
            if best is not None:
                best["m"].append(grp[g])
            else:
                excess.append(grp[g])   # effectif complet et aucun emplacement libre
        # 2) amélioration locale : une piste excédentaire plus longue que ce qu'elle déplace prend la place de ses conflits,
        #    qui sont replacés ailleurs si possible (ex. deux joueurs voisins dont les ids ont été échangés)
        for _ in range(10):
            improved = False
            for d in sorted(excess, key=lambda x: -x["n"]):
                options = []
                for sl in slots:
                    conf = conflicts(sl, d)
                    if not conf:
                        continue
                    lost = 0
                    plan = []
                    tmp = [x for x in slots]
                    for c in conf:
                        sl_wo = dict(id=sl["id"], m=[x for x in sl["m"] if x is not c and x not in conf] + [d])
                        tgt, tc = best_slot([x for x in slots if x is not sl], c)
                        if tgt is not None and tc < 4 * args.new_dist:
                            plan.append((c, tgt))
                        else:
                            lost += c["n"]
                    options.append((lost, sl, conf, plan))
                if not options:
                    continue
                lost, sl, conf, plan = min(options, key=lambda o: o[0])
                if d["n"] > lost + sc(20, 4):
                    for c in conf:
                        sl["m"].remove(c)
                    sl["m"].append(d)
                    placed = {id(c) for c, _t in plan}
                    for c, tgt in plan:
                        if not conflicts(tgt, c):
                            tgt["m"].append(c)
                        else:
                            excess.append(c)
                    for c in conf:
                        if id(c) not in placed:
                            excess.append(c)
                    excess.remove(d)
                    improved = True
                    break
            if not improved:
                break
        # 3) piste longue (>= 2 s) encore sans place : si un emplacement est libre pendant au moins 80 % de sa durée, elle le
        #    prend, sauf aux images où le titulaire est présent (elle y reste sans numéro)
        for d in sorted(excess, key=lambda x: -x["n"]):
            busy = [(len(d["frames"] & set().union(*(o["frames"] for o in sl["m"]))), link_cost(sl, d), i_) for i_, sl in enumerate(slots) if reachable(sl, d)]
            busy = [b_ for b_ in busy if b_[0] <= 0.2 * len(d["frames"])]
            if d["n"] >= sc(50) and busy:
                slots[min(busy)[2]]["m"].append(d)
                late.update(d["mem"])
        excess = [d for d in excess if not late & set(d["mem"])]
        for sl in slots:
            for o in sl["m"]:
                slot_of[o["g"]] = sl["id"]
        for o in excess:
            slot_of[o["g"]] = -o["g"]
        n_slots[team] = len(slots)
    for tid in info:   # (le personnel n'est pas dans info)
        g = group[tid]
        if g in slot_of:
            new_id[tid] = slot_of[g]
    print("emplacements :", n_slots, "| pistes excédentaires :", sum(1 for v in slot_of.values() if v < 0))

# ---------------------------------------------------------------- passage B : CSV + dessin
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
writer = None if args.no_video else cv2.VideoWriter(str(folder / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS_S, (W, H))
COLS = ["frame", "t", "id", "id_yolo", "equipe", "fiable", "sur_terrain", "x1", "y1", "x2", "y2", "x_pieds", "y_pieds", "x_ref", "y_ref", "conf"]
f = open(folder / "positions.csv", "w", newline="")          # joueurs uniquement
wr = csv.writer(f)
wr.writerow(COLS)
fr_ = open(folder / "arbitres.csv", "w", newline="")         # arbitres mis de côté (maillot bleu clair)
wr_ref = csv.writer(fr_)
wr_ref.writerow([c for c in COLS if c != "equipe"])
fr_un = open(folder / "non_assignes.csv", "w", newline="")   # pistes sans emplacement (hors des 22) : écartées de positions.csv
wr_un = csv.writer(fr_un)
wr_un.writerow(COLS)
TEAM_COL = {"equipe_1": (0, 230, 255), "equipe_2": (255, 90, 0), "gardien_1": (0, 140, 255), "gardien_2": (0, 200, 0)}   # BGR : couleurs de dessin, sans lien avec les maillots
REF_COL = (200, 200, 200)
if PROTO and PROTO["J"][0][0] < PROTO["S"][0][0]:   # case jaune pour le maillot le plus clair, bleue pour l'autre
    TEAM_COL["equipe_1"], TEAM_COL["equipe_2"] = TEAM_COL["equipe_2"], TEAM_COL["equipe_1"]
team_of = {tid: TEAM_NAME[cls_of[tid]] for tid in cls_of}
written = set()
holder = {(n_, new_id[t_]) for n_, lst in rows.items() for t_, *_b in lst if t_ in confirmed and t_ not in late}

for n in range(N_S):
    ok, frame = cap.read()
    if not ok:
        break
    for _ in range(STRIDE - 1):
        cap.grab()
    top, bot, goal = lines[n]
    for tid, x1, y1, x2, y2, c in rows.get(n, []):
        if tid not in confirmed:
            continue  # jamais sur le terrain : steward, ramasseur, public...
        shared = tid in late and (n, new_id[tid]) in holder   # emplacement partagé, titulaire présent : pas de numéro ici
        if not shared and (n, new_id[tid]) in written:
            continue  # doublon pendant un passage de relais entre deux ids : on garde le premier
        if not shared:
            written.add((n, new_id[tid]))
        fx, fy = (x1 + x2) / 2, y2
        ins = on_pitch[(n, tid)]
        gid = -tid if shared else new_id[tid]
        xr = [round(float(v), 1) for v in (M[n] @ np.array([fx, fy, 1.0]))[:2]]
        if is_ref.get(tid):  # arbitres : fichier à part, case grise discrète
            wr_ref.writerow([n * STRIDE, round(n * STRIDE / fps, 3), gid, tid, 1, int(ins), x1, y1, x2, y2, round(fx, 1), round(fy, 1), *xr, c])
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), REF_COL, 1)
            cv2.putText(frame, "ARB", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, REF_COL, 1, cv2.LINE_AA)
            continue
        team = team_of[tid]
        if gid < 0:   # aucune place libre parmi les 22 emplacements : jamais dans positions.csv
            wr_un.writerow([n * STRIDE, round(n * STRIDE / fps, 3), gid, tid, team, 0, int(ins), x1, y1, x2, y2, round(fx, 1), round(fy, 1), *xr, c])
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (120, 120, 120), 1)
            continue
        wr.writerow([n * STRIDE, round(n * STRIDE / fps, 3), gid, tid, team, int(gid > 0), int(ins), x1, y1, x2, y2, round(fx, 1), round(fy, 1), *xr, c])
        col = TEAM_COL[team] if gid > 0 else (230, 230, 230)   # gris clair : piste excédentaire, non fiable
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2 if ins else 1)  # trait fin : sorti du terrain, suivi conservé
        cv2.putText(frame, ("?" if gid < 0 else "") + str(abs(gid)) + ("" if ins else " hors"), (int(x1), int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    for ln in (top, bot, goal):  # limites utilisées, pour vérification visuelle
        if ln is not None:
            cv2.line(frame, (0, int(ln[1])), (W, int(ln[0] * W + ln[1])), (150, 150, 0), 1)
    if writer is not None:
        writer.write(frame)
    if n % 100 == 0:
        print("passage B", n, flush=True)

if writer is not None:
    writer.release()
f.close()
fr_.close()
fr_un.close()
np.save(folder / "cam.npy", np.array(M))
json.dump([[None if l is None else [float(v) for v in l] for l in ls] for ls in lines], open(folder / "lines.json", "w"))   # (haut, bas, but) par frame échantillonnée   # mouvement de caméra cumulé (une matrice 3x3 par frame échantillonnée), pour le suivi de la balle
print("terminé")
