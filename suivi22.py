"""Numéros fixes de 1 à 22 sur un extrait, absences notées et corrections manuelles.

Usage : suivi22.py VIDEO DOSSIER [--colors match_colors.json]      (après postprocess.py)
1-10 = equipe_1, 11-20 = equipe_2, 21 = gardien du but à gauche, 22 = gardien du but à droite. Une boîte grise « x3 » est une détection sans numéro.
Corrections : DOSSIER/corrections.csv, une ligne « seconde,a,b » : à partir de cet instant, a et b sont échangés
(ex. « 12.5,7,12 » échange les joueurs 7 et 12 ; « 20,x3,7 » donne le numéro 7 à la boîte grise x3). Relancer ensuite.
Sorties : positions22.csv, absences.csv, tracking.mp4 (repris ensuite par track_ball.py pour ajouter la balle).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("folder"); ap.add_argument("--colors", default="match_colors.json")
ap.add_argument("--no-video", action="store_true")
a = ap.parse_args()
D = Path(a.folder)
stride = json.loads((D / "meta.json").read_text())["stride"]
M = np.load(D / "cam.npy")
cap = cv2.VideoCapture(a.video)
fps, W, H, N = cap.get(5), int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
frames = list(range(0, N, stride))[: len(M)]

read = lambda name: list(csv.DictReader(open(D / name)))
pos, extra, refs = read("positions.csv"), read("non_assignes.csv"), read("arbitres.csv")

# numéros 1 à 22, dans l'ordre d'apparition au sein de chaque équipe
first = {}
# les gardiens se distinguent par leur but, pas par leur couleur : à gauche ou à droite de la masse des joueurs
middle = float(np.median([float(r["x_ref"]) for r in pos if not r["equipe"].startswith("gardien")]))
for r in pos:
    if r["equipe"].startswith("gardien"):
        r["equipe"] = "gardien_gauche" if float(r["x_ref"]) < middle else "gardien_droit"
        r["id"] = "0"
for r in pos:
    first.setdefault((r["equipe"], r["id"]), int(r["frame"]))
number = {}
for team, start, size in (("equipe_1", 1, 10), ("equipe_2", 11, 10), ("gardien_gauche", 21, 1), ("gardien_droit", 22, 1)):
    ids = sorted((k for k in first if k[0] == team), key=lambda k: (first[k], int(k[1])))[:size]
    number.update({k: str(start + i) for i, k in enumerate(ids)})
# Un extrait déjà numéroté garde ses numéros quand on le retraite (les remarques et corrections.csv y font référence) :
# numeros.csv garde les boîtes numérotées la première fois, chaque joueur reprend le numéro qu'il recouvre le plus.
# Supprimer numeros.csv pour repartir de zéro.
memo = D / "numeros.csv"
if memo.exists():
    old = {}
    for r in csv.DictReader(open(memo)):
        old.setdefault(int(r["frame"]), []).append((float(r["x1"]), float(r["y1"]), r["numero"]))
    votes = {}
    for r in pos:
        k = (r["equipe"], r["id"])
        # à quelques pixels près : les boîtes varient un peu d'une machine à l'autre
        near = min(((abs(float(r["x1"]) - x) + abs(float(r["y1"]) - y), o_) for x, y, o_ in old.get(int(r["frame"]), [])), default=(99, None))
        o = near[1] if near[0] <= 6 else None
        if o and (int(o) - 1) // 10 == (int(number[k]) - 1) // 10 and int(number[k]) <= 20:
            votes[(k, o)] = votes.get((k, o), 0) + 1
    new, used = {}, set()
    for (k, o), _n in sorted(votes.items(), key=lambda q: -q[1]):
        if k not in new and o not in used:
            new[k] = o
            used.add(o)
    for k in sorted(number, key=lambda k: int(number[k])):
        if k not in new:
            n0 = (int(number[k]) - 1) // 10 * 10 + 1
            new[k] = number[k] if int(number[k]) > 20 else next(str(i) for i in range(n0, n0 + 10) if str(i) not in used)
            used.add(new[k])
    number = new
else:
    with open(memo, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "numero", "x1", "y1"])
        w.writerows([r["frame"], number[(r["equipe"], r["id"])], r["x1"], r["y1"]] for r in pos)
team_of = {str(i): t for t, r in (("equipe_1", range(1, 11)), ("equipe_2", range(11, 21)), ("gardien_gauche", [21]), ("gardien_droit", [22])) for i in r}
for r in pos:
    r["no"] = number[(r["equipe"], r["id"])]
grey = {}
for r in sorted(extra, key=lambda r: int(r["frame"])):
    r["no"] = grey.setdefault(r["id"], f"x{len(grey) + 1}")
rows = pos + extra

if (D / "corrections.csv").exists():
    for line in csv.reader(open(D / "corrections.csv")):
        if not line or line[0].startswith(("#", "seconde")):
            continue
        t, x, y = float(line[0]), line[1].strip(), line[2].strip()
        swap = {x: y, y: x}
        for r in rows:
            if int(r["frame"]) >= t * fps:
                r["no"] = swap.get(r["no"], r["no"])
        print(f"correction appliquée à partir de {t} s : {x} <-> {y}")

by_frame, seen = {}, {}
for r in rows:
    by_frame.setdefault(int(r["frame"]), []).append(r)
    if not r["no"].startswith("x"):
        seen.setdefault(r["no"], {})[int(r["frame"])] = r
with open(D / "positions22.csv", "w", newline="") as f:
    wr = csv.writer(f)
    cols = ["frame", "t", "numero", "equipe", "sur_terrain", "x1", "y1", "x2", "y2", "x_pieds", "y_pieds", "x_ref", "y_ref", "conf"]
    wr.writerow(cols)
    for r in sorted(rows, key=lambda r: (int(r["frame"]), r["no"])):
        if not r["no"].startswith("x"):
            wr.writerow([r["no"] if c == "numero" else team_of[r["no"]] if c == "equipe" else r[c] for c in cols])


def why(r, frame):
    """à l'image « frame » : le joueur est-il hors champ, ou perdu alors que son dernier emplacement reste visible ?"""
    x, y = float(r["x_pieds"]), float(r["y_pieds"])
    for side, out in (("gauche", x < 80), ("droite", x > W - 80), ("bas", y > H - 40)):
        if out:
            return f"sorti du champ ({side})"
    p = np.linalg.inv(M[min(frame // stride, len(M) - 1)]) @ np.array([float(r["x_ref"]), float(r["y_ref"]), 1.0])
    return "perdu dans l'image" if 0 <= p[0] < W and 0 <= p[1] < H else "sorti du champ (la caméra s'est déplacée)"


# absences d'au moins une seconde
away = {}   # frame -> [(numéro, motif)]
table = []
for no in map(str, range(1, 23)):
    got = seen.get(no, {})
    run = []
    for f in frames + [None]:
        if f is not None and f not in got:
            run.append(f)
            continue
        if len(run) * stride >= fps:
            before = [g for g in got if g < run[0]]
            last = got[max(before)] if before else None
            motifs = [why(last, g) if last else ("pas encore vu" if got else "jamais vu") for g in run]
            motif = next((m for m in motifs if m.startswith("sorti")), motifs[0])
            table.append([no, team_of[no], round(run[0] / fps, 1), round((run[-1] + stride) / fps, 1), motif,
                          last["x_pieds"] if last else "", last["y_pieds"] if last else "", "oui" if f is not None else "non"])
            for g, m in zip(run, motifs):
                away.setdefault(g, []).append((no, m))
        run = []
with open(D / "absences.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["numero", "equipe", "de_s", "a_s", "motif", "dernier_x", "dernier_y", "revenu"])
    wr.writerows(sorted(table, key=lambda r: (r[2], int(r[0]))))

colors = json.loads(Path(a.colors).read_text())
light = "equipe_1" if colors["J"][0][0] > colors["S"][0][0] else "equipe_2"
box_col = {light: (0, 230, 255), "gardien_gauche": (255, 255, 255), "gardien_droit": (255, 255, 255)}
for t in ("equipe_1", "equipe_2"):
    box_col.setdefault(t, (255, 90, 0))
ref_by = {}
for r in refs:
    ref_by.setdefault(int(r["frame"]), []).append(r)
if a.no_video:
    raise SystemExit
wr = cv2.VideoWriter(str(D / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
for f in frames:
    ok, img = cap.read()
    if not ok:
        break
    for _ in range(stride - 1):
        cap.grab()
    for r in by_frame.get(f, []) + ref_by.get(f, []):
        x1, y1, x2, y2 = (int(float(r[k])) for k in ("x1", "y1", "x2", "y2"))
        no = r.get("no")
        col = (200, 200, 200) if no is None else (130, 130, 130) if no.startswith("x") else box_col[team_of[no]]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 1 if no is None or no.startswith("x") else 2)
        cv2.putText(img, no or "ARB", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4 if no is None or no.startswith("x") else 0.7,
                    col, 1 if no is None or no.startswith("x") else 2, cv2.LINE_AA)
    # bandeau : temps et numéros absents
    cv2.rectangle(img, (0, H - 70), (W, H), (0, 0, 0), -1)
    cv2.putText(img, f"{f / fps:5.1f} s", (12, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for line, (title, keep) in enumerate((("hors champ", "sorti"), ("perdus", "perdu"))):
        ids = [n for n, m in away.get(f, []) if m.startswith(keep)]
        cv2.putText(img, f"{title} : {' '.join(ids) or '-'}", (170, H - 42 + 30 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    never = [n for n, m in away.get(f, []) if m.endswith("vu")]
    cv2.putText(img, f"pas encore vus : {' '.join(never) or '-'}", (1100, H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
    wr.write(img)
wr.release()

tot = len(frames) * 22
print(f"numéros présents : {100 * sum(len(v) for v in seen.values()) / tot:.0f} % des images x joueurs ; boîtes grises : {len(extra)} ; absences : {len(table)}")
