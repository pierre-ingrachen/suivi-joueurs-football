"""Page de relecture : toute la période défile avec les actions trouvées ; on corrige, on supprime ou on ajoute, puis on exporte.

Usage : relecture.py SORTIE ANNOTATIONS.json --joueurs joueurs.json --out relecture.html      (annotations : de préférence la méthode 2)
La page lit la vidéo du match sur l'ordinateur (à choisir en haut de la page). Son export, relecture.json, se donne ensuite à feuille.py à
la place des annotations. Cette feuille contient des corrections faites à la main : elle ne mesure pas la qualité du calcul.
"""
import argparse
import csv
import json
from pathlib import Path

from feuille import QUOI, UNKNOWN, name_at, named
from periode import FPS

ap = argparse.ArgumentParser()
ap.add_argument("sortie")
ap.add_argument("annotations")
ap.add_argument("--joueurs", default="joueurs.json")
ap.add_argument("--out", required=True)
a = ap.parse_args()
players = json.load(open(a.joueurs))
P, line = named(a.sortie, json.load(open(a.annotations)), players)
kind = {tuple(v): k for k, v in QUOI.items()}
full = lambda n, t: name_at(line, n, t) if n else ""
known = lambda n, t: "" if full(n, t) == UNKNOWN else full(n, t)
events = [dict(t=round(e["t"], 2), quoi=kind[tuple(e["quoi"])], nom=known(e["n"], e["t"]), equipe=e["equipe"], vers=known(e.get("vers", ""), e["t"])) for e in P.actions]
# un moment douteux tout près d'une action trouvée n'apprend rien : on y passe déjà. Une passe précise reste proposée, sauf si la même y est
PASSE = ("passe fragile", "passe ratée ou duel", "passe possible")
for t, why, n, team in sorted(P.pistes(), key=lambda q: q[1] not in PASSE):
    if why in PASSE:
        new = all(abs(e["t"] - t) > 0.9 or e["equipe"] != team for e in events)
    else:
        new = all(abs(e["t"] - t) > 1.2 for e in events)
    if new:
        events.append(dict(t=round(t, 2), quoi="", raison=why, nom=known(n, t) if n.isdigit() else "", equipe=team))
S = json.loads((P.chunks[0]["dir"] / "meta.json").read_text())["stride"]
frames = {}         # numéro d'image traitée dans la vidéo -> [boîtes, ballon]
for c in P.chunks:
    o = round(c["origine"] * FPS)
    own = lambda f: c["debut"] * FPS <= o + f < c["fin"] * FPS
    for f, B in P.boxes(c).items():
        if own(f):
            frames.setdefault((o + f) // S, [{}, None])[0] = {n: [round(v) for v in b] for n, b in B.items()}
    for r in csv.DictReader(open(c["dir"] / "ball.csv")):
        if own(int(r["frame"])) and r["x"] and r["etat"] != "perdue":
            frames.setdefault((o + int(r["frame"])) // S, [{}, None])[1] = [round(float(r["x"])), round(float(r["y"])), int(r["etat"] == "detectee")]
name = f"{P.param['debut']}_{P.param['fin']}"
data = dict(cle=f"relecture_{name}", debut=P.param["debut"], fin=P.param["fin"], pas=S / FPS, images=frames, actions=sorted(events, key=lambda e: e["t"]),
            noms={n: [[round(t, 2), "" if v == UNKNOWN else v] for t, v in L] for n, L in line.items()}, gauche=P.left, droite=P.right, joueurs=players)
page = (Path(__file__).parent / "relecture_modele.html").read_text(encoding="utf-8")
Path(a.out).write_text(page.replace("/*DONNEES*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")), encoding="utf-8")
print(f"{a.out} : {sum(e['quoi'] != '' for e in events)} actions à relire, {sum(e['quoi'] == '' for e in events)} moments à vérifier, {Path(a.out).stat().st_size / 1e6:.1f} Mo")
