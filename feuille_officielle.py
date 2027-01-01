"""Feuille réelle d'une période, d'après la liste officielle des actions (data/opta/evenements.json). Pour comparer, jamais lue par les calculs.

Usage : feuille_officielle.py DEBUT_S FIN_S --out feuille_officielle.csv      (secondes de la vidéo)
Mêmes définitions que nos calculs : tacle seulement si l'équipe récupère ; interceptions et récupérations dans une seule colonne ; une seule
action défensive par équipe en 3 s ; les arrêts, sorties et prises de balle du gardien à part.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from feuille import COLS, write

ap = argparse.ArgumentParser()
ap.add_argument("debut", type=float)
ap.add_argument("fin", type=float)
ap.add_argument("--joueurs", default="joueurs.json")
ap.add_argument("--decalage", default="10,1142", help="vidéo moins horloge du match, par mi-temps (mesuré par eval_opta.py)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
D = json.load(open(Path(__file__).parent / "data/opta/evenements.json"))
squad = json.load(open(a.joueurs))
side = {D["home"]["teamId"]: "equipe_1", D["away"]["teamId"]: "equipe_2"}
shirt = {p["playerId"]: (side[D[s]["teamId"]], p["shirtNo"], p["name"]) for s in ("home", "away") for p in D[s]["players"]}
known = {(t, j["maillot"]): j["nom"] for t in squad for j in squad[t]["joueurs"]}
off = [float(x) for x in a.decalage.split(",")]
total, detail, last = defaultdict(Counter), [], {}
keeper = {"Save", "Claim", "KeeperPickup", "Punch", "Smother", "KeeperSweeper"}
for e in D["events"]:
    h = e["period"]["value"]
    if h not in (1, 2) or e.get("playerId") not in shirt:
        continue
    t = e["minute"] * 60 + (e.get("second") or 0) + off[h - 1]
    if not a.debut <= t < a.fin:
        continue
    team, no, name = shirt[e["playerId"]]
    name = known.get((team, no), name)
    kind, ok = e["type"]["displayName"], e["outcomeType"]["displayName"] == "Successful"
    gk = any(j["nom"] == name and j["poste"] == "G" for j in squad[team]["joueurs"])
    if kind == "Pass":
        cols = ["passes_tentees"] + (["passes_reussies"] if ok else [])
    elif kind in ("Goal", "SavedShot", "MissedShots", "ShotOnPost"):
        cols = ["tirs"] + (["buts"] if kind == "Goal" else [])
    elif (kind == "Tackle" and ok) or kind in ("Interception", "BallRecovery") or (kind in keeper and gk):
        if t - last.get(team, -9) <= 3:
            continue
        last[team] = t
        cols = ["tacles" if kind == "Tackle" else "actions_gardien" if gk else "interceptions_recuperations"]
    else:
        continue
    for c in cols:
        total[team, name][c] += 1
    detail.append([t, "passe " + ("reussie" if ok else "ratee") if kind == "Pass" else cols[-1], "", name, squad[team]["nom"]])      # mêmes mots que feuille.py
table = []
for t in ("equipe_1", "equipe_2"):
    names = [j["nom"] for j in squad[t]["joueurs"]]
    names += sorted({n for q, n in total if q == t} - set(names))
    table += [[squad[t]["nom"], n] + [total[t, n][c] for c in COLS] for n in names]
    table.append([squad[t]["nom"], "TOTAL"] + [sum(total[t, n][c] for n in names) for c in COLS])
write(a.out, ["equipe", "joueur"] + COLS, table)
write(a.out.replace(".csv", "_detail.csv"), ["t_video_s", "action", "numero", "joueur", "equipe"], detail)
