"""Quelle équipe défend le but de gauche ? La position moyenne des joueurs se trompe quand une équipe fête un but dans le coin adverse.
Plus sûr : la couleur du gardien. Son équipe est apprise une fois par match : cote.py DOSSIER DOSSIER ...  écrit « G_equipe » dans
match_colors.json (vote de tous les extraits). Ensuite left_team(DOSSIER) regarde quel gardien est à gauche."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

COLORS = Path(__file__).parent / "match_colors.json"
OTHER = {"equipe_1": "equipe_2", "equipe_2": "equipe_1"}


def by_position(D):
    xs = defaultdict(list)
    for r in csv.DictReader(open(D / "positions22.csv")):
        if r["equipe"] in OTHER:
            xs[r["equipe"]].append(float(r["x_ref"]))
    return min(xs, key=lambda t: np.mean(xs[t]))


def keepers(D):
    """gardien_1 / gardien_2 (couleur) -> nombre d'images où il est à gauche (+) ou à droite (-) des autres joueurs."""
    side, xs = Counter(), defaultdict(list)
    rows = list(csv.DictReader(open(D / "positions.csv")))
    for r in rows:
        if r["equipe"] in OTHER:
            xs[r["frame"]].append(float(r["x_pieds"]))
    for r in rows:
        if r["equipe"].startswith("gardien") and len(xs[r["frame"]]) >= 8:
            x = float(r["x_pieds"])
            share = np.mean(np.array(xs[r["frame"]]) > x)
            side[r["equipe"]] += 1 if share > 0.8 else -1 if share < 0.2 else 0
    return side


def left_team(D):
    D = Path(D)
    team = json.loads(COLORS.read_text()).get("G_equipe") if COLORS.exists() else None
    vote = 0
    if team and (D / "positions.csv").exists():
        for g, v in keepers(D).items():
            vote += v if team[g] == "equipe_1" else -v
    if abs(vote) < 12:      # gardiens pas assez vus : position moyenne
        return by_position(D)
    return "equipe_1" if vote > 0 else "equipe_2"


if __name__ == "__main__":
    vote = Counter()
    for d in map(Path, sys.argv[1:]):
        left, k = by_position(d), keepers(d)
        for g, v in k.items():
            if abs(v) >= 25:
                vote[(g, left if v > 0 else OTHER[left])] += 1
    print(dict(vote))
    a = vote[("gardien_1", "equipe_1")] + vote[("gardien_2", "equipe_2")]
    b = vote[("gardien_1", "equipe_2")] + vote[("gardien_2", "equipe_1")]
    if a == b:
        sys.exit("équipe des gardiens indécise : match_colors.json inchangé")
    c = json.loads(COLORS.read_text())
    c["G_equipe"] = {"gardien_1": "equipe_1", "gardien_2": "equipe_2"} if a > b else {"gardien_1": "equipe_2", "gardien_2": "equipe_1"}
    COLORS.write_text(json.dumps(c, indent=1, ensure_ascii=False))
    print(c["G_equipe"])
