"""Lit tous les morceaux d'une période (morceaux.py) et rassemble les actions, les buts, les engagements et les instants à vérifier."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cote import OTHER, left_team

FPS = 25.0
rows = lambda f: list(csv.DictReader(open(f))) if Path(f).exists() else []


class Periode:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.param = json.loads((self.dir / "parametres.json").read_text())
        self.chunks = []
        for f in sorted(self.dir.glob("m*/morceau.json")):
            c = json.loads(f.read_text())
            c["dir"] = f.parent
            self.chunks.append(c)
        self.chunks.sort(key=lambda c: c["debut"])
        if not self.chunks:
            raise SystemExit(f"aucun morceau terminé dans {folder}")
        self.trous = [(a["fin"], b["debut"]) for a, b in zip(self.chunks, self.chunks[1:]) if a["fin"] != b["debut"]]
        side = Counter(left_team(c["dir"]) for c in self.chunks)
        self.left = side.most_common(1)[0][0]
        self.right = OTHER[self.left]
        self._goals()
        self._actions()

    def team(self, n):
        n = int(n)
        return "equipe_1" if n <= 10 else "equipe_2" if n <= 20 else self.left if n == 21 else self.right

    def _goals(self):
        """buts (sans doublon entre morceaux voisins), chacun avec l'engagement qui le suit ; engagements sans but reconnu."""
        goals, kicks = [], []
        for c in self.chunks:
            for g in json.loads((c["dir"] / "buts.json").read_text()):
                t = c["origine"] + g["but_s"]
                shot = next((r for r in rows(c["dir"] / "tirs.csv") if r["resultat"] == "but" and abs(float(r["t"]) - g["but_s"]) < 0.1), {})
                goals.append(dict(t=t, equipe=g["equipe"], joueur=shot.get("joueur", ""), vu=shot.get("preuve") == "tir vu"))
            e = json.loads((c["dir"] / "engagement.json").read_text())
            if e["place_s"] is not None:
                kicks.append((c["origine"] + e["place_s"], c["origine"] + e["reprise_s"]))
        self.goals = []
        for g in sorted(goals, key=lambda g: g["t"]):
            last = self.goals[-1] if self.goals else None
            if last and g["t"] - last["t"] < 50:      # même célébration : il faut un engagement avant un autre but
                if g["vu"] and not last["vu"] and g["equipe"] == last["equipe"] and g["t"] - last["t"] < 15:
                    self.goals[-1] = g
                continue
            self.goals.append(g)
        self.goals = [g for g in self.goals if self.param["debut"] <= g["t"] < self.param["fin"]]
        for g, nxt in zip(self.goals, self.goals[1:] + [None]):
            limit = min(g["t"] + 240, nxt["t"] if nxt else 1e9)
            k = next((k for k in sorted(kicks) if g["t"] + 20 < k[0] < limit), None)
            g["place"], g["reprise"], g["estime"] = (*k, False) if k else (g["t"] + 75, g["t"] + 80, True)
        # joueurs replacés alors qu'aucun but n'a été reconnu : à montrer à l'utilisateur (coup d'envoi, ou but manqué)
        self.other_kicks = []
        for k in sorted(kicks):
            if not any(g["t"] < k[0] < g["reprise"] + 30 for g in self.goals) and (not self.other_kicks or k[0] - self.other_kicks[-1] > 40):
                self.other_kicks.append(k[0])

    def stopped(self, t):
        return any(g["t"] + 0.6 < t < g["reprise"] for g in self.goals)

    def _actions(self):
        """actions de la période : (instant, colonnes comptées, numéro ou '', équipe)."""
        out = []
        for c in self.chunks:
            own = lambda t: c["debut"] <= t < c["fin"]
            for r in rows(c["dir"] / "passes.csv"):
                t = c["origine"] + float(r["depart_s"])
                if own(t) and not self.stopped(t):
                    out.append(dict(t=t, quoi=["passes_tentees"] + (["passes_reussies"] if r["resultat"] == "reussie" else []), n=r["de"], equipe=r["equipe_de"]))
            for r in rows(c["dir"] / "defense.csv"):
                t = c["origine"] + float(r["seconde"])
                col = {"tacle": "tacles", "interception": "interceptions_recuperations", "gardien": "actions_gardien"}.get(r["type"])
                if col and own(t) and not self.stopped(t):
                    out.append(dict(t=t, quoi=[col], n=r["joueur"], equipe=r["equipe"]))
            for r in rows(c["dir"] / "tirs.csv"):
                t = c["origine"] + float(r["t"])
                if r["resultat"] != "but" and own(t) and not any(g["t"] - 1 < t < g["reprise"] for g in self.goals):
                    out.append(dict(t=t, quoi=["tirs"], n=r["joueur"], equipe=r["equipe"]))
        for g in self.goals:
            out.append(dict(t=g["t"], quoi=["tirs", "buts"], n=g["joueur"], equipe=g["equipe"]))
        self.actions = []
        for e in sorted(out, key=lambda e: e["t"]):
            e["n"] = e["n"] if e["n"].isdigit() and 1 <= int(e["n"]) <= 22 else ""
            if any(e["t"] - q["t"] < 0.4 and q["quoi"][0] == e["quoi"][0] and q["equipe"] == e["equipe"] and q["n"] == e["n"] for q in self.actions[-6:]):
                continue        # même action, de part et d'autre d'une couture
            self.actions.append(e)

    def boxes(self, c):
        out = defaultdict(dict)
        for r in rows(c["dir"] / "positions22.csv"):
            out[int(r["frame"])][r["numero"]] = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        return out

    def doubts(self):
        """instants où un numéro a pu changer de joueur : (t, numéros). Croisement serré entre coéquipiers, joueur perdu dans
        l'image puis retrouvé, raccord sans boîte commune."""
        out = []
        for c in self.chunks:
            link = c["dir"] / "liaison.json"
            if link.exists():
                out += [(c["debut"], [n]) for n in json.loads(link.read_text())["incertains"]]
            for r in rows(c["dir"] / "absences.csv"):
                t = c["origine"] + float(r["a_s"])
                if r["revenu"] == "oui" and int(r["numero"]) <= 20 and r["motif"] != "pas encore vu" and c["debut"] <= t < c["fin"]:
                    out.append((t, [r["numero"]]))
            run = Counter()
            P = self.boxes(c)
            for f in sorted(P):
                t = c["origine"] + f / FPS
                now = set()
                items = [(n, b) for n, b in P[f].items() if int(n) <= 20]
                for i, (n, b) in enumerate(items):
                    for m, q in items[i + 1:]:
                        if (int(n) - 1) // 10 != (int(m) - 1) // 10:
                            continue
                        w, h = min(b[2], q[2]) - max(b[0], q[0]), min(b[3], q[3]) - max(b[1], q[1])
                        if w > 0 and h > 0 and w * h > 0.35 * min((b[2] - b[0]) * (b[3] - b[1]), (q[2] - q[0]) * (q[3] - q[1])):
                            now.add((n, m))
                for p in list(run):
                    if p not in now:
                        if run[p] >= 5 and c["debut"] <= t < c["fin"]:
                            out.append((t, list(p)))
                        del run[p]
                for p in now:
                    run[p] += 1
        return sorted(out, key=lambda d: d[0])
