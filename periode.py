"""Lit tous les morceaux d'une période (morceaux.py) et rassemble les actions, les buts, les engagements et les instants à vérifier."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


import doutes
from cote import OTHER, left_team

FPS = 25.0
SUR = 0.9           # part des variantes (accord.py) qui doivent retrouver une passe pour qu'elle compte : 11 sur 12
COURTE = 6.0        # passe ratée plus courte (en hauteurs de joueur, environ 11 m) : le plus souvent un ballon perdu au duel, à confirmer
POSSIBLE = 0.25     # passe absente de l'analyse principale mais vue par 3 variantes sur 12 : proposée à la relecture
rows = lambda f: list(csv.DictReader(open(f))) if Path(f).exists() else []


class Periode:
    def __init__(self, folder, reponses=()):
        self.reponses = list(reponses)      # (instant, vrai but ?) : réponses données dans la page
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
        merged = []
        for g in sorted(goals, key=lambda g: g["t"]):
            last = merged[-1] if merged else None
            if last and g["t"] - last["t"] < 50 and g["equipe"] == last["equipe"]:      # même célébration, vue plusieurs fois
                if g["vu"] and not last["vu"] and g["t"] - last["t"] < 15:
                    merged[-1] = g
                continue
            merged.append(g)
        # un but n'efface du jeu que s'il est prouvé : l'engagement est vu ensuite, ou l'utilisateur l'a confirmé. S'il y a des passes
        # pendant la « célébration », le jeu continuait : ce n'en était pas une. Entre les deux : question posée dans la page.
        self.goals, self.a_confirmer, self.refuses = [], [], []
        live = [c["origine"] + float(r["depart_s"]) for c in self.chunks for r in rows(c["dir"] / "passes.csv")
                if c["debut"] <= c["origine"] + float(r["depart_s"]) < c["fin"]]
        for g in merged:
            if not self.param["debut"] <= g["t"] < self.param["fin"]:
                continue
            k = next((k for k in sorted(kicks) if g["t"] + 35 < k[0] < g["t"] + 200), None)
            said = next((v for t, v in self.reponses if abs(t - g["t"]) < 10), None)
            playing = sum(g["t"] + 3 < t < g["t"] + 40 for t in live) >= 2
            g["place"], g["reprise"], g["estime"] = (*k, False) if k else (g["t"] + 75, g["t"] + 80, True)
            if said is not None:
                (self.goals if said else self.refuses).append(g)
            elif k and not playing:
                self.goals.append(g)
            elif playing and not k:
                self.refuses.append(g)
            else:
                self.a_confirmer.append(g)
        # joueurs replacés alors qu'aucun but n'a été reconnu : à montrer à l'utilisateur (coup d'envoi, ou but manqué)
        self.other_kicks = []
        for k in sorted(kicks):
            if not any(g["t"] < k[0] < g["reprise"] + 30 for g in self.goals) and (not self.other_kicks or k[0] - self.other_kicks[-1] > 40):
                self.other_kicks.append(k[0])

    def stopped(self, t):
        return any(g["t"] + 0.6 < t < g["reprise"] for g in self.goals)

    def _actions(self):
        """actions de la période : (instant, colonnes comptées, numéro ou '', équipe)."""
        out, self.fragiles = [], []
        for c in self.chunks:
            own = lambda t: c["debut"] <= t < c["fin"]
            solid = {(r["depart_s"], r["de"]): float(r["accord"]) for r in rows(c["dir"] / "accord.csv") if r["retenue"] == "1"}
            for r in rows(c["dir"] / "passes.csv"):
                t = c["origine"] + float(r["depart_s"])
                if own(t) and not self.stopped(t):
                    out.append(dict(t=t, quoi=["passes_tentees"] + (["passes_reussies"] if r["resultat"] == "reussie" else []), n=r["de"], equipe=r["equipe_de"],
                                    vers=r["a"] if r["a"].isdigit() else "", duel=r["resultat"] == "ratee" and float(r["trajet_h"]) < COURTE,
                                    sur=solid.get((r["depart_s"], r["de"]), 1.0) >= SUR and not (r["resultat"] == "ratee" and float(r["trajet_h"]) < COURTE)))
            for r in rows(c["dir"] / "defense.csv"):
                t = c["origine"] + float(r["seconde"])
                col = {"tacle": "tacles", "interception": "interceptions_recuperations", "gardien": "actions_gardien"}.get(r["type"])
                if col and own(t) and not any(g["t"] < t < g["reprise"] for g in self.goals):
                    out.append(dict(t=t, quoi=[col], n=r["joueur"], equipe=r["equipe"]))
            for r in rows(c["dir"] / "tirs.csv"):
                t = c["origine"] + float(r["t"])
                real = r["resultat"] != "but" or (r["preuve"] == "tir vu" and not any(abs(g["t"] - t) < 50 for g in self.goals))
                if real and own(t) and not any(g["t"] - 1 < t < g["reprise"] for g in self.goals):
                    out.append(dict(t=t, quoi=["tirs"], n=r["joueur"], equipe=r["equipe"]))
        for g in self.goals:        # la dernière passe avant un but marqué par un coéquipier est arrivée à destination
            last = max((e for e in out if e["quoi"][0] == "passes_tentees" and g["t"] - 4 < e["t"] < g["t"] + 0.5), key=lambda e: e["t"], default=None)
            if last and last["equipe"] == g["equipe"] and g["joueur"] and last["n"] != g["joueur"]:
                last["quoi"], last["sur"] = ["passes_tentees", "passes_reussies"], True
        self.fragiles = [e for e in out if not e.get("sur", True)]      # non comptées, proposées à la relecture
        out = [e for e in out if e.get("sur", True)]
        for g in self.goals:
            out.append(dict(t=g["t"], quoi=["tirs", "buts"], n=g["joueur"], equipe=g["equipe"]))
        # un même gain daté différemment par les deux morceaux d'une couture : même équipe et même joueur à moins de 3 s, sans action adverse entre
        gain = ("tacles", "interceptions_recuperations", "actions_gardien")
        seams = [c["debut"] for c in self.chunks[1:]]
        D = sorted((e for e in out if e["quoi"][0] in gain), key=lambda e: e["t"])
        for p, q in zip(D, D[1:]):
            if p["n"] == q["n"] and p["equipe"] == q["equipe"] and q["t"] - p["t"] < 3 and any(p["t"] < s <= q["t"] for s in seams) \
                    and not any(p["t"] < e["t"] < q["t"] and e["equipe"] != p["equipe"] for e in out):
                out.remove(q)
        self.actions = []
        for e in sorted(out, key=lambda e: e["t"]):
            e["n"] = e["n"] if e["n"].isdigit() and 1 <= int(e["n"]) <= 22 else ""
            if any(e["t"] - q["t"] < 0.4 and q["quoi"][0] == e["quoi"][0] and q["equipe"] == e["equipe"] and q["n"] == e["n"] for q in self.actions[-6:]):
                continue        # même action, de part et d'autre d'une couture
            self.actions.append(e)

    def pistes(self):
        """(instant, raison, numéro ou '', équipe ou '') : moments où une action a pu être manquée. Jamais comptés, proposés à la relecture."""
        why = dict(incertaine="échange incertain", non_prouvee="ballon non vu entre les deux joueurs", courte="passe très courte ?", duel="duel ou passe ratée ?",
                   hors_terrain="joueur hors du terrain", tireur_inconnu="tireur non vu", sortie="ballon envoyé dehors", jeu_arrete="jeu arrêté ?")
        out = [(g["reprise"], "passe d'engagement", "", g["equipe"] and OTHER[g["equipe"]]) for g in self.goals if g["reprise"] < self.param["fin"]]
        out += [(e["t"], "passe ratée ou duel" if e["duel"] else "passe fragile", e["n"], e["equipe"]) for e in self.fragiles]
        for c in self.chunks:
            L = [(float(r["depart_s"]), why[r["resultat"]], r["de"], r["equipe_de"]) for r in rows(c["dir"] / "ecartees.csv") if r["resultat"] in why]
            L += [(float(r["depart_s"]), "passe possible", r["de"], r["equipe_de"]) for r in rows(c["dir"] / "accord.csv")
                  if r["retenue"] == "0" and float(r["accord"]) >= POSSIBLE]
            L += [(float(r["reprise_s"]), "remise en jeu", "", r["equipe_remise"]) for r in rows(c["dir"] / "arrets.csv") if r["reprise_s"]]
            hole = None
            for r in rows(c["dir"] / "ball.csv") + [dict(frame=1e9, etat="fin")]:
                t = float(r["frame"]) / FPS
                if r["etat"] in ("detectee", "fin"):
                    back = min(t, c["fin"] - c["origine"] - 0.01)        # signalé quand le ballon réapparaît : tout le trou a défilé
                    if hole is not None and back - hole >= 1.5:
                        L.append((back, f"ballon non vu pendant {back - hole:.0f} s", "", ""))
                    hole = None
                elif hole is None:
                    hole = t
            out += [(c["origine"] + t, *q) for t, *q in L if c["debut"] <= c["origine"] + t < c["fin"] and not self.stopped(c["origine"] + t)]
        return sorted(out)

    def boxes(self, c):
        out = defaultdict(dict)
        for r in rows(c["dir"] / "positions22.csv"):
            out[int(r["frame"])][r["numero"]] = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        return out

    def doubts(self):
        """(début, fin, numéros) des moments où des coéquipiers ont pu échanger leurs numéros, regroupés en épisodes, hors jeu effacé."""
        if hasattr(self, "_doubts"):
            return self._doubts
        raw = []
        for c in self.chunks:
            link = c["dir"] / "liaison.json"
            if link.exists():
                raw += [(c["debut"], c["debut"] + 0.1, {int(n)}) for n in json.loads(link.read_text())["incertains"]]
            raw += [(c["origine"] + a, c["origine"] + b, {n, m}) for a, b, n, m, _k in doutes.doubts(c["dir"]) if c["debut"] <= c["origine"] + b < c["fin"]]
        eps = []
        for a, b, who in sorted(raw, key=lambda d: d[1]):
            if self.stopped(b):
                continue
            e = eps[-1] if eps and b - eps[-1]["fin"] < 3 and b - eps[-1]["premier"] < 9 else None
            if e:
                e["fin"], e["qui"] = b, e["qui"] | who
            else:
                eps.append(dict(premier=b, fin=b, qui=set(who)))
        self._doubts = [(e["premier"], e["fin"], sorted(map(str, e["qui"]), key=int)) for e in eps]
        return self._doubts
