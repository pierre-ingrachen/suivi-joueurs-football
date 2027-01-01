"""Feuille de statistiques par joueur, à partir des morceaux calculés et des noms cliqués dans la page d'annotation.

Usage : feuille.py SORTIE ANNOTATIONS.json --joueurs joueurs.json --out feuille.csv
Un nom donné à un coup d'envoi vaut jusqu'au but suivant. Un nom corrigé lors d'un contrôle (méthode 2) vaut depuis le dernier moment
douteux de ce joueur (croisement, disparition), ou à défaut depuis le milieu de l'intervalle entre les deux contrôles.
ANNOTATIONS.json peut aussi être l'export de la page de relecture (relecture.py) : la feuille compte alors les actions relues.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict

from periode import Periode

COLS = ["passes_tentees", "passes_reussies", "tacles", "interceptions_recuperations", "tirs", "buts", "actions_gardien"]
UNKNOWN = "(non identifié)"
# nom d'une action dans la page de relecture -> colonnes de la feuille
QUOI = dict(passe_reussie=["passes_tentees", "passes_reussies"], passe_ratee=["passes_tentees"], tacle=["tacles"], recuperation=["interceptions_recuperations"],
            tir=["tirs"], but=["tirs", "buts"], gardien=["actions_gardien"])


def timeline(points, doubts, keepers, squad):
    """numéro -> [(à partir de t, nom)]"""
    out = defaultdict(list)
    prev_t = None
    for p in sorted(points, key=lambda p: p["t"]):
        fresh = p["type"] not in ("controle", "doute")
        names = {n: v or UNKNOWN for n, v in p["noms"].items() if v or not fresh}
        if fresh:
            # tous replacés : les numéros non cliqués gardent leur ancien nom s'il est libre ; dernier nom et dernier numéro vont ensemble
            for lo, team in ((1, "equipe_1"), (11, "equipe_2")):
                ids = [str(i) for i in range(lo, lo + 10)]
                taken = {names[i] for i in ids if i in names}
                for i in ids:
                    old = out[i][-1][1] if out[i] else None
                    if i not in names and old and old != UNKNOWN and old not in taken:
                        names[i] = old
                        taken.add(old)
                rest, free = [i for i in ids if i not in names], [s for s in squad[team] if s not in taken]
                if len(rest) == 1 and len(free) == 1:
                    names[rest[0]] = free[0]
                for i in ids:
                    names.setdefault(i, UNKNOWN)
        for n, name in names.items():
            if out[n] and out[n][-1][1] == name:
                continue
            t = p.get("depuis", p["t"])
            if p["type"] == "doute":
                t = p["depuis"]
            elif not fresh and prev_t is not None:
                near = [d for d, _fin, who in doubts if prev_t < d <= p["t"] and n in who]
                t = near[-1] if near else (prev_t + p["t"]) / 2
            out[n].append((t, name))
        prev_t = p["t"]
    out.update(keepers)
    return out


def name_at(line, n, t):
    got = line.get(n)
    if not got:
        return UNKNOWN
    return next((name for since, name in reversed(got) if since <= t), got[0][1])


def named(folder, notes, players):
    """(période, numéro -> noms dans le temps) d'après les clics de la page d'annotation."""
    P = Periode(folder, notes.get("buts", []))
    squad = {t: [j["nom"] for j in players[t]["joueurs"] if j["poste"] != "G"] for t in ("equipe_1", "equipe_2")}
    keep = {t: next(j["nom"] for j in players[t]["joueurs"] if j["poste"] == "G") for t in squad}
    keepers = {"21": [(-1, keep[P.left])], "22": [(-1, keep[P.right])]}
    points = []
    for p in map(dict, notes["points"]):
        if p["type"] == "engagement":
            g = [g["t"] for g in P.goals if g["t"] < p["t"] < g["t"] + 200]
            if g:           # compte depuis le but : rien n'est compté entre les deux
                p["depuis"] = g[-1] + 0.6
            elif notes["methode"] == 1:
                continue    # engagement demandé pour un faux but : la méthode 1 ne connaît que les vrais coups d'envoi
            else:
                p["type"] = "controle"
        points.append(p)
    return P, timeline(points, P.doubts(), keepers, squad)


def sheet(folder, notes, players):
    if "actions" in notes:          # actions relues une par une dans la page de relecture (relecture.py) : elles remplacent celles du calcul
        P, line = Periode(folder), {}
        actions = [dict(t=e["t"], quoi=QUOI[e["quoi"]], n="", nom=e["nom"] or UNKNOWN, equipe=e["equipe"]) for e in notes["actions"]]
    else:
        P, line = named(folder, notes, players)
        actions = P.actions
    total, detail = defaultdict(Counter), []
    for e in actions:
        name = e["nom"] if "nom" in e else name_at(line, e["n"], e["t"]) if e["n"] else UNKNOWN
        for q in e["quoi"]:
            total[e["equipe"], name][q] += 1
        detail.append([round(e["t"], 2), e["quoi"][-1] if e["quoi"][0] != "passes_tentees" else "passe " + ("reussie" if len(e["quoi"]) > 1 else "ratee"), e["n"], name, players[e["equipe"]]["nom"]])
    table = []
    for t in ("equipe_1", "equipe_2"):
        names = [j["nom"] for j in players[t]["joueurs"]]
        names += sorted({n for (q, n) in total if q == t and n not in names and n != UNKNOWN}) + [UNKNOWN]
        for n in names:
            table.append([players[t]["nom"], n] + [total[t, n][c] for c in COLS])
        table.append([players[t]["nom"], "TOTAL"] + [sum(total[t, n][c] for n in names) for c in COLS])
    return P, table, detail


def write(path, head, body):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(head)
        w.writerows(body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sortie")
    ap.add_argument("annotations")
    ap.add_argument("--joueurs", default="joueurs.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P, table, detail = sheet(a.sortie, json.load(open(a.annotations)), json.load(open(a.joueurs)))
    write(a.out, ["equipe", "joueur"] + COLS, table)
    write(a.out.replace(".csv", "_detail.csv"), ["t_video_s", "action", "numero", "joueur", "equipe"], detail)
    clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
    for g in P.goals:
        print("but à", clock(g["t"]), "; reprise à", clock(g["reprise"]), "(estimée : engagement non reconnu)" if g["estime"] else "")
    if P.trous:
        print("ATTENTION, périodes non calculées :", P.trous)
    print("écrit :", a.out)
