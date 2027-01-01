"""Compare une feuille calculée à la feuille officielle, par équipe, par joueur, puis action par action.

Usage : comparer.py OFFICIELLE.csv FEUILLE.csv [FEUILLE.csv ...]      (les fichiers _detail.csv voisins sont lus aussi)
Écrit à côté de chaque feuille : X_par_joueur.csv et X_actions.csv. Une action calculée et une action officielle sont la même si elles sont de
la même équipe, du même genre (passe, défense, tir) et à moins de 2 s (3 s en défense) ; l'ordre dans le temps est respecté.
"""
import csv
import sys
from collections import Counter

NOMS = ["Passes tentées", "Passes réussies", "Tacles", "Interceptions / récup.", "Tirs", "Buts", "Gardien"]
GENRE = {"passe reussie": "passe", "passe ratee": "passe", "tacles": "défense", "interceptions_recuperations": "défense", "actions_gardien": "défense",
         "tirs": "tir", "buts": "tir"}
TITRE = {"passe reussie": "passe réussie", "passe ratee": "passe ratée", "tacles": "tacle", "interceptions_recuperations": "interception / récup.",
         "actions_gardien": "action du gardien", "tirs": "tir", "buts": "but"}
INCONNU = "(non identifié)"


def load(f):
    r = list(csv.reader(open(f, encoding="utf-8-sig"), delimiter=";"))
    return {(q[0], q[1]): [int(v) for v in q[2:]] for q in r[1:]}


def actions(f):
    f = f.replace(".csv", "_detail.csv")
    return [dict(r, t=float(r["t_video_s"])) for r in csv.DictReader(open(f, encoding="utf-8-sig"), delimiter=";")]


def pair(A, B, tol):
    """paires (i, j) dans l'ordre du temps : le plus d'actions retrouvées, puis le plus de bons joueurs, puis le moins d'écart."""
    n, m = len(A), len(B)
    S = [[(0, 0, 0.0, "")] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            c = [(*S[i + 1][j][:3], "i"), (*S[i][j + 1][:3], "j")]
            d = abs(A[i]["t"] - B[j]["t"])
            if d <= tol:
                k = S[i + 1][j + 1]
                c.append((k[0] + 1, k[1] + (A[i]["joueur"] == B[j]["joueur"]), k[2] - d, "ij"))
            S[i][j] = max(c)
    i = j = 0
    out = []
    while i < n and j < m:
        k = S[i][j][3]
        if k == "ij":
            out.append((i, j))
        i += k != "j"
        j += k != "i"
    return out


def compare(officielle, feuille):
    """(par équipe, par joueur, par action) : trois tableaux, la première ligne de chacun est l'en-tête."""
    ref, got = load(officielle), load(feuille)
    R, G = actions(officielle), actions(feuille)
    lines = []
    for team in dict.fromkeys(q[0] for q in ref):
        for kind, tol in (("passe", 2.0), ("défense", 3.0), ("tir", 2.0)):
            a = [e for e in G if e["equipe"] == team and GENRE[e["action"]] == kind]
            b = [e for e in R if e["equipe"] == team and GENRE[e["action"]] == kind]
            P = pair(a, b, tol)
            for i, j in P:
                u, v = a[i], b[j]
                what = [] if u["joueur"] == v["joueur"] else ["joueur non identifié" if u["joueur"] == INCONNU else "mauvais joueur"]
                what += [] if u["action"] == v["action"] else ["mauvaise issue" if kind == "passe" else "mauvais type"]
                lines.append((v["t"], team, v, u, " + ".join(what) or "juste"))
            lines += [(e["t"], team, e, None, "manquée") for j, e in enumerate(b) if j not in {q[1] for q in P}]
            lines += [(e["t"], team, None, e, "en trop") for i, e in enumerate(a) if i not in {q[0] for q in P}]
    lines.sort(key=lambda q: q[0])
    teams = [["Équipe", "Actions officielles", "Retrouvées", "avec le bon joueur", "entièrement justes", "Manquées", "En trop"]]
    for t in dict.fromkeys(q[0] for q in ref):
        L = [q for q in lines if q[1] == t]
        real = [q for q in L if q[2]]
        hit = [q for q in real if q[3]]
        teams.append([t, len(real), len(hit), sum(q[2]["joueur"] == q[3]["joueur"] for q in hit), sum(q[4] == "juste" for q in L),
                      len(real) - len(hit), sum(q[4] == "en trop" for q in L)])
    cell = lambda x, y: f"{x} / {y}" if x or y else "·"
    table = [["Équipe", "Joueur", *NOMS, "Justes", "Manquées", "Données à un autre", "Reçues à tort"]]
    for q in list(ref) + [q for q in got if q not in ref]:
        x, y = got.get(q, [0] * 7), ref.get(q, [0] * 7)
        if q[1] == INCONNU and not any(x):
            continue
        L = [e for e in lines if e[1] == q[0]]
        c = Counter()
        for _t, _e, off, calc, _s in L:
            me = lambda e: e is not None and (q[1] == "TOTAL" or e["joueur"] == q[1])
            same = off and calc and off["joueur"] == calc["joueur"]
            c["ok"] += bool(same and me(off))
            c["miss"] += bool(me(off) and calc is None)
            c["lost"] += bool(me(off) and calc and not same)
            c["extra"] += bool(me(calc) and not same)
        table.append([*q, *(cell(u, v) for u, v in zip(x, y)), c["ok"], c["miss"], c["lost"], c["extra"]])
    clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
    one = lambda e: (TITRE[e["action"]], e["joueur"]) if e else ("", "")
    acts = [["Instant", "Équipe", "Action officielle", "Joueur officiel", "Action calculée", "Joueur calculé", "Verdict"]]
    acts += [[clock(t), team, *one(off), *one(calc), s] for t, team, off, calc, s in lines]
    return teams, table, acts


def save(feuille, table, acts):
    from feuille import write

    for name, t in (("_par_joueur.csv", table), ("_actions.csv", acts)):
        write(feuille.replace(".csv", name), t[0], t[1:])


def show(t):
    w = [max(len(str(r[i])) for r in t) for i in range(len(t[0]))]
    for k, r in enumerate(t):
        print("  ".join(str(v).ljust(n) for v, n in zip(r, w)).rstrip())
        if not k:
            print("  ".join("-" * n for n in w))


if __name__ == "__main__":
    for f in sys.argv[2:]:
        T = compare(sys.argv[1], f)
        save(f, *T[1:])
        print(f"\n=== {f}      (dans les cases : calculé / officiel)")
        for t in T:
            print()
            show(t)
