"""Compare defense.csv à une liste vérifiée à l'oeil. Usage : eval_defense.py DOSSIER reference/defense_X.csv [--tol 1.5]
Une action est juste si l'instant (à --tol s près), le type, le joueur et l'équipe concordent. « partiel » : bonne équipe au bon
moment, mais joueur ou type faux. Les changements par arrêt de jeu ou incertains (types arret, incertain) ne sont pas des actions et ne comptent pas."""
import argparse
import csv

ap = argparse.ArgumentParser()
ap.add_argument("folder"); ap.add_argument("reference"); ap.add_argument("--tol", type=float, default=1.5)
a = ap.parse_args()
free = [r for r in csv.DictReader(open(f"{a.folder}/defense.csv")) if r["type"] not in ("arret", "incertain")]
want = list(csv.DictReader(open(a.reference)))
show = lambda r: f"{r['seconde']}s {r['type']} {r['joueur']}"
ok, part, miss = 0, [], []
for full in (True, False):
    left = []
    for w in want if full else miss:
        hit = [g for g in free if g["equipe"] == w["equipe"] and abs(float(g["seconde"]) - float(w["seconde"])) <= a.tol
               and (not full or (g["type"], g["joueur"]) == (w["type"], w["joueur"]))]
        if hit:
            free.remove(hit[0])
            ok += full
            if not full:
                part.append(f"{show(w)} -> {show(hit[0])}")
        else:
            left.append(w)
    miss = left
print(f"justes {ok}/{len(want)} ; partielles {len(part)} ; manquées {len(miss)} ; en trop {len(free)}")
for name, v in (("partielles", part), ("manquées", [show(w) for w in miss]), ("en trop", [show(g) for g in free])):
    if v:
        print(f"  {name} : " + ", ".join(v))
