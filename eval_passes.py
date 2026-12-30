"""Compare passes.csv à une liste vérifiée à l'oeil. Usage : eval_passes.py DOSSIER reference/passes_X.csv [--tol 1.0]
Une passe est juste si l'instant de départ (à --tol s près), le passeur, le receveur et le résultat concordent."""
import argparse
import csv

ap = argparse.ArgumentParser()
ap.add_argument("folder"); ap.add_argument("reference"); ap.add_argument("--tol", type=float, default=1.0)
a = ap.parse_args()
got = list(csv.DictReader(open(f"{a.folder}/passes.csv")))
want = list(csv.DictReader(open(a.reference)))
key = lambda r: (r["de"], r["a"], r["resultat"])
free, ok, miss = list(got), 0, []
for w in want:
    hit = [g for g in free if key(g) == key(w) and abs(float(g["depart_s"]) - float(w["seconde"])) <= a.tol]
    if hit:
        free.remove(hit[0])
        ok += 1
    else:
        miss.append(f"{w['seconde']}s {w['de']}->{w['a']} {w['resultat']}")
print(f"justes {ok}/{len(want)} ; fausses {len(free)}")
print("  manquées :", ", ".join(miss) or "-")
print("  en trop  :", ", ".join(f"{g['depart_s']}s {g['de']}->{g['a']} {g['resultat']}" for g in free) or "-")
