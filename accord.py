"""Solidité des passes trouvées : la même analyse est refaite avec des réglages voisins, et on compte combien de fois chaque passe revient.

Usage : accord.py DOSSIER      (après passes.py ; aucun nouveau calcul sur les images)
Sortie : DOSSIER/accord.csv, une ligne par passe : celles de passes.csv (retenue = 1) avec leur accord (0 à 1), et celles que seules des
variantes trouvent (retenue = 0). periode.py ne compte pas une passe fragile, il la propose à la relecture, comme les passes des variantes.

Un réglage seul ne fait pas mieux qu'un autre : les erreurs changent de place. Une passe qui disparaît quand on bouge un peu les réglages
repose donc sur un détail (ballon mal vu, joueur au contact) ; une passe bien visible revient toujours.
"""
import argparse
import csv
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# réglages de passes.py que l'on fait varier, autour de leur valeur par défaut
CENTRE = dict(prise=4, rebond=7, cache=3, corps=0.25, vol=1, lisse=0.08, courbe=3, reste=0.6, proche=0.3)
TIRAGES = [k for k in range(18) if k % 3 != 2]      # douze variantes, toujours les mêmes d'une exécution à l'autre
ECART = (0.65, 1.45)
MEME = 0.9          # secondes entre deux départs de la même passe
SORTIES = {"passes.csv", "passes_joueurs.csv", "possessions.csv", "arrets.csv", "ecartees.csv", "accord.csv"}


def reglages(k):
    g = random.Random(1000 + k)
    return [f"--{n}={v * g.uniform(*ECART):.3f}" for n, v in CENTRE.items()]


def lire(f):
    return [dict(r, t=float(r["depart_s"])) for r in csv.DictReader(open(f))]


def variante(D, k):
    """passes trouvées avec les réglages k, calculées dans un dossier provisoire : les fichiers de DOSSIER ne sont pas touchés."""
    with tempfile.TemporaryDirectory() as tmp:
        for f in D.iterdir():
            if f.is_file() and f.name not in SORTIES:
                if f.suffix == ".json":
                    shutil.copy(f, tmp)         # touche.json et but.json peuvent être réécrits
                elif f.suffix in (".csv", ".npy", ".mp4"):
                    os.symlink(f.resolve(), Path(tmp) / f.name)
        p = subprocess.run([sys.executable, str(Path(__file__).parent / "passes.py"), tmp, "--garder", *reglages(k)], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"variante {k} : {p.stderr[-800:]}")
        return lire(Path(tmp) / "passes.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    a = ap.parse_args()
    D = Path(a.folder)
    with ThreadPoolExecutor(min(4, os.cpu_count() or 2)) as pool:
        V = list(pool.map(lambda k: variante(D, k), TIRAGES))
    base = lire(D / "passes.csv")
    out = []
    for r in base:
        n = sum(any(q["de"] == r["de"] and q["equipe_de"] == r["equipe_de"] and abs(q["t"] - r["t"]) <= MEME for q in L) for L in V)
        out.append(dict(r, retenue=1, accord=round(n / len(V), 2)))
    groups = []
    for k, L in enumerate(V):
        for q in L:
            if any(r["equipe_de"] == q["equipe_de"] and abs(r["t"] - q["t"]) <= MEME for r in base):
                continue
            g = next((g for g in groups if g[0][1]["de"] == q["de"] and g[0][1]["equipe_de"] == q["equipe_de"] and abs(g[0][1]["t"] - q["t"]) <= MEME), None)
            g.append((k, q)) if g else groups.append([(k, q)])
    for g in groups:
        mid = statistics.median_low(q["t"] for _k, q in g)
        out.append(dict(next(q for _k, q in g if q["t"] == mid), retenue=0, accord=round(len({k for k, _q in g}) / len(V), 2)))
    with open(D / "accord.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["depart_s", "de", "equipe_de", "a", "equipe_a", "resultat", "retenue", "accord"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: r["t"]))
    print(f"{len(base)} passes, dont {sum(r['retenue'] and r['accord'] < 0.9 for r in out)} fragiles ; {sum(not r['retenue'] for r in out)} autres vues par des variantes seulement")
