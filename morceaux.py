"""Traite une longue période du match par morceaux d'une minute, avec reprise après coupure.

Usage : morceaux.py VIDEO SORTIE --debut S --fin S [--sauvegarde DOSSIER] [--video]
Chaque morceau commence 2 s avant sa minute et finit 10 s après (il faut ce délai pour reconnaître une célébration) ; ces secondes,
traitées deux fois, servent à garder les mêmes numéros (relier.py). Une action n'est comptée que dans le morceau de sa minute.
--sauvegarde : copie les résultats au fur et à mesure (Drive). Relancer la même commande reprend au premier morceau manquant.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
MODEL = HERE / "finetuning" / "yolo11l_foot_v2.pt"
ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("sortie")
ap.add_argument("--debut", type=int, required=True)
ap.add_argument("--fin", type=int, required=True)
ap.add_argument("--pas", type=int, default=60)
ap.add_argument("--avant", type=int, default=2)
ap.add_argument("--apres", type=int, default=10)
ap.add_argument("--sauvegarde")
ap.add_argument("--video", dest="rendu", action="store_true", help="garde une vidéo de contrôle par morceau")
a = ap.parse_args()
OUT = Path(a.sortie)
OUT.mkdir(parents=True, exist_ok=True)
SAVE = Path(a.sauvegarde) if a.sauvegarde else None
param = dict(debut=a.debut, fin=a.fin, pas=a.pas, avant=a.avant, apres=a.apres)
for d in filter(None, (OUT, SAVE)):
    d.mkdir(parents=True, exist_ok=True)
    old = d / "parametres.json"
    if old.exists() and json.loads(old.read_text()) != param:
        sys.exit(f"{d} contient un calcul fait avec d'autres bornes : choisir un autre nom de dossier")
    old.write_text(json.dumps(param))


def run(D, name, *cmd):
    """lance une étape une seule fois ; son journal reste dans le dossier du morceau."""
    mark = D / f"{name}.ok"
    if mark.exists():
        return
    t0 = time.time()
    with open(D / f"{name}.log", "w") as log:
        code = subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        print((D / f"{name}.log").read_text()[-3000:])
        sys.exit(f"ECHEC de l'étape {name} dans {D}")
    mark.write_text(str(round(time.time() - t0, 1)))
    print(f"   {name:10} {time.time() - t0:6.0f} s", flush=True)


chunks = []
t = a.debut
while t < a.fin:
    end = min(t + a.pas, a.fin)
    chunks.append((max(0, t - a.avant), t, end))
    t = end
py = sys.executable
prev = None
clock = time.time()
video = Path(a.video).resolve()
for k, (start, t, end) in enumerate(chunks):
    name = f"m{t // 60:03d}_{t % 60:02d}"
    D = (OUT / name).resolve()
    if SAVE and (SAVE / name / "fini.ok").exists() and not (D / "fini.ok").exists():
        shutil.copytree(SAVE / name, D, dirs_exist_ok=True)
    if (D / "fini.ok").exists():
        print(f"[{k + 1}/{len(chunks)}] {name} déjà fait", flush=True)
        prev = (D, start)
        continue
    print(f"[{k + 1}/{len(chunks)}] {name} : {t // 60}:{t % 60:02d} à {end // 60}:{end % 60:02d}", flush=True)
    t0 = time.time()
    D.mkdir(exist_ok=True)
    clip = D / "extrait.mp4"
    length = end + a.apres - start
    run(D, "decoupe", "ffmpeg", "-v", "error", "-y", "-ss", start, "-i", video, "-frames:v", length * 25, "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", 12, clip)
    run(D, "suivi", py, "track_raw.py", clip, "--model", MODEL, "--out", D, "--tracker", "botsort_foot.yaml", "--conf", 0.1, "--stride", 2)
    run(D, "joueurs", py, "completer.py", D)
    run(D, "regles", py, "postprocess.py", clip, D, "--colors", "match_colors.json", "--no-video")
    if prev:
        run(D, "numeros0", py, "suivi22.py", clip, D, "--no-video")
        run(D, "raccord", py, "relier.py", prev[0], D, "--decalage", start - prev[1], "--couture", t - start)
    run(D, "numeros", py, "suivi22.py", clip, D)
    run(D, "balle", py, "ball_detect.py", clip, D, "--model", MODEL)
    run(D, "balle1", py, "track_ball.py", D, "--no-video")
    if not (D / "recadrage.ok").exists():
        (D / "ball_raw_refine.csv").unlink(missing_ok=True)      # le recadrage ajoute à ce fichier
    run(D, "recadrage", py, "ball_detect.py", clip, D, "--model", MODEL, "--refine")
    run(D, "verif", py, "ball_verif.py", clip, D)
    run(D, "balle2", py, "track_ball.py", D, "--verif", *([] if a.rendu else ["--no-video"]))
    run(D, "passes0", py, "passes.py", D)
    run(D, "cage", py, "cage.py", D)
    run(D, "tirs", py, "tirs.py", D, "--engagement")
    run(D, "passes", py, "passes.py", D, *(["--video"] if a.rendu else []))
    run(D, "defense", py, "defense.py", D, *(["--video"] if a.rendu else []))
    (D / "morceau.json").write_text(json.dumps(dict(nom=name, origine=start, debut=t, fin=end)))
    for f in ("extrait.mp4", "tracking.mp4", "ball_tracking.mp4", "passes_tracking.mp4"):
        (D / f).unlink(missing_ok=True)
    if SAVE:
        shutil.copytree(D, SAVE / name, dirs_exist_ok=True)
        (SAVE / name / "fini.ok").write_text("")       # écrit en dernier : un morceau à moitié copié sera refait
    (D / "fini.ok").write_text("")
    spent = time.time() - t0
    left = (len(chunks) - k - 1) * spent
    print(f"   morceau fait en {spent / 60:.1f} min ; reste environ {left / 60:.0f} min", flush=True)
    prev = (D, start)
print(f"terminé en {(time.time() - clock) / 60:.1f} min")
