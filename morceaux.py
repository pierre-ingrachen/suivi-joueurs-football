"""Traite une longue période du match par morceaux d'une minute, avec reprise après coupure.

Usage : morceaux.py VIDEO SORTIE --debut S --fin S [--sauvegarde DOSSIER] [--video]
Chaque morceau commence 6 s avant sa minute et finit 8 s après : sans cet élan, les passes proches de la coupure sont manquées. Ces
secondes, traitées deux fois, servent aussi à garder les mêmes numéros (relier.py). Une action n'est comptée que dans le morceau de sa minute.
--sauvegarde : copie les résultats au fur et à mesure (Drive). Relancer la même commande reprend là où le calcul s'est arrêté ; la détection,
de loin la plus longue, est gardée dès qu'elle est faite, même si le reste du morceau ne l'est pas.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
MODEL = HERE / "finetuning" / "yolo11l_foot_v2.pt"
ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("sortie")
ap.add_argument("--debut", type=int, required=True)
ap.add_argument("--fin", type=int, required=True)
ap.add_argument("--pas", type=int, default=60)
ap.add_argument("--avant", type=int, default=6, help="élan (s, nombre pair) : avec 2 s, les passes du début de chaque minute sont souvent manquées")
ap.add_argument("--apres", type=int, default=8)
ap.add_argument("--sauvegarde")
ap.add_argument("--video", dest="rendu", action="store_true", help="garde une vidéo de contrôle par morceau")
a = ap.parse_args()
if a.avant % 2 or a.pas % 2:
    sys.exit("--avant et --pas doivent être pairs : sinon deux morceaux voisins ne traitent pas les mêmes images")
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


STOP = threading.Event()
SAY = threading.Lock()


def run(D, name, *cmd, secours=None):
    """lance une étape une seule fois ; son journal reste dans le dossier du morceau. secours : commande essayée si la première échoue."""
    mark = D / f"{name}.ok"
    if mark.exists():
        return
    if STOP.is_set():
        raise RuntimeError("arrêté : une autre étape a échoué")
    t0 = time.time()
    with open(D / f"{name}.log", "w") as log:
        code = subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONHASHSEED": "0"}).returncode      # égalités départagées toujours pareil : même calcul, même résultat
    if code and secours:
        return run(D, name, *secours)
    if code:
        STOP.set()
        with SAY:
            print((D / f"{name}.log").read_text()[-3000:])
        raise RuntimeError(f"ECHEC de l'étape {name} dans {D}")
    mark.write_text(str(round(time.time() - t0, 1)))
    with SAY:
        print(f"   {D.name} {name:10} {time.time() - t0:6.0f} s", flush=True)


chunks = []
t = a.debut
while t < a.fin:
    end = min(t + a.pas, a.fin)
    chunks.append((max(0, t - a.avant), t, end))
    t = end
py = sys.executable
clock = time.time()
video = Path(a.video).resolve()
DETECT = ("raw.csv", "det.csv", "ball_raw.csv", "meta.json", "suivi.ok")     # le calcul long : gardé sur le Drive dès qu'il est fait


def folder(t):
    return (OUT / f"m{t // 60:03d}_{t % 60:02d}").resolve()


def restore(t):
    """reprend sur le Drive ce qui a déjà été calculé pour ce morceau ; True s'il est terminé."""
    D = folder(t)
    if SAVE and not (D / "fini.ok").exists():
        old = SAVE / D.name
        if (old / "fini.ok").exists():
            shutil.copytree(old, D, dirs_exist_ok=True)
        elif (old / "suivi.ok").exists() and not (D / "suivi.ok").exists():
            D.mkdir(exist_ok=True)
            for f in DETECT:                                                 # suivi.ok en dernier
                shutil.copy(old / f, D / f)
    return (D / "fini.ok").exists()


def detection(start, t, end):
    """chaîne 1, carte graphique : découpe de la vidéo, joueurs et ballon en un seul passage du réseau."""
    D = folder(t)
    D.mkdir(exist_ok=True)
    clip = D / "extrait.mp4"
    cut = ["ffmpeg", "-v", "error", "-y", "-ss", start, "-i", video, "-frames:v", (end + a.apres - start) * 25, "-an"]
    slow = [*cut, "-c:v", "libx264", "-preset", "veryfast", "-crf", 12, clip]
    if shutil.which("nvidia-smi"):      # la carte graphique encode bien plus vite que les 2 cœurs de Colab
        run(D, "decoupe", *cut, "-c:v", "h264_nvenc", "-rc", "vbr", "-cq", 14, "-b:v", 0, clip, secours=slow)
    else:
        run(D, "decoupe", *slow)
    run(D, "suivi", py, "track_raw.py", clip, "--model", MODEL, "--out", D, "--tracker", "botsort_foot.yaml", "--conf", 0.1, "--stride", 2, "--balle", 0.01)
    if SAVE and not (SAVE / D.name / "suivi.ok").exists():
        (SAVE / D.name).mkdir(exist_ok=True)
        for f in DETECT:
            shutil.copy(D / f, SAVE / D.name / f)


def joueurs(k, ready):
    """chaîne 2, dans l'ordre du match : rôles, équipes et numéros, raccordés à ceux du morceau précédent."""
    ready.result()
    start, t, _end = chunks[k]
    D, clip = folder(t), folder(t) / "extrait.mp4"
    run(D, "joueurs", py, "completer.py", D)
    run(D, "regles", py, "postprocess.py", clip, D, "--colors", "match_colors.json", "--no-video")
    if k:
        run(D, "numeros0", py, "suivi22.py", clip, D, "--no-video")
        run(D, "raccord", py, "relier.py", folder(chunks[k - 1][1]), D, "--decalage", start - chunks[k - 1][0], "--couture", t - start)
    run(D, "numeros", py, "suivi22.py", clip, D)


def actions(k, ready):
    """chaîne 3 : trajectoire du ballon, puis passes, tirs et actions défensives."""
    ready.result()
    start, t, end = chunks[k]
    D, clip = folder(t), folder(t) / "extrait.mp4"
    run(D, "balle1", py, "track_ball.py", D, "--no-video")
    if not (D / "recadrage.ok").exists():
        (D / "ball_raw_refine.csv").unlink(missing_ok=True)      # le recadrage ajoute à ce fichier
    run(D, "recadrage", py, "ball_detect.py", clip, D, "--model", MODEL, "--refine")
    run(D, "verif", py, "ball_verif.py", clip, D)
    run(D, "balle2", py, "track_ball.py", D, "--verif", *([] if a.rendu else ["--no-video"]))
    run(D, "passes0", py, "passes.py", D, "--garder")
    run(D, "cage", py, "cage.py", D)
    run(D, "tirs", py, "tirs.py", D, "--engagement")
    run(D, "passes", py, "passes.py", D, "--garder", *(["--video"] if a.rendu else []))
    run(D, "accord", py, "accord.py", D)
    run(D, "defense", py, "defense.py", D, "--garder", *(["--video"] if a.rendu else []))
    (D / "morceau.json").write_text(json.dumps(dict(nom=D.name, origine=start, debut=t, fin=end)))
    for f in ("extrait.mp4", "tracking.mp4", "ball_tracking.mp4", "passes_tracking.mp4"):
        (D / f).unlink(missing_ok=True)
    if SAVE:
        shutil.copytree(D, SAVE / D.name, dirs_exist_ok=True)
        (SAVE / D.name / "fini.ok").write_text("")       # écrit en dernier : un morceau à moitié copié sera refait
    (D / "fini.ok").write_text("")
    with SAY:
        done.append(D.name)
        spent = time.time() - clock
        print(f"[{len(old) + len(done)}/{len(chunks)}] {D.name} terminé ; {spent / 60:.0f} min écoulées, "
              f"reste environ {spent / len(done) * (len(chunks) - len(old) - len(done)) / 60:.0f} min", flush=True)


# Trois chaînes avancent en même temps, sur des minutes différentes : la carte graphique n'attend pas le processeur. Chaque étape lit les
# mêmes fichiers et donne les mêmes résultats que l'une après l'autre.
done = []
old = [k for k, (_s, t, _e) in enumerate(chunks) if restore(t)]
if old:
    print(f"{len(old)} morceau(x) déjà fait(s)", flush=True)
lanes = [ThreadPoolExecutor(1) for _ in range(3)]
jobs = []
for k, c in enumerate(chunks):
    if k not in old:
        d = lanes[0].submit(detection, *c)
        j = lanes[1].submit(joueurs, k, d)
        jobs += [d, j, lanes[2].submit(actions, k, j)]
errors = [e for e in (q.exception() for q in jobs) if e]
if errors:
    sys.exit(next((str(e) for e in errors if "ECHEC" in str(e)), repr(errors[0])) + "\nRelancer la même commande reprend là où le calcul s'est arrêté.")
print(f"terminé en {(time.time() - clock) / 60:.1f} min")
