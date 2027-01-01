#!/bin/sh
# Prépare drive_foot/, à glisser tel quel dans « Mon Drive » : notebook, code, modèles, vidéo. Usage : sh preparer_drive.sh
set -e
cd "$(dirname "$0")"
[ -n "$PY" ] || PY="../TP2-20261201/.venv/bin/python"
O=drive_foot; C=$O/code3
mkdir -p $C/finetuning $C/officiel $O/resultats
cp analyse_match.ipynb $O/analyse_match_3.ipynb
cp morceaux.py relier.py periode.py doutes.py annotation.py annotation_modele.html relecture.py relecture_modele.html feuille.py comparer.py joueurs.json joueurs_81m00.json match_colors.json botsort_foot.yaml \
   track_raw.py completer.py postprocess.py colors.py suivi22.py ball_detect.py ball_verif.py track_ball.py marques.py passes.py accord.py touche.py but.py \
   cage.py cote.py tirs.py defense.py $C/
cp finetuning/yolo11l_foot_v2.pt finetuning/ballon_verif.pt $C/finetuning/
for p in "0 900 joueurs.json" "1140 1440 joueurs.json" "10 2860 joueurs.json" "4860 5100 joueurs_81m00.json"; do set -- $p; "$PY" feuille_officielle.py $1 $2 --joueurs $3 --out $C/officiel/feuille_officielle_$1_$2.csv; done
[ -f $O/match.mp4 ] || ln *Tactical*.mp4 $O/match.mp4      # même fichier sur le disque : ne prend pas de place en plus
du -sh $O
