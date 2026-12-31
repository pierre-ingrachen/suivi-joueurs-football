#!/bin/sh
# Traitement complet d'un extrait. Usage : sh run_extrait.sh DEBUT_SECONDES DUREE_SECONDES NOM
set -e
cd "$(dirname "$0")"
# Python : variable PY si elle est donnée, sinon l'environnement du projet, sinon python3
[ -n "$PY" ] || PY="../TP2-20261201/.venv/bin/python"
command -v "$PY" >/dev/null 2>&1 || PY=python3
M=finetuning/yolo11l_foot_v2.pt; V=data/$3.mp4; D=out_$3
mkdir -p data $D
[ -f match_colors.json ] || $PY calib_match.py *Tactical*.mp4 --model $M
ffmpeg -v error -y -ss $1 -i *Tactical*.mp4 -frames:v $(($2 * 25)) -an -c:v libx264 -crf 16 $V
echo "ETAPE suivi";   $PY track_raw.py $V --model $M --out $D --tracker botsort_foot.yaml --conf 0.1 --stride 2
echo "ETAPE joueurs recuperes"; $PY completer.py $D      # joueurs vus par YOLO mais écartés par le suivi
echo "ETAPE regles";  $PY postprocess.py $V $D --colors match_colors.json --no-video
echo "ETAPE numeros"; $PY suivi22.py $V $D
echo "ETAPE balle";   $PY ball_detect.py $V $D --model $M
$PY track_ball.py $D --no-video
rm -f $D/ball_raw_refine.csv   # le recadrage ajoute à ce fichier : on repart de zéro si l'extrait est relancé
echo "ETAPE recadrage"; $PY ball_detect.py $V $D --model $M --refine
echo "ETAPE verification"; $PY ball_verif.py $V $D      # note chaque candidat : ballon, ou chaussure, main, marque peinte
$PY track_ball.py $D --verif   # --keeper désactivé : fausse prise de 26 s sur un joueur de champ (0-60 s)
echo "ETAPE tirs";    rm -f $D/tirs.csv $D/buts.json
$PY passes.py $D; $PY cage.py $D; $PY tirs.py $D      # tirs.py lit les possessions ; passes.py relit ensuite les tirs et les buts
echo "ETAPE passes";  $PY passes.py $D --video
echo "ETAPE defense"; $PY defense.py $D --video
echo "ETAPE terminee"
