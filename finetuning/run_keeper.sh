#!/bin/sh
# Modèle fine-tuné seul, règles + filtre chaussures + possession du gardien. Extrait 8:45 -> 9:45 (prise à 9:15).
set -e
cd "$(dirname "$0")/.."
PY="../TP2-20261201/.venv/bin/python"; V=data/keeper_9m15.mp4; D=finetuning/keeper_test; M=finetuning/yolo11l_foot.pt
mkdir -p data
[ -f match_colors.json ] || $PY calib_match.py *Tactical*.mp4 --model finetuning/yolo11l_foot.pt
ffmpeg -v error -y -ss 525 -i *Tactical*.mp4 -frames:v 1500 -an -c:v libx264 -crf 16 $V
mkdir -p $D
echo "ETAPE suivi";  $PY track_raw.py $V --model $M --out $D --tracker botsort_foot.yaml --conf 0.1 --stride 2
echo "ETAPE regles"; $PY postprocess.py $V $D --colors match_colors.json
echo "ETAPE balle";  $PY ball_detect.py $V $D --model $M
$PY track_ball.py $D --no-video
echo "ETAPE balle, recadrage"; $PY ball_detect.py $V $D --model $M --refine
$PY track_ball.py $D --raw ball_raw.csv,ball_raw_refine.csv --shoes --keeper
echo "ETAPE terminee"
