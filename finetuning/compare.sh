#!/bin/sh
# Même pipeline à règles, deux détecteurs. A = YOLO11l d'origine, B = YOLO11l fine-tuné.
set -e
cd "$(dirname "$0")/.."
PY="../TP2-20261201/.venv/bin/python"
V=data/compare_10m54.mp4
[ -f $V ] || { mkdir -p data; ffmpeg -v error -ss 654 -i *Tactical*.mp4 -frames:v 1500 -an -c:v libx264 -crf 16 $V; }
[ -f match_colors.json ] || $PY calib_match.py *Tactical*.mp4 --model finetuning/yolo11l_foot.pt
for v in "A yolo11l.pt" "B finetuning/yolo11l_foot.pt"; do
  set -- $v; D=finetuning/compare/$1; mkdir -p $D
  echo "ETAPE $1 : suivi";        $PY track_raw.py $V --model $2 --out $D --tracker botsort_foot.yaml --conf 0.1 --stride 2
  echo "ETAPE $1 : règles";       $PY postprocess.py $V $D --colors match_colors.json
  echo "ETAPE $1 : balle";        $PY ball_detect.py $V $D --model $2
  $PY track_ball.py $D --no-video
  echo "ETAPE $1 : balle, recadrage"; $PY ball_detect.py $V $D --model $2 --refine
  $PY track_ball.py $D --raw ball_raw.csv,ball_raw_refine.csv
  echo "ETAPE $1 : terminée"
done
