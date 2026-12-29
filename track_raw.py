"""Passage 1 (YOLO) : détections brutes + ids. Suivi des joueurs avec YOLO + tracker, position (pieds) à chaque frame.

Usage : track_players.py VIDEO [--model yolo11l.pt] [--imgsz 1920] [--out sortie]
Sorties : <out>/positions.csv (frame, t, id, x1,y1,x2,y2, cx, cy_pieds, conf) et <out>/tracking.mp4
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict, deque
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # opérations MPS non supportées -> CPU au lieu de planter

import cv2
import numpy as np
import torch
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--model", default="yolo11l.pt")
p.add_argument("--imgsz", type=int, default=1920)
p.add_argument("--conf", type=float, default=0.15)
p.add_argument("--tracker", default="bytetrack.yaml")
p.add_argument("--out", default="out")
p.add_argument("--stride", type=int, default=1, help="ne traiter qu'une frame sur N (2 = 12,5 img/s, 3 = 8,3 img/s) ; les numéros de frame du CSV restent ceux de la vidéo d'origine")
p.add_argument("--device", default=None, help="mps / cuda / cpu (défaut : détection automatique, MPS sur Mac)")
a = p.parse_args()

DEVICE = a.device or (0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
STRIDE = max(1, a.stride)
print("device :", DEVICE, "| stride :", STRIDE, flush=True)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "meta.json").write_text(json.dumps({"stride": STRIDE}))  # lu par postprocess.py



model = YOLO(a.model)
# modèle fine-tuné (classes player / goalkeeper / referee) : on garde la classe de chaque détection ; sinon, personnes COCO
FT = "referee" in model.names.values()
CLASSES = [k for k, v in model.names.items() if v in ("player", "goalkeeper", "referee")] if FT else [0]
cap = cv2.VideoCapture(a.video)
f = open(out / "raw.csv", "w", newline="")
wr = csv.writer(f)
wr.writerow(["frame", "id", "x1", "y1", "x2", "y2", "conf"] + (["classe"] if FT else []))
n = 0
done = 0
t0 = time.time()
while True:
    if n % STRIDE:      # frame ignorée : on avance sans décoder (grab)
        if not cap.grab():
            break
        n += 1
        continue
    ok, frame = cap.read()
    if not ok:
        break
    res = model.track(frame, persist=True, classes=CLASSES, conf=a.conf, imgsz=a.imgsz,
                      tracker=a.tracker, device=DEVICE, verbose=False,
                      agnostic_nms=True)[0]  # une seule boîte par personne : sinon « joueur » + « gardien » ou « arbitre » sur la même
    if res.boxes.id is not None:
        for (x1, y1, x2, y2), tid, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(), res.boxes.conf.tolist(), res.boxes.cls.int().tolist()):
            wr.writerow([n, tid, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(c, 3)] + ([model.names[k]] if FT else []))
    n += 1
    done += 1
    if done % 25 == 0:
        print(f"{n} frames lues, {done} traitées ({done / (time.time() - t0):.2f} img/s)", flush=True)
f.close()
print("terminé :", n, "frames lues,", done, "traitées")
