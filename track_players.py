"""Suivi des joueurs avec YOLO + tracker, position (pieds) à chaque frame.

Usage : track_players.py VIDEO [--model yolo11l.pt] [--imgsz 1920] [--out sortie]
Sorties : <out>/positions.csv (frame, t, id, x1,y1,x2,y2, cx, cy_pieds, conf) et <out>/tracking.mp4
"""
import argparse
import csv
from collections import defaultdict, deque
from pathlib import Path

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
a = p.parse_args()

DEVICE = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def grass_mask(frame):
    """Masque de pelouse (HSV vert, comme au TP1), calculé en basse résolution puis agrandi."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 4, h // 4))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    k = np.ones((25, 25), np.uint8)  # grand noyau : les joueurs (trous dans l'herbe) sont comblés
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(m)
    if cnts:
        cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


model = YOLO(a.model)
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS)
W, H = int(cap.get(3)), int(cap.get(4))
writer = cv2.VideoWriter(str(out / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
trails = defaultdict(lambda: deque(maxlen=int(2 * fps)))
rng = np.random.default_rng(0)
colors = {}

f = open(out / "positions.csv", "w", newline="")
wr = csv.writer(f)
wr.writerow(["frame", "t", "id", "x1", "y1", "x2", "y2", "x_pieds", "y_pieds", "conf"])

n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model.track(frame, persist=True, classes=[0], conf=a.conf, imgsz=a.imgsz,
                      tracker=a.tracker, device=DEVICE, verbose=False)[0]
    grass = grass_mask(frame)
    if res.boxes.id is not None:
        for (x1, y1, x2, y2), tid, c in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(),
                                            res.boxes.conf.tolist()):
            fx, fy = (x1 + x2) / 2, y2  # point au sol = bas de la boîte
            if grass[min(int(fy), H - 1), min(int(fx), W - 1)] == 0:
                continue  # hors pelouse (public, bancs, photographes...)
            wr.writerow([n, round(n / fps, 3), tid, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                         round(fx, 1), round(fy, 1), round(c, 3)])
            col = colors.setdefault(tid, tuple(int(v) for v in rng.integers(60, 255, 3)))
            trails[tid].append((int(fx), int(fy)))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 1)
            cv2.putText(frame, str(tid), (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            cv2.polylines(frame, [np.array(trails[tid])], False, col, 1)
    writer.write(frame)
    n += 1
    if n % 25 == 0:
        print(f"{n} frames", flush=True)

cap.release()
writer.release()
f.close()
print("terminé :", n, "frames")
