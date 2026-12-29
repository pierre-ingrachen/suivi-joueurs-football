"""Suivi sans règles métier : YOLO + BoT-SORT, on garde ce que donne le modèle.

Usage : python finetuning/track_ft.py VIDEO --model POIDS --out DOSSIER [--stride 2]
Sorties : positions.csv (joueurs suivis), ball.csv (meilleure détection de balle), tracking.mp4
"""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--imgsz", type=int, default=1920)
p.add_argument("--conf", type=float, default=0.1)
p.add_argument("--stride", type=int, default=2)
p.add_argument("--tracker", default="botsort_foot.yaml")
p.add_argument("--device", default="mps")
a = p.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
players, balls = YOLO(a.model), YOLO(a.model)  # deux instances : la balle n'est pas suivie
ball_ids = [k for k, n in players.names.items() if n in ("ball", "sports ball")]
player_ids = [k for k, n in players.names.items() if n in ("player", "goalkeeper", "referee", "person")]
COLORS = {"player": (255, 200, 0), "person": (255, 200, 0), "goalkeeper": (0, 140, 255), "referee": (255, 0, 255)}

cap = cv2.VideoCapture(a.video)
size = (int(cap.get(3)), int(cap.get(4)))
video = cv2.VideoWriter(str(out / "tracking.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) / a.stride, size)
fp, fb = open(out / "positions.csv", "w", newline=""), open(out / "ball.csv", "w", newline="")
wp, wb = csv.writer(fp), csv.writer(fb)
wp.writerow(["frame", "id", "classe", "x1", "y1", "x2", "y2", "conf"])
wb.writerow(["frame", "x", "y", "conf"])

ids, per_class, frames, with_ball, n = Counter(), Counter(), 0, 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if n % a.stride:
        n += 1
        continue
    r = players.track(frame, persist=True, classes=player_ids, conf=a.conf, imgsz=a.imgsz,
                      tracker=a.tracker, device=a.device, verbose=False)[0]
    b = balls.predict(frame, classes=ball_ids, conf=0.25, imgsz=a.imgsz, device=a.device, verbose=False)[0]
    if r.boxes.id is not None:
        for box, tid, k, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            name = players.names[k]
            wp.writerow([n, tid, name, *[round(v, 1) for v in box], round(c, 3)])
            ids[tid] += 1
            per_class[name] += 1
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[name], 2)
            cv2.putText(frame, str(tid), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[name], 2)
    if len(b.boxes):
        i = int(b.boxes.conf.argmax())
        x1, y1, x2, y2 = b.boxes.xyxy[i].tolist()
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        wb.writerow([n, round(x, 1), round(y, 1), round(float(b.boxes.conf[i]), 3)])
        cv2.circle(frame, (int(x), int(y)), 12, (0, 0, 255), 3)
        with_ball += 1
    video.write(frame)
    frames += 1
    n += 1
    if frames % 100 == 0:
        print(f"{frames} frames traitées", flush=True)

video.release()
fp.close()
fb.close()
print("frames :", frames)
print("détections suivies par frame :", {k: round(v / frames, 1) for k, v in per_class.items()})
print("ids :", len(ids), "| ids de moins de 1 s :", sum(v < 25 / a.stride for v in ids.values()))
print(f"frames avec balle : {with_ball / frames:.0%}")
