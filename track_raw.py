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
p.add_argument("--detect-only", action="store_true", help="n'écrit que det.csv (toutes les détections, sans suivi), pour un extrait déjà suivi")
p.add_argument("--balle", type=float, default=None, help="écrit aussi ball_raw.csv (candidats du ballon, à partir de cette confiance) avec le même calcul : "
               "mêmes candidats que ball_detect.py, sans repasser le réseau")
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
# det.csv : toutes les détections, y compris celles que le suivi écarte (piste non confirmée, joueur perdu)
fd = open(out / "det.csv", "w", newline="")
wd = csv.writer(fd)
wd.writerow(["frame", "x1", "y1", "x2", "y2", "conf", "classe"])


def save_all(predictor):   # appelé juste avant le suivi, qui ne garde que ses pistes confirmées
    for r in predictor.results:
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.int().tolist()):
            wd.writerow([n, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(c, 3), model.names[k]])


model.add_callback("on_predict_postprocess_end", save_all)
if a.balle is not None:
    from ultralytics.utils import nms, ops

    BALL = [k for k, v in model.names.items() if v in ("ball", "sports ball")]
    fb = open(out / "ball_raw.csv", "w", newline="")
    wb = csv.writer(fb)
    wb.writerow(["frame", "x", "y", "w", "h", "conf", "src"])

    def share(predictor):
        """la sortie brute du réseau contient déjà le ballon : on la trie une première fois pour lui, puis comme d'habitude pour les joueurs."""
        if hasattr(predictor, "_partage"):
            return
        predictor._partage = usual = predictor.postprocess

        def both(preds, img, orig_imgs, **kw):
            b = nms.non_max_suppression(preds, a.balle, predictor.args.iou, BALL, max_det=predictor.args.max_det)[0].clone()
            shape = (orig_imgs[0] if isinstance(orig_imgs, list) else orig_imgs[0].permute(1, 2, 0)).shape
            b[:, :4] = ops.scale_boxes(img.shape[2:], b[:, :4], shape)
            for x1, y1, x2, y2, c, _k in b.tolist():
                wb.writerow([n, round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1), round(x2 - x1, 1), round(y2 - y1, 1), round(c, 3), "full"])
            return usual(preds, img, orig_imgs, **kw)

        predictor.postprocess = both

    model.add_callback("on_predict_start", share)
f = open(out / ("raw.csv" if not a.detect_only else "raw_vide.tmp"), "w", newline="")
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
    if a.detect_only:
        model.predict(frame, classes=CLASSES, conf=a.conf, imgsz=a.imgsz, device=DEVICE, verbose=False, agnostic_nms=True)
        n += 1
        done += 1
        if done % 100 == 0:
            print(f"{n} frames lues ({done / (time.time() - t0):.2f} img/s)", flush=True)
        continue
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
fd.close()
if a.balle is not None:
    fb.close()
if a.detect_only:
    (out / "raw_vide.tmp").unlink()
print("terminé :", n, "frames lues,", done, "traitées")
