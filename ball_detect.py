"""Balle, étape 1 : candidats YOLO (classe COCO 32 « sports ball ») sur les frames échantillonnées.

Usage : ball_detect.py VIDEO DOSSIER [--stride N] [--conf 0.01] [--imgsz 1920] [--tile]
Sortie : DOSSIER/ball_raw.csv (frame, x, y, w, h, conf) ; frame = numéro dans la vidéo d'origine.
--tile : en plus de l'image entière, 2 passes sur les moitiés gauche/droite agrandies (balle ~2x plus grosse).
"""
import argparse, csv, json, os, time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import cv2
import torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("folder")
ap.add_argument("--model", default="yolo11l.pt")
ap.add_argument("--stride", type=int, default=None)
ap.add_argument("--conf", type=float, default=0.01)
ap.add_argument("--imgsz", type=int, default=1920)
ap.add_argument("--tile", action="store_true")
ap.add_argument("--max-frames", type=int, default=None)
ap.add_argument("--refine", action="store_true", help="2e passe : recadrage agrandi autour de la position interpolée de ball.csv (frames sans détection)")
ap.add_argument("--crop", type=int, default=400, help="côté du recadrage (px) en mode --refine")
a = ap.parse_args()
folder = Path(a.folder)
S = a.stride or (json.loads((folder / "meta.json").read_text())["stride"] if (folder / "meta.json").exists() else 1)
dev = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = YOLO(a.model)
BALL = [k for k, v in model.names.items() if v in ("ball", "sports ball")]
cap = cv2.VideoCapture(a.video)
H, W = int(cap.get(4)), int(cap.get(3))
RAW = "ball_raw_refine.csv" if a.refine else ("ball_raw_tile.csv" if a.tile else "ball_raw.csv")
out = open(folder / RAW, "a" if a.refine and (folder / RAW).exists() else "w", newline="")
if a.refine and out.tell() > 0:
    pass
else:
    pass
guess = {}
if a.refine:
    for r_ in csv.DictReader(open(folder / "ball.csv")):
        if r_["etat"] == "interpolee":
            guess[int(r_["frame"])] = (float(r_["x"]), float(r_["y"]))
wr = csv.writer(out)
if out.tell() == 0:
    wr.writerow(["frame", "x", "y", "w", "h", "conf", "src"])
n = done = 0
t0 = time.time()
while True:
    if n % S:
        if not cap.grab(): break
        n += 1; continue
    ok, frame = cap.read()
    if not ok: break
    if a.refine:
        if n not in guess:
            n += 1; continue
        gx, gy = guess[n]; R = a.crop // 2
        x0, y0 = int(min(max(gx - R, 0), W - 2 * R)), int(min(max(gy - R, 0), H - 2 * R))
        r = model.predict(frame[y0:y0 + 2 * R, x0:x0 + 2 * R], classes=BALL, conf=a.conf, imgsz=1280, device=dev, verbose=False)[0]
        k = (2 * R) / 1280.0
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            wr.writerow([n, round(x0 + (x1 + x2) / 2 * 1.0, 1), round(y0 + (y1 + y2) / 2 * 1.0, 1), round(x2 - x1, 1), round(y2 - y1, 1), round(c, 3), "crop"])
        n += 1; done += 1
        continue
    jobs = [(frame, 0, 0, 1.0, "full")]
    if a.tile:   # moitiés gauche/droite (avec recouvrement) : 1080 x ~1100 px -> agrandies par imgsz
        half = int(W * 0.55)
        jobs += [(frame[:, :half], 0, 0, 1.0, "L"), (frame[:, W - half:], W - half, 0, 1.0, "R")]
    for img, ox, oy, _s, src in jobs:
        r = model.predict(img, classes=BALL, conf=a.conf, imgsz=a.imgsz, device=dev, verbose=False)[0]
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
            wr.writerow([n, round(ox + (x1 + x2) / 2, 1), round(oy + (y1 + y2) / 2, 1), round(x2 - x1, 1), round(y2 - y1, 1), round(c, 3), src])
    n += 1; done += 1
    if done % 25 == 0:
        print(f"{done} frames traitées ({done / (time.time() - t0):.2f} img/s)", flush=True)
    if a.max_frames and done >= a.max_frames: break
out.close()
print("terminé :", done, "frames,", round(time.time() - t0), "s")
