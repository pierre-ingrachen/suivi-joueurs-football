"""Vérificateur du ballon : un petit réseau regarde chaque candidat de ball_detect.py sur 5 images et dit si c'est le ballon.

Usage : ball_verif.py VIDEO DOSSIER [--poids finetuning/ballon_verif.pt]      (après ball_detect.py et ball_detect.py --refine)
Entrées : DOSSIER/ball_raw.csv, ball_raw_refine.csv, raw.csv, cam.npy ; sortie : DOSSIER/ball_score.csv, lu par track_ball.py --verif

YOLO juge une image à la fois : une chaussure blanche, une main ou une marque peinte lui ressemblent autant que le ballon. Ici la
vignette est à l'échelle du joueur (1,3 hauteur de côté) et contient les 2 images d'avant et les 2 d'après, recalées sur le terrain :
une marque peinte n'y bouge pas, une chaussure y prolonge une jambe, le ballon s'y déplace seul. Entraînement : finetuning/train_verif.py.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

SIDE, T = 40, 5     # côté des vignettes (pixels), nombre d'images


class Net(nn.Module):
    """entrée : 5 images grises (de f-2 à f+2) puis les 3 couleurs de l'image f."""

    def __init__(self):
        super().__init__()
        b = lambda i, o, st: nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(b(8, 32, 1), b(32, 32, 1), b(32, 64, 2), b(64, 64, 1), b(64, 128, 2), b(128, 128, 1), nn.MaxPool2d(2))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 25, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.h(self.f(x)).squeeze(1)


prep = lambda a, dev: torch.from_numpy(a).to(dev).float().div_(255).sub_(0.4).mul_(4)
device = lambda: "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Clip:
    """candidats d'un extrait traité, et hauteur d'un joueur à l'endroit de chacun."""

    def __init__(self, folder, min_conf=0.02, most=14):
        D = Path(folder)
        self.S = json.loads((D / "meta.json").read_text())["stride"]
        self.M = np.load(D / "cam.npy")
        self.n = len(self.M)
        self.box = defaultdict(list)
        for r in csv.DictReader(open(D / "raw.csv")):
            self.box[int(r["frame"]) // self.S].append([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
        C = defaultdict(list)
        for f in ("ball_raw.csv", "ball_raw_refine.csv"):
            for r in (csv.DictReader(open(D / f)) if (D / f).exists() else ()):
                if float(r["conf"]) >= min_conf and int(r["frame"]) // self.S < self.n:
                    C[int(r["frame"]) // self.S].append((float(r["conf"]), float(r["x"]), float(r["y"])))
        self.rows, self.by = [], defaultdict(list)      # (j, x, y, conf, hauteur)
        for j in sorted(C):
            keep = []
            for q in sorted(C[j], reverse=True):
                if all(math.hypot(q[1] - p[1], q[2] - p[2]) > 6 for p in keep):
                    keep.append(q)
            for c, x, y in keep[:most]:
                self.by[j].append(len(self.rows))
                self.rows.append((j, x, y, c, self.height(j, y)))

    def height(self, j, y):
        b = [q for i in range(max(0, j - 3), min(self.n, j + 4)) for q in self.box[i]]
        if not b:
            return 50.0
        b.sort(key=lambda q: abs(q[3] - y))
        return float(np.clip(np.median([q[3] - q[1] for q in b[:15]]), 25, 160))

    def camera(self, f):
        """compensation du mouvement de caméra à l'image d'origine f (interpolée entre deux images traitées)."""
        full = lambda m: np.vstack([m[:2], [0, 0, 1]]) if m.shape[0] == 2 else m
        i = min(int(f / self.S), self.n - 1)
        k, t = min(i + 1, self.n - 1), f / self.S - i
        return full(self.M[i]) * (1 - t) + full(self.M[k]) * t if t <= 1 else full(self.M[k])

    def crops(self, video):
        S, n, out = self.S, self.n, np.zeros((len(self.rows), T + 3, SIDE, SIDE), np.uint8)
        cap, buf, f, j = cv2.VideoCapture(str(video)), {}, 0, 0
        while True:
            ok, img = cap.read()
            if ok:
                buf[f] = img
            while j < n and (j * S + 2 <= f or not ok) and j * S in buf:
                g = j * S
                move = [np.linalg.inv(self.camera(min(max(g + d, 0), n * S - 1))) @ self.camera(g) for d in range(-2, 3)]
                for i in self.by[j]:
                    _j, x, y, _c, h = self.rows[i]
                    s = 1.3 * h / SIDE
                    A0 = np.array([[s, 0, x - s * SIDE / 2], [0, s, y - s * SIDE / 2], [0, 0, 1.0]])
                    for k, d in enumerate(range(-2, 3)):
                        im, A = (buf[g + d], move[k] @ A0) if g + d in buf else (buf[g], A0)
                        w = cv2.warpAffine(im, A[:2], (SIDE, SIDE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                        out[i, k] = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY)
                        if d == 0:
                            out[i, T:] = w.transpose(2, 0, 1)
                j += 1
                buf = {k: v for k, v in buf.items() if k >= j * S - 2}
            if not ok:
                return out
            f += 1


@torch.no_grad()
def predict(model, images, dev):
    return np.concatenate([model(prep(images[i:i + 1024], dev)).cpu().numpy() for i in range(0, len(images), 1024)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("folder")
    ap.add_argument("--poids", default=str(Path(__file__).parent / "finetuning" / "ballon_verif.pt"))
    a = ap.parse_args()
    dev = device()
    clip = Clip(a.folder)
    model = Net().to(dev)
    model.load_state_dict(torch.load(a.poids, map_location=dev))
    score = predict(model.eval(), clip.crops(a.video), dev)
    with open(Path(a.folder) / "ball_score.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "conf", "score"])
        w.writerows([j * clip.S, x, y, c, round(float(s), 3)] for (j, x, y, c, _h), s in zip(clip.rows, score))
    print(len(clip.rows), "candidats notés, dont", int((score > 0).sum()), "ballons probables")
