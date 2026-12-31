"""Entraîne le vérificateur du ballon (ball_verif.py) sur des extraits déjà suivis, sans annotation à la main.

Usage : finetuning/train_verif.py NOM=VIDEO=DOSSIER[=DOSSIER_2] ... [--epochs 4] [--plis 4] [--sortie finetuning/ballon_verif.pt]

Étiquettes automatiques : le ballon est le candidat retenu par le suivi (par les deux suivis si DOSSIER_2 en donne un second), là où
la trajectoire est régulière et passe par un vol franc, loin de tout joueur, à moins d'une seconde ; les candidats à plus de 0,6
hauteur de joueur sont des contre-exemples (chaussures, mains, marques peintes). Le reste n'est pas utilisé. La qualité est mesurée
sur des extraits exclus de l'entraînement (--plis), puis le modèle livré est entraîné sur tous.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ball_verif import Clip, Net, device, predict, prep


def labels(clip, folders):
    """1 = ballon, 0 = autre chose, -1 = non utilisé, pour chaque candidat."""
    tr = []
    for d in folders:
        tr.append({int(r["frame"]) // clip.S: (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(d) / "ball.csv")) if r["etat"] == "detectee"})
    agree = {j: p for j, p in tr[0].items() if all(j in t and math.dist(p, t[j]) < 6 for t in tr[1:])}
    ref = {j: clip.M[j][:2, :2] @ p + clip.M[j][:2, 2] for j, p in agree.items()}
    size = {j: clip.height(j, p[1]) for j, p in agree.items()}
    zoom = np.sqrt(np.abs(np.linalg.det(clip.M[:, :2, :2])))
    gap = lambda j, p: min((math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3])) / (b[3] - b[1]) for b in clip.box[j]), default=9)
    fly = set()
    for j in agree:
        if gap(j, agree[j]) > 0.4 and j - 1 in ref and j + 1 in ref:
            u, v, h = ref[j] - ref[j - 1], ref[j + 1] - ref[j], size[j] * zoom[j]
            if np.linalg.norm(u) / h > 0.12 and np.linalg.norm(v - u) / h < 0.15 + 0.3 * np.linalg.norm(u) / h:
                fly.add(j)
    good = {j for j in agree if sum(i in agree for i in range(j - 6, j + 7)) >= 9 and sum(i in fly for i in range(j - 10, j + 11)) >= 3}
    out = np.full(len(clip.rows), -1)
    for i, (j, x, y, _c, _h) in enumerate(clip.rows):
        if j in good:
            d = math.dist((x, y), agree[j]) / size[j]
            out[i] = 1 if d < 0.08 else 0 if d > 0.6 else -1
    return out


def augment(x):
    if np.random.rand() < 0.5:
        x = x.flip(3)
    if np.random.rand() < 0.5:
        x = torch.cat([x[:, :5].flip(1), x[:, 5:]], 1)       # temps inversé
    x = x * (1 + 0.25 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)) + 0.4 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)
    dx, dy = np.random.randint(-2, 3, 2)
    return torch.roll(x, (int(dx), int(dy)), (2, 3))


def fit(data, epochs, dev):
    a, b = [], []
    for im, lab in data:
        neg = np.where(lab == 0)[0]
        neg = neg if len(neg) < 4000 else np.random.default_rng(1).choice(neg, 4000, replace=False)
        i = np.sort(np.r_[np.where(lab == 1)[0], neg])
        a.append(im[i])
        b.append(lab[i])
    a, b = np.concatenate(a), np.concatenate(b).astype(np.float32)
    weight = torch.tensor(((b == 0).sum() / max((b == 1).sum(), 1)) ** 0.5, dtype=torch.float32, device=dev)
    torch.manual_seed(0)
    np.random.seed(0)
    m, B = Net().to(dev), 256
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(a) // B))
    for _ in range(epochs):
        m.train()
        p = np.random.permutation(len(a))
        for k in range(len(a) // B):
            i = np.sort(p[k * B:k * B + B])
            y = torch.from_numpy(b[i]).to(dev) * 0.96 + 0.02
            loss = F.binary_cross_entropy_with_logits(m(augment(prep(a[i], dev))), y, pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    print(f"  {len(a)} exemples dont {int(b.sum())} ballons, perte finale {float(loss.detach()):.3f}", flush=True)
    return m.eval()


def auc(p, y):
    r = np.empty(len(p))
    r[np.argsort(p)] = np.arange(len(p))
    k = y.sum()
    return (r[y == 1].sum() - k * (k - 1) / 2) / max(k * (len(y) - k), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--plis", type=int, default=4, help="0 : pas de mesure, entraînement final seulement")
    ap.add_argument("--sortie", default=str(Path(__file__).parent / "ballon_verif.pt"))
    a = ap.parse_args()
    dev, data = device(), {}
    for c in a.clips:
        name, video, *folders = c.split("=")
        clip = Clip(folders[0])
        data[name] = (clip.crops(video), labels(clip, folders), np.array([r[3] for r in clip.rows]))
        print(name, len(clip.rows), "candidats,", int((data[name][1] == 1).sum()), "ballons,", int((data[name][1] == 0).sum()), "autres", flush=True)
    names = list(np.random.default_rng(0).permutation(sorted(data)))
    for k in range(a.plis):
        m = fit([data[n][:2] for i, n in enumerate(names) if i % a.plis != k], a.epochs, dev)
        for i, n in enumerate(names):
            im, lab, conf = data[n]
            use = lab >= 0
            if i % a.plis == k and (lab == 1).any():
                print(f"{n:20} AUC hors entraînement : confiance YOLO {auc(conf[use], lab[use]):.3f} -> vérificateur {auc(predict(m, im, dev)[use], lab[use]):.3f}", flush=True)
    torch.save({k: v.cpu() for k, v in fit([v[:2] for v in data.values()], a.epochs, dev).state_dict().items()}, a.sortie)
    print("écrit", a.sortie)
