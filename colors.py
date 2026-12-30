"""Couleur d'un maillot : même mesure pour la calibration du match (calib_match.py) et pour le suivi (postprocess.py)."""
import cv2
import numpy as np


def shirt_lab(frame, box):
    """Couleur Lab médiane du torse, pelouse retirée ; None si la boîte est vide."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    c = frame[max(int(y1 + .2 * h), 0):max(int(y1 + .5 * h), 1), max(int(x1 + .25 * w), 0):max(int(x2 - .25 * w), 1)]
    if c.size == 0:
        return None
    # la pelouse est mesurée juste à gauche et à droite de la boîte, puis retirée du torse
    ya, yb, xa, xb = max(int(y1), 0), max(int(y2), 1), int(x1), int(x2)
    side = [s for s in (frame[ya:yb, max(xa - 8, 0):max(xa - 2, 0)], frame[ya:yb, xb + 2:xb + 8]) if s.size]
    px = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if side:
        grass = np.median(np.vstack([cv2.cvtColor(s, cv2.COLOR_BGR2LAB).reshape(-1, 3) for s in side]), axis=0)
        shirt = px[np.linalg.norm(px - grass, axis=1) > 25]
        px = shirt if len(shirt) >= 0.2 * len(px) else px
        # joueur devant un panneau publicitaire : le fond à hauteur du torse n'est pas la pelouse, on le retire aussi
        yt, yu = max(int(y1 + .2 * h), 0), max(int(y1 + .5 * h), 1)
        back = [s for s in (frame[yt:yu, max(xa - 8, 0):max(xa - 2, 0)], frame[yt:yu, xb + 2:xb + 8]) if s.size]
        if back:
            back = np.median(np.vstack([cv2.cvtColor(s, cv2.COLOR_BGR2LAB).reshape(-1, 3) for s in back]), axis=0)
            if np.linalg.norm(back - grass) > 25:
                shirt = px[np.linalg.norm(px - back, axis=1) > 25]
                px = shirt if len(shirt) >= 0.2 * len(px) else px
    # luminosité à demi-poids : elle varie avec l'éclairage, la teinte peu
    return np.median(px, axis=0).astype(np.float32) * np.float32([0.5, 1, 1])
