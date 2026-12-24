"""Vidéo annotée H.264, avec têtes et bas des véhicules floutés (floutage approximatif)."""
from collections import defaultdict

import cv2
import imageio_ffmpeg

COULEURS = {"vehicules": (0, 200, 255), "pietons": (255, 200, 0)}


def flouter(frame, x1, y1, x2, y2):
    h, l = frame.shape[:2]
    x1, x2 = max(0, int(x1)), min(l, int(x2))
    y1, y2 = max(0, int(y1)), min(h, int(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    zone = frame[y1:y2, x1:x2]
    petit = cv2.resize(zone, (max(1, (x2 - x1) // 14), max(1, (y2 - y1) // 14)))
    frame[y1:y2, x1:x2] = cv2.resize(petit, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def ecrire_video(entree, sortie, observations, passages, lignes):
    par_image = defaultdict(list)
    for o in observations:
        par_image[o[0]].append(o)
    cap = cv2.VideoCapture(str(entree))
    fps = cap.get(cv2.CAP_PROP_FPS)
    taille = (int(cap.get(3)), int(cap.get(4)))
    sortie.parent.mkdir(parents=True, exist_ok=True)
    w = imageio_ffmpeg.write_frames(str(sortie), taille, fps=fps, codec="libx264",
                                    pix_fmt_in="bgr24", macro_block_size=8)
    w.send(None)
    comptes, image = defaultdict(int), 0
    a_venir = defaultdict(list)
    for p in passages:
        a_venir[p["image"]].append(p)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for _, _, classe, _, x1, y1, x2, y2 in par_image[image]:
            if classe == "pieton":
                flouter(frame, x1, y1, x2, y1 + 0.22 * (y2 - y1))
            elif classe != "chien":
                flouter(frame, x1, y1 + 0.6 * (y2 - y1), x2, y2)
        for _, ident, classe, _, x1, y1, x2, y2 in par_image[image]:
            couleur = COULEURS["pietons" if classe in ("pieton", "chien") else "vehicules"]
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), couleur, 2)
            cv2.putText(frame, f"{classe} {ident}", (int(x1), int(y1) - 6), 0, 0.6, couleur, 2)
        for groupe, (a, b) in lignes.items():
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), COULEURS[groupe], 4)
        for p in a_venir[image]:
            comptes[p["ligne"]] += 1
        texte = "  ".join(f"{g} : {comptes[g]}" for g in lignes)
        cv2.rectangle(frame, (0, 0), (560, 60), (0, 0, 0), -1)
        cv2.putText(frame, texte, (16, 40), 0, 1.0, (255, 255, 255), 2)
        w.send(frame.tobytes())
        image += 1
    w.close()
    cap.release()
