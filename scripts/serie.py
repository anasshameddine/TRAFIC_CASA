"""Analyse toute la vidéo source, minute par minute.

Usage : python scripts/serie.py        (reprend là où il s'est arrêté)
La minute 20:00 est exclue : c'est la minute de contrôle, à compter d'abord à la main.
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RACINE / "src"), str(RACINE / "scripts")]
from comptage import compter  # noqa: E402
from evenements import detecter_evenements  # noqa: E402
from pistes import lire_pistes  # noqa: E402
from suivre import CLASSES, ecrire_csv  # noqa: E402

MINUTE_CONTROLE = 20
DERIVE_MAXIMUM = 3.0  # pixels, sur une image réduite à 640 de large
TYPES = ["voiture", "moto", "bus", "camion", "velo"]
ENTETE = ["minute", "statut"] + TYPES + ["vehicules", "pieton", "chien", "evenements"]


def gris(image):
    petit = cv2.resize(image, (640, 360))[20:170]
    return np.float32(cv2.cvtColor(petit, cv2.COLOR_BGR2GRAY))


def image_numero(cap, numero):
    cap.set(cv2.CAP_PROP_POS_FRAMES, numero)
    ok, image = cap.read()
    return image if ok else None


def recaler(points, dx, dy):
    return [[min(1, max(0, x + dx)) if 0 < x < 1 else x, y + dy] for x, y in points]


def suivre(cap, debut, nombre, device):
    from ultralytics import YOLO
    modele = YOLO(str(RACINE / "yolo11s.pt"))  # nouveau suiveur à chaque minute
    cap.set(cv2.CAP_PROP_POS_FRAMES, debut)
    observations = []
    for n in range(nombre):
        ok, image = cap.read()
        if not ok:
            break
        r = modele.track(image, persist=True, tracker="bytetrack.yaml", imgsz=960, conf=0.1,
                         device=device, classes=list(CLASSES), verbose=False)[0]
        if r.boxes.id is not None:
            for boite, ident, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                               r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                observations.append((n, ident, CLASSES[cls], round(conf, 3), *[round(v, 1) for v in boite]))
    return observations


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", default="videos/carrefour_complet.mp4")
    a.add_argument("--images", type=int, default=1798, help="images par minute")
    a.add_argument("--device", default=None)
    args = a.parse_args()

    reference = image_numero(cv2.VideoCapture(str(RACINE / "data/test_scene1.mp4")), 600)
    cap = cv2.VideoCapture(str(RACINE / args.video))
    if reference is None or not cap.isOpened():
        raise SystemExit("Vidéo introuvable (data/test_scene1.mp4 ou la vidéo source).")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    largeur, hauteur = int(cap.get(3)), int(cap.get(4))
    lignes = json.loads((RACINE / "src/lignes.json").read_text(encoding="utf-8"))["scene1"]
    zone = json.loads((RACINE / "src/zones.json").read_text(encoding="utf-8"))["scene1"]

    minutes = max(1, int(total / fps // 60))
    bilan = []
    for m in range(minutes):
        if m == MINUTE_CONTROLE:
            continue
        debut = int(round(m * 60 * fps))
        nombre = min(args.images, total - debut)
        reperes = [image_numero(cap, debut + int(k * (nombre - 1))) for k in (0.02, 0.5, 0.97)]
        if any(r is None for r in reperes):
            continue
        derive = max(np.hypot(*cv2.phaseCorrelate(gris(reperes[1]), gris(r))[0])
                     for r in (reperes[0], reperes[2]))
        if derive > DERIVE_MAXIMUM:
            bilan.append([m, "camera en mouvement"] + [""] * (len(ENTETE) - 2))
            print(f"minute {m:02d} : caméra en mouvement, ignorée", flush=True)
        else:
            (dx, dy), _ = cv2.phaseCorrelate(gris(reference), gris(reperes[1]))
            dx, dy = dx / 640, dy / 360
            fichier = RACINE / f"outputs/serie/minute_{m:02d}_pistes.csv"
            if fichier.exists():
                observations = lire_pistes(fichier)
            else:
                t = time.time()
                observations = suivre(cap, debut, nombre, args.device)
                ecrire_csv(fichier, ["image", "id", "classe", "confiance", "x1", "y1", "x2", "y2"], observations)
                print(f"minute {m:02d} : {nombre / (time.time() - t):.0f} images/s", flush=True)
            passages = compter(observations, {g: [(x * largeur, y * hauteur) for x, y in recaler(p, dx, dy)]
                                              for g, p in lignes.items()})
            compte = Counter(p["classe"] for p in passages)
            masque = np.zeros((hauteur, largeur), np.uint8)
            cv2.fillPoly(masque, [np.array([(x * largeur, y * hauteur) for x, y in recaler(zone, dx, dy)],
                                           np.int32)], 255)
            alertes = detecter_evenements(
                observations,
                lambda x, y: bool(masque[min(max(int(y), 0), hauteur - 1), min(max(int(x), 0), largeur - 1)]),
                largeur)
            vehicules = sum(compte[t] for t in TYPES)
            bilan.append([m, "ok"] + [compte[t] for t in TYPES]
                         + [vehicules, compte["pieton"], compte["chien"], len(alertes)])
            print(f"minute {m:02d} : {vehicules} véhicules, {compte['pieton']} piétons", flush=True)
        ecrire_csv(RACINE / "data/serie/minutes.csv", ENTETE, bilan)
    print(f"Terminé : {sum(l[1] == 'ok' for l in bilan)} minutes analysées sur {minutes}.")


if __name__ == "__main__":
    main()
