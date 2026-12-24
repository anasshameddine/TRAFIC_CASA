"""T2.1 : détection sur la minute de test (vidéo annotée, CSV des boîtes, vitesse)."""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import RTDETR, YOLO

# identifiants COCO -> noms du projet
CLASSES = {0: "pieton", 1: "velo", 2: "voiture", 3: "moto", 5: "bus", 7: "camion", 16: "chien"}

p = argparse.ArgumentParser()
p.add_argument("--modele", default="yolo11s.pt")
p.add_argument("--scene", default="scene1")
p.add_argument("--imgsz", type=int, default=960)
p.add_argument("--conf", type=float, default=0.35)
a = p.parse_args()

source = Path("data") / f"test_{a.scene}.mp4"
sortie = Path("outputs") / "detection"
sortie.mkdir(parents=True, exist_ok=True)
nom = f"{a.scene}_{Path(a.modele).stem}"

video = cv2.VideoCapture(str(source))
if not video.isOpened():
    raise SystemExit(f"Impossible d'ouvrir {source}")
fps = video.get(cv2.CAP_PROP_FPS)
taille = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
ecrivain = cv2.VideoWriter(str(sortie / f"{nom}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, taille)

modele = RTDETR(a.modele) if "rtdetr" in a.modele else YOLO(a.modele)
boites, durees, total = [], [], Counter()
image = 0
while True:
    ok, frame = video.read()
    if not ok:
        break
    debut = time.perf_counter()
    r = modele.predict(frame, device=0, imgsz=a.imgsz, conf=a.conf,
                       classes=list(CLASSES), verbose=False)[0]
    durees.append(time.perf_counter() - debut)
    for b in r.boxes:
        classe = CLASSES[int(b.cls)]
        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        boites.append([image, classe, round(float(b.conf), 3), x1, y1, x2, y2])
        total[classe] += 1
    ecrivain.write(r.plot(line_width=2))
    image += 1
    if image % 200 == 0:
        print(f"{image} images traitées")

video.release()
ecrivain.release()
if not image:
    raise SystemExit("Aucune image lue")

with (sortie / f"{nom}.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["image", "classe", "confiance", "x1", "y1", "x2", "y2"])
    w.writerows(boites)

mesures = durees[1:] or durees  # la 1re image inclut le chauffage du GPU
print(f"\n{a.modele} : {image} images, {len(mesures) / sum(mesures):.1f} images/s")
for classe, n in total.most_common():
    print(f"  {classe:8s} {n / image:.2f} par image")
print(f"Vidéo : {sortie / (nom + '.mp4')}")
