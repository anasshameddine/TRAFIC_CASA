"""T3 : détection + suivi, comptage, comparaison au comptage manuel, vidéo floutée.

Usage : python scripts/suivre.py --scene 1 --suiveur bytetrack
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from comptage import compter, erreurs, totaux  # noqa: E402
from pistes import lire_pistes  # noqa: E402
from video import ecrire_video  # noqa: E402

CLASSES = {0: "pieton", 1: "velo", 2: "voiture", 3: "moto", 5: "bus", 7: "camion", 16: "chien"}


def suivre(video, modele, suiveur, imgsz, device):
    from ultralytics import RTDETR, YOLO
    m = (RTDETR if "rtdetr" in modele else YOLO)(str(RACINE / modele))
    cap = cv2.VideoCapture(str(video))
    observations, image, debut = [], 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = m.track(frame, persist=True, tracker=f"{suiveur}.yaml", imgsz=imgsz, conf=0.1,
                    device=device, classes=list(CLASSES), verbose=False)[0]
        if r.boxes.id is not None:
            for boite, ident, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                               r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                observations.append((image, ident, CLASSES[cls], round(conf, 3),
                                     *[round(v, 1) for v in boite]))
        image += 1
        if image % 200 == 0:
            print(f"  {image} images", flush=True)
    cap.release()
    return observations, image, image / (time.time() - debut)


def lignes_en_pixels(scene, largeur, hauteur):
    rel = json.loads((RACINE / "src/lignes.json").read_text(encoding="utf-8"))[scene]
    return {g: [(x * largeur, y * hauteur) for x, y in pts] for g, pts in rel.items()}


def lire_manuel(scene):
    with open(RACINE / "data/comptage_manuel.csv", encoding="utf-8-sig") as f:
        return {l["classe"]: int(l["nombre"]) for l in csv.DictReader(f, delimiter=";")
                if l["scene"] == f"scene{scene}" and l["nombre"]}


def ecrire_csv(chemin, entete, lignes):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(entete)
        w.writerows(lignes)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--scene", default="1")
    a.add_argument("--modele", default="yolo11s.pt")
    a.add_argument("--suiveur", choices=["bytetrack", "botsort"], default="bytetrack")
    a.add_argument("--imgsz", type=int, default=960)
    a.add_argument("--device", default=None)
    a.add_argument("--recompter", action="store_true", help="réutilise les pistes déjà calculées")
    args = a.parse_args()

    nom = f"scene{args.scene}"
    video = RACINE / f"data/test_{nom}.mp4"
    stem = f"{nom}_{Path(args.modele).stem}_{args.suiveur}"
    fichier_pistes = RACINE / f"outputs/suivi/{stem}_pistes.csv"
    if args.recompter:
        observations = lire_pistes(fichier_pistes)
        images, fps = 0, 0.0
    else:
        observations, images, fps = suivre(video, args.modele, args.suiveur, args.imgsz, args.device)

    cap = cv2.VideoCapture(str(video))
    largeur, hauteur = int(cap.get(3)), int(cap.get(4))
    cap.release()
    lignes = lignes_en_pixels(nom, largeur, hauteur)
    passages = compter(observations, lignes)

    ecrire_csv(RACINE / f"outputs/suivi/{stem}_pistes.csv",
               ["image", "id", "classe", "confiance", "x1", "y1", "x2", "y2"], observations)
    ecrire_csv(RACINE / f"data/resultats/{stem}_passages.csv",
               ["image", "id", "classe", "ligne", "sens"], [p.values() for p in passages])
    manuel = lire_manuel(args.scene)
    tableau = erreurs(totaux(passages), manuel) if manuel else []
    ids = len({o[1] for o in observations})
    if manuel:
        ecrire_csv(RACINE / f"data/resultats/{stem}_erreurs.csv",
                   ["groupe", "classe", "manuel", "auto", "erreur_%"], tableau)
        for ligne in tableau:
            print(";".join(map(str, ligne)))
    else:
        print(f"Pas de comptage manuel : {len(passages)} passages, aucune erreur calculee.")
    print(f"images={images} fps={fps:.1f} numeros_attribues={ids}")
    ecrire_video(video, RACINE / f"outputs/suivi/{stem}.mp4", observations, passages, lignes)
