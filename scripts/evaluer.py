"""T2.4 : mAP50 de YOLO11s et RT-DETR sur les images annotées (scène 1)."""
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = {0: "pieton", 1: "velo", 2: "voiture", 3: "moto", 5: "bus", 7: "camion", 16: "chien"}
LIMITE = 0.55  # zone évaluée : objets dont le bas est sous cette hauteur
MARGE = 10     # pixels de tolérance autour de la limite
DOSSIER = Path("data/annotation")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def precision_moyenne(verite, predictions, limite):
    """verite : {image: [boites]} ; predictions : [(score, image, boite)] d'une classe."""
    total = sum(len(v) for v in verite.values())
    pris = {i: [False] * len(v) for i, v in verite.items()}
    vp = fp = 0
    precisions, rappels = [], []
    for _, image, boite in sorted(predictions, key=lambda p: -p[0]):
        candidats = [(iou(boite, g), k) for k, g in enumerate(verite.get(image, []))
                     if not pris[image][k]]
        meilleur, k = max(candidats, default=(0, -1))
        if meilleur >= 0.5:
            pris[image][k] = True
            vp += 1
        elif boite[3] < limite + MARGE:
            continue  # objet hors zone : ni bon ni faux
        else:
            fp += 1
        precisions.append(vp / (vp + fp))
        rappels.append(vp / total)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    aire, avant = 0.0, 0.0
    for p, r in zip(precisions, rappels):
        aire += (r - avant) * p
        avant = r
    return aire


def lire_verite():
    verite, hauteur = {}, 1080
    for im in ET.parse(DOSSIER / "annotations.xml").getroot().findall("image"):
        hauteur = int(im.get("height"))
        for b in im.findall("box"):
            boite = [float(b.get(n)) for n in ("xtl", "ytl", "xbr", "ybr")]
            if boite[3] >= LIMITE * hauteur:
                verite.setdefault(b.get("label"), {}).setdefault(im.get("name"), []).append(boite)
    return verite, LIMITE * hauteur


def predire(nom):
    from ultralytics import RTDETR, YOLO
    modele = RTDETR(nom) if "rtdetr" in nom else YOLO(nom)
    sortie = {}
    for chemin in sorted((DOSSIER / "images").glob("*.jpg")):
        r = modele.predict(str(chemin), device=0, imgsz=960, conf=0.001,
                           classes=list(CLASSES), verbose=False)[0]
        for b in r.boxes:
            sortie.setdefault(CLASSES[int(b.cls)], []).append(
                (float(b.conf), chemin.name, b.xyxy[0].tolist()))
    return sortie


if __name__ == "__main__":
    verite, limite = lire_verite()
    modeles = ["yolo11s.pt", "rtdetr-l.pt"]
    resultats = {}
    for nom in modeles:
        preds = predire(nom)
        resultats[nom] = {c: precision_moyenne(v, preds.get(c, []), limite) for c, v in verite.items()}

    lignes = [["classe", "objets"] + modeles]
    for classe, v in sorted(verite.items(), key=lambda x: -sum(map(len, x[1].values()))):
        lignes.append([classe, sum(map(len, v.values()))]
                      + [f"{resultats[m][classe]:.3f}" for m in modeles])
    lignes.append(["mAP50", sum(len(b) for v in verite.values() for b in v.values())]
                  + [f"{sum(resultats[m].values()) / len(verite):.3f}" for m in modeles])

    for ligne in lignes:
        print("".join(f"{str(c):14s}" for c in ligne))
    Path("outputs").mkdir(exist_ok=True)
    with open("data/resultats_detection.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f, delimiter=";").writerows(lignes)
