"""T2.3 : pré-annotation par Faster R-CNN (modèle hors comparaison), à corriger dans CVAT."""
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cv2
import torch
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                          fasterrcnn_resnet50_fpn_v2)

# identifiants COCO de torchvision -> noms du projet
CLASSES = {1: "pieton", 2: "velo", 3: "voiture", 4: "moto", 6: "bus", 8: "camion", 18: "chien"}
SEUIL = 0.5      # confiance minimale
LIMITE = 0.55    # on garde les objets dont le bas est sous cette hauteur

dossier = Path("data/annotation/images")
appareil = "cuda" if torch.cuda.is_available() else "cpu"
modele = fasterrcnn_resnet50_fpn_v2(
    weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
    min_size=1080, max_size=1920).to(appareil).eval()

xml = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>"]
total = 0
images = sorted(dossier.glob("*.jpg"))
for i, chemin in enumerate(images):
    img = cv2.imread(str(chemin))
    h, l = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tenseur = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(appareil)
    with torch.inference_mode():
        r = modele([tenseur])[0]
    xml.append(f'  <image id="{i}" name={quoteattr(chemin.name)} width="{l}" height="{h}">')
    for boite, classe, score in zip(r["boxes"].tolist(), r["labels"].tolist(), r["scores"].tolist()):
        x1, y1, x2, y2 = boite
        if classe in CLASSES and score >= SEUIL and y2 >= LIMITE * h:
            xml.append(f'    <box label="{CLASSES[classe]}" occluded="0" '
                       f'xtl="{x1:.1f}" ytl="{y1:.1f}" xbr="{x2:.1f}" ybr="{y2:.1f}" z_order="0"></box>')
            total += 1
    xml.append("  </image>")
    print(f"{chemin.name} ({i + 1}/{len(images)})")

xml.append("</annotations>")
sortie = Path("data/annotation/preannotations.xml")
sortie.write_text("\n".join(xml), encoding="utf-8")
print(f"\n{total} boîtes -> {sortie}")
