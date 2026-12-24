"""T4 : zone de chaussée proposée par SegFormer (Cityscapes) sur une image de la scène.

Usage : python scripts/segmenter.py --scene 1
Le modèle est lu dans models/segformer-b0 s'il y est, sinon téléchargé depuis Hugging Face.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

RACINE = Path(__file__).resolve().parents[1]
LOCAL = RACINE / "models/segformer-b0"
MODELE = str(LOCAL) if LOCAL.exists() else "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"

a = argparse.ArgumentParser()
a.add_argument("--scene", default="1")
args = a.parse_args()

cap = cv2.VideoCapture(str(RACINE / f"data/test_scene{args.scene}.mp4"))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
processeur = AutoImageProcessor.from_pretrained(MODELE)
modele = SegformerForSemanticSegmentation.from_pretrained(MODELE).eval()

# Vote sur 9 images : les véhicules de passage ne trouent pas la chaussée.
votes, controle = None, None
for k in range(9):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + 0.5) * n / 9))
    ok, frame = cap.read()
    if not ok:
        continue
    entree = processeur(images=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), return_tensors="pt")
    with torch.no_grad():
        sortie = modele(**entree).logits
    carte = torch.nn.functional.interpolate(sortie, size=frame.shape[:2], mode="bilinear")
    route = (carte.argmax(1)[0] == 0).numpy().astype(np.uint8)  # classe 0 = road
    votes = route if votes is None else votes + route
    controle = frame
cap.release()

masque = (votes >= 3).astype(np.uint8) * 255
cv2.imwrite(str(RACINE / f"data/chaussee_scene{args.scene}.png"), masque)
controle[masque > 0] = (controle[masque > 0] * 0.5 + np.array([0, 160, 0])).clip(0, 255)
(RACINE / "outputs").mkdir(exist_ok=True)
cv2.imwrite(str(RACINE / f"outputs/chaussee_scene{args.scene}.jpg"), controle)
print(f"chaussee : {100 * (masque > 0).mean():.1f} % de l'image")
