"""T1.2 : vérifie que YOLO11 tourne sur le GPU, sur une image locale."""
from collections import Counter
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import ASSETS

SORTIE = Path("outputs") / "test_yolo"
SORTIE.mkdir(parents=True, exist_ok=True)

model = YOLO("yolo11s.pt")
res = model.predict(str(ASSETS / "bus.jpg"), device=0, verbose=False)[0]

noms = Counter(res.names[int(c)] for c in res.boxes.cls)
print("Détections :", len(res.boxes))
print("Par classe :", dict(noms))

chemin = SORTIE / "bus_annote.jpg"
res.save(filename=str(chemin))
print("Image annotée :", chemin.resolve())
