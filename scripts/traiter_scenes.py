"""Analyse toutes les scènes pas encore traitées. Usage : python scripts/traiter_scenes.py"""
import csv
import json
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]

with open(RACINE / "data/comptage_manuel.csv", encoding="utf-8-sig") as f:
    manuel = list(csv.DictReader(f, delimiter=";"))

for scene in sorted(json.loads((RACINE / "src/lignes.json").read_text(encoding="utf-8"))):
    lignes = [r for r in manuel if r["scene"] == scene]
    if lignes and not any(r["nombre"] for r in lignes):
        print(f"{scene} : minute de contrôle pas encore comptée à la main, ignorée.")
    elif (RACINE / f"outputs/suivi/{scene}_yolo11s_bytetrack_pistes.csv").exists():
        print(f"{scene} : déjà analysée.")
    elif not (RACINE / f"data/test_{scene}.mp4").exists():
        print(f"{scene} : vidéo absente.")
    else:
        print(f"{scene} : analyse en cours...", flush=True)
        subprocess.run([sys.executable, str(RACINE / "scripts/suivre.py"), "--scene", scene[5:]],
                       check=True, cwd=RACINE)
