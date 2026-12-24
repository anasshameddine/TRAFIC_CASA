"""T4 : événements à partir des pistes. Par défaut, la zone de chaussée dessinée à la main
(src/zones.json), repli prévu au cahier des charges : le masque SegFormer de la scène 1 est
incomplet. --zone segformer permet de comparer (le CSV de résultats est alors suffixé).

Usage : python scripts/analyser_evenements.py --scene 1 --pistes outputs/suivi/..._pistes.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from evenements import detecter_evenements  # noqa: E402
from pistes import lire_pistes  # noqa: E402


def zone(scene, largeur=1920, hauteur=1080, source="manuelle"):
    """Renvoie (fonction sur_chaussee, origine du masque)."""
    chemin = RACINE / f"data/chaussee_scene{scene}.png"
    if source == "segformer":
        masque, origine = cv2.imread(str(chemin), 0), "SegFormer"
    else:
        points = json.loads((RACINE / "src/zones.json").read_text(encoding="utf-8"))[f"scene{scene}"]
        masque = np.zeros((hauteur, largeur), np.uint8)
        cv2.fillPoly(masque, [np.array([(x * largeur, y * hauteur) for x, y in points], np.int32)], 255)
        origine = "zone dessinée à la main"
    h, l = masque.shape
    return (lambda x, y: bool(masque[min(max(int(y), 0), h - 1), min(max(int(x), 0), l - 1)])), origine


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--scene", default="1")
    a.add_argument("--pistes", default="outputs/suivi/scene1_yolo11s_bytetrack_pistes.csv")
    a.add_argument("--zone", choices=["manuelle", "segformer"], default="manuelle")
    args = a.parse_args()
    sur_chaussee, origine = zone(args.scene, source=args.zone)
    evenements = detecter_evenements(lire_pistes(RACINE / args.pistes), sur_chaussee, 1920)
    sortie = RACINE / f"data/resultats/scene{args.scene}_evenements{'_segformer' if args.zone == 'segformer' else ''}.csv"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with open(sortie, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["debut", "fin", "id", "type"], delimiter=";")
        w.writeheader()
        w.writerows(evenements)
    print(f"{len(evenements)} evenements ({origine})")
