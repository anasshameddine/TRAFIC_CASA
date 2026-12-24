"""Lecture des pistes enregistrées par scripts/suivre.py."""
import csv


def lire_pistes(chemin):
    with open(chemin, encoding="utf-8-sig") as f:
        return [(int(l["image"]), int(l["id"]), l["classe"], float(l["confiance"]),
                 float(l["x1"]), float(l["y1"]), float(l["x2"]), float(l["y2"]))
                for l in csv.DictReader(f, delimiter=";")]
