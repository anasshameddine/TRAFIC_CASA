"""T1.5 : feuilles de comptage manuel et vidéos avec les lignes dessinées."""
import csv
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

# Positions en proportion de l'image (0 = haut/gauche, 1 = bas/droite)
LIGNES = json.loads(Path("src/lignes.json").read_text(encoding="utf-8-sig"))

# ligne -> (classes comptées, sens possibles, couleur dessinée)
GROUPES = {
    "vehicules": (["voiture", "moto", "bus", "camion", "velo"],
                  ["total"], "yellow"),
    "pietons": (["pieton", "chien"], ["total"], "cyan"),
}

data = Path("data")
data.mkdir(exist_ok=True)


def completer(chemin, entete, lignes):
    """Ajoute les lignes manquantes sans toucher aux nombres déjà saisis."""
    anciennes = []
    if chemin.exists():
        with chemin.open(newline="", encoding="utf-8-sig") as f:
            anciennes = list(csv.reader(f, delimiter=";"))[1:]
    cles = {tuple(l[:3]) for l in anciennes}
    nouvelles = [l for l in lignes if tuple(l[:3]) not in cles]
    if chemin.exists() and not nouvelles:
        print(f"{chemin} : à jour")
        return
    with chemin.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(entete)
        w.writerows(anciennes + nouvelles)
    print(f"{chemin} : {len(nouvelles)} ligne(s) ajoutée(s)")


completer(data / "comptage_manuel.csv", ["scene", "classe", "sens", "nombre"],
          [[s, c, d, ""] for s in LIGNES
           for classes, sens, _ in GROUPES.values() for c in classes for d in sens])
completer(data / "evenements_manuels.csv", ["scene", "seconde", "evenement"], [])

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
for scene, traits in LIGNES.items():
    source = data / f"test_{scene}.mp4"
    if not source.exists():
        print(f"{scene} : pas encore de minute de test")
        continue
    filtres = []
    for nom, ((x1, y1), (x2, y2)) in traits.items():
        couleur = GROUPES[nom][2]
        largeur = "6" if x1 == x2 else f"iw*{x2 - x1:.3f}"
        hauteur = "6" if y1 == y2 else f"ih*{y2 - y1:.3f}"
        filtres.append(f"drawbox=x=iw*{x1}:y=ih*{y1}:w={largeur}:h={hauteur}:color={couleur}:t=fill")
    dest = data / f"compter_{scene}.mp4"
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
                        "-vf", ",".join(filtres),
                        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(dest)])
    print(f"{dest} créé" if r.returncode == 0 else f"{scene} : erreur ffmpeg")
