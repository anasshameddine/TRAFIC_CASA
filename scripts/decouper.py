"""T1.4 : découpe une minute de test dans chaque scène."""
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

DEBUTS = {"scene1": 30, "scene2": 30, "scene3": 30}  # seconde de départ
DUREE = 60

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
Path("data").mkdir(exist_ok=True)

for nom, debut in DEBUTS.items():
    sources = [p for p in Path("videos").glob(nom + ".*")
               if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")]
    if not sources:
        print(f"{nom} : vidéo absente du dossier videos")
        continue

    cap = cv2.VideoCapture(str(sources[0]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    if total < DUREE:
        print(f"{nom} : trop courte ({total:.0f} s, il en faut {DUREE})")
        continue

    debut = min(debut, total - DUREE)
    dest = Path("data") / f"test_{nom}.mp4"
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", str(debut),
                        "-i", str(sources[0]), "-t", str(DUREE), "-an",
                        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(dest)])
    print(f"{nom} : {dest} créé" if r.returncode == 0 else f"{nom} : erreur ffmpeg")
