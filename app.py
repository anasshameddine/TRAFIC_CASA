"""T5 : tableau de bord. Lancer avec : streamlit run app.py"""
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent
sys.path[:0] = [str(RACINE / "src"), str(RACINE / "scripts")]
from analyser_evenements import zone  # noqa: E402
from comptage import compter  # noqa: E402
from evenements import detecter_evenements  # noqa: E402
from pistes import lire_pistes  # noqa: E402

FPS = 30000 / 1001

st.set_page_config(page_title="Carrefour — comptage", layout="wide")
st.title("Ce qui passe au carrefour")

lignes_rel = json.loads((RACINE / "src/lignes.json").read_text(encoding="utf-8"))
with st.sidebar:
    scene = st.selectbox("Scène", sorted(lignes_rel), format_func=lambda s: f"Scène {s[5:]}")
    detecteur = st.selectbox("Détecteur", ["yolo11s.pt", "rtdetr-l.pt"])
    suiveur = st.selectbox("Suiveur", ["bytetrack", "botsort"])
    stem = f"{scene}_{Path(detecteur).stem}_{suiveur}"
    pistes = RACINE / f"outputs/suivi/{stem}_pistes.csv"
    if st.button("Lancer l'analyse (quelques minutes)"):
        with st.spinner("Analyse en cours"):
            r = subprocess.run([sys.executable, str(RACINE / "scripts/suivre.py"), "--scene", scene[5:],
                                "--modele", detecteur, "--suiveur", suiveur],
                               capture_output=True, text=True, cwd=RACINE)
        if r.returncode:
            st.error(r.stderr[-1500:])

video_source = RACINE / f"data/test_{scene}.mp4"
if not video_source.exists():
    st.info(f"Vidéo absente : {video_source.name}")
    st.stop()


@st.cache_data
def image_de_fond(chemin):
    cap = cv2.VideoCapture(chemin)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 600)
    _, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


fond = image_de_fond(str(video_source)).copy()
h, l = fond.shape[:2]
with st.expander("Lignes de comptage"):
    lignes = {}
    for colonne, (groupe, pts) in zip(st.columns(2), lignes_rel[scene].items()):
        with colonne:
            st.write("Véhicules" if groupe == "vehicules" else "Piétons")
            (xa, ya), (xb, yb) = pts
            xa, xb = st.slider("de gauche à droite", 0.0, 1.0, (xa, xb), key=groupe + "x")
            y1, y2 = st.slider("de haut en bas", 0.0, 1.0, (min(ya, yb), max(ya, yb)), key=groupe + "y")
            lignes[groupe] = [(xa * l, y1 * h), (xb * l, y2 * h)]
    for groupe, (a, b) in lignes.items():
        cv2.line(fond, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 (255, 200, 0) if groupe == "vehicules" else (0, 200, 255), 6)
    st.image(fond, width="stretch")

if not pistes.exists():
    st.info("Pas encore d'analyse pour ce choix. Lancez-la depuis la barre de gauche.")
    st.stop()

observations = lire_pistes(pistes)
passages = pd.DataFrame(compter(observations, lignes),
                        columns=["image", "id", "classe", "ligne", "sens"])
sur_chaussee, origine = zone(scene[5:], l, h)
evenements = pd.DataFrame(detecter_evenements(observations, sur_chaussee, l),
                          columns=["debut", "fin", "id", "type"])

c1, c2, c3 = st.columns(3)
c1.metric("Véhicules", int((passages.ligne == "vehicules").sum()))
c2.metric("Piétons et chiens", int((passages.ligne == "pietons").sum()))
c3.metric("Événements sur la chaussée", len(evenements))

gauche, droite = st.columns([1, 1])
with gauche:
    st.subheader("Par classe et par sens")
    if len(passages):
        st.dataframe(pd.crosstab(passages.classe, passages.sens, margins=True, margins_name="total"),
                     width="stretch")
with droite:
    st.subheader("Flux par minute")
    if len(passages):
        flux = passages.assign(minute=(passages.image / FPS // 60).astype(int) + 1)
        st.altair_chart(alt.Chart(flux).mark_bar().encode(
            x=alt.X("minute:O", title="minute"), y=alt.Y("count()", title="passages"),
            color=alt.Color("classe:N", title=None)), width="stretch")

st.subheader("Événements")
st.caption(f"Chaussée : {origine}.")
if len(evenements):
    vue = evenements.assign(debut=(evenements.debut / FPS).round(1), fin=(evenements.fin / FPS).round(1))
    st.dataframe(vue.rename(columns={"debut": "début (s)", "fin": "fin (s)"}), hide_index=True,
                 width="stretch")

video = RACINE / f"outputs/suivi/{stem}.mp4"
if video.exists():
    st.subheader("Vidéo annotée (floutage approximatif)")
    st.video(str(video))
    st.caption("La vidéo montre les lignes d'origine, pas celles des curseurs.")

d1, d2 = st.columns(2)
d1.download_button("Passages (CSV)", passages.to_csv(index=False, sep=";"), f"{stem}_passages.csv")
d2.download_button("Événements (CSV)", evenements.to_csv(index=False, sep=";"), f"{stem}_evenements.csv")
