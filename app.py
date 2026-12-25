"""Tableau de bord du carrefour. Lancer avec : streamlit run app.py"""
import csv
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
from video import flouter  # noqa: E402

FPS = 30000 / 1001
GROUPES = {"vehicules": "Véhicules", "pietons": "Piétons et chiens"}
TEINTES = alt.Scale(domain=list(GROUPES.values()), range=["#2a78d6", "#eb6834"])
SENS = alt.Scale(domain=["vers la droite", "vers la gauche"], range=["#1baf7a", "#4a3aa7"])
NOMS = {"voiture": "Voitures", "moto": "Motos", "pieton": "Piétons", "camion": "Camions",
        "bus": "Bus", "velo": "Vélos", "chien": "Chiens"}

st.set_page_config(page_title="Carrefour : comptage", layout="wide")


def lire_json(chemin, defaut):
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else defaut


lignes_rel = lire_json(RACINE / "src/lignes.json", {})
infos = lire_json(RACINE / "src/scenes.json", {})


def libelle(s):
    return f"Scène {s[5:]}" + (f" : {infos[s]}" if s in infos else "")


def comptage_manuel(scene):
    """(lignes présentes, valeurs remplies) pour une scène."""
    chemin = RACINE / "data/comptage_manuel.csv"
    if not chemin.exists():
        return False, {}
    with open(chemin, encoding="utf-8-sig") as f:
        lignes = [r for r in csv.DictReader(f, delimiter=";") if r["scene"] == scene]
    return bool(lignes), {r["classe"]: int(r["nombre"]) for r in lignes if r["nombre"]}


def en_attente(scene):
    presentes, valeurs = comptage_manuel(scene)
    return presentes and not valeurs


def tableau_passages(observations, lignes):
    p = pd.DataFrame(compter(observations, lignes), columns=["image", "id", "classe", "ligne", "sens"])
    p["groupe"] = p.ligne.map(GROUPES)
    p["type"] = p.classe.map(NOMS)
    p["direction"] = np.where(p.sens.str.endswith("droite"), "vers la droite", "vers la gauche")
    p["seconde"] = p.image / FPS
    return p


@st.cache_data
def lire(chemin, date):
    return lire_pistes(Path(chemin))


@st.cache_data
def image_de_fond(chemin, numero, date):
    cap = cv2.VideoCapture(chemin)
    cap.set(cv2.CAP_PROP_POS_FRAMES, numero)
    _, frame = cap.read()
    cap.release()
    return frame


@st.cache_data
def decor(chemin, date):
    """Décor sans les passants : médiane de 25 images réparties sur la minute."""
    cap = cv2.VideoCapture(chemin)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    images = []
    for n in np.linspace(0, max(0, total - 2), 25).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
        ok, frame = cap.read()
        if ok:
            images.append(frame)
    cap.release()
    return np.median(np.stack(images), axis=0).astype(np.uint8)


with st.sidebar:
    st.header("Réglages")
    scene = st.selectbox("Scène", sorted(lignes_rel), format_func=libelle)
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

st.title("Ce qui passe au carrefour")
st.caption(f"Avenue Mohamed V, Marrakech. {libelle(scene)}.")
st.caption("Projet réalisé par Anass Hameddine, Asmaa Naib et Adnane Bakhi.")

video_source = RACINE / f"data/test_{scene}.mp4"
if not video_source.exists():
    st.info(f"Vidéo absente : {video_source.name}")
    st.stop()
if en_attente(scene):
    st.warning("Minute de contrôle : les résultats restent masqués tant que le comptage manuel "
               "n'est pas rempli dans data/comptage_manuel.csv.")
    st.stop()

fond = image_de_fond(str(video_source), 600, video_source.stat().st_mtime).copy()
h, l = fond.shape[:2]
with st.expander("Lignes de comptage"):
    lignes = {}
    for colonne, (groupe, pts) in zip(st.columns(2), lignes_rel[scene].items()):
        with colonne:
            st.write(GROUPES[groupe])
            (xa, ya), (xb, yb) = pts
            xa, xb = st.slider("de gauche à droite", 0.0, 1.0, (xa, xb), key=scene + groupe + "x")
            y1, y2 = st.slider("de haut en bas", 0.0, 1.0, (min(ya, yb), max(ya, yb)), key=scene + groupe + "y")
            lignes[groupe] = [(xa * l, y1 * h), (xb * l, y2 * h)]
    apercu = fond.copy()
    for groupe, (a, b) in lignes.items():
        cv2.line(apercu, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                 (214, 120, 42) if groupe == "vehicules" else (52, 104, 235), 8)
    st.image(apercu, channels="BGR", width="stretch")

if not pistes.exists():
    st.info("Pas encore d'analyse pour ce choix. Lancez-la depuis la barre de gauche.")
    st.stop()

observations = lire(str(pistes), pistes.stat().st_mtime)
obs = pd.DataFrame(observations, columns=["image", "id", "classe", "conf", "x1", "y1", "x2", "y2"])
passages = tableau_passages(observations, lignes)
sur_chaussee, origine = zone(scene[5:], l, h)
evenements = pd.DataFrame(detecter_evenements(observations, sur_chaussee, l),
                          columns=["debut", "fin", "id", "type"])
duree = max(1.0, (obs.image.max() + 1) / FPS) if len(obs) else 1.0

nv = int((passages.ligne == "vehicules").sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Véhicules comptés", nv, help="Franchissements de la ligne véhicules")
c2.metric("Piétons et chiens comptés", int((passages.ligne == "pietons").sum()),
          help="Franchissements de la ligne piétons")
c3.metric("Débit de véhicules", f"{nv / duree * 60:.0f} par min")
c4.metric("Événements sur la chaussée", len(evenements), help="Alertes automatiques, à vérifier à l'œil")

vue, temps, image, scenes, controle = st.tabs(
    ["Vue d'ensemble", "Dans le temps", "Sur l'image", "Toutes les scènes", "Vérification"])

with vue:
    st.subheader("Qui est passé, et dans quel sens")
    if len(passages):
        parts = passages.type.value_counts()
        st.write(f"**{parts.index[0]}** : la classe la plus fréquente, {parts.iloc[0]} passages "
                 f"sur {len(passages)} ({parts.iloc[0] / len(passages):.0%}).")
        compte = passages.groupby(["type", "direction"]).size().reset_index(name="passages")
        total = compte.groupby("type", as_index=False).passages.sum()
        ordre = total.sort_values("passages", ascending=False).type.tolist()
        base = alt.Chart(compte).encode(y=alt.Y("type:N", sort=ordre, title=None))
        barres = base.mark_bar(size=26, stroke="white", strokeWidth=2).encode(
            x=alt.X("passages:Q", title="nombre de passages"),
            color=alt.Color("direction:N", scale=SENS, title=None, legend=alt.Legend(orient="top")),
            tooltip=["type", "direction", "passages"])
        valeurs = alt.Chart(total).mark_text(align="left", dx=6, fontSize=14).encode(
            y=alt.Y("type:N", sort=ordre), x="passages:Q", text="passages:Q")
        st.altair_chart((barres + valeurs).properties(height=alt.Step(44)), width="stretch")
        st.dataframe(pd.crosstab(passages.type, passages.direction, margins=True, margins_name="total"),
                     width="stretch")
    else:
        st.info("Aucun passage avec ces lignes.")

with temps:
    st.subheader("Passages toutes les 10 secondes")
    if len(passages):
        flux = passages.assign(debut=(passages.seconde // 10) * 10)
        flux = flux.groupby(["debut", "groupe"]).size().reset_index(name="passages")
        flux["tranche"] = flux.debut.map(lambda s: f"{int(s)} à {int(s) + 10} s")
        pic = flux.groupby("tranche").passages.sum()
        st.write(f"Pic entre **{pic.idxmax()}** : {pic.max()} passages.")
        ordre = flux.sort_values("debut").tranche.unique().tolist()
        st.altair_chart(alt.Chart(flux).mark_bar(stroke="white", strokeWidth=2).encode(
            x=alt.X("tranche:O", sort=ordre, title="temps", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("passages:Q", title="nombre de passages"),
            color=alt.Color("groupe:N", scale=TEINTES, title=None, legend=alt.Legend(orient="top")),
            tooltip=["tranche", "groupe", "passages"]), width="stretch")

    st.subheader("Monde visible à l'image")
    st.caption("Nombre d'objets détectés en même temps, moyenne par seconde.")
    presents = obs.assign(groupe=np.where(obs.classe.isin(["pieton", "chien"]),
                                          GROUPES["pietons"], GROUPES["vehicules"]))
    presents = presents.groupby(["image", "groupe"]).size().unstack(fill_value=0)
    presents = presents.reindex(range(int(obs.image.max()) + 1), fill_value=0)
    presents = presents.groupby((presents.index / FPS).astype(int)).mean()
    presents = presents.rename_axis("seconde").reset_index().melt("seconde", var_name="groupe", value_name="objets")
    st.altair_chart(alt.Chart(presents).mark_line(strokeWidth=2).encode(
        x=alt.X("seconde:Q", title="temps (secondes)"), y=alt.Y("objets:Q", title="objets à l'image"),
        color=alt.Color("groupe:N", scale=TEINTES, title=None, legend=alt.Legend(orient="top")),
        tooltip=["seconde", "groupe", alt.Tooltip("objets:Q", format=".1f")]), width="stretch")

    st.subheader("Frise des événements")
    st.caption(f"Chaque barre est une alerte, du début à la fin. Chaussée : {origine}.")
    if len(evenements):
        frise = evenements.assign(debut=(evenements.debut / FPS).round(1), fin=(evenements.fin / FPS).round(1))
        frise["objet"] = "n° " + frise.id.astype(str)
        st.altair_chart(alt.Chart(frise).mark_bar(size=10, cornerRadius=4, color="#eb6834").encode(
            x=alt.X("debut:Q", title="temps (secondes)", scale=alt.Scale(domain=[0, float(duree)])), x2="fin:Q",
            y=alt.Y("objet:N", title=None, sort=alt.SortField("debut")),
            tooltip=["type", "objet", "debut", "fin"]).properties(height=alt.Step(18)), width="stretch")
        st.dataframe(frise[["debut", "fin", "id", "type"]].rename(
            columns={"debut": "début (s)", "fin": "fin (s)"}), hide_index=True, width="stretch")
    else:
        st.info("Aucun événement détecté.")

with image:
    st.subheader("Trajectoires")
    st.caption("Bleu : véhicules. Orange : piétons et chiens. Le point suivi est le bas de chaque objet.")
    vide = decor(str(video_source), video_source.stat().st_mtime)
    carte = cv2.addWeighted(vide, 0.55, np.full_like(vide, 255), 0.45, 0)
    densite = np.zeros((h, l), np.float32)
    for _, piste in obs.groupby("id"):
        if len(piste) < 10:
            continue
        points = np.column_stack([(piste.x1 + piste.x2) / 2, piste.y2]).astype(np.int32)
        couleur = (52, 104, 235) if piste.classe.mode()[0] in ("pieton", "chien") else (214, 120, 42)
        cv2.polylines(carte, [points], False, couleur, 3, cv2.LINE_AA)
        x = np.clip(points[:, 0], 0, l - 1)
        y = np.clip(points[:, 1], 0, h - 1)
        np.add.at(densite, (y, x), 1)
    st.image(carte, channels="BGR", width="stretch")

    st.subheader("Zones les plus occupées")
    st.caption("Plus la couleur est foncée, plus des objets sont passés ou restés à cet endroit.")
    densite = cv2.GaussianBlur(densite, (0, 0), 18)
    force = np.power(densite / (densite.max() or 1), 0.35)[..., None]
    gris = cv2.cvtColor(cv2.cvtColor(vide, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.55 + 110
    teinte = np.array([20, 40, 170], np.float32)
    chaleur = gris * (1 - 0.9 * force) + teinte * 0.9 * force
    st.image(chaleur.astype(np.uint8), channels="BGR", width="stretch")

    video = RACINE / f"outputs/suivi/{stem}.mp4"
    if video.exists():
        st.subheader("Vidéo annotée (floutage approximatif)")
        st.video(str(video))
        st.caption("La vidéo montre les lignes d'origine, pas celles des curseurs.")

with scenes:
    st.subheader("Comparer les séquences")
    st.caption("Même carrefour à des moments différents. Lignes d'origine de chaque scène.")
    bilan = []
    for s in sorted(lignes_rel):
        f = RACINE / f"outputs/suivi/{s}_{Path(detecteur).stem}_{suiveur}_pistes.csv"
        if not f.exists() or en_attente(s):
            continue
        rel = lignes_rel[s]
        p = tableau_passages(lire(str(f), f.stat().st_mtime),
                             {g: [(x * l, y * h) for x, y in pts] for g, pts in rel.items()})
        for g, nom in GROUPES.items():
            bilan.append({"scène": f"Scène {s[5:]}", "groupe": nom, "passages": int((p.ligne == g).sum()),
                          "moment": infos.get(s, "")})
    if bilan:
        bilan = pd.DataFrame(bilan)
        base = alt.Chart(bilan).encode(x=alt.X("groupe:N", title=None, axis=None),
                                       y=alt.Y("passages:Q", title="nombre de passages"))
        couche = base.mark_bar(size=28).encode(
            color=alt.Color("groupe:N", scale=TEINTES, title=None, legend=alt.Legend(orient="top")),
            tooltip=["scène", "moment", "groupe", "passages"])
        couche += base.mark_text(dy=-8, fontSize=13).encode(text="passages:Q")
        st.altair_chart(couche.properties(width=90, height=300).facet(
            column=alt.Column("scène:N", title=None)))
        st.dataframe(bilan.pivot_table(index=["scène", "moment"], columns="groupe", values="passages").reset_index(),
                     hide_index=True, width="stretch")

with controle:
    st.subheader("La machine contre le comptage à la main")
    _, manuel = comptage_manuel(scene)
    if manuel:
        auto = passages.classe.value_counts()
        lignes_c = [{"type": NOMS[c], "source": src, "passages": int(n)}
                    for c, m in manuel.items() if m or auto.get(c, 0)
                    for src, n in (("à la main", m), ("automatique", auto.get(c, 0)))]
        comp = pd.DataFrame(lignes_c)
        base = alt.Chart(comp).encode(y=alt.Y("source:N", title=None, sort=["à la main", "automatique"]),
                                      x=alt.X("passages:Q", title="nombre de passages"))
        couche = base.mark_bar(size=16).encode(
            color=alt.Color("source:N", title=None, legend=None,
                            scale=alt.Scale(domain=["à la main", "automatique"], range=["#8a8a85", "#2a78d6"])),
            tooltip=["type", "source", "passages"])
        couche += base.mark_text(align="left", dx=5).encode(text="passages:Q")
        st.altair_chart(couche.properties(height=alt.Step(24), width=600).facet(
            row=alt.Row("type:N", title=None)))
    else:
        st.info("Pas de comptage manuel pour cette scène : les chiffres ne sont pas vérifiés.")

d1, d2 = st.columns(2)
d1.download_button("Passages (CSV)", passages[["image", "id", "classe", "ligne", "sens"]].to_csv(index=False, sep=";"),
                   f"{stem}_passages.csv")
d2.download_button("Événements (CSV)", evenements.to_csv(index=False, sep=";"), f"{stem}_evenements.csv")
