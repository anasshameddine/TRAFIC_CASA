# Analyse du trafic urbain au Maroc

Compter les véhicules et les piétons d'un carrefour réel, repérer les piétons et les chiens sur la
chaussée. Projet du cours Image and Audio Processing (sujet n°21, *Vehicle Counting and Tracking*).
Aucun modèle n'est entraîné.

## Chaîne de traitement

Détection (YOLO11s ou RT-DETR-l) → suivi (ByteTrack ou BoT-SORT) → comptage par ligne →
événements sur la chaussée (zone SegFormer, ou zone dessinée à la main) → tableau de bord.

## Installation et lancement (Windows)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

La vidéo n'est pas dans le dépôt. Source : « Traffic on Avenue Mohamed V crossing in Marrakech »,
https://www.youtube.com/watch?v=Q1i_aI5LMVM (usage académique). La placer dans `videos/`, extraire la
minute 5 à 10 dans `videos/scene1.mp4`, puis `python scripts/decouper.py`.

```powershell
python scripts/suivre.py --scene 1 --suiveur bytetrack
python scripts/segmenter.py --scene 1
python scripts/analyser_evenements.py --scene 1
streamlit run app.py
python -m pytest -q tests
```

## Résultats (scène 1, une minute)

### Détection, 40 images, objets proches

| Classe | Objets | YOLO11s | RT-DETR-l |
|---|---|---|---|
| piéton | 146 | 0,950 | 0,948 |
| voiture | 129 | 0,936 | 0,938 |
| moto | 69 | 0,782 | 0,772 |
| camion | 9 | 0,822 | 0,881 |
| vélo | 2 | 1,000 | 0,833 |
| **mAP50** | 355 | **0,898** | **0,874** |

Vitesse sur RTX 2050 : 42,5 images/s (YOLO11s), 9,1 images/s (RT-DETR-l).

### Comptage, détecteur YOLO11s

| Classe | Manuel | ByteTrack | BoT-SORT |
|---|---|---|---|
| voiture | 21 | 28 | 27 |
| moto | 12 | 13 | 13 |
| bus | 0 | 0 | 1 |
| camion | 1 | 2 | 3 |
| **véhicules** | 34 | 43 (26,5 % d'écart) | 44 (29,4 %) |
| **piétons** | 7 | 7 (0 %) | 5 (28,6 %) |

ByteTrack est retenu. La cible piétons (25 % au plus) est atteinte sur le total ; **la cible
véhicules (15 % au plus) ne l'est pas**. Un contrôle visuel suggère que le comptage manuel a pu
ignorer des voitures de la voie du fond : à recompter avant de conclure.

## Limites

- Une seule scène sur les trois prévues ; aucun chien visible, l'événement « chien » n'est testé
  que sur des données artificielles.
- La vérité terrain de détection a été pré-annotée par Faster R-CNN puis **corrigée par une IA**
  (Claude), sans vérification humaine complète. Les scores sont probablement optimistes.
- Deux règles (hauteur minimale de 86 px, suppression des doublons) ont été ajoutées après examen
  de la minute de test : l'erreur de comptage est donc optimiste pour une nouvelle scène.
- Les événements ne sont pas encore évalués (`data/evenements_manuels.csv` à remplir).
- Le petit taxi est compté comme voiture ; le tricycle de charge n'a pas de classe.
- Le floutage des visages et des plaques est approximatif : ne pas diffuser la vidéo sans la
  revoir. Loi 09-08 (CNDP). Ce dépôt doit rester privé (images non floutées).
