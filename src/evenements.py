"""Événements sur la chaussée : piéton pendant qu'un véhicule passe, chien."""
from collections import defaultdict

from comptage import GROUPES, ids_conducteurs

DUREE_MINIMUM = 15   # images sur la chaussée (environ 0,5 s)
PROXIMITE = 0.25     # distance max piéton-véhicule, en part de la largeur
MOUVEMENT = 15       # pixels parcourus en 10 images pour dire qu'un véhicule passe
PAUSE_MAXIMUM = 30   # images : au-delà, c'est un nouvel épisode


def detecter_evenements(observations, sur_chaussee, largeur):
    """sur_chaussee(x, y) -> bool. Un événement par épisode et par objet."""
    conducteurs = ids_conducteurs(observations)
    positions = {(o[1], o[0]): ((o[4] + o[6]) / 2, o[7]) for o in observations}
    vehicules = defaultdict(list)
    for image, ident, classe, *_ in observations:
        if classe in GROUPES["vehicules"]:
            x, y = positions[(ident, image)]
            avant = positions.get((ident, image - 10))
            if (avant and sur_chaussee(x, y)
                    and abs(x - avant[0]) + abs(y - avant[1]) >= MOUVEMENT):
                vehicules[image].append((x, y))
    episodes = defaultdict(list)
    for image, ident, classe, *_ in sorted(observations):
        if classe not in GROUPES["pietons"] or (classe == "pieton" and ident in conducteurs):
            continue
        x, y = positions[(ident, image)]
        if not sur_chaussee(x, y):
            continue
        if classe == "pieton" and not any(
                ((x - a) ** 2 + (y - b) ** 2) ** 0.5 <= PROXIMITE * largeur
                for a, b in vehicules[image]):
            continue
        liste = episodes[(ident, classe)]
        if liste and image - liste[-1][-1] <= PAUSE_MAXIMUM:
            liste[-1].append(image)
        else:
            liste.append([image])
    sortie = []
    for (ident, classe), liste in episodes.items():
        for images in liste:
            if len(images) >= DUREE_MINIMUM:
                type_ = "chien sur la chaussée" if classe == "chien" else "piéton près d'un véhicule"
                sortie.append({"debut": images[0], "fin": images[-1], "id": ident, "type": type_})
    return sorted(sortie, key=lambda e: e["debut"])
