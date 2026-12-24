"""Comptage par franchissement de ligne à partir des pistes d'un suiveur.

Une observation = (image, id, classe, confiance, x1, y1, x2, y2).
Aucune dépendance aux modèles : la logique se teste seule.
"""
from collections import Counter, defaultdict

GROUPES = {"vehicules": ("voiture", "moto", "bus", "camion", "velo"),
           "pietons": ("pieton", "chien")}
MARGE = 10       # pixels : zone morte autour de la ligne
AGE_MINIMUM = 5  # observations avant qu'un objet puisse être compté
HAUTEUR_MINIMUM = 86  # pixels (8 % d'une image 1080p) : en dessous, objet trop lointain
DOUBLON_IMAGES = 10   # deux passages aussi proches dans le temps et superposés
DOUBLON_IOU = 0.6     # sont le même objet suivi sous deux numéros


def iou(a, b):
    largeur = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    hauteur = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    commun = largeur * hauteur
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - commun
    return commun / union if union > 0 else 0


def distance_signee(p, a, b):
    """Distance en pixels du point p à la droite (a, b) ; le signe donne le côté."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / ((dx * dx + dy * dy) ** 0.5)


def coupe_segment(p, q, a, b):
    """Vrai si le trajet p -> q passe entre les extrémités a et b de la ligne."""
    return distance_signee(a, p, q) * distance_signee(b, p, q) <= 0 if p != q else False


def sens_du_passage(p, q, a, b):
    """Sens lisible : horizontal pour une ligne verticale, vertical sinon."""
    if abs(b[1] - a[1]) >= abs(b[0] - a[0]):
        return "gauche->droite" if q[0] > p[0] else "droite->gauche"
    return "haut->bas" if q[1] > p[1] else "bas->haut"


def est_conducteur(personne, deux_roues):
    """Une personne dont les pieds sont dans la boîte d'une moto ou d'un vélo la conduit."""
    centre, bas = (personne[0] + personne[2]) / 2, personne[3]
    return any(m[0] <= centre <= m[2] and m[1] <= bas <= m[3] + 0.1 * (m[3] - m[1])
               for m in deux_roues)


def ids_conducteurs(observations):
    """Pistes « piéton » qui sont un conducteur sur plus de la moitié de leurs images."""
    deux_roues = defaultdict(list)
    for image, _, classe, _, *boite in observations:
        if classe in ("moto", "velo"):
            deux_roues[image].append(boite)
    total, dessus = Counter(), Counter()
    for image, ident, classe, _, *boite in observations:
        if classe == "pieton":
            total[ident] += 1
            dessus[ident] += est_conducteur(boite, deux_roues[image])
    return {i for i in total if dessus[i] > total[i] / 2}


def compter(observations, lignes, marge=MARGE, age_minimum=AGE_MINIMUM,
            hauteur_minimum=HAUTEUR_MINIMUM):
    """lignes : {"vehicules": [a, b], "pietons": [a, b]} en pixels.

    Renvoie la liste des passages ; un objet compte au plus une fois par ligne.
    Le point suivi est le milieu du bas de la boîte (contact avec le sol).
    """
    conducteurs = ids_conducteurs(observations)
    votes = defaultdict(Counter)
    ages, dernier, comptes, passages = Counter(), {}, set(), []
    boites = []  # (image, ligne, boîte) des passages déjà retenus
    for image, ident, classe, conf, x1, y1, x2, y2 in sorted(observations, key=lambda o: o[0]):
        votes[ident][classe] += conf
        ages[ident] += 1
        point = ((x1 + x2) / 2, y2)
        majoritaire = votes[ident].most_common(1)[0][0]
        for groupe, (a, b) in lignes.items():
            d = distance_signee(point, a, b)
            if abs(d) <= marge:
                continue
            cle = (ident, groupe)
            avant = dernier.get(cle)
            dernier[cle] = (d > 0, point)
            if (avant is None or avant[0] == (d > 0) or cle in comptes
                    or ages[ident] < age_minimum
                    or majoritaire not in GROUPES[groupe]
                    or (majoritaire == "pieton" and ident in conducteurs)
                    or y2 - y1 < hauteur_minimum
                    or not coupe_segment(avant[1], point, a, b)):
                continue
            comptes.add(cle)
            boite = (x1, y1, x2, y2)
            if any(g == groupe and image - i <= DOUBLON_IMAGES and iou(boite, autre) > DOUBLON_IOU
                   for i, g, autre in boites):
                continue
            boites.append((image, groupe, boite))
            passages.append({"image": image, "id": ident, "classe": majoritaire,
                             "ligne": groupe, "sens": sens_du_passage(avant[1], point, a, b)})
    return passages


def totaux(passages):
    return Counter(p["classe"] for p in passages)


def erreurs(automatique, manuel):
    """Lignes (groupe, classe, manuel, auto, erreur en %) ; erreur vide si manuel = 0."""
    sortie = []
    for groupe, classes in GROUPES.items():
        for c in classes:
            m, a = manuel.get(c, 0), automatique.get(c, 0)
            sortie.append((groupe, c, m, a, round(100 * abs(a - m) / m, 1) if m else ""))
        m = sum(manuel.get(c, 0) for c in classes)
        a = sum(automatique.get(c, 0) for c in classes)
        sortie.append((groupe, "TOTAL", m, a, round(100 * abs(a - m) / m, 1) if m else ""))
    return sortie
