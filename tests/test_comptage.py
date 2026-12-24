import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from comptage import compter, erreurs, totaux

LIGNES = {"vehicules": [(500, 0), (500, 1000)]}


def piste(xs, classe="voiture", ident=1, bas=600):
    return [(i, ident, classe, 0.9, x - 50, bas - 100, x + 50, bas) for i, x in enumerate(xs)]


def test_un_passage_compte_une_fois_avec_son_sens():
    p = compter(piste(range(300, 720, 20)), LIGNES)
    assert [(x["classe"], x["sens"]) for x in p] == [("voiture", "gauche->droite")]


def test_tremblement_sur_la_ligne_non_compte():
    assert compter(piste([495, 505] * 10), LIGNES) == []


def test_aller_retour_compte_une_seule_fois():
    xs = list(range(300, 720, 20)) + list(range(720, 300, -20))
    assert len(compter(piste(xs), LIGNES)) == 1


def test_piste_trop_jeune_ignoree():
    assert compter(piste([400, 600]), LIGNES) == []


def test_passage_hors_du_segment_ignore():
    assert compter(piste(range(300, 720, 20), bas=1200), LIGNES) == []


def test_conducteur_de_moto_pas_compte_comme_pieton():
    lignes = {"pietons": [(500, 0), (500, 1000)], "vehicules": [(500, 0), (500, 1000)]}
    obs = piste(range(300, 720, 20), "moto", 1) + piste(range(300, 720, 20), "pieton", 2, bas=580)
    assert totaux(compter(obs, lignes)) == {"moto": 1}


def test_meme_objet_sous_deux_numeros_compte_une_fois():
    obs = piste(range(300, 720, 20), ident=1) + piste(range(300, 720, 20), ident=2)
    assert len(compter(obs, LIGNES)) == 1


def test_objet_lointain_ignore():
    obs = [(i, 1, "voiture", 0.9, x - 20, 560, x + 20, 600) for i, x in enumerate(range(300, 720, 20))]
    assert compter(obs, LIGNES) == []


def test_erreur_relative():
    lignes = dict(((l[0], l[1]), l[2:]) for l in erreurs({"voiture": 18}, {"voiture": 20}))
    assert lignes[("vehicules", "voiture")] == (20, 18, 10.0)
