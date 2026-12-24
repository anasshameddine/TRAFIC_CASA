import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evenements import detecter_evenements


def route(x, y):
    return 500 <= y <= 700


def obs(ident, classe, images, x, bas, pas=0):
    return [(i, ident, classe, 0.9, x + pas * i - 20, bas - 100, x + pas * i + 20, bas) for i in images]


def test_pieton_avec_vehicule_qui_passe():
    o = obs(1, "pieton", range(40), 600, 650) + obs(2, "voiture", range(40), 300, 600, pas=5)
    assert [e["type"] for e in detecter_evenements(o, route, 1920)] == ["piéton près d'un véhicule"]


def test_vehicule_arrete_ou_pieton_sur_le_trottoir():
    assert detecter_evenements(obs(1, "pieton", range(40), 600, 650)
                               + obs(2, "voiture", range(40), 300, 600), route, 1920) == []
    assert detecter_evenements(obs(1, "pieton", range(40), 600, 900)
                               + obs(2, "voiture", range(40), 300, 600, pas=5), route, 1920) == []


def test_chien_seul_sur_la_chaussee():
    assert len(detecter_evenements(obs(3, "chien", range(20), 600, 650), route, 1920)) == 1
