
# ===== 1. Préparer l'environnement AVANT d'importer l'application =====

import os

# app.py lit MODEL_URI au moment de l'importation
# On indique le chemin du dossier contenant le modèle
os.environ["MODEL_URI"] = "model"

from fastapi.testclient import TestClient
from app import app

# Création d'un client de test HTTP
# Aucun serveur ni port n'est nécessaire
client = TestClient(app)


# ===== 2. Données communes utilisées dans les tests =====

CLIENT = {
    "age": 35,
    "salaire": 2500,
    "abonnement": "Standard",
    "anciennete": 1,
    "consommation": 10
}


# ===== 3. Les tests unitaires =====

# Test 1 : vérifier que l'API fonctionne correctement
def test_health():
    reponse = client.get("/health")

    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


# Test 2 : vérifier qu'un client à risque est détecté
def test_client_a_risque_part():
    # Faible consommation et faible ancienneté
    # Le modèle doit prédire un départ (churn = 1)

    reponse = client.post("/predict", json=CLIENT)

    assert reponse.status_code == 200
    assert reponse.json()["churn"] == 1


# Test 3 : vérifier qu'un client fidèle reste
def test_client_fidele_reste():
    fidele = dict(
        CLIENT,
        age=50,
        salaire=4000,
        abonnement="Premium",
        anciennete=10,
        consommation=80
    )

    reponse = client.post("/predict", json=fidele)

    assert reponse.status_code == 200
    assert reponse.json()["churn"] == 0


# Test 4 : vérifier le rejet des données invalides
def test_donnee_invalide_refusee():
    mauvais = dict(CLIENT, age="abc")

    reponse = client.post("/predict", json=mauvais)

    # Code HTTP 422 : données envoyées invalides
    assert reponse.status_code == 422
