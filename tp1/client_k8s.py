import sys
import requests

url = sys.argv[1]

customer = {
    "age": 35,
    "salaire": 2500,
    "abonnement": "Standard",
    "anciennete": 1,
    "consommation": 10
}

for i in range(20):
    r = requests.post(url + "/predict", json=customer)
    print(i + 1, r.status_code, r.json())