# Sources et rôle des données de carburant

## Jeu d'entraînement

L'entraînement supervisé utilise le jeu public **Aircraft Fuel Burn Estimation Data Challenge**, publié sur Zenodo par Junzi Sun, Enrico Spinielli et Martin Strohmeier. Le jeu fournit des trajectoires ADS-B fusionnées avec des rapports ACARS ainsi que des labels `fuel_kg` par intervalle. Les labels proviennent de différences entre rapports successifs de carburant à bord. La version publiée comprend 15 761 vols, 193 275 intervalles de carburant et 27 types d'avions, et est sous licence CC BY 4.0.

- Record et fichiers : https://zenodo.org/records/19184662
- README et schéma des champs : https://zenodo.org/records/19184662/files/readme.txt?download=1
- Publication : https://doi.org/10.59490/joas.2026.8750

Le script `backend/download_dataset.py` ne récupère que les fichiers `*_train` nécessaires à l'entraînement. `backend/train_model.py` agrège les trajectoires par intervalle ACARS, calcule la cible en kg/h, puis évalue le modèle sur des vols séparés de ceux d'entraînement.

## Limite entre historique et trafic en direct

Les vols de ce benchmark sont anonymisés par `flight_id`. Ils ne sont pas identifiés comme un avion ICAO24 particulier du flux OpenSky. L'entraînement permet d'apprendre des relations entre le type/les caractéristiques ADS-B et les intervalles de carburant mesurés dans l'historique; il ne fournit pas le carburant réel de chaque avion observé aujourd'hui.

OpenSky ne fournit pas systématiquement le type exact d'avion dans ses vecteurs publics. Le code cherche donc, en option, un fichier `backend/data/aircraft_types.csv` avec colonnes `icao24,typecode`. Sans ce fichier ou sans saisie manuelle, l'inférence utilise `UNKNOWN`; la précision peut alors baisser.

## Modèle

Le pipeline apprend sur les valeurs ACARS de débit (kg/h) et les variables ADS-B d'altitude, vitesse sol, vitesse verticale et type d'avion. La validation est groupée par vol afin que des intervalles du même vol ne se retrouvent pas à la fois dans train et test. Les mesures MAE, RMSE, MAPE et le 90e percentile d'erreur absolue sont sauvegardés dans `backend/models/metrics.json`.

Le modèle reste à valider sur les types, saisons et opérateurs cibles avant tout usage sérieux. Pour un accès aux valeurs réelles d'un vol vivant, il faut un flux ACARS/QAR autorisé fourni par l'opérateur; ADS-B seul ne peut pas les révéler.
