# Aircraft Fuel Intelligence

Dashboard React/Leaflet et API FastAPI pour visualiser les positions reçues par ADS-B via OpenSky et produire des estimations indicatives de débit carburant. Le projet prend en charge un modèle supervisé entraîné sur des trajectoires historiques rapprochées de mesures ACARS. Les données et le modèle entraîné ne sont pas inclus dans le ZIP; l’entraînement est une étape séparée.

## Démarrer sous Windows avec Docker

Prérequis : Docker Desktop avec Docker Compose, une connexion Internet et suffisamment d’espace disque. Extrais le ZIP, ouvre PowerShell à la racine `aircraft-fuel-intelligence`, puis démarre l’application :

```powershell
docker compose up --build
```

Le dashboard est accessible sur http://localhost:5173 et la documentation API sur http://localhost:8000/docs. La carte et le tableau utilisent les positions du dernier relevé OpenSky; la liste latérale affiche les 50 premiers résultats, tandis que les marqueurs couvrent le relevé reçu.

Le frontend installe ses dépendances npm dans le conteneur. Si tu exécutes le frontend directement sous Windows, ouvre un deuxième PowerShell et lance :

```powershell
cd frontend
npm install
npm run dev
```

Cette installation inclut `react-leaflet`, nécessaire à la carte. Si Vite signale encore que ce module est introuvable, arrête Vite, exécute `npm install` dans le dossier `frontend`, puis relance `npm run dev`.

## Télécharger les données ACARS et entraîner le modèle

Le modèle utilise le jeu public EUROCONTROL PRC 2025 publié sur Zenodo. Les rapports ACARS fournissent des variations de carburant embarqué réelles dans des vols historiques; les trajectoires ADS-B permettent de créer les variables d’entrée. Le téléchargement des seuls fichiers d’entraînement demande environ **3,3 Go**. Prévois plusieurs Go d’espace supplémentaire pour l’extraction temporaire, les dépendances et le modèle. Le ZIP du projet ne contient ni le jeu de données ni les poids du modèle.

Laisse tourner les services Docker, puis, dans un autre PowerShell à la racine du projet, exécute :

```powershell
docker compose exec backend python download_dataset.py
docker compose exec backend python train_model.py
docker compose restart backend
```

Le premier téléchargement peut prendre un certain temps. Le script conserve les fichiers déjà téléchargés en cas d’échec afin de pouvoir les réutiliser au prochain lancement. Le modèle et les métriques sont sauvegardés localement dans `backend/models/`; les données dans `backend/data/eurocontrol_prc_2025/`. Ils persistent au redémarrage, mais sont exclus du ZIP et de Git.

Après redémarrage, le bandeau du dashboard doit indiquer « Modèle ACARS entraîné chargé ». Les valeurs affichées sur la carte, dans le résumé et dans les prédictions viennent alors du modèle. Si aucun modèle n’est présent ou s’il ne peut pas être chargé, le service utilise un fallback heuristique, explicitement signalé comme indicatif.

## Type d’avion et prédictions en direct

OpenSky ne fournit pas toujours le type exact d’avion dans les états publics. Dans le formulaire de prédiction, tu peux saisir manuellement un code de type tel que `A320` ou `B738`. Pour associer les types au trafic automatiquement, copie `backend/data/aircraft_types.csv.example` vers `backend/data/aircraft_types.csv` et ajoute des lignes `icao24,typecode`, par exemple `4d2508,A320`. Utilise une source fiable et respecte ses conditions d’utilisation. Si le type reste inconnu, le modèle reçoit `UNKNOWN`, ce qui peut dégrader la précision.

Les intervalles d’un même vol ne sont pas séparés entre apprentissage et validation : la séparation est faite par identifiant de vol. Le fichier `backend/models/metrics.json` contient notamment MAE, RMSE, MAPE, le nombre de vols de test et le 90e percentile des erreurs absolues. La fourchette affichée pour une prédiction est fondée sur cette erreur historique agrégée. Elle n’est ni garantie, ni une mesure du vol courant. Les vols anonymisés du jeu d’entraînement ne sont pas reliés par ICAO24 aux avions suivis en direct. Pour obtenir la consommation réelle d’un vol vivant, il faudrait un flux ACARS/QAR autorisé par son opérateur; ADS-B seul ne révèle pas cette mesure.

Les résultats sont à valider sur les types d’avions, opérateurs et conditions d’utilisation visés avant tout usage opérationnel. Les métriques générales du jeu ne garantissent pas la précision sur chaque appareil ni sur chaque vol.

## Trafic OpenSky et actualisation

Le backend interroge l’endpoint mondial public `/api/states/all` et met sa réponse en cache pendant 900 secondes pour limiter les appels. La fréquence effective et les conditions d’accès peuvent évoluer. OpenSky ne garantit pas la réception de tous les avions; la couverture dépend des récepteurs ADS-B participants. Consulte la [documentation OpenSky sur les états et quotas](https://openskynetwork.github.io/opensky-api/rest.html).

## Groq facultatif

Groq peut fournir une explication en langage naturel, mais ne calcule ni ne modifie les valeurs numériques. Copie `.env.example` vers `.env` et ajoute ta clé à `GROQ_API_KEY`, puis redémarre avec `docker compose up --build`. Ne place jamais la clé dans le frontend et ne la publie pas. Groq n’est pas nécessaire au téléchargement ou à l’entraînement du modèle.

## Lancement sans Docker

Backend sous Python 3.12 :

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_dataset.py
python train_model.py
uvicorn app.main:app --reload
```

Pour lancer seulement le backend avec le fallback, les deux scripts de données et d’entraînement peuvent être omis. Dans un autre terminal :

```powershell
cd frontend
npm install
npm run dev
```

Pour lancer le backend sur un port ou une origine frontend différente, configure `CORS_ORIGINS`. Le délai de cache OpenSky se règle avec `CACHE_SECONDS`. Le chemin du modèle et du fichier de types peut être réglé avec `MODEL_PATH` et `AIRCRAFT_TYPES_CSV`.

## Sources et licence des données

Le jeu, les labels et leurs limites sont détaillés dans [DATA_SOURCES.md](DATA_SOURCES.md). Le benchmark EUROCONTROL PRC 2025 est publié sous licence CC BY 4.0. Consulte le record Zenodo et son README avant toute redistribution du jeu de données.
