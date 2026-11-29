<div align="center">

# IMDB Text Classifier — Pipeline MLOps et CI/CD complet

**Master SDIA — ENSET Mohammedia | Projet de fin de module DevOps / MLOps | 2026–2027**

[![CI/CD Pipeline](https://github.com/Salma-Majri/Classification-de-texte-avec-pipeline-CI-CD-complet/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Salma-Majri/Classification-de-texte-avec-pipeline-CI-CD-complet/actions/workflows/ci-cd.yml)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/Model-TF--IDF%20%2B%20LogReg-0f766e?logo=scikitlearn&logoColor=white)
![API](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-IMDB-F5C518?logo=imdb&logoColor=black)

![Docker](https://img.shields.io/badge/Docker-Docker%20Hub-2496ED?logo=docker&logoColor=white)
![Data](https://img.shields.io/badge/Data-DVC-945DD6?logo=dvc&logoColor=white)
![Tracking](https://img.shields.io/badge/Tracking-MLflow-0194E2?logo=mlflow&logoColor=white)
![Remote](https://img.shields.io/badge/Remote-DagsHub-E2643F)
![CML](https://img.shields.io/badge/PR%20Reports-CML-13ADC7)

![Deploy](https://img.shields.io/badge/Deploy-Staging%20%E2%86%92%20Prod-success)
![Rollback](https://img.shields.io/badge/Auto--Rollback-enabled-brightgreen)
![Prometheus](https://img.shields.io/badge/Metrics-Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Dashboard-Grafana-F46800?logo=grafana&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)

</div>

Service de classification de sentiments (positif / négatif) sur les critiques de films IMDB, livré avec une chaîne MLOps de bout en bout : versioning des données et des modèles, suivi des expériences, tests automatisés, déploiement multi-environnements avec promotion d'images, retour arrière automatique et supervision en production.

| | |
|---|---|
| **Module** | DevOps et MLOps — Projet P9 : Classification de texte avec chaîne CI/CD complète |
| **Réalisé par** | Salma Majri et Fatima-Zahra Massane |
| **Encadré par** | Pr. Soufiane Hamida |

---

## Table des matières

1. [Contexte et objectifs](#1-contexte-et-objectifs)
2. [Architecture globale](#2-architecture-globale)
3. [Structure du projet](#3-structure-du-projet)
4. [Stack technique](#4-stack-technique)
5. [Modèle et suivi des expériences](#5-modèle-et-suivi-des-expériences)
6. [Installation et exécution locale](#6-installation-et-exécution-locale)
7. [Référence de l'API](#7-référence-de-lapi)
8. [Chaîne CI/CD](#8-chaîne-cicd)
9. [Stratégie de promotion des images](#9-stratégie-de-promotion-des-images)
10. [Retour arrière automatique (Auto-Rollback)](#10-retour-arrière-automatique-auto-rollback)
11. [Continuous Machine Learning (CML)](#11-continuous-machine-learning-cml)
12. [Supervision et monitoring](#12-supervision-et-monitoring)
13. [Tests et validation](#13-tests-et-validation)
14. [Configuration des secrets](#14-configuration-des-secrets)
15. [Dépannage](#15-dépannage)

---

## 1. Contexte et objectifs

L'objectif est de concevoir et d'automatiser l'intégralité du cycle de vie d'un modèle de NLP, de l'entraînement jusqu'à l'exploitation en production, en appliquant les pratiques DevOps et MLOps.

Le système garantit :

- **Reproductibilité** — les données et le modèle sont versionnés avec DVC, les expériences sont tracées avec MLflow, le tout hébergé sur DagsHub.
- **Qualité logicielle et ML** — tests unitaires, tests d'intégration et validation d'un seuil minimal de performance avec pytest.
- **Revue de modèle automatisée** — chaque Pull Request reçoit un rapport d'évaluation généré par CML.
- **Déploiement contrôlé** — une image n'atteint la production qu'après avoir été validée en préproduction (staging), puis promue.
- **Résilience** — en cas d'échec d'un déploiement, la dernière version stable est restaurée automatiquement.
- **Observabilité** — l'API expose ses métriques à Prometheus, visualisées dans un dashboard Grafana.

---

## 2. Architecture globale

```mermaid
flowchart LR
    subgraph Dev["1. Développement et versioning"]
        Code["Code NLP / API"] --> Git["Git / GitHub"]
        Data["Données et modèle"] --> DVC["DVC (DagsHub)"]
        Train["train.py"] --> MLflow["MLflow : tracking et signature"]
    end

    subgraph CICD["2. GitHub Actions"]
        Git --> CI["Job 1 : CI (pytest + build Docker)"]
        CI --> Staging["Job 2 : Déploiement staging (:8001)"]
        Staging --> Prod["Job 3 : Promotion et déploiement prod (:8000)"]
        Staging -. "échec" .-> Rollback["Job 4 : Auto-rollback (:previous-stable)"]
        Prod -. "échec" .-> Rollback
        Git -. "Pull Request" .-> CML["Job 5 : Rapport CML"]
    end

    subgraph Monitoring["3. Supervision production"]
        Prod --> Prom["Prometheus (/metrics)"]
        Prom --> Graf["Grafana"]
    end
```

**Cycle de vie d'une modification :**

1. Le développeur ouvre une Pull Request : CML entraîne le modèle sur un échantillon et publie les métriques en commentaire.
2. Après fusion sur `main`, la CI exécute les tests et construit une image `staging-<sha>`.
3. L'image est déployée en staging puis vérifiée par des smoke tests.
4. Si elle est validée, elle est promue en `stable` et déployée en production.
5. En cas d'échec à l'étape 3 ou 4, la version `previous-stable` est automatiquement restaurée.

---

## 3. Structure du projet

```
Classification-de-texte-avec-pipeline-CI-CD-complet/
├── .github/
│   └── workflows/
│       └── ci-cd.yml             # Pipeline : CI, staging, prod, rollback et CML
├── docker/
│   ├── Dockerfile.api            # Image de l'API FastAPI
│   └── docker-compose.yml        # Orchestration API + Prometheus + Grafana
├── models/
│   └── model.pkl.dvc             # Pointeur DVC vers le modèle stocké sur DagsHub
├── monitoring/
│   ├── prometheus.yml            # Configuration du scraping Prometheus
│   └── grafana/                  # Dashboard exporté "IMDB MLOps Monitoring"
├── src/
│   ├── api.py                    # Application FastAPI (/health, /predict, /metrics)
│   ├── preprocessing.py          # Nettoyage et prétraitement du texte (clean_text)
│   └── train.py                  # Entraînement TF-IDF + LogisticRegression, logging MLflow
├── tests/
│   ├── test_preprocessing.py     # Tests unitaires du prétraitement
│   ├── test_model.py             # Validation du modèle (seuil d'accuracy, format de sortie)
│   └── test_api.py               # Tests d'intégration des endpoints
├── requirements-api.txt          # Dépendances d'inférence et de CI
└── README.md
```

---

## 4. Stack technique

| Catégorie | Outils | Rôle |
|---|---|---|
| NLP et Machine Learning | Scikit-learn, TF-IDF, LogisticRegression, HuggingFace Datasets | Prétraitement et classification binaire des critiques |
| Versioning données / modèle | DVC, stockage S3 DagsHub | Stockage et traçabilité de `models/model.pkl` |
| Suivi des expériences | MLflow (DagsHub) | Hyperparamètres, métriques, top features, signature du modèle |
| Serving | FastAPI, Uvicorn, Pydantic | Exposition du modèle via une API REST validée |
| Conteneurisation | Docker, Docker Hub, Docker Compose | Packaging et gestion des tags d'images |
| CI/CD | GitHub Actions, CML | Tests, déploiements multi-environnements, rollback, rapports de PR |
| Monitoring | Prometheus, Grafana | Collecte et visualisation des métriques de l'API |

---

## 5. Modèle et suivi des expériences

**Pipeline d'entraînement (`src/train.py`)**

1. Chargement du dataset IMDB via HuggingFace Datasets.
2. Nettoyage du texte avec `clean_text` (`src/preprocessing.py`).
3. Vectorisation TF-IDF.
4. Classification par régression logistique.
5. Évaluation (Accuracy, F1-score) et enregistrement dans MLflow.

**Éléments tracés dans MLflow**

- Hyperparamètres du vectoriseur et du classifieur
- Métriques d'évaluation : Accuracy, F1-score
- Mots les plus discriminants (top features) pour chaque classe
- Signature du modèle (schéma d'entrée et de sortie), qui garantit la cohérence entre entraînement et inférence

**Versioning**

Le fichier binaire du modèle n'est pas stocké dans Git. Seul le pointeur `models/model.pkl.dvc` est commité ; le fichier réel est stocké sur le remote DVC de DagsHub et récupéré avec `dvc pull`.

L'option `--sample` permet un entraînement rapide sur un sous-ensemble (utilisée par CML) :

```bash
python src/train.py --sample 2000
```

---

## 6. Installation et exécution locale

### Prérequis

- Python 3.10 ou supérieur
- Git et DVC
- Docker et Docker Compose (pour la stack de monitoring)
- Un compte DagsHub avec accès au dépôt

### Étape 1 — Cloner et installer

```bash
git clone https://github.com/Salma-Majri/Classification-de-texte-avec-pipeline-CI-CD-complet.git
cd Classification-de-texte-avec-pipeline-CI-CD-complet

python -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\activate

pip install -r requirements-api.txt
pip install dvc dvc-s3 pytest
```

### Étape 2 — Récupérer le modèle

```bash
dvc pull models/model.pkl
```

### Étape 3 — Lancer l'API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

L'API est alors disponible sur `http://localhost:8000`, avec la documentation interactive Swagger sur `http://localhost:8000/docs`.

---

## 7. Référence de l'API

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | État du service et chargement du modèle |
| `POST` | `/predict` | Prédiction du sentiment d'un texte |
| `GET` | `/metrics` | Métriques au format Prometheus |
| `GET` | `/docs` | Documentation Swagger UI |

**Exemple de prédiction**

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "This movie was an absolute masterpiece!"}'
```

Le corps de la requête est validé par Pydantic : un champ `text` absent ou de type incorrect renvoie une erreur `422`.

---

## 8. Chaîne CI/CD

Le workflow `.github/workflows/ci-cd.yml` orchestre cinq jobs.

| Job | Déclencheur | Rôle |
|---|---|---|
| 1. CI | Push sur `main` | `dvc pull`, exécution de pytest, build et push de l'image `staging-<sha>` |
| 2. Deploy Staging | Succès du job 1 | Déploiement sur le port 8001 et smoke tests |
| 3. Deploy Production | Succès du job 2 | Sauvegarde, promotion de l'image et déploiement sur le port 8000 |
| 4. Rollback | `if: failure()` sur le job 2 ou 3 | Restauration de l'image `previous-stable` |
| 5. CML Report | Pull Request vers `main` | Entraînement sur échantillon et commentaire de métriques |

### Job 1 — Intégration continue

- Récupération du modèle depuis DagsHub (`dvc pull`).
- Exécution de toute la suite de tests ; un seul échec bloque la suite du pipeline.
- Build de l'image Docker et push sur Docker Hub avec le tag `staging-<commit-sha>`, qui relie chaque image à un commit précis.

### Job 2 — Préproduction (staging)

- Lancement du conteneur sur le port 8001.
- Smoke tests en conditions réelles :
  - `GET /health` doit répondre avec succès ;
  - `POST /predict` doit renvoyer une prédiction valide.
- L'image n'est jamais promue si ces vérifications échouent.

### Job 3 — Production

Voir la section suivante pour le détail de la promotion.

---

## 9. Stratégie de promotion des images

Le principe central du pipeline : **on ne reconstruit jamais une image pour la production**. L'image déployée en production est exactement celle qui a été testée en staging ; seul son tag change. Cela élimine les écarts entre ce qui a été validé et ce qui est livré.

### Rôle de chaque tag

| Tag | Signification | Créé par |
|---|---|---|
| `staging-<sha>` | Image candidate, liée à un commit | Job 1 (CI) |
| `stable` | Version actuellement en production | Job 3 (promotion) |
| `previous-stable` | Dernière version stable avant la promotion courante | Job 3 (sauvegarde) |
| `latest` | Alias de la version de production la plus récente | Job 3 (promotion) |

### Déroulement de la promotion

```mermaid
sequenceDiagram
    participant CI as Job 1 - CI
    participant ST as Job 2 - Staging
    participant PR as Job 3 - Production
    participant HUB as Docker Hub

    CI->>HUB: push staging-<sha>
    ST->>HUB: pull staging-<sha>
    ST->>ST: déploiement :8001 + smoke tests
    PR->>HUB: re-tag stable -> previous-stable
    PR->>HUB: re-tag staging-<sha> -> stable et latest
    PR->>PR: déploiement :8000 + health check
```

1. **Sauvegarde** — l'image actuellement taguée `stable` est re-taguée `previous-stable`. C'est le point de restauration.
2. **Promotion** — l'image `staging-<sha>` validée reçoit les tags `stable` et `latest`.
3. **Déploiement** — le conteneur de production est remplacé par la nouvelle image sur le port 8000.
4. **Vérification** — un health check confirme que la production répond correctement.

À tout moment, Docker Hub contient donc la version en production (`stable`) et une version de secours immédiatement utilisable (`previous-stable`).

---

## 10. Retour arrière automatique (Auto-Rollback)

Le job de rollback est conditionné par `if: failure()` et se déclenche dès que le déploiement en staging ou en production échoue.

**Actions effectuées :**

1. Arrêt du conteneur défaillant.
2. Récupération de l'image `previous-stable` depuis Docker Hub.
3. Redéploiement de cette image sur le port de production.
4. Vérification de l'état du service via `/health`.

**Résultat :** une version défectueuse ne reste jamais en production, et le service revient à la dernière version validée sans intervention manuelle.

| Scénario | Comportement |
|---|---|
| Tests unitaires en échec | Le pipeline s'arrête au job 1, aucun déploiement |
| Smoke tests staging en échec | Aucune promotion, rollback déclenché |
| Health check production en échec | Restauration de `previous-stable` |
| Tout est valide | Nouvelle version en production, l'ancienne conservée en `previous-stable` |

---

## 11. Continuous Machine Learning (CML)

À chaque ouverture ou mise à jour d'une Pull Request vers `main`, le job `cml-report` :

1. Entraîne le modèle sur un échantillon (`python src/train.py --sample 2000`).
2. Vérifie que le seuil minimal d'accuracy est atteint.
3. Publie un commentaire dans la Pull Request avec l'Accuracy et le F1-score.

Les relecteurs peuvent ainsi évaluer l'impact d'une modification sur les performances du modèle **avant** la fusion, et pas seulement son impact sur le code.

---

## 12. Supervision et monitoring

Démarrage de la stack complète :

```bash
docker-compose -f docker/docker-compose.yml up -d
```

| Service | URL | Rôle |
|---|---|---|
| API FastAPI | http://localhost:8000 | Inférence, métriques sur `/metrics` |
| Prometheus | http://localhost:9090 | Collecte périodique des métriques |
| Grafana | http://localhost:3000 | Dashboard "IMDB MLOps Monitoring" |

**Indicateurs suivis dans le dashboard :**

- Débit de requêtes (requêtes par seconde)
- Latence et temps de réponse
- Distribution des prédictions positives et négatives, utile pour détecter une dérive du comportement du modèle
- État de santé du service

Arrêt de la stack :

```bash
docker-compose -f docker/docker-compose.yml down
```

---

## 13. Tests et validation

```bash
PYTHONPATH=. pytest tests/ -v
```

| Fichier | Type | Ce qui est vérifié |
|---|---|---|
| `test_preprocessing.py` | Unitaire | Nettoyage du texte, cas limites |
| `test_model.py` | Validation ML | Accuracy au-dessus du seuil, format des prédictions |
| `test_api.py` | Intégration | Réponses de `/health` et `/predict`, validation des entrées |

Ces tests sont exécutés localement par les développeurs et automatiquement dans le job CI ; leur échec bloque tout déploiement.

---

## 14. Configuration des secrets

Dans **Settings > Secrets and variables > Actions** du dépôt GitHub :

| Secret | Description |
|---|---|
| `MLFLOW_TRACKING_USERNAME` | Identifiant DagsHub |
| `MLFLOW_TRACKING_PASSWORD` | Token d'accès DagsHub |
| `DOCKER_USERNAME` | Identifiant Docker Hub |
| `DOCKER_PASSWORD` | Token d'accès Docker Hub |


*Projet réalisé dans le cadre du module DevOps et MLOps.*